import plotly.graph_objects as go
import streamlit as st

from agents.coordinator_agent import CoordinatorAgent
from ui.common import render_page_header
from utils.health_profile import HealthProfile
from utils.history_db import HistoryDB
from utils.pdf_report import generate_prediction_pdf


def _render_shap_chart(explanation: dict) -> None:
    contributions = explanation.get("contributions", [])
    if not contributions:
        return

    ordered = list(reversed(contributions))
    labels = [f"{c['label']} ({c['value']})" for c in ordered]
    values = [c["shap_value"] for c in ordered]
    colors = ["#dc2626" if v >= 0 else "#2563eb" for v in values]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.4f}" for v in values],
            textposition="outside",
        )
    )
    fig.update_layout(
        title="Mức độ đóng góp của từng đặc trưng (SHAP)",
        xaxis_title="Giá trị SHAP (đỏ: tăng nguy cơ, xanh: giảm nguy cơ)",
        height=300,
        margin=dict(l=10, r=40, t=40, b=30),
    )
    st.plotly_chart(
        fig,
        width="stretch",
        alt="Biểu đồ cột ngang thể hiện mức độ đóng góp SHAP của 8 đặc trưng vào kết quả dự đoán nguy cơ tiểu đường",
    )
    st.caption(explanation.get("note", ""))


def _impact_badge(abs_val: float) -> str:
    if abs_val >= 0.12:
        return ":red-badge[Tác động cao]"
    if abs_val >= 0.04:
        return ":blue-badge[Tác động vừa]"
    return ":green-badge[Tác động nhẹ]"


def render_prediction_interface(coordinator: CoordinatorAgent, db: HistoryDB) -> None:
    """Render the redesigned Health Profile, Risk Estimation, SHAP, and Multi-Agent view."""
    profile: HealthProfile = st.session_state.health_profile

    render_page_header(
        breadcrumb="Ước tính nguy cơ tiểu đường",
        title=f"Xin chào, {profile.display_name}",
        subtitle="Nhập các chỉ số sức khỏe gần nhất để hệ thống Multi-Agent ước tính nguy cơ và gợi ý hướng chăm sóc.",
        profile=profile,
    )

    # Top 4 equal-height KPI summary cards
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Đường huyết đói", f"{profile.blood_glucose_level} mg/dL", border=True, height="stretch")
    k2.metric("Chỉ số HbA1c", f"{profile.HbA1c_level:.1f} %", border=True, height="stretch")
    k3.metric("Chỉ số BMI", f"{profile.bmi:.1f} kg/m²", border=True, height="stretch")
    bp_val = f"{profile.systolic_bp} mmHg" if profile.systolic_bp else ("Có tăng HA" if profile.hypertension else "Chưa nhập")
    k4.metric("Huyết áp tâm thu", bp_val, border=True, height="stretch")

    st.space("small")

    left_col, right_col = st.columns([1.15, 1.0], gap="medium")

    # Left: Input Form Card
    with left_col:
        with st.container(border=True):
            h_left, h_right = st.columns([3, 1], vertical_alignment="center")
            with h_left:
                st.subheader("Nhập chỉ số & thói quen sinh hoạt")
                st.caption("Điền thông tin xét nghiệm hoặc đo tại nhà để tính toán nguy cơ.")
            with h_right:
                with st.container(horizontal=True, horizontal_alignment="right"):
                    st.badge("Bước 1 / 2", color="blue")

            with st.form("health_profile_prediction_form", border=False):
                c1, c2 = st.columns(2)
                with c1:
                    glucose = st.number_input(
                        "Đường huyết lúc đói (mg/dL)",
                        min_value=30,
                        max_value=600,
                        value=int(profile.blood_glucose_level),
                        step=1,
                    )
                    st.caption("Bình thường: 70 – 99 mg/dL")

                    height_cm = st.number_input(
                        "Chiều cao (cm)",
                        min_value=50.0,
                        max_value=250.0,
                        value=float(profile.height_cm or 162.0),
                        step=1.0,
                    )
                    st.caption("Dùng để tính chỉ số BMI")

                    age = st.number_input(
                        "Tuổi",
                        min_value=1.0,
                        max_value=120.0,
                        value=float(profile.age),
                        step=1.0,
                    )
                    st.caption("Độ tuổi từ 18 trở lên")

                    family_history = st.selectbox(
                        "Tiền sử gia đình mắc tiểu đường",
                        options=[False, True],
                        index=1 if profile.family_history else 0,
                        format_func=lambda x: "Có (Bố, mẹ hoặc anh chị em ruột)" if x else "Không",
                    )

                with c2:
                    hba1c = st.number_input(
                        "Chỉ số HbA1c (%)",
                        min_value=2.0,
                        max_value=20.0,
                        value=float(profile.HbA1c_level),
                        step=0.1,
                    )
                    st.caption("Tiền tiểu đường: 5.7% – 6.4%")

                    weight_kg = st.number_input(
                        "Cân nặng (kg)",
                        min_value=15.0,
                        max_value=300.0,
                        value=float(profile.weight_kg or 65.0),
                        step=0.5,
                    )
                    st.caption("Cân nặng hiện tại (kg)")

                    systolic_bp = st.number_input(
                        "Huyết áp tâm thu (mmHg)",
                        min_value=60,
                        max_value=260,
                        value=int(profile.systolic_bp or 124),
                        step=1,
                    )
                    st.caption("Bình thường: < 120 mmHg")

                    activity_options = ["low", "moderate", "high"]
                    activity_labels = {
                        "low": "Ít vận động (< 60 phút/tuần)",
                        "moderate": "Trung bình (60 – 150 phút/tuần)",
                        "high": "Tích cực (> 150 phút/tuần)",
                    }
                    activity_level = st.selectbox(
                        "Mức độ vận động hàng tuần",
                        options=activity_options,
                        index=activity_options.index(profile.activity_level),
                        format_func=lambda x: activity_labels[x],
                    )

                with st.expander("Thông tin hồ sơ & đặc trưng bổ sung cho mô hình", icon=":material/tune:"):
                    e1, e2, e3 = st.columns(3)
                    with e1:
                        display_name = st.text_input("Tên hiển thị", value=profile.display_name)
                    with e2:
                        gender = st.selectbox(
                            "Giới tính",
                            ["Female", "Male", "Other"],
                            index=["Female", "Male", "Other"].index(profile.gender),
                        )
                    with e3:
                        heart_disease = st.selectbox(
                            "Bệnh tim mạch",
                            options=[0, 1],
                            index=int(profile.heart_disease),
                            format_func=lambda x: "Không (0)" if x == 0 else "Có (1)",
                        )
                    smoking_options = ["never", "No Info", "former", "current", "ever", "not current"]
                    smoking_history = st.selectbox(
                        "Tiền sử hút thuốc",
                        smoking_options,
                        index=smoking_options.index(profile.smoking_history),
                    )

                btn_reset, btn_submit = st.columns(2)
                with btn_reset:
                    reset_clicked = st.form_submit_button(
                        "Khôi phục mặc định",
                        icon=":material/restart_alt:",
                        width="stretch",
                    )
                with btn_submit:
                    submitted = st.form_submit_button(
                        "Tính toán nguy cơ",
                        type="primary",
                        icon=":material/calculate:",
                        width="stretch",
                    )

    if reset_clicked:
        default_profile = HealthProfile()
        db.save_health_profile(default_profile)
        st.session_state.health_profile = default_profile
        st.session_state.latest_prediction = None
        st.rerun()

    if submitted:
        try:
            updated_profile = HealthProfile(
                profile_id=profile.profile_id,
                display_name=display_name.strip() or "Người dùng",
                gender=gender,
                age=age,
                height_cm=height_cm,
                weight_kg=weight_kg,
                blood_glucose_level=glucose,
                HbA1c_level=hba1c,
                systolic_bp=systolic_bp,
                hypertension=1 if systolic_bp >= 140 else 0,
                heart_disease=heart_disease,
                smoking_history=smoking_history,
                family_history=family_history,
                activity_level=activity_level,
            )
            db.save_health_profile(updated_profile)
            st.session_state.health_profile = updated_profile

            with st.spinner("Đang chạy song song Prediction, Lifestyle và Medical Knowledge Agent..."):
                resp = coordinator.handle_request(
                    query="Phân tích tổng thể nguy cơ tiểu đường, chỉ số HbA1c, đường huyết và lối sống",
                    health_profile=updated_profile,
                    force_intent="full_analysis",
                )
            st.session_state.latest_prediction = resp
            if resp.get("prediction_result", {}).get("status") == "success":
                db.save_prediction(
                    updated_profile.to_model_features(),
                    resp["prediction_result"],
                    profile_id=updated_profile.profile_id,
                )
            st.rerun()
        except Exception as exc:
            st.error(f"Dữ liệu không hợp lệ: {exc}")

    # Right: Prediction Result & Multi-Agent Insights
    with right_col:
        resp = st.session_state.get("latest_prediction")
        pred = (resp or {}).get("prediction_result") or {}

        with st.container(border=True):
            r_head_l, r_head_r = st.columns([2, 1], vertical_alignment="center")
            with r_head_l:
                st.subheader("Kết quả ước tính")
                st.caption("Hệ thống tổng hợp đa chỉ số")
            with r_head_r:
                with st.container(horizontal=True, horizontal_alignment="right"):
                    if pred.get("status") == "success":
                        prob_val = pred["probability"]
                        if pred["prediction"] == 1:
                            st.badge("Nguy cơ cao", color="red")
                        elif prob_val >= 0.3:
                            st.badge("Nguy cơ trung bình", color="orange")
                        else:
                            st.badge("Nguy cơ thấp", color="green")
                    else:
                        st.badge("Chưa tính", color="gray")

            if pred.get("status") == "success":
                prob_val = pred["probability"]
                with st.container(border=True):
                    p_left, p_right = st.columns([1, 1.4], vertical_alignment="center")
                    with p_left:
                        st.metric("Xác suất nguy cơ ước tính", f"{prob_val * 100:.0f}%")
                    with p_right:
                        st.caption(
                            f"**{pred.get('risk_label')}** (Model `{pred.get('model_version')}`, "
                            f"ngưỡng `{pred.get('threshold')}`). Cần theo dõi định kỳ và điều chỉnh chế độ sinh hoạt."
                        )

                st.progress(min(max(float(prob_val), 0.0), 1.0))
                z1, z2, z3 = st.columns(3)
                z1.caption(":green[● Thấp (0–30%)]")
                z2.caption(":orange[● Trung bình (30–80%)]")
                z3.caption(":red[● Cao (>80%)]")

                explanation = pred.get("explanation") or {}
                contributions = explanation.get("contributions") or []
                if contributions:
                    st.markdown("**Yếu tố tác động chính (SHAP)**")
                    for item in contributions[:3]:
                        row_l, row_r = st.columns([2, 1], vertical_alignment="center")
                        row_l.markdown(f"- {item['label']}: `{item['value']}`")
                        row_r.markdown(_impact_badge(abs(item["shap_value"])))

                    with st.expander("Xem biểu đồ SHAP chi tiết", icon=":material/bar_chart:"):
                        _render_shap_chart(explanation)
            else:
                st.info(
                    "Nhấn **Tính toán nguy cơ** ở khung bên trái để chạy mô hình Deep Learning và giải thích SHAP.",
                    icon=":material/info:",
                )

        st.space("small")

        with st.container(border=True):
            st.subheader("Nhận định từ Multi-Agent", icon=":material/hub:")
            if resp and resp.get("status") == "success":
                st.caption(f"{len(resp.get('selected_agents', []))} Agent đã phối hợp phân tích")

                with st.container(border=True):
                    st.markdown(":blue-badge[Agent Phân tích Chỉ số]")
                    st.caption(
                        f"Đường huyết `{profile.blood_glucose_level} mg/dL`, HbA1c `{profile.HbA1c_level:.1f}%`, "
                        f"BMI `{profile.bmi:.1f} kg/m²` — {pred.get('risk_label', 'Đã phân tích')}."
                    )

                life = resp.get("lifestyle_result") or {}
                if life.get("status") == "success":
                    with st.container(border=True):
                        st.markdown(":green-badge[Agent Dinh dưỡng & Lối sống]")
                        recs = life.get("recommendations") or {}
                        first_rec = (
                            (recs.get("nutrition") or [])[:1]
                            + (recs.get("physical_activity") or [])[:1]
                        )
                        st.caption(" ".join(first_rec) if first_rec else life.get("summary", ""))

                rag = resp.get("rag_result") or {}
                if rag.get("answer"):
                    with st.container(border=True):
                        st.markdown(":orange-badge[Agent Kiến thức Y khoa]")
                        preview = rag["answer"][:260] + ("..." if len(rag["answer"]) > 260 else "")
                        st.caption(preview)

                b1, b2 = st.columns(2)
                with b1:
                    if st.button(
                        "Hỏi Multi-Agent về kết quả này",
                        type="primary",
                        icon=":material/forum:",
                        width="stretch",
                    ):
                        st.session_state.pending_chat_prompt = (
                            f"Kết quả dự đoán gần nhất của tôi là {pred['risk_label']} "
                            f"(xác suất {pred['probability'] * 100:.1f}%, HbA1c={profile.HbA1c_level}%, "
                            f"Glucose={profile.blood_glucose_level} mg/dL, BMI={profile.bmi}). "
                            "Hãy giải thích ý nghĩa và gợi ý những điểm tôi nên trao đổi với bác sĩ."
                        )
                        st.switch_page("app_pages/multi_agent_chat.py")
                with b2:
                    pdf_bytes = generate_prediction_pdf(
                        input_data=pred.get("input_features") or profile.to_model_features(),
                        prediction_result=pred,
                        lifestyle_result=life,
                        display_name=profile.display_name,
                    )
                    st.download_button(
                        label="Xuất báo cáo PDF",
                        data=pdf_bytes,
                        file_name="diabetes_risk_report.pdf",
                        mime="application/pdf",
                        icon=":material/picture_as_pdf:",
                        width="stretch",
                    )
            else:
                st.caption("Kết quả tổng hợp từ 3 Agent sẽ hiển thị tại đây sau khi bạn tính toán nguy cơ.")
