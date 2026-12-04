import streamlit as st

from ui.common import render_page_header
from utils.health_profile import HealthProfile
from utils.history_db import HistoryDB
from utils.pdf_report import generate_prediction_pdf


def render_history_interface(db: HistoryDB) -> None:
    """Render prediction & chat history management with filtering, deletion, and PDF export."""
    profile: HealthProfile = st.session_state.health_profile
    profile_id = profile.profile_id
    display_name = profile.display_name

    render_page_header(
        breadcrumb="Lịch sử & Báo cáo",
        title="Lịch sử dự đoán & Hội thoại",
        subtitle="Tra cứu các lần ước tính nguy cơ, tải báo cáo PDF tiếng Việt hoặc quản lý phiên hội thoại.",
        profile=profile,
    )

    sub_pred, sub_chat = st.tabs(["Lịch sử dự đoán", "Lịch sử hội thoại"])

    with sub_pred:
        records = db.get_prediction_history(profile_id=profile_id, limit=100)
        col_f1, col_f2, col_clear = st.columns([2, 2, 1], vertical_alignment="bottom")
        with col_f1:
            risk_filter = st.selectbox(
                "Lọc theo phân loại",
                ["Tất cả", "Nguy cơ cao (1)", "Nguy cơ thấp (0)"],
            )
        with col_f2:
            date_filter = st.text_input("Lọc theo ngày (YYYY-MM-DD)", placeholder="Ví dụ: 2026-12-03")
        with col_clear:
            if records and st.button(
                "Xóa tất cả",
                key="clear_all_preds",
                icon=":material/delete_sweep:",
                width="stretch",
            ):
                db.clear_prediction_history(profile_id=profile_id)
                st.rerun()

        filtered = []
        for rec in records:
            pred_val = rec["result"].get("prediction")
            if risk_filter == "Nguy cơ cao (1)" and pred_val != 1:
                continue
            if risk_filter == "Nguy cơ thấp (0)" and pred_val != 0:
                continue
            if date_filter.strip() and not rec["created_at"].startswith(date_filter.strip()):
                continue
            filtered.append(rec)

        if not filtered:
            st.info("Chưa có lịch sử dự đoán phù hợp.", icon=":material/info:")
        else:
            for rec in filtered:
                res = rec["result"]
                inp = rec["input_data"]
                prob = res.get("probability")
                prob_str = f"{prob * 100:.1f}%" if isinstance(prob, (int, float)) else "N/A"
                header = (
                    f"#{rec['id']} · {rec['created_at'][:19].replace('T', ' ')} · "
                    f"{res.get('risk_label', 'N/A')} ({prob_str})"
                )
                with st.expander(header, icon=":material/analytics:"):
                    st.json({"input": inp, "result": {k: v for k, v in res.items() if k != "explanation"}})
                    b1, b2 = st.columns([1, 1])
                    with b1:
                        pdf_bytes = generate_prediction_pdf(
                            input_data=inp,
                            prediction_result=res,
                            display_name=display_name,
                            created_at=rec["created_at"],
                        )
                        st.download_button(
                            label="Tải báo cáo PDF",
                            data=pdf_bytes,
                            file_name=f"diabetes_report_{rec['id']}.pdf",
                            mime="application/pdf",
                            icon=":material/picture_as_pdf:",
                            key=f"dl_pdf_{rec['id']}",
                            width="stretch",
                        )
                    with b2:
                        if st.button(
                            "Xóa bản ghi này",
                            icon=":material/delete:",
                            key=f"del_pred_{rec['id']}",
                            width="stretch",
                        ):
                            db.delete_prediction(rec["id"])
                            st.rerun()

    with sub_chat:
        sessions = db.list_chat_sessions()
        if not sessions:
            st.info("Chưa có phiên hội thoại nào được lưu.", icon=":material/info:")
        else:
            for sess in sessions:
                sid = sess["session_id"]
                with st.expander(
                    f"Phiên `{sid}` — {sess['message_count']} tin nhắn (cập nhật: {sess['last_updated'][:19].replace('T', ' ')})",
                    icon=":material/forum:",
                ):
                    msgs = db.get_chat_history(sid)
                    for m in msgs:
                        role_label = "Người dùng" if m["role"] == "user" else "Multi-Agent"
                        st.markdown(f"**{role_label}:** {m['content']}")
                    if st.button(
                        "Xóa phiên hội thoại này",
                        icon=":material/delete:",
                        key=f"del_sess_{sid}",
                    ):
                        db.delete_chat_session(sid)
                        st.rerun()
