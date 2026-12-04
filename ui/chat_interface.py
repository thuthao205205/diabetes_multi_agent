import uuid

import streamlit as st

from agents.coordinator_agent import CoordinatorAgent
from ui.common import render_page_header
from utils.health_profile import HealthProfile
from utils.history_db import HistoryDB

SUGGESTIONS = [
    "Thực đơn 1 ngày cho người tiền tiểu đường",
    "Khi nào cần xét nghiệm lại HbA1c?",
    "Chỉ số BMI hiện tại ảnh hưởng thế nào?",
    "Phân tích tổng thể sức khỏe của tôi",
]


def _render_agent_details(meta: dict) -> None:
    selected = meta.get("selected_agents") or []
    statuses = meta.get("agent_statuses") or {}
    timings = meta.get("timings_ms") or {}
    sources = meta.get("sources") or []

    if selected:
        with st.status(f"Đã phối hợp {len(selected)} Agent", type="compact", state="complete"):
            for ag in selected:
                st.caption(f"- `{ag}`: {statuses.get(ag, 'success')} ({timings.get(ag, 0)} ms)")

    if sources:
        src_titles = ", ".join(s.get("title") or s.get("source_id", "") for s in sources[:3])
        st.caption(f":material/menu_book: Nguồn: {src_titles}")


def _format_coordinator_response(resp: dict) -> tuple[str, dict]:
    if (
        resp.get("status") in ("needs_input", "error")
        and not resp.get("rag_result")
        and not resp.get("lifestyle_result")
        and not resp.get("prediction_result")
    ):
        return resp.get("message", "Không thể xử lý yêu cầu."), {}

    sections: list[str] = ["**Tổng hợp từ đội ngũ Multi-Agent**"]
    pred = resp.get("prediction_result")
    life = resp.get("lifestyle_result")
    rag = resp.get("rag_result")

    if pred and pred.get("status") == "success":
        sections.append(
            f":blue-badge[Agent Phân tích Chỉ số]\n\n"
            f"**{pred.get('risk_label')}** — Xác suất `{pred['probability'] * 100:.1f}%` "
            f"(ngưỡng `{pred['threshold']}`, model `{pred.get('model_version', 'v1')}`)."
        )

    if life and life.get("status") == "success":
        life_lines = [f":green-badge[Agent Dinh dưỡng & Lối sống]\n\n{life.get('summary', '')}"]
        for f in life.get("factors_to_watch", []):
            life_lines.append(f"- Lưu ý: {f}")
        recs = life.get("recommendations") or {}
        for key in ("physical_activity", "nutrition", "habits_and_monitoring"):
            for item in recs.get(key, [])[:2]:
                life_lines.append(f"- {item}")
        sections.append("\n".join(life_lines))

    if rag and rag.get("answer"):
        sections.append(f":orange-badge[Agent Kiến thức Y khoa]\n\n{rag.get('answer', '')}")

    if resp.get("disclaimer"):
        sections.append(f"*{resp['disclaimer']}*")

    meta = {
        "selected_agents": resp.get("selected_agents", []),
        "agent_statuses": resp.get("agent_statuses", {}),
        "timings_ms": resp.get("timings_ms", {}),
        "sources": (rag or {}).get("sources", []),
    }
    return "\n\n".join(sections), meta


def render_chat_interface(coordinator: CoordinatorAgent, db: HistoryDB) -> None:
    """Render the redesigned Multi-Agent Chat workspace with synced Health Profile panel."""
    profile: HealthProfile = st.session_state.health_profile
    session_id: str = st.session_state.chat_session_id

    render_page_header(
        breadcrumb="Hỏi đáp cùng Multi-Agent",
        title="Tư vấn Multi-Agent",
        subtitle="Đặt câu hỏi về chỉ số đường huyết, dinh dưỡng hoặc lối sống để các Agent chuyên trách cùng giải đáp.",
        profile=profile,
    )

    left_col, right_col = st.columns([1.65, 1.0], gap="medium")

    # Left: Main Chat Container
    with left_col:
        with st.container(border=True):
            bar_l, bar_r = st.columns([2.2, 1], vertical_alignment="center")
            with bar_l:
                st.markdown(
                    ":green[● 3 Agent đang phối hợp]  "
                    ":blue-badge[Agent Phân tích] "
                    ":green-badge[Agent Dinh dưỡng] "
                    ":orange-badge[Agent Y khoa]"
                )
            with bar_r:
                with st.container(horizontal=True, horizontal_alignment="right"):
                    if st.button("Hội thoại mới", icon=":material/add_comment:", type="tertiary"):
                        st.session_state.chat_session_id = f"session_{uuid.uuid4().hex[:8]}"
                        st.rerun()
                    if st.button("", icon=":material/delete:", type="tertiary"):
                        db.delete_chat_session(session_id)
                        st.rerun()

            history = db.get_chat_history(session_id)
            chat_box = st.container(height=420, border=False)
            with chat_box:
                if not history:
                    with st.chat_message("assistant", avatar=":material/smart_toy:"):
                        st.markdown(
                            "Xin chào! Tôi là hệ thống **DiaCare Multi-Agent**. "
                            "Bạn có thể hỏi về chỉ số đường huyết, HbA1c, chế độ ăn hoặc chọn một câu hỏi gợi ý bên dưới."
                        )
                for msg in history:
                    avatar = ":material/person:" if msg["role"] == "user" else ":material/smart_toy:"
                    with st.chat_message(msg["role"], avatar=avatar):
                        st.markdown(msg["content"])
                        if msg["role"] == "assistant" and msg.get("metadata"):
                            _render_agent_details(msg["metadata"])

            picked_suggestion = st.pills(
                "Câu hỏi gợi ý",
                SUGGESTIONS,
                label_visibility="collapsed",
                key=f"sugg_{session_id}",
            )
            typed = st.chat_input("Nhập câu hỏi về chỉ số, dinh dưỡng hoặc triệu chứng...")
            pending = st.session_state.pop("pending_chat_prompt", None)
            user_query = pending or typed or picked_suggestion

            if user_query:
                db.save_chat_message(session_id, "user", user_query)
                with chat_box:
                    with st.chat_message("user", avatar=":material/person:"):
                        st.markdown(user_query)

                    with st.chat_message("assistant", avatar=":material/smart_toy:"):
                        with st.status(":shimmer[Coordinator đang điều phối các Agent...]", type="compact") as status_box:
                            resp = coordinator.handle_request(
                                query=user_query,
                                health_profile=profile,
                                chat_history=[
                                    {"role": m["role"], "content": m["content"]} for m in history
                                ],
                            )
                            status_box.update(
                                label=f"Hoàn tất ({', '.join(resp.get('selected_agents', [])) or resp.get('intent')})",
                                state="complete",
                            )
                        answer_text, meta = _format_coordinator_response(resp)
                        st.markdown(answer_text)
                        _render_agent_details(meta)
                        db.save_chat_message(session_id, "assistant", answer_text, metadata=meta)

    # Right: Synced Health Profile & Agent Roles
    with right_col:
        latest_pred = (st.session_state.get("latest_prediction") or {}).get("prediction_result")
        with st.container(border=True):
            hp_l, hp_r = st.columns([2, 1], vertical_alignment="center")
            with hp_l:
                st.subheader("Hồ sơ nguy cơ hiện tại")
            with hp_r:
                with st.container(horizontal=True, horizontal_alignment="right"):
                    if latest_pred and latest_pred.get("status") == "success":
                        prob = latest_pred["probability"]
                        if latest_pred["prediction"] == 1:
                            st.badge("Cao", color="red")
                        elif prob >= 0.3:
                            st.badge("Trung bình", color="orange")
                        else:
                            st.badge("Thấp", color="green")
                    else:
                        st.badge("Chưa tính", color="gray")

            score_val = (
                f"{latest_pred['probability'] * 100:.0f}%"
                if latest_pred and latest_pred.get("status") == "success"
                else "Chưa tính"
            )
            st.metric("Điểm ước tính", score_val, border=True)

            r1_l, r1_r = st.columns(2)
            r1_l.caption("Đường huyết đói")
            r1_r.markdown(f"**{profile.blood_glucose_level} mg/dL**", text_alignment="right")

            r2_l, r2_r = st.columns(2)
            r2_l.caption("Chỉ số HbA1c")
            r2_r.markdown(f"**{profile.HbA1c_level:.1f} %**", text_alignment="right")

            r3_l, r3_r = st.columns(2)
            r3_l.caption("Chỉ số BMI")
            r3_r.markdown(f"**{profile.bmi:.1f} kg/m²**", text_alignment="right")

            if st.button("Cập nhật chỉ số", icon=":material/edit:", width="stretch"):
                st.switch_page("app_pages/risk_estimation.py")

        st.space("small")

        with st.container(border=True):
            st.subheader("Vai trò các Agent")
            st.markdown(":blue-badge[Agent Phân tích Chỉ số]")
            st.caption("Đối chiếu đường huyết, HbA1c và BMI theo mô hình Deep Learning & ngưỡng tham khảo.")

            st.markdown(":green-badge[Agent Dinh dưỡng & Lối sống]")
            st.caption("Gợi ý khẩu phần ăn và lịch vận động phù hợp thể trạng.")

            st.markdown(":orange-badge[Agent Kiến thức Y khoa]")
            st.caption("Truy xuất thông tin chính thống từ tài liệu Bộ Y tế & Vinmec trên Neo4j.")

            st.caption("Lưu ý: Kết quả tư vấn chỉ hỗ trợ tham khảo, không thay thế chẩn đoán chuyên khoa.")
