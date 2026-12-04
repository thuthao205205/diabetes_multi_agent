import streamlit as st

from agents.coordinator_agent import CoordinatorAgent
from config.config import MODELS_DIR
from utils.health_profile import HealthProfile
from utils.helpers import load_json
from utils.history_db import HistoryDB

st.set_page_config(
    page_icon=":material/health_and_safety:",
    layout="wide",
)


@st.cache_resource
def get_coordinator() -> CoordinatorAgent:
    return CoordinatorAgent()


@st.cache_resource
def get_history_db() -> HistoryDB:
    return HistoryDB()


def _init_session_state(db: HistoryDB) -> None:
    if "health_profile" not in st.session_state:
        saved = db.get_health_profile("default")
        st.session_state.health_profile = saved if saved is not None else HealthProfile()
    if "chat_session_id" not in st.session_state:
        st.session_state.chat_session_id = "default_session"
    if "latest_prediction" not in st.session_state:
        st.session_state.latest_prediction = None


def main() -> None:
    db = get_history_db()
    _init_session_state(db)

    pages = [
        st.Page(
            "app_pages/risk_estimation.py",
            title="Ước tính nguy cơ",
            icon=":material/monitoring:",
            default=True,
        ),
        st.Page(
            "app_pages/multi_agent_chat.py",
            title="Hỏi đáp Multi-Agent",
            icon=":material/forum:",
        ),
        st.Page(
            "app_pages/history_reports.py",
            title="Lịch sử & Báo cáo",
            icon=":material/history:",
        ),
    ]
    nav = st.navigation(pages)

    with st.sidebar:
        st.markdown("### :material/health_and_safety: DiaCare AI")
        st.caption("Hệ thống Multi-Agent hỗ trợ ước tính nguy cơ và tra cứu thông tin tiểu đường.")
        meta_path = MODELS_DIR / "model_metadata.json"
        if meta_path.exists():
            meta = load_json(meta_path)
            metrics = meta.get("test_metrics_at_recommended", {})
            st.caption(
                f"Model `{meta.get('model_version', 'v1')}` · "
                f"AUC `{metrics.get('roc_auc', 'N/A')}` · "
                f"F1 `{metrics.get('f1_score', 'N/A')}`"
            )
        st.warning(
            "Kết quả chỉ mang tính hỗ trợ tham khảo, không thay thế chẩn đoán lâm sàng của bác sĩ.",
            icon=":material/warning:",
        )

    nav.run()


if __name__ == "__main__":
    main()
