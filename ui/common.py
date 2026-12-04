import streamlit as st

from utils.health_profile import HealthProfile


def render_page_header(breadcrumb: str, title: str, subtitle: str, profile: HealthProfile) -> None:
    """Render the consistent top breadcrumb, title, subtitle, and status/profile badges."""
    st.caption(f"DiaCare AI  /  {breadcrumb}")
    left_col, right_col = st.columns([2.4, 1.2], vertical_alignment="center")
    with left_col:
        st.title(title)
        st.caption(subtitle)
    with right_col:
        with st.container(horizontal=True, horizontal_alignment="right", vertical_alignment="center"):
            st.badge("Thông tin tham khảo", icon=":material/info:", color="blue")
            initials = "".join(part[0].upper() for part in profile.display_name.split()[:2]) or "ND"
            st.badge(f"{initials} · {profile.display_name}", icon=":material/person:", color="violet")
