"""
youTopic — entry point.

Run with:
    streamlit run app.py
"""
import streamlit as st

st.set_page_config(
    page_title="youTopic",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
/* Hide Streamlit top bar and reclaim its space */
header[data-testid="stHeader"] { display: none; }
.block-container { padding-top: 1rem; }

/* Larger tab labels */
.stTabs [data-baseweb="tab"] p {
    font-size: 1.2rem;
    font-weight: 500;
}
</style>
""", unsafe_allow_html=True)

from src.config import TAB_NAMES, DATA_DIR, PROJECTS_DIR  # noqa: E402 – after set_page_config


def _seed_data() -> None:
    """Copy bundled sample projects to the data directory on first run."""
    import shutil
    from pathlib import Path

    flag = DATA_DIR / ".seeded"
    if flag.exists():
        return

    seed_dir = Path(__file__).parent / "seed_data" / "projects"
    if seed_dir.exists():
        for src in seed_dir.iterdir():
            if src.is_dir():
                dst = PROJECTS_DIR / src.name
                if not dst.exists():
                    shutil.copytree(src, dst)

    flag.touch()


_seed_data()

from src.ui import (  # noqa: E402
    about_tab,
    create_project,
    embeddings_tab,
    export_tab,
    topics_tab,
    visualization_tab,
)

tabs = st.tabs(TAB_NAMES)

with tabs[0]:
    create_project.render()

with tabs[1]:
    embeddings_tab.render()

with tabs[2]:
    visualization_tab.render()

with tabs[3]:
    topics_tab.render()

with tabs[4]:
    export_tab.render()

with tabs[5]:
    about_tab.render()
