"""Main entry point for the py50-streamlit multi-page application."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from page.functions.common import get_py50_version

st.set_page_config(
    page_title="py50",
    page_icon="👋",
    layout="wide",
)

LOGO_PATH = APP_DIR / "img" / "py50_logo_only.png"
if LOGO_PATH.exists():
    st.logo(str(LOGO_PATH))

pages = [
    st.Page(str(APP_DIR / "page" / "Home.py"), title="Home", icon="🏠", default=True),
    st.Page(str(APP_DIR / "page" / "Calculator.py"), title="IC50 Calculator", icon="🧮"),
    st.Page(str(APP_DIR / "page" / "Plot_Curves.py"), title="Plot Curves", icon="📈"),
    st.Page(str(APP_DIR / "page" / "Statistics.py"), title="Statistics Calculator", icon="📊"),
    st.Page(str(APP_DIR / "page" / "molecule_drawer.py"), title="Molecule Drawer", icon="🧪"),
    st.Page(str(APP_DIR / "page" / "Changelog.py"), title="Changelog", icon="📝"),
]

pg = st.navigation(pages)
st.sidebar.caption(f"py50 v{get_py50_version()}")
pg.run()
