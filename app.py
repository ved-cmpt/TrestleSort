"""Entry point: streamlit run app.py"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import streamlit as st  # noqa: E402

from trestlesort.ui import landing, pages  # noqa: E402
from trestlesort.ui.shell import SCREENS  # noqa: E402

st.set_page_config(page_title="TrestleSort", page_icon=str(ROOT / "static" / "favicon.svg"), layout="wide")

screens = {"home": st.Page(landing.render, title="TrestleSort", url_path="home", default=True)}
for key, name in SCREENS.items():
    screens[key] = st.Page(pages.RENDER[key], title=f"{name} · TrestleSort", url_path=key)
st.session_state["pages"] = screens
st.navigation(list(screens.values()), position="hidden").run()
