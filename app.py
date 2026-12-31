"""Entry point: streamlit run app.py"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import streamlit as st  # noqa: E402

from trestlesort.ui import benchmark, data, landing, method, queue, state, triage  # noqa: E402
from trestlesort.ui.shell import SCREENS, around  # noqa: E402

RENDER = {"triage": triage.render, "queue": queue.render, "data": data.render, "models": benchmark.render, "method": method.render}

st.set_page_config(page_icon=str(ROOT / "static" / "favicon.svg"), layout="wide")

screens = {"home": st.Page(landing.render, title="TrestleSort", url_path="home", default=True)}
for key, name in SCREENS.items():
    screens[key] = st.Page(RENDER[key], title=f"{name} · TrestleSort", url_path=key)
st.session_state["pages"] = screens
state.prepare()
page = st.navigation(list(screens.values()), position="hidden")
with around(page.url_path):
    page.run()
