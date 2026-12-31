"""Frame shared by every screen: styles, sidebar and page heading."""

from __future__ import annotations

from functools import cache
from pathlib import Path

import streamlit as st

ASSETS = Path(__file__).with_name("assets")
NOTICE = "Synthetic demonstration · Review all suggestions"
WAITING = "Results appear after the first evaluation"
SCREENS = {"triage": "Triage", "queue": "Review queue", "data": "Data", "models": "Models", "method": "Method"}


@cache
def asset(name: str) -> str:
    return (ASSETS / name).read_text(encoding="utf-8")


def styles(*names: str) -> None:
    st.html("<style>" + "\n".join(asset(n) for n in names) + "</style>")


def markup(html: str, **kwargs: object) -> None:
    """Show trusted HTML that contains SVG. st.html removes SVG, st.markdown keeps it.

    Escape anything a visitor typed with html.escape before it gets here.
    """
    st.markdown("".join(line.strip() + " " for line in html.splitlines()), unsafe_allow_html=True, **kwargs)


def notice() -> None:
    st.html(f'<span class="note"><i></i>{NOTICE}</span>')


def go(screen: str) -> None:
    st.switch_page(st.session_state["pages"][screen])


def sidebar(current: str) -> None:
    with st.sidebar:
        markup(f'<div class="mark">{asset("logo.svg")}TrestleSort</div>')
        for key, name in SCREENS.items():
            if st.button(name, key=f"nav_{key}", type="primary" if key == current else "secondary", width="stretch"):
                go(key)
        st.html('<div class="who"><b>RV</b><span>Robin Vale<small>Crew coordinator (fictional)</small></span></div>')


def frame(current: str) -> None:
    styles("theme.css")
    sidebar(current)
    with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
        st.title(SCREENS[current], width="content")
        notice()
