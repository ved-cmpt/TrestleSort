"""Frame shared by every screen: styles, sidebar, page heading and guided demo bar.

``around`` runs in app.py, outside the page. Streamlit keeps those parts on screen while it
changes the page, so the styles and the sidebar never disappear.

Stable names for browser tests. Streamlit turns each one into the class ``st-key-<name>``.

Landing        hero, open_app, nav_benchmark, nav_method_top, try_order, view_benchmark,
               shot_triage, shot_review, end, try_order_end, foot
Sidebar        side, brand, menu, side_body (side_body_open while the phone menu is open),
               nav_now (around the current link), nav_triage, nav_queue, nav_data, nav_models, nav_method, guided_demo, reset
Guided demo    tour, tour_back, tour_next, tour_leave
Triage         sample_<demo id>, description, suggest, clear, result (empty: result_empty)
Review queue   filter_trade, filter_priority, filter_status, clear_filters, export,
               export_reviews, export_view, queue_list, sort_order, sort_priority, sort_status,
               row_<work order id>, page_back, page_next, queue_detail, queue_back,
               review_trade, review_issue, review_priority, review_comment, save_review,
               show_suggestion, skip, suggestion, saved, edit, undo, next_order, definitions
Data           data_unit, download_data
Models         model_task, download_metrics, matrix_view, matrix, cell_<true>_<predicted>,
               matrix_orders, go_harder
Any screen     waiting and go_method (no release), fixture_mark (test fixture)

Real screenshots: put triage.png and review.png in static/shots/ and the landing page
shows them instead of the live cards.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import cache
from pathlib import Path
from urllib.parse import quote

import streamlit as st

from trestlesort.ui import state

ASSETS = Path(__file__).with_name("assets")
NOTICE = "Synthetic demonstration · Review all suggestions"
WAITING = "Results appear after the first evaluation"
SOURCE = "https://github.com/ved-cmpt/TrestleSort"
SCREENS = {"triage": "Triage", "queue": "Review queue", "data": "Data", "models": "Models", "method": "Method"}


@cache
def asset(name: str) -> str:
    return (ASSETS / name).read_text(encoding="utf-8")


@cache
def _css() -> str:
    logo = quote(asset("logo.svg").replace("currentColor", "#fff"))
    return "<style>" + (asset("theme.css") + asset("landing.css")).replace("LOGO_URL", f"data:image/svg+xml,{logo}") + "</style>"


def styles() -> None:
    """All styles, always the first element. st.html would lose them on every page change."""
    with st.container(key="styles"):
        st.markdown(_css(), unsafe_allow_html=True)


@contextmanager
def around(current: str) -> Iterator[None]:
    """The parts that stay while the page inside changes."""
    from trestlesort.ui import tour

    styles()
    enhance()
    if current in SCREENS:
        sidebar(current)
    with st.container(key="tour_slot"):
        tour.bar(current)
    yield
    if st.session_state["say"]:
        st.toast(st.session_state["say"])
        st.session_state["say"] = None


def markup(html: str, **kwargs: object) -> None:
    """Show trusted HTML that contains SVG. st.html removes SVG, st.markdown keeps it.

    Anything from a visitor or a data file must go through ``parts.esc`` first.
    """
    st.markdown("".join(line.strip() + " " for line in html.splitlines()), unsafe_allow_html=True, **kwargs)


def enhance() -> None:
    """Fixed script: names the landmarks and hides a result while its text is being changed."""
    with st.container(key="enhance"):
        st.html(f"<script>{asset('enhance.js')}</script>", unsafe_allow_javascript=True)


def notice(fixture: bool = False) -> None:
    mark = '<span class="fixture st-key-fixture_mark">Test fixture</span>' if fixture else ""
    st.html(f'<div class="notes">{mark}<span class="note"><i></i>{NOTICE}</span></div>', width="content")


def go(screen: str) -> None:
    st.switch_page(st.session_state["pages"][screen])


def link(screen: str, label: str, key: str) -> None:
    with st.container(key=key, width="content" if not key.startswith("nav_") or key.endswith(("_top", "_benchmark")) else "stretch"):
        st.page_link(st.session_state["pages"][screen], label=label)


def _toggle_menu() -> None:
    st.session_state["menu_open"] = not st.session_state["menu_open"]


def sidebar(current: str) -> None:
    from trestlesort.ui import tour

    ss = st.session_state
    if ss["last_screen"] != current:
        ss["last_screen"], ss["menu_open"] = current, False
    with st.container(key="side"):
        with st.container(key="side_head", horizontal=True, wrap=False, horizontal_alignment="distribute", vertical_alignment="center"):
            link("home", "TrestleSort", "brand")
            st.button("Close menu" if ss["menu_open"] else "Menu", key="menu", on_click=_toggle_menu)
        with st.container(key="side_body_open" if ss["menu_open"] else "side_body"):
            with st.container(key="nav"):
                for key, name in SCREENS.items():
                    if key == current:
                        with st.container(key="nav_now"):
                            link(key, name, f"nav_{key}")
                    else:
                        link(key, name, f"nav_{key}")
            with st.container(key="side_foot"):
                if st.button("Guided demo", key="guided_demo", width="stretch"):
                    tour.start()
                if st.button("Reset my session", key="reset", width="stretch", on_click=state.reset):
                    go("triage")
                st.html('<div class="who"><b aria-hidden="true">RV</b><span>Robin Vale<small>Crew coordinator (fictional)</small></span></div>')


def frame(current: str, toolbar: Callable[[], None] | None = None, fixture: bool = False) -> None:
    """Page heading, notice and the controls of one screen."""
    with st.container(key="head", horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
        st.title(SCREENS[current], width="content")
        notice(fixture)
    if toolbar:
        toolbar()
