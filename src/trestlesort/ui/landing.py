"""Landing page. Shows no sidebar and no number that was not measured."""

from __future__ import annotations

import streamlit as st

from trestlesort.ui.shell import WAITING, asset, go, markup, notice, styles

SOURCE = "https://github.com/ved-cmpt/TrestleSort"


def render() -> None:
    styles("theme.css", "landing.css")
    with st.container(key="hero"):
        with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
            markup(f'<div class="mark">{asset("logo.svg")}TrestleSort</div>', width="content")
            if st.button("Open app", key="open_app"):
                go("triage")
        st.html('<h1 class="hero-title">Which trade should review this work order?</h1>')
        st.html('<p class="hero-sub">Paste a short description. TrestleSort suggests a trade, and sends the unclear ones to a person.</p>')
        with st.container(horizontal=True):
            if st.button("Try a work order", key="try_order"):
                go("triage")
            if st.button("View benchmark", key="view_benchmark"):
                go("models")
        notice()
        markup(asset("yard-wide.svg") + asset("yard-phone.svg"))
    st.html(
        f'<section class="facts"><div><b class="wait">{WAITING}</b><span>synthetic work orders</span></div>'
        "<div><b>5</b><span>trades</span></div>"
        f'<div><b class="wait">{WAITING}</b><span>macro F1 on held-out orders</span></div></section>'
        '<section class="feat"><div><h2>One description, three suggestions</h2>'
        "<p>Trade, type of issue and review order, with the next-best trades beside them.</p></div>"
        f'<div class="card">{WAITING}</div></section>'
        '<section class="feat alt"><div><h2>Close calls go to a person</h2>'
        "<p>When two trades score almost the same, TrestleSort says so and asks for a review.</p></div>"
        f'<div class="card">{WAITING}</div></section>'
    )
    with st.container(key="end"):
        st.html('<h2 class="end-title">See where your work order goes</h2>')
        if st.button("Try a work order", key="try_order_end"):
            go("triage")
    st.html(
        '<div class="foot"><span>TrestleSort · Synthetic demonstration</span>'
        f'<span><a href="{SOURCE}" target="_blank" rel="noopener">Source code</a></span></div>'
    )
