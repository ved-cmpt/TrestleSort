"""Landing page. No sidebar, and no number that was not measured."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from trestlesort import contracts as c
from trestlesort.ui import charts, parts, services
from trestlesort.ui.shell import SOURCE, WAITING, asset, go, link, markup, notice

SHOTS = Path(__file__).resolve().parents[3] / "static" / "shots"


def render() -> None:
    found = services.release()
    clear = services.demo(found, "clear") if found else None
    with st.container(key="hero"):
        with st.container(key="top", horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
            markup(f'<div class="mark">{asset("logo.svg")}TrestleSort</div>', width="content")
            with st.container(key="top_links", horizontal=True, vertical_alignment="center", width="content", wrap=False):
                link("models", "Benchmark", "nav_benchmark")
                link("method", "Method", "nav_method_top")
                if st.button("Open app", key="open_app"):
                    go("triage")
        st.html(
            '<h1 class="hero-title">Which trade should review this work order?</h1>'
            '<p class="hero-sub">Paste a short description. TrestleSort suggests a trade, and sends the unclear ones to a person.</p>'
        )
        with st.container(key="cta", horizontal=True):
            if st.button("Try a work order", key="try_order"):
                go("triage")
            if st.button("View benchmark", key="view_benchmark"):
                go("models")
        notice(bool(found and found.fixture))
        if clear:
            markup(charts.yard(parts.names_only("trade"), clear[0]["description"], clear[1].trade.label))
        else:
            markup(charts.yard(parts.names_only("trade")))
    _facts(found)
    _section(
        "shot_triage",
        "One description, three suggestions",
        "Trade, type of issue and review order, with the next-best trades beside them.",
        "triage.png",
        "The Triage screen with a suggested trade, issue and review order",
        clear[1] if clear else None,
    )
    close = services.demo(found, "close") if found else None
    weak = services.demo(found, "unsure") if found and not close else None
    unsure = close or weak
    _section(
        "shot_review",
        *(
            ("Close calls go to a person", "When two trades score almost the same, TrestleSort says so and asks for a review.")
            if close or not weak
            else ("Weak scores go to a person", "When no trade scores high enough, TrestleSort says so and asks for a review.")
        ),
        "review.png",
        "The Review queue screen with one order open for a person to label",
        unsure[1] if unsure else None,
        flip=True,
    )
    with st.container(key="end"):
        st.html('<h2 class="end-title">See where your work order goes</h2>')
        if st.button("Try a work order", key="try_order_end"):
            go("triage")
    with st.container(key="foot", horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
        st.html("<span>TrestleSort · Synthetic demonstration</span>", width="content")
        with st.container(key="foot_links", horizontal=True, width="content", vertical_alignment="center"):
            link("method", "Method", "foot_method")
            st.html(f'<a href="{SOURCE}" target="_blank" rel="noopener">Source code</a>', width="content")


def _facts(found: services.Release | None) -> None:
    if found:
        task = found.metrics["tasks"]["trade"]
        test = task["test"][task["selected"]]
        facts = (
            (f"{found.metrics['counts']['rows']:,}", "synthetic work orders"),
            (f"{test['macro_f1']:.2f}", f"macro F1 for trade on {test['rows']:,} held-out orders"),
            (parts.percent(found.metrics["review"]["test"]["review_share"]), "of those orders went to a person"),
        )
    else:
        facts = tuple((WAITING, text) for text in ("synthetic work orders", "macro F1 on held-out orders", "of held-out orders went to a person"))
    wait = "" if found else ' class="wait"'
    st.html('<div class="facts">' + "".join(f"<div><b{wait}>{value}</b><span>{text}</span></div>" for value, text in facts) + "</div>")


def _section(key: str, title: str, text: str, shot: str, alt: str, prediction: c.Prediction | None, flip: bool = False) -> None:
    with st.container(key=key), st.container(key=f"{key}_{'flip' if flip else 'row'}", horizontal=True, vertical_alignment="center", gap="large"):
        with st.container(key=f"{key}_text"):
            st.html(f"<h2>{title}</h2><p>{text}</p>")
        with st.container(key=f"{key}_view"):
            if (SHOTS / shot).is_file():
                st.html(f'<img class="shot" src="app/static/shots/{shot}" alt="{alt}" loading="lazy">')
            elif prediction:
                with st.container(key=f"card_{key}"):
                    parts.answer(prediction)
            else:
                with st.container(key=f"card_{key}"):
                    markup(charts.idle(parts.names_only("trade")) + f'<p class="dim">{WAITING}</p>')
