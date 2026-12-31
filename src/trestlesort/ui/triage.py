"""Triage: one description in, three suggestions out."""

from __future__ import annotations

import streamlit as st

from trestlesort import contracts as c
from trestlesort.ui import charts, parts, services, state
from trestlesort.ui.shell import frame, markup

LIMIT = 1000  # enhance.js cuts longer text to the same length and says so


def _plain_label(text: str) -> str:
    return "".join(f"\\{ch}" if ch in "\\`*_{}[]()<>#+-.!|$~:" else ch for ch in " ".join(text.split()))


def render() -> None:
    found = services.release()
    frame("triage", fixture=bool(found and found.fixture))
    if found is None:
        parts.waiting()
        return
    left, right = st.columns([5, 7], gap="medium")
    with left, st.container(key="card_input"):
        _input(found)
    with right, st.container(key="answer_area"):
        _result(found)


def _input(found: services.Release) -> None:
    ss = st.session_state
    st.html("<h2>Work order description</h2>")
    with st.container(key="samples", horizontal=True, gap="xsmall"):
        for item in services.demo_inputs(found):
            st.button(_plain_label(item["title"]), key=f"sample_{item['id']}", on_click=state.suggest, args=(found, item["description"]))
    st.text_area(
        "Work order description",
        key="description",
        height=150,
        max_chars=LIMIT,
        label_visibility="collapsed",
        placeholder="For example: a door frame has split at the hinge.",
        persist_state="session",
    )
    with st.container(horizontal=True, vertical_alignment="center", gap="small", key="input_actions"):
        if st.button("Suggest trade", key="suggest", type="primary"):
            state.suggest(found, ss["description"])
        st.button("Clear", key="clear", on_click=state.clear_triage)
        st.html(f'<span class="count">{len(ss["description"]):,} / {LIMIT:,}</span>', width="content")
    st.html('<p class="tip" id="cut" role="status"></p>')
    st.html('<p class="tip">Use made-up examples only. Your text stays in this visit.</p>')


def _result(found: services.Release) -> None:
    ss = st.session_state
    prediction = state.current_result()
    if prediction:
        with st.container(key="result"), st.container(key=f"card_result_{ss['result_count']}"):
            parts.answer(prediction, heading='<h2 class="hide">Suggestion</h2>')
            _rule(found)
        return
    if ss["description"].strip():
        ss["refused"] = False
    with st.container(key="result_empty"), st.container(key="card_empty"):
        if ss["failed"]:
            markup(f"<h2>Suggestion</h2>{parts.flag('That did not work. Try again, or pick an example.')}")
        elif ss["refused"]:
            markup(f"<h2>Suggestion</h2>{parts.flag('Type a description first, or pick an example.')}")
        else:
            st.html('<h2>Suggestion</h2><p class="dim">Pick an example or type a description, then select Suggest trade.</p>')
        markup(charts.idle(parts.names_only("trade")))


def _rule(found: services.Release) -> None:
    review = found.metrics["review"]
    least = c.load_config()["review"]
    with st.expander("How this works"):
        if review["threshold"] is None:
            line = "No score level met the accuracy target, so every order goes to a person."
        else:
            line = f"An order gets a suggestion when its top score is at least {review['threshold']:.2f} and leads the next trade by {review['min_gap']:.2f} or more."
        st.html(f'<p>{line} Text with fewer than {least["min_tokens"]} words, or fewer than {least["min_known_tokens"]} the model knows, always goes to a person.</p><p class="dim">Review order is about paperwork only. It never judges danger.</p>')
