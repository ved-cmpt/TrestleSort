"""Guided demo: six short steps over the real screens."""

from __future__ import annotations

from dataclasses import dataclass

import streamlit as st

from trestlesort.ui import services, state
from trestlesort.ui.shell import go


@dataclass(frozen=True)
class Step:
    screen: str
    title: str
    text: str
    example: str | None = None


STEPS = (
    Step("triage", "A clear order", "One trade is well ahead, so the order gets a suggestion.", "clear"),
    Step("triage", "A close call", "Two trades score almost the same, so a person has to look.", "close"),
    Step("triage", "Unfamiliar wording", "The model has not seen these words. It suggests nothing.", "unknown"),
    Step("queue", "Correct one yourself", "Choose the three labels, then save. The suggestion stays hidden until you ask."),
    Step("queue", "Export your work", "Open Export to download your reviews. Nothing is kept after your visit."),
    Step("models", "Check the benchmark", "Every score comes from orders the model never saw in training."),
)


def start() -> None:
    _open(0)


def _open(step: int) -> None:
    ss = st.session_state
    ss["tour_step"], ss["menu_open"] = step, False
    here = STEPS[step]
    found = services.release()
    if found and here.example:
        example = services.demo(found, here.example) or services.demo(found, "unsure")
        if example:
            state.suggest(found, example[0]["description"])
    if found and here.screen == "queue" and step == 3:
        rows = services.queue(found)
        first = next((r for r in rows if state.status(r) == "check"), rows[0] if rows else None)
        for name in state.FILTERS:
            ss[name] = None
        state.open_order(first["work_order_id"] if first else None)
    if step == 4:
        ss["order_open"] = False
    go(here.screen)


def bar() -> None:
    ss = st.session_state
    step = ss["tour_step"]
    if step is None:
        return
    here, last = STEPS[step], len(STEPS) - 1
    with st.container(key="tour", horizontal=True, vertical_alignment="center", horizontal_alignment="distribute"):
        st.html(
            f'<div role="status"><small>Guided demo, step {step + 1} of {len(STEPS)}</small><b>{here.title}</b><span>{here.text}</span></div>',
        )
        with st.container(key="tour_buttons", horizontal=True, wrap=False, width="content"):
            back = st.button("Back", key="tour_back", disabled=step == 0)
            forward = st.button("Finish" if step == last else "Next", key="tour_next", type="primary")
            leave = st.button("Leave", key="tour_leave")
    if back:
        _open(step - 1)
    if leave or (forward and step == last):
        ss["tour_step"] = None
        st.rerun()
    if forward:
        _open(step + 1)
