"""Guided demo: six short steps over the real screens."""

from __future__ import annotations

from dataclasses import dataclass

import streamlit as st

from trestlesort.ui import queue, services, state
from trestlesort.ui.shell import go


@dataclass(frozen=True)
class Step:
    screen: str
    title: str
    text: str
    example: str | None = None


UNKNOWN = "Zorbit quantiser flummoxed again"
STEPS = (
    Step("triage", "A clear order", "One trade is well ahead, so the order gets a suggestion.", "clear"),
    Step("triage", "A close call", "Two trades score almost the same, so a person has to look.", "close"),
    Step("triage", "Unknown words", "The model knows almost none of these words, so it suggests nothing.", "unknown"),
    Step("queue", "Correct one yourself", "Choose the three labels, then save. The suggestion stays hidden until you ask."),
    Step("queue", "Export your work", "Open Export to download your reviews. Nothing is kept after your visit."),
    Step("models", "Check the benchmark", "Every score comes from orders the model never saw in training."),
)


def start() -> None:
    _open(0)


def _example(found: services.Release, kind: str) -> str | None:
    """A text that the model really treats that way."""
    if kind == "unknown":
        return UNKNOWN
    example = services.demo(found, kind) or services.demo(found, "unsure")
    return example[0]["description"] if example else None


def _told(step: Step) -> tuple[str, str]:
    """Title and text of a step. It never claims more than the result on screen shows."""
    prediction = state.current_result()
    if step.example == "close" and prediction and "close_call" not in prediction.review_reasons:
        return "A weak score", "No trade scores high enough, so a person has to look."
    return step.title, step.text


def _open(step: int) -> None:
    ss = st.session_state
    ss["tour_step"], ss["menu_open"] = step, False
    here = STEPS[step]
    found = services.release()
    if found and here.example:
        example = _example(found, here.example)
        if example:
            state.suggest(found, example)
    if found and here.screen == "queue" and step == 3:
        for name in state.FILTERS:
            ss[name] = None
        rows = queue.view(services.queue(found))
        first = next((r for r in rows if state.status(r) == "check"), rows[0] if rows else None)
        state.open_order(first["work_order_id"] if first else None)
    if step == 4:
        ss["order_open"] = False
    go(here.screen)


def bar(current: str) -> None:
    ss = st.session_state
    step = ss["tour_step"]
    if step is not None and STEPS[step].screen != current:  # the visitor went elsewhere
        ss["tour_step"] = step = None
    if step is None:
        return
    last = len(STEPS) - 1
    title, text = _told(STEPS[step])
    with st.container(key="tour", horizontal=True, vertical_alignment="center", horizontal_alignment="distribute"):
        st.html(
            f'<div role="status"><small>Guided demo, step {step + 1} of {len(STEPS)}</small><b>{title}</b><span>{text}</span></div>',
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
