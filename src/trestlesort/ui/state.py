"""Everything a visitor does. It lives in st.session_state and nowhere else."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import streamlit as st

from trestlesort import contracts as c

log = logging.getLogger("trestlesort.ui")

FORM = {"review_trade": None, "review_issue": None, "review_priority": None, "review_comment": ""}
TYPED = ("description", "review_comment")
LATE = 5.0  # seconds after a reset in which the fields are told again to be empty
FILTERS = {"filter_trade": None, "filter_priority": None, "filter_status": None}
DEFAULTS: dict[str, Callable[[], Any]] = {
    # triage
    "description": str,
    "result": lambda: None,  # (text, Prediction) of the last suggestion
    "result_count": int,
    "refused": bool,
    "failed": bool,
    # queue
    **{name: (lambda value=value: value) for name, value in {**FILTERS, **FORM}.items()},
    "sort": lambda: ("priority", True),
    "queue_page": int,
    "order": lambda: None,
    "follow": bool,  # turn the list to the page with the open order
    "order_open": bool,  # phones show either the list or one order
    "repick": bool,
    "editing": bool,
    "form_error": bool,
    "reviews": dict,  # job id -> review
    "history": list,  # (job id, the review it replaced)
    "seen": set,  # job ids whose suggestion was shown
    # data and models
    "data_unit": lambda: "rows",
    "model_task": lambda: "trade",
    "matrix_view": lambda: "count",
    "matrix_cell": lambda: None,
    # frame
    "tour_step": lambda: None,
    "say": lambda: None,  # one short message for the next finished run
    "menu_open": bool,
    "last_screen": lambda: None,
    "wiped": lambda: None,  # (time limit, typed text) from just before a reset
}


def prepare() -> None:
    for name, make in DEFAULTS.items():
        if name not in st.session_state:
            st.session_state[name] = make()
    _empty_again()


def _empty_again() -> None:
    """A quick click after Reset interrupts the run that empties the boxes, so say it again.

    Setting an empty value once more is what tells the browser. New text is left alone.
    """
    ss = st.session_state
    if ss["wiped"] is None:
        return
    until, old = ss["wiped"]
    if time.monotonic() > until:
        ss["wiped"] = None
        return
    for name, text in old.items():
        if ss[name] in ("", text):
            ss[name] = ""


def reset() -> None:
    """Set every value back. Setting, not deleting, also clears the fields on screen."""
    typed = {name: st.session_state[name] for name in TYPED if st.session_state[name]}
    for name in list(st.session_state):
        if name not in DEFAULTS and name not in ("pages", "reset"):  # the click itself must survive
            del st.session_state[name]
    for name, make in DEFAULTS.items():
        st.session_state[name] = make()
    st.session_state["wiped"] = (time.monotonic() + LATE, typed) if typed else None
    st.session_state["say"] = "Your session is empty again."


# Triage


def suggest(found: Any, text: str) -> None:
    """Ask the model. Blank text is refused, and a failure ends in a message, not a crash."""
    ss = st.session_state
    ss["wiped"] = None  # from here on the text is wanted
    if ss["description"] != text:
        ss["description"] = text
    ss["refused"], ss["failed"], ss["result"] = not text.strip(), False, None
    ss["result_count"] += 1
    if ss["refused"]:
        return
    try:
        ss["result"] = (text, found.predict(text))
    except Exception as error:  # the text itself is never logged
        log.error("Prediction failed (%s)", type(error).__name__)
        ss["failed"] = True


def clear_triage() -> None:
    for name in ("description", "result", "refused", "failed"):
        st.session_state[name] = DEFAULTS[name]()


def current_result() -> c.Prediction | None:
    """The last suggestion, unless the text has changed since."""
    result = st.session_state["result"]
    if result and result[0] != st.session_state["description"]:
        st.session_state["result"] = result = None
    return result[1] if result else None


# Review queue


def flagged(row: dict[str, str]) -> bool:
    return row["needs_review"].strip().lower() in ("true", "1")


def status(row: dict[str, str]) -> str:
    review = st.session_state["reviews"].get(row["work_order_id"])
    if review:
        return review["status"]
    return "check" if flagged(row) else "confirm"


def open_order(job: str | None, show: bool = True) -> None:
    ss = st.session_state
    ss["order"], ss["order_open"], ss["follow"], ss["editing"], ss["form_error"] = job, show, True, False, False
    for name, value in FORM.items():
        ss[name] = value


def _record(job: str, review: dict[str, Any] | None) -> None:
    ss = st.session_state
    ss["history"].append((job, ss["reviews"].get(job)))
    ss["reviews"][job] = review


def save_review(job: str) -> bool:
    ss = st.session_state
    if not all(ss[name] for name in ("review_trade", "review_issue", "review_priority")):
        ss["form_error"] = True
        return False
    # Filtering by trade already gives the suggested trade away.
    seen = job in ss["seen"] or ss["filter_trade"] is not None
    _record(
        job,
        {
            "status": "reviewed",
            "job_id": job,
            "trade": ss["review_trade"],
            "issue": ss["review_issue"],
            "review_order": ss["review_priority"],
            "label_source": c.REVIEW_LABEL_SOURCE,
            "reviewed_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "comment": ss["review_comment"].strip(),
            "trade_suggestion_seen_before_review": seen,
        },
    )
    ss["seen"].add(job)  # the saved view compares the review with the suggestion
    ss["editing"] = ss["form_error"] = False
    return True


def edit_review(job: str) -> None:
    ss = st.session_state
    review = ss["reviews"][job]
    ss["editing"] = True
    ss["review_trade"], ss["review_issue"] = review["trade"], review["issue"]
    ss["review_priority"], ss["review_comment"] = review["review_order"], review["comment"]


def skip_order(job: str, following: str | None) -> None:
    _record(job, {"status": "skipped", "job_id": job})
    open_order(following or job)


def undo() -> None:
    ss = st.session_state
    job, before = ss["history"].pop()
    if before is None:
        ss["reviews"].pop(job, None)
    else:
        ss["reviews"][job] = before
    open_order(job)


def reveal(job: str) -> None:
    st.session_state["seen"].add(job)


def saved_reviews() -> list[dict[str, Any]]:
    return [r for r in st.session_state["reviews"].values() if r["status"] == "reviewed"]
