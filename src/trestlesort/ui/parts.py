"""Small HTML pieces used on several screens. All data text goes through ``esc``."""

from __future__ import annotations

import textwrap
import unicodedata
from collections.abc import Iterable, Sequence
from functools import cache

import streamlit as st

from trestlesort import contracts as c
from trestlesort.ui import charts
from trestlesort.ui.shell import markup

STATUS = {
    "check": ("▲", "Needs review"),
    "confirm": ("○", "To confirm"),
    "reviewed": ("●", "Reviewed"),
    "skipped": ("–", "Skipped"),
}


LONG = 12


def esc(text: object) -> str:
    """Any text as plain characters: no HTML, no Markdown, no line breaks, no hidden marks."""
    flat = " ".join(str(text).split())
    return "".join(
        ch if ch.isalnum() or ch == " " else f"&#{ord(ch)};"
        for ch in flat
        if unicodedata.category(ch) not in ("Cc", "Cf", "Cs", "Co", "Cn")
    )


@cache
def names(task: str) -> dict[str, str]:
    return {**c.label_names(task), c.UNCLEAR: "Unclear"}


def names_only(task: str) -> dict[str, str]:
    """Label names without the review-only Unclear."""
    return {k: v for k, v in names(task).items() if k != c.UNCLEAR}


def clip(text: str, width: int) -> str:
    return textwrap.shorten(text, width, placeholder=" …") if len(text) > width else text


def flag(text: str, kind: str = "check") -> str:
    symbol = {"check": "▲", "ok": "●", "info": "○"}[kind]
    return f'<div class="flag {kind}"><span aria-hidden="true">{symbol}</span><span>{text}</span></div>'


def trade_tag(trade: str) -> str:
    return f'<span class="tag" style="--c:var(--{trade}, #635A69)">{names("trade")[trade]}</span>'


def listed(count: int) -> str:
    return f"{count:,} {'order' if count == 1 else 'orders'}." + (" Scroll inside the list to see them all." if count > LONG else "")


def table(head: Sequence[str], rows: Iterable[Sequence[object]], label: str, numbers: Iterable[int] = (), raw: Iterable[int] = (), fit: bool = False) -> str:
    """A plain HTML table inside its own scroll box. ``raw`` columns already hold safe HTML.

    Only a table longer than ``LONG`` rows gets a limited height. enhance.js fades the edge
    of a box that has more to show. ``fit`` lets names and headings wrap in a narrow card.
    """
    rows, right, safe = list(rows), set(numbers), set(raw)
    top = "".join(f'<th scope="col"{" class=num" if i in right else ""}>{esc(h)}</th>' for i, h in enumerate(head))
    body = ""
    for row in rows:
        cells = [str(v) if i in safe else esc(v) for i, v in enumerate(row)]
        body += f'<tr><th scope="row">{cells[0]}</th>' + "".join(
            f"<td{' class=num' if i in right else ''}>{v}</td>" for i, v in enumerate(cells[1:], 1)
        ) + "</tr>"
    kind = "scroll" + (" long" if len(rows) > LONG else "") + (" fit" if fit else "") + (" text" if any(len(str(v)) > 60 for row in rows for v in row) else "")
    return f'<div class="{kind}" tabindex="0" role="region" aria-label="{esc(label)}"><table><thead><tr>{top}</tr></thead><tbody>{body}</tbody></table></div>'


def number(value: float | None, digits: int = 2) -> str:
    return "not measured" if value is None else f"{value:.{digits}f}"


def percent(value: float | None) -> str:
    return "not measured" if value is None else f"{100 * value:.0f}%"


def stats(items: Iterable[tuple[str, str]], label: str) -> str:
    """A row of key numbers: value first, meaning below."""
    cells = "".join(f"<div><dd>{esc(value)}</dd><dt>{esc(meaning)}</dt></div>" for value, meaning in items)
    return f'<dl class="stats" aria-label="{esc(label)}">{cells}</dl>'


def reason_text(prediction: c.Prediction) -> list[str]:
    """Why a person must look, in words."""
    out = []
    for code in prediction.review_reasons:
        if code == "close_call" and len(prediction.trade.scores) > 1:
            first, second = (names("trade")[k].lower() for k, _ in prediction.trade.scores[:2])
            out.append(f"{first} and {second} are too close to call.")
        else:
            text = c.REVIEW_REASONS[code]
            out.append(text[0].lower() + text[1:])
    return out


def answer(prediction: c.Prediction, *, heading: str = "") -> None:
    """The result card: three suggestions, the track diagram and what to do next."""
    trades = names("trade")
    if not prediction.trade.scores or {"unknown_words", "blank"} & set(prediction.review_reasons):
        first = next((code for code in ("blank", "unknown_words") if code in prediction.review_reasons), "low_score")
        why = c.REVIEW_REASONS[first]
        html = (
            '<div class="ans"><div class="big"><small>Suggested trade</small><strong>None</strong></div></div>'
            + charts.idle(names_only("trade"), person=True)
            + flag(f"A person must check this one. {esc(why)}")
        )
        markup(f'<div class="answer" data-review="yes">{heading}{html}</div>')
        return
    lead = prediction.trade.label
    first = "Tentative trade" if prediction.needs_review else "Suggested trade"
    if prediction.needs_review:
        note = flag(f"Check by hand: {esc(' '.join(t if i == 0 else t[0].upper() + t[1:] for i, t in enumerate(reason_text(prediction))))}")
    else:
        note = flag("Clear lead over the next trade. Still confirm it.", "ok")
    unsure = prediction.needs_review  # the warning comes first and the name loses its colour
    shade = "" if unsure else f' style="color:var(--{lead})"'
    html = (
        f'<div class="ans"><div class="big"><small>{first}</small><strong{shade}>{trades[lead]}</strong></div>'
        f"<div><small>Issue</small><strong>{names('issue')[prediction.issue.label]}</strong></div>"
        f"<div><small>Review order</small><strong>{names('priority')[prediction.priority.label]}</strong></div></div>"
        + (note if unsure else "")
        + charts.tracks(prediction.trade.scores, trades)
        + ("" if unsure else note)
        + '<p class="tip">Scores run from 0 to 1. They are not probabilities.</p>'
    )
    markup(f'<div class="answer" data-review="{"yes" if prediction.needs_review else "no"}">{heading}{html}</div>')


def waiting() -> None:
    """Calm state for a missing or damaged release."""
    from trestlesort.ui.shell import WAITING, go

    with st.container(key="waiting"):
        markup(charts.idle(names_only("trade")))
        st.html(f'<h2>{WAITING}</h2><p class="dim">There is no checked model on this site right now. The Method page explains how it is measured.</p>')
        if st.button("Read the method", key="go_method", type="primary"):
            go("method")
