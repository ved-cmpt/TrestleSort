"""Review queue: filter, open an order, label it, export. Session only."""

from __future__ import annotations

import functools
from datetime import UTC, datetime
from typing import Any

import streamlit as st

from trestlesort import contracts as c
from trestlesort.ui import exports, parts, services, state
from trestlesort.ui.shell import frame, markup

PAGE = 10
PRIORITY_RANK = {"expedited": 0, "scheduled": 1, "routine": 2}
STATUS_RANK = {"check": 0, "confirm": 1, "skipped": 2, "reviewed": 3}
VIEW_COLUMNS = (
    "job_id",
    "site",
    "opened_at",
    "description",
    "suggested_trade",
    "suggested_issue",
    "suggested_review_order",
    "top_trade_score",
    "status",
    "review_reasons",
)
Row = dict[str, str]


def view(rows: list[Row]) -> list[Row]:
    """Filtered and sorted rows. The source list is never changed."""
    ss = st.session_state
    kept = [
        r
        for r in rows
        if ss["filter_trade"] in (None, r["trade"])
        and ss["filter_priority"] in (None, r["priority"])
        and ss["filter_status"] in (None, state.status(r))
    ]
    column, forward = ss["sort"]
    keys = {
        "order": lambda r: r["work_order_id"],
        "priority": lambda r: (PRIORITY_RANK.get(r["priority"], 9), not state.flagged(r)),
        "status": lambda r: STATUS_RANK[state.status(r)],
    }
    kept.sort(key=lambda r: r["work_order_id"])
    kept.sort(key=keys[column], reverse=not forward)
    return kept


def view_csv(rows: list[Row]) -> bytes:
    return exports.to_csv(
        (
            {
                "job_id": r["work_order_id"],
                "site": r["site_id"],
                "opened_at": r["opened_at"],
                "description": r["description"],
                "suggested_trade": r["trade"],
                "suggested_issue": r["issue"],
                "suggested_review_order": r["priority"],
                "top_trade_score": r["trade_score"],
                "status": parts.STATUS[state.status(r)][1],
                "review_reasons": r["review_reasons"],
            }
            for r in rows
        ),
        VIEW_COLUMNS,
    )


def reviews_csv() -> bytes:
    return exports.to_csv(state.saved_reviews(), exports.REVIEW_COLUMNS)


def render() -> None:
    found = services.release()
    if found is None:
        frame("queue")
        parts.waiting()
        return
    ss = st.session_state
    rows = services.queue(found)
    shown = view(rows)
    ids = [r["work_order_id"] for r in shown]
    if shown and (ss["order"] is None or (ss["repick"] and ss["order"] not in ids)):
        first = next((r for r in shown if state.status(r) in ("check", "confirm")), shown[0])
        state.open_order(first["work_order_id"], show=False)
    if ss["follow"] and ss["order"] in ids:
        ss["queue_page"] = ids.index(ss["order"]) // PAGE
    ss["repick"] = ss["follow"] = False
    frame("queue", functools.partial(_toolbar, rows, shown), found.fixture)
    if not shown and not _still_open(rows):
        with st.container(key="card_none"):
            markup(parts.flag("No orders match these filters.", "info"))
            st.button("Clear filters", key="clear_filters", type="primary", on_click=_clear_filters)
        return
    with st.container(key="queue_open" if ss["order_open"] else "queue_closed"):
        left, right = st.columns([7, 4], gap="medium")
        with left, st.container(key="queue_list"):
            _list(shown, len(rows))
        with right, st.container(key="queue_detail"):
            _detail(next(r for r in rows if r["work_order_id"] == ss["order"]), shown)


def _still_open(rows: list[Row]) -> bool:
    """A review that was just saved stays on screen even when it leaves the filtered list."""
    ss = st.session_state
    return ss["order"] in ss["reviews"] and any(r["work_order_id"] == ss["order"] for r in rows)


def _filtered() -> None:
    ss = st.session_state
    ss["queue_page"], ss["repick"], ss["order_open"] = 0, True, False


def _clear_filters() -> None:
    for name in state.FILTERS:
        st.session_state[name] = None
    _filtered()


def _toolbar(rows: list[Row], shown: list[Row]) -> None:
    options = {"persist_state": "session", "filter_mode": None, "index": None, "on_change": _filtered}
    with st.container(key="toolbar", horizontal=True, vertical_alignment="bottom", gap="small"):
        trades, priorities = parts.names_only("trade"), parts.names_only("priority")
        st.selectbox("Trade", list(trades), format_func=trades.get, key="filter_trade", placeholder="All trades", help="The suggested trade. Reviews made with this filter on count as “suggested trade seen”.", width=170, **options)
        st.selectbox("Review order", list(priorities), format_func=priorities.get, key="filter_priority", placeholder="Any order", width=170, **options)
        st.selectbox("Status", list(parts.STATUS), format_func=lambda k: parts.STATUS[k][1], key="filter_status", placeholder="Any status", width=170, **options)
        done = state.saved_reviews()
        with st.container(key="toolbar_end", width="content"), st.popover("Export", key="export"):
            stamp = datetime.now(UTC).strftime("%Y%m%d")
            st.download_button(
                f"My reviews ({len(done)})", reviews_csv(), f"trestlesort-synthetic-reviews-{stamp}.csv", "text/csv",
                key="export_reviews", disabled=not done, on_click="ignore", width="stretch", type="primary",
            )
            st.download_button(
                f"This view ({len(shown)})", view_csv(shown), f"trestlesort-synthetic-queue-{stamp}.csv", "text/csv",
                key="export_view", disabled=not shown, on_click="ignore", width="stretch",
            )
            st.html('<p class="tip">CSV, synthetic data. Reviews live only in this visit.</p>' if done else '<p class="tip">CSV, synthetic data. Save a review to export it.</p>')


def _sort_by(column: str) -> None:
    ss = st.session_state
    ss["sort"] = (column, not ss["sort"][1]) if ss["sort"][0] == column else (column, True)
    ss["queue_page"] = 0


def _turn(step: int) -> None:
    st.session_state["queue_page"] += step  # enhance.js scrolls back to the top of the list


def _list(shown: list[Row], total: int) -> None:
    ss = st.session_state
    pages = max(1, -(-len(shown) // PAGE))
    page = ss["queue_page"] = min(max(ss["queue_page"], 0), pages - 1)
    with st.container(key="queue_head", horizontal=True, wrap=False, gap=None):
        for column, name in (("order", "Order"), (None, "Description"), ("priority", "Review order"), ("status", "Status")):
            if column is None:
                st.html(f"<span>{name}</span>")
                continue
            active, forward = ss["sort"][0] == column, ss["sort"][1]
            arrow = (" ↓ *sorted*" if forward else " ↑ *sorted, reversed*") if active else " *sort*"
            st.button(name + arrow, key=f"sort_{column}", type="tertiary", on_click=_sort_by, args=(column,))
    for row in shown[page * PAGE : (page + 1) * PAGE]:
        job, now = row["work_order_id"], state.status(row)
        chosen = job == ss["order"]
        symbol, word = parts.STATUS[now]
        with st.container(key=f"line_{'on' if chosen else 'off'}_{job}", horizontal=True, wrap=False, gap=None):
            st.button(f"{job} *{'open' if chosen else 'open this order'}*", key=f"row_{job}", type="tertiary", on_click=state.open_order, args=(job,))
            st.html(
                f'<div class="line"><span>{parts.esc(parts.clip(row["description"], 150))}</span><span class="when">{parts.names("priority").get(row["priority"], "None")}</span>'
                f'<span class="st {now}"><i aria-hidden="true">{symbol}</i> {word}</span></div>'
            )
    with st.container(key="queue_foot", horizontal=True, wrap=False, vertical_alignment="center", horizontal_alignment="distribute"):
        st.html(f'<span class="tip" role="status">{len(shown)} of {total} orders</span>', width="content")
        if pages > 1:
            with st.container(key="pager", horizontal=True, wrap=False, vertical_alignment="center", width="content", gap="xsmall"):
                st.button("Back", key="page_back", disabled=page == 0, on_click=_turn, args=(-1,))
                st.html(f'<span class="tip">{page + 1} / {pages}</span>', width="content")
                st.button("Next", key="page_next", disabled=page == pages - 1, on_click=_turn, args=(1,))


def _following(job: str, shown: list[Row]) -> str | None:
    """The next order in the current view that still needs a person."""
    ids = [r["work_order_id"] for r in shown]
    start = ids.index(job) + 1 if job in ids else 0
    for r in shown[start:] + shown[:start]:
        if r["work_order_id"] != job and state.status(r) in ("check", "confirm"):
            return r["work_order_id"]
    return None


def _back_to_list() -> None:
    st.session_state["order_open"] = False


def _detail(row: Row, shown: list[Row]) -> None:
    ss = st.session_state
    job = row["work_order_id"]
    review = ss["reviews"].get(job)
    st.button("← Back to the list", key="queue_back", on_click=_back_to_list, type="tertiary")
    opened = datetime.fromisoformat(row["opened_at"])
    following = _following(job, shown)
    done = bool(review and review["status"] == "reviewed" and not ss["editing"])
    with st.container(key="order_head", horizontal=True, vertical_alignment="center", horizontal_alignment="distribute"):
        st.html(f"<h2>{parts.esc(job)}</h2>", width="content")
        if not done:
            st.button("Skip", key="skip", type="tertiary", on_click=state.skip_order, args=(job, following), disabled=following is None)
    st.html(
        f'<p class="tip">Site {parts.esc(row["site_id"].removeprefix("SITE-"))}, opened {opened.day} {opened:%B %Y}</p>'
        f'<p class="order-text">{parts.esc(row["description"])}</p>'
    )
    if done:
        _saved(row, review, following)
    else:
        _form(row)
    if ss["history"]:
        last, _ = ss["history"][-1]
        change = ss["reviews"].get(last)
        with st.container(key="last_change", horizontal=True, vertical_alignment="center", horizontal_alignment="distribute"):
            st.html(f'<span class="tip" role="status">{parts.esc(last)} {"skipped" if change and change["status"] == "skipped" else "saved"}</span>', width="content")
            st.button("Undo", key="undo", on_click=state.undo, type="tertiary")


def _form(row: Row) -> None:
    ss = st.session_state
    job = row["work_order_id"]
    for task, key in (("trade", "review_trade"), ("issue", "review_issue"), ("priority", "review_priority")):
        choices = parts.names(task)
        st.selectbox("Review order" if task == "priority" else task.capitalize(), list(choices), index=None, format_func=choices.get, key=key, placeholder="Choose", filter_mode=None, persist_state="session")
    st.text_area("Comment (optional)", key="review_comment", max_chars=300, height=68, persist_state="session")
    st.html('<p class="tip" id="cut_comment" role="status"></p>')
    if ss["form_error"]:
        markup(parts.flag("Choose all three. Pick Unclear when you cannot tell."))
    with st.container(horizontal=True, gap="small", key="review_actions"):
        st.button("Save review", key="save_review", type="primary", on_click=state.save_review, args=(job,))
        if job not in ss["seen"]:
            st.button("Show suggestion", key="show_suggestion", on_click=state.reveal, args=(job,))
    if job in ss["seen"]:
        _suggestion(row)
    else:
        st.html('<p class="tip">The suggested trade and issue stay hidden until you ask or save. The list already shows the suggested review order.</p>')
    _definitions()


def _reasons(row: Row) -> str:
    codes = [code for code in row["review_reasons"].split("|") if code]
    return " ".join(c.REVIEW_REASONS.get(code, "") for code in codes) or "Clear lead over the next trade."


def _suggestion(row: Row) -> None:
    with st.container(key="suggestion"):
        if "unknown_words" in row["review_reasons"] or not row["trade"]:
            body = "<b>No suggestion</b>"
        else:
            body = f"{parts.trade_tag(row['trade'])}<span>{parts.names('issue')[row['issue']]}, {parts.names('priority')[row['priority']].lower()}</span>"
        st.html(f'<div class="hint"><small>Suggestion</small>{body}<p>{parts.esc(_reasons(row))}</p></div>')


def _saved(row: Row, review: dict[str, Any], following: str | None) -> None:
    job = row["work_order_id"]
    lines = []
    for task, field in (("trade", "trade"), ("issue", "issue"), ("priority", "review_order")):
        names = parts.names(task)
        mine, model = review[field], row[task]
        differs = "" if mine == model else '<small class="differs">Differs</small>'
        lines.append(("Review order" if task == "priority" else task.capitalize(), names[mine], parts.esc(names.get(model, "None")) + differs))
    with st.container(key="saved"):
        markup(parts.flag("Saved in this visit.", "ok"))
        st.html(parts.table(("Label", "You", "Suggested"), lines, "Your review beside the suggestion", raw=(2,)))
        if review["comment"]:
            st.html(f'<p class="comment">{parts.esc(review["comment"])}</p>')
        seen = "Suggested trade seen before saving." if review["trade_suggestion_seen_before_review"] else "Labelled without seeing the suggested trade."
        st.html(f'<p class="tip">{seen}</p>')
        with st.container(horizontal=True, gap="small", key="saved_actions"):
            if following:
                st.button("Next order", key="next_order", type="primary", on_click=state.open_order, args=(following,))
            else:
                st.html('<span class="done">● Nothing left in this view</span>', width="content")
            st.button("Edit", key="edit", on_click=state.edit_review, args=(job,))



def _definitions() -> None:
    tasks = c.load_taxonomy()["tasks"]
    with st.container(key="definitions"), st.expander("What the labels mean"):
        html = ""
        for task in tasks.values():
            html += f"<h3>{task['name']}</h3><dl>" + "".join(f"<dt>{i['name']}</dt><dd>{i['includes']} <span>Not: {i['excludes'][0].lower() + i['excludes'][1:]}</span></dd>" for i in task["labels"]) + "</dl>"
        st.html(f'<div class="defs">{html}<h3>Unclear</h3><p>Use it when the text does not say enough.</p></div>')
