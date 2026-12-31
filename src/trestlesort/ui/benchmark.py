"""Models: development comparison, held-out result, review rule and mistakes."""

from __future__ import annotations

from functools import partial
from typing import Any

import streamlit as st

from trestlesort import contracts as c
from trestlesort.ui import charts, exports, parts, services, state
from trestlesort.ui.shell import frame, go, markup

TARGETS = {"trade": "Trade", "issue": "Issue", "priority": "Review order"}
VIEWS = {"count": "Orders", "share": "Share of row"}


def render() -> None:
    found = services.release()
    if found is None:
        frame("models")
        parts.waiting()
        return
    frame("models", partial(_toolbar, found), found.fixture)
    task = st.session_state["model_task"] or "trade"
    info = found.metrics["tasks"][task]
    chosen, base = info["test"][info["selected"]], info["test"][info["baseline"]]
    _headline(task, info, chosen, base)
    left, right = st.columns([5, 7], gap="medium")
    with left, st.container(key="card_folds"):
        _folds(info)
    with left, st.container(key="card_rule"):
        _rule(found.metrics["review"], task)
    with right, st.container(key="card_matrix"):
        _matrix(found, task, info, chosen)
    with right, st.container(key="card_classes_scores"):
        _per_class(task, info, chosen, base)
    with st.container(key="card_studies"):
        _studies(services.read_json(found, c.STUDIES), task, info)
    with st.container(key="card_errors"):
        _errors(found, task)


def _toolbar(found: services.Release) -> None:
    with st.container(key="toolbar", horizontal=True, vertical_alignment="bottom", horizontal_alignment="distribute"):
        st.segmented_control("Target", list(TARGETS), format_func=TARGETS.get, key="model_task", required=True, persist_state="session", on_change=_forget_cell)
        st.download_button(
            "Download metrics", exports.to_csv(exports.metric_rows(found.metrics), exports.METRIC_COLUMNS), "trestlesort-synthetic-metrics.csv", "text/csv",
            key="download_metrics", on_click="ignore",
        )


def _forget_cell() -> None:
    st.session_state["matrix_cell"] = None


def sentence(task: str, info: dict[str, Any], chosen: dict[str, Any], base: dict[str, Any]) -> str:
    """One plain sentence, worked out from the numbers."""
    names = parts.names(task)
    right = round(chosen["accuracy"] * chosen["rows"])
    base_right = round(base["accuracy"] * base["rows"])
    text = f"The selected model got {right:,} of {chosen['rows']:,} held-out orders right. Always answering with the most common label gets {base_right:,}."
    slips = [
        (n, names[a], names[b])
        for a, row in zip(info["labels"], chosen["confusion"], strict=True)
        for b, n in zip(info["labels"], row, strict=True)
        if a != b and n
    ]
    if slips:
        most = max(n for n, _, _ in slips)
        top = [f"{a.lower()} read as {b.lower()}" for n, a, b in slips if n == most]
        count = f"{most:,} {'order' if most == 1 else 'orders'}"
        if len(top) == 1:
            text += f" The most common mix-up is {top[0]} ({count})."
        elif len(top) <= 3:
            text += f" The most common mix-ups are {', '.join(top[:-1])} and {top[-1]} ({count} each)."
        else:
            text += f" {len(top)} mix-ups are equally common ({count} each)."
    else:
        text += " It made no mistakes here, which says as much about made-up text as about the model."
    return text


def _headline(task: str, info: dict[str, Any], chosen: dict[str, Any], base: dict[str, Any]) -> None:
    span = chosen["interval"]
    scale = f", {span['level']:.0%} range {span['low']:.2f}–{span['high']:.2f}" if span["low"] is not None else ""
    name = next(m["name"] for m in info["candidates"] if m["id"] == info["selected"])
    with st.container(key="headline"):
        st.html(
            f'<div class="headline"><p class="lead">{parts.esc(sentence(task, info, chosen, base))}</p>'
            + parts.stats(
                (
                    (f"{chosen['macro_f1']:.2f}", f"macro F1, selected model{scale}"),
                    (f"{base['macro_f1']:.2f}", "macro F1, most-frequent baseline"),
                    (parts.percent(chosen["accuracy"]), f"accuracy, {parts.percent(base['accuracy'])} for the baseline"),
                    (f"{chosen['rows']:,}", f"held-out orders from {chosen['families']:,} families"),
                ),
                "Held-out result",
            )
            + f'<p class="tip">Selected: {parts.esc(name)}.</p></div>'
        )


def _folds(info: dict[str, Any]) -> None:
    rows, listed = [], []
    for m in sorted(info["candidates"], key=lambda m: -m["mean"]["macro_f1"]):
        scores = [f["macro_f1"] for f in m["folds"]]
        name, _, note = m["name"].partition(", ")
        kind = "selected" if m["id"] == info["selected"] else "baseline" if m["id"] == info["baseline"] else "other"
        rows.append({"name": parts.esc(name), "note": parts.esc(note or "always the same answer"), "low": min(scores), "mean": m["mean"]["macro_f1"], "high": max(scores), "kind": kind})
        listed.append((m["name"], *(parts.number(m["mean"][k], 3) for k in ("macro_f1", "weighted_f1", "accuracy")), parts.number(m["std"]["macro_f1"], 3)))
    st.html(
        "<h2>Macro F1 across four development folds</h2>"
        + charts.dots(rows, "Macro F1 for each model")
        + f'<p class="tip">Dot: mean. Bar: lowest to highest fold. {charts.scale_note(rows)}</p>'
    )
    with st.expander("Table view"):
        st.html(parts.table(("Model", "Macro F1", "Weighted F1", "Accuracy", "Spread"), listed, "Development scores", numbers=range(1, 5), fit=True))
        st.html(f'<p class="tip">Spread: standard deviation of macro F1 over the folds.</p><p class="dim">{parts.esc(info["selection_rule"])}</p>')


def _pick(task: str, true: str, predicted: str) -> None:
    ss = st.session_state
    cell = (task, true, predicted)
    ss["matrix_cell"] = None if ss["matrix_cell"] == cell else cell


def _matrix(found: services.Release, task: str, info: dict[str, Any], chosen: dict[str, Any]) -> None:
    ss = st.session_state
    names, order, grid = parts.names(task), info["labels"], chosen["confusion"]
    noun = {"trade": "trades", "issue": "issues", "priority": "review orders"}[task]
    with st.container(key="matrix_top", horizontal=True, vertical_alignment="center", horizontal_alignment="distribute"):
        st.html(f"<h2>Where {noun} get mixed up, held-out orders</h2>", width="content")
        st.segmented_control("Show", list(VIEWS), format_func=VIEWS.get, key="matrix_view", required=True, label_visibility="collapsed", persist_state="session")
    share = (ss["matrix_view"] or "count") == "share"
    rules = ""
    with st.container(key="matrix"):
        with st.container(key="matrix_head", horizontal=True, wrap=False, gap=None):
            st.html("<span><small>True</small></span>" + "".join(f"<span><small>Predicted</small>{names[k]}</span>" for k in order))
        for true, row in zip(order, grid, strict=True):
            total = sum(row)
            with st.container(key=f"matrix_row_{true}", horizontal=True, wrap=False, gap=None):
                st.html(f"<b>{names[true]}</b>", width="content")
                for predicted, n in zip(order, row, strict=True):
                    part = n / total if total else 0.0
                    shade = charts.mix("#A3195B", 0.06 + 0.94 * part if n else 0.02)
                    on = ss["matrix_cell"] == (task, true, predicted)
                    ring = "box-shadow:inset 0 0 0 3px #231A28!important;" if on else ""
                    rules += f".st-key-cell_{true}_{predicted} button{{background:{shade}!important;color:{charts.ink_on(shade)}!important;{ring}}}"
                    text = (f"{100 * part:.0f}%" if total else "–") if share else f"{n:,}"
                    says = f"{names[true].lower()} read as {names[predicted].lower()}" + (", listed below" if on else "")
                    st.button(f"{text} *{says}*", key=f"cell_{true}_{predicted}", disabled=not n, on_click=_pick, args=(task, true, predicted), width="stretch")
    st.html(f"<style>{rules}</style>")
    cell = ss["matrix_cell"]
    if not cell or cell[0] != task:
        st.html('<p class="tip">Rows are the true label, columns the prediction. Select a cell to list its orders.</p>')
        return
    _, true, predicted = cell
    texts = {r["work_order_id"]: r["description"] for r in services.work_orders(found)}
    behind = [
        r for r in services.read_rows(found, c.test_file(task))
        if r["candidate"] == info["selected"] and (r["true_label"], r["predicted_label"]) == (true, predicted)
    ]
    with st.container(key="matrix_orders"):
        st.html(
            f"<h3>{names[true]} read as {names[predicted].lower()}</h3>"
            + parts.table(("Order", "Description", "Score"), [(r["work_order_id"], texts.get(r["work_order_id"], ""), f"{float(r[f'score_{predicted}']):.2f}") for r in behind], "Orders behind this cell", numbers=(2,))
            + f'<p class="tip">{parts.listed(len(behind))}</p>'
        )


def _rule(review: dict[str, Any], task: str) -> None:
    held = review["test"]
    limit = "none qualified" if review["threshold"] is None else f"{review['threshold']:.2f}"
    st.html(
        "<h2>When a person takes over</h2>"
        + parts.stats(
            (
                (parts.percent(held["review_share"]), "sent to a person"),
                (parts.percent(held["coverage"]), f"got a suggestion, {held['accepted']:,} of {held['rows']:,}"),
                (parts.percent(held["accuracy_accepted"]), "of those suggestions were right"),
            ),
            "Review rule on held-out orders",
        )
        + f'<p class="tip">Held-out orders. The rule reads the trade score{"" if task == "trade" else ", whatever target you look at"}. Score limit: {limit}. Lead needed: {review["min_gap"]:.2f}.</p>'
    )
    with st.expander("How the limit was chosen"):
        st.html(f"<p>From development folds only: the limit that keeps the most suggestions with at least {review['target_accuracy']:.0%} right and {review['min_accepted']} or more accepted.</p>")
        if review["sweep"]:
            rows = [(f"{s['threshold']:.2f}", f"{s['accepted']:,}", parts.percent(s["coverage"]), parts.percent(s["accuracy"]), "Yes" if s["qualifies"] else "No") for s in review["sweep"]]
            st.html(parts.table(("Limit", "Accepted", "Coverage", "Right", "Qualifies"), rows, "Every limit tried", numbers=range(1, 4), fit=True))
        dev = review["development"]
        st.html(f'<p class="dim">Development: {parts.percent(dev["coverage"])} got a suggestion, {parts.percent(dev["accuracy_accepted"])} of those were right.</p>')


def _per_class(task: str, info: dict[str, Any], chosen: dict[str, Any], base: dict[str, Any]) -> None:
    names = parts.names(task)
    before = {p["label"]: p["f1"] for p in base["per_class"]}
    rows = [(names[p["label"]], *(parts.number(p[k]) for k in ("precision", "recall", "f1")), parts.number(before[p["label"]]), f"{p['support']:,}") for p in chosen["per_class"]]
    st.html(
        f"<h2>Each {TARGETS[task].lower()} on its own</h2>"
        + parts.table((TARGETS[task], "Precision", "Recall", "F1", "Baseline F1", "Orders"), rows, "Held-out scores per label", numbers=range(1, 6), fit=True)
        + '<p class="tip">Held-out orders. Orders is the number of true examples.</p>'
    )


def _studies(studies: dict[str, Any], task: str, info: dict[str, Any]) -> None:
    left, right = st.columns(2, gap="large")
    with left:
        pair = studies["word_vs_char"].get(task, {})
        rows = [
            {
                "name": {"word": "Words and word pairs", "char": "Letter groups"}[kind],
                "note": parts.esc(next((m["name"].partition(", ")[0] for m in info["candidates"] if m["id"] == item["candidate"]), item["candidate"])),
                "low": max(0.0, item["macro_f1_mean"] - item["macro_f1_std"]),
                "mean": item["macro_f1_mean"],
                "high": min(1.0, item["macro_f1_mean"] + item["macro_f1_std"]),
                "kind": "other",
            }
            for kind, item in pair.items()
        ]
        st.html("<h2>Words or letter groups?</h2>" + charts.dots(rows, "Macro F1 with words and with letter groups") + f'<p class="tip">Best model of each kind on development folds. Bar: one standard deviation each way. {charts.scale_note(rows)}</p>')
    with right:
        points = studies["learning_curve"]["points"]
        said = ", ".join(f"{p['families']} families {p['macro_f1_mean']:.2f}" for p in points)
        st.html("<h2>Would more data help?</h2>")
        if len(points) > 1:
            markup(charts.curve(points, f"Macro F1 for trade by number of development families: {said}"))
            st.html('<p class="tip">Trade. In each fold, three quarters of these families train and one quarter scores. Band: one standard deviation.</p>')
        else:
            st.html('<p class="dim">Not measured yet.</p>')


def _errors(found: services.Release, task: str) -> None:
    names = parts.names(task)
    wrong = [e for e in found.metrics["errors"] if e["task"] == task]
    if not wrong:
        st.html("<h2>Every mistake on held-out orders</h2>")
        markup(parts.flag("No mistakes on the held-out orders for this target. Made-up text is easier than real work orders.", "info"))
        if st.button("Try a harder example", key="go_harder"):
            close = services.demo(found, "close") or services.demo(found, "unsure") or services.demo(found, "unknown")
            if close:
                state.suggest(found, close[0]["description"])
            go("triage")
        return
    rows = [
        (e["work_order_id"], e["description"], names[e["true_label"]], names[e["predicted_label"]], f"{e['scores'][e['predicted_label']]:.2f}", "Yes" if e["needs_review"] else "No")
        for e in wrong
    ]
    st.html(
        "<h2>Every mistake on held-out orders</h2>"
        + parts.table(("Order", "Description", "True", "Predicted", "Score", "Sent to a person"), rows, "Mistakes on held-out orders", numbers=(4,))
        + f'<p class="tip">{len(wrong):,} of {found.metrics["tasks"][task]["test"][found.metrics["tasks"][task]["selected"]]["rows"]:,} orders were wrong.{" Scroll inside the table to see them all." if len(wrong) > parts.LONG else ""}</p>'
    )
