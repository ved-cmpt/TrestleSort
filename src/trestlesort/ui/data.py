"""Data: what the synthetic work orders look like. Charts read eda.json only."""

from __future__ import annotations

import re
from functools import partial
from typing import Any

import streamlit as st

from trestlesort import contracts as c
from trestlesort.ui import charts, exports, parts, services
from trestlesort.ui.shell import frame

UNITS = {"rows": "Work orders", "families": "Families"}
NEUTRAL = "#8E6E9C"
COLUMNS = (
    ("work_order_id", "Unique number of the work order"),
    ("family_id", "One scenario and all its wordings"),
    ("site_id", "Fictional site code"),
    ("opened_at", "Made-up opening time, with time zone"),
    ("description", "The only text a model may read"),
    ("trade_label", "Trade the scenario was written for"),
    ("issue_label", "Installation, inspection, repair or replacement"),
    ("priority_label", "Review order: routine, scheduled or expedited"),
    ("label_source", "Always says that a rule made the label, not a person"),
    ("generator_version", "Version of the data generator"),
    ("split", "Development or test, the same for a whole family"),
    ("fold", "Development fold 0 to 3, or -1 for test"),
)


@st.cache_resource(show_spinner=False, max_entries=2)
def _dataset_csv(root: str, stamp: int, _found: services.Release) -> bytes:
    return exports.to_csv(services.work_orders(_found), c.DATASET_COLUMNS)


def render() -> None:
    found = services.release()
    if found is None:
        frame("data")
        parts.waiting()
        return
    eda = services.read_json(found, f"data/{c.DATA_FILES['eda']}")
    frame("data", partial(_toolbar, found), found.fixture)
    unit = st.session_state["data_unit"] or "rows"
    counts = eda["counts"]
    st.html(
        parts.stats(
            (
                (f"{counts['all']['rows']:,}", "work orders, all made up"),
                (f"{counts['all']['families']:,}", "families, one per scenario"),
                (f"{counts['development']['rows']:,}", f"development orders from {counts['development']['families']:,} families"),
                (f"{counts['test']['rows']:,}", f"held-out orders from {counts['test']['families']:,} families"),
            ),
            "Size of the data",
        )
    )
    with st.container(key="card_issues"):
        _trade_by_issue(eda, unit)
    with st.container(key="card_classes"):
        _classes(eda, unit)
    with st.container(key="card_length"):
        _lengths(eda["description_words"])
    with st.container(key="card_checks"):
        _checks(eda)
    with st.container(key="card_columns"):
        st.html('<h2>Columns in the file</h2>' + parts.table(("Column", "Meaning"), COLUMNS, "Column dictionary"))


def _toolbar(found: services.Release) -> None:
    with st.container(key="toolbar", horizontal=True, vertical_alignment="bottom", horizontal_alignment="distribute"):
        st.segmented_control("Count by", list(UNITS), format_func=UNITS.get, key="data_unit", required=True, persist_state="session")
        st.download_button(
            "Download CSV", _dataset_csv(str(found.root), found.stamp, found), "trestlesort-synthetic-work-orders.csv", "text/csv",
            key="download_data", on_click="ignore",
        )


def _caption(unit: str) -> str:
    return f'<p class="tip">{UNITS[unit]} in the development split only.</p>'


def _balance(grid: dict[str, Any], unit: str) -> str:
    """One sentence when every cell holds the same number, which is how the data was planned."""
    sizes = {cell[unit] for row in grid.values() for cell in row.values()}
    return f'<p class="say">Balanced on purpose: {sizes.pop():,} {UNITS[unit].lower()} for every pair of trade and issue.</p>' if len(sizes) == 1 else ""


def _trade_by_issue(eda: dict[str, Any], unit: str) -> None:
    trades, issues = parts.names_only("trade"), parts.names_only("issue")
    grid = eda["trade_by_issue"]
    st.html(
        f"<h2>Issue types within each trade</h2>{_balance(grid, unit)}"
        + charts.stacks([(t, trades[t], [(issues[i], grid[t][i][unit]) for i in issues]) for t in trades], "Issue types within each trade")
        + f'<p class="tip">Dark to light: {", ".join(n.lower() for n in issues.values())}. {UNITS[unit]} in the development split only.</p>'
    )
    with st.expander("Table view"):
        rows = [(trades[t], *(f"{grid[t][i][unit]:,}" for i in issues), f"{sum(grid[t][i][unit] for i in issues):,}") for t in trades]
        st.html(parts.table(("Trade", *issues.values(), "Total"), rows, "Issue types within each trade", numbers=range(1, 6)))


def _classes(eda: dict[str, Any], unit: str) -> None:
    st.html("<h2>How often each label appears</h2>")
    with st.container(key="three"):
        for column, task in zip(st.columns(3, gap="large"), c.TASKS, strict=True):
            names = parts.names_only(task)
            items = [(names[k], eda["classes"][task][k][unit], charts.TRADE.get(k, NEUTRAL)) for k in names]
            title = "Review order" if task == "priority" else task.capitalize()
            with column:
                st.html(f"<h3>{title}</h3>" + charts.bars(items, UNITS[unit].lower(), f"{title}: {UNITS[unit].lower()} per label"))
    st.html(_caption(unit))
    with st.expander("Table view"):
        rows = [
            ("Review order" if task == "priority" else task.capitalize(), name, f"{eda['classes'][task][k]['rows']:,}", f"{eda['classes'][task][k]['families']:,}")
            for task in c.TASKS
            for k, name in parts.names_only(task).items()
        ]
        st.html(parts.table(("Target", "Label", "Work orders", "Families"), rows, "Label counts", numbers=(2, 3)))


def _lengths(words: dict[str, Any]) -> None:
    st.html(
        "<h2>How long the descriptions are</h2>"
        + charts.histogram(words["bins"], "Work orders by description length")
        + f'<p class="tip">Middle value {words["median"]:g} words, from {words["min"]} to {words["max"]}. Development work orders only.</p>'
    )
    with st.expander("Table view"):
        st.html(parts.table(("Words", "Work orders"), [(f"{b['low']}–{b['high']}", f"{b['rows']:,}") for b in words["bins"]], "Description length", numbers=(1,)))


def _thousands(text: str) -> str:
    """3000 becomes 3,000, as everywhere else on the site."""
    return re.sub(r"(?<![\d.#&])(\d)(\d{3})(?![\d.;])", r"\1,\2", text)


def _checks(eda: dict[str, Any]) -> None:
    items = "".join(
        f'<li class="{"yes" if q["passed"] else "no"}"><b aria-hidden="true">{"✓" if q["passed"] else "✕"}</b><span><span class="hide">{"Passed: " if q["passed"] else "Failed: "}</span>{parts.esc(q["name"])}<small>{_thousands(parts.esc(q["detail"]))}</small></span></li>'
        for q in eda["quality_checks"]
    )
    st.html(f'<h2>Checks on the data</h2><ul class="checks" aria-label="Checks on the data">{items}</ul>')
    with st.expander("Most frequent words"):
        trades = parts.names_only("trade")
        rows = [(trades[t], ", ".join(str(w["token"]) for w in eda["top_tokens"].get(t, [])[:8])) for t in trades]
        st.html(parts.table(("Trade", "Words"), rows, "Most frequent words by trade"))
    pairs = eda["near_duplicates"]["pairs"]
    with st.expander("Closest pairs across families"):
        if pairs:
            rows = [(p["id_a"], p["id_b"], f"{p['similarity']:.2f}") for p in pairs[:10]]
            st.html(parts.table(("Order", "Order", "Similarity"), rows, "Closest pairs across families", numbers=(2,)))
        else:
            st.html('<p class="dim">None reported.</p>')
