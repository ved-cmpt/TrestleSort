"""Method: how the numbers were made and what they do not show."""

from __future__ import annotations

import streamlit as st

from trestlesort import contracts as c
from trestlesort.ui import services
from trestlesort.ui.shell import SOURCE, frame

STEPS = (
    ("Write", "made-up scenarios"),
    ("Split", "by whole family"),
    ("Compare", "on four folds"),
    ("Choose", "model and limit"),
    ("Test", "once, held out"),
)


def _diagram() -> str:
    """One line of stations, like the tracks in the app. Stacks on a phone."""
    items = "".join(f"<li><b>{name}</b><span>{text}</span></li>" for name, text in STEPS)
    return f'<ol class="line-map" aria-label="Five steps from made-up scenarios to one held-out test">{items}</ol>'


def render() -> None:
    found = services.release()
    frame("method", fixture=bool(found and found.fixture))
    config = c.load_config()
    with st.container(key="card_diagram"):
        st.html(f"<h2>From made-up text to one honest test</h2>{_diagram()}")
    left, right = st.columns(2, gap="medium")
    with left:
        _section("data", "Made-up data", "All work orders are original and invented. No real company, site or person is in them.", "How the text was written", _data(found, config))
        _section(
            "split", "Split by family", "All wordings of one scenario stay on the same side.", "Why whole families",
            "<p>If one wording were in training and another in the test, the model could pass by memory. So whole families are held out, and the four development folds follow the same rule.</p>",
        )
        _section(
            "model", "Model choice", "The best average macro F1 on development folds wins. In a near tie, the simpler model wins.", "What was compared",
            f"<p>Macro F1 gives each label the same weight. Models within {config['selection']['near_tie']:.2f} count as tied. The candidates are a most-frequent baseline, logistic regression, random forest and XGBoost. They read words and pairs of words, or short letter groups.</p>",
        )
    with right:
        review = config["review"]
        _section(
            "review", "Review rule", _limit(found, review["min_gap"]), "When an order goes to a person",
            f"<p>A trade is suggested only when its score passes a limit and leads the next trade by {review['min_gap']:.2f}. The limit comes from development folds and aims for {review['target_accuracy']:.0%} right. Empty text, text with fewer than {review['min_tokens']} words and text with fewer than {review['min_known_tokens']} words the model knows always go to a person. Scores are not probabilities.</p>",
        )
        _section(
            "privacy", "Privacy", "What you type stays in this visit.", "What happens to your text",
            "<p>Text and reviews are held in memory for your visit only. They are not saved, logged, shared between visitors or used for training. Reviews never change the benchmark.</p>",
        )
        _section(
            "limits", "Limits", "This needs independent validation on real work orders before any real use.", "What the scores cannot show",
            "<p>Shared writing rules make made-up text easier than real text. A senseless sentence made of familiar words can still get a suggestion. Scores here say nothing about real sites, savings or safety. Review order is about paperwork and never judges danger.</p>",
            _simple(found),
        )
    with st.container(key="card_run"):
        st.html("<h2>Run it yourself</h2><p>Python 3.11, no account and no graphics card needed.</p>")
        st.code("py -3.11 tasks.py setup\npy -3.11 tasks.py reproduce\npy -3.11 tasks.py serve", language=None)
        links = (("Source code", ""), ("Results", "/blob/main/docs/results.md"), ("Data card", "/blob/main/docs/data-card.md"), ("Model card", "/blob/main/docs/model-card.md"), ("All documents", "/tree/main/docs"))
        st.html('<p class="links">' + "".join(f'<a href="{SOURCE}{path}" target="_blank" rel="noopener">{name}</a>' for name, path in links) + "</p>")
        if found:
            st.html(f'<p class="tip">Release {found.metrics["build_id"]}, made {found.metrics["created_at"][:10]}, seed {config["seed"]}.</p>')


def _data(found: services.Release | None, config: dict) -> str:
    text = f"<p>Each scenario is written in {config['data']['variants_per_family']} ways: short, reordered, indirect or with small typing errors. Labels come from the scenario, not from a person reading the text.</p>"
    if found:
        counts = found.metrics["counts"]
        text += f"<p>{counts['rows']:,} work orders from {counts['families']:,} families. {counts['test_rows']:,} orders are held out.</p>"
    return text


def _limit(found: services.Release | None, gap: float) -> str:
    """The rule in one line, with the limit of this release."""
    limit = found.metrics["review"]["threshold"] if found else None
    if limit is None:
        return "Unclear orders go to a person."
    return f"An order gets a suggestion when its top score is at least {limit:.2f} and {gap:.2f} ahead of the next trade. All others go to a person."


def _simple(found: services.Release | None) -> str:
    """Shown only when the development studies of this release support it."""
    if found is None:
        return ""
    trade = found.metrics["tasks"]["trade"]
    chosen = next(m["mean"]["accuracy"] for m in trade["candidates"] if m["id"] == trade["selected"])
    rules = {e["name"]: e["value"] for e in services.read_json(found, c.STUDIES).get("easiness", [])}
    if (rules.get("Most telling word in each order") or 0) < chosen - 0.02:
        return ""
    return f'<p class="also">Very simple word rules do about as well as the chosen trade model on development orders. See the <a href="{SOURCE}/blob/main/docs/results.md" target="_blank" rel="noopener">results report</a>.</p>'


def _section(key: str, title: str, line: str, ask: str, details: str, more: str = "") -> None:
    with st.container(key=f"card_{key}"):
        st.html(f"<h2>{title}</h2><p>{line}</p>{more}")
        with st.expander(ask):
            st.html(details)
