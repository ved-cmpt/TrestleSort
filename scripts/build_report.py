"""Write docs/results.md and its charts from the published files. Nothing is fitted here.

    python scripts/build_report.py            write the report and the images
    python scripts/build_report.py --check    fail if docs/results.md is out of date
    python scripts/build_report.py --facts    print computed facts for the one-line finding

Every number in the text is a marker that scripts/check_claims.py can check again. The
sentence about the unexpected finding comes from docs/finding.txt, one short paragraph in
which the same markers may be used. Without that file the report lists the facts only.
A test fixture is refused unless --allow-fixture is given together with --output.
"""

from __future__ import annotations

import argparse
import csv
import html
import struct
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(Path(__file__).resolve().parent)]

import check_claims as claims  # noqa: E402

from trestlesort import contracts as c  # noqa: E402

INK, QUIET, LINE, CARD = "#231A28", "#635A69", "#DDD8E3", "#FFFFFF"
BERRY, BLUE, REVIEW, SOFT = "#A3195B", "#2563A8", "#8A3B00", "#D9B0C5"
CHARTS = {
    "models.png": "Mean macro F1 of every trade model on the development folds, with one small dot per fold",
    "word-vs-char.png": "Macro F1 of the best word model and the best character model for each target",
    "learning-curve.png": "Macro F1 against the number of development families",
    "confusion.png": "Share of held-out orders of each true trade that got each predicted trade",
    "threshold.png": "Coverage and accuracy on development orders for each score threshold",
}
OK = " <!--m:ok-->"


class Report:
    def __init__(self, release: Path):
        self.sources = claims.load_sources(release) or {}
        self.metrics, self.studies, self.eda = (self.sources[k] for k in ("metrics", "studies", "eda"))
        self.tasks, self.review = self.metrics["tasks"], self.metrics["review"]
        self.names = {t: c.label_names(t) for t in c.TASKS}
        self.task_names = {t: c.load_taxonomy()["tasks"][t]["name"] for t in c.TASKS}
        with (release / "data" / c.DATA_FILES["families"]).open(encoding="utf-8", newline="") as handle:
            self.families = list(csv.DictReader(handle))

    def m(self, path: str, spec: str = "") -> str:
        return claims.marker(self.sources, path, spec)

    def candidate(self, task: str, name: str) -> dict[str, Any]:
        return next(k for k in self.tasks[task]["candidates"] if k["id"] == self.tasks[task].get(name, name))

    def wrong(self, task: str = "trade") -> list[dict[str, Any]]:
        return [e for e in self.metrics["errors"] if e["task"] == task]


# Facts --------------------------------------------------------------------------------


def plural(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


def facts(r: Report) -> list[str]:
    """Computed comparisons that may be surprising. The numbers are derived, so not marked."""
    out = []
    info, trade = r.tasks["trade"], r.names["trade"]
    chosen = r.candidate("trade", "selected")
    best = max(info["candidates"], key=lambda k: k["mean"]["macro_f1"])
    slowest = max(info["candidates"], key=lambda k: k["complexity"])["complexity"]
    heavy = max((k for k in info["candidates"] if k["complexity"] == slowest), key=lambda k: k["mean"]["macro_f1"])
    if heavy is not chosen:
        out.append(
            f"The most complex trade model ({heavy['name']}) scored {heavy['mean']['macro_f1'] - chosen['mean']['macro_f1']:+.3f} macro F1 against the chosen one on the development folds."
        )
    if best["id"] != chosen["id"]:
        out.append(f"{best['name']} had the highest mean, but {chosen['name']} was within the tie limit and is simpler.")
    for task, pair in r.studies["word_vs_char"].items():
        out.append(f"{r.task_names[task]}: characters scored {pair['char']['macro_f1_mean'] - pair['word']['macro_f1_mean']:+.3f} macro F1 against words with word pairs.")
    dev, test = chosen["mean"]["macro_f1"], info["test"][info["selected"]]["macro_f1"]
    out.append(f"The held-out macro F1 for trade was {test - dev:+.3f} against the development mean.")
    hard = min(c.TASKS, key=lambda t: r.tasks[t]["test"][r.tasks[t]["selected"]]["macro_f1"])
    out.append(f"{r.task_names[hard]} was the hardest of the three targets on held-out orders.")
    wrong = r.wrong()
    if wrong:
        rows = Counter(e["family_id"] for e in wrong)
        out.append(f"{plural(len(wrong), 'wrong trade')} came from {len(rows)} of the {r.metrics['counts']['test_families']} held-out scenario families.")
        caught = sum(e["needs_review"] for e in wrong)
        out.append(f"The review rule sent {caught} of {plural(len(wrong), 'wrong trade')} to a person.")
        (true, pred), n = Counter((e["true_label"], e["predicted_label"]) for e in wrong).most_common(1)[0]
        out.append(f"The most frequent mix-up was {trade[true].lower()} read as {trade[pred].lower()}, {plural(n, 'order')}.")
    ambiguous = {f["family_id"] for f in r.families if f["ambiguous"].lower() == "true"}
    if wrong and ambiguous:
        out.append(f"{sum(e['family_id'] in ambiguous for e in wrong)} of {plural(len(wrong), 'wrong trade')} belong to families marked as ambiguous on purpose.")
    return out


# Text ---------------------------------------------------------------------------------


def table(head: list[str], rows: list[list[str]], ok: bool = False) -> str:
    lines = [head, ["---"] * len(head), *rows]
    return "\n".join("| " + " | ".join(x) + " |" + (OK if ok and i > 1 else "") for i, x in enumerate(lines))


def safe(text: str) -> str:
    return html.escape(text, quote=False).replace("|", "&#124;").replace("*", "&#42;").replace("_", "&#95;").replace("`", "&#96;")


def image(name: str) -> str:
    return f"![{CHARTS[name]}](images/{name})"


def candidate_table(r: Report) -> str:
    rows = []
    for k in r.tasks["trade"]["candidates"]:
        at = f"tasks.trade.candidates.{k['id']}"
        mark = " **(chosen)**" if k["id"] == r.tasks["trade"]["selected"] else " (baseline)" if k["id"] == r.tasks["trade"]["baseline"] else ""
        rows.append([k["name"] + mark, r.m(f"{at}.mean.macro_f1", ".3f"), r.m(f"{at}.std.macro_f1", ".3f"), r.m(f"{at}.mean.accuracy", ".3f"), r.m(f"{at}.fit_seconds", ".1f")])
    return table(["Trade model", "Mean macro F1", "Std over folds", "Mean accuracy", "Fitting time, s"], rows)


def held_out_table(r: Report) -> str:
    rows = []
    for task in c.TASKS:
        for role in ("selected", "baseline"):
            at = f"tasks.{task}.test.{role}"
            box = r.tasks[task]["test"][r.tasks[task][role]]["interval"]
            span = f"{r.m(f'{at}.interval.low', '.2f')} to {r.m(f'{at}.interval.high', '.2f')}" if box["low"] is not None else "not defined"
            rows.append([r.task_names[task], r.candidate(task, role)["name"], r.m(f"{at}.macro_f1", ".3f"), span, r.m(f"{at}.weighted_f1", ".3f"), r.m(f"{at}.accuracy", ".3f")])
    return table(["Target", "Model", "Macro F1", f"{r.m('config.uncertainty.level', '.0%')} interval", "Weighted F1", "Accuracy"], rows)


def class_table(r: Report) -> str:
    rows = []
    for label, name in r.names["trade"].items():
        at = f"tasks.trade.test.selected.per_class.{label}"
        rows.append([name, *(r.m(f"{at}.{k}", ".2f") for k in ("precision", "recall", "f1")), r.m(f"{at}.support", "d")])
    return table(["Trade", "Precision", "Recall", "F1", "Held-out orders"], rows)


def confusion_table(r: Report) -> str:
    names = r.names["trade"]
    rows = [[f"**{name}**", *(r.m(f"tasks.trade.test.selected.confusion.{a}.{b}", "d") for b in names)] for a, name in names.items()]
    return table(["True trade, predicted as", *names.values()], rows)


def examples(r: Report) -> str:
    """The most confident mistake, one that the review rule caught and one more, if they exist."""
    wrong = sorted(r.wrong(), key=lambda e: -max(e["scores"].values()))
    if not wrong:
        return (
            "The chosen trade model made no mistake on the held-out orders. That says more about "
            "made-up text than about the model. Real descriptions would be harder."
        )
    picks = [wrong[0], next((e for e in wrong if e["needs_review"]), wrong[-1]), wrong[len(wrong) // 2]]
    rows, seen, names = [], set(), r.names["trade"]
    for e in picks:
        if e["work_order_id"] in seen:
            continue
        seen.add(e["work_order_id"])
        top = sorted(e["scores"].values(), reverse=True)
        sent = "yes: " + ", ".join(x.replace("_", " ") for x in e["review_reasons"]) if e["needs_review"] else "no"
        rows.append([e["work_order_id"], safe(e["description"]), names[e["true_label"]], names[e["predicted_label"]], f"{top[0]:.2f}, next {top[1]:.2f}", sent])
    return table(["Order", "Description", "True", "Predicted", "Top scores", "Sent to a person"], rows, ok=True)


def mistakes(r: Report) -> str:
    lost = r.studies["mistakes"]
    if not lost["pairs"]:
        return "There were no development mistakes to group."
    names = r.names[lost["task"]]
    rows = [[names[p["true"]], names[p["predicted"]], r.m(f"studies.mistakes.pairs.{i}.rows", "d"), r.m(f"studies.mistakes.pairs.{i}.families", "d")] for i, p in enumerate(lost["pairs"][:5])]
    head = f"On the development folds, {r.m('studies.mistakes.wrong_rows', ',d')} of {r.m('studies.mistakes.rows', ',d')} orders got a wrong trade. The most frequent mix-ups:"
    return head + "\n\n" + table(["True trade", "Predicted", "Orders", "Scenario families"], rows)


def review_section(r: Report) -> str:
    review, parts = r.review, []
    if review["threshold"] is None:
        parts.append("No score level reached the accuracy target on development orders. Every order therefore goes to a person, and suggestions are shown as tentative.")
    else:
        parts.append(
            f"The threshold is {r.m('review.threshold', '.2f')}. It has the highest coverage among the levels that reach "
            f"{r.m('config.review.target_accuracy', '.0%')} accuracy on development orders with at least {r.m('config.review.min_accepted', 'd')} suggestions. "
            f"An order also goes to a person when the top two scores are closer than {r.m('config.review.min_gap', '.2f')}."
        )
    parts.append(
        f"On held-out orders, {r.m('review.test.review_share', '.0%')} went to a person. Of the {r.m('review.test.accepted', 'd')} orders that got a suggestion, "
        f"{r.m('review.test.error_rate_accepted', '.1%')} had a wrong trade."
    )
    rows = [[c.REVIEW_REASONS[k], r.m(f"review.test.reasons.{k}", "d")] for k, n in sorted(review["test"]["reasons"].items(), key=lambda x: -x[1]) if n]
    if rows:
        parts.append(table(["Reason", "Held-out orders"], rows) + "\n\nOne order can have more than one reason.")
    if review["sweep"]:
        sweep = [[r.m(f"review.sweep.{i}.threshold", ".2f"), r.m(f"review.sweep.{i}.accepted", "d"), r.m(f"review.sweep.{i}.coverage", ".0%"), r.m(f"review.sweep.{i}.accuracy", ".1%"), "yes" if s["qualifies"] else "no"] for i, s in enumerate(review["sweep"])]
        parts += [image("threshold.png"), table(["Threshold", "Suggested", "Coverage", "Accuracy", "Reaches the target"], sweep)]
    return "\n\n".join(parts)


def write_text(r: Report, finding: str | None) -> str:
    points = r.studies["learning_curve"]["points"]
    chosen = r.candidate("trade", "selected")
    checks = table(["Check", "Passed", "Detail"], [[safe(x["name"]), "yes" if x["passed"] else "**no**", safe(str(x["detail"]))] for x in r.eda["quality_checks"]], ok=True)
    sizes = [[name, r.m(f"counts.{key}rows", ",d"), r.m(f"counts.{key}families", ",d")] for name, key in (("All", ""), ("Development", "development_"), ("Held-out test", "test_"))]
    versus = [
        [r.task_names[t], *(f"{r.m(f'studies.word_vs_char.{t}.{k}.macro_f1_mean', '.3f')} ± {r.m(f'studies.word_vs_char.{t}.{k}.macro_f1_std', '.3f')}" for k in ("word", "char"))]
        for t in r.studies["word_vs_char"]
    ]
    curve = [[r.m(f"studies.learning_curve.points.{i}.families", "d"), r.m(f"studies.learning_curve.points.{i}.rows", ",d"), r.m(f"studies.learning_curve.points.{i}.macro_f1_mean", ".3f"), r.m(f"studies.learning_curve.points.{i}.macro_f1_std", ".3f")] for i in range(len(points))]
    warning = ["> **Test fixture.** These numbers come from made-up test data and are not results."] if r.metrics["fixture"] else []
    sections = [
        "# Results",
        "<!-- Written by scripts/build_report.py. Change the script or docs/finding.txt, not this file. -->",
        *warning,
        "**Synthetic demonstration · Review all suggestions.** All work orders are made up.",
        f"Build {r.m('manifest.build_id')}, evaluated {r.m('metrics.created_at')}, seed {r.m('manifest.seed', 'd')}.",
        "## Question",
        "Can a short work order description suggest the trade, the type of issue and the review order, and can the unclear ones be sent to a person?",
        f"For trade, the chosen model reached a macro F1 of {r.m('tasks.trade.test.selected.macro_f1', '.2f')} on held-out orders. Always guessing the most frequent trade reached {r.m('tasks.trade.test.baseline.macro_f1', '.2f')}.",
        "## Assumptions",
        "- Every description comes from rules written for this project. No real work order was used.\n"
        "- Labels follow from the scenario, not from a human reader.\n"
        "- One scenario and all its wordings form a family. A family is never split.\n"
        "- Review order is administrative. It says nothing about danger.",
        "## Data",
        table(["Part", "Work orders", "Scenario families"], sizes),
        checks,
        f"Near-duplicate search between families listed {r.m('eda.near_duplicates.pairs.count', 'd')} pairs. The [data card](data-card.md) has the details.",
        "## Candidates and trade-offs",
        "All models used the same four development folds. The simplest model within the tie limit of the best mean macro F1 was chosen, before the held-out orders were opened.",
        image("models.png"),
        candidate_table(r),
        f"The chosen trade model is {chosen['name']}.",
        "## Held-out results",
        held_out_table(r),
        "The interval comes from drawing whole scenario families again and again. It covers chance in the test families, not the step to real work orders.",
        class_table(r),
        "## Words or characters",
        "Logistic regression only, best setting of each kind, mean and standard deviation over the development folds. \"Words\" means single words plus word pairs. Single words alone were not a candidate; see the unexpected finding below.",
        image("word-vs-char.png"),
        table(["Target", "Words and word pairs", "Characters"], versus),
        "## Learning curve",
        "Each point uses that many development families. Three quarters of them train the model and one quarter scores it, four times over.",
        image("learning-curve.png"),
        table(["Development families", "Work orders", "Mean macro F1", "Std over folds"], curve),
        "## Mistakes",
        image("confusion.png"),
        confusion_table(r),
        mistakes(r),
        "Examples from the held-out orders:",
        examples(r),
        "## What simple methods reach",
        "Accuracy or share on development orders. The first three methods were not candidates. The table shows how much of the task a shortcut can solve, and how the chosen model copes without its strongest clues. In this table \"held-out\" means the development fold that was left out of training.",
        table(["Check", "Value", "What it is"], [[safe(x["name"]), r.m(f"studies.easiness.{i}.value", ".2f"), safe(x["detail"])] for i, x in enumerate(r.studies["easiness"])], ok=True),
        "Following only the most telling word of each order does at least as well as the chosen trade model on these folds. Made-up text rewards single give-away words more than real orders are likely to.",
        "## Review burden",
        review_section(r),
        "## One unexpected finding",
        *([claims.fill(finding.strip(), r.sources, [], "docs/finding.txt")] if finding else []),
        "Facts computed from the same files:",
        "\n".join(f"- {x}{OK}" for x in facts(r)),
        "## Limits",
        "- Made-up text follows a limited set of patterns. Real orders are messier, and scores would very likely be lower.\n"
        "- Families share equipment words, remarks and sentence patterns, which makes the test easier than it looks.\n"
        "- The benchmark left out strong simple methods: single words without pairs, and one telling word per order.\n"
        "- Scores are not probabilities and were not calibrated.\n"
        "- Three separate models can give a combination that makes little sense.",
        "## Next experiment",
        "First, on new made-up scenarios, add single-word features and a one-word rule as candidates. Then collect a few hundred real, anonymised descriptions with labels from two independent readers. Measure how often the readers agree, then test the frozen models on that set without any tuning.",
        "## Repeat it",
        "```\npython tasks.py verify\npython tasks.py reproduce\npython scripts/build_report.py --check\n```",
    ]
    return "\n\n".join(sections) + "\n"


# Charts -------------------------------------------------------------------------------


def style() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 11, "text.color": INK, "axes.labelcolor": QUIET, "xtick.color": QUIET, "ytick.color": INK,
            "axes.edgecolor": LINE, "axes.linewidth": 1, "axes.grid": True, "axes.axisbelow": True, "grid.color": LINE, "grid.linewidth": 1,
            "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
            "xtick.major.size": 0, "ytick.major.size": 0, "figure.facecolor": CARD, "axes.facecolor": CARD,
            "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 14, "lines.solid_capstyle": "round",
        }
    )  # fmt: skip
    return plt


def low_end(values: list[float]) -> float:
    """Start of a dot-plot axis: 0 unless every value is far above it."""
    return max(0.0, int((min(values) - 0.05) * 10) / 10)


def draw_models(r: Report, plt: Any) -> Any:
    items = r.tasks["trade"]["candidates"][::-1]
    fig, ax = plt.subplots(figsize=(8, 0.46 * len(items) + 1.5))
    for y, k in enumerate(items):
        chosen = k["id"] == r.tasks["trade"]["selected"]
        folds = [f["macro_f1"] for f in k["folds"]]
        ax.plot([min(folds), max(folds)], [y, y], color=SOFT if chosen else LINE, lw=6, zorder=2)
        ax.scatter(folds, [y] * len(folds), s=14, color=QUIET, zorder=3, linewidths=0)
        ax.scatter([k["mean"]["macro_f1"]], [y], s=110, color=BERRY if chosen else QUIET, edgecolors=CARD, linewidths=2, zorder=4)
        ax.text(1.03, y, f"{k['mean']['macro_f1']:.3f}", va="center", transform=ax.get_yaxis_transform(), weight="bold" if chosen else "normal")
    ax.set_yticks(range(len(items)), [k["name"] + (" (chosen)" if k["id"] == r.tasks["trade"]["selected"] else "") for k in items])
    ax.set_xlim(0, 1)
    ax.grid(axis="y", visible=False)
    ax.set_title("Trade models on four development folds")
    ax.set_xlabel("Macro F1. Large dot: mean. Small dots: folds.")
    return fig


def draw_word_char(r: Report, plt: Any) -> Any:
    pairs = list(r.studies["word_vs_char"].items())[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.75 * len(pairs) + 1.7))
    values = []
    for y, (_, pair) in enumerate(pairs):
        for kind, color, shift in (("word", BERRY, 0.14), ("char", BLUE, -0.14)):
            mean, spread = pair[kind]["macro_f1_mean"], pair[kind]["macro_f1_std"]
            values += [mean - spread]
            label = {"word": "Words", "char": "Characters"}[kind] if y == 0 else None
            ax.plot([mean - spread, mean + spread], [y + shift] * 2, color=color, lw=2, zorder=2)
            ax.scatter([mean], [y + shift], s=80, color=color, edgecolors=CARD, linewidths=2, zorder=3, label=label)
            ax.text(1.03, y + shift, f"{mean:.3f}", va="center", transform=ax.get_yaxis_transform(), size=10)
    ax.set_yticks(range(len(pairs)), [r.task_names[t] for t, _ in pairs])
    ax.set_xlim(low_end(values), 1.0)
    ax.set_ylim(-0.5, len(pairs) - 0.5)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=2, frameon=False, borderaxespad=0.2)
    ax.set_title("Words or characters")
    ax.set_xlabel("Macro F1, mean and one standard deviation over folds")
    return fig


def draw_curve(r: Report, plt: Any) -> Any:
    points = r.studies["learning_curve"]["points"]
    x, y, s = ([p[k] for p in points] for k in ("families", "macro_f1_mean", "macro_f1_std"))
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.fill_between(x, [a - b for a, b in zip(y, s, strict=True)], [a + b for a, b in zip(y, s, strict=True)], color=BERRY, alpha=0.1, linewidth=0)
    ax.plot(x, y, color=BERRY, lw=2, marker="o", ms=8, markeredgecolor=CARD, markeredgewidth=2)
    for i in {0, len(x) - 1}:
        ax.annotate(f"{y[i]:.3f}", (x[i], y[i]), xytext=(0, 10), textcoords="offset points", ha="center")
    ax.set_xticks(x)
    ax.set_xlim(0, max(x) * 1.06)
    ax.set_ylim(low_end([a - b for a, b in zip(y, s, strict=True)]), 1.0)
    ax.grid(axis="x", visible=False)
    ax.set_title("Trade scores with more scenario families")
    ax.set_xlabel("Development families. Band: one standard deviation over folds.")
    ax.set_ylabel("Macro F1")
    return fig


def draw_confusion(r: Report, plt: Any) -> Any:
    from matplotlib.colors import LinearSegmentedColormap

    counts = r.tasks["trade"]["test"][r.tasks["trade"]["selected"]]["confusion"]
    names = list(r.names["trade"].values())
    shares = [[v / sum(row) if sum(row) else 0 for v in row] for row in counts]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.pcolormesh(shares, cmap=LinearSegmentedColormap.from_list("berry", ["#FAF6F9", "#E3A9C4", BERRY]), vmin=0, vmax=1, edgecolors=CARD, linewidth=2)
    for i, row in enumerate(counts):
        for j, n in enumerate(row):
            ax.text(j + 0.5, i + 0.5, f"{n}\n{shares[i][j]:.0%}" if n else "0", ha="center", va="center", color=CARD if shares[i][j] > 0.6 else INK)
    ax.set_xticks([i + 0.5 for i in range(len(names))], names)
    ax.set_yticks([i + 0.5 for i in range(len(names))], names)
    ax.invert_yaxis()
    ax.grid(visible=False)
    ax.spines["bottom"].set_visible(False)
    ax.set_title("Trades on held-out orders")
    ax.set_xlabel("Predicted trade. Orders and share of the true trade.")
    ax.set_ylabel("True trade")
    return fig


def draw_threshold(r: Report, plt: Any) -> Any:
    sweep, target = r.review["sweep"], r.review["target_accuracy"]
    x = [s["threshold"] for s in sweep]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for key, color, label in (("accuracy", BLUE, "Accuracy"), ("coverage", BERRY, "Coverage")):
        y = [s[key] if s[key] is not None else float("nan") for s in sweep]
        ax.plot(x, y, color=color, lw=2, marker="o", ms=7, markeredgecolor=CARD, markeredgewidth=1.5, label=label)
    if r.review["threshold"] is not None:
        ax.axvline(r.review["threshold"], color=QUIET, lw=1.5, ls=(0, (6, 4)), zorder=1)
        ax.annotate(f"Chosen {r.review['threshold']:.2f}", (r.review["threshold"], 0), xytext=(6, 8), textcoords="offset points", color=QUIET)
    ax.axhline(target, color=QUIET, lw=1.5, ls=(0, (6, 4)), zorder=1)
    ax.text(1.01, target, f"Target\n{target:.0%}", va="center", color=QUIET, transform=ax.get_yaxis_transform())
    ax.set_ylim(0, 1.03)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=2, frameon=False, borderaxespad=0.2)
    ax.set_title("Choosing the threshold")
    ax.set_xlabel("Score threshold, development orders only")
    return fig


DRAW: dict[str, Callable[[Report, Any], Any]] = {
    "models.png": draw_models,
    "word-vs-char.png": draw_word_char,
    "learning-curve.png": draw_curve,
    "confusion.png": draw_confusion,
    "threshold.png": draw_threshold,
}


def without_metadata(data: bytes) -> bytes:
    """Keep only the chunks that make up the picture."""
    out, at = data[:8], 8
    while at < len(data):
        size = struct.unpack(">I", data[at : at + 4])[0] + 12
        if data[at + 4 : at + 8] in (b"IHDR", b"PLTE", b"tRNS", b"IDAT", b"IEND", b"pHYs"):
            out += data[at : at + size]
        at += size
    return out


def write_images(r: Report, folder: Path) -> list[str]:
    import io

    plt = style()
    folder.mkdir(parents=True, exist_ok=True)
    made = []
    for name, draw in DRAW.items():
        if name == "threshold.png" and not r.review["sweep"]:
            continue
        figure, buffer = draw(r, plt), io.BytesIO()
        figure.savefig(buffer, format="png", dpi=160, bbox_inches="tight", pad_inches=0.2)
        plt.close(figure)
        (folder / name).write_bytes(without_metadata(buffer.getvalue()))
        made.append(name)
    return made


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--release", type=Path, default=c.RELEASE_DIR)
    parser.add_argument("--output", type=Path, default=ROOT / "docs", help="folder for results.md and images/")
    parser.add_argument("--check", action="store_true", help="compare results.md with the release and write nothing")
    parser.add_argument("--facts", action="store_true", help="print the computed facts and write nothing")
    parser.add_argument("--allow-fixture", action="store_true", help="accept a test fixture, for development only")
    args = parser.parse_args()
    if not (args.release / c.MANIFEST).is_file():
        print("There is no release to report on. Run: python tasks.py demo")
        return 2
    if c.load_json(args.release / c.MANIFEST)["fixture"] and not (args.allow_fixture and args.output.resolve() != ROOT / "docs"):
        print("This release is a test fixture. It must not become the published report.")
        return 2
    r = Report(args.release)
    if args.facts:
        print("\n".join(facts(r)))
        return 0
    note = args.output / "finding.txt"
    text = write_text(r, note.read_text(encoding="utf-8") if note.is_file() else None)
    target = args.output / "results.md"
    if args.check:
        same = target.is_file() and target.read_bytes() == text.encode("utf-8")
        missing = [n for n in DRAW if f"images/{n}" in text and not (args.output / "images" / n).is_file()]
        print("docs/results.md is up to date" if same and not missing else "docs/results.md or an image is out of date. Run: python scripts/build_report.py")
        return 0 if same and not missing else 1
    made = write_images(r, args.output / "images")
    target.write_bytes(text.encode("utf-8"))
    print(f"Wrote results.md and {len(made)} images")
    if not note.is_file():
        print("There is no finding.txt yet. Pick a fact and write one sentence about it:")
        print("\n".join(f"  {x}" for x in facts(r)))
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
