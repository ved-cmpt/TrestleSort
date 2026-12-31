"""Extra questions answered with development rows only."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from trestlesort import contracts as c
from trestlesort.models.metrics import mean_and_std, summarise
from trestlesort.models.text import tokenise
from trestlesort.models.training import Corpus, fit_estimator, fit_pipeline

EXAMPLES = 10  # wrong rows shown in the mistakes study
HIDDEN_WORDS = 10  # strongest words hidden per trade


def word_vs_char(tasks: Mapping[str, Any]) -> dict[str, Any]:
    """Best word and best character version of the model families that have both."""
    out = {}
    for task, info in tasks.items():
        real = [m for m in info["candidates"] if m["family"] != "most_frequent"]
        both = {m["family"] for m in real if m["features"] == "word"} & {m["family"] for m in real if m["features"] == "char"}
        out[task] = {}
        for kind in ("word", "char"):
            options = [m for m in real if m["features"] == kind and m["family"] in both]
            if options:
                best = min(options, key=lambda m: (-m["mean"]["macro_f1"], m["id"]))
                out[task][kind] = {
                    "candidate": best["id"],
                    "macro_f1_mean": best["mean"]["macro_f1"],
                    "macro_f1_std": best["std"]["macro_f1"],
                }
    return out


def nested_families(families: np.ndarray, y: np.ndarray, folds: np.ndarray, fractions: Sequence[float], seed: int) -> list[set[str]]:
    """One family set per fraction. Each set holds the one before it.

    Within a trade the families are shuffled, then dealt fold by fold, so that every set is
    spread over the folds. At least two families per trade keep each trade in every training part.
    """
    rng = np.random.default_rng(seed)
    order: list[list[str]] = []
    for label in np.unique(y):
        mine = {f: k for f, k in zip(families[y == label], folds[y == label], strict=True)}
        names = [sorted(mine)[i] for i in rng.permutation(len(mine))]
        dealt: Counter[int] = Counter()
        place = {}
        for name in names:
            place[name] = dealt[mine[name]]
            dealt[mine[name]] += 1
        order.append(sorted(names, key=lambda n: place[n]))
    return [{n for names in order for n in names[: max(2, round(f * len(names)))]} for f in fractions]


def learning_curve(spec, corpus: Corpus, y, families, folds, size: int, config) -> dict[str, Any]:
    fractions = sorted(config["learning_curve_fractions"])
    labels = c.labels("trade")
    points = []
    for fraction, chosen in zip(fractions, nested_families(families, y, folds, fractions, config["seed"]), strict=True):
        inside = np.array([f in chosen for f in families])
        parts = []
        for fold in range(config["data"]["folds"]):
            held = np.flatnonzero(folds == fold)
            fitted = fit_pipeline(spec, corpus, np.flatnonzero(inside & (folds != fold)), y, size, config)
            parts.append(summarise(y[held], fitted.scores(corpus, held).argmax(axis=1), labels))
        mean, std = mean_and_std(parts)
        points.append(
            {
                "fraction": fraction,
                "families": len(chosen),
                "rows": int(inside.sum()),
                "macro_f1_mean": mean["macro_f1"],
                "macro_f1_std": std["macro_f1"],
            }
        )
    return {"task": "trade", "candidate": spec["id"], "points": points}


def mistakes(candidate: str, frame, y: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    labels = c.labels("trade")
    predicted = scores.argmax(axis=1)
    wrong = np.flatnonzero(predicted != y)
    families = frame["family_id"].to_numpy()
    groups: dict[tuple[int, int], list[int]] = {}
    for i in wrong:
        groups.setdefault((int(y[i]), int(predicted[i])), []).append(int(i))
    ranked = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    # One row per family, the most common mix-ups first, the surest wrong answers first.
    examples: list[int] = []
    used: set[str] = set()
    for _, rows in ranked:
        for i in sorted(rows, key=lambda i: (-scores[i].max(), i)):
            if families[i] not in used:
                used.add(families[i])
                examples.append(i)
    return {
        "task": "trade",
        "candidate": candidate,
        "wrong_rows": len(wrong),
        "rows": len(y),
        "pairs": [
            {"true": labels[a], "predicted": labels[b], "rows": len(rows), "families": len(set(families[rows]))}
            for (a, b), rows in ranked
        ],
        "examples": [
            {
                "work_order_id": frame["work_order_id"].iloc[i],
                "description": frame["description"].iloc[i],
                "true_label": labels[y[i]],
                "predicted_label": labels[predicted[i]],
                "scores": {k: float(s) for k, s in zip(labels, scores[i], strict=True)},
            }
            for i in examples[:EXAMPLES]
        ],
    }


def _word_table(tokens: Sequence[Sequence[str]], y: np.ndarray, size: int) -> tuple[list[str], np.ndarray]:
    """Rows per word and label, words in alphabetical order."""
    counts = Counter((w, int(k)) for row, k in zip(tokens, y, strict=True) for w in set(row))
    words = sorted({w for w, _ in counts})
    table = np.zeros((len(words), size), dtype=np.int64)
    place = {w: i for i, w in enumerate(words)}
    for (w, k), n in counts.items():
        table[place[w], k] = n
    return words, table


def _share(hits: Sequence[bool]) -> float | None:
    return float(np.mean(hits)) if len(hits) else None


def easiness(spec, corpus: Corpus, y, folds, size: int, config, correct: np.ndarray, assets: Sequence[str] | None) -> list[dict[str, Any]]:
    """Simple checks that show how much of the task needs no real model. All on held-out folds."""
    one_word, telling, nearest, hidden = (np.zeros(len(y), dtype=bool) for _ in range(4))
    new_asset, new_asset_word = np.zeros(len(y), dtype=bool), np.zeros(len(y), dtype=bool)
    pattern = config["features"]["token_pattern"]
    asset_words = [tuple(tokenise(a, pattern)) for a in assets] if assets is not None else None
    for fold in range(config["data"]["folds"]):
        train, held = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        words, table = _word_table([corpus.tokens[i] for i in train], y[train], size)
        totals = np.bincount(y[train], minlength=size)
        place = {w: i for i, w in enumerate(words)}

        rest = totals - table
        best = int(np.argmax(table.max(axis=1) + rest.max(axis=1)))
        with_word, without = int(table[best].argmax()), int(rest[best].argmax())
        one_word[held] = [(with_word if words[best] in corpus.tokens[i] else without) == y[i] for i in held]

        purity = table.max(axis=1) / (table.sum(axis=1) + 1)  # +1 keeps one-off words from winning
        for i in held:
            known = sorted({place[w] for w in corpus.tokens[i] if w in place})
            pick = int(table[known[int(np.argmax(purity[known]))]].argmax()) if known else int(totals.argmax())
            telling[i] = pick == y[i]

        features = corpus.fit("word", train)
        near = corpus.matrix(features, held) @ corpus.matrix(features, train).T
        nearest[held] = y[train][np.asarray(near.argmax(axis=1)).ravel()] == y[held]

        strength = table / np.maximum(totals, 1) - rest_share(table, totals)
        gone = {words[i] for k in range(size) for i in np.argsort(-strength[:, k], kind="stable")[:HIDDEN_WORDS]}
        masked = Corpus([[w for w in row if w not in gone] for row in corpus.tokens], corpus.settings)
        kept = masked.fit(spec["features"], train)
        model = fit_estimator(spec, masked.matrix(kept, train), y[train], size, config["seed"], config["threads"])
        hidden[held] = model.scores(masked.matrix(kept, held)).argmax(axis=1) == y[held]

        if asset_words is not None:
            seen = {asset_words[i] for i in train}
            for i in held:
                new_asset[i] = asset_words[i] not in seen
                new_asset_word[i] = any(w not in place for w in asset_words[i])

    missing = "Needs families.csv, which was not given."
    known_assets = asset_words is not None
    return [
        {"name": "Best single word", "value": _share(one_word), "detail": "Accuracy of one yes-or-no word rule, chosen on the training folds."},
        {"name": "Most telling word in each order", "value": _share(telling), "detail": "Accuracy when each order follows its own most one-sided word."},
        {"name": "Nearest neighbour", "value": _share(nearest), "detail": "Accuracy when each order copies the trade of the closest order in the other folds."},
        {"name": "Strongest words hidden", "value": _share(hidden), "detail": f"Accuracy of {spec['id']} after hiding the {HIDDEN_WORDS} strongest words of each trade and training again."},
        {"name": "Orders about an asset not seen in training", "value": _share(new_asset) if known_assets else None, "detail": "Share of held-out orders whose asset is in no training family." if known_assets else missing},
        {"name": "Orders with an unseen asset word", "value": _share(new_asset_word) if known_assets else None, "detail": "Share of held-out orders with at least one asset word that no training order uses." if known_assets else missing},
        {"name": "Accuracy on unseen assets", "value": _share(correct[new_asset]) if known_assets else None, "detail": f"Accuracy of {spec['id']} on the {int(new_asset.sum())} orders whose asset is in no training family." if known_assets else missing},
    ]


def rest_share(table: np.ndarray, totals: np.ndarray) -> np.ndarray:
    """Share of the other labels' rows that use each word."""
    return (table.sum(axis=1, keepdims=True) - table) / np.maximum(totals.sum() - totals, 1)
