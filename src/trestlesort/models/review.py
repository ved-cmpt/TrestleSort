"""When a suggestion goes to a person, and how the score threshold is chosen."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from trestlesort import contracts as c


@dataclass(frozen=True, slots=True)
class ReviewRule:
    threshold: float | None
    min_gap: float
    min_tokens: int
    min_known_tokens: int

    @classmethod
    def from_config(cls, review: Mapping[str, Any], threshold: float | None) -> ReviewRule:
        return cls(threshold, review["min_gap"], review["min_tokens"], review["min_known_tokens"])


def input_reasons(tokens: Sequence[str], known: Collection[str], rule: ReviewRule) -> tuple[str, ...]:
    if not tokens:
        return ("blank",)
    out = []
    if len(tokens) < rule.min_tokens:
        out.append("too_short")
    if sum(t in known for t in set(tokens)) < rule.min_known_tokens:
        out.append("unknown_words")
    return tuple(out)


def top_and_gap(scores: Sequence[float]) -> tuple[float, float]:
    first, second = sorted((float(s) for s in scores), reverse=True)[:2]
    return first, first - second


def review_reasons(
    tokens: Sequence[str], known: Collection[str], scores: Sequence[float], rule: ReviewRule
) -> tuple[str, ...]:
    """Every reason that applies, in the order of REVIEW_REASONS. Empty means accepted."""
    out = list(input_reasons(tokens, known, rule))
    if out == ["blank"]:
        return ("blank",)
    top, gap = top_and_gap(scores)
    if rule.threshold is not None and top < rule.threshold:
        out.append("low_score")
    if gap < rule.min_gap:
        out.append("close_call")
    if rule.threshold is None:
        out.append("no_threshold")
    return tuple(out)


def threshold_sweep(
    scores: np.ndarray, correct: np.ndarray, clean: np.ndarray, review: Mapping[str, Any]
) -> tuple[list[dict[str, Any]], float | None]:
    """Try each grid value on development scores. ``clean`` marks rows without an input reason.

    Returns the sweep and the qualifying threshold with the highest coverage, the lower one
    on a tie, or None when nothing qualifies.
    """
    pairs = np.array([top_and_gap(row) for row in scores]).reshape(-1, 2)
    usable = clean & (pairs[:, 1] >= review["min_gap"])
    sweep = []
    for threshold in sorted(review["threshold_grid"]):
        kept = usable & (pairs[:, 0] >= threshold)
        accepted = int(kept.sum())
        accuracy = float(correct[kept].sum() / accepted) if accepted else None
        qualifies = accuracy is not None and accuracy >= review["target_accuracy"] and accepted >= review["min_accepted"]
        sweep.append(
            {
                "threshold": threshold,
                "accepted": accepted,
                "coverage": accepted / len(scores) if len(scores) else None,
                "accuracy": accuracy,
                "qualifies": qualifies,
            }
        )
    good = [s for s in sweep if s["qualifies"]]
    best = max(good, key=lambda s: (s["accepted"], -s["threshold"])) if good else None
    return sweep, best["threshold"] if best else None


def review_stats(true: np.ndarray, predicted: np.ndarray, reasons: Sequence[tuple[str, ...]], size: int) -> dict[str, Any]:
    """REVIEW_STATS of the contract. Labels are positions in the label order."""
    from trestlesort.models.metrics import summarise

    kept = np.array([not r for r in reasons], dtype=bool)
    rows, accepted = len(reasons), int(kept.sum())
    coverage = accepted / rows if rows else None
    part = summarise(true[kept], predicted[kept], [str(i) for i in range(size)]) if accepted else None
    return {
        "rows": rows,
        "accepted": accepted,
        "coverage": coverage,
        "review_share": None if coverage is None else 1 - coverage,
        "accuracy_accepted": part and part["accuracy"],
        "macro_f1_accepted": part and part["macro_f1"],
        "error_rate_accepted": part and 1 - part["accuracy"],
        "reasons": {code: n for code in c.REVIEW_REASONS if (n := sum(code in r for r in reasons))},
    }
