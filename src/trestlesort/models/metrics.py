"""Classification measures. Labels are positions in the fixed label order; 0/0 counts as 0."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

MEASURES = ("macro_f1", "weighted_f1", "accuracy")


def confusion_matrix(true: np.ndarray, predicted: np.ndarray, size: int) -> np.ndarray:
    """True labels as rows, predicted labels as columns."""
    return np.bincount(np.asarray(true) * size + np.asarray(predicted), minlength=size * size).reshape(size, size)


def _divide(top: np.ndarray, bottom: np.ndarray) -> np.ndarray:
    top, bottom = np.broadcast_arrays(np.asarray(top, float), np.asarray(bottom, float))
    return np.divide(top, bottom, out=np.zeros(top.shape), where=bottom > 0)


def class_scores(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precision, recall, F1 and support. Accepts a stack of matrices as well."""
    hit = np.diagonal(matrix, axis1=-2, axis2=-1)
    called, support = matrix.sum(axis=-2), matrix.sum(axis=-1)
    return _divide(hit, called), _divide(hit, support), _divide(2 * hit, called + support), support


def summarise(true: np.ndarray, predicted: np.ndarray, labels: Sequence[str]) -> dict[str, Any]:
    if not len(true):
        raise ValueError("No rows to score")
    matrix = confusion_matrix(true, predicted, len(labels))
    precision, recall, f1, support = class_scores(matrix)
    return {
        "macro_f1": float(f1.mean()),
        "weighted_f1": float((f1 * support).sum() / support.sum()),
        "accuracy": float(np.trace(matrix) / support.sum()),
        "per_class": [
            {"label": k, "precision": float(p), "recall": float(r), "f1": float(f), "support": int(s)}
            for k, p, r, f, s in zip(labels, precision, recall, f1, support, strict=True)
        ],
        "confusion": matrix.tolist(),
    }


def mean_and_std(folds: Sequence[dict[str, Any]]) -> tuple[dict[str, float], dict[str, float]]:
    """Over folds, with the population standard deviation."""
    values = {k: np.array([f[k] for f in folds], dtype=float) for k in MEASURES}
    return {k: float(v.mean()) for k, v in values.items()}, {k: float(v.std(ddof=0)) for k, v in values.items()}


def family_interval(
    true: np.ndarray, predicted: np.ndarray, families: Sequence[str], size: int, settings: dict[str, Any], seed: int
) -> dict[str, Any]:
    """Percentile interval for macro F1. Whole families are drawn with replacement, in id order."""
    names, group = np.unique(np.asarray(families, dtype=str), return_inverse=True)
    each = np.zeros((len(names), size, size), dtype=np.int64)
    np.add.at(each, (group, true, predicted), 1)
    rng = np.random.default_rng(seed)
    drawn = rng.integers(0, len(names), size=(settings["resamples"], len(names)))
    macro = np.array([class_scores(each[pick].sum(axis=0))[2].mean() for pick in drawn])
    tail = (1 - settings["level"]) / 2
    low, high = np.quantile(macro, [tail, 1 - tail])
    return {
        "metric": "macro_f1",
        "low": float(low),
        "high": float(high),
        "level": settings["level"],
        "method": settings["method"],
        "resamples": settings["resamples"],
    }
