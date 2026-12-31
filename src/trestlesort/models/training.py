"""Fit candidates and export the chosen ones. Labels are positions in the fixed label order."""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from trestlesort import contracts as c
from trestlesort.models.features import Features, count_terms
from trestlesort.models.runtime import ARRAYS_FILE, BOOSTER_FILE, MODEL_FILE
from trestlesort.models.text import tokenise


class Corpus:
    """Tokens and term counts per row. Nothing here is learned from the rows."""

    def __init__(self, tokens: Sequence[Sequence[str]], settings: Mapping[str, Any]):
        self.tokens = [list(t) for t in tokens]
        self.settings = settings
        self._counts: dict[str, list[Counter[str]]] = {}

    @classmethod
    def from_texts(cls, texts: Iterable[str], settings: Mapping[str, Any]) -> Corpus:
        return cls([tokenise(t, settings["token_pattern"]) for t in texts], settings)

    def counts(self, kind: str, rows: Iterable[int]) -> list[Counter[str]]:
        if kind not in self._counts:
            span = self.settings[kind]["ngram_range"]
            self._counts[kind] = [count_terms(t, kind, span) for t in self.tokens]
        return [self._counts[kind][i] for i in rows]

    def fit(self, kind: str, rows: Iterable[int]) -> Features:
        return Features.fit(self.counts(kind, rows), kind, self.settings[kind])

    def matrix(self, features: Features, rows: Iterable[int]):
        return features.matrix(self.counts(features.kind, rows))


@dataclass(frozen=True)
class Estimator:
    """A fitted model whose score columns are always the full label order."""

    family: str
    size: int
    present: np.ndarray  # label positions seen in training, rising
    model: Any = field(repr=False)

    def scores(self, matrix) -> np.ndarray:
        out = np.zeros((matrix.shape[0], self.size))
        if self.family == "most_frequent":
            out[:, self.model] = 1.0
        elif matrix.shape[0]:
            out[:, self.present] = self.model.predict_proba(matrix)
        return out


def fit_estimator(spec: Mapping[str, Any], matrix, y: np.ndarray, size: int, seed: int, threads: int) -> Estimator:
    present, local = np.unique(y, return_inverse=True)
    family, params = spec["family"], spec["params"]
    if family == "most_frequent" or len(present) == 1:
        return Estimator("most_frequent", size, present, int(np.argmax(np.bincount(y, minlength=size))))
    if family == "logistic_regression":
        from sklearn.linear_model import LogisticRegression

        model = LogisticRegression(**params, random_state=seed)
    elif family == "random_forest":
        from sklearn.ensemble import RandomForestClassifier

        model = RandomForestClassifier(**params, random_state=seed, n_jobs=threads)
    elif family == "xgboost":
        from xgboost import XGBClassifier

        model = XGBClassifier(**params, objective="multi:softprob", random_state=seed, n_jobs=threads)
    else:
        raise ValueError(f"Unknown model family {family!r}")
    model.fit(matrix, local)
    # The columns of predict_proba must stand for labels 0, 1, 2... in that order.
    head = matrix[:50]
    named = np.asarray(model.classes_)[model.predict_proba(head).argmax(axis=1)]
    if not np.array_equal(model.classes_, np.arange(len(present))) or not np.array_equal(named, model.predict(head)):
        raise RuntimeError(f"Scores of {spec['id']} do not line up with the labels")
    return Estimator(family, size, present, model)


@dataclass(frozen=True)
class FittedPipeline:
    spec: Mapping[str, Any]
    features: Features
    estimator: Estimator
    known_words: Collection[str]

    def scores(self, corpus: Corpus, rows: Iterable[int]) -> np.ndarray:
        return self.estimator.scores(corpus.matrix(self.features, rows))


def fit_pipeline(spec: Mapping[str, Any], corpus: Corpus, rows: Sequence[int], y: np.ndarray, size: int, config: Mapping[str, Any]) -> FittedPipeline:
    """Vocabulary, weights and estimator from ``rows`` only."""
    features = corpus.fit(spec["features"], rows)
    words = features if features.kind == "word" else corpus.fit("word", rows)
    estimator = fit_estimator(spec, corpus.matrix(features, rows), y[rows], size, config["seed"], config["threads"])
    return FittedPipeline(spec, features, estimator, words.words())


def _forest_arrays(model: Any) -> dict[str, np.ndarray]:
    parts: dict[str, list[np.ndarray]] = {k: [] for k in ("feature", "threshold", "left", "right", "shares")}
    roots, offset = [], 0
    for tree in (e.tree_ for e in model.estimators_):
        inner = tree.children_left >= 0
        parts["left"].append(np.where(inner, tree.children_left + offset, -1))
        parts["right"].append(np.where(inner, tree.children_right + offset, -1))
        parts["feature"].append(np.where(inner, tree.feature, 0))
        parts["threshold"].append(np.where(inner, tree.threshold, 0.0))
        shares = tree.value[:, 0, :]
        parts["shares"].append(shares / shares.sum(axis=1, keepdims=True))
        roots.append(offset)
        offset += tree.node_count
    out = {k: np.concatenate(v) for k, v in parts.items()}
    return {**{k: v.astype(np.int32) if v.dtype.kind == "i" else v for k, v in out.items()}, "roots": np.array(roots, np.int32)}


def export_model(fitted: FittedPipeline, folder: Path, task: str, token_pattern: str) -> None:
    """Write JSON and plain arrays. No pickle, so loading can never run code."""
    labels, estimator, features = c.labels(task), fitted.estimator, fitted.features
    if len(estimator.present) != len(labels):
        raise ValueError(f"The {task} training rows do not cover every label")
    folder.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {"idf": features.idf}
    if estimator.family == "most_frequent":
        arrays["scores"] = np.eye(len(labels))[estimator.model]
    elif estimator.family == "logistic_regression":
        arrays |= {"coefficients": estimator.model.coef_, "intercepts": estimator.model.intercept_}
    elif estimator.family == "random_forest":
        arrays |= _forest_arrays(estimator.model)
    else:
        (folder / BOOSTER_FILE).write_bytes(bytes(estimator.model.get_booster().save_raw("json")))
    np.savez_compressed(folder / ARRAYS_FILE, **arrays)
    info = {
        "schema_version": c.SCHEMA_VERSION,
        "task": task,
        "candidate": fitted.spec["id"],
        "family": estimator.family,
        "params": fitted.spec["params"],
        "labels": list(labels),
        "features": {
            "kind": features.kind,
            "ngram_range": list(features.ngram_range),
            "sublinear_tf": features.sublinear_tf,
            "token_pattern": token_pattern,
        },
        "vocabulary": list(features.vocabulary),
    }
    if features.kind == "char":
        info["known_words"] = sorted(fitted.known_words)
    c.dump_json(folder / MODEL_FILE, info)
