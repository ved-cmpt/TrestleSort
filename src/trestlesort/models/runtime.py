"""Load an exported release and make suggestions. Needs only NumPy and NLTK."""

from __future__ import annotations

import json
import zipfile
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from trestlesort import contracts as c
from trestlesort.models.features import KINDS, Features, count_terms
from trestlesort.models.review import ReviewRule, review_reasons
from trestlesort.models.text import tokenise

MODEL_FILE = "model.json"
ARRAYS_FILE = "arrays.npz"
BOOSTER_FILE = "booster.json"
REVIEW_FILE = f"{c.MODELS_DIR}/review.json"


class Scorer(Protocol):
    def score(self, columns: np.ndarray, values: np.ndarray) -> np.ndarray: ...


def softmax(margin: np.ndarray) -> np.ndarray:
    raised = np.exp(margin - margin.max())
    return raised / raised.sum()


@dataclass(frozen=True)
class ConstantScorer:
    """Most frequent label: 1 for it, 0 for the rest."""

    values: np.ndarray

    def score(self, columns: np.ndarray, values: np.ndarray) -> np.ndarray:
        return self.values.copy()


@dataclass(frozen=True)
class LinearScorer:
    """Multinomial logistic regression."""

    coefficients: np.ndarray  # labels x terms
    intercepts: np.ndarray

    def score(self, columns: np.ndarray, values: np.ndarray) -> np.ndarray:
        return softmax(self.coefficients[:, columns] @ values + self.intercepts)


@dataclass(frozen=True)
class Trees:
    """Many trees in flat arrays. Children are positions in the same arrays, -1 at a leaf."""

    feature: np.ndarray
    threshold: np.ndarray
    left: np.ndarray
    right: np.ndarray
    roots: np.ndarray

    def leaves(self, goes_left) -> np.ndarray:
        node = self.roots.copy()
        for _ in range(len(self.left) + 1):
            open_ = np.flatnonzero(self.left[node] >= 0)
            if not len(open_):
                return node
            at = node[open_]
            node[open_] = np.where(goes_left(at), self.left[at], self.right[at])
        raise c.ContractError("A tree has a loop")

    def check(self, terms: int) -> None:
        size = len(self.left)
        if not size or any(a.shape != (size,) for a in (self.feature, self.threshold, self.right)):
            raise c.ContractError("Tree arrays differ in length")
        inner = self.left >= 0
        children = np.concatenate([self.left[inner], self.right[inner]])
        if (
            (children < 0).any()
            or (children >= size).any()
            or (self.right[~inner] >= 0).any()
            or (self.feature[inner] < 0).any()
            or (self.feature[inner] >= terms).any()
            or not len(self.roots)
            or (self.roots < 0).any()
            or (self.roots >= size).any()
        ):
            raise c.ContractError("Tree arrays point outside the model")


@dataclass(frozen=True)
class ForestScorer:
    """Random forest: the mean of the label shares in the leaves reached."""

    trees: Trees
    shares: np.ndarray  # nodes x labels
    terms: int

    def score(self, columns: np.ndarray, values: np.ndarray) -> np.ndarray:
        x = np.zeros(self.terms, dtype=np.float32)
        x[columns] = values
        t = self.trees
        return self.shares[t.leaves(lambda at: x[t.feature[at]] <= t.threshold[at])].mean(axis=0)


@dataclass(frozen=True)
class BoostedScorer:
    """XGBoost: leaf values summed per label. A term that is absent follows the default side."""

    trees: Trees  # threshold holds the leaf value at a leaf
    default_left: np.ndarray
    label_of_tree: np.ndarray
    base: np.ndarray
    terms: int

    def score(self, columns: np.ndarray, values: np.ndarray) -> np.ndarray:
        x = np.full(self.terms, np.nan, dtype=np.float32)
        x[columns] = values
        t = self.trees

        def goes_left(at: np.ndarray) -> np.ndarray:
            seen = x[t.feature[at]]
            return np.where(np.isnan(seen), self.default_left[at], seen < t.threshold[at])

        margin = self.base.astype(np.float64)
        np.add.at(margin, self.label_of_tree, t.threshold[t.leaves(goes_left)])
        return softmax(margin)


def read_booster(model: Mapping[str, Any], size: int, terms: int) -> BoostedScorer:
    """Read XGBoost's own JSON model format."""
    learner = model["learner"]
    settings = learner["learner_model_param"]
    booster = learner["gradient_booster"]
    if learner["objective"]["name"] != "multi:softprob" or booster["name"] != "gbtree":
        raise c.ContractError("Unsupported XGBoost model")
    if int(settings["num_class"]) != size or int(settings["num_feature"]) != terms:
        raise c.ContractError("XGBoost model does not match the labels or the vocabulary")
    base = settings["base_score"]
    base = np.array(json.loads(base) if isinstance(base, str) else base, dtype=np.float32).reshape(-1)
    parts: dict[str, list[np.ndarray]] = {k: [] for k in ("feature", "threshold", "left", "right", "default")}
    roots, offset = [], 0
    for tree in booster["model"]["trees"]:
        left, right = (np.array(tree[k], dtype=np.int64) for k in ("left_children", "right_children"))
        if any(tree.get("split_type", ())):
            raise c.ContractError("Unsupported XGBoost split")
        parts["left"].append(np.where(left >= 0, left + offset, -1))
        parts["right"].append(np.where(left >= 0, right + offset, -1))
        parts["feature"].append(np.array(tree["split_indices"], dtype=np.int64))
        parts["threshold"].append(np.array(tree["split_conditions"], dtype=np.float32))
        parts["default"].append(np.array(tree["default_left"], dtype=bool))
        roots.append(offset)
        offset += len(left)
    if not roots:
        raise c.ContractError("The XGBoost model has no trees")
    joined = {k: np.concatenate(v) for k, v in parts.items()}
    label_of_tree = np.array(booster["model"]["tree_info"], dtype=np.int64)
    if (
        len(label_of_tree) != len(roots)
        or set(label_of_tree.tolist()) != set(range(size))
        or len(joined["default"]) != offset
        or not (np.isfinite(joined["threshold"]).all() and np.isfinite(base).all())
        or len(base) not in (1, size)
    ):
        raise c.ContractError("The XGBoost model is not complete")
    trees = Trees(joined["feature"], joined["threshold"], joined["left"], joined["right"], np.array(roots))
    trees.check(terms)
    return BoostedScorer(trees, joined["default"], label_of_tree, np.broadcast_to(base, (size,)).copy(), terms)


# Arrays per family: name -> dtype kind. idf is always there.
ARRAYS = {
    "most_frequent": {"scores": "f"},
    "logistic_regression": {"coefficients": "f", "intercepts": "f"},
    "random_forest": {"feature": "i", "threshold": "f", "left": "i", "right": "i", "roots": "i", "shares": "f"},
    "xgboost": {},
}


@dataclass(frozen=True)
class RuntimeModel:
    task: str
    candidate: str
    labels: tuple[str, ...]
    token_pattern: str
    features: Features
    scorer: Scorer
    known_words: Collection[str]

    def score_tokens(self, tokens: Sequence[str]) -> np.ndarray:
        """One score per label, in label order."""
        counts = count_terms(tokens, self.features.kind, self.features.ngram_range)
        return self.scorer.score(*self.features.row(counts))

    def suggest(self, tokens: Sequence[str]) -> c.Suggestion:
        scores = self.score_tokens(tokens)
        order = np.argsort(-scores, kind="stable")  # equal scores keep the label order
        ranked = tuple((self.labels[i], float(scores[i])) for i in order)
        return c.Suggestion(self.task, ranked[0][0], ranked)  # type: ignore[arg-type]


def _read_arrays(path: Path, family: str) -> dict[str, np.ndarray]:
    expected = {"idf": "f", **ARRAYS[family]}
    with np.load(path, allow_pickle=False) as stored:
        if set(stored.files) != set(expected):
            raise c.ContractError(f"Unexpected arrays in {path.name}")
        arrays = {k: stored[k] for k in expected}
    for name, kind in expected.items():
        if arrays[name].dtype.kind != kind or not np.isfinite(arrays[name]).all():
            raise c.ContractError(f"Array {name!r} has a wrong type or a value that is not finite")
    return arrays


def _shape(arrays: Mapping[str, np.ndarray], name: str, shape: tuple[int, ...]) -> np.ndarray:
    if arrays[name].shape != shape:
        raise c.ContractError(f"Array {name!r} has shape {arrays[name].shape}, expected {shape}")
    return arrays[name]


def _read_model(folder: Path, task: str) -> RuntimeModel:
    info = c.load_json(folder / MODEL_FILE)
    if info["schema_version"] != c.SCHEMA_VERSION:
        raise c.ContractError(f"Unsupported model version {info['schema_version']!r}")
    labels = tuple(info["labels"])
    if info["task"] != task or labels != c.labels(task):
        raise c.ContractError(f"Labels of the {task} model do not match the taxonomy")
    family, terms, settings = info["family"], info["vocabulary"], info["features"]
    if family not in ARRAYS or settings["kind"] not in KINDS:
        raise c.ContractError(f"Unsupported model {family!r}")
    if not terms or not all(isinstance(t, str) for t in terms) or len(set(terms)) != len(terms):
        raise c.ContractError("The vocabulary is empty or has repeated terms")
    low, high = settings["ngram_range"]
    if not 1 <= low <= high <= 10:
        raise c.ContractError("Unsupported n-gram range")
    arrays = _read_arrays(folder / ARRAYS_FILE, family)
    size, count = len(labels), len(terms)
    idf = _shape(arrays, "idf", (count,))
    features = Features(settings["kind"], (low, high), bool(settings["sublinear_tf"]), {t: i for i, t in enumerate(terms)}, idf)
    scorer: Scorer
    if family == "most_frequent":
        scorer = ConstantScorer(_shape(arrays, "scores", (size,)))
    elif family == "logistic_regression":
        scorer = LinearScorer(_shape(arrays, "coefficients", (size, count)), _shape(arrays, "intercepts", (size,)))
    elif family == "random_forest":
        trees = Trees(*(arrays[k] for k in ("feature", "threshold", "left", "right", "roots")))
        trees.check(count)
        scorer = ForestScorer(trees, _shape(arrays, "shares", (len(trees.left), size)), count)
    else:
        scorer = read_booster(c.load_json(folder / BOOSTER_FILE), size, count)
    known = features.words() if features.kind == "word" else frozenset(info["known_words"])
    return RuntimeModel(task, info["candidate"], labels, settings["token_pattern"], features, scorer, known)


def load_model(folder: Path, task: str) -> RuntimeModel:
    """Read one exported model and check its shapes, types and values."""
    try:
        return _read_model(folder, task)
    except c.ContractError:
        raise
    except FileNotFoundError as error:
        raise c.ContractError(f"Missing model file: {task}/{Path(error.filename or '').name}") from None
    except (KeyError, IndexError, TypeError, ValueError, OSError, EOFError, zipfile.BadZipFile) as error:
        raise c.ContractError(f"The {task} model cannot be read: {type(error).__name__}") from error


def _read_checked(root: Path, name: str) -> dict[str, Any]:
    try:
        value = c.load_json(root / name)
    except FileNotFoundError:
        raise c.ContractError(f"Missing release file: {name}") from None
    except ValueError:
        raise c.ContractError(f"Release file is not valid JSON: {name}") from None
    if not isinstance(value, dict):
        raise c.ContractError(f"Release file has the wrong shape: {name}")
    return value


def _read_rule(root: Path, metrics: Mapping[str, Any]) -> ReviewRule:
    try:
        rule = ReviewRule(**_read_checked(root, REVIEW_FILE))
        same = (rule.threshold, rule.min_gap) == (metrics["review"]["threshold"], metrics["review"]["min_gap"])
    except (KeyError, TypeError):
        raise c.ContractError("The review rule is not complete") from None
    if not same:
        raise c.ContractError("The review rule does not match the published metrics")
    return rule


def load_bundle(release_dir: Path) -> c.Bundle:
    """Check the version, sizes and hashes of every file, then load the three models."""
    root = Path(release_dir)
    manifest = _read_checked(root, c.MANIFEST)
    c.check_manifest(manifest)
    c.check_artifacts(root, manifest)
    listed = manifest["artifacts"]
    needed = [c.METRICS, REVIEW_FILE, *(f"{c.MODELS_DIR}/{t}/{f}" for t in c.TASKS for f in (MODEL_FILE, ARRAYS_FILE))]
    for name in needed:
        if name not in listed:
            raise c.ContractError(f"Missing release file: {name}")
    metrics = _read_checked(root, c.METRICS)
    if metrics.get("schema_version") != c.SCHEMA_VERSION:
        raise c.ContractError(f"Unsupported metrics version {metrics.get('schema_version')!r}")
    models: dict[str, Any] = {}
    for task in c.TASKS:
        folder = root / c.MODELS_DIR / task
        booster = f"{c.MODELS_DIR}/{task}/{BOOSTER_FILE}"
        if (root / booster).exists() and booster not in listed:
            raise c.ContractError(f"Release file is not in the manifest: {booster}")
        models[task] = load_model(folder, task)
        if models[task].candidate != manifest["selected"].get(task):
            raise c.ContractError(f"The {task} model is not the selected one")
    models["review"] = _read_rule(root, metrics)
    bundle = c.Bundle(root, manifest, metrics, models)
    predict(bundle, ["warm up"])  # NLTK loads here, not on the first visitor's request
    return bundle


def predict(bundle: c.Bundle, descriptions: list[str]) -> list[c.Prediction]:
    """Three independent suggestions per text, in the order given."""
    if isinstance(descriptions, str):
        raise TypeError("Pass a list of descriptions, not one string")
    out = []
    trade, rule = bundle.models["trade"], bundle.models["review"]
    for text in descriptions:
        if not isinstance(text, str):
            raise TypeError(f"A description must be text, not {type(text).__name__}")
        tokens = tokenise(text, trade.token_pattern)
        if not tokens:
            empty = [c.Suggestion(t, None) for t in c.TASKS]
            out.append(c.Prediction(text, *empty, needs_review=True, review_reasons=("blank",)))
            continue
        made = [bundle.models[t].suggest(tokens) for t in c.TASKS]
        why = review_reasons(tokens, trade.known_words, [s for _, s in made[0].scores], rule)
        out.append(c.Prediction(text, *made, needs_review=bool(why), review_reasons=why))
    return out
