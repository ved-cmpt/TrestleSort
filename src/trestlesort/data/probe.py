"""Difficulty probe: how much can a plain model learn, and from which words?

Development rows only, folds by family, features fitted inside each fold. It is used to
find shortcuts in the generator, not to choose or report a model. Needs scikit-learn,
so the package does not import it.

Run: python -m trestlesort.data.probe
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from trestlesort import contracts as c
from trestlesort.data.generate import build_dataset
from trestlesort.data.splits import make_splits


def _model(texts: list[str], y: np.ndarray) -> tuple[TfidfVectorizer, LogisticRegression]:
    features = c.load_config()["features"]
    word = features["word"]
    vectors = TfidfVectorizer(
        token_pattern=features["token_pattern"], ngram_range=tuple(word["ngram_range"]),
        min_df=word["min_df"], max_features=word["max_features"], sublinear_tf=True,
    )
    model = LogisticRegression(C=2.0, max_iter=1000, class_weight="balanced")
    model.fit(vectors.fit_transform(texts), y)
    return vectors, model


def out_of_fold(dev: pd.DataFrame, task: str) -> tuple[np.ndarray, list[float]]:
    """Predictions for every development row and macro F1 per fold."""
    y = dev[f"{task}_label"].to_numpy()
    guess = np.empty(len(dev), dtype=object)
    scores = []
    for fold in sorted(dev["fold"].unique()):
        held = (dev["fold"] == fold).to_numpy()
        vectors, model = _model(list(dev.loc[~held, "description"]), y[~held])
        guess[held] = model.predict(vectors.transform(dev.loc[held, "description"]))
        scores.append(float(f1_score(y[held], guess[held], labels=list(c.labels(task)), average="macro", zero_division=0)))
    return guess, scores


def strongest(dev: pd.DataFrame, task: str, top: int = 15) -> dict[str, list[str]]:
    vectors, model = _model(list(dev["description"]), dev[f"{task}_label"].to_numpy())
    names = vectors.get_feature_names_out()
    return {k: [str(names[i]) for i in np.argsort(-w, kind="stable")[:top]] for k, w in zip(model.classes_, model.coef_, strict=True)}


def label_words(dev: pd.DataFrame) -> list[dict[str, Any]]:
    """How far the plain label words give the answer away."""
    stems = {
        "issue": {"installation": "install", "inspection": "inspect", "repair": "repair", "replacement": "replac"},
        "priority": {"routine": "routine", "scheduled": "schedul", "expedited": "expedit"},
    }
    out = []
    for task, words in stems.items():
        for label, stem in words.items():
            has = dev["description"].map(lambda t, s=stem: bool(re.search(rf"\b{s}", t, re.IGNORECASE)))
            own = dev[f"{task}_label"] == label
            rows = int(has.sum())
            out.append(
                {"task": task, "label": label, "rows": rows,
                 "share_of_label": round(float((has & own).sum() / own.sum()), 3),
                 "precision": round(float((has & own).sum() / rows), 3) if rows else None}
            )
    return out


def run(seed: int) -> dict[str, Any]:
    df = make_splits(build_dataset(seed), seed)
    dev = df[df["split"] == "development"].reset_index(drop=True)
    out: dict[str, Any] = {"tasks": {}, "label_words": label_words(dev)}
    for task in c.TASKS:
        guess, scores = out_of_fold(dev, task)
        truth = dev[f"{task}_label"].to_numpy()
        mixed: dict[tuple[str, str], int] = defaultdict(int)
        for t, g in zip(truth, guess, strict=True):
            if t != g:
                mixed[(t, g)] += 1
        out["tasks"][task] = {
            "macro_f1": round(float(np.mean(scores)), 3),
            "folds": [round(s, 3) for s in scores],
            "wrong": int((truth != guess).sum()),
            "mixed": sorted(mixed.items(), key=lambda kv: (-kv[1], kv[0]))[:6],
            "strongest": strongest(dev, task),
        }
    return out


def main() -> None:
    result = run(c.load_config()["seed"])
    for task, found in result["tasks"].items():
        print(f"\n{task}: macro F1 {found['macro_f1']} by fold {found['folds']}, {found['wrong']} wrong")
        for (true, guess), n in found["mixed"]:
            print(f"  {true} taken for {guess}: {n}")
        for label, words in found["strongest"].items():
            print(f"  {label}: {', '.join(words)}")
    print("\nlabel words")
    for row in result["label_words"]:
        print(f"  {row}")


if __name__ == "__main__":
    main()
