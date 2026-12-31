"""A question asked after the evaluation: do word pairs help or hurt?

python scripts/followup_words.py

The benchmark's "word" features are single words plus word pairs, limited to 5,000 terms.
This tries the same logistic regression on the same development folds with single words
only. It reads no test row, and it changed no model, threshold or published score.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from trestlesort import contracts as c
from trestlesort.models.text import normalise, tokenise

SETS = {"single words": (1, 1), "single words and word pairs": (1, 2)}


def development_rows() -> list[dict[str, str]]:
    path = c.RELEASE_DIR / "data" / c.DATA_FILES["work_orders"]
    with path.open(encoding="utf-8", newline="") as handle:
        return [r for r in csv.DictReader(handle) if r["split"] == "development"]


def fold_scores(rows: list[dict[str, str]], task: str, pairs: tuple[int, int], limit: int | None) -> list[float]:
    config = c.load_config()
    spec = next(m for m in config["candidates"] if m["id"] == "logreg_word_c2")
    pattern = config["features"]["token_pattern"]
    texts = [" ".join(tokenise(normalise(r["description"]), pattern)) for r in rows]
    labels = np.array([r[f"{task}_label"] for r in rows])
    folds = np.array([int(r["fold"]) for r in rows])
    word = config["features"]["word"]
    out = []
    for fold in sorted(set(folds)):
        train, held = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        features = TfidfVectorizer(
            tokenizer=str.split, token_pattern=None, lowercase=False, ngram_range=pairs, min_df=word["min_df"], max_features=limit, sublinear_tf=word["sublinear_tf"]
        )
        model = LogisticRegression(**spec["params"], random_state=config["seed"])
        model.fit(features.fit_transform(pick(texts, train)), labels[train])
        out.append(f1_score(labels[held], model.predict(features.transform(pick(texts, held))), average="macro", labels=list(c.labels(task)), zero_division=0))
    return out


def pick(texts: list[str], where: Iterable[int]) -> list[str]:
    return [texts[i] for i in where]


def main() -> None:
    rows, limit = development_rows(), c.load_config()["features"]["word"]["max_features"]
    print("Mean macro F1 over the four development folds, logistic regression, C 2")
    for task in c.TASKS:
        for name, pairs in SETS.items():
            print(f"{task:9} {name:28} limit {limit:,}: {np.mean(fold_scores(rows, task, pairs, limit)):.3f}")
    print(f"{'trade':9} {'single words and word pairs':28} no limit: {np.mean(fold_scores(rows, 'trade', (1, 2), None)):.3f}")


if __name__ == "__main__":
    main()
