"""TF-IDF features. The same code fits the training folds and serves the public app."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

KINDS = ("word", "char")


def count_terms(tokens: Sequence[str], kind: str, ngram_range: Sequence[int]) -> Counter[str]:
    """Word n-grams join tokens with a space. Character n-grams run over the same joined text."""
    low, high = ngram_range
    if kind == "char":
        text = f" {' '.join(tokens)} " if tokens else ""
        return Counter(text[i : i + n] for n in range(low, high + 1) for i in range(len(text) - n + 1))
    return Counter(" ".join(tokens[i : i + n]) for n in range(low, high + 1) for i in range(len(tokens) - n + 1))


@dataclass(frozen=True)
class Features:
    kind: str
    ngram_range: tuple[int, int]
    sublinear_tf: bool
    vocabulary: Mapping[str, int]  # term -> column, columns in alphabetical order
    idf: np.ndarray

    @classmethod
    def fit(cls, counts: Iterable[Counter[str]], kind: str, settings: Mapping[str, Any]) -> Features:
        rows = 0
        documents: Counter[str] = Counter()
        totals: Counter[str] = Counter()
        for row in counts:
            rows += 1
            documents.update(row.keys())
            totals.update(row)
        terms = [t for t, n in documents.items() if n >= settings["min_df"]]
        if not terms:
            raise ValueError(f"No {kind} term appears in {settings['min_df']} rows")
        # Most used terms first, then alphabetical, so the cut at max_features is repeatable.
        terms = sorted(sorted(terms, key=lambda t: (-totals[t], t))[: settings["max_features"]])
        found = np.array([documents[t] for t in terms], dtype=np.float64)
        idf = np.log((1 + rows) / (1 + found)) + 1
        low, high = settings["ngram_range"]
        return cls(kind, (low, high), settings["sublinear_tf"], {t: i for i, t in enumerate(terms)}, idf)

    def row(self, counts: Mapping[str, int]) -> tuple[np.ndarray, np.ndarray]:
        """Columns in rising order and their weights, scaled to length 1."""
        found = sorted((self.vocabulary[t], n) for t, n in counts.items() if t in self.vocabulary)
        columns = np.array([c for c, _ in found], dtype=np.int64)
        tf = np.array([n for _, n in found], dtype=np.float64)
        if not found:
            return columns, tf
        values = (1 + np.log(tf) if self.sublinear_tf else tf) * self.idf[columns]
        return columns, values / np.sqrt(np.sum(values * values))

    def matrix(self, counts: Iterable[Mapping[str, int]]):
        """The rows as one sparse matrix, for training."""
        from scipy.sparse import csr_matrix

        made = [self.row(c) for c in counts]
        ends = np.cumsum([0, *(len(c) for c, _ in made)])
        columns = np.concatenate([c for c, _ in made]) if made else np.empty(0, np.int64)
        values = np.concatenate([v for _, v in made]) if made else np.empty(0)
        return csr_matrix((values, columns, ends), shape=(len(made), len(self.idf)))

    def words(self) -> frozenset[str]:
        """Single words in a word vocabulary."""
        return frozenset(t for t in self.vocabulary if " " not in t)
