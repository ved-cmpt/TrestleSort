"""Checks that stop a bad data set. Each one returns a short detail or raises."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse

from trestlesort import contracts as c
from trestlesort.data import library
from trestlesort.data.text import normalise, shingles

TRADE_WORDS = re.compile(r"electric|mechanic|plumb|civil|carpent", re.IGNORECASE)
CODES = re.compile(r"\b(WO|F|SITE|C)-\w*\d", re.IGNORECASE)
LABEL_COLUMNS = {task: f"{task}_label" for task in c.TASKS}
# Smallest number of families a class may have in the test part and in each fold.
MIN_FAMILIES = 5


class QualityError(ValueError):
    """The data set must not be used."""


def _fail(message: str) -> None:
    raise QualityError(message)


def _ids(df: pd.DataFrame, bad: pd.Series) -> str:
    return ", ".join(df.loc[bad, "work_order_id"].astype(str).head(5))


def columns(df: pd.DataFrame) -> str:
    if tuple(df.columns) != c.DATASET_COLUMNS:
        _fail(f"Columns do not match the contract: {list(df.columns)}")
    return f"{len(df.columns)} columns in the agreed order"


def no_blanks(df: pd.DataFrame) -> str:
    for name in df.columns:
        if name in ("split", "fold"):
            continue
        bad = df[name].isna() | (df[name].astype(str).str.strip() == "")
        if bad.any():
            _fail(f"Blank {name}: {_ids(df, bad)}")
    empty = df["description"].map(lambda t: not normalise(t))
    if empty.any():
        _fail(f"Description without words: {_ids(df, empty)}")
    return "No blank text and no missing value"


def known_labels(df: pd.DataFrame) -> str:
    for task, name in LABEL_COLUMNS.items():
        bad = ~df[name].isin(c.labels(task))
        if bad.any():
            _fail(f"Unknown {task} label: {sorted(set(df.loc[bad, name]))}")
    return "Every label is in the taxonomy"


def unique_ids(df: pd.DataFrame) -> str:
    bad = df["work_order_id"].duplicated(keep=False)
    if bad.any():
        _fail(f"Repeated work order ID: {_ids(df, bad)}")
    return f"{len(df)} different IDs"


def unique_text(df: pd.DataFrame) -> str:
    bad = df["description"].map(normalise).duplicated(keep=False)
    if bad.any():
        _fail(f"Repeated description: {_ids(df, bad)}")
    return "No description appears twice, ignoring case and punctuation"


def one_label_per_family(df: pd.DataFrame) -> str:
    for task, name in LABEL_COLUMNS.items():
        counts = df.groupby("family_id")[name].nunique()
        if (counts > 1).any():
            _fail(f"Families with more than one {task} label: {list(counts[counts > 1].index[:5])}")
    return "All wordings of a family share their labels"


def all_classes(df: pd.DataFrame) -> str:
    for task, name in LABEL_COLUMNS.items():
        missing = [k for k in c.labels(task) if k not in set(df[name])]
        if missing:
            _fail(f"No rows for {task}: {missing}")
    return "Every trade, issue and review order is present"


def no_fixture(df: pd.DataFrame) -> str:
    bad = (df["label_source"] != c.LABEL_SOURCE) | df["generator_version"].astype(str).str.contains("fixture", case=False)
    if bad.any():
        _fail(f"Fixture or unknown label source: {_ids(df, bad)}")
    return f"Every row says {c.LABEL_SOURCE}"


def text_length(df: pd.DataFrame) -> str:
    limit = c.load_config()["data"]["max_description_chars"]
    longest = int(df["description"].str.len().max())
    if longest > limit:
        _fail(f"Description over {limit} characters: {_ids(df, df['description'].str.len() > limit)}")
    return f"Longest text has {longest} characters, limit {limit}"


def no_giveaways(df: pd.DataFrame) -> str:
    for what, pattern in (("trade name", TRADE_WORDS), ("code", CODES)):
        bad = df["description"].map(lambda t, p=pattern: bool(p.search(t)))
        if bad.any():
            _fail(f"Description contains a {what}: {_ids(df, bad)}")
    return "No trade name and no scenario code in any text"


def family_counts(df: pd.DataFrame) -> str:
    config = c.load_config()["data"]
    per_family = df.groupby("family_id").size()
    if (per_family != config["variants_per_family"]).any():
        _fail(f"Every family needs {config['variants_per_family']} wordings")
    per_trade = df.groupby("trade_label")["family_id"].nunique()
    if per_trade.min() < config["min_families_per_trade"]:
        _fail(f"Too few families: {per_trade.to_dict()}")
    return f"{len(per_family)} families, {per_family.iloc[0]} wordings each, at least {per_trade.min()} families per trade"


def closest_pairs(df: pd.DataFrame, top: int = 10) -> list[dict[str, Any]]:
    """Most alike descriptions from different families, one pair of rows per pair of families."""
    size = c.load_config()["data"]["near_duplicate_shingle"]
    df = df.sort_values("work_order_id")
    sets = [shingles(t, size) for t in df["description"]]
    index = {s: i for i, s in enumerate(sorted(set().union(*sets)))}
    rows = np.repeat(np.arange(len(sets)), [len(s) for s in sets])
    cols = np.array([index[s] for part in sets for s in sorted(part)])
    matrix = sparse.csr_matrix((np.ones(len(rows), dtype=np.int32), (rows, cols)), shape=(len(sets), len(index)))
    shared = np.asarray((matrix @ matrix.T).todense())
    lengths = np.array([len(s) for s in sets])
    similarity = shared / (lengths[:, None] + lengths[None, :] - shared)
    family = df["family_id"].to_numpy()
    similarity[family[:, None] == family[None, :]] = -1.0
    similarity[np.tril_indices(len(sets))] = -1.0
    ids = df["work_order_id"].to_numpy()
    out: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for flat in np.argsort(-similarity, axis=None, kind="stable")[: 200 * top]:
        a, b = divmod(int(flat), len(sets))
        if similarity[a, b] < 0 or len(out) == top:
            break
        if family[a] > family[b]:
            a, b = b, a
        if (family[a], family[b]) in seen:
            continue
        seen.add((family[a], family[b]))
        value = similarity[min(a, b), max(a, b)]
        out.append({"family_a": family[a], "family_b": family[b], "id_a": ids[a], "id_b": ids[b], "similarity": round(float(value), 4)})
    return out


def near_duplicates(df: pd.DataFrame) -> str:
    limit = c.load_config()["data"]["near_duplicate_limit"]
    pairs = closest_pairs(df, top=1)
    if pairs and pairs[0]["similarity"] > limit:
        _fail(f"Families too much alike: {pairs[0]}")
    top = pairs[0]["similarity"] if pairs else 0.0
    return f"Closest pair from different families scores {top:.2f}, limit {limit:.2f}"


def reserved_text(df: pd.DataFrame) -> str:
    """Demo and challenge texts must not be in the data."""
    reserved = {normalise(r["description"]) for r in [*library.demo_inputs(), *library.challenge()]}
    bad = df["description"].map(normalise).isin(reserved)
    if bad.any():
        _fail(f"Demo or challenge text in the data: {_ids(df, bad)}")
    return f"None of the {len(reserved)} demo and challenge texts is in the data"


DATASET_CHECKS: tuple[tuple[str, Callable[[pd.DataFrame], str]], ...] = (
    ("Columns", columns),
    ("No blanks", no_blanks),
    ("Known labels", known_labels),
    ("Unique IDs", unique_ids),
    ("Unique descriptions", unique_text),
    ("One label per family", one_label_per_family),
    ("Every class present", all_classes),
    ("No fixture rows", no_fixture),
    ("Text length", text_length),
    ("No give-away words", no_giveaways),
    ("Family counts", family_counts),
    ("Near duplicates", near_duplicates),
    ("Demo and challenge kept out", reserved_text),
)


def _run(df: pd.DataFrame, checks: tuple[tuple[str, Callable[[pd.DataFrame], str]], ...]) -> list[dict[str, Any]]:
    return [{"name": name, "passed": True, "detail": check(df)} for name, check in checks]


def check_dataset(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Run before the split. Raises QualityError on the first failure."""
    return _run(df, DATASET_CHECKS)


def whole_families(df: pd.DataFrame) -> str:
    if not df["split"].isin(c.SPLITS).all():
        _fail("Rows without a split")
    folds = c.load_config()["data"]["folds"]
    expected = df["split"].eq("test") == df["fold"].eq(-1)
    if not expected.all() or not df["fold"].isin(range(-1, folds)).all():
        _fail("Folds do not match the split")
    parts = df.groupby("family_id")[["split", "fold"]].nunique()
    if (parts > 1).to_numpy().any():
        _fail(f"Families in more than one part: {list(parts[(parts > 1).any(axis=1)].index[:5])}")
    texts = df.assign(text=df["description"].map(normalise)).groupby("text")[["split", "fold"]].nunique()
    if (texts > 1).to_numpy().any():
        _fail("The same text is in more than one part")
    return "Each family and each text is in one part only"


def class_support(df: pd.DataFrame) -> str:
    families = df.drop_duplicates("family_id")
    smallest = None
    for task, name in LABEL_COLUMNS.items():
        counts = families.groupby(["split", "fold", name]).size()
        for part in sorted(set(zip(families["split"], families["fold"], strict=True))):
            for label in c.labels(task):
                n = int(counts.get((*part, label), 0))
                if n < MIN_FAMILIES:
                    _fail(f"Only {n} families for {task} {label} in {part}")
                smallest = n if smallest is None else min(smallest, n)
    return f"At least {smallest} families of every class in the test part and in each fold"


SPLIT_CHECKS = (("Whole families in one part", whole_families), ("Support in every part", class_support))


def check_splits(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Run after the split. Raises QualityError on the first failure."""
    return _run(df, SPLIT_CHECKS)
