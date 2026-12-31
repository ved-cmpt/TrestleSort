"""Summaries for the data page. Text statistics read development rows only."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

import pandas as pd

from trestlesort import contracts as c
from trestlesort.data.quality import closest_pairs
from trestlesort.data.text import normalise

# Words too common to say anything. Kept short on purpose.
COMMON = frozenset(
    "a an and are as at be but by for from has have in is it its it's no not of off on or our out so that the then "
    "there there's they this to up us was we when will with you your one do can i if into over all".split()
)
BIN = 5


def _count(part: pd.DataFrame) -> dict[str, int]:
    return {"rows": len(part), "families": int(part["family_id"].nunique())}


def build_eda(df: pd.DataFrame, checks: list[dict[str, Any]], top: int = 15) -> dict[str, Any]:
    config = c.load_config()
    dev = df[df["split"] == "development"]
    words = sorted(len(t.split()) for t in dev["description"])
    n = len(words)
    median = (words[(n - 1) // 2] + words[n // 2]) / 2
    token = re.compile(config["features"]["token_pattern"])
    top_tokens = {}
    for trade in c.labels("trade"):
        seen: Counter[str] = Counter()
        for text in dev.loc[dev["trade_label"] == trade, "description"]:
            seen.update({w for w in token.findall(text.lower()) if w not in COMMON})
        ranked = sorted(seen.items(), key=lambda kv: (-kv[1], kv[0]))[:top]
        top_tokens[trade] = [{"token": w, "rows": k} for w, k in ranked]
    missing = {}
    for name in c.DATASET_COLUMNS:
        missing[name] = int((df[name].isna() | (df[name].astype(str).str.strip() == "")).sum())
    data = config["data"]
    lows = range(words[0] // BIN * BIN, words[-1] + 1, BIN)
    return {
        "counts": {"all": _count(df), **{s: _count(df[df["split"] == s]) for s in c.SPLITS}},
        "classes": {t: {k: _count(dev[dev[f"{t}_label"] == k]) for k in c.labels(t)} for t in c.TASKS},
        "trade_by_issue": {
            t: {i: _count(dev[(dev["trade_label"] == t) & (dev["issue_label"] == i)]) for i in c.labels("issue")}
            for t in c.labels("trade")
        },
        "description_words": {
            "bins": [{"low": a, "high": a + BIN - 1, "rows": sum(a <= w < a + BIN for w in words)} for a in lows],
            "min": words[0],
            "median": median,
            "mean": round(sum(words) / n, 2),
            "max": words[-1],
        },
        "top_tokens": top_tokens,
        "missing": missing,
        "near_duplicates": {
            "method": f"Shared runs of {data['near_duplicate_shingle']} characters (Jaccard), different families, development rows",
            "limit": data["near_duplicate_limit"],
            "pairs": closest_pairs(dev),
        },
        "quality_checks": checks,
    }


def new_words(texts: list[str], known: set[str]) -> set[str]:
    """Words that are not in ``known``: typing slips and shorthand show up here."""
    return {w for t in texts for w in normalise(t).split()} - known
