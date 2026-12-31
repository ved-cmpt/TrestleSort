"""Family-level split: one test part, then development folds.

Trade sizes are exact. Issue and review order are spread as evenly as whole families
allow, using labels only: no text, no model and no score is looked at.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Sequence
from itertools import combinations

import pandas as pd

from trestlesort import contracts as c

LABEL_COLUMNS = tuple(f"{task}_label" for task in c.TASKS)


def _groups(row: dict[str, str]) -> list[tuple[str, str]]:
    """The label groups that should be spread evenly: single labels, pairs and all three."""
    t, i, p = (row[name] for name in LABEL_COLUMNS)
    return [("i", i), ("p", p), ("ti", f"{t}/{i}"), ("tp", f"{t}/{p}"), ("ip", f"{i}/{p}"), ("tip", f"{t}/{i}/{p}")]


def _sizes(families: list[dict[str, str]], shares: Sequence[float]) -> dict[tuple[str, int], int]:
    """How many families of each trade go to each part. Left-over places take turns between parts."""
    out = {}
    turn = 0
    for trade, n in sorted(Counter(row["trade_label"] for row in families).items()):
        exact = [round(n * share, 9) for share in shares]
        whole = [int(e) for e in exact]
        order = sorted(range(len(shares)), key=lambda k: (whole[k] - exact[k], (k - turn) % len(shares)))
        for k in order[: n - sum(whole)]:
            whole[k] += 1
            turn = k + 1
        out |= {(trade, k): whole[k] for k in range(len(shares))}
    return out


def _deal(families: pd.DataFrame, shares: Sequence[float], seed: str) -> dict[str, int]:
    """Gives each family a part number. ``shares`` add up to 1.

    Starts from a seeded shuffle with exact trade sizes, then swaps two families of the same
    trade whenever that brings the label counts closer to their even share.
    """
    rows = families.sort_values("family_id").to_dict("records")
    random.Random(seed).shuffle(rows)
    size = Counter(g for row in rows for g in _groups(row))
    groups = [_groups(row) for row in rows]
    room = _sizes(rows, shares)
    part = []
    for row in rows:
        k = next(k for k in range(len(shares)) if room[(row["trade_label"], k)])
        room[(row["trade_label"], k)] -= 1
        part.append(k)
    have = Counter((g, k) for mine, k in zip(groups, part, strict=True) for g in mine)

    def gain(leaving: list[tuple[str, str]], coming: list[tuple[str, str]], k: int) -> float:
        """Fall in squared error, relative to the target, when part ``k`` trades one family for another."""
        total = 0.0
        for old, new in zip(leaving, coming, strict=True):
            if old != new:
                a, b = size[old] * shares[k], size[new] * shares[k]
                total += (2 * (have[(old, k)] - a) - 1) / a - (2 * (have[(new, k)] - b) + 1) / b
        return total

    by_trade: dict[str, list[int]] = {}
    for at, row in enumerate(rows):
        by_trade.setdefault(row["trade_label"], []).append(at)
    improved = True
    while improved:
        improved = False
        for trade in sorted(by_trade):
            for x, y in combinations(by_trade[trade], 2):
                k, m = part[x], part[y]
                if k == m or groups[x] == groups[y] or gain(groups[x], groups[y], k) + gain(groups[y], groups[x], m) <= 1e-6:
                    continue
                have.subtract([(g, k) for g in groups[x]] + [(g, m) for g in groups[y]])
                part[x], part[y] = m, k
                have.update([(g, m) for g in groups[x]] + [(g, k) for g in groups[y]])
                improved = True
    return {row["family_id"]: k for row, k in zip(rows, part, strict=True)}


def make_splits(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Same rows and order, with ``split`` and ``fold`` filled in. Whole families only."""
    config = c.load_config()["data"]
    families = df[["family_id", *LABEL_COLUMNS]].drop_duplicates()
    if families["family_id"].duplicated().any():
        raise ValueError("A family has more than one label for the same task")
    test_share = config["test_fraction"]
    held = _deal(families, [1 - test_share, test_share], f"{seed}/test")
    development = families[families["family_id"].map(held) == 0]
    folds = _deal(development, [1 / config["folds"]] * config["folds"], f"{seed}/folds")
    out = df.copy()
    out["split"] = [c.SPLITS[held[f]] for f in df["family_id"]]
    out["fold"] = [folds.get(f, -1) for f in df["family_id"]]
    return out
