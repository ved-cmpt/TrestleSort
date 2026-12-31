"""Family-level split: one test part, then development folds.

Trade sizes are exact. Issue and review order are spread as evenly as whole families
allow, using labels only: no text, no model and no score is looked at.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Sequence

import pandas as pd

from trestlesort import contracts as c

LABEL_COLUMNS = tuple(f"{task}_label" for task in c.TASKS)


def _deal(families: pd.DataFrame, shares: Sequence[float], seed: str) -> dict[str, int]:
    """Gives each family a part number. ``shares`` add up to 1."""
    rng = random.Random(seed)
    parts = range(len(shares))
    order = families.sort_values("family_id").to_dict("records")
    rng.shuffle(order)
    # Groups whose shares are kept even. Smaller groups are harder, so they are placed first.
    def groups(row: dict[str, str]) -> list[tuple[str, ...]]:
        t, i, p = (row[k] for k in LABEL_COLUMNS)
        return [("t", t), ("ti", t, i), ("tp", t, p), ("ip", i, p), ("p", p), ("i", i), ("tip", t, i, p)]

    size = Counter(g for row in order for g in groups(row))
    room: dict[tuple[str, int], int] = {}
    turn = 0
    for trade in c.labels("trade"):
        n = size[("t", trade)]
        exact = [n * s for s in shares]
        whole = [int(e + 1e-9) for e in exact]
        # Left-over places go to the largest remainder, taking turns between trades on a tie.
        for k in sorted(parts, key=lambda k: (-round(exact[k] - whole[k], 9), (k - turn) % len(shares)))[: n - sum(whole)]:
            whole[k] += 1
            turn = k + 1
        room |= {(trade, k): whole[k] for k in parts}
    have: Counter[tuple[object, ...]] = Counter()
    out = {}
    order.sort(key=lambda row: (size[("p", row["priority_label"])], size[("tp", row["trade_label"], row["priority_label"])]))
    for row in order:
        mine = groups(row)

        def need(k: int, mine: list[tuple[str, ...]] = mine) -> float:
            return round(sum((size[g] * shares[k] - have[(*g, k)]) / (size[g] * shares[k]) for g in mine), 9)

        open_parts = [k for k in parts if room[(row["trade_label"], k)] > 0]
        best = max(need(k) for k in open_parts)
        chosen = rng.choice([k for k in open_parts if need(k) == best])
        room[(row["trade_label"], chosen)] -= 1
        have.update((*g, chosen) for g in mine)
        out[row["family_id"]] = chosen
    return out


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
