"""Writes the five data files. The same seed always gives the same bytes."""

from __future__ import annotations

import csv
import io
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from trestlesort import contracts as c
from trestlesort.data import library
from trestlesort.data.eda import build_eda
from trestlesort.data.generate import build_dataset, build_families
from trestlesort.data.quality import QualityError, check_dataset, check_splits
from trestlesort.data.splits import make_splits

FAMILY_COLUMNS = ("family_id", "trade_label", "issue_label", "priority_label", "asset", "action", "context", "ambiguous")
CHALLENGE_COLUMNS = ("challenge_id", "kind", "description", "note")


def _write_csv(path: Path, rows: Iterable[Mapping[str, Any]], names: Sequence[str]) -> None:
    text = io.StringIO()
    writer = csv.DictWriter(text, names, lineterminator="\n", extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    path.write_bytes(text.getvalue().encode("utf-8"))


def write_data(out_dir: Path | str, seed: int) -> dict[str, Path]:
    """Builds, checks, splits and writes. Nothing is written when a check fails."""
    out_dir = Path(out_dir)
    df = build_dataset(seed)
    checks = check_dataset(df)
    df = make_splits(df, seed)
    checks += check_splits(df)
    families = [f.record() for f in build_families(seed)]
    challenge = library.challenge()
    if len({r["challenge_id"] for r in challenge}) != len(challenge) or not all(r["description"].strip() for r in challenge):
        raise QualityError("Challenge rows need different IDs and some text")
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {key: out_dir / name for key, name in c.DATA_FILES.items()}
    _write_csv(paths["work_orders"], df.to_dict("records"), c.DATASET_COLUMNS)
    _write_csv(paths["families"], families, FAMILY_COLUMNS)
    splits = df[["family_id", "split", "fold"]].drop_duplicates().sort_values("family_id")
    _write_csv(paths["splits"], splits.to_dict("records"), ("family_id", "split", "fold"))
    c.dump_json(paths["eda"], build_eda(df, checks))
    _write_csv(paths["challenge"], challenge, CHALLENGE_COLUMNS)
    return paths
