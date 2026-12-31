"""Rewrites the measured table in docs/data-card.md from the real data.

Run: python -m trestlesort.data.card
"""

from __future__ import annotations

import csv
import tempfile
from pathlib import Path
from typing import Any

from trestlesort import contracts as c
from trestlesort.data.write import write_data

CARD = c.ROOT / "docs" / "data-card.md"
START = "<!-- measured:start -->"
END = "<!-- measured:end -->"


def _pair(value: dict[str, int]) -> str:
    return f"{value['families']} families, {value['rows']} rows"


def data_rows(folder: Path) -> list[tuple[str, str]]:
    """Facts read back from the written files."""
    eda = c.load_json(folder / c.DATA_FILES["eda"])
    with (folder / c.DATA_FILES["families"]).open(encoding="utf-8", newline="") as handle:
        families = list(csv.DictReader(handle))
    with (folder / c.DATA_FILES["challenge"]).open(encoding="utf-8", newline="") as handle:
        challenge = len(list(csv.DictReader(handle)))
    names = {"all": "All data", "development": "Development part", "test": "Test part"}
    out = [(names[k], _pair(v)) for k, v in eda["counts"].items()]
    out.append(("Families marked ambiguous", str(sum(f["ambiguous"] == "True" for f in families))))
    for task in c.TASKS:
        for label, name in c.label_names(task).items():
            out.append((f"{name}, development", _pair(eda["classes"][task][label])))
    words = eda["description_words"]
    out.append(("Words per description, development", f"{words['min']} to {words['max']}, median {words['median']:g}, mean {words['mean']}"))
    closest = eda["near_duplicates"]["pairs"][0]["similarity"]
    out.append(("Closest pair of families, development", f"{closest:.2f} (limit {eda['near_duplicates']['limit']:.2f})"))
    out += [(f"Check: {check['name']}", check["detail"]) for check in eda["quality_checks"]]
    out.append(("Challenge texts, for reading only", str(challenge)))
    return out


def probe_rows(result: dict[str, Any]) -> list[tuple[str, str]]:
    out = []
    for task, found in result["tasks"].items():
        name = c.load_taxonomy()["tasks"][task]["name"]
        folds = ", ".join(f"{s:.2f}" for s in found["folds"])
        out.append((f"Difficulty probe, {name.lower()}", f"macro F1 {found['macro_f1']:.2f} (folds {folds})"))
    return out


def table(rows: list[tuple[str, str]]) -> str:
    return "\n".join(["| Measure | Value |", "|---|---|", *(f"| {a} | {b} |" for a, b in rows)])


def main() -> None:
    from trestlesort.data.probe import run  # needs scikit-learn

    seed = c.load_config()["seed"]
    with tempfile.TemporaryDirectory() as folder:
        write_data(folder, seed)
        rows = data_rows(Path(folder))
    text = CARD.read_text(encoding="utf-8")
    before, rest = text.split(START)
    after = rest.split(END)[1]
    CARD.write_bytes(f"{before}{START}\n{table(rows + probe_rows(run(seed)))}\n{END}{after}".encode())
    print(f"Updated {CARD.relative_to(c.ROOT).as_posix()}")


if __name__ == "__main__":
    main()
