"""Reads the hand-written source files in data/source."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from trestlesort import contracts as c

SOURCE_DIR = c.ROOT / "data" / "source"
SETTINGS = ("in", "out", "plant", "wash")
# How many lines each scenario needs, by first letter.
LINES = {"S": 2, "F": 2, "A": 2, "H": 1, "V": 1, "N": 1}


class SourceError(ValueError):
    """A hand-written source file breaks its own format."""


@dataclass(frozen=True)
class Scenario:
    trade: str
    issue: str
    asset: str
    action: str
    setting: str
    unclear_because: str
    statements: tuple[str, ...]
    follow_ups: tuple[str, ...]
    asks: tuple[str, ...]
    short: str
    indirect: str
    neighbour: str


@dataclass(frozen=True)
class Cue:
    sentence: str
    inline: str
    short: str


@dataclass(frozen=True)
class Cues:
    fixed: dict[str, tuple[Cue, ...]]
    events: tuple[tuple[str, str], ...]
    days: tuple[tuple[str, str, str], ...]


def _lines(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]


def parse_scenarios(trade: str, lines: list[str]) -> list[Scenario]:
    """A block starts with ``# issue | asset | action | setting [| why it is unclear]``."""
    blocks: list[tuple[list[str], dict[str, list[str]]]] = []
    for number, line in enumerate(lines, 1):
        if not line:
            continue
        if line.startswith("#"):
            blocks.append(([part.strip() for part in line[1:].split("|")], {k: [] for k in LINES}))
            continue
        kind, _, text = line.partition(" ")
        if not blocks or kind not in LINES or not text:
            raise SourceError(f"{trade} line {number}: cannot read {line!r}")
        blocks[-1][1][kind].append(text.strip())
    out = []
    for head, body in blocks:
        if len(head) not in (4, 5) or head[0] not in c.labels("issue") or head[3] not in SETTINGS:
            raise SourceError(f"{trade}: bad heading {head}")
        for kind, count in LINES.items():
            if len(body[kind]) != count:
                raise SourceError(f"{trade}, {head[1]}: needs {count} {kind} lines, has {len(body[kind])}")
        out.append(
            Scenario(
                trade, *head[:4], head[4] if len(head) == 5 else "",
                tuple(body["S"]), tuple(body["F"]), tuple(body["A"]), body["H"][0], body["V"][0], body["N"][0],
            )
        )
    return out


@lru_cache(maxsize=1)
def scenarios() -> tuple[Scenario, ...]:
    out: list[Scenario] = []
    for trade in c.labels("trade"):
        out += parse_scenarios(trade, _lines(SOURCE_DIR / "scenarios" / f"{trade}.txt"))
    keys = [(s.trade, s.issue, s.asset, s.action) for s in out]
    repeated = sorted({k for k in keys if keys.count(k) > 1})
    if repeated:
        raise SourceError(f"Repeated scenarios: {repeated}")
    return tuple(out)


@lru_cache(maxsize=1)
def cues() -> Cues:
    sections: dict[str, list[tuple[str, ...]]] = {}
    current: list[tuple[str, ...]] = []
    for line in _lines(SOURCE_DIR / "priority_cues.txt"):
        if not line or line.startswith("#"):
            continue
        if line.startswith("["):
            current = sections.setdefault(line.strip("[]"), [])
        else:
            current.append(tuple(part.strip() for part in line.split("|")))
    fixed = {p: tuple(Cue(*row) for row in sections[p]) for p in c.labels("priority")}
    return Cues(fixed, tuple(sections["events"]), tuple(sections["days"]))  # type: ignore[arg-type]


@lru_cache(maxsize=1)
def remarks() -> tuple[str, ...]:
    return tuple(line for line in _lines(SOURCE_DIR / "remarks.txt") if line and not line.startswith("#"))


@lru_cache(maxsize=1)
def places() -> dict[str, tuple[tuple[str, str], ...]]:
    out: dict[str, list[tuple[str, str]]] = {"in": [], "out": []}
    for line in _lines(SOURCE_DIR / "places.txt"):
        if line and not line.startswith("#"):
            setting, name, short = (part.strip() for part in line.split("|"))
            out[setting].append((name, short))
    return {k: tuple(v) for k, v in out.items()}


@lru_cache(maxsize=3)
def options(name: str) -> dict[str, Any]:
    """patterns, spelling or verb_swaps."""
    return c.load_json(SOURCE_DIR / f"{name}.json")


def challenge() -> list[dict[str, str]]:
    with (SOURCE_DIR / "challenge.csv").open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def demo_inputs() -> list[dict[str, str]]:
    return c.load_json(SOURCE_DIR / "demo_inputs.json")
