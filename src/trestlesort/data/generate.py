"""Turns the scenario library into six wordings per family.

Every random draw comes from ``random.Random`` seeded with a string, one generator per
purpose, so adding a scenario to one trade does not reshuffle another.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd

from trestlesort import contracts as c
from trestlesort.data import library
from trestlesort.data.library import Cue, Scenario
from trestlesort.data.text import lower_first, normalise, upper_first

BASES = (("statement", 0), ("statement", 1), ("ask", 0), ("ask", 1), ("short", 0), ("indirect", 0))
SITES = tuple(f"SITE-{letter}{number}" for letter in "KLMN" for number in range(1, 5))
FIRST_DAY = datetime(2026, 3, 2, tzinfo=timezone.utc)
PLACE_RATE = {"statement": 0.35, "ask": 0.35, "short": 0.45, "indirect": 0.30}
NO_CUE = Cue("", "", "")
# An inline cue that starts with one of these follows a comma. Any other is a clause of its own.
JOINERS = frozenset("ahead along any as at before between by for in next on one ready so some to when whenever".split())


@dataclass(frozen=True)
class Family:
    family_id: str
    scenario: Scenario
    priority: str
    cue: Cue
    cue_name: str
    place: tuple[str, str]

    def record(self) -> dict[str, Any]:
        s = self.scenario
        return {
            "family_id": self.family_id,
            "trade_label": s.trade,
            "issue_label": s.issue,
            "priority_label": self.priority,
            "asset": s.asset,
            "action": s.action,
            "context": f"{self.place[0]}; {self.cue_name}",
            "ambiguous": bool(s.unclear_because),
        }


def _shares(total: int, weights: dict[str, float]) -> dict[str, int]:
    """Whole numbers that add up to ``total``, largest remainder first."""
    exact = {k: total * w for k, w in weights.items()}
    out = {k: int(v + 1e-9) for k, v in exact.items()}
    for k in sorted(exact, key=lambda k: (out[k] - exact[k], list(weights).index(k)))[: total - sum(out.values())]:
        out[k] += 1
    return out


def _priorities(trade: str, group: dict[str, int], weights: dict[str, float], seed: int) -> dict[str, list[str]]:
    """Review orders for one trade, spread over its issues. The trade's own total is exact.

    Every trade goes through the same steps, so review order says nothing about trade.
    """
    rng = random.Random(f"{seed}/priority/{trade}")
    left = _shares(sum(group.values()), weights)
    out: dict[str, list[str]] = {}
    for issue, count in group.items():
        out[issue] = [p for p, w in weights.items() for _ in range(int(count * w + 1e-9))]
        for p in out[issue]:
            left[p] -= 1
    spare = [p for p, n in left.items() for _ in range(n)]
    rng.shuffle(spare)
    for issue, count in group.items():
        while len(out[issue]) < count:
            out[issue].append(spare.pop())
        rng.shuffle(out[issue])
    return out


def _cue(priority: str, number: int, rng: random.Random) -> tuple[Cue, str]:
    """``number`` counts families of this review order, so the whole list of cues is used evenly."""
    data = library.cues()
    pool = data.fixed[priority]
    cue = pool[number % len(pool)]
    if priority != "scheduled":
        return cue, cue.short
    event, brief = rng.choice(data.events)
    on, by, short = rng.choice(data.days)
    words = {"event": event, "Event": upper_first(event), "brief": brief, "on": on, "by": by, "By": upper_first(by), "short": short}
    filled = Cue(*(part.format(**words) for part in (cue.sentence, cue.inline, cue.short)))
    return filled, f"{brief}, {by}"


def build_families(seed: int) -> list[Family]:
    """One record per scenario, with its review order, cue and building, sorted by family_id."""
    weights = c.load_config()["data"]["priority_weights"]
    rng = random.Random(f"{seed}/families")
    made: list[tuple[Scenario, str]] = []
    for trade in c.labels("trade"):
        mine = [s for s in library.scenarios() if s.trade == trade]
        group = {i: sum(s.issue == i for s in mine) for i in c.labels("issue")}
        orders = _priorities(trade, group, weights, seed)
        made += [(s, orders[s.issue].pop()) for s in mine]
    rng.shuffle(made)
    seen = dict.fromkeys(c.labels("priority"), 0)
    out = []
    for number, (scenario, priority) in enumerate(made, 1):
        cue, name = _cue(priority, seen[priority], rng)
        seen[priority] += 1
        place = rng.choice(library.places()["out" if scenario.setting == "out" else "in"])
        out.append(Family(f"F-{number:04d}", scenario, priority, cue, name, place))
    return out


def _end(text: str) -> str:
    return text if text[-1] in ".?!" else text + "."


def _comma(first: str, second: str) -> str:
    """Joins an inline cue. A sentence inside ``first`` needs a full stop, not a comma."""
    if not second:
        return first
    starts_clause = second.split()[0] not in JOINERS
    link = " - " if starts_clause or ". " in first or "?" in first else ", "
    return first.rstrip(".") + link + second


class _Writer:
    """Renders one wording from a shared sentence pattern."""

    def __init__(self, family: Family, rng: random.Random):
        self.family = family
        self.rng = rng
        self.patterns = library.options("patterns")

    def _slot(self, name: str, base: int, cue: Cue, place: tuple[str, str]) -> str:
        s, rng = self.family.scenario, self.rng
        joined = name.split("+")
        text = {
            "S": lambda: s.statements[base],
            "F": lambda: s.follow_ups[base],
            "A": lambda: self.ask(base),
            "Q": lambda: rng.choice(self.patterns["questions"]).format(ask=lower_first(self.ask(base))),
            "P": lambda: rng.choice(self.patterns["polite"]).format(ask=lower_first(self.ask(base))),
            "V": lambda: s.indirect,
            "H": lambda: s.short,
            "N": lambda: s.neighbour,
            "R": lambda: rng.choice(library.remarks()),
            "C": lambda: cue.sentence,
            "k": lambda: cue.short,
        }[joined[0]]()
        for part in joined[1:]:
            if part == "f":
                text += rng.choice([", ", " - "]) + s.follow_ups[base]
            elif part == "l":
                text += f", {place[1] if joined[0] == 'H' else place[0].removeprefix('the ')}"
            elif part == "c":
                text = _comma(text, cue.inline)
            elif part == "k" and cue.short:
                text += rng.choice([", ", " - ", ". ", " / "]) + cue.short
            elif part == "H":
                text = f"{text} - {s.short}" if text else s.short
        return text

    def ask(self, base: int) -> str:
        text = self.family.scenario.asks[base]
        swaps = library.options("verb_swaps")
        if self.rng.random() < swaps["rate"]:
            for old, new in swaps[self.family.scenario.issue]:
                if text.startswith(old):
                    return new + text[len(old) :]
        return text

    def render(self, kind: str, base: int) -> str:
        rng, family = self.rng, self.family
        cue = family.cue
        if family.priority == "routine" and rng.random() < self.patterns["routine_without_cue"]:
            cue = NO_CUE
        with_place = rng.random() < PLACE_RATE[kind]
        choices = [p for p in self.patterns[kind] if with_place == bool(re.search(r"L|l", p))]
        names = rng.choice(choices).split()
        parts = [self._slot(n, base, cue, family.place) for n in names if n != "L"]
        parts = [p for p in parts if p]
        if kind == "short":
            text = ". ".join(parts)
            return f"{family.place[1]}: {text}" if "L" in names else text
        text = " ".join(_end(upper_first(p)) for p in parts)
        if "L" not in names:
            return text
        place = upper_first(family.place[0].removeprefix("the "))
        return f"{place}{rng.choice([': ', ' - '])}{lower_first(text)}"


def _typo(word: str, rng: random.Random) -> str:
    """Swap, drop or double one inner letter."""
    at = rng.randrange(1, len(word) - 2)
    way = rng.randrange(3)
    if way == 0:
        return word[:at] + word[at + 1] + word[at] + word[at + 2 :]
    if way == 1:
        return word[:at] + word[at + 1 :]
    return word[: at + 1] + word[at] + word[at + 1 :]


def _misspell(text: str, rng: random.Random) -> str:
    known = library.options("spelling")["misspellings"]
    words = re.findall(r"[A-Za-z']+", text)
    listed = sorted({w for w in words if w in known})
    if listed and rng.random() < 0.7:
        word = rng.choice(listed)
        new = rng.choice(known[word])
    else:
        long = sorted({w for w in words if len(w) >= 5 and w.islower() and w.isalpha()})
        if not long:
            return text
        word = rng.choice(long)
        new = _typo(word, rng)
    return re.sub(rf"(?<![\w']){re.escape(word)}(?![\w'])", new, text, count=1)


def add_noise(text: str, rng: random.Random) -> str:
    """Typing slips, shorthand and missing capitals. The same rates for every label."""
    noise = library.options("spelling")
    if rng.random() < noise["shorthand_rate"]:
        for old, new in noise["shorthand"].items():
            text = re.sub(rf"(?<![\w']){old}(?![\w'])", new, text)
    if rng.random() < noise["typo_rate"]:
        text = _misspell(text, rng)
        if rng.random() < noise["second_typo_rate"] / noise["typo_rate"]:
            text = _misspell(text, rng)
    if rng.random() < noise["lowercase_rate"]:
        text = text.lower().rstrip(".")
    return text


def _descriptions(family: Family, seed: int) -> list[str]:
    s = family.scenario
    out: list[str] = []
    for kind, base in BASES:
        rng = random.Random(f"{seed}/text/{s.trade}/{s.issue}/{s.asset}/{kind}/{base}")
        text = add_noise(_Writer(family, rng).render(kind, base), rng)
        if normalise(text) in {normalise(t) for t in out}:
            raise library.SourceError(f"{s.trade}, {s.asset}: two wordings came out the same")
        out.append(text)
    return out


def _opened_at(rng: random.Random) -> str:
    day = FIRST_DAY + timedelta(days=rng.randrange(290))
    return (day + timedelta(minutes=5 * rng.randrange(6 * 12, 18 * 12))).isoformat()


def build_rows(families: list[Family], seed: int) -> list[dict[str, Any]]:
    version = c.load_config()["data"]["generator_version"]
    rows = []
    for family in families:
        labels = family.record()
        for text in _descriptions(family, seed):
            rows.append({**{k: labels[k] for k in ("family_id", "trade_label", "issue_label", "priority_label")}, "description": text})
    rng = random.Random(f"{seed}/ids")
    rng.shuffle(rows)
    out = []
    for number, row in enumerate(rows, 1):
        row |= {
            "work_order_id": f"WO-{number:04d}",
            "site_id": rng.choice(SITES),
            "opened_at": _opened_at(rng),
            "label_source": c.LABEL_SOURCE,
            "generator_version": version,
            "split": "",
            "fold": -1,
        }
        out.append({k: row[k] for k in c.DATASET_COLUMNS})
    return out


def build_dataset(seed: int) -> pd.DataFrame:
    """Every wording of every family, sorted by work_order_id. No split yet."""
    return pd.DataFrame(build_rows(build_families(seed), seed), columns=list(c.DATASET_COLUMNS))
