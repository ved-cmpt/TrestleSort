"""Independent check of a release folder.

    python scripts/verify_release.py --release release
    python scripts/verify_release.py --release runs/fixture --allow-fixture

Prints one line per check (PASS, FAIL or NOTE) and exits 1 if anything failed.

Every number is worked out again here from the released rows and predictions. The
arithmetic follows the definitions in contracts.py and shares no code with the training
package. Only the reload check calls the public ``load_bundle`` and ``predict``.

Tolerances
    metrics      1e-9 against metrics.json
    score lists  1e-6 between the CSV files and the copies in metrics.json
    score sums   1e-4 from 1
    reload       parity_tolerance in config/run.json
    interval     0.01 + 0.4 x the bootstrap standard deviation. The check draws its own
                 random families, so the limits agree closely but never exactly.

A test fixture leaves some parts empty on purpose. Those checks print NOTE.
"""

from __future__ import annotations

import argparse
import csv
import getpass
import hashlib
import io
import json
import math
import os
import re
import socket
import subprocess
import sys
import unicodedata
import zipfile
from collections import Counter, defaultdict
from collections.abc import Callable
from datetime import datetime
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from trestlesort import contracts as c  # noqa: E402

EXACT = 1e-9
SCORE = 1e-6
SCORE_SUM = 1e-4
BOOTSTRAP_DRAWS = 4000
AVERAGES = ("macro_f1", "weighted_f1", "accuracy")
TRAINING_PACKAGES = ("mlflow", "sklearn", "xgboost", "skops")
MIN_FAMILIES, MIN_FAMILIES_PER_TRADE, MIN_ROWS = 200, 40, 1200
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")


class Failed(Exception):
    """One or more problems found by a check."""


class Note(Exception):
    """The check does not apply here. The message says why."""


class Problems(list):
    def expect(self, ok: bool, message: str) -> None:
        if not ok:
            self.append(message)

    def same(self, found: Any, wanted: Any, where: str, tolerance: float = EXACT) -> None:
        if not close(found, wanted, tolerance):
            self.append(f"{where}: stored {found!r}, recomputed {wanted!r}")

    def done(self, detail: str) -> str:
        if self:
            extra = f" (and {len(self) - 6} more)" if len(self) > 6 else ""
            raise Failed("; ".join(self[:6]) + extra)
        return detail


def close(a: Any, b: Any, tolerance: float) -> bool:
    if isinstance(a, bool) or isinstance(b, bool) or not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
        return a == b
    return math.isfinite(a) and math.isfinite(b) and abs(a - b) <= tolerance


# Arithmetic ---------------------------------------------------------------------------


def count_pairs(true: np.ndarray, pred: np.ndarray, size: int) -> np.ndarray:
    """Rows are true labels, columns are predicted labels."""
    return np.bincount(true * size + pred, minlength=size * size).reshape(size, size)


def class_scores(table: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precision, recall and F1 for the last two axes. 0/0 counts as 0."""
    hits = np.diagonal(table, axis1=-2, axis2=-1).astype(float)
    called, support = table.sum(axis=-2), table.sum(axis=-1)

    def ratio(top: np.ndarray, bottom: np.ndarray) -> np.ndarray:
        return np.divide(top, bottom, out=np.zeros_like(top, dtype=float), where=bottom > 0)

    return ratio(hits, called), ratio(hits, support), ratio(2 * hits, called + support)


def summarise(table: np.ndarray, order: tuple[str, ...]) -> dict[str, Any]:
    precision, recall, f1 = class_scores(table)
    support = table.sum(axis=1)
    rows = int(support.sum())
    return {
        "macro_f1": float(f1.sum() / len(order)),
        "weighted_f1": float((f1 * support).sum() / rows),
        "accuracy": float(np.trace(table) / rows),
        "per_class": [
            {"label": k, "precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i]), "support": int(support[i])}
            for i, k in enumerate(order)
        ],
        "confusion": table.tolist(),
    }


def mean_and_spread(values: list[float]) -> tuple[float, float]:
    mean = math.fsum(values) / len(values)
    return mean, math.sqrt(math.fsum((v - mean) ** 2 for v in values) / len(values))


def family_bootstrap(
    families: list[str], true: np.ndarray, pred: np.ndarray, size: int, level: float, seed: int, draws: int = BOOTSTRAP_DRAWS
) -> tuple[float, float, float]:
    """Percentile interval for macro F1 when whole families are drawn with replacement."""
    names = sorted(set(families))
    slot = np.array([names.index(f) for f in families])
    tables = np.zeros((len(names), size, size))
    np.add.at(tables, (slot, true, pred), 1)
    weights = np.random.default_rng(seed).multinomial(len(names), [1 / len(names)] * len(names), size=draws)
    macro = class_scores(np.tensordot(weights, tables, axes=1))[2].mean(axis=1)
    tail = (1 - level) / 2
    low, high = np.quantile(macro, [tail, 1 - tail])
    return float(low), float(high), float(macro.std())


def pick_candidate(candidates: list[dict[str, Any]], near_tie: float) -> str:
    """Simplest candidate within ``near_tie`` of the best mean macro F1."""
    best = max(k["mean"]["macro_f1"] for k in candidates)
    near = [k for k in candidates if best - k["mean"]["macro_f1"] <= near_tie + 1e-12]
    return min(near, key=lambda k: (k["complexity"], -k["mean"]["macro_f1"]))["id"]


# Text rules ---------------------------------------------------------------------------


def plain(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split()).lower()


def tokens(text: str, pattern: str) -> list[str]:
    return re.findall(pattern, plain(text))


def word_vocabulary(texts: list[list[str]], word: dict[str, Any]) -> set[str]:
    """Terms a word model keeps: n-grams in min_df rows, then the most frequent ones."""
    rows, total = Counter(), Counter()
    low, high = word["ngram_range"]
    for words in texts:
        grams = [" ".join(words[i : i + n]) for n in range(low, high + 1) for i in range(len(words) - n + 1)]
        total.update(grams)
        rows.update(set(grams))
    kept = sorted((g for g in rows if rows[g] >= word["min_df"]), key=lambda g: (-total[g], g))
    return set(kept[: word["max_features"]])


def expected_build_id(artifacts: dict[str, dict[str, Any]]) -> str:
    """metrics.json carries the id itself, so it is left out, like the manifest."""
    lines = [f"{name} {artifacts[name]['sha256']}" for name in sorted(artifacts) if name not in (c.METRICS, c.MANIFEST)]
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()[:12]


# Release ------------------------------------------------------------------------------


class Predictions:
    def __init__(self, rows: list[dict[str, str]], order: tuple[str, ...]):
        self.rows = rows
        self.order = order
        self.ids = [r["work_order_id"] for r in rows]
        self.families = [r["family_id"] for r in rows]
        self.true = np.array([order.index(r["true_label"]) for r in rows], dtype=int)
        self.pred = np.array([order.index(r["predicted_label"]) for r in rows], dtype=int)
        self.scores = np.array([[float(r[f"score_{k}"]) for k in order] for r in rows]).reshape(len(rows), len(order))

    def __len__(self) -> int:
        return len(self.rows)

    def table(self, mask: np.ndarray | None = None) -> np.ndarray:
        mask = np.ones(len(self), dtype=bool) if mask is None else mask
        return count_pairs(self.true[mask], self.pred[mask], len(self.order))


class Release:
    def __init__(self, root: Path, allow_fixture: bool = False, config_dir: Path | None = None):
        self.root = root.resolve()
        self.allow_fixture = allow_fixture
        self.own_config = config_dir is not None
        self.config_dir = config_dir or c.CONFIG_DIR
        self.config = c.load_json(self.config_dir / "run.json")

    def json(self, name: str) -> Any:
        return c.load_json(self.root / name)

    def csv(self, name: str) -> list[dict[str, str]]:
        return self.table(name)[1]

    def table(self, name: str) -> tuple[list[str], list[dict[str, str]]]:
        with (self.root / name).open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
        if any(None in r or None in r.values() for r in rows):
            raise Failed(f"{name}: a row has the wrong number of fields")
        return list(reader.fieldnames or []), rows

    manifest = cached_property(lambda self: self.json(c.MANIFEST))
    metrics = cached_property(lambda self: self.json(c.METRICS))
    studies = cached_property(lambda self: self.json(c.STUDIES))
    rows = cached_property(lambda self: self.csv(f"data/{c.DATA_FILES['work_orders']}"))
    by_id = cached_property(lambda self: {r["work_order_id"]: r for r in self.rows})
    files = cached_property(lambda self: sorted(p for p in self.root.rglob("*") if p.is_file()))

    @property
    def is_fixture(self) -> bool:
        return self.manifest.get("fixture") is not False

    def split(self, name: str) -> list[dict[str, str]]:
        return [r for r in self.rows if r["split"] == name]

    @cached_property
    def oof(self) -> dict[tuple[str, str], Predictions]:
        return {k: v for t in c.TASKS for k, v in self._group(c.oof_file(t), t).items()}

    @cached_property
    def test(self) -> dict[tuple[str, str], Predictions]:
        return {k: v for t in c.TASKS for k, v in self._group(c.test_file(t), t).items()}

    def _group(self, name: str, task: str) -> dict[tuple[str, str], Predictions]:
        groups: dict[str, list[dict[str, str]]] = defaultdict(list)
        for row in self.csv(name):
            groups[row["candidate"]].append(row)
        return {(task, k): Predictions(v, c.labels(task)) for k, v in groups.items()}

    # Review rules, shared by the sweep, statistics and flag checks

    def _training_tokens(self, fold: int | None) -> list[list[str]]:
        pattern = self.config["features"]["token_pattern"]
        return [tokens(r["description"], pattern) for r in self.split("development") if fold is None or int(r["fold"]) != fold]

    @cached_property
    def _known(self) -> dict[int | None, set[str]]:
        """Word vocabulary per fold, from the other folds. None is for test rows: all development rows."""
        folds = [None, *range(self.config["data"]["folds"])]
        return {f: word_vocabulary(self._training_tokens(f), self.config["features"]["word"]) for f in folds}

    def reasons(self, made: Predictions, threshold: float | None, folds: bool) -> list[set[str]]:
        rule = self.config["review"]
        top = np.sort(made.scores, axis=1)[:, ::-1]
        out = []
        for i, row in enumerate(made.rows):
            words = tokens(self.by_id[row["work_order_id"]]["description"], self.config["features"]["token_pattern"])
            why: set[str] = set()
            if threshold is None:
                why.add("no_threshold")
            elif top[i, 0] < threshold:
                why.add("low_score")
            if top[i, 0] - top[i, 1] < rule["min_gap"]:
                why.add("close_call")
            if len(words) < rule["min_tokens"]:
                why.add("too_short" if words else "blank")
            known = self._known[int(row["fold"]) if folds else None]
            if len(set(words) & known) < rule["min_known_tokens"]:
                why.add("unknown_words")
            out.append(why)
        return out

    def review_problems(self, part: str) -> Problems:
        """Compare one part of metrics.review with the rule applied to the stored scores."""
        bad = Problems()
        review = self.metrics["review"]
        chosen = self.metrics["tasks"]["trade"]["selected"]
        made = (self.test if part == "test" else self.oof)["trade", chosen]
        if part == "sweep":
            rule = self.config["review"]
            bad.expect([s["threshold"] for s in review["sweep"]] == rule["threshold_grid"], "sweep: thresholds differ from the configured grid")
            for item in review["sweep"]:
                kept = np.array([not w for w in self.reasons(made, item["threshold"], folds=True)])
                accepted, right = int(kept.sum()), int((kept & (made.true == made.pred)).sum())
                accuracy = right / accepted if accepted else None
                where = f"sweep {item['threshold']}"
                bad.same(item["accepted"], accepted, f"{where} accepted")
                bad.same(item["coverage"], accepted / len(made), f"{where} coverage")
                bad.same(item["accuracy"], accuracy, f"{where} accuracy")
                good = accepted >= rule["min_accepted"] and accuracy is not None and accuracy >= rule["target_accuracy"]
                bad.same(item["qualifies"], good, f"{where} qualifies")
            return bad
        why = self.reasons(made, review["threshold"], folds=part == "development")
        kept = np.array([not w for w in why])
        accepted = int(kept.sum())
        accuracy = float((made.true == made.pred)[kept].mean()) if accepted else None
        wanted = {
            "rows": len(made),
            "accepted": accepted,
            "coverage": accepted / len(made),
            "review_share": 1 - accepted / len(made),
            "accuracy_accepted": accuracy,
            "macro_f1_accepted": summarise(made.table(kept), made.order)["macro_f1"] if accepted else None,
            "error_rate_accepted": None if accuracy is None else 1 - accuracy,
        }
        for key, value in wanted.items():
            bad.same(review[part][key], value, f"{part} {key}")
        counts = Counter(code for w in why for code in w)
        stored = {k: v for k, v in review[part]["reasons"].items() if v}
        bad.expect(stored == dict(counts), f"{part} reasons: stored {stored}, recomputed {dict(counts)}")
        if part == "test":
            for row, expected in zip(made.rows, why, strict=True):
                found = split_reasons(row["review_reasons"])
                ok = set(found) == expected and len(found) == len(expected) and flag(row["needs_review"]) == bool(expected)
                bad.expect(ok, f"{row['work_order_id']}: stored reasons {found}, recomputed {sorted(expected)}")
        return bad


def split_reasons(text: str) -> list[str]:
    return text.split("|") if text else []


def flag(text: str) -> bool | None:
    return {"true": True, "false": False}.get(text.lower())


# Checks -------------------------------------------------------------------------------

CHECKS: dict[str, Callable[[Release], str]] = {}


def check(name: str) -> Callable:
    def add(function: Callable[[Release], str]) -> Callable[[Release], str]:
        CHECKS[name] = function
        return function

    return add


@check("manifest.schema")
def _(r: Release) -> str:
    c.check_manifest(r.manifest)
    bad = Problems()
    for name, value in ((c.METRICS, r.metrics), (c.STUDIES, r.studies)):
        bad.expect(value.get("schema_version") == c.SCHEMA_VERSION, f"{name}: unsupported version {value.get('schema_version')!r}")
        bad.expect(value.get("fixture") is r.manifest["fixture"], f"{name}: fixture flag differs from the manifest")
    datetime.fromisoformat(r.manifest["created_at"])
    return bad.done(f"version {c.SCHEMA_VERSION}")


@check("manifest.files")
def _(r: Release) -> str:
    bad = Problems()
    listed = r.manifest["artifacts"]
    needed = [f"data/{n}" for n in c.DATA_FILES.values()] + [c.METRICS, c.STUDIES, c.QUEUE, c.DEMO_INPUTS, c.RUN_SUMMARY]
    needed += [f(t) for t in c.TASKS for f in (c.oof_file, c.test_file)]
    for name in needed:
        bad.expect(name in listed, f"{name} is not listed")
    if not r.is_fixture:
        for task in c.TASKS:
            bad.expect(any(n.startswith(f"{c.MODELS_DIR}/{task}/") for n in listed), f"no model files for {task}")
    for name, expected in listed.items():
        path = r.root / name
        if not path.is_file():
            bad.append(f"{name} is missing")
        elif path.stat().st_size != expected["bytes"]:
            bad.append(f"{name}: {path.stat().st_size} bytes, manifest says {expected['bytes']}")
        elif c.sha256_file(path) != expected["sha256"]:
            bad.append(f"{name}: hash differs from the manifest")
    return bad.done(f"{len(listed)} files, sizes and hashes match")


@check("manifest.unlisted")
def _(r: Release) -> str:
    extra = {p.relative_to(r.root).as_posix() for p in r.files} - set(r.manifest["artifacts"]) - {c.MANIFEST}
    return Problems(f"{name} is not in the manifest" for name in sorted(extra)).done("no extra files")


@check("manifest.build_id")
def _(r: Release) -> str:
    bad = Problems()
    bad.same(r.metrics["build_id"], r.manifest["build_id"], "build id in metrics.json")
    bad.done("")
    if r.is_fixture and r.manifest["build_id"] == "fixture":
        raise Note("a fixture has no build id")
    wanted = expected_build_id(r.manifest["artifacts"])
    bad.same(r.manifest["build_id"], wanted, "build id")
    return bad.done(wanted)


@check("manifest.agrees")
def _(r: Release) -> str:
    bad = Problems()
    dev, test = r.split("development"), r.split("test")
    counts = {"rows": len(r.rows), "families": len({x["family_id"] for x in r.rows})}
    for name, part in (("development", dev), ("test", test)):
        counts |= {f"{name}_rows": len(part), f"{name}_families": len({x["family_id"] for x in part})}
    bad.expect(r.manifest["counts"] == counts, f"manifest counts {r.manifest['counts']}, recomputed {counts}")
    bad.expect(r.metrics["counts"] == counts, f"metrics counts {r.metrics['counts']}, recomputed {counts}")
    for task in c.TASKS:
        info = r.metrics["tasks"][task]
        bad.expect(info["labels"] == list(c.labels(task)) == r.manifest["labels"][task], f"{task}: label order differs")
        bad.expect(info["selected"] == r.manifest["selected"].get(task), f"{task}: manifest and metrics name different models")
    bad.expect(r.manifest["seed"] == r.config["seed"], "seed differs from the configuration")
    bad.expect(r.is_fixture or bool(r.manifest["packages"]), "no package versions recorded")
    return bad.done(f"{counts['rows']} rows, {counts['families']} families, {counts['test_rows']} test rows")


@check("manifest.inputs")
def _(r: Release) -> str:
    if r.is_fixture:
        raise Note("a fixture does not depend on the real inputs")
    now, bad = c.input_hashes(), Problems()
    for name in ("config", "source_data"):
        bad.expect(r.manifest["inputs"].get(name) == now[name], f"{name} changed since the release was built")
    bad.done("")
    late = [name for name in ("code", "requirements") if r.manifest["inputs"].get(name) != now[name]]
    if late:
        raise Note(f"{' and '.join(late)} changed since the release was built")
    return "configuration, source data, code and requirements unchanged"


@check("content.fixture")
def _(r: Release) -> str:
    signs = []
    if r.manifest.get("fixture") is not False or r.metrics.get("fixture") is not False or r.studies.get("fixture") is not False:
        signs.append("marked as a fixture")
    if any(x["label_source"] == c.FIXTURE_LABEL_SOURCE or x["generator_version"] == "fixture" for x in r.rows):
        signs.append("holds fixture rows")
    if "fixture" in (r.manifest.get("build_id"), r.metrics.get("build_id")) or r.json(c.RUN_SUMMARY).get("fixture"):
        signs.append("has a fixture build id or run summary")
    if signs and r.allow_fixture:
        raise Note("test fixture accepted on request, not a result")
    return Problems(["this is a test fixture: " + ", ".join(signs)] if signs else []).done("no fixture content")


@check("content.placeholder")
def _(r: Release) -> str:
    pattern = re.compile(r"\b(lorem ipsum|placeholder|todo|tbd|not measured yet)\b", re.I)
    bad = Problems()
    for path in r.files:
        if path.suffix in {".json", ".csv", ".md", ".txt"} and (hit := pattern.search(path.read_text(encoding="utf-8"))):
            bad.append(f"{path.relative_to(r.root).as_posix()} contains {hit[0]!r}")
    return bad.done("no placeholder text")


@check("content.no_pickle")
def _(r: Release) -> str:
    bad = Problems()

    def look(name: str, data: bytes) -> None:
        if Path(name).suffix.lower() in {".pkl", ".pickle", ".joblib", ".dill", ".pt", ".model"} or re.match(rb"\x80[\x02-\x05]", data):
            bad.append(f"{name} is a pickle")
        elif data[:6] == b"\x93NUMPY":
            try:
                np.load(io.BytesIO(data), allow_pickle=False)
            except ValueError:
                bad.append(f"{name} holds pickled objects")
        elif data[:4] == b"PK\x03\x04":
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                for member in archive.namelist():
                    look(f"{name}:{member}", archive.read(member))

    for path in r.files:
        look(path.relative_to(r.root).as_posix(), path.read_bytes())
    return bad.done("no pickled objects")


@check("content.private")
def _(r: Release) -> str:
    generic = {"user", "root", "admin", "runner", "app", "appuser", "localhost"}
    names = {n for n in (getpass.getuser(), socket.gethostname()) if len(n) > 3 and n.lower() not in generic}
    text = [r"\b[A-Za-z]:(?:\\+|/(?!/))\w", r"(?<![\w.])/(?:home|Users|root|tmp|var|mnt|opt|private|workspace)/", r"file://", r"[\w.+-]+@[\w-]+\.[a-z]{2,}"]
    binary = [r"[\\/](?:home|Users)[\\/]+\w"]
    own = [re.escape(str(Path.home())), re.escape(Path.home().as_posix()), *(rf"\b{re.escape(n)}\b" for n in names)]
    bad = Problems()

    def look(name: str, data: bytes) -> None:
        if data[:4] == b"PK\x03\x04":
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                for member in archive.namelist():
                    look(f"{name}:{member}", archive.read(member))
            return
        patterns = (binary if b"\0" in data else text) + own
        if hit := re.search("|".join(patterns), data.decode("utf-8", "replace"), re.I if b"\0" not in data else 0):
            bad.append(f"{name} contains a computer path, address or user name near position {hit.start()}")

    for path in r.files:
        look(path.relative_to(r.root).as_posix(), path.read_bytes())
    return bad.done("no computer paths, addresses or user names")


@check("data.columns")
def _(r: Release) -> str:
    columns, _ = r.table(f"data/{c.DATA_FILES['work_orders']}")
    bad = Problems()
    bad.expect(columns == list(c.DATASET_COLUMNS), f"columns are {columns}")
    return bad.done(f"{len(columns)} columns in order")


@check("data.values")
def _(r: Release) -> str:
    bad = Problems()
    folds = {str(f) for f in range(r.config["data"]["folds"])}
    for x in r.rows:
        where = x["work_order_id"]
        for task in c.TASKS:
            bad.expect(x[f"{task}_label"] in c.labels(task), f"{where}: unknown {task} {x[f'{task}_label']!r}")
        bad.expect(x["split"] in c.SPLITS, f"{where}: unknown split {x['split']!r}")
        bad.expect(x["fold"] in (folds if x["split"] == "development" else {"-1"}), f"{where}: fold {x['fold']!r} does not fit split {x['split']!r}")
        bad.expect(bool(re.fullmatch(r"F-\d{4,}", x["family_id"])), f"{where}: odd family id {x['family_id']!r}")
        bad.expect(bool(x["site_id"]) and bool(x["generator_version"]), f"{where}: empty site or generator version")
        try:
            aware = datetime.fromisoformat(x["opened_at"]).utcoffset() is not None
        except ValueError:
            aware = False
        bad.expect(aware, f"{where}: opened_at is not an ISO time with offset")
    return bad.done("all labels, splits, folds and times are valid")


@check("data.ids")
def _(r: Release) -> str:
    ids = [x["work_order_id"] for x in r.rows]
    bad = Problems(f"{k} appears {n} times" for k, n in Counter(ids).items() if n > 1)
    bad.expect(all(re.fullmatch(r"WO-\d{4,}", k) for k in ids), "an id does not look like WO-0001")
    bad.expect(ids == sorted(ids, key=lambda k: int(k[3:]) if k[3:].isdigit() else 0), "rows are not sorted by id")
    return bad.done(f"{len(ids)} unique ids")


@check("data.text")
def _(r: Release) -> str:
    limit, bad = r.config["data"]["max_description_chars"], Problems()
    for x in r.rows:
        bad.expect(bool(plain(x["description"])), f"{x['work_order_id']}: blank description")
        bad.expect(len(x["description"]) <= limit, f"{x['work_order_id']}: longer than {limit} characters")
    return bad.done("no blank or oversized description")


@check("data.duplicates")
def _(r: Release) -> str:
    bad = Problems()
    seen: dict[str, dict[str, str]] = {}
    words: dict[str, dict[str, str]] = {}
    for x in r.rows:
        first = seen.setdefault(plain(x["description"]), x)
        if first is not x:
            bad.append(f"{x['work_order_id']} repeats {first['work_order_id']}")
            continue
        other = words.setdefault(" ".join(re.findall(r"\w+", plain(x["description"]))), x)
        bad.expect(other["family_id"] == x["family_id"], f"{x['work_order_id']} has the same words as {other['work_order_id']} in another family")
    return bad.done("no repeated description")


@check("data.families")
def _(r: Release) -> str:
    bad = Problems()
    listed = {f["family_id"]: f for f in r.csv(f"data/{c.DATA_FILES['families']}")}
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for x in r.rows:
        groups[x["family_id"]].append(x)
    bad.expect(set(listed) == set(groups), "families.csv and work_orders.csv name different families")
    for name, members in groups.items():
        for task in c.TASKS:
            found = {m[f"{task}_label"] for m in members}
            bad.expect(len(found) == 1, f"{name}: mixed {task} labels {sorted(found)}")
            if name in listed and len(found) == 1:
                bad.expect(listed[name][f"{task}_label"] in found, f"{name}: families.csv has another {task} label")
    return bad.done(f"{len(groups)} families with one label per task")


@check("data.label_source")
def _(r: Release) -> str:
    wanted = c.FIXTURE_LABEL_SOURCE if r.is_fixture else c.LABEL_SOURCE
    found = Counter(x["label_source"] for x in r.rows)
    bad = Problems()
    bad.expect(set(found) == {wanted}, f"found {dict(found)}, expected only {wanted!r}")
    return bad.done(wanted)


@check("data.size")
def _(r: Release) -> str:
    if r.is_fixture:
        raise Note("a fixture is small on purpose")
    trades = Counter({x["family_id"]: x["trade_label"] for x in r.rows}.values())
    bad = Problems()
    bad.expect(len(r.rows) >= MIN_ROWS, f"{len(r.rows)} rows, at least {MIN_ROWS} needed")
    bad.expect(sum(trades.values()) >= MIN_FAMILIES, f"{sum(trades.values())} families, at least {MIN_FAMILIES} needed")
    for trade in c.labels("trade"):
        bad.expect(trades[trade] >= MIN_FAMILIES_PER_TRADE, f"{trade}: {trades[trade]} families, at least {MIN_FAMILIES_PER_TRADE} needed")
    return bad.done(f"{len(r.rows)} rows, {sum(trades.values())} families, smallest trade {min(trades.values())}")


@check("data.eda")
def _(r: Release) -> str:
    eda, bad = r.json(f"data/{c.DATA_FILES['eda']}"), Problems()
    bad.expect(set(c.EDA_KEYS) <= set(eda), f"missing keys {sorted(set(c.EDA_KEYS) - set(eda))}")
    bad.done("")
    dev = r.split("development")

    def size(part: list[dict[str, str]]) -> dict[str, int]:
        return {"rows": len(part), "families": len({x["family_id"] for x in part})}

    for name, part in (("all", r.rows), ("development", dev), ("test", r.split("test"))):
        bad.expect(eda["counts"][name] == size(part), f"counts for {name}")
    for task in c.TASKS:
        wanted = {k: size([x for x in dev if x[f"{task}_label"] == k]) for k in c.labels(task)}
        bad.expect(eda["classes"][task] == wanted, f"class counts for {task}")
    for trade in c.labels("trade"):
        for issue in c.labels("issue"):
            part = [x for x in dev if x["trade_label"] == trade and x["issue_label"] == issue]
            bad.expect(eda["trade_by_issue"][trade][issue] == size(part), f"count for {trade} and {issue}")
    bad.expect(sum(b["rows"] for b in eda["description_words"]["bins"]) == len(dev), "length bins do not add up to the development rows")
    bad.expect(eda["missing"] == {k: sum(not x[k] for x in r.rows) for k in c.DATASET_COLUMNS}, "missing value counts")
    for item in eda["quality_checks"]:
        bad.expect(item["passed"] is True, f"quality check failed: {item['name']}")
    return bad.done("counts match, length bins cover development rows only")


@check("split.leakage")
def _(r: Release) -> str:
    bad = Problems()
    keys = {
        "family": lambda x: x["family_id"],
        "id": lambda x: x["work_order_id"],
        "text": lambda x: plain(x["description"]),
        "wording": lambda x: " ".join(re.findall(r"\w+", plain(x["description"]))),
    }
    for name, key in keys.items():
        places: dict[str, set[tuple[str, str]]] = defaultdict(set)
        for x in r.rows:
            places[key(x)].add((x["split"], x["fold"]))
        for value, found in places.items():
            sides = {s for s, _ in found}
            bad.expect(len(sides) == 1, f"{name} {value[:60]!r} is in development and test")
            bad.expect(len(sides) > 1 or len(found) == 1, f"{name} {value[:60]!r} is in more than one fold")
    return bad.done("no family, id or text is shared between parts")


@check("split.classes")
def _(r: Release) -> str:
    bad, smallest = Problems(), math.inf
    parts = {f"fold {f}": [x for x in r.split("development") if x["fold"] == str(f)] for f in range(r.config["data"]["folds"])}
    for name, part in {**parts, "test": r.split("test")}.items():
        for task in c.TASKS:
            for label in c.labels(task):
                families = len({x["family_id"] for x in part if x[f"{task}_label"] == label})
                bad.expect(families > 0, f"{name} has no {label}")
                smallest = min(smallest, families)
    return bad.done(f"every class is in every fold and in test, smallest class has {smallest} families")


@check("split.balance")
def _(r: Release) -> str:
    bad = Problems()
    places = {x["family_id"]: (x["trade_label"], x["split"], x["fold"]) for x in r.rows}
    for trade in c.labels("trade"):
        mine = [p for p in places.values() if p[0] == trade]
        test = sum(p[1] == "test" for p in mine)
        wanted = r.config["data"]["test_fraction"] * len(mine)
        bad.expect(abs(test - wanted) <= 1, f"{trade}: {test} test families, about {wanted:.1f} expected")
        folds = Counter(p[2] for p in mine if p[1] == "development")
        bad.expect(max(folds.values(), default=0) - min(folds.values(), default=0) <= 2, f"{trade}: uneven folds {dict(folds)}")
    return bad.done("test share and folds are even within each trade")


@check("split.file")
def _(r: Release) -> str:
    columns, listed = r.table(f"data/{c.DATA_FILES['splits']}")
    bad = Problems()
    bad.expect(columns == ["family_id", "split", "fold"], f"splits.csv columns are {columns}")
    names = [x["family_id"] for x in listed]
    bad.expect(names == sorted(set(names)), "splits.csv is not sorted or repeats a family")
    actual: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for x in r.rows:
        actual[x["family_id"]].add((x["split"], x["fold"]))
    bad.expect(set(names) == set(actual), "splits.csv and work_orders.csv name different families")
    for x in listed:
        bad.expect(actual.get(x["family_id"]) == {(x["split"], x["fold"])}, f"{x['family_id']}: work_orders.csv disagrees with splits.csv")
    return bad.done(f"{len(listed)} families agree with the data")


@check("split.hash")
def _(r: Release) -> str:
    found = c.sha256_file(r.root / "data" / c.DATA_FILES["splits"])
    bad = Problems()
    bad.expect(r.manifest["split_sha256"] == found, "splits.csv does not match split_sha256 in the manifest")
    return bad.done(found[:12])


@check("split.lock")
def _(r: Release) -> str:
    path = r.config_dir / "split.lock.json"
    if r.is_fixture and not r.own_config:
        raise Note("a fixture is not covered by the lock")
    if not path.exists():
        raise Note("config/split.lock.json does not exist")
    lock, bad = c.load_json(path), Problems()
    for key, name in (("split_sha256", "splits"), ("data_sha256", "work_orders")):
        bad.expect(lock.get(key) == c.sha256_file(r.root / "data" / c.DATA_FILES[name]), f"{c.DATA_FILES[name]} does not match {key}")
    return bad.done("data and split match the lock")


@check("predictions.rows")
def _(r: Release) -> str:
    bad = Problems()
    for task in c.TASKS:
        info = r.metrics["tasks"][task]
        plan = [
            ("development", r.oof, {k["id"] for k in r.config["candidates"] if task in k["tasks"]}),
            ("test", r.test, {info["selected"], info["baseline"]}),
        ]
        for part, groups, wanted in plan:
            found = {k for t, k in groups if t == task}
            bad.expect(found == wanted, f"{part} {task}: candidates {sorted(found)}, expected {sorted(wanted)}")
            ids = sorted(x["work_order_id"] for x in r.split(part))
            for name in found:
                bad.expect(sorted(groups[task, name].ids) == ids, f"{part} {task} {name}: rows are missing, repeated or from another part")
    return bad.done("each candidate covers every row exactly once")


@check("predictions.truth")
def _(r: Release) -> str:
    bad = Problems()
    for part, groups in (("development", r.oof), ("test", r.test)):
        for (task, name), made in groups.items():
            for x in made.rows:
                real = r.by_id.get(x["work_order_id"], {})
                same = (x["true_label"], x["family_id"]) == (real.get(f"{task}_label"), real.get("family_id"))
                same = same and (part == "test" or x["fold"] == real.get("fold"))
                bad.expect(same, f"{part} {task} {name} {x['work_order_id']}: label, family or fold differs from the data")
    return bad.done("true labels, families and folds agree with the data")


@check("predictions.scores")
def _(r: Release) -> str:
    bad = Problems()
    for part, groups in (("development", r.oof), ("test", r.test)):
        for (task, name), made in groups.items():
            where, s = f"{part} {task} {name}", made.scores
            bad.expect(bool(np.isfinite(s).all()), f"{where}: a score is not finite")
            bad.expect(bool(((s >= 0) & (s <= 1)).all()), f"{where}: a score is outside 0 to 1")
            bad.expect(bool((abs(s.sum(axis=1) - 1) <= SCORE_SUM).all()), f"{where}: scores do not add up to 1")
            wrong = np.flatnonzero(s[np.arange(len(s)), made.pred] < s.max(axis=1))
            bad.expect(not len(wrong), f"{where}: predicted label is not the top score, first {made.ids[wrong[0]] if len(wrong) else ''}")
    return bad.done("scores are valid and the top score is the predicted label")


@check("predictions.review_columns")
def _(r: Release) -> str:
    bad, chosen = Problems(), r.metrics["tasks"]["trade"]["selected"]
    for (task, name), made in r.test.items():
        used = (task, name) == ("trade", chosen)
        for x in made.rows:
            ok = flag(x["needs_review"]) is not None if used else not x["needs_review"] and not x["review_reasons"]
            ok = ok and set(split_reasons(x["review_reasons"])) <= set(c.REVIEW_REASONS)
            bad.expect(ok, f"{task} {name} {x['work_order_id']}: wrong review columns")
    return bad.done("filled for the selected trade model only")


@check("metrics.candidates")
def _(r: Release) -> str:
    bad = Problems()
    for task in c.TASKS:
        info = r.metrics["tasks"][task]
        wanted = [k for k in r.config["candidates"] if task in k["tasks"]]
        bad.expect([k["id"] for k in info["candidates"]] == [k["id"] for k in wanted], f"{task}: candidates or their order differ from the configuration")
        for found, item in zip(info["candidates"], wanted, strict=False):
            for key in ("name", "family", "features", "complexity", "params"):
                bad.expect(found[key] == item[key], f"{task} {item['id']}: {key} differs from the configuration")
        bad.expect(info["baseline"] == r.config["baseline"], f"{task}: baseline differs from the configuration")
    return bad.done("ids and settings match the configuration")


@check("metrics.support")
def _(r: Release) -> str:
    bad = Problems()
    for task in c.TASKS:
        for part in c.SPLITS:
            found = Counter(x[f"{task}_label"] for x in r.split(part))
            wanted = {k: found[k] for k in c.labels(task)}
            bad.expect(r.metrics["tasks"][task]["support"][part] == wanted, f"{task} {part}: recomputed {wanted}")
    return bad.done("class supports match the data")


def each_candidate(r: Release):
    for task in c.TASKS:
        for item in r.metrics["tasks"][task]["candidates"]:
            yield f"{task} {item['id']}", item, r.oof[task, item["id"]]


@check("metrics.folds")
def _(r: Release) -> str:
    bad, count = Problems(), 0
    for where, item, made in each_candidate(r):
        fold_of = np.array([int(x["fold"]) for x in made.rows])
        bad.expect([f["fold"] for f in item["folds"]] == list(range(r.config["data"]["folds"])), f"{where}: folds are not 0 to 3")
        for fold in item["folds"]:
            mask = fold_of == fold["fold"]
            result = summarise(made.table(mask), made.order)
            bad.same(fold["rows"], int(mask.sum()), f"{where} fold {fold['fold']} rows")
            for key in AVERAGES:
                bad.same(fold[key], result[key], f"{where} fold {fold['fold']} {key}")
                count += 1
    return bad.done(f"{count} fold values recomputed")


@check("metrics.spread")
def _(r: Release) -> str:
    bad = Problems()
    for where, item, made in each_candidate(r):
        fold_of = np.array([int(x["fold"]) for x in made.rows])
        parts = [summarise(made.table(fold_of == f), made.order) for f in range(r.config["data"]["folds"])]
        for key in AVERAGES:
            mean, spread = mean_and_spread([p[key] for p in parts])
            bad.same(item["mean"][key], mean, f"{where} mean {key}")
            bad.same(item["std"][key], spread, f"{where} std {key}")
    return bad.done("means and population standard deviations match")


def compare_table(bad: Problems, where: str, stored: dict[str, Any], result: dict[str, Any]) -> None:
    bad.expect(stored["confusion"] == result["confusion"], f"{where}: confusion counts differ")
    bad.expect([k["label"] for k in stored["per_class"]] == [k["label"] for k in result["per_class"]], f"{where}: class order differs")
    for found, wanted in zip(stored["per_class"], result["per_class"], strict=False):
        for key in ("precision", "recall", "f1", "support"):
            bad.same(found[key], wanted[key], f"{where} {wanted['label']} {key}")


@check("metrics.pooled")
def _(r: Release) -> str:
    bad = Problems()
    for where, item, made in each_candidate(r):
        compare_table(bad, where, item, summarise(made.table(), made.order))
    return bad.done("per-class scores and confusion counts match on pooled folds")


@check("metrics.test")
def _(r: Release) -> str:
    bad, shown = Problems(), []
    for task in c.TASKS:
        info = r.metrics["tasks"][task]
        bad.expect(set(info["test"]) == {info["selected"], info["baseline"]}, f"{task}: test results for {sorted(info['test'])}")
        for name, stored in info["test"].items():
            made = r.test[task, name]
            result = summarise(made.table(), made.order)
            bad.same(stored["rows"], len(made), f"{task} {name} test rows")
            bad.same(stored["families"], len(set(made.families)), f"{task} {name} test families")
            for key in AVERAGES:
                bad.same(stored[key], result[key], f"{task} {name} test {key}")
            compare_table(bad, f"{task} {name} test", stored, result)
        shown.append(f"{task} {info['test'][info['selected']]['macro_f1']:.4f}")
    return bad.done("macro F1 " + ", ".join(shown))


@check("metrics.interval")
def _(r: Release) -> str:
    bad, rule = Problems(), r.config["uncertainty"]
    todo = [(t, k, s) for t in c.TASKS for k, s in r.metrics["tasks"][t]["test"].items()]
    if r.is_fixture and all(s["interval"]["low"] is None and s["interval"]["resamples"] == 0 for *_, s in todo):
        raise Note("a fixture has no interval")
    widest = 0.0
    for task, name, stored in todo:
        made, box, where = r.test[task, name], stored["interval"], f"{task} {name}"
        bad.expect(box["metric"] == "macro_f1", f"{where}: interval is for {box['metric']}")
        for key in ("level", "method", "resamples"):
            bad.expect(box[key] == rule[key], f"{where}: {key} is {box[key]!r}, configured {rule[key]!r}")
        low, high, spread = family_bootstrap(made.families, made.true, made.pred, len(made.order), rule["level"], r.config["seed"] + 1)
        limit = 0.01 + 0.4 * spread
        bad.same(box["low"], low, f"{where} low", limit)
        bad.same(box["high"], high, f"{where} high", limit)
        widest = max(widest, limit)
    return bad.done(f"{len(todo)} intervals agree with {BOOTSTRAP_DRAWS} fresh draws, tolerance up to {widest:.3f}")


@check("selection.rule")
def _(r: Release) -> str:
    if r.is_fixture and all(r.metrics["tasks"][t]["selection_rule"].startswith("Fixture only") for t in c.TASKS):
        raise Note("nothing was selected in a fixture")
    bad = Problems()
    for task in c.TASKS:
        info = r.metrics["tasks"][task]
        bad.same(info["selected"], pick_candidate(info["candidates"], r.config["selection"]["near_tie"]), f"{task} selected model")
    return bad.done(", ".join(f"{t}: {r.metrics['tasks'][t]['selected']}" for t in c.TASKS))


@check("selection.lock")
def _(r: Release) -> str:
    path = r.config_dir / "selection.json"
    if r.is_fixture and not r.own_config:
        raise Note("a fixture is not covered by the lock")
    if not path.exists():
        raise Note("config/selection.json does not exist")
    lock, bad = c.load_json(path), Problems()
    for task in c.TASKS:
        bad.expect(lock["selected"].get(task) == r.metrics["tasks"][task]["selected"], f"{task}: the locked model is {lock['selected'].get(task)!r}")
    bad.expect(lock["threshold"] == r.metrics["review"]["threshold"], f"the locked threshold is {lock['threshold']!r}")
    return bad.done("models and threshold match the lock")


@check("review.sweep")
def _(r: Release) -> str:
    if r.is_fixture and not r.metrics["review"]["sweep"]:
        raise Note("a fixture has no threshold sweep")
    return r.review_problems("sweep").done(f"{len(r.metrics['review']['sweep'])} thresholds recomputed from the out-of-fold scores")


@check("review.threshold")
def _(r: Release) -> str:
    review, rule, bad = r.metrics["review"], r.config["review"], Problems()
    for key in ("task", "min_gap", "target_accuracy", "min_accepted"):
        bad.expect(review[key] == rule[key], f"{key} is {review[key]!r}, configured {rule[key]!r}")
    if r.is_fixture and not review["sweep"]:
        bad.done("")
        raise Note("a fixture has a fixed threshold")
    made = r.oof["trade", r.metrics["tasks"]["trade"]["selected"]]
    coverage = {}
    for level in rule["threshold_grid"]:
        kept = np.array([not w for w in r.reasons(made, level, folds=True)])
        if kept.sum() >= rule["min_accepted"] and (made.true == made.pred)[kept].mean() >= rule["target_accuracy"]:
            coverage[level] = int(kept.sum())
    best = [level for level, n in coverage.items() if n == max(coverage.values())]
    ok = review["threshold"] in best if best else review["threshold"] is None
    bad.expect(ok, f"threshold {review['threshold']!r} was chosen, the rule gives {best or None}")
    return bad.done(f"{review['threshold']} has the highest coverage at the target accuracy" if best else "no level qualifies, everything goes to a person")


@check("review.rule_file")
def _(r: Release) -> str:
    name = f"{c.MODELS_DIR}/review.json"
    if r.is_fixture and not (r.root / name).exists():
        raise Note("a fixture has no saved models")
    saved, review, bad = r.json(name), r.metrics["review"], Problems()
    for key in ("threshold", "min_gap"):
        bad.expect(key in saved, f"{name} has no {key}")
        bad.same(saved.get(key), review[key], f"{name} {key}")
    return bad.done("the saved rule matches metrics.json")


@check("review.development")
def _(r: Release) -> str:
    return r.review_problems("development").done(f"coverage {r.metrics['review']['development']['coverage']:.4f}")


@check("review.test")
def _(r: Release) -> str:
    return r.review_problems("test").done(f"coverage {r.metrics['review']['test']['coverage']:.4f}, flags match row by row")


@check("errors.list")
def _(r: Release) -> str:
    bad = Problems()
    flags = {x["work_order_id"]: x for x in r.test["trade", r.metrics["tasks"]["trade"]["selected"]].rows}
    wanted = {}
    for task in c.TASKS:
        made = r.test[task, r.metrics["tasks"][task]["selected"]]
        for i in np.flatnonzero(made.true != made.pred):
            wanted[task, made.ids[i]] = (made, int(i))
    found = Counter((e["task"], e["work_order_id"]) for e in r.metrics["errors"])
    for key in wanted.keys() - found.keys():
        bad.append(f"{key[0]} {key[1]} is missing")
    for key, n in found.items():
        bad.expect(key in wanted, f"{key[0]} {key[1]} is not an error")
        bad.expect(n == 1, f"{key[0]} {key[1]} is listed {n} times")
    for e in r.metrics["errors"]:
        if (e["task"], e["work_order_id"]) not in wanted:
            continue
        made, i = wanted[e["task"], e["work_order_id"]]
        where, row, order = f"{e['task']} {e['work_order_id']}", made.rows[i], flags[e["work_order_id"]]
        bad.expect(e["description"] == r.by_id[e["work_order_id"]]["description"], f"{where}: description differs")
        for key in ("family_id", "true_label", "predicted_label"):
            bad.expect(e[key] == row[key], f"{where}: {key} differs")
        bad.expect(set(e["scores"]) == set(made.order), f"{where}: scores do not cover every label")
        for k, label in enumerate(made.order):
            bad.same(e["scores"].get(label), float(made.scores[i, k]), f"{where} score {label}", SCORE)
        bad.expect(e["needs_review"] is flag(order["needs_review"]), f"{where}: review flag differs")
        bad.expect(sorted(e["review_reasons"]) == sorted(split_reasons(order["review_reasons"])), f"{where}: review reasons differ")
    return bad.done(f"{len(wanted)} wrong test answers, all listed")


@check("queue.rows")
def _(r: Release) -> str:
    columns, rows = r.table(c.QUEUE)
    bad = Problems()
    bad.expect(columns == list(c.QUEUE_COLUMNS), f"queue.csv columns are {columns}")
    bad.expect(len({x["work_order_id"] for x in rows}) == len(rows) > 0, "queue.csv is empty or repeats an order")
    made = {t: r.test[t, r.metrics["tasks"][t]["selected"]] for t in c.TASKS}
    place = {t: {k: i for i, k in enumerate(p.ids)} for t, p in made.items()}
    for x in rows:
        where = x["work_order_id"]
        if where not in place["trade"]:
            bad.append(f"{where} is not a test row")
            continue
        for key in ("site_id", "opened_at", "description"):
            bad.expect(x[key] == r.by_id[where][key], f"{where}: {key} differs from the data")
        for task in c.TASKS:
            bad.expect(x[task] == made[task].rows[place[task][where]]["predicted_label"], f"{where}: {task} is not the stored prediction")
        i = place["trade"][where]
        bad.same(float(x["trade_score"]), float(made["trade"].scores[i].max()), f"{where} trade_score", SCORE)
        stored = made["trade"].rows[i]
        same = flag(x["needs_review"]) == flag(stored["needs_review"]) and x["review_reasons"] == stored["review_reasons"]
        bad.expect(same, f"{where}: review columns differ from the stored prediction")
    return bad.done(f"{len(rows)} test rows with the stored predictions")


@check("demo.inputs")
def _(r: Release) -> str:
    items, bad = r.json(c.DEMO_INPUTS), Problems()
    bad.expect(len(items) >= 3 and len({x["id"] for x in items}) == len(items), "fewer than three examples or repeated ids")
    for x in items:
        bad.expect(set(x) == {"id", "title", "description", "purpose"}, f"{x.get('id')}: wrong fields")
        bad.expect(0 < len(x["description"].strip()) <= r.config["data"]["max_description_chars"], f"{x['id']}: blank or too long")
    return bad.done(f"{len(items)} examples")


@check("studies.numbers")
def _(r: Release) -> str:
    bad, studies = Problems(), r.studies
    known = {(t, k["id"]): k for t in c.TASKS for k in r.metrics["tasks"][t]["candidates"]}

    def compare(where: str, task: str, item: dict[str, Any], candidate: str) -> None:
        source = known.get((task, candidate))
        if source is None:
            bad.append(f"{where}: unknown candidate {candidate!r}")
            return
        bad.same(item["macro_f1_mean"], source["mean"]["macro_f1"], f"{where} mean", SCORE)
        bad.same(item["macro_f1_std"], source["std"]["macro_f1"], f"{where} std", SCORE)

    for task, pair in studies["word_vs_char"].items():
        for kind, item in pair.items():
            bad.expect(known.get((task, item["candidate"]), {}).get("features") == kind, f"{task} {kind}: {item['candidate']} uses other features")
            compare(f"word_vs_char {task} {kind}", task, item, item["candidate"])
    curve = studies["learning_curve"]
    for point in curve["points"]:
        if point["fraction"] == 1.0:
            compare("learning curve at 1.0", curve["task"], point, curve["candidate"])
            bad.same(point["families"], r.metrics["counts"]["development_families"], "learning curve families")
    if r.is_fixture:
        return bad.done("comparisons match, a fixture has no list of mistakes")
    fractions = [p["fraction"] for p in curve["points"]]
    bad.expect(fractions == r.config["learning_curve_fractions"], f"learning curve fractions are {fractions}")
    lost = studies["mistakes"]
    made = r.oof[lost["task"], lost["candidate"]]
    wrong = np.flatnonzero(made.true != made.pred)
    bad.same(lost["wrong_rows"], len(wrong), "mistakes wrong_rows")
    bad.same(lost["rows"], len(made), "mistakes rows")
    pairs: dict[tuple[str, str], list[int]] = defaultdict(list)
    for i in wrong:
        pairs[made.rows[i]["true_label"], made.rows[i]["predicted_label"]].append(int(i))
    for p in lost["pairs"]:
        mine = pairs.get((p["true"], p["predicted"]), [])
        bad.same(p["rows"], len(mine), f"mistakes {p['true']} as {p['predicted']} rows")
        bad.same(p["families"], len({made.families[i] for i in mine}), f"mistakes {p['true']} as {p['predicted']} families")
    if lost["pairs"]:
        most = max(map(len, pairs.values()), default=0)
        bad.same(lost["pairs"][0]["rows"], most, "most frequent mix-up")
    ids = {made.ids[i]: int(i) for i in wrong}
    for e in lost["examples"]:
        ok = e["work_order_id"] in ids and e["description"] == r.by_id[e["work_order_id"]]["description"]
        ok = ok and all(made.rows[ids[e["work_order_id"]]][k] == e[k] for k in ("true_label", "predicted_label"))
        bad.expect(ok, f"mistake example {e['work_order_id']} is not a development mistake")
    return bad.done(f"studies match the development predictions, {len(wrong)} mistakes")


RELOAD = """
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
texts = json.loads(sys.stdin.buffer.read())
if sys.argv[3] == "fixture":
    from trestlesort.fixture import FixturePredictor
    made = FixturePredictor().predict(texts)
else:
    from trestlesort.models import load_bundle, predict
    made = predict(load_bundle(Path(sys.argv[2])), texts)
rows = [{**{t: {"label": getattr(p, t).label, "scores": list(getattr(p, t).scores)} for t in ("trade", "issue", "priority")},
         "description": p.description, "needs_review": p.needs_review, "reasons": list(p.review_reasons)} for p in made]
loaded = sorted({m.split(".")[0] for m in sys.modules} & set(sys.argv[4].split(",")))
print(json.dumps({"rows": rows, "loaded": loaded}))
"""


@check("parity.reload")
def _(r: Release) -> str:
    made = {t: r.test[t, r.metrics["tasks"][t]["selected"]] for t in c.TASKS}
    ids = made["trade"].ids
    texts = [r.by_id[k]["description"] for k in ids]
    env = {**os.environ, "PYTHONUTF8": "1", **dict.fromkeys(THREAD_VARS, "1")}
    kind = "fixture" if r.is_fixture else "real"
    command = [sys.executable, "-c", RELOAD, str(ROOT / "src"), str(r.root), kind, ",".join(TRAINING_PACKAGES)]
    run = subprocess.run(command, input=json.dumps(texts).encode(), capture_output=True, env=env, timeout=120)
    if run.returncode:
        raise Failed("the saved model did not load: " + (run.stderr.decode("utf-8", "replace").strip().splitlines() or ["no message"])[-1])
    answer = json.loads(run.stdout.decode("utf-8").strip().splitlines()[-1])
    bad, limit, worst = Problems(), r.config["parity_tolerance"], 0.0
    bad.expect(len(answer["rows"]) == len(ids), "a different number of answers came back")
    flags = made["trade"].rows
    for n, (key, got) in enumerate(zip(ids, answer["rows"], strict=False)):
        bad.expect(got["description"] == texts[n], f"{key}: input order changed")
        for task, stored in made.items():
            i = n if task == "trade" else stored.ids.index(key)
            scores = dict(got[task]["scores"])
            bad.expect(got[task]["label"] == stored.rows[i]["predicted_label"], f"{key}: {task} label differs after reload")
            bad.expect(set(scores) == set(stored.order), f"{key}: {task} scores do not cover every label")
            values = [v for _, v in got[task]["scores"]]
            bad.expect(values == sorted(values, reverse=True), f"{key}: {task} scores are not sorted")
            gap = max(abs(scores.get(label, math.inf) - stored.scores[i, k]) for k, label in enumerate(stored.order))
            worst = max(worst, gap)
            bad.expect(gap <= limit, f"{key}: {task} score differs by {gap:.2e} after reload")
        same = got["needs_review"] == flag(flags[n]["needs_review"]) and sorted(got["reasons"]) == sorted(split_reasons(flags[n]["review_reasons"]))
        bad.expect(same, f"{key}: review flag or reasons differ after reload")
    bad.expect("mlflow" not in answer["loaded"], "inference loads mlflow")
    extra = f", needs {' and '.join(answer['loaded'])}" if answer["loaded"] else ", no training package loaded"
    who = "stand-in scorer of the fixture" if r.is_fixture else "saved models"
    return bad.done(f"{who}, {len(ids)} rows, largest score difference {worst:.1e}{extra}")


def verify(root: Path, allow_fixture: bool = False, config_dir: Path | None = None) -> list[tuple[str, str, str]]:
    """Run every check. Returns (status, name, detail) in order."""
    if not (root / c.MANIFEST).is_file():
        return [("FAIL", "manifest.schema", f"no {c.MANIFEST} in the release folder")]
    release, out = Release(root, allow_fixture, config_dir), []
    for name, function in CHECKS.items():
        try:
            out.append(("PASS", name, function(release)))
        except Note as note:
            out.append(("NOTE", name, str(note)))
        except (Failed, c.ContractError) as error:
            out.append(("FAIL", name, str(error)))
        except Exception as error:  # a broken file must not stop the other checks
            out.append(("FAIL", name, f"could not be checked: {type(error).__name__}: {error}"))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--release", type=Path, default=c.RELEASE_DIR)
    parser.add_argument("--allow-fixture", action="store_true", help="accept a test fixture, for development only")
    args = parser.parse_args()
    results = verify(args.release, args.allow_fixture)
    for status, name, detail in results:
        print(f"{status}  {name:<28}{detail}")
    failed = [(name, detail) for status, name, detail in results if status == "FAIL"]
    notes = sum(status == "NOTE" for status, *_ in results)
    print(f"\n{len(results) - len(failed) - notes} passed, {len(failed)} failed, {notes} not applicable")
    for name, detail in failed:
        print(f"  {name}: {detail}")
    return 1 if failed else 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
