"""A small filled-in release for testing the checks. Made-up scores, never a result."""

import csv
import json
import random
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from trestlesort import contracts as c


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def sign(root: Path) -> None:
    """Rebuild the file list, so that only the damage itself is left to find."""
    manifest = c.load_json(root / c.MANIFEST)
    manifest["artifacts"] = c.build_artifact_index(root)
    manifest["split_sha256"] = manifest["artifacts"]["data/splits.csv"]["sha256"]
    c.dump_json(root / c.MANIFEST, manifest)


def edit_json(root: Path, name: str, change) -> None:
    value = c.load_json(root / name)
    change(value)
    c.dump_json(root / name, value)
    if name != c.MANIFEST:
        sign(root)


def edit_csv(root: Path, name: str, change) -> None:
    rows = read_csv(root / name)
    change(rows)
    write_csv(root / name, rows)
    sign(root)


def library_scores(true: list[str], pred: list[str], order: list[str]) -> dict:
    p, r, f, s = precision_recall_fscore_support(true, pred, labels=order, zero_division=0)
    return {
        "macro_f1": float(f1_score(true, pred, labels=order, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(true, pred, labels=order, average="weighted", zero_division=0)),
        "accuracy": float(accuracy_score(true, pred)),
        "per_class": [
            {"label": k, "precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])} for i, k in enumerate(order)
        ],
        "confusion": confusion_matrix(true, pred, labels=order).tolist(),
    }


def _family_interval(rows: list[dict], order: list[str], draws: int, seed: int) -> dict:
    groups: dict[str, list[tuple[str, str]]] = {}
    for r in rows:
        groups.setdefault(r["family_id"], []).append((r["true_label"], r["predicted_label"]))
    rng, names, values = random.Random(seed), list(groups), []
    for _ in range(draws):
        pairs = Counter(pair for name in rng.choices(names, k=len(names)) for pair in groups[name])
        total = 0.0
        for k in order:
            hit = pairs[k, k]
            size = sum(n for (t, _), n in pairs.items() if t == k) + sum(n for (_, p), n in pairs.items() if p == k)
            total += 2 * hit / size if size else 0.0
        values.append(total / len(order))
    low, high = np.percentile(values, [2.5, 97.5])
    return {"metric": "macro_f1", "low": float(low), "high": float(high), "level": 0.95, "method": "family bootstrap", "resamples": draws}


def _statistics(rows: list[dict], reasons: list[list[str]], order: list[str]) -> dict:
    kept = [r for r, why in zip(rows, reasons, strict=True) if not why]
    out = {"rows": len(rows), "accepted": len(kept), "coverage": len(kept) / len(rows), "review_share": 1 - len(kept) / len(rows)}
    if kept:
        result = library_scores([r["true_label"] for r in kept], [r["predicted_label"] for r in kept], order)
        out |= {"accuracy_accepted": result["accuracy"], "macro_f1_accepted": result["macro_f1"], "error_rate_accepted": 1 - result["accuracy"]}
    else:
        out |= {"accuracy_accepted": None, "macro_f1_accepted": None, "error_rate_accepted": None}
    return out | {"reasons": dict(Counter(code for why in reasons for code in why))}


def _reasons(row: dict, order: list[str], threshold: float | None) -> list[str]:
    first, second = sorted((float(row[f"score_{k}"]) for k in order), reverse=True)[:2]
    out = ["no_threshold"] if threshold is None else ["low_score"] if first < threshold else []
    return out + (["close_call"] if first - second < 0.10 else [])


def fill_in(root: Path, sharpness: float = 6.0) -> None:
    """Replace the empty parts of a fixture bundle. Metrics come from scikit-learn."""
    config, rng = c.load_config(), random.Random(5)
    metrics = c.load_json(root / c.METRICS)

    def invent(row: dict, order: list[str], skill: float) -> None:
        raw = [rng.random() + skill * (k == row["true_label"]) for k in order]
        top = np.exp(sharpness * np.array(raw))
        for k, v in zip(order, top / top.sum(), strict=True):
            row[f"score_{k}"] = repr(float(v))
        row["predicted_label"] = max(order, key=lambda k: float(row[f"score_{k}"]))

    for task in c.TASKS:
        order, info = list(c.labels(task)), metrics["tasks"][task]
        rows = read_csv(root / c.oof_file(task))
        skill = {k["id"]: 0.10 + 0.07 * i for i, k in enumerate(info["candidates"])}
        for row in rows:
            invent(row, order, skill[row["candidate"]])
        write_csv(root / c.oof_file(task), rows)
        for item in info["candidates"]:
            mine = [r for r in rows if r["candidate"] == item["id"]]
            folds = [[r for r in mine if r["fold"] == str(f)] for f in range(4)]
            made = [library_scores([r["true_label"] for r in f], [r["predicted_label"] for r in f], order) for f in folds]
            keys = ("macro_f1", "weighted_f1", "accuracy")
            item["folds"] = [{"fold": i, "rows": len(f), **{k: m[k] for k in keys}} for i, (f, m) in enumerate(zip(folds, made, strict=True))]
            item["mean"] = {k: float(np.mean([m[k] for m in made])) for k in keys}
            item["std"] = {k: float(np.std([m[k] for m in made])) for k in keys}
            pooled = library_scores([r["true_label"] for r in mine], [r["predicted_label"] for r in mine], order)
            item |= {k: pooled[k] for k in ("per_class", "confusion")}
        best = max(k["mean"]["macro_f1"] for k in info["candidates"])
        near = [k for k in info["candidates"] if k["mean"]["macro_f1"] >= best - 0.01]
        info["selected"] = sorted(near, key=lambda k: (k["complexity"], -k["mean"]["macro_f1"]))[0]["id"]
        info["selection_rule"] = "Best mean macro F1, simpler model within 0.01"

        rows = read_csv(root / c.test_file(task))
        for row in rows:
            row["candidate"] = info["baseline"] if row["candidate"] == info["baseline"] else info["selected"]
            invent(row, order, 0.0 if row["candidate"] == info["baseline"] else skill[info["selected"]])
        info["test"] = {}
        for name in (info["selected"], info["baseline"]):
            mine = [r for r in rows if r["candidate"] == name]
            result = library_scores([r["true_label"] for r in mine], [r["predicted_label"] for r in mine], order)
            info["test"][name] = {"rows": len(mine), "families": len({r["family_id"] for r in mine}), **result, "interval": _family_interval(mine, order, 1000, 11)}
        write_csv(root / c.test_file(task), rows)

    order, trade = list(c.labels("trade")), metrics["tasks"]["trade"]["selected"]
    dev = [r for r in read_csv(root / c.oof_file("trade")) if r["candidate"] == trade]
    sweep = []
    for level in config["review"]["threshold_grid"]:
        s = _statistics(dev, [_reasons(r, order, level) for r in dev], order)
        good = s["accepted"] >= 30 and s["accuracy_accepted"] >= 0.90
        sweep.append({"threshold": level, "accepted": s["accepted"], "coverage": s["coverage"], "accuracy": s["accuracy_accepted"], "qualifies": good})
    good = [s for s in sweep if s["qualifies"]]
    threshold = max(good, key=lambda s: s["coverage"])["threshold"] if good else None
    test_all = read_csv(root / c.test_file("trade"))
    for row in test_all:
        if row["candidate"] == trade:
            why = _reasons(row, order, threshold)
            row |= {"needs_review": str(bool(why)), "review_reasons": "|".join(why)}
    write_csv(root / c.test_file("trade"), test_all)
    chosen = {r["work_order_id"]: r for r in test_all if r["candidate"] == trade}
    review = metrics["review"]
    review |= {"threshold": threshold, "sweep": sweep, "development": _statistics(dev, [_reasons(r, order, threshold) for r in dev], order)}
    review["test"] = _statistics(list(chosen.values()), [_reasons(r, order, threshold) for r in chosen.values()], order)

    text = {r["work_order_id"]: r["description"] for r in read_csv(root / "data" / "work_orders.csv")}
    metrics["errors"], queue = [], read_csv(root / c.QUEUE)
    for task in c.TASKS:
        order = list(c.labels(task))
        for r in read_csv(root / c.test_file(task)):
            if r["candidate"] != metrics["tasks"][task]["selected"]:
                continue
            why = chosen[r["work_order_id"]]["review_reasons"]
            if r["true_label"] != r["predicted_label"]:
                scores = {k: float(r[f"score_{k}"]) for k in order}
                keep = {k: r[k] for k in ("work_order_id", "family_id", "true_label", "predicted_label")}
                metrics["errors"].append(
                    {"task": task, **keep, "description": text[r["work_order_id"]], "scores": scores, "needs_review": bool(why), "review_reasons": why.split("|") if why else []}
                )
            for q in queue:
                if q["work_order_id"] == r["work_order_id"]:
                    q[task] = r["predicted_label"]
                    if task == "trade":
                        q |= {"trade_score": max((r[f"score_{k}"] for k in order), key=float), "needs_review": r["needs_review"], "review_reasons": why}
    write_csv(root / c.QUEUE, queue)
    c.dump_json(root / c.METRICS, metrics)

    studies = c.load_json(root / c.STUDIES)
    for task, pair in studies["word_vs_char"].items():
        for item in pair.values():
            source = next(k for k in metrics["tasks"][task]["candidates"] if k["id"] == item["candidate"])
            item |= {"macro_f1_mean": source["mean"]["macro_f1"], "macro_f1_std": source["std"]["macro_f1"]}
    curve = studies["learning_curve"]
    source = next(k for k in metrics["tasks"]["trade"]["candidates"] if k["id"] == curve["candidate"])
    curve["points"][0] |= {"macro_f1_mean": source["mean"]["macro_f1"], "macro_f1_std": source["std"]["macro_f1"]}
    c.dump_json(root / c.STUDIES, studies)
    manifest = c.load_json(root / c.MANIFEST)
    manifest["selected"] = {t: metrics["tasks"][t]["selected"] for t in c.TASKS}
    c.dump_json(root / c.MANIFEST, manifest)
    sign(root)


@pytest.fixture(scope="session")
def _filled(_fixture_bundle, tmp_path_factory) -> Path:
    root = Path(shutil.copytree(_fixture_bundle, tmp_path_factory.mktemp("filled") / "release"))
    fill_in(root)
    return root


@pytest.fixture
def filled_bundle(_filled, tmp_path) -> Path:
    """A private copy of the fixture with every section filled in."""
    return Path(shutil.copytree(_filled, tmp_path / "filled"))


@pytest.fixture
def locks(_filled, tmp_path) -> Path:
    """A copy of config/ with both lock files for the filled-in bundle."""
    folder = Path(shutil.copytree(c.CONFIG_DIR, tmp_path / "config"))
    metrics = json.loads((_filled / c.METRICS).read_text(encoding="utf-8"))
    hashes = {"data_sha256": "work_orders.csv", "split_sha256": "splits.csv"}
    c.dump_json(folder / "split.lock.json", {k: c.sha256_file(_filled / "data" / v) for k, v in hashes.items()})
    c.dump_json(folder / "selection.json", {"selected": {t: metrics["tasks"][t]["selected"] for t in c.TASKS}, "threshold": metrics["review"]["threshold"]})
    return folder
