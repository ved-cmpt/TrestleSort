"""TEST FIXTURE. Tiny made-up data and a stand-in scorer. Never a result.

It lets screens and checks run before real training. Every record says
``label_source=fixture`` and every manifest and metrics file says ``fixture: true``,
which the release check refuses. The stand-in scorer counts shared words; it is not one
of the benchmarked models even though it fills their slots in the file layout.
"""

from __future__ import annotations

import csv
import math
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from trestlesort import contracts as c

CREATED_AT = "2027-01-01T00:00:00+00:00"
ASSETS = {
    "electrical": ["lighting circuit", "wall outlet", "breaker panel", "conduit run", "emergency light", "control cabinet wiring", "cable tray", "floor box", "light switch", "distribution board"],
    "mechanical": ["return fan belt", "air compressor", "conveyor roller", "exhaust damper", "pump bearing", "gearbox", "air handler", "chain hoist", "cooling fan", "drive coupling"],
    "plumbing": ["supply valve", "sink trap", "floor drain", "water heater pipe", "mixer tap", "toilet cistern", "backflow valve", "hose bib", "waste pipe", "pressure regulator"],
    "civil": ["walkway slab", "kerb edge", "footing", "retaining wall", "storm channel", "paved apron", "manhole cover ring", "gravel path", "concrete ramp", "trench backfill"],
    "carpentry": ["door frame", "timber deck", "partition stud", "shelf unit", "window casing", "formwork panel", "cabinet hinge rail", "skirting board", "stair tread", "roof batten"],
}
ISSUES = {
    "installation": ["Fit an added {a}", "Put in a further {a}"],
    "inspection": ["Look over the {a} and report back", "Check the condition of the {a}"],
    "repair": ["Patch the damaged {a}", "The {a} is cracked and needs mending"],
    "replacement": ["Swap out the worn {a} for a new one", "Take out the old {a} and fit a new one"],
}
PRIORITY = {
    "routine": ["whenever the next open slot comes up", "no date set"],
    "scheduled": ["before the handover on Thursday", "ahead of the Monday walk-through"],
    "expedited": ["the crew is standing still until then", "work has stopped"],
}


def fixture_rows() -> list[dict[str, Any]]:
    rows = []
    family = 0
    for t, (trade, assets) in enumerate(ASSETS.items()):
        for i, asset in enumerate(assets):
            family += 1
            issue = c.labels("issue")[(i + t) % 4]
            priority = c.labels("priority")[(i + 2 * t) % 3]
            for v in range(2):
                number = len(rows) + 1
                text = f"{ISSUES[issue][v].format(a=asset)} at bay {family}, {PRIORITY[priority][v]}."
                rows.append(
                    {
                        "work_order_id": f"WO-{number:04d}",
                        "family_id": f"F-{family:04d}",
                        "site_id": f"SITE-{'ABCD'[family % 4]}",
                        "opened_at": f"2027-01-{family % 28 + 1:02d}T08:00:00+00:00",
                        "description": text,
                        "trade_label": trade,
                        "issue_label": issue,
                        "priority_label": priority,
                        "label_source": c.FIXTURE_LABEL_SOURCE,
                        "generator_version": "fixture",
                        "split": "development" if i < 8 else "test",
                        "fold": i % 4 if i < 8 else -1,
                    }
                )
    return rows


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z]+", text.lower())


class FixtureScorer:
    """Shared-word counter. ``skip`` hides words so that slots differ from each other."""

    def __init__(self, rows: list[dict[str, Any]], task: str, skip: int = 0, constant: bool = False):
        self.order = c.labels(task)
        self.task = task
        self.skip = skip
        self.constant = constant
        self.counts: dict[str, Counter[str]] = {label: Counter() for label in self.order}
        self.seen: Counter[str] = Counter()
        self.support = Counter(r[f"{task}_label"] for r in rows)
        for r in rows:
            words = self._keep(r["description"])
            self.counts[r[f"{task}_label"]].update(words)
            self.seen.update(words)

    def _keep(self, text: str) -> list[str]:
        return [w for w in _words(text) if not self.skip or sum(map(ord, w)) % self.skip]

    def scores(self, text: str) -> dict[str, float]:
        if self.constant:
            top = max(self.order, key=lambda k: self.support[k])
            return {k: float(k == top) for k in self.order}
        raw = {k: 0.0 for k in self.order}
        for w in self._keep(text):
            for k in self.order:
                raw[k] += self.counts[k][w] / self.seen[w] if self.seen[w] else 0.0
        top = [math.exp(1.5 * raw[k]) for k in self.order]
        return {k: round(v / sum(top), 6) for k, v in zip(self.order, top, strict=True)}

    def suggest(self, text: str) -> c.Suggestion:
        ranked = sorted(self.scores(text).items(), key=lambda kv: (-kv[1], self.order.index(kv[0])))
        return c.Suggestion(self.task, ranked[0][0], tuple(ranked))


class FixturePredictor:
    """Same behaviour as trestlesort.models.predict, for screens under test."""

    def __init__(self, rows: list[dict[str, Any]] | None = None, threshold: float = 0.4):
        rows = [r for r in rows or fixture_rows() if r["split"] == "development"]
        self.scorers = {t: FixtureScorer(rows, t) for t in c.TASKS}
        self.threshold = threshold
        self.gap = c.load_config()["review"]["min_gap"]

    def reasons(self, text: str, trade: c.Suggestion) -> tuple[str, ...]:
        words = _words(text)
        if not words:
            return ("blank",)
        out = []
        if len(words) < 3:
            out.append("too_short")
        if sum(w in self.scorers["trade"].seen for w in words) < 2:
            out.append("unknown_words")
        if trade.scores[0][1] < self.threshold:
            out.append("low_score")
        if trade.scores[0][1] - trade.scores[1][1] < self.gap:
            out.append("close_call")
        return tuple(out)

    def predict(self, descriptions: list[str]) -> list[c.Prediction]:
        out = []
        for text in descriptions:
            if not _words(text):
                empty = [c.Suggestion(t, None) for t in c.TASKS]
                out.append(c.Prediction(text, *empty, needs_review=True, review_reasons=("blank",)))
                continue
            made = [self.scorers[t].suggest(text) for t in c.TASKS]
            why = self.reasons(text, made[0])
            out.append(c.Prediction(text, *made, needs_review=bool(why), review_reasons=why))
        return out


def _scores(true: list[str], pred: list[str], order: tuple[str, ...]) -> dict[str, Any]:
    matrix = [[sum(t == a and p == b for t, p in zip(true, pred, strict=True)) for b in order] for a in order]
    per_class = []
    for i, label in enumerate(order):
        hit, support, called = matrix[i][i], sum(matrix[i]), sum(row[i] for row in matrix)
        precision = hit / called if called else 0.0
        recall = hit / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if hit else 0.0
        per_class.append({"label": label, "precision": precision, "recall": recall, "f1": f1, "support": support})
    n = len(true)
    return {
        "macro_f1": sum(k["f1"] for k in per_class) / len(order),
        "weighted_f1": sum(k["f1"] * k["support"] for k in per_class) / n,
        "accuracy": sum(matrix[i][i] for i in range(len(order))) / n,
        "per_class": per_class,
        "confusion": matrix,
    }


def _spread(values: list[float]) -> tuple[float, float]:
    mean = sum(values) / len(values)
    return mean, math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))


def _write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, columns, lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _eda(rows: list[dict[str, Any]]) -> dict[str, Any]:
    dev = [r for r in rows if r["split"] == "development"]

    def freq(part: list[dict[str, Any]]) -> dict[str, int]:
        return {"rows": len(part), "families": len({r["family_id"] for r in part})}

    lengths = sorted(len(r["description"].split()) for r in dev)
    tokens = {
        t: [{"token": w, "rows": n} for w, n in Counter(w for r in dev if r["trade_label"] == t for w in set(_words(r["description"]))).most_common(8)]
        for t in c.labels("trade")
    }
    return {
        "counts": {"all": freq(rows), **{s: freq([r for r in rows if r["split"] == s]) for s in c.SPLITS}},
        "classes": {t: {k: freq([r for r in dev if r[f"{t}_label"] == k]) for k in c.labels(t)} for t in c.TASKS},
        "trade_by_issue": {
            t: {i: freq([r for r in dev if (r["trade_label"], r["issue_label"]) == (t, i)]) for i in c.labels("issue")}
            for t in c.labels("trade")
        },
        "description_words": {
            "bins": [{"low": a, "high": a + 3, "rows": sum(a <= n < a + 4 for n in lengths)} for a in range(4, 28, 4)],
            "min": lengths[0],
            "median": lengths[len(lengths) // 2],
            "mean": sum(lengths) / len(lengths),
            "max": lengths[-1],
        },
        "top_tokens": tokens,
        "missing": {name: 0 for name in c.DATASET_COLUMNS},
        "near_duplicates": {"method": "fixture", "limit": 0.8, "pairs": []},
        "quality_checks": [{"name": "Fixture only", "passed": True, "detail": "Not real checks"}],
    }


def build_fixture_bundle(out_dir: Path) -> dict[str, Any]:
    """Write a full release-shaped folder from the fixture. Replaces ``out_dir``."""
    shutil.rmtree(out_dir, ignore_errors=True)
    config = c.load_config()
    rows = fixture_rows()
    dev = [r for r in rows if r["split"] == "development"]
    test = [r for r in rows if r["split"] == "test"]
    predictor = FixturePredictor(rows)
    columns = list(c.DATASET_COLUMNS)
    data = out_dir / "data"
    _write_csv(data / c.DATA_FILES["work_orders"], rows, columns)
    families = list({r["family_id"]: r for r in rows}.values())
    for r in families:
        r_asset = next(a for a in ASSETS[r["trade_label"]] if a in r["description"])
        r |= {"asset": r_asset, "action": r["issue_label"], "context": "fixture", "ambiguous": False}
    _write_csv(data / c.DATA_FILES["families"], families, ["family_id", "trade_label", "issue_label", "priority_label", "asset", "action", "context", "ambiguous"])
    _write_csv(data / c.DATA_FILES["splits"], families, ["family_id", "split", "fold"])
    c.dump_json(data / c.DATA_FILES["eda"], _eda(rows))
    challenge = [
        {"challenge_id": "C-01", "kind": "irrelevant", "description": "Order lunch for the site visit on Friday.", "note": "Fixture"},
        {"challenge_id": "C-02", "kind": "multi_trade", "description": "Move the outlet and the sink trap for the new partition.", "note": "Fixture"},
    ]
    _write_csv(data / c.DATA_FILES["challenge"], challenge, ["challenge_id", "kind", "description", "note"])

    counts = {"rows": len(rows), "families": len(families), "development_rows": len(dev), "development_families": len({r["family_id"] for r in dev}), "test_rows": len(test), "test_families": len({r["family_id"] for r in test})}
    tasks: dict[str, Any] = {}
    errors: list[dict[str, Any]] = []
    selected: dict[str, str] = {}
    accepted: dict[str, list[tuple[bool, tuple[str, ...], bool, str, str]]] = defaultdict(list)
    for task in c.TASKS:
        order = c.labels(task)
        score_columns = [f"score_{k}" for k in order]
        made, oof_rows = [], []
        for slot, item in enumerate(x for x in config["candidates"] if task in x["tasks"]):
            args = {"skip": 0 if slot in (0, 2) else slot + 2, "constant": slot == 0}
            folds, true, pred = [], [], []
            for fold in range(4):
                scorer = FixtureScorer([r for r in dev if r["fold"] != fold], task, **args)
                held = [r for r in dev if r["fold"] == fold]
                t, p = [], []
                for r in held:
                    s = scorer.scores(r["description"])
                    best = max(order, key=lambda k: s[k])
                    t.append(r[f"{task}_label"])
                    p.append(best)
                    oof_rows.append({"work_order_id": r["work_order_id"], "family_id": r["family_id"], "true_label": t[-1], "predicted_label": best, "fold": fold, "candidate": item["id"], **{f"score_{k}": v for k, v in s.items()}})
                    if task == "trade" and slot == 2:
                        ranked = sorted(s.values(), reverse=True)
                        why = tuple(code for code, bad in (("low_score", ranked[0] < predictor.threshold), ("close_call", ranked[0] - ranked[1] < predictor.gap)) if bad)
                        accepted["development"].append((not why, why, best == t[-1], t[-1], best))
                part = _scores(t, p, order)
                folds.append({"fold": fold, "rows": len(t), **{k: part[k] for k in ("macro_f1", "weighted_f1", "accuracy")}})
                true += t
                pred += p
            pooled = _scores(true, pred, order)
            spread = {k: _spread([f[k] for f in folds]) for k in ("macro_f1", "weighted_f1", "accuracy")}
            made.append({**{k: item[k] for k in ("id", "name", "family", "features", "complexity", "params")}, "fit_seconds": 0.0, "folds": folds, "mean": {k: v[0] for k, v in spread.items()}, "std": {k: v[1] for k, v in spread.items()}, "per_class": pooled["per_class"], "confusion": pooled["confusion"]})
        _write_csv(out_dir / c.oof_file(task), oof_rows, [*c.ROW_COLUMNS, "fold", "candidate", *score_columns])
        chosen = made[2]["id"]
        selected[task] = chosen
        results, test_rows = {}, []
        for candidate, scorer in ((chosen, predictor.scorers[task]), (config["baseline"], FixtureScorer(dev, task, constant=True))):
            t, p = [], []
            for r in test:
                s = scorer.scores(r["description"])
                best = max(order, key=lambda k: s[k])
                t.append(r[f"{task}_label"])
                p.append(best)
                row = {"work_order_id": r["work_order_id"], "family_id": r["family_id"], "true_label": t[-1], "predicted_label": best, "candidate": candidate, "needs_review": "", "review_reasons": "", **{f"score_{k}": v for k, v in s.items()}}
                if candidate == chosen:
                    why = predictor.reasons(r["description"], predictor.scorers["trade"].suggest(r["description"]))
                    if task == "trade":
                        row |= {"needs_review": bool(why), "review_reasons": "|".join(why)}
                        accepted["test"].append((not why, why, best == t[-1], t[-1], best))
                    if best != t[-1]:
                        errors.append({"task": task, "work_order_id": r["work_order_id"], "family_id": r["family_id"], "description": r["description"], "true_label": t[-1], "predicted_label": best, "scores": s, "needs_review": bool(why), "review_reasons": list(why)})
                test_rows.append(row)
            results[candidate] = {"rows": len(t), "families": counts["test_families"], **_scores(t, p, order), "interval": {"metric": "macro_f1", "low": None, "high": None, "level": 0.95, "method": "family bootstrap", "resamples": 0}}
        _write_csv(out_dir / c.test_file(task), test_rows, [*c.ROW_COLUMNS, "candidate", *score_columns, "needs_review", "review_reasons"])
        tasks[task] = {"labels": list(order), "support": {name: {k: sum(r[f"{task}_label"] == k for r in part) for k in order} for name, part in (("development", dev), ("test", test))}, "baseline": config["baseline"], "selected": chosen, "selection_rule": "Fixture only, nothing was selected", "candidates": made, "test": results}

    def stats(items: list[tuple[bool, tuple[str, ...], bool, str, str]]) -> dict[str, Any]:
        kept = [i for i in items if i[0]]
        right = sum(i[2] for i in kept) / len(kept) if kept else None
        return {"rows": len(items), "accepted": len(kept), "coverage": len(kept) / len(items), "review_share": 1 - len(kept) / len(items), "accuracy_accepted": right, "macro_f1_accepted": _scores([i[3] for i in kept], [i[4] for i in kept], c.labels("trade"))["macro_f1"] if kept else None, "error_rate_accepted": None if right is None else 1 - right, "reasons": dict(Counter(code for i in items for code in i[1]))}

    review = {"task": "trade", "threshold": predictor.threshold, "min_gap": predictor.gap, "target_accuracy": 0.9, "min_accepted": 30, "sweep": [], "development": stats(accepted["development"]), "test": stats(accepted["test"])}
    metrics = {"schema_version": c.SCHEMA_VERSION, "fixture": True, "build_id": "fixture", "created_at": CREATED_AT, "counts": counts, "tasks": tasks, "review": review, "errors": errors}
    c.dump_json(out_dir / c.METRICS, metrics)
    trade = tasks["trade"]["candidates"][2]
    curve = {"fraction": 1.0, "families": counts["development_families"], "rows": counts["development_rows"], "macro_f1_mean": trade["mean"]["macro_f1"], "macro_f1_std": trade["std"]["macro_f1"]}
    best = {task: {kind: next(m for m in info["candidates"] if m["features"] == kind and m["family"] != "most_frequent") for kind in ("word", "char")} for task, info in tasks.items()}
    c.dump_json(out_dir / c.STUDIES, {
        "schema_version": c.SCHEMA_VERSION,
        "fixture": True,
        "word_vs_char": {task: {kind: {"candidate": m["id"], "macro_f1_mean": m["mean"]["macro_f1"], "macro_f1_std": m["std"]["macro_f1"]} for kind, m in pair.items()} for task, pair in best.items()},
        "learning_curve": {"task": "trade", "candidate": trade["id"], "points": [curve]},
        "mistakes": {"task": "trade", "candidate": trade["id"], "wrong_rows": 0, "rows": counts["development_rows"], "pairs": [], "examples": []},
        "easiness": [],
    })
    c.dump_json(out_dir / c.RUN_SUMMARY, {"fixture": True, "runs": []})
    c.dump_json(out_dir / c.DEMO_INPUTS, [
        {"id": "clear", "title": "Return fan belt", "description": "Swap out the worn return fan belt for a new one, work has stopped.", "purpose": "Clear lead"},
        {"id": "close", "title": "Unclear request", "description": "Check the condition of the panel before the handover on Thursday.", "purpose": "Close call"},
        {"id": "unknown", "title": "Unfamiliar wording", "description": "Zorbit quantiser flummoxed again", "purpose": "Unknown words"},
    ])
    queue = []
    for r, p in zip(test, predictor.predict([r["description"] for r in test]), strict=True):
        queue.append({**{k: r[k] for k in ("work_order_id", "site_id", "opened_at", "description")}, "trade": p.trade.label, "issue": p.issue.label, "priority": p.priority.label, "trade_score": p.trade.scores[0][1], "needs_review": p.needs_review, "review_reasons": "|".join(p.review_reasons)})
    _write_csv(out_dir / c.QUEUE, queue, list(c.QUEUE_COLUMNS))
    artifacts = c.build_artifact_index(out_dir)
    manifest = {"schema_version": c.SCHEMA_VERSION, "fixture": True, "build_id": "fixture", "created_at": CREATED_AT, "seed": config["seed"], "inputs": c.input_hashes(), "split_sha256": artifacts["data/splits.csv"]["sha256"], "labels": {t: list(c.labels(t)) for t in c.TASKS}, "selected": selected, "counts": counts, "packages": {}, "artifacts": artifacts}
    c.dump_json(out_dir / c.MANIFEST, manifest)
    return manifest
