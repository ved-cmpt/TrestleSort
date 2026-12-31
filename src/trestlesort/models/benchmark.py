"""Development comparison, the single test evaluation and the release folder."""

from __future__ import annotations

import os
import shutil
import time
from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from threadpoolctl import ThreadpoolController

from trestlesort import contracts as c
from trestlesort.models import studies
from trestlesort.models.metrics import MEASURES, family_interval, mean_and_std, summarise
from trestlesort.models.review import ReviewRule, input_reasons, review_reasons, review_stats, threshold_sweep
from trestlesort.models.runtime import REVIEW_FILE, load_bundle, load_model, predict
from trestlesort.models.text import normalise
from trestlesort.models.training import Corpus, export_model, fit_estimator, fit_pipeline

PACKAGES = ("numpy", "scipy", "pandas", "nltk", "scikit-learn", "xgboost-cpu", "mlflow")
QUEUE_ROWS = 60
DEMO_KEYS = {"id", "title", "description", "purpose"}
DEFAULT_DEMO_INPUTS = [
    {"id": "door-frame", "title": "Split door frame", "description": "The loading bay door frame has split at the hinge. Patch it during the next open maintenance slot.", "purpose": "A carpentry repair with no date"},
    {"id": "washroom-supply", "title": "Washroom supply check", "description": "Check the washroom supply branch before the east wing handover on Thursday.", "purpose": "A plumbing inspection before a handover"},
    {"id": "return-fan", "title": "Worn return fan belt", "description": "The packaging line is waiting on a new belt for the return fan. The old one has worn through.", "purpose": "A mechanical replacement that holds up work"},
]


def _thread_limit(threads: int):
    """Limit every numerical library. They must be loaded first, or the limit misses them.

    With more threads the last digits of a score can change from run to run.
    """
    import sklearn.ensemble
    import sklearn.linear_model
    import xgboost  # noqa: F401

    return ThreadpoolController().limit(limits=threads)


# Checks on the rows


def _check_rows(df: pd.DataFrame, config: Mapping[str, Any], split: str) -> pd.DataFrame:
    """Rows of one split, in id order. Other splits are not looked at."""
    absent = set(c.DATASET_COLUMNS) - set(df.columns)
    if absent:
        raise c.ContractError(f"Missing columns: {sorted(absent)}")
    part = df[df["split"] == split].copy()
    if part.empty:
        raise c.ContractError(f"There are no {split} rows")
    part = part.sort_values("work_order_id", kind="stable").reset_index(drop=True)
    part["fold"] = part["fold"].astype(int)
    if part["work_order_id"].duplicated().any():
        raise c.ContractError(f"Repeated work_order_id in the {split} rows")
    if not part["description"].map(lambda t: isinstance(t, str) and bool(t.strip())).all():
        raise c.ContractError(f"Blank description in the {split} rows")
    for task in c.TASKS:
        unknown = set(part[f"{task}_label"]) - set(c.labels(task))
        if unknown:
            raise c.ContractError(f"Unknown {task} labels: {sorted(map(str, unknown))}")
    wanted = set(range(config["data"]["folds"])) if split == "development" else {-1}
    if set(part["fold"]) != wanted:
        raise c.ContractError(f"The {split} rows have folds {sorted(set(part['fold']))}, expected {sorted(wanted)}")
    if (part.groupby("family_id")["fold"].nunique() > 1).any():
        raise c.ContractError("A family is in more than one fold")
    return part


def _check_separate(dev: pd.DataFrame, test: pd.DataFrame) -> None:
    for name in ("family_id", "work_order_id"):
        if set(dev[name]) & set(test[name]):
            raise c.ContractError(f"Development and test rows share a {name}")
    if set(dev["description"].map(normalise)) & set(test["description"].map(normalise)):
        raise c.ContractError("Development and test rows share a description")


def _is_fixture(df: pd.DataFrame) -> bool:
    return bool((df["label_source"] == c.FIXTURE_LABEL_SOURCE).any())


def _positions(part: pd.DataFrame, task: str) -> np.ndarray:
    place = {k: i for i, k in enumerate(c.labels(task))}
    return part[f"{task}_label"].map(place).to_numpy(dtype=np.int64)


# Development


def select(candidates: list[dict[str, Any]], near_tie: float) -> str:
    """Best mean macro F1; within ``near_tie`` of it the simplest, then the higher mean, then the id."""
    best = max(m["mean"]["macro_f1"] for m in candidates)
    close = [m for m in candidates if best - m["mean"]["macro_f1"] <= near_tie + 1e-12]  # 0.90 - 0.89 is a hair over 0.01
    return min(close, key=lambda m: (m["complexity"], -m["mean"]["macro_f1"], m["id"]))["id"]


@dataclass
class Development:
    metrics: dict[str, Any]
    studies: dict[str, Any]
    predictions: dict[str, pd.DataFrame]

    @property
    def selected(self) -> dict[str, str]:
        return {t: info["selected"] for t, info in self.metrics["tasks"].items()}

    @property
    def threshold(self) -> float | None:
        return self.metrics["review"]["threshold"]


def _prediction_rows(part: pd.DataFrame, task: str, scores: np.ndarray, candidate: str) -> pd.DataFrame:
    order = np.array(c.labels(task), dtype=object)
    out = pd.DataFrame(
        {
            "work_order_id": part["work_order_id"].to_numpy(),
            "family_id": part["family_id"].to_numpy(),
            "true_label": part[f"{task}_label"].to_numpy(),
            "predicted_label": order[scores.argmax(axis=1)],
            "candidate": candidate,
        }
    )
    for i, label in enumerate(order):
        out[f"score_{label}"] = scores[:, i]
    return out


def _assets(dev: pd.DataFrame, data_dir: Path | None) -> list[str] | None:
    path = data_dir and data_dir / c.DATA_FILES["families"]
    if not path or not path.is_file():
        return None
    table = pd.read_csv(path, keep_default_na=False, dtype=str).set_index("family_id")["asset"]
    if set(dev["family_id"]) - set(table.index):
        raise c.ContractError("families.csv does not cover the development rows")
    return [table[f] for f in dev["family_id"]]


def _develop(dev: pd.DataFrame, config: dict[str, Any], data_dir: Path | None) -> Development:
    folds = dev["fold"].to_numpy()
    parts = [(np.flatnonzero(folds != k), np.flatnonzero(folds == k)) for k in range(config["data"]["folds"])]
    corpus = Corpus.from_texts(dev["description"], config["features"])

    made: dict[tuple[str, int], tuple[Any, Any, Any, float]] = {}

    def fold_features(kind: str, fold: int):
        """Fitted on the training folds only, and shared by every candidate of that kind."""
        if (kind, fold) not in made:
            start = time.perf_counter()
            train, held = parts[fold]
            features = corpus.fit(kind, train)
            matrix = corpus.matrix(features, train)
            made[kind, fold] = features, matrix, corpus.matrix(features, held), time.perf_counter() - start
        return made[kind, fold]

    tasks: dict[str, Any] = {}
    predictions: dict[str, pd.DataFrame] = {}
    out_of_fold: dict[tuple[str, str], np.ndarray] = {}
    near_tie, count = config["selection"]["near_tie"], len(parts)
    rule_text = (
        f"Highest mean macro F1 over the {count} development folds. Candidates within {near_tie} of the best count as tied. "
        "Among those the lowest complexity wins, then the higher mean, then the id in alphabetical order."
    )
    for task in c.TASKS:
        labels, y = c.labels(task), _positions(dev, task)
        results, frames = [], []
        for spec in (s for s in config["candidates"] if task in s["tasks"]):
            scores, fold_results, seconds = np.zeros((len(dev), len(labels))), [], 0.0
            for fold, (train, held) in enumerate(parts):
                _, matrix, held_matrix, spent = fold_features(spec["features"], fold)
                start = time.perf_counter()
                estimator = fit_estimator(spec, matrix, y[train], len(labels), config["seed"], config["threads"])
                seconds += time.perf_counter() - start + spent
                scores[held] = estimator.scores(held_matrix)
                part = summarise(y[held], scores[held].argmax(axis=1), labels)
                fold_results.append({"fold": fold, "rows": len(held), **{k: part[k] for k in MEASURES}})
            pooled = summarise(y, scores.argmax(axis=1), labels)
            mean, std = mean_and_std(fold_results)
            results.append(
                {
                    **{k: spec[k] for k in ("id", "name", "family", "features", "complexity", "params")},
                    "fit_seconds": round(seconds, 3),
                    "folds": fold_results,
                    "mean": mean,
                    "std": std,
                    "per_class": pooled["per_class"],
                    "confusion": pooled["confusion"],
                }
            )
            out_of_fold[task, spec["id"]] = scores
            rows = _prediction_rows(dev, task, scores, spec["id"])
            rows.insert(4, "fold", folds)
            frames.append(rows.sort_values(["fold", "work_order_id"], kind="stable"))
        predictions[task] = pd.concat(frames, ignore_index=True)
        tasks[task] = {
            "labels": list(labels),
            "support": {"development": _support(dev, task), "test": {}},
            "baseline": config["baseline"],
            "selected": select(results, near_tie),
            "selection_rule": rule_text,
            "candidates": results,
            "test": {},
        }

    # The review rule uses the selected trade model's out-of-fold scores and nothing else.
    chosen = tasks["trade"]["selected"]
    y, scores = _positions(dev, "trade"), out_of_fold["trade", chosen]
    correct = scores.argmax(axis=1) == y
    known = [fold_features("word", k)[0].words() for k in range(count)]
    open_rule = ReviewRule.from_config(config["review"], None)
    clean = np.array([not input_reasons(t, known[k], open_rule) for t, k in zip(corpus.tokens, folds, strict=True)])
    sweep, threshold = threshold_sweep(scores, correct, clean, config["review"])
    rule = ReviewRule.from_config(config["review"], threshold)
    reasons = [review_reasons(t, known[k], s, rule) for t, k, s in zip(corpus.tokens, folds, scores, strict=True)]
    review = {
        "task": "trade",
        "threshold": threshold,
        **{k: config["review"][k] for k in ("min_gap", "target_accuracy", "min_accepted")},
        "sweep": sweep,
        "development": review_stats(y, scores.argmax(axis=1), reasons, len(c.labels("trade"))),
        "test": None,
    }

    spec = next(s for s in config["candidates"] if s["id"] == chosen)
    families, size = dev["family_id"].to_numpy(dtype=str), len(c.labels("trade"))
    fixture = _is_fixture(dev)
    extra = {
        "schema_version": c.SCHEMA_VERSION,
        "fixture": fixture,
        "word_vs_char": studies.word_vs_char(tasks),
        "learning_curve": studies.learning_curve(spec, corpus, y, families, folds, size, config),
        "mistakes": studies.mistakes(chosen, dev, y, scores),
        "easiness": studies.easiness(spec, corpus, y, folds, size, config, correct, _assets(dev, data_dir)),
    }
    metrics = {
        "schema_version": c.SCHEMA_VERSION,
        "fixture": fixture,
        "build_id": "development",
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "counts": _counts(dev, dev.iloc[:0]),
        "tasks": tasks,
        "review": review,
        "errors": [],
    }
    return Development(metrics, extra, predictions)


def _support(part: pd.DataFrame, task: str) -> dict[str, int]:
    return {k: int((part[f"{task}_label"] == k).sum()) for k in c.labels(task)}


def _counts(dev: pd.DataFrame, test: pd.DataFrame) -> dict[str, int]:
    size = {name: (len(part), int(part["family_id"].nunique())) for name, part in (("development", dev), ("test", test))}
    return {
        "rows": len(dev) + len(test),
        "families": size["development"][1] + size["test"][1],
        **{f"{name}_{unit}": n for name, pair in size.items() for unit, n in zip(("rows", "families"), pair, strict=True)},
    }


# Files


def _write_csv(path: Path, rows: pd.DataFrame) -> None:
    """Floats are written in full, so recomputed labels and thresholds match exactly."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(path, index=False, lineterminator="\n", encoding="utf-8")


def _write_development(folder: Path, result: Development) -> None:
    for task, rows in result.predictions.items():
        _write_csv(folder / c.oof_file(task), rows)
    c.dump_json(folder / c.STUDIES, result.studies)


def write_folder(out_dir: Path, fill: Callable[[Path], Any]) -> Any:
    """Fill a hidden folder beside ``out_dir``, then swap it in. A failure leaves ``out_dir`` as it was."""
    out_dir = out_dir.resolve()
    if out_dir.is_dir() and any(out_dir.iterdir()) and not (out_dir / c.METRICS).exists():
        raise c.ContractError(f"{out_dir.name} holds other files and will not be replaced")
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    stage, old = (out_dir.with_name(f".{out_dir.name}.{kind}-{os.getpid()}") for kind in ("new", "old"))
    for folder in (stage, old):
        shutil.rmtree(folder, ignore_errors=True)
    stage.mkdir()
    try:
        value = fill(stage)
        if out_dir.exists():
            out_dir.rename(old)
        try:
            stage.rename(out_dir)
        except OSError:
            if old.exists():
                old.rename(out_dir)
            raise
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    shutil.rmtree(old, ignore_errors=True)
    return value


def package_versions() -> dict[str, str]:
    out = {}
    for name in PACKAGES:
        with suppress(ModuleNotFoundError):
            out[name] = version(name)
    return out


def _log(metrics: dict[str, Any], out_dir: Path, runs_dir: Path | None) -> None:
    from trestlesort.models.tracking import log_results

    log_results(metrics, package_versions(), [out_dir / c.METRICS, out_dir / c.STUDIES], runs_dir)


# Public entry points


def run_development(df, config, out_dir: Path, *, data_dir=None, log_runs=False, runs_dir=None) -> dict[str, Any]:
    dev = _check_rows(df, config, "development")
    with _thread_limit(config["threads"]):
        result = _develop(dev, config, data_dir)

    def fill(folder: Path) -> None:
        _write_development(folder, result)
        c.dump_json(folder / c.METRICS, result.metrics)

    write_folder(out_dir, fill)
    if log_runs:
        _log(result.metrics, out_dir, runs_dir)
    return result.metrics


def _check_selection(result: Development, selection: Mapping[str, Any] | None) -> None:
    if selection is None:
        return
    if set(selection) != {"selected", "threshold"} or set(selection["selected"]) != set(c.TASKS):
        raise c.ContractError("The locked selection needs 'selected' for every task and 'threshold'")
    if dict(selection["selected"]) != result.selected or selection["threshold"] != result.threshold:
        raise c.ContractError(
            f"Development now leads to {result.selected} with threshold {result.threshold}, "
            f"not to the locked {dict(selection['selected'])} with threshold {selection['threshold']}"
        )


def _check_data_files(df: pd.DataFrame, data_dir: Path) -> dict[str, Path]:
    """The files to publish must hold exactly the rows that were evaluated."""
    paths = {name: data_dir / file for name, file in c.DATA_FILES.items()}
    absent = [p.name for p in paths.values() if not p.is_file()]
    if absent:
        raise c.ContractError(f"Missing data files: {', '.join(absent)}")

    def rows(table: pd.DataFrame, key: str, columns: tuple[str, ...]) -> list[tuple[str, ...]]:
        return sorted(table[[key, *columns]].astype(str).drop_duplicates().itertuples(index=False, name=None))

    stored = pd.read_csv(paths["work_orders"], keep_default_na=False)
    if tuple(stored.columns) != c.DATASET_COLUMNS or rows(stored, "work_order_id", c.DATASET_COLUMNS[1:]) != rows(df, "work_order_id", c.DATASET_COLUMNS[1:]):
        raise c.ContractError("work_orders.csv does not match the rows given")
    splits = pd.read_csv(paths["splits"], keep_default_na=False)
    if rows(splits, "family_id", ("split", "fold")) != rows(df, "family_id", ("split", "fold")):
        raise c.ContractError("splits.csv does not match the rows given")
    return paths


def _check_parity(expected: np.ndarray, reloaded: np.ndarray, tolerance: float, name: str) -> dict[str, Any]:
    gap = float(np.abs(expected - reloaded).max())
    if not gap <= tolerance or not np.array_equal(expected.argmax(axis=1), reloaded.argmax(axis=1)):
        raise RuntimeError(f"The exported {name} model differs from the trained one by {gap:.3g}")
    return {"rows": len(expected), "max_difference": gap, "tolerance": tolerance}


def _queue(test: pd.DataFrame, made: list[c.Prediction], seed: int) -> pd.DataFrame:
    """A mix of suggested trades and review states. True labels play no part."""
    groups: dict[tuple[bool, str], list[int]] = {}
    for i in np.random.default_rng(seed).permutation(len(test)):
        groups.setdefault((made[i].needs_review, str(made[i].trade.label)), []).append(int(i))
    turns = sorted((turn, key, i) for key, rows in groups.items() for turn, i in enumerate(rows))
    rows = []
    for i in sorted(i for _, _, i in turns[:QUEUE_ROWS]):
        p, source = made[i], test.iloc[i]
        rows.append(
            {
                **{k: source[k] for k in ("work_order_id", "site_id", "opened_at", "description")},
                **{t: getattr(p, t).label for t in c.TASKS},
                "trade_score": p.trade.scores[0][1],
                "needs_review": p.needs_review,
                "review_reasons": "|".join(p.review_reasons),
            }
        )
    return pd.DataFrame(rows, columns=list(c.QUEUE_COLUMNS))


def demo_inputs(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return DEFAULT_DEMO_INPUTS
    items = c.load_json(path)
    if not items or any(set(i) != DEMO_KEYS or not all(isinstance(v, str) for v in i.values()) for i in items):
        raise c.ContractError(f"{path.name} needs a list of items with {sorted(DEMO_KEYS)}")
    return items


def run_benchmark(df, config, out_dir: Path, *, data_dir=None, selection=None, log_runs=False, runs_dir=None) -> dict[str, Any]:
    started = time.perf_counter()
    dev, test = (_check_rows(df, config, split) for split in c.SPLITS)
    if len(dev) + len(test) != len(df):
        raise c.ContractError("Some rows are in neither the development nor the test split")
    _check_separate(dev, test)
    data_files = _check_data_files(df, Path(data_dir) if data_dir else c.ROOT / "data" / "generated")
    demo = demo_inputs(c.ROOT / "data" / "source" / "demo_inputs.json")
    with _thread_limit(config["threads"]):
        result = _develop(dev, config, data_files["families"].parent)
        _check_selection(result, selection)

        def fill(folder: Path) -> dict[str, Any]:
            _write_development(folder, result)
            for name, path in data_files.items():
                (folder / "data").mkdir(exist_ok=True)
                shutil.copyfile(path, folder / "data" / c.DATA_FILES[name])
            c.dump_json(folder / c.DEMO_INPUTS, demo)
            return _evaluate(folder, dev, test, config, result, started)

        manifest = write_folder(out_dir, fill)
    if log_runs:
        _log(result.metrics, out_dir, runs_dir)
    return manifest


def _evaluate(folder: Path, dev: pd.DataFrame, test: pd.DataFrame, config, result: Development, started: float) -> dict[str, Any]:
    """Refit on all development rows, score the test rows once, write everything that is left."""
    metrics, specs = result.metrics, {s["id"]: s for s in config["candidates"]}
    pattern, families = config["features"]["token_pattern"], test["family_id"].tolist()
    train = Corpus.from_texts(dev["description"], config["features"])
    held = Corpus.from_texts(test["description"], config["features"])
    everything, held_rows = np.arange(len(dev)), np.arange(len(test))
    rule = ReviewRule.from_config(config["review"], result.threshold)
    c.dump_json(folder / REVIEW_FILE, {k: getattr(rule, k) for k in ReviewRule.__slots__})

    scores: dict[tuple[str, str], np.ndarray] = {}
    parity, models = {}, {}
    for task in c.TASKS:
        y, size = _positions(dev, task), len(c.labels(task))
        for candidate in dict.fromkeys((result.selected[task], config["baseline"])):
            fitted = fit_pipeline(specs[candidate], train, everything, y, size, config)
            scores[task, candidate] = fitted.scores(held, held_rows)
            if candidate == result.selected[task]:
                export_model(fitted, folder / c.MODELS_DIR / task, task, pattern)
                models[task] = load_model(folder / c.MODELS_DIR / task, task)
                reloaded = np.array([models[task].score_tokens(t) for t in held.tokens])
                parity[task] = _check_parity(scores[task, candidate], reloaded, config["parity_tolerance"], task)
                scores[task, candidate] = reloaded  # published scores are the ones the app will show

    trade_scores = scores["trade", result.selected["trade"]]
    reasons = [review_reasons(t, models["trade"].known_words, s, rule) for t, s in zip(held.tokens, trade_scores, strict=True)]
    errors = []
    for task in c.TASKS:
        labels, y, info = c.labels(task), _positions(test, task), metrics["tasks"][task]
        info["support"]["test"] = _support(test, task)
        frames = []
        for candidate in dict.fromkeys((result.selected[task], config["baseline"])):
            mine = scores[task, candidate]
            guess = mine.argmax(axis=1)
            info["test"][candidate] = {
                "rows": len(test),
                "families": len(set(families)),
                **summarise(y, guess, labels),
                "interval": family_interval(y, guess, families, len(labels), config["uncertainty"], config["seed"]),
            }
            rows = _prediction_rows(test, task, mine, candidate)
            reviewed = task == "trade" and candidate == result.selected[task]
            rows["needs_review"] = [str(bool(r)) if reviewed else "" for r in reasons]
            rows["review_reasons"] = ["|".join(r) if reviewed else "" for r in reasons]
            frames.append(rows)
        _write_csv(folder / c.test_file(task), pd.concat(frames, ignore_index=True))
        mine = scores[task, result.selected[task]]
        errors += [
            {
                "task": task,
                **{k: test[k].iloc[i] for k in ("work_order_id", "family_id", "description")},
                "true_label": labels[y[i]],
                "predicted_label": labels[mine[i].argmax()],
                "scores": {k: float(s) for k, s in zip(labels, mine[i], strict=True)},
                "needs_review": bool(reasons[i]),
                "review_reasons": list(reasons[i]),
            }
            for i in np.flatnonzero(mine.argmax(axis=1) != y)
        ]
    y = _positions(test, "trade")
    metrics["review"]["test"] = review_stats(y, trade_scores.argmax(axis=1), reasons, len(c.labels("trade")))
    metrics["errors"] = errors
    metrics["counts"] = _counts(dev, test)
    metrics["fixture"] = _is_fixture(dev) or _is_fixture(test)
    result.studies["fixture"] = metrics["fixture"]
    c.dump_json(folder / c.STUDIES, result.studies)

    draft = c.Bundle(folder, {}, metrics, {**models, "review": rule})
    _write_csv(folder / c.QUEUE, _queue(test, predict(draft, test["description"].tolist()), config["seed"]))
    inputs, packages = c.input_hashes(), package_versions()
    c.dump_json(
        folder / c.RUN_SUMMARY,
        {
            "schema_version": c.SCHEMA_VERSION,
            "fixture": metrics["fixture"],
            "created_at": metrics["created_at"],
            "seed": config["seed"],
            "inputs": inputs,
            "packages": packages,
            "seconds": round(time.perf_counter() - started, 1),
            "threshold": result.threshold,
            "export_parity": parity,
            "runs": [
                {
                    "task": task,
                    "candidate": m["id"],
                    "params": m["params"],
                    "fit_seconds": m["fit_seconds"],
                    "development_mean": m["mean"],
                    "development_std": m["std"],
                    "selected": m["id"] == info["selected"],
                    "test_macro_f1": info["test"].get(m["id"], {}).get("macro_f1"),
                }
                for task, info in metrics["tasks"].items()
                for m in info["candidates"]
            ],
        },
    )
    # metrics.json cannot hold a hash of itself, so its id covers every other file.
    metrics["build_id"] = c.build_id(c.build_artifact_index(folder))
    c.dump_json(folder / c.METRICS, metrics)
    artifacts = c.build_artifact_index(folder)
    manifest = {
        "schema_version": c.SCHEMA_VERSION,
        "fixture": metrics["fixture"],
        "build_id": c.build_id(artifacts),
        "created_at": metrics["created_at"],
        "seed": config["seed"],
        "inputs": inputs,
        "split_sha256": artifacts[f"data/{c.DATA_FILES['splits']}"]["sha256"],
        "labels": {t: list(c.labels(t)) for t in c.TASKS},
        "selected": result.selected,
        "counts": metrics["counts"],
        "packages": packages,
        "artifacts": artifacts,
    }
    c.dump_json(folder / c.MANIFEST, manifest)
    load_bundle(folder)
    return manifest
