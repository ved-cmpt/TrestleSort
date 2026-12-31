"""Shared contract: labels, typed records, file layout and function signatures.

Every other module codes against this file. It imports only the standard library
so that the public app, the training code and the independent checks can all use it.

Where each function lives
-------------------------
trestlesort.data
    build_dataset(seed) -> DataFrame
        Rows with DATASET_COLUMNS, sorted by work_order_id. ``split`` is "" and
        ``fold`` is -1 until make_splits has run.
    make_splits(df, seed) -> DataFrame
        Same rows and order, with ``split`` in SPLITS and ``fold`` 0..3 for
        development rows and -1 for test rows. Whole families only.
    write_data(out_dir, seed) -> dict[str, Path]
        Writes the five files in DATA_FILES.
trestlesort.models
    run_development(df, config, out_dir) -> dict
        Development rows only. Writes metrics for every candidate, out-of-fold
        predictions, the threshold sweep and the extra studies.
    run_benchmark(df, config, out_dir) -> dict
        run_development, then the single test evaluation. Writes a complete
        release folder atomically and returns the manifest.
    load_bundle(release_dir) -> Bundle
        Checks schema version, byte counts and SHA-256 before reading anything.
    predict(bundle, descriptions) -> list[Prediction]
        Keeps the input order. Must import without scikit-learn, XGBoost or MLflow
        unless the selected model truly needs one of them.

Definitions used everywhere
---------------------------
* Label order is the order in config/taxonomy.json. Confusion matrices have true
  labels as rows and predicted labels as columns, in that order.
* Macro F1 averages over every label in that order. A 0/0 counts as 0.
* Fold standard deviation is the population form (ddof=0).
* A "suggested" (accepted) order has no review reason at all.
* Coverage = accepted / all rows. Review share = 1 - coverage.
* Undefined numbers are JSON null, never NaN and never 0.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Literal

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "config"
RELEASE_DIR = ROOT / "release"
SCHEMA_VERSION = "1.0"

Task = Literal["trade", "issue", "priority"]
TASKS: tuple[Task, ...] = ("trade", "issue", "priority")
SPLITS = ("development", "test")
LABEL_SOURCE = "synthetic_rule"
FIXTURE_LABEL_SOURCE = "fixture"
REVIEW_LABEL_SOURCE = "session_review"
UNCLEAR = "unclear"

DATASET_COLUMNS = (
    "work_order_id",  # WO-0001 and up, unique, unrelated to the labels
    "family_id",  # F-0001 and up, one scenario and all its wordings
    "site_id",  # fictional site code
    "opened_at",  # ISO 8601 with offset
    "description",  # the only text a model may read
    "trade_label",
    "issue_label",
    "priority_label",
    "label_source",
    "generator_version",
    "split",
    "fold",
)

# Written by trestlesort.data, copied unchanged to release/data/.
DATA_FILES = {
    "work_orders": "work_orders.csv",  # DATASET_COLUMNS, split and fold filled in
    "families": "families.csv",  # family_id, trade_label, issue_label, priority_label, asset, action, context, ambiguous
    "splits": "splits.csv",  # family_id, split, fold, sorted by family_id
    "eda": "eda.json",  # see EDA_KEYS
    "challenge": "challenge.csv",  # challenge_id, kind, description, note
}

# eda.json. All frequencies are {"rows": int, "families": int}. Text statistics
# (lengths, tokens, near duplicates) come from development rows only.
EDA_KEYS = (
    "counts",  # {"all"|"development"|"test": {"rows", "families"}}
    "classes",  # {task: {label: {"rows", "families"}}}, development only
    "trade_by_issue",  # {trade: {issue: {"rows", "families"}}}, development only
    "description_words",  # {"bins": [{"low", "high", "rows"}], "min", "median", "mean", "max"}
    "top_tokens",  # {trade: [{"token", "rows"}]}
    "missing",  # {column: count}, all rows
    "near_duplicates",  # {"method", "limit", "pairs": [{"family_a", "family_b", "id_a", "id_b", "similarity"}]}
    "quality_checks",  # [{"name", "passed", "detail"}]
)

# Release layout, relative to the release folder.
MANIFEST = "manifest.json"
METRICS = "metrics.json"
STUDIES = "studies.json"  # development-only: word_vs_char, learning_curve, mistakes, easiness
QUEUE = "queue.csv"  # about 60 test rows for the review queue, see QUEUE_COLUMNS
DEMO_INPUTS = "demo_inputs.json"  # [{"id", "title", "description", "purpose"}]
RUN_SUMMARY = "run_summary.json"  # experiment log without machine names, users or absolute paths
MODELS_DIR = "models"  # models/<task>/...


def oof_file(task: str) -> str:
    """Out-of-fold development predictions: ROW_COLUMNS + fold, candidate, then scores."""
    return f"predictions/development_{task}.csv"


def test_file(task: str) -> str:
    """Test predictions for the selected model and the baseline.

    Columns: ROW_COLUMNS, candidate, score_<label>..., needs_review, review_reasons.
    review_reasons is a "|"-joined list. The two review columns are filled for the
    selected trade model and empty for all other rows.
    """
    return f"predictions/test_{task}.csv"


ROW_COLUMNS = ("work_order_id", "family_id", "true_label", "predicted_label")
QUEUE_COLUMNS = (
    "work_order_id",
    "site_id",
    "opened_at",
    "description",
    "trade",
    "issue",
    "priority",
    "trade_score",
    "needs_review",
    "review_reasons",
)  # trade, issue and priority are model suggestions, never the true labels

REVIEW_REASONS: dict[str, str] = {
    "blank": "The description is empty.",
    "too_short": "The description is too short to judge.",
    "unknown_words": "Most of the wording is new to the model.",
    "low_score": "No trade scored high enough.",
    "close_call": "The top two trades are too close to call.",
    "no_threshold": "No score level met the accuracy target, so every order goes to a person.",
}

METRICS_SCHEMA = """
{
  "schema_version": "1.0", "fixture": false, "build_id": str, "created_at": iso8601,
  "counts": {"rows": int, "families": int,
             "development_rows": int, "development_families": int,
             "test_rows": int, "test_families": int},
  "tasks": {task: {
      "labels": [label...],
      "support": {"development": {label: int}, "test": {label: int}},
      "baseline": candidate_id, "selected": candidate_id, "selection_rule": str,
      "candidates": [{
          "id", "name", "family", "features", "complexity", "params", "fit_seconds",
          "folds": [{"fold", "rows", "macro_f1", "weighted_f1", "accuracy"}],
          "mean": {"macro_f1", "weighted_f1", "accuracy"},
          "std":  {"macro_f1", "weighted_f1", "accuracy"},
          "per_class": [{"label", "precision", "recall", "f1", "support"}],  (pooled folds)
          "confusion": [[int]]                                               (pooled folds)
      }],
      "test": {candidate_id: {                        (selected and baseline only)
          "rows", "families", "macro_f1", "weighted_f1", "accuracy",
          "per_class": [...], "confusion": [[int]],
          "interval": {"metric": "macro_f1", "low", "high", "level", "method", "resamples"}
      }}
  }},
  "review": {"task": "trade", "threshold": float|null, "min_gap", "target_accuracy", "min_accepted",
      "sweep": [{"threshold", "accepted", "coverage", "accuracy", "qualifies"}],
      "development": REVIEW_STATS, "test": REVIEW_STATS},
  "errors": [{"task", "work_order_id", "family_id", "description", "true_label", "predicted_label",
              "scores": {label: float}, "needs_review": bool, "review_reasons": [str]}]
}
REVIEW_STATS = {"rows", "accepted", "coverage", "review_share", "accuracy_accepted",
                "macro_f1_accepted", "error_rate_accepted", "reasons": {code: int}}
errors holds every wrong test row of the selected model of each task.
"""


STUDIES_SCHEMA = """
Development rows only, never the test rows.
{
  "schema_version": "1.0", "fixture": bool,
  "word_vs_char": {task: {"word"|"char": {"candidate", "macro_f1_mean", "macro_f1_std"}}},
  "learning_curve": {"task": "trade", "candidate": str,
      "points": [{"fraction", "families", "rows", "macro_f1_mean", "macro_f1_std"}]},
  "mistakes": {"task": "trade", "candidate": str, "wrong_rows": int, "rows": int,
      "pairs": [{"true", "predicted", "rows", "families"}],
      "examples": [{"work_order_id", "description", "true_label", "predicted_label", "scores": {label: float}}]},
  "easiness": [{"name", "value", "detail"}]
}
"""


@dataclass(frozen=True, slots=True)
class Suggestion:
    """One task. ``scores`` runs from highest to lowest and holds every label."""

    task: Task
    label: str | None
    scores: tuple[tuple[str, float], ...] = ()


@dataclass(frozen=True, slots=True)
class Prediction:
    description: str
    trade: Suggestion
    issue: Suggestion
    priority: Suggestion
    needs_review: bool
    review_reasons: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        unknown = set(self.review_reasons) - set(REVIEW_REASONS)
        if unknown:
            raise ValueError(f"Unknown review reasons: {sorted(unknown)}")
        if self.needs_review != bool(self.review_reasons):
            raise ValueError("needs_review must match review_reasons")


@dataclass(frozen=True)
class Bundle:
    root: Path
    manifest: dict[str, Any]
    metrics: dict[str, Any]
    models: Mapping[str, Any] = field(repr=False)  # task -> loaded model, private to trestlesort.models

    @property
    def is_fixture(self) -> bool:
        return bool(self.manifest["fixture"])


class ContractError(ValueError):
    """A file or record does not match this contract."""


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def dump_json(path: Path, value: Any) -> None:
    """UTF-8, LF, stable key order as given, NaN refused."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    path.write_bytes(text.encode("utf-8"))


def load_config() -> dict[str, Any]:
    config = load_json(CONFIG_DIR / "run.json")
    if config["schema_version"] != SCHEMA_VERSION:
        raise ContractError(f"Unsupported config version {config['schema_version']!r}")
    return config


def load_taxonomy() -> dict[str, Any]:
    return load_json(CONFIG_DIR / "taxonomy.json")


def labels(task: str) -> tuple[str, ...]:
    return tuple(item["id"] for item in load_taxonomy()["tasks"][task]["labels"])


def label_names(task: str) -> dict[str, str]:
    return {item["id"]: item["name"] for item in load_taxonomy()["tasks"][task]["labels"]}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_files(paths: Iterable[Path], root: Path = ROOT) -> str:
    """One hash for several text files. Line endings do not change it."""
    digest = hashlib.sha256()
    for path in sorted(paths, key=lambda p: p.relative_to(root).as_posix()):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()


def input_hashes() -> dict[str, str]:
    """What a release depends on. ``demo`` reuses a bundle only when all of these match."""
    package = ROOT / "src" / "trestlesort"
    return {
        "config": sha256_files(CONFIG_DIR.glob("*.json")),
        "source_data": sha256_files(p for p in (ROOT / "data" / "source").rglob("*") if p.is_file()),
        "code": sha256_files(
            [package / "contracts.py", *(package / "data").rglob("*.py"), *(package / "models").rglob("*.py")]
        ),
        "requirements": sha256_files([ROOT / "requirements.txt", ROOT / "requirements-dev.txt"]),
    }


MANIFEST_KEYS = {
    "schema_version": str,
    "fixture": bool,
    "build_id": str,  # build_id(artifacts), the same value as in metrics.json
    "created_at": str,
    "seed": int,
    "inputs": dict,  # input_hashes()
    "split_sha256": str,  # SHA-256 of data/splits.csv
    "labels": dict,  # task -> ordered labels
    "selected": dict,  # task -> candidate id
    "counts": dict,  # same as metrics.counts
    "packages": dict,  # name -> version
    "artifacts": dict,  # relative path -> {"bytes": int, "sha256": str}, all files except the manifest
}


def check_manifest(manifest: Mapping[str, Any]) -> None:
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ContractError(f"Unsupported release version {manifest.get('schema_version')!r}")
    for key, kind in MANIFEST_KEYS.items():
        if not isinstance(manifest.get(key), kind):
            raise ContractError(f"Manifest field {key!r} is missing or not {kind.__name__}")
    for task in TASKS:
        if tuple(manifest["labels"].get(task, ())) != labels(task):
            raise ContractError(f"Label order for {task!r} does not match the taxonomy")
    for name in manifest["artifacts"]:
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or "\\" in name or ":" in name:
            raise ContractError(f"Unsafe artifact path {name!r}")


def check_artifacts(root: Path, manifest: Mapping[str, Any]) -> None:
    for name, expected in manifest["artifacts"].items():
        path = root / name
        if not path.is_file():
            raise ContractError(f"Missing release file: {name}")
        if path.stat().st_size != expected["bytes"] or sha256_file(path) != expected["sha256"]:
            raise ContractError(f"Release file changed: {name}")


def build_artifact_index(root: Path) -> dict[str, dict[str, Any]]:
    return {
        path.relative_to(root).as_posix(): {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != MANIFEST
    }


def build_id(artifacts: Mapping[str, Mapping[str, Any]]) -> str:
    """Leaves out metrics.json, which carries this id itself, so both files show the same one."""
    joined = "\n".join(f"{name} {artifacts[name]['sha256']}" for name in sorted(artifacts) if name != METRICS)
    return hashlib.sha256(joined.encode()).hexdigest()[:12]
