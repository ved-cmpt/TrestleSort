"""Training, evaluation and inference.

``load_bundle`` and ``predict`` need only NumPy and NLTK. The two training functions
import scikit-learn, XGBoost and pandas when they are called, not before.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from trestlesort.models.runtime import load_bundle, predict

__all__ = ["load_bundle", "predict", "run_benchmark", "run_development"]


def run_development(
    df,
    config: dict[str, Any],
    out_dir: Path,
    *,
    data_dir: Path | None = None,
    log_runs: bool = False,
    runs_dir: Path | None = None,
) -> dict[str, Any]:
    """Compare every candidate on the development folds. Test rows are dropped unread.

    Writes metrics.json (no test results), studies.json and predictions/development_*.csv.
    Returns the content of metrics.json. ``data_dir`` adds the checks that need families.csv.
    """
    from trestlesort.models import benchmark

    return benchmark.run_development(df, config, Path(out_dir), data_dir=data_dir, log_runs=log_runs, runs_dir=runs_dir)


def run_benchmark(
    df,
    config: dict[str, Any],
    out_dir: Path,
    *,
    data_dir: Path | None = None,
    selection: dict[str, Any] | None = None,
    log_runs: bool = False,
    runs_dir: Path | None = None,
) -> dict[str, Any]:
    """Development first, then one test evaluation. Writes a full release, returns the manifest.

    ``data_dir`` holds the five data files (default: data/generated). ``selection`` is
    {"selected": {task: id}, "threshold": float | None}; a different outcome stops the run
    before any test row is scored.
    """
    from trestlesort.models import benchmark

    return benchmark.run_benchmark(
        df, config, Path(out_dir), data_dir=data_dir, selection=selection, log_runs=log_runs, runs_dir=runs_dir
    )
