"""Optional local experiment log. Nothing is sent anywhere and inference never needs it."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from trestlesort import contracts as c

EXPERIMENT = "trestlesort"


def log_results(metrics: dict[str, Any], packages: dict[str, str], files: list[Path], runs_dir: Path | None) -> None:
    """One run per candidate, and one per evaluation with the result files."""
    from mlflow.entities import Metric, Param, RunTag
    from mlflow.tracking import MlflowClient

    folder = (runs_dir or c.ROOT / "runs").resolve()
    folder.mkdir(parents=True, exist_ok=True)
    client = MlflowClient(tracking_uri=f"sqlite:///{(folder / 'mlflow.db').as_posix()}")
    found = client.get_experiment_by_name(EXPERIMENT)
    experiment = found.experiment_id if found else client.create_experiment(EXPERIMENT, (folder / "mlartifacts").as_uri())
    shared = [RunTag("build_id", metrics["build_id"]), RunTag("fixture", str(metrics["fixture"]).lower())]
    shared += [RunTag(f"input_{k}", v) for k, v in c.input_hashes().items()]

    def write(name: str, params: dict[str, Any], values: dict[str, float | None], artifacts: list[Path] = []) -> None:  # noqa: B006
        run = client.create_run(experiment, run_name=name)
        run_id, now = run.info.run_id, run.info.start_time
        client.log_batch(
            run_id,
            metrics=[Metric(k, float(v), now, 0) for k, v in values.items() if v is not None],
            params=[Param(k, str(v)) for k, v in params.items()],
            tags=shared,
        )
        for path in artifacts:
            client.log_artifact(run_id, str(path))
        client.set_terminated(run_id)

    for task, info in metrics["tasks"].items():
        for m in info["candidates"]:
            params = {"task": task, "candidate": m["id"], "features": m["features"], "selected": m["id"] == info["selected"], **m["params"]}
            values = {f"{k}_{part}": v for part in ("mean", "std") for k, v in m[part].items()}
            write(f"{task} {m['id']}", params, {**values, "fit_seconds": m["fit_seconds"]})
    review = metrics["review"]
    values = {f"development_{k}": review["development"][k] for k in ("coverage", "accuracy_accepted")}
    for task, info in metrics["tasks"].items():
        for candidate, result in info.get("test", {}).items():
            role = "selected" if candidate == info["selected"] else "baseline"
            values[f"test_{task}_{role}_macro_f1"] = result["macro_f1"]
    if review["test"]:
        values |= {f"test_{k}": review["test"][k] for k in ("coverage", "accuracy_accepted")}
    chosen = {f"selected_{t}": info["selected"] for t, info in metrics["tasks"].items()}
    params = {**chosen, "threshold": review["threshold"], **{f"version_{k}": v for k, v in packages.items()}}
    write("evaluation", params, values, files)
