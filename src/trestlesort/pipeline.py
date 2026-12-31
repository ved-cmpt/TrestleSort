"""Stages from made-up data to a release folder.

python -m trestlesort.pipeline <stage>

data            write data/generated/ and print the split hash
lock-split      record the data and split hashes in config/split.lock.json, once
develop         compare candidates on development rows only, into runs/develop/
lock-selection  record the chosen models and threshold in config/selection.json, once
demo            keep release/ if it is still valid, otherwise build it

Both locks are written before the test rows are scored. A later build that does not
lead to the same split and the same choices stops with an error.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from trestlesort import contracts as c

GENERATED = c.ROOT / "data" / "generated"
DEVELOP = c.ROOT / "runs" / "develop"
SPLIT_LOCK = c.CONFIG_DIR / "split.lock.json"
SELECTION = c.CONFIG_DIR / "selection.json"


class LockError(RuntimeError):
    """A rebuilt stage does not match what was locked."""


def make_data(folder: Path) -> dict[str, str]:
    from trestlesort.data import write_data

    paths = write_data(folder, c.load_config()["seed"])
    return {
        "data_sha256": c.sha256_file(paths["work_orders"]),
        "split_sha256": c.sha256_file(paths["splits"]),
    }


def check_split_lock(hashes: dict[str, str]) -> None:
    if not SPLIT_LOCK.exists():
        raise LockError("The split is not locked. Run the lock-split stage first.")
    if c.load_json(SPLIT_LOCK) != hashes:
        raise LockError("The data or the split no longer matches config/split.lock.json.")


def read_rows(folder: Path):
    import pandas as pd

    return pd.read_csv(folder / c.DATA_FILES["work_orders"], keep_default_na=False)


def develop(out_dir: Path = DEVELOP, log_runs: bool = True) -> dict[str, Any]:
    from trestlesort.models import run_development

    check_split_lock(make_data(GENERATED))
    rows = read_rows(GENERATED)
    rows = rows[rows["split"] == "development"]
    return run_development(rows, c.load_config(), out_dir, data_dir=GENERATED, log_runs=log_runs)


def lock_selection() -> dict[str, Any]:
    if SELECTION.exists():
        raise LockError("config/selection.json already exists. The choice is final.")
    metrics = c.load_json(DEVELOP / c.METRICS)
    choice = {
        "selected": {task: metrics["tasks"][task]["selected"] for task in c.TASKS},
        "threshold": metrics["review"]["threshold"],
    }
    c.dump_json(SELECTION, choice)
    return choice


def build(out_dir: Path, *, log_runs: bool = False) -> dict[str, Any]:
    """All stages, with both locks checked. Returns the manifest."""
    from trestlesort.models import run_benchmark

    data_dir = out_dir.parent / f"{out_dir.name}-data"
    check_split_lock(make_data(data_dir))
    if not SELECTION.exists():
        raise LockError("The model choice is not locked. Run develop, then lock-selection.")
    return run_benchmark(
        read_rows(data_dir),
        c.load_config(),
        out_dir,
        data_dir=data_dir,
        selection=c.load_json(SELECTION),
        log_runs=log_runs,
    )


def reusable(folder: Path) -> str:
    """Empty when the bundle can be kept, otherwise the reason for a rebuild."""
    if not (folder / c.MANIFEST).exists():
        return "there is no bundle yet"
    try:
        manifest = c.load_json(folder / c.MANIFEST)
        c.check_manifest(manifest)
        c.check_artifacts(folder, manifest)
    except (c.ContractError, ValueError) as error:
        return str(error)
    if manifest["fixture"]:
        return "the bundle is a test fixture"
    changed = [name for name, value in c.input_hashes().items() if manifest["inputs"].get(name) != value]
    return f"changed since the last build: {', '.join(changed)}" if changed else ""


def demo(fixture: bool) -> None:
    if fixture:
        from trestlesort.fixture import build_fixture_bundle

        folder = c.ROOT / "runs" / "fixture"
        build_fixture_bundle(folder)
        print("Test fixture written to runs/fixture. It is not a result.")
        return
    reason = reusable(c.RELEASE_DIR)
    if not reason:
        print(f"Bundle {c.load_json(c.RELEASE_DIR / c.MANIFEST)['build_id']} is valid and up to date.")
        return
    print(f"Building the release bundle: {reason}.")
    manifest = build(c.ROOT / "runs" / "build" / "release", log_runs=True)
    publish(c.ROOT / "runs" / "build" / "release", c.RELEASE_DIR)
    print(f"Bundle {manifest['build_id']} written to release/.")


def publish(source: Path, target: Path) -> None:
    """Swap a finished folder into place, so a failed build never leaves half a release."""
    import shutil

    staged, old = target.with_name(target.name + ".new"), target.with_name(target.name + ".old")
    for folder in (staged, old):
        shutil.rmtree(folder, ignore_errors=True)
    shutil.copytree(source, staged)
    if target.exists():
        target.rename(old)
    staged.rename(target)
    shutil.rmtree(old, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["data", "lock-split", "develop", "lock-selection", "demo"])
    parser.add_argument("--fixture", action="store_true")
    args = parser.parse_args()
    try:
        if args.stage == "data":
            print(make_data(GENERATED))
        elif args.stage == "lock-split":
            if SPLIT_LOCK.exists():
                raise LockError("config/split.lock.json already exists. The split is final.")
            hashes = make_data(GENERATED)
            c.dump_json(SPLIT_LOCK, hashes)
            print(hashes)
        elif args.stage == "develop":
            develop()
            print("Development results written to runs/develop.")
        elif args.stage == "lock-selection":
            print(lock_selection())
        else:
            demo(args.fixture)
    except LockError as error:
        raise SystemExit(f"Stopped: {error}") from None


if __name__ == "__main__":
    main()
