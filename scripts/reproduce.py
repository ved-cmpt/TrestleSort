"""Rebuild everything in runs/reproduce and compare it with the release.

    python scripts/reproduce.py

The rebuild runs every stage again: data, split, development comparison, the frozen test
evaluation and the export. It never writes into release/ and never changes a lock file.

Compared            Rule
data files          same SHA-256
split, labels       same
models, threshold   same
metrics, studies    every number within 1e-6

Exit codes
    0  the same results
    1  drift: something above differs
    2  the comparison could not run
    3  small numerical drift only: some numbers differ by more than 1e-6 but none by more
       than 1e-3, and everything else is the same. Another processor or operating system
       can cause this. It is still printed as drift and still not a pass.

Build ids, times and fitting times change on every run and are ignored.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

from trestlesort import contracts as c  # noqa: E402

SAME = 1e-6
SMALL = 1e-3
IGNORED = {"build_id", "created_at", "fit_seconds"}
FOLDER = ROOT / "runs" / "reproduce"


def walk(old: Any, new: Any, path: str = "") -> Iterator[tuple[str, Any, Any]]:
    """Every value that differs by more than SAME."""
    if isinstance(old, dict) and isinstance(new, dict):
        for key in [*old, *(k for k in new if k not in old)]:
            if key not in IGNORED:
                yield from walk(old.get(key, "(missing)"), new.get(key, "(missing)"), f"{path}.{key}" if path else str(key))
    elif isinstance(old, list) and isinstance(new, list) and len(old) == len(new):
        for i, (a, b) in enumerate(zip(old, new, strict=True)):
            yield from walk(a, b, f"{path}[{i}]")
    elif is_number(old) and is_number(new):
        if abs(old - new) > SAME:
            yield path, old, new
    elif old != new:
        yield path, old, new


def is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def compare(release: Path, rebuilt: Path) -> tuple[list[str], list[str]]:
    """(drift, small numerical drift)"""
    drift: list[str] = []
    small: list[str] = []
    old, new = c.load_json(release / c.MANIFEST), c.load_json(rebuilt / c.MANIFEST)
    for name in c.DATA_FILES.values():
        a, b = (c.sha256_file(root / "data" / name) for root in (release, rebuilt))
        if a != b:
            drift.append(f"data/{name}: hash {a[:12]} became {b[:12]}")
    for key in ("schema_version", "fixture", "seed", "split_sha256", "labels", "selected", "counts"):
        if old[key] != new[key]:
            drift.append(f"manifest {key}: {old[key]} became {new[key]}")
    for name in (c.METRICS, c.STUDIES):
        for path, a, b in walk(c.load_json(release / name), c.load_json(rebuilt / name)):
            line = f"{name} {path}: {a!r} became {b!r}"
            tiny = isinstance(a, float) and isinstance(b, float) and abs(a - b) <= SMALL and path != "review.threshold"
            (small if tiny else drift).append(line)
    return drift, small


def fingerprint(folder: Path) -> dict[str, dict[str, Any]]:
    files = c.build_artifact_index(folder)
    return files | {c.MANIFEST: {"sha256": c.sha256_file(folder / c.MANIFEST)}}


def reproduce(release: Path, folder: Path, build: Callable[..., dict[str, Any]], lock_error: type[Exception]) -> int:
    if not (release / c.MANIFEST).is_file():
        print("There is no release to compare with. Run: python tasks.py demo")
        return 2
    release, folder = release.resolve(), folder.resolve()
    if folder == release or release in folder.parents or folder in release.parents:
        print("The rebuild folder must be outside the release.")
        return 2
    before, started = fingerprint(release), time.perf_counter()
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    out = folder / "release"
    try:
        build(out, log_runs=False)
    except lock_error as error:
        print(f"DRIFT  {error}\nThe rebuild stopped at a lock.")
        return 1
    print(f"Rebuilt in {time.perf_counter() - started:.0f} s")
    drift, small = compare(release, out)
    if fingerprint(release) != before:
        drift.append("the release folder changed during the rebuild")
    for line in drift[:40]:
        print(f"DRIFT  {line}")
    for line in small[:20]:
        print(f"SMALL DRIFT  {line}")
    if drift:
        print(f"\n{len(drift)} differences, {len(small)} small numerical differences. The release was not touched.")
        return 1
    if small:
        print(f"\n{len(small)} numbers differ by up to {SMALL}. Data, split, models and threshold are the same.")
        return 3
    print("Same data, split, labels, models, threshold and metrics.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--release", type=Path, default=c.RELEASE_DIR)
    args = parser.parse_args()
    from trestlesort.pipeline import LockError, build

    return reproduce(args.release, FOLDER, build, LockError)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
