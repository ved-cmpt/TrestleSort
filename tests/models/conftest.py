"""Made-up rows with shared words, so that models can learn something. Never a result."""

import copy
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from trestlesort import contracts as c
from trestlesort.fixture import fixture_rows

ASSETS = {
    "electrical": ["breaker panel", "wall outlet", "lighting circuit", "cable tray"],
    "mechanical": ["return fan", "air compressor", "conveyor roller", "drive coupling"],
    "plumbing": ["supply valve", "sink trap", "floor drain", "mixer tap"],
    "civil": ["walkway slab", "kerb edge", "storm channel", "gravel path"],
    "carpentry": ["door frame", "timber deck", "shelf unit", "stair tread"],
}
ACTIONS = {"installation": "fit an added", "inspection": "look over the", "repair": "patch the damaged", "replacement": "swap out the worn"}
TIMES = {"routine": "no date is set", "scheduled": "before the handover on thursday", "expedited": "the crew is waiting and work has stopped"}


def toy_rows(per_trade: int = 15, variants: int = 3, seed: int = 5, filler: int = 60) -> pd.DataFrame:
    """Families over five trades, four folds and a test part, with a few misleading words."""
    rng = np.random.default_rng(seed)
    rows, family = [], 0
    for t, (trade, assets) in enumerate(ASSETS.items()):
        for i in range(per_trade):
            family += 1
            issue, priority = c.labels("issue")[(i // 5 + t) % 4], c.labels("priority")[(i // 5 + i) % 3]
            other = list(ASSETS)[rng.integers(5)]
            asset = assets[i % 4] if i % 7 else ASSETS[other][i % 4]  # some families name another trade's asset
            for v in range(variants):
                extra = " ".join(f"zone{n}" for n in rng.integers(0, filler, size=4))
                rows.append(
                    {
                        "work_order_id": f"WO-{len(rows) + 1:04d}",
                        "family_id": f"F-{family:04d}",
                        "site_id": "SITE-A",
                        "opened_at": "2027-01-05T08:00:00+00:00",
                        "description": f"{ACTIONS[issue]} {asset} {extra} f{family}v{v}, {TIMES[priority]}.",
                        "trade_label": trade,
                        "issue_label": issue,
                        "priority_label": priority,
                        "label_source": c.LABEL_SOURCE,
                        "generator_version": "toy",
                        "split": "test" if i % 5 == 4 else "development",
                        "fold": -1 if i % 5 == 4 else i % 5,
                    }
                )
    return pd.DataFrame(rows, columns=list(c.DATASET_COLUMNS))


def write_data_files(df: pd.DataFrame, folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    df.to_csv(folder / c.DATA_FILES["work_orders"], index=False, lineterminator="\n")
    families = df.drop_duplicates("family_id").assign(asset=lambda d: d["description"].str.split().str[3:5].str.join(" "))
    families.to_csv(folder / c.DATA_FILES["families"], index=False, lineterminator="\n")
    families[["family_id", "split", "fold"]].to_csv(folder / c.DATA_FILES["splits"], index=False, lineterminator="\n")
    c.dump_json(folder / c.DATA_FILES["eda"], {})
    (folder / c.DATA_FILES["challenge"]).write_bytes(b"challenge_id,kind,description,note\n")
    return folder


@pytest.fixture(scope="session")
def config() -> dict:
    """The real settings with fewer trees, so that tests stay quick."""
    small = copy.deepcopy(c.load_config())
    for item in small["candidates"]:
        if "n_estimators" in item["params"]:
            item["params"]["n_estimators"] = 8
    small["uncertainty"]["resamples"] = 200
    return small


@pytest.fixture(scope="session")
def toy() -> pd.DataFrame:
    return toy_rows()


@pytest.fixture(scope="session")
def toy_data(toy, tmp_path_factory) -> Path:
    return write_data_files(toy, tmp_path_factory.mktemp("toy") / "data")


@pytest.fixture(scope="session")
def _release(toy, toy_data, config, tmp_path_factory) -> Path:
    from trestlesort.models import run_benchmark

    out = tmp_path_factory.mktemp("toy-release") / "release"
    run_benchmark(toy, config, out, data_dir=toy_data)
    return out


@pytest.fixture
def release(_release, tmp_path) -> Path:
    """A private copy, safe to damage."""
    return Path(shutil.copytree(_release, tmp_path / "release"))


@pytest.fixture
def fixture_frame() -> pd.DataFrame:
    return pd.DataFrame(fixture_rows())


@pytest.fixture
def fresh_python():
    """Run code in a new process and return what it prints."""

    def run(code: str, *args: str) -> str:
        done = subprocess.run(
            [sys.executable, "-c", code, *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            env={**os.environ, "PYTHONPATH": str(c.ROOT / "src"), "PYTHONUTF8": "1"},
        )
        assert done.returncode == 0, done.stderr
        return done.stdout

    return run
