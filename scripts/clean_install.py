"""Run the app the way a host does: only requirements.txt and the tracked files.

    python scripts/clean_install.py                 test the committed release
    python scripts/clean_install.py --fixture       test with a made-up bundle

Steps
    1. make a virtual environment in a temporary folder and install requirements.txt
    2. check that no training, test or reporting package can be imported there
    3. copy the committed files, start the app and wait for its health page
    4. open every screen in a real browser from the main environment, ask for a suggestion
    5. measure memory with one visitor, then with three
    6. write runs/clean_install.json and remove everything else

Memory is the resident memory of the server and all its child processes, read five times a
second. "steady" is the mean over the last seconds, when nobody clicks. The check fails if
the peak passes 600 MB.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import io
import json
import os
import platform
import re
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from scripts.app_server import Server, serve  # noqa: E402
from tests.browser.screens import SCREENS, SIZES, Visitor  # noqa: E402
from trestlesort import contracts as c  # noqa: E402

LIMIT_MB = 600
NOT_ALLOWED = ("sklearn", "xgboost", "mlflow", "skops", "matplotlib", "pytest", "playwright", "psutil", "sqlalchemy", "flask")
OUTPUT = ROOT / "runs" / "clean_install.json"
MB = 1024 * 1024


class CheckError(RuntimeError):
    pass


class Meter:
    """Samples the memory of the server process tree in the background."""

    def __init__(self, server: Server, every: float = 0.2):
        self.server, self.every = server, every
        self.samples: list[tuple[float, float]] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def read(self) -> float:
        total = 0
        for process in self.server.tree():
            try:
                total += process.memory_info().rss
            except psutil.NoSuchProcess:
                pass
        return total / MB

    def _run(self) -> None:
        while not self._stop.wait(self.every):
            self.samples.append((time.perf_counter(), self.read()))

    def __enter__(self) -> Meter:
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        self._thread.join()

    def since(self, start: float) -> list[float]:
        return [mb for at, mb in self.samples if at >= start]


def run(*command: str | Path, **options: Any) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
    done = subprocess.run([str(x) for x in command], capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, **options)
    if done.returncode:
        raise CheckError(f"{Path(command[0]).name} failed:\n{(done.stdout + done.stderr)[-1500:]}")
    return done


def make_environment(folder: Path) -> tuple[Path, float]:
    started = time.perf_counter()
    run(sys.executable, "-m", "venv", folder)
    python = folder / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    run(python, "-m", "pip", "install", "--disable-pip-version-check", "-q", "-r", ROOT / "requirements.txt")
    run(python, "-m", "pip", "check")
    return python, time.perf_counter() - started


def check_packages(python: Path) -> int:
    code = (
        "import importlib.util as u, importlib.metadata as m, json, sys;"
        "print(json.dumps([[n for n in sys.argv[1:] if u.find_spec(n)], len(list(m.distributions()))]))"
    )
    found, count = json.loads(run(python, "-c", code, *NOT_ALLOWED).stdout)
    if found:
        raise CheckError(f"requirements.txt brings in packages the app must not need: {', '.join(found)}")
    return count


def copy_tracked_files(folder: Path) -> str:
    """The files of the last commit, nothing else from the working folder."""
    archive = subprocess.run(["git", "archive", "HEAD"], cwd=ROOT, capture_output=True, check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(folder, filter="data")
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def use(page: Any, url: str, text: str) -> str:
    """One visitor: landing page, a suggestion, then every other screen."""
    v = Visitor(page, url)
    v.landing()
    v.button("Try a work order").first.click()
    v.arrived("triage")
    v.write(text)
    v.suggest()
    v.result.wait_for(state="visible")
    answer = v.main.inner_text()
    for screen in [*SCREENS][1:]:
        v.go(screen)
    return answer


def measure(server: Server, texts: list[str], settle: float) -> dict[str, Any]:
    from playwright.sync_api import sync_playwright

    out: dict[str, Any] = {}
    with sync_playwright() as play, Meter(server) as meter:
        browser = play.chromium.launch()
        pages = []
        started = time.perf_counter()
        for visitors in (1, 3):
            begin = time.perf_counter()
            while len(pages) < visitors:
                page = browser.new_context(viewport={"width": SIZES["desktop"][0], "height": SIZES["desktop"][1]}).new_page()
                if not pages:
                    Visitor(page, server.url).landing()
                    out["first_page_seconds"] = round(time.perf_counter() - started, 2)
                answer = use(page, server.url, texts[len(pages) % len(texts)])
                if not any(name in answer for name in c.label_names("trade").values()):
                    raise CheckError("The suggestion does not name a trade.")
                pages.append(page)
            time.sleep(settle)
            quiet = meter.since(time.perf_counter() - settle / 2)
            out[f"visitors_{visitors}"] = {
                "peak_mb": round(max(meter.since(begin)), 1),
                "steady_mb": round(sum(quiet) / len(quiet), 1),
            }
        browser.close()
        out["peak_mb"] = round(max(meter.since(0)), 1)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fixture", action="store_true", help="use a made-up bundle instead of the committed release")
    parser.add_argument("--port", type=int, help="default: any free port")
    parser.add_argument("--settle", type=float, default=6, help="quiet seconds before steady memory is read")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    from playwright.sync_api import Error as BrowserError

    # Windows can hold a file for a moment after the server stops
    with tempfile.TemporaryDirectory(prefix="trestlesort-", ignore_cleanup_errors=True) as name:
        folder = Path(name)
        try:
            print("Installing requirements.txt in a new environment")
            python, install_seconds = make_environment(folder / "env")
            packages = check_packages(python)
            print(f"  {packages} packages in {install_seconds:.0f} s, no training package")
            commit = copy_tracked_files(folder / "app")
            extra: dict[str, str] = {}
            bundle = folder / "app" / "release"
            if args.fixture:
                from trestlesort.fixture import build_fixture_bundle

                bundle = folder / "fixture"
                build_fixture_bundle(bundle)
                extra = {"TRESTLESORT_RELEASE": str(bundle), "TRESTLESORT_ALLOW_FIXTURE": "1"}
            elif not (bundle / c.MANIFEST).is_file():
                raise CheckError("The last commit holds no release. Commit release/ first, or use --fixture.")
            texts = [x["description"] for x in c.load_json(bundle / c.DEMO_INPUTS)]
            with serve(python, folder / "app", extra, args.port) as server:
                print(f"  healthy after {server.start_seconds:.1f} s")
                result = {
                    "checked_at": datetime.now(UTC).isoformat(timespec="seconds"),
                    "commit": commit,
                    "fixture": args.fixture,
                    "system": platform.system(),
                    "python": re.match(r"[\d.]+", platform.python_version())[0],
                    "streamlit": importlib.metadata.version("streamlit"),
                    "packages": packages,
                    "install_seconds": round(install_seconds, 1),
                    "cold_start_seconds": round(server.start_seconds, 2),
                    "limit_mb": LIMIT_MB,
                    **measure(server, texts, args.settle),
                }
        except (CheckError, RuntimeError, BrowserError, AssertionError) as error:
            print(f"FAIL  {error}")
            return 1
    result["passed"] = result["peak_mb"] <= LIMIT_MB
    c.dump_json(args.output, result)
    print(json.dumps(result, indent=2))
    print("PASS" if result["passed"] else f"FAIL  peak memory is above {LIMIT_MB} MB")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
