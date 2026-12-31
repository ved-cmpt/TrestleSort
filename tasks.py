"""Command runner. Usage: python tasks.py <target>

setup      create .venv, install the locked packages and the test browser
demo       build the release bundle, or check and keep the one already here
develop    development-only comparison (never reads the test rows)
test       unit, schema, leakage, numerical and screen tests
verify     check the release, recompute its numbers, run the browser checks
serve      run the app (--port 8501)
reproduce  rebuild everything in a separate folder and compare with the release
track      open the local experiment log at http://127.0.0.1:5000
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
VENV_PY = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
THREAD_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def python() -> str:
    return str(VENV_PY) if VENV_PY.exists() else sys.executable


def environment() -> dict[str, str]:
    env = dict(os.environ)
    old = env.get("PYTHONPATH")
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), *([old] if old else [])])
    env["PYTHONUTF8"] = "1"
    env["PYTHONHASHSEED"] = "0"
    for name in THREAD_VARS:
        env[name] = "1"
    return env


def run(*args: str) -> None:
    code = subprocess.run(list(args), cwd=ROOT, env=environment()).returncode
    if code:
        print(f"\nFAILED ({code}): {' '.join(args)}", file=sys.stderr)
        raise SystemExit(code)


def need(module: str) -> None:
    probe = subprocess.run([python(), "-c", f"import {module}"], capture_output=True)
    if probe.returncode:
        print(f"Missing package: {module}\nRun: python tasks.py setup", file=sys.stderr)
        raise SystemExit(2)


def setup(_: argparse.Namespace) -> None:
    if sys.version_info[:2] != (3, 11) and not VENV_PY.exists():
        raise SystemExit("Python 3.11 is required. Run: py -3.11 tasks.py setup")
    if not VENV_PY.exists():
        run(sys.executable, "-m", "venv", str(VENV))
    run(python(), "-m", "pip", "install", "--disable-pip-version-check", "-q", "-r", "requirements-dev.txt")
    run(python(), "-m", "pip", "check")
    run(python(), "-c", "import streamlit, sklearn, xgboost, mlflow, nltk, plotly; print('Packages ready')")
    run(python(), "-m", "playwright", "install", "chromium")


def demo(args: argparse.Namespace) -> None:
    need("sklearn")
    extra = ["--fixture"] if args.fixture else []
    run(python(), "-m", "trestlesort.pipeline", "demo", *extra)


def develop(_: argparse.Namespace) -> None:
    need("sklearn")
    run(python(), "-m", "trestlesort.pipeline", "develop")


def test(args: argparse.Namespace) -> None:
    need("pytest")
    run(python(), "-m", "pytest", "-m", "not browser", "-n", str(args.workers), "--dist", "loadfile", *args.extra)


def verify(_: argparse.Namespace) -> None:
    need("playwright")
    run(python(), "scripts/verify_release.py", "--release", "release")
    run(python(), "scripts/check_claims.py")
    run(python(), "-m", "pytest", "-m", "browser", "-n", "3", "--dist", "loadfile", "tests/browser")


def serve(args: argparse.Namespace) -> None:
    need("streamlit")
    run(python(), "-m", "streamlit", "run", "app.py", "--server.port", str(args.port), "--server.address", args.address, "--server.headless", "true")


def reproduce(_: argparse.Namespace) -> None:
    need("sklearn")
    run(python(), "scripts/reproduce.py")


def track(args: argparse.Namespace) -> None:
    need("mlflow")
    run(python(), "-m", "mlflow", "ui", "--host", "127.0.0.1", "--port", str(args.track_port), "--backend-store-uri", "sqlite:///runs/mlflow.db")


TARGETS = {f.__name__: f for f in (setup, demo, develop, test, verify, serve, reproduce, track)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("target", choices=TARGETS)
    parser.add_argument("--port", type=int, default=8501)
    parser.add_argument("--address", default="localhost")
    parser.add_argument("--track-port", type=int, default=5000)
    parser.add_argument("--workers", type=int, default=4, help="parallel test workers")
    parser.add_argument("--fixture", action="store_true", help="build a small test-only bundle in runs/fixture")
    args, args.extra = parser.parse_known_args()
    if args.extra and args.target != "test":
        parser.error(f"unknown arguments: {' '.join(args.extra)}")
    TARGETS[args.target](args)


if __name__ == "__main__":
    main()
