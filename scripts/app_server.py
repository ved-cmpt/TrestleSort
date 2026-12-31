"""Start the app on a free port and always stop it. Used by the browser and install checks."""

from __future__ import annotations

import os
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import psutil

THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
HEALTH = "/_stcore/health"


@dataclass(frozen=True)
class Server:
    url: str
    process: psutil.Process
    start_seconds: float  # from launch to the first healthy answer
    log: Path

    def tree(self) -> list[psutil.Process]:
        try:
            return [self.process, *self.process.children(recursive=True)]
        except psutil.NoSuchProcess:
            return []


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def healthy(url: str) -> bool:
    try:
        with urllib.request.urlopen(url + HEALTH, timeout=2) as answer:
            return answer.status == 200
    except (urllib.error.URLError, OSError):
        return False


def stop(process: psutil.Process) -> None:
    """Stop the server and everything it started."""
    try:
        everyone = [*process.children(recursive=True), process]
    except psutil.NoSuchProcess:
        return
    for one in everyone:
        try:
            one.terminate()
        except psutil.NoSuchProcess:
            pass
    for one in psutil.wait_procs(everyone, timeout=5)[1]:
        one.kill()
    psutil.wait_procs(everyone, timeout=5)


@contextmanager
def serve(python: Path | str, folder: Path, extra: dict[str, str] | None = None, port: int | None = None, wait: float = 90) -> Iterator[Server]:
    """Run ``app.py`` in ``folder`` with its own environment and no inherited Python path."""
    port = port or free_port()
    url = f"http://127.0.0.1:{port}"
    if healthy(url):
        raise RuntimeError(f"Port {port} already has a running app. Stop it first.")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "STREAMLIT_", "TRESTLESORT_"))}
    env |= {"PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1", **dict.fromkeys(THREAD_VARS, "1"), **(extra or {})}
    options = {"port": port, "address": "127.0.0.1", "headless": "true", "fileWatcherType": "none"}
    command = [str(python), "-m", "streamlit", "run", "app.py", *(f"--server.{k}={v}" for k, v in options.items())]
    handle, name = tempfile.mkstemp(suffix=".log")
    log = Path(name)
    started = time.perf_counter()
    child = subprocess.Popen(command, cwd=folder, env=env, stdout=handle, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    os.close(handle)
    process = psutil.Process(child.pid)
    try:
        while not healthy(url):
            if child.poll() is not None or time.perf_counter() - started > wait:
                raise RuntimeError("The app did not start:\n" + log.read_text(encoding="utf-8", errors="replace")[-2000:])
            time.sleep(0.05)
        yield Server(url, process, time.perf_counter() - started, log)
    finally:
        stop(process)
        child.wait(timeout=10)
        log.unlink(missing_ok=True)
