"""The first page must not wait for packages that the app does not use."""

import os
import subprocess
import sys

from trestlesort import contracts as c

CODE = """
import sys
from trestlesort.ui import services
services._import_tokenizer()
from trestlesort.models.text import tokenise
assert "scipy.stats" not in sys.modules
assert tokenise("AHU-3 doesn’t start", r"[a-z0-9]+(?:[-'][a-z0-9]+)*") == ["ahu-3", "doesn't", "start"]
import scipy.stats  # hidden only during the import
"""


def test_the_tokenizer_loads_without_scipy_stats():
    env = {**os.environ, "PYTHONPATH": str(c.ROOT / "src")}
    done = subprocess.run([sys.executable, "-c", CODE], env=env, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr[-800:]
