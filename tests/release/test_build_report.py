"""The report uses published numbers only and leaves no metadata in its images."""

import re
import subprocess
import sys

import pytest

from scripts import build_report as b
from scripts import check_claims as k
from trestlesort import contracts as c


def run(*args):
    return subprocess.run([sys.executable, "scripts/build_report.py", *map(str, args)], cwd=c.ROOT, capture_output=True, text=True, encoding="utf-8")


def test_a_fixture_never_becomes_the_published_report(fixture_bundle, tmp_path):
    assert run("--release", fixture_bundle).returncode == 2
    assert run("--release", fixture_bundle, "--allow-fixture").returncode == 2
    assert run("--release", tmp_path).returncode == 2


@pytest.mark.parametrize("kind", ["fixture_bundle", "filled_bundle"])
def test_report_is_complete_checked_and_clean(request, kind, tmp_path):
    root = request.getfixturevalue(kind)
    out = tmp_path / "docs"
    out.mkdir()
    (out / "finding.txt").write_text("A test sentence with <!--m:counts.rows:d-->0<!--/m--> orders.", encoding="utf-8")
    options = ("--release", root, "--output", out, "--allow-fixture")
    made = run(*options)
    assert made.returncode == 0, made.stderr
    text = (out / "results.md").read_text(encoding="utf-8")
    for title in ("Question", "Assumptions", "Data", "Candidates", "Words or characters", "Learning curve", "Mistakes", "Review burden", "One unexpected finding", "Limits", "Next experiment"):
        assert f"## {title}" in text
    assert "Test fixture" in text and "<!--m:counts.rows:d-->100<!--/m--> orders" in text
    assert k.check([out / "results.md"], k.load_sources(root), root=tmp_path) == []
    for name in re.findall(r"\(images/([\w.-]+)\)", text):
        data = (out / "images" / name).read_bytes()
        assert data.startswith(b"\x89PNG") and not re.search(rb"tEXt|iTXt|zTXt|eXIf|tIME|matplotlib", data)
    assert run(*options, "--check").returncode == 0
    (out / "results.md").write_text(text.replace("2027", "2028"), encoding="utf-8")
    assert run(*options, "--check").returncode == 1


def test_descriptions_cannot_break_the_table():
    assert "|" not in b.safe("a | b <b>") and "<" not in b.safe("a | b <b>")
