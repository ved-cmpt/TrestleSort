"""Keep every published number equal to the release.

    python scripts/check_claims.py            check README.md and docs/*.md
    python scripts/check_claims.py --write    fill the numbers in from the release

Marker syntax
-------------
A number sits between two HTML comments, which are invisible on the page:

    Macro F1 was <!--m:tasks.trade.test.selected.macro_f1:.2f-->0.00<!--/m-->.

    <!--m:PATH:FORMAT-->value<!--/m-->

PATH uses dots. It starts in metrics.json unless the first word names another file:

    counts.rows                                   metrics.json
    manifest.build_id                             manifest.json
    eda.counts.development.families               data/eda.json
    studies.learning_curve.points.-1.rows         studies.json
    config.review.min_gap                         config/run.json

Steps in a path
    selected, baseline   the candidate id of that task: tasks.trade.test.baseline.accuracy
    a name               in a list, the item with that id, label, name, token, fold or task:
                         tasks.trade.candidates.xgboost_d3.mean.macro_f1
                         tasks.trade.test.selected.per_class.civil.recall
    a label              in a confusion matrix, true label then predicted label:
                         tasks.trade.test.selected.confusion.civil.plumbing
    a number             position in a list, -1 is the last
    count                length of a list, for example errors.count

FORMAT is a Python format: .2f, .3f, d, ",d" (1,200), .0% and .1% (the value times 100 with a
percent sign), +.2f. Leave it out, with its colon, for text such as a model id. An
undefined value (null) is written as "not defined".

While there is no release, a marker must hold the words "not measured yet".

Unmarked numbers
----------------
A line that names a result (F1, accuracy, coverage, rows, families and so on) next to a
plain number fails too, so that no typed result is missed. End a line that is not a
result, such as a target or a definition, with <!--m:ok-->. Text in code is ignored.
So is the table between measured:start and measured:end in the data card: a program writes
it, and tests/data checks that it still matches the data.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from trestlesort import contracts as c  # noqa: E402

MARKER = re.compile(r"<!--m:(?P<path>[^:\s>]+?)(?::(?P<format>[^>\s]+?))?-->(?P<value>.*?)<!--/m-->")
GENERATED = re.compile(r"<!-- measured:start -->.*?<!-- measured:end -->", re.S)
OPENING = re.compile(r"<!--m:(?!ok-->)")
CODE = re.compile(r"^(```|~~~).*?^\1[ \t]*$|`[^`\n]+`", re.M | re.S)
WAITING = "not measured yet"
FILES = {"manifest": c.MANIFEST, "metrics": c.METRICS, "studies": c.STUDIES, "eda": f"data/{c.DATA_FILES['eda']}"}
NAMES = ("id", "label", "name", "token", "fold", "task", "work_order_id")
RESULT = re.compile(
    r"\b(macro|weighted)?[ -]?f1\b|\b(accuracy|precision|recall|coverage|review share|error rate)\b.*?(?<![\w.])(0?\.\d+|1\.0+|\d+(\.\d+)?\s?%)", re.I
)
DECIMAL = re.compile(r"(?<![\w.])(0?\.\d+|1\.0+|\d+(\.\d+)?\s?%)(?![\w])")
COUNT = re.compile(r"(?<![\w.,-])\d[\d,]*\s+(?:[a-z-]+\s+){0,2}(rows|families|descriptions|work orders|orders)\b", re.I)


class ClaimError(ValueError):
    """A path or format that cannot be resolved."""


def load_sources(release: Path) -> dict[str, Any] | None:
    """All readable files by root name, or None when there is no release."""
    if not (release / c.MANIFEST).is_file():
        return None
    return {**{name: c.load_json(release / file) for name, file in FILES.items()}, "config": c.load_config()}


def lookup(sources: dict[str, Any], path: str) -> Any:
    steps = path.split(".")
    value: Any = sources[steps.pop(0)] if steps[0] in sources else sources["metrics"]
    task: dict[str, Any] = {}
    for step in steps:
        if isinstance(value, dict):
            if "selected" in value and "labels" in value and "candidates" in value:
                task = value
            key = step if step in value else task.get(step, step) if step in ("selected", "baseline") else step
            if key not in value:
                raise ClaimError(f"{path}: no {step!r}")
            value = value[key]
        elif isinstance(value, list):
            value = _item(value, step, task, path)
        else:
            raise ClaimError(f"{path}: nothing below {step!r}")
    return value


def _item(value: list[Any], step: str, task: dict[str, Any], path: str) -> Any:
    if step == "count":
        return len(value)
    wanted = str(task.get(step, step)) if step in ("selected", "baseline") else step
    if not all(isinstance(x, dict) for x in value) and wanted in task.get("labels", ()):
        return value[task["labels"].index(wanted)]
    for name in NAMES:
        for x in value:
            if isinstance(x, dict) and name in x and str(x[name]) == wanted:
                return x
    if re.fullmatch(r"-?\d+", step) and -len(value) <= int(step) < len(value):
        return value[int(step)]
    raise ClaimError(f"{path}: no item {step!r}")


def render(value: Any, spec: str | None) -> str:
    if value is None:
        return "not defined"
    if isinstance(value, (dict, list)):
        raise ClaimError("the path stops at a group of values, not at one value")
    try:
        return format(value, spec) if spec else str(value)
    except ValueError as error:
        raise ClaimError(f"format {spec!r} does not fit {value!r}") from error


def marker(sources: dict[str, Any], path: str, spec: str = "") -> str:
    """A filled marker, for scripts that write documents."""
    return f"<!--m:{path}{':' + spec if spec else ''}-->{render(lookup(sources, path), spec)}<!--/m-->"


def outside_code(text: str) -> Iterator[tuple[int, int]]:
    start = 0
    for block in CODE.finditer(text):
        yield start, block.start()
        start = block.end()
    yield start, len(text)


def fill(text: str, sources: dict[str, Any] | None, problems: list[str], name: str) -> str:
    """Return the text with every marker filled. Broken markers are reported and kept."""

    def replace(found: re.Match[str]) -> str:
        try:
            value = WAITING if sources is None else render(lookup(sources, found["path"]), found["format"])
        except ClaimError as error:
            problems.append(f"{name}: {error}")
            return found[0]
        return found[0][: found.start("value") - found.start()] + value + "<!--/m-->"

    out, end = [], 0
    for start, stop in outside_code(text):
        part = text[start:stop]
        if len(OPENING.findall(part)) != len(MARKER.findall(part)):
            problems.append(f"{name}: a marker is not closed or is written wrongly")
        out += [text[end:start], MARKER.sub(replace, part)]
        end = stop
    return "".join(out)


def differences(text: str, wanted: str, name: str) -> list[str]:
    out = []
    for n, (old, new) in enumerate(zip(text.splitlines(), wanted.splitlines(), strict=True), 1):
        for a, b in zip(MARKER.finditer(old), MARKER.finditer(new), strict=True):
            if a["value"] != b["value"]:
                out.append(f"{name}:{n}: {a['path']} says {a['value']!r}, the release says {b['value']!r}")
    return out


def unmarked(text: str, name: str) -> list[str]:
    blank = text
    for skipped in (CODE, GENERATED):
        blank = skipped.sub(lambda m: re.sub(r"[^\n]", " ", m[0]), blank)
    out = []
    for n, line in enumerate(blank.splitlines(), 1):
        if "<!--m:ok-->" in line:
            continue
        rest = re.sub(r"\]\([^)]*\)|https?://\S+|<!--.*?-->", " ", MARKER.sub(" ", line))
        hit = (RESULT.search(rest) and DECIMAL.search(rest)) or COUNT.search(rest)
        if hit:
            out.append(f"{name}:{n}: {hit[0].strip()!r} looks like a result without a marker")
    return out


def documents(root: Path) -> list[Path]:
    return [p for p in (root / "README.md", *sorted((root / "docs").glob("*.md"))) if p.is_file()]


def check(paths: list[Path], sources: dict[str, Any] | None, write: bool = False, root: Path = ROOT) -> list[str]:
    problems: list[str] = []
    for path in paths:
        name = path.relative_to(root).as_posix() if path.is_relative_to(root) else path.name
        text = path.read_bytes().decode("utf-8")
        wanted = fill(text, sources, problems, name)
        if write and wanted != text:
            path.write_bytes(wanted.encode("utf-8"))
            print(f"updated {name}")
        elif not write:
            problems += differences(text, wanted, name)
        problems += unmarked(wanted, name)
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="*", type=Path, help="default: README.md and docs/*.md")
    parser.add_argument("--release", type=Path, default=c.RELEASE_DIR)
    parser.add_argument("--write", action="store_true", help="fill in the numbers instead of checking them")
    parser.add_argument("--allow-fixture", action="store_true", help="use a test fixture, for development only")
    args = parser.parse_args()
    sources = load_sources(args.release)
    if sources and sources["manifest"]["fixture"] and not args.allow_fixture:
        print("FAIL  this release is a test fixture, its numbers must not be published")
        return 1
    paths = [p.resolve() for p in args.files] or documents(ROOT)
    problems = check(paths, sources, args.write)
    markers = sum(len(MARKER.findall(CODE.sub("", p.read_text(encoding="utf-8")))) for p in paths)
    for line in problems:
        print(f"FAIL  {line}")
    state = "no release yet" if sources is None else f"build {sources['manifest']['build_id']}"
    print(f"{markers} marked numbers in {len(paths)} files, {len(problems)} problems ({state})")
    return 1 if problems else 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
