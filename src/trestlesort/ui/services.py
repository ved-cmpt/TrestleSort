"""The only place where screens touch the release bundle and the model.

The bundle is read-only and shared, so it is cached for the whole server. Nothing a
visitor types is cached or logged here.

TRESTLESORT_RELEASE        another release folder, for development and tests
TRESTLESORT_ALLOW_FIXTURE  "1" also accepts a test fixture found in that folder
"""

from __future__ import annotations

import csv
import sys
import logging
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import streamlit as st

from trestlesort import contracts as c

log = logging.getLogger("trestlesort.ui")


@dataclass(frozen=True)
class Release:
    root: Path
    stamp: int
    fixture: bool
    metrics: dict[str, Any]
    _predict: Callable[[list[str]], list[c.Prediction]]

    def predict(self, text: str) -> c.Prediction:
        return self._predict([text])[0]


def release() -> Release | None:
    """The checked bundle, or None when it is missing, damaged or not allowed."""
    override = os.environ.get("TRESTLESORT_RELEASE")
    root = Path(override) if override else c.RELEASE_DIR
    fixture_ok = bool(override) and os.environ.get("TRESTLESORT_ALLOW_FIXTURE") == "1"
    try:
        stamp = (root / c.MANIFEST).stat().st_mtime_ns
        found = _load(str(root), stamp)
    except Exception as error:  # any broken file must end in the same calm message
        log.warning("Release bundle not available (%s)", type(error).__name__)
        return None
    if found.fixture and not fixture_ok:
        log.warning("Release bundle not available (test fixture refused)")
        return None
    return found


@st.cache_resource(show_spinner=False, max_entries=2)
def _load(root: str, stamp: int) -> Release:
    folder = Path(root)
    manifest = c.load_json(folder / c.MANIFEST)
    c.check_manifest(manifest)
    if manifest["fixture"]:
        from trestlesort.fixture import FixturePredictor

        c.check_artifacts(folder, manifest)
        return Release(folder, stamp, True, c.load_json(folder / c.METRICS), FixturePredictor().predict)

    _import_tokenizer()
    from trestlesort.models import load_bundle, predict

    bundle = load_bundle(folder)
    return Release(folder, stamp, bundle.is_fixture, bundle.metrics, lambda texts: predict(bundle, texts))


def _import_tokenizer() -> None:
    """Import NLTK without scipy, which takes over a second and serves only parts not used here.

    NLTK expects that scipy can be missing. The tokenizer itself does not use it.
    """
    hidden = "scipy" not in sys.modules
    if hidden:
        sys.modules["scipy"] = None  # type: ignore[assignment]
    try:
        import nltk.tokenize  # noqa: F401
    finally:
        if hidden:
            sys.modules.pop("scipy", None)


def read_json(found: Release, name: str) -> Any:
    return _json(str(found.root / name), found.stamp)


def read_rows(found: Release, name: str) -> list[dict[str, str]]:
    """Rows of one release CSV as plain dictionaries. Treat them as read-only."""
    return _rows(str(found.root / name), found.stamp)


@st.cache_resource(show_spinner=False, max_entries=8)
def _json(path: str, stamp: int) -> Any:
    return c.load_json(Path(path))


@st.cache_resource(show_spinner=False, max_entries=8)
def _rows(path: str, stamp: int) -> list[dict[str, str]]:
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def work_orders(found: Release) -> list[dict[str, str]]:
    return read_rows(found, f"data/{c.DATA_FILES['work_orders']}")


def queue(found: Release) -> list[dict[str, str]]:
    return read_rows(found, c.QUEUE)


def demo_inputs(found: Release) -> list[dict[str, str]]:
    return read_json(found, c.DEMO_INPUTS)


def demo(found: Release, kind: str) -> tuple[dict[str, str], c.Prediction] | None:
    """The first example input that the model itself treats that way."""
    wanted = {
        "clear": lambda p: not p.needs_review,
        "close": lambda p: "close_call" in p.review_reasons and "unknown_words" not in p.review_reasons,
        "unsure": lambda p: p.needs_review and not {"unknown_words", "blank", "too_short"} & set(p.review_reasons),
        "unknown": lambda p: "unknown_words" in p.review_reasons,
    }[kind]
    return next((pair for pair in _demo_predictions(str(found.root), found.stamp, found) if wanted(pair[1])), None)


@st.cache_resource(show_spinner=False, max_entries=2)
def _demo_predictions(root: str, stamp: int, _found: Release) -> list[tuple[dict[str, str], c.Prediction]]:
    return [(item, _found.predict(item["description"])) for item in demo_inputs(_found)]
