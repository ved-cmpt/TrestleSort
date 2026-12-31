"""One temporary app server and one browser per test process.

The tests use release/ unless TRESTLESORT_RELEASE names another folder. A test fixture
also needs TRESTLESORT_ALLOW_FIXTURE=1.

    python -m pytest -m browser tests/browser -n 3 --dist loadfile
"""

import os
import re
import sys
from pathlib import Path
from urllib.parse import urlsplit

import pytest
from playwright.sync_api import sync_playwright

from scripts.app_server import serve
from tests.browser.screens import SCREENS, SIZES, Visitor
from trestlesort import contracts as c

PASSED_ON = ("TRESTLESORT_RELEASE", "TRESTLESORT_ALLOW_FIXTURE")


def release_folder() -> Path:
    return Path(os.environ.get("TRESTLESORT_RELEASE") or c.RELEASE_DIR).resolve()


def pytest_collection_modifyitems(items):
    here = Path(__file__).parent
    for item in items:
        if here in item.path.parents:
            item.add_marker(pytest.mark.browser)


@pytest.fixture(scope="session")
def release() -> Path:
    folder = release_folder()
    if not (folder / c.MANIFEST).is_file():
        pytest.fail("There is no release to test. Build one, or set TRESTLESORT_RELEASE.", pytrace=False)
    if c.load_json(folder / c.MANIFEST)["fixture"] and os.environ.get("TRESTLESORT_ALLOW_FIXTURE") != "1":
        pytest.fail("This release is a test fixture. Set TRESTLESORT_ALLOW_FIXTURE=1 to use it.", pytrace=False)
    return folder


@pytest.fixture(scope="session")
def metrics(release):
    return c.load_json(release / c.METRICS)


@pytest.fixture(scope="session")
def samples(release):
    return c.load_json(release / c.DEMO_INPUTS)


@pytest.fixture(scope="session")
def predict(release):
    """What the bundle answers, asked directly and not through the screen."""
    if c.load_json(release / c.MANIFEST)["fixture"]:
        from trestlesort.fixture import FixturePredictor

        return FixturePredictor().predict
    from trestlesort.models import load_bundle
    from trestlesort.models import predict as ask

    bundle = load_bundle(release)
    return lambda texts: ask(bundle, texts)


@pytest.fixture(scope="session")
def server():
    extra = {k: os.environ[k] for k in PASSED_ON if k in os.environ}
    if "TRESTLESORT_RELEASE" in extra:
        extra["TRESTLESORT_RELEASE"] = str(release_folder())
    with serve(sys.executable, c.ROOT, extra) as running:
        yield running


@pytest.fixture(scope="session")
def browser():
    with sync_playwright() as play:
        chromium = play.chromium.launch()
        yield chromium
        chromium.close()


@pytest.fixture
def new_visitor(browser, server):
    """Makes separate visitors. Afterwards none of them may have seen an error or left the site."""
    contexts, problems = [], []

    def make(size: tuple[int, int] = SIZES["desktop"], **options) -> Visitor:
        context = browser.new_context(viewport={"width": size[0], "height": size[1]}, accept_downloads=True, **options)
        contexts.append(context)
        context.set_default_timeout(15_000)
        page = context.new_page()
        page.on("console", lambda m: problems.append(f"console: {m.text[:300]}") if m.type == "error" and not is_probe(m.location["url"]) else None)
        page.on("pageerror", lambda e: problems.append(f"page error: {e}"))
        page.on("request", lambda r: problems.append(f"request to another host: {r.url[:200]}") if is_foreign(r.url) else None)
        page.on("response", lambda r: problems.append(f"HTTP {r.status}: {r.url[:200]}") if r.status >= 400 and not is_probe(r.url) else None)
        return Visitor(page, server.url)

    yield make
    for context in contexts:
        context.close()
    assert not problems, "\n".join(dict.fromkeys(problems))


def is_probe(url: str) -> bool:
    """Opened at /data, Streamlit first looks for its server at /data/_stcore and then at /_stcore.

    Only this one search is allowed to fail. It is part of Streamlit, not of the app.
    """
    return re.fullmatch(rf"/({'|'.join(SCREENS)})/_stcore/(health|host-config)", urlsplit(url).path) is not None


def is_foreign(url: str) -> bool:
    parts = urlsplit(url)
    return parts.scheme in ("http", "https", "ws", "wss") and parts.hostname != "127.0.0.1"


@pytest.fixture
def visitor(new_visitor):
    return new_visitor()
