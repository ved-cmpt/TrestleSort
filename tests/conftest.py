import shutil
from pathlib import Path

import pytest

from trestlesort.fixture import build_fixture_bundle


@pytest.fixture(scope="session")
def _fixture_bundle(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("bundle") / "release"
    build_fixture_bundle(out)
    return out


@pytest.fixture
def fixture_bundle(_fixture_bundle, tmp_path) -> Path:
    """A private copy of the fixture bundle, safe to damage."""
    return Path(shutil.copytree(_fixture_bundle, tmp_path / "release"))
