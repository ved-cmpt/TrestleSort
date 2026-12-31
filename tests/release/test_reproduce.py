"""The rebuild comparison finds drift and leaves the release alone."""

import shutil

import pytest

from scripts import reproduce as r
from tests.release.conftest import edit_csv, edit_json
from trestlesort import contracts as c


class Lock(RuntimeError):
    pass


@pytest.fixture
def rebuild(fixture_bundle, tmp_path):
    """Runs the comparison with a stand-in build that copies the bundle and then changes it."""

    def go(change=lambda out: None) -> int:
        before = r.fingerprint(fixture_bundle)

        def build(out, *, log_runs):
            assert log_runs is False
            shutil.copytree(fixture_bundle, out)
            change(out)
            return c.load_json(out / c.MANIFEST)

        code = r.reproduce(fixture_bundle, tmp_path / "again", build, Lock)
        assert r.fingerprint(fixture_bundle) == before
        return code

    return go


def test_same_results(rebuild):
    assert rebuild() == 0


def test_volatile_fields_are_ignored(rebuild):
    def change(out):
        edit_json(out, c.METRICS, lambda m: (m.update(created_at="later", build_id="x"), m["tasks"]["trade"]["candidates"][0].update(fit_seconds=9)))

    assert rebuild(change) == 0


@pytest.mark.parametrize(
    ("amount", "code", "word"), [(1e-8, 0, "Same"), (1e-5, 3, "SMALL DRIFT"), (1e-2, 1, "DRIFT")]
)
def test_metric_drift(rebuild, capsys, amount, code, word):
    def change(out):
        def nudge(m):
            m["tasks"]["trade"]["candidates"][1]["mean"]["macro_f1"] += amount

        edit_json(out, c.METRICS, nudge)

    assert rebuild(change) == code
    assert word in capsys.readouterr().out


def test_data_selection_and_threshold_drift(rebuild, capsys):
    def change(out):
        edit_csv(out, "data/work_orders.csv", lambda rows: rows[0].update(site_id="SITE-X"))
        edit_json(out, c.METRICS, lambda m: m["review"].update(threshold=0.4005))
        edit_json(out, c.MANIFEST, lambda m: m["selected"].update(trade="xgboost_d3"))

    assert rebuild(change) == 1
    text = capsys.readouterr().out
    assert "data/work_orders.csv" in text and "manifest selected" in text and "DRIFT  metrics.json review.threshold" in text


def test_lock_error_is_drift(fixture_bundle, tmp_path, capsys):
    def build(out, *, log_runs):
        raise Lock("The data no longer matches.")

    assert r.reproduce(fixture_bundle, tmp_path / "again", build, Lock) == 1
    assert "DRIFT  The data no longer matches." in capsys.readouterr().out


def test_refuses_to_write_near_the_release(fixture_bundle, tmp_path):
    assert r.reproduce(fixture_bundle, fixture_bundle / "again", None, Lock) == 2
    assert r.reproduce(fixture_bundle, fixture_bundle.parent, None, Lock) == 2
    assert r.reproduce(tmp_path / "none", tmp_path / "again", None, Lock) == 2
