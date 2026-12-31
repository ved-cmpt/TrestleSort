import pytest

from trestlesort import contracts as c
from trestlesort.fixture import FixturePredictor, fixture_rows


def test_fixture_covers_every_class_in_every_fold_and_the_test_rows():
    rows = fixture_rows()
    assert {r["label_source"] for r in rows} == {c.FIXTURE_LABEL_SOURCE}
    assert len({r["description"] for r in rows}) == len(rows)
    for fold in (-1, 0, 1, 2, 3):
        part = [r for r in rows if r["fold"] == fold]
        for task in c.TASKS:
            assert {r[f"{task}_label"] for r in part} == set(c.labels(task))


def test_fixture_bundle_matches_the_contract_and_says_it_is_a_fixture(fixture_bundle):
    manifest = c.load_json(fixture_bundle / c.MANIFEST)
    c.check_manifest(manifest)
    c.check_artifacts(fixture_bundle, manifest)
    assert manifest["fixture"] and c.load_json(fixture_bundle / c.METRICS)["fixture"]


def test_changed_or_missing_files_are_refused(fixture_bundle):
    manifest = c.load_json(fixture_bundle / c.MANIFEST)
    (fixture_bundle / c.QUEUE).write_text("changed")
    with pytest.raises(c.ContractError, match="changed"):
        c.check_artifacts(fixture_bundle, manifest)
    (fixture_bundle / c.QUEUE).unlink()
    with pytest.raises(c.ContractError, match="Missing"):
        c.check_artifacts(fixture_bundle, manifest)


@pytest.mark.parametrize("name", ["../x", "/etc/x", "C:/x", "a\\b"])
def test_unsafe_artifact_paths_are_refused(fixture_bundle, name):
    manifest = c.load_json(fixture_bundle / c.MANIFEST)
    manifest["artifacts"][name] = {"bytes": 0, "sha256": ""}
    with pytest.raises(c.ContractError, match="Unsafe"):
        c.check_manifest(manifest)


def test_predictions_explain_every_review():
    blank, short, unknown = FixturePredictor().predict(["  ", "fan belt", "zorbit quantiser flummoxed"])
    assert blank.review_reasons == ("blank",) and blank.trade.label is None
    assert "too_short" in short.review_reasons
    assert "unknown_words" in unknown.review_reasons
    with pytest.raises(ValueError):
        c.Prediction("x", short.trade, short.issue, short.priority, needs_review=False, review_reasons=("low_score",))
