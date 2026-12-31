import pytest

from trestlesort import contracts as c
from trestlesort import pipeline


def test_a_fixture_or_a_missing_bundle_is_never_reused(fixture_bundle, tmp_path):
    assert "fixture" in pipeline.reusable(fixture_bundle)
    assert "no bundle" in pipeline.reusable(tmp_path / "none")


def test_changed_inputs_and_damage_force_a_rebuild(fixture_bundle):
    path = fixture_bundle / c.MANIFEST
    manifest = c.load_json(path) | {"fixture": False}
    c.dump_json(path, manifest)
    assert pipeline.reusable(fixture_bundle) == ""
    c.dump_json(path, manifest | {"inputs": manifest["inputs"] | {"code": "x"}})
    assert "code" in pipeline.reusable(fixture_bundle)
    c.dump_json(path, manifest)
    (fixture_bundle / c.QUEUE).write_text("x")
    assert "changed" in pipeline.reusable(fixture_bundle)


def test_locks_stop_a_different_split_or_a_second_choice(tmp_path, monkeypatch):
    lock = tmp_path / "split.lock.json"
    monkeypatch.setattr(pipeline, "SPLIT_LOCK", lock)
    with pytest.raises(pipeline.LockError, match="not locked"):
        pipeline.check_split_lock({"data_sha256": "a", "split_sha256": "b"})
    c.dump_json(lock, {"data_sha256": "a", "split_sha256": "b"})
    pipeline.check_split_lock({"data_sha256": "a", "split_sha256": "b"})
    with pytest.raises(pipeline.LockError, match="no longer matches"):
        pipeline.check_split_lock({"data_sha256": "a", "split_sha256": "c"})
    monkeypatch.setattr(pipeline, "SELECTION", lock)
    with pytest.raises(pipeline.LockError, match="final"):
        pipeline.lock_selection()


def test_publish_replaces_the_whole_folder(tmp_path):
    source, target = tmp_path / "new", tmp_path / "release"
    source.mkdir(), target.mkdir()
    (source / "a").write_text("1")
    (target / "stale").write_text("0")
    pipeline.publish(source, target)
    assert [p.name for p in target.iterdir()] == ["a"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["new", "release"]
