import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from trestlesort import contracts as c
from trestlesort.models import benchmark, load_bundle, run_benchmark, run_development
from trestlesort.models.studies import nested_families


def read_all(folder, *skip):
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file() and p.name not in skip}


def steady(metrics):
    """Metrics without the clock."""
    out = json.loads(json.dumps(metrics))
    out["created_at"] = out["build_id"] = None
    for info in out["tasks"].values():
        for m in info["candidates"]:
            m["fit_seconds"] = None
    return out


@pytest.fixture(scope="module")
def developed(toy, toy_data, config, tmp_path_factory):
    out = tmp_path_factory.mktemp("develop") / "out"
    return out, run_development(toy, config, out, data_dir=toy_data)


def test_development_never_reads_the_test_rows(toy, toy_data, config, developed, tmp_path):
    changed = toy.copy()
    test = changed["split"] == "test"
    changed.loc[test, "description"] = "electrical breaker panel nonsense"
    for task in c.TASKS:
        changed.loc[test, f"{task}_label"] = "not a label"
    changed.loc[test, "fold"] = 0
    out, metrics = developed
    again = run_development(changed, config, tmp_path / "changed", data_dir=toy_data)
    only = run_development(toy[~test], config, tmp_path / "only", data_dir=toy_data)
    assert steady(metrics) == steady(again) == steady(only)
    assert read_all(out, c.METRICS) == read_all(tmp_path / "changed", c.METRICS) == read_all(tmp_path / "only", c.METRICS)
    used = set(pd.read_csv(out / c.oof_file("trade"))["work_order_id"])
    assert used == set(toy.loc[~test, "work_order_id"])


def test_development_output_has_the_agreed_shape(developed, config, toy):
    out, metrics = developed
    assert c.load_json(out / c.METRICS) == metrics
    assert metrics["counts"]["test_rows"] == 0 and metrics["review"]["test"] is None and metrics["errors"] == []
    for task, info in metrics["tasks"].items():
        assert info["test"] == {} and info["labels"] == list(c.labels(task))
        assert [m["id"] for m in info["candidates"]] == [s["id"] for s in config["candidates"] if task in s["tasks"]]
        rows = pd.read_csv(out / c.oof_file(task))
        scores = [f"score_{k}" for k in c.labels(task)]
        assert list(rows.columns) == [*c.ROW_COLUMNS, "fold", "candidate", *scores]
        for m in info["candidates"]:
            mine = rows[rows["candidate"] == m["id"]]
            assert len(mine) == metrics["counts"]["development_rows"]
            assert (np.array(c.labels(task))[mine[scores].to_numpy().argmax(axis=1)] == mine["predicted_label"]).all()
            assert np.trace(m["confusion"]) / len(mine) == pytest.approx((mine["true_label"] == mine["predicted_label"]).mean())
            assert sum(f["rows"] for f in m["folds"]) == len(mine)
    best = {m["id"]: m for m in metrics["tasks"]["trade"]["candidates"]}[metrics["tasks"]["trade"]["selected"]]
    assert best["mean"]["macro_f1"] > 0.5  # the toy words can be learned


def test_studies_have_the_agreed_shape(developed, config):
    out, metrics = developed
    studies = c.load_json(out / c.STUDIES)
    chosen = metrics["tasks"]["trade"]["selected"]
    best = next(m for m in metrics["tasks"]["trade"]["candidates"] if m["id"] == chosen)
    assert set(studies) == {"schema_version", "fixture", "word_vs_char", "learning_curve", "mistakes", "easiness"}
    assert all(set(v) == {"word", "char"} for v in studies["word_vs_char"].values())
    points = studies["learning_curve"]["points"]
    assert [p["fraction"] for p in points] == config["learning_curve_fractions"]
    assert points[-1]["families"] == metrics["counts"]["development_families"]
    assert points[-1]["macro_f1_mean"] == pytest.approx(best["mean"]["macro_f1"])  # all families: the same fit again
    mistakes = studies["mistakes"]
    assert mistakes["candidate"] == chosen and sum(p["rows"] for p in mistakes["pairs"]) == mistakes["wrong_rows"]
    assert mistakes["wrong_rows"] == mistakes["rows"] - np.trace(best["confusion"])
    assert 0 < len(mistakes["examples"]) <= 10
    for item in studies["easiness"]:
        assert set(item) == {"name", "value", "detail"} and 0 <= item["value"] <= 1


def test_learning_curve_families_are_nested_and_cover_every_trade():
    families = np.array([f"F{i}" for i in range(40)])
    y, folds = np.arange(40) % 5, np.arange(40) // 5 % 4
    sets = nested_families(families, y, folds, [0.2, 0.4, 0.6, 0.8, 1.0], 1)
    assert all(a <= b for a, b in zip(sets, sets[1:], strict=False)) and sets[-1] == set(families)
    for chosen in sets:
        inside = np.isin(families, list(chosen))
        for fold in range(4):
            assert set(y[inside & (folds != fold)]) == set(range(5))


def test_release_matches_the_contract(release, toy):
    manifest, metrics = c.load_json(release / c.MANIFEST), c.load_json(release / c.METRICS)
    c.check_manifest(manifest)
    c.check_artifacts(release, manifest)
    assert set(manifest) == set(c.MANIFEST_KEYS) and manifest["fixture"] is metrics["fixture"] is False
    assert manifest["build_id"] == c.build_id(manifest["artifacts"])
    assert manifest["split_sha256"] == c.sha256_file(release / "data/splits.csv")
    assert manifest["counts"] == metrics["counts"] and metrics["counts"]["rows"] == len(toy)
    assert set(manifest["artifacts"]) == {p.relative_to(release).as_posix() for p in release.rglob("*") if p.is_file()} - {c.MANIFEST}
    wrong = 0
    for task, info in metrics["tasks"].items():
        assert set(info["test"]) == {info["selected"], info["baseline"]}
        rows = pd.read_csv(release / c.test_file(task), keep_default_na=False)
        assert list(rows.columns) == [*c.ROW_COLUMNS, "candidate", *(f"score_{k}" for k in c.labels(task)), "needs_review", "review_reasons"]
        mine = rows[rows["candidate"] == info["selected"]]
        wrong += int((mine["true_label"] != mine["predicted_label"]).sum())
        filled = rows["needs_review"].astype(str) != ""
        assert (filled == ((rows["candidate"] == info["selected"]) & (task == "trade"))).all()
        result = info["test"][info["selected"]]
        assert result["interval"]["low"] <= result["macro_f1"] <= result["interval"]["high"]
    assert len(metrics["errors"]) == wrong
    review = metrics["review"]
    trade = pd.read_csv(release / c.test_file("trade"), keep_default_na=False)
    trade = trade[trade["candidate"] == manifest["selected"]["trade"]]
    assert review["test"]["accepted"] == (trade["needs_review"].astype(str) == "False").sum()


def test_queue_demo_inputs_and_summary(release, toy):
    queue = pd.read_csv(release / c.QUEUE, keep_default_na=False)
    test = toy[toy["split"] == "test"].set_index("work_order_id")
    assert list(queue.columns) == list(c.QUEUE_COLUMNS) and 0 < len(queue) <= 60
    assert set(queue["work_order_id"]) <= set(test.index) and queue["trade"].nunique() > 2
    trade = pd.read_csv(release / c.test_file("trade")).drop_duplicates("work_order_id").set_index("work_order_id")
    assert (trade.loc[queue["work_order_id"], "predicted_label"].to_numpy() == queue["trade"]).all()
    assert all(set(i) == {"id", "title", "description", "purpose"} for i in c.load_json(release / c.DEMO_INPUTS))
    summary = (release / c.RUN_SUMMARY).read_text(encoding="utf-8")
    assert str(c.ROOT) not in summary and c.ROOT.as_posix() not in summary and "Users" not in summary
    parity = json.loads(summary)["export_parity"]
    assert set(parity) == set(c.TASKS) and all(p["rows"] == len(test) for p in parity.values())


def test_the_same_input_gives_the_same_release(release, toy, toy_data, config, tmp_path):
    shuffled = toy.sample(frac=1, random_state=3)
    run_benchmark(shuffled, config, tmp_path / "again", data_dir=toy_data)
    timed = (c.MANIFEST, c.METRICS, c.RUN_SUMMARY)
    assert read_all(release, *timed) == read_all(tmp_path / "again", *timed)
    first, second = (steady(c.load_json(f / c.METRICS)) for f in (release, tmp_path / "again"))
    assert first == second


def locked(release):
    metrics = c.load_json(release / c.METRICS)
    return {"selected": {t: metrics["tasks"][t]["selected"] for t in c.TASKS}, "threshold": metrics["review"]["threshold"]}


@pytest.mark.parametrize("change", ["threshold", "trade", "shape"])
def test_a_different_locked_choice_stops_before_the_test_rows(release, toy, toy_data, config, tmp_path, monkeypatch, change):
    selection = locked(release)
    if change == "threshold":
        selection["threshold"] = 0.123
    elif change == "trade":
        selection["selected"]["trade"] = "most_frequent"
    else:
        del selection["threshold"]
    monkeypatch.setattr(benchmark, "_evaluate", lambda *a: pytest.fail("the test rows were scored"))
    with pytest.raises(c.ContractError, match="locked"):
        run_benchmark(toy, config, tmp_path / "out", data_dir=toy_data, selection=selection)
    assert list(tmp_path.glob("**/out*")) == []


def test_the_locked_choice_passes_and_test_rows_are_scored_once(release, toy, toy_data, config, tmp_path, monkeypatch):
    calls, plain = [], benchmark._evaluate
    monkeypatch.setattr(benchmark, "_evaluate", lambda *a: calls.append(1) or plain(*a))
    manifest = run_benchmark(toy, config, tmp_path / "out", data_dir=toy_data, selection=locked(release))
    assert calls == [1] and manifest["selected"] == locked(release)["selected"]


def test_a_failed_build_keeps_the_old_release(release, toy, toy_data, config, monkeypatch):
    before = read_all(release)

    def broken(*args):
        raise RuntimeError("The exported model differs")

    monkeypatch.setattr(benchmark, "_check_parity", broken)
    with pytest.raises(RuntimeError, match="differs"):
        run_benchmark(toy, config, release, data_dir=toy_data)
    assert read_all(release) == before
    assert [p.name for p in release.parent.iterdir()] == ["release"]


def test_a_failed_swap_puts_the_old_folder_back(tmp_path, monkeypatch):
    out = tmp_path / "release"
    c.dump_json(out / c.METRICS, {"old": True})
    plain = Path.rename

    def rename(self, target):
        if ".new-" in self.name:
            raise OSError("busy")
        return plain(self, target)

    monkeypatch.setattr(Path, "rename", rename)
    with pytest.raises(OSError, match="busy"):
        benchmark.write_folder(out, lambda f: c.dump_json(f / c.METRICS, {"old": False}))
    assert c.load_json(out / c.METRICS) == {"old": True} and [p.name for p in tmp_path.iterdir()] == ["release"]


def test_a_folder_with_other_files_is_not_replaced(tmp_path):
    (tmp_path / "notes.txt").write_text("keep")
    with pytest.raises(c.ContractError, match="will not be replaced"):
        benchmark.write_folder(tmp_path, lambda f: None)
    assert (tmp_path / "notes.txt").exists()


def test_parity_check_refuses_a_gap_or_a_changed_label():
    a = np.array([[0.5, 0.4]])
    assert benchmark._check_parity(a, a + 1e-9, 1e-5, "x")["rows"] == 1
    for other in (a + 1e-3, a * np.nan, np.array([[0.4999999, 0.5]])):
        with pytest.raises(RuntimeError, match="differs"):
            benchmark._check_parity(a, other, 0.2 if other[0, 1] == 0.5 else 1e-5, "x")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d.assign(family_id=d["family_id"].where(d["split"] == "development", "F-0001")), "share a family_id"),
        (lambda d: d.assign(description=d["description"].where(d["split"] == "development", d["description"].iloc[0].upper())), "share a description"),
        (lambda d: d.drop(columns="site_id"), "Missing columns"),
        (lambda d: d.assign(trade_label="unclear"), "Unknown trade labels"),
        (lambda d: d.assign(fold=0), "folds"),
        (lambda d: d.assign(split="train"), "no development rows"),
        (lambda d: d.assign(site_id="SITE-Z"), "does not match"),
    ],
)
def test_bad_rows_are_refused(toy, toy_data, config, tmp_path, change, message):
    with pytest.raises(c.ContractError, match=message):
        run_benchmark(change(toy), config, tmp_path / "out", data_dir=toy_data)


def test_missing_data_files_are_named(toy, toy_data, config, tmp_path):
    folder = shutil.copytree(toy_data, tmp_path / "data")
    (folder / "eda.json").unlink()
    with pytest.raises(c.ContractError, match="eda.json"):
        run_benchmark(toy, config, tmp_path / "out", data_dir=folder)


def test_fixture_rows_are_marked_as_a_fixture(fixture_bundle, config, tmp_path):
    data = fixture_bundle / "data"
    df = pd.read_csv(data / "work_orders.csv", keep_default_na=False)
    manifest = run_benchmark(df, config, tmp_path / "out", data_dir=data)
    assert manifest["fixture"] is True and load_bundle(tmp_path / "out").is_fixture
    for name in (c.METRICS, c.STUDIES, c.RUN_SUMMARY):
        assert c.load_json(tmp_path / "out" / name)["fixture"] is True


def test_demo_inputs_come_from_the_file_when_it_exists(tmp_path):
    path = tmp_path / "demo_inputs.json"
    assert len(benchmark.demo_inputs(path)) == 3
    item = {"id": "a", "title": "A", "description": "Fan belt", "purpose": "Try"}
    c.dump_json(path, [item])
    assert benchmark.demo_inputs(path) == [item]
    c.dump_json(path, [{"id": "a"}])
    with pytest.raises(c.ContractError, match="demo_inputs"):
        benchmark.demo_inputs(path)


@pytest.mark.slow
def test_runs_are_logged_locally_when_asked(toy, toy_data, config, tmp_path):
    from mlflow.tracking import MlflowClient

    metrics = run_development(toy, config, tmp_path / "out", data_dir=toy_data, log_runs=True, runs_dir=tmp_path / "runs")
    client = MlflowClient(tracking_uri=f"sqlite:///{(tmp_path / 'runs/mlflow.db').as_posix()}")
    runs = client.search_runs([client.get_experiment_by_name("trestlesort").experiment_id])
    assert len(runs) == 1 + sum(len(t["candidates"]) for t in metrics["tasks"].values())
    last = next(r for r in runs if r.info.run_name == "evaluation")
    assert {a.path for a in client.list_artifacts(last.info.run_id)} == {c.METRICS, c.STUDIES}
