"""The release check accepts a good bundle and names each kind of damage."""

import subprocess
import sys
import zipfile

import numpy as np
import pytest
from sklearn.metrics import f1_score

from scripts import verify_release as v
from tests.release.conftest import edit_csv, edit_json, library_scores, read_csv, sign, write_csv
from trestlesort import contracts as c

ROOT = c.ROOT


def failures(root, **options) -> dict[str, str]:
    return {name: detail for status, name, detail in v.verify(root, True, **options) if status == "FAIL"}


def notes(root, **options) -> set[str]:
    return {name for status, name, _ in v.verify(root, True, **options) if status == "NOTE"}


def run(*args):
    return subprocess.run([sys.executable, "scripts/verify_release.py", *map(str, args)], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")


# A good bundle


def test_fixture_passes_only_when_it_is_allowed(fixture_bundle):
    allowed = run("--release", fixture_bundle, "--allow-fixture")
    assert allowed.returncode == 0, allowed.stdout + allowed.stderr
    refused = run("--release", fixture_bundle)
    assert refused.returncode == 1
    assert "content.fixture: this is a test fixture" in refused.stdout


def test_filled_bundle_passes_every_recomputation(filled_bundle, locks):
    # The scores were replaced, so the stand-in scorer cannot repeat them.
    assert set(failures(filled_bundle, config_dir=locks)) == {"parity.reload"}
    skipped = notes(filled_bundle, config_dir=locks)
    assert not skipped & {"metrics.interval", "selection.rule", "selection.lock", "split.lock", "review.sweep", "review.threshold"}


def test_missing_release_fails(tmp_path):
    result = run("--release", tmp_path / "nothing")
    assert result.returncode == 1 and "manifest.json" in result.stdout


def test_a_relabelled_fixture_is_still_refused(fixture_bundle):
    for name in (c.METRICS, c.STUDIES, c.MANIFEST):
        edit_json(fixture_bundle, name, lambda value: value.update(fixture=False))
    failed = {name: detail for status, name, detail in v.verify(fixture_bundle) if status == "FAIL"}
    assert "fixture rows" in failed["content.fixture"]
    assert {"data.size", "data.label_source", "selection.rule", "metrics.interval", "review.sweep"} <= set(failed)


# Files


def test_missing_changed_and_extra_files(fixture_bundle):
    (fixture_bundle / c.QUEUE).unlink()
    (fixture_bundle / c.RUN_SUMMARY).write_text("{}", encoding="utf-8")
    (fixture_bundle / "notes.txt").write_text("hello", encoding="utf-8")
    failed = failures(fixture_bundle)
    assert "queue.csv is missing" in failed["manifest.files"] and "run_summary.json" in failed["manifest.files"]
    assert "notes.txt" in failed["manifest.unlisted"]


def test_same_size_change_is_found_by_hash(fixture_bundle):
    path = fixture_bundle / c.RUN_SUMMARY
    path.write_bytes(path.read_bytes().replace(b"runs", b"runz"))
    assert "hash differs" in failures(fixture_bundle)["manifest.files"]


def test_pickles_and_private_paths(fixture_bundle):
    models = fixture_bundle / "models" / "trade"
    models.mkdir(parents=True)
    (models / "weights.bin").write_bytes(b"\x80\x04K\x01.")
    np.savez(models / "objects.npz", a=np.array([{"x": 1}], dtype=object), allow_pickle=True)
    with zipfile.ZipFile(models / "wrapped.skops", "w") as archive:
        archive.writestr("inner.pkl", b"x")
    (fixture_bundle / "note.txt").write_text("saved in " + "/".join(["", "home", "someone", "x"]), encoding="utf-8")
    sign(fixture_bundle)
    failed = failures(fixture_bundle)
    assert all(name in failed["content.no_pickle"] for name in ("weights.bin", "objects.npz", "inner.pkl"))
    assert "note.txt" in failed["content.private"]


# Data and split


def test_swapped_family_is_found(fixture_bundle):
    def swap(rows):
        first = next(r for r in rows if r["split"] == "development")
        first |= {"split": "test", "fold": "-1"}

    edit_csv(fixture_bundle, "data/work_orders.csv", swap)
    failed = failures(fixture_bundle)
    assert "is in development and test" in failed["split.leakage"]
    assert "splits.csv" in failed["split.file"]
    assert "predictions.rows" in failed


def test_family_in_two_folds_is_found(fixture_bundle):
    def move(rows):
        rows[0]["fold"] = str((int(rows[0]["fold"]) + 1) % 4)

    edit_csv(fixture_bundle, "data/work_orders.csv", move)
    assert "more than one fold" in failures(fixture_bundle)["split.leakage"]


def test_duplicate_text_is_found_after_normalising(fixture_bundle):
    def repeat(rows):
        test = next(r for r in rows if r["split"] == "test")
        test["description"] = "  " + rows[0]["description"].upper().replace(" ", "  ")

    edit_csv(fixture_bundle, "data/work_orders.csv", repeat)
    failed = failures(fixture_bundle)
    assert "repeats WO-0001" in failed["data.duplicates"]
    assert "text" in failed["split.leakage"]


@pytest.mark.parametrize(
    ("column", "value", "check"),
    [
        ("trade_label", "roofing", "data.values"),
        ("trade_label", "civil", "data.families"),
        ("work_order_id", "WO-0002", "data.ids"),
        ("description", " ", "data.text"),
        ("label_source", "manual", "data.label_source"),
        ("opened_at", "2027-01-01", "data.values"),
    ],
)
def test_bad_dataset_values(fixture_bundle, column, value, check):
    edit_csv(fixture_bundle, "data/work_orders.csv", lambda rows: rows[0].update({column: value}))
    assert check in failures(fixture_bundle)


def test_missing_class_in_test_is_found(fixture_bundle):
    def relabel(rows):
        for r in rows:
            if r["split"] == "test" and r["trade_label"] == "civil":
                r["trade_label"] = "plumbing"

    edit_csv(fixture_bundle, "data/work_orders.csv", relabel)
    assert "test has no civil" in failures(fixture_bundle)["split.classes"]


def test_locks_are_compared(filled_bundle, locks):
    lock = c.load_json(locks / "split.lock.json")
    c.dump_json(locks / "split.lock.json", lock | {"split_sha256": "0" * 64})
    choice = c.load_json(locks / "selection.json")
    choice["selected"]["issue"] = "most_frequent"
    c.dump_json(locks / "selection.json", choice | {"threshold": 0.123})
    failed = failures(filled_bundle, config_dir=locks)
    assert "split_sha256" in failed["split.lock"]
    assert "issue" in failed["selection.lock"] and "0.123" in failed["selection.lock"]


# Predictions and metrics


@pytest.mark.parametrize(
    ("path", "check"),
    [
        (("tasks", "trade", "candidates", 1, "folds", 2, "macro_f1"), "metrics.folds"),
        (("tasks", "issue", "candidates", 0, "mean", "accuracy"), "metrics.spread"),
        (("tasks", "issue", "candidates", 0, "std", "macro_f1"), "metrics.spread"),
        (("tasks", "priority", "candidates", 2, "per_class", 1, "recall"), "metrics.pooled"),
        (("tasks", "trade", "candidates", 3, "confusion", 0, 0), "metrics.pooled"),
        (("tasks", "trade", "test", "most_frequent", "weighted_f1"), "metrics.test"),
        (("tasks", "trade", "support", "test", "civil"), "metrics.support"),
        (("counts", "test_rows"), "manifest.agrees"),
        (("review", "test", "coverage"), "review.test"),
        (("review", "development", "accepted"), "review.development"),
    ],
)
def test_changed_metric_is_named(fixture_bundle, path, check):
    def change(value):
        for key in path[:-1]:
            value = value[key]
        value[path[-1]] += 1e-6 if isinstance(value[path[-1]], float) else 1

    edit_json(fixture_bundle, c.METRICS, change)
    assert set(failures(fixture_bundle)) - {"studies.numbers"} == {check}


@pytest.mark.parametrize("damage", ["repeat", "remove", "relabel", "not_top", "infinite"])
def test_damaged_predictions(fixture_bundle, damage):
    def change(rows):
        if damage == "repeat":
            rows.append(dict(rows[0]))
        elif damage == "remove":
            del rows[0]
        elif damage == "relabel":
            rows[0]["true_label"] = "civil"
        elif damage == "not_top":
            rows[0]["predicted_label"] = "civil"
        else:
            rows[0]["score_civil"] = "inf"

    edit_csv(fixture_bundle, c.test_file("trade"), change)
    wanted = {"repeat": "predictions.rows", "remove": "predictions.rows", "relabel": "predictions.truth"}
    assert wanted.get(damage, "predictions.scores") in failures(fixture_bundle)


def test_wrong_threshold(filled_bundle, fixture_bundle, locks):
    edit_json(filled_bundle, c.METRICS, lambda m: m["review"].update(threshold=0.9))
    failed = failures(filled_bundle, config_dir=locks)
    assert "0.9 was chosen" in failed["review.threshold"]
    assert {"review.test", "review.development", "selection.lock"} <= set(failed)
    edit_json(fixture_bundle, c.METRICS, lambda m: m["review"].update(threshold=0.9))
    assert "review.test" in failures(fixture_bundle)


def test_wrong_sweep_and_selection(filled_bundle):
    def change(metrics):
        metrics["review"]["sweep"][0]["accepted"] += 1
        info = metrics["tasks"]["trade"]
        info["selected"], old = "logreg_word_c05", info["selected"]
        info["test"]["logreg_word_c05"] = info["test"].pop(old)

    edit_json(filled_bundle, c.METRICS, change)
    failed = failures(filled_bundle)
    assert "trade selected model" in failed["selection.rule"]
    assert "review.sweep" in failed


def test_wrong_interval(filled_bundle):
    def change(metrics):
        box = metrics["tasks"]["trade"]["test"][metrics["tasks"]["trade"]["selected"]]["interval"]
        box["low"] -= 0.15

    edit_json(filled_bundle, c.METRICS, change)
    assert "low" in failures(filled_bundle)["metrics.interval"]


@pytest.mark.parametrize("damage", ["drop", "extra", "score", "reason"])
def test_error_list_is_exact(fixture_bundle, damage):
    def change(metrics):
        errors = metrics["errors"]
        if damage == "drop":
            errors.pop()
        elif damage == "extra":
            errors.append(dict(errors[0]))
        elif damage == "score":
            errors[0]["scores"]["civil"] += 0.01
        else:
            errors[0]["review_reasons"] = ["blank"]

    edit_json(fixture_bundle, c.METRICS, change)
    assert set(failures(fixture_bundle)) == {"errors.list"}


def test_changed_answer_after_reload_is_found(fixture_bundle):
    chosen = c.load_json(fixture_bundle / c.METRICS)["tasks"]["issue"]["selected"]

    def change(rows):
        row = next(r for r in rows if r["candidate"] == chosen)
        order = sorted((k for k in row if k.startswith("score_")), key=lambda k: float(row[k]))
        row[order[-1]] = str(float(row[order[-1]]) - 5e-5)

    edit_csv(fixture_bundle, c.test_file("issue"), change)
    assert set(failures(fixture_bundle)) == {"parity.reload"}


def test_queue_must_hold_stored_predictions(fixture_bundle):
    edit_csv(fixture_bundle, c.QUEUE, lambda rows: rows[0].update(trade_score="0.99"))
    assert set(failures(fixture_bundle)) == {"queue.rows"}


# Arithmetic against scikit-learn


@pytest.mark.parametrize("seed", range(25))
def test_arithmetic_matches_scikit_learn(seed):
    rng = np.random.default_rng(seed)
    size, rows = int(rng.integers(2, 7)), int(rng.integers(1, 80))
    order = tuple(f"label{i}" for i in range(size))
    true = rng.integers(0, max(1, size - seed % 2), rows)
    pred = np.where(rng.random(rows) < 0.6, true, rng.integers(0, size, rows))
    result = v.summarise(v.count_pairs(true, pred, size), order)
    wanted = library_scores([order[i] for i in true], [order[i] for i in pred], list(order))
    assert result["confusion"] == wanted["confusion"]
    for key in v.AVERAGES:
        assert result[key] == pytest.approx(wanted[key], abs=1e-12)
    for mine, theirs in zip(result["per_class"], wanted["per_class"], strict=True):
        assert mine == pytest.approx(theirs, abs=1e-12)


def test_spread_is_the_population_form():
    values = [0.2, 0.5, 0.9, 0.4]
    assert v.mean_and_spread(values) == pytest.approx((np.mean(values), np.std(values)))


def test_bootstrap_agrees_with_a_plain_loop():
    rng = np.random.default_rng(3)
    families = [f"F{i // 5}" for i in range(150)]
    true = np.repeat(rng.integers(0, 3, 30), 5)
    pred = np.where(rng.random(150) < 0.7, true, rng.integers(0, 3, 150))
    low, high, spread = v.family_bootstrap(families, true, pred, 3, 0.95, seed=1)
    values = []
    for _ in range(600):
        rows = np.concatenate([np.arange(5) + 5 * k for k in rng.integers(0, 30, 30)])
        values.append(f1_score(true[rows], pred[rows], labels=[0, 1, 2], average="macro", zero_division=0))
    assert np.quantile(values, [0.025, 0.975]) == pytest.approx([low, high], abs=0.01 + 0.4 * spread)


def test_near_tie_prefers_the_simpler_model():
    def item(name, complexity, score):
        return {"id": name, "complexity": complexity, "mean": {"macro_f1": score}}

    assert v.pick_candidate([item("a", 3, 0.900), item("b", 1, 0.891), item("c", 1, 0.895)], 0.01) == "c"
    assert v.pick_candidate([item("a", 3, 0.900), item("b", 1, 0.889)], 0.01) == "a"


def test_threshold_none_sends_everything_to_a_person(filled_bundle):
    release = v.Release(filled_bundle, True)
    made = release.oof["trade", release.metrics["tasks"]["trade"]["selected"]]
    assert all("no_threshold" in why for why in release.reasons(made, None, folds=True))


def test_word_vocabulary_matches_scikit_learn():
    from sklearn.feature_extraction.text import CountVectorizer

    texts = ["swap the fan belt", "the fan belt is worn", "check the belt", "patch the slab"]
    rule = {"ngram_range": [1, 2], "min_df": 2, "max_features": 5}
    theirs = CountVectorizer(ngram_range=(1, 2), min_df=2, max_features=5).fit(texts)
    assert v.word_vocabulary([t.split() for t in texts], rule) == set(theirs.vocabulary_)


# The published release


@pytest.mark.release
def test_published_release():
    if not (c.RELEASE_DIR / c.MANIFEST).exists():
        pytest.skip("release/manifest.json does not exist yet")
    result = run("--release", c.RELEASE_DIR)
    assert result.returncode == 0, result.stdout + result.stderr


def test_helpers_keep_the_file_format(fixture_bundle):
    path = fixture_bundle / "data" / "work_orders.csv"
    before = path.read_bytes()
    write_csv(path, read_csv(path))
    assert path.read_bytes() == before


def test_filled_bundle_has_a_real_threshold(filled_bundle):
    review = c.load_json(filled_bundle / c.METRICS)["review"]
    assert review["threshold"] is not None
    assert 0 < sum(s["qualifies"] for s in review["sweep"]) < len(review["sweep"])


def test_build_id_leaves_out_metrics(filled_bundle):
    index = c.load_json(filled_bundle / c.MANIFEST)["artifacts"]
    wanted = v.expected_build_id(index)
    edit_json(filled_bundle, c.METRICS, lambda m: m.update(build_id=wanted))
    edit_json(filled_bundle, c.MANIFEST, lambda m: m.update(build_id=wanted))
    assert "manifest.build_id" not in failures(filled_bundle) | dict.fromkeys(notes(filled_bundle))
    edit_json(filled_bundle, c.METRICS, lambda m: m.update(build_id="0" * 12))
    assert "metrics.json" in failures(filled_bundle)["manifest.build_id"]


def test_saved_review_rule_must_match(filled_bundle):
    review = c.load_json(filled_bundle / c.METRICS)["review"]
    c.dump_json(filled_bundle / "models" / "review.json", {"threshold": review["threshold"], "min_gap": 0.2})
    sign(filled_bundle)
    assert "min_gap" in failures(filled_bundle)["review.rule_file"]


def test_token_rules_use_the_other_folds(filled_bundle):
    def change(rows):
        dev = [r for r in rows if r["split"] == "development"]
        dev[0]["description"] = "Belt gone"
        dev[1]["description"] = "zorbit zorbit zorbit belt"

    edit_csv(filled_bundle, "data/work_orders.csv", change)
    release = v.Release(filled_bundle, True)
    made = release.oof["trade", release.metrics["tasks"]["trade"]["selected"]]
    why = dict(zip(made.ids, release.reasons(made, 0.4, folds=True), strict=True))
    assert "too_short" in why["WO-0001"] and "unknown_words" in why["WO-0002"]
    assert "review.development" in failures(filled_bundle)
