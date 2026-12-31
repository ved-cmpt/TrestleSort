import json
import shutil

import numpy as np
import pandas as pd
import pytest

from trestlesort import contracts as c
from trestlesort.models import load_bundle, predict
from trestlesort.models.runtime import ARRAYS_FILE, BOOSTER_FILE, MODEL_FILE, load_model
from trestlesort.models.training import Corpus, export_model, fit_estimator, fit_pipeline

FAMILIES = ["most_frequent", "logreg_word_c2", "logreg_char_c2", "forest_leaf1", "xgboost_d5"]

SCORE_IN_NEW_PROCESS = """
import json, sys
from pathlib import Path
from trestlesort.models.runtime import load_model
from trestlesort.models.text import tokenise
model = load_model(Path(sys.argv[1]), "trade")
texts = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
heavy = [m for m in ("sklearn", "xgboost", "mlflow", "pandas") if m in sys.modules]
scores = [model.score_tokens(tokenise(t, model.token_pattern)).tolist() for t in texts]
print(json.dumps({"labels": model.labels, "scores": scores, "heavy": heavy, "known": len(model.known_words)}))
"""


@pytest.fixture(scope="module")
def pipelines(toy, config, tmp_path_factory):
    """Each family trained on trades and exported: id -> (folder, trained scores of the test rows)."""
    root = tmp_path_factory.mktemp("models")
    dev, test = toy[toy["split"] == "development"], toy[toy["split"] == "test"]
    y = dev["trade_label"].map({k: i for i, k in enumerate(c.labels("trade"))}).to_numpy()
    train, held = (Corpus.from_texts(p["description"], config["features"]) for p in (dev, test))
    out = {}
    for name in FAMILIES:
        spec = next(s for s in config["candidates"] if s["id"] == name)
        fitted = fit_pipeline(spec, train, np.arange(len(dev)), y, 5, config)
        export_model(fitted, root / name, "trade", config["features"]["token_pattern"])
        out[name] = root / name, fitted.scores(held, range(len(test)))
    texts = root / "texts.json"
    texts.write_text(json.dumps(test["description"].tolist()), encoding="utf-8")
    return out, texts


@pytest.mark.parametrize("name", FAMILIES)
def test_reloaded_model_scores_like_the_trained_one_in_a_new_process(pipelines, fresh_python, config, name):
    made, texts = pipelines
    folder, expected = made[name]
    got = json.loads(fresh_python(SCORE_IN_NEW_PROCESS, str(folder), str(texts)))
    assert got["heavy"] == [] and tuple(got["labels"]) == c.labels("trade") and got["known"] > 10
    np.testing.assert_allclose(got["scores"], expected, rtol=0, atol=config["parity_tolerance"])
    assert (np.argmax(got["scores"], axis=1) == expected.argmax(axis=1)).all()
    if name != "most_frequent":
        assert len(set(expected.argmax(axis=1))) > 2  # the comparison would mean little on constant output


@pytest.mark.parametrize("name", FAMILIES[1:])
def test_score_columns_keep_the_label_order_when_a_label_is_missing(config, name):
    spec = next(s for s in config["candidates"] if s["id"] == name)
    corpus = Corpus.from_texts(["fan belt worn"] * 20 + ["door frame split"] * 20 + ["sink trap leak"] * 20, config["features"])
    y = np.repeat([4, 1, 2], 20)  # labels 0 and 3 never appear
    fitted = fit_pipeline(spec, corpus, np.arange(60), y, 5, config)
    scores = fitted.scores(corpus, range(60))
    assert (scores.argmax(axis=1) == y).all() and (scores[:, [0, 3]] == 0).all()
    np.testing.assert_allclose(scores.sum(axis=1), 1, atol=1e-6)
    with pytest.raises(ValueError, match="cover every label"):
        export_model(fitted, None, "trade", "x")


def test_scores_that_do_not_line_up_are_refused(config, monkeypatch):
    from sklearn.linear_model import LogisticRegression

    plain = LogisticRegression.predict_proba
    monkeypatch.setattr(LogisticRegression, "predict_proba", lambda self, x: plain(self, x)[:, ::-1])
    corpus = Corpus.from_texts(["fan belt"] * 5 + ["door frame"] * 5 + ["sink trap"] * 5, config["features"])
    matrix = corpus.matrix(corpus.fit("word", range(15)), range(15))
    with pytest.raises(RuntimeError, match="do not line up"):
        fit_estimator(config["candidates"][1], matrix, np.repeat([0, 1, 2], 5), 3, 1, 1)


def change_arrays(folder, **changes):
    with np.load(folder / ARRAYS_FILE) as stored:
        arrays = {**{k: stored[k] for k in stored.files}, **changes}
    np.savez(folder / ARRAYS_FILE, **{k: v for k, v in arrays.items() if v is not None})


def change_info(folder, **changes):
    c.dump_json(folder / MODEL_FILE, {**c.load_json(folder / MODEL_FILE), **changes})


@pytest.mark.parametrize(
    ("name", "damage"),
    [
        ("logreg_word_c2", lambda f: change_arrays(f, intercepts=np.array([np.nan] * 5))),
        ("logreg_word_c2", lambda f: change_arrays(f, intercepts=np.zeros(4))),
        ("logreg_word_c2", lambda f: change_arrays(f, coefficients=np.zeros((5, 2)))),
        ("logreg_word_c2", lambda f: change_arrays(f, intercepts=np.zeros(5, dtype=int))),
        ("logreg_word_c2", lambda f: change_arrays(f, intercepts=None)),
        ("logreg_word_c2", lambda f: change_arrays(f, intercepts=np.array([{}] * 5, dtype=object))),
        ("logreg_word_c2", lambda f: change_arrays(f, extra=np.zeros(1))),
        ("logreg_word_c2", lambda f: change_info(f, labels=list(c.labels("trade"))[::-1])),
        ("logreg_word_c2", lambda f: change_info(f, schema_version="0.9")),
        ("logreg_word_c2", lambda f: change_info(f, family="something")),
        ("logreg_word_c2", lambda f: change_info(f, vocabulary=["same", "same"])),
        ("logreg_word_c2", lambda f: (f / ARRAYS_FILE).write_bytes(b"not an archive")),
        ("logreg_word_c2", lambda f: (f / ARRAYS_FILE).unlink()),
        ("logreg_word_c2", lambda f: (f / MODEL_FILE).write_text("{}")),
        ("logreg_word_c2", lambda f: (f / MODEL_FILE).write_text("{")),
        ("forest_leaf1", lambda f: change_arrays(f, roots=np.array([10**6]))),
        ("xgboost_d5", lambda f: (f / BOOSTER_FILE).write_text("{}")),
        ("xgboost_d5", lambda f: (f / BOOSTER_FILE).unlink()),
    ],
)
def test_damaged_models_are_refused(pipelines, tmp_path, name, damage):
    folder = tmp_path / "trade"
    shutil.copytree(pipelines[0][name][0], folder)
    load_model(folder, "trade")
    damage(folder)
    with pytest.raises(c.ContractError):
        load_model(folder, "trade")


def test_a_tree_that_loops_is_stopped():
    from trestlesort.models.runtime import Trees

    zero = np.zeros(1, dtype=int)
    with pytest.raises(c.ContractError, match="loop"):
        Trees(zero, zero, zero, zero, zero).leaves(lambda at: np.ones(len(at), bool))


# The bundle


def reseal(root):
    """Rewrite the manifest after a deliberate change, as a careless editor would."""
    manifest = c.load_json(root / c.MANIFEST)
    manifest["artifacts"] = c.build_artifact_index(root)
    c.dump_json(root / c.MANIFEST, manifest)


@pytest.mark.parametrize("name", [c.MANIFEST, c.METRICS, "models/review.json", "models/issue/model.json", "models/trade/arrays.npz", c.QUEUE])
def test_missing_files_are_refused_even_with_a_new_manifest(release, name):
    (release / name).unlink()
    with pytest.raises(c.ContractError, match="[Mm]issing"):
        load_bundle(release)
    if name not in (c.MANIFEST, c.QUEUE):
        reseal(release)
        with pytest.raises(c.ContractError, match="[Mm]issing"):
            load_bundle(release)


def test_changed_bytes_and_other_versions_are_refused(release):
    path = release / "models/trade/arrays.npz"
    path.write_bytes(path.read_bytes()[:-1] + b"x")
    with pytest.raises(c.ContractError, match="changed"):
        load_bundle(release)
    c.dump_json(release / c.MANIFEST, {**c.load_json(release / c.MANIFEST), "schema_version": "2.0"})
    with pytest.raises(c.ContractError, match="version"):
        load_bundle(release)


def test_a_review_rule_that_differs_from_the_metrics_is_refused(release):
    rule = c.load_json(release / "models/review.json")
    c.dump_json(release / "models/review.json", {**rule, "min_gap": 0.0})
    reseal(release)
    with pytest.raises(c.ContractError, match="review rule"):
        load_bundle(release)


NEW_VISITOR = """
import json, sys, time
from pathlib import Path
from trestlesort.models import load_bundle, predict
bundle = load_bundle(Path(sys.argv[1]))
texts = ["Swap out the worn return fan before the handover on Thursday", "", "fan " * 50000, "\\x00\\x07 🙂 !!!", "🙂 return fan\\u200bbelt\\x00 worn", "Zorbit quantiser flummoxed again"]
out = predict(bundle, texts)
start = time.perf_counter()
for _ in range(20):
    predict(bundle, texts[:1])
speed = (time.perf_counter() - start) / 20
heavy = [m for m in ("sklearn", "xgboost", "mlflow", "pandas") if m in sys.modules]
print(json.dumps({"heavy": heavy, "speed": speed, "same": [p.description for p in out] == texts, "reasons": [p.review_reasons for p in out], "trades": [p.trade.label for p in out], "sizes": [len(p.issue.scores) for p in out]}))
"""


def test_inference_in_a_new_process_is_light_fast_and_calm(release, fresh_python):
    got = json.loads(fresh_python(NEW_VISITOR, str(release)))
    assert got["heavy"] == [] and got["same"] and got["speed"] < 0.05
    assert got["reasons"][1] == got["reasons"][3] == ["blank"] and got["trades"][1] is None
    assert "unknown_words" in got["reasons"][2] and "unknown_words" in got["reasons"][5]
    assert got["trades"][5] is not None  # a tentative suggestion is still shown
    assert got["sizes"] == [4, 0, 4, 0, 4, 4]


def test_predictions_repeat_the_published_test_scores(release):
    bundle = load_bundle(release)
    orders = pd.read_csv(release / "data/work_orders.csv", keep_default_na=False).set_index("work_order_id")
    for task in c.TASKS:
        rows = pd.read_csv(release / c.test_file(task), keep_default_na=False)
        rows = rows[rows["candidate"] == bundle.manifest["selected"][task]]
        made = predict(bundle, orders.loc[rows["work_order_id"], "description"].tolist())
        for (_, row), p in zip(rows.iterrows(), made, strict=True):
            suggestion = getattr(p, task)
            assert suggestion.label == row["predicted_label"]
            assert dict(suggestion.scores) == {k: row[f"score_{k}"] for k in c.labels(task)}
            assert [s for _, s in suggestion.scores] == sorted((s for _, s in suggestion.scores), reverse=True)
            if task == "trade":
                assert str(row["needs_review"]) == str(p.needs_review) and row["review_reasons"] == "|".join(p.review_reasons)


def test_predict_refuses_what_is_not_a_list_of_texts(release):
    bundle = load_bundle(release)
    assert predict(bundle, []) == []
    for bad in ("one text", [None], [3]):
        with pytest.raises(TypeError):
            predict(bundle, bad)
