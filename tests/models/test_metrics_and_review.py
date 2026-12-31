import numpy as np
import pytest

from trestlesort import contracts as c
from trestlesort.models.benchmark import select
from trestlesort.models.metrics import family_interval, mean_and_std, summarise
from trestlesort.models.review import ReviewRule, review_reasons, review_stats, threshold_sweep

RULE = ReviewRule(threshold=0.6, min_gap=0.1, min_tokens=3, min_known_tokens=2)
KNOWN = {"fan", "belt", "worn"}
CLEAR = [0.8, 0.1, 0.1]


def test_scores_match_a_case_worked_by_hand():
    # a: 2 of 3 right; b: 1 of 1 right, called twice; c: never seen and never called
    got = summarise(np.array([0, 0, 0, 1]), np.array([0, 0, 1, 1]), ["a", "b", "c"])
    assert got["confusion"] == [[2, 1, 0], [0, 1, 0], [0, 0, 0]]
    a, b, none = got["per_class"]
    assert (a["precision"], a["recall"], a["f1"], a["support"]) == pytest.approx((1, 2 / 3, 0.8, 3))
    assert (b["precision"], b["recall"], b["f1"], b["support"]) == pytest.approx((0.5, 1, 2 / 3, 1))
    assert (none["precision"], none["recall"], none["f1"], none["support"]) == (0, 0, 0, 0)
    assert got["macro_f1"] == pytest.approx((0.8 + 2 / 3) / 3)
    assert got["weighted_f1"] == pytest.approx((3 * 0.8 + 2 / 3) / 4)
    assert got["accuracy"] == 0.75


def test_scores_match_scikit_learn():
    from sklearn.metrics import f1_score

    rng = np.random.default_rng(1)
    true, guess = rng.integers(0, 5, 200), rng.integers(0, 5, 200)
    got = summarise(true, guess, list("abcde"))
    assert got["macro_f1"] == pytest.approx(f1_score(true, guess, average="macro"))
    assert got["weighted_f1"] == pytest.approx(f1_score(true, guess, average="weighted"))


def test_fold_spread_uses_the_population_form():
    folds = [{"macro_f1": v, "weighted_f1": v, "accuracy": v} for v in (0.0, 1.0)]
    mean, std = mean_and_std(folds)
    assert mean["macro_f1"] == 0.5 and std["macro_f1"] == 0.5


def test_interval_draws_whole_families():
    settings = {"resamples": 200, "level": 0.95, "method": "family bootstrap"}
    true = np.array([0, 1] * 10)
    perfect = family_interval(true, true, ["x"] * 10 + ["y"] * 10, 2, settings, 1)
    assert perfect["low"] == perfect["high"] == 1.0
    guess = np.concatenate([true[:10], 1 - true[10:]])  # one family all right, one all wrong
    got = family_interval(true, guess, ["x"] * 10 + ["y"] * 10, 2, settings, 1)
    assert (got["low"], got["high"]) == (0.0, 1.0)
    assert got == family_interval(true, guess, ["x"] * 10 + ["y"] * 10, 2, settings, 1)


def candidate(name, score, complexity):
    return {"id": name, "complexity": complexity, "mean": {"macro_f1": score}}


@pytest.mark.parametrize(
    ("made", "winner"),
    [
        ([("big", 0.90, 3), ("small", 0.88, 1)], "big"),  # outside the near tie
        ([("big", 0.90, 3), ("small", 0.89, 1)], "small"),  # exactly on the edge
        ([("one", 0.895, 1), ("two", 0.90, 1), ("big", 0.901, 3)], "two"),  # same complexity, higher mean
        ([("b", 0.9, 1), ("a", 0.9, 1)], "a"),  # all equal, first id
        ([("base", 0.2, 0), ("x", 0.5, 1)], "x"),
    ],
)
def test_selection_ties(made, winner):
    assert select([candidate(*m) for m in made], 0.01) == winner


@pytest.mark.parametrize(
    ("tokens", "scores", "reasons"),
    [
        ([], CLEAR, ("blank",)),
        (["fan", "belt", "worn"], CLEAR, ()),
        (["fan", "belt"], CLEAR, ("too_short",)),
        (["fan", "fan", "fan"], CLEAR, ("unknown_words",)),  # distinct words count
        (["fan", "belt", "worn"], [0.5, 0.3, 0.2], ("low_score",)),
        (["fan", "belt", "worn"], [0.6, 0.3, 0.1], ()),  # exactly at the threshold
        (["zorbit"], [0.36, 0.34, 0.30], ("too_short", "unknown_words", "low_score", "close_call")),
    ],
)
def test_every_review_reason(tokens, scores, reasons):
    assert review_reasons(tokens, KNOWN, scores, RULE) == reasons


def test_exact_gap_is_accepted_and_close_call_can_stand_alone():
    rule = ReviewRule(0.4, 0.25, 3, 2)
    assert review_reasons(["fan", "belt", "worn"], KNOWN, [0.5, 0.25, 0.25], rule) == ()
    assert review_reasons(["fan", "belt", "worn"], KNOWN, [0.5, 0.375, 0.125], rule) == ("close_call",)


def test_without_a_threshold_everything_goes_to_a_person():
    rule = ReviewRule(None, 0.1, 3, 2)
    assert review_reasons(["fan", "belt", "worn"], KNOWN, CLEAR, rule) == ("no_threshold",)
    assert set(review_reasons(["fan"], KNOWN, [0.5, 0.5, 0.0], rule)) == {"too_short", "unknown_words", "close_call", "no_threshold"}


def sweep(tops, correct, clean=None, **changes):
    review = {"threshold_grid": [0.5, 0.6, 0.7], "min_gap": 0.1, "target_accuracy": 0.9, "min_accepted": 10, **changes}
    scores = np.array([[t, 1 - t] for t in tops])
    return threshold_sweep(scores, np.array(correct, bool), np.ones(len(tops), bool) if clean is None else np.array(clean), review)


def test_threshold_takes_the_highest_coverage_that_qualifies():
    rows, best = sweep([0.56] * 10 + [0.65] * 10 + [0.75] * 10, [0] * 10 + [1] * 20)
    assert [r["accepted"] for r in rows] == [30, 20, 10]
    assert [r["qualifies"] for r in rows] == [False, True, True] and best == 0.6


def test_threshold_ties_take_the_lower_value_and_exact_limits_qualify():
    rows, best = sweep([0.7] * 10, [1] * 9 + [0])  # accuracy exactly 0.9, exactly 10 accepted, score exactly 0.7
    assert all(r["qualifies"] and r["accuracy"] == 0.9 for r in rows) and best == 0.5


def test_no_threshold_when_accuracy_or_count_is_short():
    assert sweep([0.8] * 10, [1] * 8 + [0] * 2)[1] is None
    assert sweep([0.8] * 9, [1] * 9)[1] is None
    rows, best = sweep([0.8] * 10, [1] * 10, clean=[False] * 10)
    assert best is None and rows[0]["accuracy"] is None and rows[0]["accepted"] == 0


def test_review_stats_use_null_when_nothing_is_accepted():
    true = np.array([0, 1, 1])
    got = review_stats(true, np.array([0, 1, 0]), [(), ("low_score", "close_call"), ("low_score",)], 2)
    assert got["accepted"] == 1 and got["coverage"] == pytest.approx(1 / 3) and got["accuracy_accepted"] == 1
    assert got["macro_f1_accepted"] == 0.5 and got["error_rate_accepted"] == 0
    assert got["reasons"] == {"low_score": 2, "close_call": 1} and set(got["reasons"]) <= set(c.REVIEW_REASONS)
    empty = review_stats(true, true, [("low_score",)] * 3, 2)
    assert empty["accuracy_accepted"] is None and empty["error_rate_accepted"] is None and empty["review_share"] == 1
