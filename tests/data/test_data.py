"""Generation, checks, split and files. Uses the real generator, never a model."""

from __future__ import annotations

import csv
import os
import re
import subprocess
import sys
from collections import Counter
from datetime import datetime

import pandas as pd
import pytest

from trestlesort import contracts as c
from trestlesort.data import QualityError, build_dataset, build_families, check_dataset, check_splits, library, make_splits, write_data
from trestlesort.data.card import CARD, data_rows
from trestlesort.data.quality import closest_pairs
from trestlesort.data.text import normalise, shingles
from trestlesort.fixture import fixture_rows

SEED = c.load_config()["seed"]
DATA = c.load_config()["data"]


@pytest.fixture(scope="module")
def plain() -> pd.DataFrame:
    return build_dataset(SEED)


@pytest.fixture(scope="module")
def split(plain) -> pd.DataFrame:
    return make_splits(plain, SEED)


@pytest.fixture(scope="module")
def written(tmp_path_factory):
    return write_data(tmp_path_factory.mktemp("data"), SEED)


# Files and determinism


def test_same_bytes_in_a_new_process(written, tmp_path):
    env = {**os.environ, "PYTHONHASHSEED": "12345", "PYTHONPATH": str(c.ROOT / "src")}
    subprocess.run([sys.executable, "-m", "trestlesort.data", "--out", str(tmp_path / "again")], check=True, env=env, cwd=tmp_path, capture_output=True)
    for path in written.values():
        assert path.read_bytes() == (tmp_path / "again" / path.name).read_bytes(), path.name


def test_files_use_lf_and_contract_names(written):
    assert set(written) == set(c.DATA_FILES)
    for key, path in written.items():
        assert path.name == c.DATA_FILES[key]
        assert b"\r" not in path.read_bytes()


def test_schema(plain, split, written):
    assert tuple(plain.columns) == c.DATASET_COLUMNS
    assert set(plain["split"]) == {""} and set(plain["fold"]) == {-1}
    assert list(plain["work_order_id"]) == sorted(plain["work_order_id"])
    assert all(datetime.fromisoformat(t).utcoffset() is not None for t in plain["opened_at"])
    saved = pd.read_csv(written["work_orders"], keep_default_na=False, dtype={"generator_version": str})
    pd.testing.assert_frame_equal(saved, split, check_dtype=False)
    with written["families"].open(encoding="utf-8", newline="") as handle:
        families = list(csv.DictReader(handle))
    assert list(families[0]) == ["family_id", "trade_label", "issue_label", "priority_label", "asset", "action", "context", "ambiguous"]
    assert {f["ambiguous"] for f in families} == {"True", "False"}
    with written["splits"].open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [r["family_id"] for r in rows] == sorted({f["family_id"] for f in families})


def test_eda_matches_the_data(split, written):
    eda = c.load_json(written["eda"])
    dev = split[split["split"] == "development"]
    assert tuple(eda) == c.EDA_KEYS
    assert eda["counts"]["development"] == {"rows": len(dev), "families": dev["family_id"].nunique()}
    for task in c.TASKS:
        for label, count in eda["classes"][task].items():
            part = dev[dev[f"{task}_label"] == label]
            assert count == {"rows": len(part), "families": part["family_id"].nunique()}
    assert sum(b["rows"] for b in eda["description_words"]["bins"]) == len(dev)
    assert not any(eda["missing"].values())
    in_dev = set(dev["work_order_id"])
    assert all({p["id_a"], p["id_b"]} <= in_dev for p in eda["near_duplicates"]["pairs"])
    assert all(check["passed"] for check in eda["quality_checks"])


def test_card_table_is_up_to_date(written):
    text = CARD.read_text(encoding="utf-8")
    for name, value in data_rows(written["work_orders"].parent):
        assert f"| {name} | {value} |" in text, "Run: python -m trestlesort.data.card"


# Content


def test_families(plain):
    families = build_families(SEED)
    per_trade = Counter(f.scenario.trade for f in families)
    assert min(per_trade.values()) >= DATA["min_families_per_trade"]
    per_issue = Counter((f.scenario.trade, f.scenario.issue) for f in families)
    assert len(set(per_issue.values())) == 1
    for trade in c.labels("trade"):
        got = Counter(f.priority for f in families if f.scenario.trade == trade)
        for label, weight in DATA["priority_weights"].items():
            assert abs(got[label] - weight * per_trade[trade]) <= 1
    assert (plain.groupby("family_id").size() == DATA["variants_per_family"]).all()


def test_ids_say_nothing_about_labels(plain):
    """In a shuffled list, neighbours share a trade about one time in five."""
    for column, expected in (("trade_label", 0.2), ("family_id", 0.0), ("issue_label", 0.25)):
        same = (plain[column] == plain[column].shift()).mean()
        assert abs(same - expected) < 0.03, column


def test_no_trade_name_or_code(plain):
    stems = "|".join(["electric", "mechanic", "plumb", "civil", "carpent"])
    assert not plain["description"].str.contains(stems, case=False).any()
    assert not plain["description"].str.contains(r"\b(?:WO|F|SITE)-\d", case=False).any()


def test_label_words_are_not_shortcuts(plain):
    stems = {"issue": ["install", "inspect", "repair", "replac"], "priority": ["routine", "schedul", "expedit"]}
    for task, words in stems.items():
        for label, stem in zip(c.labels(task), words, strict=True):
            has = plain["description"].str.contains(rf"\b{stem}", case=False)
            if has.sum() < 10:
                continue
            assert has.mean() < 0.05
            assert (plain.loc[has, f"{task}_label"] == label).mean() < 0.7, stem


def test_spelling_variants_are_present_for_every_trade(plain):
    source = "\n".join(p.read_text(encoding="utf-8") for p in library.SOURCE_DIR.rglob("*.*") if p.name != "spelling.json")
    known = set(normalise(source).split())
    odd = plain["description"].map(lambda t: bool(set(re.findall(r"[a-z]{4,}", t.lower())) - known))
    shares = odd.groupby(plain["trade_label"]).mean()
    assert shares.min() > 0.08 and shares.max() < 0.35


def test_near_duplicates_under_the_limit(plain):
    pairs = closest_pairs(plain, top=5)
    assert pairs[0]["similarity"] <= DATA["near_duplicate_limit"]
    text = plain.set_index("work_order_id")["description"]
    for p in pairs:
        a, b = (shingles(text[p[k]], DATA["near_duplicate_shingle"]) for k in ("id_a", "id_b"))
        assert p["family_a"] < p["family_b"]
        assert p["similarity"] == round(len(a & b) / len(a | b), 4)


def test_demo_and_challenge_are_kept_out(plain):
    demo, challenge = library.demo_inputs(), library.challenge()
    assert [set(d) for d in demo] == [{"id", "title", "description", "purpose"}] * 5
    assert demo[0]["description"] == "The loading bay door frame has split at the hinge. Patch it during the next open maintenance slot."
    assert demo[1]["description"] == "Check the washroom supply branch before the east wing handover on Thursday."
    assert demo[2]["description"] == "The packaging line is waiting on a new belt for the return fan. The old one has worn through."
    assert 15 <= len(challenge) <= 25
    assert {r["kind"] for r in challenge} == {"novel", "multi_trade", "irrelevant"}
    size, limit = DATA["near_duplicate_shingle"], DATA["near_duplicate_limit"]
    rows = [shingles(t, size) for t in plain["description"]]
    for item in [*demo, *challenge]:
        mine = shingles(item["description"], size)
        assert max(len(mine & r) / len(mine | r) for r in rows) < limit, item["description"]


# Split


def test_nothing_crosses_the_split(split):
    assert make_splits(split, SEED).equals(split)
    parts = split["split"] + split["fold"].astype(str)
    for key in (split["family_id"], split["work_order_id"], split["description"].map(normalise)):
        assert parts.groupby(key).nunique().max() == 1


def test_split_sizes_and_support(split):
    families = split.drop_duplicates("family_id")
    for _, part in families.groupby("trade_label"):
        assert (part["split"] == "test").sum() == round(DATA["test_fraction"] * len(part))
        folds = part.loc[part["split"] == "development", "fold"].value_counts()
        assert len(folds) == DATA["folds"] and folds.max() - folds.min() <= 1
    for task in c.TASKS:
        support = families.groupby(["split", "fold", f"{task}_label"]).size()
        assert len(support) == (DATA["folds"] + 1) * len(c.labels(task))
        assert support.min() >= 5
        folds = support["development"].unstack()
        assert (folds.max() - folds.min()).max() <= 1
        share = support["test"].droplevel("fold") / families[f"{task}_label"].value_counts()
        assert ((share - DATA["test_fraction"]).abs() < 0.02).all()


def test_row_order_does_not_change_the_split(plain, split):
    mixed = make_splits(plain.sample(frac=1, random_state=1), SEED)
    assert mixed.sort_values("work_order_id").reset_index(drop=True).equals(split)


# Checks must fail when they should


def _set(column, value):
    def change(df):
        df.loc[0, column] = value

    return change


def _copy(column):
    def change(df):
        df.loc[1, column] = df.loc[0, column]

    return change


def _copy_text_with_new_case(df):
    df.loc[1, "description"] = df.loc[0, "description"].upper() + " !"


def _other_label(df):
    df.loc[0, "issue_label"] = next(k for k in c.labels("issue") if k != df.loc[0, "issue_label"])


def _drop_class(df):
    return df[df["priority_label"] != "expedited"]


def _near_copy(df):
    other = df.index[df["family_id"] != df.loc[0, "family_id"]][0]
    df.loc[other, "description"] = df.loc[0, "description"] + " Ok"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (_set("description", ""), "Blank description"),
        (_set("description", "  \n"), "Blank description"),
        (_set("description", None), "Blank description"),
        (_set("description", "?!"), "without words"),
        (_set("site_id", ""), "Blank site_id"),
        (_set("trade_label", "roofing"), "Unknown trade"),
        (_set("priority_label", "urgent"), "Unknown priority"),
        (_copy("work_order_id"), "Repeated work order ID"),
        (_copy("description"), "Repeated description"),
        (_copy_text_with_new_case, "Repeated description"),
        (_other_label, "more than one issue"),
        (_drop_class, "No rows for priority"),
        (_set("label_source", c.FIXTURE_LABEL_SOURCE), "Fixture"),
        (_set("generator_version", "fixture"), "Fixture"),
        (_set("description", "word " * 201), "over 1000 characters"),
        (_set("description", "Ask the electrician to look at the lamp"), "trade name"),
        (_set("description", "Same as WO-0012 please"), "code"),
        (lambda df: df.drop(index=0), "6 wordings"),
        (_near_copy, "too much alike"),
        (_set("description", library.demo_inputs()[0]["description"].lower()), "Demo or challenge"),
        (lambda df: df.drop(columns="site_id"), "Columns"),
    ],
)
def test_bad_data_is_refused(plain, change, message):
    df = plain.copy()
    changed = change(df)
    with pytest.raises(QualityError, match=message):
        check_dataset(df if changed is None else changed)


def test_fixture_is_refused():
    with pytest.raises(QualityError, match="Fixture"):
        check_dataset(pd.DataFrame(fixture_rows(), columns=list(c.DATASET_COLUMNS)))


def test_bad_splits_are_refused(plain, split):
    assert all(check["passed"] for check in check_splits(split))
    with pytest.raises(QualityError, match="without a split"):
        check_splits(plain)
    leaked = split.copy()
    row = leaked.index[leaked["split"] == "test"][0]
    leaked.loc[row, ["split", "fold"]] = ["development", 0]
    with pytest.raises(QualityError, match="more than one part"):
        check_splits(leaked)
    wrong_fold = split.copy()
    wrong_fold.loc[wrong_fold["split"] == "test", "fold"] = 0
    with pytest.raises(QualityError, match="Folds"):
        check_splits(wrong_fold)
    thin = split[~((split["fold"] == 2) & (split["priority_label"] == "expedited"))]
    with pytest.raises(QualityError, match="Only 0 families"):
        check_splits(thin)


def test_nothing_is_written_when_a_check_fails(monkeypatch, tmp_path):
    from trestlesort.data import write

    real = write.build_dataset

    def broken(seed):
        df = real(seed)
        df.loc[0, "description"] = ""
        return df

    monkeypatch.setattr(write, "build_dataset", broken)
    with pytest.raises(QualityError):
        write.write_data(tmp_path / "out", SEED)
    assert not (tmp_path / "out").exists()


def test_source_format_errors_are_named():
    with pytest.raises(library.SourceError, match="bad heading"):
        library.parse_scenarios("civil", ["# mend | path | fill | out"])
    with pytest.raises(library.SourceError, match="needs 2 S lines"):
        library.parse_scenarios("civil", ["# repair | path | fill | out", "S only one"])
    with pytest.raises(library.SourceError, match="cannot read"):
        library.parse_scenarios("civil", ["X nothing"])
