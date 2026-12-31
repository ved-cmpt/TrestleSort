"""Numbers in documents are filled from the release and checked against it."""

import pytest

from scripts import check_claims as k


@pytest.fixture
def sources(fixture_bundle):
    return k.load_sources(fixture_bundle)


@pytest.mark.parametrize(
    ("path", "spec", "read"),
    [
        ("counts.rows", ",d", lambda s: f"{s['metrics']['counts']['rows']:,}"),
        ("tasks.trade.test.selected.macro_f1", ".2f", lambda s: f"{s['metrics']['tasks']['trade']['test']['logreg_word_c2']['macro_f1']:.2f}"),
        ("tasks.trade.test.baseline.accuracy", ".1%", lambda s: f"{s['metrics']['tasks']['trade']['test']['most_frequent']['accuracy']:.1%}"),
        ("tasks.trade.candidates.selected.mean.macro_f1", ".3f", lambda s: f"{s['metrics']['tasks']['trade']['candidates'][2]['mean']['macro_f1']:.3f}"),
        ("tasks.trade.selected", "", lambda s: "logreg_word_c2"),
        ("tasks.issue.candidates.most_frequent.folds.3.rows", "d", lambda s: str(s["metrics"]["tasks"]["issue"]["candidates"][0]["folds"][3]["rows"])),
        ("tasks.trade.test.selected.per_class.civil.recall", ".2f", lambda s: f"{s['metrics']['tasks']['trade']['test']['logreg_word_c2']['per_class'][3]['recall']:.2f}"),
        ("tasks.trade.test.selected.confusion.civil.plumbing", "d", lambda s: str(s["metrics"]["tasks"]["trade"]["test"]["logreg_word_c2"]["confusion"][3][2])),
        ("tasks.trade.test.selected.interval.low", ".2f", lambda s: "not defined"),
        ("errors.count", "d", lambda s: str(len(s["metrics"]["errors"]))),
        ("manifest.seed", "d", lambda s: "2027"),
        ("eda.counts.development.families", "d", lambda s: "40"),
        ("studies.learning_curve.points.-1.rows", "d", lambda s: "80"),
        ("config.review.min_gap", ".2f", lambda s: "0.10"),
    ],
)
def test_paths_and_formats(sources, path, spec, read):
    assert k.render(k.lookup(sources, path), spec) == read(sources)
    assert k.marker(sources, path, spec).endswith(f"-->{read(sources)}<!--/m-->")


def test_write_then_check_then_drift(sources, tmp_path):
    doc = tmp_path / "README.md"
    doc.write_bytes(b"There are <!--m:counts.rows:,d-->9<!--/m--> rows and macro F1 was <!--m:tasks.trade.test.selected.macro_f1:.2f-->0.99<!--/m-->.\n")
    found = k.check([doc], sources, root=tmp_path)
    assert len(found) == 2 and "README.md:1: counts.rows says '9', the release says '100'" in found
    assert k.check([doc], sources, write=True, root=tmp_path) == []
    assert k.check([doc], sources, root=tmp_path) == []
    assert b"-->100<!--/m--> rows" in doc.read_bytes()


def test_broken_markers_are_reported(sources, tmp_path):
    doc = tmp_path / "a.md"
    doc.write_text("<!--m:counts.nothing:d-->1<!--/m-->\n<!--m:counts-->1<!--/m-->\n<!--m:tasks.trade.selected:.2f-->1<!--/m-->\n<!--m:counts.rows:d-->1\n", encoding="utf-8")
    found = " ".join(k.check([doc], sources, root=tmp_path))
    assert "no 'nothing'" in found and "group of values" in found and "does not fit" in found and "not closed" in found


@pytest.mark.parametrize(
    ("line", "wrong"),
    [
        ("Macro F1 was 0.87 on the test set.", True),
        ("Coverage reached 71%.", True),
        ("It holds 1,200 work orders.", True),
        ("The target accuracy is 0.90. <!--m:ok-->", False),
        ("Macro F1 averages five classes.", False),
        ("Python 3.11 and 600 MB.", False),
        ("Use `accuracy 0.9` in code.", False),
        ("```\nmacro F1 0.87\n```", False),
        ("[accuracy](https://example.org/0.87/)", False),
    ],
)
def test_unmarked_results(line, wrong):
    assert bool(k.unmarked(line, "a.md")) is wrong


def test_code_blocks_are_left_alone(sources, tmp_path):
    doc = tmp_path / "a.md"
    text = "```\n<!--m:counts.rows:d-->0<!--/m-->\n```\n"
    doc.write_bytes(text.encode())
    assert k.check([doc], sources, write=True, root=tmp_path) == []
    assert doc.read_bytes().decode() == text


def test_without_a_release_a_marker_must_say_so(tmp_path):
    doc = tmp_path / "a.md"
    doc.write_text("Score <!--m:counts.rows:d-->5<!--/m-->", encoding="utf-8")
    assert k.check([doc], None, root=tmp_path)
    k.check([doc], None, write=True, root=tmp_path)
    assert "not measured yet" in doc.read_text(encoding="utf-8")


def test_only_the_generated_table_is_left_to_its_own_test():
    row = "| All | 500 families |\n"
    block = f"<!-- measured:start -->\n{row}<!-- measured:end -->\n"
    assert k.unmarked(block, "card") == []
    assert len(k.unmarked(block + row, "card")) == 1
