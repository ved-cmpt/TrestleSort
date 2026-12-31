import csv
import io
import os
import subprocess
import sys

import pytest
from conftest import Site

from trestlesort import contracts as c
from trestlesort.fixture import FixturePredictor
from trestlesort.ui import exports, parts


@pytest.fixture
def queue(site):
    return site.open("queue")


def rows_on_screen(site):
    return [b.key.removeprefix("row_") for b in site.at.button if b.key and b.key.startswith("row_")]


def read(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8"))))


def exported(site):
    """The review file, built from this visitor's own state."""
    done = [r for r in site.state["reviews"].values() if r["status"] == "reviewed"]
    return read(exports.to_csv(done, exports.REVIEW_COLUMNS))


def test_filters_count_and_empty_state(queue, bundle):
    rows = list(csv.DictReader((bundle / c.QUEUE).open(encoding="utf-8")))
    assert f"{len(rows)} of {len(rows)} orders" in queue.html
    queue.choose("filter_trade", "electrical").choose("filter_priority", "routine")
    left = [r for r in rows if (r["trade"], r["priority"]) == ("electrical", "routine")]
    assert f"{len(left)} of {len(rows)} orders" in queue.html
    assert set(rows_on_screen(queue)) == {r["work_order_id"] for r in left}
    assert queue.state["order"] in {r["work_order_id"] for r in left}
    queue.choose("filter_status", "reviewed")
    assert "No orders match these filters" in queue.html and not rows_on_screen(queue)
    queue.click("clear_filters")
    assert f"{len(rows)} of {len(rows)} orders" in queue.html


def test_default_order_is_most_urgent_first_and_columns_sort(queue):
    first = rows_on_screen(queue)
    assert len(first) == 10
    queue.click("sort_order")
    assert rows_on_screen(queue) == sorted(rows_on_screen(queue))
    lowest = rows_on_screen(queue)[0]
    queue.click("sort_order")
    assert rows_on_screen(queue) == sorted(rows_on_screen(queue), reverse=True)
    queue.click("page_next")
    assert rows_on_screen(queue)[-1] == lowest


def test_form_starts_blank_and_asks_for_all_three(queue):
    assert [s.value for s in queue.at.selectbox] == [None] * 6
    assert all("unclear" in s.options or "Unclear" in s.options for s in queue.at.selectbox[3:])
    queue.click("save_review")
    assert "Choose all three" in queue.html and not queue.state["reviews"]


def test_suggestion_stays_hidden_until_asked_and_is_recorded(queue):
    job = queue.state["order"]
    assert 'class="hint"' not in queue.html
    queue.click("show_suggestion")
    assert 'class="hint"' in queue.html
    queue.label().click("save_review")
    assert queue.state["reviews"][job]["trade_suggestion_seen_before_review"] is True
    queue.click("next_order")
    other = queue.state["order"]
    assert other != job and 'class="hint"' not in queue.html
    queue.label("unclear", "inspection", "scheduled").click("save_review")
    assert queue.state["reviews"][other]["trade_suggestion_seen_before_review"] is False
    assert "Labelled without seeing the suggested trade" in queue.html


def test_trade_filter_counts_as_having_seen_the_suggestion(queue):
    queue.choose("filter_trade", "electrical")
    job = queue.state["order"]
    queue.label().click("save_review")
    assert queue.state["reviews"][job]["trade_suggestion_seen_before_review"] is True


def test_edit_keeps_choices_and_undo_steps_back(queue):
    job = queue.state["order"]
    queue.label("plumbing", comment="first").click("save_review").click("edit")
    assert queue.at.selectbox(key="review_trade").value == "plumbing"
    assert queue.at.text_area(key="review_comment").value == "first"
    queue.choose("review_trade", "civil").click("save_review")
    assert queue.state["reviews"][job]["trade"] == "civil"
    # The comparison was on screen after the first save.
    assert queue.state["reviews"][job]["trade_suggestion_seen_before_review"] is True
    queue.click("undo")
    assert queue.state["reviews"][job]["trade"] == "plumbing"
    queue.click("undo")
    assert job not in queue.state["reviews"] and not queue.has_button("undo")


def test_skip_moves_on_and_can_be_undone(queue):
    job = queue.state["order"]
    queue.click("skip")
    assert queue.state["order"] != job and queue.state["reviews"][job]["status"] == "skipped"
    queue.choose("filter_status", "skipped")
    assert rows_on_screen(queue) == [job]
    queue.click("undo")
    assert job not in queue.state["reviews"] and queue.state["order"] == job


def test_saved_review_stays_visible_when_a_filter_drops_it(queue):
    queue.choose("filter_status", "check")
    job = queue.state["order"]
    queue.label().click("save_review")
    assert job not in rows_on_screen(queue) and "Saved in this visit" in queue.html


def test_exports_hold_the_right_rows_and_no_formulas(queue):
    job = queue.state["order"]
    assert queue.at.get("download_button")[0].disabled
    queue.label("unclear", "repair", "expedited", '=HYPERLINK("http://x","y")').click("save_review")
    queue.click("next_order").click("skip")
    button = queue.at.get("download_button")[0]
    assert not button.disabled and button.label == "My reviews (1)"
    (row,) = exported(queue)
    assert (row["job_id"], row["trade"], row["issue"], row["review_order"]) == (job, "unclear", "repair", "expedited")
    assert row["label_source"] == "session_review" and row["data_source"] == exports.DATA_SOURCE
    assert row["reviewed_at"].endswith("+00:00") and row["trade_suggestion_seen_before_review"] == "False"
    assert row["comment"].startswith("'=")


@pytest.mark.parametrize("value", ["=1+1", "+1+1", "-1+1", "@x", "\tx", "\rx", "  =1", "＝1"])
def test_formula_like_text_is_neutralised(value):
    data = exports.to_csv([{"a": value}], ["a"]).decode()
    assert next(csv.reader(io.StringIO(data.split("\r\n", 1)[1], newline="")))[0] == "'" + value


@pytest.mark.parametrize("value", ["-1", "0.25", "-3.5e-7", "plain", "a=b", ""])
def test_ordinary_values_are_left_alone(value):
    assert exports.safe_cell(value) == value


def test_view_export_matches_the_filtered_list(queue, bundle, monkeypatch):
    import streamlit as st

    from trestlesort.ui import queue as screen

    queue.choose("filter_priority", "scheduled")
    monkeypatch.setattr(st, "session_state", {k: queue.state[k] for k in ("filter_trade", "filter_priority", "filter_status", "reviews", "sort")})
    source = list(csv.DictReader((bundle / c.QUEUE).open(encoding="utf-8")))
    out = read(screen.view_csv(screen.view(source)))
    assert out and {r["suggested_review_order"] for r in out} == {"scheduled"}
    assert f"{len(out)} of {len(source)} orders" in queue.html
    assert {r["data_source"] for r in out} == {exports.DATA_SOURCE}


def test_reviews_never_change_the_release(queue, bundle):
    before = {p: p.read_bytes() for p in bundle.rglob("*") if p.is_file()}
    queue.label().click("save_review")
    assert before == {p: p.read_bytes() for p in bundle.rglob("*") if p.is_file()}


NASTY = '<script>alert(1)</script> <b>x</b> **y** $z$ :red[q]\n\n# title `code`'


def test_visitor_text_is_shown_as_text(queue):
    queue.label(comment=NASTY).click("save_review")
    assert parts.esc(NASTY) in queue.html
    assert "<script>alert" not in queue.html and "<b>x</b>" not in queue.html and "**y**" not in queue.html


def test_escape_removes_line_breaks_and_hidden_marks():
    assert parts.esc("a\n\nb\u202ec\x00d") == "a bcd"
    assert not set("<>*_`$:[]#\n") & set(parts.esc(NASTY).replace("&#", ""))


def test_reset_clears_everything_the_visitor_did(site):
    site.click("try_order").click("sample_clear").open("queue")
    site.choose("filter_trade", "electrical").label(comment="mine").click("save_review").click("next_order")
    site.choose("review_trade", "civil").click("guided_demo").click("tour_next").click("reset")
    assert site.at.title[0].value == "Triage" and site.at.text_area(key="description").value == ""
    assert [t.value for t in site.at.toast] == ["Your session is empty again."]
    state = site.state
    assert not state["reviews"] and not state["history"] and not state["seen"] and state["result"] is None and state["tour_step"] is None
    site.open("queue")
    assert [s.value for s in site.at.selectbox] == [None] * 6 and site.at.text_area(key="review_comment").value == ""


def test_guided_demo_walks_all_six_steps(site):
    site.click("open_app").click("guided_demo")
    assert "step 1 of 6" in site.html and "Suggested trade" in site.html
    assert site.at.button(key="tour_back").disabled
    site.click("tour_next")
    assert "step 2 of 6" in site.html and "Tentative trade" in site.html
    site.click("tour_next")
    assert "step 3 of 6" in site.html and "A person must check" in site.html
    site.click("tour_next")
    assert "step 4 of 6" in site.html and site.at.title[0].value == "Review queue" and site.state["order_open"]
    site.click("tour_next")
    assert "step 5 of 6" in site.html and not site.state["order_open"]
    site.click("tour_next")
    assert "step 6 of 6" in site.html and site.at.title[0].value == "Models"
    site.click("tour_back")
    assert "step 5 of 6" in site.html
    site.click("tour_next").click("tour_next")
    assert site.state["tour_step"] is None and "Guided demo, step" not in site.html


def test_demo_never_claims_more_than_the_result(site):
    site.click("open_app").click("guided_demo")
    assert not site.state["result"][1].needs_review
    site.click("tour_next")
    close = "close_call" in site.state["result"][1].review_reasons
    assert ("Two trades score almost the same" in site.html) == close
    site.click("tour_next")
    assert "unknown_words" in site.state["result"][1].review_reasons


def test_demo_opens_an_order_that_is_in_the_visible_list(site):
    site.open("queue").click("sort_order").click("page_next").click("guided_demo")
    for _ in range(3):
        site.click("tour_next")
    assert site.state["order"] in rows_on_screen(site)


def test_going_elsewhere_ends_the_demo(site):
    site.click("open_app").click("guided_demo").open("data")
    assert "Guided demo, step" not in site.html and site.state["tour_step"] is None
    site.open("triage")
    assert "Guided demo, step" not in site.html


def test_next_order_turns_the_list_to_its_page(queue):
    last = rows_on_screen(queue)[-1]
    queue.click(f"row_{last}").label().click("save_review").click("next_order")
    assert queue.state["order"] in rows_on_screen(queue)


def test_leaving_the_demo_keeps_the_screen(site):
    site.click("open_app").click("guided_demo").click("tour_leave")
    assert "Guided demo, step" not in site.html and site.at.title[0].value == "Triage"


def test_menu_button_opens_and_a_new_screen_closes_it(bundle):
    site = Site().click("open_app").click("menu")
    assert site.state["menu_open"] and site.at.button(key="menu").label == "Close menu"
    site.open("data")
    assert not site.state["menu_open"]


def test_screens_load_no_heavy_packages():
    heavy = ("pandas", "sklearn", "xgboost", "mlflow", "matplotlib", "scipy")
    screens = ", ".join(f"trestlesort.ui.{n}" for n in ("landing", "triage", "queue", "data", "benchmark", "method"))
    code = f"import sys, {screens}; print([m for m in {heavy} if m in sys.modules])"
    env = {**os.environ, "PYTHONPATH": str(c.ROOT / "src")}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, env=env)
    assert out.stdout.strip() == "[]"


def test_fixture_predictions_are_what_the_queue_shows(bundle):
    rows = list(csv.DictReader((bundle / c.QUEUE).open(encoding="utf-8")))
    predicted = FixturePredictor().predict([r["description"] for r in rows])
    assert [p.trade.label for p in predicted] == [r["trade"] for r in rows]
