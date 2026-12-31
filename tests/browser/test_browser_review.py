"""Reviews stay in one session, can be exported and can be removed."""

import csv
import io
import re

from playwright.sync_api import expect

from tests.browser.screens import RESULT, SAVED, SIZES
from trestlesort import contracts as c


def reviews(v) -> list[dict[str, str]]:
    """Saved reviews in the export. A disabled button means that nothing is saved."""
    button = v.saved_reviews_button()
    saved = v.download(button) if button.is_enabled() else b""
    v.page.keyboard.press("Escape")
    rows = csv.DictReader(io.StringIO(saved.decode("utf-8-sig")))
    return [r for r in rows if c.REVIEW_LABEL_SOURCE in r.values()]


def save_review(v) -> None:
    v.go("queue")
    v.choose("review_trade", "Electrical")
    v.choose("review_issue", "Inspection")
    v.choose("review_priority", "Routine")
    v.button("Save review").click()
    v.ready()
    expect(v.main.get_by_text(SAVED).first).to_be_visible()


def test_suggestion_is_hidden_until_asked_for(visitor):
    visitor.open("queue")
    expect(visitor.button("Show suggestion")).to_be_visible()
    visitor.button("Show suggestion").click()
    visitor.ready()
    expect(visitor.main).to_contain_text(re.compile("seen|suggest", re.I))


def test_review_is_saved_exported_and_private(new_visitor):
    first, second = new_visitor(), new_visitor()
    first.open("triage")
    second.open("queue")
    save_review(first)
    saved = reviews(first)
    assert len(saved) == 1
    assert {"electrical", "inspection", "routine"} <= {str(x).lower() for x in saved[0].values()}
    assert re.fullmatch(r"WO-\d{4,}", saved[0]["job_id"])
    second.page.reload()
    second.arrived("queue")
    assert reviews(second) == []


def test_reset_removes_text_result_and_reviews(visitor, samples):
    visitor.open("triage")
    save_review(visitor)
    visitor.go("triage")
    visitor.write(samples[0]["description"])
    visitor.suggest()
    visitor.show_sidebar()
    visitor.button("Reset my session").click()
    visitor.ready()
    visitor.go("triage")
    expect(visitor.description).to_have_value("")
    expect(visitor.main.get_by_text(RESULT)).to_have_count(0)
    visitor.go("queue")
    assert reviews(visitor) == []


def test_guided_demo_starts_with_a_sample(visitor, samples):
    visitor.open("method")
    visitor.show_sidebar()
    visitor.button("Guided demo").click()
    visitor.arrived("triage")
    assert visitor.description.input_value() in {s["description"] for s in samples}


def test_the_whole_row_opens_an_order(new_visitor):
    for size in SIZES.values():
        v = new_visitor(size)
        v.open("queue")
        row = v.page.locator('[class*="st-key-line_"]').nth(3)
        job = row.get_by_role("button").inner_text()[:7]
        box = row.bounding_box()
        row.click(position={"x": box["width"] * 0.7, "y": box["height"] - 6})
        v.ready()
        expect(v.page.get_by_role("heading", name=job, exact=True)).to_be_in_viewport()


def test_order_stays_in_view_and_paging_returns_to_the_top(visitor):
    visitor.open("queue")
    visitor.page.locator('[class*="st-key-row_"]').last.get_by_role("button").click()
    visitor.ready()
    expect(visitor.button("Save review")).to_be_in_viewport()
    visitor.button("Next").click()
    visitor.ready()
    expect(visitor.page.locator('[class*="st-key-row_"]').first).to_be_in_viewport()


def test_reset_says_that_it_worked(visitor):
    visitor.open("data")
    visitor.button("Reset my session").click()
    expect(visitor.page.get_by_text("Your session is empty again.")).to_be_visible()


def test_a_quick_click_after_reset_does_not_bring_the_text_back(visitor, samples):
    visitor.open("triage")
    for _ in range(3):
        visitor.write(samples[0]["description"])
        visitor.suggest()
        expect(visitor.result).to_be_visible()
        visitor.button("Reset my session").click()
        visitor.nav("triage").click()
        visitor.page.wait_for_timeout(1_500)
        expect(visitor.description).to_have_value("")
        expect(visitor.key("result")).to_have_count(0)


def test_demo_ends_when_the_visitor_goes_elsewhere(visitor):
    visitor.open("triage")
    visitor.button("Guided demo").click()
    expect(visitor.main.get_by_text("Guided demo, step 1")).to_be_visible()
    visitor.go("data")
    expect(visitor.main.get_by_text("Guided demo, step")).to_have_count(0)


def test_filters_match_the_queue_file(visitor, release):
    """Every trade filter shows the right count, also when it finds nothing."""
    with (release / c.QUEUE).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    visitor.open("queue")
    for trade, name in c.label_names("trade").items():
        found = sum(r["trade"] == trade for r in rows)
        visitor.choose("filter_trade", name)
        wanted = f"{found} of {len(rows)} orders" if found else "No orders match"
        expect(visitor.main).to_contain_text(wanted)


def test_a_long_comment_is_cut_with_a_message(visitor):
    visitor.open("queue")
    box = visitor.key("review_comment").get_by_role("textbox")
    box.fill("x" * 400)
    expect(box).to_have_value("x" * 300)
    expect(visitor.page.get_by_text("Only the first 300 characters are kept")).to_be_visible()
    box.fill("short")
    expect(visitor.page.get_by_text("characters are kept")).to_have_count(0)
