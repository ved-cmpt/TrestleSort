"""Reviews stay in one session, can be exported and can be removed."""

import csv
import io
import re

from playwright.sync_api import expect

from tests.browser.screens import RESULT, SAVED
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
