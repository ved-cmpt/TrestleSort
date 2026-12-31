"""Suggesting a trade for one description."""

import re

from playwright.sync_api import expect

from tests.browser.screens import EMPTY_INPUT, NEEDS_REVIEW, NO_SUGGESTION, RESULT, SIZES, UNKNOWN_WORDS
from trestlesort import contracts as c


def expect_answer(v, answer):
    if "unknown_words" in answer.review_reasons:
        expect(v.main).to_contain_text(NO_SUGGESTION)
        return
    for task in c.TASKS:
        expect(v.main).to_contain_text(c.label_names(task)[getattr(answer, task).label])
    label, score = answer.trade.scores[0]
    expect(v.main).to_contain_text(re.compile(rf"{score:.2f}"))
    expect(v.result).to_have_text(re.compile("tentative" if answer.needs_review else "suggested", re.I))


def test_samples_give_the_answers_of_the_bundle(visitor, samples, predict):
    visitor.open("triage")
    for sample, answer in zip(samples, predict([s["description"] for s in samples]), strict=True):
        visitor.button(sample["title"]).click()
        expect(visitor.description).to_have_value(sample["description"])
        visitor.suggest()
        expect_answer(visitor, answer)


def test_typed_text_gives_the_answer_of_the_bundle(visitor, metrics, predict):
    text = "Check the condition of the floor drain and report back before the handover on Thursday."
    visitor.open("triage")
    visitor.write(text)
    visitor.suggest()
    expect_answer(visitor, predict([text])[0])


def test_empty_input_is_refused(visitor):
    visitor.open("triage")
    visitor.write("   ")
    visitor.suggest()
    expect(visitor.main.get_by_text(EMPTY_INPUT).first).to_be_visible()
    expect(visitor.main.get_by_text(RESULT)).to_have_count(0)


def test_changed_text_removes_the_old_result(visitor, samples):
    visitor.open("triage")
    visitor.write(samples[0]["description"])
    visitor.suggest()
    expect(visitor.result).to_be_visible()
    visitor.write("Something else entirely")
    visitor.page.keyboard.press("Tab")
    visitor.ready()
    expect(visitor.main.get_by_text(RESULT)).to_have_count(0)


def test_clear_empties_the_text_and_the_result(visitor, samples):
    visitor.open("triage")
    visitor.write(samples[0]["description"])
    visitor.suggest()
    visitor.button("Clear").click()
    expect(visitor.description).to_have_value("")
    expect(visitor.main.get_by_text(RESULT)).to_have_count(0)


def test_unknown_wording_goes_to_a_person(visitor, predict):
    text = "Zorbit quantiser flummoxed glibber wex"
    assert "unknown_words" in predict([text])[0].review_reasons
    visitor.open("triage")
    visitor.write(text)
    visitor.suggest()
    expect(visitor.main.get_by_text(NEEDS_REVIEW).first).to_be_visible()
    expect(visitor.main.get_by_text(UNKNOWN_WORDS).first).to_be_visible()
    expect(visitor.main).to_contain_text(NO_SUGGESTION)


def test_typed_markup_is_shown_as_text(visitor):
    visitor.open("triage")
    visitor.write("<img src=x onerror=\"document.title='changed'\"> swap the worn fan belt for a new one")
    visitor.suggest()
    expect(visitor.main.get_by_text(re.compile("suggested trade|tentative trade", re.I)).first).to_be_visible()
    assert visitor.page.title() != "changed"
    expect(visitor.main.locator("img[src='x']")).to_have_count(0)


def test_long_text_is_limited(visitor, metrics):
    limit = c.load_config()["data"]["max_description_chars"]
    visitor.open("triage")
    visitor.write("belt " * 300)
    assert visitor.description.input_value() == ("belt " * 300)[:limit]
    expect(visitor.main.get_by_text("The text was too long")).to_be_visible()
    visitor.suggest()
    expect(visitor.result).to_be_visible()
    assert len(visitor.description.input_value()) == limit


def test_phone_moves_to_the_answer(new_visitor, samples):
    v = new_visitor(SIZES["phone"], reduced_motion="reduce")
    v.open("triage")
    v.write(samples[0]["description"])
    v.suggest()
    expect(v.result).to_be_in_viewport()
