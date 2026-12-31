from conftest import Site

NOTHING = "Pick an example or type a description"


def test_example_gives_a_suggestion(site):
    site.click("try_order")
    assert NOTHING in site.html
    site.click("sample_clear")
    assert site.at.text_area(key="description").value.startswith("Swap out")
    assert "Suggested trade" in site.html and "Mechanical" in site.html
    assert "They are not probabilities" in site.html and NOTHING not in site.html


def test_typed_text_gives_the_same_answer_as_the_model(site):
    from trestlesort.fixture import FixturePredictor

    text = "Patch the damaged floor drain at bay 3, no date set."
    site.click("try_order")
    site.at.text_area(key="description").set_value(text)
    site.click("suggest")
    expected = FixturePredictor().predict([text])[0]
    assert site.state["result"] == (text, expected)
    for _, score in expected.trade.scores:
        assert f"{score:.2f}" in site.html


def test_blank_input_is_refused(site):
    site.click("try_order")
    for text in ("", "   \n "):
        site.at.text_area(key="description").set_value(text)
        site.click("suggest")
        assert "Type a description first" in site.html and site.state["result"] is None


def test_unknown_words_show_no_trade_and_ask_for_a_person(site):
    site.click("try_order").click("sample_unknown")
    assert "A person must check this one" in site.html
    assert "<strong>None</strong>" in site.html
    assert "Trade scores from highest" not in site.html


def test_weak_result_is_tentative_and_says_why(site):
    site.click("try_order").click("sample_close")
    assert "Tentative trade" in site.html and "Check by hand" in site.html


def test_old_result_goes_away_when_the_text_changes(site):
    site.click("try_order").click("sample_clear")
    site.at.text_area(key="description").set_value("Something else entirely").run()
    assert "Suggested trade" not in site.html and NOTHING in site.html
    assert site.state["result"] is None


def test_clear_empties_the_screen(site):
    site.click("try_order").click("sample_clear").click("clear")
    assert site.at.text_area(key="description").value == "" and NOTHING in site.html


def test_text_limit_and_count(site):
    site.click("try_order").click("sample_clear")
    area = site.at.text_area(key="description")
    assert area.proto.max_chars == 1000
    assert f"{len(area.value)} / 1,000" in site.html


def test_a_failing_model_ends_in_a_message(site, monkeypatch, caplog):
    from trestlesort.fixture import FixturePredictor

    def broken(self, texts):
        raise RuntimeError(f"secret {texts}")

    site.click("try_order")
    monkeypatch.setattr(FixturePredictor, "reasons", broken)
    site.at.text_area(key="description").set_value("private words here")
    site.click("suggest")
    assert "That did not work" in site.html
    assert "private words" not in caplog.text


def test_text_survives_a_visit_to_another_screen(site):
    site.click("try_order").click("sample_clear").open("queue").open("triage")
    assert site.at.text_area(key="description").value.startswith("Swap out")
    assert "Suggested trade" in site.html


def test_two_visitors_do_not_share_anything(bundle):
    first, second = Site(), Site()
    first.click("try_order").click("sample_clear").open("queue")
    first.label(comment="only mine").click("save_review")
    second.open("queue")
    assert not second.state["reviews"] and second.state["description"] == ""
    assert "only mine" not in second.html and "0" in second.at.get("download_button")[0].label
