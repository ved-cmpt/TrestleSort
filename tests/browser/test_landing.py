"""First page, moving between screens, keyboard use and reduced motion."""

import pytest
from playwright.sync_api import expect

from tests.browser.screens import NOTICE, SCREENS, SIZES
from trestlesort import contracts as c


@pytest.mark.parametrize("size", SIZES)
def test_landing_has_no_sidebar_and_shows_the_notice(new_visitor, size):
    v = new_visitor(SIZES[size])
    v.landing()
    expect(v.sidebar).to_have_count(0)
    expect(v.page.get_by_text(NOTICE).first).to_be_in_viewport()
    expect(v.page.get_by_role("heading", level=1)).to_have_count(1)


def test_landing_shows_measured_facts(new_visitor, metrics):
    v = new_visitor()
    v.landing()
    trade = metrics["tasks"]["trade"]
    expect(v.main).to_contain_text(f"{metrics['counts']['rows']:,}")
    expect(v.main).to_contain_text(f"{trade['test'][trade['selected']]['macro_f1']:.2f}")


@pytest.mark.parametrize(("name", "screen"), [("Try a work order", "triage"), ("View benchmark", "models")])
def test_landing_buttons_lead_somewhere(visitor, name, screen):
    visitor.landing()
    visitor.button(name).first.click()
    visitor.arrived(screen)
    expect(visitor.page.get_by_text(NOTICE).first).to_be_visible()


@pytest.mark.parametrize("size", SIZES)
def test_sidebar_reaches_every_screen(new_visitor, size):
    v = new_visitor(SIZES[size])
    v.open("triage")
    for screen in [*SCREENS][1:] + ["triage"]:
        v.go(screen)


def test_keyboard_path_to_a_suggestion(visitor, samples):
    visitor.landing()
    visitor.tab_to(visitor.button("Try a work order").first)
    visitor.page.keyboard.press("Enter")
    visitor.arrived("triage")
    visitor.tab_to(visitor.description)
    visitor.page.keyboard.type(samples[0]["description"])
    visitor.tab_to(visitor.button("Suggest trade"))
    visitor.page.keyboard.press("Enter")
    expect(visitor.result).to_be_visible()


def test_focus_is_visible(visitor):
    visitor.landing()
    button = visitor.button("Try a work order").first
    visitor.tab_to(button)
    style = button.evaluate("e => { const s = getComputedStyle(e); return [s.outlineStyle, parseFloat(s.outlineWidth), s.boxShadow] }")
    assert (style[0] != "none" and style[1] > 0) or style[2] != "none"


def test_reduced_motion_stops_all_movement(new_visitor):
    v = new_visitor(reduced_motion="reduce")
    v.landing()
    v.page.wait_for_timeout(500)
    assert v.page.evaluate("() => document.getAnimations().filter(a => a.playState === 'running').length") == 0


def test_every_trade_is_named_on_the_landing_page(visitor):
    visitor.landing()
    for name in c.label_names("trade").values():
        expect(visitor.main).to_contain_text(name)
