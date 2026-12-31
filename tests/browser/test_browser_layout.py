"""No screen scrolls sideways, and the automated accessibility rules pass."""

import hashlib
import json
from pathlib import Path

import pytest
from playwright.sync_api import expect

from tests.browser.screens import SCREENS, SIZES

VENDOR = Path(__file__).with_name("vendor")
PAGES = ["home", *SCREENS]

# Parts that stick out of the window and are not inside their own scroll area
TOO_WIDE = """() => {
  const width = document.documentElement.clientWidth;
  const out = [];
  for (const box of [document.documentElement, document.body, document.querySelector('[data-testid=stMain]')])
    if (box && box.scrollWidth > box.clientWidth + 1) out.push(`${box.tagName} ${box.scrollWidth} > ${box.clientWidth}`);
  const scrolls = e => { for (let p = e.parentElement; p && p.dataset.testid !== 'stMain'; p = p.parentElement)
    if (['auto', 'scroll', 'hidden', 'clip'].includes(getComputedStyle(p).overflowX)) return true; return false; };
  for (const e of document.querySelectorAll('[data-testid=stMain] *')) {
    const r = e.getBoundingClientRect();
    if (r.width && r.right > width + 1 && getComputedStyle(e).visibility !== 'hidden' && !e.closest('svg svg, defs') && !scrolls(e))
      out.push(`${e.tagName}.${String(e.className.baseVal ?? e.className).slice(0, 40)} reaches ${Math.round(r.right)} of ${width}`);
  }
  return out.slice(0, 8);
}"""


def show(v, page: str) -> None:
    if page == "home":
        v.landing()
    else:
        v.open(page)


@pytest.mark.parametrize("width", [360, 390, 768, 1440])
def test_nothing_overflows_sideways(new_visitor, samples, width):
    v = new_visitor((width, 900))
    found = {}
    for page in PAGES:
        show(v, page)
        if page == "triage":
            v.write(samples[0]["description"])
            v.suggest()
            expect(v.result).to_be_visible()
        if wide := v.page.evaluate(TOO_WIDE):
            found[page] = wide
    assert not found


def test_vendored_checker_is_the_pinned_file():
    info = json.loads((VENDOR / "axe-core.json").read_text(encoding="utf-8"))
    assert hashlib.sha256((VENDOR / info["file"]).read_bytes()).hexdigest() == info["sha256"]
    assert f"axe v{info['version']}" in (VENDOR / info["file"]).read_text(encoding="utf-8")[:200]


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("page", PAGES)
def test_accessibility(new_visitor, samples, page, size):
    v = new_visitor(SIZES[size])
    show(v, page)
    if page == "triage":
        v.write(samples[0]["description"])
        v.suggest()
        expect(v.result).to_be_visible()
    v.page.add_script_tag(path=VENDOR / "axe.min.js")
    result = v.page.evaluate("() => axe.run(document, { resultTypes: ['violations'] })")
    serious = [
        f"{x['impact']} {x['id']}: {x['help']} at {'; '.join(' '.join(map(str, n['target'])) for n in x['nodes'][:4])}"
        for x in result["violations"]
        if x["impact"] in ("serious", "critical")
    ]
    assert not serious, "\n".join(serious)


def test_description_length_bars_are_proportional(new_visitor):
    for size in SIZES.values():
        v = new_visitor(size)
        v.open("data")
        expect(v.page.locator(".hist > div").last).to_be_visible()
        bars = v.page.evaluate(
            "() => [...document.querySelectorAll('.hist > div')].map(d =>"
            " [Number(d.querySelector('b').textContent.replace(',', '')), d.querySelector('i').getBoundingClientRect().height])"
        )
        most, tallest = max(bars)
        assert tallest > 80
        for count, height in bars:
            assert abs(height - tallest * count / most) <= 1.5


def test_styles_and_sidebar_survive_a_page_change(visitor):
    visitor.open("triage")
    visitor.page.evaluate("() => { document.querySelector('.st-key-styles style').dataset.same = document.querySelector('.st-key-side').dataset.same = 'yes' }")
    visitor.go("models")
    assert visitor.page.evaluate("() => [document.querySelector('.st-key-styles style').dataset.same, document.querySelector('.st-key-side').dataset.same]") == ["yes", "yes"]


def test_a_cut_off_table_shows_that_there_is_more(visitor):
    visitor.open("models")
    table = visitor.main.get_by_role("region", name="Mistakes on held-out orders")
    if table.evaluate("e => e.scrollHeight > e.clientHeight + 2"):
        expect(table).to_have_attribute("data-more", "down")
        assert table.evaluate("e => e.tabIndex") == 0
        table.evaluate("e => e.scrollTo(0, e.scrollHeight)")
        expect(table).not_to_have_attribute("data-more", "down")


def test_sidebar_links_do_not_overlap(visitor):
    visitor.open("triage")
    links = visitor.key("nav").get_by_role("link")
    expect(links).to_have_count(5)
    boxes = [link.bounding_box() for link in links.all()]
    for above, below in zip(boxes, boxes[1:], strict=False):
        assert above["height"] >= 44 and above["y"] + above["height"] <= below["y"]


def test_demo_text_and_answer_share_the_phone_screen(new_visitor):
    v = new_visitor(SIZES["phone"])
    v.open("triage")
    v.show_sidebar()
    v.button("Guided demo").click()
    for step in (1, 2, 3):
        expect(v.key("tour")).to_contain_text(f"step {step} of 6")
        expect(v.key("tour")).to_be_in_viewport(ratio=0.9)
        expect(v.key("result").locator(".big").first).to_be_in_viewport(ratio=0.9)
        v.page.wait_for_timeout(900)
        bar, name = v.key("tour").bounding_box(), v.key("result").locator(".big").first.bounding_box()
        assert bar["y"] + bar["height"] <= name["y"] < 500
        v.button("Next").click()
