"""Every selector and visitor step in one place. Change names here, nowhere else."""

from __future__ import annotations

import re

from playwright.sync_api import Locator, Page, expect

NOTICE = "Synthetic demonstration · Review all suggestions"
SCREENS = {"triage": "Triage", "queue": "Review queue", "data": "Data", "models": "Models", "method": "Method"}
SIZES = {"phone": (390, 844), "desktop": (1440, 900)}
SLOW = 15_000

# Words the screens must show
EMPTY_INPUT = re.compile(r"type a description|description is empty|enter a description", re.I)
UNKNOWN_WORDS = re.compile(r"new to the model", re.I)
NO_SUGGESTION = re.compile(r"suggested trade\s*none", re.I)
NEEDS_REVIEW = re.compile(r"check by hand|needs review|must check|tentative", re.I)
RESULT = re.compile(r"(suggested|tentative) trade", re.I)
SAVED = re.compile(r"saved|reviewed", re.I)
SUPPORT = re.compile(r"support|orders", re.I)


class Visitor:
    """One browser tab, used the way a visitor would use it."""

    def __init__(self, page: Page, url: str):
        self.page = page
        self.url = url

    # Moving around

    def ready(self) -> None:
        """Wait until the script behind the page has finished running."""
        self.page.wait_for_timeout(200)  # a click needs a moment before the script starts
        self.page.wait_for_function(
            "() => document.querySelector('.stApp') && !document.querySelector('[data-testid=stStatusWidget]')"
            " && document.querySelector('.stApp').dataset.testScriptState !== 'running'",
            timeout=SLOW,
        )

    def landing(self) -> None:
        self.page.goto(self.url)
        expect(self.button("Try a work order").first).to_be_visible(timeout=SLOW)
        self.ready()

    def open(self, screen: str) -> None:
        """Open a screen by its address. This starts a new session."""
        self.page.goto(f"{self.url}/{screen}")
        self.arrived(screen)

    def arrived(self, screen: str) -> None:
        expect(self.heading(SCREENS[screen])).to_be_visible(timeout=SLOW)
        self.ready()

    def go(self, screen: str) -> None:
        """Move with the sidebar, which keeps the session."""
        self.show_sidebar()
        self.nav(screen).click()
        self.arrived(screen)

    def show_sidebar(self) -> None:
        """On a phone the links wait behind a menu button."""
        links, menu = self.nav("triage"), self.button("Menu")
        # Streamlit draws a button a moment after the text around it
        expect(menu.or_(links).filter(visible=True).first).to_be_visible(timeout=SLOW)
        if menu.is_visible():
            menu.click()
            self.ready()
        expect(links).to_be_in_viewport()

    def tab_to(self, target: Locator, limit: int = 60) -> None:
        """Press Tab until the target has the focus, like someone without a mouse."""
        for _ in range(limit):
            self.page.keyboard.press("Tab")
            if target.evaluate("e => e === document.activeElement || e.contains(document.activeElement)"):
                return
        raise AssertionError(f"{limit} presses of Tab did not reach {target}")

    # Parts of the screen

    def key(self, name: str) -> Locator:
        """A widget by the stable name listed at the top of ui/shell.py."""
        return self.page.locator(f".st-key-{name}")

    def button(self, name: str | re.Pattern[str]) -> Locator:
        return self.page.get_by_role("button", name=name, exact=isinstance(name, str))

    def heading(self, name: str) -> Locator:
        return self.page.get_by_role("heading", name=name, exact=True, level=1)

    @property
    def sidebar(self) -> Locator:
        return self.key("side")

    def nav(self, screen: str) -> Locator:
        return self.key(f"nav_{screen}").get_by_role("link")

    @property
    def main(self) -> Locator:
        return self.page.get_by_test_id("stMain")

    # Triage

    @property
    def description(self) -> Locator:
        return self.page.get_by_role("textbox", name="Work order description")

    def write(self, text: str) -> None:
        self.description.fill(text)

    def suggest(self) -> None:
        self.button("Suggest trade").click()
        self.ready()

    @property
    def result(self) -> Locator:
        return self.main.get_by_text(RESULT).first

    # Review queue

    def choose(self, name: str, option: str) -> None:
        """Pick an option in the select box with this stable name."""
        self.key(name).get_by_role("combobox").click()
        self.page.get_by_role("option", name=option, exact=True).click()
        self.ready()

    # Models

    def choose_target(self, name: str) -> None:
        box = self.key("model_task")
        box.get_by_role("radio", name=name).or_(box.get_by_role("button", name=name)).first.click()
        self.ready()

    def open_confusion_cell(self, true: str, predicted: str) -> None:
        self.key(f"cell_{true}_{predicted}").get_by_role("button").click()
        self.ready()

    def saved_reviews_button(self) -> Locator:
        """The export button for reviews. It is there but disabled while nothing is saved."""
        button = self.key("export_reviews").get_by_role("button")
        if not button.is_visible():
            self.key("export").get_by_role("button", name="Export", exact=True).click()
        expect(button).to_be_visible()
        return button

    def download(self, button: Locator) -> bytes:
        with self.page.expect_download(timeout=SLOW) as waiting:
            button.click()
        return waiting.value.path().read_bytes()
