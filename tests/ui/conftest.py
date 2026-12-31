from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[2] / "app.py")
MENU = {"triage": "Triage", "queue": "Review queue", "data": "Data", "models": "Models", "method": "Method"}


class Site:
    """One visitor. Opens the app and reads what is on the screen."""

    def __init__(self):
        self.at = AppTest.from_file(APP, default_timeout=30).run()
        self.check()

    def check(self):
        assert not self.at.exception, [e.message for e in self.at.exception]
        return self

    def open(self, screen):
        # Page links cannot be clicked in this test tool, so ask for the page directly.
        self.at._page_hash = self.at.session_state["pages"][screen]._script_hash
        self.at.run()
        assert self.at.title[0].value == MENU[screen]
        return self.check()

    def click(self, key):
        self.at.button(key=key).click().run()
        return self.check()

    def choose(self, key, value):
        self.at.selectbox(key=key).set_value(value).run()
        return self.check()

    def label(self, trade="civil", issue="repair", order="routine", comment=""):
        for key, value in (("review_trade", trade), ("review_issue", issue), ("review_priority", order)):
            self.at.selectbox(key=key).set_value(value)
        if comment:
            self.at.text_area(key="review_comment").set_value(comment)
        self.at.run()
        return self.check()

    def has_button(self, key):
        return any(b.key == key for b in self.at.button)

    @property
    def state(self):
        return self.at.session_state

    @property
    def html(self):
        return "\n".join([h.value for h in self.at.markdown] + [h.value for h in self.at.get("html")])


@pytest.fixture(autouse=True)
def fresh_cache():
    st.cache_resource.clear()
    yield
    st.cache_resource.clear()


@pytest.fixture
def bundle(fixture_bundle, monkeypatch):
    monkeypatch.setenv("TRESTLESORT_RELEASE", str(fixture_bundle))
    monkeypatch.setenv("TRESTLESORT_ALLOW_FIXTURE", "1")
    return fixture_bundle


@pytest.fixture
def site(bundle):
    return Site()
