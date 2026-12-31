from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[2] / "app.py")


def test_landing_opens_without_errors_and_reaches_triage():
    app = AppTest.from_file(APP, default_timeout=20).run()
    assert not app.exception
    app.button(key="try_order").click().run()
    assert not app.exception
    assert app.title[0].value == "Triage"
