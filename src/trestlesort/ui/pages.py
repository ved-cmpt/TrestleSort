"""Empty screens. Each one fills in once a release bundle exists."""

from __future__ import annotations

from collections.abc import Callable

import streamlit as st

from trestlesort.ui.shell import SCREENS, WAITING, frame


def _screen(key: str) -> Callable[[], None]:
    def render() -> None:
        frame(key)
        with st.container(key=f"card_{key}"):
            st.write(WAITING)

    render.__name__ = key
    return render


RENDER = {key: _screen(key) for key in SCREENS}
