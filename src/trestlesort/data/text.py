"""Text helpers shared by the generator, the checks and the summaries."""

from __future__ import annotations

import re
import unicodedata


def normalise(text: str) -> str:
    """Lower case, one space between words, no punctuation. Used to compare texts."""
    text = unicodedata.normalize("NFKC", text).lower()
    return " ".join(re.sub(r"[^\w\s]", " ", text).split())


def shingles(text: str, size: int) -> set[str]:
    """Every run of ``size`` characters in the normalised text."""
    text = normalise(text)
    return {text[i : i + size] for i in range(max(1, len(text) - size + 1))}


def upper_first(text: str) -> str:
    return text[:1].upper() + text[1:]


def lower_first(text: str) -> str:
    """Keeps short forms such as "LED" as they are."""
    return text if text[1:2].isupper() else text[:1].lower() + text[1:]
