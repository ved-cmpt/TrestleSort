"""The one text routine shared by training and inference."""

from __future__ import annotations

import sys
import unicodedata
from functools import lru_cache

# NFKC keeps typographic quotes and hyphens. Without this, "don’t" would lose its "t".
_PLAIN = str.maketrans({"’": "'", "‘": "'", "ʼ": "'", "‐": "-"})


@lru_cache(maxsize=4)
def _tokenizer(pattern: str):
    # Importing NLTK also imports scikit-learn when it is installed, for a wrapper that is
    # not used here. Hiding it keeps start-up light and equal with and without that package.
    hidden = "sklearn" not in sys.modules
    if hidden:
        sys.modules["sklearn"] = None  # type: ignore[assignment]
    try:
        from nltk.tokenize import RegexpTokenizer
    finally:
        if hidden:
            sys.modules.pop("sklearn", None)
    return RegexpTokenizer(pattern)


def normalise(text: str) -> str:
    """NFKC, plain quotes and hyphens, lowercase, single spaces. Nothing else is removed."""
    return " ".join(unicodedata.normalize("NFKC", text).translate(_PLAIN).lower().split())


def tokenise(text: str, pattern: str) -> list[str]:
    """Tokens in order. Negations, numbers and short forms such as "ahu-3" stay whole."""
    return _tokenizer(pattern).tokenize(normalise(text))
