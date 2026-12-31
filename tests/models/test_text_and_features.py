import numpy as np
import pytest

from trestlesort import contracts as c
from trestlesort.models.features import Features, count_terms
from trestlesort.models.text import normalise, tokenise
from trestlesort.models.training import Corpus

PATTERN = c.load_config()["features"]["token_pattern"]


def words(text):
    return tokenise(text, PATTERN)


def test_normalising_folds_case_width_quotes_and_spaces():
    assert normalise("  Ｆａｎ\u00a0BELT\t\nDon’t  ") == "fan belt don't"


def test_negations_numbers_and_short_forms_are_kept():
    assert words("Do NOT touch AHU-3; don't use the 2.5 in. w/c valve") == ["do", "not", "touch", "ahu-3", "don't", "use", "the", "2.5", "in", "w/c", "valve"]


@pytest.mark.parametrize("text", ["", "   ", "!!! ... ---", "\x00\x07\x1b", "🙂🚧", "\ud800"])
def test_text_without_words_has_no_tokens(text):
    assert words(text) == []


def test_character_terms_run_across_words():
    counts = count_terms(["fan", "belt"], "char", (3, 3))
    assert counts["n b"] == 1 and counts[" fa"] == 1 and counts["lt "] == 1
    assert count_terms([], "char", (3, 5)) == {}


@pytest.mark.parametrize("kind", ["word", "char"])
def test_features_agree_with_scikit_learn(kind):
    from sklearn.feature_extraction.text import TfidfVectorizer

    texts = ["swap the worn fan belt", "the fan fan fan belt is worn", "patch the door frame", "the door frame and the fan"]
    settings = {**c.load_config()["features"], kind: {"ngram_range": [1, 2] if kind == "word" else [3, 5], "min_df": 2, "max_features": 5000, "sublinear_tf": True}}
    corpus = Corpus.from_texts(texts, settings)
    features = corpus.fit(kind, range(4))
    if kind == "word":
        theirs = TfidfVectorizer(token_pattern=r"\S+", ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        made = theirs.fit_transform(texts)
    else:
        theirs = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2, sublinear_tf=True)
        made = theirs.fit_transform([f" {t} " for t in texts])
    assert list(features.vocabulary) == list(theirs.get_feature_names_out())
    np.testing.assert_allclose(corpus.matrix(features, range(4)).toarray(), made.toarray(), atol=1e-12)


def test_vocabulary_comes_only_from_the_rows_given():
    corpus = Corpus.from_texts(["fan belt", "fan belt", "secret valve", "secret valve"], c.load_config()["features"])
    for kind in ("word", "char"):
        assert not any("secr" in t for t in corpus.fit(kind, [0, 1]).vocabulary)
    row = corpus.matrix(corpus.fit("word", [0, 1]), [2])
    assert row.nnz == 0


def test_vocabulary_cut_prefers_common_terms_then_the_alphabet():
    settings = {"ngram_range": [1, 1], "min_df": 1, "max_features": 2, "sublinear_tf": True}
    counts = [count_terms(t.split(), "word", (1, 1)) for t in ("b c a", "c")]
    assert list(Features.fit(counts, "word", settings).vocabulary) == ["a", "c"]
    with pytest.raises(ValueError, match="No word term"):
        Features.fit(counts, "word", {**settings, "min_df": 3})
