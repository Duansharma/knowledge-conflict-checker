from datetime import date

import numpy as np
import pytest

from kcc.ingest import Section
from kcc.search import combine, hybrid_scores, keyword_scores, stem, tokenize, vector_scores


def section(id, title, heading, text):
    return Section(id, id, title, "Drive", "Ops", date(2026, 1, 1), heading, text)


SECTIONS = [
    section("files", "Records Policy", "Client files", "Keep client files for seven years."),
    section("renewal", "Renewal Process", "Starting", "Start 120 days before the policy expires."),
    section("boxes", "Records Guide", "Offsite boxes", "Label each box for storage."),
]


@pytest.mark.parametrize("words", [("renew", "renewal", "renewing"), ("driver", "drivers", "driving"),
                                   ("policy", "policies"), ("file", "files")])
def test_related_words_share_a_stem(words):
    assert len({stem(w) for w in words}) == 1


def test_tokenize_drops_filler_and_joins_numbers():
    assert tokenize("What is the $10,000 limit?") == ["10000", "limit"]


@pytest.mark.parametrize("question,best", [("How long do we keep a file?", 0), ("When do I renew?", 1),
                                           ("How do I label boxes?", 2)])
def test_keyword_search_finds_the_section(question, best):
    assert keyword_scores([question], SECTIONS)[0].argmax() == best


def test_no_shared_words_scores_zero():
    assert not keyword_scores(["Banana?"], SECTIONS).any()


def test_vector_search_matches_meaning_and_uses_the_title():
    sections = [section("roof", "Property Manual", "Age", "Inspect it after 20 years."),
                section("car", "Automobile Guide", "Age", "Must be at least 21 years old.")]
    question = "How old must a truck driver be?"  # shares no useful word with "Automobile Guide"
    scores = vector_scores([question], sections)
    assert scores.shape == (1, 2) and scores[0].argmax() == 1


def test_combine_gives_each_search_an_equal_say():
    keywords, vectors = np.array([[10.0, 8.0, 0.0]]), np.array([[0.1, 0.5, 0.2]])
    assert combine(keywords, vectors)[0] == pytest.approx([0.6, 0.9, 0.2])


def test_combine_ignores_a_search_that_found_nothing():
    assert combine(np.zeros((1, 2)), np.array([[0.1, 0.4]]))[0].argmax() == 1


def test_hybrid_search_finds_the_section():
    assert hybrid_scores(["How long do we keep a file?"], SECTIONS)[0].argmax() == 0
