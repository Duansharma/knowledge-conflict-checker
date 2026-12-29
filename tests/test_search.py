from datetime import date

import pytest

from kcc.ingest import Section
from kcc.search import keyword_scores, stem, tokenize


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
