from datetime import date
from types import SimpleNamespace

import pytest

from kcc.answer import answer, score
from kcc.ingest import Section
from kcc.search import SEARCHES


def section(id, heading, text):
    return Section(id, id, id, "Drive", "Ops", date(2026, 1, 1), heading, text)


@pytest.mark.parametrize("search", list(SEARCHES))
@pytest.mark.parametrize("backend", ["tfidf", "spacy"])
def test_agent_picks_the_closest_section(backend, search):
    sections = [section("a", "Client files", "Keep client files for seven years."),
                section("b", "Driver age", "Every driver must be at least 21 years old.")]
    used = answer(["What is the minimum driver age?", "How long are files kept?"], sections, backend, search)
    assert [s.id for s in used] == ["b", "a"]


def test_one_answer_does_not_depend_on_the_other_questions():
    sections = [section("a", "Client files", "Keep client files for seven years."),
                section("b", "Boxes", "Label boxes before storage.")]
    alone = answer(["How are boxes labelled?"], sections, "spacy")
    together = answer(["How are boxes labelled?", "Files?", "Years?"], sections, "spacy")
    assert alone[0] == together[0]


def test_score_separates_the_kinds_of_mistake():
    truth = [{"label": "outdated", "a": "new", "b": "old"}, {"label": "agree", "a": "new", "b": "same"}]
    question = {"question": "?", "kind": "contradiction", "sections": ["new"]}
    used = [SimpleNamespace(id=i) for i in ("new", "old", "same", "other")]
    result = score([question] * 4, used, truth)
    assert [r["result"] for r in result["rows"]] == ["correct", "contradicted", "off_topic", "off_topic"]
    assert result["accuracy"] == 0.25


def test_score_by_kind():
    questions = [{"question": "?", "kind": kind, "sections": ["a"]} for kind in ("ordinary", "ordinary", "agreement")]
    used = [SimpleNamespace(id=i) for i in ("a", "b", "a")]
    assert score(questions, used, [])["by_kind"] == {
        "ordinary": {"questions": 2, "correct": 1}, "agreement": {"questions": 1, "correct": 1}}
