import json
from collections import Counter

from kcc.ingest import load_sections

QUESTIONS = json.load(open("data/questions.json"))
TRUTH = json.load(open("data/ground_truth.json"))
SECTIONS = {s.id: s for s in load_sections("data/documents")}


def test_fifty_unique_questions_with_answers():
    assert len({q["question"] for q in QUESTIONS}) == len(QUESTIONS) == 50
    assert all(q["answer"] and q["sections"] for q in QUESTIONS)
    assert Counter(q["kind"] for q in QUESTIONS) == {"contradiction": 26, "agreement": 8, "ordinary": 16}


def test_every_section_exists():
    assert {s for q in QUESTIONS for s in q["sections"]} <= SECTIONS.keys()


def test_sections_fit_the_planted_pairs():
    """Two questions per contradiction, answered by the newer version only."""
    problems = [(t["a"], t["b"]) for t in TRUTH if t["label"] != "agree"]
    newest = [max(pair, key=lambda s: SECTIONS[s].updated) for pair in problems]
    asked = [q["sections"] for q in QUESTIONS if q["kind"] == "contradiction"]
    assert Counter(s for ids in asked for s in ids) == {s: 2 for s in newest}

    agreements = {frozenset((t["a"], t["b"])) for t in TRUTH if t["label"] == "agree"}
    assert {frozenset(q["sections"]) for q in QUESTIONS if q["kind"] == "agreement"} == agreements

    planted = {s for t in TRUTH for s in (t["a"], t["b"])}
    assert not planted & {s for q in QUESTIONS if q["kind"] == "ordinary" for s in q["sections"]}


def test_holdout_questions_are_new_and_valid():
    holdout = json.load(open("data/questions_holdout.json"))
    questions = {q["question"] for q in holdout}
    assert len(questions) == len(holdout) == 13
    assert not questions & {q["question"] for q in QUESTIONS}
    assert {s for q in holdout for s in q["sections"]} <= SECTIONS.keys()
    rejected = {min((t["a"], t["b"]), key=lambda s: SECTIONS[s].updated)
                for t in TRUTH if t["label"] != "agree"}
    assert not rejected & {s for q in holdout for s in q["sections"]}
