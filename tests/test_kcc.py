import json
from datetime import date
from types import SimpleNamespace

import pytest

from kcc.evaluate import evaluate
from kcc.ingest import Section, load_sections, parse_document
from kcc.judge import LLMJudge, RuleJudge, final_label, parse_reply
from kcc.match import find_pairs


def section(text, doc="a", updated=date(2026, 1, 1), heading="Rule"):
    return Section(f"{doc}#rule", doc, doc, "Drive", "Ops", updated, heading, text)


def test_corpus_matches_ground_truth():
    sections = {s.id: s for s in load_sections("data/documents")}
    truth = json.load(open("data/ground_truth.json"))
    assert len({s.doc_id for s in sections.values()}) == 30
    for t in truth:
        a, b = sections[t["a"]], sections[t["b"]]
        if t["label"] != "agree":
            assert final_label("contradict", a, b) == t["label"]


def test_missing_metadata_is_rejected():
    with pytest.raises(ValueError, match="owner"):
        parse_document("---\nid: x\ntitle: X\nsource: S\nupdated: 2026-01-01\n---\n\n## H\nText\n")


def test_pairs_never_come_from_the_same_document():
    pairs = find_pairs(load_sections("data/documents"), "tfidf")
    assert pairs and all(a.doc_id != b.doc_id for a, b, _ in pairs)


def test_rule_judge():
    judge = RuleJudge()
    old = section("Keep client files for five years.")
    assert judge(old, section("Keep client files for 7 years.", "b"))[0] == "contradict"
    assert judge(old, section("Client files: keep for 5 years.", "b"))[0] == "agree"
    assert judge(old, section("Label boxes before storage.", "b", heading="Boxes"))[0] == "unrelated"


def test_label_uses_dates():
    a = section("x", updated=date(2026, 1, 1))
    assert final_label("contradict", a, section("y", "b", date(2024, 1, 1))) == "outdated"
    assert final_label("contradict", a, section("y", "b", date(2025, 12, 1))) == "conflict"
    assert final_label("agree", a, section("y", "b", date(2024, 1, 1))) == "agree"


def test_llm_judge_with_fake_client():
    text = '```json\n{"verdict": "contradict", "reason": "5 vs 7 years"}\n```'
    reply = SimpleNamespace(content=[SimpleNamespace(type="thinking"), SimpleNamespace(type="text", text=text)])
    client = SimpleNamespace(messages=SimpleNamespace(create=lambda **kwargs: reply))
    assert LLMJudge(client)(section("x"), section("y", "b")) == ("contradict", "5 vs 7 years")
    with pytest.raises(ValueError):
        parse_reply('{"verdict": "maybe"}')


def test_evaluate():
    truth = [{"label": "conflict", "a": "1", "b": "2"}, {"label": "outdated", "a": "3", "b": "4"}]
    found = [{"label": "conflict", "a": {"id": "2"}, "b": {"id": "1"}},
             {"label": "conflict", "a": {"id": "5"}, "b": {"id": "6"}},
             {"label": "agree", "a": {"id": "3"}, "b": {"id": "4"}}]
    m = evaluate(found, truth)
    assert (m["precision"], m["recall"], m["matching_recall"]) == (0.5, 0.5, 1.0)
    assert m["missed"][0]["stage"] == "judging"
