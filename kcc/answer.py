"""Basic Q&A agent: python -m kcc.answer "your question"

It answers with the text of the closest section, so it needs no API key. With no
question it runs the whole test set.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .evaluate import PROBLEMS
from .ingest import Section, load_sections
from .search import SEARCHES


def answer(questions: list[str], sections: list[Section], backend: str = "spacy",
           search: str = "hybrid") -> list[Section]:
    """Return the closest section for each question."""
    scores = SEARCHES[search](questions, sections, backend)
    return [sections[i] for i in np.argmax(scores, axis=1)]


def score(questions: list[dict], answers: list[Section], truth: list[dict]) -> dict:
    """Mark each answer as correct, contradicted or off_topic.

    contradicted: the agent used the version that disagrees with the right one.
    off_topic: it picked a section about something else.
    """
    disagrees = {frozenset((t["a"], t["b"])) for t in truth if t["label"] in PROBLEMS}
    rows = []
    for q, section in zip(questions, answers, strict=True):
        if section.id in q["sections"]:
            result = "correct"
        elif any(frozenset((section.id, right)) in disagrees for right in q["sections"]):
            result = "contradicted"
        else:
            result = "off_topic"
        rows.append({"question": q["question"], "kind": q["kind"], "used": section.id, "result": result})
    totals = Counter(r["result"] for r in rows)
    by_kind = {}
    for r in rows:
        kind = by_kind.setdefault(r["kind"], {"questions": 0, "correct": 0})
        kind["questions"] += 1
        kind["correct"] += r["result"] == "correct"
    return {
        "questions": len(rows),
        "accuracy": totals["correct"] / len(rows) if rows else 0.0,
        "correct": totals["correct"], "contradicted": totals["contradicted"], "off_topic": totals["off_topic"],
        "by_kind": by_kind, "rows": rows,
    }


def main() -> None:
    p = argparse.ArgumentParser(prog="kcc.answer", description="Ask the documents a question.")
    p.add_argument("question", nargs="?", help="leave out to run the test set")
    p.add_argument("--docs", default="data/documents")
    p.add_argument("--questions", default="data/questions.json")
    p.add_argument("--truth", default="data/ground_truth.json")
    p.add_argument("--embed", choices=["spacy", "minilm", "tfidf"], default="spacy")
    p.add_argument("--search", choices=list(SEARCHES), default="hybrid")
    args = p.parse_args()

    sections = load_sections(args.docs)
    if args.question:
        s = answer([args.question], sections, args.embed, args.search)[0]
        print(f"{s.text}\n\nFrom: {s.doc_title}, {s.heading} ({s.source}, updated {s.updated})")
        return

    questions = json.loads(Path(args.questions).read_text("utf-8"))
    truth = json.loads(Path(args.truth).read_text("utf-8"))
    result = score(questions, answer([q["question"] for q in questions], sections, args.embed, args.search), truth)
    for r in result["rows"]:
        if r["result"] != "correct":
            print(f"{r['result']:<13}{r['question']}  ->  {r['used']}")
    print(f"\n{result['correct']} of {result['questions']} correct ({result['accuracy']:.0%}), "
          f"{result['contradicted']} contradicted, {result['off_topic']} off topic")
    for kind, k in result["by_kind"].items():
        print(f"  {kind:<14}{k['correct']} of {k['questions']} ({k['correct'] / k['questions']:.0%})")


if __name__ == "__main__":
    main()
