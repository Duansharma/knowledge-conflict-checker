"""Score the agent before and after conflicts are resolved: python -m kcc.compare"""
import argparse
import json
from pathlib import Path

from .answer import answer, score
from .decisions import KEEP_BOTH, load_decisions, pair_key, usable_sections
from .evaluate import PROBLEMS
from .ingest import Section, load_sections
from .search import SEARCHES


def simulate_owner(pairs: list[tuple[str, str]], sections: list[Section], truth: list[dict]) -> dict[str, dict]:
    """Decide each pair as a careful owner would.

    Real contradictions keep the newer version. False alarms keep both.
    """
    updated = {s.id: s.updated for s in sections}
    real = {pair_key(t["a"], t["b"]) for t in truth if t["label"] in PROBLEMS}
    return {pair_key(a, b): {"a": a, "b": b,
                             "keep": max((a, b), key=updated.get) if pair_key(a, b) in real else KEEP_BOTH}
            for a, b in pairs}


def main() -> None:
    p = argparse.ArgumentParser(prog="kcc.compare", description="Measure what resolving conflicts changes.")
    p.add_argument("--docs", default="data/documents")
    p.add_argument("--findings", default="output/findings.json")
    p.add_argument("--questions", default="data/questions.json")
    p.add_argument("--truth", default="data/ground_truth.json")
    p.add_argument("--decisions", help="use saved review choices instead of the simulated owner")
    p.add_argument("--out", default="output/comparison.json")
    p.add_argument("--embed", choices=["spacy", "minilm", "tfidf"], default="spacy")
    p.add_argument("--search", choices=list(SEARCHES), default="hybrid")
    args = p.parse_args()
    for path in filter(None, (args.findings, args.decisions)):
        if not Path(path).exists():
            p.error(f"{path} not found. Run python -m kcc first, then review if you use --decisions.")

    sections = load_sections(args.docs)
    questions, truth, findings = (json.loads(Path(f).read_text("utf-8"))
                                  for f in (args.questions, args.truth, args.findings))
    flagged = [(f["a"]["id"], f["b"]["id"]) for f in findings if f["label"] in PROBLEMS]
    planted = [(t["a"], t["b"]) for t in truth if t["label"] in PROBLEMS]
    decided = load_decisions(args.decisions) if args.decisions else simulate_owner(flagged, sections, truth)

    results = {}
    for name, decisions in {"Before": {}, "After": decided,
                            "If every conflict were found": simulate_owner(planted, sections, truth)}.items():
        usable = usable_sections(sections, decisions)
        results[name] = {"sections": len(usable), **score(
            questions, answer([q["question"] for q in questions], usable, args.embed, args.search), truth)}

    print(f"{'':<30}{'Correct':>9}{'Contradicted':>14}{'Off topic':>11}{'Accuracy':>10}")
    for name, r in results.items():
        print(f"{name:<30}{r['correct']:>9}{r['contradicted']:>14}{r['off_topic']:>11}{r['accuracy']:>10.0%}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), "utf-8")


if __name__ == "__main__":
    main()
