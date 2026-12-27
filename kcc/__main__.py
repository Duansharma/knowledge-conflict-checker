"""Command line entry point: python -m kcc"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .evaluate import PROBLEMS, evaluate
from .ingest import load_sections
from .judge import LLMJudge, RuleJudge, final_label
from .match import find_pairs


def describe(s) -> dict:
    return {"id": s.id, "title": s.doc_title, "heading": s.heading, "source": s.source,
            "owner": s.owner, "updated": s.updated.isoformat(), "text": s.text}


def write_report(findings: list[dict], path: Path) -> None:
    problems = [f for f in findings if f["label"] in PROBLEMS]
    lines = ["# Conflict report", "", f"{len(problems)} problems found.", ""]
    for n, f in enumerate(problems, 1):
        lines += [f"## {n}. {f['label'].capitalize()}: {f['a']['heading']} / {f['b']['heading']}", ""]
        for side in sorted((f["a"], f["b"]), key=lambda s: s["updated"], reverse=True):
            lines += [f"**{side['title']}** ({side['source']}, {side['owner']}, updated {side['updated']})",
                      "", f"> {side['text']}", ""]
        lines += [f"Why it was flagged: {f['reason']}", ""]
    path.write_text("\n".join(lines), "utf-8")


def main() -> None:
    p = argparse.ArgumentParser(prog="kcc", description="Find conflicting and outdated documents.")
    p.add_argument("--docs", default="data/documents")
    p.add_argument("--truth", default="data/ground_truth.json", help="skipped if the file does not exist")
    p.add_argument("--out", default="output")
    p.add_argument("--embed", choices=["spacy", "minilm", "tfidf"], default="spacy")
    p.add_argument("--judge", choices=["rules", "llm"], default="rules")
    p.add_argument("--top-k", type=int, default=3)
    args = p.parse_args()

    sections = load_sections(args.docs)
    pairs = find_pairs(sections, args.embed, args.top_k)
    print(f"{len({s.doc_id for s in sections})} documents, {len(sections)} sections, {len(pairs)} pairs to judge")

    judge = LLMJudge() if args.judge == "llm" else RuleJudge()
    with ThreadPoolExecutor(4 if args.judge == "llm" else 1) as pool:
        verdicts = list(pool.map(lambda pair: judge(pair[0], pair[1]), pairs))
    findings = [{"label": final_label(verdict, a, b), "similarity": round(score, 3), "reason": reason,
                 "a": describe(a), "b": describe(b)}
                for (a, b, score), (verdict, reason) in zip(pairs, verdicts)]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "findings.json").write_text(json.dumps(findings, indent=2), "utf-8")
    write_report(findings, out / "report.md")

    if Path(args.truth).exists():
        m = evaluate(findings, json.loads(Path(args.truth).read_text("utf-8")))
        (out / "metrics.json").write_text(json.dumps(m, indent=2), "utf-8")
        print(f"Planted {m['planted']}, flagged {m['flagged']}, correct {m['correct']}")
        print(f"Precision {m['precision']:.0%}  Recall {m['recall']:.0%}  F1 {m['f1']:.0%}  "
              f"(matching found {m['matching_recall']:.0%} of planted pairs)")
        for miss in m["missed"]:
            print(f"  missed in {miss['stage']}: {' / '.join(miss['pair'])}")
        for pair in m["false_alarms"]:
            print(f"  false alarm: {' / '.join(pair)}")
    print(f"Report: {out / 'report.md'}")


if __name__ == "__main__":
    main()
