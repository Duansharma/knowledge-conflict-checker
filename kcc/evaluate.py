"""Score findings against the planted answers in ground_truth.json."""
PROBLEMS = ("conflict", "outdated")


def _ratio(top: int, bottom: int) -> float:
    return top / bottom if bottom else 0.0


def evaluate(findings: list[dict], truth: list[dict]) -> dict:
    expected = {frozenset((t["a"], t["b"])): t["label"] for t in truth}
    found = {frozenset((f["a"]["id"], f["b"]["id"])): f["label"] for f in findings}
    planted = {p for p, label in expected.items() if label in PROBLEMS}
    flagged = {p for p, label in found.items() if label in PROBLEMS}
    hits = planted & flagged
    precision, recall = _ratio(len(hits), len(flagged)), _ratio(len(hits), len(planted))
    return {
        "planted": len(planted), "flagged": len(flagged), "correct": len(hits),
        "precision": precision, "recall": recall,
        "f1": _ratio(2 * precision * recall, precision + recall),
        "matching_recall": _ratio(len(planted & found.keys()), len(planted)),
        "missed": [{"pair": sorted(p), "stage": "judging" if p in found else "matching"}
                   for p in sorted(planted - flagged, key=sorted)],
        "false_alarms": [sorted(p) for p in sorted(flagged - planted, key=sorted)],
    }
