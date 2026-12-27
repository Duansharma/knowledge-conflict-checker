"""Store which version of a conflicting rule the document owner chose to keep."""
import json
from datetime import datetime, timezone
from pathlib import Path

KEEP_BOTH = "both"


def pair_key(a: str, b: str) -> str:
    """The same key whichever way round the pair is given."""
    return " | ".join(sorted((a, b)))


def load_decisions(path: str | Path) -> dict[str, dict]:
    path = Path(path)
    return json.loads(path.read_text("utf-8")) if path.exists() else {}


def record_decision(path: str | Path, a: str, b: str, keep: str, reviewer: str) -> dict:
    """Save a choice. Deciding the same pair again replaces the earlier choice."""
    if keep not in (a, b, KEEP_BOTH):
        raise ValueError(f"keep must be {a!r}, {b!r} or {KEEP_BOTH!r}, not {keep!r}")
    if not reviewer.strip():
        raise ValueError("A reviewer name is required")
    decisions = load_decisions(path)
    decision = {
        "a": a, "b": b, "keep": keep, "reviewer": reviewer.strip(),
        "decided_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    decisions[pair_key(a, b)] = decision
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(decisions, indent=2), "utf-8")
    return decision


def usable_sections(sections: list, decisions: dict[str, dict]) -> list:
    """Return the sections an agent may answer from, without the rejected versions.

    If the version that was kept no longer exists, the other one stays, so a
    deleted document never leaves a topic with no answer at all.
    """
    present = {s.id for s in sections}
    rejected = set()
    for d in decisions.values():
        if d["keep"] != KEEP_BOTH and d["keep"] in present:
            rejected.add(d["b"] if d["keep"] == d["a"] else d["a"])
    return [s for s in sections if s.id not in rejected]
