"""Read markdown documents and split them into sections with metadata."""
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import yaml

REQUIRED = ("id", "title", "source", "owner", "updated")


@dataclass(frozen=True)
class Section:
    id: str  # "<document id>#<heading slug>"
    doc_id: str
    doc_title: str
    source: str
    owner: str
    updated: date
    heading: str
    text: str


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def parse_document(raw: str, name: str = "document") -> list[Section]:
    match = re.match(r"---\n(.*?)\n---\n(.*)", raw, re.S)
    if not match:
        raise ValueError(f"{name}: missing metadata block")
    meta = yaml.safe_load(match.group(1))
    missing = [key for key in REQUIRED if not meta.get(key)]
    if missing:
        raise ValueError(f"{name}: missing metadata: {', '.join(missing)}")
    if not isinstance(meta["updated"], date):
        raise ValueError(f"{name}: 'updated' must look like 2026-01-31")

    sections = []
    for block in re.split(r"^## ", match.group(2), flags=re.M)[1:]:
        heading, _, body = block.partition("\n")
        sections.append(Section(
            id=f"{meta['id']}#{slugify(heading)}",
            doc_id=meta["id"], doc_title=meta["title"], source=meta["source"],
            owner=meta["owner"], updated=meta["updated"],
            heading=heading.strip(), text=" ".join(body.split()),
        ))
    return sections


def load_sections(folder: str | Path) -> list[Section]:
    paths = sorted(Path(folder).glob("*.md"))
    if not paths:
        raise FileNotFoundError(f"No .md files in {folder}")
    sections = [s for p in paths for s in parse_document(p.read_text("utf-8"), p.name)]
    ids = [s.id for s in sections]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise ValueError(f"Duplicate section ids: {duplicates}")
    return sections
