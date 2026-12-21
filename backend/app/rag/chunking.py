"""Heading-aware chunking for the RAG document collection.

Strategy (matches docs/algorithm_contest_recommendation_plan.md section 4.3):
  * split along markdown headings first (## and ###),
  * keep chunks between 600 and 1,000 characters where possible,
  * use a 150-character overlap for chunks that must be windowed,
  * drop meaningless fragments shorter than 100 characters (after merging
    very short sections into their neighbour),
  * retain source_title, source_url, section, license and author metadata.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

CHUNK_SIZE = 1000
TARGET_SIZE = 900
OVERLAP = 150
MIN_CHUNK = 100


@dataclass
class Section:
    title: str
    body: str
    level: int = 2


def split_markdown_sections(text: str, doc_title: str) -> list[Section]:
    """Split markdown text on level-2/3 headings. Fenced code blocks are respected."""
    sections: list[Section] = []
    current_h2 = ""
    current_h3 = ""
    current_title = doc_title
    current_lines: list[str] = []
    in_fence = False
    level = 2

    def flush() -> None:
        body = "\n".join(current_lines).strip()
        if body:
            sections.append(Section(title=current_title or doc_title, body=body, level=level))

    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            current_lines.append(line)
            continue
        if not in_fence and re.match(r"^#{2,3}\s+", stripped):
            flush()
            heading = re.sub(r"^#{2,3}\s+", "", stripped).strip()
            if stripped.startswith("###"):
                current_h3 = heading
                current_title = f"{current_h2} / {heading}" if current_h2 else heading
                level = 3
            else:
                current_h2 = heading
                current_h3 = ""
                current_title = heading
                level = 2
            current_lines = []
        else:
            current_lines.append(line)
    flush()

    # merge very short sections into the following section so that no meaningless
    # fragments survive, while preserving the original section label of the next.
    merged: list[Section] = []
    pending = ""
    for sec in sections:
        body = sec.body
        if pending:
            body = pending + "\n\n" + body
            pending = ""
        if len(body) < MIN_CHUNK:
            # merge short fragment into next section (or previous if this is last)
            if merged:
                merged[-1].body = merged[-1].body + "\n\n" + body
            else:
                pending = body
            continue
        merged.append(Section(title=sec.title, body=body, level=sec.level))
    if pending:
        if merged:
            merged[-1].body = merged[-1].body + "\n\n" + pending
        else:
            merged.append(Section(title=doc_title, body=pending, level=2))
    return merged


def _split_long_text(text: str, target: int, overlap: int) -> list[str]:
    """Window a long paragraph/section on sentence or word boundaries with overlap."""
    units = re.split(r"(?<=[.!?])\s+|\n{2,}", text)
    units = [u.strip() for u in units if u and u.strip()]
    # if a single unit is longer than target, hard-split it on whitespace
    expanded: list[str] = []
    for unit in units:
        if len(unit) <= target:
            expanded.append(unit)
        else:
            words = unit.split()
            buf = ""
            for w in words:
                if buf and len(buf) + 1 + len(w) > target:
                    expanded.append(buf)
                    buf = w
                else:
                    buf = f"{buf} {w}".strip()
            if buf:
                expanded.append(buf)
    chunks: list[str] = []
    current = ""
    for unit in expanded:
        candidate = f"{current} {unit}".strip() if current else unit
        if len(candidate) <= target or not current:
            current = candidate
        else:
            chunks.append(current)
            # start next chunk with overlap tail of the previous chunk
            tail = current[-overlap:] if overlap > 0 else ""
            cut = tail.find(" ")
            if cut != -1 and cut < len(tail) - 20:
                tail = tail[cut + 1:]
            tail = tail.strip()
            # avoid starting in the middle of a word when possible
            current = f"{tail} {unit}".strip() if tail else unit
    if current:
        chunks.append(current)
    return chunks


def chunk_document(doc: dict) -> list[dict]:
    """Chunk a single processed document into RAG passages.

    doc keys: doc_id, title, slug, source_name, source_url, license, author,
              tags, source_type, text (markdown without front matter), retrieved.
    """
    meta = {k: doc.get(k) for k in (
        "doc_id", "slug", "title", "source_name", "source_url", "license",
        "author", "tags", "source_type", "retrieved",
    )}
    sections = split_markdown_sections(doc["text"], doc["title"])
    chunks: list[dict] = []
    idx = 0
    for sec in sections:
        heading_prefix = f"{sec.title.strip()}\n\n"
        body = sec.body.strip()
        if len(heading_prefix) + len(body) <= CHUNK_SIZE:
            windows = [body]
        else:
            windows = _split_long_text(body, TARGET_SIZE - len(heading_prefix), OVERLAP)
        for w in windows:
            text = (heading_prefix + w).strip()
            if len(text) < MIN_CHUNK:
                continue
            idx += 1
            chunks.append({
                "chunk_id": f"{doc['slug']}-{idx:03d}",
                **meta,
                "section": sec.title,
                "text": text,
                "char_count": len(text),
                "chunk_index": idx - 1,
            })
    return chunks
