#!/usr/bin/env python
"""Clean the downloaded documents and build the RAG chunk corpus.

Steps
  1. Parse the cached CP-Algorithms HTML pages (strip navigation, footer, scripts,
     retain headings, paragraphs, lists, tables and code blocks).
  2. Load the curated markdown documents (with YAML-like front matter).
  3. Chunk every document with backend/app/rag/chunking.py and write
     data/processed/chunks.jsonl plus data/processed/documents_index.json and
     cleaned markdown copies under data/documents/processed/.

Usage:
    python scripts/prepare_documents.py
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

from bs4 import BeautifulSoup, Tag

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app.rag.chunking import chunk_document  # noqa: E402

RAW_CP = ROOT / "data" / "documents" / "raw" / "cp-algorithms"
CURATED_DIR = ROOT / "data" / "documents" / "curated"
PROCESSED_DIR = ROOT / "data" / "documents" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR = ROOT / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SKIP_TAGS = {"script", "style", "nav", "footer", "noscript", "svg", "button", "form"}
BLOCK_TAGS = {"h1", "h2", "h3", "h4", "p", "li", "pre", "tr"}


def clean_inline(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\u00b6", " ").replace("\xa0", " ")).strip()


def html_to_markdown(article: Tag) -> str:
    lines: list[str] = []

    def walk(node: Tag) -> None:
        for child in node.children:
            if not isinstance(child, Tag):
                continue
            name = child.name.lower()
            classes = child.get("class") or []
            if name in SKIP_TAGS or any(c in ("headerlink", "MathJax_Preview") for c in classes):
                if name == "span" and "MathJax_Preview" in classes:
                    continue
                continue
            if name in ("h1", "h2", "h3", "h4"):
                text = clean_inline(child.get_text(" ", strip=True))
                if not text or text.lower().startswith("last update"):
                    continue
                hashes = "#" * int(name[1])
                lines.append(f"\n{hashes} {text}\n")
            elif name == "pre":
                code = child.get_text()
                code = re.sub(r"\n{3,}", "\n\n", code).strip()
                if code:
                    lines.append(f"\n```\n{code}\n```\n")
            elif name in ("p", "li"):
                text = clean_inline(child.get_text(" ", strip=True))
                if text:
                    if name == "li":
                        lines.append(f"- {text}")
                    else:
                        lines.append(text)
                # li may contain nested code blocks / lists
                for sub in child.find_all(["pre", "ul", "ol"], recursive=False):
                    if isinstance(sub, Tag):
                        walk(sub) if sub.name != "pre" else lines.append(
                            "\n```\n" + sub.get_text().strip() + "\n```\n"
                        )
            elif name == "tr":
                cells = [clean_inline(c.get_text(" ", strip=True)) for c in child.find_all(["th", "td"])]
                if any(cells):
                    lines.append("| " + " | ".join(cells) + " |")
            elif name in ("table", "thead", "tbody", "ul", "ol", "div", "section", "article", "blockquote", "span"):
                if name == "span":
                    continue
                walk(child)
            else:
                walk(child)

    walk(article)
    text = "\n".join(lines)
    # remove boilerplate lines
    text = re.sub(r"^Last update:.*$", "", text, flags=re.M)
    text = re.sub(r"^Created:.*$", "", text, flags=re.M)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def parse_front_matter(text: str) -> tuple[dict, str]:
    if not text.startswith("---"):
        return {}, text
    parts = text.split("---", 2)
    if len(parts) < 3:
        return {}, text
    meta: dict[str, str] = {}
    for line in parts[1].splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            meta[key.strip()] = value.strip()
    return meta, parts[2].strip()


def process_cp_algorithms() -> list[dict]:
    manifest = json.loads((RAW_CP / "manifest.json").read_text(encoding="utf-8"))
    docs: list[dict] = []
    for item in manifest:
        soup = BeautifulSoup((RAW_CP / item["html_file"]).read_text(encoding="utf-8"), "html.parser")
        title_tag = soup.find("h1")
        title = clean_inline(title_tag.get_text(" ", strip=True)).replace("\u00b6", "").strip() if title_tag else item["slug"]
        if not title and soup.title:
            title = soup.title.get_text(strip=True)
        article = soup.find("article")
        if article is None:
            raise RuntimeError(f"no article found in {item['slug']}")
        text = html_to_markdown(article)
        # Skip the first heading line (page title) since it becomes document metadata
        text = re.sub(r"^#\s+.*?\n", "", text, count=1).strip()
        docs.append({
            "doc_id": f"cpa-{item['slug']}",
            "slug": f"cpa-{item['slug']}",
            "title": f"CP-Algorithms: {title}",
            "source_name": "CP-Algorithms",
            "source_url": item["url"],
            "source_urls": [item["url"]],
            "license": item["license"],
            "author": item["author"],
            "tags": item["tags"],
            "source_type": "external_reference",
            "retrieved": item["retrieved"],
            "text": text,
        })
    return docs


def process_curated() -> list[dict]:
    docs: list[dict] = []
    for path in sorted(CURATED_DIR.glob("*.md")):
        meta, body = parse_front_matter(path.read_text(encoding="utf-8"))
        urls = [u.strip() for u in meta.get("source_urls", meta.get("source_url", "")).split(",") if u.strip()]
        tags = [t.strip() for t in meta.get("tags", "").split(",") if t.strip()]
        docs.append({
            "doc_id": f"cur-{meta.get('slug', path.stem)}",
            "slug": f"cur-{meta.get('slug', path.stem)}",
            "title": meta.get("title", path.stem),
            "source_name": meta.get("source", "Curated"),
            "source_url": urls[0] if urls else "",
            "source_urls": urls,
            "license": meta.get("license", "CC BY 4.0"),
            "author": meta.get("author", "SWE402 Project Author"),
            "tags": tags,
            "source_type": "curated_guide",
            "retrieved": "2026-12-21",
            "text": body,
        })
    return docs


def main() -> None:
    docs = process_cp_algorithms() + process_curated()
    all_chunks: list[dict] = []
    index = []
    for doc in docs:
        (PROCESSED_DIR / f"{doc['slug']}.md").write_text(
            f"# {doc['title']}\n\nSource: {doc['source_url']}\nLicense: {doc['license']}\nAuthor: {doc['author']}\n\n{doc['text']}\n",
            encoding="utf-8",
        )
        chunks = chunk_document(doc)
        all_chunks.extend(chunks)
        index.append({
            "doc_id": doc["doc_id"], "slug": doc["slug"], "title": doc["title"],
            "source_name": doc["source_name"], "source_url": doc["source_url"],
            "source_urls": doc["source_urls"], "license": doc["license"], "author": doc["author"],
            "tags": doc["tags"], "source_type": doc["source_type"],
            "chars": len(doc["text"]), "chunks": len(chunks),
            "mean_chunk_chars": round(sum(c["char_count"] for c in chunks) / max(1, len(chunks)), 1),
        })

    with (OUT_DIR / "chunks.jsonl").open("w", encoding="utf-8") as fh:
        for chunk in all_chunks:
            fh.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    (OUT_DIR / "documents_index.json").write_text(json.dumps(index, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "documents_full.json").write_text(json.dumps(docs, ensure_ascii=False), encoding="utf-8")

    sizes = [c["char_count"] for c in all_chunks]
    print(f"documents: {len(docs)}  chunks: {len(all_chunks)}")
    print(f"chunk chars: min={min(sizes)} median={sorted(sizes)[len(sizes)//2]} mean={sum(sizes)/len(sizes):.1f} max={max(sizes)}")
    print("chunks per source type:", dict(Counter(c["source_type"] for c in all_chunks)))
    print("chunks per doc (top 5 largest):", sorted(((i["chunks"], i["slug"]) for i in index), reverse=True)[:5])


if __name__ == "__main__":
    main()
