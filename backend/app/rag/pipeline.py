"""Retrieval-Augmented Generation pipeline: retrieve -> boost -> generate with citations."""
from __future__ import annotations

import logging
import re
import time
from typing import Any

from backend.app.agent.llm import GeminiClient, get_llm
from backend.app.config import get_settings
from backend.app.model.features import canonical_tag
from backend.app.rag.embeddings import Embedder, get_embedder
from backend.app.rag.prompts import ABSTAIN_ANSWER, RAG_SYSTEM_INSTRUCTION, build_rag_user_prompt
from backend.app.rag.vector_store import VectorStore, get_vector_store

logger = logging.getLogger(__name__)

STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "of", "to", "in", "on", "for", "and", "or",
    "what", "which", "how", "why", "when", "should", "can", "does", "do", "with", "about",
    "be", "by", "as", "at", "from", "that", "this", "it", "its", "i", "my", "me", "we",
    "common", "typically", "usually", "use", "used", "using",
}


def _terms(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2 and w not in STOPWORDS]


class RAGPipeline:
    def __init__(self, embedder: Embedder | None = None, store: VectorStore | None = None,
                 llm: GeminiClient | None = None) -> None:
        self.settings = get_settings()
        self._embedder = embedder
        self._store = store
        self._llm = llm
        self._llm_initialised = llm is not None

    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = get_embedder()
        return self._embedder

    @property
    def store(self) -> VectorStore:
        if self._store is None:
            self._store = get_vector_store()
        return self._store

    @property
    def llm(self) -> GeminiClient | None:
        if not self._llm_initialised:
            self._llm = get_llm()
            self._llm_initialised = True
        return self._llm

    # ------------------------------------------------------------------ retrieval
    def retrieve(self, question: str, top_k: int | None = None, tag: str | None = None) -> list[dict[str, Any]]:
        top_k = int(top_k or self.settings.rag_top_k)
        top_k = max(1, min(top_k, 10))
        vector = self.embedder.embed_query(question)
        pool = self.store.search(vector, limit=max(top_k * 4, 20))
        if not pool:
            return []
        canon = canonical_tag(tag) if tag else None
        q_terms = set(_terms(question))
        for item in pool:
            payload = item["payload"]
            cosine = float(item["score"])
            adjusted = cosine
            if canon:
                chunk_tags = [str(t).lower() for t in payload.get("tags", [])]
                if canon in chunk_tags:
                    adjusted += 0.06
                text_lower = (payload.get("text", "") + " " + payload.get("section", "")).lower()
                if canon in text_lower or tag.lower() in text_lower:
                    adjusted += 0.05
            # light lexical-overlap boost (favours passages containing query terms)
            if q_terms:
                text_lower = payload.get("text", "").lower()
                overlap = sum(1 for term in q_terms if term in text_lower)
                adjusted += 0.012 * min(overlap, 6)
            item["cosine"] = cosine
            item["adjusted"] = adjusted
        pool.sort(key=lambda x: x["adjusted"], reverse=True)
        results: list[dict[str, Any]] = []
        for item in pool:
            if item["cosine"] < self.settings.rag_min_score:
                continue
            payload = item["payload"]
            results.append({
                "chunk_id": payload.get("chunk_id"),
                "title": payload.get("title"),
                "section": payload.get("section"),
                "source_url": payload.get("source_url"),
                "license": payload.get("license"),
                "tags": payload.get("tags", []),
                "score": round(float(item["cosine"]), 4),
                "text": payload.get("text", ""),
            })
            if len(results) >= top_k:
                break
        return results

    # ------------------------------------------------------------------ generation
    def _citations(self, retrieved: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [{
            "index": i, "chunk_id": r["chunk_id"], "title": r["title"], "section": r["section"],
            "source_url": r["source_url"], "license": r.get("license"), "score": r["score"],
        } for i, r in enumerate(retrieved, start=1)]

    def _offline_answer(self, question: str, retrieved: list[dict[str, Any]]) -> str:
        q_terms = set(_terms(question))
        bullets: list[str] = []
        for i, r in enumerate(retrieved[:3], start=1):
            body = r["text"].split("\n", 1)[1].strip() if "\n" in r["text"] else r["text"]
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", body) if len(s.strip()) > 40]
            scored = sorted(
                enumerate(sentences),
                key=lambda pair: (-sum(1 for t in q_terms if t in pair[1].lower()), pair[0]),
            )
            chosen = [sentences[idx] for idx, _ in sorted(scored[:2], key=lambda p: p[0])]
            snippet = " ".join(chosen)[:520].strip()
            if snippet:
                bullets.append(f"- {snippet} [{i}]")
        intro = ("Summary from the retrieved knowledge-base passages "
                 "(offline extractive mode):")
        return intro + "\n" + "\n".join(bullets)

    def _ensure_citations(self, answer: str, citations: list[dict[str, Any]]) -> bool:
        """Return True if the answer cites at least one passage; append a source list if not."""
        cited = re.search(r"\[\d+\]", answer) is not None
        if not cited and citations:
            refs = "; ".join(f"[{c['index']}] {c['title']} — {c['section']}" for c in citations[:3])
            answer = answer.rstrip() + f"\n\nSources: {refs}."
            cited = True
        return cited

    def answer(self, question: str, top_k: int | None = None, tag: str | None = None,
               use_llm: bool = True) -> dict[str, Any]:
        started = time.time()
        retrieved = self.retrieve(question, top_k=top_k, tag=tag)
        citations = self._citations(retrieved)
        if not retrieved:
            return {
                "question": question, "answer": ABSTAIN_ANSWER, "citations": [], "retrieved": [],
                "llm_mode": "offline_extractive", "grounded": False, "abstained": True,
                "latency_ms": int((time.time() - started) * 1000),
            }
        llm_mode = "offline_extractive"
        answer_text: str | None = None
        llm = self.llm if use_llm else None
        if llm is not None:
            try:
                prompt = build_rag_user_prompt(question, retrieved, tag=tag)
                answer_text = llm.generate(
                    prompt, system_instruction=RAG_SYSTEM_INSTRUCTION, temperature=0.1,
                    max_output_tokens=700,
                )
                llm_mode = "gemini"
            except Exception as exc:
                logger.warning("Gemini RAG generation failed, using extractive fallback: %s", exc)
                answer_text = None
        if not answer_text:
            answer_text = self._offline_answer(question, retrieved)
            llm_mode = "offline_extractive"
        grounded = self._ensure_citations(answer_text, citations)
        return {
            "question": question, "answer": answer_text, "citations": citations,
            "retrieved": retrieved, "llm_mode": llm_mode, "grounded": bool(grounded),
            "abstained": False, "latency_ms": int((time.time() - started) * 1000),
        }


_pipeline: RAGPipeline | None = None


def get_rag_pipeline() -> RAGPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = RAGPipeline()
    return _pipeline
