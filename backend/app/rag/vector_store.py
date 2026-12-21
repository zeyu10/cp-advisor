"""Qdrant vector store wrapper (server mode in Docker, embedded local mode for dev)."""
from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Any

from backend.app.config import get_settings

logger = logging.getLogger(__name__)

_store: "VectorStore | None" = None
_lock = threading.Lock()


class VectorStore:
    def __init__(self) -> None:
        from qdrant_client import QdrantClient

        settings = get_settings()
        self.collection = settings.qdrant_collection
        self.dim = settings.embedding_dim
        if settings.qdrant_url:
            self.client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key, timeout=30)
            self.mode = f"qdrant-server ({settings.qdrant_url})"
        else:
            path = Path(settings.qdrant_local_path)
            path.mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=str(path))
            self.mode = f"qdrant-local ({path})"

    def wait_until_ready(self, attempts: int = 20, delay: float = 1.5) -> bool:
        for i in range(attempts):
            try:
                self.client.get_collections()
                return True
            except Exception as exc:
                logger.info("Waiting for Qdrant (%s/%s): %s", i + 1, attempts, exc)
                time.sleep(delay)
        return False

    def collection_exists(self) -> bool:
        try:
            names = [c.name for c in self.client.get_collections().collections]
            return self.collection in names
        except Exception:
            return False

    def count(self) -> int:
        if not self.collection_exists():
            return 0
        try:
            from qdrant_client import models

            return int(self.client.count(self.collection, exact=True).count)
        except Exception:
            return 0

    def recreate_collection(self) -> None:
        from qdrant_client import models

        if self.collection_exists():
            self.client.delete_collection(self.collection)
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config=models.VectorParams(size=self.dim, distance=models.Distance.COSINE),
        )

    def upsert(self, ids: list[int], vectors: list[list[float]], payloads: list[dict[str, Any]],
               batch_size: int = 128) -> None:
        from qdrant_client import models

        for start in range(0, len(ids), batch_size):
            points = [
                models.PointStruct(id=ids[i], vector=vectors[i], payload=payloads[i])
                for i in range(start, min(start + batch_size, len(ids)))
            ]
            self.client.upsert(collection_name=self.collection, points=points, wait=True)

    def search(self, vector: list[float], limit: int = 20) -> list[dict[str, Any]]:
        """Return [{id, score, payload}, ...] ordered by descending cosine similarity."""
        if not self.collection_exists():
            return []
        results = []
        try:
            if hasattr(self.client, "query_points"):
                resp = self.client.query_points(
                    collection_name=self.collection, query=vector, limit=limit, with_payload=True
                )
                points = resp.points
            else:  # older qdrant-client
                points = self.client.search(
                    collection_name=self.collection, query_vector=vector, limit=limit, with_payload=True
                )
            for p in points:
                results.append({"id": p.id, "score": float(p.score), "payload": dict(p.payload or {})})
        except Exception as exc:
            logger.warning("Qdrant search failed: %s", exc)
        return results


def get_vector_store() -> VectorStore:
    global _store
    if _store is None:
        with _lock:
            if _store is None:
                _store = VectorStore()
    return _store


def reset_vector_store() -> None:
    global _store
    _store = None


def close_vector_store() -> None:
    """Close the Qdrant client cleanly (avoids shutdown warnings with embedded Qdrant)."""
    global _store
    if _store is not None:
        try:
            _store.client.close()
        except Exception:
            pass
        _store = None


def ensure_ingested(force: bool = False) -> dict[str, Any]:
    """Embed and upsert all chunks if the Qdrant collection is missing or incomplete."""
    from backend.app.rag.embeddings import get_embedder

    settings = get_settings()
    store = get_vector_store()
    chunks_path = settings.chunks_path
    if not chunks_path.exists():
        logger.warning("Chunks file not found at %s; RAG collection will be empty", chunks_path)
        return {"status": "missing_chunks", "count": 0}
    chunks = [json.loads(line) for line in chunks_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    existing = store.count()
    if not force and existing == len(chunks) and existing > 0:
        return {"status": "already_ingested", "count": existing, "mode": store.mode}
    embedder = get_embedder()
    texts = [c["text"] for c in chunks]
    vectors: list[list[float]] = []
    batch = 64
    logger.info("Embedding %s chunks with %s ...", len(texts), embedder.model_name)
    for i in range(0, len(texts), batch):
        vectors.extend(embedder.embed_documents(texts[i:i + batch]))
    store.recreate_collection()
    ids = list(range(len(chunks)))
    payloads = [{
        "chunk_id": c["chunk_id"], "doc_id": c.get("doc_id"), "title": c.get("title"),
        "section": c.get("section"), "source_url": c.get("source_url"),
        "source_name": c.get("source_name"), "license": c.get("license"),
        "author": c.get("author"), "tags": c.get("tags", []), "source_type": c.get("source_type"),
        "text": c.get("text"), "char_count": c.get("char_count"), "chunk_index": c.get("chunk_index"),
    } for c in chunks]
    store.upsert(ids, vectors, payloads)
    final = store.count()
    logger.info("Qdrant collection '%s' ingested: %s chunks (%s)", store.collection, final, store.mode)
    return {"status": "ingested", "count": final, "mode": store.mode}
