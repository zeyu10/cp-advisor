"""Local embedding model wrapper.

Uses fastembed (ONNX runtime) with the sentence-transformers/all-MiniLM-L6-v2
weights (384-dimensional, cosine similarity).  Running the embedding model
locally keeps retrieval independent from the hosted LLM API and avoids sending
the corpus to a third party.
"""
from __future__ import annotations

import logging
import os
import threading
from typing import Iterable

from backend.app.config import get_settings

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_embedder: "Embedder | None" = None


class Embedder:
    def __init__(self, model_name: str | None = None) -> None:
        from fastembed import TextEmbedding

        settings = get_settings()
        self.model_name = model_name or settings.embedding_model
        cache_dir = os.getenv("FASTEMBED_CACHE_PATH") or None
        kwargs = {}
        if cache_dir:
            kwargs["cache_dir"] = cache_dir
        self.model = TextEmbedding(model_name=self.model_name, **kwargs)
        self.dimension = settings.embedding_dim

    def embed_documents(self, texts: Iterable[str]) -> list[list[float]]:
        vectors = list(self.model.embed(list(texts)))
        return [[float(x) for x in vec] for vec in vectors]

    def embed_query(self, text: str) -> list[float]:
        vectors = list(self.model.embed([text]))
        return [float(x) for x in vectors[0]]


def get_embedder() -> Embedder:
    global _embedder
    if _embedder is None:
        with _lock:
            if _embedder is None:
                _embedder = Embedder()
    return _embedder


def reset_embedder() -> None:
    global _embedder
    _embedder = None
