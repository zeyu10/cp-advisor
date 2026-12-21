"""RAG endpoints."""
from __future__ import annotations

import logging
from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException

from backend.app.database import repositories as repo
from backend.app.rag.pipeline import get_rag_pipeline
from backend.app.schemas import RAGQueryRequest, RAGQueryResponse

logger = logging.getLogger(__name__)
router = APIRouter(tags=["rag"])


async def _answer_impl(req: RAGQueryRequest) -> RAGQueryResponse:
    try:
        pipeline = get_rag_pipeline()
        result = pipeline.answer(req.question, top_k=req.top_k, tag=req.tag, use_llm=req.use_llm)
    except Exception as exc:
        logger.exception("RAG query failed")
        raise HTTPException(status_code=503, detail=f"RAG pipeline error: {exc}") from exc
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    query_id = None
    if req.persist:
        try:
            doc = await repo.save_rag_query({
                "question": req.question, "tag": req.tag, "top_k": req.top_k,
                "answer": result["answer"], "citations": result["citations"],
                "retrieved_ids": [r["chunk_id"] for r in result["retrieved"]],
                "llm_mode": result["llm_mode"], "grounded": result["grounded"],
                "abstained": result["abstained"], "latency_ms": result["latency_ms"],
            })
            query_id = str(doc["_id"])
        except Exception as exc:
            logger.warning("Could not persist RAG query: %s", exc)
    return RAGQueryResponse(
        query_id=query_id,
        question=result["question"], answer=result["answer"], citations=result["citations"],
        retrieved=result["retrieved"], llm_mode=result["llm_mode"], grounded=result["grounded"],
        abstained=result["abstained"], latency_ms=result["latency_ms"], created_at=created_at,
    )


@router.post("/rag/query", response_model=RAGQueryResponse, summary="Ask a question to the RAG pipeline (answer + citations)")
async def rag_query(req: RAGQueryRequest) -> RAGQueryResponse:
    return await _answer_impl(req)


@router.post("/api/rag/query", response_model=RAGQueryResponse, include_in_schema=False)
async def rag_query_alias(req: RAGQueryRequest) -> RAGQueryResponse:
    return await _answer_impl(req)


@router.post("/rag/retrieve", summary="Retrieve relevant passages only (no answer generation)")
async def rag_retrieve(req: RAGQueryRequest) -> dict:
    try:
        pipeline = get_rag_pipeline()
        retrieved = pipeline.retrieve(req.question, top_k=req.top_k, tag=req.tag)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"RAG retrieval error: {exc}") from exc
    return {"question": req.question, "count": len(retrieved), "passages": retrieved}
