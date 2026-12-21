"""Core endpoints: health, prediction, users, questions and insights."""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse

from backend.app.agent.llm import get_llm
from backend.app.config import get_settings
from backend.app.database import repositories as repo
from backend.app.database.mongo import database
from backend.app.model.catalog import search_catalog
from backend.app.model.predictor import get_predictor
from backend.app.rag.vector_store import get_vector_store
from backend.app.schemas import PredictRequest, PredictResponse

logger = logging.getLogger(__name__)
router = APIRouter(tags=["core"])


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@router.get("/health", summary="Health check of API and dependencies")
async def health() -> dict:
    settings = get_settings()
    predictor = get_predictor()
    try:
        store = get_vector_store()
        vector_info = {"mode": store.mode, "collection": store.collection, "chunks": store.count()}
    except Exception as exc:
        vector_info = {"mode": "unavailable", "error": str(exc), "chunks": 0}
    db_ok = await database.ping()
    return {
        "status": "ok" if predictor.ready and db_ok else "degraded",
        "service": settings.app_name,
        "version": settings.version,
        "timestamp": _now_iso(),
        "components": {
            "model": {
                "ready": predictor.ready,
                "load_error": predictor.load_error,
                "version": predictor.metadata.get("model_version"),
                "model_type": predictor.metadata.get("model_name"),
            },
            "database": {"ok": db_ok, "mode": database.mode, "counts": await database.counts()},
            "vector_store": vector_info,
            "llm": {
                "mode": "gemini" if get_llm() is not None else "offline_rules",
                "model": settings.gemini_model if settings.llm_available else None,
            },
        },
    }


async def _predict_impl(req: PredictRequest) -> PredictResponse:
    predictor = get_predictor()
    if not predictor.ready:
        raise HTTPException(status_code=503, detail=predictor.load_error or "Prediction model is not loaded")
    payload = req.model_dump(exclude={"persist", "source"})
    try:
        result = predictor.predict(payload)
    except Exception as exc:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc
    created_at = _now_iso()
    prediction_id = None
    if req.persist:
        try:
            doc = await repo.save_prediction({
                "source": req.source,
                "input": req.model_dump(exclude={"persist"}),
                "result": result,
            })
            prediction_id = str(doc["_id"])
        except Exception as exc:
            logger.warning("Could not persist prediction: %s", exc)
    return PredictResponse(**result, prediction_id=prediction_id, created_at=created_at)


@router.post("/predict", response_model=PredictResponse, summary="Predict success probability for a user-problem pair")
async def predict(req: PredictRequest) -> PredictResponse:
    return await _predict_impl(req)


@router.post("/api/predict", response_model=PredictResponse, include_in_schema=False)
async def predict_alias(req: PredictRequest) -> PredictResponse:
    return await _predict_impl(req)


@router.get("/users/{handle}", summary="Get the stored Codeforces profile used for feature enrichment")
async def get_user(handle: str) -> dict:
    profile = get_predictor().get_profile(handle)
    if profile is None:
        raise HTTPException(status_code=404, detail=f"No stored profile for handle '{handle}'")
    return profile


@router.get("/questions", summary="Browse / filter the problem catalog")
async def questions(
    tag: str | None = Query(None, description="Codeforces topic tag, e.g. 'dp' or 'dynamic programming'"),
    min_rating: int | None = Query(None, ge=0, le=4500),
    max_rating: int | None = Query(None, ge=0, le=4500),
    search: str | None = Query(None, description="Substring of the problem name or key"),
    limit: int = Query(20, ge=1, le=100),
    min_solved: int = Query(0, ge=0),
) -> dict:
    items = search_catalog(tag=tag, min_rating=min_rating, max_rating=max_rating,
                           search=search, limit=limit, min_solved=min_solved)
    return {"count": len(items), "items": items}


@router.get("/insights/summary", summary="EDA / modelling / RAG evaluation insights for the dashboard")
async def insights_summary() -> dict:
    path = get_settings().insights_dir / "insights.json"
    if not path.exists():
        return {"available": False, "message": "Run the notebook to generate data/insights/insights.json"}
    return {"available": True, **json.loads(path.read_text(encoding="utf-8"))}


@router.get("/insights/figures/{filename}", summary="Serve an EDA / model figure (PNG)")
async def insights_figure(filename: str) -> FileResponse:
    safe = Path(filename).name
    if safe != filename or not safe.lower().endswith(".png"):
        raise HTTPException(status_code=400, detail="Invalid figure name")
    path = get_settings().insights_dir / "figures" / safe
    if not path.exists():
        raise HTTPException(status_code=404, detail="Figure not found")
    return FileResponse(path, media_type="image/png")


@router.get("/rag/evaluation", summary="RAG evaluation results (>= 5 test questions)")
async def rag_evaluation() -> dict:
    path = get_settings().rag_eval_path
    if not path.exists():
        return {"available": False, "message": "Run scripts/evaluate_rag.py to generate RAG evaluation results"}
    return {"available": True, **json.loads(path.read_text(encoding="utf-8"))}


@router.get("/rag/documents", summary="List the indexed knowledge-base documents")
async def rag_documents() -> dict:
    path = get_settings().data_dir / "processed" / "documents_index.json"
    if not path.exists():
        return {"count": 0, "documents": []}
    docs = json.loads(path.read_text(encoding="utf-8"))
    return {"count": len(docs), "documents": docs}
