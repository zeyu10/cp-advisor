"""Records endpoints: plans, reports, feedback, history."""
from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, Query

from backend.app.database import repositories as repo
from backend.app.database.mongo import to_jsonable
from backend.app.schemas import FeedbackRequest, PlanCreateRequest

logger = logging.getLogger(__name__)
router = APIRouter(tags=["records"])


@router.post("/plans", summary="Save a study plan")
async def create_plan(req: PlanCreateRequest) -> dict:
    doc = await repo.save_plan(req.model_dump())
    out = to_jsonable(doc)
    out["plan_id"] = out.pop("_id", None)
    return out


@router.get("/plans/detail/{plan_id}", summary="Get a saved study plan by id")
async def get_plan(plan_id: str) -> dict:
    doc = await repo.get_plan(plan_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Plan not found")
    doc["plan_id"] = doc.pop("_id", None)
    return doc


@router.get("/plans/{user_id}", summary="List saved study plans for a user")
async def list_plans(user_id: str, limit: int = Query(20, ge=1, le=100)) -> dict:
    plans = await repo.list_plans_for_user(user_id, limit=limit)
    for p in plans:
        p["plan_id"] = p.pop("_id", None)
    return {"user_id": user_id, "count": len(plans), "plans": plans}


@router.get("/reports", summary="List generated practice reports")
async def list_reports(limit: int = Query(20, ge=1, le=100), include_markdown: bool = False) -> dict:
    reports = await repo.list_reports(limit=limit)
    for r in reports:
        r["report_id"] = r.pop("_id", None)
        if not include_markdown:
            r["markdown_chars"] = len(r.get("markdown", ""))
            r.pop("markdown", None)
    return {"count": len(reports), "reports": reports}


@router.get("/reports/{report_id}", summary="Get a practice report (Markdown)")
async def get_report(report_id: str) -> dict:
    doc = await repo.get_report(report_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Report not found")
    doc["report_id"] = doc.pop("_id", None)
    return doc


@router.post("/feedback", summary="Submit feedback on a plan / recommendation")
async def create_feedback(req: FeedbackRequest) -> dict:
    doc = await repo.save_feedback(req.model_dump())
    out = to_jsonable(doc)
    out["feedback_id"] = out.pop("_id", None)
    return out


@router.get("/feedback", summary="List recent feedback")
async def list_feedback(limit: int = Query(20, ge=1, le=100)) -> dict:
    items = await repo.list_feedback(limit=limit)
    for it in items:
        it["feedback_id"] = it.pop("_id", None)
    return {"count": len(items), "items": items}


@router.get("/history", summary="Recent agent runs (requests, responses, tool traces)")
async def history(limit: int = Query(20, ge=1, le=100)) -> dict:
    runs = await repo.list_agent_runs(limit=limit)
    summary = []
    for r in runs:
        summary.append({
            "run_id": r.get("run_id"),
            "user_id": r.get("user_id"),
            "created_at": r.get("created_at"),
            "llm_mode": r.get("llm_mode"),
            "target_tag": (r.get("user_context") or {}).get("target_tag"),
            "rating_band": [(r.get("user_context") or {}).get("difficulty_min"), (r.get("user_context") or {}).get("difficulty_max")],
            "rating": (r.get("user_context") or {}).get("user_rating"),
            "top_recommendation": (r.get("recommendations") or [{}])[0].get("name") if r.get("recommendations") else None,
            "top_probability": (r.get("recommendations") or [{}])[0].get("success_probability") if r.get("recommendations") else None,
            "answer": r.get("answer"),
            "plan_id": (r.get("study_plan") or {}).get("plan_id") if r.get("study_plan") else None,
            "report_id": (r.get("report") or {}).get("report_id") if r.get("report") else None,
            "tool_calls": len(r.get("tool_calls", [])),
            "latency_ms": r.get("latency_ms"),
        })
    return {"count": len(summary), "runs": summary}


@router.get("/history/{run_id}", summary="Get one full agent run")
async def history_detail(run_id: str) -> dict:
    doc = await repo.get_agent_run(run_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Run not found")
    return doc


@router.get("/predictions", summary="Recent prediction records stored in MongoDB")
async def predictions(limit: int = Query(20, ge=1, le=100)) -> dict:
    items = await repo.list_predictions(limit=limit)
    for it in items:
        it["prediction_id"] = it.pop("_id", None)
    return {"count": len(items), "items": items}


@router.get("/rag/history", summary="Recent RAG queries stored in MongoDB")
async def rag_history(limit: int = Query(20, ge=1, le=100)) -> dict:
    items = await repo.list_rag_queries(limit=limit)
    for it in items:
        it["query_id"] = it.pop("_id", None)
    return {"count": len(items), "items": items}
