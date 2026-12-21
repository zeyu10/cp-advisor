"""Agent tools: prediction (calls the /predict API), retrieval (RAG) and actions."""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

import httpx

from backend.app.config import get_settings
from backend.app.database import repositories as repo
from backend.app.model.features import canonical_tag
from backend.app.model.predictor import get_predictor
from backend.app.rag.pipeline import get_rag_pipeline

logger = logging.getLogger(__name__)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# --------------------------------------------------------------------------- prediction
def build_prediction_payload(candidate: dict[str, Any], user_context: dict[str, Any]) -> dict[str, Any]:
    tag_stats = (user_context.get("tag_stats") or {}).get(user_context.get("target_tag"), {})
    return {
        "handle": user_context.get("handle"),
        "user_rating": user_context.get("user_rating"),
        "user_max_rating": user_context.get("user_max_rating"),
        "problem_rating": candidate.get("rating"),
        "tag": user_context.get("target_tag"),
        "tags": candidate.get("tags", []),
        "user_tag_acceptance_rate": tag_stats.get("acceptance_rate"),
        "user_tag_attempt_count": tag_stats.get("attempts", 0),
        "user_overall_acceptance_rate": user_context.get("overall_acceptance_rate"),
        "user_contest_participation": user_context.get("contests_participated"),
        "problem_solved_count": candidate.get("solved_count"),
        "days_since_last_practice": user_context.get("days_since_last_practice"),
        "problem_num_tags": candidate.get("num_tags"),
        "problem_key": candidate.get("problem_key"),
        "problem_name": candidate.get("name"),
        "source": "agent",
        "persist": True,
    }


async def predict_problem_success(candidate: dict[str, Any], user_context: dict[str, Any]) -> dict[str, Any]:
    """Prediction tool: POSTs the candidate to the backend's own /predict endpoint.

    If the HTTP call fails (e.g. unusual local port), it transparently falls back
    to the in-process predictor and marks ``transport`` accordingly.
    """
    settings = get_settings()
    payload = build_prediction_payload(candidate, user_context)
    url = f"{settings.self_base_url}/predict"
    transport = "http_api"
    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
            result = resp.json()
    except Exception as exc:
        logger.warning("HTTP call to %s failed (%s); using in-process predictor", url, exc)
        transport = "in_process_fallback"
        result = get_predictor().predict(payload)
    return {
        **candidate,
        "prediction": result,
        "transport": transport,
    }


# --------------------------------------------------------------------------- retrieval
async def retrieve_algorithm_knowledge(question: str, tag: str | None = None, top_k: int = 3) -> dict[str, Any]:
    """Retrieval tool: queries the RAG pipeline (Qdrant + MiniLM embeddings)."""
    pipeline = get_rag_pipeline()
    result = pipeline.answer(question, top_k=top_k, tag=tag, use_llm=False)
    return result


# --------------------------------------------------------------------------- actions
def render_report_markdown(payload: dict[str, Any]) -> str:
    user_context = payload.get("user_context", {})
    recommendations = payload.get("recommendations", [])
    knowledge = payload.get("knowledge") or {}
    plan = payload.get("study_plan") or {}
    request = payload.get("request", {})
    warnings = payload.get("warnings", [])
    tag = user_context.get("display_tag") or user_context.get("target_tag")
    lines: list[str] = []
    lines.append(f"# Practice Report: {str(tag).title()} Study Plan")
    lines.append("")
    lines.append(f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")
    lines.append("")
    lines.append("## Learner profile")
    lines.append(f"- Handle: `{user_context.get('handle') or 'guest (no handle supplied)'}`")
    lines.append(f"- Current rating used: {user_context.get('user_rating')} ({user_context.get('rating_source', 'supplied')})")
    lines.append(f"- Target tag: {tag}")
    lines.append(f"- Difficulty band: {request.get('difficulty_min')} - {request.get('difficulty_max')}")
    lines.append(f"- Daily practice goal: {request.get('daily_problems')} problem(s)")
    if request.get("goal"):
        lines.append(f"- Goal: {request.get('goal')}")
    lines.append("")
    lines.append("## Recommended problems")
    lines.append("")
    lines.append("| # | Problem | Rating | Predicted probability | Suitability | Confidence |")
    lines.append("|---|---------|--------|-----------------------|-------------|------------|")
    for r in recommendations:
        if r.get("in_study_plan"):
            lines.append(
                f"| {r['rank']} | [{r['name']}]({r['url']}) | {r.get('rating')} | "
                f"{r['success_probability']:.0%} | {r['recommendation']} | {r['confidence']} |"
            )
    lines.append("")
    lines.append("Predicted probabilities are statistical estimates from the trained model, not guarantees of contest performance.")
    lines.append("")
    lines.append("## Why these problems")
    for r in recommendations:
        if r.get("in_study_plan"):
            lines.append(f"- **{r['name']}** ({r['problem_key']}): {r.get('reason', '')}")
    lines.append("")
    if warnings:
        lines.append("## Warnings and confidence notes")
        for w in warnings:
            lines.append(f"- {w}")
        lines.append("")
    if knowledge:
        lines.append("## Knowledge base guidance")
        lines.append("")
        lines.append(f"Question: {knowledge.get('question', '')}")
        lines.append("")
        lines.append(knowledge.get("answer", ""))
        lines.append("")
        citations = knowledge.get("citations", [])
        if citations:
            lines.append("### Sources")
            for c in citations:
                lines.append(f"[{c['index']}] {c['title']} — {c['section']} ({c['source_url']})")
            lines.append("")
    if plan.get("schedule"):
        lines.append("## 7-day schedule")
        for day in plan["schedule"]:
            lines.append(f"- **Day {day['day']}** — {day['focus']}: {day['activity']}")
        lines.append("")
    lines.append("## Fair-play reminder")
    lines.append("Use this report for practice outside live contests. AI assistants must not be used to obtain solutions during a running contest.")
    lines.append("")
    return "\n".join(lines)


async def save_study_plan(plan: dict[str, Any]) -> dict[str, Any]:
    """Action tool 1: persist a study plan in the MongoDB ``plans`` collection."""
    doc = await repo.save_plan(plan)
    doc = _stringify(doc, "plan_id")
    return doc


async def generate_practice_report(payload: dict[str, Any]) -> dict[str, Any]:
    """Action tool 2: render a Markdown practice report and store it in MongoDB."""
    markdown = render_report_markdown(payload)
    title = f"Practice Report - {payload.get('user_context', {}).get('display_tag', 'study plan')}"
    record = {
        "title": title,
        "user_id": payload.get("user_context", {}).get("user_id", "guest"),
        "plan_id": payload.get("plan_id"),
        "run_id": payload.get("run_id"),
        "markdown": markdown,
    }
    doc = await repo.save_report(record)
    doc = _stringify(doc, "report_id")
    await repo.write_report_file(doc["report_id"], markdown)
    return doc


def _stringify(doc: dict[str, Any], id_field: str) -> dict[str, Any]:
    from backend.app.database.mongo import to_jsonable

    out = to_jsonable(doc)
    out[id_field] = out.pop("_id", None)
    return out


TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "predict_problem_success",
        "category": "prediction",
        "description": "Calls POST /predict (trained ML model) to estimate the probability that the learner solves a candidate problem.",
        "input": {"candidate": "problem metadata (key, rating, tags, solved_count)", "user_context": "rating and historical acceptance features"},
        "returns": {"success_probability": "float", "recommendation": "Suitable | Challenging | Too Difficult | Too Easy", "confidence": "High | Medium | Low"},
    },
    {
        "name": "retrieve_algorithm_knowledge",
        "category": "retrieval",
        "description": "Queries the RAG pipeline (Qdrant + MiniLM embeddings) and returns passages with citations from CP-Algorithms and curated guides.",
        "input": {"question": "study question", "tag": "optional algorithm tag", "top_k": "number of passages"},
        "returns": {"answer": "extractive summary with [n] citations", "citations": "source list", "retrieved": "passages with cosine scores"},
    },
    {
        "name": "save_study_plan",
        "category": "action",
        "description": "Saves the generated study plan (recommended problems, difficulty band, 7-day schedule) to the MongoDB plans collection.",
        "input": {"plan": "study plan document"},
        "returns": {"plan_id": "MongoDB ObjectId", "items": "scheduled problems"},
    },
    {
        "name": "generate_practice_report",
        "category": "action",
        "description": "Generates a Markdown practice report with predictions, reasons, citations and schedule, then stores it in MongoDB.",
        "input": {"recommendations": "ranked problems", "knowledge": "RAG result", "study_plan": "saved plan"},
        "returns": {"report_id": "MongoDB ObjectId", "markdown": "report text"},
    },
]
