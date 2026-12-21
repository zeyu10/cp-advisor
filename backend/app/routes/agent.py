"""Agent endpoints."""
from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException

from backend.app.agent.graph import run_agent
from backend.app.agent.llm import get_llm
from backend.app.agent.tools import TOOL_SPECS
from backend.app.config import get_settings
from backend.app.schemas import AgentChatRequest, AgentChatResponse

logger = logging.getLogger(__name__)
router = APIRouter(tags=["agent"])


@router.post("/agent/chat", response_model=AgentChatResponse,
             summary="Run the LangGraph agent: plan -> predict -> retrieve -> act -> answer")
async def agent_chat(req: AgentChatRequest) -> AgentChatResponse:
    try:
        result = await run_agent(req)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Agent run failed")
        raise HTTPException(status_code=500, detail=f"Agent run failed: {exc}") from exc
    return AgentChatResponse(**result)


@router.get("/agent/tools", summary="List the agent tools (prediction, retrieval, actions)")
async def agent_tools() -> dict:
    settings = get_settings()
    return {
        "tools": TOOL_SPECS,
        "llm": {
            "mode": "gemini" if get_llm() is not None else "offline_rules",
            "model": settings.gemini_model if settings.llm_available else None,
            "fallback": "deterministic rule-based planner and template synthesis when Gemini is unavailable",
        },
    }


@router.get("/agent/graph", summary="Describe the LangGraph workflow")
async def agent_graph() -> dict:
    return {
        "framework": "LangGraph (StateGraph)",
        "nodes": [
            {"name": "understand_request", "description": "Resolve learner profile, select candidates, ask the planner which steps are needed."},
            {"name": "predict_candidates", "description": "Call predict_problem_success (POST /predict) for every candidate and rank them."},
            {"name": "retrieve_knowledge", "description": "Call retrieve_algorithm_knowledge (RAG pipeline over Qdrant)."},
            {"name": "act", "description": "Run action tools: save_study_plan and generate_practice_report."},
            {"name": "compose_answer", "description": "Gemini synthesis of the final answer grounded in tool outputs (offline template fallback)."},
            {"name": "finalize", "description": "Persist the request, tool trace and response in MongoDB."},
        ],
        "edges": [
            "START -> understand_request",
            "understand_request -> predict_candidates | compose_answer (conditional)",
            "predict_candidates -> retrieve_knowledge | act (conditional)",
            "retrieve_knowledge -> act | compose_answer (conditional)",
            "act -> compose_answer -> finalize -> END",
        ],
    }
