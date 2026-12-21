"""LangGraph agentic workflow.

Graph (LangGraph StateGraph):
    understand_request -> predict_candidates -> retrieve_knowledge -> act -> compose_answer -> finalize

* understand_request resolves the learner profile, picks candidate problems and
  asks the planner (Gemini when configured, rule-based otherwise) which tool
  steps are needed.
* predict_candidates calls the prediction tool for every candidate; the tool
  POSTs to the backend's own /predict endpoint.
* retrieve_knowledge calls the RAG retrieval tool.
* act executes the requested action tools (save study plan, generate report).
* compose_answer asks Gemini to synthesise the final answer from the tool
  outputs (or uses a deterministic template when Gemini is unavailable).
* finalize persists the full run (request, plan, tool trace, response) in MongoDB.
"""
from __future__ import annotations

import logging
import time
import uuid
from datetime import datetime, timezone
from functools import lru_cache
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from backend.app.agent import fallback
from backend.app.agent.llm import GeminiClient, get_llm
from backend.app.agent.prompts import (
    AGENT_SYSTEM_INSTRUCTION, PLANNER_SYSTEM_INSTRUCTION,
    build_planner_user_prompt, build_synthesis_user_prompt,
)
from backend.app.agent.tools import (
    generate_practice_report, predict_problem_success, retrieve_algorithm_knowledge, save_study_plan,
)
from backend.app.config import get_settings
from backend.app.database import repositories as repo
from backend.app.database.mongo import to_jsonable
from backend.app.model.catalog import select_candidates
from backend.app.model.features import TOP_TAGS, canonical_tag
from backend.app.model.predictor import get_predictor
from backend.app.schemas import AgentChatRequest

logger = logging.getLogger(__name__)

VALID_TOOLS = [
    "predict_problem_success", "retrieve_algorithm_knowledge",
    "save_study_plan", "generate_practice_report",
]
TARGET_PROBABILITY = 0.65
MAX_CANDIDATES = 8


class AgentState(TypedDict, total=False):
    run_id: str
    request: dict[str, Any]
    user_context: dict[str, Any]
    plan: dict[str, Any]
    candidates: list[dict[str, Any]]
    predictions: list[dict[str, Any]]
    recommendations: list[dict[str, Any]]
    knowledge: dict[str, Any] | None
    saved_plan: dict[str, Any] | None
    report: dict[str, Any] | None
    answer: str
    warnings: list[str]
    trace: list[dict[str, Any]]
    llm_mode: str
    started: float
    created_at: str


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _add_trace(trace: list[dict[str, Any]], tool: str, category: str, input_summary: str,
               output_summary: str, status: str = "ok", duration_ms: int = 0) -> list[dict[str, Any]]:
    return trace + [{
        "step": len(trace) + 1, "tool": tool, "category": category,
        "input_summary": input_summary, "output_summary": output_summary,
        "status": status, "duration_ms": int(duration_ms), "timestamp": _iso_now(),
    }]


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _display_tag(tag: str) -> str:
    special = {"dp": "Dynamic Programming", "dsu": "Disjoint Set Union", "dfs and similar": "DFS and Similar"}
    return special.get(tag, tag.title())


def normalize_request(req: AgentChatRequest) -> dict[str, Any]:
    """Merge structured fields with fields parsed from an optional free-text message."""
    data = req.model_dump()
    parsed = fallback.parse_message_fields(req.message)
    for key, value in parsed.items():
        if value is None:
            continue
        if key == "daily_problems":
            if "daily_problems" not in req.model_fields_set:
                data[key] = value
        elif data.get(key) in (None, "", []):
            data[key] = value
    if req.target_tag:  # structured field wins over message parsing
        data["target_tag"] = req.target_tag
    if not data.get("target_tag"):
        raise ValueError(
            "A target algorithm tag is required (structured field 'target_tag' or a message such as "
            "'Target tag: dynamic programming')."
        )
    raw = str(data["target_tag"]).strip()
    canon = canonical_tag(raw)
    data["target_tag"] = canon or raw.lower()
    data["tag_supported"] = canon is not None or raw.lower() in TOP_TAGS
    if not data.get("handle"):
        data["handle"] = parsed.get("handle")
    return data


# --------------------------------------------------------------------------- nodes
def node_understand(state: AgentState) -> dict[str, Any]:
    settings = get_settings()
    req = state["request"]
    trace = state.get("trace", [])
    warnings = list(state.get("warnings", []))
    predictor = get_predictor()
    handle = req.get("handle")
    profile = predictor.get_profile(handle)
    display_handle = (profile or {}).get("handle") or handle

    if req.get("user_rating") is not None:
        rating, rating_source = float(req["user_rating"]), "request"
    elif profile and profile.get("rating") is not None:
        rating, rating_source = float(profile["rating"]), "stored profile"
    else:
        rating, rating_source = 1200.0, "default (1200, cold start)"

    cold_start = False
    if profile is None:
        cold_start = True
        if handle:
            warnings.append(
                f"Cold start: handle '{handle}' was not found in the local profile store; "
                "the estimate uses the supplied rating and difficulty/tag baseline."
            )
        else:
            warnings.append(
                "Cold start: no Codeforces handle was supplied, so historical acceptance features are "
                "unavailable and the estimate relies mainly on problem difficulty and tag."
            )
    elif profile.get("cold_start"):
        cold_start = True
        warnings.append(
            f"Cold start: '{display_handle}' has fewer than 20 prior submissions in the collected data; "
            "the estimate relies mainly on difficulty and tag."
        )

    if not req.get("tag_supported", True):
        warnings.append(
            f"Tag '{req.get('target_tag')}' is not a supported Codeforces topic tag; no candidates may be found."
        )

    lo, hi = req.get("difficulty_min"), req.get("difficulty_max")
    if lo is None and hi is None:
        lo = int(round(rating / 100.0) * 100)
        lo = max(800, lo)
        hi = min(3500, lo + 300)
    elif lo is None:
        lo = max(800, int(hi) - 300)
    elif hi is None:
        hi = min(3500, int(lo) + 300)
    lo, hi = int(lo), int(hi)
    if lo > hi:
        lo, hi = hi, lo

    daily = int(req.get("daily_problems", 3))
    top_k = max(int(req.get("top_k", 5)), daily)
    top_k = min(top_k, 10)

    tag = req["target_tag"]
    profile_tag_stats = (profile or {}).get("tag_stats", {}).get(tag, {})
    days_since = None
    if profile and profile.get("last_submission_time"):
        days_since = round(max(0.0, (time.time() - profile["last_submission_time"]) / 86400.0), 2)

    user_context: dict[str, Any] = {
        "user_id": (display_handle or "guest"),
        "handle": display_handle,
        "user_rating": rating,
        "rating_source": rating_source,
        "user_max_rating": (profile or {}).get("max_rating") if profile else None,
        "contests_participated": (profile or {}).get("contests_participated") if profile else None,
        "overall_acceptance_rate": (profile or {}).get("overall_acceptance_rate") if profile else None,
        "tag_stats": (profile or {}).get("tag_stats", {}),
        "target_tag_stats": profile_tag_stats,
        "target_tag": tag,
        "display_tag": _display_tag(tag),
        "difficulty_min": lo,
        "difficulty_max": hi,
        "daily_problems": daily,
        "top_k": top_k,
        "goal": req.get("goal"),
        "knowledge_question": req.get("knowledge_question"),
        "save_plan": bool(req.get("save_plan", True)) and settings.allow_auto_save,
        "generate_report": bool(req.get("generate_report", True)),
        "use_llm": bool(req.get("use_llm", True)),
        "cold_start": cold_start,
        "days_since_last_practice": days_since,
        "profile_available": profile is not None,
    }
    if req.get("save_plan", True) and not settings.allow_auto_save:
        warnings.append("Saving plans is disabled by server configuration (ALLOW_AUTO_SAVE=false).")

    # candidate selection (with gradual widening if the band/tag is sparse)
    n_candidates = MAX_CANDIDATES
    candidates = select_candidates(tag, lo, hi, n_candidates)
    if len(candidates) < min(4, n_candidates):
        for pad in (100, 200, 400):
            widened = select_candidates(tag, max(800, lo - pad), min(3500, hi + pad), n_candidates)
            if len(widened) > len(candidates):
                candidates = widened
                warnings.append(
                    f"The requested difficulty band {lo}-{hi} had few candidates for '{tag}'; "
                    f"the search was widened to {max(800, lo - pad)}-{min(3500, hi + pad)}."
                )
            if len(candidates) >= min(4, n_candidates):
                break
    user_context["candidate_count"] = len(candidates)

    # planning (Gemini planner or rule-based fallback)
    llm = get_llm() if user_context["use_llm"] else None
    have_candidates = len(candidates) > 0
    plan: dict[str, Any] | None = None
    if llm is not None:
        planner_context = {
            "learner_request": {
                "handle": display_handle, "target_tag": tag, "display_tag": user_context["display_tag"],
                "rating": rating, "rating_source": rating_source, "difficulty_min": lo, "difficulty_max": hi,
                "daily_problems": daily, "top_k": top_k, "goal": user_context["goal"],
                "message": req.get("message"),
            },
            "candidates_available": len(candidates),
            "save_requested": user_context["save_plan"],
            "report_requested": user_context["generate_report"],
            "cold_start": cold_start,
        }
        try:
            raw_plan = llm.generate_json(
                build_planner_user_prompt(planner_context),
                system_instruction=PLANNER_SYSTEM_INSTRUCTION, temperature=0.0,
            )
            steps_raw = raw_plan.get("steps") if isinstance(raw_plan.get("steps"), list) else []
            step_names = [s for s in steps_raw if s in VALID_TOOLS]
            if have_candidates:
                if "predict_problem_success" not in step_names:
                    step_names.insert(0, "predict_problem_success")
                if "retrieve_algorithm_knowledge" not in step_names:
                    step_names.append("retrieve_algorithm_knowledge")
            else:
                step_names = []
            if not user_context["save_plan"]:
                step_names = [s for s in step_names if s != "save_study_plan"]
            if not user_context["generate_report"]:
                step_names = [s for s in step_names if s != "generate_practice_report"]
            # explicitly requested action tools must not be silently dropped by the planner
            if user_context["save_plan"] and have_candidates and "save_study_plan" not in step_names:
                step_names.append("save_study_plan")
            if user_context["generate_report"] and have_candidates and "generate_practice_report" not in step_names:
                step_names.append("generate_practice_report")
            if "save_study_plan" in step_names and "generate_practice_report" in step_names:
                # make sure the plan is saved before the report so the report can reference it
                step_names.remove("save_study_plan")
                step_names.insert(step_names.index("generate_practice_report"), "save_study_plan")
            step_names = _dedupe(step_names)
            steps = []
            fallback_steps = {s["tool"]: s for s in fallback.offline_plan(
                {**req, "save_plan": user_context["save_plan"], "generate_report": user_context["generate_report"]},
                have_candidates, settings.allow_auto_save)["steps"]}
            for name in step_names:
                meta = fallback_steps.get(name, {"title": name.replace("_", " ").title(), "reason": "Chosen by the planner."})
                steps.append({"tool": name, "category": _tool_category(name), "title": meta["title"], "reason": meta["reason"]})
            plan = {
                "steps": steps,
                "knowledge_question": str(raw_plan.get("knowledge_question") or "").strip() or
                fallback.offline_plan({**req, "save_plan": user_context["save_plan"]},
                                      have_candidates, True)["knowledge_question"],
                "reasoning": str(raw_plan.get("reasoning") or "Planned by Gemini.").strip()[:400],
                "planned_by": "gemini",
            }
        except Exception as exc:
            logger.warning("Gemini planner failed: %s", exc)
            warnings.append("Gemini planner call failed; using the deterministic rule-based plan instead.")
            plan = None
    if plan is None:
        plan = fallback.offline_plan(
            {**req, "save_plan": user_context["save_plan"], "generate_report": user_context["generate_report"]},
            have_candidates, settings.allow_auto_save,
        )
    trace = _add_trace(
        trace, "planner", "planning",
        f"handle={display_handle or 'guest'}, tag={tag}, rating={rating:g}, band={lo}-{hi}, candidates={len(candidates)}",
        f"planned_by={plan['planned_by']}; steps={[s['tool'] for s in plan['steps']]}",
    )
    if not have_candidates:
        warnings.append(
            f"No candidate problems were found for tag '{tag}' in the difficulty range; "
            "try another tag or a wider band."
        )
    return {
        "user_context": user_context, "candidates": candidates, "plan": plan,
        "trace": trace, "warnings": _dedupe(warnings),
        "llm_mode": "gemini" if plan.get("planned_by") == "gemini" else "offline_rules",
    }


def _tool_category(name: str) -> str:
    if name == "predict_problem_success":
        return "prediction"
    if name == "retrieve_algorithm_knowledge":
        return "retrieval"
    return "action"


def _plan_step_names(state: AgentState) -> list[str]:
    return [s["tool"] for s in (state.get("plan") or {}).get("steps", [])]


async def node_predict(state: AgentState) -> dict[str, Any]:
    uc = state["user_context"]
    trace = state.get("trace", [])
    warnings = list(state.get("warnings", []))
    predictions: list[dict[str, Any]] = []
    http_fallback_used = False
    for cand in state.get("candidates", []):
        started = time.time()
        result = await predict_problem_success(cand, uc)
        elapsed = int((time.time() - started) * 1000)
        pred = result["prediction"]
        predictions.append(result)
        trace = _add_trace(
            trace, "predict_problem_success", "prediction",
            f"{cand['problem_key']} {cand['name']} (rating {cand['rating']}) -> POST /predict",
            f"probability={pred['success_probability']:.2f}, {pred['recommendation']}, confidence={pred['confidence']} ({result['transport']})",
            "ok", elapsed,
        )
        for w in pred.get("warnings", []):
            warnings.append(w)
        if result["transport"] != "http_api":
            http_fallback_used = True
    if http_fallback_used:
        warnings.append("The /predict HTTP endpoint was unreachable from the tool; the in-process predictor was used.")
    # rank candidates around the challenge sweet spot
    ranked = sorted(
        predictions,
        key=lambda r: (abs(r["prediction"]["success_probability"] - TARGET_PROBABILITY),
                       -r["prediction"]["success_probability"]),
    )
    top_k = int(uc.get("top_k", 5))
    daily = int(uc.get("daily_problems", 3))
    tag_stats = uc.get("target_tag_stats") or {}
    stats_txt = (f"{tag_stats.get('acceptance_rate', 0):.0%} over {tag_stats.get('attempts', 0)} prior attempts"
                 if tag_stats else "no prior history on this tag")
    recommendations: list[dict[str, Any]] = []
    for i, r in enumerate(ranked[:top_k], start=1):
        p = r["prediction"]
        prob = float(p["success_probability"])
        diff = float(uc.get("user_rating") or 0) - float(r.get("rating") or 0)
        reason = (
            f"Model estimate {prob:.0%} ({p['recommendation']}, {p['confidence']} confidence). "
            f"Problem rating {r.get('rating')} vs learner rating {uc.get('user_rating'):g} ({diff:+.0f}); "
            f"historical tag acceptance: {stats_txt}."
        )
        recommendations.append({
            "rank": i,
            "problem_key": r["problem_key"],
            "contest_id": r.get("contest_id"),
            "problem_index": r.get("problem_index"),
            "name": r.get("name"),
            "url": r.get("url"),
            "rating": r.get("rating"),
            "tags": r.get("tags", []),
            "primary_tag": r.get("primary_tag"),
            "success_probability": round(prob, 4),
            "recommendation": p["recommendation"],
            "confidence": p["confidence"],
            "reason": reason,
            "in_study_plan": i <= daily,
        })
    return {
        "predictions": predictions, "recommendations": recommendations,
        "trace": trace, "warnings": _dedupe(warnings),
    }


async def node_retrieve(state: AgentState) -> dict[str, Any]:
    uc = state["user_context"]
    plan = state.get("plan") or {}
    trace = state.get("trace", [])
    warnings = list(state.get("warnings", []))
    question = plan.get("knowledge_question") or f"How should I study {uc.get('display_tag')} effectively?"
    started = time.time()
    result = await retrieve_algorithm_knowledge(question, tag=uc.get("target_tag"), top_k=3)
    elapsed = int((time.time() - started) * 1000)
    knowledge = {
        "question": question,
        "answer": result.get("answer", ""),
        "llm_mode": result.get("llm_mode", "offline_extractive"),
        "grounded": result.get("grounded", False),
        "abstained": result.get("abstained", False),
        "citations": result.get("citations", []),
        "retrieved": result.get("retrieved", []),
    }
    trace = _add_trace(
        trace, "retrieve_algorithm_knowledge", "retrieval",
        f"question='{question[:140]}', tag={uc.get('target_tag')}, top_k=3",
        f"retrieved={len(knowledge['retrieved'])} passages, citations={len(knowledge['citations'])}, "
        f"grounded={knowledge['grounded']}, abstained={knowledge['abstained']}",
        "ok", elapsed,
    )
    if knowledge["abstained"]:
        warnings.append("The knowledge base returned no sufficiently relevant passage for this question.")
    return {"knowledge": knowledge, "trace": trace, "warnings": _dedupe(warnings)}


def _build_schedule(items: list[dict[str, Any]], display_tag: str, daily: int) -> list[dict[str, Any]]:
    names = "; ".join(f"{it['name']} ({it.get('rating')})" for it in items)
    return [
        {"day": 1, "focus": f"{display_tag} practice set",
         "activity": f"Solve {len(items)} recommended problem(s) in order: {names}. Spend 35-40 minutes on each before reading any hint."},
        {"day": 2, "focus": "Review and re-implement",
         "activity": "Re-implement the problem you found hardest without looking at notes; write down the key idea and one bug you fixed."},
        {"day": 3, "focus": f"{display_tag} consolidation",
         "activity": f"Solve {daily} new problem(s) in the same topic and a similar difficulty band, starting with one slightly easier warm-up."},
        {"day": 4, "focus": "Light review",
         "activity": "Review your notes from Days 1-3 and re-read the cited knowledge-base passages; optionally solve one problem from a familiar tag."},
        {"day": 5, "focus": "Timed virtual contest",
         "activity": "Run a 2-hour virtual contest to practise speed, implementation accuracy and stress management."},
        {"day": 6, "focus": "Upsolving",
         "activity": "Upsolve at least one problem from the virtual contest and note the technique you missed."},
        {"day": 7, "focus": "Reflection and plan update",
         "activity": "Record solved/attempted counts, submit feedback in the app, and generate the next study plan with an adjusted difficulty band."},
    ]


async def node_act(state: AgentState) -> dict[str, Any]:
    uc = state["user_context"]
    req = state["request"]
    trace = state.get("trace", [])
    warnings = list(state.get("warnings", []))
    step_names = _plan_step_names(state)
    recommendations = state.get("recommendations", [])
    knowledge = state.get("knowledge")
    plan_items = [r for r in recommendations if r.get("in_study_plan")] or recommendations[: int(uc.get("daily_problems", 3))]
    days = 7
    study_plan_doc: dict[str, Any] = {
        "user_id": uc.get("user_id", "guest"),
        "handle": uc.get("handle"),
        "title": f"{days}-day {uc.get('display_tag')} study plan",
        "target_tag": uc.get("target_tag"),
        "display_tag": uc.get("display_tag"),
        "daily_problems": int(uc.get("daily_problems", 3)),
        "days": days,
        "difficulty_min": uc.get("difficulty_min"),
        "difficulty_max": uc.get("difficulty_max"),
        "items": [{
            "rank": r["rank"], "problem_key": r["problem_key"], "name": r["name"], "url": r["url"],
            "rating": r.get("rating"), "tags": r.get("tags", []),
            "success_probability": r["success_probability"], "recommendation": r["recommendation"],
            "confidence": r["confidence"], "reason": r.get("reason", ""), "day": 1,
        } for r in plan_items],
        "schedule": _build_schedule(plan_items, uc.get("display_tag", ""), int(uc.get("daily_problems", 3))),
        "goal": uc.get("goal"),
        "notes": req.get("message"),
        "source_run_id": state.get("run_id"),
        "llm_mode": state.get("llm_mode", "offline_rules"),
    }
    saved_plan = state.get("saved_plan")
    report = state.get("report")
    if "save_study_plan" in step_names and plan_items:
        started = time.time()
        try:
            doc = await save_study_plan(study_plan_doc)
            saved_plan = {
                "plan_id": doc.get("plan_id"), "user_id": doc.get("user_id"), "title": doc.get("title"),
                "target_tag": doc.get("target_tag"), "daily_problems": doc.get("daily_problems"),
                "days": doc.get("days"), "items": doc.get("items", []),
                "schedule": doc.get("schedule", []), "created_at": doc.get("created_at"),
            }
            trace = _add_trace(trace, "save_study_plan", "action",
                               f"save plan '{study_plan_doc['title']}' with {len(plan_items)} problem(s) for user {uc.get('user_id')}",
                               f"saved to MongoDB plans collection, plan_id={saved_plan['plan_id']}", "ok",
                               int((time.time() - started) * 1000))
        except Exception as exc:
            logger.exception("save_study_plan failed")
            warnings.append(f"Could not save the study plan: {exc}")
            trace = _add_trace(trace, "save_study_plan", "action", "save study plan", f"failed: {exc}", "error",
                               int((time.time() - started) * 1000))
    if "generate_practice_report" in step_names and recommendations:
        started = time.time()
        try:
            knowledge_summary = None
            if knowledge:
                knowledge_summary = {
                    "question": knowledge.get("question"), "answer": knowledge.get("answer"),
                    "citations": knowledge.get("citations", []),
                }
            payload = {
                "user_context": uc, "request": req, "recommendations": recommendations,
                "knowledge": knowledge_summary, "study_plan": saved_plan or study_plan_doc,
                "plan_id": (saved_plan or {}).get("plan_id"), "run_id": state.get("run_id"),
                "warnings": warnings,
            }
            doc = await generate_practice_report(payload)
            report = {
                "report_id": doc.get("report_id"), "plan_id": doc.get("plan_id"),
                "title": doc.get("title"), "markdown": doc.get("markdown", ""),
                "created_at": doc.get("created_at"),
            }
            trace = _add_trace(trace, "generate_practice_report", "action",
                               f"generate Markdown report for {len(recommendations)} recommendation(s)",
                               f"saved report_id={report['report_id']} ({len(report['markdown'])} chars)", "ok",
                               int((time.time() - started) * 1000))
        except Exception as exc:
            logger.exception("generate_practice_report failed")
            warnings.append(f"Could not generate the practice report: {exc}")
            trace = _add_trace(trace, "generate_practice_report", "action", "generate report", f"failed: {exc}", "error",
                               int((time.time() - started) * 1000))
    return {"saved_plan": saved_plan, "report": report, "trace": trace, "warnings": _dedupe(warnings)}


def _synthesis_context(state: AgentState) -> dict[str, Any]:
    uc = state["user_context"]
    knowledge = state.get("knowledge") or {}
    action_results: dict[str, Any] = {}
    if state.get("saved_plan"):
        sp = state["saved_plan"]
        action_results["saved_plan"] = {
            "plan_id": sp.get("plan_id"), "title": sp.get("title"), "items": len(sp.get("items", [])),
            "schedule": sp.get("schedule", []),
        }
    if state.get("report"):
        rp = state["report"]
        action_results["report"] = {"report_id": rp.get("report_id"), "title": rp.get("title")}
    return {
        "user_context": uc,
        "recommendations": state.get("recommendations", []),
        "knowledge": {
            "question": knowledge.get("question"),
            "answer": knowledge.get("answer"),
            "citations": knowledge.get("citations", []),
            "grounded": knowledge.get("grounded"),
            "abstained": knowledge.get("abstained"),
        },
        "action_results": action_results,
        "warnings": state.get("warnings", []),
    }


async def node_compose(state: AgentState) -> dict[str, Any]:
    req = state["request"]
    uc = state["user_context"]
    trace = state.get("trace", [])
    warnings = list(state.get("warnings", []))
    context = _synthesis_context(state)
    llm = get_llm() if (uc.get("use_llm") and req.get("use_llm", True)) else None
    answer: str | None = None
    llm_mode = "offline_rules"
    started = time.time()
    if llm is not None:
        try:
            answer = llm.generate(
                build_synthesis_user_prompt(context),
                system_instruction=AGENT_SYSTEM_INSTRUCTION, temperature=0.2, max_output_tokens=1200,
            )
            llm_mode = "gemini"
            trace = _add_trace(trace, "gemini_synthesis", "reasoning", "synthesise answer from prediction + retrieval + action results",
                               f"generated {len(answer)} characters with {llm.model}", "ok", int((time.time() - started) * 1000))
        except Exception as exc:
            logger.warning("Gemini synthesis failed: %s", exc)
            warnings.append("Gemini answer synthesis failed; using the deterministic offline template instead.")
            answer = None
    if answer is None:
        answer = fallback.offline_answer(context)
        trace = _add_trace(trace, "offline_synthesis", "reasoning", "synthesise answer from prediction + retrieval + action results",
                           f"generated {len(answer)} characters with the deterministic template", "ok",
                           int((time.time() - started) * 1000))
    return {"answer": answer, "llm_mode": "gemini" if (llm_mode == "gemini" or state.get("llm_mode") == "gemini") else "offline_rules",
            "trace": trace, "warnings": _dedupe(warnings)}


async def node_finalize(state: AgentState) -> dict[str, Any]:
    uc = state["user_context"]
    run_id = state.get("run_id") or uuid.uuid4().hex
    created_at = state.get("created_at") or _iso_now()
    latency_ms = int((time.time() - state.get("started", time.time())) * 1000)
    knowledge = state.get("knowledge")
    record = {
        "run_id": run_id,
        "user_id": uc.get("user_id", "guest"),
        "request": state.get("request", {}),
        "user_context": uc,
        "plan_steps": (state.get("plan") or {}).get("steps", []),
        "planner": {k: v for k, v in (state.get("plan") or {}).items() if k != "steps"},
        "tool_calls": state.get("trace", []),
        "recommendations": state.get("recommendations", []),
        "knowledge": {k: knowledge.get(k) for k in ("question", "answer", "llm_mode", "grounded", "abstained", "citations")} if knowledge else None,
        "study_plan": state.get("saved_plan"),
        "report": ({k: state["report"].get(k) for k in ("report_id", "plan_id", "title", "created_at")} if state.get("report") else None),
        "answer": state.get("answer", ""),
        "warnings": state.get("warnings", []),
        "llm_mode": state.get("llm_mode", "offline_rules"),
        "latency_ms": latency_ms,
        "created_at": created_at,
    }
    try:
        await repo.save_agent_run(record)
    except Exception as exc:  # do not fail the user request if persistence fails
        logger.exception("Failed to persist agent run: %s", exc)
    return {"run_id": run_id, "created_at": created_at}


# --------------------------------------------------------------------------- graph
def _route_after_understand(state: AgentState) -> str:
    names = _plan_step_names(state)
    if "predict_problem_success" in names and state.get("candidates"):
        return "predict_candidates"
    return "compose_answer"


def _route_after_predict(state: AgentState) -> str:
    return "retrieve_knowledge" if "retrieve_algorithm_knowledge" in _plan_step_names(state) else "act"


def _route_after_retrieve(state: AgentState) -> str:
    names = _plan_step_names(state)
    if "save_study_plan" in names or "generate_practice_report" in names:
        return "act"
    return "compose_answer"


@lru_cache(maxsize=1)
def get_agent_graph():
    builder = StateGraph(AgentState)
    builder.add_node("understand_request", node_understand)
    builder.add_node("predict_candidates", node_predict)
    builder.add_node("retrieve_knowledge", node_retrieve)
    builder.add_node("act", node_act)
    builder.add_node("compose_answer", node_compose)
    builder.add_node("finalize", node_finalize)
    builder.add_edge(START, "understand_request")
    builder.add_conditional_edges("understand_request", _route_after_understand, {
        "predict_candidates": "predict_candidates", "compose_answer": "compose_answer"})
    builder.add_conditional_edges("predict_candidates", _route_after_predict, {
        "retrieve_knowledge": "retrieve_knowledge", "act": "act"})
    builder.add_conditional_edges("retrieve_knowledge", _route_after_retrieve, {
        "act": "act", "compose_answer": "compose_answer"})
    builder.add_edge("act", "compose_answer")
    builder.add_edge("compose_answer", "finalize")
    builder.add_edge("finalize", END)
    return builder.compile()


async def run_agent(request: AgentChatRequest) -> dict[str, Any]:
    normalized = normalize_request(request)
    started = time.time()
    run_id = uuid.uuid4().hex
    initial: AgentState = {
        "run_id": run_id, "request": normalized, "candidates": [],
        "trace": [], "warnings": [], "started": started, "created_at": _iso_now(),
        "llm_mode": "offline_rules",
    }
    graph = get_agent_graph()
    final_state: dict[str, Any] = await graph.ainvoke(initial, {"recursion_limit": 30})
    uc = final_state.get("user_context", {})
    knowledge = final_state.get("knowledge")
    knowledge_summary = None
    if knowledge:
        knowledge_summary = {
            "question": knowledge.get("question", ""), "answer": knowledge.get("answer", ""),
            "llm_mode": knowledge.get("llm_mode", "offline_extractive"),
            "citations": knowledge.get("citations", []),
        }
    response = {
        "run_id": final_state.get("run_id", run_id),
        "user_id": uc.get("user_id", "guest"),
        "status": "completed",
        "llm_mode": final_state.get("llm_mode", "offline_rules"),
        "request": normalized,
        "user_context": {k: v for k, v in uc.items() if k != "tag_stats"},
        "plan_steps": (final_state.get("plan") or {}).get("steps", []),
        "tool_calls": to_jsonable(final_state.get("trace", [])),
        "recommendations": final_state.get("recommendations", []),
        "knowledge": knowledge_summary,
        "study_plan": final_state.get("saved_plan"),
        "report": final_state.get("report"),
        "answer": final_state.get("answer", ""),
        "warnings": final_state.get("warnings", []),
        "created_at": final_state.get("created_at"),
        "latency_ms": int((time.time() - started) * 1000),
    }
    return response
