"""Deterministic offline helpers: request parsing, rule-based planning and answer synthesis.

These functions are used when GEMINI_API_KEY is not configured or when a Gemini
call fails, so the agent and the whole application remain fully testable offline.
The output is clearly labelled (llm_mode = "offline_rules" / "offline_extractive").
"""
from __future__ import annotations

import json
import re
from typing import Any

from backend.app.model.features import TAG_ALIASES, TOP_TAGS, canonical_tag


# --------------------------------------------------------------------------- parsing
def parse_message_fields(message: str | None) -> dict[str, Any]:
    """Best-effort extraction of request fields from a free-text message."""
    if not message:
        return {}
    text = message.strip()
    out: dict[str, Any] = {}

    m = re.search(r"(?:user(?:name)?|handle|username)\s*[:=]?\s*([A-Za-z0-9_.\-]{2,40})", text, flags=re.I)
    if m:
        out["handle"] = m.group(1).strip(".,;")

    m = re.search(r"(?:current\s+)?rating\s*[:=]?\s*(\d{3,4})", text, flags=re.I)
    if m:
        out["user_rating"] = int(m.group(1))
    else:
        m = re.search(r"\brated\s+(\d{3,4})\b", text, flags=re.I)
        if m:
            out["user_rating"] = int(m.group(1))

    m = re.search(r"(\d{3,4})\s*(?:-|–|—|to)\s*(\d{3,4})", text)
    if m:
        lo, hi = int(m.group(1)), int(m.group(2))
        if 400 <= lo < hi <= 4500:
            out["difficulty_min"], out["difficulty_max"] = lo, hi

    m = re.search(r"(?:daily|per day|each day|每天|每日)\D{0,10}(\d{1,2})", text, flags=re.I) or \
        re.search(r"(\d{1,2})\s*(?:problems?|questions?)\s*(?:per day|a day|daily|each day)", text, flags=re.I)
    if m:
        n = int(m.group(1))
        if 1 <= n <= 6:
            out["daily_problems"] = n

    m = re.search(r"goal\s*[:=]\s*([^\n]{3,300})", text, flags=re.I)
    if m:
        out["goal"] = m.group(1).strip()

    # target tag: prefer explicit "target tag/topic:" then scan aliases
    target = None
    m = re.search(r"(?:target|goal|topic|focus)\s*(?:tag|topic|algorithm|area)?\s*[:=]\s*([A-Za-z][A-Za-z \-/]{1,40})", text, flags=re.I)
    if m:
        cand = canonical_tag(m.group(1))
        if cand:
            target = cand
    if target is None:
        lowered = text.lower()
        alias_keys = sorted(TAG_ALIASES.keys(), key=len, reverse=True)
        for alias in alias_keys:
            if alias == "dp":
                if re.search(r"\bdp\b", lowered):
                    target = "dp"
                    break
            elif re.search(r"\b" + re.escape(alias) + r"\b", lowered):
                target = TAG_ALIASES[alias]
                break
    if target:
        out["target_tag"] = target
    return out


# --------------------------------------------------------------------------- planning
def offline_plan(request: dict[str, Any], have_candidates: bool, allow_save: bool) -> dict[str, Any]:
    steps: list[dict[str, str]] = []
    tag = request.get("target_tag") or "the target topic"
    if have_candidates:
        steps.append({
            "tool": "predict_problem_success", "category": "prediction",
            "title": "Predict solve probability for each candidate",
            "reason": "Candidates are available, so the model evaluates each one through the /predict API.",
        })
        steps.append({
            "tool": "retrieve_algorithm_knowledge", "category": "retrieval",
            "title": "Retrieve study guidance for the target tag",
            "reason": f"A focused knowledge question about '{tag}' grounds the advice in citable passages.",
        })
    if request.get("generate_report", True) and have_candidates:
        steps.append({
            "tool": "generate_practice_report", "category": "action",
            "title": "Generate a Markdown practice report",
            "reason": "The learner requested a report; it is saved in MongoDB for later review.",
        })
    if request.get("save_plan", True) and allow_save and have_candidates:
        steps.append({
            "tool": "save_study_plan", "category": "action",
            "title": "Save the study plan",
            "reason": "The learner consented to saving the plan; it is stored in the plans collection.",
        })
    knowledge_question = request.get("knowledge_question") or (
        f"How should I study and practise {tag} problems effectively, and what should I focus on first?"
    )
    return {
        "steps": steps,
        "knowledge_question": knowledge_question,
        "reasoning": "Rule-based plan: predict first, retrieve guidance, then save/report when requested.",
        "planned_by": "offline_rules",
    }


# --------------------------------------------------------------------------- synthesis
def offline_answer(context: dict[str, Any]) -> str:
    uc = context.get("user_context", {})
    recommendations = context.get("recommendations", [])
    knowledge = context.get("knowledge") or {}
    plan_info = context.get("action_results", {})
    warnings = context.get("warnings", [])
    display_tag = uc.get("display_tag") or uc.get("target_tag") or "target topic"
    lines: list[str] = []
    lines.append("## Recommendation summary")
    handle_txt = uc.get("handle") or "guest"
    lines.append(
        f"Learner: **{handle_txt}** (rating {uc.get('user_rating')}, source: {uc.get('rating_source', 'request')}). "
        f"Target topic: **{display_tag}**; difficulty band **{uc.get('difficulty_min')}-{uc.get('difficulty_max')}**; "
        f"daily goal: **{uc.get('daily_problems')}** problem(s)."
    )
    if not recommendations:
        lines.append(
            "No candidate problems matched the requested tag and difficulty band, so no prediction could be made. "
            "Try widening the band or choosing one of the supported topics (for example dp, graphs, greedy, binary search, data structures, math, trees)."
        )
        if knowledge.get("answer"):
            lines.append("\n## Knowledge base guidance")
            lines.append(knowledge["answer"])
        return "\n".join(lines)
    lines.append("")
    lines.append(
        "The probabilities below are **statistical estimates from the trained model**, not guarantees of contest performance."
    )
    lines.append("")
    lines.append("## Recommended problems")
    for r in recommendations:
        star = " **(in study plan)**" if r.get("in_study_plan") else ""
        lines.append(
            f"{r['rank']}. **{r['name']}** ({r['problem_key']}, rating {r.get('rating')}) — predicted success probability "
            f"**{r['success_probability']:.0%}**, {r['recommendation']}, {r['confidence']} confidence{star}. {r.get('reason', '')}"
        )
    lines.append("")
    lines.append("## Knowledge base guidance")
    if knowledge.get("answer"):
        lines.append(knowledge["answer"])
        citations = knowledge.get("citations", [])
        if citations:
            lines.append("")
            lines.append("Sources:")
            for c in citations:
                lines.append(f"- [{c['index']}] {c['title']} — {c['section']} ({c['source_url']})")
    else:
        lines.append("No knowledge passages were retrieved for this request.")
    lines.append("")
    lines.append("## Study plan and next steps")
    sp = plan_info.get("saved_plan")
    if sp:
        items = sp.get("items", [])
        item_count = items if isinstance(items, int) else len(items or [])
        lines.append(
            f"The {item_count}-problem study plan **{sp.get('title')}** was saved to the database "
            f"(plan id `{sp.get('plan_id')}`)."
        )
        if sp.get("schedule"):
            for day in sp["schedule"][:3]:
                lines.append(f"- Day {day['day']} — {day['focus']}: {day['activity']}")
            lines.append(f"- …plus {max(0, len(sp.get('schedule', [])) - 3)} more days in the saved plan.")
    else:
        lines.append("The study plan was not saved (saving was disabled or unavailable).")
    rep = plan_info.get("report")
    if rep:
        lines.append(f"A Markdown practice report was generated and stored (report id `{rep.get('report_id')}`).")
    if warnings:
        lines.append("")
        lines.append("## Confidence warnings")
        for w in warnings:
            lines.append(f"- {w}")
    lines.append("")
    lines.append("Fair play: use this guidance for practice outside live contests.")
    return "\n".join(lines)


def extract_json(text: str) -> dict[str, Any] | None:
    try:
        return json.loads(text)
    except Exception:
        return None


def supported_tip() -> str:
    return "Supported topics include: " + ", ".join(TOP_TAGS[:12]) + ", and more."
