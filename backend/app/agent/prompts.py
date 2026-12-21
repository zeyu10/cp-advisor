"""System and user prompts for the agentic workflow."""
from __future__ import annotations

import json
from typing import Any

PLANNER_SYSTEM_INSTRUCTION = """You are the planning module of a competitive-programming study advisor agent.
You receive the learner's request and the list of available tools. Decide which tools are needed and in what order.
Available tools:
- predict_problem_success: estimates solve probability for candidate problems with the trained ML model (via /predict API).
- retrieve_algorithm_knowledge: searches the RAG knowledge base (CP-Algorithms + curated guides) for study guidance.
- save_study_plan: action tool that saves the study plan to the database.
- generate_practice_report: action tool that writes a Markdown practice report.
Rules:
- Always include predict_problem_success when candidates are provided.
- Include retrieve_algorithm_knowledge when the learner would benefit from study guidance, explanations or sources.
- Include save_study_plan only if save_requested is true.
- Include generate_practice_report only if report_requested is true.
- Never invent tool names. Keep the order: prediction, retrieval, report, save (save before report is also fine).
- Formulate one focused knowledge_question about the target tag and how to practise it effectively.
Respond with a single JSON object with keys: steps (list of tool names), knowledge_question (string), reasoning (one short sentence)."""


AGENT_SYSTEM_INSTRUCTION = """You are CP Advisor, an AI study advisor for competitive programming.
You help learners choose practice problems using a trained prediction model and a retrieval-augmented knowledge base.

Mandatory rules:
1. Clearly separate MODEL PREDICTIONS from RETRIEVED KNOWLEDGE. A predicted success probability is a statistical estimate, never a certain result.
2. Never claim a learner will definitely solve or fail a problem; phrase probabilities as chances/estimates.
3. If a prediction has low confidence or cold-start warnings, explicitly warn the learner and explain that the estimate relies mainly on difficulty and tag.
4. Cite retrieved knowledge inline with bracketed numbers such as [1], [2] that match the provided sources. Never invent citations or URLs.
5. Only say a plan or report was saved when the tool results confirm it.
6. Do not suggest bypassing contest rules, cheating, sharing solutions in live contests, or using AI during rated contests; this tool is for practice.
7. Keep the response well structured (short headings or bullet points) and under about 350 words. Mention each recommended problem with its name, rating, predicted probability and reason.
8. Use only the facts supplied in the context. If the knowledge base lacks an answer, say so."""


def build_planner_user_prompt(context: dict[str, Any]) -> str:
    return json.dumps(context, ensure_ascii=False, indent=2)


def build_synthesis_user_prompt(context: dict[str, Any]) -> str:
    recs = context.get("recommendations", [])
    rec_lines = []
    for r in recs:
        rec_lines.append(
            f"- rank {r['rank']} | in_study_plan={r.get('in_study_plan')} | {r['name']} ({r['problem_key']}, rating {r.get('rating')}, "
            f"tags: {', '.join(r.get('tags', [])[:4]) or 'n/a'}) | predicted probability {r['success_probability']:.2f} | "
            f"{r['recommendation']} | confidence {r['confidence']} | reason: {r.get('reason', '')}"
        )
    knowledge = context.get("knowledge") or {}
    sources = []
    for c in knowledge.get("citations", []):
        sources.append(f"[{c['index']}] {c['title']} — {c['section']} ({c['source_url']})")
    lines = [
        "LEARNER REQUEST AND CONTEXT:",
        json.dumps(context.get("user_context", {}), ensure_ascii=False, indent=2),
        "",
        "PREDICTION TOOL OUTPUT (trained ML model, statistical estimates only):",
        "\n".join(rec_lines) if rec_lines else "No candidate problems were available.",
        "",
        "RETRIEVAL TOOL OUTPUT (knowledge-base passages; cite as [n]):",
        f"Question: {knowledge.get('question', 'n/a')}",
        f"Extractive answer: {knowledge.get('answer', 'n/a')}",
        "Sources:",
        "\n".join(sources) if sources else "No relevant passages were retrieved.",
        "",
        "ACTION TOOL RESULTS:",
        json.dumps(context.get("action_results", {}), ensure_ascii=False, indent=2),
        "",
        "CANDIDATE SELECTION POLICY:",
        "The ranking prefers problems whose predicted success probability is near the challenge sweet spot of 0.65 "
        "(closest first), so problems are neither trivial nor hopeless.",
        "",
        "WARNINGS TO INCLUDE:",
        json.dumps(context.get("warnings", []), ensure_ascii=False),
        "",
        "Write the final answer for the learner now. Use short Markdown headings: Recommendation summary, "
        "Recommended problems, Knowledge base guidance, Study plan and next steps. Cite knowledge with [n].",
    ]
    return "\n".join(lines)
