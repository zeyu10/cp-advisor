#!/usr/bin/env python
"""End-to-end smoke check against running backend (and optional frontend).

Usage (after starting backend on port 8000 and frontend on 8501):
    python scripts/e2e_check.py --backend http://127.0.0.1:8000 --frontend http://127.0.0.1:8501

Verifies: health, prediction endpoint, RAG answers with citations (incl. an
unanswerable control question), the full LangGraph agent workflow with all four
tools, persistence in MongoDB (plans, reports, history, predictions, feedback),
insights endpoints and the frontend health/page.  Results are saved to
data/eval/e2e_results.json.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
CHECKS: list[dict] = []


def check(name: str, condition: bool, detail: str = "") -> bool:
    CHECKS.append({"name": name, "passed": bool(condition), "detail": detail[:400]})
    print(f"[{'PASS' if condition else 'FAIL'}] {name}" + (f" — {detail[:200]}" if detail else ""), flush=True)
    return bool(condition)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", default="http://127.0.0.1:8000")
    parser.add_argument("--frontend", default="http://127.0.0.1:8501")
    parser.add_argument("--skip-frontend", action="store_true")
    args = parser.parse_args()
    base = args.backend.rstrip("/")
    t_start = time.time()

    # 1. health
    try:
        r = requests.get(f"{base}/health", timeout=30)
        health = r.json()
        comps = health.get("components", {})
        check("GET /health returns ok", r.status_code == 200 and health.get("status") == "ok", json.dumps(comps)[:300])
        check("model ready", comps.get("model", {}).get("ready") is True)
        check("vector store has chunks", comps.get("vector_store", {}).get("chunks", 0) > 100,
              f"chunks={comps.get('vector_store', {}).get('chunks')}")
        check("database reachable", comps.get("database", {}).get("ok") is True, comps.get("database", {}).get("mode", ""))
    except Exception as exc:
        print("Backend unreachable:", exc)
        return 2

    # 2. prediction (exact plan sample)
    sample_predict = {
        "user_rating": 1800, "problem_rating": 1900, "tag": "dynamic programming",
        "user_tag_acceptance_rate": 0.42, "user_tag_attempt_count": 35, "user_overall_acceptance_rate": 0.61,
    }
    r = requests.post(f"{base}/predict", json=sample_predict, timeout=60)
    pred = r.json() if r.status_code == 200 else {}
    check("POST /predict sample request", r.status_code == 200 and 0 <= pred.get("success_probability", -1) <= 1,
          json.dumps({k: pred.get(k) for k in ("success_probability", "recommendation", "confidence", "model_version")}))

    # 3. RAG sample questions
    questions = [
        "How should states be defined in dynamic programming?",
        "What is the typical time complexity of interval DP?",
        "What are common causes of array out-of-bounds errors in competitive programming?",
        "What types of graphs is Dijkstra's algorithm suitable for?",
        "When should I use binary search on the answer?",
    ]
    rag_results = []
    for q in questions:
        r = requests.post(f"{base}/rag/query", json={"question": q, "top_k": 3, "use_llm": True}, timeout=120)
        body = r.json() if r.status_code == 200 else {}
        # grounded: the answer must contain at least one inline [n] citation that matches a returned source
        inline_cites = [int(n) for n in re.findall(r"\[(\d+)\]", body.get("answer", ""))]
        cites_valid = all(1 <= n <= len(body.get("citations", [])) for n in inline_cites) and len(inline_cites) >= 1
        ok = (r.status_code == 200 and not body.get("abstained") and len(body.get("citations", [])) >= 1
              and bool(body.get("grounded")) and cites_valid)
        rag_results.append({"question": q, "ok": ok, "llm_mode": body.get("llm_mode"), "citations": len(body.get("citations", [])),
                            "top_score": (body.get("retrieved") or [{}])[0].get("score")})
        check(f"RAG: {q[:58]}", ok, f"mode={body.get('llm_mode')} citations={len(body.get('citations', []))}")
    r = requests.post(f"{base}/rag/query", json={"question": "How do I configure a MongoDB replica set on Kubernetes?", "top_k": 3, "use_llm": True}, timeout=120)
    control = r.json() if r.status_code == 200 else {}
    check("RAG abstains on out-of-domain question", r.status_code == 200 and control.get("abstained") is True,
          f"abstained={control.get('abstained')}")

    # 4. Agent end-to-end
    profiles_path = ROOT / "data" / "processed" / "user_profiles.json"
    handle = "tourist"
    if profiles_path.exists():
        profiles = json.loads(profiles_path.read_text(encoding="utf-8"))
        # Prefer a stored learner close to rating 1800 with substantial dp history so the example mirrors the plan.
        candidates = []
        for h, p in profiles.items():
            stats = (p.get("tag_stats") or {}).get("dp")
            if p.get("rating") and 1700 <= p["rating"] <= 1900 and stats and stats.get("attempts", 0) >= 20 and p.get("contests_participated", 0) >= 5:
                candidates.append((abs(p["rating"] - 1800), -stats["attempts"], h))
        if candidates:
            handle = sorted(candidates)[0][2]
        else:
            fallback = [(h, p) for h, p in profiles.items()
                        if p.get("rating") and 1500 <= p["rating"] <= 2100 and (p.get("tag_stats") or {}).get("dp")]
            if fallback:
                handle = sorted(fallback, key=lambda kv: -kv[1]["rating"])[0][1]["handle"]
    agent_payload = {
        "handle": handle, "target_tag": "dynamic programming", "user_rating": 1800,
        "difficulty_min": 1800, "difficulty_max": 2100, "daily_problems": 3, "top_k": 5,
        "goal": "Prepare for the next Div. 2 contest and strengthen interval DP",
        "message": "Target tag: dynamic programming. Please recommend practice problems with explanations.",
        "save_plan": True, "generate_report": True, "use_llm": True,
    }
    t0 = time.time()
    r = requests.post(f"{base}/agent/chat", json=agent_payload, timeout=300)
    agent = r.json() if r.status_code == 200 else {}
    check("POST /agent/chat returns 200", r.status_code == 200, str(agent.get("detail", ""))[:200] if r.status_code != 200 else "")
    tools = [c.get("tool") for c in agent.get("tool_calls", [])]
    for tool_name in ("predict_problem_success", "retrieve_algorithm_knowledge", "save_study_plan", "generate_practice_report"):
        check(f"agent called tool '{tool_name}'", tool_name in tools, f"tools={tools}")
    recs = agent.get("recommendations", [])
    check("agent returned 5 ranked recommendations", len(recs) == 5, f"count={len(recs)}")
    if recs:
        check("recommendation fields present",
              all(k in recs[0] for k in ("success_probability", "recommendation", "confidence", "reason", "url")),
              json.dumps({k: recs[0].get(k) for k in ("name", "rating", "success_probability", "recommendation", "confidence")}))
        check("in-study-plan marks 3 problems", sum(1 for x in recs if x.get("in_study_plan")) == 3)
    check("agent knowledge has citations", bool((agent.get("knowledge") or {}).get("citations")))
    check("agent saved study plan", bool((agent.get("study_plan") or {}).get("plan_id")), (agent.get("study_plan") or {}).get("plan_id", ""))
    check("agent generated practice report", "Practice Report" in (agent.get("report") or {}).get("markdown", ""))
    check("agent final answer non-trivial", len(agent.get("answer", "")) > 150 and "##" in agent.get("answer", ""))

    user_id = agent.get("user_id", "guest")
    r = requests.get(f"{base}/plans/{user_id}", timeout=30)
    check("GET /plans/{user_id} contains the new plan", r.status_code == 200 and r.json().get("count", 0) >= 1,
          f"count={r.json().get('count') if r.status_code == 200 else 'n/a'}")
    report_id = (agent.get("report") or {}).get("report_id")
    if report_id:
        r = requests.get(f"{base}/reports/{report_id}", timeout=30)
        check("GET /reports/{report_id} returns markdown", r.status_code == 200 and len(r.json().get("markdown", "")) > 500)
    r = requests.get(f"{base}/history", timeout=30)
    check("GET /history lists the agent run", r.status_code == 200 and r.json().get("count", 0) >= 1)
    r = requests.get(f"{base}/predictions", timeout=30)
    check("predictions persisted in MongoDB", r.status_code == 200 and r.json().get("count", 0) >= 1,
          f"count={r.json().get('count') if r.status_code == 200 else 'n/a'}")
    r = requests.post(f"{base}/feedback", json={"user_id": user_id, "plan_id": (agent.get("study_plan") or {}).get("plan_id"),
                                                "run_id": agent.get("run_id"), "rating": 5, "comment": "E2E check feedback"}, timeout=30)
    check("POST /feedback persists feedback", r.status_code == 200 and bool(r.json().get("feedback_id")))
    r = requests.get(f"{base}/questions", params={"tag": "dp", "min_rating": 1800, "max_rating": 2100, "limit": 5}, timeout=30)
    check("GET /questions returns dp candidates", r.status_code == 200 and r.json().get("count", 0) >= 1)
    r = requests.get(f"{base}/insights/summary", timeout=30)
    ins = r.json() if r.status_code == 200 else {}
    check("GET /insights/summary available", r.status_code == 200 and ins.get("available") is True)
    figs = ins.get("figures", [])
    if figs:
        r = requests.get(f"{base}/insights/figures/{figs[0]['file']}", timeout=30)
        check("GET /insights/figures serves PNG", r.status_code == 200 and r.headers.get("content-type", "").startswith("image/png"))
    r = requests.get(f"{base}/rag/evaluation", timeout=30)
    ev = r.json() if r.status_code == 200 else {}
    check("GET /rag/evaluation available", r.status_code == 200 and ev.get("available") is True,
          json.dumps(ev.get("summary", {}))[:200])
    r = requests.get(f"{base}/agent/tools", timeout=30)
    check("GET /agent/tools lists 4 tools", r.status_code == 200 and len(r.json().get("tools", [])) == 4)

    # 5. frontend
    if not args.skip_frontend:
        try:
            r = requests.get(args.frontend.rstrip("/") + "/healthz", timeout=20)
            check("Frontend health", r.status_code == 200 and "ok" in r.text.lower(), r.text[:80])
            r = requests.get(args.frontend.rstrip("/"), timeout=30)
            check("Frontend page loads", r.status_code == 200 and "CP Advisor" in r.text)
        except Exception as exc:
            check("Frontend reachable", False, str(exc))

    passed = sum(1 for c in CHECKS if c["passed"])
    failed = len(CHECKS) - passed
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "backend": base, "frontend": None if args.skip_frontend else args.frontend,
        "total_checks": len(CHECKS), "passed": passed, "failed": failed,
        "duration_seconds": round(time.time() - t_start, 1),
        "llm_mode": agent.get("llm_mode"), "agent_run_id": agent.get("run_id"),
        "agent_latency_ms": agent.get("latency_ms"),
        "predict_sample": pred,
        "agent_handle": handle,
        "agent_user_context": agent.get("user_context", {}),
        "agent_recommendations": recs,
        "agent_plan_steps": agent.get("plan_steps", []),
        "agent_plan_id": (agent.get("study_plan") or {}).get("plan_id"),
        "agent_report_id": (agent.get("report") or {}).get("report_id"),
        "agent_report_title": (agent.get("report") or {}).get("title"),
        "agent_report_chars": len((agent.get("report") or {}).get("markdown", "")),
        "agent_answer": agent.get("answer", ""),
        "agent_answer_chars": len(agent.get("answer", "")),
        "agent_warnings": agent.get("warnings", []),
        "agent_knowledge": {
            "question": (agent.get("knowledge") or {}).get("question"),
            "citations": (agent.get("knowledge") or {}).get("citations", []),
            "answer": (agent.get("knowledge") or {}).get("answer", ""),
        },
        "sample_recommendation": recs[0] if recs else None,
        "checks": CHECKS,
        "rag_results": rag_results,
        "agent_tool_calls": agent.get("tool_calls", []),
    }
    out = ROOT / "data" / "eval" / "e2e_results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"\nE2E summary: {passed}/{len(CHECKS)} checks passed in {summary['duration_seconds']}s -> {out}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
