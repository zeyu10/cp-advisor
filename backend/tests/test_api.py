"""Integration tests for the CP Advisor backend (offline modes).

Run with:  .venv\\Scripts\\python -m pytest backend/tests -q
These tests use mongomock-motor, embedded Qdrant and the deterministic offline
planner so no API key or external service is required.  Tests are skipped when
the trained model or chunk corpus has not been generated yet.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.skipif(
    not (ROOT / "models" / "problem_success_model.joblib").exists(),
    reason="trained model artefacts not found (run the notebook first)",
)


@pytest.fixture(scope="module")
def client():
    from backend.app.main import app

    with TestClient(app) as test_client:
        yield test_client


def test_feature_engineering_contract():
    from backend.app.model.features import ALL_MODEL_FEATURES, build_model_frame, payload_to_record

    payload = {
        "user_rating": 1800, "problem_rating": 1900, "tag": "dynamic programming",
        "user_tag_acceptance_rate": 0.42, "user_tag_attempt_count": 35,
        "user_overall_acceptance_rate": 0.61,
    }
    rec = payload_to_record(payload)
    assert rec["tag"] == "dp"
    frame = build_model_frame(pd.DataFrame([rec]))
    assert list(frame.columns) == ALL_MODEL_FEATURES
    row = frame.iloc[0]
    assert row["rating_diff"] == pytest.approx(-100.0)
    assert row["log_tag_attempt_count"] == pytest.approx(3.5835, abs=1e-3)
    assert row["tag__dp"] == 1.0
    assert row["tag__graphs"] == 0.0


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["components"]["model"]["ready"] is True
    assert data["components"]["vector_store"]["chunks"] > 0


def test_predict_sample_request(client):
    payload = {
        "user_rating": 1800, "problem_rating": 1900, "tag": "dynamic programming",
        "user_tag_acceptance_rate": 0.42, "user_tag_attempt_count": 35,
        "user_overall_acceptance_rate": 0.61,
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert 0.0 <= data["success_probability"] <= 1.0
    assert data["recommendation"] in {"Suitable", "Challenging", "Too Difficult", "Too Easy"}
    assert data["confidence"] in {"High", "Medium", "Low"}
    assert data["model_version"] == "v1.0"
    assert data["prediction_id"]
    # validation error path
    bad = client.post("/predict", json={"user_rating": 1800})
    assert bad.status_code == 422


def test_predict_cold_start_handle(client):
    resp = client.post("/predict", json={
        "user_rating": 1500, "problem_rating": 1600, "tag": "graphs",
        "handle": "definitely_unknown_handle_xyz",
    })
    assert resp.status_code == 200
    data = resp.json()
    assert data["cold_start"] is True
    assert data["confidence"] == "Low"
    assert any("Cold start" in w for w in data["warnings"])


def test_rag_query_returns_citations(client):
    resp = client.post("/rag/query", json={
        "question": "What types of graphs is Dijkstra's algorithm suitable for?",
        "top_k": 3, "use_llm": False,
    })
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["abstained"] is False
    assert len(data["citations"]) >= 1
    assert "[1]" in data["answer"]
    assert data["llm_mode"] == "offline_extractive"
    assert data["grounded"] is True
    assert data["query_id"]


def test_agent_chat_end_to_end_offline(client):
    resp = client.post("/agent/chat", json={
        "handle": None, "target_tag": "greedy", "user_rating": 1500,
        "difficulty_min": 1500, "difficulty_max": 1800, "daily_problems": 2, "top_k": 3,
        "save_plan": True, "generate_report": True, "use_llm": False,
        "message": "Recommend practice problems and how to study greedy problems.",
    })
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["status"] == "completed"
    assert data["llm_mode"] == "offline_rules"
    tools = [c["tool"] for c in data["tool_calls"]]
    assert "predict_problem_success" in tools
    assert "retrieve_algorithm_knowledge" in tools
    assert "save_study_plan" in tools
    assert "generate_practice_report" in tools
    assert 1 <= len(data["recommendations"]) <= 3
    rec = data["recommendations"][0]
    assert 0.0 <= rec["success_probability"] <= 1.0
    assert rec["confidence"] in {"High", "Medium", "Low"}
    assert rec["in_study_plan"] is True
    assert data["knowledge"] and data["knowledge"]["citations"]
    assert data["study_plan"] and data["study_plan"]["plan_id"]
    assert data["report"] and data["report"]["markdown"].startswith("# Practice Report")
    assert len(data["answer"]) > 100
    assert any("Cold start" in w for w in data["warnings"])

    # records were persisted
    plans = client.get(f"/plans/{data['user_id']}")
    assert plans.status_code == 200 and plans.json()["count"] >= 1
    report = client.get(f"/reports/{data['report']['report_id']}")
    assert report.status_code == 200
    history = client.get("/history")
    assert history.status_code == 200 and history.json()["count"] >= 1
    run_detail = client.get(f"/history/{data['run_id']}")
    assert run_detail.status_code == 200 and run_detail.json()["answer"] == data["answer"]
    preds = client.get("/predictions")
    assert preds.status_code == 200 and preds.json()["count"] >= 1


def test_agent_message_parsing(client):
    resp = client.post("/agent/chat", json={
        "message": "Username: colduser123, Target tag: dynamic programming, Current Rating: 1600, "
                   "difficulty 1700-2000, daily 2 problems. Please recommend a study plan.",
        "save_plan": False, "generate_report": True, "top_k": 2, "use_llm": False,
    })
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["request"]["target_tag"] == "dp"
    assert data["request"]["user_rating"] == 1600
    assert data["request"]["difficulty_min"] == 1700
    assert data["request"]["difficulty_max"] == 2000
    assert data["study_plan"] is None
    assert data["report"] is not None
    assert data["user_id"] == "colduser123"


def test_agent_requires_tag(client):
    resp = client.post("/agent/chat", json={"user_rating": 1500, "message": "help me please"})
    assert resp.status_code == 422


def test_records_and_catalog_endpoints(client):
    q = client.get("/questions", params={"tag": "dp", "min_rating": 1800, "max_rating": 2100, "limit": 5})
    assert q.status_code == 200
    body = q.json()
    assert body["count"] >= 1
    assert all(item["rating"] >= 1800 and item["rating"] <= 2100 for item in body["items"])

    fb = client.post("/feedback", json={"user_id": "guest", "rating": 5, "comment": "helpful"})
    assert fb.status_code == 200 and fb.json()["feedback_id"]
    fb_list = client.get("/feedback")
    assert fb_list.status_code == 200 and fb_list.json()["count"] >= 1

    plan = client.post("/plans", json={"user_id": "unit_test", "title": "Manual plan", "items": []})
    assert plan.status_code == 200 and plan.json()["plan_id"]
    got = client.get(f"/plans/detail/{plan.json()['plan_id']}")
    assert got.status_code == 200 and got.json()["title"] == "Manual plan"

    tools = client.get("/agent/tools")
    assert tools.status_code == 200 and len(tools.json()["tools"]) == 4
    docs = client.get("/rag/documents")
    assert docs.status_code == 200 and docs.json()["count"] >= 30
