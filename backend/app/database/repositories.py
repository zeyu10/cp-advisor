"""Small repository helpers that persist application data in MongoDB collections."""
from __future__ import annotations

from typing import Any

from backend.app.config import get_settings
from backend.app.database.mongo import database, to_jsonable, utcnow


async def save_prediction(record: dict[str, Any]) -> dict[str, Any]:
    doc = {**record, "created_at": utcnow()}
    res = await database.col("predictions").insert_one(doc)
    doc["_id"] = res.inserted_id
    return doc


async def list_predictions(limit: int = 20) -> list[dict[str, Any]]:
    cursor = database.col("predictions").find({}).sort("created_at", -1).limit(limit)
    return [to_jsonable(d) async for d in cursor]


async def save_rag_query(record: dict[str, Any]) -> dict[str, Any]:
    doc = {**record, "created_at": utcnow()}
    res = await database.col("rag_queries").insert_one(doc)
    doc["_id"] = res.inserted_id
    return doc


async def list_rag_queries(limit: int = 20) -> list[dict[str, Any]]:
    cursor = database.col("rag_queries").find({}).sort("created_at", -1).limit(limit)
    return [to_jsonable(d) async for d in cursor]


async def save_agent_run(record: dict[str, Any]) -> dict[str, Any]:
    doc = {**record, "created_at": utcnow()}
    res = await database.col("agent_runs").insert_one(doc)
    doc["_id"] = res.inserted_id
    return doc


async def update_agent_run(run_id: str, patch: dict[str, Any]) -> None:
    from bson import ObjectId

    await database.col("agent_runs").update_one({"_id": ObjectId(run_id)}, {"$set": patch})


async def list_agent_runs(limit: int = 20) -> list[dict[str, Any]]:
    cursor = database.col("agent_runs").find({}).sort("created_at", -1).limit(limit)
    return [to_jsonable(d) async for d in cursor]


async def get_agent_run(run_id: str) -> dict[str, Any] | None:
    from bson import ObjectId

    doc = None
    try:
        doc = await database.col("agent_runs").find_one({"_id": ObjectId(run_id)})
    except Exception:
        doc = None
    if doc is None:
        doc = await database.col("agent_runs").find_one({"run_id": run_id})
    return to_jsonable(doc) if doc else None


async def save_plan(record: dict[str, Any]) -> dict[str, Any]:
    doc = {**record, "created_at": utcnow(), "status": record.get("status", "active")}
    res = await database.col("plans").insert_one(doc)
    doc["_id"] = res.inserted_id
    return doc


async def list_plans_for_user(user_id: str, limit: int = 20) -> list[dict[str, Any]]:
    cursor = database.col("plans").find({"user_id": user_id}).sort("created_at", -1).limit(limit)
    return [to_jsonable(d) async for d in cursor]


async def list_plans(limit: int = 20) -> list[dict[str, Any]]:
    cursor = database.col("plans").find({}).sort("created_at", -1).limit(limit)
    return [to_jsonable(d) async for d in cursor]


async def get_plan(plan_id: str) -> dict[str, Any] | None:
    from bson import ObjectId

    try:
        doc = await database.col("plans").find_one({"_id": ObjectId(plan_id)})
    except Exception:
        doc = await database.col("plans").find_one({"_id": plan_id})
    return to_jsonable(doc) if doc else None


async def save_report(record: dict[str, Any]) -> dict[str, Any]:
    doc = {**record, "created_at": utcnow()}
    res = await database.col("reports").insert_one(doc)
    doc["_id"] = res.inserted_id
    return doc


async def get_report(report_id: str) -> dict[str, Any] | None:
    from bson import ObjectId

    try:
        doc = await database.col("reports").find_one({"_id": ObjectId(report_id)})
    except Exception:
        doc = await database.col("reports").find_one({"_id": report_id})
    return to_jsonable(doc) if doc else None


async def list_reports(limit: int = 20) -> list[dict[str, Any]]:
    cursor = database.col("reports").find({}).sort("created_at", -1).limit(limit)
    return [to_jsonable(d) async for d in cursor]


async def save_feedback(record: dict[str, Any]) -> dict[str, Any]:
    doc = {**record, "created_at": utcnow()}
    res = await database.col("feedback").insert_one(doc)
    doc["_id"] = res.inserted_id
    return doc


async def list_feedback(limit: int = 20) -> list[dict[str, Any]]:
    cursor = database.col("feedback").find({}).sort("created_at", -1).limit(limit)
    return [to_jsonable(d) async for d in cursor]


async def write_report_file(report_id: str, markdown: str) -> str | None:
    settings = get_settings()
    try:
        settings.reports_dir.mkdir(parents=True, exist_ok=True)
        path = settings.reports_dir / f"practice_report_{report_id}.md"
        path.write_text(markdown, encoding="utf-8")
        return str(path)
    except Exception:
        return None
