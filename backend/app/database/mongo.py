"""MongoDB connection management.

Production / Docker: set MONGODB_URI (e.g. mongodb://mongodb:27017) and the app
uses Motor, the official async MongoDB driver.  For local development without
Docker the app transparently falls back to mongomock-motor (in-memory Mongo API
compatible store) so the full stack can be exercised end to end.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

from bson import ObjectId

from backend.app.config import get_settings

logger = logging.getLogger(__name__)

COLLECTIONS = [
    "predictions", "rag_queries", "agent_runs", "plans", "reports", "feedback",
]


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def to_jsonable(value: Any) -> Any:
    """Recursively convert Mongo types (ObjectId, datetime) into JSON-safe values."""
    if isinstance(value, ObjectId):
        return str(value)
    if isinstance(value, datetime):
        return value.replace(tzinfo=timezone.utc).isoformat() if value.tzinfo is None else value.isoformat()
    if isinstance(value, dict):
        return {k: to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    return value


class Database:
    def __init__(self) -> None:
        self.client: Any = None
        self.db: Any = None
        self.mode: str = "uninitialised"

    async def connect(self) -> None:
        settings = get_settings()
        if settings.mongodb_uri:
            from motor.motor_asyncio import AsyncIOMotorClient

            kwargs: dict[str, Any] = {"serverSelectionTimeoutMS": 8000, "uuidRepresentation": "standard"}
            if settings.mongodb_uri.startswith("mongodb+srv://"):
                kwargs.pop("uuidRepresentation", None)
            self.client = AsyncIOMotorClient(settings.mongodb_uri, **kwargs)
            await self.client.admin.command("ping")
            self.db = self.client[settings.mongodb_db]
            self.mode = "mongodb"
        else:
            from mongomock_motor import AsyncMongoMockClient

            self.client = AsyncMongoMockClient()
            self.db = self.client[settings.mongodb_db]
            self.mode = "mongomock (in-memory local fallback)"
        await self._ensure_indexes()
        logger.info("Database connected: mode=%s db=%s", self.mode, settings.mongodb_db)

    async def _ensure_indexes(self) -> None:
        try:
            await self.db.predictions.create_index("created_at")
            await self.db.predictions.create_index("handle")
            await self.db.rag_queries.create_index("created_at")
            await self.db.agent_runs.create_index("created_at")
            await self.db.agent_runs.create_index("user_id")
            await self.db.plans.create_index([("user_id", 1), ("created_at", -1)])
            await self.db.reports.create_index("created_at")
            await self.db.feedback.create_index("created_at")
        except Exception as exc:  # index creation is best-effort (mongomock lacks some options)
            logger.warning("Index creation skipped: %s", exc)

    async def close(self) -> None:
        if self.client is not None:
            try:
                self.client.close()
            except Exception:
                pass

    def col(self, name: str):
        return self.db[name]

    async def ping(self) -> bool:
        try:
            if self.mode.startswith("mongomock"):
                return True
            await self.client.admin.command("ping")
            return True
        except Exception:
            return False

    async def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for name in COLLECTIONS:
            try:
                out[name] = int(await self.db[name].count_documents({}))
            except Exception:
                out[name] = 0
        return out


# module-level singleton used by routes
database = Database()
