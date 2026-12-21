"""FastAPI application entry point.

Run locally (from the repository root):
    uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload
Swagger UI: http://localhost:8000/docs
"""
from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.config import get_settings
from backend.app.database.mongo import database
from backend.app.model.predictor import get_predictor
from backend.app.rag.vector_store import ensure_ingested, get_vector_store
from backend.app.routes import agent as agent_routes
from backend.app.routes import core as core_routes
from backend.app.routes import rag as rag_routes
from backend.app.routes import records as records_routes

logger = logging.getLogger("cp_advisor")

DESCRIPTION = """
**CP Advisor** is a full-stack AI study assistant for algorithm contest learners.
It combines:
* a trained **data-mining model** (predicts the probability that a learner solves a problem) served at `POST /predict`;
* a **Retrieval-Augmented Generation** pipeline over CP-Algorithms and curated guides (Qdrant + MiniLM embeddings + Gemini) at `POST /rag/query`;
* a **LangGraph agent** that plans steps, calls prediction, retrieval and action tools and stores results in MongoDB at `POST /agent/chat`.

Environment variables: `GEMINI_API_KEY` (hosted Gemini API), `MONGODB_URI`, `QDRANT_URL`. See `GET /health` for component status.
"""

TAGS_METADATA = [
    {"name": "core", "description": "Health, prediction model API, users, problem catalog and dashboard insights."},
    {"name": "rag", "description": "Retrieval-augmented generation: passage retrieval, grounded answers with citations."},
    {"name": "agent", "description": "LangGraph agentic workflow combining prediction, retrieval and action tools."},
    {"name": "records", "description": "MongoDB records: study plans, reports, feedback, history."},
]


def _initialise_vector_store() -> None:
    store = get_vector_store()
    store.wait_until_ready(attempts=30, delay=2.0)
    result = ensure_ingested(force=False)
    logger.info("Vector store ready: %s", result)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    logging.basicConfig(level=getattr(logging, settings.log_level.upper(), logging.INFO),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    # 1) database (Motor in Docker, mongomock fallback locally)
    try:
        await database.connect()
    except Exception as exc:
        logger.error("Database connection failed: %s", exc)
    # 2) prediction model
    predictor = get_predictor()
    logger.info("Predictor ready=%s metadata=%s", predictor.ready, bool(predictor.metadata))
    # 3) vector store + automatic ingestion of bundled chunks
    try:
        await asyncio.to_thread(_initialise_vector_store)
    except Exception as exc:
        logger.error("Vector store initialisation failed: %s", exc)
    logger.info("Startup complete (LLM mode: %s)", "gemini" if settings.llm_available else "offline_rules")
    yield
    await database.close()
    try:
        from backend.app.rag.vector_store import close_vector_store
        close_vector_store()
    except Exception:
        pass


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        description=DESCRIPTION,
        version=settings.version,
        openapi_tags=TAGS_METADATA,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )
    origins = [o.strip() for o in settings.allowed_origins.split(",") if o.strip()] or ["*"]
    app.add_middleware(
        CORSMiddleware, allow_origins=origins, allow_credentials=False,
        allow_methods=["*"], allow_headers=["*"],
    )
    app.include_router(core_routes.router)
    app.include_router(rag_routes.router)
    app.include_router(agent_routes.router)
    app.include_router(records_routes.router)

    @app.get("/", include_in_schema=False)
    async def root() -> dict:
        return {
            "service": settings.app_name,
            "version": settings.version,
            "docs": "/docs",
            "health": "/health",
            "endpoints": ["/predict", "/rag/query", "/agent/chat", "/plans", "/feedback", "/questions", "/history"],
        }

    return app


app = create_app()
