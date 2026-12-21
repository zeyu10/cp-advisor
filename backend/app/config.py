"""Application settings loaded from environment variables (never hard-coded keys)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[2]


def _load_env() -> None:
    # Load project root .env for local development; real deployments inject env vars.
    for candidate in (ROOT_DIR / ".env", Path.cwd() / ".env"):
        if candidate.exists():
            load_dotenv(candidate, override=False)
            break


_load_env()


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class Settings:
    app_name: str = "CP Advisor - Algorithm Contest Recommendation Assistant"
    version: str = "1.0.0"
    data_dir: Path = field(default_factory=lambda: Path(os.getenv("DATA_DIR", str(ROOT_DIR / "data"))))
    model_dir: Path = field(default_factory=lambda: Path(os.getenv("MODEL_DIR", str(ROOT_DIR / "models"))))
    insights_dir: Path = field(default_factory=lambda: Path(os.getenv("INSIGHTS_DIR", str(ROOT_DIR / "data" / "insights"))))
    reports_dir: Path = field(default_factory=lambda: Path(os.getenv("REPORTS_DIR", str(ROOT_DIR / "data" / "reports"))))

    # LLM (hosted Gemini API)
    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", "").strip())
    gemini_model: str = field(default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip())
    # Comma-separated fallback models tried when the primary model is temporarily unavailable (HTTP 503).
    gemini_fallback_models: str = field(default_factory=lambda: os.getenv("GEMINI_FALLBACK_MODELS", "gemini-flash-lite-latest").strip())
    llm_temperature: float = field(default_factory=lambda: float(os.getenv("LLM_TEMPERATURE", "0.15")))

    # Database
    mongodb_uri: str = field(default_factory=lambda: os.getenv("MONGODB_URI", "").strip())
    mongodb_db: str = field(default_factory=lambda: os.getenv("MONGODB_DB", "cp_advisor"))

    # Vector store
    qdrant_url: str = field(default_factory=lambda: os.getenv("QDRANT_URL", "").strip())
    qdrant_api_key: str | None = field(default_factory=lambda: os.getenv("QDRANT_API_KEY") or None)
    qdrant_collection: str = field(default_factory=lambda: os.getenv("QDRANT_COLLECTION", "cp_knowledge_chunks"))
    qdrant_local_path: str = field(default_factory=lambda: os.getenv(
        "QDRANT_LOCAL_PATH", str(Path(os.getenv("DATA_DIR", str(ROOT_DIR / "data"))) / "qdrant_local")))
    embedding_model: str = field(default_factory=lambda: os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"))
    embedding_dim: int = 384
    rag_top_k: int = field(default_factory=lambda: int(os.getenv("RAG_TOP_K", "5")))
    rag_min_score: float = field(default_factory=lambda: float(os.getenv("RAG_MIN_SCORE", "0.25")))

    # Agent / internal API
    self_base_url: str = field(default_factory=lambda: os.getenv("SELF_BASE_URL", "http://127.0.0.1:8000").rstrip("/"))
    api_host: str = field(default_factory=lambda: os.getenv("API_HOST", "0.0.0.0"))
    api_port: int = field(default_factory=lambda: int(os.getenv("API_PORT", "8000")))
    allowed_origins: str = field(default_factory=lambda: os.getenv("ALLOWED_ORIGINS", "*"))
    max_candidates_to_predict: int = field(default_factory=lambda: int(os.getenv("MAX_CANDIDATES_TO_PREDICT", "10")))
    allow_auto_save: bool = field(default_factory=lambda: _env_bool("ALLOW_AUTO_SAVE", True))
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))

    @property
    def chunks_path(self) -> Path:
        return self.data_dir / "processed" / "chunks.jsonl"

    @property
    def profiles_path(self) -> Path:
        return self.data_dir / "processed" / "user_profiles.json"

    @property
    def catalog_path(self) -> Path:
        return self.data_dir / "processed" / "problem_catalog.csv"

    @property
    def rag_eval_path(self) -> Path:
        return self.data_dir / "eval" / "rag_eval_results.json"

    @property
    def llm_available(self) -> bool:
        return bool(self.gemini_api_key)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
