"""Loads the trained scikit-learn pipeline and serves predictions."""
from __future__ import annotations

import json
import logging
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from backend.app.config import get_settings
from backend.app.model.features import (
    ALL_MODEL_FEATURES, MODEL_VERSION, build_model_frame, canonical_tag,
    confidence_label, payload_to_record, recommendation_label,
)

logger = logging.getLogger(__name__)


class Predictor:
    def __init__(self, model_dir: str | Path | None = None) -> None:
        settings = get_settings()
        base = Path(model_dir) if model_dir else settings.model_dir
        self.model_path = base / "problem_success_model.joblib"
        self.metadata_path = base / "model_metadata.json"
        self.model = None
        self.metadata: dict[str, Any] = {}
        self.profiles: dict[str, dict[str, Any]] = {}
        self.load_error: str | None = None
        self._load()

    def _load(self) -> None:
        try:
            if self.model_path.exists():
                self.model = joblib.load(self.model_path)
            else:
                self.load_error = f"model artifact not found at {self.model_path}"
                logger.warning(self.load_error)
            if self.metadata_path.exists():
                self.metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
            profiles_path = get_settings().profiles_path
            if profiles_path.exists():
                self.profiles = json.loads(profiles_path.read_text(encoding="utf-8"))
        except Exception as exc:  # keep API alive and expose the error via /health
            self.load_error = f"failed to load model: {exc}"
            logger.exception(self.load_error)

    @property
    def ready(self) -> bool:
        return self.model is not None

    def get_profile(self, handle: str | None) -> dict[str, Any] | None:
        if not handle:
            return None
        return self.profiles.get(handle.strip().lower())

    def enrich(self, payload: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        """Fill missing features from the stored user profile (when handle is known)."""
        data = dict(payload)
        info: dict[str, Any] = {
            "profile_used": False, "cold_start": False, "warnings": [],
        }
        handle = data.get("handle")
        profile = self.get_profile(handle)
        raw_tag = str(data.get("tag", "")).strip()
        canon = canonical_tag(raw_tag)
        if canon is None and raw_tag:
            info["warnings"].append(
                f"Tag '{raw_tag}' is not one of the 25 modelled Codeforces tags; "
                "the prediction relies on the numeric features only."
            )
        data["tag"] = canon or raw_tag.lower()
        if "tags" in data and data.get("tags"):
            # canonicalise tags list for multi-hot encoding
            from backend.app.model.features import canonical_tags
            data["tags"] = canonical_tags(data["tags"])
        if profile is not None:
            info["profile_used"] = True
            tag_stats = (profile.get("tag_stats") or {}).get(data["tag"], {})
            if data.get("user_rating") is None:
                data["user_rating"] = profile.get("rating")
            if data.get("user_max_rating") is None:
                data["user_max_rating"] = profile.get("max_rating")
            if data.get("user_overall_acceptance_rate") is None:
                data["user_overall_acceptance_rate"] = profile.get("overall_acceptance_rate")
            if data.get("user_contest_participation") is None:
                data["user_contest_participation"] = profile.get("contests_participated")
            if data.get("user_tag_attempt_count") is None:
                data["user_tag_attempt_count"] = tag_stats.get("attempts", 0)
            if data.get("user_tag_acceptance_rate") is None and tag_stats.get("acceptance_rate") is not None:
                data["user_tag_acceptance_rate"] = tag_stats.get("acceptance_rate")
            if profile.get("cold_start"):
                info["cold_start"] = True
                info["warnings"].append(
                    "Cold start: this user has fewer than 20 prior submissions, so the "
                    "estimate relies mainly on problem difficulty and tag."
                )
        elif handle:
            info["cold_start"] = True
            info["warnings"].append(
                f"Cold start: handle '{handle}' is not in the local profile store; "
                "using the supplied features and difficulty/tag baseline."
            )
        attempts = data.get("user_tag_attempt_count")
        try:
            attempts_val = float(attempts) if attempts is not None else None
        except (TypeError, ValueError):
            attempts_val = None
        low_conf_tag = attempts_val is None or attempts_val < 5
        if low_conf_tag and not info["cold_start"]:
            info["warnings"].append(
                "Low confidence: fewer than 5 prior submissions on this tag for the user."
            )
        info["low_confidence_tag"] = bool(low_conf_tag)
        info["resolved_tag"] = data["tag"]
        return data, info

    def predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not self.ready:
            raise RuntimeError(self.load_error or "model not loaded")
        data, info = self.enrich(payload)
        rec = payload_to_record(data)
        frame = pd.DataFrame([rec])
        features = build_model_frame(frame)
        # keep the expected column order (and fill any missing columns with NaN)
        features = features.reindex(columns=ALL_MODEL_FEATURES)
        proba = float(self.model.predict_proba(features)[0, 1])
        proba = min(max(proba, 0.0), 1.0)
        user_rating = rec.get("user_rating")
        problem_rating = rec.get("problem_rating")
        rec_label = recommendation_label(proba, user_rating, problem_rating)
        confidence = confidence_label(proba, rec.get("user_tag_attempt_count"), info["cold_start"])
        warnings = list(info["warnings"])
        if confidence == "Low" and not warnings:
            warnings.append("Low confidence: limited historical evidence for this user-tag pair.")
        return {
            "success_probability": round(proba, 4),
            "recommendation": rec_label,
            "confidence": confidence,
            "model_version": str(self.metadata.get("model_version", MODEL_VERSION)),
            "cold_start": bool(info["cold_start"]),
            "low_confidence_tag": bool(info["low_confidence_tag"]),
            "resolved_tag": info["resolved_tag"],
            "profile_used": bool(info["profile_used"]),
            "warnings": warnings,
            "features_used": {
                "user_rating": _num(rec.get("user_rating")),
                "user_max_rating": _num(rec.get("user_max_rating")),
                "problem_rating": _num(rec.get("problem_rating")),
                "tag": info["resolved_tag"],
                "tags": rec.get("tags", []),
                "user_tag_acceptance_rate": _num(rec.get("user_tag_acceptance_rate")),
                "user_tag_attempt_count": _num(rec.get("user_tag_attempt_count")),
                "user_overall_acceptance_rate": _num(rec.get("user_overall_acceptance_rate")),
                "user_contest_participation": _num(rec.get("user_contest_participation")),
                "problem_solved_count": _num(rec.get("problem_solved_count")),
                "days_since_last_practice": _num(rec.get("days_since_last_practice")),
                "problem_num_tags": _num(rec.get("problem_num_tags")),
            },
        }


def _num(value: Any) -> float | None:
    try:
        if value is None:
            return None
        f = float(value)
        if pd.isna(f):
            return None
        return round(f, 4)
    except (TypeError, ValueError):
        return None


_lock = threading.Lock()
_predictor: Predictor | None = None


def get_predictor() -> Predictor:
    global _predictor
    if _predictor is None:
        with _lock:
            if _predictor is None:
                _predictor = Predictor()
    return _predictor


@lru_cache(maxsize=1)
def get_metadata() -> dict[str, Any]:
    return get_predictor().metadata
