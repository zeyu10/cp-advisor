"""Feature engineering shared by notebook training and the FastAPI backend.

The model predicts P(accepted = 1) for a (user, problem) pair.  Ten conceptual
features come from the project plan; three deterministic engineered features and
a multi-hot encoding of the 25 most frequent Codeforces topic tags are added.
"""
from __future__ import annotations

import math
import re
from typing import Iterable

import pandas as pd

MODEL_VERSION = "v1.0"

# Top-25 Codeforces tags by problem frequency (excluding *special / interactive).
TOP_TAGS: list[str] = [
    "greedy", "math", "implementation", "dp", "constructive algorithms",
    "data structures", "brute force", "binary search", "sortings", "graphs",
    "dfs and similar", "trees", "number theory", "combinatorics", "strings",
    "bitmasks", "two pointers", "dsu", "geometry", "divide and conquer",
    "games", "shortest paths", "probabilities", "hashing", "flows",
]

TAG_ALIASES: dict[str, str] = {
    "dynamic programming": "dp", "dp": "dp", "dynamic": "dp",
    "graph": "graphs", "graphs": "graphs", "graph theory": "graphs",
    "shortest path": "shortest paths", "shortest paths": "shortest paths",
    "dijkstra": "shortest paths", "bellman-ford": "shortest paths",
    "data structure": "data structures", "data structures": "data structures",
    "segment tree": "data structures", "fenwick": "data structures",
    "dfs": "dfs and similar", "dfs and similar": "dfs and similar",
    "tree": "trees", "trees": "trees",
    "sorting": "sortings", "sortings": "sortings",
    "bitmask": "bitmasks", "bitmasks": "bitmasks", "bitmask dp": "bitmasks",
    "two pointer": "two pointers", "two pointers": "two pointers",
    "union find": "dsu", "dsu": "dsu", "disjoint set union": "dsu",
    "divide and conquer": "divide and conquer",
    "brute-force": "brute force", "brute force": "brute force",
    "constructive": "constructive algorithms", "constructive algorithms": "constructive algorithms",
    "number theory": "number theory", "math": "math", "mathematics": "math",
    "combinatorics": "combinatorics", "strings": "strings", "string": "strings",
    "geometry": "geometry", "games": "games", "game theory": "games",
    "probabilities": "probabilities", "probability": "probabilities",
    "hashing": "hashing", "flows": "flows", "flow": "flows", "max flow": "flows",
    "greedy": "greedy", "implementation": "implementation",
    "binary search": "binary search",
}

TAG_SLUGS: dict[str, str] = {tag: re.sub(r"[^a-z0-9]+", "_", tag).strip("_") for tag in TOP_TAGS}
TAG_FEATURES: list[str] = [f"tag__{TAG_SLUGS[t]}" for t in TOP_TAGS]

# Raw inputs (plus engineered features) that enter the numeric pipeline.
RAW_NUMERIC_FEATURES: list[str] = [
    "user_rating",
    "user_max_rating",
    "problem_rating",
    "user_tag_acceptance_rate",
    "user_tag_attempt_count",
    "user_overall_acceptance_rate",
    "user_contest_participation",
    "problem_solved_count",
    "days_since_last_practice",
    "problem_num_tags",
]

ENGINEERED_NUMERIC_FEATURES: list[str] = [
    "rating_diff",
    "abs_rating_diff",
    "log_tag_attempt_count",
    "tag_minus_overall_rate",
]

NUMERIC_FEATURES: list[str] = RAW_NUMERIC_FEATURES + ENGINEERED_NUMERIC_FEATURES
ALL_MODEL_FEATURES: list[str] = NUMERIC_FEATURES + TAG_FEATURES

# API request fields accepted by POST /predict (all optional except tag & ratings
# so that the exact sample payload from the plan works).
PREDICT_REQUEST_FIELDS: list[str] = RAW_NUMERIC_FEATURES + ["tag", "tags"]


def canonical_tag(raw: str | None, valid_tags: Iterable[str] | None = None) -> str | None:
    """Map a free-text tag name to a Codeforces tag (or None when unknown)."""
    if not raw:
        return None
    text = str(raw).strip().lower()
    text = re.sub(r"[_\-]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if text in TAG_ALIASES:
        return TAG_ALIASES[text]
    if valid_tags and text in set(valid_tags):
        return text
    return None


def canonical_tags(values: Iterable[str] | str | None, valid_tags: Iterable[str] | None = None) -> list[str]:
    if values is None:
        return []
    if isinstance(values, str):
        values = [v.strip() for v in values.split(",") if v.strip()]
    out: list[str] = []
    for value in values:
        tag = canonical_tag(value, valid_tags)
        if tag and tag not in out:
            out.append(tag)
    return out


def engineer_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """Add deterministic engineered numeric features (no target information used)."""
    out = df.copy()
    for col in RAW_NUMERIC_FEATURES:
        if col not in out.columns:
            out[col] = math.nan
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out["rating_diff"] = out["user_rating"] - out["problem_rating"]
    out["abs_rating_diff"] = out["rating_diff"].abs()
    attempts = out["user_tag_attempt_count"].clip(lower=0).fillna(0)
    out["log_tag_attempt_count"] = [math.log1p(float(v)) for v in attempts]
    out["tag_minus_overall_rate"] = out["user_tag_acceptance_rate"] - out["user_overall_acceptance_rate"]
    return out


def add_tag_features(df: pd.DataFrame) -> pd.DataFrame:
    """Attach the multi-hot tag indicator columns (values 0.0 / 1.0)."""
    out = df.copy()
    tag_lists: list[set[str]] = []
    for _, row in out.iterrows():
        tags: set[str] = set()
        raw_tags = row.get("tags") if "tags" in out.columns else None
        if isinstance(raw_tags, (list, tuple, set)):
            tags.update(str(t).strip().lower() for t in raw_tags)
        elif isinstance(raw_tags, str) and raw_tags:
            tags.update(t.strip().lower() for t in raw_tags.strip("[]").replace("'", "").split(",") if t.strip())
        if "tag" in out.columns and isinstance(row.get("tag"), str) and row["tag"]:
            canon = canonical_tag(row["tag"])
            if canon:
                tags.add(canon)
        if "primary_tag" in out.columns and isinstance(row.get("primary_tag"), str) and row["primary_tag"]:
            tags.add(row["primary_tag"].strip().lower())
        tag_lists.append(tags)
    for tag in TOP_TAGS:
        col = f"tag__{TAG_SLUGS[tag]}"
        out[col] = [1.0 if tag in tags else 0.0 for tags in tag_lists]
    return out


def build_model_frame(records: pd.DataFrame) -> pd.DataFrame:
    """Return the fully engineered feature frame (numeric + tag indicators)."""
    frame = engineer_numeric(records)
    frame = add_tag_features(frame)
    return frame[ALL_MODEL_FEATURES].astype(float)


def payload_to_record(payload: dict) -> dict:
    """Convert a prediction API payload (dict) to a one-row feature record."""
    rec = dict(payload)
    numeric_defaults = {
        "user_max_rating": None,
        "user_tag_acceptance_rate": None,
        "user_tag_attempt_count": None,
        "user_overall_acceptance_rate": None,
        "user_contest_participation": None,
        "problem_solved_count": None,
        "days_since_last_practice": None,
        "problem_num_tags": None,
    }
    for key, default in numeric_defaults.items():
        if key not in rec or rec[key] is None:
            rec[key] = default
    if rec.get("user_max_rating") is None and rec.get("user_rating") is not None:
        rec["user_max_rating"] = rec["user_rating"]
    # tag(s)
    tag_text = rec.get("tag")
    rec["tag"] = canonical_tag(tag_text) or (str(tag_text).strip().lower() if tag_text else None)
    tags = []
    if rec.get("tags"):
        tags.extend(canonical_tags(rec["tags"]))
    if rec["tag"]:
        tags.append(rec["tag"])
    rec["tags"] = sorted(set(tags))
    return rec


def recommendation_label(probability: float, user_rating: float | None = None,
                         problem_rating: float | None = None) -> str:
    """Map a success probability to a human-readable suitability label."""
    if probability >= 0.90 and user_rating is not None and problem_rating is not None \
            and user_rating - problem_rating >= 400:
        return "Too Easy"
    if probability >= 0.65:
        return "Suitable"
    if probability >= 0.40:
        return "Challenging"
    return "Too Difficult"


def confidence_label(probability: float, tag_attempt_count: float | None,
                     cold_start: bool = False) -> str:
    """Confidence reflects evidence volume + distance of the probability from 0.5."""
    attempts = 0 if tag_attempt_count is None or (isinstance(tag_attempt_count, float) and math.isnan(tag_attempt_count)) else float(tag_attempt_count)
    if cold_start or attempts < 5:
        return "Low"
    if attempts < 20:
        return "Medium"
    # With strong evidence, very uncertain probabilities (~0.5) are still only Medium.
    return "High" if abs(probability - 0.5) >= 0.05 else "Medium"
