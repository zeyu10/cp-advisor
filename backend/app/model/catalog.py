"""Problem catalog helpers (candidate retrieval for the agent and /questions)."""
from __future__ import annotations

import ast
import threading
from functools import lru_cache
from typing import Any

import pandas as pd

from backend.app.config import get_settings
from backend.app.model.features import canonical_tag

_lock = threading.Lock()
_catalog_cache: dict[str, Any] = {}


def load_catalog() -> pd.DataFrame:
    if "df" in _catalog_cache:
        return _catalog_cache["df"]
    with _lock:
        if "df" in _catalog_cache:
            return _catalog_cache["df"]
        path = get_settings().catalog_path
        if not path.exists():
            df = pd.DataFrame(columns=[
                "problem_key", "contest_id", "problem_index", "problem_name", "problem_rating",
                "tags", "primary_tag", "num_tags", "solved_count", "url", "url2",
            ])
        else:
            df = pd.read_csv(path)
            df["tags"] = df["tags"].apply(
                lambda v: [str(t).strip().lower() for t in ast.literal_eval(v)] if isinstance(v, str) and v.startswith("[") else [t.strip().lower() for t in str(v).split(",") if t.strip()]
            )
            df["primary_tag"] = df["primary_tag"].astype(str).str.lower()
            df["problem_key"] = df["problem_key"].astype(str)
            for col in ("problem_rating", "num_tags", "solved_count", "contest_id"):
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
        _catalog_cache["df"] = df
        return df


def row_to_problem(row: Any) -> dict[str, Any]:
    return {
        "problem_key": str(row["problem_key"]),
        "contest_id": int(row["contest_id"]),
        "problem_index": str(row["problem_index"]),
        "name": str(row["problem_name"]),
        "rating": int(row["problem_rating"]),
        "tags": list(row["tags"]),
        "primary_tag": str(row["primary_tag"]),
        "num_tags": int(row["num_tags"]),
        "solved_count": int(row["solved_count"]),
        "url": str(row["url"]),
    }


def search_catalog(tag: str | None = None, min_rating: int | None = None, max_rating: int | None = None,
                   search: str | None = None, limit: int = 20, min_solved: int = 0,
                   sort_by: str = "solved_count") -> list[dict[str, Any]]:
    df = load_catalog()
    if df.empty:
        return []
    mask = pd.Series(True, index=df.index)
    if tag:
        canon = canonical_tag(tag) or tag.strip().lower()
        mask &= df["tags"].apply(lambda tags: canon in tags) | (df["primary_tag"] == canon)
    if min_rating is not None:
        mask &= df["problem_rating"] >= int(min_rating)
    if max_rating is not None:
        mask &= df["problem_rating"] <= int(max_rating)
    if search:
        mask &= df["problem_name"].str.contains(str(search), case=False, na=False) | \
            df["problem_key"].str.contains(str(search), case=False, na=False)
    if min_solved > 0:
        mask &= df["solved_count"] >= int(min_solved)
    sub = df[mask].copy()
    if sub.empty:
        return []
    if sort_by == "rating":
        sub = sub.sort_values(["problem_rating", "solved_count"], ascending=[True, False])
    else:
        sub = sub.sort_values([sort_by, "problem_rating"], ascending=[False, True])
    return [row_to_problem(r) for _, r in sub.head(limit).iterrows()]


def select_candidates(tag: str, min_rating: int, max_rating: int, n: int = 8) -> list[dict[str, Any]]:
    """Pick diverse, popular candidate problems for a tag and difficulty band.

    The band is divided into ``n`` equal slices and the most-solved problem in each
    slice is chosen, so the prediction tool evaluates a spread of difficulties.
    """
    df = load_catalog()
    if df.empty:
        return []
    canon = canonical_tag(tag) or tag.strip().lower()
    pool = df[df["tags"].apply(lambda tags: canon in tags) & (df["problem_rating"] >= min_rating)
              & (df["problem_rating"] <= max_rating)].copy()
    if pool.empty:
        return []
    # popularity floor keeps statements/editorials reliably available
    popular = pool[pool["solved_count"] >= 500]
    if len(popular) >= n:
        pool = popular
    elif len(pool) > n:
        floor = int(pool["solved_count"].quantile(0.5))
        pool = pool[pool["solved_count"] >= floor] if (pool["solved_count"] >= floor).sum() >= n else pool
    min_r, max_r = int(min_rating), int(max_rating)
    if max_r <= min_r:
        max_r = min_r + 1
    chosen: list[dict[str, Any]] = []
    used: set[str] = set()
    edges = [min_r + (max_r - min_r) * i / n for i in range(n + 1)]
    for i in range(n):
        lo, hi = edges[i], edges[i + 1]
        if i == n - 1:
            bucket = pool[(pool["problem_rating"] >= lo) & (pool["problem_rating"] <= hi)]
        else:
            bucket = pool[(pool["problem_rating"] >= lo) & (pool["problem_rating"] < hi)]
        bucket = bucket[~bucket["problem_key"].isin(used)]
        if bucket.empty:
            continue
        row = bucket.sort_values(["solved_count", "problem_rating"], ascending=[False, True]).iloc[0]
        chosen.append(row_to_problem(row))
        used.add(str(row["problem_key"]))
    if len(chosen) < n:
        rest = pool[~pool["problem_key"].isin(used)].sort_values("solved_count", ascending=False)
        for _, row in rest.head(n - len(chosen)).iterrows():
            chosen.append(row_to_problem(row))
            used.add(str(row["problem_key"]))
    chosen.sort(key=lambda p: (p["rating"], -p["solved_count"]))
    return chosen[:n]
