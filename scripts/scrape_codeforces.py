#!/usr/bin/env python
"""Collect a public structured dataset from the Codeforces API.

The script follows the collection plan in docs/algorithm_contest_recommendation_plan.md:
  * problemset.problems  -> problem metadata (rating, tags, solvedCount, ...)
  * user.ratedList       -> pool of active rated users (stratified sample)
  * user.info            -> profile features (rating, maxRating, rank, ...)
  * user.rating          -> full rating history used for leak-free point-in-time features
  * user.status          -> all submissions of each sampled user

Rate limiting: at most one API request every ~2.1 seconds (Codeforces API policy),
with exponential back-off on throttling.  The script is resumable: already
downloaded files are skipped, so it can be re-run safely.

Usage:
    python scripts/scrape_codeforces.py --users 300 --reserve 40 --delay 2.1
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
import urllib.parse
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "codeforces"
USERS_DIR = RAW_DIR / "users"

API = "https://codeforces.com/api"
HEADERS = {"User-Agent": "SWE402-DM-Coursework-Research-Client/1.0 (educational project)"}

# Verdicts that represent real judge outcomes.  System / in-progress states are
# dropped later during data preparation, but we already use this set to test
# whether a user passes the ">= 20 valid submissions" eligibility rule.
IN_PROGRESS_OR_SYSTEM = {"TESTING", "SKIPPED", "REJECTED", "COMPILATION_ERROR_IN_PROGRESS"}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class RateLimitedClient:
    """Tiny sequential client respecting the Codeforces request-rate policy."""

    def __init__(self, delay: float = 2.1, log_path: Path | None = None) -> None:
        self.delay = delay
        self._last_call = 0.0
        self.session = requests.Session()
        self.session.headers.update(HEADERS)
        self.log_path = log_path

    def log(self, message: str) -> None:
        line = f"[{now_iso()}] {message}"
        print(line, flush=True)
        if self.log_path is not None:
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")

    def get(self, method: str, params: dict | None = None, *, allow_failed: bool = False) -> dict:
        params = params or {}
        wait = self.delay - (time.time() - self._last_call)
        if wait > 0:
            time.sleep(wait)
        url = f"{API}/{method}"
        backoff = [5, 15, 30, 60]
        last_error: Exception | None = None
        for attempt in range(len(backoff) + 1):
            try:
                resp = self.session.get(url, params=params, timeout=90)
                self._last_call = time.time()
                if resp.status_code == 200:
                    payload = resp.json()
                    if payload.get("status") == "OK":
                        return payload
                    comment = payload.get("comment", "")
                    if allow_failed:
                        return payload
                    last_error = RuntimeError(f"API failure for {method}: {comment}")
                    # "handle not found" style errors are permanent
                    if "not found" in comment.lower() or "no such" in comment.lower():
                        raise last_error
                elif resp.status_code == 429:
                    last_error = RuntimeError("HTTP 429 rate limited")
                else:
                    last_error = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
            except (requests.RequestException, ValueError) as exc:  # network / JSON errors
                self._last_call = time.time()
                last_error = exc
            if attempt < len(backoff):
                sleep_s = backoff[attempt]
                self.log(f"WARN {method} failed ({last_error}); retrying in {sleep_s}s")
                time.sleep(sleep_s)
        raise RuntimeError(f"Giving up on {method}: {last_error}")


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def fetch_json(client: RateLimitedClient, method: str, params: dict, path: Path) -> dict:
    """Fetch and cache an API response, returning the full payload."""
    if path.exists() and path.stat().st_size > 100:
        return load_json(path)
    payload = client.get(method, params)
    save_json(path, payload)
    return payload


def stratified_sample(users: list[dict], n: int, seed: int) -> list[dict]:
    """Stratified sample over rating bands so every skill level is represented."""
    rng = random.Random(seed)
    bands = [
        (0, 1200), (1200, 1400), (1400, 1600), (1600, 1800),
        (1800, 2000), (2000, 2200), (2200, 2400), (2400, 4000),
    ]
    groups: dict[tuple[int, int], list[dict]] = {b: [] for b in bands}
    for user in users:
        rating = user.get("rating")
        if rating is None:
            continue
        for band in bands:
            if band[0] <= rating < band[1]:
                groups[band].append(user)
                break
    total = sum(len(v) for v in groups.values())
    chosen: list[dict] = []
    used: set[str] = set()
    for band in bands:
        quota = max(1, round(n * len(groups[band]) / total))
        pool = sorted(groups[band], key=lambda u: u["handle"].lower())
        take = min(quota, len(pool))
        for user in rng.sample(pool, take):
            chosen.append(user)
            used.add(user["handle"])
    # Top up if rounding left us short.
    remaining = [u for g in groups.values() for u in g if u["handle"] not in used]
    if len(chosen) < n and remaining:
        for user in rng.sample(remaining, min(n - len(chosen), len(remaining))):
            chosen.append(user)
    chosen = chosen[:n]
    rng.shuffle(chosen)
    return chosen


def fetch_in_batches(client: RateLimitedClient, handles: list[str], batch_size: int = 80) -> dict:
    info: dict[str, dict] = {}
    for i in range(0, len(handles), batch_size):
        batch = handles[i:i + batch_size]
        payload = client.get("user.info", {"handles": ";".join(batch)})
        for user in payload["result"]:
            info[user["handle"].lower()] = user
    return info


def valid_submission_count(status_payload: dict) -> int:
    result = status_payload.get("result") or []
    return sum(1 for s in result if s.get("verdict") not in IN_PROGRESS_OR_SYSTEM)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--users", type=int, default=300, help="target number of eligible users")
    parser.add_argument("--reserve", type=int, default=40, help="extra sampled users to handle ineligible cases")
    parser.add_argument("--delay", type=float, default=2.1, help="seconds between API calls")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    USERS_DIR.mkdir(parents=True, exist_ok=True)
    client = RateLimitedClient(delay=args.delay, log_path=RAW_DIR / "scrape_log.txt")
    state_path = RAW_DIR / "scrape_state.json"
    state: dict = load_json(state_path) if state_path.exists() else {
        "started_at": now_iso(), "completed_users": [], "ineligible_users": [],
    }
    completed: list[str] = state.setdefault("completed_users", [])
    ineligible: list[str] = state.setdefault("ineligible_users", [])

    def persist_state() -> None:
        state["updated_at"] = now_iso()
        state["target_users"] = args.users
        state["delay_seconds"] = args.delay
        save_json(state_path, state)

    client.log("Downloading problemset.problems ...")
    problems_path = RAW_DIR / "problemset_problems.json"
    if not problems_path.exists():
        payload = client.get("problemset.problems")
        save_json(problems_path, payload)
    problems = load_json(problems_path)["result"]["problems"]
    client.log(f"Problemset cached: {len(problems)} problems")

    # Active rated users in the last six months.
    rated_path = RAW_DIR / "rated_list_active.json"
    if not rated_path.exists():
        client.log("Downloading user.ratedList?activeOnly=true ...")
        payload = client.get("user.ratedList", {"activeOnly": "true"})
        save_json(rated_path, payload)
    rated_users = load_json(rated_path)["result"]
    client.log(f"Active rated list: {len(rated_users)} users")

    # Sampling is deterministic.  We already know the sampled handles from a previous
    # run because we cache the sample to disk.
    sample_path = RAW_DIR / "sampled_users.json"
    cached_sample = load_json(sample_path)["users"] if sample_path.exists() else []
    if len(cached_sample) >= args.users + args.reserve:
        sampled = cached_sample
    else:
        base = stratified_sample(rated_users, args.users + args.reserve, args.seed)
        sampled = [{"handle": u["handle"], "rating": u.get("rating"), "maxRating": u.get("maxRating")} for u in base]
        save_json(sample_path, {"seed": args.seed, "target_users": args.users,
                                "reserve": args.reserve, "users": sampled})
    client.log(f"Sampled {len(sampled)} users (target eligible: {args.users})")

    handles = [u["handle"] for u in sampled]
    info_path = RAW_DIR / "sampled_user_info.json"
    if info_path.exists():
        info_map = load_json(info_path)
    else:
        client.log("Fetching user.info for sampled handles ...")
        info_map = fetch_in_batches(client, handles)
        save_json(info_path, info_map)

    processed: set[str] = {h.lower() for h in completed}
    inelig_set: set[str] = {h.lower() for h in ineligible}
    eligible_count = len(processed)
    last_persist = time.time()

    for idx, handle in enumerate(handles, start=1):
        key = handle.lower()
        if key in processed or key in inelig_set:
            continue
        if eligible_count >= args.users:
            break
        user_dir = USERS_DIR / handle
        rating_path = user_dir / "rating.json"
        status_path = user_dir / "status.json"
        try:
            if not status_path.exists():
                client.log(f"[{idx}/{len(handles)}] user.status {handle} (eligible so far: {eligible_count})")
                payload = client.get("user.status", {"handle": handle, "includeSources": "false"})
                save_json(status_path, payload)
            status_payload = load_json(status_path)
            if valid_submission_count(status_payload) < 20:
                inelig_set.add(key)
                ineligible.append(handle)
                persist_state()
                client.log(f"  -> {handle} skipped: fewer than 20 valid submissions")
                continue
            if not rating_path.exists():
                if key not in info_map:
                    info = client.get("user.info", {"handles": handle})["result"][0]
                    info_map[key] = info
                client.log(f"[{idx}/{len(handles)}] user.rating {handle}")
                payload = client.get("user.rating", {"handle": handle}, allow_failed=True)
                if payload.get("status") != "OK":
                    payload = {"status": "FAILED", "comment": payload.get("comment", ""), "result": []}
                save_json(rating_path, payload)
        except Exception as exc:  # keep going; record the failure and retry on the next run
            client.log(f"ERROR while fetching {handle}: {exc}")
            persist_state()
            time.sleep(5)
            continue
        if key not in processed:
            processed.add(key)
            completed.append(handle)
        eligible_count = len(processed)
        persist_state()
        if time.time() - last_persist > 60:
            client.log(f"Progress: {eligible_count}/{args.users} eligible users, "
                       f"ineligible={len(ineligible)}")
            last_persist = time.time()

    state["finished_at"] = now_iso()
    state["eligible_users"] = len(completed)
    persist_state()
    client.log(f"DONE. Eligible users: {len(completed)}, ineligible: {len(ineligible)}")
    counts = Counter(u.get("rating", 0) // 200 * 200 for u in info_map.values())
    client.log("Rating band distribution of fetched profiles: " + json.dumps(dict(sorted(counts.items()))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
