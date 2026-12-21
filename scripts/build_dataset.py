#!/usr/bin/env python
"""Build the cleaned, leak-free structured dataset from raw Codeforces data.

Implements Task 2a data preparation and the point-in-time feature engineering
described in docs/algorithm_contest_recommendation_plan.md section 3.

Outputs (data/processed/):
  submissions.parquet          cleaned submission log (system verdicts removed)
  user_problem_records.parquet one row per (user, problem) with leak-free features
  user_profiles.json           latest per-user profile for the agent / API lookups
  problem_catalog.csv          problem metadata for recommendation candidates
  data_quality_report.json     counts of every cleaning decision

Every feature for a (user, problem) record is computed strictly from events
strictly before the user's first submission to that problem.
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "codeforces"
USERS_DIR = RAW / "users"
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

EXCLUDED_VERDICTS = {"TESTING", "SKIPPED", "REJECTED", None, ""}
COLD_START_PRIOR_SUBMISSIONS = 20
LOW_CONFIDENCE_TAG_ATTEMPTS = 5
DAYS_SINCE_PRACTICE_CAP = 365.0


def to_iso(ts: int | float | None) -> str | None:
    if ts is None or (isinstance(ts, float) and math.isnan(ts)):
        return None
    return datetime.fromtimestamp(int(ts), tz=timezone.utc).strftime("%Y-%m-%d")


def load_problem_catalog() -> tuple[dict, pd.DataFrame, dict]:
    payload = json.loads((RAW / "problemset_problems.json").read_text(encoding="utf-8"))["result"]
    stats = {(s["contestId"], s["index"]): s.get("solvedCount") for s in payload.get("problemStatistics", [])}
    rows = []
    seen: set[str] = set()
    qa = Counter()
    for p in payload["problems"]:
        qa["problemset_raw"] += 1
        cid, idx = p.get("contestId"), p.get("index")
        if cid is None or idx is None:
            qa["dropped_missing_ids"] += 1
            continue
        key = f"{cid}{idx}"
        if key in seen:
            qa["dropped_duplicate_problem_key"] += 1
            continue
        tags = [t.strip().lower() for t in p.get("tags", []) if t.strip()]
        rating = p.get("rating")
        if rating is None:
            qa["dropped_missing_rating"] += 1
            continue
        if not tags:
            qa["dropped_missing_tags"] += 1
            continue
        if p.get("type") not in (None, "PROGRAMMING"):
            qa["dropped_non_programming"] += 1
            continue
        seen.add(key)
        rows.append({
            "problem_key": key,
            "contest_id": int(cid),
            "problem_index": idx,
            "problem_name": p.get("name", ""),
            "problem_rating": int(rating),
            "tags": tags,
            "primary_tag": tags[0],
            "num_tags": len(tags),
            "solved_count": int(stats.get((cid, idx)) or 0),
            "url": f"https://codeforces.com/problemset/problem/{cid}/{idx}",
            "url2": f"https://codeforces.com/contest/{cid}/problem/{idx}",
        })
    qa["problemset_kept"] = len(rows)
    qa["problemset_dropped"] = qa["problemset_raw"] - len(rows)
    catalog = pd.DataFrame(rows)
    meta = {r["problem_key"]: r for r in rows}
    return meta, catalog, dict(qa)


def load_raw_submissions() -> tuple[pd.DataFrame, dict, dict, dict]:
    info = json.loads((RAW / "sampled_user_info.json").read_text(encoding="utf-8"))
    info_by_handle = {}
    for key, user in info.items():
        if isinstance(user, dict) and user.get("handle"):
            info_by_handle[user["handle"]] = user
    rows: list[dict] = []
    rating_history: dict[str, list[dict]] = {}
    qa = Counter()
    # Only use the eligible users recorded by the scraper's final state (300 users with >= 20 valid submissions).
    allowed = None
    allowed_by_norm: dict[str, str] = {}
    state_path = RAW / "scrape_state.json"
    if state_path.exists():
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
            if state.get("completed_users"):
                # Windows strips trailing dots from directory names, so match on the normalised handle
                allowed_by_norm = {h.lower().rstrip("."): h for h in state["completed_users"]}
                allowed = set(allowed_by_norm.values())
        except Exception:
            allowed = None
    user_dirs = sorted([p for p in USERS_DIR.iterdir()
                        if p.is_dir() and (allowed is None or p.name.lower().rstrip(".") in allowed_by_norm)])
    qa["eligible_user_dirs_selected"] = len(user_dirs)
    for user_dir in tqdm(user_dirs, desc="loading raw users"):
        handle = allowed_by_norm.get(user_dir.name.lower().rstrip("."), user_dir.name)
        status_path = user_dir / "status.json"
        if not status_path.exists():
            qa["users_missing_status"] += 1
            continue
        status = json.loads(status_path.read_text(encoding="utf-8"))
        result = status.get("result") or []
        qa["raw_submissions"] += len(result)
        rating_path = user_dir / "rating.json"
        rh: list[dict] = []
        if rating_path.exists():
            r = json.loads(rating_path.read_text(encoding="utf-8"))
            if r.get("status") == "OK":
                rh = sorted(r.get("result") or [], key=lambda x: x.get("ratingUpdateTimeSeconds", 0))
        rating_history[handle] = rh
        for s in result:
            verdict = s.get("verdict")
            if verdict in EXCLUDED_VERDICTS:
                qa[f"excluded_verdict_{verdict or 'missing'}"] += 1
                continue
            prob = s.get("problem") or {}
            cid, idx = prob.get("contestId"), prob.get("index")
            if cid is None or idx is None:
                qa["dropped_sub_missing_problem_ids"] += 1
                continue
            rows.append({
                "handle": handle,
                "submission_id": s.get("id"),
                "problem_key": f"{cid}{idx}",
                "time": int(s.get("creationTimeSeconds", 0)),
                "verdict": verdict,
                "accepted": verdict == "OK",
                "language": s.get("programmingLanguage"),
                "runtime_ms": s.get("timeConsumedMillis"),
                "memory_bytes": s.get("memoryConsumedBytes"),
            })
    qa["users_with_status"] = len(rating_history)
    subs = pd.DataFrame(rows)
    qa["valid_submissions_before_dedup"] = len(subs)
    subs = subs.drop_duplicates(subset=["submission_id"]).reset_index(drop=True)
    qa["duplicate_submission_ids_removed"] = qa["valid_submissions_before_dedup"] - len(subs)
    return subs, info_by_handle, rating_history, dict(qa)


def build_records(subs: pd.DataFrame, problem_meta: dict, rating_history: dict[str, list[dict]],
                  info_by_handle: dict, neg_ratio: int = 2, neg_window: int = 150,
                  seed: int = 42) -> tuple[pd.DataFrame, dict]:
    """Build leak-free modelling records with explicit negative sampling.

    For every accepted (user, problem) record we sample ``neg_ratio`` problems that
    the user has never attempted, share the same primary tag and have a similar
    public difficulty (within +-neg_window rating points, widened if needed).
    Those sampled records receive label 0 and use the same point-in-time user
    snapshot, so the classifier learns which problems a learner is likely to solve.
    Attempted-but-never-accepted pairs remain in the data as hard negatives.
    """
    import zlib
    import random

    qa = Counter()
    # join with problem metadata; drop submissions to problems without rating/tags
    meta_df = pd.DataFrame(list(problem_meta.values()))[
        ["problem_key", "contest_id", "problem_index", "problem_name", "problem_rating",
         "tags", "primary_tag", "num_tags", "solved_count"]
    ].rename(columns={"num_tags": "problem_num_tags"})
    joined = subs.merge(meta_df, on="problem_key", how="left", indicator=True)
    qa["submissions_dropped_unrated_or_unknown_problem"] = int((joined["_merge"] == "left_only").sum())
    joined = joined[joined["_merge"] == "both"].drop(columns=["_merge"])
    qa["submissions_model_eligible"] = len(joined)

    # first accepted time per (handle, problem) -> leak-free problem solved count
    accepted_first = (joined[joined["accepted"]]
                      .groupby(["problem_key", "handle"], as_index=False)["time"].min())
    solved_times: dict[str, list[int]] = {}
    for key, grp in accepted_first.groupby("problem_key"):
        solved_times[key] = sorted(grp["time"].astype(int).tolist())

    outcome_map = joined.groupby(["handle", "problem_key"])["accepted"].any().to_dict()
    attempted_by_user = joined.groupby("handle")["problem_key"].apply(set).to_dict()

    # Problem pools grouped by primary tag, sorted by rating, for negative sampling.
    pools: dict[str, tuple[list[int], list[str]]] = {}
    _tmp = defaultdict(list)
    for pk, m in problem_meta.items():
        _tmp[m["primary_tag"]].append((int(m["problem_rating"]), pk))
    for tag, items in _tmp.items():
        items.sort()
        pools[tag] = ([r for r, _ in items], [pk for _, pk in items])

    def sample_negatives(rng: random.Random, anchor_tag: str, anchor_rating: int,
                         forbidden: set[str], k: int) -> list[str]:
        pool = pools.get(anchor_tag)
        if not pool or k <= 0:
            return []
        ratings, keys = pool
        chosen: list[str] = []
        for window in (neg_window, neg_window * 2, neg_window * 4, 10_000):
            lo = bisect.bisect_left(ratings, anchor_rating - window)
            hi = bisect.bisect_right(ratings, anchor_rating + window)
            candidates = [keys[i] for i in range(lo, hi)
                          if keys[i] not in forbidden and keys[i] not in chosen]
            need = k - len(chosen)
            if need <= 0:
                break
            if len(candidates) >= need:
                chosen.extend(rng.sample(candidates, need))
                break
            chosen.extend(candidates)
            if window >= 10_000:
                break
        return chosen[:k]

    records: list[dict] = []
    for handle, grp in tqdm(joined.groupby("handle", sort=False), desc="building leak-free records"):
        grp = grp.sort_values(["time", "problem_key"], kind="mergesort")
        rng = random.Random(seed + zlib.crc32(handle.encode("utf-8")))
        attempted_all = attempted_by_user.get(handle, set())
        emitted: set[str] = set()
        rh = rating_history.get(handle, [])
        r_idx = 0
        cur_rating: float | None = None
        max_rating: float | None = None
        contests = 0

        total_before = 0
        acc_before = 0
        tag_total: dict[str, int] = defaultdict(int)
        tag_acc: dict[str, int] = defaultdict(int)
        last_sub_time: int | None = None
        seen_problems: set[str] = set()
        user_info = info_by_handle.get(handle, {})

        times = grp["time"].to_numpy()
        keys = grp["problem_key"].to_numpy()
        accepted = grp["accepted"].to_numpy()
        tags = grp["primary_tag"].to_numpy()
        # group indices by equal timestamp
        n = len(grp)
        i = 0
        while i < n:
            t = int(times[i])
            j = i
            while j < n and int(times[j]) == t:
                j += 1
            # advance rating pointer to events strictly before t
            while r_idx < len(rh) and int(rh[r_idx].get("ratingUpdateTimeSeconds", 0)) < t:
                upd = rh[r_idx]
                old_r = upd.get("oldRating")
                cur_rating = float(upd.get("newRating", cur_rating or 0))
                for value in (old_r, upd.get("newRating")):
                    if value is not None and (max_rating is None or value > max_rating):
                        max_rating = float(value)
                contests += 1
                r_idx += 1
            # snapshot new problems at this timestamp using only info strictly before t
            new_problems: list[tuple[str, str]] = []
            for k in range(i, j):
                pk = str(keys[k])
                if pk in seen_problems:
                    continue
                seen_problems.add(pk)
                new_problems.append((pk, str(tags[k])))

            days = (t - last_sub_time) / 86400.0 if last_sub_time is not None else math.nan
            if not math.isnan(days):
                days = min(max(days, 0.0), DAYS_SINCE_PRACTICE_CAP)
            overall_rate = (acc_before / total_before) if total_before > 0 else math.nan

            def snapshot_fields(problem_key: str, tag: str, record_type: str) -> dict:
                return {
                    "handle": handle,
                    "problem_key": problem_key,
                    "first_attempt_time": t,
                    "record_type": record_type,
                    "user_rating": cur_rating,
                    "user_max_rating": max_rating,
                    "user_contest_participation": contests,
                    "user_overall_acceptance_rate": overall_rate,
                    "user_tag_acceptance_rate": (tag_acc[tag] / tag_total[tag]) if tag_total[tag] > 0 else math.nan,
                    "user_tag_attempt_count": int(tag_total[tag]),
                    "days_since_last_practice": days,
                    "problem_solved_count": int(bisect.bisect_left(solved_times.get(problem_key, []), t)),
                    "user_prior_submissions": int(total_before),
                }

            for pk, primary_tag in new_problems:
                emitted.add(pk)
                records.append(snapshot_fields(pk, primary_tag, "attempted"))
                if neg_ratio > 0 and outcome_map.get((handle, pk), False):
                    anchor_rating = int(problem_meta[pk]["problem_rating"])
                    forbidden = attempted_all | emitted
                    for neg_pk in sample_negatives(rng, primary_tag, anchor_rating, forbidden, neg_ratio):
                        emitted.add(neg_pk)
                        neg_tag = str(problem_meta[neg_pk]["primary_tag"])
                        records.append(snapshot_fields(neg_pk, neg_tag, "sampled_negative"))
            # apply all submissions at timestamp t
            for k in range(i, j):
                total_before += 1
                if bool(accepted[k]):
                    acc_before += 1
                    tag_acc[str(tags[k])] += 1
                tag_total[str(tags[k])] += 1
            last_sub_time = t
            i = j

    rec = pd.DataFrame(records)
    # final outcome per (handle, problem): accepted if any OK; attempts count
    agg = (joined.groupby(["handle", "problem_key"]).agg(
        n_submissions=("submission_id", "count"),
        accepted=("accepted", "any"),
        first_attempt_time=("time", "min"),
        last_attempt_time=("time", "max"),
    ).reset_index())
    first_ok = (joined[joined["accepted"]].groupby(["handle", "problem_key"])["time"].min().rename("first_ok_time").reset_index())
    agg = agg.merge(first_ok, on=["handle", "problem_key"], how="left")
    agg["accepted"] = agg["accepted"].astype(bool)
    agg["time_to_solve_seconds"] = (agg["first_ok_time"] - agg["first_attempt_time"]).astype("Float64")
    agg_small = agg.drop(columns=["first_attempt_time"]).rename(columns={"n_submissions": "n_attempts"})
    rec = rec.merge(agg_small, on=["handle", "problem_key"], how="left")
    rec = rec.merge(meta_df, on="problem_key", how="left")
    rec["accepted"] = rec["accepted"].fillna(False).astype(bool)
    rec["n_attempts"] = rec["n_attempts"].fillna(0).astype(int)
    rec.loc[rec["record_type"] == "attempted", "n_attempts"] = rec.loc[rec["record_type"] == "attempted", "n_attempts"].astype(int)
    rec["is_cold_start"] = rec["user_prior_submissions"] < COLD_START_PRIOR_SUBMISSIONS
    rec["is_low_confidence_tag"] = rec["user_tag_attempt_count"] < LOW_CONFIDENCE_TAG_ATTEMPTS
    rec["first_attempt_date"] = rec["first_attempt_time"].map(to_iso)
    rec = rec.sort_values("first_attempt_time", kind="mergesort").reset_index(drop=True)
    qa["model_records"] = len(rec)
    qa["model_records_duplicate_pairs_removed"] = int(len(rec) - rec[["handle", "problem_key"]].drop_duplicates().shape[0])
    qa["duplicate_user_problem_pairs"] = int(rec.duplicated(subset=["handle", "problem_key"]).sum())
    qa["class_balance_accept_rate"] = round(float(rec["accepted"].mean()), 4)
    qa["attempted_records"] = int((rec["record_type"] == "attempted").sum())
    qa["sampled_negative_records"] = int((rec["record_type"] == "sampled_negative").sum())
    qa["attempted_accept_rate"] = round(float(rec.loc[rec["record_type"] == "attempted", "accepted"].mean()), 4)
    qa["sampled_negative_ratio"] = neg_ratio
    qa["sampled_negative_rating_window"] = neg_window
    qa["cold_start_records"] = int(rec["is_cold_start"].sum())
    qa["low_confidence_tag_records"] = int(rec["is_low_confidence_tag"].sum())
    qa["users_in_records"] = int(rec["handle"].nunique())
    qa["problems_in_records"] = int(rec["problem_key"].nunique())
    for col in ["user_rating", "user_max_rating", "user_overall_acceptance_rate",
                "user_tag_acceptance_rate", "days_since_last_practice"]:
        qa[f"missing_{col}"] = int(rec[col].isna().sum())
    return rec, joined, dict(qa)


def build_profiles(subs_valid: pd.DataFrame, info_handle: dict, rating_history: dict[str, list[dict]],
                   records: pd.DataFrame) -> dict:
    profiles: dict[str, dict] = {}
    for handle, grp in subs_valid.groupby("handle"):
        rh = rating_history.get(handle, [])
        info = info_handle.get(handle, {})
        latest_rating = rh[-1].get("newRating") if rh else info.get("rating")
        max_rating = info.get("maxRating")
        if rh:
            max_rating = max([x.get("oldRating", 0) or 0 for x in rh] + [x.get("newRating", 0) or 0 for x in rh])
        tag_stats: dict[str, dict] = {}
        for tag, tg in grp.groupby("primary_tag"):
            attempts = int(len(tg))
            accepted = int(tg["accepted"].sum())
            tag_stats[tag] = {"attempts": attempts, "accepted": accepted,
                              "acceptance_rate": round(accepted / attempts, 4) if attempts else None}
        rec_user = records[records["handle"] == handle]
        profiles[handle.lower()] = {
            "handle": handle,
            "rating": int(latest_rating) if latest_rating is not None else None,
            "max_rating": int(max_rating) if max_rating is not None else None,
            "rank": info.get("rank"),
            "contests_participated": int(len(rh)) if rh else int(rec_user["user_contest_participation"].max() or 0),
            "total_valid_submissions": int(len(grp)),
            "overall_acceptance_rate": round(float(grp["accepted"].mean()), 4),
            "problems_attempted": int(grp["problem_key"].nunique()),
            "problems_solved": int(grp.loc[grp["accepted"], "problem_key"].nunique()),
            "first_submission_time": int(grp["time"].min()),
            "last_submission_time": int(grp["time"].max()),
            "tag_stats": tag_stats,
            "cold_start": bool(len(grp) < COLD_START_PRIOR_SUBMISSIONS),
        }
    return profiles


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--neg-ratio", type=int, default=2, help="sampled unattempted negatives per accepted record")
    parser.add_argument("--neg-window", type=int, default=150, help="difficulty window (+-rating) for negative sampling")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    problem_meta, catalog, qa_problems = load_problem_catalog()
    subs, info_by_handle, rating_history, qa_raw = load_raw_submissions()
    if subs.empty:
        print("No submissions available yet; run scripts/scrape_codeforces.py first.")
        sys.exit(1)
    rec, joined, qa_records = build_records(
        subs, problem_meta, rating_history, info_by_handle,
        neg_ratio=args.neg_ratio, neg_window=args.neg_window, seed=args.seed)
    profiles = build_profiles(joined, info_by_handle, rating_history, rec)

    # persist
    rec.to_parquet(OUT / "user_problem_records.parquet", index=False)
    joined[["handle", "submission_id", "problem_key", "time", "verdict", "accepted", "language",
            "runtime_ms", "memory_bytes", "problem_rating", "primary_tag", "tags"]].to_parquet(
        OUT / "submissions.parquet", index=False)
    catalog.to_csv(OUT / "problem_catalog.csv", index=False)
    (OUT / "user_profiles.json").write_text(json.dumps(profiles, ensure_ascii=False), encoding="utf-8")

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "problemset": qa_problems,
        "raw": qa_raw,
        "records": qa_records,
        "users_profiled": len(profiles),
        "thresholds": {
            "cold_start_prior_submissions": COLD_START_PRIOR_SUBMISSIONS,
            "low_confidence_tag_attempts": LOW_CONFIDENCE_TAG_ATTEMPTS,
            "days_since_practice_cap": DAYS_SINCE_PRACTICE_CAP,
            "excluded_verdicts": sorted(v for v in EXCLUDED_VERDICTS if v),
        },
        "split_time_range": {
            "min_first_attempt": int(rec["first_attempt_time"].min()),
            "max_first_attempt": int(rec["first_attempt_time"].max()),
        },
    }
    (OUT / "data_quality_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("\nTop primary tags:", Counter(rec["primary_tag"]).most_common(10))
    print("Records:", len(rec), "users:", rec["handle"].nunique(), "problems:", rec["problem_key"].nunique())
    print("Acceptance rate:", round(float(rec["accepted"].mean()), 4))


if __name__ == "__main__":
    main()
