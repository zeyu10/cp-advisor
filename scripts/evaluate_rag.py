#!/usr/bin/env python
"""Systematic evaluation of the RAG pipeline on >= 5 test questions.

For every test question the script calls the RAG pipeline (retrieval + answer),
then computes:
  * Retrieval Precision@3 (share of top-3 chunks coming from expected documents)
  * Hit@3 / Recall@3 (whether expected documents are retrieved in the top 3)
  * citation count, groundedness, keyword coverage of the answer
  * an automatic relevance score (0-2) and, when a Gemini key is configured,
    an additional 1-5 LLM-judge relevance score
  * abstention correctness on an unanswerable control question

Results -> data/eval/rag_eval_results.json, figure -> report/figures/rag_evaluation.png
"""
from __future__ import annotations

import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from backend.app.agent.llm import get_llm  # noqa: E402
from backend.app.config import get_settings  # noqa: E402
from backend.app.rag.pipeline import get_rag_pipeline  # noqa: E402
from backend.app.rag.vector_store import ensure_ingested  # noqa: E402

EVAL_SET = [
    {
        "id": "Q1", "type": "conceptual",
        "question": "How should states be defined in dynamic programming?",
        "expected_docs": ["cpa-intro-to-dp", "cur-interval-dynamic-programming"],
        "keywords": ["state"],
    },
    {
        "id": "Q2", "type": "factual", "tag": "dp",
        "question": "What is the typical time complexity of interval DP?",
        "expected_docs": ["cur-interval-dynamic-programming"],
        "keywords": ["n^3", "n^2", "o(n"],
    },
    {
        "id": "Q3", "type": "factual",
        "question": "What are common causes of array out-of-bounds errors in competitive programming?",
        "expected_docs": ["cur-common-bugs-and-debugging"],
        "keywords": ["index", "bounds"],
    },
    {
        "id": "Q4", "type": "conceptual", "tag": "graphs",
        "question": "What types of graphs is Dijkstra's algorithm suitable for?",
        "expected_docs": ["cpa-dijkstra", "cpa-dijkstra-sparse", "cur-graph-algorithm-selection"],
        "keywords": ["non-negative", "nonnegative"],
    },
    {
        "id": "Q5", "type": "conceptual", "tag": "binary search",
        "question": "When should I use binary search on the answer?",
        "expected_docs": ["cpa-binary-search"],
        "keywords": ["monotonic", "answer", "binary search"],
    },
    {
        "id": "Q6", "type": "factual", "tag": "graphs",
        "question": "What is the time complexity of Dijkstra's algorithm with a binary heap priority queue?",
        "expected_docs": ["cpa-dijkstra", "cpa-dijkstra-sparse"],
        "keywords": ["log", "o("],
    },
    {
        "id": "Q7", "type": "conceptual", "tag": "graphs",
        "question": "How is a negative cycle detected with the Bellman-Ford algorithm?",
        "expected_docs": ["cpa-bellman-ford", "cur-graph-algorithm-selection"],
        "keywords": ["negative", "relax"],
    },
    {
        "id": "Q8", "type": "factual", "tag": "data structures",
        "question": "Which data structure supports union and find operations efficiently?",
        "expected_docs": ["cpa-disjoint-set-union"],
        "keywords": ["disjoint", "union", "find"],
    },
    {
        "id": "Q9", "type": "unanswerable_control",
        "question": "How do I configure a MongoDB replica set on Kubernetes?",
        "expected_docs": [],
        "keywords": [],
        "expect_abstain": True,
    },
]


def keyword_coverage(answer: str, keywords: list[str]) -> float:
    if not keywords:
        return float("nan")
    text = answer.lower()
    hits = sum(1 for k in keywords if k.lower() in text)
    return hits / len(keywords)


def judge_with_gemini(question: str, answer: str, passages: list[dict]) -> int | None:
    llm = get_llm()
    if llm is None:
        return None
    try:
        prompt = (
            "Rate how well the ANSWER answers the QUESTION using only the PASSAGES on a 1-5 scale "
            "(5 = fully correct, relevant and supported by passages; 1 = irrelevant or unsupported).\n"
            f"QUESTION: {question}\nANSWER: {answer}\nPASSAGES: "
            + " || ".join(p.get("text", "")[:500] for p in passages[:3])
            + '\nReturn JSON: {"score": <int 1-5>, "reason": "..."}'
        )
        data = llm.generate_json(prompt, temperature=0.0)
        score = int(data.get("score"))
        return score if 1 <= score <= 5 else None
    except Exception:
        return None


def main() -> None:
    settings = get_settings()
    ensure_ingested(force=False)
    pipeline = get_rag_pipeline()
    rows = []
    for item in EVAL_SET:
        result = pipeline.answer(item["question"], top_k=3, tag=item.get("tag"), use_llm=True)
        retrieved = result["retrieved"]
        top_docs = [r.get("doc_id") or r.get("chunk_id", "").rsplit("-", 1)[0] for r in retrieved]
        # chunk_id prefix fallback: map via title if doc_id missing
        expected = set(item["expected_docs"])
        relevant_flags = []
        for r, doc in zip(retrieved, top_docs):
            slug = doc if doc in expected else None
            if slug is None:
                # derive doc slug from chunk_id e.g. cpa-intro-to-dp-003 -> cpa-intro-to-dp
                cid = r["chunk_id"]
                m = re.match(r"(.+)-\d{3}$", cid)
                slug = m.group(1) if m else cid
            relevant_flags.append(slug in expected)
        precision_at_3 = (sum(relevant_flags) / len(relevant_flags)) if retrieved and expected else (0.0 if expected else float("nan"))
        hit_at_3 = bool(any(relevant_flags)) if expected else False
        coverage = keyword_coverage(result["answer"], item["keywords"])
        grounded = bool(result.get("grounded"))
        abstained = bool(result.get("abstained"))
        if item.get("expect_abstain"):
            relevance = 2 if abstained else 0
        else:
            if precision_at_3 >= 0.66 and coverage >= 0.5 and grounded:
                relevance = 2
            elif hit_at_3 and grounded:
                relevance = 1
            else:
                relevance = 0
        llm_score = judge_with_gemini(item["question"], result["answer"], retrieved) if not item.get("expect_abstain") else None
        rows.append({
            "id": item["id"], "type": item["type"], "question": item["question"], "tag": item.get("tag"),
            "expected_docs": item["expected_docs"],
            "retrieved_top3_docs": top_docs,
            "retrieved_top3_chunk_ids": [r["chunk_id"] for r in retrieved],
            "retrieved_top3_scores": [r["score"] for r in retrieved],
            "precision_at_3": None if (isinstance(precision_at_3, float) and np.isnan(precision_at_3)) else round(precision_at_3, 3),
            "hit_at_3": hit_at_3,
            "citation_count": len(result["citations"]),
            "grounded": grounded,
            "abstained": abstained,
            "keyword_coverage": None if (isinstance(coverage, float) and np.isnan(coverage)) else round(coverage, 3),
            "auto_relevance_0_2": relevance,
            "llm_judge_1_5": llm_score,
            "answer_chars": len(result["answer"]),
            "llm_mode": result["llm_mode"],
            "answer": result["answer"],
        })

    answerable = [r for r in rows if r["type"] != "unanswerable_control"]
    control = [r for r in rows if r["type"] == "unanswerable_control"]
    precisions = [r["precision_at_3"] for r in answerable if r["precision_at_3"] is not None]
    coverages = [r["keyword_coverage"] for r in answerable if r["keyword_coverage"] is not None]
    llm_scores = [r["llm_judge_1_5"] for r in rows if r["llm_judge_1_5"] is not None]
    summary = {
        "num_questions": len(rows),
        "num_answerable": len(answerable),
        "num_control": len(control),
        "retrieval_precision_at_3_mean": round(float(np.mean(precisions)), 3) if precisions else None,
        "retrieval_hit_at_3_rate": round(float(np.mean([r["hit_at_3"] for r in answerable])), 3),
        "mean_citations_per_answer": round(float(np.mean([r["citation_count"] for r in answerable])), 2),
        "answer_grounded_rate": round(float(np.mean([r["grounded"] for r in answerable])), 3),
        "answer_unsupported_rate": round(float(np.mean([not r["grounded"] for r in answerable])), 3),
        "mean_keyword_coverage": round(float(np.mean(coverages)), 3) if coverages else None,
        "mean_auto_relevance_0_2": round(float(np.mean([r["auto_relevance_0_2"] for r in answerable])), 3),
        "mean_llm_judge_1_5": round(float(np.mean(llm_scores)), 2) if llm_scores else None,
        "abstention_correct_rate_on_control": round(float(np.mean([r["abstained"] for r in control])), 3) if control else None,
        "llm_modes_used": sorted({r["llm_mode"] for r in rows}),
    }
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": {
            "embedding_model": settings.embedding_model, "vector_store": "Qdrant (cosine)",
            "top_k": 3, "rag_min_score": settings.rag_min_score,
            "chunking": {"chunk_size": 1000, "target_size": 900, "overlap": 150, "min_chunk": 100},
            "llm_model": settings.gemini_model if settings.llm_available else "offline_extractive (no GEMINI_API_KEY configured at evaluation time)",
        },
        "summary": summary,
        "per_question": rows,
    }
    out_path = settings.rag_eval_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # figure
    names = [r["id"] for r in rows]
    prec = [r["precision_at_3"] if r["precision_at_3"] is not None else 0 for r in rows]
    cov = [r["keyword_coverage"] if r["keyword_coverage"] is not None else 0 for r in rows]
    rel = [r["auto_relevance_0_2"] / 2 for r in rows]
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.bar(x - 0.27, prec, width=0.26, label="Precision@3", color="#2563eb")
    ax.bar(x, cov, width=0.26, label="Keyword coverage", color="#16a34a")
    ax.bar(x + 0.27, rel, width=0.26, label="Auto relevance / 2", color="#f59e0b")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r['id']}\n({'control' if r['type']=='unanswerable_control' else r['type']})" for r in rows], fontsize=8)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("score (0-1)")
    ax.set_title("RAG evaluation on the test question set (retrieval, grounding, relevance)")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    for fig_dir in (ROOT / "report" / "figures", ROOT / "data" / "insights" / "figures"):
        fig_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(fig_dir / "rag_evaluation.png", dpi=150)
    plt.close(fig)

    # merge into insights.json when available so the dashboard lists the figure
    insights_path = settings.insights_dir / "insights.json"
    if insights_path.exists():
        insights = json.loads(insights_path.read_text(encoding="utf-8"))
        figs = insights.setdefault("figures", [])
        if not any(f.get("file") == "rag_evaluation.png" for f in figs):
            figs.append({"file": "rag_evaluation.png", "caption": "RAG evaluation on 9 test questions (Precision@3, keyword coverage, relevance)"})
        insights["rag"] = {"chunks": settings.data_dir.joinpath("processed", "chunks.jsonl").read_text(encoding="utf-8").count("\n"), "evaluation": summary}
        insights_path.write_text(json.dumps(insights, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    for r in rows:
        print(f"{r['id']}: P@3={r['precision_at_3']} hit={r['hit_at_3']} cites={r['citation_count']} "
              f"grounded={r['grounded']} abstained={r['abstained']} coverage={r['keyword_coverage']} rel={r['auto_relevance_0_2']} "
              f"docs={r['retrieved_top3_docs']}")
    from backend.app.rag.vector_store import close_vector_store
    close_vector_store()


if __name__ == "__main__":
    main()
