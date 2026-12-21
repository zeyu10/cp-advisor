#!/usr/bin/env python
"""Download the public CP-Algorithms pages used as the RAG document collection.

Source: https://cp-algorithms.com (license: CC BY-SA 4.0, attribution retained
in the front matter of every processed document).  Raw HTML is cached under
data/documents/raw/cp-algorithms/; cleaned text is written by
scripts/prepare_documents.py.

Usage:
    python scripts/fetch_documents.py
"""
from __future__ import annotations

import json
import time
from datetime import date
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "documents" / "raw" / "cp-algorithms"

# slug, URL path, tags used for optional metadata filtering
PAGES = [
    ("intro-to-dp", "dynamic_programming/intro-to-dp.html", ["dp", "dynamic programming"]),
    ("knapsack", "dynamic_programming/knapsack.html", ["dp", "knapsack"]),
    ("longest-increasing-subsequence", "dynamic_programming/longest_increasing_subsequence.html", ["dp", "lis"]),
    ("divide-and-conquer-dp", "dynamic_programming/divide-and-conquer-dp.html", ["dp", "divide and conquer"]),
    ("dijkstra", "graph/dijkstra.html", ["graphs", "shortest paths", "dijkstra"]),
    ("dijkstra-sparse", "graph/dijkstra_sparse.html", ["graphs", "shortest paths", "dijkstra"]),
    ("breadth-first-search", "graph/breadth-first-search.html", ["graphs", "bfs"]),
    ("depth-first-search", "graph/depth-first-search.html", ["graphs", "dfs"]),
    ("topological-sort", "graph/topological-sort.html", ["graphs", "topological sort"]),
    ("bellman-ford", "graph/bellman_ford.html", ["graphs", "shortest paths", "bellman-ford"]),
    ("floyd-warshall", "graph/all-pair-shortest-path-floyd-warshall.html", ["graphs", "shortest paths", "floyd-warshall"]),
    ("mst-kruskal", "graph/mst_kruskal.html", ["graphs", "mst", "dsu"]),
    ("strongly-connected-components", "graph/strongly-connected-components.html", ["graphs", "scc"]),
    ("lca", "graph/lca.html", ["trees", "lca"]),
    ("dinic", "graph/dinic.html", ["graphs", "max flow"]),
    ("disjoint-set-union", "data_structures/disjoint_set_union.html", ["data structures", "dsu"]),
    ("segment-tree", "data_structures/segment_tree.html", ["data structures", "segment tree"]),
    ("fenwick", "data_structures/fenwick.html", ["data structures", "fenwick", "bit"]),
    ("sparse-table", "data_structures/sparse-table.html", ["data structures", "rmq"]),
    ("binary-search", "num_methods/binary_search.html", ["binary search"]),
    ("ternary-search", "num_methods/ternary_search.html", ["binary search", "ternary search"]),
    ("prefix-function", "string/prefix-function.html", ["strings", "kmp"]),
    ("string-hashing", "string/string-hashing.html", ["strings", "hashing"]),
    ("binary-exponentiation", "algebra/binary-exp.html", ["math", "binary exponentiation"]),
    ("sieve-of-eratosthenes", "algebra/sieve-of-eratosthenes.html", ["math", "number theory"]),
    ("binomial-coefficients", "combinatorics/binomial-coefficients.html", ["math", "combinatorics"]),
]

BASE = "https://cp-algorithms.com/"


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({"User-Agent": "SWE402-DM-Coursework-Research-Client/1.0 (educational RAG corpus)"})
    manifest = []
    for slug, path, tags in PAGES:
        html_path = RAW_DIR / f"{slug}.html"
        if not html_path.exists():
            url = BASE + path
            resp = session.get(url, timeout=60)
            resp.raise_for_status()
            html_path.write_text(resp.text, encoding="utf-8")
            print(f"downloaded {slug} ({len(resp.content)} bytes)")
            time.sleep(0.5)
        else:
            print(f"cached {slug}")
        manifest.append({
            "slug": slug,
            "url": BASE + path,
            "html_file": html_path.name,
            "tags": tags,
            "source": "CP-Algorithms",
            "author": "CP-Algorithms contributors",
            "license": "CC BY-SA 4.0",
            "retrieved": date.today().isoformat(),
        })
    (RAW_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Manifest written with {len(manifest)} pages")


if __name__ == "__main__":
    main()
