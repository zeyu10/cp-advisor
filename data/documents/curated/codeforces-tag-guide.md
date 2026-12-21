---
title: Codeforces Tag Reference and Learning Order
slug: codeforces-tag-guide
source: Original synthesis (SWE402 project author)
source_url: https://codeforces.com/problemset/tags
source_urls: https://codeforces.com/problemset/tags, https://cp-algorithms.com/
license: CC BY 4.0 (original text)
author: SWE402 Project Author
tags: tags, topics, learning path
---

## How Codeforces tags describe problems

Codeforces attaches one or more topic tags to every problem in its public problem set. Tags describe the main techniques needed to solve the problem rather than its full solution. Common tags include: implementation (careful simulation and data handling), greedy (exchange arguments and locally optimal choices), dp (dynamic programming), graphs (traversals and graph structure), shortest paths, dfs and similar, trees, binary search, two pointers, data structures, dsu, bitmasks, strings, number theory, combinatorics, math, geometry, sortings, and games. A problem can have several tags, for example both `dp` and `trees`, and its primary difficulty comes from the combination.

## Suggested learning order for beginners

A practical sequence for learners is: first implementation, sortings and simple math; then greedy, two pointers, prefix sums and binary search; then basic dynamic programming (recursion with memoization, knapsack, and longest increasing subsequence); then graph basics (BFS, DFS, connected components, topological sort); then trees and lowest common ancestors, disjoint set union, and segment trees or Fenwick trees; finally number theory, string algorithms, and advanced DP optimizations. This order introduces each technique only after its prerequisites are comfortable.

## Common tag combinations and what they mean

The combination `dp` + `trees` usually points to tree DP where each state aggregates children. `binary search` + `greedy` usually signals binary search on the answer with a feasibility check. `graphs` + `shortest paths` suggests BFS for unweighted graphs or Dijkstra for non-negative weights. `dp` + `bitmasks` limits n to roughly 15 to 20 because the state is a subset mask. `data structures` + `two pointers` often means maintaining a sliding window with a balanced structure. Recognising these patterns helps a learner choose the right study material before reading hints.

## How to use tags for personalised practice

Identify one target tag for the week. Filter the problem archive by that tag and by a difficulty band slightly above the current rating. Solve one easier problem to recall the patterns, then two or three problems at the target difficulty. After each problem, note which other tags appeared, because difficulty often comes from combining the target tag with another technique.

## Sources and further reading

- Codeforces problem archive with tag and rating filters: https://codeforces.com/problemset/tags
- CP-Algorithms (topic tutorials): https://cp-algorithms.com/
