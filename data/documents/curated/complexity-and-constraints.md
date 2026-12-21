---
title: Reading Constraints to Estimate Time Complexity
slug: complexity-and-constraints
source: Original synthesis (SWE402 project author)
source_url: https://cp-algorithms.com/
source_urls: https://cp-algorithms.com/
license: CC BY 4.0 (original text)
author: SWE402 Project Author
tags: complexity, constraints, time limit
---

## Constraints are a hint about the intended complexity

In competitive programming the input limits in a problem statement are chosen to match the intended algorithm. Reading n, m, and the number of test cases before coding helps to rule out algorithms that are too slow and to guess which technique is expected. A common rule of thumb for C++ is that about 10^8 simple operations fit in one second of CPU time; the real constant depends on the operations, the data structures, and the time limit of the problem.

## Typical constraint-to-complexity mapping

If n is at most 10 to 20, a subset enumeration or bitmask DP in O(2^n * n) is likely expected. If n is at most 500, an O(n^3) algorithm such as Floyd-Warshall or plain interval DP is acceptable. If n is at most 5000, an O(n^2) algorithm is usually intended. If n is up to 2 * 10^5 or 10^6, the intended complexity is typically O(n log n) or O(n), using sorting, binary search, prefix sums, two pointers, a Fenwick tree, a segment tree, or a linear traversal. If m is much larger than n in a graph problem, O(n * m) algorithms like Bellman-Ford become too slow and a heap-based Dijkstra algorithm may be needed. When the number of test cases t is large, the total input size is bounded, so an O(n log n) solution with a big constant can still pass, while an O(n^2) solution will not.

## Practical estimation

Count the nested loops of the planned solution and multiply by the maximum input size. For example, n = 2000 with two nested loops gives 4 * 10^6 operations, which is fast; n = 2 * 10^5 with two nested loops gives 4 * 10^10 operations, which is far too slow. Remember that recursion with memoization has one state per unique argument set, and a BFS or DFS visits each vertex and edge once. Log factors from binary search or heap operations are small enough that an O(n log n) algorithm is usually safe for n up to a few hundred thousand.

## Sources and further reading

- CP-Algorithms (algorithm tutorials with complexity analysis): https://cp-algorithms.com/
