---
title: Interval Dynamic Programming - Overview and Complexity
slug: interval-dynamic-programming
source: Original synthesis (SWE402 project author)
source_url: https://cp-algorithms.com/dynamic_programming/intro-to-dp.html
source_urls: https://cp-algorithms.com/dynamic_programming/intro-to-dp.html, https://cp-algorithms.com/dynamic_programming/knuth-optimization.html
license: CC BY 4.0 (original text); underlying references CC BY-SA 4.0
author: SWE402 Project Author
tags: dp, dynamic programming, interval dp, complexity
---

## What is interval dynamic programming?

Interval dynamic programming (also called range DP) is a technique for problems whose subproblems are contiguous ranges of an array or a sequence. The state is defined by two endpoints, usually written as `dp[l][r]`, and stores the best answer (minimum cost, maximum score, number of ways, or feasibility) for the subarray from index `l` to index `r` inclusive.

Typical problems that use interval DP include matrix-chain multiplication, the burst balloons problem, palindrome partitioning, optimal binary search tree construction, polygon triangulation, and removing boxes or merging stones with a cost per merge. Many bracket sequence and "merge adjacent elements" problems are also interval DP problems.

## How should the state be defined?

A good interval DP state has three parts: the two endpoints `l` and `r`, and a small amount of extra information if the problem needs it (for example, which side a matching bracket ended on, or whether the interval has already been combined). The state must be defined so that every larger interval can be built from strictly smaller intervals.

The base cases are intervals of length 1 (and sometimes length 0 or 2). A single element usually has a trivial answer: cost 0, one way, or the value of the element itself. Then intervals are processed in increasing order of length, from length 2 up to `n`.

## Transition pattern and typical time complexity

The standard transition enumerates every split point `k` between `l` and `r-1`:

```
dp[l][r] = min over k in [l, r-1] of ( dp[l][k] + dp[k+1][r] + cost(l, k, r) )
```

If there are O(n^2) intervals and each interval tries O(n) split points, the total time complexity is O(n^3) and the memory complexity is O(n^2). Therefore, plain interval DP is typically used when n is at most a few hundred (for example n <= 500). The cost function itself should be computable in O(1) using prefix sums; if the cost is computed in O(n), the total time becomes O(n^4).

Some special interval DP problems only enumerate one side or use a different state, which can reduce the transition cost to O(1) per state and the total time to O(n^2). Examples include problems where the transition depends only on adjacent intervals or on a prefix/suffix choice.

## Optimization with Knuth's optimization

When the cost function `cost(l, k, r)` satisfies the quadrangle inequality and the monotonicity condition, Knuth's optimization can be applied. It restricts the split point search to the range between `opt[l][r-1]` and `opt[l+1][r]`, which reduces the total time complexity from O(n^3) to O(n^2). The memory complexity stays O(n^2) because the whole DP table and the optimal split table are stored. Knuth's optimization is commonly used in optimal binary search tree and merging-stones style problems.

## Practical tips and common mistakes

Process intervals by increasing length, not by increasing `l`, otherwise the subintervals you need will not be computed yet. Make sure the split ranges are valid (`l <= k < r`) to avoid out-of-bounds accesses. Use `long long` in C++ for costs that can exceed 2^31-1; merging n values up to 10^9 can overflow a 32-bit signed integer. Initialize DP cells to a large sentinel value that is safely below the maximum integer, and use memoization for top-down implementations with care for recursion depth (n up to a few hundred is usually fine, larger n may cause stack overflow).

## Choosing an interval DP approach under contest constraints

If n <= 500, an O(n^3) interval DP may pass only with a small constant factor; prefer iterative loops in the order length, l, k and store the table as a flat array when possible. If n <= 3000 and the transition satisfies Knuth's conditions, an O(n^2) optimized DP is required. If the state needs extra dimensions, remember that memory and time multiply by the number of extra states.

## Sources and further reading

- CP-Algorithms, "Introduction to Dynamic Programming": https://cp-algorithms.com/dynamic_programming/intro-to-dp.html
- CP-Algorithms, "Knuth's optimization": https://cp-algorithms.com/dynamic_programming/knuth-optimization.html
