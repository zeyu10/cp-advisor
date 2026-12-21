---
title: Common Competitive Programming Bugs and Debugging Checklist
slug: common-bugs-and-debugging
source: Original synthesis (SWE402 project author)
source_url: https://cp-algorithms.com/
source_urls: https://cp-algorithms.com/
license: CC BY 4.0 (original text)
author: SWE402 Project Author
tags: debugging, implementation, array bounds, overflow
---

## Overview

Most failed submissions in algorithmic contests come from a small set of recurring implementation mistakes. This checklist lists the most common causes of wrong answers, runtime errors, and time limit exceeded verdicts, together with a practical debugging routine that can be applied during a contest.

## Array out-of-bounds errors

An out-of-bounds access happens when code reads or writes an index outside the valid range of an array or vector. Common causes of array out-of-bounds errors include: using 1-based indexing while allocating an array of size n instead of n+1; forgetting to check that an index is non-negative before subtracting one; accessing `a[i+1]` or `dp[i][k+1]` in the last iteration of a loop; off-by-one errors in binary search bounds (`lo`, `hi`, `mid+1`, `mid-1`); mixing up the number of rows and columns of a 2D grid; and using a negative index that silently reads memory in C++ instead of raising an exception. In C++ an out-of-bounds write does not always crash; it can corrupt other variables and produce a wrong answer, so compile with `-fsanitize=address,undefined` during local debugging whenever possible.

To prevent array out-of-bounds errors, size arrays with a small safety margin when constraints are small, prefer `std::vector` with `.at()` during debugging, double-check every loop boundary, and assert index ranges in local tests. Pay particular attention to intervals such as `[l, r]` and half-open ranges `[l, r)` and keep one convention throughout the solution.

## Integer overflow and numeric issues

A 32-bit signed `int` holds values up to about 2.1 * 10^9. Multiplying two values near 10^9 overflows silently. Sums of n values near 10^9 overflow when n is larger than 2. Use `long long` for sums, products, DP costs, and counters; cast at least one operand before multiplying (`1LL * a * b`). Watch for `int mid = (lo + hi) / 2` overflowing, and prefer `lo + (hi - lo) / 2`. When computing modulo values, apply `%` after each operation and avoid negative results. For geometry problems, floating point comparisons should use an epsilon and avoid equality checks.

## Wrong answer from initialization and state

Uninitialized variables and arrays contain garbage values. Initialize DP tables with a correct sentinel (for example a large value for minimum DP) and make sure the sentinel plus an added cost cannot overflow. Reset arrays between test cases. Check that the greedy exchange argument is actually valid, that the DP state contains all information needed for future decisions, and that base cases are handled before the transition. When a sample passes but hidden tests fail, write a brute-force solution for small n and compare on random tests with a script.

## Time limit exceeded and memory limit exceeded

Time limit exceeded usually means the complexity is too high for the constraints, an inner loop repeats unnecessary work, recursion lacks memoization, or input/output is not fast enough. Use fast I/O in C++ (`ios::sync_with_stdio(false); cin.tie(nullptr);`) and avoid flushing with `endl` inside loops. Estimate the number of operations from the constraints: roughly 10^8 simple operations per second in C++, so an O(n^2) algorithm is fine for n <= 5000 but not for n = 2 * 10^5, which needs O(n log n) or O(n). Memory limit exceeded often comes from allocating a large 2D table of `long long` when n is 10^4 (800 MB), or from storing many vectors inside a queue; compute the memory as number of cells times bytes per element.

## Runtime errors and recursion depth

Runtime errors (crash, segmentation fault) are often caused by deep recursion exceeding the stack (for example a DFS on a path of 2 * 10^5 vertices or recursive DP without memoization), out-of-bounds vector access, division by zero, or invalid iterator use. For large graphs use an iterative BFS/DFS or increase stack size carefully. Always check for zero before dividing; in modular arithmetic, check that the denominator is coprime with the modulus.

## Debugging routine

First reproduce the failure on the smallest possible input. Add assertions for preconditions and invariants. Print intermediate states for small cases, comparing them with a brute-force implementation. Check boundary cases explicitly: n = 1, all values equal, maximum values, disconnected graphs, and negative numbers. Read the statement again for indexing, multiple test cases, and output format. Finally, remove debug output before submitting.

## Sources and further reading

- CP-Algorithms (algorithm references and implementation notes): https://cp-algorithms.com/
- CP-Algorithms, "Binary search" (common boundary mistakes): https://cp-algorithms.com/num_methods/binary_search.html
