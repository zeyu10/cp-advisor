---
title: Choosing Graph Algorithms - BFS, DFS, Dijkstra, Bellman-Ford and Floyd-Warshall
slug: graph-algorithm-selection
source: Original synthesis (SWE402 project author)
source_url: https://cp-algorithms.com/graph/dijkstra.html
source_urls: https://cp-algorithms.com/graph/dijkstra.html, https://cp-algorithms.com/graph/bellman_ford.html, https://cp-algorithms.com/graph/breadth-first-search.html, https://cp-algorithms.com/graph/all-pair-shortest-path-floyd-warshall.html
license: CC BY 4.0 (original text); underlying references CC BY-SA 4.0
author: SWE402 Project Author
tags: graphs, shortest paths, dijkstra, bfs, bellman-ford, floyd-warshall
---

## Selecting a shortest-path algorithm

The right shortest-path algorithm depends on three properties of the graph: whether edge weights are present, whether weights can be negative, and whether a single source or all pairs are needed.

## When is Dijkstra's algorithm suitable?

Dijkstra's algorithm computes single-source shortest paths on a directed or undirected graph whose edge weights are non-negative (zero weights are allowed). It is suitable for graphs with non-negative weights, including positive integer weights and sparse graphs with up to about 2 * 10^5 vertices and edges. With a binary heap priority queue, the running time is O((n + m) log n), and with a Fibonacci heap it is O(m + n log n). Dijkstra's algorithm is not suitable when the graph contains negative-weight edges, because the greedy relaxation assumes that once a vertex is extracted with the smallest tentative distance, no shorter path through an unprocessed vertex can exist; negative edges break that assumption. For negative edges use Bellman-Ford, and for negative cycles use cycle detection.

Dijkstra's algorithm can handle multi-edges and self-loops without change. When all edge weights are equal (for example weight 1), a plain BFS in O(n + m) is simpler and faster. For 0-1 weights, 0-1 BFS with a deque runs in O(n + m).

## Other graph algorithms

Breadth-first search (BFS) finds shortest paths in an unweighted graph and is also used for connected components, bipartite checking, and multi-source propagation. Depth-first search (DFS) is used for cycle detection, topological sorting, connected components, bridges and cut points, and strongly connected components. Bellman-Ford computes single-source shortest paths in O(n * m) and works with negative edges; it can also detect negative cycles reachable from the source. Floyd-Warshall computes all-pairs shortest paths in O(n^3) and is suitable for dense graphs with n <= 500; it also handles negative edges when there are no negative cycles. Kruskal's algorithm with a disjoint set union computes a minimum spanning tree in O(m log m) for undirected weighted graphs; Prim's algorithm is an alternative suited to dense graphs.

## Practical notes

Use a large sentinel (for example 4 * 10^18 with long long) for infinity and check for overflow before adding weights. Store adjacency lists as `vector<vector<pair<int,int>>>` for sparse graphs. Clear the graph data structure between test cases. Multi-source shortest paths can be computed by pushing all sources into the queue with distance zero. When reading constraints, check whether the graph is directed, whether weights are guaranteed non-negative, and whether connectivity is guaranteed.

## Sources and further reading

- CP-Algorithms, "Dijkstra - Finding shortest paths in a graph with non-negative edge weights": https://cp-algorithms.com/graph/dijkstra.html
- CP-Algorithms, "Bellman-Ford - Finding shortest paths with negative weights": https://cp-algorithms.com/graph/bellman_ford.html
- CP-Algorithms, "Breadth First Search": https://cp-algorithms.com/graph/breadth-first-search.html
- CP-Algorithms, "Floyd-Warshall - finding all shortest paths": https://cp-algorithms.com/graph/all-pair-shortest-path-floyd-warshall.html
