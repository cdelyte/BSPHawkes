"""Plant graph utilities: hop distances and control graphs."""

from collections import deque

import numpy as np


def hop_distances(n, edges, bidirectional_sources=()):
    """Shortest directed hop distances on a cause -> effect graph.

    Parameters
    ----------
    n : number of variables.
    edges : iterable of (cause, effect) pairs.
    bidirectional_sources : variables whose outgoing edges are also added in
        reverse (e.g. manipulated variables in closed control loops).

    Returns
    -------
    D : (n, n) array, D[j, i] = hops from j to i, np.inf if unreachable.
    in_graph : (n,) boolean mask of variables that appear in any edge.
    """
    bidirectional_sources = set(bidirectional_sources)
    adj = [set() for _ in range(n)]
    in_graph = np.zeros(n, bool)
    for c, e in edges:
        adj[c].add(e)
        in_graph[c] = in_graph[e] = True
        if c in bidirectional_sources:
            adj[e].add(c)
    D = np.full((n, n), np.inf)
    for s in np.flatnonzero(in_graph):
        D[s, s] = 0
        queue = deque([s])
        while queue:
            u = queue.popleft()
            for v in adj[u]:
                if D[s, v] == np.inf:
                    D[s, v] = D[s, u] + 1
                    queue.append(v)
    return D, in_graph


def reverse_edges(edges):
    """Flip every edge."""
    return [(e, c) for c, e in edges]


def shuffled_edges(edges, rng, max_tries=10_000):
    """Degree-preserving rewiring: permute effects, keep causes and degrees."""
    causes = [c for c, _ in edges]
    effects = [e for _, e in edges]
    for _ in range(max_tries):
        pairs = list(zip(causes, rng.permutation(effects)))
        if all(c != e for c, e in pairs) and len(set(pairs)) == len(edges):
            return [(int(c), int(e)) for c, e in pairs]
    raise RuntimeError("no valid degree-preserving shuffle found")


def random_edges(edges, rng):
    """Random directed graph on the same variables with the same edge count."""
    nodes = sorted({v for edge in edges for v in edge})
    out = set()
    while len(out) < len(edges):
        c, e = rng.choice(nodes, 2, replace=False)
        out.add((int(c), int(e)))
    return sorted(out)
