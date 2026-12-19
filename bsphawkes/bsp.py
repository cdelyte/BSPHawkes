"""Backward Shrinking Process (BSP): origin likelihood and credible origin sets.

For each candidate origin j, BSP computes the log-likelihood ratio of

    H_j : j is the origin, and later alarms may be triggered through the plant graph
    H_0 : every alarm is spontaneous (fault-free behaviour)

Alarms before t_j are spontaneous under both hypotheses and cancel, giving

    score(j) = w * s_j + sum_{i != j, t_i >= t_j, i reachable from j}
                             log(1 + q * rho**d(j, i) / p_i)

with s_j the onset rarity of j, p_i = P_ff(spontaneous first alarm of i by
t_i), and d(j, i) the directed hop distance. q * rho**d is the branching
probability of a Hawkes cascade along a d-hop path (rho: per-hop branching
ratio, q: trigger strength). Alarms of variables outside the graph are neutral.

Shrinking turns the scores into a posterior over origins and keeps the
smallest top-ranked set whose posterior mass reaches a target level.
"""

import numpy as np

from .graph import hop_distances


def origin_scores(onset, s, D, in_graph, rho, q, w=1.0):
    """Origin log-likelihood ratio for every alarming variable (-inf otherwise).

    Parameters
    ----------
    onset : (n,) onset times, np.inf for variables that do not alarm.
    s : (n,) onset rarity scores.
    D, in_graph : output of graph.hop_distances.
    rho, q, w : branching ratio, trigger strength, rarity weight.
    """
    onset = np.asarray(onset, float)
    n = len(onset)
    out = np.full(n, -np.inf)
    alarmed = np.isfinite(onset)
    if not alarmed.any():
        return out
    p = np.exp(-np.where(alarmed, s, 0.0))
    reach = np.isfinite(D)
    branch = np.where(reach, float(rho) ** np.where(reach, D, 0.0), 0.0)
    gain = np.log1p(q * branch / np.maximum(p, 1e-300)[None, :])
    mask = (alarmed[None, :] & in_graph[None, :] & in_graph[:, None]
            & (onset[None, :] >= onset[:, None]))
    np.fill_diagonal(mask, False)
    cascade = np.where(mask, gain, 0.0).sum(axis=1)
    out[alarmed] = w * s[alarmed] + cascade[alarmed]
    return out


def posterior(score, tau):
    """Posterior over origins, P(j) proportional to exp(score_j / tau), uniform prior."""
    score = np.asarray(score, float)
    ok = np.isfinite(score)
    p = np.zeros_like(score)
    if ok.any():
        z = score[ok] / tau
        z = np.exp(z - z.max())
        p[ok] = z / z.sum()
    return p


def credible_set(score, tau, level):
    """Smallest top-ranked set of variables whose posterior mass reaches `level`."""
    score = np.asarray(score, float)
    p = posterior(score, tau)
    members, mass = [], 0.0
    for v in np.argsort(-score, kind="stable"):
        if not np.isfinite(score[v]):
            break
        members.append(int(v))
        mass += p[v]
        if mass >= level - 1e-12:
            break
    return members


def set_coverage(scores, roots, tau, level):
    """Coverage, mean size and mean reduction of credible sets over many cases.

    scores : list of (n,) score arrays; roots : list of true origin indices.
    """
    cov, size, red = [], [], []
    for sc, rc in zip(scores, roots):
        members = credible_set(sc, tau, level)
        n_cand = int(np.isfinite(sc).sum())
        cov.append(rc in members)
        size.append(len(members))
        red.append(1.0 - len(members) / max(n_cand, 1))
    return float(np.mean(cov)), float(np.mean(size)), float(np.mean(red))


def calibrate_temperature(scores, roots, level, grid):
    """Smallest temperature in `grid` whose credible sets reach the target coverage."""
    for tau in grid:
        if set_coverage(scores, roots, tau, level)[0] >= level:
            return float(tau)
    return float(grid[-1])


class BSP:
    """Backward Shrinking Process on a fixed plant graph.

    Parameters
    ----------
    rarity : fitted onset_rarity.OnsetRarity.
    edges : list of (cause, effect) pairs.
    n_vars : number of variables.
    rho, q, w : branching ratio, trigger strength, rarity weight.
    bidirectional_sources : variables whose outgoing edges are also reversed.
    tau : posterior temperature used for credible sets.
    """

    def __init__(self, rarity, edges, n_vars, rho=0.6, q=0.1, w=1.0,
                 bidirectional_sources=(), tau=1.0):
        self.rarity = rarity
        self.edges = list(edges)
        self.rho, self.q, self.w, self.tau = rho, q, w, tau
        self.D, self.in_graph = hop_distances(n_vars, self.edges, bidirectional_sources)

    def score(self, onset):
        """Origin log-likelihood ratio for every variable."""
        return origin_scores(onset, self.rarity.score(onset), self.D, self.in_graph,
                             self.rho, self.q, self.w)

    def posterior(self, onset):
        return posterior(self.score(onset), self.tau)

    def credible_set(self, onset, level=0.9):
        return credible_set(self.score(onset), self.tau, level)
