"""Baseline origin scores: first alarm, Granger PageRank and transfer-entropy net flow.

All scores are (n,) arrays with -inf for non-candidates, so they are ranked
and evaluated exactly like BSP.
"""

import numpy as np
from scipy import stats


def first_alarm_score(onset):
    """Earlier alarm, higher score."""
    return -np.asarray(onset, float)


def granger_pagerank_score(X, cand, alpha=0.05, damping=0.85, iters=200):
    """Lag-1 pairwise Granger causality graph ranked by a reversed-edge random walk.

    X : (T, n) standardised series; cand : candidate variable indices.
    Edge i -> j is kept when the F-test of adding x_i(t-1) to the
    autoregression of x_j has p < alpha, weighted by the F statistic.
    The random walk follows edges from effect to cause (PageRank on the
    reversed graph), so mass accumulates at likely origins.
    """
    cand = list(cand)
    m = len(cand)
    n = X.shape[1]
    out = np.full(n, -np.inf)
    if m == 0:
        return out
    T = X.shape[0]
    Y, L = X[1:, cand], X[:-1, cand]
    df2 = T - 4
    F = np.zeros((m, m))
    P = np.ones((m, m))
    lag_ok = L.std(axis=0) >= 1e-12
    ones = np.ones(T - 1)
    for b in range(m):
        y = Y[:, b]
        if np.std(y) < 1e-12 or df2 <= 0:
            continue
        Q, _ = np.linalg.qr(np.column_stack([ones, L[:, b]]))
        r = y - Q @ (Q.T @ y)
        E = L - Q @ (Q.T @ L)
        ee = (E ** 2).sum(axis=0)
        ssr_r = r @ r
        ssr_u = ssr_r - np.where(ee > 1e-12, (E.T @ r) ** 2 / np.where(ee > 1e-12, ee, 1.0), 0.0)
        valid = lag_ok & (np.arange(m) != b) & (ssr_u > 0)
        f = np.where(valid, np.maximum((ssr_r - ssr_u) / np.where(valid, ssr_u, 1.0) * df2, 0.0), 0.0)
        F[:, b] = f
        P[:, b] = np.where(valid, stats.f.sf(f, 1, df2), 1.0)
    W = np.where(P < alpha, F, 0.0)
    R = W.T
    deg = R.sum(axis=1, keepdims=True)
    trans = np.where(deg > 0, R / np.where(deg > 0, deg, 1.0), 1.0 / m)
    v = np.full(m, 1.0 / m)
    for _ in range(iters):
        v = (1 - damping) / m + damping * (v @ trans)
    out[cand] = v
    return out


def transfer_entropy_score(X, cand, bins=3):
    """Net lag-1 transfer entropy (outgoing minus incoming) on quantile-binned series."""
    cand = list(cand)
    n = X.shape[1]
    out = np.full(n, -np.inf)
    if not cand:
        return out
    k = bins
    Q = {}
    for v in cand:
        edges = np.quantile(X[:, v], np.linspace(0, 1, k + 1)[1:-1])
        Q[v] = np.searchsorted(edges, X[:, v], side="right")
    m = len(cand)
    TE = np.zeros((m, m))
    for a, i in enumerate(cand):
        for b, j in enumerate(cand):
            if i == j:
                continue
            y1, y0, x0 = Q[j][1:], Q[j][:-1], Q[i][:-1]
            c = np.bincount(y1 * k * k + y0 * k + x0, minlength=k ** 3).reshape(k, k, k) / len(y1)
            c_yx, c_yy = c.sum(axis=0), c.sum(axis=2)
            c_y = c_yy.sum(axis=0)
            with np.errstate(divide="ignore", invalid="ignore"):
                t = c * np.log((c / c_yx[None]) / (c_yy[:, :, None] / c_y[None, :, None]))
            TE[a, b] = np.nansum(np.where(c > 0, t, 0.0))
    out[cand] = TE.sum(axis=1) - TE.sum(axis=0)
    return out
