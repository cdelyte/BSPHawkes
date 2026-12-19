"""Ranking metrics with fair tie handling, bootstrap intervals and paired tests."""

import numpy as np
from scipy.stats import wilcoxon

K_VALUES = tuple(range(1, 11))


def _rank_range(score, rc, tol):
    """Ranks the origin can take when ties are broken uniformly at random."""
    cand = score[np.isfinite(score)]
    ahead = int((cand > score[rc] + tol).sum())
    tied = int((np.abs(cand - score[rc]) <= tol).sum())
    return np.arange(ahead + 1, ahead + tied + 1)


def fair_hit_at_k(score, rc, k, tol=1e-9):
    """P(origin in top k) with ties broken uniformly at random."""
    score = np.asarray(score, float)
    if not np.isfinite(score[rc]):
        return 0.0
    return float(np.mean(_rank_range(score, rc, tol) <= k))


def fair_rank_metrics(score, rc, ks=K_VALUES, tol=1e-9):
    """Expected HR@k, reciprocal rank and rank of the origin under random tie-breaking.

    Variables with a -inf score are not candidates; an origin that is not a
    candidate scores zero on every metric.
    """
    score = np.asarray(score, float)
    if not np.isfinite(score[rc]):
        return {**{f"HR{k}": 0.0 for k in ks}, "RR": 0.0, "rank": np.nan}
    ranks = _rank_range(score, rc, tol)
    out = {f"HR{k}": float(np.mean(ranks <= k)) for k in ks}
    out["RR"] = float(np.mean(1.0 / ranks))
    out["rank"] = float(ranks.mean())
    return out


def fair_rank_metrics_set(score, roots, ks=K_VALUES, tol=1e-9):
    """As fair_rank_metrics, scoring the best-ranked member of a set of true origins.

    Used for incidents with several manipulated variables: a hit at k means at
    least one of them is in the top k.
    """
    from math import comb
    score = np.asarray(score, float)
    roots = [r for r in roots if np.isfinite(score[r])]
    if not roots:
        return {**{f"HR{k}": 0.0 for k in ks}, "RR": 0.0, "rank": np.nan}
    best = max(score[r] for r in roots)
    cand = np.isfinite(score)
    is_root = np.zeros(len(score), bool)
    is_root[roots] = True
    ahead = int((cand & ~is_root & (score > best + tol)).sum())
    group = cand & (np.abs(score - best) <= tol)
    g, m = int(group.sum()), int((group & is_root).sum())
    pos = np.arange(1, g - m + 2)
    prob = np.array([comb(g - i, m - 1) for i in pos], float) / comb(g, m)
    ranks = ahead + pos
    out = {f"HR{k}": float(prob[ranks <= k].sum()) for k in ks}
    out["RR"] = float((prob / ranks).sum())
    out["rank"] = float((prob * ranks).sum())
    return out


def bootstrap_ci(x, n_boot=2000, level=0.95, seed=0):
    """Mean and percentile bootstrap interval."""
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    boot = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    a = (1.0 - level) / 2.0
    return float(x.mean()), float(np.quantile(boot, a)), float(np.quantile(boot, 1.0 - a))


def paired_comparison(a, b):
    """Paired difference a - b with a two-sided Wilcoxon signed-rank test."""
    d = np.asarray(a, float) - np.asarray(b, float)
    nz = d[d != 0]
    p = float(wilcoxon(nz).pvalue) if len(nz) else float("nan")
    return dict(mean_diff=float(d.mean()), better=int((d > 0).sum()),
                worse=int((d < 0).sum()), p=p)


def summary_table(df, methods, metrics=("HR1", "HR3", "HR5", "RR"), n_boot=2000, seed=0):
    """Per-method mean and bootstrap CI for each metric; one row per method."""
    rows = []
    for m in methods:
        g = df[df.method == m]
        if g.empty:
            continue
        row = {"method": m, "n": len(g)}
        for k in metrics:
            mean, lo, hi = bootstrap_ci(g[k], n_boot=n_boot, seed=seed)
            row[k], row[f"{k}_lo"], row[f"{k}_hi"] = mean, lo, hi
        rows.append(row)
    import pandas as pd
    return pd.DataFrame(rows)


def format_summary(table, metrics=("HR1", "HR3", "RR")):
    """Printable string of a summary_table."""
    names = {"HR1": "HR@1", "HR3": "HR@3", "HR5": "HR@5", "RR": "MRR"}
    width = max(len(m) for m in table.method) + 2
    lines = [f"{'method':<{width}}{'n':>5}" + "".join(f"{names.get(k, k):>24}" for k in metrics)]
    for _, r in table.iterrows():
        cells = "".join(f"{r[k]:.3f} [{r[k + '_lo']:.3f}, {r[k + '_hi']:.3f}]".rjust(24) for k in metrics)
        lines.append(f"{r.method:<{width}}{int(r.n):>5}{cells}")
    return "\n".join(lines)
