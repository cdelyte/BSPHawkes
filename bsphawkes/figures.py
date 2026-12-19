"""Publication figures for BSP experiments.

Every function returns the matplotlib Figure; `save` writes PNG and PDF.
"""

import os

import matplotlib.pyplot as plt
import numpy as np

PALETTE = {
    "BSP": "#0072B2",
    "ORS (emp)": "#56B4E9",
    "ORS (exp)": "#56B4E9",
    "OOR (emp)": "#9AD0EC",
    "OOR (exp)": "#9AD0EC",
    "First-alarm": "#E69F00",
    "Granger-PR": "#009E73",
    "TE-net": "#CC79A7",
    "BSP (reversed graph)": "#8C8C8C",
}
FALLBACK = ["#D55E00", "#F0E442", "#000000", "#999999", "#7F3C8D", "#11A579"]
METRIC_LABELS = {"HR1": "HR@1", "HR3": "HR@3", "HR5": "HR@5", "RR": "MRR"}


def set_style():
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
        "grid.linewidth": 0.6, "figure.dpi": 120, "savefig.bbox": "tight",
    })


def color(method, i=0):
    return PALETTE.get(method, FALLBACK[i % len(FALLBACK)])


def save(fig, name, fig_dir):
    os.makedirs(fig_dir, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(fig_dir, f"{name}.{ext}"), dpi=300)


def main_results(table, metrics=("HR1", "HR3", "RR")):
    """Grouped bars with bootstrap 95% intervals; `table` from metrics.summary_table."""
    methods = list(table.method)
    x = np.arange(len(metrics))
    width = 0.8 / len(methods)
    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    for i, (_, r) in enumerate(table.iterrows()):
        mean = np.array([r[k] for k in metrics])
        err = np.array([[r[k] - r[f"{k}_lo"] for k in metrics], [r[f"{k}_hi"] - r[k] for k in metrics]])
        ax.bar(x + (i - (len(methods) - 1) / 2) * width, mean, width * 0.92, yerr=err,
               color=color(r.method, i), edgecolor="black" if r.method == "BSP" else "none",
               linewidth=0.8, capsize=1.5, error_kw=dict(lw=0.6), label=r.method)
    ax.set_xticks(x, [METRIC_LABELS[k] for k in metrics])
    ax.set_ylabel("Score")
    ax.set_ylim(0, None)
    ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.22))
    return fig


def recall_curve(df, methods, ks=range(1, 11)):
    """Fraction of runs with the origin in the top k (fair ties)."""
    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    ks = list(ks)
    for i, m in enumerate(methods):
        g = df[df.method == m]
        ax.plot(ks, [g[f"HR{k}"].mean() for k in ks], marker="o", ms=3,
                lw=2.0 if m == "BSP" else 1.2, color=color(m, i), label=m)
    ax.set_xlabel("Shortlist size k")
    ax.set_ylabel("Recall@k")
    ax.set_xticks(ks)
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, loc="lower right")
    return fig


def per_fault_heatmap(df, methods, origins, var_names, metric="RR"):
    """Mean metric per fault (rows) and method (columns)."""
    piv = df.pivot_table(index="fault", columns="method", values=metric).reindex(columns=methods)
    fig, ax = plt.subplots(figsize=(1.0 + 0.85 * len(methods), 0.45 * len(piv) + 1.2))
    im = ax.imshow(piv.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for (r, c), v in np.ndenumerate(piv.values):
        ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=7,
                color="white" if v > 0.6 else "black")
    ax.set_xticks(range(len(methods)), methods, rotation=35, ha="right")
    ax.set_yticks(range(len(piv)), [f"Fault {f}  ({var_names[origins[f]]})" for f in piv.index])
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label=METRIC_LABELS.get(metric, metric))
    return fig


def graph_controls(ctrl):
    """MRR on development faults: real graph versus reversed, shuffled and random graphs."""
    kinds = ["real", "reversed", "shuffled", "random"]
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    real = ctrl.loc[ctrl.kind == "real", "MRR"].iloc[0]
    for i, k in enumerate(kinds):
        v = ctrl.loc[ctrl.kind == k, "MRR"].to_numpy()
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=14 if len(v) > 1 else 40,
                   color=PALETTE["BSP"] if k == "real" else "#8C8C8C", alpha=0.8, zorder=3)
        if len(v) > 1:
            ax.hlines(v.mean(), i - 0.25, i + 0.25, color="black", lw=1.2)
    ax.axhline(real, color=PALETTE["BSP"], ls="--", lw=0.8)
    ax.set_xticks(range(len(kinds)), ["Plant\ngraph", "Reversed", "Degree-\npreserving", "Random"])
    ax.set_ylabel("Development MRR")
    return fig


def ablation(table, steps, metric="RR"):
    """Bars for successive model components; `steps` maps method name to display label."""
    sub = table.set_index("method").loc[list(steps)]
    fig, ax = plt.subplots(figsize=(3.8, 3.0))
    y = sub[metric].to_numpy()
    err = np.vstack([y - sub[f"{metric}_lo"], sub[f"{metric}_hi"] - y])
    ax.bar(range(len(steps)), y, yerr=err, capsize=2, error_kw=dict(lw=0.6),
           color=[color(m, i) for i, m in enumerate(steps)])
    for i, (v, hi) in enumerate(zip(y, sub[f"{metric}_hi"])):
        ax.text(i, hi + 0.015, f"{v:.3f}", ha="center", fontsize=7)
    ax.set_xticks(range(len(steps)), list(steps.values()), rotation=20, ha="right")
    ax.set_ylabel(f"Test {METRIC_LABELS.get(metric, metric)}")
    return fig


def tie_sizes(df_ties):
    """Distribution of the number of variables sharing the origin's onset sample."""
    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    sets = [s for s in ("development", "test") if s in set(df_ties.split)]
    sizes = np.arange(1, int(df_ties.tie_size.max()) + 1)
    width = 0.8 / len(sets)
    for i, s in enumerate(sets):
        v = df_ties.loc[(df_ties.split == s) & (df_ties.tie_size > 0), "tie_size"]
        frac = [(v == k).mean() for k in sizes]
        ax.bar(sizes + (i - (len(sets) - 1) / 2) * width, frac, width, label=s,
               color=[PALETTE["BSP"], PALETTE["First-alarm"]][i])
    ax.set_xticks(sizes if len(sizes) <= 15 else sizes[::2])
    ax.set_xlabel("Variables alarming in the origin's onset sample")
    ax.set_ylabel("Fraction of runs")
    ax.legend(frameon=False)
    return fig


def sensitivity_heatmap(grid, row="q", col="rho", value="MRR"):
    """Development MRR over two hyperparameters (other settings fixed beforehand)."""
    piv = grid.pivot_table(index=row, columns=col, values=value)
    fig, ax = plt.subplots(figsize=(3.4, 2.8))
    im = ax.imshow(piv.values, cmap="Blues", aspect="auto", origin="lower")
    for (r, c), v in np.ndenumerate(piv.values):
        ax.text(c, r, f"{v:.3f}", ha="center", va="center", fontsize=7,
                color="white" if v > np.nanmean(piv.values) else "black")
    ax.set_xticks(range(piv.shape[1]), piv.columns)
    ax.set_yticks(range(piv.shape[0]), piv.index)
    ax.set_xlabel({"rho": r"branching ratio $\rho$"}.get(col, col))
    ax.set_ylabel({"q": "trigger strength $q$"}.get(row, row))
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03, label=f"Dev {value}")
    return fig


def credible_sets(summary):
    """Coverage of BSP credible sets against same-size shortlists of other rankings.

    summary columns: level, coverage, mean_size, plus one column per comparison
    method holding its top-k coverage at k = rounded mean set size.
    """
    comps = [c for c in summary.columns if c not in ("level", "coverage", "mean_size", "reduction")]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9))
    ax = axes[0]
    ax.plot([0.75, 1.0], [0.75, 1.0], color="black", lw=0.8, ls="--", label="nominal")
    ax.plot(summary.level, summary.coverage, marker="o", color=PALETTE["BSP"], label="BSP credible set")
    ax.set_xlabel("Target level")
    ax.set_ylabel("Empirical coverage")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False)
    ax = axes[1]
    x = np.arange(len(summary))
    width = 0.8 / (1 + len(comps))
    ax.bar(x - width * len(comps) / 2, summary.coverage, width, color=PALETTE["BSP"], label="BSP credible set")
    for i, c in enumerate(comps, 1):
        ax.bar(x - width * len(comps) / 2 + i * width, summary[c], width, color=color(c, i), label=f"{c} top-k")
    ax.set_xticks(x, [f"{l:.0%}\n|S| = {s:.1f}" for l, s in zip(summary.level, summary.mean_size)])
    ax.set_ylabel("Origin retained")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    return fig


def calibration(top_prob, top_hit, n_bins=8):
    """Reliability of the posterior probability assigned to the top-ranked variable."""
    top_prob, top_hit = np.asarray(top_prob), np.asarray(top_hit, float)
    edges = np.quantile(top_prob, np.linspace(0, 1, n_bins + 1))
    idx = np.clip(np.searchsorted(edges, top_prob, side="right") - 1, 0, n_bins - 1)
    conf = [top_prob[idx == b].mean() for b in range(n_bins) if (idx == b).any()]
    acc = [top_hit[idx == b].mean() for b in range(n_bins) if (idx == b).any()]
    fig, ax = plt.subplots(figsize=(3.2, 3.0))
    ax.plot([0, 1], [0, 1], color="black", lw=0.8, ls="--")
    ax.plot(conf, acc, marker="o", color=PALETTE["BSP"])
    ax.set_xlabel("Posterior of top-ranked variable")
    ax.set_ylabel("Observed HR@1")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    return fig


def case_timeline(onset, score, post, origin, var_names, top=12):
    """One incident: onset times of the top-ranked candidates and their posterior."""
    order = [int(v) for v in np.argsort(-score, kind="stable") if np.isfinite(score[v])][:top]
    labels = [var_names[v] for v in order]
    cols = ["#D55E00" if v == origin else PALETTE["BSP"] for v in order]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 0.25 * top + 1.0), sharey=True,
                             gridspec_kw=dict(width_ratios=[1.4, 1]))
    y = np.arange(len(order))
    axes[0].scatter([onset[v] for v in order], y, color=cols, s=24, zorder=3)
    axes[0].set_xlabel("First alarm (min after onset)")
    axes[0].set_yticks(y, labels)
    axes[0].invert_yaxis()
    axes[1].barh(y, [post[v] for v in order], color=cols)
    axes[1].set_xlabel("BSP posterior")
    return fig


def llm_configs(table, metric="RR"):
    """Data-only BSP against LLM-augmented configurations on the same runs."""
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    y = table[metric].to_numpy()
    err = np.vstack([y - table[f"{metric}_lo"], table[f"{metric}_hi"] - y])
    ax.barh(range(len(table)), y, xerr=err, capsize=2, error_kw=dict(lw=0.6),
            color=[PALETTE["BSP"] if m == "BSP" else "#8C8C8C" for m in table.method])
    ax.set_yticks(range(len(table)), table.method)
    ax.invert_yaxis()
    ax.set_xlabel(f"Test {METRIC_LABELS.get(metric, metric)}")
    return fig


def lead_curve(df, series, metric="RR"):
    """Metric against how early the incident window opens before the attack label.

    series maps a legend label to (method, graph) in df, which has columns lead, graph, method.
    """
    fig, ax = plt.subplots(figsize=(3.8, 3.0))
    for i, (label, (method, graph)) in enumerate(series.items()):
        g = df[(df.method == method) & (df.graph == graph)].groupby("lead")[metric].mean()
        ax.plot(g.index, g.values, marker="o", ms=3, lw=2.0 if method == "BSP" else 1.2,
                ls="--" if graph == "completed" and method == "BSP" else "-",
                color=color(method, i), label=label)
    ax.set_xlabel("Window opens before attack label (s)")
    ax.set_ylabel(METRIC_LABELS.get(metric, metric))
    ax.set_ylim(0, None)
    ax.legend(frameon=False)
    return fig