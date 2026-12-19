# =============================================================================
# metrics.py
# BSP Framework -- Performance Metrics and Visualisation
# =============================================================================
# CONTENTS:
#   Section 1: BSPTimer utility
#   Section 2: Core metric functions
#               hit_rate()        -- HR@k for a single fault
#               mrr()             -- Mean Reciprocal Rank
#               ssrr()            -- Suspect Set Reduction Ratio
#               cpr()             -- Causal Preservation Rate
#               apa()             -- Agreement Pruning Accuracy
#   Section 3: Aggregation utilities
#               evaluate_single_fault()
#               evaluate_all_faults()
#               print_summary_table()
#   Section 4: Visualisation
#               plot_cascade_trace()
#               plot_hr_comparison()
#               plot_sensitivity()
#               plot_score_decomposition()
#               plot_pi_rho_scatter()
#               plot_rank_by_fix_stage()
#               plot_timing_breakdown()
#               plot_full_summary()
#
# IMPORTED BY:
#   synthetic.ipynb, tep.ipynb, swat.ipynb
#   hawkes.py (BSPTimer only)
#   shrink.py (BSPTimer only)
#
# NO dataset-specific logic. NO hardcoded thresholds or parameters.
# All functions take their inputs as arguments.
#
# UPDATE LOG:
#   [FIX] evaluate_single_fault(): previously ALWAYS recomputed the
#         ranking internally from `scores` alone, silently discarding
#         any externally-computed reranked list (e.g. R2's gamma-
#         adjusted order, R5's dual-signal agreement order). This made
#         R2 and R5 metrically indistinguishable from R1 in every run
#         to date, regardless of what the LLM reranking actually did,
#         since R1/R2/R5 share the same s_final and scores and only
#         differ in intended ranking order. Added optional `ranked`
#         parameter: if provided, it is used directly; otherwise falls
#         back to the original score-only ranking (still correct for
#         R1, and for R3/R4 whose s_final genuinely differs).
#   [FIX] plot_score_decomposition(): pi_tilde (typically ~0.005-0.03
#         under a topology-based prior) was invisible when plotted on
#         the same 0-1 axis as rho_j and topo_weight. pi_tilde now
#         plots against a secondary y-axis (its own scale).
#   [ADD] plot_pi_rho_scatter(): pi_tilde vs. rho_j scatter, one panel
#         per fault, root cause and source nodes marked distinctly.
#   [ADD] plot_rank_by_fix_stage(): root cause rank per fault, grouped
#         by fix stage, for ablation reporting.
# =============================================================================

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import time
import warnings
from typing import Dict, List, Optional, Tuple, Any

warnings.filterwarnings("ignore")


# =============================================================================
# SECTION 1: BSPTimer Utility
# =============================================================================
# Tracks wall-clock computation time per pipeline stage.
# Used to empirically validate BSP tractability claims.
#
# Usage:
#   timer = BSPTimer()
#   timer.start("gibbs_inference")
#   ... run inference ...
#   timer.stop("gibbs_inference")
#   timer.report()
# =============================================================================

class BSPTimer:
    """
    Wall-clock timer for BSP pipeline stages.

    Records elapsed time for each named stage. Accumulates timing
    across multiple calls to the same stage and reports mean, total,
    min, and max statistics.
    """

    def __init__(self):
        self.records      = {}
        self._start_times = {}

    def start(self, stage: str) -> None:
        """Start timing a pipeline stage."""
        self._start_times[stage] = time.perf_counter()

    def stop(self, stage: str) -> float:
        """
        Stop timing a pipeline stage and record elapsed time.

        Returns
        -------
        elapsed : float, elapsed time in seconds
        """
        if stage not in self._start_times:
            # Silently ignore if start was never called
            return 0.0
        elapsed = time.perf_counter() - self._start_times[stage]
        if stage not in self.records:
            self.records[stage] = []
        self.records[stage].append(elapsed)
        del self._start_times[stage]
        return elapsed

    def mean(self, stage: str) -> float:
        """Mean elapsed time in seconds for a given stage."""
        if stage not in self.records or len(self.records[stage]) == 0:
            return 0.0
        return float(np.mean(self.records[stage]))

    def total(self, stage: str) -> float:
        """Total elapsed time in seconds for a given stage."""
        if stage not in self.records or len(self.records[stage]) == 0:
            return 0.0
        return float(np.sum(self.records[stage]))

    def n_calls(self, stage: str) -> int:
        """Number of times a stage was timed."""
        return len(self.records.get(stage, []))

    def report(self) -> Dict[str, Dict[str, float]]:
        """
        Print and return a structured timing report.

        Returns
        -------
        report : dict mapping stage name to timing statistics
        """
        print("\n" + "=" * 65)
        print("BSP COMPUTATION TIME REPORT")
        print("=" * 65)
        print(f"  {'Stage':<30} {'N':>4} {'Total(s)':>10} "
              f"{'Mean(s)':>10} {'Min(s)':>8} {'Max(s)':>8}")
        print(f"  {'-'*30} {'-'*4} {'-'*10} {'-'*10} {'-'*8} {'-'*8}")

        report    = {}
        total_all = 0.0

        for stage, times in self.records.items():
            n         = len(times)
            total     = float(np.sum(times))
            mean      = float(np.mean(times))
            mn        = float(np.min(times))
            mx        = float(np.max(times))
            total_all += total

            print(f"  {stage:<30} {n:>4} {total:>10.3f} "
                  f"{mean:>10.3f} {mn:>8.3f} {mx:>8.3f}")

            report[stage] = {
                "n_calls": n,
                "total_s": total,
                "mean_s" : mean,
                "min_s"  : mn,
                "max_s"  : mx
            }

        print(f"  {'-'*30} {'-'*4} {'-'*10} {'-'*10} {'-'*8} {'-'*8}")
        print(f"  {'TOTAL':<30} {'':>4} {total_all:>10.3f}")
        print("=" * 65)

        return report

    def reset(self) -> None:
        """Clear all recorded times."""
        self.records      = {}
        self._start_times = {}


# =============================================================================
# SECTION 2: Core Metric Functions
# =============================================================================
# Each function operates on a SINGLE fault episode.
# Aggregation across faults is handled in Section 3.
#
# All functions use simple, unambiguous names that match exactly
# what the notebooks import.
# =============================================================================

def hit_rate(
    ranked     : List[int],
    root_cause : int,
    k          : int
) -> float:
    """
    Compute Hit Rate at k (HR@k) for a single fault episode.

    HR@k = 1 if the true root cause appears within the top k
    positions of the ranked suspect list, else 0.

    Source: Definition 5.4 (BSP mathematical framework)

    Parameters
    ----------
    ranked     : list of variable indices sorted by MAP score descending.
                 This is the output of rank_final_set() in shrink.py,
                 passed as [entry["variable"] for entry in ranking].
    root_cause : index of the true root cause variable
    k          : hit rate threshold (1 through 5)

    Returns
    -------
    hr : float, 1.0 or 0.0
    """
    if len(ranked) == 0:
        return 0.0
    if root_cause not in ranked:
        return 0.0
    rank = ranked.index(root_cause) + 1   # 1-indexed
    return 1.0 if rank <= k else 0.0


def mrr(
    ranked     : List[int],
    root_cause : int
) -> float:
    """
    Compute Mean Reciprocal Rank (MRR) for a single fault episode.

    MRR = 1 / rank(root_cause) if root cause is in ranked list,
          else 0.

    Source: Definition 5.5 (BSP mathematical framework)

    Parameters
    ----------
    ranked     : list of variable indices sorted by MAP score descending
    root_cause : index of the true root cause variable

    Returns
    -------
    mrr_val : float in [0, 1]
    """
    if len(ranked) == 0 or root_cause not in ranked:
        return 0.0
    rank = ranked.index(root_cause) + 1   # 1-indexed
    return 1.0 / rank


def ssrr(
    s_init  : List[int],
    s_final : List[int]
) -> float:
    """
    Compute Suspect Set Reduction Ratio (SSRR).

    SSRR = 1 - (|S_final| / |S_init|)

    Measures how aggressively BSP reduces the initial suspect set.
    SSRR = 0 means no reduction. SSRR = 1 means complete elimination.

    Source: Definition 6.5 (BSP mathematical framework)

    Parameters
    ----------
    s_init  : initial suspect set before shrinking
    s_final : final suspect set S_0 after shrinking

    Returns
    -------
    ssrr_val : float in [0, 1]
    """
    if len(s_init) == 0:
        return 0.0
    return 1.0 - (len(s_final) / len(s_init))


def cpr(
    ranked     : List[int],
    root_cause : int,
    k          : int
) -> float:
    """
    Compute Causal Preservation Rate (CPR).

    CPR = 1 if the root cause appears within the top k of the
    ranked list, else 0. Measures whether the final shortlist
    preserves the true causal variable.

    Source: Definition 6.4 (BSP mathematical framework)

    Parameters
    ----------
    ranked     : list of variable indices sorted by MAP score descending
    root_cause : index of the true root cause variable
    k          : shortlist size (TOP_K_SHORTLIST from config.py)

    Returns
    -------
    cpr_val : float, 1.0 or 0.0
    """
    if len(ranked) == 0:
        return 0.0
    top_k = ranked[:k]
    return 1.0 if root_cause in top_k else 0.0


def apa(
    ranked     : List[int],
    root_cause : int
) -> float:
    """
    Compute Agreement Pruning Accuracy (APA).

    APA = 1 if the root cause is ranked first in the final
    ranked list (the agreement procedure identified it correctly),
    else 0.

    Source: BSP evaluation framework (agreement score ranking)

    Parameters
    ----------
    ranked     : list of variable indices sorted by MAP score descending
    root_cause : index of the true root cause variable

    Returns
    -------
    apa_val : float, 1.0 or 0.0
    """
    if len(ranked) == 0:
        return 0.0
    return 1.0 if ranked[0] == root_cause else 0.0


# =============================================================================
# SECTION 3: Aggregation Utilities
# =============================================================================

def evaluate_single_fault(
    fault_id     : Any,
    root_cause   : int,
    s_init       : List[int],
    s_final      : List[int],
    scores       : np.ndarray,
    layers       : List[Dict],
    causal_set   : List[int],
    k_values     : List[int],
    result_label : str = "R1",
    ranked       : Optional[List[int]] = None
) -> Dict[str, Any]:
    """
    Compute all BSP evaluation metrics for a single fault episode.

    FIX: added optional `ranked` parameter. Previously this function
    always recomputed the ranking from `scores` alone via
    `sorted(s_final, key=lambda j: scores[j], reverse=True)`, silently
    discarding any externally-computed reranked list. This made R2
    (LLM refinement, `scores[j] * (1 - gamma[j])`) and R5 (dual-signal
    agreement ranking) metrically indistinguishable from R1, since all
    three configs typically share the same `s_final` and `scores`, and
    only differ in intended ranking order. If `ranked` is supplied, it
    is used directly. If omitted, behaviour is unchanged from before
    (correct for R1, and for R3/R4 whose `s_final` genuinely differs
    due to LLM pre-filtering before shrinking).

    Parameters
    ----------
    fault_id     : identifier for this fault (int, str, etc.)
    root_cause   : true root cause variable index
    s_init       : initial suspect set before shrinking
    s_final      : final suspect set S_0 after shrinking
    scores       : (n,) MAP posterior scores for all variables
    layers       : shrinking trace from layered_shrink_data_only()
    causal_set   : all variables in documented causal pathways
                   (used for reference, not for cpr here)
    k_values     : list of k values for HR@k
    result_label : which BSP result this is (R1 through R5)
    ranked       : optional pre-computed ranked list (e.g. R2's gamma-
                   adjusted order, R5's agreement order). If None,
                   falls back to sorting s_final by scores directly.

    Returns
    -------
    result : dict containing all metrics for this fault
    """
    if ranked is None:
        ranked = sorted(s_final, key=lambda j: scores[j], reverse=True)

    from config import TOP_K_SHORTLIST

    result = {
        "fault_id"     : fault_id,
        "result"       : result_label,
        "root_cause"   : root_cause,
        "s_init_size"  : len(s_init),
        "s_final_size" : len(s_final),
        "rc_in_s_final": root_cause in s_final,
        "rc_rank"      : (ranked.index(root_cause) + 1
                          if root_cause in ranked else None),
        "MRR"          : mrr(ranked, root_cause),
        "SSRR"         : ssrr(s_init, s_final),
        "CPR"          : cpr(ranked, root_cause, TOP_K_SHORTLIST),
        "APA"          : apa(ranked, root_cause),
        "n_stages"     : len(layers),
        "cascade"      : ([len(s_init)] +
                          [L["size_after"] for L in layers])
    }

    for k in k_values:
        result[f"HR@{k}"] = hit_rate(ranked, root_cause, k)

    return result


def evaluate_all_faults(
    fault_results : List[Dict],
    k_values      : List[int]
) -> Dict[str, Any]:
    """
    Aggregate evaluation metrics across all faults.

    Parameters
    ----------
    fault_results : list of dicts from evaluate_single_fault()
    k_values      : list of k values for HR@k

    Returns
    -------
    summary : dict containing mean metrics across all faults
    """
    if len(fault_results) == 0:
        return {}

    n = len(fault_results)

    summary = {
        "n_faults"    : n,
        "rc_found"    : sum(1 for r in fault_results if r["rc_in_s_final"]),
        "MRR"         : float(np.mean([r["MRR"]  for r in fault_results])),
        "SSRR"        : float(np.mean([r["SSRR"] for r in fault_results])),
        "CPR"         : float(np.mean([r["CPR"]  for r in fault_results])),
        "APA"         : float(np.mean([r["APA"]  for r in fault_results])),
        "mean_s_init" : float(np.mean([r["s_init_size"]  for r in fault_results])),
        "mean_s_final": float(np.mean([r["s_final_size"] for r in fault_results])),
        "per_fault"   : fault_results
    }

    for k in k_values:
        summary[f"HR@{k}"] = float(
            np.mean([r[f"HR@{k}"] for r in fault_results])
        )

    rank_vals = [r["rc_rank"] for r in fault_results
                 if r["rc_rank"] is not None]
    summary["mean_rc_rank"] = (float(np.mean(rank_vals))
                                if rank_vals else None)

    return summary


def print_summary_table(
    summaries    : Dict[str, Dict],
    k_values     : List[int],
    dataset_name : str = ""
) -> None:
    """
    Print a formatted summary table comparing multiple BSP results.

    Parameters
    ----------
    summaries    : dict mapping result label (e.g. 'R1') to summary dict
                   from evaluate_all_faults()
    k_values     : list of k values for HR@k columns
    dataset_name : name of dataset for table header
    """
    print("\n" + "=" * 75)
    print(f"BSP EVALUATION SUMMARY  {dataset_name}")
    print("=" * 75)

    hr_header = "  ".join([f"{'HR@'+str(k):>6}" for k in k_values])
    print(f"  {'Result':<20} {hr_header}  "
          f"{'MRR':>6}  {'SSRR':>6}  {'CPR':>6}  "
          f"{'APA':>6}  {'|S_0|':>6}")
    print(f"  {'-'*20} "
          + "  ".join(["-"*6]*len(k_values))
          + f"  {'-'*6}  {'-'*6}  {'-'*6}  {'-'*6}  {'-'*6}")

    for label, summary in summaries.items():
        if len(summary) == 0:
            continue
        hr_vals = "  ".join([
            f"{summary.get(f'HR@{k}', 0.0):>6.3f}"
            for k in k_values
        ])
        print(f"  {label:<20} {hr_vals}  "
              f"{summary.get('MRR',  0.0):>6.3f}  "
              f"{summary.get('SSRR', 0.0):>6.3f}  "
              f"{summary.get('CPR',  0.0):>6.3f}  "
              f"{summary.get('APA',  0.0):>6.3f}  "
              f"{summary.get('mean_s_final', 0.0):>6.2f}")

    print("=" * 75)


# =============================================================================
# SECTION 4: Visualisation Functions
# =============================================================================

def plot_cascade_trace(
    cascade      : List[int],
    layers       : List[Dict],
    root_cause   : int,
    fault_id     : Any,
    result_label : str,
    ax           : Optional[plt.Axes] = None,
    save_path    : Optional[str] = None
) -> plt.Axes:
    """
    Plot suspect set size at each shrinking stage.

    Blue bar = root cause is present in the suspect set at this stage.
    Red bar  = root cause has been eliminated at this stage.

    Parameters
    ----------
    cascade      : list of set sizes [|S_init|, |S_1|, ..., |S_0|]
    layers       : shrinking trace from layered_shrink_data_only()
    root_cause   : true root cause variable index
    fault_id     : fault identifier for title
    result_label : BSP result label (R1 through R5)
    ax           : matplotlib axes (creates new figure if None)
    save_path    : path to save figure (optional)

    Returns
    -------
    ax : matplotlib axes
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 4))

    n_stages = len(cascade)
    stages   = list(range(n_stages))

    colors = []
    for k in range(n_stages):
        if k == 0:
            rc_present = (len(layers) == 0 or
                          root_cause in layers[0].get("S_before", []))
        elif k <= len(layers):
            rc_present = root_cause in layers[k-1].get("S_before", [])
        else:
            rc_present = (len(layers) > 0 and
                          root_cause in layers[-1].get("S_after", []))
        colors.append("steelblue" if rc_present else "tomato")

    bars = ax.bar(stages, cascade, color=colors, alpha=0.85,
                  edgecolor="white", linewidth=0.5)

    for bar, val in zip(bars, cascade):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.1,
                str(int(val)), ha="center", va="bottom", fontsize=9)

    ax.set_xticks(stages)
    ax.set_xticklabels([f"S_{n_stages-1-i}" for i in range(n_stages)],
                       fontsize=9)
    ax.set_xlabel("Shrinking Stage", fontsize=10)
    ax.set_ylabel("|Suspect Set|", fontsize=10)
    ax.set_title(
        f"Cascade Trace: Fault {fault_id}  |  {result_label}\n"
        f"{cascade[0]} variables -> {cascade[-1]} variables",
        fontsize=10
    )

    blue_p = mpatches.Patch(color="steelblue", label="RC present")
    red_p  = mpatches.Patch(color="tomato",    label="RC absent")
    ax.legend(handles=[blue_p, red_p], fontsize=8)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    return ax


def plot_hr_comparison(
    summaries    : Dict[str, Dict],
    k_values     : List[int],
    dataset_name : str = "",
    save_path    : Optional[str] = None
) -> plt.Figure:
    """
    Plot HR@k comparison across multiple BSP results.

    Parameters
    ----------
    summaries    : dict mapping result label to summary dict
    k_values     : list of k values
    dataset_name : dataset name for title
    save_path    : path to save figure (optional)

    Returns
    -------
    fig : matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(10, 5))

    result_labels = list(summaries.keys())
    n_results     = len(result_labels)
    n_k           = len(k_values)
    width         = 0.8 / n_k
    colors        = plt.cm.Blues(np.linspace(0.4, 0.9, n_k))

    for k_idx, k in enumerate(k_values):
        hr_vals = [summaries[r].get(f"HR@{k}", 0.0)
                   for r in result_labels]
        x = np.arange(n_results) + (k_idx - n_k / 2 + 0.5) * width
        ax.bar(x, hr_vals, width=width * 0.9,
               color=colors[k_idx], label=f"HR@{k}",
               alpha=0.85, edgecolor="none")

    ax.set_xticks(np.arange(n_results))
    ax.set_xticklabels(result_labels, fontsize=10)
    ax.set_ylabel("Hit Rate", fontsize=11)
    ax.set_ylim(0, 1.15)
    ax.set_title(f"HR@k Comparison\n{dataset_name}", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_sensitivity(
    param_values  : List[float],
    metric_curves : Dict[str, List[float]],
    param_name    : str,
    selected_val  : Optional[float] = None,
    dataset_name  : str = "",
    save_path     : Optional[str] = None
) -> plt.Figure:
    """
    Plot metric values across a range of parameter values.

    Used for K_SIGMA sensitivity analysis in each dataset notebook.

    Parameters
    ----------
    param_values  : list of parameter values on x-axis
    metric_curves : dict mapping metric name to list of values
    param_name    : name of parameter being swept (x-axis label)
    selected_val  : selected value (marked with dashed line)
    dataset_name  : dataset name for title
    save_path     : path to save figure (optional)

    Returns
    -------
    fig : matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(8, 5))

    styles = ["-o", "-s", "-^", "-D", "-v"]
    colors = ["steelblue", "darkorange", "green", "purple", "red"]

    for idx, (metric, values) in enumerate(metric_curves.items()):
        ax.plot(param_values, values,
                styles[idx % len(styles)],
                color=colors[idx % len(colors)],
                label=metric, linewidth=2, markersize=6)

    if selected_val is not None:
        ax.axvline(x=selected_val, color="black", linestyle="--",
                   linewidth=1.5, label=f"Selected ({selected_val})")

    ax.set_xlabel(param_name, fontsize=11)
    ax.set_ylabel("Metric Value", fontsize=11)
    ax.set_title(f"Sensitivity: {param_name}\n{dataset_name}", fontsize=11)
    ax.legend(fontsize=9)
    ax.set_ylim(-0.05, 1.10)
    ax.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_score_decomposition(
    fault_results : Dict[int, Dict[str, Any]],
    pi_tilde      : np.ndarray,
    topo_weight   : Dict[int, float],
    var_names     : Dict[int, str],
    top_n         : int = 10,
    dataset_name  : str = "",
    save_path     : Optional[str] = None
) -> plt.Figure:
    """
    Grid of grouped bar charts showing score decomposition
    (pi_tilde, rho_j, topo_weight) for the top-N ranked variables
    per fault, root cause highlighted.

    FIX: pi_tilde (typically ~0.005-0.03 under the topology-based
    prior) was invisible when plotted on the same 0-1 axis as rho_j
    and topo_weight. pi_tilde now plots against a secondary y-axis
    (its own scale), since it's the term actually doing the
    discriminating once rho_j and topo_weight are near-saturated,
    exactly the story this figure needs to tell.

    Parameters
    ----------
    fault_results : {fault_num: result dict from deep_dive_fault_current()},
                     each containing "S_init", "scores", "rho", "rank",
                     "root_cause", "ranked"
    pi_tilde      : (n,) spontaneity prior used for these results
    topo_weight   : {var_idx: topo_weight} used for these results
    var_names     : {var_idx: display name}
    top_n         : number of top-ranked variables to show per fault
    dataset_name  : for the figure title
    save_path     : path to save figure (optional)

    Returns
    -------
    fig : matplotlib figure, one subplot per fault
    """
    fault_nums = list(fault_results.keys())
    n_faults   = len(fault_nums)
    n_cols     = 3
    n_rows     = int(np.ceil(n_faults / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6.5 * n_cols, 4.8 * n_rows))
    axes = np.atleast_1d(axes).flatten()

    for idx, fault_num in enumerate(fault_nums):
        ax     = axes[idx]
        ax2    = ax.twinx()
        result = fault_results[fault_num]
        ranked = result["ranked"][:top_n]
        rc     = result["root_cause"]

        pi_vals   = [pi_tilde[j] for j in ranked]
        rho_vals  = [result["rho"][j] for j in ranked]
        topo_vals = [topo_weight.get(j, 1.0) for j in ranked]
        labels    = [var_names.get(j, str(j)) for j in ranked]

        x     = np.arange(len(ranked))
        width = 0.27

        bars_rho  = ax.bar(x - width, rho_vals,  width, label="rho_j",
                            color="darkorange", alpha=0.85, zorder=3)
        bars_topo = ax.bar(x,         topo_vals, width, label="topo_weight",
                            color="green", alpha=0.85, zorder=3)
        bars_pi   = ax2.bar(x + width, pi_vals,   width, label="pi_tilde",
                            color="steelblue", alpha=0.85, zorder=3)

        for bar_group in (bars_rho, bars_topo, bars_pi):
            for rk, j in enumerate(ranked):
                if j == rc:
                    bar_group[rk].set_edgecolor("red")
                    bar_group[rk].set_linewidth(2.5)

        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=7)
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("rho_j / topo_weight", fontsize=8)
        ax2.set_ylim(0, max(pi_vals) * 1.3 if pi_vals else 0.03)
        ax2.set_ylabel("pi_tilde", fontsize=8, color="steelblue")
        ax2.tick_params(axis="y", labelcolor="steelblue", labelsize=7)
        ax.set_title(f"Fault {fault_num} (RC = {var_names.get(rc, rc)})", fontsize=10)

        if idx == 0:
            handles = [bars_rho, bars_topo, bars_pi]
            labels_legend = ["rho_j", "topo_weight", "pi_tilde"]
            ax.legend(handles, labels_legend, fontsize=7, loc="upper right")

        ax.grid(True, axis="y", alpha=0.3, zorder=0)

    for idx in range(n_faults, len(axes)):
        axes[idx].axis("off")

    fig.suptitle(f"Score Decomposition (top {top_n}, red border = root cause)\n{dataset_name}",
                 fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_pi_rho_scatter(
    fault_results : Dict[int, Dict[str, Any]],
    pi_tilde      : np.ndarray,
    xmv_indices   : set,
    dataset_name  : str = "",
    save_path     : Optional[str] = None
) -> plt.Figure:
    """
    Grid of pi_tilde vs. rho_j scatter plots, one per fault, showing
    the full S_init candidate population. Root cause and source-node
    (e.g. XMV) variables are marked distinctly.

    Parameters
    ----------
    fault_results : {fault_num: result dict from deep_dive_fault_current()}
    pi_tilde      : (n,) spontaneity prior used for these results
    xmv_indices   : set of variable indices considered source nodes
                    (e.g. XMV_INDICES), marked with a different marker
    dataset_name  : for the figure title
    save_path     : path to save figure (optional)

    Returns
    -------
    fig : matplotlib figure, one subplot per fault
    """
    fault_nums = list(fault_results.keys())
    n_faults   = len(fault_nums)
    n_cols     = 3
    n_rows     = int(np.ceil(n_faults / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.5 * n_cols, 5 * n_rows))
    axes = np.atleast_1d(axes).flatten()

    for idx, fault_num in enumerate(fault_nums):
        ax     = axes[idx]
        result = fault_results[fault_num]
        S_init = result["S_init"]
        rc     = result["root_cause"]

        regular = [j for j in S_init if j not in xmv_indices and j != rc]
        source  = [j for j in S_init if j in xmv_indices and j != rc]

        ax.scatter([pi_tilde[j] for j in regular], [result["rho"][j] for j in regular],
                   s=60, c="steelblue", alpha=0.7, label="regular variable")
        ax.scatter([pi_tilde[j] for j in source], [result["rho"][j] for j in source],
                   s=60, c="darkorange", marker="^", alpha=0.7, label="source node")
        if rc in S_init:
            ax.scatter([pi_tilde[rc]], [result["rho"][rc]],
                       s=180, c="red", marker="*", edgecolor="black",
                       linewidth=1, label="root cause", zorder=5)

        ax.set_xlabel("pi_tilde", fontsize=9)
        ax.set_ylabel("rho_j", fontsize=9)
        ax.set_ylim(-0.05, 1.10)
        ax.set_title(f"Fault {fault_num}", fontsize=10)
        if idx == 0:
            ax.legend(fontsize=7, loc="lower left")
        ax.grid(True, alpha=0.3)

    for idx in range(n_faults, len(axes)):
        axes[idx].axis("off")

    fig.suptitle(f"pi_tilde vs. rho_j, full candidate set per fault\n{dataset_name}",
                 fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_rank_by_fix_stage(
    rank_by_stage : Dict[str, Dict[int, Optional[int]]],
    dataset_name  : str = "",
    save_path     : Optional[str] = None
) -> plt.Figure:
    """
    Grouped bar chart of root cause rank per fault, one bar group per
    fix stage (e.g. "pre-fix", "post pooling+tie+source-node",
    "post Option B pi_tilde").

    Parameters
    ----------
    rank_by_stage : {stage_label: {fault_num: rank_or_None}}
    dataset_name  : for the figure title
    save_path     : path to save figure (optional)

    Returns
    -------
    fig : matplotlib figure
    """
    stage_labels = list(rank_by_stage.keys())
    fault_nums   = sorted(next(iter(rank_by_stage.values())).keys())
    n_stages     = len(stage_labels)
    n_faults     = len(fault_nums)

    fig, ax = plt.subplots(figsize=(max(10, n_faults * 1.8), 5.5))

    width  = 0.8 / n_stages
    colors = plt.cm.viridis(np.linspace(0.15, 0.85, n_stages))

    for s_idx, stage in enumerate(stage_labels):
        ranks = [rank_by_stage[stage].get(fn) or 0 for fn in fault_nums]
        x = np.arange(n_faults) + (s_idx - n_stages / 2 + 0.5) * width
        ax.bar(x, ranks, width=width * 0.9, color=colors[s_idx],
               label=stage, alpha=0.9, edgecolor="none")

    ax.set_xticks(np.arange(n_faults))
    ax.set_xticklabels([f"Fault {fn}" for fn in fault_nums], fontsize=10)
    ax.set_ylabel("Root cause rank (lower = better)", fontsize=11)
    ax.invert_yaxis()
    ax.set_title(f"Root Cause Rank by Fix Stage\n{dataset_name}", fontsize=13, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_timing_breakdown(
    timer        : BSPTimer,
    dataset_name : str = "",
    save_path    : Optional[str] = None
) -> plt.Figure:
    """
    Plot computation time breakdown across BSP pipeline stages.

    Parameters
    ----------
    timer        : BSPTimer with recorded stage times
    dataset_name : dataset name for title
    save_path    : path to save figure (optional)

    Returns
    -------
    fig : matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(10, 5))

    stages     = list(timer.records.keys())
    mean_times = [timer.mean(s) for s in stages]

    sorted_pairs      = sorted(zip(stages, mean_times),
                               key=lambda x: x[1], reverse=True)
    stages_sorted     = [p[0] for p in sorted_pairs]
    mean_times_sorted = [p[1] for p in sorted_pairs]

    colors = plt.cm.Blues(np.linspace(0.4, 0.9, len(stages_sorted)))
    bars   = ax.barh(stages_sorted, mean_times_sorted,
                     color=colors, alpha=0.85, edgecolor="none")

    for bar, val in zip(bars, mean_times_sorted):
        ax.text(val + 0.001,
                bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}s", va="center", fontsize=9)

    ax.set_xlabel("Mean Time (seconds)", fontsize=11)
    ax.set_title(f"BSP Computation Time\n{dataset_name}", fontsize=11)
    ax.grid(True, axis="x", alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_full_summary(
    summaries    : Dict[str, Dict],
    k_values     : List[int],
    timer        : Optional[BSPTimer] = None,
    dataset_name : str = "",
    save_path    : Optional[str] = None
) -> plt.Figure:
    """
    Produce a multi-panel results summary figure.

    Panel A: HR@k comparison
    Panel B: SSRR and CPR
    Panel C: MRR
    Panel D: Computation time (if timer provided)

    Parameters
    ----------
    summaries    : dict mapping result label to summary dict
    k_values     : list of k values
    timer        : BSPTimer (optional, Panel D omitted if None)
    dataset_name : dataset name for title
    save_path    : path to save figure (optional)

    Returns
    -------
    fig : matplotlib figure
    """
    n_panels = 4 if timer is not None else 3
    fig, axes = plt.subplots(1, n_panels, figsize=(5 * n_panels, 5))

    result_labels = list(summaries.keys())
    x             = np.arange(len(result_labels))

    # Panel A: HR@k
    ax       = axes[0]
    colors_k = plt.cm.Blues(np.linspace(0.4, 0.9, len(k_values)))
    width_k  = 0.8 / len(k_values)
    for k_idx, k in enumerate(k_values):
        hr_vals = [summaries[r].get(f"HR@{k}", 0.0) for r in result_labels]
        offset  = (k_idx - len(k_values) / 2 + 0.5) * width_k
        ax.bar(x + offset, hr_vals, width=width_k * 0.9,
               color=colors_k[k_idx], label=f"HR@{k}",
               alpha=0.85, edgecolor="none")
    ax.set_xticks(x)
    ax.set_xticklabels(result_labels, fontsize=9)
    ax.set_ylabel("Hit Rate", fontsize=10)
    ax.set_ylim(0, 1.15)
    ax.set_title("(A) HR@k", fontsize=10)
    ax.legend(fontsize=7)
    ax.grid(True, axis="y", alpha=0.3)

    # Panel B: SSRR and CPR
    ax = axes[1]
    ax.bar(x - 0.2,
           [summaries[r].get("SSRR", 0.0) for r in result_labels],
           0.35, label="SSRR", color="steelblue", alpha=0.85)
    ax.bar(x + 0.2,
           [summaries[r].get("CPR",  0.0) for r in result_labels],
           0.35, label="CPR",  color="darkorange", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(result_labels, fontsize=9)
    ax.set_ylim(0, 1.15)
    ax.set_title("(B) SSRR and CPR", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)

    # Panel C: MRR
    ax = axes[2]
    mrr_vals = [summaries[r].get("MRR", 0.0) for r in result_labels]
    ax.bar(x, mrr_vals, 0.6, color="green", alpha=0.85)
    for xi, val in zip(x, mrr_vals):
        ax.text(xi, val + 0.01, f"{val:.3f}", ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(result_labels, fontsize=9)
    ax.set_ylim(0, 1.15)
    ax.set_title("(C) MRR", fontsize=10)
    ax.grid(True, axis="y", alpha=0.3)

    # Panel D: Timing (optional)
    if timer is not None and n_panels == 4:
        ax         = axes[3]
        stages     = list(timer.records.keys())
        mean_times = [timer.mean(s) for s in stages]
        sorted_p   = sorted(zip(stages, mean_times),
                             key=lambda x: x[1], reverse=True)
        s_sorted   = [p[0] for p in sorted_p]
        t_sorted   = [p[1] for p in sorted_p]
        colors_t   = plt.cm.Blues(np.linspace(0.4, 0.9, len(s_sorted)))
        ax.barh(s_sorted, t_sorted, color=colors_t, alpha=0.85)
        ax.set_xlabel("Mean Time (s)", fontsize=10)
        ax.set_title("(D) Computation Time", fontsize=10)
        ax.grid(True, axis="x", alpha=0.3)

    plt.suptitle(
        f"BSP Framework Results\n{dataset_name}",
        fontsize=12, fontweight="bold"
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


# =============================================================================
# Module load confirmation
# =============================================================================

if __name__ == "__main__":
    print("=" * 65)
    print("BSP Framework -- metrics.py")
    print("=" * 65)
    print("\n  Section 1 -- Timer:")
    print("    BSPTimer : start, stop, mean, total, n_calls, report, reset")
    print("\n  Section 2 -- Core metrics (single fault):")
    print("    hit_rate(ranked, root_cause, k)    -> float")
    print("    mrr(ranked, root_cause)            -> float")
    print("    ssrr(s_init, s_final)              -> float")
    print("    cpr(ranked, root_cause, k)         -> float")
    print("    apa(ranked, root_cause)            -> float")
    print("\n  Section 3 -- Aggregation:")
    print("    evaluate_single_fault()            -> dict")
    print("    evaluate_all_faults()              -> dict")
    print("    print_summary_table()")
    print("\n  Section 4 -- Visualisation:")
    print("    plot_cascade_trace()")
    print("    plot_hr_comparison()")
    print("    plot_sensitivity()")
    print("    plot_score_decomposition()")
    print("    plot_pi_rho_scatter()")
    print("    plot_rank_by_fix_stage()")
    print("    plot_timing_breakdown()")
    print("    plot_full_summary()")
    print("\n  metrics.py loaded successfully.")