# =============================================================================
# shrink.py
# BSP Framework -- Layered Backward Shrinking
# =============================================================================
# CONTENTS:
#   Section 1: Spontaneity prior
#   Section 2: MAP scoring
#   Section 3: Explained fraction computation
#   Section 4: Adaptive threshold computation
#   Section 5: Layered backward shrinking -- data only (R1)
#   Section 6: Layered backward shrinking -- dual signal (R5)
#   Section 7: Top-K ranking within final suspect set
#
# IMPORTED BY:
#   synthetic.ipynb, tep.ipynb, swat.ipynb
#
# IMPORTS FROM:
#   config.py  : GIBBS_ITERATIONS, GIBBS_BURNIN, TOP_K_SHORTLIST
#   metrics.py : BSPTimer
#   hawkes.py  : aggregate_map_estimates
#
# EXPORTS:
#   compute_spontaneity_prior()
#   compute_map_scores()
#   layered_shrink_data_only()
#   layered_shrink_dual_signal()
#   rank_final_set()
#
# KEY DESIGN PRINCIPLES:
#   (1) ADAPTIVE THRESHOLD (FROM DATA):
#       theta(S) = mean(fracs(S)) + K_SIGMA * std(fracs(S))
#       Never hardcoded. Recomputed at every shrinking stage.
#
#   (2) DATA HAS FINAL WORD:
#       In dual-signal mode (R5), the LLM provides gamma scores
#       but cannot eliminate any variable the data does not support.
#       agree(v) = frac(v) * gamma(v). Both signals must agree.
#
#   (3) NESTED STRUCTURE GUARANTEED:
#       S_D superset S_{D-1} superset ... superset S_0
#       We only ever remove variables, never add them.
# =============================================================================

import numpy as np
import warnings
from typing import Dict, List, Optional, Tuple, Any

warnings.filterwarnings("ignore")

from config  import TOP_K_SHORTLIST
from config import SOURCE_NODE_RHO_DISCOUNT
from metrics import BSPTimer
from hawkes  import aggregate_map_estimates


# =============================================================================
# SECTION 1: Spontaneity Prior
# =============================================================================
# pi(v_j) = 1 - r_j^ff
#
# where r_j^ff = fraction of fault-free runs in which v_j alarms.
#
# Variables that alarm frequently in fault-free operation receive
# low prior weight (likely downstream or noisy).
# Variables that almost never alarm in fault-free operation receive
# high prior weight (more likely to be genuine fault origins).
#
# Source: Definition 5.1
# Source tag: FROM DATA (fault-free event rates)
# =============================================================================

def compute_spontaneity_prior(
    event_log_ff : List[Tuple[int, int, float]],
    n_vars       : int
) -> np.ndarray:
    """
    Compute normalised spontaneity prior pi_tilde from fault-free data.

    pi(v_j) = 1 - (runs where v_j alarms / total ff runs)
    pi_tilde = pi / sum(pi)   [normalised to sum to 1]

    Source: Definition 5.1
    Source tag: FROM DATA

    Parameters
    ----------
    event_log_ff : list of (run_idx, var_idx, alarm_time) from
                   fault-free simulation runs
    n_vars       : total number of process variables

    Returns
    -------
    pi_tilde : (n_vars,) normalised spontaneity prior
               Higher value = more likely to be a fault origin.
    """
    run_indices   = set(e[0] for e in event_log_ff)
    n_ff_runs     = max(len(run_indices), 1)
    crossing_rate = np.zeros(n_vars)

    for run_idx in run_indices:
        alarmed_vars = set(
            e[1] for e in event_log_ff if e[0] == run_idx
        )
        for j in alarmed_vars:
            crossing_rate[j] += 1.0

    crossing_rate /= n_ff_runs

    pi = np.clip(1.0 - crossing_rate, 0.0, 1.0)

    if pi.sum() == 0:
        pi = np.ones(n_vars)

    return pi / pi.sum()


def compute_spontaneity_prior_variance(
    X_ff_runs : np.ndarray,
    mu_ff     : np.ndarray,
    sigma_ff  : np.ndarray
) -> np.ndarray:
    """
    OPTION A: Continuous peak-deviation spontaneity prior.

    Replaces the binary "did v_j ever cross 3-sigma in this run"
    indicator (Definition 5.1) with a continuous measure of how far
    v_j typically deviates from its own baseline during fault-free
    operation. A variable that barely grazes the threshold once and
    a variable that repeatedly blows far past it are currently
    treated identically by the binary indicator; this distinguishes
    them.

    peak_j = mean over fault-free runs of max_t |z(v_j, t)|
             where z(v_j, t) = (x(t) - mu_ff[j]) / sigma_ff[j]

    pi(v_j) = 1 / (1 + peak_j)
    pi_tilde = pi / sum(pi)

    Higher peak_j (naturally noisier / larger excursions even
    without a fault) -> lower prior weight.
    Lower peak_j (very quiet at baseline) -> higher prior weight.

    Source tag: FROM DATA (fault-free peak deviations)

    Parameters
    ----------
    X_ff_runs : (R_ff, T, n) stacked fault-free time series
                (same array already built in CELL 2 as X_ff_runs)
    mu_ff     : (n,) fault-free means
    sigma_ff  : (n,) fault-free stds

    Returns
    -------
    pi_tilde : (n,) normalised spontaneity prior
    """
    z = np.abs(X_ff_runs - mu_ff) / sigma_ff        # (R_ff, T, n)
    peak_per_run = z.max(axis=1)                    # (R_ff, n)
    peak_j = peak_per_run.mean(axis=0)               # (n,)

    pi = 1.0 / (1.0 + peak_j)
    if pi.sum() == 0:
        pi = np.ones_like(pi)
    return pi / pi.sum()


def compute_spontaneity_prior_topology(
    Pa     : Dict[int, List[int]],
    n_vars : int
) -> np.ndarray:
    """
    OPTION B: Topology-based structural spontaneity prior.

    Ignores fault-free data entirely. Uses only the variable's
    in-degree in the structural causal graph: a variable with fewer
    (or zero) parents is inherently more plausible as a causal
    origin, independent of any dataset-specific noise behaviour.

    pi(v_j) = 1 / (1 + |Pa(v_j)|)
    pi_tilde = pi / sum(pi)

    Source tag: DESIGN CHOICE (graph topology, dataset-agnostic)

    NOTE: this overlaps conceptually with the SOURCE_NODE_RHO_DISCOUNT
    already applied in compute_map_scores() (which only distinguishes
    zero-parent vs. non-zero-parent). If Option B is selected, that
    separate discount should likely be removed or set to 1.0 to avoid
    double-penalising source nodes.

    Parameters
    ----------
    Pa     : parent sets {var_idx: [parent indices]}
    n_vars : total number of process variables

    Returns
    -------
    pi_tilde : (n,) normalised spontaneity prior
    """
    in_degree = np.array([len(Pa.get(j, [])) for j in range(n_vars)], dtype=float)
    pi = 1.0 / (1.0 + in_degree)
    if pi.sum() == 0:
        pi = np.ones_like(pi)
    return pi / pi.sum()


def compute_spontaneity_prior_hybrid(
    event_log_ff : List[Tuple[int, int, float]],
    n_vars       : int,
    Pa           : Dict[int, List[int]]
) -> np.ndarray:
    """
    HYBRID: Topology prior, tie-broken by fault-free alarm behaviour.

    Combines Option B (topology) and the current binary fault-free
    prior multiplicatively, so variables that share the same
    in-degree (and would otherwise be perfectly tied under topology
    alone) are still distinguished by how often they alarm in
    fault-free operation, while variables with genuinely fewer
    parents still get an overall structural advantage.

    pi_hybrid(v_j) = pi_topology(v_j) * pi_current(v_j)
    pi_tilde = pi_hybrid / sum(pi_hybrid)

    Source tag: DESIGN CHOICE (topology) combined with
                FROM DATA (fault-free event rates)

    Parameters
    ----------
    event_log_ff : list of (run_idx, var_idx, alarm_time) from
                   fault-free simulation runs
    n_vars       : total number of process variables
    Pa           : parent sets {var_idx: [parent indices]}

    Returns
    -------
    pi_tilde : (n,) normalised spontaneity prior
    """
    pi_topology_raw = 1.0 / (1.0 + np.array(
        [len(Pa.get(j, [])) for j in range(n_vars)], dtype=float
    ))

    run_indices   = set(e[0] for e in event_log_ff)
    n_ff_runs     = max(len(run_indices), 1)
    crossing_rate = np.zeros(n_vars)
    for run_idx in run_indices:
        alarmed_vars = set(e[1] for e in event_log_ff if e[0] == run_idx)
        for j in alarmed_vars:
            crossing_rate[j] += 1.0
    crossing_rate /= n_ff_runs
    pi_current_raw = np.clip(1.0 - crossing_rate, 0.0, 1.0)
    if pi_current_raw.sum() == 0:
        pi_current_raw = np.ones(n_vars)

    pi_hybrid = pi_topology_raw * pi_current_raw
    if pi_hybrid.sum() == 0:
        pi_hybrid = np.ones(n_vars)
    return pi_hybrid / pi_hybrid.sum()
# =============================================================================
# SECTION 2: MAP Scoring
# =============================================================================
# score(v_j) proportional to pi_tilde(v_j) * rho_j
#
# rho_j = spontaneous fraction of v_j's total intensity:
#   rho_j = (total_intensity - upstream_intensity) / total_intensity
#
# Higher rho_j = more spontaneous = more likely causal origin.
#
# Source: Definitions 5.2, 5.3
# =============================================================================

def compute_map_scores(
    Theta_MAP     : Dict[int, Dict[str, Any]],
    pi_tilde      : np.ndarray,
    V_active      : List[int],
    pooled_events : Dict[int, np.ndarray],
    W             : np.ndarray,
    Pa            : Dict[int, List[int]],
    pooled_by_run : Optional[Dict[int, List[Tuple[float, int]]]] = None
) -> np.ndarray:
    """
    Compute MAP posterior scores for all active variables.

    score(v_j) proportional to pi_tilde(v_j) * rho_j * topo_weight(v_j)

    Source: Definitions 5.2 and 5.3

    FIX (ties): parent-precedes-child checks now use t_i <= tk instead
    of t_i < tk, so events that fall in the same discretized sample
    (common when TEP's 3-minute sampling interval is coarser than the
    true physical propagation delay) can still count as explained,
    using the graph's assumed direction (Pa/W) to break the tie,
    rather than defaulting to "unexplained" purely because neither
    timestamp is strictly earlier.

    FIX (source nodes): rho_j = 1.0 is mathematically guaranteed for
    any variable with zero graph parents (Pa[j] = []), regardless of
    causal role, since there is structurally nothing that could ever
    explain its intensity. topo_weight applies SOURCE_NODE_RHO_DISCOUNT
    to such variables so they don't receive an automatic full-credit
    spontaneity score; they still rank via pi_tilde, and a genuine
    source-node root cause can still win, but no longer for free.

    Parameters
    ----------
    Theta_MAP     : per-run MAP estimates from gibbs_map_inference()
    pi_tilde      : (n,) spontaneity prior from compute_spontaneity_prior()
    V_active      : active variable indices
    pooled_events : pooled event times (fallback if pooled_by_run
                    is not supplied)
    W             : structural weight matrix
    Pa            : parent sets
    pooled_by_run : {var_idx: [(time, run_idx), ...]} from
                    pool_events_with_run(). Preferred when available.

    Returns
    -------
    scores : (n,) MAP posterior scores normalised over V_active
             Higher = more likely to be the causal origin.
    """
    n = len(pi_tilde)
    mu_mean, alpha_0_mean, beta_mean = aggregate_map_estimates(Theta_MAP)
    scores = np.zeros(n)

    for j in V_active:
        is_source_node = (len(Pa.get(j, [])) == 0)
        topo_weight = SOURCE_NODE_RHO_DISCOUNT if is_source_node else 1.0

        if pooled_by_run is not None:
            t_j_run = pooled_by_run.get(j, [])
            if len(t_j_run) == 0:
                scores[j] = pi_tilde[j]
                continue

            total_intensity    = 0.0
            upstream_intensity = 0.0

            for tk, run_k in t_j_run:
                lam = mu_mean[j]
                for i in Pa[j]:
                    t_i_run    = pooled_by_run.get(i, [])
                    t_i_before = [
                        t for (t, r) in t_i_run
                        if r == run_k and t <= tk
                    ]
                    if len(t_i_before) == 0:
                        continue
                    exc = alpha_0_mean * W[j, i] * float(
                        np.sum(np.exp(-beta_mean *
                                      (tk - np.array(t_i_before))))
                    )
                    lam                += exc
                    upstream_intensity += exc
                total_intensity += max(lam, 1e-12)

        else:
            t_j = pooled_events.get(j, np.array([]))
            if len(t_j) == 0:
                scores[j] = pi_tilde[j]
                continue

            total_intensity    = 0.0
            upstream_intensity = 0.0

            for tk in t_j:
                lam = mu_mean[j]
                for i in Pa[j]:
                    t_i        = pooled_events.get(i, np.array([]))
                    t_i_before = t_i[t_i <= tk]
                    if len(t_i_before) == 0:
                        continue
                    exc = alpha_0_mean * W[j, i] * float(
                        np.sum(np.exp(-beta_mean * (tk - t_i_before)))
                    )
                    lam                += exc
                    upstream_intensity += exc
                total_intensity += max(lam, 1e-12)

        rho_j = float(np.clip(
            (total_intensity - upstream_intensity) /
            max(total_intensity, 1e-12),
            0.0, 1.0
        ))
        scores[j] = pi_tilde[j] * rho_j * topo_weight

    total = scores[V_active].sum()
    if total > 0:
        scores[V_active] /= total

    return scores


# =============================================================================
# SECTION 3: Explained Fraction Computation
# =============================================================================
# frac(v_j, S) = upstream_intensity(v_j, S) / total_intensity(v_j)
#
# Numerator: excitation from parents of v_j IN S only.
# Denominator: total observed intensity of v_j (all parents + base rate).
#
# Key properties:
#   Lemma 6.1: frac(v_j, S) in [0, 1)
#   Lemma 6.2: Removing any variable from S can only DECREASE
#              frac(v_j, S) for remaining variables.
#
# Source: Definition 6.1
# =============================================================================

def _compute_explained_fraction(
    j                   : int,
    S                   : List[int],
    pooled_events       : Dict[int, np.ndarray],
    mu_mean             : np.ndarray,
    alpha_0_mean        : float,
    beta_mean           : float,
    W                   : np.ndarray,
    Pa                  : Dict[int, List[int]],
    pooled_by_run       : Optional[Dict[int, List[Tuple[float, int]]]] = None
) -> float:
    """
    Compute explained fraction frac(v_j, S).

    Source: Definition 6.1

    FIX: when pooled_by_run is provided, a parent event only counts
    as "preceding" tk if it comes from the SAME simulation run as tk.
    Without this, pooled_events mixes independent runs onto one
    timeline, so a parent's alarm in an unrelated run can look like
    it excited tk purely by coincidence of merged clock position.
    If pooled_by_run is not provided, falls back to the original
    (run-agnostic) behaviour for backward compatibility with any
    other caller that hasn't been updated yet.

    Parameters
    ----------
    j             : variable index
    S             : current suspect set
    pooled_events : pooled event times (used only when pooled_by_run
                    is not supplied, for backward compatibility)
    mu_mean       : (n,) mean base rates from aggregate_map_estimates()
    alpha_0_mean  : mean excitation scalar
    beta_mean     : mean decay rate
    W, Pa         : structural graph
    pooled_by_run : {var_idx: [(time, run_idx), ...]} from
                    pool_events_with_run(), run identity preserved.
                    Preferred over pooled_events when available.

    Returns
    -------
    frac : float in [0, 1)
    """
    if pooled_by_run is not None:
        t_j_run = pooled_by_run.get(j, [])
        if len(t_j_run) == 0:
            return 0.0

        active_parents = [i for i in Pa[j] if i in S]
        if len(active_parents) == 0:
            return 0.0

        upstream_sum = 0.0
        total_sum    = 0.0

        for tk, run_k in t_j_run:
            upstream_k = 0.0
            for i in active_parents:
                t_i_run = pooled_by_run.get(i, [])
                t_i_before = [
                    t for (t, r) in t_i_run
                    if r == run_k and t <= tk
                ]
                if len(t_i_before) > 0:
                    upstream_k += alpha_0_mean * W[j, i] * float(
                        np.sum(np.exp(-beta_mean *
                                      (tk - np.array(t_i_before))))
                    )

            total_k = mu_mean[j]
            for i in Pa[j]:
                t_i_run = pooled_by_run.get(i, [])
                t_i_before = [
                    t for (t, r) in t_i_run
                    if r == run_k and t <= tk
                ]
                if len(t_i_before) > 0:
                    total_k += alpha_0_mean * W[j, i] * float(
                        np.sum(np.exp(-beta_mean *
                                      (tk - np.array(t_i_before))))
                    )

            upstream_sum += upstream_k
            total_sum    += max(total_k, 1e-12)

        if total_sum == 0:
            return 0.0

        return float(upstream_sum / total_sum)

    # ── Fallback: original run-agnostic behaviour (no pooled_by_run) ──
    t_j = pooled_events.get(j, np.array([]))
    if len(t_j) == 0:
        return 0.0

    active_parents = [i for i in Pa[j] if i in S]
    if len(active_parents) == 0:
        return 0.0

    upstream_sum = 0.0
    total_sum    = 0.0

    for tk in t_j:
        upstream_k = 0.0
        for i in active_parents:
            t_i        = pooled_events.get(i, np.array([]))
            t_i_before = t_i[t_i <= tk]
            if len(t_i_before) > 0:
                upstream_k += alpha_0_mean * W[j, i] * float(
                    np.sum(np.exp(-beta_mean * (tk - t_i_before)))
                )

        total_k = mu_mean[j]
        for i in Pa[j]:
            t_i        = pooled_events.get(i, np.array([]))
            t_i_before = t_i[t_i <= tk]
            if len(t_i_before) > 0:
                total_k += alpha_0_mean * W[j, i] * float(
                    np.sum(np.exp(-beta_mean * (tk - t_i_before)))
                )

        upstream_sum += upstream_k
        total_sum    += max(total_k, 1e-12)

    if total_sum == 0:
        return 0.0

    return float(upstream_sum / total_sum)


def _compute_all_fractions(
    S             : List[int],
    pooled_events : Dict[int, np.ndarray],
    mu_mean       : np.ndarray,
    alpha_0_mean  : float,
    beta_mean     : float,
    W             : np.ndarray,
    Pa            : Dict[int, List[int]],
    pooled_by_run : Optional[Dict[int, List[Tuple[float, int]]]] = None
) -> Dict[int, float]:
    """
    Compute explained fractions for all variables in S.

    Parameters
    ----------
    S             : current suspect set
    pooled_events : pooled event times (fallback if pooled_by_run
                    is not supplied)
    mu_mean       : mean base rates
    alpha_0_mean  : mean excitation scalar
    beta_mean     : mean decay rate
    W, Pa         : structural graph
    pooled_by_run : run-tagged pooled events (preferred)

    Returns
    -------
    fractions : {var_idx: explained_fraction} for all j in S
    """
    return {
        j: _compute_explained_fraction(
            j, S, pooled_events,
            mu_mean, alpha_0_mean, beta_mean, W, Pa,
            pooled_by_run = pooled_by_run
        )
        for j in S
    }


# =============================================================================
# SECTION 4: Adaptive Threshold Computation
# =============================================================================
# theta_adaptive(S) = mean(fracs(S)) + K_SIGMA * std(fracs(S))
#
# The threshold adapts to the current distribution of explained
# fractions at every shrinking stage. It is never hardcoded.
# K_SIGMA is the only sensitivity parameter and is validated by
# a sweep in each dataset notebook.
#
# Source tag: FROM DATA (recomputed at every stage)
# =============================================================================

def _compute_adaptive_threshold(
    fractions         : Dict[int, float],
    K_SIGMA           : float,
    min_frac_floor    : float
) -> float:
    """
    Compute adaptive shrinkage threshold.

    theta = mean(fracs) + K_SIGMA * std(fracs)

    Parameters
    ----------
    fractions      : {var_idx: frac} for all variables in S
    K_SIGMA        : sensitivity parameter
    min_frac_floor : absolute minimum fraction required for pruning

    Returns
    -------
    threshold : float
    """
    if len(fractions) == 0:
        return 1.0

    vals      = np.array(list(fractions.values()))
    threshold = float(np.mean(vals)) + K_SIGMA * float(np.std(vals))
    threshold = max(threshold, min_frac_floor)
    threshold = min(threshold, 1.0)

    return threshold


# =============================================================================
# SECTION 5: Layered Backward Shrinking -- Data Only (R1)
# =============================================================================
# Starting from S_init, iteratively identifies and eliminates the
# estimated outermost cascade layer:
#
#   L_out(S) = {v in S : frac(v, S) > theta_adaptive(S)}
#
# Terminates when L_out is empty (convergence) or |S| <= 1.
#
# Source: Algorithm 11, Definition 6.3, Theorem 6.2
# =============================================================================

def layered_shrink_data_only(
    S_init         : List[int],
    pooled_events  : Dict[int, np.ndarray],
    Theta_MAP      : Dict[int, Dict[str, Any]],
    W              : np.ndarray,
    Pa             : Dict[int, List[int]],
    K_SIGMA        : float,
    min_frac_floor : float = 0.05,
    max_stages     : int    = 50,
    initial_set    : Optional[List[int]] = None,
    timer          : Optional[BSPTimer]  = None,
    pooled_by_run  : Optional[Dict[int, List[Tuple[float, int]]]] = None
) -> Tuple[List[Dict], List[int]]:
    """
    Layered backward shrinking using data signal only (R1).

    At each stage:
      1. Compute explained fractions for all v in S.
      2. Compute adaptive threshold from fraction distribution.
      3. Identify L_out = {v : frac(v,S) > threshold}.
      4. Eliminate L_out. Repeat until convergence.

    Source: Algorithm 11, Definition 6.3, Theorem 6.2

    FIX: pooled_by_run, when supplied, is passed through to
    _compute_all_fractions() so explained-fraction computation
    restricts "does parent i precede event tk" checks to the same
    simulation run, avoiding cross-run timeline mixing. See
    _compute_explained_fraction() for details. Falls back to the
    original pooled_events-only behaviour if not supplied.

    Parameters
    ----------
    S_init         : initial suspect set (all alarming variables)
    pooled_events  : pooled event times from pool_events()
    Theta_MAP      : MAP estimates from gibbs_map_inference()
    W, Pa          : structural graph
    K_SIGMA        : adaptive threshold sensitivity
                     Chosen by sensitivity sweep in each notebook.
    min_frac_floor : absolute minimum fraction for pruning.
                     Prevents spurious pruning when fracs ~ 0.
    max_stages     : safety cap (Theorem 6.2 guarantees termination)
    initial_set    : if provided, start from this set instead of S_init
                     (used in R3 and R4 after LLM pre-filtering)
    timer          : BSPTimer (optional)
    pooled_by_run  : run-tagged pooled events from
                     pool_events_with_run(). Preferred when available.

    Returns
    -------
    layers : list of dicts, one per shrinking stage, each with keys:
               stage        : stage number (1-indexed)
               S_before     : suspect set before this stage
               L_out        : variables eliminated at this stage
               fractions    : {var: frac} at this stage
               threshold    : adaptive threshold at this stage
               signal_type  : "data_only"
               S_after      : suspect set after this stage
               size_before  : |S_before|
               size_after   : |S_after|
               n_eliminated : |L_out|
    S_0    : final minimal causal suspect set
    """
    if timer:
        timer.start("layered_shrinking")

    mu_mean, alpha_0_mean, beta_mean = aggregate_map_estimates(Theta_MAP)

    S      = list(initial_set if initial_set is not None else S_init)
    layers = []

    for stage in range(1, max_stages + 1):

        if len(S) <= 1:
            break

        fractions = _compute_all_fractions(
            S, pooled_events, mu_mean, alpha_0_mean, beta_mean, W, Pa,
            pooled_by_run = pooled_by_run
        )

        threshold = _compute_adaptive_threshold(
            fractions, K_SIGMA, min_frac_floor
        )

        L_out = [j for j in S if fractions[j] > threshold]

        if len(L_out) == 0:
            break

        S_after = [j for j in S if j not in L_out]

        # Safety: never eliminate all variables
        if len(S_after) == 0:
            least = min(L_out, key=lambda j: fractions[j])
            L_out  = [j for j in L_out if j != least]
            S_after = [least]

        layers.append({
            "stage"       : stage,
            "S_before"    : list(S),
            "L_out"       : list(L_out),
            "fractions"   : dict(fractions),
            "threshold"   : threshold,
            "signal_type" : "data_only",
            "S_after"     : list(S_after),
            "size_before" : len(S),
            "size_after"  : len(S_after),
            "n_eliminated": len(L_out)
        })

        S = S_after

    if timer:
        timer.stop("layered_shrinking")

    return layers, S


# =============================================================================
# SECTION 6: Layered Backward Shrinking -- Dual Signal (R5)
# =============================================================================
# Extends the data-only procedure with LLM agreement:
#
#   agree(v, S) = frac(v, S) * gamma_j
#
# PASS 1 (Agreement-based):
#   Eliminate v if agree(v, S) > median(agree scores across S)
#   AND frac(v, S) > min_frac_floor
#
# PASS 2 (Data-only):
#   Apply standard layered shrinking to remaining set.
#   DATA HAS FINAL WORD.
#
# Source: Algorithm 12, Definition 7.3, Theorem 7.1
# =============================================================================

def layered_shrink_dual_signal(
    S_init         : List[int],
    pooled_events  : Dict[int, np.ndarray],
    Theta_MAP      : Dict[int, Dict[str, Any]],
    W              : np.ndarray,
    Pa             : Dict[int, List[int]],
    gamma          : Dict[int, float],
    K_SIGMA        : float,
    min_frac_floor : float = 0.05,
    max_stages     : int   = 50,
    timer          : Optional[BSPTimer] = None,
    pooled_by_run  : Optional[Dict[int, List[Tuple[float, int]]]] = None
) -> Tuple[List[Dict], List[int]]:
    """
    Layered backward shrinking with LLM agreement (R5).

    PASS 1: Agreement-based elimination (both signals must agree).
    PASS 2: Data-only shrinking on remaining set.

    Source: Algorithm 12, Definition 7.3, Theorem 7.1

    FIX: pooled_by_run is threaded through both passes for the same
    reason as layered_shrink_data_only(): avoids cross-run timeline
    mixing in the explained-fraction computation.

    Parameters
    ----------
    S_init         : initial suspect set
    pooled_events  : pooled event times
    Theta_MAP      : MAP estimates from gibbs_map_inference()
    W, Pa          : structural graph
    gamma          : LLM confidence scores {var_idx: float in [0,1]}
                     gamma[j] = confidence that v_j is downstream.
                     Variables not in gamma receive gamma = 0.0.
    K_SIGMA        : adaptive threshold sensitivity (for Pass 2)
    min_frac_floor : absolute minimum fraction for pruning
    max_stages     : safety cap
    timer          : BSPTimer (optional)
    pooled_by_run  : run-tagged pooled events from
                     pool_events_with_run(). Preferred when available.

    Returns
    -------
    layers : complete elimination trace (Pass 1 + Pass 2)
    S_0    : final minimal causal suspect set
    """
    if timer:
        timer.start("layered_shrinking")

    mu_mean, alpha_0_mean, beta_mean = aggregate_map_estimates(Theta_MAP)

    S      = list(S_init)
    layers = []

    # ── PASS 1: Agreement-Based Elimination ───────────────────────────
    for stage in range(1, max_stages + 1):

        if len(S) <= 1:
            break

        fractions = _compute_all_fractions(
            S, pooled_events, mu_mean, alpha_0_mean, beta_mean, W, Pa,
            pooled_by_run = pooled_by_run
        )

        agree_scores = {
            j: fractions[j] * gamma.get(j, 0.0)
            for j in S
        }

        agree_vals  = list(agree_scores.values())
        theta_agree = float(np.median(agree_vals))
        theta_agree = max(theta_agree, min_frac_floor)
        theta_agree = min(theta_agree, 1.0)

        L_agree = [
            j for j in S
            if agree_scores[j] > theta_agree
            and fractions[j]   > min_frac_floor
        ]

        if len(L_agree) == 0:
            break

        S_after = [j for j in S if j not in L_agree]

        if len(S_after) == 0:
            least   = min(L_agree, key=lambda j: agree_scores[j])
            L_agree = [j for j in L_agree if j != least]
            S_after = [least]

        layers.append({
            "stage"        : stage,
            "S_before"     : list(S),
            "L_out"        : list(L_agree),
            "fractions"    : dict(fractions),
            "agree_scores" : {j: agree_scores[j] for j in L_agree},
            "threshold"    : theta_agree,
            "signal_type"  : "dual_signal_agreement",
            "S_after"      : list(S_after),
            "size_before"  : len(S),
            "size_after"   : len(S_after),
            "n_eliminated" : len(L_agree)
        })

        S = S_after

    S_after_pass1      = list(S)
    pass2_stage_offset = len(layers)

    # ── PASS 2: Data-Only Shrinking (data has final word) ─────────────
    layers_pass2, S_0 = layered_shrink_data_only(
        S_init         = S_after_pass1,
        pooled_events  = pooled_events,
        Theta_MAP      = Theta_MAP,
        W              = W,
        Pa             = Pa,
        K_SIGMA        = K_SIGMA,
        min_frac_floor = min_frac_floor,
        max_stages     = max_stages,
        timer          = None,
        pooled_by_run  = pooled_by_run
    )

    for layer in layers_pass2:
        layer["signal_type"] = "data_only_pass2"
        layer["stage"]      += pass2_stage_offset
        layers.append(layer)

    if timer:
        timer.stop("layered_shrinking")

    return layers, S_0


# =============================================================================
# SECTION 7: Top-K Ranking Within Final Suspect Set
# =============================================================================

def rank_final_set(
    S_0     : List[int],
    scores  : np.ndarray,
    top_k   : Optional[int] = None
) -> List[int]:
    """
    Rank variables in S_0 by MAP posterior score descending.

    Returns a ranked list of variable indices. This is the primary
    human-actionable output of BSP: an operator inspects variables
    in this order to find the root cause as quickly as possible.

    Parameters
    ----------
    S_0    : final minimal causal suspect set
    scores : (n,) MAP posterior scores from compute_map_scores()
    top_k  : if provided, return only the top_k variables.
              If None, return all variables in S_0 ranked.
              Pass TOP_K_SHORTLIST from config.py for the shortlist.

    Returns
    -------
    ranked : list of variable indices sorted by score descending.
             Length = min(top_k, |S_0|) if top_k is given,
             else |S_0|.
    """
    if len(S_0) == 0:
        return []

    ranked = sorted(S_0, key=lambda j: scores[j], reverse=True)

    if top_k is not None:
        ranked = ranked[:top_k]

    return ranked


# =============================================================================
# Module load confirmation
# =============================================================================

if __name__ == "__main__":
    print("=" * 65)
    print("BSP Framework -- shrink.py")
    print("=" * 65)
    print("\n  Section 1 -- Spontaneity prior:")
    print("    compute_spontaneity_prior(event_log_ff, n_vars)")
    print("      -> (n,) array")
    print("\n  Section 2 -- MAP scoring:")
    print("    compute_map_scores(Theta_MAP, pi_tilde, V_active,")
    print("                       pooled_events, W, Pa)")
    print("      -> (n,) array")
    print("\n  Section 5 -- Data-only shrinking (R1, R3, R4):")
    print("    layered_shrink_data_only(S_init, pooled_events,")
    print("                             Theta_MAP, W, Pa, K_SIGMA, ...)")
    print("      -> (layers, S_0)")
    print("\n  Section 6 -- Dual-signal shrinking (R5):")
    print("    layered_shrink_dual_signal(S_init, pooled_events,")
    print("                               Theta_MAP, W, Pa, gamma,")
    print("                               K_SIGMA, ...)")
    print("      -> (layers, S_0)")
    print("\n  Section 7 -- Ranking:")
    print("    rank_final_set(S_0, scores, top_k=None)")
    print("      -> list of variable indices (ranked)")
    print("\n  Internal only (prefixed _):")
    print("    _compute_explained_fraction()")
    print("    _compute_all_fractions()")
    print("    _compute_adaptive_threshold()")
    print("\n  shrink.py loaded successfully.")