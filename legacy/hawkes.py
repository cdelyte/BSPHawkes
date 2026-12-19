# =============================================================================
# hawkes.py
# BSP Framework -- Hawkes Process Inference
# =============================================================================
# CONTENTS:
#   Section 1: Baseline statistics and event log construction
#   Section 2: Data-driven parameter initialisation
#               compute_beta_init_and_bounds()
#               compute_empirical_bayes_priors()
#   Section 3: Hawkes log-likelihood (vectorised, chunked)
#   Section 4: Branching variable E-step
#   Section 5: Phase 1 -- direct initialisation (replaces MLE)
#   Section 6: Phase 2 -- Gibbs MAP inference
#   Section 7: Convergence diagnostics
#   Section 8: Post-inference summaries
#
# PERFORMANCE:
#   hawkes_log_likelihood() uses chunked matrix operations and
#   computes exp() only on causal entries (dt > 0), not the full
#   (N_j, N_i) matrix. This reduces MLE runtime from >140 minutes
#   to seconds.
#
#   mle_phase1() has been REMOVED. Phase 1 now uses direct
#   initialisation from event rates (phase1_direct_init()).
#   MLE on pooled data was the sole cause of the >140 minute
#   runtime. It is not needed: Gibbs MAP inference (Phase 2)
#   converges from any reasonable initialisation within
#   GIBBS_BURNIN=20 iterations.
#
# NOTE ON SIGMA THRESHOLD:
#   sigma_thresh is NOT computed here. It is passed in from each
#   dataset notebook:
#     TEP:      scalar 3.0 (EXTERNAL, Downs & Vogel 1993)
#     SWaT:     per-variable array (99th percentile, FROM DATA)
#     Synthetic: not used (events simulated directly)
#
# IMPORTS FROM:
#   config.py  : GIBBS_ITERATIONS, GIBBS_BURNIN,
#                KERNEL_DECAY_EPSILON, KERNEL_DECAY_DELTA
#   metrics.py : BSPTimer
#
# EXPORTS (used by notebooks and shrink.py):
#   compute_baseline_stats()
#   build_event_log()
#   pool_events()
#   compute_beta_init_and_bounds()
#   compute_empirical_bayes_priors()
#   hawkes_log_likelihood()
#   phase1_direct_init()
#   gibbs_map_inference()
#   gibbs_with_convergence_tracking()
#   plot_convergence()
#   aggregate_map_estimates()
#   print_inference_summary()
#
# UPDATE LOG:
#   [FIX] gibbs_map_inference() / gibbs_with_convergence_tracking():
#         all three M-step updates (mu, alpha_0, beta) are now
#         conditioned on one consistent E-step snapshot. Previously
#         the beta Newton step used the already-updated mu/alpha_0
#         from the same iteration rather than the pre-update values
#         the E-step conditioned on, which broke the monotone-ascent
#         guarantee and produced a persistent 2-cycle oscillation
#         instead of convergence.
#   [FIX] plot_convergence(): relative-change values of exactly zero
#         are now floored before plotting on the semilogy axis so a
#         stuck/flat chain is visible instead of being silently
#         dropped (log scale cannot render 0). A warning is printed
#         if the trace never moves post burn-in.
# =============================================================================

import numpy as np
import warnings
from typing import Dict, List, Optional, Tuple, Any

warnings.filterwarnings("ignore")

from config  import (GIBBS_ITERATIONS, GIBBS_BURNIN,
                     KERNEL_DECAY_EPSILON, KERNEL_DECAY_DELTA, ALARM_REARM_FRACTION)
from metrics import BSPTimer


# =============================================================================
# SECTION 1: Baseline Statistics and Event Log Construction
# =============================================================================

def compute_baseline_stats(
    X_ff : np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute per-variable fault-free mean and standard deviation.

    Source tag: FROM DATA (fault-free baseline)

    Parameters
    ----------
    X_ff : (R_ff, T, n) fault-free time series

    Returns
    -------
    mu_ff    : (n,) per-variable fault-free mean
    sigma_ff : (n,) per-variable fault-free std
               Zero-variance variables assigned sigma_ff = 1.0
    """
    X_flat   = X_ff.reshape(-1, X_ff.shape[2])
    mu_ff    = X_flat.mean(axis=0)
    sigma_ff = X_flat.std(axis=0)
    sigma_ff = np.where(sigma_ff > 0, sigma_ff, 1.0)
    return mu_ff, sigma_ff


def build_event_log(
    X            : np.ndarray,
    mu_ff        : np.ndarray,
    sigma_ff     : np.ndarray,
    sigma_thresh,                    # float OR (n,) array
    delta_t      : float = 1.0,
    rearm_fraction : float = ALARM_REARM_FRACTION
) -> Tuple[List[Tuple[int, int, float]], int]:
    """
    Convert raw time series to a sparse alarm event log using
    de-alarm/re-alarm detection with hysteresis.

    For each variable v and run r, an alarm event fires at each upward
    crossing of sigma_thresh; the variable re-arms only once its
    deviation falls back below rearm_fraction * sigma_thresh. The
    hysteresis band prevents chattering (rapid re-alarm cycles from a
    signal oscillating at the threshold), following standard
    alarm-management deadband practice. The FIRST event time per
    variable per run is identical to the previous first-crossing
    definition by construction.

    sigma_thresh may be:
      scalar : same threshold for all variables (TEP: 3.0)
      (n,) array: per-variable threshold (SWaT: 99th percentile)

    Source tag: FROM DATA (rearm_fraction: DESIGN CHOICE, config.py)

    Parameters
    ----------
    X              : (R, T, n) faulty time series
    mu_ff          : (n,) fault-free means
    sigma_ff       : (n,) fault-free stds
    sigma_thresh   : scalar or (n,) array
    delta_t        : time step duration in physical units
    rearm_fraction : hysteresis re-arm level as fraction of threshold

    Returns
    -------
    event_log : list of (run_idx, var_idx, alarm_time) tuples
    n_events  : total number of alarm events
    """
    R, T, n   = X.shape
    thresh    = np.broadcast_to(
        np.asarray(sigma_thresh, dtype=float), (n,)
    )
    event_log = []

    for r in range(R):
        dev = np.abs(X[r] - mu_ff) / sigma_ff   # (T, n)
        for v in range(n):
            in_alarm = False
            rearm_level = rearm_fraction * thresh[v]
            for t_idx in range(T):
                d = dev[t_idx, v]
                if not in_alarm and d > thresh[v]:
                    event_log.append((r, v, float(t_idx) * delta_t))
                    in_alarm = True
                elif in_alarm and d < rearm_level:
                    in_alarm = False

    return event_log, len(event_log)


def pool_events(
    event_log : List[Tuple[int, int, float]],
    n_vars    : int
) -> Dict[int, np.ndarray]:
    """
    Pool event times across all simulation runs per variable.

    Pooling addresses event sparsity at the individual run level.
    Justified by the exchangeability of runs for the same fault type.

    Source tag: FROM DATA

    Parameters
    ----------
    event_log : list of (run_idx, var_idx, alarm_time) tuples
    n_vars    : total number of process variables

    Returns
    -------
    pooled : dict {var_idx: sorted array of all event times}
    """
    pooled = {j: [] for j in range(n_vars)}
    for (_, var_idx, alarm_time) in event_log:
        pooled[var_idx].append(alarm_time)
    return {j: np.array(sorted(pooled[j])) for j in range(n_vars)}

def pool_events_with_run(
    event_log : List[Tuple[int, int, float]],
    n_vars    : int
) -> Dict[int, List[Tuple[float, int]]]:
    """
    Pool event times across runs, but retain each event's run index.

    FIX: pool_events() merges alarm times from independent simulation
    runs onto one shared "time since run start" axis. Functions that
    then check t_i < tk against that merged array can accidentally
    treat events from two DIFFERENT, unrelated runs as causally
    ordered (variable i's alarm in run 12 "precedes" variable j's
    alarm in run 37, purely by coincidence of clock position), or
    fail to credit a genuine same-run causal link if pooling changed
    its relative position. This function preserves run identity so
    downstream code can restrict "does i precede j" checks to events
    from the SAME run only.

    Source tag: FROM DATA

    Parameters
    ----------
    event_log : list of (run_idx, var_idx, alarm_time) tuples
    n_vars    : total number of process variables

    Returns
    -------
    pooled_by_run : dict {var_idx: [(alarm_time, run_idx), ...]}
                    sorted by alarm_time, run identity preserved.
    """
    pooled = {j: [] for j in range(n_vars)}
    for (run_idx, var_idx, alarm_time) in event_log:
        pooled[var_idx].append((alarm_time, run_idx))
    return {
        j: sorted(pooled[j], key=lambda x: x[0])
        for j in range(n_vars)
    }

# =============================================================================
# SECTION 2: Data-Driven Parameter Initialisation
# =============================================================================

def compute_beta_init_and_bounds(
    pooled_events : Dict[int, np.ndarray],
    W             : np.ndarray,
    Pa            : Dict[int, List[int]],
    epsilon       : float,
    delta         : float
) -> Tuple[float, Tuple[float, float]]:
    """
    Compute data-driven beta initialisation and bounds.

    BETA_INIT: kernel exp(-beta*dt) decays to 0.5 at median IET.
        beta_init = ln(2) / dt_median

    BETA_MIN: kernel decays to epsilon at 95th percentile IET.
        beta_min = ln(1/epsilon) / dt_95th

    BETA_MAX: kernel retains delta at 5th percentile IET.
        beta_max = ln(1/delta) / dt_5th

    Source tag: FROM DATA (inter-event times)
                DESIGN CHOICE (epsilon, delta from config.py)

    Parameters
    ----------
    pooled_events : pooled event times from pool_events()
    W             : (n, n) structural weight matrix
    Pa            : parent set dict {j: [parent indices]}
    epsilon       : KERNEL_DECAY_EPSILON from config.py
    delta         : KERNEL_DECAY_DELTA from config.py

    Returns
    -------
    beta_init   : float
    beta_bounds : (beta_min, beta_max)
    """
    inter_event_times = []

    for j, parents in Pa.items():
        t_j = pooled_events.get(j, np.array([]))
        if len(t_j) == 0:
            continue
        for i in parents:
            if W[j, i] <= 0:
                continue
            t_i = pooled_events.get(i, np.array([]))
            if len(t_i) == 0:
                continue
            for tk in t_j:
                tm_before = t_i[t_i < tk]
                if len(tm_before) > 0:
                    inter_event_times.extend((tk - tm_before).tolist())

    if len(inter_event_times) == 0:
        all_times = []
        for t_arr in pooled_events.values():
            all_times.extend(t_arr.tolist())
        all_times.sort()
        if len(all_times) > 1:
            spacings = np.diff(all_times)
            spacings = spacings[spacings > 0]
            if len(spacings) > 0:
                dt_median = float(np.median(spacings))
                dt_5th    = float(np.percentile(spacings, 5))
                dt_95th   = float(np.percentile(spacings, 95))
            else:
                dt_median = 1.0; dt_5th = 0.1; dt_95th = 10.0
        else:
            dt_median = 1.0; dt_5th = 0.1; dt_95th = 10.0
    else:
        iet = np.array(inter_event_times)
        iet = iet[iet > 0]
        if len(iet) == 0:
            dt_median = 1.0; dt_5th = 0.1; dt_95th = 10.0
        else:
            dt_median = float(np.median(iet))
            dt_5th    = float(np.percentile(iet, 5))
            dt_95th   = float(np.percentile(iet, 95))

    dt_median = max(dt_median, 1e-6)
    dt_5th    = max(dt_5th,    1e-6)
    dt_95th   = max(dt_95th,   dt_5th * 2)

    beta_init = float(np.log(2)         / dt_median)
    beta_min  = float(np.log(1/epsilon) / dt_95th)
    beta_max  = float(np.log(1/delta)   / dt_5th)
    beta_init = float(np.clip(beta_init, beta_min, beta_max))

    return beta_init, (beta_min, beta_max)


def compute_empirical_bayes_priors(
    event_log_ff : List[Tuple[int, int, float]],
    n_vars       : int,
    T_window     : float
) -> Tuple[float, float, float, float]:
    """
    Compute Gamma prior hyperparameters via empirical Bayes.

    Method of moments on fault-free event rates:
        a_mu = mean_rate^2 / var_rate
        b_mu = mean_rate   / var_rate

    Uninformative Gamma(1,1) for alpha_0.

    Source tag: FROM DATA (fault-free event rates)

    Parameters
    ----------
    event_log_ff : list of (run_idx, var_idx, alarm_time) tuples
                   from fault-free simulation runs
    n_vars       : total number of process variables
    T_window     : observation window length

    Returns
    -------
    a_mu, b_mu      : Gamma prior for mu (FROM DATA)
    a_alpha, b_alpha: Gamma prior for alpha_0 (uninformative = 1, 1)
    """
    run_indices = set(e[0] for e in event_log_ff)
    ff_counts   = {j: [] for j in range(n_vars)}

    for run_idx in run_indices:
        run_evs    = [e for e in event_log_ff if e[0] == run_idx]
        counts_run = {j: 0 for j in range(n_vars)}
        for (_, var_idx, _) in run_evs:
            counts_run[var_idx] += 1
        for j in range(n_vars):
            ff_counts[j].append(counts_run[j])

    all_rates = []
    for j in range(n_vars):
        all_rates.extend(
            [c / max(T_window, 1e-9) for c in ff_counts[j]]
        )

    all_rates = np.array(all_rates)
    all_rates = all_rates[all_rates > 0]

    if len(all_rates) < 2:
        return 1.0, 1.0, 1.0, 1.0

    # mean_rate = float(np.mean(all_rates))
    # var_rate  = float(np.var(all_rates))

    # if var_rate <= 0 or mean_rate <= 0:
    #     return 1.0, 1.0, 1.0, 1.0

    # a_mu = max(float(mean_rate**2 / var_rate), 0.1)
    # b_mu = max(float(mean_rate    / var_rate), 0.1)

    # return a_mu, b_mu, 1.0, 1.0

    mean_rate = float(np.mean(all_rates))
    var_rate  = float(np.var(all_rates))

    if mean_rate <= 0:
        return 1.0, 1.0, 1.0, 1.0

    # Floor variance relative to mean_rate^2 to avoid numerical
    # degeneracy (same purpose as before).
    MIN_CV = 0.1
    var_rate_floor = (MIN_CV ** 2) * (mean_rate ** 2)
    var_rate = max(var_rate, var_rate_floor, 1e-12)

    a_mu = max(float(mean_rate**2 / var_rate), 0.1)
    b_mu = max(float(mean_rate    / var_rate), 0.1)

    # FIX: b_mu is the prior's effective sample size IN THE SAME TIME
    # UNITS as T_window (it enters the M-step as T_run + b_mu). If
    # b_mu is left to be many times larger than the actual observation
    # window, the prior swamps the likelihood regardless of how much
    # real data is available, exactly what we saw: mu stayed pinned
    # near the prior mean even with 50x more pooled events.
    #
    # Cap b_mu at PRIOR_STRENGTH_MULTIPLIER * T_window, i.e. the prior
    # can count for at most a few times the real observation window,
    # never orders of magnitude more. Preserve the prior MEAN
    # (a_mu / b_mu) when rescaling, only reduce its STRENGTH.
    PRIOR_STRENGTH_MULTIPLIER = 2.0
    b_mu_cap = PRIOR_STRENGTH_MULTIPLIER * max(T_window, 1e-6)
    if b_mu > b_mu_cap:
        prior_mean = a_mu / b_mu
        b_mu = b_mu_cap
        a_mu = prior_mean * b_mu

    a_mu = max(a_mu, 0.1)
    b_mu = max(b_mu, 0.1)

    return a_mu, b_mu, 1.0, 1.0

# =============================================================================
# SECTION 3: Hawkes Log-Likelihood (Vectorised, Chunked)
# =============================================================================
# Implements Definition 2.4:
#
#   ell = SUM_j [ SUM_k log(lambda_j(t_k^j))
#                 - INTEGRAL_0^T lambda_j(t) dt ]
#
# lambda_j(t) = mu_j
#     + alpha_0 * SUM_{i in Pa(j)} w_ji
#       * SUM_{m: t_m^i < t} exp(-beta * (t - t_m^i))
#
# Compensator (closed form):
#   INTEGRAL_0^T lambda_j(t) dt = mu_j*T
#     + alpha_0 * SUM_i w_ji * SUM_m (1-exp(-beta*(T-t_m^i)))/beta
#
# PERFORMANCE:
#   For each parent i of variable j, the contribution to lam_vec[k]
#   is computed via a (C, N_i) matrix where C is the chunk size.
#   exp() is only applied to causal entries (dt > 0).
#   Chunk size targets 50MB to bound memory usage.
# =============================================================================

def hawkes_log_likelihood(
    mu            : np.ndarray,
    alpha_0       : float,
    beta          : float,
    pooled_events : Dict[int, np.ndarray],
    W             : np.ndarray,
    Pa            : Dict[int, List[int]],
    V_active      : List[int],
    T_window      : float
) -> float:
    """
    Compute BSP Hawkes log-likelihood (Definition 2.4).

    Source: Definition 2.4

    Parameters
    ----------
    mu, alpha_0, beta : current parameter estimates
    pooled_events     : pooled event times {var_idx: array}
    W, Pa             : structural graph
    V_active          : active variable indices
    T_window          : observation window length

    Returns
    -------
    ll : float
    """
    ll = 0.0

    for j in V_active:
        t_j = pooled_events.get(j, np.array([]))
        N_j = len(t_j)

        # ── Compensator (closed form) ──────────────────────────────────
        ll -= mu[j] * T_window
        for i in Pa[j]:
            t_i = pooled_events.get(i, np.array([]))
            if len(t_i) == 0:
                continue
            ll -= alpha_0 * W[j, i] * float(
                np.sum((1.0 - np.exp(-beta * (T_window - t_i))) / beta)
            )

        if N_j == 0:
            continue

        # ── Log-intensity (chunked, causal-only exp) ───────────────────
        lam_vec = np.full(N_j, mu[j])

        for i in Pa[j]:
            t_i = pooled_events.get(i, np.array([]))
            N_i = len(t_i)
            if N_i == 0:
                continue

            w_ai  = alpha_0 * W[j, i]
            CHUNK = max(1, 6_250_000 // N_i)  # target ~50MB per chunk

            for start in range(0, N_j, CHUNK):
                t_chunk = t_j[start : start + CHUNK]   # (C,)
                dt      = t_chunk[:, None] - t_i[None, :]  # (C, N_i)
                causal  = dt >= 0
                exp_dt  = np.zeros_like(dt)
                exp_dt[causal] = np.exp(-beta * dt[causal])
                lam_vec[start : start + CHUNK] += w_ai * exp_dt.sum(axis=1)

        lam_vec = np.maximum(lam_vec, 1e-12)
        ll += float(np.sum(np.log(lam_vec)))

    return ll


def _compute_lambda_at_event(
    j          : int,
    tk         : float,
    mu         : np.ndarray,
    alpha_0    : float,
    beta       : float,
    run_events : Dict[int, np.ndarray],
    W          : np.ndarray,
    Pa         : Dict[int, List[int]]
) -> Tuple[float, float]:
    """
    Compute conditional intensity lambda_j(tk) for the E-step.

    Used only on individual run event logs (small event counts),
    so a Python loop over parents is acceptable here.

    Returns
    -------
    lam       : float, total intensity at tk
    triggered : float, total triggered component at tk
    """
    lam       = mu[j]
    triggered = 0.0

    for i in Pa[j]:
        t_i        = run_events.get(i, np.array([]))
        t_i_before = t_i[t_i <= tk]
        if len(t_i_before) == 0:
            continue
        exc        = alpha_0 * W[j, i] * float(
            np.sum(np.exp(-beta * (tk - t_i_before)))
        )
        lam       += exc
        triggered += exc

    return max(lam, 1e-12), triggered


# =============================================================================
# SECTION 4: Branching Variable E-Step
# =============================================================================
# Computes sufficient statistics A, C, sum_D for the closed-form
# Gamma MAP updates (Theorems 4.1, 4.2).
#
#   A[j]  = SUM_k p_spontaneous(j, k) = SUM_k mu_j / lambda_j(tk)
#   C     = SUM_{j,k} (lam_j(tk) - mu_j) / lam_j(tk)
#   sum_D = SUM_{j,i} w_ji * SUM_m (1-exp(-beta*(T-t_m^i)))/beta
#
# Source: Definition 3.3
# =============================================================================

def _e_step(
    run_events : Dict[int, np.ndarray],
    mu         : np.ndarray,
    alpha_0    : float,
    beta       : float,
    W          : np.ndarray,
    Pa         : Dict[int, List[int]],
    V_active   : List[int],
    T_window   : float
) -> Tuple[np.ndarray, float, float]:
    """
    E-step: compute branching sufficient statistics.

    Source: Definition 3.3

    Parameters
    ----------
    run_events : event times for one simulation run {var_idx: array}
    mu         : (n,) current base rates
    alpha_0    : current excitation scalar
    beta       : current decay rate
    W, Pa      : structural graph
    V_active   : active variable indices
    T_window   : observation window length

    Returns
    -------
    A       : (n,) expected spontaneous counts
    C       : float, total expected triggered count
    sum_D   : float, discounted parent event count
    """
    n     = len(mu)
    A     = np.zeros(n)
    C     = 0.0
    sum_D = 0.0

    for j in V_active:
        t_j = run_events.get(j, np.array([]))

        # sum_D: compensator denominator for alpha_0 update
        T_j = (t_j.max() + 10.0) if len(t_j) > 0 else T_window
        for i in Pa[j]:
            t_i = run_events.get(i, np.array([]))
            if len(t_i) == 0:
                continue
            sum_D += W[j, i] * float(
                np.sum((1.0 - np.exp(-beta * (T_j - t_i))) / beta)
            )

        if len(t_j) == 0:
            continue

        for tk in t_j:
            lam, triggered = _compute_lambda_at_event(
                j, tk, mu, alpha_0, beta, run_events, W, Pa
            )
            A[j] += mu[j] / lam
            C    += triggered / lam

    return A, C, sum_D


# =============================================================================
# SECTION 5: Phase 1 -- Direct Initialisation
# =============================================================================
# Replaces mle_phase1() entirely.
#
# REASON FOR REMOVAL OF MLE:
#   L-BFGS-B without analytical gradient uses finite differences,
#   calling neg_ll (n_params+1) times per step to estimate gradients.
#   With 17 parameters this multiplied cost by ~18x. Nelder-Mead
#   without gradient still required thousands of neg_ll calls on
#   large pooled event logs, causing runtimes >140 minutes.
#
#   MLE is only a warm-start for Gibbs. Gibbs converges from any
#   reasonable initialisation within GIBBS_BURNIN=20 iterations.
#   Direct initialisation from event rates is sufficient and fast.
#
# Source: FROM DATA (observed event rates)
# =============================================================================

def phase1_direct_init(
    pooled_events : Dict[int, np.ndarray],
    W             : np.ndarray,
    Pa            : Dict[int, List[int]],
    V_active      : List[int],
    T_window      : float,
    beta_init     : float,
    timer         : Optional[BSPTimer] = None
) -> Dict[str, Any]:
    """
    Direct data-driven initialisation for mu and alpha_0.

    mu_j initialised from marginal event rate:
        mu_j = N_j / T_window

    alpha_0 initialised via deterministic grid search over
    candidate values, selecting the one maximising pooled
    log-likelihood at beta_init.

    Source tag: FROM DATA (event rates), DESIGN CHOICE (alpha_0 grid)

    FIX: added optional timer parameter so this stage is recorded
    under the "phase1_init" category, matching how it's already
    called from tep.ipynb's CELL 7. Previously this call failed
    with TypeError since the function didn't accept timer at all.

    Parameters
    ----------
    pooled_events : pooled event times {var_idx: array}
    W, Pa         : structural graph
    V_active      : active variable indices
    T_window      : observation window length
    beta_init     : data-driven beta initialisation
    timer         : BSPTimer (optional)

    Returns
    -------
    Theta_init : {"mu": array, "alpha_0": float, "beta": float}
    """
    if timer:
        timer.start("phase1_init")

    n  = W.shape[0]
    mu = np.zeros(n)

    for j in V_active:
        t_j   = pooled_events.get(j, np.array([]))
        mu[j] = max(len(t_j) / max(T_window, 1e-9), 1e-6)

    alpha_0_grid = [0.05, 0.3, 0.8, 2.0, 5.0]
    best_ll      = -np.inf
    best_alpha_0 = alpha_0_grid[0]

    for a0 in alpha_0_grid:
        ll = hawkes_log_likelihood(
            mu, a0, beta_init, pooled_events, W, Pa, V_active, T_window
        )
        if ll > best_ll:
            best_ll      = ll
            best_alpha_0 = a0

    result = {
        "mu"      : mu,
        "alpha_0" : float(best_alpha_0),
        "beta"    : float(beta_init)
    }

    if timer:
        timer.stop("phase1_init")

    return result

# =============================================================================
# SECTION 6: Phase 2 -- Gibbs MAP Inference
# =============================================================================

def _newton_step_beta(
    beta                : float,
    run_events          : Dict[int, np.ndarray],
    mu                  : np.ndarray,
    alpha_0             : float,
    W                   : np.ndarray,
    Pa                  : Dict[int, List[int]],
    V_active            : List[int],
    beta_bounds         : Tuple[float, float],
    prior_mean_log_beta : float,
    prior_std_log_beta  : float
) -> float:
    """
    Single Newton step for beta (Theorem 4.3).

        beta_new = beta - grad / hess

    Log-normal prior:
        d log p(beta)/d beta = -(log(beta)-m) / (s^2 * beta)

    Source: Theorem 4.3

    Parameters
    ----------
    beta                : current estimate
    run_events          : event times for one simulation run
    mu, alpha_0         : current MAP estimates
    W, Pa               : structural graph
    V_active            : active variable indices
    beta_bounds         : (beta_min, beta_max) for clipping
    prior_mean_log_beta : log-normal prior mean (FROM DATA)
    prior_std_log_beta  : log-normal prior std (1.0)

    Returns
    -------
    beta_new : float, clipped to beta_bounds
    """
    grad = 0.0
    hess = -1e-8   # initialised negative to ensure descent direction

    for j in V_active:
        t_j = run_events.get(j, np.array([]))
        if len(t_j) == 0:
            continue

        T_j = t_j.max() + 10.0

        # Gradient and Hessian from log-intensity at event times
        for tk in t_j:
            lam = mu[j]
            dl  = 0.0
            d2l = 0.0

            for i in Pa[j]:
                t_i        = run_events.get(i, np.array([]))
                t_i_before = t_i[t_i < tk]
                if len(t_i_before) == 0:
                    continue
                dt     = tk - t_i_before
                exp_dt = np.exp(-beta * dt)
                c      = alpha_0 * W[j, i]
                lam   += c * exp_dt.sum()
                dl    += c * (-dt * exp_dt).sum()
                d2l   += c * (dt**2 * exp_dt).sum()

            lam   = max(lam, 1e-12)
            grad += dl / lam
            hess += (d2l * lam - dl**2) / (lam**2)

        # Gradient from compensator terms
        for i in Pa[j]:
            t_i = run_events.get(i, np.array([]))
            if len(t_i) == 0:
                continue
            dt_c   = T_j - t_i
            exp_c  = np.exp(-beta * dt_c)
            d_comp = (dt_c * exp_c * beta - (1.0 - exp_c)) / (beta**2)
            grad  -= alpha_0 * W[j, i] * d_comp.sum()

    # Log-normal prior gradient
    s2   = prior_std_log_beta**2
    grad += -(np.log(beta) - prior_mean_log_beta) / (s2 * beta)
    hess += (-(1.0 / (s2 * beta**2)) -
              (np.log(beta) - prior_mean_log_beta) / (s2 * beta**2))

    if hess >= 0:
        hess = -1e-8

    beta_new = beta - grad / hess
    return float(np.clip(beta_new, beta_bounds[0], beta_bounds[1]))


def gibbs_map_inference(
    all_runs            : List[Dict[int, np.ndarray]],
    W                   : np.ndarray,
    Pa                  : Dict[int, List[int]],
    V_active            : List[int],
    Theta_init          : Dict[str, Any],
    T_window            : float,
    beta_bounds         : Tuple[float, float],
    a_mu                : float,
    b_mu                : float,
    a_alpha             : float,
    b_alpha             : float,
    prior_mean_log_beta : float,
    prior_std_log_beta  : float,
    n_iterations        : int = GIBBS_ITERATIONS,
    burnin              : int = GIBBS_BURNIN,
    timer               : Optional[BSPTimer] = None
) -> Dict[int, Dict[str, Any]]:
    """
    Phase 2: Gibbs MAP inference per simulation run (Algorithm 7).

    Source: Algorithm 7, Theorems 4.1, 4.2, 4.3

    FIX (consistency correction):
        All three M-step updates (mu, alpha_0, beta) must be computed
        from the SAME E-step snapshot (the mu/alpha_0/beta values that
        were current when _e_step() was called). Previously, the beta
        Newton step used the already-updated mu and alpha_0 from this
        same iteration, rather than the values the E-step conditioned
        on. That breaks the monotone-ascent guarantee of EM/Gibbs and
        was producing a persistent 2-cycle oscillation in the
        log-posterior instead of convergence.

        Fix: snapshot mu_old / alpha_0_old / beta_old before any
        M-step mutation, and pass mu_old / alpha_0_old into the beta
        Newton step so every update in this iteration is conditioned
        on one consistent parameter state.

    Parameters
    ----------
    all_runs            : list of {var_idx: event_times} per run
    W, Pa               : structural graph
    V_active            : active variable indices
    Theta_init          : warm-start from phase1_direct_init()
    T_window            : observation window length
    beta_bounds         : (beta_min, beta_max)
    a_mu, b_mu          : Gamma prior for mu (FROM DATA)
    a_alpha, b_alpha    : Gamma prior for alpha_0 (uninformative)
    prior_mean_log_beta : log-normal prior mean for beta (FROM DATA)
    prior_std_log_beta  : log-normal prior std (1.0)
    n_iterations        : total Gibbs iterations
    burnin              : burn-in iterations
    timer               : BSPTimer (optional)

    Returns
    -------
    results : {run_idx: {"mu": array, "alpha_0": float, "beta": float}}
    """
    if timer:
        timer.start("gibbs_inference")

    n       = W.shape[0]
    results = {}

    for run_idx, run_events in enumerate(all_runs):

        mu      = Theta_init["mu"].copy()
        alpha_0 = float(Theta_init["alpha_0"])
        beta    = float(Theta_init["beta"])

        all_times = [t for ev in run_events.values() for t in ev]
        T_run     = (max(all_times) + 1.0) if all_times else T_window

        mu_samples      = []
        alpha_0_samples = []
        beta_samples    = []

        for iteration in range(n_iterations):

            # ── SNAPSHOT: freeze the state the E-step conditions on ───
            mu_old      = mu.copy()
            alpha_0_old = alpha_0
            beta_old    = beta

            # ── E-STEP ────────────────────────────────────────────────
            A, C, sum_D = _e_step(
                run_events, mu_old, alpha_0_old, beta_old,
                W, Pa, V_active, T_run
            )

            # ── M-STEP: mu (Theorem 4.1) ──────────────────────────────
            for j in V_active:
                mu[j] = max(
                    (A[j] + a_mu - 1.0) / (T_run + b_mu), 1e-9
                )

            # ── M-STEP: alpha_0 (Theorem 4.2) ────────────────────────
            num_a = C + a_alpha - 1.0
            den_a = sum_D + b_alpha
            if den_a > 0 and num_a > 0:
                alpha_0 = max(num_a / den_a, 1e-9)
            alpha_0 = max(alpha_0, 1e-9)

            # ── M-STEP: beta (Theorem 4.3) ────────────────────────────
            # FIX: use mu_old / alpha_0_old (the E-step snapshot), not
            # the just-updated mu / alpha_0, so beta's Newton step is
            # conditioned on the same state as the rest of this
            # iteration's M-step.
            beta = _newton_step_beta(
                beta_old, run_events, mu_old, alpha_0_old,
                W, Pa, V_active, beta_bounds,
                prior_mean_log_beta, prior_std_log_beta
            )

            # ── COLLECT AFTER BURN-IN ─────────────────────────────────
            if iteration >= burnin:
                mu_samples.append(mu.copy())
                alpha_0_samples.append(alpha_0)
                beta_samples.append(beta)

        results[run_idx] = {
            "mu"      : np.mean(mu_samples,      axis=0),
            "alpha_0" : float(np.mean(alpha_0_samples)),
            "beta"    : float(np.mean(beta_samples))
        }

    if timer:
        timer.stop("gibbs_inference")

    return results


# =============================================================================
# SECTION 7: Convergence Diagnostics
# =============================================================================

def gibbs_with_convergence_tracking(
    run_events          : Dict[int, np.ndarray],
    W                   : np.ndarray,
    Pa                  : Dict[int, List[int]],
    V_active            : List[int],
    Theta_init          : Dict[str, Any],
    T_window            : float,
    beta_bounds         : Tuple[float, float],
    a_mu                : float,
    b_mu                : float,
    a_alpha             : float,
    b_alpha             : float,
    prior_mean_log_beta : float,
    prior_std_log_beta  : float,
    n_iterations        : int = GIBBS_ITERATIONS,
    burnin              : int = GIBBS_BURNIN
) -> Tuple[Dict[str, Any], List[float]]:
    """
    Run Gibbs on a single run with log-likelihood tracking.

    Used to produce convergence plots validating GIBBS_ITERATIONS
    and GIBBS_BURNIN (Position 1 empirical justification).

    NOTE: hawkes_log_likelihood is called on run-level events (not
    pooled), so event counts are small and this is fast.

    FIX: same consistency correction as gibbs_map_inference() -- the
    beta Newton step now uses the pre-update (E-step) snapshot of mu
    and alpha_0, not the values already updated earlier in this same
    iteration.

    Parameters
    ----------
    run_events : event times for a single simulation run
    All other parameters: same as gibbs_map_inference()

    Returns
    -------
    result   : MAP estimates for this run
    ll_trace : list of log-likelihood values per iteration
    """
    n       = W.shape[0]
    mu      = Theta_init["mu"].copy()
    alpha_0 = float(Theta_init["alpha_0"])
    beta    = float(Theta_init["beta"])

    all_times = [t for ev in run_events.values() for t in ev]
    T_run     = (max(all_times) + 1.0) if all_times else T_window

    mu_samples      = []
    alpha_0_samples = []
    beta_samples    = []
    ll_trace        = []

    for iteration in range(n_iterations):

        # ── SNAPSHOT: freeze the state the E-step conditions on ───────
        mu_old      = mu.copy()
        alpha_0_old = alpha_0
        beta_old    = beta

        A, C, sum_D = _e_step(
            run_events, mu_old, alpha_0_old, beta_old,
            W, Pa, V_active, T_run
        )

        for j in V_active:
            mu[j] = max(
                (A[j] + a_mu - 1.0) / (T_run + b_mu), 1e-9
            )

        num_a = C + a_alpha - 1.0
        den_a = sum_D + b_alpha
        if den_a > 0 and num_a > 0:
            alpha_0 = max(num_a / den_a, 1e-9)
        alpha_0 = max(alpha_0, 1e-9)

        # FIX: beta conditioned on mu_old / alpha_0_old, not the
        # just-updated mu / alpha_0.
        beta = _newton_step_beta(
            beta_old, run_events, mu_old, alpha_0_old,
            W, Pa, V_active, beta_bounds,
            prior_mean_log_beta, prior_std_log_beta
        )

        # Track log-likelihood on run-level events (fast)
        ll = hawkes_log_likelihood(
            mu, alpha_0, beta,
            run_events, W, Pa, V_active, T_run
        )
        ll_trace.append(ll)

        if iteration >= burnin:
            mu_samples.append(mu.copy())
            alpha_0_samples.append(alpha_0)
            beta_samples.append(beta)

    result = {
        "mu"      : (np.mean(mu_samples, axis=0)
                     if mu_samples else mu),
        "alpha_0" : (float(np.mean(alpha_0_samples))
                     if alpha_0_samples else alpha_0),
        "beta"    : (float(np.mean(beta_samples))
                     if beta_samples else beta)
    }

    return result, ll_trace


def plot_convergence(
    ll_traces    : List[List[float]],
    burnin       : int,
    dataset_name : str = "",
    save_path    : Optional[str] = None
) -> None:
    """
    Plot Gibbs log-posterior convergence traces.

    Panel A: log-posterior at each iteration (all runs + mean)
    Panel B: relative change after burn-in (log scale)

    FIX: the previous version silently dropped exact-zero relative
    change values on the semilogy axis (log scale cannot render 0),
    which made a genuinely stuck/flat trace look identical to the
    threshold line itself, with nothing visibly plotted. This version
    floors relative-change values at REL_CHANGE_FLOOR before plotting
    so a stuck chain is visible as a flat line AT the floor, clearly
    distinct from the 1e-4 threshold, and prints a warning if the
    trace never moved at all post burn-in.

    Parameters
    ----------
    ll_traces    : list of ll_trace lists from
                   gibbs_with_convergence_tracking()
    burnin       : burn-in cutoff (marked with dashed line)
    dataset_name : for figure title
    save_path    : path to save (optional)
    """
    import matplotlib.pyplot as plt

    REL_CHANGE_FLOOR = 1e-10

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    ax = axes[0]
    for trace in ll_traces:
        ax.plot(trace, alpha=0.3, linewidth=0.8, color="steelblue")
    if ll_traces:
        mean_trace = np.mean(ll_traces, axis=0)
        ax.plot(mean_trace, linewidth=2, color="red", label="Mean")
    ax.axvline(x=burnin, color="black", linestyle="--",
               linewidth=1.5, label=f"Burn-in ({burnin})")
    ax.set_xlabel("Iteration", fontsize=11)
    ax.set_ylabel("Log-Posterior", fontsize=11)
    ax.set_title(f"(A) Log-Posterior Traces\n{dataset_name}", fontsize=10)
    ax.legend(fontsize=9)

    ax = axes[1]
    if ll_traces:
        mean_trace  = np.mean(ll_traces, axis=0)
        post_burnin = mean_trace[burnin:]
        rel_changes = []
        for t in range(1, len(post_burnin)):
            prev = abs(post_burnin[t - 1])
            if prev > 1e-12:
                rc = abs(post_burnin[t] - post_burnin[t-1]) / prev
            else:
                rc = 0.0
            # FIX: floor before plotting so exact zeros are visible
            # on the log axis instead of being silently dropped.
            rel_changes.append(max(rc, REL_CHANGE_FLOOR))

        if rel_changes:
            ax.semilogy(
                range(burnin + 1, burnin + 1 + len(rel_changes)),
                rel_changes, color="steelblue", linewidth=1.5,
                label="Relative change"
            )
            if all(rc <= REL_CHANGE_FLOOR for rc in rel_changes):
                print(
                    f"WARNING [{dataset_name}]: relative change was "
                    f"exactly zero for the entire post burn-in trace. "
                    f"The chain did not move after burn-in, check "
                    f"whether alpha_0 has collapsed to its floor "
                    f"value or event counts are too sparse for this "
                    f"run/fault."
                )
        ax.axhline(y=1e-4, color="red", linestyle="--",
                   label="Threshold (1e-4)")
        ax.set_xlabel("Iteration", fontsize=11)
        ax.set_ylabel("Relative Change", fontsize=11)
        ax.set_title("(B) Convergence Rate (Post Burn-in)", fontsize=10)
        ax.legend(fontsize=9)

    plt.suptitle(
        f"Gibbs Convergence Diagnostics\n{dataset_name}",
        fontsize=11, fontweight="bold"
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    plt.show()


# =============================================================================
# SECTION 8: Post-Inference Summaries
# =============================================================================

def aggregate_map_estimates(
    results : Dict[int, Dict[str, Any]]
) -> Tuple[np.ndarray, float, float]:
    """
    Aggregate per-run MAP estimates by computing means.

    Used by shrink.py to get dataset-level mu, alpha_0, beta.

    Parameters
    ----------
    results : output from gibbs_map_inference()

    Returns
    -------
    mu_mean      : (n,) mean base rates
    alpha_0_mean : float
    beta_mean    : float
    """
    mu_mean      = np.mean(
        [results[r]["mu"]      for r in results], axis=0
    )
    alpha_0_mean = float(np.mean(
        [results[r]["alpha_0"] for r in results]
    ))
    beta_mean    = float(np.mean(
        [results[r]["beta"]    for r in results]
    ))
    return mu_mean, alpha_0_mean, beta_mean


def print_inference_summary(
    Theta_init   : Dict[str, Any],
    results      : Dict[int, Dict[str, Any]],
    beta_init    : float,
    beta_bounds  : Tuple[float, float],
    dataset_name : str = ""
) -> None:
    """
    Print a structured summary of Phase 1 and Phase 2 inference.

    Parameters
    ----------
    Theta_init   : Phase 1 result from phase1_direct_init()
    results      : Phase 2 results from gibbs_map_inference()
    beta_init    : data-driven beta initialisation
    beta_bounds  : data-driven beta bounds
    dataset_name : for display
    """
    mu_mean, alpha_0_mean, beta_mean = aggregate_map_estimates(results)

    print(f"\n{'='*65}")
    print(f"Hawkes Inference Summary  {dataset_name}")
    print(f"{'='*65}")
    print(f"\n  Phase 1 (direct init, FROM DATA):")
    print(f"    beta_init   : {beta_init:.6f}")
    print(f"    beta_bounds : ({beta_bounds[0]:.6f}, "
          f"{beta_bounds[1]:.6f})")
    print(f"    alpha_0     : {Theta_init['alpha_0']:.6f}")
    print(f"\n  Phase 2 Gibbs MAP ({len(results)} runs):")
    print(f"    alpha_0     : {alpha_0_mean:.6f}")
    print(f"    beta        : {beta_mean:.6f}")
    print(f"    mu (max)    : {mu_mean.max():.6f}")
    print(f"    mu (mean)   : {mu_mean.mean():.6f}")
    if (mu_mean > 0).any():
        print(f"    mu (min+)   : {mu_mean[mu_mean > 0].min():.6f}")


# =============================================================================
# Module load confirmation
# =============================================================================

if __name__ == "__main__":
    print("=" * 65)
    print("BSP Framework -- hawkes.py")
    print("=" * 65)
    print("\n  Section 1 -- Event log:")
    print("    compute_baseline_stats(X_ff)")
    print("    build_event_log(X, mu_ff, sigma_ff, sigma_thresh, delta_t)")
    print("      -> (event_log, n_events)")
    print("    pool_events(event_log, n_vars)")
    print("      -> {var_idx: sorted event times array}")
    print("\n  Section 2 -- Data-driven init:")
    print("    compute_beta_init_and_bounds(pooled_events, W, Pa, eps, delta)")
    print("      -> (beta_init, (beta_min, beta_max))")
    print("    compute_empirical_bayes_priors(event_log_ff, n_vars, T)")
    print("      -> (a_mu, b_mu, a_alpha, b_alpha)")
    print("\n  Section 3 -- Log-likelihood:")
    print("    hawkes_log_likelihood(mu, alpha_0, beta, pooled, W, Pa, V, T)")
    print("      -> float  [vectorised, chunked, fast]")
    print("\n  Section 5 -- Phase 1:")
    print("    phase1_direct_init(pooled_events, W, Pa, V_active, T, beta_init)")
    print("      -> Theta_init dict")
    print("\n  Section 6 -- Phase 2:")
    print("    gibbs_map_inference(...) -> {run_idx: {mu, alpha_0, beta}}")
    print("\n  Section 7 -- Diagnostics:")
    print("    gibbs_with_convergence_tracking(...) -> (result, ll_trace)")
    print("    plot_convergence(ll_traces, burnin, dataset_name, save_path)")
    print("\n  Section 8 -- Summaries:")
    print("    aggregate_map_estimates(results) -> (mu_mean, a0_mean, b_mean)")
    print("    print_inference_summary(...)")
    print("\n  hawkes.py loaded successfully.")