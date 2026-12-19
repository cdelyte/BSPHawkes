# =============================================================================
# granger.py
# BSP Framework -- Granger Causality W Matrix Construction
# =============================================================================
# CONTENTS:
#   Section 1: Granger OLS weight estimation
#   Section 2: W matrix validation
#   Section 3: Minimum connectivity filter
#
# PURPOSE:
#   Constructs the structural weight matrix W used by the Hawkes
#   process in BSP. W[i, j] = weight of causal edge j --> i.
#
#   TWO USE CASES:
#
#   (A) TOPOLOGY-GUIDED (TEP, SWaT):
#       The topology is known from process documentation.
#       granger.py estimates OLS edge weights RESTRICTED to the
#       confirmed topology edges. The topology defines which edges
#       exist; Granger OLS estimates how strong they are.
#       TEP:  CIPCaD-Bench topology (Menegozzo et al. 2022)
#       SWaT: PLC control topology (Mathur & Tippenhauer 2016)
#
#   (B) DATA-DRIVEN (Synthetic, fallback):
#       No topology documentation available.
#       granger.py estimates both structure and weights from data
#       using Granger F-tests with sparsity thresholding.
#
# IMPORTS FROM:
#   numpy, scipy.stats
#
# EXPORTS:
#   compute_granger_W()       -- full data-driven W (use case B)
#   compute_granger_weights() -- OLS weights on fixed topology (use case A)
#   validate_W()              -- validate W against ground truth
#   minimum_connectivity_filter() -- remove isolated variables
#
# SOURCE TAG:
#   All functions are FROM DATA (fault-free time series).
# =============================================================================

import numpy as np
import warnings
from typing import Dict, List, Optional, Tuple, Any

warnings.filterwarnings("ignore")


# =============================================================================
# SECTION 1: Granger OLS Weight Estimation
# =============================================================================

def compute_granger_weights(
    X_ff   : np.ndarray,
    edges  : List[Tuple[int, int]],
    lag    : int = 1
) -> np.ndarray:
    """
    Estimate edge weights for a FIXED topology via OLS regression.

    For each confirmed edge (cause --> effect), fits OLS:
        effect[t] ~ cause[t - lag]

    and uses the absolute OLS coefficient as the edge weight.

    This is USE CASE A: topology is known, weights are estimated.
    Used by tep.ipynb and swat.ipynb.

    Source tag: FROM DATA (fault-free time series)

    Parameters
    ----------
    X_ff  : (T, n) fault-free time series (single continuous series)
            OR (R, T, n) multi-run series (averaged over runs)
            For SWaT: pass (T, n) from normal.csv
            For TEP:  pass (R, T, n) from fault-free training runs
    edges : list of (cause_idx, effect_idx) tuples defining the
            confirmed causal topology. Only these edges receive
            non-zero weights.
    lag   : number of time steps for the Granger lag (default 1)

    Returns
    -------
    W : (n, n) weight matrix
        W[effect, cause] = normalised OLS weight for edge cause->effect
        W[i, j] = 0 for all edges not in the topology.
        Weights normalised to [0, 1] with max = 1.0.
    """
    # Handle both (T, n) and (R, T, n) inputs
    if X_ff.ndim == 3:
        R, T, n = X_ff.shape
        # Stack all runs into one long time series
        X = X_ff.reshape(R * T, n).astype(float)
    elif X_ff.ndim == 2:
        T, n = X_ff.shape
        X    = X_ff.astype(float)
    else:
        raise ValueError(
            f"X_ff must be (T, n) or (R, T, n), got shape {X_ff.shape}"
        )

    W_raw = np.zeros((n, n), dtype=float)

    for (cause, effect) in edges:
        if cause < 0 or cause >= n or effect < 0 or effect >= n:
            continue
        if cause == effect:
            continue

        # OLS: effect[t] ~ cause[t - lag]
        x = X[lag:,  cause]    # shape (T - lag,)
        y = X[lag:,  effect]   # shape (T - lag,) -- note: effect[t]
        # Align: cause[t-lag] predicts effect[t]
        x = X[:-lag, cause]    # cause at t-lag
        y = X[lag:,  effect]   # effect at t

        var_x = float(np.var(x))
        if var_x < 1e-12:
            # Zero-variance cause cannot predict anything
            W_raw[effect, cause] = 0.0
            continue

        # OLS coefficient: beta = cov(x, y) / var(x)
        beta = float(np.cov(x, y)[0, 1] / var_x)
        W_raw[effect, cause] = abs(beta)

    # Normalise to [0, 1] with max = 1.0
    w_max = W_raw.max()
    if w_max > 0:
        W = W_raw / w_max
    else:
        # All weights are zero: fall back to binary topology
        W = np.zeros((n, n), dtype=float)
        for (cause, effect) in edges:
            if cause != effect:
                W[effect, cause] = 1.0

    return W


def compute_granger_W(
    X_ff            : np.ndarray,
    alpha           : float = 0.05,
    sparsity_target : float = 0.75,
    enforce_acyclic : bool  = True,
    lag             : int   = 1,
    verbose         : bool  = True
) -> Tuple[np.ndarray, List[int], Dict[str, Any]]:
    """
    Estimate full W matrix from data using Granger F-tests.

    This is USE CASE B: no topology documentation available.
    Uses F-test significance to identify edges, then OLS for weights.
    Used by synthetic.ipynb and as a fallback when documentation
    is unavailable.

    Source tag: FROM DATA (fault-free time series)

    Parameters
    ----------
    X_ff            : (R, T, n) fault-free time series
    alpha           : F-test significance threshold for edge inclusion
    sparsity_target : target sparsity (fraction of zero edges).
                      If too many edges pass F-test, raises threshold.
    enforce_acyclic : if True, remove edges that create cycles by
                      keeping only the strongest edge in each cycle.
    lag             : Granger lag order
    verbose         : if True, print progress

    Returns
    -------
    W          : (n, n) normalised weight matrix
    V_active   : list of variables with at least one edge
    gc_info    : dict with diagnostic information:
                   lag_order       : lag used
                   weight_threshold: final weight threshold applied
                   n_edges         : number of non-zero edges in W
                   alpha           : F-test alpha used
    """
    if X_ff.ndim == 3:
        R, T, n = X_ff.shape
        X = X_ff.reshape(R * T, n).astype(float)
    elif X_ff.ndim == 2:
        T, n = X_ff.shape
        X    = X_ff.astype(float)
        R    = 1
    else:
        raise ValueError(
            f"X_ff must be (T, n) or (R, T, n), got {X_ff.shape}"
        )

    if verbose:
        print(f"  Granger W estimation: n={n}, T={T}, R={R}, lag={lag}")

    from scipy import stats as sp_stats

    T_eff = X.shape[0]  # effective time steps after stacking

    # ── Step 1: F-test for each potential edge ────────────────────────
    F_matrix = np.zeros((n, n))   # F_matrix[effect, cause] = F-statistic
    P_matrix = np.ones((n, n))    # p-values

    for effect in range(n):
        y = X[lag:, effect]       # shape (T_eff - lag,)

        # Restricted model: y ~ 1 (intercept only)
        y_mean  = y.mean()
        ss_res  = float(np.sum((y - y_mean)**2))
        df_res  = len(y) - 1

        for cause in range(n):
            if cause == effect:
                continue

            x = X[:-lag, cause]   # shape (T_eff - lag,)

            var_x = float(np.var(x))
            if var_x < 1e-12:
                continue

            # Unrestricted model: y ~ x (OLS)
            beta    = float(np.cov(x, y)[0, 1] / var_x)
            y_hat   = x * beta + (y_mean - beta * x.mean())
            ss_unres = float(np.sum((y - y_hat)**2))
            df_unres = len(y) - 2

            if df_unres <= 0 or ss_unres <= 0:
                continue

            # F-statistic: improvement in fit from adding cause
            f_stat = ((ss_res - ss_unres) / 1) / (ss_unres / df_unres)
            f_stat = max(f_stat, 0.0)

            F_matrix[effect, cause] = f_stat
            P_matrix[effect, cause] = float(
                1.0 - sp_stats.f.cdf(f_stat, 1, df_unres)
            )

    # ── Step 2: Apply significance threshold ──────────────────────────
    W_raw = np.zeros((n, n), dtype=float)
    for effect in range(n):
        for cause in range(n):
            if cause == effect:
                continue
            if P_matrix[effect, cause] < alpha:
                # OLS weight for significant edges
                x     = X[:-lag, cause]
                y     = X[lag:,  effect]
                var_x = float(np.var(x))
                if var_x > 1e-12:
                    beta = float(np.cov(x, y)[0, 1] / var_x)
                    W_raw[effect, cause] = abs(beta)

    # ── Step 3: Apply sparsity target ─────────────────────────────────
    n_possible = n * (n - 1)
    n_target   = int(n_possible * (1.0 - sparsity_target))

    if (W_raw > 0).sum() > n_target and n_target > 0:
        # Keep only the top n_target edges by weight
        nonzero_weights = sorted(
            W_raw[W_raw > 0].tolist(), reverse=True
        )
        if len(nonzero_weights) > n_target:
            weight_threshold = nonzero_weights[n_target]
            W_raw[W_raw < weight_threshold] = 0.0
        else:
            weight_threshold = 0.0
    else:
        weight_threshold = 0.0

    # ── Step 4: Remove cycles (optional) ─────────────────────────────
    if enforce_acyclic:
        W_raw = _remove_cycles(W_raw, n)

    # ── Step 5: Normalise to [0, 1] ───────────────────────────────────
    w_max = W_raw.max()
    W     = (W_raw / w_max) if w_max > 0 else W_raw.copy()

    # ── Active variables: those with at least one edge ─────────────────
    V_active = [
        j for j in range(n)
        if (W[j, :].sum() > 0 or W[:, j].sum() > 0)
    ]
    if len(V_active) == 0:
        V_active = list(range(n))

    n_edges = int((W > 0).sum())

    if verbose:
        print(f"  Granger W: {n_edges} edges, "
              f"{len(V_active)} active variables")

    gc_info = {
        "lag_order"       : lag,
        "weight_threshold": weight_threshold,
        "n_edges"         : n_edges,
        "alpha"           : alpha
    }

    return W, V_active, gc_info


def _remove_cycles(W: np.ndarray, n: int) -> np.ndarray:
    """
    Remove cycles from W by iteratively removing the weakest edge
    in each detected cycle.

    Uses DFS-based cycle detection. Modifies W in place.

    Parameters
    ----------
    W : (n, n) weight matrix (modified in place)
    n : number of variables

    Returns
    -------
    W : (n, n) acyclic weight matrix
    """
    max_iterations = n * n
    iteration      = 0

    while iteration < max_iterations:
        cycle = _find_cycle(W, n)
        if cycle is None:
            break

        # Remove the weakest edge in the cycle
        min_weight = np.inf
        min_edge   = None
        for k in range(len(cycle) - 1):
            effect = cycle[k + 1]
            cause  = cycle[k]
            if W[effect, cause] < min_weight:
                min_weight = W[effect, cause]
                min_edge   = (effect, cause)

        if min_edge is not None:
            W[min_edge[0], min_edge[1]] = 0.0

        iteration += 1

    return W


def _find_cycle(W: np.ndarray, n: int) -> Optional[List[int]]:
    """
    Find a cycle in W using DFS. Returns cycle as list of nodes,
    or None if no cycle exists.
    """
    visited    = set()
    rec_stack  = set()
    parent     = {}

    def dfs(node):
        visited.add(node)
        rec_stack.add(node)
        for child in range(n):
            if W[child, node] > 0:   # edge node --> child
                if child not in visited:
                    parent[child] = node
                    result = dfs(child)
                    if result is not None:
                        return result
                elif child in rec_stack:
                    # Reconstruct cycle
                    cycle = [child, node]
                    curr  = node
                    while curr != child and curr in parent:
                        curr = parent[curr]
                        cycle.append(curr)
                    return cycle
        rec_stack.discard(node)
        return None

    for start in range(n):
        if start not in visited:
            result = dfs(start)
            if result is not None:
                return result

    return None


# =============================================================================
# SECTION 2: W Matrix Validation
# =============================================================================

def validate_W(
    W_estimated : np.ndarray,
    W_true      : np.ndarray,
    verbose     : bool = True
) -> Dict[str, float]:
    """
    Validate estimated W against ground truth W.

    Used in synthetic.ipynb where ground truth W is known exactly.
    Computes precision, recall, and F1 on the binary edge structure.

    Parameters
    ----------
    W_estimated : (n, n) estimated weight matrix
    W_true      : (n, n) ground truth weight matrix
    verbose     : if True, print validation summary

    Returns
    -------
    metrics : dict with keys:
                precision : TP / (TP + FP)
                recall    : TP / (TP + FN)
                f1        : 2 * P * R / (P + R)
                n_edges_estimated : number of edges in W_estimated
                n_edges_true      : number of edges in W_true
    """
    est_edges  = set(zip(*np.where(W_estimated > 0)))
    true_edges = set(zip(*np.where(W_true      > 0)))

    tp = len(est_edges & true_edges)
    fp = len(est_edges - true_edges)
    fn = len(true_edges - est_edges)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0.0)

    if verbose:
        print(f"\n  W Validation:")
        print(f"    Edges in W_estimated : {len(est_edges)}")
        print(f"    Edges in W_true      : {len(true_edges)}")
        print(f"    True positives       : {tp}")
        print(f"    False positives      : {fp}")
        print(f"    False negatives      : {fn}")
        print(f"    Precision            : {precision:.4f}")
        print(f"    Recall               : {recall:.4f}")
        print(f"    F1                   : {f1:.4f}")

    return {
        "precision"          : precision,
        "recall"             : recall,
        "f1"                 : f1,
        "n_edges_estimated"  : len(est_edges),
        "n_edges_true"       : len(true_edges)
    }


# =============================================================================
# SECTION 3: Minimum Connectivity Filter
# =============================================================================

def minimum_connectivity_filter(
    W       : np.ndarray,
    verbose : bool = True
) -> List[int]:
    """
    Return variables with at least one edge in W.

    Removes completely isolated variables (no parents and no children)
    from the active set. These variables cannot contribute to any
    causal cascade and would only add noise to inference.

    Parameters
    ----------
    W       : (n, n) weight matrix
    verbose : if True, print filter summary

    Returns
    -------
    V_active : list of variable indices with at least one edge
               If no variable has any edge, returns list(range(n)).
    """
    n        = W.shape[0]
    V_active = [
        j for j in range(n)
        if (W[j, :].sum() > 0 or W[:, j].sum() > 0)
    ]

    if len(V_active) == 0:
        if verbose:
            print("  WARNING: No connected variables found. "
                  "Using all variables.")
        V_active = list(range(n))

    if verbose:
        print(f"  Minimum connectivity filter: "
              f"{len(V_active)} / {n} variables active")

    return V_active


# =============================================================================
# Module load confirmation
# =============================================================================

if __name__ == "__main__":
    print("=" * 65)
    print("BSP Framework -- granger.py")
    print("=" * 65)
    print("\n  Section 1 -- W estimation:")
    print("    compute_granger_weights(X_ff, edges, lag=1)")
    print("      USE CASE A: fixed topology, OLS weights")
    print("      X_ff : (T, n) or (R, T, n)")
    print("      edges: list of (cause_idx, effect_idx) tuples")
    print("      -> (n, n) normalised W matrix")
    print()
    print("    compute_granger_W(X_ff, alpha, sparsity_target,")
    print("                      enforce_acyclic, lag, verbose)")
    print("      USE CASE B: data-driven structure + weights")
    print("      -> (W, V_active, gc_info)")
    print()
    print("  Section 2 -- Validation:")
    print("    validate_W(W_estimated, W_true, verbose)")
    print("      -> {precision, recall, f1, n_edges_*}")
    print()
    print("  Section 3 -- Connectivity filter:")
    print("    minimum_connectivity_filter(W, verbose)")
    print("      -> V_active list")
    print()
    print("  granger.py loaded successfully.")