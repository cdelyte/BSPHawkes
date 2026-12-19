# =============================================================================
# config.py
# BSP Framework -- Global Configuration
# =============================================================================
# This script contains the six global parameters shared across all
# BSP experiments (synthetic, TEP, SWaT).
#
# DESIGN PRINCIPLE:
#   Only parameters that are genuinely dataset-agnostic belong here.
#   Dataset-specific parameters (sigma threshold, delta_t, fault subset,
#   episode list, etc.) are defined locally in each dataset notebook.
#   This keeps config.py minimal and prevents cross-dataset contamination.
#
# ALL SIX PARAMETERS ARE EITHER:
#   EXTERNAL    : justified by published literature
#   DESIGN CHOICE: justified by BSP mathematical framework
#
# IMPORTED BY:
#   hawkes.py, shrink.py, metrics.py
#   synthetic.ipynb, tep.ipynb, swat.ipynb
# =============================================================================

# ── Gibbs MAP Inference ───────────────────────────────────────────────────────

GIBBS_ITERATIONS = 100
# Source: DESIGN CHOICE (validated empirically per dataset)
# Justification: Convergence diagnostics in each dataset notebook
# confirm that the Gibbs log-posterior stabilises well before
# iteration 100. The burn-in period discards the first 20 iterations
# to allow the chain to reach the stationary distribution.
# Validated by plot_convergence() in Section 7 of hawkes.py.

GIBBS_BURNIN = 20
# Source: DESIGN CHOICE
# Justification: 20% of GIBBS_ITERATIONS as burn-in is standard
# practice for Gibbs samplers with informative warm-starts (here
# provided by Phase 1 MLE initialisation). Convergence diagnostics
# confirm the chain has stabilised by iteration 20 across all datasets.

# ── Evaluation Metrics ────────────────────────────────────────────────────────

HR_K_VALUES = [1, 2, 3, 4, 5]
# Source: EXTERNAL (standard in fault localisation literature)
# Justification: HR@1 through HR@5 are the standard evaluation
# thresholds used in MHP-RCA (Wang et al. 2023) and related work.
# Including all five values enables direct comparison with baselines.

TOP_K_SHORTLIST = 3
# Source: DESIGN CHOICE
# Justification: The BSP output is a ranked shortlist of at most
# TOP_K_SHORTLIST variables for human expert inspection. Three
# variables is a practical upper bound for real-time industrial
# fault response where operator attention is limited.

# ── Hawkes Kernel Decay Bounds ────────────────────────────────────────────────

KERNEL_DECAY_EPSILON = 0.01
# Source: DESIGN CHOICE
# Justification: The exponential kernel exp(-beta * dt) must decay
# to at most epsilon = 0.01 at the 95th percentile inter-event time.
# Events separated by more than this distance are treated as causally
# unrelated. epsilon = 0.01 corresponds to 99% kernel decay at the
# longest plausible causal lag.

KERNEL_DECAY_DELTA = 0.10
# Source: DESIGN CHOICE
# Justification: The kernel must retain at least delta = 0.10 at the
# 5th percentile inter-event time. Events as close as the shortest
# observed causal lag should still show meaningful excitation.
# delta = 0.10 means at least 10% kernel weight at the shortest lag.

# ── Structural Source-Node Discount ──────────────────────────────────────────

SOURCE_NODE_RHO_DISCOUNT = 0.3
# Source: DESIGN CHOICE
# Justification: any variable with zero incoming edges in the
# structural graph (Pa[j] = []) mathematically CANNOT have any of
# its intensity explained by an active parent, so rho_j = 1.0 for
# such variables regardless of whether they are a genuine causal
# origin. This is a structural guarantee, not evidence. Discounting
# rho_j's contribution for these variables (rather than excluding
# them entirely, since a true root cause can legitimately be a
# source node) requires them to earn rank primarily through
# pi_tilde rather than an automatic perfect spontaneity score.
# 0.3 retains partial credit while removing the automatic advantage.

ALARM_REARM_FRACTION = 0.8
# Source: DESIGN CHOICE
# Justification: de-alarm/re-alarm hysteresis. After an alarm fires at
# a crossing of SIGMA_THRESHOLD, the variable re-arms only once its
# deviation falls back below ALARM_REARM_FRACTION * SIGMA_THRESHOLD.
# The 20% hysteresis band prevents chattering (rapid re-alarm cycles
# from a signal oscillating at the threshold), following standard
# alarm-management deadband practice. First-crossing times are
# unaffected, so first-alarm baselines are identical by construction.