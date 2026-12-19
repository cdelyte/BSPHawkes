"""Tennessee Eastman Process: variables, plant graph, fault labels and data loading.

Data: Rieth et al. (2017) simulation set (Harvard Dataverse, doi:10.7910/DVN/6C3JR1),
CSV export with columns faultNumber, simulationRun, sample, xmeas_1..41, xmv_1..11.
"""

import numpy as np
import pandas as pd

PROCESS_COLS = [f"xmeas_{i}" for i in range(1, 42)] + [f"xmv_{i}" for i in range(1, 12)]
N_VARS = len(PROCESS_COLS)
VAR_NAMES = dict(enumerate(PROCESS_COLS))
XMV_INDICES = tuple(range(41, 52))

SIGMA_THRESHOLD = 3.0
DELTA_T = 3.0              # minutes per sample
FAULT_ONSET_SAMPLE = 20    # faults are introduced at sample 20
N_RUNS_PER_FAULT = 50

_DESCRIPTIONS = [
    "A feed (stream 1)", "D feed (stream 2)", "E feed (stream 3)", "A and C feed (stream 4)",
    "recycle flow (stream 8)", "reactor feed rate (stream 6)", "reactor pressure", "reactor level",
    "reactor temperature", "purge rate (stream 9)", "product separator temperature",
    "product separator level", "product separator pressure", "product separator underflow (stream 10)",
    "stripper level", "stripper pressure", "stripper underflow (stream 11)", "stripper temperature",
    "stripper steam flow", "compressor work", "reactor cooling water outlet temperature",
    "separator cooling water outlet temperature",
    *[f"reactor feed component {c} (stream 6)" for c in "ABCDEF"],
    *[f"purge gas component {c} (stream 9)" for c in "ABCDEFGH"],
    *[f"product component {c} (stream 11)" for c in "DEFGH"],
    "D feed flow valve (stream 2)", "E feed flow valve (stream 3)", "A feed flow valve (stream 1)",
    "A and C feed flow valve (stream 4)", "compressor recycle valve", "purge valve (stream 9)",
    "separator pot liquid flow valve (stream 10)", "stripper liquid product flow valve (stream 11)",
    "stripper steam valve", "reactor cooling water flow valve", "condenser cooling water flow valve",
]
VAR_DESCRIPTIONS = {i: f"{VAR_NAMES[i]} ({d})" for i, d in enumerate(_DESCRIPTIONS)}

# Fault origins: first variable on the documented propagation path,
# Ou et al. (2026), J. Process Control 160:103674, Table 4.
TEST_FAULTS = {1: 0, 2: 6, 4: 20, 6: 43, 8: 3, 13: 6}
DEV_FAULTS = {5: 21, 7: 3, 10: 17, 11: 50, 12: 10, 14: 50}

# Downs and Vogel (1993) process disturbance definitions.
FAULT_DESCRIPTIONS = {
    1: "A/C feed ratio step, B composition constant (stream 4)",
    2: "B composition step, A/C ratio constant (stream 4)",
    4: "reactor cooling water inlet temperature step",
    5: "condenser cooling water inlet temperature step",
    6: "A feed loss (stream 1)",
    7: "C header pressure loss, reduced availability (stream 4)",
    8: "A, B, C feed composition random variation (stream 4)",
    10: "C feed temperature random variation (stream 4)",
    11: "reactor cooling water inlet temperature random variation",
    12: "condenser cooling water inlet temperature random variation",
    13: "reaction kinetics slow drift",
    14: "reactor cooling water valve sticking",
}

# CIPCaD-Bench topology (Menegozzo et al. 2022), (cause, effect) as 0-based indices.
CIPCAD_EDGES = [
    (3, 5), (3, 6), (0, 5), (4, 5), (5, 7), (5, 6), (6, 19), (6, 4),
    (8, 7), (20, 8), (50, 20), (7, 9), (9, 10), (10, 11), (11, 12), (21, 10),
    (51, 21), (11, 13), (13, 14), (14, 15), (14, 16), (15, 17), (18, 17), (49, 18),
    (45, 4), (46, 9), (41, 1), (42, 2), (43, 0), (44, 3), (47, 13), (48, 16),
]

# Plant structure documents for retrieval-augmented LLM queries. They describe
# units, streams and control loops only; no fault-specific propagation paths.
PLANT_DOCUMENTS = [
    "TEP VARIABLES\n" + "\n".join(f"  {VAR_DESCRIPTIONS[i]}" for i in range(N_VARS)),
    """TEP PROCESS FLOW
Gaseous feeds A, D and E (streams 1-3) and the A/C feed (stream 4) are mixed with
the compressor recycle (stream 8) to form the reactor feed (stream 6). The exothermic
reactor is cooled by a cooling water loop. Reactor effluent passes through the
condenser to the vapour-liquid separator. Separator vapour is recycled through the
compressor; part of it leaves as purge (stream 9). Separator liquid (stream 10) is
fed to the stripper, which uses steam and the stream 4 feed to strip remaining
reactants; the stripper bottoms are the product (stream 11). The recycle loop
couples the separator and stripper back to the reactor.""",
    """TEP CONTROL STRUCTURE
Each manipulated variable (xmv) acts on a measured flow, temperature or level:
  xmv_1 -> xmeas_2, xmv_2 -> xmeas_3, xmv_3 -> xmeas_1, xmv_4 -> xmeas_4,
  xmv_5 -> xmeas_5, xmv_6 -> xmeas_10, xmv_7 -> xmeas_14, xmv_8 -> xmeas_17,
  xmv_9 -> xmeas_19, xmv_10 -> xmeas_21, xmv_11 -> xmeas_22.
Controllers move valves in response to measured deviations, so in a closed loop a
valve can either cause a deviation (for example when it fails or sticks) or respond
to one. Composition analysers (xmeas_23 to xmeas_41) are sampled with a delay.""",
]


def _runs_by_id(df, n_runs, onset_sample):
    runs = {}
    for k, rid in enumerate(sorted(df["simulationRun"].unique())[:n_runs]):
        g = df[df["simulationRun"] == rid].sort_values("sample")
        runs[k] = g.loc[g["sample"] >= onset_sample, PROCESS_COLS].to_numpy(float)
    return runs


def load_fault_free(path):
    """Fault-free runs and baseline statistics.

    Returns X_ff_runs (R, T, n), mu (n,), sigma (n,).
    """
    df = pd.read_csv(path)
    mu = df[PROCESS_COLS].to_numpy(float).mean(axis=0)
    sigma = df[PROCESS_COLS].to_numpy(float).std(axis=0)
    sigma = np.where(sigma > 0, sigma, 1.0)
    runs = [g.sort_values("sample")[PROCESS_COLS].to_numpy(float)
            for _, g in df.groupby("simulationRun", sort=True)]
    T = min(r.shape[0] for r in runs)
    return np.stack([r[:T] for r in runs]), mu, sigma


def load_faulty(path, faults, n_runs=N_RUNS_PER_FAULT, onset_sample=FAULT_ONSET_SAMPLE,
                chunksize=500_000):
    """Faulty runs from the fault onset onward: {fault: {run: (T, n) array}}."""
    faults = set(faults)
    parts = [c[c["faultNumber"].isin(faults)] for c in pd.read_csv(path, chunksize=chunksize)]
    df = pd.concat(parts, ignore_index=True)
    return {fn: _runs_by_id(df[df["faultNumber"] == fn], n_runs, onset_sample) for fn in sorted(faults)}
