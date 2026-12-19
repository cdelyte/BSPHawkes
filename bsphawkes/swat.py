"""Secure Water Treatment (SWaT): variables, plant graph, attack labels and data handling.

Data: SWaT.A1 (December 2015) release from iTrust, Singapore University of
Technology and Design: SWaT_Dataset_Normal_v1 and SWaT_Dataset_Attack_v0.
"""

import numpy as np
import pandas as pd

from .alarms import first_alarm_times

VAR_NAMES_LIST = [
    "FIT101", "LIT101", "MV101", "P101", "P102",
    "AIT201", "AIT202", "AIT203", "FIT201", "MV201", "P201", "P202", "P203", "P204", "P205", "P206",
    "DPIT301", "FIT301", "LIT301", "MV301", "MV302", "MV303", "MV304", "P301", "P302",
    "AIT401", "AIT402", "FIT401", "LIT401", "P401", "P402", "P403", "P404", "UV401",
    "AIT501", "AIT502", "AIT503", "AIT504", "FIT501", "FIT502", "FIT503", "FIT504",
    "P501", "P502", "PIT501", "PIT502", "PIT503",
    "FIT601", "P601", "P602", "P603",
]
N_VARS = len(VAR_NAMES_LIST)
VAR_NAMES = dict(enumerate(VAR_NAMES_LIST))
IDX = {v: i for i, v in enumerate(VAR_NAMES_LIST)}

_DESCRIPTIONS = {
    "FIT101": "flow into raw water tank", "LIT101": "raw water tank level",
    "MV101": "raw water tank inlet valve", "P101": "raw water pump", "P102": "raw water pump (standby)",
    "AIT201": "conductivity analyser", "AIT202": "pH analyser", "AIT203": "ORP analyser",
    "FIT201": "flow to chemical dosing", "MV201": "valve to UF feed tank",
    "P201": "NaCl dosing pump", "P202": "NaCl dosing pump (standby)", "P203": "HCl dosing pump",
    "P204": "HCl dosing pump (standby)", "P205": "NaOCl dosing pump", "P206": "NaOCl dosing pump (standby)",
    "DPIT301": "UF differential pressure", "FIT301": "UF inlet flow", "LIT301": "UF feed tank level",
    "MV301": "UF backwash valve", "MV302": "UF outlet valve to dechlorination",
    "MV303": "UF backwash drain valve", "MV304": "UF drain valve",
    "P301": "UF feed pump", "P302": "UF feed pump (standby)",
    "AIT401": "RO feed hardness analyser", "AIT402": "ORP analyser (NaHSO3 dosing)",
    "FIT401": "flow to UV dechlorinator", "LIT401": "RO feed tank level",
    "P401": "RO feed pump", "P402": "RO feed pump (standby)", "P403": "NaHSO3 dosing pump",
    "P404": "NaHSO3 dosing pump (standby)", "UV401": "UV dechlorinator",
    "AIT501": "RO feed pH analyser", "AIT502": "RO feed ORP analyser",
    "AIT503": "RO feed conductivity analyser", "AIT504": "RO permeate conductivity analyser",
    "FIT501": "RO membrane inlet flow", "FIT502": "RO permeate flow", "FIT503": "RO reject flow",
    "FIT504": "RO recirculation flow", "P501": "RO high-pressure pump", "P502": "RO high-pressure pump (standby)",
    "PIT501": "RO feed pressure", "PIT502": "RO permeate pressure", "PIT503": "RO reject pressure",
    "FIT601": "UF backwash flow", "P601": "RO permeate transfer pump", "P602": "UF backwash pump",
    "P603": "backwash pump (not in use)",
}
STAGE = {v: f"P{v[-3]}" for v in VAR_NAMES_LIST}
VAR_DESCRIPTIONS = {i: f"{v} (stage {STAGE[v]}, {_DESCRIPTIONS[v]})" for i, v in VAR_NAMES.items()}

DELTA_T = 1.0 / 60.0              # one sample per second, in minutes
THRESHOLD_PERCENTILE = 99.0       # per-variable alarm threshold on fault-free deviations
MIN_THRESHOLD = 0.1               # floor for nearly constant but non-constant variables
NORMAL_SKIP = 21_600              # start-up transient at the beginning of the normal log (6 h)
LOCAL_WINDOW = 1_800              # samples of preceding normal data for the local baseline
LOCAL_SIGMA_FRAC = 0.10           # local standard deviation floor, as a fraction of the global one
MAX_EPISODE_SAMPLES = 5_400       # attack blocks longer than this are labelling artefacts
FF_WINDOW = 1_800                 # fault-free window length, at least the longest attack
LEADS = (0, 30, 60, 120, 300)     # candidate window openings before the attack label (samples)

# Attack targets: Goh et al. (2016) attack list as tabulated by Shalyga et al. (2018).
# Attack 4 targets MV504, which is not in the released variable set.
ATTACK_TARGETS = {
    1: ["MV101"], 2: ["P102"], 3: ["LIT101"], 5: ["AIT202"], 6: ["LIT301"], 7: ["DPIT301"],
    8: ["FIT401"], 9: ["FIT401"], 10: ["MV304"], 11: ["MV303"], 12: ["LIT301"], 13: ["MV303"],
    14: ["AIT504"], 15: ["AIT504"], 16: ["MV101", "LIT101"], 17: ["UV401", "AIT502", "P501"],
    18: ["P602", "DPIT301", "MV302"], 19: ["P203", "P205"], 20: ["LIT401", "P401"],
    21: ["P101", "LIT301"], 22: ["P302", "LIT401"], 23: ["P302"], 24: ["P201", "P203", "P205"],
    25: ["LIT101", "P101", "MV201"], 26: ["LIT401"], 27: ["P101"], 28: ["P101", "P102"],
    29: ["LIT101"], 30: ["P501", "FIT502"], 31: ["AIT402", "AIT502"], 32: ["FIT401", "AIT502"],
    33: ["FIT401"], 34: ["LIT301"],
}
ATTACK_ORIGINS = {a: [IDX[v] for v in t] for a, t in ATTACK_TARGETS.items()}

# Plant graph, (cause, effect): PLC control reactions (Adepu and Mathur, 2016, Table I)
# and physical flow between stages (Mathur and Tippenhauer, 2016, Figure 1).
CONTROL_EDGES = [
    ("LIT101", "P101"), ("LIT101", "MV101"), ("LIT101", "P601"),
    ("FIT201", "P201"), ("FIT201", "P203"), ("FIT201", "P205"), ("AIT201", "P201"),
    ("AIT202", "P203"), ("AIT202", "P601"), ("AIT203", "P205"),
    ("LIT301", "P101"), ("LIT301", "MV201"), ("LIT301", "P201"), ("LIT301", "P203"),
    ("LIT301", "P205"), ("LIT301", "P301"), ("LIT301", "MV304"), ("LIT301", "P602"),
    ("DPIT301", "P301"), ("LIT401", "UV401"), ("LIT401", "P403"), ("LIT401", "P501"),
    ("LIT401", "P301"), ("AIT402", "P205"), ("AIT402", "P403"),
    ("FIT401", "P403"), ("FIT401", "UV401"), ("FIT401", "P501"),
    ("AIT503", "P201"), ("AIT504", "P201"),
]
FLOW_EDGES = [
    ("MV101", "LIT101"), ("P101", "FIT201"), ("P101", "LIT301"),
    ("P201", "AIT201"), ("P203", "AIT202"), ("P205", "AIT203"), ("MV201", "LIT301"),
    ("P301", "DPIT301"), ("P301", "LIT401"), ("P401", "FIT401"),
    ("P501", "PIT501"), ("P501", "AIT503"), ("P602", "FIT601"),
]
EDGES = [(IDX[c], IDX[e]) for c, e in CONTROL_EDGES + FLOW_EDGES]

# Graph completion rules, applied uniformly:
# standby units take the edges of their duty unit, and instruments on the
# documented flow path are linked to the equipment that drives them.
STANDBY = {"P102": "P101", "P202": "P201", "P204": "P203", "P206": "P205",
           "P302": "P301", "P402": "P401", "P404": "P403", "P502": "P501"}
INSTRUMENT_EDGES = [
    ("MV101", "FIT101"), ("FIT101", "LIT101"), ("P301", "FIT301"), ("FIT301", "DPIT301"),
    ("MV302", "LIT401"), ("P403", "AIT402"), ("P501", "FIT501"), ("P501", "FIT502"),
    ("P501", "FIT503"), ("P501", "PIT502"), ("P501", "PIT503"),
]


def _extended_edges():
    named = CONTROL_EDGES + FLOW_EDGES + INSTRUMENT_EDGES
    extra = []
    for standby, duty in STANDBY.items():
        extra += [(standby, e) for c, e in named if c == duty]
        extra += [(c, standby) for c, e in named if e == duty]
    return sorted({(IDX[c], IDX[e]) for c, e in named + extra if c != e})


EDGES_EXTENDED = _extended_edges()

# Disturbance descriptions for optional use in LLM prompts (withheld by default).
ATTACK_DESCRIPTIONS = {
    1: "valve manipulation affecting raw water tank inflow",
    2: "standby pump state manipulation in the intake stage",
    3: "raw water tank level sensor manipulation",
    5: "chemical dosing analyser manipulation",
    6: "UF feed tank level sensor manipulation",
    7: "differential pressure sensor manipulation across the UF unit",
    8: "flow sensor manipulation affecting dechlorination control",
    9: "flow sensor manipulation affecting dechlorination control",
    10: "valve manipulation in the UF drain process",
    11: "valve manipulation in the UF backwash drain process",
    12: "UF feed tank level sensor manipulation",
    13: "valve manipulation in the UF backwash drain process",
    14: "RO permeate analyser manipulation",
    15: "RO permeate analyser manipulation",
    23: "UF feed pump manipulation",
    26: "RO feed tank level sensor manipulation",
    27: "raw water pump manipulation",
    29: "raw water tank level sensor manipulation",
    33: "flow sensor manipulation affecting dechlorination control",
    34: "UF feed tank level sensor manipulation",
}

PLANT_DOCUMENTS = [
    "SWaT VARIABLES\n" + "\n".join(f"  {VAR_DESCRIPTIONS[i]}" for i in range(N_VARS)),
    """SWaT PROCESS FLOW
Raw water enters tank T101 (stage P1) and is pumped to chemical dosing (P2), where NaCl,
HCl and NaOCl are added. Water is stored in the UF feed tank T301 and passed through the
ultrafiltration unit (P3), then to the RO feed tank T401 and the UV dechlorinator with
NaHSO3 dosing (P4). Reverse osmosis (P5) produces permeate and reject streams. Stage P6
stores permeate and drives UF backwash.""",
    """SWaT CONTROL STRUCTURE
Each stage is run by its own PLC. Tank levels switch the upstream inlet valves and the
downstream pumps; dosing pumps follow the measured flow and water-quality analysers; the
UF unit backwashes on differential pressure. A deviation can start at a sensor, at an
actuator, or in the controller logic, and controllers move actuators in response to
sensor readings, so actuator changes may be either a cause or a response.""",
]


def load(path):
    """Load a SWaT sheet (xlsx or csv) with cleaned column names, labels and timestamps."""
    if str(path).endswith((".xlsx", ".xls")):
        df = pd.read_excel(path, sheet_name=0, header=1)
    else:
        df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]
    df["Normal/Attack"] = df["Normal/Attack"].astype(str).str.strip().replace({"A ttack": "Attack"})
    df["Timestamp"] = pd.to_datetime(df["Timestamp"].astype(str).str.strip(), format="%d/%m/%Y %I:%M:%S %p")
    return df


def baseline(X_normal):
    """Global mean, standard deviation and per-variable alarm thresholds."""
    mu = X_normal.mean(axis=0)
    sigma = X_normal.std(axis=0)
    sigma = np.where(sigma > 0, sigma, 1.0)
    thr = np.percentile(np.abs(X_normal - mu) / sigma, THRESHOLD_PERCENTILE, axis=0)
    constant = (X_normal == X_normal[0]).all(axis=0)
    thr = np.where(~constant & (thr < MIN_THRESHOLD), MIN_THRESHOLD, thr)
    return mu, sigma, thr


def local_baseline(X, normal_mask, start, mu, sigma, window=LOCAL_WINDOW):
    """Mean and standard deviation of the normal samples just before `start`.

    Corrects slow drift between recording sessions. The standard deviation is
    floored at a fraction of the global one; with too few normal samples the
    global baseline is returned.
    """
    lo = max(0, start - window)
    ref = X[lo:start][normal_mask[lo:start]]
    if len(ref) < 30:
        return mu, sigma
    floor = np.maximum(LOCAL_SIGMA_FRAC * sigma, 1e-6)
    return ref.mean(axis=0), np.maximum(ref.std(axis=0), floor)


def attack_episodes(labels):
    """(start, end) row ranges of contiguous attack blocks, excluding implausibly long ones."""
    is_attack = np.asarray(labels) == "Attack"
    edges = np.flatnonzero(np.diff(is_attack.astype(int))) + 1
    bounds = np.concatenate(([0], edges, [len(is_attack)]))
    blocks = [(int(s), int(e)) for s, e in zip(bounds[:-1], bounds[1:]) if is_attack[s]]
    return [(s, e) for s, e in blocks if e - s <= MAX_EPISODE_SAMPLES]


def episode_onsets(X, normal_mask, start, end, mu, sigma, thr, lead=0):
    """First alarm times of one incident, against a local baseline.

    The labelled attack block is [start, end). Attack labels can begin after the
    manipulation does, so the incident window may open `lead` samples before the
    label; the local baseline is taken from the normal data before the window.
    Returns onsets (n,) relative to the window start and the standardised window (T, n).
    """
    w0 = max(0, start - lead)
    m, s = local_baseline(X, normal_mask, w0, mu, sigma)
    Z = (X[w0:end] - m) / s
    return first_alarm_times(np.abs(Z), thr, DELTA_T), Z


def origin_lead_time(X, normal_mask, start, end, mu, sigma, thr, origin, max_lead=max(LEADS)):
    """Seconds between the attack label and the origin's first alarm (negative = before the label)."""
    onset, _ = episode_onsets(X, normal_mask, start, end, mu, sigma, thr, lead=max_lead)
    t = onset[origin] / DELTA_T
    return float(t - min(max_lead, start)) if np.isfinite(t) else np.nan


def fault_free_onsets(X_normal, mu, sigma, thr, window=FF_WINDOW):
    """First alarm times in consecutive fault-free windows, with the same baseline rule.

    X_normal should already exclude the start-up transient.
    """
    normal_mask = np.ones(len(X_normal), bool)
    out = []
    for s in range(LOCAL_WINDOW, len(X_normal) - window + 1, window):
        m, sd = local_baseline(X_normal, normal_mask, s, mu, sigma)
        out.append(first_alarm_times(np.abs((X_normal[s:s + window] - m) / sd), thr, DELTA_T))
    return np.stack(out)