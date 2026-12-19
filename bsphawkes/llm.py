"""LLM-augmented origin ranking on top of BSP.

An LLM receives the alarming variables of one incident, their onset order and,
optionally, plant structure documents, and returns for every candidate a
confidence that it is a downstream consequence rather than the origin
(gamma in [0, 1]). Four combinations with BSP are provided:

    rerank_credible_set : BSP credible set re-ranked by P(j) * (1 - gamma_j)
    prefilter           : drop candidates with gamma above the median, then BSP
    agreement           : P(j) * (1 - gamma_j) over all candidates
    llm_only            : rank by 1 - gamma_j

Responses are cached on disk, keyed by model and prompt, so runs are
reproducible and repeated draws are explicit. The API key is read from the
ANTHROPIC_API_KEY environment variable.
"""

import hashlib
import json
import os
import time

import numpy as np

DEFAULT_MODEL = os.environ.get("BSP_LLM_MODEL", "claude-opus-4-8")
GAMMA_FLOOR = 0.01

SYSTEM_PROMPT = """You are a process engineer performing fault localisation in the {dataset}.
You are given the variables that raised alarms during one incident and the time at which
each first alarmed. Decide, for every listed variable, how likely it is to be a DOWNSTREAM
CONSEQUENCE of the fault rather than its ORIGIN.

Rules:
1. Reason from process physics, the alarm order{doc_rule}.
2. Do not rely on remembered benchmark answers or published fault labels.
3. Give every listed variable a downstream_confidence between 0 and 1
   (0 = most likely the origin, 1 = certainly downstream).
4. Respond with a single JSON object and nothing else:
{{"variables": [{{"index": <int>, "downstream_confidence": <float>}}, ...],
  "most_likely_origin": <int>}}"""


def _client():
    import anthropic
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise RuntimeError("Set ANTHROPIC_API_KEY in the environment or a .env file.")
    return anthropic.Anthropic(api_key=key)


def build_prompts(candidates, onset, var_descriptions, dataset_name,
                  plant_documents=None, fault_description=None):
    """System and user prompts for one incident."""
    doc_rule = " and the plant documents provided" if plant_documents else ""
    system = SYSTEM_PROMPT.format(dataset=dataset_name, doc_rule=doc_rule)
    lines = []
    if fault_description:
        lines.append(f"DISTURBANCE: {fault_description}\n")
    lines.append(f"ALARMING VARIABLES ({len(candidates)}), grouped by first alarm time "
                 "(minutes after the start of the incident window):")
    for t in sorted({float(onset[j]) for j in candidates}):
        group = sorted(j for j in candidates if float(onset[j]) == t)
        lines.append(f"  t = {t:g} min: " + "; ".join(f"[{j}] {var_descriptions[j]}" for j in group))
    if plant_documents:
        lines.append("\nPLANT DOCUMENTS:")
        lines.extend(f"--- document {k + 1} ---\n{doc}" for k, doc in enumerate(plant_documents))
    lines.append("\nReturn the JSON object.")
    return system, "\n".join(lines)


def parse_response(text, candidates):
    """Downstream confidence per candidate; unparsed candidates get 0."""
    gamma = {j: 0.0 for j in candidates}
    start, end = text.find("{"), text.rfind("}") + 1
    if start < 0 or end <= start:
        return gamma, False
    try:
        obj = json.loads(text[start:end])
    except json.JSONDecodeError:
        return gamma, False
    for item in obj.get("variables", []):
        try:
            j = int(item["index"])
            g = float(item["downstream_confidence"])
        except (KeyError, TypeError, ValueError):
            continue
        if j in gamma:
            gamma[j] = float(np.clip(g, 0.0, 1.0))
    return gamma, True


class LLMScorer:
    """Queries an LLM for downstream confidences, with an on-disk cache.

    Parameters
    ----------
    var_descriptions : {index: text} shown to the LLM for each variable.
    dataset_name : plant name used in the system prompt.
    cache_dir : directory for cached responses.
    model, max_tokens, retries, retry_delay : API settings.
    """

    def __init__(self, var_descriptions, dataset_name, cache_dir, model=DEFAULT_MODEL,
                 max_tokens=4000, retries=3, retry_delay=5.0):
        self.var_descriptions = var_descriptions
        self.dataset_name = dataset_name
        self.cache_dir = cache_dir
        self.model = model
        self.max_tokens = max_tokens
        self.retries = retries
        self.retry_delay = retry_delay
        self._api = None
        os.makedirs(cache_dir, exist_ok=True)

    def _cache_path(self, system, user, draw):
        key = hashlib.sha256(f"{self.model}\n{draw}\n{system}\n{user}".encode()).hexdigest()[:24]
        return os.path.join(self.cache_dir, f"{key}.json")

    def _call(self, system, user):
        if self._api is None:
            self._api = _client()
        for attempt in range(self.retries):
            try:
                resp = self._api.messages.create(
                    model=self.model, max_tokens=self.max_tokens, system=system,
                    messages=[{"role": "user", "content": user}])
                text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
                return text, getattr(resp, "stop_reason", None)
            except Exception as err:
                if attempt == self.retries - 1:
                    raise
                print(f"LLM call failed ({err}); retrying in {self.retry_delay:.0f}s")
                time.sleep(self.retry_delay)

    def downstream_confidence(self, candidates, onset, plant_documents=None,
                              fault_description=None, draw=0):
        """{index: gamma} for the candidates of one incident."""
        candidates = sorted(int(j) for j in candidates)
        system, user = build_prompts(candidates, onset, self.var_descriptions, self.dataset_name,
                                     plant_documents, fault_description)
        path = self._cache_path(system, user, draw)
        if os.path.exists(path):
            with open(path) as f:
                record = json.load(f)
        else:
            text, stop = self._call(system, user)
            record = dict(model=self.model, draw=draw, stop_reason=stop, response=text)
            with open(path, "w") as f:
                json.dump(record, f)
        gamma, ok = parse_response(record["response"], candidates)
        if not ok:
            print(f"Unparsed LLM response cached at {path}")
        return gamma


def gamma_vector(gamma, n):
    """Dense (n,) array from a {index: gamma} dict (0 for missing)."""
    g = np.zeros(n)
    for j, v in gamma.items():
        g[j] = v
    return g


def _tiered(primary, key_primary, key_rest):
    """Single score with every `primary` variable ranked above the rest."""
    out = np.where(primary, key_primary, key_rest)
    fin_p = key_primary[primary & np.isfinite(key_primary)]
    fin_r = key_rest[~primary & np.isfinite(key_rest)]
    if len(fin_p) and len(fin_r):
        out = np.where(primary, key_primary - fin_p.min() + fin_r.max() + 1.0, key_rest)
    return out


def rerank_credible_set(score, gamma, tau, level):
    """BSP credible set re-ranked by P(j) * (1 - gamma_j); the rest keep BSP order."""
    from .bsp import credible_set
    members = np.zeros(len(score), bool)
    members[credible_set(score, tau, level)] = True
    adjusted = score / tau + np.log(np.maximum(1.0 - gamma, GAMMA_FLOOR))
    return _tiered(members, adjusted, score)


def prefilter(score, gamma):
    """Remove candidates whose gamma exceeds the median, then rank by BSP."""
    cand = np.isfinite(score)
    if not cand.any():
        return score
    keep = cand & (gamma <= np.median(gamma[cand]))
    if not keep.any():
        keep = cand
    return np.where(keep, score, -np.inf)


def agreement(score, gamma, tau):
    """Posterior P(j) * (1 - gamma_j) over all candidates."""
    return np.where(np.isfinite(score),
                    score / tau + np.log(np.maximum(1.0 - gamma, GAMMA_FLOOR)), -np.inf)


def llm_only(score, gamma):
    """Rank candidates by 1 - gamma alone."""
    return np.where(np.isfinite(score), 1.0 - gamma, -np.inf)
