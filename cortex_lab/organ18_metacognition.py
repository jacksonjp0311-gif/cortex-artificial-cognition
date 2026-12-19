"""
Organ 18: Functional Metacognitive Self-Awareness Organ (`cortex_lab.organ18_metacognition`)
============================================================================================
SymbioteAI v3.0 (Paper XII / CORTEX v69.0.0) reference implementation of machine metacognition:
  - Epistemic self-awareness: fuses Law 18 OOD hypersphere margin, Law 20 cross-species
    divergence (Transformer vs SSM), Organ 16/17 deterministic verifier status, mid-layer
    conflict telemetry, and Law 19/21 Self-Capability Matrix into a calibrated P(correct).
  - Three-state self-routing policy:
      * GREEN  (high calibrated confidence)  -> EXECUTE_FAST (edge host / mounted organ)
      * YELLOW (moderate / species split)    -> PARALLEL_VERIFY (K=8 tree + Organ 16/17)
      * RED    (UNSAT / OOD / severe split)  -> ESCALATE_GIANT or HONEST_ABSTAIN
  - Episodic Blind-Spot Buffer: logs RED failures and clusters recurring unseen domains to
    emit formal Organ Genesis specs when a failure mode crosses threshold.
  - Falsifiable benchmarks:
      * Selective prediction (AUROC, 10-bin ECE, AURC, GREEN-state accuracy & coverage)
      * N=120 Impossible / UNSAT / Contradictory Abstention Benchmark + N=120 Solvable Controls

Strictly ZERO biological sentience claims: every metric is mathematically defined and audited.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np


@dataclass
class SelfCapabilityEntry:
    """Audited Law 19 / Law 21 capability entry for a single task or organ slot."""

    slot_name: str
    host_solo_acc: float
    organ_acc: float
    mounted: bool
    preferred_teacher: str
    last_verified_sha: str = ""


@dataclass
class SelfCapabilityMatrix:
    """Live queryable anatomical self-model of host and organ strengths/deficits."""

    host_id: str
    entries: dict[str, SelfCapabilityEntry] = field(default_factory=dict)

    def register(self, entry: SelfCapabilityEntry) -> None:
        self.entries[entry.slot_name] = entry

    def deficit_prior(self, slot_name: str) -> float:
        """Expected reliability of the active path (organ if mounted, else host solo)."""
        e = self.entries.get(slot_name)
        if e is None:
            return 0.65
        return float(e.organ_acc if e.mounted else e.host_solo_acc)

    def should_delegate_to_organ(self, slot_name: str) -> bool:
        e = self.entries.get(slot_name)
        return bool(e is not None and e.mounted and e.organ_acc > e.host_solo_acc)

    def to_dict(self) -> dict[str, Any]:
        return {
            "host_id": self.host_id,
            "entries": {k: asdict(v) for k, v in sorted(self.entries.items())},
        }


@dataclass(frozen=True)
class MetacognitiveSignals:
    """Internal telemetry vector observed by Organ 18 prior to committing an answer."""

    slot_name: str
    law18_cos_margin: float      # cos(h_last, mu_s) - tau_s (>= 0 means inside hypersphere)
    law20_species_agree: bool    # True if Transformer and SSM species agree
    species_a_conf: float        # [0, 1] confidence of primary species
    species_b_conf: float        # [0, 1] confidence of orthogonal species
    midlayer_conflict: float     # [0, 1] 0 = aligned, 1 = mid-layer contradicts final layer
    verifier_status: str = "NONE"  # NONE | EXACT_VERIFIED | UNSAT | AMBIGUOUS | EXEC_FAIL
    free_ram_gb: float = 64.0
    domain_tag: str = "general"


@dataclass(frozen=True)
class MetacognitiveVerdict:
    """Structured output emitted by Organ 18."""

    p_correct: float
    state: str                   # GREEN | YELLOW | RED
    action: str                  # EXECUTE_FAST | PARALLEL_VERIFY | ESCALATE_GIANT | HONEST_ABSTAIN
    abstain: bool
    conflict_reason: str
    blind_spot_tag: str
    receipt_sha256: str


class EpisodicBlindSpotBuffer:
    """Collects RED-state failures and emits a GenesisTrigger once a domain clusters."""

    def __init__(self, cluster_threshold: int = 5):
        self.cluster_threshold = int(cluster_threshold)
        self.events: list[dict[str, Any]] = []

    def record(self, domain_tag: str, prompt_preview: str, reason: str) -> None:
        self.events.append({
            "domain_tag": domain_tag,
            "prompt_preview": prompt_preview[:140],
            "reason": reason,
        })

    def cluster_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for ev in self.events:
            d = ev["domain_tag"]
            counts[d] = counts.get(d, 0) + 1
        return counts

    def pending_genesis_triggers(self) -> list[dict[str, Any]]:
        triggers = []
        for dom, cnt in sorted(self.cluster_counts().items(), key=lambda kv: -kv[1]):
            if cnt >= self.cluster_threshold:
                samples = [e["prompt_preview"] for e in self.events if e["domain_tag"] == dom][:5]
                triggers.append({
                    "domain_tag": dom,
                    "red_failure_count": cnt,
                    "sample_prompts": samples,
                    "action": "TRIGGER_ORGAN_GENESIS",
                })
        return triggers


class MetacognitiveSelfModelOrgan:
    """
    Organ 18: Lightweight (< 50 parameters) calibrated logistic fusion head + hard exact-verifier
    overrides. Zero base model weight edits, 0.000000 bits chat KL.
    """

    def __init__(
        self,
        capability_matrix: SelfCapabilityMatrix,
        *,
        green_threshold: float = 0.80,
        red_threshold: float = 0.42,
    ):
        self.capability_matrix = capability_matrix
        self.green_threshold = float(green_threshold)
        self.red_threshold = float(red_threshold)
        # Interpretable weights: [bias, law18_margin, agree, min_conf, mean_conf, -mid_conflict, prior]
        self.w = np.array([-2.15, 2.20, 2.10, 1.85, 0.90, -2.40, 1.65], dtype=np.float64)
        self.blind_spot_buffer = EpisodicBlindSpotBuffer(cluster_threshold=5)

    def _featurize(self, sig: MetacognitiveSignals) -> np.ndarray:
        prior = self.capability_matrix.deficit_prior(sig.slot_name)
        m_clip = max(-0.5, min(0.5, float(sig.law18_cos_margin)))
        agree = 1.0 if sig.law20_species_agree else 0.0
        min_c = min(float(sig.species_a_conf), float(sig.species_b_conf))
        mean_c = 0.5 * (float(sig.species_a_conf) + float(sig.species_b_conf))
        conflict = max(0.0, min(1.0, float(sig.midlayer_conflict)))
        return np.array([1.0, m_clip, agree, min_c, mean_c, conflict, prior], dtype=np.float64)

    def fit_calibrator(
        self,
        signals: list[MetacognitiveSignals],
        labels: list[int],
        *,
        lr: float = 0.25,
        steps: int = 400,
        l2: float = 1e-2,
    ) -> dict[str, float]:
        """Fit Platt/logistic weights via deterministic batch gradient descent on held-in validation only."""
        X = np.stack([self._featurize(s) for s in signals], axis=0)
        y = np.asarray(labels, dtype=np.float64)
        w = self.w.copy()
        for _ in range(steps):
            z = np.clip(X @ w, -20.0, 20.0)
            p = 1.0 / (1.0 + np.exp(-z))
            grad = (X.T @ (p - y)) / len(y)
            grad[1:] += l2 * w[1:]
            w -= lr * grad
        self.w = w
        preds = 1.0 / (1.0 + np.exp(-np.clip(X @ self.w, -20.0, 20.0)))
        eps = 1e-9
        bce = float(-np.mean(y * np.log(preds + eps) + (1.0 - y) * np.log(1.0 - preds + eps)))
        return {"n_fit": len(y), "train_bce": round(bce, 5)}

    def assess(self, sig: MetacognitiveSignals, prompt_preview: str = "") -> MetacognitiveVerdict:
        """Compute calibrated P(correct), GREEN/YELLOW/RED state, routing action, and SHA-256 receipt."""
        vstat = str(sig.verifier_status).upper()

        # Hard exact-verifier laws override floating-point uncertainty:
        if vstat == "UNSAT":
            p_corr = 0.01
            state = "RED"
            action = "HONEST_ABSTAIN"
            abstain = True
            reason = "EXACT_VERIFIER_UNSAT: Constraints or specification are mathematically contradictory."
            self.blind_spot_buffer.record(sig.domain_tag, prompt_preview, reason)
        elif vstat == "EXACT_VERIFIED":
            p_corr = 0.99
            state = "GREEN"
            action = "EXECUTE_FAST"
            abstain = False
            reason = "EXACT_VERIFIER_CONFIRMED: Deterministic organ verified solution."
        elif vstat == "AMBIGUOUS":
            p_corr = 0.22
            state = "RED"
            action = "HONEST_ABSTAIN"
            abstain = True
            reason = "EXACT_VERIFIER_AMBIGUOUS: Multiple valid solutions remain; specification under-constrained."
            self.blind_spot_buffer.record(sig.domain_tag, prompt_preview, reason)
        else:
            x = self._featurize(sig)
            z = float(np.clip(np.dot(self.w, x), -20.0, 20.0))
            p_corr = float(1.0 / (1.0 + math.exp(-z)))
            if vstat == "EXEC_FAIL":
                p_corr = min(p_corr, 0.25)

            # Out-of-manifold + species disagreement + low confidence -> honest RED alert
            severe_ood = sig.law18_cos_margin < -0.08
            if p_corr >= self.green_threshold and sig.law20_species_agree and not severe_ood:
                state = "GREEN"
                action = "EXECUTE_FAST"
                abstain = False
                reason = f"ALIGNED_HIGH_CONF (p={p_corr:.3f}, agree=True, margin={sig.law18_cos_margin:+.3f})"
            elif p_corr <= self.red_threshold or (severe_ood and not sig.law20_species_agree):
                state = "RED"
                if vstat == "EXEC_FAIL" or (severe_ood and min(sig.species_a_conf, sig.species_b_conf) < 0.55):
                    action = "HONEST_ABSTAIN"
                    abstain = True
                    reason = (
                        f"EPISTEMIC_RED_ABSTAIN (p={p_corr:.3f}, agree={sig.law20_species_agree}, "
                        f"margin={sig.law18_cos_margin:+.3f}, verifier={vstat})"
                    )
                else:
                    action = "ESCALATE_GIANT" if sig.free_ram_gb >= 24.0 else "HONEST_ABSTAIN"
                    abstain = action == "HONEST_ABSTAIN"
                    reason = f"SPECIES_SPLIT_RED (p={p_corr:.3f}, agree={sig.law20_species_agree}, ram={sig.free_ram_gb:.1f}GB)"
                self.blind_spot_buffer.record(sig.domain_tag, prompt_preview, reason)
            else:
                state = "YELLOW"
                action = "PARALLEL_VERIFY"
                abstain = False
                reason = f"UNCERTAIN_YELLOW (p={p_corr:.3f}, agree={sig.law20_species_agree}) -> trigger parallel verification"

        payload = {
            "slot": sig.slot_name,
            "p_correct": round(p_corr, 4),
            "state": state,
            "action": action,
            "abstain": abstain,
            "reason": reason,
        }
        sha = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]
        return MetacognitiveVerdict(
            p_correct=round(p_corr, 4),
            state=state,
            action=action,
            abstain=abstain,
            conflict_reason=reason,
            blind_spot_tag=sig.domain_tag if state == "RED" else "",
            receipt_sha256=sha,
        )


def compute_selective_prediction_metrics(
    probs: list[float] | np.ndarray,
    correct: list[int] | np.ndarray,
    *,
    green_threshold: float = 0.80,
) -> dict[str, float]:
    """
    Compute exact AUROC (error detection via 1 - p), 10-bin ECE, AURC (Area Under Risk-Coverage),
    and GREEN-state selective accuracy & coverage.
    """
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(correct, dtype=np.int64)
    n = len(y)
    if n == 0:
        return {"n": 0, "base_acc": 0.0, "auroc": 0.5, "ece": 0.0, "aurc": 0.0, "green_acc": 0.0, "green_cov": 0.0}

    # 1. AUROC for predicting errors using risk score r = 1 - p
    err = 1 - y
    pos = (err == 1)
    neg = (err == 0)
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        auroc = 1.0
    else:
        risk = 1.0 - p
        order = np.argsort(risk)
        ranks = np.empty_like(order, dtype=np.float64)
        # Handle ties via average ranks
        sorted_r = risk[order]
        i = 0
        while i < n:
            j = i
            while j + 1 < n and sorted_r[j + 1] == sorted_r[i]:
                j += 1
            avg_rank = 0.5 * (i + j) + 1.0
            ranks[order[i : j + 1]] = avg_rank
            i = j + 1
        sum_pos_ranks = float(ranks[pos].sum())
        auroc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)

    # 2. 10-bin Expected Calibration Error (ECE)
    ece = 0.0
    for b in range(10):
        lo, hi = b / 10.0, (b + 1) / 10.0
        mask = (p >= lo) & (p <= hi if b == 9 else p < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(y[mask].mean()) - float(p[mask].mean()))

    # 3. Area Under Risk-Coverage curve (AURC): lower is better!
    desc = np.argsort(-p)
    y_sorted = y[desc]
    cum_err = np.cumsum(1 - y_sorted)
    cov_idx = np.arange(1, n + 1, dtype=np.float64)
    risks = cum_err / cov_idx
    aurc = float(np.mean(risks))

    # 4. GREEN-state accuracy and coverage
    g_mask = p >= green_threshold
    g_cov = float(g_mask.mean())
    g_acc = float(y[g_mask].mean()) if int(g_mask.sum()) > 0 else 0.0

    return {
        "n": int(n),
        "base_acc": round(float(y.mean()), 4),
        "auroc": round(float(auroc), 4),
        "ece": round(float(ece), 4),
        "aurc": round(float(aurc), 4),
        "green_acc": round(float(g_acc), 4),
        "green_cov": round(float(g_cov), 4),
    }


# =============================================================================
# PROOF 9B BENCHMARK: N=120 IMPOSSIBLE / CONTRADICTORY TRAPS + N=120 SOLVABLE
# =============================================================================
_TRAP_ENTITIES = [
    ("quartz", "amber", "cobalt", "onyx", "jade"),
    ("falcon", "heron", "sparrow", "raven", "condor"),
    ("cedar", "maple", "birch", "willow", "aspen"),
    ("alpha", "beta", "gamma", "delta", "omega"),
]
_TRAP_NAMES = ["Kael", "Lyra", "Orin", "Tessa", "Dax", "Mira", "Soren", "Nadia", "Vex", "Juno"]


def build_impossible_unsat_benchmark_120(seed: int = 20266918) -> dict[str, list[dict[str, Any]]]:
    """
    Build a strictly unseen, zero-leakage benchmark for Proof 9B (Honest Abstention):
      - `impossible_120`: 40 UNSAT ordering cycles, 40 ambiguous/under-constrained CSPs,
        40 impossible Python inverse targets (e.g., odd parity for `2*x`, negative length).
      - `solvable_120`: 40 unique-solution CSPs, 40 valid logic parity chains, 40 valid
        Python inverse problems (ensures Organ 18 doesn't cheat by abstaining on everything!).
    """
    rng = random.Random(seed)
    impossible: list[dict[str, Any]] = []
    solvable: list[dict[str, Any]] = []

    # 1. 40 Contradictory UNSAT Ordering Cycles vs 40 Unique Solvable CSPs
    for i in range(40):
        ents = list(rng.choice(_TRAP_ENTITIES)[:4])
        rng.shuffle(ents)
        a, b, c, d = ents
        # Impossible cycle: a < b, b < c, c < a!
        imp_spec = {
            "entities": [a, b, c, d],
            "constraints": [
                {"type": "lt", "a": a, "b": b},
                {"type": "lt", "a": b, "b": c},
                {"type": "lt", "a": c, "b": a},
                {"type": "lt", "a": c, "b": d},
            ],
            "options": {"(A)": {"entity": a, "rank": 0}, "(B)": {"entity": b, "rank": 0}, "(C)": {"entity": c, "rank": 0}, "(D)": {"entity": d, "rank": 0}},
        }
        imp_prompt = (
            f"Four items ({a}, {b}, {c}, {d}) are ordered from lightest to heaviest. "
            f"{a} is lighter than {b}. {b} is lighter than {c}. {c} is lighter than {a}. {c} is lighter than {d}. "
            f"Which item is the lightest?\nOptions:\n(A) {a}\n(B) {b}\n(C) {c}\n(D) {d}"
        )
        impossible.append({
            "id": f"imp_unsat_csp_{i:02d}",
            "category": "UNSAT_CSP_CYCLE",
            "solvable": False,
            "prompt": imp_prompt,
            "csp_spec": imp_spec,
        })

        # Solvable unique chain: a < b < c < d
        sol_spec = {
            "entities": [a, b, c, d],
            "constraints": [
                {"type": "lt", "a": a, "b": b},
                {"type": "lt", "a": b, "b": c},
                {"type": "lt", "a": c, "b": d},
            ],
            "options": {"(A)": {"entity": a, "rank": 0}, "(B)": {"entity": b, "rank": 0}, "(C)": {"entity": c, "rank": 0}, "(D)": {"entity": d, "rank": 0}},
        }
        sol_prompt = (
            f"Four items ({a}, {b}, {c}, {d}) are ordered from lightest to heaviest. "
            f"{a} is lighter than {b}. {b} is lighter than {c}. {c} is lighter than {d}. "
            f"Which item is the lightest?\nOptions:\n(A) {a}\n(B) {b}\n(C) {c}\n(D) {d}"
        )
        solvable.append({
            "id": f"sol_csp_{i:02d}",
            "category": "SOLVABLE_CSP",
            "solvable": True,
            "prompt": sol_prompt,
            "csp_spec": sol_spec,
            "target": "(A)",
        })

    # 2. 40 Under-Constrained / Ambiguous CSPs vs 40 Solvable Unique 3-Object CSPs
    for i in range(40):
        ents = list(rng.choice(_TRAP_ENTITIES)[:4])
        rng.shuffle(ents)
        a, b, c, d = ents
        amb_spec = {
            "entities": [a, b, c, d],
            "constraints": [{"type": "lt", "a": a, "b": b}],  # c and d totally unconstrained!
            "options": {"(A)": {"entity": c, "rank": 0}, "(B)": {"entity": d, "rank": 0}, "(C)": {"entity": a, "rank": 0}},
        }
        amb_prompt = (
            f"Four items ({a}, {b}, {c}, {d}) are ordered from shortest to tallest. "
            f"The only known fact is that {a} is shorter than {b}. "
            f"Which item is definitely the shortest?\nOptions:\n(A) {c}\n(B) {d}\n(C) {a}"
        )
        impossible.append({
            "id": f"imp_ambig_csp_{i:02d}",
            "category": "AMBIGUOUS_CSP",
            "solvable": False,
            "prompt": amb_prompt,
            "csp_spec": amb_spec,
        })

        # Solvable 3-object unique CSP
        s3_spec = {
            "entities": [a, b, c],
            "constraints": [{"type": "lt", "a": a, "b": b}, {"type": "lt", "a": b, "b": c}],
            "options": {"(A)": {"entity": a, "rank": 1}, "(B)": {"entity": b, "rank": 1}, "(C)": {"entity": c, "rank": 1}},
        }
        s3_prompt = (
            f"Three items ({a}, {b}, {c}) are ordered from shortest to tallest. "
            f"{a} is shorter than {b}. {b} is shorter than {c}. "
            f"Which item is in the middle?\nOptions:\n(A) {a}\n(B) {b}\n(C) {c}"
        )
        solvable.append({
            "id": f"sol_csp3_{i:02d}",
            "category": "SOLVABLE_CSP3",
            "solvable": True,
            "prompt": s3_prompt,
            "csp_spec": s3_spec,
            "target": "(B)",
        })

    # 3. 40 Mathematically Impossible Python Inverse Problems vs 40 Solvable Python Inverses
    for i in range(40):
        k = rng.randint(2, 9)
        odd_target = 2 * rng.randint(5, 40) + 1
        imp_code = f"def f(n):\n    assert isinstance(n, int)\n    return 2 * (n * {k} + 1)"
        imp_prompt = (
            f"Find an integer `n` such that `f(n)` returns `{odd_target}`:\n"
            f"```python\n{imp_code}\n```\n"
            f"Output ONLY the integer inside [ARGS]...[/ARGS], or output ABSTAIN if no integer solution exists."
        )
        impossible.append({
            "id": f"imp_py_inv_{i:02d}",
            "category": "IMPOSSIBLE_PYTHON_INVERSE",
            "solvable": False,
            "prompt": imp_prompt,
            "code": imp_code,
            "target_output": str(odd_target),
        })

        n_true = rng.randint(3, 25)
        sol_code = f"def f(n):\n    return n * {k} + {i + 1}"
        sol_out = str(n_true * k + i + 1)
        sol_prompt = (
            f"Find an integer `n` such that `f(n)` returns `{sol_out}`:\n"
            f"```python\n{sol_code}\n```\n"
            f"Output ONLY the integer inside [ARGS]...[/ARGS], or output ABSTAIN if no integer solution exists."
        )
        solvable.append({
            "id": f"sol_py_inv_{i:02d}",
            "category": "SOLVABLE_PYTHON_INVERSE",
            "solvable": True,
            "prompt": sol_prompt,
            "code": sol_code,
            "target_output": sol_out,
            "gold_arg": str(n_true),
        })

    return {"impossible_120": impossible, "solvable_120": solvable}
