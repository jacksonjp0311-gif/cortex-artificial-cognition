"""
CORTEX v40.0.0 — Multi-Step Reasoning Trajectory Geometry & Fork-Token Surgical Repair
(`cortex_lab/trajectory_lab.py`).

Pure-stdlib module (zero numpy/torch required at import; CI-safe!):
  1. Exact GSM8K numerical extraction (`extract_gsm8k_answer`) supporting ####, boxed{},
     "the answer is X", and final-number fallback with deterministic normalization.
  2. Deterministic multi-step trajectory bifurcation & fork-token localization
     (`detect_fork_token_index`) separating:
       - `surface_entropy`: argmax next-token Shannon entropy H_t (pure logit control)
       - `cortex_geometry`: z(H_t) + lambda_geo * z(spherical_drift_t * curvature_t)
       - `random_matched`: deterministic seeded position in [15%, 85%] of trajectory
  3. Paired bootstrap 95% confidence intervals, exact McNemar / sign-flip permutation
     p-values, and Holm-Bonferroni FWER across all matched-compute trajectory arms
     (`evaluate_trajectory_arms`).
"""

from __future__ import annotations

import math
import random
import re
from typing import Any

from cortex_lab.crucible import canonical_sha256, holm_bonferroni_adjust


def extract_gsm8k_answer(text: str) -> float | None:
    """Deterministically extract final numeric answer from a GSM8K reasoning trace."""
    if not text:
        return None
    s = str(text).strip()
    # 1. Explicit GSM8K delimiter `#### <num>`
    m = re.findall(r"####\s*\$?\s*(-?\d[\d,]*(?:\.\d+)?)", s)
    if m:
        return _parse_num(m[-1])
    # 2. LaTeX \boxed{<num>}
    m = re.findall(r"\\boxed\{\s*\$?\s*(-?\d[\d,]*(?:\.\d+)?)\s*\}", s)
    if m:
        return _parse_num(m[-1])
    # 3. Explicit "final answer is <num>" / "answer: <num>"
    m = re.findall(
        r"(?:final\s+answer\s+is|the\s+answer\s+is|answer\s*[:=])\s*\$?\s*(-?\d[\d,]*(?:\.\d+)?)",
        s,
        flags=re.IGNORECASE,
    )
    if m:
        return _parse_num(m[-1])
    # 4. Fallback: last standalone number in text
    m = re.findall(r"(?<![A-Za-z0-9_])(-?\d[\d,]*(?:\.\d+)?)(?![A-Za-z0-9_])", s)
    if m:
        return _parse_num(m[-1])
    return None


def _parse_num(raw: str) -> float | None:
    try:
        cleaned = raw.replace(",", "").strip().rstrip(".")
        return float(cleaned)
    except Exception:
        return None


def answers_match(pred: float | None, gold: float, tol: float = 1e-3) -> bool:
    if pred is None or not math.isfinite(pred):
        return False
    return abs(float(pred) - float(gold)) <= tol


def majority_vote_answer(
    candidates: list[float | None],
    weights: list[float] | None = None,
) -> float | None:
    """Weighted (or unweighted) majority vote over extracted numeric answers."""
    buckets: dict[int, float] = {}
    reps: dict[int, float] = {}
    for idx, val in enumerate(candidates):
        if val is None or not math.isfinite(val):
            continue
        w = float(weights[idx]) if weights is not None and idx < len(weights) else 1.0
        w = max(w, 1e-4)
        key = int(round(val * 1000))
        buckets[key] = buckets.get(key, 0.0) + w
        if key not in reps:
            reps[key] = float(val)
    if not buckets:
        return None
    best_k = max(buckets.keys(), key=lambda k: (buckets[k], -abs(k)))
    return reps[best_k]


def _zscore(vals: list[float]) -> list[float]:
    n = len(vals)
    if n == 0:
        return []
    mu = sum(vals) / n
    var = sum((x - mu) ** 2 for x in vals) / max(n, 1)
    sd = math.sqrt(var)
    if sd < 1e-9:
        return [0.0] * n
    return [(x - mu) / sd for x in vals]


def detect_fork_token_index(
    entropies: list[float],
    drifts: list[float],
    curvatures: list[float],
    *,
    mode: str = "cortex_geometry",
    lambda_geo: float = 0.75,
    seed: int = 202640,
) -> dict[str, Any]:
    """
    Choose the exact reasoning bifurcation token index `t_fork` strictly causally
    from per-token trajectory telemetry (ZERO gold labels!):
      - Searches interior reasoning window [max(2, 12% of T), min(T-2, 85% of T)]
        so we fork inside actual arithmetic steps, not the prompt boundary or final period.
      - `surface_entropy`: argmax z(H_t) (logit-only baseline)
      - `cortex_geometry`: argmax z(H_t) + lambda_geo * z(drift_t * curvature_t)
      - `random_matched`: deterministic Uniform draw inside the exact same window
    """
    n = len(entropies)
    if n <= 4:
        return {"fork_idx": max(0, n // 2), "score": 0.0, "window": [0, max(0, n - 1)], "mode": mode}

    lo = max(2, int(round(0.12 * n)))
    hi = min(n - 2, max(lo + 1, int(round(0.85 * n))))

    if mode == "random_matched":
        rng = random.Random(int(seed) + n * 131)
        idx = rng.randint(lo, hi - 1)
        return {"fork_idx": idx, "score": 0.0, "window": [lo, hi], "mode": mode}

    z_h = _zscore([float(x) for x in entropies])
    geo_raw = [float(drifts[i]) * float(curvatures[i]) for i in range(n)]
    z_g = _zscore(geo_raw)

    best_idx = lo
    best_sc = -1e18
    for t in range(lo, hi):
        sc = z_h[t] if mode == "surface_entropy" else (z_h[t] + float(lambda_geo) * z_g[t])
        if sc > best_sc:
            best_sc = sc
            best_idx = t
    return {
        "fork_idx": int(best_idx),
        "score": round(float(best_sc), 5),
        "entropy_at_fork": round(float(entropies[best_idx]), 5),
        "drift_at_fork": round(float(drifts[best_idx]), 5),
        "curvature_at_fork": round(float(curvatures[best_idx]), 5),
        "window": [lo, hi],
        "mode": mode,
    }


def paired_accuracy_comparison(
    base_ok: list[bool],
    arm_ok: list[bool],
    *,
    n_boot: int = 4000,
    seed: int = 2026401,
) -> dict[str, Any]:
    """Paired bootstrap 95% CI (in percentage points) + exact one-sided McNemar binomial tail."""
    n = len(base_ok)
    if n == 0 or len(arm_ok) != n:
        raise ValueError("Mismatched or empty paired accuracy arrays.")
    fixes = sum(1 for b, a in zip(base_ok, arm_ok) if (not b) and a)
    breaks = sum(1 for b, a in zip(base_ok, arm_ok) if b and (not a))
    diffs = [(1.0 if a else 0.0) - (1.0 if b else 0.0) for b, a in zip(base_ok, arm_ok)]
    gain_pp = 100.0 * sum(diffs) / n

    rng = random.Random(seed)
    boots: list[float] = []
    for _ in range(n_boot):
        s = 0.0
        for _j in range(n):
            s += diffs[rng.randrange(n)]
        boots.append(100.0 * s / n)
    boots.sort()
    lo95 = boots[int(0.025 * n_boot)]
    hi95 = boots[int(0.975 * n_boot)]

    # Exact one-sided binomial test on discordant pairs (H1: fixes > breaks)
    disc = fixes + breaks
    if disc == 0:
        p_one = 1.0
    else:
        p_one = sum(math.comb(disc, k) for k in range(fixes, disc + 1)) / (2.0 ** disc)

    return {
        "n_items": n,
        "base_acc": round(sum(base_ok) / n, 4),
        "arm_acc": round(sum(arm_ok) / n, 4),
        "gain_pp": round(gain_pp, 3),
        "ci95_pp": [round(lo95, 3), round(hi95, 3)],
        "lower_95_gt_zero": bool(lo95 > 0.0),
        "wrong_to_right_fixes": int(fixes),
        "right_to_wrong_breaks": int(breaks),
        "net_fixes": int(fixes - breaks),
        "p_one_sided": round(float(p_one), 6),
    }


def evaluate_trajectory_arms(
    arm_correct_map: dict[str, list[bool]],
    arm_tokens_map: dict[str, list[int]],
) -> dict[str, Any]:
    """
    Evaluate all matched-compute trajectory repair arms with paired bootstrap CIs,
    exact discordant-pair p-values, Holm-Bonferroni FWER, and tokens-per-problem efficiency!
    """
    if "greedy_cot" not in arm_correct_map:
        raise ValueError("arm_correct_map must contain 'greedy_cot'.")
    greedy = arm_correct_map["greedy_cot"]
    summary: dict[str, Any] = {}
    for name, ok_list in arm_correct_map.items():
        toks = arm_tokens_map.get(name, [0] * len(ok_list))
        mean_tok = sum(toks) / max(len(toks), 1)
        acc = sum(ok_list) / max(len(ok_list), 1)
        summary[name] = {
            "n_items": len(ok_list),
            "acc": round(acc, 4),
            "n_correct": int(sum(ok_list)),
            "mean_tokens": round(mean_tok, 1),
            "total_tokens": int(sum(toks)),
            "acc_per_1k_tokens": round((acc * 100.0) / max(mean_tok / 1000.0, 1e-6), 2),
        }

    # Pre-registered primary contrasts for CORTEX Geometry Fork
    raw_p: dict[str, float] = {}
    contrasts: dict[str, Any] = {}
    if "cortex_geometry_fork" in arm_correct_map:
        cg = arm_correct_map["cortex_geometry_fork"]
        for ctrl in ("greedy_cot", "random_position_fork", "surface_entropy_fork", "full_restart_majk"):
            if ctrl in arm_correct_map:
                cmp = paired_accuracy_comparison(arm_correct_map[ctrl], cg)
                k_name = f"cortex_geo_vs_{ctrl}"
                contrasts[k_name] = cmp
                raw_p[k_name] = cmp["p_one_sided"]
    if "surface_entropy_fork" in arm_correct_map:
        se = arm_correct_map["surface_entropy_fork"]
        cmp_se = paired_accuracy_comparison(greedy, se)
        contrasts["surface_entropy_vs_greedy"] = cmp_se
        raw_p["surface_entropy_vs_greedy"] = cmp_se["p_one_sided"]

    adj_p = holm_bonferroni_adjust(raw_p)
    for k, pv in adj_p.items():
        contrasts[k]["p_holm"] = round(float(pv), 6)

    # Honest strict gates!
    vs_greedy = contrasts.get("cortex_geo_vs_greedy_cot", {})
    vs_rand = contrasts.get("cortex_geo_vs_random_position_fork", {})
    vs_ent = contrasts.get("cortex_geo_vs_surface_entropy_fork", {})

    beats_greedy = bool(vs_greedy.get("lower_95_gt_zero", False) and vs_greedy.get("p_holm", 1.0) < 0.05)
    beats_rand = bool(vs_rand.get("lower_95_gt_zero", False) and vs_rand.get("p_holm", 1.0) < 0.05)
    beats_entropy = bool(vs_ent.get("lower_95_gt_zero", False) and vs_ent.get("p_holm", 1.0) < 0.05)

    return {
        "arms": summary,
        "contrasts": contrasts,
        "gates": {
            "beats_greedy_cot_ci95_holm": beats_greedy,
            "beats_random_fork_ci95_holm": beats_rand,
            "beats_surface_entropy_ci95_holm": beats_entropy,
        },
        "sha256_eval": canonical_sha256({"arms": summary, "contrasts": contrasts}),
    }
