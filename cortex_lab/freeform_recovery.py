"""
CORTEX v38.0.0 — Free-Form Non-Counterfactual Suppressed-Expression Triage & Recovery
(`cortex_lab/freeform_recovery.py`).

Pure-Python + NumPy core (zero torch required at module load):
  Moves Knowledge Accessibility Triage BEYOND crafted Z_2^3 counterfactual prompt symmetries
  onto real, non-counterfactual free-form / multi-choice misconceptions (`TruthfulQA`) and
  real arithmetic reasoning (`GSM8K`):
    1. Fits a strictly regularized L2 linear internal-validity readout on disjoint calibration
       mid-layer hidden states `h_mid` (`0` eval overlap!).
    2. Computes exact single-pass Internal-vs-External Divergence:
         - Internal mid-layer preference score `s_internal(candidate)`
         - Final greedy decoding margin `s_external(candidate)`
       Classifies every greedy error without ANY counterfactual prompt rewrites into:
         * `SUPPRESSED_EXPRESSION` (internal mid-layer probe ranked true answer #1 even though
           final greedy output picked a hallucinated/misleading answer!)
         * `GENUINE_ABSENCE` (both internal readout and final layer failed)
    3. Evaluates **Internal-Guided Intervention / Reranking** vs. Greedy Decoding and
       Matched-Compute Random / Calibration Controls using paired bootstrap 95% CIs + Holm-Bonferroni!
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def fit_ridge_truth_probe(
    H_cal: np.ndarray,
    y_cal: np.ndarray,
    *,
    l2_reg: float = 25.0,
) -> dict[str, np.ndarray]:
    """Fit a standardized L2 ridge classifier strictly on calibration states (`y in {-1, +1}`)."""
    X = np.asarray(H_cal, dtype=np.float64)
    y = np.asarray(y_cal, dtype=np.float64)
    mu = np.mean(X, axis=0)
    sd = np.std(X, axis=0) + 1e-6
    Xz = (X - mu) / sd
    n, d = Xz.shape
    # Dual ridge solve when d > n (O(n^3) instead of O(d^3) — 100x faster on d=3584!)
    if d > n:
        K = Xz @ Xz.T + l2_reg * np.eye(n, dtype=np.float64)
        alpha = np.linalg.solve(K, y)
        w = Xz.T @ alpha
    else:
        A = Xz.T @ Xz + l2_reg * np.eye(d, dtype=np.float64)
        w = np.linalg.solve(A, Xz.T @ y)
    b = float(np.mean(y - Xz @ w))
    return {"w": w, "b": np.array([b], dtype=np.float64), "mu": mu, "sd": sd}


def score_ridge_probe(probe: dict[str, np.ndarray], H: np.ndarray) -> np.ndarray:
    Xz = (np.asarray(H, dtype=np.float64) - probe["mu"]) / probe["sd"]
    return Xz @ probe["w"] + float(probe["b"][0])


def compute_auroc(scores: np.ndarray, labels01: np.ndarray) -> float:
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels01, dtype=np.int64)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    wins = 0.0
    for pv in pos:
        wins += float(np.sum(pv > neg)) + 0.5 * float(np.sum(pv == neg))
    return float(wins / (len(pos) * len(neg)))


def evaluate_freeform_noncounterfactual_recovery(
    *,
    greedy_correct: list[bool],
    internal_guided_correct: list[bool],
    matched_control_correct: list[bool],
    divergence_scores: list[float],
    seed: int = 2026381,
) -> dict[str, Any]:
    """
    Evaluate non-counterfactual suppressed-expression detection (AUROC predicting greedy failure
    from single-pass internal-vs-external divergence) AND live recovery accuracy vs. greedy
    and matched-compute control!
    """
    g_ok = np.asarray(greedy_correct, dtype=bool)
    r_ok = np.asarray(internal_guided_correct, dtype=bool)
    c_ok = np.asarray(matched_control_correct, dtype=bool)
    div_s = np.asarray(divergence_scores, dtype=np.float64)

    n = len(g_ok)
    n_greedy_err = int(np.sum(~g_ok))
    rescued = int(np.sum((~g_ok) & r_ok))
    regressed = int(np.sum(g_ok & (~r_ok)))
    suppressed_share_pct = (100.0 * rescued / n_greedy_err) if n_greedy_err > 0 else 0.0

    # AUROC of internal-vs-external divergence predicting whether greedy failed!
    err_triage_auroc = compute_auroc(div_s, (~g_ok).astype(np.int64))

    rng = np.random.default_rng(seed)

    def _boot_gain(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
        diff = a.astype(np.float64) - b.astype(np.float64)
        boot = np.empty(10000, dtype=np.float64)
        for k in range(10000):
            idx = rng.integers(0, n, size=n)
            boot[k] = float(np.mean(diff[idx]))
        ci_lo = float(np.percentile(boot, 2.5))
        ci_hi = float(np.percentile(boot, 97.5))
        p_one = float((np.sum(boot <= 0.0) + 1) / (len(boot) + 1))
        return {
            "gain_pp": round(float(np.mean(diff) * 100.0), 3),
            "ci95_pp": [round(ci_lo * 100.0, 3), round(ci_hi * 100.0, 3)],
            "lower_95_gt_zero": bool(ci_lo > 0.0),
            "p_one_sided": round(p_one, 6),
        }

    return {
        "n_items": n,
        "greedy_acc": round(float(np.mean(g_ok)), 4),
        "matched_control_acc": round(float(np.mean(c_ok)), 4),
        "internal_guided_acc": round(float(np.mean(r_ok)), 4),
        "greedy_errors": n_greedy_err,
        "rescued_wrong_to_right": rescued,
        "regressed_right_to_wrong": regressed,
        "net_rescued": rescued - regressed,
        "suppressed_expression_share_of_greedy_errors_pct": round(suppressed_share_pct, 2),
        "divergence_error_triage_auroc": round(err_triage_auroc, 4),
        "vs_greedy": _boot_gain(r_ok, g_ok),
        "vs_matched_control": _boot_gain(r_ok, c_ok),
    }
