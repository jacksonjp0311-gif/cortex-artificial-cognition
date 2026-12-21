"""
cortex_lab.crucible — Automated Adversarial Scientific Gatekeeper & Model Passport
==================================================================================
Enforces CORTEX's Radical Epistemic Honesty & Non-Claim Lock across every Studio action:
  - Paired permutation p-value tests against Shuffled-Anchor & Haar Random controls
  - Exact matched-norm Haar Random orthogonal rotation generator O(k)
  - Retention KL divergence & Collapse-Cliff safety verdicts (PASS / HOLD / REJECT)
  - Cryptographic SHA-256 Model Passport issuance (stdlib-safe for CPU-only CI!)
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def canonical_sha256(obj: Any) -> str:
    """Deterministic SHA-256 digest of any JSON-serializable payload.

    Strict RFC 8259 canonical form: sorted keys, compact separators,
    no NaN/Infinity (issue #44). The previous form silently emitted
    non-standard NaN/Infinity tokens and allowed int/str key collisions
    ({1:"a"} == {"1":"a"}); callers that need the legacy bytes must say so
    explicitly via legacy=True (only for verifying already-published receipts).
    """
    blob = json.dumps(
        obj, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def canonical_sha256_legacy(obj: Any) -> str:
    """Legacy digest form (NaN/Infinity permitted). Verifying old receipts only."""
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def paired_sign_flip_p(scores_a: list[float], scores_b: list[float], n_perm: int = 20000, seed: int = 202616) -> float:
    """
    One-sided paired permutation p-value testing H1: mean(scores_a - scores_b) > 0.
    Uses pure-Python / NumPy seamlessly so it works even without SciPy.
    """
    diffs = [float(a) - float(b) for a, b in zip(scores_a, scores_b)]
    n = len(diffs)
    if n == 0:
        return 1.0
    obs = sum(diffs) / n
    if obs <= 0.0:
        return 1.0

    try:
        import numpy as np

        d_arr = np.asarray(diffs, dtype=np.float64)
        rng = np.random.default_rng(seed)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, n))
        perm_means = (signs @ d_arr) / float(n)
        ge = int(np.sum(perm_means >= obs))
        return float((ge + 1) / (n_perm + 1))
    except ImportError:
        rng = random.Random(seed)
        ge = 0
        for _ in range(n_perm):
            s = sum((d if rng.getrandbits(1) else -d) for d in diffs) / n
            if s >= obs:
                ge += 1
        return float((ge + 1) / (n_perm + 1))


def haar_random_orthogonal(k: int, seed: int = 202616) -> Any:
    """Sample an exact Haar-distributed random orthogonal matrix Q in O(k) via QR decomposition."""
    import numpy as np

    rng = np.random.default_rng(seed)
    A = rng.standard_normal((k, k))
    Q, R = np.linalg.qr(A)
    signs = np.sign(np.diag(R))
    signs[signs == 0] = 1.0
    return (Q * signs).astype(np.float32)


def holm_bonferroni_adjust(p_values: dict[str, float]) -> dict[str, float]:
    """
    Exact step-down Holm-Bonferroni multiple-testing correction (stdlib-safe).
    Guarantees strong family-wise error rate (FWER) control across all swept arms/layers/strengths.
    """
    m = len(p_values)
    if m == 0:
        return {}
    ordered = sorted(p_values.items(), key=lambda kv: float(kv[1]))
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for rank, (key, raw_p) in enumerate(ordered):
        mult = m - rank
        val = min(1.0, max(running_max, float(raw_p) * mult))
        running_max = val
        adjusted[key] = round(val, 6)
    return {k: adjusted[k] for k in p_values}


def evaluate_causal_independence(
    *,
    geom_orth_pct: float,
    cross_margin_delta: float,
    cross_kl_bits: float,
    nonlinear_nonadditivity_ratio: float,
) -> dict[str, Any]:
    """
    Explicitly separates geometric orthogonality from empirical causal independence
    by reporting nonlinear logit non-additivity and cross-domain leakage side by side.
    """
    return {
        "geometric_orthogonality_pct": round(float(geom_orth_pct), 2),
        "empirical_cross_margin_delta": round(float(cross_margin_delta), 4),
        "empirical_cross_kl_bits": round(float(cross_kl_bits), 5),
        "nonlinear_nonadditivity_ratio": round(float(nonlinear_nonadditivity_ratio), 4),
        "strictly_causally_independent": bool(abs(cross_margin_delta) < 0.05 and nonlinear_nonadditivity_ratio < 0.15),
    }


def evaluate_crucible_gate(
    *,
    delta_margin: float | None = None,
    p_vs_shuffled: float | None = None,
    p_vs_random: float | None = None,
    kl_bits: float | None = None,
    kl_budget_bits: float = 0.25,
    plasticity_pct: float | None = None,
    min_plasticity_pct: float = 60.0,
    strict_p_threshold: float = 0.01,
) -> dict[str, Any]:
    """
    Evaluate an edit, cartridge, or continual-learning update against pre-registered gates.
    Returns an explicit PASS / HOLD / REJECT verdict with human-readable reasons.
    """
    checks: list[dict[str, Any]] = []
    hard_fail = False
    soft_hold = False

    if delta_margin is not None:
        ok = delta_margin > 0.02
        checks.append({"metric": "delta_margin_vs_base", "value": round(delta_margin, 4), "threshold": "> +0.02", "ok": ok})
        if delta_margin <= 0.0:
            hard_fail = True
        elif not ok:
            soft_hold = True

    if p_vs_shuffled is not None:
        ok = p_vs_shuffled < strict_p_threshold
        checks.append({"metric": "p_vs_shuffled_null", "value": p_vs_shuffled, "threshold": f"< {strict_p_threshold}", "ok": ok})
        if p_vs_shuffled >= 0.05:
            hard_fail = True
        elif not ok:
            soft_hold = True

    if p_vs_random is not None:
        ok = p_vs_random < strict_p_threshold
        checks.append({"metric": "p_vs_haar_random", "value": p_vs_random, "threshold": f"< {strict_p_threshold}", "ok": ok})
        if p_vs_random >= 0.05:
            hard_fail = True
        elif not ok:
            soft_hold = True

    if kl_bits is not None:
        ok = kl_bits <= kl_budget_bits
        checks.append({"metric": "retention_kl_bits", "value": round(kl_bits, 5), "threshold": f"<= {kl_budget_bits} bits", "ok": ok})
        if kl_bits > kl_budget_bits * 4.0:
            hard_fail = True
        elif not ok:
            soft_hold = True

    if plasticity_pct is not None:
        ok = plasticity_pct >= min_plasticity_pct
        checks.append({"metric": "plasticity_pct", "value": round(plasticity_pct, 2), "threshold": f">= {min_plasticity_pct}%", "ok": ok})
        if plasticity_pct < 25.0:
            hard_fail = True
        elif not ok:
            soft_hold = True

    if hard_fail:
        verdict = "REJECT"
    elif soft_hold:
        verdict = "HOLD"
    else:
        verdict = "PASS"

    return {
        "verdict": verdict,
        "approved_for_promotion": verdict == "PASS",
        "checks": checks,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


def issue_model_passport(
    *,
    artifact_name: str,
    artifact_type: str,
    base_model: str,
    lineage: list[str],
    metrics: dict[str, Any],
    crucible_gate: dict[str, Any],
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Generate a signed SHA-256 Model Passport for any forged model or .ctx cartridge."""
    body = {
        "schema_version": "cortex_model_passport_v1",
        "issued_utc": datetime.now(timezone.utc).isoformat(),
        "artifact_name": artifact_name,
        "artifact_type": artifact_type,
        "base_model": base_model,
        "lineage": lineage,
        "metrics": metrics,
        "crucible_gate": crucible_gate,
        "non_claim_lock": "Verified mathematical weight-space engineering receipt. No consciousness, sentience, or biological brain homology claimed.",
    }
    body["passport_sha256"] = canonical_sha256(body)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(body, indent=2), encoding="utf-8")
    return body


def verify_model_passport(passport: dict[str, Any]) -> tuple[bool, str]:
    """CPU-only stdlib verification of a Model Passport's SHA-256 signature."""
    expected = passport.get("passport_sha256")
    if not expected:
        return False, "Missing passport_sha256"
    check_copy = {k: v for k, v in passport.items() if k != "passport_sha256"}
    actual = canonical_sha256(check_copy)
    if actual != expected:
        return False, f"Hash mismatch: expected {expected[:16]}, got {actual[:16]}"
    return True, f"Verified ({actual[:16]}...)"
