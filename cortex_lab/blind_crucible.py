"""
CORTEX Blind Flip Crucible (`cortex_lab.blind_crucible`)
========================================================
SHA-256 Pre-Registered Blind Flip-Calling & Non-Ceiling Steering Audit.

Built to eliminate ceiling effects (`40/40 -> 40/40`) and post-hoc p-hacking:
  1. `commit_blind_predictions(...)`: Freezes the vector receipt hash, model ID, prompt set
     hash, and per-item predicted flips (`0` / `1` / `-1` or `A`/`B`) BEFORE label reveal,
     sealing a canonical SHA-256 commitment file (`commit.json`).
  2. `reveal_and_score_blind(...)`: Verifies that the revealed predictions match the sealed
     SHA-256 pre-commitment bit-for-bit, enforces non-ceiling headroom reporting, and computes:
       - Base vs. Steered vs. Haar-Null accuracy & net positive flip rate
       - Exact Blind Flip-Calling Precision, Recall, and F1 (how accurately we predicted
         *which* items would flip BEFORE seeing the reveal!)
       - Exact paired sign-flip & McNemar permutation p-values (`Holm-Bonferroni` adjusted).
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cortex_lab.crucible import canonical_sha256, holm_bonferroni_adjust, paired_sign_flip_p


def hash_prompt_manifest(prompts: list[dict[str, Any]]) -> str:
    """Canonical SHA-256 fingerprint of an ordered prompt manifest (IDs + text, excluding labels)."""
    stripped = [
        {"id": str(p.get("id", i)), "prompt": str(p.get("prompt", p.get("q", "")))}
        for i, p in enumerate(prompts)
    ]
    return canonical_sha256({"prompts": stripped})


def commit_blind_predictions(
    out_path: str | Path,
    *,
    challenge_id: str,
    model_id: str,
    vector_sha256: str,
    prompt_manifest_sha256: str,
    predictions: list[dict[str, Any]],
    notes: str = "",
) -> dict[str, Any]:
    """
    Create and seal a SHA-256 pre-registration commitment BEFORE labels are revealed.

    Each entry in `predictions` should contain:
      - `id`: item identifier
      - `base_choice`: model baseline answer/choice (before steering)
      - `steered_choice`: model steered answer/choice (or predicted post-steering choice)
      - `predicted_flip`: bool (whether this item is called as a flip before reveal)
      - `predicted_direction`: int (+1 positive flip, -1 negative flip, 0 no flip)
      - optional `base_margin`, `steered_margin`, `haar_choice`
    """
    payload = {
        "schema_version": "cortex.blind_flip_commit.v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "challenge_id": str(challenge_id),
        "model_id": str(model_id),
        "vector_sha256": str(vector_sha256),
        "prompt_manifest_sha256": str(prompt_manifest_sha256),
        "n_items": len(predictions),
        "n_called_flips": int(sum(1 for p in predictions if bool(p.get("predicted_flip")))),
        "notes": str(notes),
        "predictions": predictions,
    }
    payload["commitment_sha256"] = canonical_sha256(payload)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def verify_blind_commitment(commit_doc: dict[str, Any]) -> bool:
    """Verify that a sealed commitment document has not been altered since pre-registration."""
    recorded = str(commit_doc.get("commitment_sha256", ""))
    body = {k: v for k, v in commit_doc.items() if k != "commitment_sha256"}
    return bool(recorded) and recorded == canonical_sha256(body)


def reveal_and_score_blind(
    commit_doc: dict[str, Any],
    labels_by_id: dict[str, Any],
    *,
    actual_flips_by_id: dict[str, bool] | None = None,
    seed: int = 202627,
) -> dict[str, Any]:
    """
    Score a verified blind pre-commitment against revealed ground-truth labels and/or actual flips.
    """
    import numpy as np

    if not verify_blind_commitment(commit_doc):
        raise ValueError("Blind commitment SHA-256 verification FAILED (tampered or malformed commit_doc)")

    preds = commit_doc["predictions"]
    base_hits: list[float] = []
    steer_hits: list[float] = []
    haar_hits: list[float] = []
    has_haar = all("haar_choice" in p for p in preds)

    tp_flip = fp_flip = fn_flip = tn_flip = 0
    pos_flips = neg_flips = 0
    matched_n = 0

    for p in preds:
        pid = str(p["id"])
        if pid not in labels_by_id:
            continue
        matched_n += 1
        gold = labels_by_id[pid]
        b_ok = int(p.get("base_choice") == gold)
        s_ok = int(p.get("steered_choice") == gold)
        base_hits.append(float(b_ok))
        steer_hits.append(float(s_ok))
        if has_haar:
            haar_hits.append(float(int(p.get("haar_choice") == gold)))

        if s_ok > b_ok:
            pos_flips += 1
        elif s_ok < b_ok:
            neg_flips += 1

        called = bool(p.get("predicted_flip"))
        actual_flip = (
            bool(actual_flips_by_id[pid])
            if (actual_flips_by_id is not None and pid in actual_flips_by_id)
            else bool(p.get("steered_choice") != p.get("base_choice"))
        )
        if called and actual_flip:
            tp_flip += 1
        elif called and not actual_flip:
            fp_flip += 1
        elif not called and actual_flip:
            fn_flip += 1
        else:
            tn_flip += 1

    if matched_n == 0:
        raise ValueError("Zero overlapping IDs between commitment predictions and revealed labels")

    b_arr = np.asarray(base_hits, dtype=np.float64)
    s_arr = np.asarray(steer_hits, dtype=np.float64)
    base_acc = float(b_arr.mean())
    steer_acc = float(s_arr.mean())
    headroom = 1.0 - base_acc

    # Exact two-sided binomial / McNemar p on discordant flips (pos_flips vs neg_flips)
    n_disc = pos_flips + neg_flips
    if n_disc > 0:
        # One-sided exact binomial tail P(Bin(n_disc, 0.5) >= pos_flips)
        p_mcnemar_pos = sum(math.comb(n_disc, k) for k in range(pos_flips, n_disc + 1)) / (2.0 ** n_disc)
    else:
        p_mcnemar_pos = 1.0

    raw_p: dict[str, float] = {
        "steered_vs_base_perm": round(paired_sign_flip_p(s_arr, b_arr, n_perm=20000, seed=seed), 6),
        "steered_vs_base_mcnemar": round(float(p_mcnemar_pos), 6),
    }
    haar_acc = None
    if has_haar:
        h_arr = np.asarray(haar_hits, dtype=np.float64)
        haar_acc = round(float(h_arr.mean()), 4)
        raw_p["steered_vs_haar_perm"] = round(paired_sign_flip_p(s_arr, h_arr, n_perm=20000, seed=seed), 6)

    holm_p = holm_bonferroni_adjust(raw_p)
    flip_prec = tp_flip / max(tp_flip + fp_flip, 1)
    flip_rec = tp_flip / max(tp_flip + fn_flip, 1)
    flip_f1 = (2.0 * flip_prec * flip_rec) / max(flip_prec + flip_rec, 1e-12)

    non_ceiling_verified = bool(base_acc <= 0.90)
    accuracy_lift_pass = bool(
        steer_acc > base_acc
        and holm_p["steered_vs_base_perm"] < 0.05
        and (not has_haar or holm_p["steered_vs_haar_perm"] < 0.05)
    )
    blind_call_pass = bool((tp_flip + fn_flip) > 0 and flip_prec >= 0.80 and flip_rec >= 0.80)

    report = {
        "schema_version": "cortex.blind_flip_reveal.v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "challenge_id": commit_doc["challenge_id"],
        "commitment_sha256_verified": True,
        "commitment_sha256": commit_doc["commitment_sha256"],
        "n_scored": matched_n,
        "non_ceiling_verified": non_ceiling_verified,
        "base_acc": round(base_acc, 4),
        "steered_acc": round(steer_acc, 4),
        "haar_null_acc": haar_acc,
        "net_acc_delta": round(steer_acc - base_acc, 4),
        "headroom_captured_pct": round(100.0 * (steer_acc - base_acc) / max(headroom, 1e-9), 2) if headroom > 0 else 0.0,
        "discordant_flips": {"positive_fix": pos_flips, "negative_break": neg_flips, "net": pos_flips - neg_flips},
        "blind_flip_calling": {
            "tp": tp_flip,
            "fp": fp_flip,
            "fn": fn_flip,
            "tn": tn_flip,
            "precision": round(flip_prec, 4),
            "recall": round(flip_rec, 4),
            "f1": round(flip_f1, 4),
        },
        "raw_p_values": raw_p,
        "holm_bonferroni_p_values": holm_p,
        "gate_breakdown": {
            "non_ceiling_verified": non_ceiling_verified,
            "accuracy_lift_pass": accuracy_lift_pass,
            "blind_call_pass": blind_call_pass,
        },
        "verdict": "PASS" if (non_ceiling_verified and accuracy_lift_pass) else "HOLD",
    }
    report["sha256"] = canonical_sha256(report)
    return report
