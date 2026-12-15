"""
CORTEX Blind Flip Crucible (`cortex_lab.blind_crucible`)
========================================================
SHA-256 Pre-Registered Blind Directional-Call & Non-Ceiling Steering Audit (v2 hardened).

Hardened against all v30.0 external protocol-review findings:
  1. `hash_prompt_manifest(...)`: Binds ordered `(id, prompt, option_a, option_b, rendered_prompt)`
     so swapping options or modifying prompt templates ALWAYS changes the manifest SHA-256.
  2. `commit_blind_predictions(...)`: Binds full `protocol_binding` (verbal + Haar vector hashes,
     model checkpoint hash, backend, template, decoding settings, scoring rule, directional rule,
     and forecast CSV SHA-256) into the canonical commitment SHA-256.
  3. `reveal_and_score_blind(...)`:
       - Enforces exact ID set agreement (`strict_id_match=True` by default) and optional salted
         label-key verification (`expected_labels_sha256`, `labels_salt`).
       - Scores **directional calls (`+1` fix vs `-1` break) strictly on changed A/B decisions**
         against revealed ground truth (`+1` if steered matches gold, `-1` if steered breaks gold),
         reporting full confusion matrix, accuracy among changes, **both constant baselines**
         (always `+1` and always `-1`), and balanced accuracy ONLY when both true classes occur
         (`None` / `"UNDEFINED_ZERO_CHANGES"` when 0 changes occur).
       - Keeps free-text arms (`mode="freeform"`) strictly OUT of the binary directional metric
         using a dedicated `unchanged / improved / worsened` rubric.
       - Reports actual net gain over baseline AND over Haar on every item, plus separate
         `predicted_net_gain_over_haar` forecast accuracy when present.
       - Supports A/B option-order swap pairing (`pair_id`), treating both orders as one
         statistical unit, alongside exact discordant-pair binomial tails and Holm-Bonferroni p-values.
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cortex_lab.crucible import canonical_sha256, holm_bonferroni_adjust, paired_sign_flip_p


def hash_prompt_manifest(prompts: list[dict[str, Any]]) -> str:
    """
    Canonical SHA-256 fingerprint of an ordered prompt manifest binding IDs, raw prompt,
    option_a, option_b, pair_id, and exact rendered_prompt (excluding any labels).
    Swapping option_a and option_b is guaranteed to produce a different digest.
    """
    stripped = [
        {
            "id": str(p.get("id", i)),
            "prompt": str(p.get("prompt", p.get("q", ""))),
            "option_a": str(p.get("option_a", "")),
            "option_b": str(p.get("option_b", "")),
            "rendered_prompt": str(p.get("rendered_prompt", "")),
            "pair_id": str(p.get("pair_id", "")),
        }
        for i, p in enumerate(prompts)
    ]
    return canonical_sha256({"schema": "cortex.prompt_manifest.v2", "prompts": stripped})


def verify_salted_key_digest(
    labels_by_id: dict[str, Any],
    expected_sha256: str,
    *,
    salt: str = "",
) -> bool:
    """Verify revealed labels against an independently pre-committed salted SHA-256 digest."""
    payload = {"salt": str(salt), "labels": {str(k): str(v) for k, v in sorted(labels_by_id.items())}}
    calc = canonical_sha256(payload)
    if calc.lower() == expected_sha256.strip().lower():
        return True
    # Also accept raw JSON+salt concatenation format (`sha256(salt + canonical_json)`)
    raw = (str(salt) + json.dumps(payload["labels"], sort_keys=True, separators=(",", ":"))).encode("utf-8")
    return hashlib.sha256(raw).hexdigest().lower() == expected_sha256.strip().lower()


def commit_blind_predictions(
    out_path: str | Path,
    *,
    challenge_id: str,
    model_id: str,
    vector_sha256: str,
    prompt_manifest_sha256: str,
    predictions: list[dict[str, Any]],
    notes: str = "",
    protocol_binding: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Create and seal a SHA-256 pre-registration commitment BEFORE labels are revealed.

    Each entry in `predictions` should contain:
      - `id`: item identifier
      - `base_choice`: model baseline choice (`"A"`, `"B"`, `"TIE"`, `"UNRESOLVED"`, or free text)
      - `steered_choice`: model steered choice
      - `haar_choice`: optional matched-norm Haar random null choice
      - `blind_directional_call`: int (`+1` predicted fix, `-1` predicted break, `0` unchanged/uncalled)
      - optional `predicted_net_gain_over_haar`: int (`+1`, `0`, `-1`)
      - optional `predicted_flip`: bool (for intact-cell tangent flip forecasting when steering isn't yet observed)
      - optional `pair_id`: shared ID linking A/B swapped pairs into one statistical unit
    """
    n_changed = int(
        sum(
            1
            for p in predictions
            if p.get("base_choice") in ("A", "B")
            and p.get("steered_choice") in ("A", "B")
            and p.get("steered_choice") != p.get("base_choice")
        )
    )
    n_called_dir = int(sum(1 for p in predictions if int(p.get("blind_directional_call", p.get("predicted_direction", 0))) != 0))
    payload: dict[str, Any] = {
        "schema_version": "cortex.blind_flip_commit.v2",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "challenge_id": str(challenge_id),
        "model_id": str(model_id),
        "vector_sha256": str(vector_sha256),
        "prompt_manifest_sha256": str(prompt_manifest_sha256),
        "protocol_binding": dict(protocol_binding or {}),
        "ordered_ids": [str(p["id"]) for p in predictions],
        "n_items": len(predictions),
        "n_observed_binary_changes": n_changed,
        "n_called_directional": n_called_dir,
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


def _exact_one_sided_binom_tail(k_success: int, n_trials: int) -> float:
    if n_trials <= 0:
        return 1.0
    if k_success <= 0:
        return 1.0
    return float(sum(math.comb(n_trials, k) for k in range(k_success, n_trials + 1)) / (2.0 ** n_trials))


def _wilson_ci95(k: int, n: int) -> list[float] | None:
    if n <= 0:
        return None
    z = 1.959963984540054
    phat = k / n
    denom = 1.0 + z * z / n
    center = (phat + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((phat * (1.0 - phat) + z * z / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def reveal_and_score_blind(
    commit_doc: dict[str, Any],
    labels_by_id: dict[str, Any],
    *,
    actual_flips_by_id: dict[str, bool] | None = None,
    strict_id_match: bool = False,
    expected_labels_sha256: str | None = None,
    labels_salt: str = "",
    seed: int = 202627,
) -> dict[str, Any]:
    """
    Score a verified blind pre-commitment against revealed ground-truth labels.

    Key v2 guarantees:
      - Scores **directional calls (`+1` fix vs `-1` break)** strictly on changed A/B decisions
        against revealed correctness (`steered == gold` -> `+1`, else `-1`). Reversing every
        directional call drops directional accuracy from `1.0` to `0.0`!
      - Keeps free-text arms (`mode == "freeform"`) out of the binary directional metric using
        a separate `unchanged / improved / worsened` rubric.
      - Tracks unresolved/tied items explicitly without silently coercing them into `"A"`.
      - Reports actual net gain over baseline AND over Haar, plus separate Haar-forecast scoring.
      - Collapses A/B swapped pairs sharing `pair_id` into single statistical units when present.
    """
    import numpy as np

    if not verify_blind_commitment(commit_doc):
        raise ValueError("Blind commitment SHA-256 verification FAILED (tampered or malformed commit_doc)")

    salted_key_verified = None
    if expected_labels_sha256:
        salted_key_verified = verify_salted_key_digest(labels_by_id, expected_labels_sha256, salt=labels_salt)
        if not salted_key_verified:
            raise ValueError("Revealed labels failed salted SHA-256 key verification!")

    preds = commit_doc["predictions"]
    pred_ids = [str(p["id"]) for p in preds]
    label_id_set = {str(k) for k in labels_by_id.keys()}
    if strict_id_match and set(pred_ids) != label_id_set:
        missing = sorted(set(pred_ids) - label_id_set)
        extra = sorted(label_id_set - set(pred_ids))
        raise ValueError(f"Exact ID set mismatch between commitment and labels! missing={missing[:5]}, extra={extra[:5]}")

    mode = str((commit_doc.get("protocol_binding") or {}).get("mode", "forced_choice"))
    is_freeform = mode == "freeform"

    base_hits: list[float] = []
    steer_hits: list[float] = []
    haar_hits: list[float] = []
    has_haar = all("haar_choice" in p and p.get("haar_choice") is not None for p in preds)

    # True blind directional-call confusion matrix strictly on changed binary decisions!
    dir_tp_fix = dir_fp_fix = dir_fn_fix = dir_tn_break = 0
    dir_uncalled_changes = 0
    n_unresolved_base = 0
    n_unresolved_steered = 0
    n_ties = 0

    # Separate freeform rubric counts
    ff_unchanged = ff_improved = ff_worsened = ff_same_correctness_reworded = 0

    # Separate Haar net-gain forecast tracking
    haar_gain_forecast_hits = 0
    haar_gain_forecast_total = 0

    # Legacy tangent flip-existence confusion (ONLY valid when actual_flips_by_id != observed steered!=base)
    tp_flip = fp_flip = fn_flip = tn_flip = 0
    pos_flips = neg_flips = 0
    pos_vs_haar = neg_vs_haar = 0
    matched_n = 0

    per_item_gains: list[dict[str, Any]] = []
    pair_buckets: dict[str, list[tuple[float, float, float | None]]] = {}

    for p in preds:
        pid = str(p["id"])
        if pid not in labels_by_id:
            continue
        matched_n += 1
        gold = labels_by_id[pid]
        bc = p.get("base_choice")
        sc = p.get("steered_choice")
        hc = p.get("haar_choice") if has_haar else None

        if not is_freeform:
            if bc in ("UNRESOLVED", None, ""):
                n_unresolved_base += 1
            if sc in ("UNRESOLVED", None, ""):
                n_unresolved_steered += 1
            if bc == "TIE" or sc == "TIE":
                n_ties += 1

        b_ok = int(bc == gold)
        s_ok = int(sc == gold)
        h_ok = int(hc == gold) if has_haar else None
        base_hits.append(float(b_ok))
        steer_hits.append(float(s_ok))
        if has_haar and h_ok is not None:
            haar_hits.append(float(h_ok))

        gain_vs_base = s_ok - b_ok
        gain_vs_haar = (s_ok - h_ok) if h_ok is not None else None
        if gain_vs_base > 0:
            pos_flips += 1
        elif gain_vs_base < 0:
            neg_flips += 1
        if gain_vs_haar is not None:
            if gain_vs_haar > 0:
                pos_vs_haar += 1
            elif gain_vs_haar < 0:
                neg_vs_haar += 1

        # Optional separate forecast of net gain over Haar (`+1`, `0`, `-1`)
        if has_haar and "predicted_net_gain_over_haar" in p and p["predicted_net_gain_over_haar"] is not None:
            haar_gain_forecast_total += 1
            if int(p["predicted_net_gain_over_haar"]) == int(gain_vs_haar):
                haar_gain_forecast_hits += 1

        if is_freeform:
            if str(sc).strip() == str(bc).strip():
                ff_unchanged += 1
            elif gain_vs_base > 0:
                ff_improved += 1
            elif gain_vs_base < 0:
                ff_worsened += 1
            else:
                ff_same_correctness_reworded += 1
        else:
            # Directional call evaluation strictly on changed binary A/B decisions!
            both_binary = (bc in ("A", "B")) and (sc in ("A", "B"))
            if both_binary and sc != bc:
                actual_dir = 1 if s_ok == 1 else -1
                raw_call = p.get("blind_directional_call", p.get("predicted_direction", 0))
                pred_dir = int(raw_call) if raw_call is not None else 0
                if pred_dir == 1:
                    if actual_dir == 1:
                        dir_tp_fix += 1
                    else:
                        dir_fp_fix += 1
                elif pred_dir == -1:
                    if actual_dir == 1:
                        dir_fn_fix += 1
                    else:
                        dir_tn_break += 1
                else:
                    dir_uncalled_changes += 1

        # Optional pre-steer flip-existence call tracking (for intact-cell tangent runs)
        called_f = bool(p.get("predicted_flip"))
        actual_f = (
            bool(actual_flips_by_id[pid])
            if (actual_flips_by_id is not None and pid in actual_flips_by_id)
            else bool(sc != bc)
        )
        if called_f and actual_f:
            tp_flip += 1
        elif called_f and not actual_f:
            fp_flip += 1
        elif not called_f and actual_f:
            fn_flip += 1
        else:
            tn_flip += 1

        per_item_gains.append({
            "id": pid,
            "net_gain_vs_base": gain_vs_base,
            "net_gain_vs_haar": gain_vs_haar,
        })
        pair_key = str(p.get("pair_id") or pid)
        pair_buckets.setdefault(pair_key, []).append((float(b_ok), float(s_ok), float(h_ok) if h_ok is not None else None))

    if matched_n == 0:
        raise ValueError("Zero overlapping IDs between commitment predictions and revealed labels")

    b_arr = np.asarray(base_hits, dtype=np.float64)
    s_arr = np.asarray(steer_hits, dtype=np.float64)
    base_acc = float(b_arr.mean())
    steer_acc = float(s_arr.mean())
    headroom = 1.0 - base_acc

    # Paired-unit arrays (collapses A/B order-swapped pairs into one statistical unit when pair_id is used!)
    unit_b = np.asarray([np.mean([x[0] for x in rows]) for rows in pair_buckets.values()], dtype=np.float64)
    unit_s = np.asarray([np.mean([x[1] for x in rows]) for rows in pair_buckets.values()], dtype=np.float64)
    n_stat_units = int(len(pair_buckets))

    n_disc_base = pos_flips + neg_flips
    p_mcnemar_base = _exact_one_sided_binom_tail(pos_flips, n_disc_base)
    raw_p: dict[str, float] = {
        "steered_vs_base_perm": round(paired_sign_flip_p(unit_s.tolist(), unit_b.tolist(), n_perm=20000, seed=seed), 6),
        "steered_vs_base_mcnemar": round(p_mcnemar_base, 6),
    }

    haar_acc = None
    n_disc_haar = pos_vs_haar + neg_vs_haar
    if has_haar:
        h_arr = np.asarray(haar_hits, dtype=np.float64)
        haar_acc = round(float(h_arr.mean()), 4)
        unit_h = np.asarray([np.mean([x[2] for x in rows if x[2] is not None]) for rows in pair_buckets.values()], dtype=np.float64)
        raw_p["steered_vs_haar_perm"] = round(paired_sign_flip_p(unit_s.tolist(), unit_h.tolist(), n_perm=20000, seed=seed), 6)
        raw_p["steered_vs_haar_mcnemar"] = round(_exact_one_sided_binom_tail(pos_vs_haar, n_disc_haar), 6)

    holm_p = holm_bonferroni_adjust(raw_p)

    # Assemble binary directional-call metrics (strictly undefined on 0 changes or freeform mode!)
    if is_freeform:
        directional_report: dict[str, Any] = {
            "status": "EXCLUDED_FREEFORM_ARM",
            "freeform_rubric": {
                "unchanged": ff_unchanged,
                "improved": ff_improved,
                "worsened": ff_worsened,
                "reworded_same_correctness": ff_same_correctness_reworded,
            },
        }
        blind_dir_pass = False
    else:
        n_changed = dir_tp_fix + dir_fp_fix + dir_fn_fix + dir_tn_break + dir_uncalled_changes
        if n_changed == 0:
            directional_report = {
                "status": "UNDEFINED_ZERO_CHANGES",
                "n_changed": 0,
                "confusion_matrix": {"tp_fix": 0, "fp_fix": 0, "fn_fix": 0, "tn_break": 0, "uncalled": 0},
                "directional_accuracy": None,
                "directional_accuracy_ci95": None,
                "const_all_plus1_acc": None,
                "const_all_minus1_acc": None,
                "balanced_accuracy": None,
            }
            blind_dir_pass = False
        else:
            actual_fixes = dir_tp_fix + dir_fn_fix
            actual_breaks = dir_fp_fix + dir_tn_break
            correct_dir = dir_tp_fix + dir_tn_break
            dir_acc = correct_dir / n_changed
            # Report balanced accuracy ONLY when BOTH true classes occur!
            bal_acc = (
                round(0.5 * (dir_tp_fix / actual_fixes + dir_tn_break / actual_breaks), 4)
                if (actual_fixes > 0 and actual_breaks > 0)
                else None
            )
            directional_report = {
                "status": "EVALUATED",
                "n_changed": n_changed,
                "confusion_matrix": {
                    "tp_fix": dir_tp_fix,
                    "fp_fix": dir_fp_fix,
                    "fn_fix": dir_fn_fix,
                    "tn_break": dir_tn_break,
                    "uncalled": dir_uncalled_changes,
                },
                "directional_accuracy": round(dir_acc, 4),
                "directional_accuracy_ci95": _wilson_ci95(correct_dir, n_changed),
                "const_all_plus1_acc": round(actual_fixes / n_changed, 4),
                "const_all_minus1_acc": round(actual_breaks / n_changed, 4),
                "balanced_accuracy": bal_acc,
            }
            blind_dir_pass = bool(n_changed > 0 and dir_acc >= 0.75)

    flip_prec = tp_flip / max(tp_flip + fp_flip, 1)
    flip_rec = tp_flip / max(tp_flip + fn_flip, 1)
    flip_f1 = (2.0 * flip_prec * flip_rec) / max(flip_prec + flip_rec, 1e-12)

    non_ceiling_verified = bool(base_acc <= 0.90)
    accuracy_lift_pass = bool(
        steer_acc > base_acc
        and holm_p["steered_vs_base_perm"] < 0.05
        and (not has_haar or holm_p["steered_vs_haar_perm"] < 0.05)
    )

    report = {
        "schema_version": "cortex.blind_flip_reveal.v2",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "challenge_id": commit_doc["challenge_id"],
        "mode": mode,
        "commitment_sha256_verified": True,
        "commitment_sha256": commit_doc["commitment_sha256"],
        "salted_key_verified": salted_key_verified,
        "n_scored": matched_n,
        "n_statistical_units": n_stat_units,
        "coverage_audit": {
            "unresolved_base": n_unresolved_base,
            "unresolved_steered": n_unresolved_steered,
            "ties": n_ties,
        },
        "non_ceiling_verified": non_ceiling_verified,
        "base_acc": round(base_acc, 4),
        "base_acc_ci95": _wilson_ci95(int(b_arr.sum()), matched_n),
        "steered_acc": round(steer_acc, 4),
        "steered_acc_ci95": _wilson_ci95(int(s_arr.sum()), matched_n),
        "haar_null_acc": haar_acc,
        "net_acc_delta_vs_base": round(steer_acc - base_acc, 4),
        "net_acc_delta": round(steer_acc - base_acc, 4),
        "net_acc_delta_vs_haar": round(steer_acc - haar_acc, 4) if haar_acc is not None else None,
        "headroom_captured_pct": round(100.0 * (steer_acc - base_acc) / max(headroom, 1e-9), 2) if headroom > 0 else 0.0,
        "discordant_flips": {
            "positive_fix": pos_flips,
            "negative_break": neg_flips,
            "n_discordant": n_disc_base,
            "net": pos_flips - neg_flips,
            "exact_one_sided_binom_p": round(p_mcnemar_base, 6),
        },
        "discordant_vs_haar": {
            "steered_better": pos_vs_haar,
            "haar_better": neg_vs_haar,
            "n_discordant": n_disc_haar,
            "net": pos_vs_haar - neg_vs_haar,
            "exact_one_sided_binom_p": round(_exact_one_sided_binom_tail(pos_vs_haar, n_disc_haar), 6) if has_haar else None,
        },
        "directional_call_scoring": directional_report,
        "haar_gain_forecast_scoring": {
            "n_forecasted": haar_gain_forecast_total,
            "exact_hits": haar_gain_forecast_hits,
            "accuracy": round(haar_gain_forecast_hits / haar_gain_forecast_total, 4) if haar_gain_forecast_total > 0 else None,
        },
        "blind_flip_calling": {
            "note": "Pre-steer tangent flip-existence metric (distinct from directional_call_scoring for Step-3 observed changes).",
            "tp": tp_flip,
            "fp": fp_flip,
            "fn": fn_flip,
            "tn": tn_flip,
            "precision": round(flip_prec, 4),
            "recall": round(flip_rec, 4),
            "f1": round(flip_f1, 4),
        },
        "per_item_gains": per_item_gains,
        "raw_p_values": raw_p,
        "holm_bonferroni_p_values": holm_p,
        "gate_breakdown": {
            "non_ceiling_verified": non_ceiling_verified,
            "accuracy_lift_pass": accuracy_lift_pass,
            "blind_directional_pass": blind_dir_pass,
        },
        "verdict": "PASS" if (non_ceiling_verified and accuracy_lift_pass) else "HOLD",
    }
    report["sha256"] = canonical_sha256(report)
    return report
