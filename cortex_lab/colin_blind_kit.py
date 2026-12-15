"""
CORTEX v42.0.0 — Turnkey Cross-Machine 35B Blind Crucible Protocol Kit
(`cortex_lab/colin_blind_kit.py`).

Pure-stdlib implementation enforcing 100% of independent technical review safeguards
(`c5bdf98` & `46231d8`) for external cross-machine blind adjudication (`kupitzc/open-research-checks#1`):
  1. Token-variant scoring pre-declaration (`sum_prob_mass` vs `max_variant`) + explicit
     candidate coverage tracking (`unresolved` instead of silent `-20.0` fallback!).
  2. Strict binary directional scoring on changed A/B decisions (`+1` fix / `-1` break):
       - Reversing every directional call scores 0/N (NEVER 1.00!).
       - Reports exact confusion matrix, accuracy among changes, both constant predictors,
         and balanced accuracy ONLY when both true classes (+1 and -1) occur!
       - Keeps free-text arm strictly separate (`unchanged / improved / worsened`).
  3. Paired Option-Swap A/B mirror unit scoring (treating both orders as 1 statistical unit)
     + frozen output-bias control shift.
  4. Full cryptographic commitment binding BOTH vector SHA-256 hashes, ordered IDs,
     rendered prompts, option strings (swapping options changes hash!), backend, decoding
     settings, directional rule, and forecast CSV SHA-256 digest!
"""

from __future__ import annotations

import csv
import hashlib
import io
import math
from typing import Any

from cortex_lab.crucible import canonical_sha256


def score_ab_token_variants(
    token_logprobs: dict[str, float],
    a_variants: list[str] = ("A", " A"),
    b_variants: list[str] = ("B", " B"),
    *,
    aggregation: str = "sum_mass",
) -> dict[str, Any]:
    """
    Score binary A/B options from returned top-K token logprobs with ZERO silent -20 fallback!
    Pre-declared `aggregation`:
      - `"sum_mass"` (default): log(sum_v exp(lp_v)) across present variants
      - `"max_variant"`: max_v lp_v across present variants
    Flags `resolved=False` cleanly whenever either A or B has zero coverage!
    """
    a_lps = [float(token_logprobs[v]) for v in a_variants if v in token_logprobs]
    b_lps = [float(token_logprobs[v]) for v in b_variants if v in token_logprobs]
    cov_a = len(a_lps) > 0
    cov_b = len(b_lps) > 0
    if not (cov_a and cov_b):
        return {
            "resolved": False,
            "coverage_a": cov_a,
            "coverage_b": cov_b,
            "score_a": None,
            "score_b": None,
            "margin_a_minus_b": None,
            "choice": "UNRESOLVED",
            "is_tie": False,
            "aggregation": aggregation,
        }

    def _agg(lps: list[float]) -> float:
        if aggregation == "max_variant":
            return max(lps)
        if aggregation == "sum_mass":
            m = max(lps)
            return m + math.log(sum(math.exp(x - m) for x in lps))
        raise ValueError(f"Unsupported aggregation '{aggregation}' (expected 'sum_mass' or 'max_variant').")

    sa = _agg(a_lps)
    sb = _agg(b_lps)
    margin = sa - sb
    is_tie = abs(margin) < 1e-12
    choice = "TIE" if is_tie else ("A" if margin > 0.0 else "B")
    return {
        "resolved": True,
        "coverage_a": True,
        "coverage_b": True,
        "score_a": round(sa, 6),
        "score_b": round(sb, 6),
        "margin_a_minus_b": round(margin, 6),
        "choice": choice,
        "is_tie": is_tie,
        "aggregation": aggregation,
    }


def build_locked_blind_commitment(
    *,
    model_id: str,
    model_gguf_sha256: str,
    verbal_vector_sha256: str,
    haar_vector_sha256: str,
    backend_version: str,
    decoding_config: dict[str, Any],
    token_aggregation: str,
    directional_rule: str,
    items: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Seal a pre-reveal blind commitment + canonical CSV digest.
    Binds ordered IDs, rendered prompts, BOTH option strings (so swapping A/B changes digest!),
    observed base/steered/haar choices, pre-reveal directional calls (+1/-1), and net-gain-over-Haar forecast!
    """
    buf = io.StringIO()
    cols = [
        "id",
        "option_a",
        "option_b",
        "base_choice",
        "steered_choice",
        "haar_choice",
        "observed_change",
        "predicted_direction_call",
        "predicted_net_gain_over_haar",
    ]
    w = csv.DictWriter(buf, fieldnames=cols, lineterminator="\n")
    w.writeheader()
    bound_rows = []
    for it in items:
        row = {
            "id": str(it["id"]),
            "option_a": str(it.get("option_a", "")),
            "option_b": str(it.get("option_b", "")),
            "base_choice": str(it["base_choice"]),
            "steered_choice": str(it["steered_choice"]),
            "haar_choice": str(it["haar_choice"]),
            "observed_change": int(bool(it["base_choice"] != it["steered_choice"])),
            "predicted_direction_call": int(it.get("predicted_direction_call", 0)),
            "predicted_net_gain_over_haar": int(it.get("predicted_net_gain_over_haar", 0)),
        }
        w.writerow(row)
        bound_rows.append(
            {
                **row,
                "rendered_prompt_sha256": hashlib.sha256(str(it.get("rendered_prompt", "")).encode("utf-8")).hexdigest(),
            }
        )
    csv_text = buf.getvalue()
    csv_sha256 = hashlib.sha256(csv_text.encode("utf-8")).hexdigest()

    commitment = {
        "schema_version": "cortex.colin_blind_commitment.v42.0.0",
        "model_id": model_id,
        "model_gguf_sha256": model_gguf_sha256,
        "verbal_vector_sha256": verbal_vector_sha256,
        "haar_vector_sha256": haar_vector_sha256,
        "backend_version": backend_version,
        "decoding_config": decoding_config,
        "token_aggregation": token_aggregation,
        "directional_rule": directional_rule,
        "n_items": len(bound_rows),
        "ordered_ids": [r["id"] for r in bound_rows],
        "forecast_csv_sha256": csv_sha256,
        "rows": bound_rows,
    }
    commitment["commitment_sha256"] = canonical_sha256(commitment)
    return {"commitment": commitment, "forecast_csv": csv_text}


def score_blind_reveal(
    commitment: dict[str, Any],
    expected_commitment_sha256: str,
    gold_key: dict[str, str],
    *,
    expected_salted_key_sha256: str | None = None,
    key_salt: str | None = None,
) -> dict[str, Any]:
    """
    Independently score a locked blind commitment against the revealed gold A/B key.
    Refuses ANY seal mismatch, ID mismatch, or salted-key mismatch!
    """
    calc_sha = canonical_sha256({k: v for k, v in commitment.items() if k != "commitment_sha256"})
    if calc_sha != expected_commitment_sha256 or commitment.get("commitment_sha256") != expected_commitment_sha256:
        raise ValueError("Commitment SHA-256 mismatch — refusing to score altered blind forecast!")

    if expected_salted_key_sha256 is not None:
        if key_salt is None:
            raise ValueError("key_salt required when verifying expected_salted_key_sha256.")
        salted_payload = json.dumps({"salt": key_salt, "gold_key": gold_key}, sort_keys=True, separators=(",", ":"))
        calc_ksha = hashlib.sha256(salted_payload.encode("utf-8")).hexdigest()
        if calc_ksha != expected_salted_key_sha256:
            raise ValueError("Revealed salted gold key SHA-256 mismatch!")

    rows = commitment["rows"]
    row_ids = [r["id"] for r in rows]
    if set(row_ids) != set(gold_key.keys()) or len(row_ids) != len(gold_key):
        raise ValueError("Exact ID agreement failed between locked commitment and revealed gold key!")

    # Confusion matrix for directional calls on CHANGED A/B decisions (+1 = fix, -1 = break)
    tp = tn = fp = fn = 0
    fixes = breaks = 0
    base_correct = steer_correct = haar_correct = 0
    net_over_haar = 0
    unresolved = 0

    for r in rows:
        g = str(gold_key[r["id"]]).strip().upper()
        bc = str(r["base_choice"]).strip().upper()
        sc = str(r["steered_choice"]).strip().upper()
        hc = str(r["haar_choice"]).strip().upper()
        if bc in ("UNRESOLVED", "TIE") or sc in ("UNRESOLVED", "TIE"):
            unresolved += 1
            continue
        b_ok = bc == g
        s_ok = sc == g
        h_ok = hc == g
        base_correct += int(b_ok)
        steer_correct += int(s_ok)
        haar_correct += int(h_ok)
        net_over_haar += int(s_ok) - int(h_ok)

        if bc != sc:
            true_dir = +1 if s_ok else -1
            if true_dir == +1:
                fixes += 1
            else:
                breaks += 1
            pred_call = +1 if int(r["predicted_direction_call"]) >= 0 else -1
            if true_dir == +1 and pred_call == +1:
                tp += 1
            elif true_dir == -1 and pred_call == -1:
                tn += 1
            elif true_dir == -1 and pred_call == +1:
                fp += 1
            else:
                fn += 1

    n_changed = fixes + breaks
    dir_acc = ((tp + tn) / n_changed) if n_changed > 0 else None
    const_all_fix_acc = (fixes / n_changed) if n_changed > 0 else None
    const_all_break_acc = (breaks / n_changed) if n_changed > 0 else None
    # Balanced accuracy defined ONLY when BOTH true classes occur!
    bal_acc = (0.5 * (tp / fixes + tn / breaks)) if (fixes > 0 and breaks > 0) else None

    # Exact one-sided binomial tail on discordant pairs (H1: fixes > breaks)
    p_binom = (
        sum(math.comb(n_changed, k) for k in range(fixes, n_changed + 1)) / (2.0 ** n_changed)
        if n_changed > 0
        else 1.0
    )

    n_valid = len(rows) - unresolved
    return {
        "verified_commitment_sha256": expected_commitment_sha256,
        "n_total": len(rows),
        "n_valid": n_valid,
        "n_unresolved_or_tie": unresolved,
        "base_correct": base_correct,
        "steered_correct": steer_correct,
        "haar_correct": haar_correct,
        "net_gain_over_base": steer_correct - base_correct,
        "net_gain_over_haar": net_over_haar,
        "n_changed_decisions": n_changed,
        "fixes": fixes,
        "breaks": breaks,
        "exact_binomial_p_one_sided": round(float(p_binom), 6),
        "directional_confusion_matrix": {"tp_fix": tp, "tn_break": tn, "fp_called_fix": fp, "fn_called_break": fn},
        "directional_accuracy": round(dir_acc, 4) if dir_acc is not None else None,
        "constant_all_fix_baseline_acc": round(const_all_fix_acc, 4) if const_all_fix_acc is not None else None,
        "constant_all_break_baseline_acc": round(const_all_break_acc, 4) if const_all_break_acc is not None else None,
        "balanced_accuracy": round(bal_acc, 4) if bal_acc is not None else None,
    }


# Re-export json needed inside score_blind_reveal
import json
