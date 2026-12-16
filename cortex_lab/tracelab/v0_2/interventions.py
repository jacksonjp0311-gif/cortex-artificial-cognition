"""
TraceLab v0.2 Pre-Committed Causal Interventions & Collapsed-State Auditor (Section D).
=======================================================================================
Implements EVERY Section D intervention & tracking requirement on a frozen panel:
  1. Decodes entity identity at every step `t = 0..T` (`step_entity_trace`).
  2. FREEZES per-case flip predictions BEFORE running ANY intervention and commits
     their canonical SHA-256 digest (`pre_committed_predictions_sha256`).
  3. Runs ALL 6 causal controls:
       - `path_state_swap_flip`: replace `h_{k+1}` with `relevant_flip` donor state ->
         predicts BOTH binary sign flip AND exact new endpoint `e1`!
       - `path_state_swap_same_sign`: replace `h_{k+1}` with `same_sign_relevant` donor ->
         predicts binary sign STAYS FIXED while exact endpoint flips `e0 -> e2`!
         (Catches hidden routing errors that binary sign accuracy masks!)
       - `irrelevant_swap`: replace `h_{k+1}` with `irrelevant_swap` donor ->
         predicts ZERO sign flip and ZERO endpoint flip!
       - `sham`: identity intervention (`max_abs_logit_diff == 0.0`)!
       - `matched_random_perturbation`: norm-matched random orthogonal perturbation to `h_{k+1}`!
       - `zero_steps`: bypasses recurrence (`T = 0`)!
       - `shorter_loop`: truncates recurrence to `T = depth - 1` (one step short of true depth)!
  4. Runs an explicit `collapsed_state_audit` checking mean cosine similarity between
     `h_final` of DIFFERENT endpoints sharing the SAME binary sign (detecting state collapse!).
"""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .benchmark import LABEL_POS
from .models import TraceRecurrentReader, collate_clean_inputs


@torch.no_grad()
def run_section_d_interventions(
    model: TraceRecurrentReader,
    groups: list[dict[str, Any]],
    *,
    seed: int = 202644,
    max_cases: int = 256,
) -> dict[str, Any]:
    """Run pre-committed causal interventions + step entity tracing + collapsed-state test."""
    t0 = time.perf_counter()
    model.eval()
    sub = groups[:max_cases]
    n = len(sub)

    # 1. Baseline forward traces on base, relevant_flip, same_sign_relevant, irrelevant_swap
    b_base = collate_clean_inputs([g["variants"]["base"]["input"] for g in sub])
    b_rel = collate_clean_inputs([g["variants"]["relevant_flip"]["input"] for g in sub])
    b_same = collate_clean_inputs([g["variants"]["same_sign_relevant"]["input"] for g in sub])
    b_irr = collate_clean_inputs([g["variants"]["irrelevant_swap"]["input"] for g in sub])

    out_base = model(b_base, return_trace=True)
    out_rel = model(b_rel, return_trace=True)
    out_same = model(b_same, return_trace=True)
    out_irr = model(b_irr, return_trace=True)

    pred_base = out_base["logits"].argmax(dim=-1).tolist()
    end_base = out_base["endpoint_logits"].argmax(dim=-1).tolist()

    # Step-by-step entity decoding accuracy along true forward path!
    step_hits_by_pos: list[int] = []
    step_tot_by_pos: list[int] = []
    for i, g in enumerate(sub):
        true_path = g["variants"]["base"]["gold"]["path"]
        for t_pos, true_node in enumerate(true_path):
            if t_pos >= len(out_base["step_entity_logits"]):
                break
            while len(step_hits_by_pos) <= t_pos:
                step_hits_by_pos.append(0)
                step_tot_by_pos.append(0)
            dec_id = int(out_base["step_entity_logits"][t_pos][i].argmax().item())
            step_hits_by_pos[t_pos] += int(dec_id == true_node)
            step_tot_by_pos[t_pos] += 1
    step_decode_acc = {
        f"step_{t}": round(step_hits_by_pos[t] / max(1, step_tot_by_pos[t]), 4)
        for t in range(len(step_tot_by_pos))
    }

    # 2. FREEZE per-case intervention predictions BEFORE running any intervention!
    frozen_preds: list[dict[str, Any]] = []
    for i, g in enumerate(sub):
        gb = g["variants"]["base"]["gold"]
        gr = g["variants"]["relevant_flip"]["gold"]
        gs = g["variants"]["same_sign_relevant"]["gold"]
        frozen_preds.append(
            {
                "case_idx": i,
                "depth": g["depth"],
                "swap_step": g["edit_step"] + 1,
                "base_pred_label": pred_base[i],
                "base_pred_endpoint": end_base[i],
                "pred_rel_swap_flips_sign": True,
                "pred_rel_swap_target_label": gr["label"],
                "pred_rel_swap_target_endpoint": gr["endpoint"],
                "pred_same_sign_swap_flips_sign": False,
                "pred_same_sign_swap_target_label": gs["label"],
                "pred_same_sign_swap_target_endpoint": gs["endpoint"],
                "pred_irr_swap_flips_sign": False,
                "pred_irr_swap_target_endpoint": gb["endpoint"],
            }
        )
    frozen_sha = hashlib.sha256(json.dumps(frozen_preds, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()

    # 3. Execute ALL causal interventions grouped by swap step `k + 1` (each graph intervenes right after step k!)
    rng = torch.Generator().manual_seed(seed)
    rel_lbl_hits = rel_end_hits = 0
    same_lbl_fixed = same_end_hits = 0
    irr_lbl_same = irr_end_same = 0
    sham_max_diff = 0.0
    rand_lbl_same = rand_end_same = 0
    zero_lbl_hits = short_lbl_hits = 0
    per_row_records: list[dict[str, Any]] = []

    for i, g in enumerate(sub):
        k_int = int(g["edit_step"]) + 1  # state AFTER executing stage k edge swap!
        d_true = int(g["depth"])
        b1 = collate_clean_inputs([g["variants"]["base"]["input"]])
        donor_rel_h = out_rel["step_h"][k_int][i : i + 1]
        donor_same_h = out_same["step_h"][k_int][i : i + 1]
        donor_irr_h = out_irr["step_h"][k_int][i : i + 1]
        base_h = out_base["step_h"][k_int][i : i + 1]

        # Norm-matched random orthogonal perturbation matching ||donor_rel_h - base_h||
        diff_norm = float(torch.norm(donor_rel_h - base_h).item())
        noise = torch.randn(base_h.shape, generator=rng)
        noise = noise - (noise * base_h).sum(dim=-1, keepdim=True) * base_h
        noise = F.normalize(noise, dim=-1) * diff_norm

        o_rel_int = model(b1, intervention={"step": k_int, "kind": "replace_h", "donor_h": donor_rel_h})
        o_same_int = model(b1, intervention={"step": k_int, "kind": "replace_h", "donor_h": donor_same_h})
        o_irr_int = model(b1, intervention={"step": k_int, "kind": "replace_h", "donor_h": donor_irr_h})
        o_sham = model(b1, intervention={"step": k_int, "kind": "sham"})
        o_rand = model(b1, intervention={"step": k_int, "kind": "add_delta_h", "delta_h": noise})
        o_zero = model(b1, zero_steps=True)
        o_short = model(b1, max_steps_override=max(0, d_true - 1))

        sham_diff = float((o_sham["logits"] - out_base["logits"][i : i + 1]).abs().max().item())
        sham_max_diff = max(sham_max_diff, sham_diff)

        p_rel_l = int(o_rel_int["logits"].argmax(dim=-1).item())
        p_rel_e = int(o_rel_int["endpoint_logits"].argmax(dim=-1).item())
        p_same_l = int(o_same_int["logits"].argmax(dim=-1).item())
        p_same_e = int(o_same_int["endpoint_logits"].argmax(dim=-1).item())
        p_irr_l = int(o_irr_int["logits"].argmax(dim=-1).item())
        p_irr_e = int(o_irr_int["endpoint_logits"].argmax(dim=-1).item())
        p_rand_l = int(o_rand["logits"].argmax(dim=-1).item())
        p_rand_e = int(o_rand["endpoint_logits"].argmax(dim=-1).item())
        p_zero_l = int(o_zero["logits"].argmax(dim=-1).item())
        p_short_l = int(o_short["logits"].argmax(dim=-1).item())

        fp = frozen_preds[i]
        gb = g["variants"]["base"]["gold"]
        rel_lbl_hits += int(p_rel_l == fp["pred_rel_swap_target_label"])
        rel_end_hits += int(p_rel_e == fp["pred_rel_swap_target_endpoint"])
        same_lbl_fixed += int(p_same_l == fp["pred_same_sign_swap_target_label"])
        same_end_hits += int(p_same_e == fp["pred_same_sign_swap_target_endpoint"])
        irr_lbl_same += int(p_irr_l == gb["label"])
        irr_end_same += int(p_irr_e == gb["endpoint"])
        rand_lbl_same += int(p_rand_l == gb["label"])
        rand_end_same += int(p_rand_e == gb["endpoint"])
        zero_lbl_hits += int(p_zero_l == gb["label"])
        short_lbl_hits += int(p_short_l == gb["label"])

        if i < 24:
            per_row_records.append(
                {
                    "case_idx": i,
                    "depth": d_true,
                    "swap_step": k_int,
                    "base_logits": [round(float(x), 4) for x in out_base["logits"][i].tolist()],
                    "base_stop_step": round(float(out_base["expected_stop_step"][i].item()), 3),
                    "gold_base": [gb["label"], gb["endpoint"]],
                    "rel_swap_obs": [p_rel_l, p_rel_e],
                    "rel_swap_gold": [fp["pred_rel_swap_target_label"], fp["pred_rel_swap_target_endpoint"]],
                    "same_sign_obs": [p_same_l, p_same_e],
                    "same_sign_gold": [fp["pred_same_sign_swap_target_label"], fp["pred_same_sign_swap_target_endpoint"]],
                    "irr_swap_obs": [p_irr_l, p_irr_e],
                }
            )

    # 4. Collapsed-State Test: compare `h_final` of `base` vs `same_sign_relevant`
    # (same binary sign, DIFFERENT true path & endpoint!) AND `base` vs `relevant_flip` (opposite sign)!
    h_b = F.normalize(out_base["h_final"], dim=-1)
    h_s = F.normalize(out_same["h_final"], dim=-1)
    h_r = F.normalize(out_rel["h_final"], dim=-1)
    cos_same_sign_diff_end = float((h_b * h_s).sum(dim=-1).mean().item())
    cos_opp_sign_diff_end = float((h_b * h_r).sum(dim=-1).mean().item())
    state_collapsed = bool(cos_same_sign_diff_end > 0.75)

    return {
        "n_cases": n,
        "pre_committed_predictions_sha256": frozen_sha,
        "step_entity_decode_acc": step_decode_acc,
        "sham_max_abs_logit_diff": round(sham_max_diff, 8),
        "path_state_swap_flip": {
            "sign_match_rate": round(rel_lbl_hits / n, 4),
            "exact_endpoint_match_rate": round(rel_end_hits / n, 4),
        },
        "path_state_swap_same_sign_diff_endpoint": {
            "sign_kept_fixed_rate": round(same_lbl_fixed / n, 4),
            "new_endpoint_reached_rate": round(same_end_hits / n, 4),
        },
        "irrelevant_swap_preservation": {
            "sign_preserved_rate": round(irr_lbl_same / n, 4),
            "endpoint_preserved_rate": round(irr_end_same / n, 4),
        },
        "matched_random_perturbation": {
            "sign_preserved_rate": round(rand_lbl_same / n, 4),
            "endpoint_preserved_rate": round(rand_end_same / n, 4),
        },
        "zero_steps_ablation_acc": round(zero_lbl_hits / n, 4),
        "shorter_loop_ablation_acc": round(short_lbl_hits / n, 4),
        "collapsed_state_test": {
            "mean_cos_same_sign_different_endpoint": round(cos_same_sign_diff_end, 4),
            "mean_cos_opposite_sign_different_endpoint": round(cos_opp_sign_diff_end, 4),
            "collapsed_flag": state_collapsed,
        },
        "sample_rows": per_row_records,
        "runtime_sec": round(time.perf_counter() - t0, 2),
    }
