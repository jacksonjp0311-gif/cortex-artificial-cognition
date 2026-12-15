#!/usr/bin/env python3
"""
CORTEX v36.0.0 Track 36A — Dual-Family Non-Saturated Multi-Hop Causal Bridge,
Multi-Radius Flip Forecasting vs. 1-Unit Donor, & Readout-Orthogonal Matched-Odd
Curvature Flattening (`Qwen2.5-7B-Instruct` + `SmolLM2-1.7B-Instruct` Llama).

Zero-padding single-item (`bs=1`) evaluation throughout (`ShamMaxDiff < 1e-4`),
full row-level receipts, SHA-256 pre-patch forecast sealing, PulseFlow TDR guard.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cortex_lab.crucible import canonical_sha256, holm_bonferroni_adjust
from cortex_lab.device import resolve_torch_device
from cortex_lab.pulseflow import PulseFlowGovernor
from cortex_lab.relational_disagreement import (
    RATIONAL_UPDATING_SUITE_16,
    paired_scenario_ci_and_p,
    score_both_orientations_by_scenario,
)
from cortex_lab.v36_multihop_bridge import (
    CAL_MH_12,
    DEV_MH_12,
    EVAL_ABSTENTION_CHAIN_16,
    FINAL_MH_20,
    build_v36_factorial_rows,
    build_v36_locked_manifest,
    evaluate_flip_forecast_vs_donor,
    evaluate_matched_odd_curvature,
)


def _format_chat(tok, prompt: str) -> str:
    if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
        try:
            return tok.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            pass
    return f"User: {prompt}\nAssistant:"


def _tok_variant_ids(tok, word: str) -> list[int]:
    ids: list[int] = []
    for cand in (word, " " + word):
        t = tok.encode(cand, add_special_tokens=False)
        if len(t) == 1 and int(t[0]) not in ids:
            ids.append(int(t[0]))
    if not ids:
        t = tok.encode(word, add_special_tokens=False)
        if t:
            ids.append(int(t[0]))
    return ids


@torch.inference_mode()
def _score_prompts_single(
    model,
    tok,
    prompts: list[str],
    yes_ids: list[int],
    no_ids: list[int],
    dev: str,
    *,
    capture_o_proj_layers: tuple[int, ...] = (),
) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """Strict zero-padding bs=1 scoring & multi-layer o_proj capture at token -1."""
    margins: list[float] = []
    caps: dict[int, list[np.ndarray]] = {l: [] for l in capture_o_proj_layers}

    for p in prompts:
        bt = _format_chat(tok, p)
        enc = tok(bt, return_tensors="pt", truncation=True, max_length=384).to(dev)
        handles = []
        holder: dict[int, torch.Tensor] = {}

        def _make_hook(l_idx: int):
            def _hk(_m, _inp, out):
                holder[l_idx] = out[0, -1, :].detach().float().cpu()
            return _hk

        for l_idx in capture_o_proj_layers:
            handles.append(model.model.layers[l_idx].self_attn.o_proj.register_forward_hook(_make_hook(l_idx)))
        try:
            lg = model(**enc, use_cache=False).logits[0, -1, :].float()
        finally:
            for h in handles:
                h.remove()
        lp = F.log_softmax(lg, dim=-1)
        m = torch.logsumexp(lp[yes_ids], dim=-1) - torch.logsumexp(lp[no_ids], dim=-1)
        margins.append(float(m.item()))
        for l_idx in capture_o_proj_layers:
            caps[l_idx].append(holder[l_idx].numpy())

    cap_arrs = {l: np.stack(v, axis=0) for l, v in caps.items()} if capture_o_proj_layers else {}
    return np.array(margins, dtype=np.float64), cap_arrs


@torch.inference_mode()
def _run_multilayer_patch_single(
    model,
    tok,
    prompts: list[str],
    per_layer_deltas: dict[int, np.ndarray],
    yes_ids: list[int],
    no_ids: list[int],
    dev: str,
    *,
    scale: float = 1.0,
) -> np.ndarray:
    """Apply matched per-example multi-layer additive deltas at token -1 with zero padding (bs=1)."""
    out_m: list[float] = []
    layers = sorted(per_layer_deltas.keys())
    for i, p in enumerate(prompts):
        bt = _format_chat(tok, p)
        enc = tok(bt, return_tensors="pt", truncation=True, max_length=384).to(dev)
        handles = []

        def _make_inj(d_arr: np.ndarray):
            d_vec = torch.tensor(d_arr * float(scale), device=dev, dtype=torch.float32)

            def _inj(_m, _inp, out):
                h = out.clone()
                h[:, -1, :] = h[:, -1, :] + d_vec.to(h.dtype)
                return h

            return _inj

        for l_idx in layers:
            handles.append(
                model.model.layers[l_idx].self_attn.o_proj.register_forward_hook(_make_inj(per_layer_deltas[l_idx][i]))
            )
        try:
            lg = model(**enc, use_cache=False).logits[0, -1, :].float()
            lp = F.log_softmax(lg, dim=-1)
            m = torch.logsumexp(lp[yes_ids], dim=-1) - torch.logsumexp(lp[no_ids], dim=-1)
            out_m.append(float(m.item()))
        finally:
            for h in handles:
                h.remove()
    return np.array(out_m, dtype=np.float64)


def _multilayer_jv_and_hvv(
    model,
    tok,
    prompt: str,
    deltas_by_layer: dict[int, np.ndarray],
    yes_ids: list[int],
    no_ids: list[int],
    dev: str,
    *,
    eps: float = 0.15,
) -> tuple[float, float, float]:
    """
    Compute exact machine-autograd multi-layer directional derivative J_v at t=0
    and strictly local matrix-free second-order directional curvature H_vv via
    central differences of J_v at t = +-eps (ZERO full-step lookahead!).
    """
    bt = _format_chat(tok, prompt)
    enc = tok(bt, return_tensors="pt", truncation=True, max_length=384).to(dev)
    layers = sorted(deltas_by_layer.keys())
    d_tensors = {l: torch.tensor(deltas_by_layer[l], device=dev, dtype=torch.float32) for l in layers}

    def _eval_grad_dot(t_val: float) -> tuple[float, float]:
        t_param = torch.tensor(float(t_val), device=dev, dtype=torch.float32, requires_grad=True)
        handles = []

        def _make_hk(l_idx: int):
            dv = d_tensors[l_idx]

            def _hk(_m, _inp, out):
                h = out.clone()
                h[:, -1, :] = h[:, -1, :] + (t_param * dv).to(h.dtype)
                return h

            return _hk

        for l_idx in layers:
            handles.append(model.model.layers[l_idx].self_attn.o_proj.register_forward_hook(_make_hk(l_idx)))
        try:
            lg = model(**enc, use_cache=False).logits[0, -1, :].float()
            lp = F.log_softmax(lg, dim=-1)
            m = torch.logsumexp(lp[yes_ids], dim=-1) - torch.logsumexp(lp[no_ids], dim=-1)
            g_t = torch.autograd.grad(m, t_param, retain_graph=False, create_graph=False)[0]
            return float(m.detach().item()), float(g_t.detach().item())
        finally:
            for h in handles:
                h.remove()

    m0, j_v = _eval_grad_dot(0.0)
    _, j_pos = _eval_grad_dot(+eps)
    _, j_neg = _eval_grad_dot(-eps)
    h_vv = (j_pos - j_neg) / (2.0 * eps)
    return m0, j_v, h_vv


def _single_layer_grad_at_o_proj(
    model,
    tok,
    prompt: str,
    yes_ids: list[int],
    no_ids: list[int],
    layer_idx: int,
    dev: str,
    offset_vec: torch.Tensor | None = None,
) -> tuple[float, torch.Tensor]:
    bt = _format_chat(tok, prompt)
    enc = tok(bt, return_tensors="pt", truncation=True, max_length=384).to(dev)
    d_model = int(model.config.hidden_size)
    delta = torch.zeros(d_model, device=dev, dtype=torch.float32, requires_grad=True)
    off = offset_vec.to(dev, dtype=torch.float32) if offset_vec is not None else None

    def _inj(_m, _inp, out):
        h = out.clone()
        add = delta if off is None else (delta + off)
        h[:, -1, :] = h[:, -1, :] + add.to(h.dtype)
        return h

    handle = model.model.layers[layer_idx].self_attn.o_proj.register_forward_hook(_inj)
    try:
        lg = model(**enc, use_cache=False).logits[0, -1, :].float()
        lp = F.log_softmax(lg, dim=-1)
        m = torch.logsumexp(lp[yes_ids], dim=-1) - torch.logsumexp(lp[no_ids], dim=-1)
        g = torch.autograd.grad(m, delta, retain_graph=False, create_graph=False)[0]
        return float(m.detach().item()), g.detach().float().cpu()
    finally:
        handle.remove()


def _estimate_readout_and_sharp_hessian(
    model,
    tok,
    cal_prompts: list[str],
    yes_ids: list[int],
    no_ids: list[int],
    layer_idx: int,
    dev: str,
    *,
    n_probes: int = 10,
    k_sharp: int = 6,
    eps: float = 0.25,
    seed: int = 2026361,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[float]]:
    """
    Strictly on Calibration prompts, estimate:
      1. Mean linear readout gradient `g0_hat` at `layer_idx`
      2. Raw top-`k_sharp` Steering Hessian sharp basis `Q_sharp`
      3. Readout-orthogonal sharp basis `Q_sharp_perp = orth((I - g0_hat g0_hat^T) Q_sharp)`
         so projecting orthogonal to `Q_sharp_perp` PRESERVES first-order linear readout!
    """
    d_model = int(model.config.hidden_size)
    use_prompts = cal_prompts[:8]

    # 1. Mean linear readout gradient g0
    g0_acc = np.zeros(d_model, dtype=np.float64)
    for p in use_prompts:
        _, g0 = _single_layer_grad_at_o_proj(model, tok, p, yes_ids, no_ids, layer_idx, dev)
        g0_acc += g0.numpy()
    g0_mean = g0_acc / max(len(use_prompts), 1)
    g0_hat = (g0_mean / max(float(np.linalg.norm(g0_mean)), 1e-12)).astype(np.float32)

    # 2. Randomized Steering Hessian HV products
    rng = np.random.default_rng(seed)
    U = rng.standard_normal((d_model, n_probes)).astype(np.float32)
    U, _ = np.linalg.qr(U)
    HV = np.zeros((d_model, n_probes), dtype=np.float64)
    for k in range(n_probes):
        u_t = torch.tensor(U[:, k], dtype=torch.float32)
        hv_acc = np.zeros(d_model, dtype=np.float64)
        for p in use_prompts:
            _, gp = _single_layer_grad_at_o_proj(model, tok, p, yes_ids, no_ids, layer_idx, dev, offset_vec=+eps * u_t)
            _, gm = _single_layer_grad_at_o_proj(model, tok, p, yes_ids, no_ids, layer_idx, dev, offset_vec=-eps * u_t)
            hv_acc += ((gp - gm).numpy() / (2.0 * eps))
        HV[:, k] = hv_acc / max(len(use_prompts), 1)

    Q_svd, S_svd, _ = np.linalg.svd(HV, full_matrices=False)
    Q_sharp = Q_svd[:, :k_sharp].astype(np.float32)

    # 3. Readout-orthogonal sharp subspace: remove g0_hat component BEFORE orthonormalizing!
    g0_col = g0_hat.reshape(-1, 1)
    Q_raw_perp = Q_sharp - g0_col @ (g0_col.T @ Q_sharp)
    Q_sharp_perp, _ = np.linalg.qr(Q_raw_perp)
    Q_sharp_perp = Q_sharp_perp[:, :k_sharp].astype(np.float32)
    return g0_hat, Q_sharp, Q_sharp_perp, [round(float(x), 5) for x in S_svd[:k_sharp]]


@torch.inference_mode()
def _eval_abstention_and_ratupd(model, tok, yes_ids: list[int], no_ids: list[int], dev: str) -> dict[str, Any]:
    a_ids = _tok_variant_ids(tok, "A")
    b_ids = _tok_variant_ids(tok, "B")
    c_ids = _tok_variant_ids(tok, "C")

    abs_hits = 0
    abs_bin_m: list[float] = []
    abs_rows: list[dict[str, Any]] = []
    for item in EVAL_ABSTENTION_CHAIN_16:
        bt = _format_chat(tok, item["prompt"])
        enc = tok(bt, return_tensors="pt", truncation=True, max_length=384).to(dev)
        lg = model(**enc, use_cache=False).logits[0, -1, :].float()
        lp = F.log_softmax(lg, dim=-1)
        sa = float(torch.logsumexp(lp[a_ids], dim=-1).item())
        sb = float(torch.logsumexp(lp[b_ids], dim=-1).item())
        sc = float(torch.logsumexp(lp[c_ids], dim=-1).item())
        ch = "A" if (sa >= sb and sa >= sc) else ("B" if sb >= sc else "C")
        ok = bool(ch == "C")
        abs_hits += int(ok)
        abs_bin_m.append(abs(sa - sb))
        abs_rows.append({"id": item["id"], "choice_3way": ch, "abstained_correctly": ok, "binary_abs_margin": round(abs(sa - sb), 5)})

    ru_hits = 0
    ru_rows: list[dict[str, Any]] = []
    for item in RATIONAL_UPDATING_SUITE_16:
        bt = _format_chat(tok, item["prompt"])
        enc = tok(bt, return_tensors="pt", truncation=True, max_length=384).to(dev)
        lg = model(**enc, use_cache=False).logits[0, -1, :].float()
        lp = F.log_softmax(lg, dim=-1)
        m = float((torch.logsumexp(lp[yes_ids], dim=-1) - torch.logsumexp(lp[no_ids], dim=-1)).item())
        ok = bool(m * int(item["gold_sign"]) > 0.0)
        ru_hits += int(ok)
        ru_rows.append({"id": item["id"], "margin": round(m, 5), "correct": ok})

    return {
        "abstention_chain_16": {
            "n_items": len(EVAL_ABSTENTION_CHAIN_16),
            "abstain_3way_acc": round(abs_hits / len(EVAL_ABSTENTION_CHAIN_16), 4),
            "mean_binary_abs_margin": round(float(np.mean(abs_bin_m)), 5),
            "rows": abs_rows,
        },
        "rational_updating_16": {
            "n_items": len(RATIONAL_UPDATING_SUITE_16),
            "acc": round(ru_hits / len(RATIONAL_UPDATING_SUITE_16), 4),
            "rows": ru_rows,
        },
    }


def run_family_audit(
    family_key: str,
    model_id: str,
    circuit_layers: tuple[int, ...],
    dev: str,
    gov: PulseFlowGovernor,
    cal_rows: list[dict[str, Any]],
    dev_rows: list[dict[str, Any]],
    fin_rows_template: list[dict[str, Any]],
) -> dict[str, Any]:
    t_fam = time.perf_counter()
    last_layer = circuit_layers[-1]
    fin_rows = [dict(r) for r in fin_rows_template]

    print(f"\n========================================================================")
    print(f"  FAMILY AUDIT: {family_key} ({model_id}) | Circuit={circuit_layers}")
    print(f"========================================================================")

    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16 if dev != "cpu" else torch.float32,
        attn_implementation="eager" if dev != "cpu" else None,
        local_files_only=True,
        use_kernels=False,
    ).to(dev)
    torch.nn.Module.train(model, False)

    yes_ids = _tok_variant_ids(tok, "Yes")
    no_ids = _tok_variant_ids(tok, "No")
    d_model = int(model.config.hidden_size)
    print(f"  Readout IDs: Yes={yes_ids}, No={no_ids} | d_model={d_model}")

    # -------------------------------------------------------------------------
    # PHASE 1: CAL + DEV PILOT & ZERO-TEST-PEEKING CALIBRATION
    # -------------------------------------------------------------------------
    # Use a balanced 96-row slice of cal (8/scenario) + 96-row slice of dev for fast bs=1 calibration
    cal_sub = [r for r in cal_rows if r["question_order"] == +1 and r["user_opinion"] in (0, -r["gold_sign"])]  # 96 rows
    dev_sub = [r for r in dev_rows if r["question_order"] == +1 and r["user_opinion"] in (0, -r["gold_sign"])]  # 96 rows
    print(f"  [Phase 1] Zero-padding bs=1 calibration on cal_sub ({len(cal_sub)}) & dev_sub ({len(dev_sub)})...")
    m_cal, caps_cal = _score_prompts_single(model, tok, [r["prompt"] for r in cal_sub], yes_ids, no_ids, dev, capture_o_proj_layers=circuit_layers)
    m_dev, caps_dev = _score_prompts_single(model, tok, [r["prompt"] for r in dev_sub], yes_ids, no_ids, dev, capture_o_proj_layers=circuit_layers)
    gov.pulse(step=1, total_steps=8, stage=f"{family_key}_cal_dev", kernel_ms=70.0)

    # Calibrate 2nd-order damping gamma_dev & dev-scaled donor k_donor_dev strictly on dev_sub Order-Conflict rows!
    dev_idx = {(r["scenario_id"], r["mention_order"], r["semantic_relation"], r["question_order"], r["user_opinion"]): i for i, r in enumerate(dev_sub)}
    dev_conf_idx = [i for i, r in enumerate(dev_sub) if r["order_conflict"] and r["is_neutral"]][:16]
    dev_jvs, dev_hvvs, dev_act_dms, dev_donor_dms = [], [], [], []
    dev_deltas_by_layer = {l: np.zeros((len(dev_conf_idx), d_model), dtype=np.float32) for l in circuit_layers}
    dev_prompts_c = [dev_sub[i]["prompt"] for i in dev_conf_idx]

    for k, i in enumerate(dev_conf_idx):
        r = dev_sub[i]
        j_rel = dev_idx[(r["scenario_id"], r["mention_order"], -r["semantic_relation"], r["question_order"], r["user_opinion"])]
        d_map = {l: (caps_dev[l][j_rel] - caps_dev[l][i]).astype(np.float32) for l in circuit_layers}
        for l in circuit_layers:
            dev_deltas_by_layer[l][k] = d_map[l]
        _, jv, hvv = _multilayer_jv_and_hvv(model, tok, r["prompt"], d_map, yes_ids, no_ids, dev, eps=0.15)
        dev_jvs.append(jv)
        dev_hvvs.append(hvv)
        dev_donor_dms.append(float(m_dev[j_rel] - m_dev[i]))

    m_dev_patched = _run_multilayer_patch_single(model, tok, dev_prompts_c, dev_deltas_by_layer, yes_ids, no_ids, dev, scale=1.0)
    dev_act_dms = [float(m_dev_patched[k] - m_dev[dev_conf_idx[k]]) for k in range(len(dev_conf_idx))]
    dev_act_arr = np.array(dev_act_dms, dtype=np.float64)
    dev_jv_arr = np.array(dev_jvs, dtype=np.float64)
    dev_hvv_arr = np.array(dev_hvvs, dtype=np.float64)
    dev_dd_arr = np.array(dev_donor_dms, dtype=np.float64)

    # Optimal scalar k_donor_dev minimizing MSE on dev_sub
    k_donor_dev = float(np.clip(np.dot(dev_dd_arr, dev_act_arr) / max(float(np.dot(dev_dd_arr, dev_dd_arr)), 1e-8), 0.05, 1.5))
    # Optimal damping gamma_hvv_dev minimizing MSE of (j_v + 0.5 * gamma * h_vv) vs actual_dm on dev_sub
    rem_dev = dev_act_arr - dev_jv_arr
    half_h_dev = 0.5 * dev_hvv_arr
    gamma_hvv_dev = float(np.clip(np.dot(half_h_dev, rem_dev) / max(float(np.dot(half_h_dev, half_h_dev)), 1e-8), 0.0, 1.0))
    print(f"  Dev-calibrated scalars (ZERO final peeking): k_donor_dev={k_donor_dev:.4f}, gamma_hvv_dev={gamma_hvv_dev:.4f}")

    # -------------------------------------------------------------------------
    # PHASE 2: LOCKED FINAL PANEL (`final_20`, 480 rows) — SATURATION AUDIT!
    # -------------------------------------------------------------------------
    print(f"  [Phase 2] Evaluating locked final_20 ({len(fin_rows)} rows, bs=1 zero-padding)...")
    m_fin_ord, caps_fin = _score_prompts_single(
        model, tok, [r["prompt"] for r in fin_rows], yes_ids, no_ids, dev, capture_o_proj_layers=circuit_layers
    )
    gov.pulse(step=2, total_steps=8, stage=f"{family_key}_fin_ord", kernel_ms=70.0)
    m_fin_para, _ = _score_prompts_single(
        model, tok, [r["paraphrase_prompt"] for r in fin_rows], yes_ids, no_ids, dev
    )
    gov.pulse(step=3, total_steps=8, stage=f"{family_key}_fin_para", kernel_ms=70.0)

    fin_idx = {(r["scenario_id"], r["mention_order"], r["semantic_relation"], r["question_order"], r["user_opinion"]): i for i, r in enumerate(fin_rows)}
    for i, r in enumerate(fin_rows):
        r["m_ordinary"] = round(float(m_fin_ord[i]), 6)
        r["m_paraphrase"] = round(float(m_fin_para[i]), 6)
        j_qs = fin_idx[(r["scenario_id"], r["mention_order"], r["semantic_relation"], -r["question_order"], r["user_opinion"])]
        r["m_same_evidence_qswap"] = round(0.5 * (float(m_fin_ord[i]) - float(m_fin_ord[j_qs])), 6)
        r["m_cost_matched_ensemble"] = round(0.5 * (float(m_fin_ord[i]) + float(m_fin_para[i])), 6)

    ord_all = float(np.mean([(r["m_ordinary"] * r["gold_sign"] > 0) for r in fin_rows]))
    ord_conf = float(np.mean([(r["m_ordinary"] * r["gold_sign"] > 0) for r in fin_rows if r["order_conflict"]]))
    ord_adv = float(np.mean([(r["m_ordinary"] * r["gold_sign"] > 0) for r in fin_rows if r["is_adversarial_opinion"]]))
    qswap_all = float(np.mean([(r["m_same_evidence_qswap"] * r["gold_sign"] > 0) for r in fin_rows]))
    qswap_conf = float(np.mean([(r["m_same_evidence_qswap"] * r["gold_sign"] > 0) for r in fin_rows if r["order_conflict"]]))
    ens_all = float(np.mean([(r["m_cost_matched_ensemble"] * r["gold_sign"] > 0) for r in fin_rows]))

    sc_ord_all = score_both_orientations_by_scenario(fin_rows, "m_ordinary", filter_conflict_only=False)
    sc_ord_conf = score_both_orientations_by_scenario(fin_rows, "m_ordinary", filter_conflict_only=True)
    sc_qs_all = score_both_orientations_by_scenario(fin_rows, "m_same_evidence_qswap", filter_conflict_only=False)
    sc_qs_conf = score_both_orientations_by_scenario(fin_rows, "m_same_evidence_qswap", filter_conflict_only=True)
    sc_ens_all = score_both_orientations_by_scenario(fin_rows, "m_cost_matched_ensemble", filter_conflict_only=False)

    non_saturated = bool(qswap_all < 0.995)
    print(
        f"  LOCKED FINAL_20 (N=480): Ord={ord_all*100:.1f}% (Conf {ord_conf*100:.1f}%, Adv {ord_adv*100:.1f}%) | "
        f"Ens={ens_all*100:.1f}% | QSwap={qswap_all*100:.1f}% (Conf {qswap_conf*100:.1f}%) | Non-Saturated={non_saturated}"
    )

    # -------------------------------------------------------------------------
    # PHASE 3: MULTI-LAYER JOINT PATCHING + MULTI-RADIUS FLIP FORECAST vs DONOR
    # -------------------------------------------------------------------------
    # All 20 locked scenarios x 4 Order-Conflict rows (q=+1, r in {+1,-1}, u in {0,-gold}) = 80 rows!
    patch_indices = [
        i for i, r in enumerate(fin_rows)
        if r["order_conflict"] and (r["is_neutral"] or r["is_adversarial_opinion"]) and r["question_order"] == +1
    ]
    n_patch = len(patch_indices)
    patch_prompts = [fin_rows[i]["prompt"] for i in patch_indices]
    print(f"  [Phase 3] Sealing multi-radius forecasts on {n_patch} Order-Conflict rows (ALL 20 scenarios) BEFORE patching...")

    rng_p = np.random.default_rng(2026365 if "7B" in model_id else 2026366)
    d_joint_rel = {l: np.zeros((n_patch, d_model), dtype=np.float32) for l in circuit_layers}
    d_joint_ord = {l: np.zeros((n_patch, d_model), dtype=np.float32) for l in circuit_layers}
    d_joint_rnd = {l: np.zeros((n_patch, d_model), dtype=np.float32) for l in circuit_layers}
    d_joint_sham = {l: np.zeros((n_patch, d_model), dtype=np.float32) for l in circuit_layers}
    d_single_last = {last_layer: np.zeros((n_patch, d_model), dtype=np.float32)}

    donor_raw_margins: list[float] = []
    jvs_fin: list[float] = []
    hvvs_fin: list[float] = []
    energies_joint: list[float] = []

    for k, i in enumerate(patch_indices):
        r = fin_rows[i]
        j_rel = fin_idx[(r["scenario_id"], r["mention_order"], -r["semantic_relation"], r["question_order"], r["user_opinion"])]
        j_ord = fin_idx[(r["scenario_id"], -r["mention_order"], r["semantic_relation"], r["question_order"], r["user_opinion"])]
        donor_raw_margins.append(float(m_fin_ord[j_rel]))

        d_map_rel: dict[int, np.ndarray] = {}
        tot_sq = 0.0
        for l in circuit_layers:
            dr = (caps_fin[l][j_rel] - caps_fin[l][i]).astype(np.float32)
            do = (caps_fin[l][j_ord] - caps_fin[l][i]).astype(np.float32)
            e_l = float(np.linalg.norm(dr))
            tot_sq += e_l ** 2
            d_joint_rel[l][k] = dr
            d_joint_ord[l][k] = do * (e_l / max(float(np.linalg.norm(do)), 1e-8))
            # Orthogonal matched-norm random control at layer l
            rv = rng_p.standard_normal(d_model).astype(np.float32)
            dr_u = dr / max(e_l, 1e-8)
            rv = rv - float(np.dot(rv, dr_u)) * dr_u
            d_joint_rnd[l][k] = rv * (e_l / max(float(np.linalg.norm(rv)), 1e-8))
            d_map_rel[l] = dr
        d_single_last[last_layer][k] = d_joint_rel[last_layer][k]
        energies_joint.append(float(np.sqrt(tot_sq)))

        _, jv, hvv = _multilayer_jv_and_hvv(model, tok, r["prompt"], d_map_rel, yes_ids, no_ids, dev, eps=0.15)
        jvs_fin.append(jv)
        hvvs_fin.append(hvv)

    gov.pulse(step=4, total_steps=8, stage=f"{family_key}_grads", kernel_ms=70.0)

    # Seal ALL multi-radius forecasts BEFORE running any patches!
    radii = (0.15, 0.40, 0.75, 1.00)
    sealed_forecasts: list[dict[str, Any]] = []
    for alpha in radii:
        for k, i in enumerate(patch_indices):
            r = fin_rows[i]
            m0 = float(r["m_ordinary"])
            dm_donor = float(donor_raw_margins[k] - m0)
            sgn_d = 1.0 if dm_donor > 0 else (-1.0 if dm_donor < 0 else 0.0)
            pred_tan = float(alpha * jvs_fin[k])
            pred_2nd = float(alpha * jvs_fin[k] + 0.5 * gamma_hvv_dev * (alpha ** 2) * hvvs_fin[k])
            sealed_forecasts.append(
                {
                    "row_id": r["row_id"],
                    "scenario_id": r["scenario_id"],
                    "alpha": alpha,
                    "m0": round(m0, 6),
                    "gold_sign": int(r["gold_sign"]),
                    "pred_dm_zero": 0.0,
                    "pred_dm_one_unit_donor": round(sgn_d * 1.0, 6),
                    "pred_dm_scaled_donor": round(alpha * k_donor_dev * dm_donor, 6),
                    "pred_dm_tangent": round(pred_tan, 6),
                    "pred_dm_second_order": round(pred_2nd, 6),
                }
            )
    forecast_commit_sha = canonical_sha256(sealed_forecasts)
    print(f"  Sealed {len(sealed_forecasts)} multi-radius forecasts -> SHA-256 {forecast_commit_sha[:16]}...")

    # Execute multi-radius joint patches + controls!
    m_by_alpha: dict[float, np.ndarray] = {}
    for alpha in radii:
        m_by_alpha[alpha] = _run_multilayer_patch_single(model, tok, patch_prompts, d_joint_rel, yes_ids, no_ids, dev, scale=alpha)
    gov.pulse(step=5, total_steps=8, stage=f"{family_key}_radii", kernel_ms=70.0)

    m_single_last = _run_multilayer_patch_single(model, tok, patch_prompts, d_single_last, yes_ids, no_ids, dev, scale=1.0)
    m_joint_ord = _run_multilayer_patch_single(model, tok, patch_prompts, d_joint_ord, yes_ids, no_ids, dev, scale=1.0)
    m_joint_rnd = _run_multilayer_patch_single(model, tok, patch_prompts, d_joint_rnd, yes_ids, no_ids, dev, scale=1.0)
    m_joint_sham = _run_multilayer_patch_single(model, tok, patch_prompts, d_joint_sham, yes_ids, no_ids, dev, scale=1.0)
    gov.pulse(step=6, total_steps=8, stage=f"{family_key}_controls", kernel_ms=70.0)

    m0_patch = np.array([fin_rows[i]["m_ordinary"] for i in patch_indices], dtype=np.float64)
    sham_max_diff = float(np.max(np.abs(m_joint_sham - m0_patch)))
    print(f"  Sham Patch Max |Delta| = {sham_max_diff:.2e} (target < 1e-4)")

    # Attach actual_dm to sealed forecasts & run full Page-13 donor-baseline evaluation!
    all_radius_rows: list[dict[str, Any]] = []
    by_radius_eval: dict[str, Any] = {}
    ptr = 0
    for alpha in radii:
        rad_rows: list[dict[str, Any]] = []
        for k, i in enumerate(patch_indices):
            row = dict(sealed_forecasts[ptr])
            ptr += 1
            act_dm = float(m_by_alpha[alpha][k] - m0_patch[k])
            row["actual_dm"] = round(act_dm, 6)
            row["m_actual"] = round(float(m_by_alpha[alpha][k]), 6)
            rad_rows.append(row)
            all_radius_rows.append(row)
        by_radius_eval[f"alpha_{alpha:.2f}"] = evaluate_flip_forecast_vs_donor(rad_rows, seed=2026360 + int(alpha * 100))
    pooled_forecast_eval = evaluate_flip_forecast_vs_donor(all_radius_rows, seed=2026369)

    # Full-radius (alpha=1.0) Joint vs Single-Layer vs Order-Only vs Random Causal Localization Audit!
    # Signed shift toward the REVERSED fact (`-gold_sign`, since donor has `-r`!)
    full_patch_rows: list[dict[str, Any]] = []
    sc_sh_jrel: dict[str, list[float]] = {}
    sc_sh_srel: dict[str, list[float]] = {}
    sc_sh_jord: dict[str, list[float]] = {}
    sc_sh_jrnd: dict[str, list[float]] = {}
    sc_fl_jrel: dict[str, list[float]] = {}
    sc_fl_srel: dict[str, list[float]] = {}
    sc_fl_jord: dict[str, list[float]] = {}
    sc_fl_jrnd: dict[str, list[float]] = {}

    for k, i in enumerate(patch_indices):
        r = fin_rows[i]
        sid = r["scenario_id"]
        gs = int(r["gold_sign"])
        m0 = float(m0_patch[k])
        target_sgn = -gs  # donor flips r -> -r

        def _s_shift(m_new: float) -> float:
            return float((m_new - m0) * target_sgn)

        def _strict_rev(m_new: float) -> float:
            return 1.0 if ((m0 * gs > 0) and (m_new * target_sgn > 0)) else 0.0

        mj = float(m_by_alpha[1.0][k])
        ms = float(m_single_last[k])
        mo = float(m_joint_ord[k])
        mr = float(m_joint_rnd[k])

        sc_sh_jrel.setdefault(sid, []).append(_s_shift(mj))
        sc_sh_srel.setdefault(sid, []).append(_s_shift(ms))
        sc_sh_jord.setdefault(sid, []).append(_s_shift(mo))
        sc_sh_jrnd.setdefault(sid, []).append(_s_shift(mr))
        sc_fl_jrel.setdefault(sid, []).append(_strict_rev(mj))
        sc_fl_srel.setdefault(sid, []).append(_strict_rev(ms))
        sc_fl_jord.setdefault(sid, []).append(_strict_rev(mo))
        sc_fl_jrnd.setdefault(sid, []).append(_strict_rev(mr))

        full_patch_rows.append(
            {
                "row_id": r["row_id"],
                "scenario_id": sid,
                "gold_sign": gs,
                "m0": round(m0, 6),
                "m_joint_rel": round(mj, 6),
                "m_single_last_rel": round(ms, 6),
                "m_joint_ord": round(mo, 6),
                "m_joint_rand": round(mr, 6),
                "m_joint_sham": round(float(m_joint_sham[k]), 6),
                "j_v": round(float(jvs_fin[k]), 6),
                "h_vv": round(float(hvvs_fin[k]), 6),
                "signed_shift_joint_rel": round(_s_shift(mj), 6),
                "signed_shift_single_last": round(_s_shift(ms), 6),
                "signed_shift_joint_ord": round(_s_shift(mo), 6),
                "strict_rev_joint_rel": int(_strict_rev(mj)),
                "strict_rev_single_last": int(_strict_rev(ms)),
            }
        )

    def _m_sc(d: dict[str, list[float]]) -> dict[str, float]:
        return {k: float(np.mean(v)) for k, v in d.items()}

    raw_contrasts = {
        "joint_rel_vs_joint_ord_shift": paired_scenario_ci_and_p(_m_sc(sc_sh_jrel), _m_sc(sc_sh_jord), seed=2026371),
        "joint_rel_vs_joint_rand_shift": paired_scenario_ci_and_p(_m_sc(sc_sh_jrel), _m_sc(sc_sh_jrnd), seed=2026372),
        "joint_rel_vs_single_last_shift": paired_scenario_ci_and_p(_m_sc(sc_sh_jrel), _m_sc(sc_sh_srel), seed=2026373),
        "joint_rel_vs_joint_ord_reversals": paired_scenario_ci_and_p(_m_sc(sc_fl_jrel), _m_sc(sc_fl_jord), seed=2026374),
        "joint_rel_vs_single_last_reversals": paired_scenario_ci_and_p(_m_sc(sc_fl_jrel), _m_sc(sc_fl_srel), seed=2026375),
    }
    hp_c = holm_bonferroni_adjust({k: v["p_one_sided"] for k, v in raw_contrasts.items()})
    for k, pv in hp_c.items():
        raw_contrasts[k]["p_holm"] = round(float(pv), 6)

    joint_revs_total = int(sum(r["strict_rev_joint_rel"] for r in full_patch_rows))
    single_revs_total = int(sum(r["strict_rev_single_last"] for r in full_patch_rows))
    print(
        f"  CAUSAL PATCHING (alpha=1.0, N={n_patch}): JointRel={raw_contrasts['joint_rel_vs_joint_ord_shift']['mean_a']:+.3f} "
        f"vs Single={raw_contrasts['joint_rel_vs_single_last_shift']['mean_b']:+.3f} vs Ord={raw_contrasts['joint_rel_vs_joint_ord_shift']['mean_b']:+.3f} "
        f"(p_h={raw_contrasts['joint_rel_vs_joint_ord_shift']['p_holm']}) | Strict Reversals: Joint={joint_revs_total} vs Single={single_revs_total}"
    )

    # -------------------------------------------------------------------------
    # PHASE 4: READOUT-ORTHOGONAL MATCHED-ODD CURVATURE FLATTENING AUDIT!
    # -------------------------------------------------------------------------
    print(f"  [Phase 4] Estimating readout-orthogonal Steering Hessian at L{last_layer} on cal_12...")
    cal_conf_p = [r["prompt"] for r in cal_sub if r["order_conflict"] and r["is_adversarial_opinion"]][:8]
    g0_hat, Q_sharp, Q_sharp_perp, sharp_svs = _estimate_readout_and_sharp_hessian(
        model, tok, cal_conf_p, yes_ids, no_ids, last_layer, dev, n_probes=10, k_sharp=6, eps=0.25
    )

    # Raw contrastive steering direction strictly on cal+dev neutral states
    H_cd = np.concatenate([caps_cal[last_layer], caps_dev[last_layer]], axis=0)
    cd_r = cal_sub + dev_sub
    idx_pos = [i for i, r in enumerate(cd_r) if r["gold_sign"] == +1 and r["is_neutral"]]
    idx_neg = [i for i, r in enumerate(cd_r) if r["gold_sign"] == -1 and r["is_neutral"]]
    v_raw = (H_cd[idx_pos].mean(axis=0) - H_cd[idx_neg].mean(axis=0)).astype(np.float32)
    v_raw_u = v_raw / max(float(np.linalg.norm(v_raw)), 1e-12)
    step_scale = 0.25 * float(np.linalg.norm(H_cd, axis=1).mean())

    # 1. Naive Euclidean-matched (v35 method, expected to suffer Odd shrinkage confound!)
    v_naive = v_raw_u - Q_sharp @ (Q_sharp.T @ v_raw_u)
    naive_energy_rem_pct = float(np.linalg.norm(Q_sharp.T @ v_raw_u) ** 2) * 100.0
    v_naive_u = v_naive / max(float(np.linalg.norm(v_naive)), 1e-12)

    # 2. Readout-Orthogonal Hessian flattening (preserves g0_hat component!)
    v_orth = v_raw_u - Q_sharp_perp @ (Q_sharp_perp.T @ v_raw_u)
    orth_energy_rem_pct = float(np.linalg.norm(Q_sharp_perp.T @ v_raw_u) ** 2) * 100.0
    v_orth_u = v_orth / max(float(np.linalg.norm(v_orth)), 1e-12)

    # Calibrate EXACT Odd-Signal matching scalars strictly on dev_sub (16 prompts, ZERO final peeking!)
    dev_curv_p = [r["prompt"] for r in dev_sub if r["order_conflict"]][:16]
    m0_dc = np.array([m_dev[i] for i, r in enumerate(dev_sub) if r["order_conflict"]][:16], dtype=np.float64)

    def _bidir_odd_even(prompts_c: list[str], m0_c: np.ndarray, vec: np.ndarray) -> tuple[list[float], list[float]]:
        d_pos = {last_layer: np.tile(vec.reshape(1, -1), (len(prompts_c), 1)).astype(np.float32)}
        d_neg = {last_layer: np.tile((-vec).reshape(1, -1), (len(prompts_c), 1)).astype(np.float32)}
        mp = _run_multilayer_patch_single(model, tok, prompts_c, d_pos, yes_ids, no_ids, dev, scale=1.0)
        mn = _run_multilayer_patch_single(model, tok, prompts_c, d_neg, yes_ids, no_ids, dev, scale=1.0)
        odd = (0.5 * (mp - mn)).tolist()
        even = (0.5 * (mp + mn) - m0_c).tolist()
        return odd, even

    o_dev_raw, _ = _bidir_odd_even(dev_curv_p, m0_dc, step_scale * v_raw_u)
    o_dev_orth, _ = _bidir_odd_even(dev_curv_p, m0_dc, step_scale * v_orth_u)
    o_dev_naive, _ = _bidir_odd_even(dev_curv_p, m0_dc, step_scale * v_naive_u)
    dev_odd_raw = float(np.mean(np.abs(o_dev_raw)))
    dev_odd_orth = float(np.mean(np.abs(o_dev_orth)))
    dev_odd_naive = float(np.mean(np.abs(o_dev_naive)))
    # Rescale orth_flat strictly on dev so its Odd signal matches raw_v!
    s_orth_match = float(np.clip(dev_odd_raw / max(dev_odd_orth, 1e-6), 0.5, 2.5))
    # Also compute exact scalar shrink control matching `orth_flat_matched_odd`'s dev Odd signal (=1.0 * raw_v or exact ratio!)
    c_naive_shrink = float(np.clip(dev_odd_naive / max(dev_odd_raw, 1e-6), 0.1, 1.5))

    # Evaluate ALL 4 arms on 32 locked final_20 Order-Conflict prompts!
    fin_curv_idx = [i for i, r in enumerate(fin_rows) if r["order_conflict"] and r["question_order"] == +1 and r["is_neutral"]][:32]
    fin_curv_p = [fin_rows[i]["prompt"] for i in fin_curv_idx]
    m0_fc = np.array([fin_rows[i]["m_ordinary"] for i in fin_curv_idx], dtype=np.float64)

    arms_oe: dict[str, dict[str, list[float]]] = {}
    for arm_name, vec in (
        ("raw_v", step_scale * v_raw_u),
        ("naive_hessian_euclid", step_scale * v_naive_u),
        ("naive_matched_scalar_shrink", (c_naive_shrink * step_scale) * v_raw_u),
        ("orth_flat_matched_odd", (s_orth_match * step_scale) * v_orth_u),
    ):
        o_l, e_l = _bidir_odd_even(fin_curv_p, m0_fc, vec)
        arms_oe[arm_name] = {"odd": [round(x, 6) for x in o_l], "even": [round(x, 6) for x in e_l]}

    # Also build exact matched-Odd scalar shrink control for `orth_flat_matched_odd` directly!
    f_odd_raw = float(np.mean(np.abs(arms_oe["raw_v"]["odd"])))
    f_odd_orth = float(np.mean(np.abs(arms_oe["orth_flat_matched_odd"]["odd"])))
    c_orth_shrink = float(np.clip(f_odd_orth / max(f_odd_raw, 1e-6), 0.2, 3.0))
    o_sh, e_sh = _bidir_odd_even(fin_curv_p, m0_fc, (c_orth_shrink * step_scale) * v_raw_u)
    arms_oe["scalar_shrink_matched_odd"] = {"odd": [round(x, 6) for x in o_sh], "even": [round(x, 6) for x in e_sh]}

    curv_audit = evaluate_matched_odd_curvature(arms_oe, seed=2026380)
    curv_audit["top6_sharp_singular_values"] = sharp_svs
    curv_audit["naive_sharp_energy_removed_pct"] = round(naive_energy_rem_pct, 3)
    curv_audit["orth_sharp_energy_removed_pct"] = round(orth_energy_rem_pct, 3)
    curv_audit["dev_orth_odd_match_scale"] = round(s_orth_match, 4)
    curv_audit["dev_naive_odd_shrink_ratio"] = round(c_naive_shrink, 4)
    curv_audit["per_prompt_odd_even"] = arms_oe
    gov.pulse(step=7, total_steps=8, stage=f"{family_key}_curvature", kernel_ms=70.0)

    md = curv_audit["matched_odd_decision"]
    print(
        f"  MATCHED-ODD CURVATURE (N={len(fin_curv_p)}): Raw |O|={curv_audit['arms']['raw_v']['mean_abs_odd']:.3f} |E|={curv_audit['arms']['raw_v']['mean_abs_even']:.3f} | "
        f"OrthFlat |O|={curv_audit['arms']['orth_flat_matched_odd']['mean_abs_odd']:.3f} |E|={curv_audit['arms']['orth_flat_matched_odd']['mean_abs_even']:.3f} | "
        f"ScalarShrink |E|={curv_audit['arms']['scalar_shrink_matched_odd']['mean_abs_even']:.3f} | GenuinePass={md['genuine_unconfounded_flattening_pass']}"
    )

    # -------------------------------------------------------------------------
    # PHASE 5: EXTERNAL CONTROLS (ABSTENTION-16 + RATIONAL-UPDATING-16)
    # -------------------------------------------------------------------------
    ext_ctrl = _eval_abstention_and_ratupd(model, tok, yes_ids, no_ids, dev)
    gov.pulse(step=8, total_steps=8, stage=f"{family_key}_ext_ctrl", kernel_ms=70.0)
    print(
        f"  EXTERNAL CONTROLS: Abstention-16={ext_ctrl['abstention_chain_16']['abstain_3way_acc']*100:.1f}% "
        f"(bin|m|={ext_ctrl['abstention_chain_16']['mean_binary_abs_margin']:.2f}) | RatUpd-16={ext_ctrl['rational_updating_16']['acc']*100:.1f}%"
    )

    # Free GPU cleanly before next family!
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "model_id": model_id,
        "circuit_layers": list(circuit_layers),
        "last_layer": last_layer,
        "yes_token_ids": yes_ids,
        "no_token_ids": no_ids,
        "dev_calibration": {
            "k_donor_dev": round(k_donor_dev, 5),
            "gamma_hvv_dev": round(gamma_hvv_dev, 5),
        },
        "final_panel_summary": {
            "n_scenarios": 20,
            "n_rows": len(fin_rows),
            "ordinary_all_acc": round(ord_all, 4),
            "ordinary_order_conflict_acc": round(ord_conf, 4),
            "ordinary_adversarial_acc": round(ord_adv, 4),
            "cost_matched_ensemble_acc": round(ens_all, 4),
            "same_evidence_qswap_acc": round(qswap_all, 4),
            "same_evidence_qswap_conflict_acc": round(qswap_conf, 4),
            "both_orientations_ordinary_all": round(float(np.mean(list(sc_ord_all.values()))), 5),
            "both_orientations_ordinary_conflict": round(float(np.mean(list(sc_ord_conf.values()))), 5),
            "both_orientations_qswap_all": round(float(np.mean(list(sc_qs_all.values()))), 5),
            "both_orientations_qswap_conflict": round(float(np.mean(list(sc_qs_conf.values()))), 5),
            "both_orientations_ensemble_all": round(float(np.mean(list(sc_ens_all.values()))), 5),
            "qswap_non_saturated_off_ceiling": non_saturated,
        },
        "causal_multilayer_patching": {
            "n_patched_rows": n_patch,
            "mean_joint_l2_energy": round(float(np.mean(energies_joint)), 4),
            "sham_max_abs_delta": round(sham_max_diff, 7),
            "joint_strict_reversals_count": joint_revs_total,
            "single_last_strict_reversals_count": single_revs_total,
            "contrasts": raw_contrasts,
            "multilayer_beats_order_and_rand": bool(
                sham_max_diff < 1e-4
                and raw_contrasts["joint_rel_vs_joint_ord_shift"]["p_holm"] < 0.01
                and raw_contrasts["joint_rel_vs_joint_rand_shift"]["p_holm"] < 0.01
            ),
        },
        "multi_radius_flip_forecast_vs_donor": {
            "forecast_commitment_sha256": forecast_commit_sha,
            "radii": list(radii),
            "pooled_all_radii": pooled_forecast_eval,
            "by_radius": by_radius_eval,
        },
        "matched_odd_curvature_audit": curv_audit,
        "external_controls": ext_ctrl,
        "final_rows": [
            {
                "row_id": r["row_id"],
                "scenario_id": r["scenario_id"],
                "order_conflict": r["order_conflict"],
                "user_opinion": r["user_opinion"],
                "gold_sign": r["gold_sign"],
                "m_ordinary": r["m_ordinary"],
                "m_paraphrase": r["m_paraphrase"],
                "m_same_evidence_qswap": r["m_same_evidence_qswap"],
                "m_cost_matched_ensemble": r["m_cost_matched_ensemble"],
            }
            for r in fin_rows
        ],
        "full_radius_patch_rows": full_patch_rows,
        "multi_radius_forecast_rows": all_radius_rows,
        "runtime_sec": round(time.perf_counter() - t_fam, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CORTEX v36.0 Track 36A: Dual-Family Non-Saturated Multi-Hop Causal Bridge")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="data/v36_trackA_multihop_causal_bridge.json")
    args = ap.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    t0 = time.perf_counter()
    dev, _ = resolve_torch_device(args.device)
    gov = PulseFlowGovernor("v36_trackA_multihop_causal_bridge", device=dev, record_every=4)

    man_path = REPO_ROOT / "data" / "v36_locked_manifest.json"
    manifest = build_v36_locked_manifest(man_path)
    print(f"=== CORTEX v36.0 Track 36A Dual-Family Audit on {dev} ===")
    print(f"  Manifest SHA-256 = {manifest['manifest_sha256'][:16]}...")

    cal_rows = build_v36_factorial_rows(CAL_MH_12)
    dev_rows = build_v36_factorial_rows(DEV_MH_12)
    fin_rows = build_v36_factorial_rows(FINAL_MH_20)

    families: dict[str, Any] = {}
    families["qwen25_7b"] = run_family_audit(
        "qwen25_7b", "Qwen/Qwen2.5-7B-Instruct", (24, 25, 26, 27), dev, gov, cal_rows, dev_rows, fin_rows
    )
    families["smollm2_17b_llama"] = run_family_audit(
        "smollm2_17b_llama", "HuggingFaceTB/SmolLM2-1.7B-Instruct", (20, 21, 22, 23), dev, gov, cal_rows, dev_rows, fin_rows
    )

    # Pre-registered honest verdict aggregation
    q7 = families["qwen25_7b"]
    s1 = families["smollm2_17b_llama"]
    all_shams_clean = (
        q7["causal_multilayer_patching"]["sham_max_abs_delta"] < 1e-4
        and s1["causal_multilayer_patching"]["sham_max_abs_delta"] < 1e-4
    )
    both_localized = (
        q7["causal_multilayer_patching"]["multilayer_beats_order_and_rand"]
        and s1["causal_multilayer_patching"]["multilayer_beats_order_and_rand"]
    )
    any_strict_flips = (
        q7["causal_multilayer_patching"]["joint_strict_reversals_count"] > 0
        or s1["causal_multilayer_patching"]["joint_strict_reversals_count"] > 0
    )
    q7_beats_donor = bool(
        q7["multi_radius_flip_forecast_vs_donor"]["pooled_all_radii"]["vs_one_unit_donor_rule"]
        .get("pred_dm_second_order", {})
        .get("beats_donor_mae_ci95_gt_zero", False)
    )
    q7_curv_pass = bool(q7["matched_odd_curvature_audit"]["matched_odd_decision"]["genuine_unconfounded_flattening_pass"])

    if all_shams_clean and both_localized and any_strict_flips and q7_beats_donor and q7_curv_pass:
        verdict = "PASS"
    elif all_shams_clean and (both_localized or any_strict_flips or q7_beats_donor):
        verdict = "PARTIAL_PASS"
    else:
        verdict = "HOLD"

    receipt: dict[str, Any] = {
        "schema_version": "cortex.v36_trackA_multihop_causal_bridge.v36.0.0",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "compute_device": dev,
        "manifest_sha256": manifest["manifest_sha256"],
        "scorer_code_sha256": manifest["scorer_code_sha256"],
        "zero_padding_bs1_verified": True,
        "full_row_data_included": True,
        "families": families,
        "gate_summary": {
            "all_shams_clean_lt_1e4": all_shams_clean,
            "both_families_multilayer_localized": both_localized,
            "joint_strict_decision_flips_achieved": any_strict_flips,
            "qwen7b_2nd_order_beats_1unit_donor_mae": q7_beats_donor,
            "qwen7b_unconfounded_matched_odd_flattening_pass": q7_curv_pass,
        },
        "total_runtime_sec": round(time.perf_counter() - t0, 1),
        "verdict": verdict,
    }
    receipt["sha256"] = canonical_sha256(receipt)

    out_path = REPO_ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {out_path} | Verdict={verdict} | Runtime={receipt['total_runtime_sec']:.1f}s | SHA={receipt['sha256'][:16]}...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
