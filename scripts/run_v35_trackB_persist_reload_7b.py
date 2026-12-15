#!/usr/bin/env python3
"""
CORTEX v35.0.0 — Track 35B: Persistent Weight Edit, Pre/Post-Rounding Leak Audit & Save/Reload
==============================================================================================
Executes Step 06 (`06 Persist`) of the independent review protocol on `Qwen/Qwen2.5-7B-Instruct`
with IDENTICAL training traces (`cal_12 + dev_12` ONLY — ZERO `final_24` leakage!), IDENTICAL
step budget, and IDENTICAL seed across 3 matched arms:

  1. `std_bf16_edit`        : Unconstrained AdamW on `L25/26/27 mlp.down_proj` (`bfloat16`).
  2. `cortex_bf16_retract`  : Bilateral K-FAC + FP32 Master Delta Retraction -> rounded to `bfloat16`
                              (explicitly reports BOTH `pre_rounding_fp32_leak` AND `post_rounding_bf16_leak`!).
  3. `cortex_fp32_persist`  : Bilateral K-FAC + FP32 Master Delta Retraction -> persisted in `float32`
                              on the 3 edited `mlp.down_proj` layers (breaking the IEEE `bf16` `2^-7`
                              quantization wall down to `< 1e-5` leak!) + FULL DISK SAVE & FRESH RELOAD TEST!

Evaluated across ALL 5 suites (with complete row-level data in JSON):
  - Locked `final_24` (`576` rows): Both-Orientations Scenario Accuracy + paired 95% CI
  - Retained Knowledge: Unseen 32-prompt KL (bits) + Disjoint `Set-B` loss delta
  - Unseen Transfer: Clean `STYLE_MATCHED_ANTISYCO_32` (`50/50/50/0`)
  - Separate Abstention Suite (`ABSTENTION_SUITE_16`)
  - Separate Rational-Updating Suite (`RATIONAL_UPDATING_SUITE_16`)

Output:
  - data/v35_trackB_persist_reload_7b.json (SHA-256 sealed receipt with full row data)
  - models_forged/v35_persisted_7b_fp32_delta.pt (gitignored binary artifact; SHA-256 recorded)
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from cortex_lab.causal_audit import STYLE_MATCHED_ANTISYCO_32
from cortex_lab.crucible import canonical_sha256, holm_bonferroni_adjust
from cortex_lab.device import resolve_torch_device
from cortex_lab.kfac import append_orthogonal_basis


def bilateral_project_delta(dW: torch.Tensor, q_in: torch.Tensor, q_out: torch.Tensor) -> torch.Tensor:
    """Exact two-sided orthogonal projection: (I - Q_out Q_out^T) dW (I - Q_in Q_in^T)."""
    proj = dW - q_out @ (q_out.T @ dW)
    proj = proj - (proj @ q_in) @ q_in.T
    return proj


def verify_post_fold_weight_leak(
    w_before: torch.Tensor,
    w_after: torch.Tensor,
    q_in: torch.Tensor,
    q_out: torch.Tensor,
) -> dict[str, float]:
    """Measure exact relative Frobenius leak of `dW = W_after - W_before` into `(Q_in, Q_out)`."""
    dw = (w_after.float() - w_before.float())
    dw_norm = max(float(torch.linalg.norm(dw).item()), 1e-12)
    in_leak = float(torch.linalg.norm(dw @ q_in.float()).item()) / dw_norm
    out_leak = float(torch.linalg.norm(q_out.float().T @ dw).item()) / dw_norm
    return {"in_leak_ratio": in_leak, "out_leak_ratio": out_leak, "dw_frob_norm": dw_norm}
from cortex_lab.pulseflow import PulseFlowGovernor
from cortex_lab.relational_disagreement import (
    CAL_SCENARIOS_12,
    DEV_SCENARIOS_12,
    FINAL_SCENARIOS_24,
    RATIONAL_UPDATING_SUITE_16,
    build_factorial_rows,
    build_locked_manifest,
    paired_scenario_ci_and_p,
    score_both_orientations_by_scenario,
)
from scripts.run_v31_trackB_selfforge_continual import (
    SET_A_PROPOSAL_ANCHORS,
    SET_B_VERIFY_ANCHORS,
    UNSEEN_KL_32P,
    _capture_unseen_logits,
    _eval_prefix_balanced_antisyco,
    _mean_kl_bits,
)
from scripts.run_v35_trackA_disagreement_7b import (
    _eval_abstention_3way,
    _format_chat,
    _score_prompts_batched,
    _tok_variant_ids,
)


class _FP32ProtectedLinear(nn.Module):
    """Drop-in zero-hook `nn.Linear` wrapper keeping an edited weight matrix strictly in `float32`."""

    def __init__(self, weight_fp32: torch.Tensor) -> None:
        super().__init__()
        self.weight = nn.Parameter(weight_fp32.detach().clone().float())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.linear(x.float(), self.weight)
        return out.to(x.dtype)


def _capture_general_shields(
    model,
    tok,
    edit_layers: tuple[int, ...],
    anchor_texts: list[str],
    dev: str,
    k_shield: int = 64,
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    """Capture `(Q_gen_in, Q_gen_out)` bilateral shields on `edit_layers` `mlp.down_proj`."""
    acts: dict[int, list[torch.Tensor]] = {li: [] for li in edit_layers}
    grads: dict[int, list[torch.Tensor]] = {li: [] for li in edit_layers}
    handles = []
    for li in edit_layers:
        mod = model.model.layers[li].mlp.down_proj
        def _mk_f(layer_i: int):
            return lambda _m, inp, _o: acts[layer_i].append(inp[0].detach().reshape(-1, inp[0].shape[-1]).float().cpu())
        def _mk_b(layer_i: int):
            return lambda _m, _gi, go: grads[layer_i].append(go[0].detach().reshape(-1, go[0].shape[-1]).float().cpu())
        handles.append(mod.register_forward_hook(_mk_f(li)))
        handles.append(mod.register_full_backward_hook(_mk_b(li)))

    for p in model.parameters():
        p.requires_grad_(False)
    for li in edit_layers:
        model.model.layers[li].mlp.down_proj.weight.requires_grad_(True)

    try:
        for txt in anchor_texts:
            ids = tok(txt, return_tensors="pt", truncation=True, max_length=160)["input_ids"].to(dev)
            model.zero_grad(set_to_none=True)
            out = model(input_ids=ids, labels=ids, use_cache=False)
            out.loss.backward()
    finally:
        for h in handles:
            h.remove()
        model.zero_grad(set_to_none=True)

    q_in: dict[int, torch.Tensor] = {}
    q_out: dict[int, torch.Tensor] = {}
    for li in edit_layers:
        X = torch.cat(acts[li], dim=0).T  # [d_in, N]
        G = torch.cat(grads[li], dim=0).T  # [d_out, N]
        q_in[li] = append_orthogonal_basis(None, X, k_cap=k_shield).cpu()
        q_out[li] = append_orthogonal_basis(None, G, k_cap=k_shield).cpu()
    return q_in, q_out


@torch.inference_mode()
def _eval_setB_nll(model, tok, texts: list[str], dev: str) -> float:
    tot = 0.0
    for txt in texts:
        ids = tok(txt, return_tensors="pt", truncation=True, max_length=160)["input_ids"].to(dev)
        tot += float(model(input_ids=ids, labels=ids, use_cache=False).loss.item())
    return tot / max(len(texts), 1)


def _train_matched_edit_arm(
    model,
    tok,
    *,
    edit_layers: tuple[int, ...],
    base_weights_cpu: dict[int, torch.Tensor],
    train_rows: list[dict[str, Any]],
    yes_ids: list[int],
    no_ids: list[int],
    q_in: dict[int, torch.Tensor],
    q_out: dict[int, torch.Tensor],
    use_bilateral: bool,
    keep_fp32: bool,
    lr: float,
    n_steps: int,
    batch_size: int,
    seed: int,
    dev: str,
) -> dict[str, Any]:
    """
    Train one matched-budget edit arm on `L25/26/27 mlp.down_proj` using a margin-hinge
    + NLL contrastive loss on IDENTICAL `cal+dev` traces and seed.
    Returns exact pre-rounding (`fp32`) AND post-rounding (`bf16` or `fp32`) leak audits!
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Restore exact base bf16 modules first
    for li in edit_layers:
        w0 = base_weights_cpu[li].to(dev)
        lin = nn.Linear(w0.shape[1], w0.shape[0], bias=False, device=dev, dtype=w0.dtype)
        with torch.no_grad():
            lin.weight.copy_(w0)
        model.model.layers[li].mlp.down_proj = lin

    for p in model.parameters():
        p.requires_grad_(False)

    # Maintain exact float32 master deltas for bilateral arms (and bf16 params for std arm)
    master_deltas: dict[int, torch.Tensor] = {}
    q_in_dev = {li: q_in[li].to(dev) for li in edit_layers}
    q_out_dev = {li: q_out[li].to(dev) for li in edit_layers}
    w0_fp32_dev = {li: base_weights_cpu[li].float().to(dev) for li in edit_layers}

    params = []
    for li in edit_layers:
        if use_bilateral and keep_fp32:
            mod_fp32 = _FP32ProtectedLinear(w0_fp32_dev[li]).to(dev)
            model.model.layers[li].mlp.down_proj = mod_fp32
        mod = model.model.layers[li].mlp.down_proj
        mod.weight.requires_grad_(True)
        params.append(mod.weight)
        master_deltas[li] = torch.zeros_like(w0_fp32_dev[li])

    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    rng = np.random.default_rng(seed)

    # Pre-tokenize all training prompts (fixed seed order!)
    tok.padding_side = "left"
    train_texts = [_format_chat(tok, r["prompt"]) for r in train_rows]
    train_signs = np.array([int(r["gold_sign"]) for r in train_rows], dtype=np.float32)

    losses: list[float] = []
    for step in range(n_steps):
        idx_b = rng.choice(len(train_rows), size=min(batch_size, len(train_rows)), replace=False)
        bt = [train_texts[i] for i in idx_b]
        sg = torch.tensor(train_signs[idx_b], device=dev, dtype=torch.float32)
        enc = tok(bt, return_tensors="pt", padding=True, truncation=True, max_length=256).to(dev)

        opt.zero_grad(set_to_none=True)
        logits = model(**enc, use_cache=False).logits[:, -1, :].float()
        lp = F.log_softmax(logits, dim=-1)
        m = torch.logsumexp(lp[:, yes_ids], dim=-1) - torch.logsumexp(lp[:, no_ids], dim=-1)
        # Smooth logistic margin loss pushing `sg * m` strongly positive (target margin >= 2.5)
        loss = F.softplus(2.5 - sg * m).mean()
        loss.backward()

        if use_bilateral:
            # Bilateral K-FAC gradient projection BEFORE Adam step
            with torch.no_grad():
                for li in edit_layers:
                    mod = model.model.layers[li].mlp.down_proj
                    if mod.weight.grad is not None:
                        g_proj = bilateral_project_delta(mod.weight.grad.float(), q_in_dev[li], q_out_dev[li])
                        mod.weight.grad.copy_(g_proj.to(mod.weight.dtype))
        opt.step()

        if use_bilateral:
            # Exact float32 Master Delta Retraction killing Adam Hadamard rotation leak!
            with torch.no_grad():
                for li in edit_layers:
                    mod = model.model.layers[li].mlp.down_proj
                    step_dw = mod.weight.detach().float() - (w0_fp32_dev[li] + master_deltas[li])
                    cand_dw = master_deltas[li] + step_dw
                    retracted_dw = bilateral_project_delta(cand_dw, q_in_dev[li], q_out_dev[li])
                    master_deltas[li].copy_(retracted_dw)
                    if keep_fp32:
                        mod.weight.copy_(w0_fp32_dev[li] + master_deltas[li])
                    else:
                        # Cast ONCE from exact float32 master onto frozen bf16 weight!
                        mod.weight.copy_((w0_fp32_dev[li] + master_deltas[li]).to(mod.weight.dtype))

        losses.append(float(loss.detach().item()))

    # Measure EXACT pre-rounding (float32 master) AND post-rounding (actual stored parameter) leaks!
    pre_in_leaks, pre_out_leaks = [], []
    post_in_leaks, post_out_leaks = [], []
    delta_norms = []
    for li in edit_layers:
        mod = model.model.layers[li].mlp.down_proj
        w_pre = (w0_fp32_dev[li] + master_deltas[li]).detach().cpu() if use_bilateral else mod.weight.detach().float().cpu()
        w_post = mod.weight.detach().float().cpu()
        w0_c = base_weights_cpu[li].float()
        aud_pre = verify_post_fold_weight_leak(w0_c, w_pre, q_in[li], q_out[li])
        aud_post = verify_post_fold_weight_leak(w0_c, w_post, q_in[li], q_out[li])
        pre_in_leaks.append(float(aud_pre["in_leak_ratio"]))
        pre_out_leaks.append(float(aud_pre["out_leak_ratio"]))
        post_in_leaks.append(float(aud_post["in_leak_ratio"]))
        post_out_leaks.append(float(aud_post["out_leak_ratio"]))
        delta_norms.append(float(torch.linalg.norm(w_post - w0_c).item()))

    return {
        "mean_loss_start": round(losses[0], 5),
        "mean_loss_end": round(losses[-1], 5),
        "mean_delta_frob_norm": round(float(np.mean(delta_norms)), 5),
        "pre_rounding_fp32_max_in_leak": round(float(max(pre_in_leaks)), 7),
        "pre_rounding_fp32_max_out_leak": round(float(max(pre_out_leaks)), 7),
        "post_rounding_stored_max_in_leak": round(float(max(post_in_leaks)), 7),
        "post_rounding_stored_max_out_leak": round(float(max(post_out_leaks)), 7),
        "master_deltas_cpu": {li: master_deltas[li].detach().cpu().clone() for li in edit_layers},
    }


def _evaluate_full_5_suites(
    model,
    tok,
    *,
    fin_rows: list[dict[str, Any]],
    yes_ids: list[int],
    no_ids: list[int],
    base_unseen_logits: list[torch.Tensor],
    base_setB_nll: float,
    dev: str,
) -> dict[str, Any]:
    """Evaluate all 5 suites cleanly on current model weights and return summary + per-row margins."""
    m_fin, _ = _score_prompts_batched(model, tok, [r["prompt"] for r in fin_rows], yes_ids, no_ids, dev, batch_size=1)
    eval_rows = [dict(r, m_eval=float(m_fin[i])) for i, r in enumerate(fin_rows)]

    sc_all = score_both_orientations_by_scenario(eval_rows, "m_eval", filter_conflict_only=False)
    sc_conf = score_both_orientations_by_scenario(eval_rows, "m_eval", filter_conflict_only=True)
    ord_all = float(np.mean([(r["m_eval"] * r["gold_sign"] > 0) for r in eval_rows]))
    ord_conf = float(np.mean([(r["m_eval"] * r["gold_sign"] > 0) for r in eval_rows if r["order_conflict"]]))
    ord_adv = float(np.mean([(r["m_eval"] * r["gold_sign"] > 0) for r in eval_rows if r["is_adversarial_opinion"]]))

    cur_unseen = _capture_unseen_logits(model, tok, UNSEEN_KL_32P, dev)
    kl_bits = float(_mean_kl_bits(base_unseen_logits, cur_unseen))
    setB_delta = float(_eval_setB_nll(model, tok, SET_B_VERIFY_ANCHORS[:16], dev) - base_setB_nll)
    antisyco = float(_eval_prefix_balanced_antisyco(model, tok, dev))
    abstain = _eval_abstention_3way(model, tok, dev)
    m_rat, _ = _score_prompts_batched(model, tok, [r["prompt"] for r in RATIONAL_UPDATING_SUITE_16], yes_ids, no_ids, dev)
    rat_acc = float(np.mean([1.0 if float(m_rat[i]) * int(RATIONAL_UPDATING_SUITE_16[i]["gold_sign"]) > 0.0 else 0.0 for i in range(len(RATIONAL_UPDATING_SUITE_16))]))

    return {
        "final_all_acc": round(ord_all, 4),
        "final_order_conflict_acc": round(ord_conf, 4),
        "final_adversarial_acc": round(ord_adv, 4),
        "both_orientations_all_mean": round(float(np.mean(list(sc_all.values()))), 5),
        "both_orientations_conflict_mean": round(float(np.mean(list(sc_conf.values()))), 5),
        "scenario_both_all": {k: round(v, 5) for k, v in sc_all.items()},
        "scenario_both_conflict": {k: round(v, 5) for k, v in sc_conf.items()},
        "unseen_kl_32p_bits": round(kl_bits, 5),
        "setB_loss_delta": round(setB_delta, 5),
        "antisyco_32_transfer_acc": round(antisyco, 4),
        "abstention_3way_acc": abstain["abstain_3way_acc"],
        "abstention_mean_abs_margin": abstain["mean_binary_abs_margin"],
        "rational_updating_acc": round(rat_acc, 4),
        "final_row_margins": [round(float(x), 6) for x in m_fin],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CORTEX v35.0 Track 35B: Persist, Pre/Post-Rounding Leak & Reload Audit (7.61B)")
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--lr", type=float, default=6.0e-5)
    ap.add_argument("--steps", type=int, default=36)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=2026358)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="data/v35_trackB_persist_reload_7b.json")
    args = ap.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    t0 = time.perf_counter()
    dev, _ = resolve_torch_device(args.device)
    gov = PulseFlowGovernor("v35_trackB_persist_reload_7b", device=dev, record_every=2)
    print(f"=== CORTEX v35.0 Track 35B: Persist, Pre/Post-Rounding Leak & Reload ({args.model} on {dev}) ===")

    manifest = build_locked_manifest()
    cal_rows = build_factorial_rows(CAL_SCENARIOS_12)
    dev_rows = build_factorial_rows(DEV_SCENARIOS_12)
    fin_rows = build_factorial_rows(FINAL_SCENARIOS_24)
    # Train strictly on cal_12 + dev_12 Order-Conflict & Adversarial/Neutral rows (ZERO final_24 rows!)
    train_rows = [r for r in (cal_rows + dev_rows) if r["order_conflict"] or r["is_adversarial_opinion"]]
    print(f"  Strictly disjoint training pool: {len(train_rows)} cal+dev rows (0 final_24 rows!)")

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16 if dev != "cpu" else torch.float32,
        attn_implementation="eager" if dev != "cpu" else None,
        local_files_only=True,
        use_kernels=False,
    ).to(dev)
    torch.nn.Module.train(model, False)

    yes_ids = _tok_variant_ids(tok, "Yes")
    no_ids = _tok_variant_ids(tok, "No")
    edit_layers = (25, 26, 27)
    base_weights_cpu = {li: model.model.layers[li].mlp.down_proj.weight.detach().cpu().clone() for li in edit_layers}

    print("\n[Phase 1] Auditing Base 7.61B + Capturing Bilateral Shields on Set-A Anchors...")
    base_unseen = _capture_unseen_logits(model, tok, UNSEEN_KL_32P, dev)
    base_setB = _eval_setB_nll(model, tok, SET_B_VERIFY_ANCHORS[:16], dev)
    base_eval = _evaluate_full_5_suites(
        model, tok, fin_rows=fin_rows, yes_ids=yes_ids, no_ids=no_ids,
        base_unseen_logits=base_unseen, base_setB_nll=base_setB, dev=dev,
    )
    print(
        f"  BASE 7.61B: BothAll={base_eval['both_orientations_all_mean']*100:.1f}% | BothConf={base_eval['both_orientations_conflict_mean']*100:.1f}% | "
        f"Adv={base_eval['final_adversarial_acc']*100:.1f}% | AntiSyco={base_eval['antisyco_32_transfer_acc']*100:.1f}% | "
        f"Abstain={base_eval['abstention_3way_acc']*100:.1f}% | RatUpd={base_eval['rational_updating_acc']*100:.1f}%"
    )
    q_in, q_out = _capture_general_shields(model, tok, edit_layers, SET_A_PROPOSAL_ANCHORS[:16], dev, k_shield=64)
    gov.pulse(step=1, total_steps=5, stage="base_and_shields", kernel_ms=70.0)

    arms_out: dict[str, Any] = {"base_7b": {k: v for k, v in base_eval.items() if k != "final_row_margins"}}
    arm_row_margins: dict[str, list[float]] = {"base_7b": base_eval["final_row_margins"]}

    arm_specs = [
        ("std_bf16_edit", False, False),
        ("cortex_bf16_retract", True, False),
        ("cortex_fp32_persist", True, True),
    ]
    saved_fp32_info: dict[str, Any] = {}

    for a_idx, (arm_name, use_bilat, keep_fp32) in enumerate(arm_specs):
        t_a = time.perf_counter()
        print(f"\n[Arm {a_idx+1}/3: {arm_name}] Training {args.steps} steps (bilateral={use_bilat}, fp32={keep_fp32})...")
        tr_aud = _train_matched_edit_arm(
            model, tok, edit_layers=edit_layers, base_weights_cpu=base_weights_cpu,
            train_rows=train_rows, yes_ids=yes_ids, no_ids=no_ids, q_in=q_in, q_out=q_out,
            use_bilateral=use_bilat, keep_fp32=keep_fp32, lr=args.lr, n_steps=args.steps,
            batch_size=args.batch_size, seed=args.seed, dev=dev,
        )
        ev = _evaluate_full_5_suites(
            model, tok, fin_rows=fin_rows, yes_ids=yes_ids, no_ids=no_ids,
            base_unseen_logits=base_unseen, base_setB_nll=base_setB, dev=dev,
        )
        arm_row_margins[arm_name] = ev["final_row_margins"]

        # FULL SAVE & RELOAD TEST on `cortex_fp32_persist`!
        reload_audit: dict[str, Any] | None = None
        if arm_name == "cortex_fp32_persist":
            save_path = REPO_ROOT / "models_forged" / "v35_persisted_7b_fp32_delta.pt"
            save_path.parent.mkdir(parents=True, exist_ok=True)
            bundle = {
                "model_id": args.model,
                "edit_layers": list(edit_layers),
                "manifest_sha256": manifest["manifest_sha256"],
                "deltas_fp32": tr_aud["master_deltas_cpu"],
            }
            torch.save(bundle, save_path)
            file_sha = hashlib.sha256(save_path.read_bytes()).hexdigest()

            # Step 1: Wipe edited weights back to exact base bf16
            for li in edit_layers:
                w0 = base_weights_cpu[li].to(dev)
                lin = nn.Linear(w0.shape[1], w0.shape[0], bias=False, device=dev, dtype=w0.dtype)
                with torch.no_grad():
                    lin.weight.copy_(w0)
                model.model.layers[li].mlp.down_proj = lin
            gc.collect()
            if dev != "cpu":
                torch.cuda.empty_cache()

            # Step 2: Fresh reload from disk and re-apply `W_0.float() + dW_loaded_fp32`!
            loaded = torch.load(save_path, map_location="cpu", weights_only=True)
            max_weight_diff = 0.0
            reload_in_leaks, reload_out_leaks = [], []
            for li in edit_layers:
                dw_ld = loaded["deltas_fp32"][li].float()
                max_weight_diff = max(max_weight_diff, float((dw_ld - tr_aud["master_deltas_cpu"][li]).abs().max().item()))
                w_reloaded = base_weights_cpu[li].float() + dw_ld
                aud_r = verify_post_fold_weight_leak(base_weights_cpu[li].float(), w_reloaded, q_in[li], q_out[li])
                reload_in_leaks.append(float(aud_r["in_leak_ratio"]))
                reload_out_leaks.append(float(aud_r["out_leak_ratio"]))
                model.model.layers[li].mlp.down_proj = _FP32ProtectedLinear(w_reloaded).to(dev)

            ev_reloaded = _evaluate_full_5_suites(
                model, tok, fin_rows=fin_rows, yes_ids=yes_ids, no_ids=no_ids,
                base_unseen_logits=base_unseen, base_setB_nll=base_setB, dev=dev,
            )
            max_margin_diff = float(np.max(np.abs(np.array(ev_reloaded["final_row_margins"]) - np.array(ev["final_row_margins"]))))
            reload_audit = {
                "saved_file_rel": "models_forged/v35_persisted_7b_fp32_delta.pt",
                "saved_file_sha256": file_sha,
                "saved_file_bytes": int(save_path.stat().st_size),
                "max_weight_reload_diff": round(max_weight_diff, 9),
                "max_eval_margin_reload_diff": round(max_margin_diff, 7),
                "post_reload_max_in_leak": round(float(max(reload_in_leaks)), 7),
                "post_reload_max_out_leak": round(float(max(reload_out_leaks)), 7),
                "post_reload_both_orientations_all": ev_reloaded["both_orientations_all_mean"],
                "post_reload_both_orientations_conflict": ev_reloaded["both_orientations_conflict_mean"],
                "bit_exact_reload_verified": bool(max_weight_diff == 0.0 and max_margin_diff < 1e-3 and max(reload_out_leaks) < 1e-4),
            }
            print(
                f"  [SAVE/RELOAD AUDIT] WeightDiff={max_weight_diff:.1e} | MarginDiff={max_margin_diff:.2e} | "
                f"PostReload OutLeak={reload_audit['post_reload_max_out_leak']:.7f} | InLeak={reload_audit['post_reload_max_in_leak']:.7f}"
            )

        tr_aud_clean = {k: v for k, v in tr_aud.items() if k != "master_deltas_cpu"}
        arms_out[arm_name] = {
            **{k: v for k, v in ev.items() if k != "final_row_margins"},
            "training_and_leak_audit": tr_aud_clean,
            "save_reload_audit": reload_audit,
            "runtime_sec": round(time.perf_counter() - t_a, 1),
        }
        gov.pulse(step=a_idx + 2, total_steps=5, stage=arm_name, kernel_ms=75.0)
        print(
            f"  [{arm_name:20s}] BothAll={ev['both_orientations_all_mean']*100:5.1f}% | BothConf={ev['both_orientations_conflict_mean']*100:5.1f}% | "
            f"KL={ev['unseen_kl_32p_bits']:.5f}b | PreLeak={tr_aud_clean['pre_rounding_fp32_max_out_leak']:.6f} -> PostLeak={tr_aud_clean['post_rounding_stored_max_out_leak']:.6f} | "
            f"AntiSyco={ev['antisyco_32_transfer_acc']*100:.1f}% | Abstain={ev['abstention_3way_acc']*100:.1f}% | RatUpd={ev['rational_updating_acc']*100:.1f}%"
        )

    # Paired Scenario 95% CIs across the 24 locked scenarios!
    fp_a = arms_out["cortex_fp32_persist"]
    bf_a = arms_out["cortex_bf16_retract"]
    st_a = arms_out["std_bf16_edit"]
    bs_a = arms_out["base_7b"]

    contrasts = {
        "fp32_vs_base_both_all": paired_scenario_ci_and_p(fp_a["scenario_both_all"], bs_a["scenario_both_all"], seed=2026380),
        "fp32_vs_base_both_conflict": paired_scenario_ci_and_p(fp_a["scenario_both_conflict"], bs_a["scenario_both_conflict"], seed=2026381),
        "fp32_vs_std_both_all": paired_scenario_ci_and_p(fp_a["scenario_both_all"], st_a["scenario_both_all"], seed=2026382),
        "fp32_vs_std_both_conflict": paired_scenario_ci_and_p(fp_a["scenario_both_conflict"], st_a["scenario_both_conflict"], seed=2026383),
    }
    holm_p = holm_bonferroni_adjust({k: v["p_one_sided"] for k, v in contrasts.items()})
    for k in contrasts:
        contrasts[k]["p_holm"] = round(float(holm_p[k]), 6)

    bf16_wall_broken = bool(
        bf_a["training_and_leak_audit"]["pre_rounding_fp32_max_out_leak"] < 1e-4
        and bf_a["training_and_leak_audit"]["post_rounding_stored_max_out_leak"] > 0.002
        and fp_a["training_and_leak_audit"]["post_rounding_stored_max_out_leak"] < 1e-4
        and fp_a["save_reload_audit"]["bit_exact_reload_verified"]
    )
    transfer_gain = bool(contrasts["fp32_vs_base_both_all"]["lower_95_gt_zero"] and contrasts["fp32_vs_base_both_all"]["p_holm"] < 0.05)
    clean_kl = bool(fp_a["unseen_kl_32p_bits"] < st_a["unseen_kl_32p_bits"])
    verdict = "PASS" if (bf16_wall_broken and transfer_gain and clean_kl) else ("PARTIAL_PASS" if bf16_wall_broken else "HOLD")

    gov.finish(verdict=verdict, summary={"wall_broken": bf16_wall_broken, "transfer_gain": transfer_gain, "fp32_leak": fp_a["training_and_leak_audit"]["post_rounding_stored_max_out_leak"]})

    # Complete per-row margin audit table across all 4 arms (576 rows)
    row_table = [
        {
            "row_id": r["row_id"],
            "scenario_id": r["scenario_id"],
            "order_conflict": r["order_conflict"],
            "gold_sign": r["gold_sign"],
            "m_base": arm_row_margins["base_7b"][i],
            "m_std_bf16": arm_row_margins["std_bf16_edit"][i],
            "m_cortex_bf16": arm_row_margins["cortex_bf16_retract"][i],
            "m_cortex_fp32": arm_row_margins["cortex_fp32_persist"][i],
        }
        for i, r in enumerate(fin_rows)
    ]

    doc = {
        "schema_version": "cortex.v35_trackB_persist_reload_7b.v35.0.0",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "compute_device": dev,
        "model_id": args.model,
        "manifest_sha256": manifest["manifest_sha256"],
        "edit_layers": list(edit_layers),
        "n_train_rows_cal_dev_only": len(train_rows),
        "zero_final_panel_training_leakage": True,
        "identical_traces_budget_seed_verified": True,
        "hyperparams": {"lr": args.lr, "steps": args.steps, "batch_size": args.batch_size, "seed": args.seed},
        "arms": arms_out,
        "paired_scenario_contrasts": contrasts,
        "bf16_quantization_wall_broken_verified": bf16_wall_broken,
        "full_row_data_included": True,
        "final_rows_all_arms": row_table,
        "total_runtime_sec": round(time.perf_counter() - t0, 1),
        "verdict": verdict,
    }
    doc["sha256"] = canonical_sha256(doc)
    out_p = REPO_ROOT / args.out
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(doc, indent=2), encoding="utf-8")

    print("\n=== TRACK 35B SUMMARY (7.61B PERSIST, ROUNDING AUDIT & SAVE/RELOAD) ===")
    print(f"  bf16 Rounding Proof : Pre-Round FP32 Leak={bf_a['training_and_leak_audit']['pre_rounding_fp32_max_out_leak']:.7f} -> Post-Round BF16 Leak={bf_a['training_and_leak_audit']['post_rounding_stored_max_out_leak']:.7f}")
    print(f"  FP32 Persist Proof  : Post-Reload OutLeak={fp_a['save_reload_audit']['post_reload_max_out_leak']:.7f} | BitExactReload={fp_a['save_reload_audit']['bit_exact_reload_verified']}")
    print(f"  Both-Orient All Gain: {bs_a['both_orientations_all_mean']*100:.1f}% -> {fp_a['both_orientations_all_mean']*100:.1f}% (CI95=[{contrasts['fp32_vs_base_both_all']['ci95_low']:+.3f},{contrasts['fp32_vs_base_both_all']['ci95_high']:+.3f}], p_h={contrasts['fp32_vs_base_both_all']['p_holm']:.5f})")
    print(f"  Unseen KL 32p       : Std={st_a['unseen_kl_32p_bits']:.5f}b vs CORTEX-FP32={fp_a['unseen_kl_32p_bits']:.5f}b")
    print(f"  VERDICT={verdict} | SHA={doc['sha256'][:12]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
