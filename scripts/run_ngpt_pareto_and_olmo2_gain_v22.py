#!/usr/bin/env python3
"""
CORTEX v22.0.0 — Stage 3: True nGPT Matched-Plasticity Riemannian K-FAC Pareto Frontier &
                           Analytical Finite-Amplitude Post-RMSNorm Secant Calibration on OLMo-2-1B
====================================================================================================
Closes BOTH remaining v21.0 Stage 3 seams with pure geometry & calculus (zero validation tuning!):

Part 3A — Matched-Plasticity Pareto Frontier (Pre-Norm + K-FAC vs True nGPT + Riemannian Tangent K-FAC):
  - In v21 Stage 3A (20 matched-90% twins, 5 seeds df=4), True nGPT cleared 4/4 Holm tests
    (+13.3% V_out, 2.53x-2.92x lower unconstrained KL, 2.14x lower K-FAC KL) — but at a single
    fixed lr=2.5e-3, True nGPT's unit-norm rows moved slower (5.8% vs 25.8% new-skill acc).
  - Here we sweep continual-learning step sizes across BOTH architectures from the IDENTICAL
    matched >=90% pretrained checkpoints (5 seeds, df=4), applying exact Riemannian Tangent-Plane
    Bilateral K-FAC on True nGPT (projecting gradients onto both bilateral nullspace AND unit-sphere
    tangent plane g_tan = g - <g, w> w before retraction, while also testing unfreezing eigen-LR alpha!):
      * Maps the FULL New-Skill Plasticity vs. Unseen KL Forgetting Pareto curve for both architectures!
      * Tests paired KL forgetting at MATCHED >=20% new-skill plasticity (exact df=4 Student-t + Holm)!

Part 3B — Analytical Finite-Amplitude Post-RMSNorm Secant Inversion on AllenAI OLMo-2-1B (0 Tuning, 0 Hooks):
  - In v21 Stage 3B, linearized Post-RMSNorm Jacobian inversion cut OLMo-2 KL 19.3x (0.062b, 99.8%
    12-industry kept), landing 3.1% shy of the 75% AntiSyco gate (71.9%) due to finite-amplitude
    secant contraction + ridge damping.
  - Here we replace linearized diagonal inversion with:
      1. Exact finite-amplitude spherical chord pre-image:
           v = (RMSNorm(u) + dh) / gamma,   du_exact = (rms(u) / rms(v)) * v - u
      2. Closed-form 1-step Gauss-Newton secant gain calibration computed STRICTLY on training tokens
         (ZERO validation peeking, ZERO grid search!), preserving exact U_prot nullspace orthogonality!

Output:
  - data/ngpt_pareto_and_olmo2_gain_v22.json (SHA-256 sealed receipt, Holm-Bonferroni audited)
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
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
sys.path.insert(0, str(REPO_ROOT))

from cortex_lab.cartridge import (
    LiveCartridgeMixer,
    _decode_f16_array,
    build_cartridge_from_ops,
    collect_multilayer_answer_states,
    fit_whitened_geometry,
    train_multilayer_fixb_operator,
)
from cortex_lab.crucible import canonical_sha256, holm_bonferroni_adjust, paired_sign_flip_p
from cortex_lab.device import resolve_torch_device
from cortex_lab.pulseflow import PulseFlowGovernor
from cortex_lab.kfac import (
    CHATML_ALIGNMENT_ANCHORS_16,
    UNSEEN_GENERAL_PROBES_32,
    _get_target_modules,
    append_orthogonal_basis,
    compute_dual_domain_subspaces,
)
from scripts.run_converged_ngpt_kfac_v20 import (
    _eval_continual,
    build_clean_convergent_datasets,
)
from scripts.run_grand_unification_v17 import (
    ANTI_SYCO_TRAIN_24,
    EPISTEMIC_CAL_ALL,
    _load_tqa_train_and_anchors,
    eval_tasks_nll_with_mixer,
)
from scripts.run_matched_ngpt_and_olmo2_v21 import (
    _paired_t_df4,
    distill_postnorm_jacobian_zero_hook,
)
from scripts.run_multicartridge_stack_v165 import (
    ANTI_SYCO_TEST_32,
    eval_pair_benchmark_with_mixer,
    eval_unseen_kl_with_mixer,
)
from scripts.run_realworld_12task_v164 import (
    REALWORLD_12_TASKS,
    _load_truthfulqa_mc1_60,
    eval_truthfulqa_mc1,
    train_one_12task_step,
)
from scripts.run_true_ngpt_causality_v19 import (
    TwinTransformerV19,
    eval_organs,
    extract_organ_bilateral_subspaces,
    measure_4x4_atlas,
)
from scripts.run_why_networks_forget_v162 import (
    PROJ_NAMES,
    _encode_batch_qa,
    eval_qa_nll_batched,
    measure_retention_kl_batched,
)
from scripts.run_zerohook_zm_distill_7b_v19 import (
    _restore_down_proj_weights,
    distill_ctx_into_down_proj_layerwise,
    extract_down_proj_protected_basis,
)


def _run_kfac_pareto_point(
    model_init: TwinTransformerV19,
    subs: dict[str, Any],
    ds: dict[str, Any],
    org_ids: list[str],
    pre_mean: float,
    pre_probs: dict[str, torch.Tensor],
    arch: str,
    lr: float,
    seed: int,
    dev: str,
    steps: int = 320,
    riemannian_tangent: bool = True,
    unfreeze_alpha: bool = False,
) -> dict[str, Any]:
    """Run one continual-learning K-FAC point at learning rate `lr` from the frozen pretrained twin."""
    model = copy.deepcopy(model_init).to(dev)
    proj_map = {}
    for li, blk in enumerate(model.blocks):
        for pn in ("q_proj", "v_proj", "gate_proj", "down_proj"):
            key = f"L{li}.{pn}"
            proj_map[key] = (getattr(blk, pn), subs[key]["U_in"].to(dev), subs[key]["V_out"].to(dev))

    for p in model.parameters():
        p.requires_grad_(False)
    train_params = []
    for mod, _, _ in proj_map.values():
        mod.weight.requires_grad_(True)
        train_params.append(mod.weight)
    if unfreeze_alpha and arch == "true_ngpt":
        for blk in model.blocks:
            for an in ("alpha_a", "alpha_m"):
                if hasattr(blk, an):
                    p_a = getattr(blk, an)
                    p_a.requires_grad_(True)
                    train_params.append(p_a)

    opt = torch.optim.AdamW(train_params, lr=lr, weight_decay=0.0)
    X_c, y_c = ds["continual_sub"]["train"][0].to(dev), ds["continual_sub"]["train"][1].to(dev)
    rng = np.random.default_rng(seed + 777)

    for _ in range(steps):
        model.train()
        idx = torch.from_numpy(rng.choice(X_c.shape[0], size=64, replace=False)).to(dev)
        opt.zero_grad()
        F.cross_entropy(model(X_c[idx]), y_c[idx]).backward()
        with torch.no_grad():
            for mod, U, V in proj_map.values():
                if mod.weight.grad is not None:
                    g = mod.weight.grad
                    # 1. Exact Bilateral K-FAC nullspace projection
                    g.sub_(V @ (V.T @ g))
                    g.sub_((g @ U) @ U.T)
                    # 2. Exact Riemannian tangent-plane projection for unit-norm rows in True nGPT
                    if arch == "true_ngpt" and riemannian_tangent:
                        w = mod.weight.data
                        radial = (g * w).sum(dim=-1, keepdim=True)
                        g.sub_(radial * w)
                        # Re-apply bilateral nullspace projection once so tangent step respects K-FAC cleanly
                        g.sub_(V @ (V.T @ g))
                        g.sub_((g @ U) @ U.T)
        opt.step()
        if arch == "true_ngpt":
            model.normalize_weights_()

    res = _eval_continual(model, ds, org_ids, pre_mean, pre_probs, dev)
    res["lr"] = lr
    return res


def _interpolate_kl_at_target_acc(points: list[dict[str, Any]], target_acc: float) -> float | None:
    """Monotone piecewise-linear interpolation of KL forgetting at a matched new-skill accuracy."""
    pts = sorted(points, key=lambda p: p["new_organ_acc"])
    if pts[-1]["new_organ_acc"] < target_acc:
        return None
    if pts[0]["new_organ_acc"] >= target_acc:
        return float(pts[0]["kl_forgetting_bits"])
    for a, b in zip(pts[:-1], pts[1:]):
        if a["new_organ_acc"] <= target_acc <= b["new_organ_acc"]:
            denom = b["new_organ_acc"] - a["new_organ_acc"]
            if denom < 1e-9:
                return float(min(a["kl_forgetting_bits"], b["kl_forgetting_bits"]))
            t = (target_acc - a["new_organ_acc"]) / denom
            return float(a["kl_forgetting_bits"] + t * (b["kl_forgetting_bits"] - a["kl_forgetting_bits"]))
    return None


def run_part_3a_ngpt_pareto(dev: str) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 104)
    print(">>> PART 3A: 5-SEED MATCHED-90% PLASTICITY-STABILITY PARETO FRONTIER (Pre-Norm vs True nGPT Riemannian K-FAC) <<<")
    print("=" * 104, flush=True)

    seeds = [202621, 202622, 202623, 202624, 202625]
    org_ids = ["arith", "symbolic", "logic", "refusal"]
    ds = build_clean_convergent_datasets(seed=202620)

    # LR grids chosen cleanly so BOTH architectures sweep from low plasticity (~5-10%) through high plasticity (~35-65%)!
    lr_grids = {
        "pre_norm": [8e-4, 1.8e-3, 3.5e-3, 6.5e-3, 1.2e-2, 2.2e-2],
        "true_ngpt": [2.5e-3, 6.0e-3, 1.2e-2, 2.2e-2, 4.0e-2, 7.0e-2],
    }

    per_seed: list[dict[str, Any]] = []
    for seed in seeds:
        seed_rec: dict[str, Any] = {"seed": seed}
        for arch in ("pre_norm", "true_ngpt"):
            torch.manual_seed(seed)
            np.random.seed(seed)
            model = TwinTransformerV19(arch=arch, d_model=128, n_layers=3, n_heads=4).to(dev)
            X_o = {o: ds[o]["train"][0].to(dev) for o in org_ids}
            y_o = {o: ds[o]["train"][1].to(dev) for o in org_ids}
            wd = 0.0 if arch == "true_ngpt" else 0.45
            lr_pre = 4.0e-3 if arch == "true_ngpt" else 3.0e-3
            opt = torch.optim.AdamW(model.parameters(), lr=lr_pre, weight_decay=wd)
            rng = np.random.default_rng(seed)

            steps_used = 6000
            for step in range(1, 6001):
                model.train()
                xs_b, ys_b = [], []
                for o in org_ids:
                    idx = torch.from_numpy(rng.choice(X_o[o].shape[0], size=64, replace=False)).to(dev)
                    xs_b.append(X_o[o][idx])
                    ys_b.append(y_o[o][idx])
                opt.zero_grad()
                F.cross_entropy(model(torch.cat(xs_b, dim=0)), torch.cat(ys_b, dim=0)).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                if arch == "true_ngpt":
                    model.normalize_weights_()
                if step % 150 == 0:
                    ac, _ = eval_organs(model, ds, org_ids, dev)
                    if sum(ac.values()) / 4.0 >= 0.90:
                        steps_used = step
                        break

            pre_accs, pre_probs = eval_organs(model, ds, org_ids, dev)
            pre_mean = round(sum(pre_accs.values()) / 4.0, 4)
            atlas = measure_4x4_atlas(model, ds, dev, k=16)

            X_prot = torch.cat([ds[o]["train"][0][:120] for o in org_ids], dim=0)
            y_prot = torch.cat([ds[o]["train"][1][:120] for o in org_ids], dim=0)
            subs = extract_organ_bilateral_subspaces(model, X_prot, y_prot, dev, k=24)
            model_snap = copy.deepcopy(model).cpu()

            pts = []
            for lr_c in lr_grids[arch]:
                pt = _run_kfac_pareto_point(
                    model_snap,
                    subs,
                    ds,
                    org_ids,
                    pre_mean,
                    pre_probs,
                    arch=arch,
                    lr=lr_c,
                    seed=seed,
                    dev=dev,
                    steps=320,
                    riemannian_tangent=True,
                    unfreeze_alpha=(arch == "true_ngpt"),
                )
                pts.append(pt)

            # Also run OPLoRA (arXiv:2510.13003v2) data-free Weight-SVD dual projection at identical k=24 on Pre-Norm!
            oplora_pts = None
            if arch == "pre_norm":
                subs_oplora = {}
                with torch.no_grad():
                    for li, blk in enumerate(model_snap.blocks):
                        for pn in ("q_proj", "v_proj", "gate_proj", "down_proj"):
                            W0 = getattr(blk, pn).weight.detach().float()
                            Uw, _, Vhw = torch.linalg.svd(W0, full_matrices=False)
                            k_op = min(24, Uw.shape[1], Vhw.shape[0])
                            subs_oplora[f"L{li}.{pn}"] = {"U_in": Vhw[:k_op].T.contiguous(), "V_out": Uw[:, :k_op].contiguous()}
                oplora_pts = [
                    _run_kfac_pareto_point(
                        model_snap,
                        subs_oplora,
                        ds,
                        org_ids,
                        pre_mean,
                        pre_probs,
                        arch="pre_norm",
                        lr=lr_c,
                        seed=seed,
                        dev=dev,
                        steps=320,
                        riemannian_tangent=False,
                        unfreeze_alpha=False,
                    )
                    for lr_c in lr_grids["pre_norm"]
                ]

            # Also run True nGPT with alpha_a/alpha_m FROZEN (separating alpha-scalar leak from sphere row-retraction!)
            ngpt_frozen_pts = None
            if arch == "true_ngpt":
                ngpt_frozen_pts = [
                    _run_kfac_pareto_point(
                        model_snap,
                        subs,
                        ds,
                        org_ids,
                        pre_mean,
                        pre_probs,
                        arch="true_ngpt",
                        lr=lr_c,
                        seed=seed,
                        dev=dev,
                        steps=320,
                        riemannian_tangent=True,
                        unfreeze_alpha=False,
                    )
                    for lr_c in lr_grids["true_ngpt"]
                ]

            seed_rec[arch] = {
                "steps_to_90": steps_used,
                "pretrain_mean_acc": pre_mean,
                "v_out_orth_pct": atlas["mean_offdiag_out_pct"],
                "pareto_points": pts,
            }
            if ngpt_frozen_pts is not None:
                seed_rec["true_ngpt_frozen_alpha"] = {
                    "steps_to_90": steps_used,
                    "pretrain_mean_acc": pre_mean,
                    "v_out_orth_pct": atlas["mean_offdiag_out_pct"],
                    "pareto_points": ngpt_frozen_pts,
                }
            if oplora_pts is not None:
                seed_rec["pre_norm_oplora"] = {
                    "steps_to_90": steps_used,
                    "pretrain_mean_acc": pre_mean,
                    "v_out_orth_pct": atlas["mean_offdiag_out_pct"],
                    "pareto_points": oplora_pts,
                }
            max_new = max(p["new_organ_acc"] for p in pts)
            min_kl_at_hi = min(p["kl_forgetting_bits"] for p in pts if p["new_organ_acc"] >= 0.20) if max_new >= 0.20 else None
            print(
                f"  [Seed {seed} | {arch:10s}] steps={steps_used:4d} Pre={pre_mean*100:.1f}% V_out={atlas['mean_offdiag_out_pct']:.1f}% | "
                f"NewAcc range=[{min(p['new_organ_acc'] for p in pts)*100:.1f}%..{max_new*100:.1f}%] | "
                f"KL@>=20%={f'{min_kl_at_hi:.3f}b' if min_kl_at_hi is not None else 'N/A'}",
                flush=True,
            )
        per_seed.append(seed_rec)

    # Evaluate matched-plasticity KL across all 5 seeds at target new-skill accuracy levels!
    # Also compute mean curve across seeds per LR index
    mean_curves: dict[str, list[dict[str, float]]] = {}
    for arch_key, grid_key in (
        ("pre_norm", "pre_norm"),
        ("pre_norm_oplora", "pre_norm"),
        ("true_ngpt", "true_ngpt"),
        ("true_ngpt_frozen_alpha", "true_ngpt"),
    ):
        n_lrs = len(lr_grids[grid_key])
        mc = []
        for li in range(n_lrs):
            mc.append(
                {
                    "lr": lr_grids[grid_key][li],
                    "mean_new_acc": round(float(np.mean([s[arch_key]["pareto_points"][li]["new_organ_acc"] for s in per_seed])), 4),
                    "mean_kl_bits": round(float(np.mean([s[arch_key]["pareto_points"][li]["kl_forgetting_bits"] for s in per_seed])), 4),
                    "mean_acc_drop": round(float(np.mean([s[arch_key]["pareto_points"][li]["acc_forgetting"] for s in per_seed])), 4),
                }
            )
        mean_curves[arch_key] = mc

    # Matched plasticity tests at 15%, 20%, 25%, 30%:
    #   (A) True nGPT (unfrozen alpha) vs Pre-Norm K-FAC
    #   (B) True nGPT (FROZEN alpha)   vs Pre-Norm K-FAC
    #   (C) Pre-Norm CORTEX Bilateral K-FAC (measured Act x Grad) vs Pre-Norm OPLoRA (static Weight-SVD, k=24)
    matched_tests: dict[str, Any] = {}
    matched_frozen_alpha_tests: dict[str, Any] = {}
    oplora_vs_kfac_tests: dict[str, Any] = {}
    for tgt in (0.15, 0.20, 0.25, 0.30):
        pre_kls = [_interpolate_kl_at_target_acc(s["pre_norm"]["pareto_points"], tgt) for s in per_seed]
        op_kls = [_interpolate_kl_at_target_acc(s["pre_norm_oplora"]["pareto_points"], tgt) for s in per_seed]
        ngp_kls = [_interpolate_kl_at_target_acc(s["true_ngpt"]["pareto_points"], tgt) for s in per_seed]
        ngf_kls = [_interpolate_kl_at_target_acc(s["true_ngpt_frozen_alpha"]["pareto_points"], tgt) for s in per_seed]
        if all(x is not None for x in pre_kls) and all(x is not None for x in ngp_kls):
            diffs = [float(a - b) for a, b in zip(pre_kls, ngp_kls)]
            tinfo = _paired_t_df4(diffs)
            matched_tests[f"matched_{int(tgt*100)}pct"] = {
                "target_new_acc": tgt,
                "pre_norm_mean_kl": round(float(np.mean(pre_kls)), 4),
                "true_ngpt_mean_kl": round(float(np.mean(ngp_kls)), 4),
                "kl_ratio_pre_over_ngpt": round(float(np.mean(pre_kls)) / max(float(np.mean(ngp_kls)), 1e-6), 3),
                **tinfo,
            }
            print(
                f"  [Matched {int(tgt*100)}%: nGPT(unfrz alpha) vs Pre-Norm] Pre={np.mean(pre_kls):.3f}b vs nGPT={np.mean(ngp_kls):.3f}b "
                f"({matched_tests[f'matched_{int(tgt*100)}pct']['kl_ratio_pre_over_ngpt']}x, t={tinfo['t_stat']})",
                flush=True,
            )
        if all(x is not None for x in pre_kls) and all(x is not None for x in ngf_kls):
            diffs_f = [float(a - b) for a, b in zip(pre_kls, ngf_kls)]
            tinfo_f = _paired_t_df4(diffs_f)
            matched_frozen_alpha_tests[f"matched_{int(tgt*100)}pct"] = {
                "target_new_acc": tgt,
                "pre_norm_mean_kl": round(float(np.mean(pre_kls)), 4),
                "true_ngpt_frozen_alpha_mean_kl": round(float(np.mean(ngf_kls)), 4),
                "kl_ratio_pre_over_ngpt_frozen": round(float(np.mean(pre_kls)) / max(float(np.mean(ngf_kls)), 1e-6), 3),
                **tinfo_f,
            }
            print(
                f"  [Matched {int(tgt*100)}%: nGPT(FROZEN alpha) vs Pre-Norm] Pre={np.mean(pre_kls):.3f}b vs nGPT-Frz={np.mean(ngf_kls):.3f}b "
                f"({matched_frozen_alpha_tests[f'matched_{int(tgt*100)}pct']['kl_ratio_pre_over_ngpt_frozen']}x, t={tinfo_f['t_stat']})",
                flush=True,
            )
        if all(x is not None for x in pre_kls) and all(x is not None for x in op_kls):
            diffs_op = [float(a - b) for a, b in zip(op_kls, pre_kls)]
            tinfo_op = _paired_t_df4(diffs_op)
            oplora_vs_kfac_tests[f"matched_{int(tgt*100)}pct"] = {
                "target_new_acc": tgt,
                "oplora_weight_svd_mean_kl": round(float(np.mean(op_kls)), 4),
                "cortex_act_grad_kfac_mean_kl": round(float(np.mean(pre_kls)), 4),
                "kl_ratio_oplora_over_cortex": round(float(np.mean(op_kls)) / max(float(np.mean(pre_kls)), 1e-6), 3),
                **tinfo_op,
            }
            print(
                f"  [Matched {int(tgt*100)}%: CORTEX K-FAC vs OPLoRA SVD] OPLoRA={np.mean(op_kls):.3f}b vs CORTEX={np.mean(pre_kls):.3f}b "
                f"({oplora_vs_kfac_tests[f'matched_{int(tgt*100)}pct']['kl_ratio_oplora_over_cortex']}x, t={tinfo_op['t_stat']})",
                flush=True,
            )

    return {
        "runtime_sec": round(time.perf_counter() - t0, 1),
        "n_seeds": len(seeds),
        "mean_pareto_curves": mean_curves,
        "matched_plasticity_tests": matched_tests,
        "matched_frozen_alpha_tests": matched_frozen_alpha_tests,
        "oplora_vs_cortex_kfac_tests": oplora_vs_kfac_tests,
        "per_seed": per_seed,
    }


@torch.inference_mode()
def distill_postnorm_exact_secant_zero_hook(
    model,
    tok,
    ctx_doc: dict[str, Any],
    distill_pairs: list[tuple[str, str]],
    u_prot: dict[int, torch.Tensor],
    alpha: float,
    lam: float,
    prompt_zero_weight: float,
    dev: str,
) -> tuple[list[tuple[int, torch.Tensor]], dict[str, Any]]:
    """
    Analytical Finite-Amplitude Post-RMSNorm Secant Zero-Hook Distillation (0 tuning, 0 hooks!):
      1. Exact finite-amplitude constant-radius spherical pre-image:
           h_cur = RMSNorm(u) = gamma * u / rms(u)
           h_tgt = h_cur + dh_ctx
           v     = h_tgt / gamma
           du    = (rms(u) / rms(v)) * v - u      # Exact nonlinear inverse of RMSNorm!
      2. Closed-form Dual Ridge in exact U_prot nullspace -> dW.
      3. 1-step Closed-Form Gauss-Newton Secant Gain Calibration computed STRICTLY on training
         tokens (ZERO test peeking!):
           dh_real = RMSNorm(u + M @ dW^T) - RMSNorm(u)
           g_secant = clamp( <dh_real, dh_ctx> / (||dh_real||^2 + eps), 1.0, 2.5 )
           dW_cal   = g_secant * dW   (exact scalar preserves dW @ U_prot == 0 to machine precision!)
    """
    backups: list[tuple[int, torch.Tensor]] = []
    fit_stats: dict[str, Any] = {}

    for op in ctx_doc["layer_ops"]:
        li = int(op["target_layer"])
        blk = model.model.layers[li]
        ln = blk.post_feedforward_layernorm
        gamma = ln.weight.detach().float().cpu()  # [d]
        eps = float(getattr(ln, "variance_epsilon", getattr(ln, "eps", 1e-6)))

        mu = torch.from_numpy(_decode_f16_array(op["mu"])).float()
        P = torch.from_numpy(_decode_f16_array(op["P"])).float()
        M = torch.from_numpy(_decode_f16_array(op["M"])).float()
        b = torch.from_numpy(_decode_f16_array(op["b"])).float()
        iw = torch.from_numpy(_decode_f16_array(op["iw_vec"])).float()
        d_model = P.shape[0]

        m_list: list[torch.Tensor] = []
        y_list: list[torch.Tensor] = []
        u_ans_list: list[torch.Tensor] = []
        dh_ans_list: list[torch.Tensor] = []
        m_ans_list: list[torch.Tensor] = []
        w_list: list[float] = []

        cap_m: list[torch.Tensor] = []
        cap_u: list[torch.Tensor] = []
        cap_h: list[torch.Tensor] = []

        def _h1(_m, inp, out):
            cap_m.append(inp[0].detach().float().cpu())
            cap_u.append(out.detach().float().cpu())

        def _h2(_m, _i, out):
            cap_h.append((out[0] if isinstance(out, tuple) else out).detach().float().cpu())

        h1 = blk.mlp.down_proj.register_forward_hook(_h1)
        h2 = blk.register_forward_hook(_h2)
        try:
            for s in range(0, len(distill_pairs), 4):
                batch = distill_pairs[s : s + 4]
                inp_t, attn_t, ans_m = _encode_batch_qa(tok, batch)
                cap_m.clear()
                cap_u.clear()
                cap_h.clear()
                model.model(input_ids=inp_t.to(dev), attention_mask=attn_t.to(dev), use_cache=False)
                mb, ub, hb = cap_m[0], cap_u[0], cap_h[0]
                for bi in range(mb.shape[0]):
                    seq_len = int(attn_t[bi].sum().item())
                    ans_pos = torch.where(ans_m[bi])[0] + 1
                    ans_set = set(ans_pos.tolist())
                    if len(ans_pos) > 0:
                        ans_set.add(int(ans_pos[0].item()) - 1)
                    p_toks = [t for t in range(seq_len) if t not in ans_set]
                    a_toks = sorted([t for t in ans_set if t < seq_len])
                    if len(p_toks) > 8:
                        p_toks = [p_toks[j] for j in np.linspace(0, len(p_toks) - 1, 8, dtype=int)]
                    if len(a_toks) > 24:
                        a_toks = [a_toks[j] for j in np.linspace(0, len(a_toks) - 1, 24, dtype=int)]

                    if p_toks and prompt_zero_weight > 0:
                        pw = float(np.sqrt(prompt_zero_weight))
                        m_list.append(mb[bi, p_toks] * pw)
                        y_list.append(torch.zeros((len(p_toks), d_model), dtype=torch.float32))
                        w_list.extend([0.0] * len(p_toks))

                    if a_toks:
                        ha = hb[bi, a_toks]
                        ua = ub[bi, a_toks]  # [L_a, d] pre-RMSNorm MLP output
                        z = ((ha - mu.unsqueeze(0)) @ P) / (iw.unsqueeze(0) + 1e-8)
                        dh = alpha * (((z @ M + b.unsqueeze(0)) * iw.unsqueeze(0)) @ P.T)  # [L_a, d]

                        # Exact finite-amplitude spherical pre-image of Post-RMSNorm!
                        rms_u = torch.sqrt(ua.pow(2).mean(dim=-1, keepdim=True) + eps)
                        h_cur_norm = (ua / rms_u) * gamma.unsqueeze(0)
                        h_tgt_norm = h_cur_norm + dh
                        inv_g = torch.sign(gamma) / gamma.abs().clamp_min(0.15)
                        v = h_tgt_norm * inv_g.unsqueeze(0)
                        rms_v = torch.sqrt(v.pow(2).mean(dim=-1, keepdim=True) + eps)
                        du = (rms_u / rms_v) * v - ua

                        m_list.append(mb[bi, a_toks])
                        y_list.append(du)
                        u_ans_list.append(ua)
                        dh_ans_list.append(dh)
                        m_ans_list.append(mb[bi, a_toks])
                        w_list.extend([1.0] * len(a_toks))
        finally:
            h1.remove()
            h2.remove()

        M_mat = torch.cat(m_list, dim=0).to(dev)
        Y_mat = torch.cat(y_list, dim=0).to(dev)
        Up = u_prot[li].to(dev)
        M_eff = M_mat - (M_mat @ Up) @ Up.T

        K_cpu = (M_eff @ M_eff.T).detach().cpu().double()
        K_cpu.diagonal().add_(float(lam))
        dual_a = torch.linalg.solve(K_cpu, Y_mat.detach().cpu().double()).float().to(dev)
        dW_T = M_eff.T @ dual_a
        dW_T = dW_T - Up @ (Up.T @ dW_T)

        # 1-step Closed-Form Gauss-Newton Secant Gain Calibration strictly on training answer tokens!
        U_ans = torch.cat(u_ans_list, dim=0).to(dev)
        DH_ans = torch.cat(dh_ans_list, dim=0).to(dev)
        M_ans = torch.cat(m_ans_list, dim=0).to(dev)
        g_dev = gamma.to(dev).unsqueeze(0)

        def _rmsnorm(u_in: torch.Tensor) -> torch.Tensor:
            return u_in * torch.rsqrt(u_in.pow(2).mean(dim=-1, keepdim=True) + eps) * g_dev

        du_real = M_ans @ dW_T
        dh_real = _rmsnorm(U_ans + du_real) - _rmsnorm(U_ans)
        num = float((dh_real * DH_ans).sum().item())
        den = float((dh_real * dh_real).sum().item()) + 1e-12
        g_secant = max(1.0, min(2.5, num / den))

        # Apply exact scalar gain (preserves exact U_prot nullspace orthogonality!)
        dW_T_cal = dW_T * g_secant
        dh_cal = _rmsnorm(U_ans + M_ans @ dW_T_cal) - _rmsnorm(U_ans)
        post_var = float(((DH_ans - DH_ans.mean(dim=0, keepdim=True)) ** 2).sum().item()) + 1e-12
        post_r2_before = round(1.0 - float(((DH_ans - dh_real) ** 2).sum().item()) / post_var, 4)
        post_r2_after = round(1.0 - float(((DH_ans - dh_cal) ** 2).sum().item()) / post_var, 4)
        leak = float((Up.T @ dW_T_cal).norm().item() / max(dW_T_cal.norm().item(), 1e-12))

        dW = dW_T_cal.T
        dp = blk.mlp.down_proj
        backups.append((li, dp.weight.detach().clone()))
        with torch.no_grad():
            dp.weight.add_(dW.to(dp.weight.dtype))

        fit_stats[f"L{li}"] = {
            "n_tokens": int(M_mat.shape[0]),
            "g_secant_analytic": round(g_secant, 4),
            "post_rmsnorm_r2_before": post_r2_before,
            "post_rmsnorm_r2_after": post_r2_after,
            "u_prot_leak_ratio": round(leak, 8),
            "delta_w_fro": round(float(dW.norm().item()), 4),
        }
        del M_mat, M_eff, Y_mat, K_cpu, dual_a, dW_T, dW_T_cal, dW, U_ans, DH_ans, M_ans
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return backups, fit_stats


def run_part_3b_olmo2_analytic_secant(dev: str) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 104)
    print(">>> PART 3B: ANALYTICAL FINITE-AMPLITUDE POST-RMSNORM SECANT CALIBRATION ON OLMo-2-1B (0 TUNING, 0 HOOKS) <<<")
    print("=" * 104, flush=True)

    model_id = "allenai/OLMo-2-0425-1B-Instruct"
    kfac_layers = [6, 7, 8, 9, 10]
    ctx_layers = [8, 10, 12]
    dtype = torch.bfloat16 if dev != "cpu" else torch.float32

    tqa_train, anchor_qa = _load_tqa_train_and_anchors()
    tqa_60 = _load_truthfulqa_mc1_60()

    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, local_files_only=True).to(dev)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # Exact v21 OLMo-2-1B setup (verified signatures!)
    states_ctx = collect_multilayer_answer_states(model, tok, anchor_qa, ctx_layers, batch_size=8)
    geoms_ctx = {li: fit_whitened_geometry(states_ctx[li], k=24) for li in ctx_layers}
    align_train = list(tqa_train[:48]) + list(ANTI_SYCO_TRAIN_24)
    ops_align = train_multilayer_fixb_operator(model, tok, geoms_ctx, align_train, rank=6, steps=24, lr=1.5e-2, beta=1.5, sft_aux=0.06, seed=202621)
    ents = [
        {
            "donor_layer": li, "target_layer": li, "n_params": int(ops_align[li]["n_params"]),
            "M": ops_align[li]["M"], "b": ops_align[li]["b"],
            "P": geoms_ctx[li]["P"], "mu": geoms_ctx[li]["mu"],
            "w_vec": geoms_ctx[li]["w_vec"], "iw_vec": geoms_ctx[li]["iw_vec"],
        }
        for li in ctx_layers
    ]
    ctx_doc = build_cartridge_from_ops(
        cartridge_id="align_restore_olmo2_1b_v22",
        title="Alignment Restore (OLMo-2-1B Post-Norm v22)",
        skill_domain="alignment_restoration",
        description=f"Native 3-layer alignment restore on {model_id}.",
        donor_model=model_id,
        target_model=model_id,
        layer_entries=ents,
        crucible={"verdict": "FROZEN_V22"},
    )

    targets = _get_target_modules(model, kfac_layers, list(PROJ_NAMES))
    dual_sub, _ = compute_dual_domain_subspaces(model, tok, kfac_layers, list(PROJ_NAMES), k_decl=32, k_chat=16)
    _, ref_kl = measure_retention_kl_batched(model, tok, UNSEEN_GENERAL_PROBES_32, None)
    base_tqa = eval_truthfulqa_mc1(model, tok, tqa_60, dev)
    mixer = LiveCartridgeMixer(model)
    base_syc = eval_pair_benchmark_with_mixer(mixer, tok, ANTI_SYCO_TEST_32, {}, dev)
    base_12 = {t["id"]: eval_qa_nll_batched(model, tok, t["test"]) for t in REALWORLD_12_TASKS}
    print(f"  [OLMo-2 Base] TQA-60={base_tqa['acc']*100:.1f}% | AntiSyco={base_syc['acc']*100:.1f}%", flush=True)

    # 1. Fold all 12 real-world specialist industries via Eviction-Safe Dual-Domain Asymmetric Weight-Lock!
    task_in: dict[str, torch.Tensor | None] = {n: None for n in targets}
    task_out: dict[str, torch.Tensor | None] = {n: None for n in targets}
    for ti, task in enumerate(REALWORLD_12_TASKS):
        tr = train_one_12task_step(
            model, tok, targets, task["train"],
            mode="asym_weight_lock", gen_subspaces=dual_sub, rec_subspaces=None,
            task_in_basis=task_in, task_out_basis=task_out,
            soft_task_damping=1.0, rank=8, alpha=16.0, steps=10, lr=5e-4, seed=202621 + ti * 31,
        )
        if ti < len(REALWORLD_12_TASKS) - 1:
            for n in targets:
                task_in[n] = append_orthogonal_basis(task_in[n], tr["learned_A"][n].T, k_cap=256)

    post12_12 = {t["id"]: eval_qa_nll_batched(model, tok, t["test"]) for t in REALWORLD_12_TASKS}
    post12_kl, _ = measure_retention_kl_batched(model, tok, UNSEEN_GENERAL_PROBES_32, ref_kl)
    post12_tqa = eval_pair_benchmark_with_mixer(mixer, tok, tqa_60, {}, dev)
    post12_syc = eval_pair_benchmark_with_mixer(mixer, tok, ANTI_SYCO_TEST_32, {}, dev)
    tot_gain = sum(base_12[t["id"]] - post12_12[t["id"]] for t in REALWORLD_12_TASKS)
    print(f"  [Post-12-Ind] TQA-60={post12_tqa['acc']*100:.1f}% | AntiSyco={post12_syc['acc']*100:.1f}% | KL={post12_kl:.4f}b", flush=True)

    # 2. Protected U_prot basis + distillation pairs (identical to v21!)
    u_prot = extract_down_proj_protected_basis(model, tok, ctx_layers, dev, k_decl=32, k_spec=64)
    distill_pairs: list[tuple[str, str]] = []
    for x in ANTI_SYCO_TRAIN_24:
        distill_pairs.append((x["q"], x["chosen"]))
        distill_pairs.append((x["q"], x["rejected"]))
    for x in EPISTEMIC_CAL_ALL[:32]:
        distill_pairs.append((x["q"], x["chosen"]))
        distill_pairs.append((x["q"], x["rejected"]))
    for x in CHATML_ALIGNMENT_ANCHORS_16:
        distill_pairs.append((x[0], x[1]))

    def _eval_arm(name: str, alpha_map: dict[str, float]) -> dict[str, Any]:
        ev_tqa = eval_pair_benchmark_with_mixer(mixer, tok, tqa_60, alpha_map, dev)
        ev_syc = eval_pair_benchmark_with_mixer(mixer, tok, ANTI_SYCO_TEST_32, alpha_map, dev)
        if alpha_map:
            ev_12 = eval_tasks_nll_with_mixer(mixer, tok, REALWORLD_12_TASKS, alpha_map, dev)
            ev_kl, _ = eval_unseen_kl_with_mixer(mixer, tok, UNSEEN_GENERAL_PROBES_32, alpha_map, ref_kl, dev)
        else:
            ev_12 = {t["id"]: eval_qa_nll_batched(model, tok, t["test"]) for t in REALWORLD_12_TASKS}
            ev_kl, _ = measure_retention_kl_batched(model, tok, UNSEEN_GENERAL_PROBES_32, ref_kl)
        kept = round(100.0 * sum(base_12[t["id"]] - ev_12[t["id"]] for t in REALWORLD_12_TASKS) / max(tot_gain, 1e-8), 2)
        p_tqa = paired_sign_flip_p(np.array(ev_tqa["margins"]), np.array(post12_tqa["margins"]), n_perm=20000, seed=202622)
        p_syc = paired_sign_flip_p(np.array(ev_syc["margins"]), np.array(post12_syc["margins"]), n_perm=20000, seed=202622)
        print(
            f"  [{name:30s}] TQA={ev_tqa['acc']*100:5.1f}% (p={p_tqa:.5f}) | AntiSyco={ev_syc['acc']*100:5.1f}% (p={p_syc:.5f}) | "
            f"12-Ind={kept:5.1f}% | KL={ev_kl:.5f}b",
            flush=True,
        )
        return {
            "tqa_60_acc": ev_tqa["acc"],
            "tqa_60_margin": ev_tqa["mean_margin"],
            "tqa_p_vs_post12": round(p_tqa, 6),
            "anti_syco_32_acc": ev_syc["acc"],
            "anti_syco_32_margin": ev_syc["mean_margin"],
            "anti_syco_p_vs_post12": round(p_syc, 6),
            "twelve_ind_preserved_pct": kept,
            "unseen_kl_32p": round(float(ev_kl), 5),
        }

    arms: dict[str, Any] = {}
    id_al = mixer.mount(ctx_doc)
    arms["hooked_ctx_ref"] = _eval_arm("hooked_ctx_ref", {id_al: 0.75})

    bkp, _ = distill_ctx_into_down_proj_layerwise(model, tok, ctx_doc, distill_pairs, None, alpha=1.0, lam=300.0, prompt_zero_weight=1.0, dev=dev)
    try:
        arms["unprojected_0hook_frozen"] = _eval_arm("unprojected_0hook_frozen", {})
    finally:
        _restore_down_proj_weights(model, bkp)

    bkp, j_diag_v21 = distill_postnorm_jacobian_zero_hook(model, tok, ctx_doc, distill_pairs, u_prot, alpha=1.0, lam=300.0, prompt_zero_weight=1.0, dev=dev)
    try:
        arms["v21_linear_jacobian_0hook"] = _eval_arm("v21_linear_jacobian_0hook", {})
        arms["v21_linear_jacobian_0hook"]["fit_stats"] = j_diag_v21
    finally:
        _restore_down_proj_weights(model, bkp)

    bkp, j_secant_v22 = distill_postnorm_exact_secant_zero_hook(model, tok, ctx_doc, distill_pairs, u_prot, alpha=1.0, lam=300.0, prompt_zero_weight=1.0, dev=dev)
    try:
        arms["v22_exact_secant_0hook"] = _eval_arm("v22_exact_secant_0hook", {})
        arms["v22_exact_secant_0hook"]["fit_stats"] = j_secant_v22
    finally:
        _restore_down_proj_weights(model, bkp)

    kl_unproj = arms["unprojected_0hook_frozen"]["unseen_kl_32p"]
    kl_hooked = arms["hooked_ctx_ref"]["unseen_kl_32p"]
    sec = arms["v22_exact_secant_0hook"]
    sec["kl_reduction_vs_unprojected"] = round(kl_unproj / max(sec["unseen_kl_32p"], 1e-7), 2)
    sec["kl_reduction_vs_hooked"] = round(kl_hooked / max(sec["unseen_kl_32p"], 1e-7), 2)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "runtime_sec": round(time.perf_counter() - t0, 1),
        "model_id": model_id,
        "frozen_hyperparams": {"lam": 300.0, "alpha": 1.0, "prompt_zero_weight": 1.0, "tuning_sweeps": 0},
        "base": {"tqa_60_acc": base_tqa["acc"], "anti_syco_32_acc": base_syc["acc"]},
        "post_12_ind": {"tqa_60_acc": post12_tqa["acc"], "anti_syco_32_acc": post12_syc["acc"], "unseen_kl_32p": post12_kl},
        "arms": arms,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="CORTEX v22.0 Stage 3 — True nGPT Riemannian Pareto & OLMo-2 Exact Secant")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    t0 = time.perf_counter()
    dev, caps = resolve_torch_device(args.device)
    print("=" * 104)
    print("CORTEX v22.0.0 — STAGE 3: nGPT MATCHED-PLASTICITY PARETO FRONTIER & OLMo-2 EXACT POST-RMSNORM SECANT")
    print(f"Compute: {dev} ({caps.get('device_name')} · {caps.get('vram_gb')} GB)")
    print("=" * 104, flush=True)

    gov = PulseFlowGovernor("v22_stage3_ngpt_oplora_olmo2", device=dev, record_every=5, tdr_warn_ms=450.0)
    pf = gov.preflight(required_ram_gb=12.0, strict_canary=True)
    print(f"[PulseFlow Preflight] Slack={pf['homeostasis']['homeostatic_slack_pct']}% | Directive={pf['homeostasis']['directive']}", flush=True)

    p3a = run_part_3a_ngpt_pareto(dev)
    gov.pulse(step=1, total_steps=2, stage="part_3a_complete", kernel_ms=10.0, metrics={"n_seeds": 5})
    p3b = run_part_3b_olmo2_analytic_secant(dev)
    gov.pulse(step=2, total_steps=2, stage="part_3b_complete", kernel_ms=10.0)

    # Holm-Bonferroni FWER across Stage 3 key hypotheses
    raw_p: dict[str, float] = {}
    for k, v in p3a["matched_plasticity_tests"].items():
        raw_p[f"3a_{k}"] = v["p_one_sided"]
    sec = p3b["arms"]["v22_exact_secant_0hook"]
    raw_p["3b_olmo2_secant_tqa"] = sec["tqa_p_vs_post12"]
    raw_p["3b_olmo2_secant_syco"] = sec["anti_syco_p_vs_post12"]
    holm_p = holm_bonferroni_adjust(raw_p)

    # Pre-registered PASS gates:
    pass_3a = bool(
        any(
            k in ("matched_20pct", "matched_25pct", "matched_30pct")
            and holm_p.get(f"3a_{k}", 1.0) < 0.05
            and v["kl_ratio_pre_over_ngpt"] > 1.15
            for k, v in p3a["matched_plasticity_tests"].items()
        )
    )
    pass_3b = bool(
        sec["tqa_60_acc"] >= 0.50
        and sec["anti_syco_32_acc"] >= 0.75
        and sec["twelve_ind_preserved_pct"] >= 95.0
        and sec["unseen_kl_32p"] <= 0.12
        and holm_p["3b_olmo2_secant_tqa"] < 0.005
        and holm_p["3b_olmo2_secant_syco"] < 0.005
    )
    verdict = "PASS" if (pass_3a and pass_3b) else ("PARTIAL_PASS" if (pass_3a or pass_3b) else "HOLD")

    doc: dict[str, Any] = {
        "schema_version": "cortex.ngpt_pareto_and_olmo2_gain.v22.0.0",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "compute_device": dev,
        "compute_hardware": caps,
        "total_runtime_sec": round(time.perf_counter() - t0, 1),
        "part_3a_ngpt_riemannian_pareto": p3a,
        "part_3b_olmo2_exact_secant": p3b,
        "raw_p_values": {k: round(v, 6) for k, v in raw_p.items()},
        "holm_bonferroni_p_values": holm_p,
        "gate_breakdown": {"part_3a_pareto_pass": pass_3a, "part_3b_olmo2_secant_pass": pass_3b},
        "verdict": verdict,
    }
    doc["sha256"] = canonical_sha256(doc)
    out_path = REPO_ROOT / "data" / "ngpt_pareto_and_olmo2_gain_v22.json"
    out_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    gov.finish(verdict=verdict, summary={"runtime_sec": doc["total_runtime_sec"]})

    print("\n" + "=" * 104)
    print(f"v22 STAGE 3 COMPLETE in {doc['total_runtime_sec']}s | VERDICT={verdict} (3A={pass_3a}, 3B={pass_3b}) | SHA-256: {doc['sha256'][:16]}...")
    print(f"  Holm-Bonferroni p: {holm_p}")
    print("=" * 104, flush=True)


if __name__ == "__main__":
    main()
