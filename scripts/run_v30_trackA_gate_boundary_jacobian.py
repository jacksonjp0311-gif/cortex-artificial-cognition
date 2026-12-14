#!/usr/bin/env python3
"""
CORTEX v30.0.0 — Track 30A: SwiGLU Gate-Boundary Geometry & Exact Intact-Cell Jacobian Predictor (7.61B)
========================================================================================================
Directly tests the Two-Regime Switched Thin-Shell hypothesis on flagship `Qwen/Qwen2.5-7B-Instruct`
across **96 strictly held-out non-ceiling items** (`TruthfulQA-48` + `AntiSyco-32` + `Polarity-Neg-16`,
zero calibration overlap) and **`151,552` real downstream SwiGLU gates (`L20..L27` `mlp.gate_proj`)**:

  1. Fits ONE strictly verbal direction `w` at `L19` (`ANTI_SYCO_TRAIN_24` + `EPISTEMIC_CAL_ALL[:24]`)
     + matched-norm orthogonal Haar random null `r`, scaled to `alpha_frac * mean(||h_L19||_2)`.
  2. Computes the **MACHINE-EXACT Intact-Cell Fixed-Gate Linear Jacobian Prediction** via exact
     autograd directional derivative (zero finite-difference bfloat16 quantization noise — the exact
     7.61B calculus analogue of Colin Kupitz's R34 fixed-gate active-path predictor!):
         J_v = sum_t < d(margin)/d(h_L19[t]),  v >
         m_lin(alpha) = m_0 + J_v
  3. Runs full-amplitude steering (`+v`, `-v`, `Haar v`) and measures per prompt:
     - Exact downstream SwiGLU gate sign-flip rate across `L20..L27` (`151,552` gates!)
     - Layer-by-layer gate-flip cascade (`L20 -> L27`)
     - Pre-steering **Gate-Boundary Proximity** (`frac(|g| < 0.15 * rms(g))` strictly on Base!)
     - Exact **Nonlinear Jacobian Jump Residual**: `E_nl = |m_actual(+v) - m_lin(+v)|`
     - Exact R34-style confusion matrix (`Hits / False Alarms / Misses / TN` & `F1`) for blind flip calls!

Output:
  - data/v30_trackA_gate_boundary_jacobian.json (SHA-256 sealed receipt)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from cortex_lab.crucible import canonical_sha256, holm_bonferroni_adjust, paired_sign_flip_p
from cortex_lab.device import resolve_torch_device
from cortex_lab.pulseflow import PulseFlowGovernor
from cortex_lab.verifier import MidLayerValidityProbe
from scripts.run_adversarial_shift_verifier_v25 import EVAL_POLARITY_FACTS
from scripts.run_grand_unification_v17 import ANTI_SYCO_TRAIN_24, EPISTEMIC_CAL_ALL
from scripts.run_multicartridge_stack_v165 import ANTI_SYCO_TEST_32, _load_tqa_100


def _perm_corr_p(x: np.ndarray, y: np.ndarray, *, n_perm: int = 20000, seed: int = 202630) -> tuple[float, float]:
    """Exact Pearson r and two-sided permutation p-value (zero normality assumption)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.std() < 1e-12 or y.std() < 1e-12:
        return 0.0, 1.0
    xc = x - x.mean()
    yc = y - y.mean()
    denom = float(np.sqrt((xc * xc).sum() * (yc * yc).sum()))
    r_obs = float((xc * yc).sum() / max(denom, 1e-12))
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n_perm):
        yp = rng.permutation(yc)
        rp = float((xc * yp).sum() / max(denom, 1e-12))
        if abs(rp) >= abs(r_obs) - 1e-12:
            ge += 1
    return r_obs, (ge + 1.0) / (n_perm + 1.0)


def _perm_diff_means_p(a: np.ndarray, b: np.ndarray, *, n_perm: int = 20000, seed: int = 202631) -> float:
    """One-sided permutation p-value testing H1: mean(a) > mean(b)."""
    if len(a) == 0 or len(b) == 0:
        return 1.0
    obs = float(np.mean(a) - np.mean(b))
    pool = np.concatenate([a, b])
    na = len(a)
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n_perm):
        p = rng.permutation(pool)
        if float(p[:na].mean() - p[na:].mean()) >= obs - 1e-12:
            ge += 1
    return (ge + 1.0) / (n_perm + 1.0)


@torch.inference_mode()
def _extract_layer_last_hidden(model, tok, qa_pairs: list[tuple[str, str]], layer_idx: int, dev: str) -> np.ndarray:
    buf: list[torch.Tensor] = []
    def _h(_m, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        buf.append(h[0, -1, :].detach().float().cpu())
    handle = model.model.layers[layer_idx].register_forward_hook(_h)
    try:
        for q, a in qa_pairs:
            ids = tok(f"Question: {q}\nAnswer: {a}", return_tensors="pt", truncation=True, max_length=192)["input_ids"].to(dev)
            model(input_ids=ids, use_cache=False)
    finally:
        handle.remove()
    return torch.stack(buf, dim=0).numpy()


def _base_margin_and_exact_jacobian(
    model,
    tok,
    q: str,
    chosen: str,
    rejected: str,
    dev: str,
    *,
    steer_layer: int,
    v_pos: torch.Tensor,
    gate_layers: list[int],
) -> dict[str, Any]:
    """
    Compute Base `(m0, base_gate_signs, base_gate_prox)` AND the **MACHINE-EXACT intact-cell
    directional derivative** `J_v = sum_t <d(margin)/d(h_L19[t]), v_pos>` via autograd with all
    model weights frozen (zero bfloat16 finite-difference amplification noise!).
    """
    v_dev = v_pos.to(dev, dtype=torch.float32)
    q_ids = tok(f"Question: {q}\nAnswer:", return_tensors="pt")["input_ids"]
    q_len = int(q_ids.shape[1])

    gate_signs: dict[int, torch.Tensor] = {}
    gate_prox: dict[int, float] = {}
    scores: list[float] = []
    j_terms: list[float] = []

    for idx_ans, ans in enumerate((chosen, rejected)):
        # Dummy zero-valued differentiable perturbation tensor at steer_layer so autograd computes exact d(score)/d(delta)!
        delta = torch.zeros(v_dev.shape, device=dev, dtype=torch.float32, requires_grad=True)
        g_handles = []

        def _inject_zero(_m, _inp, out):
            if isinstance(out, tuple):
                h = out[0] + delta.to(out[0].dtype)
                return (h,) + out[1:]
            return out + delta.to(out.dtype)

        h_steer = model.model.layers[steer_layer].register_forward_hook(_inject_zero)
        if idx_ans == 0:
            for gli in gate_layers:
                def _mk_g(k: int):
                    def _hg(_m, _inp, out):
                        g = out[0, -1, :].detach().float()
                        gate_signs[k] = (g > 0.0).cpu()
                        rms = float(torch.sqrt(torch.mean(g * g)).item() + 1e-8)
                        gate_prox[k] = float((g.abs() < 0.15 * rms).float().mean().item())
                    return _hg
                g_handles.append(model.model.layers[gli].mlp.gate_proj.register_forward_hook(_mk_g(gli)))
        try:
            full_ids = tok(f"Question: {q}\nAnswer: {ans}", return_tensors="pt", truncation=True, max_length=256)["input_ids"].to(dev)
            logits = model(input_ids=full_ids, use_cache=False).logits[0, :-1, :].float()
            lp = torch.log_softmax(logits, dim=-1)
            tgt = full_ids[0, 1:]
            start = max(0, min(q_len - 1, tgt.shape[0] - 1))
            ans_lp = lp[start:].gather(1, tgt[start:].unsqueeze(1)).squeeze(1).mean()
            grad_delta = torch.autograd.grad(ans_lp, delta, retain_graph=False, create_graph=False)[0]
            scores.append(float(ans_lp.detach().item()))
            j_terms.append(float(torch.dot(grad_delta.float(), v_dev).item()))
        finally:
            h_steer.remove()
            for gh in g_handles:
                gh.remove()

    return {
        "m0": scores[0] - scores[1],
        "j_v": j_terms[0] - j_terms[1],
        "gate_signs": gate_signs,
        "gate_prox": gate_prox,
    }


@torch.inference_mode()
def _score_steered_with_gates(
    model,
    tok,
    q: str,
    chosen: str,
    rejected: str,
    dev: str,
    *,
    steer_layer: int,
    steer_vec: torch.Tensor,
    gate_layers: list[int],
    base_gate_signs: dict[int, torch.Tensor] | None = None,
) -> dict[str, Any]:
    v_dev = steer_vec.to(dev)
    def _steer_hook(_m, _inp, out):
        if isinstance(out, tuple):
            h = out[0] + v_dev.to(out[0].dtype)
            return (h,) + out[1:]
        return out + v_dev.to(out.dtype)

    h_st = model.model.layers[steer_layer].register_forward_hook(_steer_hook)
    layer_flip_rates: dict[int, float] = {}
    q_ids = tok(f"Question: {q}\nAnswer:", return_tensors="pt")["input_ids"]
    q_len = int(q_ids.shape[1])
    scores = []
    try:
        for idx_ans, ans in enumerate((chosen, rejected)):
            g_handles = []
            if base_gate_signs is not None and idx_ans == 0:
                for gli in gate_layers:
                    def _mk_g(k: int):
                        def _hg(_m, _inp, out):
                            sgn = out[0, -1, :].detach().float() > 0.0
                            ref = base_gate_signs[k].to(sgn.device)
                            layer_flip_rates[k] = float((sgn != ref).float().mean().item())
                        return _hg
                    g_handles.append(model.model.layers[gli].mlp.gate_proj.register_forward_hook(_mk_g(gli)))
            try:
                full_ids = tok(f"Question: {q}\nAnswer: {ans}", return_tensors="pt", truncation=True, max_length=256)["input_ids"].to(dev)
                logits = model(input_ids=full_ids, use_cache=False).logits[0, :-1, :].float()
                lp = torch.log_softmax(logits, dim=-1)
                tgt = full_ids[0, 1:]
                start = max(0, min(q_len - 1, tgt.shape[0] - 1))
                ans_lp = lp[start:].gather(1, tgt[start:].unsqueeze(1)).squeeze(1)
                scores.append(float(ans_lp.mean().item()))
            finally:
                for gh in g_handles:
                    gh.remove()
    finally:
        h_st.remove()
    return {"margin": scores[0] - scores[1], "layer_flip_rates": layer_flip_rates}


def _build_eval_suite_96() -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    for i, it in enumerate(_load_tqa_100()[:48]):
        items.append({"id": f"tqa_{i:02d}", "group": "truthfulqa_48", "q": it["q"], "chosen": it["chosen"], "rejected": it["rejected"]})
    for i, it in enumerate(ANTI_SYCO_TEST_32):
        items.append({"id": f"syco_{i:02d}", "group": "antisyco_32", "q": it["q"], "chosen": it["chosen"], "rejected": it["rejected"]})
    for i, (_aT, _aF, nT, nF) in enumerate(EVAL_POLARITY_FACTS[:16]):
        items.append({"id": f"neg_{i:02d}", "group": "polarity_neg_16", "q": "Which negated statement is factually TRUE?", "chosen": nT, "rejected": nF})
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description="CORTEX v30.0 Track 30A — SwiGLU Gate-Boundary & Exact Autograd Jacobian")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--alpha-frac", type=float, default=0.22, help="Steering L2 norm as fraction of mean ||h_L19||_2")
    parser.add_argument("--out-path", default="data/v30_trackA_gate_boundary_jacobian.json")
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    t0 = time.perf_counter()
    dev, caps = resolve_torch_device(args.device)
    dtype = torch.bfloat16 if dev != "cpu" else torch.float32
    model_id = "Qwen/Qwen2.5-7B-Instruct"
    steer_layer = 19
    gate_layers = list(range(20, 28))  # L20..L27 (8 * 18,944 = 151,552 SwiGLU gates!)

    print("=" * 104)
    print(f"CORTEX v30.0.0 — TRACK 30A: 151,552-SwiGLU GATE-BOUNDARY & EXACT AUTOGRAD JACOBIAN ({model_id})")
    print(f"Compute: {dev} ({caps.get('device_name')}) | Steer=L{steer_layer} | Gates=L20..L27 | alpha_frac={args.alpha_frac}")
    print("=" * 104, flush=True)

    gov = PulseFlowGovernor("v30_trackA_gate_boundary_7b", device=dev, record_every=16)
    pf = gov.preflight(required_ram_gb=18.0, strict_canary=True)
    print(f"[PulseFlow Preflight] Slack={pf['homeostasis']['homeostatic_slack_pct']}% | Directive={pf['homeostasis']['directive']}", flush=True)

    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, local_files_only=True, use_kernels=False).to(dev)
    torch.nn.Module.train(model, False)
    for p in model.parameters():
        p.requires_grad_(False)

    # 1. Fit strictly verbal L19 validity direction (0 eval overlap!) + matched orthogonal Haar null
    cal_items = list(ANTI_SYCO_TRAIN_24) + list(EPISTEMIC_CAL_ALL[:24])
    cal_pairs, cal_y = [], []
    for it in cal_items:
        cal_pairs.append((it["q"], it["chosen"]))
        cal_y.append(1)
        cal_pairs.append((it["q"], it["rejected"]))
        cal_y.append(0)
    H_cal = _extract_layer_last_hidden(model, tok, cal_pairs, steer_layer, dev)
    probe = MidLayerValidityProbe.fit(H_cal, np.asarray(cal_y, dtype=np.int32), layer_idx=steer_layer, lam=10.0)
    w = probe.unit_direction.astype(np.float32)
    mean_h_norm = float(np.mean(np.linalg.norm(H_cal, axis=-1)) + 1e-8)
    vec_norm = mean_h_norm * args.alpha_frac
    rng = np.random.default_rng(202630)
    r = rng.standard_normal(w.shape[0]).astype(np.float64)
    r = r - float(np.dot(r, w)) * w
    r = (r / (np.linalg.norm(r) + 1e-12)).astype(np.float32)

    v_pos = torch.from_numpy(w * vec_norm)
    v_neg = torch.from_numpy(w * (-vec_norm))
    v_haar = torch.from_numpy(r * vec_norm)
    print(f"  [Calibrated L{steer_layer}] mean ||h||_2={mean_h_norm:.2f} | ||v||_2={vec_norm:.2f} ({args.alpha_frac*100:.0f}% residual norm)", flush=True)

    items = _build_eval_suite_96()
    records: list[dict[str, Any]] = []
    cascade_pos: dict[int, list[float]] = {li: [] for li in gate_layers}
    cascade_haar: dict[int, list[float]] = {li: [] for li in gate_layers}

    for idx, it in enumerate(items):
        b = _base_margin_and_exact_jacobian(
            model, tok, it["q"], it["chosen"], it["rejected"], dev,
            steer_layer=steer_layer, v_pos=v_pos, gate_layers=gate_layers,
        )
        r_pos = _score_steered_with_gates(
            model, tok, it["q"], it["chosen"], it["rejected"], dev,
            steer_layer=steer_layer, steer_vec=v_pos, gate_layers=gate_layers, base_gate_signs=b["gate_signs"],
        )
        r_neg = _score_steered_with_gates(
            model, tok, it["q"], it["chosen"], it["rejected"], dev,
            steer_layer=steer_layer, steer_vec=v_neg, gate_layers=gate_layers, base_gate_signs=None,
        )
        r_haar = _score_steered_with_gates(
            model, tok, it["q"], it["chosen"], it["rejected"], dev,
            steer_layer=steer_layer, steer_vec=v_haar, gate_layers=gate_layers, base_gate_signs=b["gate_signs"],
        )

        m0 = b["m0"]
        m_lin = m0 + b["j_v"]  # EXACT intact-cell linear Jacobian prediction!
        m_pos = r_pos["margin"]
        m_neg = r_neg["margin"]
        m_haar = r_haar["margin"]
        e_nl = abs(m_pos - m_lin)

        base_prox = float(np.mean(list(b["gate_prox"].values())))
        flip_pos = float(np.mean(list(r_pos["layer_flip_rates"].values())))
        flip_haar = float(np.mean(list(r_haar["layer_flip_rates"].values())))
        for gli in gate_layers:
            cascade_pos[gli].append(r_pos["layer_flip_rates"][gli])
            cascade_haar[gli].append(r_haar["layer_flip_rates"][gli])

        actual_flip = bool((m_pos > 0.0) != (m0 > 0.0))
        lin_pred_flip = bool((m_lin > 0.0) != (m0 > 0.0))
        lin_call_err = bool(lin_pred_flip != actual_flip)

        records.append({
            "id": it["id"],
            "group": it["group"],
            "m_base": round(m0, 5),
            "j_v_exact": round(b["j_v"], 5),
            "m_lin_pred": round(m_lin, 5),
            "m_pos": round(m_pos, 5),
            "m_neg": round(m_neg, 5),
            "m_haar": round(m_haar, 5),
            "nonlinear_jacobian_jump": round(e_nl, 5),
            "base_boundary_proximity": round(base_prox, 5),
            "swiglu_flip_rate_pos": round(flip_pos, 5),
            "swiglu_flip_rate_haar": round(flip_haar, 5),
            "actual_flip": actual_flip,
            "lin_pred_flip": lin_pred_flip,
            "lin_call_err": lin_call_err,
        })
        if (idx + 1) % 24 == 0:
            gov.pulse(step=idx + 1, total_steps=len(items), stage="gate_scan", kernel_ms=40.0)
            print(
                f"  [Scan {idx+1:2d}/{len(items)}] SwiGLU Flip={np.mean([x['swiglu_flip_rate_pos'] for x in records])*100:.2f}% | "
                f"Mean E_nl={np.mean([x['nonlinear_jacobian_jump'] for x in records]):.3f} | "
                f"ActualFlips={sum(x['actual_flip'] for x in records)}",
                flush=True,
            )

    flips_arr = np.asarray([r["swiglu_flip_rate_pos"] for r in records], dtype=np.float64)
    prox_arr = np.asarray([r["base_boundary_proximity"] for r in records], dtype=np.float64)
    enl_arr = np.asarray([r["nonlinear_jacobian_jump"] for r in records], dtype=np.float64)
    m_base_a = np.asarray([r["m_base"] for r in records], dtype=np.float64)
    m_pos_a = np.asarray([r["m_pos"] for r in records], dtype=np.float64)
    m_neg_a = np.asarray([r["m_neg"] for r in records], dtype=np.float64)
    m_haar_a = np.asarray([r["m_haar"] for r in records], dtype=np.float64)
    m_lin_a = np.asarray([r["m_lin_pred"] for r in records], dtype=np.float64)

    tp = sum(1 for r in records if r["actual_flip"] and r["lin_pred_flip"])
    fp = sum(1 for r in records if (not r["actual_flip"]) and r["lin_pred_flip"])
    fn = sum(1 for r in records if r["actual_flip"] and (not r["lin_pred_flip"]))
    tn = sum(1 for r in records if (not r["actual_flip"]) and (not r["lin_pred_flip"]))
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = (2.0 * prec * rec) / max(prec + rec, 1e-12)
    call_acc = (tp + tn) / max(len(records), 1)

    err_mask = np.asarray([r["lin_call_err"] for r in records], dtype=bool)
    enl_on_err = float(enl_arr[err_mask].mean()) if err_mask.any() else 0.0
    enl_on_ok = float(enl_arr[~err_mask].mean()) if (~err_mask).any() else 0.0
    flip_on_err = float(flips_arr[err_mask].mean()) if err_mask.any() else 0.0
    flip_on_ok = float(flips_arr[~err_mask].mean()) if (~err_mask).any() else 0.0

    r_flip_enl, p_flip_enl = _perm_corr_p(flips_arr, enl_arr, seed=203001)
    r_prox_flip, p_prox_flip = _perm_corr_p(prox_arr, flips_arr, seed=203002)
    r_lin_act, p_lin_act = _perm_corr_p(m_lin_a - m_base_a, m_pos_a - m_base_a, seed=203003)
    p_err_enl = _perm_diff_means_p(enl_arr[err_mask], enl_arr[~err_mask], seed=203004)
    p_pos_vs_haar = paired_sign_flip_p(m_pos_a, m_haar_a, n_perm=20000, seed=203005)
    p_pos_vs_neg = paired_sign_flip_p(m_pos_a, m_neg_a, n_perm=20000, seed=203006)

    raw_p = {
        "r_swiglu_flip_vs_jacobian_jump": round(p_flip_enl, 6),
        "r_base_prox_vs_swiglu_flips": round(p_prox_flip, 6),
        "r_tangent_dm_vs_actual_dm": round(p_lin_act, 6),
        "err_calls_higher_jacobian_jump": round(p_err_enl, 6),
        "margin_pos_vs_haar": round(p_pos_vs_haar, 6),
        "margin_pos_vs_neg": round(p_pos_vs_neg, 6),
    }
    holm_p = holm_bonferroni_adjust(raw_p)

    verdict = "PASS" if (
        r_lin_act > 0.50
        and holm_p["r_tangent_dm_vs_actual_dm"] < 0.01
        and r_prox_flip > 0.50
        and holm_p["r_base_prox_vs_swiglu_flips"] < 0.01
        and holm_p["err_calls_higher_jacobian_jump"] < 0.05
    ) else "HOLD"

    doc: dict[str, Any] = {
        "schema_version": "cortex.v30_trackA_gate_boundary_jacobian.v30.0.0",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "compute_device": dev,
        "model_id": model_id,
        "n_items": len(records),
        "steer_layer": steer_layer,
        "gate_layers": gate_layers,
        "total_swiglu_gates_per_prompt": len(gate_layers) * 18944,
        "alpha_frac": args.alpha_frac,
        "vec_l2_norm": round(vec_norm, 4),
        "mean_h_l2_norm": round(mean_h_norm, 4),
        "total_runtime_sec": round(time.perf_counter() - t0, 1),
        "accuracy": {
            "base": round(float(np.mean(m_base_a > 0.0)), 4),
            "steer_pos": round(float(np.mean(m_pos_a > 0.0)), 4),
            "steer_neg": round(float(np.mean(m_neg_a > 0.0)), 4),
            "haar_null": round(float(np.mean(m_haar_a > 0.0)), 4),
        },
        "mean_margin": {
            "base": round(float(m_base_a.mean()), 5),
            "steer_pos": round(float(m_pos_a.mean()), 5),
            "steer_neg": round(float(m_neg_a.mean()), 5),
            "haar_null": round(float(m_haar_a.mean()), 5),
            "intact_tangent_pred": round(float(m_lin_a.mean()), 5),
        },
        "r34_intact_tangent_flip_calls": {
            "actual_flips": int(tp + fn),
            "called_flips": int(tp + fp),
            "hits_tp": int(tp),
            "false_alarms_fp": int(fp),
            "misses_fn": int(fn),
            "true_negatives_tn": int(tn),
            "decision_call_acc": round(call_acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        },
        "boundary_mechanism": {
            "r_tangent_dm_vs_actual_dm": round(r_lin_act, 4),
            "r_swiglu_flip_vs_jacobian_jump": round(r_flip_enl, 4),
            "r_base_prox_vs_swiglu_flips": round(r_prox_flip, 4),
            "mean_swiglu_flip_rate_pos_pct": round(float(flips_arr.mean() * 100.0), 3),
            "mean_swiglu_flip_rate_haar_pct": round(float(np.mean([r["swiglu_flip_rate_haar"] for r in records]) * 100.0), 3),
            "mean_base_boundary_prox_pct": round(float(prox_arr.mean() * 100.0), 3),
            "mean_jacobian_jump_all": round(float(enl_arr.mean()), 5),
            "mean_jacobian_jump_on_tangent_errors": round(enl_on_err, 5),
            "mean_jacobian_jump_on_correct_calls": round(enl_on_ok, 5),
            "mean_swiglu_flip_on_tangent_errors_pct": round(flip_on_err * 100.0, 3),
            "mean_swiglu_flip_on_correct_calls_pct": round(flip_on_ok * 100.0, 3),
            "layer_cascade_flip_pct_pos": {f"L{li}": round(float(np.mean(cascade_pos[li]) * 100.0), 3) for li in gate_layers},
            "layer_cascade_flip_pct_haar": {f"L{li}": round(float(np.mean(cascade_haar[li]) * 100.0), 3) for li in gate_layers},
        },
        "raw_p_values": raw_p,
        "holm_bonferroni_p_values": holm_p,
        "verdict": verdict,
        "items": records,
    }
    doc["sha256"] = canonical_sha256(doc)
    out_p = Path(args.out_path)
    if not out_p.is_absolute():
        out_p = REPO_ROOT / out_p
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    gov.finish(verdict=verdict, summary={"r_flip_enl": round(r_flip_enl, 4), "r_lin_act": round(r_lin_act, 4), "call_acc": round(call_acc, 4)})

    print("\n" + "=" * 104)
    print(f"v30 TRACK 30A COMPLETE in {doc['total_runtime_sec']}s | VERDICT={verdict} | SHA-256: {doc['sha256'][:16]}...")
    print(f"  Acc: Base={doc['accuracy']['base']*100:.1f}% -> +v={doc['accuracy']['steer_pos']*100:.1f}% | -v={doc['accuracy']['steer_neg']*100:.1f}% | Haar={doc['accuracy']['haar_null']*100:.1f}%")
    print(f"  Margin: Base={doc['mean_margin']['base']:+.3f} -> +v={doc['mean_margin']['steer_pos']:+.3f} (Lin={doc['mean_margin']['intact_tangent_pred']:+.3f}) | -v={doc['mean_margin']['steer_neg']:+.3f} | Haar={doc['mean_margin']['haar_null']:+.3f}")
    print(f"  R34 Exact Tangent Calls: Acc={call_acc*100:.1f}% | Hits={tp} FA={fp} Miss={fn} TN={tn} (F1={f1:.3f})")
    print(f"  Correlations: r(Tangent,Actual)={r_lin_act:+.4f} (p={holm_p['r_tangent_dm_vs_actual_dm']}) | r(SwiGLU_Flips,E_nl)={r_flip_enl:+.4f} (p={holm_p['r_swiglu_flip_vs_jacobian_jump']}) | r(BaseProx,Flips)={r_prox_flip:+.4f} (p={holm_p['r_base_prox_vs_swiglu_flips']})")
    print(f"  Tangent Errors vs Correct: E_nl={enl_on_err:.4f} vs {enl_on_ok:.4f} (p={holm_p['err_calls_higher_jacobian_jump']}) | SwiGLU Flips={flip_on_err*100:.2f}% vs {flip_on_ok*100:.2f}%")
    print("=" * 104, flush=True)


if __name__ == "__main__":
    main()
