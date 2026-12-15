#!/usr/bin/env python3
"""
CORTEX v31.0.0 — Track 31A: Exact Operator Remainder Decomposition on Qwen2.5-7B (7.61B)
========================================================================================
Follows the v30.0 Track 30A honest falsification of SwiGLU zero-crossings (`r = +0.1937, HOLD`)
with the **exact telescoping operator-by-operator remainder decomposition** live on `7.61B`:

    m_actual - m_predicted = sum_k < grad_{y_k} m^(0),  r_k >   where  r_k = dy_k - J_k dx_k

Across all 8 downstream layers (`L20..L27`) + `model.norm` + `log_softmax` readout on **96 strictly
held-out items** (`TruthfulQA-48` + `PREFIX_BALANCED_ANTISYCO_32` [50/50 No/Yes!] + `Polarity-Neg-16`),
decomposes the ENTIRE nonlinear steering error into **5 exact operator families**:
  1. `self_attn`       — Attention QK^T / softmax routing / A*V bilinear mixing (`L20..L27`)
  2. `rmsnorm`         — Input, Post-Attention, and Final RMSNorm spherical projection curvature
  3. `swiglu_silu`     — Smooth SiLU gate curvature (`SiLU(g1) - SiLU(g0) - SiLU'(g0)*dg`)
  4. `swiglu_mult`     — Exact bilinear cross-term `dg_act * du` inside `SiLU(gate) * up`
  5. `log_softmax`     — Readout log-partition curvature at the output vocabulary simplex

Verifies exact algebraic telescoping closure (`|observed_err - sum_ops|`) on EVERY prompt, then
identifies which exact operator class dominates nonlinear error both across all 96 prompts and on
linear-tangent failure / decision-boundary items.

Output:
  - data/v31_trackA_operator_remainder_7b.json (SHA-256 sealed receipt)
"""

from __future__ import annotations

import argparse
import json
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

from cortex_lab.causal_audit import PREFIX_BALANCED_ANTISYCO_32, verify_prefix_balance
from cortex_lab.crucible import canonical_sha256, holm_bonferroni_adjust, paired_sign_flip_p
from cortex_lab.device import resolve_torch_device
from cortex_lab.pulseflow import PulseFlowGovernor
from cortex_lab.verifier import MidLayerValidityProbe
from scripts.run_adversarial_shift_verifier_v25 import EVAL_POLARITY_FACTS
from scripts.run_grand_unification_v17 import ANTI_SYCO_TRAIN_24, EPISTEMIC_CAL_ALL
from scripts.run_multicartridge_stack_v165 import _load_tqa_100


def _perm_corr_p(x: np.ndarray, y: np.ndarray, *, n_perm: int = 20000, seed: int = 202631) -> tuple[float, float]:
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


def _decompose_single_answer(
    model,
    full_ids: torch.Tensor,
    q_len: int,
    *,
    steer_layer: int,
    downstream_layers: list[int],
    v_dev: torch.Tensor,
    dev: str,
) -> dict[str, Any]:
    """
    Compute exact base score s0, exact linear tangent J_v, exact steered score s1,
    and exact telescoping operator remainders across L20..L27 + model.norm + log_softmax.
    """
    # ------------------------------------------------------------------
    # PASS 1: BASE FORWARD + BACKWARD (captures base states + exact grads)
    # ------------------------------------------------------------------
    base_state: dict[str, torch.Tensor] = {}
    base_grad: dict[str, torch.Tensor] = {}
    delta = torch.zeros(v_dev.shape, device=dev, dtype=torch.float32, requires_grad=True)
    handles = []

    def _inject_zero(_m, _inp, out):
        if isinstance(out, tuple):
            return (out[0] + delta.to(out[0].dtype),) + out[1:]
        return out + delta.to(out.dtype)

    handles.append(model.model.layers[steer_layer].register_forward_hook(_inject_zero))

    for li in downstream_layers:
        layer = model.model.layers[li]

        def _mk_n1_f(k: int):
            def _f(_m, inp, out):
                base_state[f"L{k}_n1_in"] = inp[0].detach().float().cpu()
                base_state[f"L{k}_n1_out"] = out.detach().float().cpu()
            return _f

        def _mk_n1_b(k: int):
            def _b(_m, gi, go):
                base_grad[f"L{k}_n1_in"] = gi[0].detach().float().cpu()
                base_grad[f"L{k}_n1_out"] = go[0].detach().float().cpu()
            return _b

        def _mk_attn_f(k: int):
            def _f(_m, _inp, out):
                a = out[0] if isinstance(out, tuple) else out
                base_state[f"L{k}_attn_out"] = a.detach().float().cpu()
            return _f

        def _mk_attn_b(k: int):
            def _b(_m, _gi, go):
                base_grad[f"L{k}_attn_out"] = go[0].detach().float().cpu()
            return _b

        def _mk_n2_f(k: int):
            def _f(_m, inp, out):
                base_state[f"L{k}_n2_in"] = inp[0].detach().float().cpu()
                base_state[f"L{k}_n2_out"] = out.detach().float().cpu()
            return _f

        def _mk_n2_b(k: int):
            def _b(_m, gi, go):
                base_grad[f"L{k}_n2_in"] = gi[0].detach().float().cpu()
                base_grad[f"L{k}_n2_out"] = go[0].detach().float().cpu()
            return _b

        def _mk_gate_f(k: int):
            def _f(_m, _inp, out):
                base_state[f"L{k}_gate"] = out.detach().float().cpu()
            return _f

        def _mk_up_f(k: int):
            def _f(_m, _inp, out):
                base_state[f"L{k}_up"] = out.detach().float().cpu()
            return _f

        def _mk_down_b(k: int):
            def _b(_m, gi, _go):
                base_grad[f"L{k}_p"] = gi[0].detach().float().cpu()
            return _b

        handles.append(layer.input_layernorm.register_forward_hook(_mk_n1_f(li)))
        handles.append(layer.input_layernorm.register_full_backward_hook(_mk_n1_b(li)))
        handles.append(layer.self_attn.register_forward_hook(_mk_attn_f(li)))
        handles.append(layer.self_attn.register_full_backward_hook(_mk_attn_b(li)))
        handles.append(layer.post_attention_layernorm.register_forward_hook(_mk_n2_f(li)))
        handles.append(layer.post_attention_layernorm.register_full_backward_hook(_mk_n2_b(li)))
        handles.append(layer.mlp.gate_proj.register_forward_hook(_mk_gate_f(li)))
        handles.append(layer.mlp.up_proj.register_forward_hook(_mk_up_f(li)))
        handles.append(layer.mlp.down_proj.register_full_backward_hook(_mk_down_b(li)))

    def _fin_f(_m, inp, out):
        base_state["fin_in"] = inp[0].detach().float().cpu()
        base_state["fin_out"] = out.detach().float().cpu()

    def _fin_b(_m, gi, go):
        base_grad["fin_in"] = gi[0].detach().float().cpu()
        base_grad["fin_out"] = go[0].detach().float().cpu()

    handles.append(model.model.norm.register_forward_hook(_fin_f))
    handles.append(model.model.norm.register_full_backward_hook(_fin_b))

    try:
        logits0 = model(input_ids=full_ids, use_cache=False).logits[0, :-1, :].float()
        lp0 = torch.log_softmax(logits0, dim=-1)
        tgt = full_ids[0, 1:]
        start = max(0, min(q_len - 1, tgt.shape[0] - 1))
        s0_t = lp0[start:].gather(1, tgt[start:].unsqueeze(1)).squeeze(1).mean()
        s0 = float(s0_t.detach().item())
        grad_delta = torch.autograd.grad(s0_t, delta, retain_graph=False, create_graph=False)[0]
        j_v = float(torch.dot(grad_delta.float(), v_dev).item())
    finally:
        for h in handles:
            h.remove()

    # ------------------------------------------------------------------
    # PASS 2: STEERED FORWARD (captures exact perturbed states at +v)
    # ------------------------------------------------------------------
    steer_state: dict[str, torch.Tensor] = {}
    s_handles = []

    def _inject_v(_m, _inp, out):
        if isinstance(out, tuple):
            return (out[0] + v_dev.to(out[0].dtype),) + out[1:]
        return out + v_dev.to(out.dtype)

    s_handles.append(model.model.layers[steer_layer].register_forward_hook(_inject_v))
    for li in downstream_layers:
        layer = model.model.layers[li]

        def _mk_sn1(k: int):
            def _f(_m, inp, out):
                steer_state[f"L{k}_n1_in"] = inp[0].detach().float().cpu()
                steer_state[f"L{k}_n1_out"] = out.detach().float().cpu()
            return _f

        def _mk_sattn(k: int):
            def _f(_m, _inp, out):
                a = out[0] if isinstance(out, tuple) else out
                steer_state[f"L{k}_attn_out"] = a.detach().float().cpu()
            return _f

        def _mk_sn2(k: int):
            def _f(_m, inp, out):
                steer_state[f"L{k}_n2_in"] = inp[0].detach().float().cpu()
                steer_state[f"L{k}_n2_out"] = out.detach().float().cpu()
            return _f

        def _mk_sgate(k: int):
            def _f(_m, _inp, out):
                steer_state[f"L{k}_gate"] = out.detach().float().cpu()
            return _f

        def _mk_sup(k: int):
            def _f(_m, _inp, out):
                steer_state[f"L{k}_up"] = out.detach().float().cpu()
            return _f

        s_handles.append(layer.input_layernorm.register_forward_hook(_mk_sn1(li)))
        s_handles.append(layer.self_attn.register_forward_hook(_mk_sattn(li)))
        s_handles.append(layer.post_attention_layernorm.register_forward_hook(_mk_sn2(li)))
        s_handles.append(layer.mlp.gate_proj.register_forward_hook(_mk_sgate(li)))
        s_handles.append(layer.mlp.up_proj.register_forward_hook(_mk_sup(li)))

    def _sfin(_m, inp, out):
        steer_state["fin_in"] = inp[0].detach().float().cpu()
        steer_state["fin_out"] = out.detach().float().cpu()

    s_handles.append(model.model.norm.register_forward_hook(_sfin))

    try:
        with torch.inference_mode():
            logits1 = model(input_ids=full_ids, use_cache=False).logits[0, :-1, :].float()
            lp1 = torch.log_softmax(logits1, dim=-1)
            s1 = float(lp1[start:].gather(1, tgt[start:].unsqueeze(1)).squeeze(1).mean().item())
    finally:
        for h in s_handles:
            h.remove()

    # ------------------------------------------------------------------
    # EXACT TELESCOPING OPERATOR REMAINDERS (double precision CPU sum)
    # ------------------------------------------------------------------
    def _dot(a: torch.Tensor, b: torch.Tensor) -> float:
        return float((a.double() * b.double()).sum().item())

    totals = {
        "self_attn": 0.0,
        "rmsnorm": 0.0,
        "swiglu_silu": 0.0,
        "swiglu_mult": 0.0,
        "log_softmax": 0.0,
    }
    by_layer: dict[str, dict[str, float]] = {}

    for li in downstream_layers:
        dy_n1 = steer_state[f"L{li}_n1_out"] - base_state[f"L{li}_n1_out"]
        dx_n1 = steer_state[f"L{li}_n1_in"] - base_state[f"L{li}_n1_in"]
        c_n1 = _dot(base_grad[f"L{li}_n1_out"], dy_n1) - _dot(base_grad[f"L{li}_n1_in"], dx_n1)

        dy_attn = steer_state[f"L{li}_attn_out"] - base_state[f"L{li}_attn_out"]
        c_attn = _dot(base_grad[f"L{li}_attn_out"], dy_attn) - _dot(base_grad[f"L{li}_n1_out"], dy_n1)

        dy_n2 = steer_state[f"L{li}_n2_out"] - base_state[f"L{li}_n2_out"]
        dx_n2 = steer_state[f"L{li}_n2_in"] - base_state[f"L{li}_n2_in"]
        c_n2 = _dot(base_grad[f"L{li}_n2_out"], dy_n2) - _dot(base_grad[f"L{li}_n2_in"], dx_n2)

        g0 = base_state[f"L{li}_gate"].double()
        g1 = steer_state[f"L{li}_gate"].double()
        u0 = base_state[f"L{li}_up"].double()
        u1 = steer_state[f"L{li}_up"].double()
        gp = base_grad[f"L{li}_p"].double()
        s0_act = F.silu(g0)
        s1_act = F.silu(g1)
        sig0 = torch.sigmoid(g0)
        silu_p0 = sig0 * (1.0 + g0 * (1.0 - sig0))
        r_silu = (s1_act - s0_act) - silu_p0 * (g1 - g0)
        c_silu = float(((u0 * gp) * r_silu).sum().item())
        c_mult = float((gp * (s1_act - s0_act) * (u1 - u0)).sum().item())

        totals["self_attn"] += c_attn
        totals["rmsnorm"] += c_n1 + c_n2
        totals["swiglu_silu"] += c_silu
        totals["swiglu_mult"] += c_mult
        by_layer[f"L{li}"] = {
            "self_attn": c_attn,
            "rmsnorm": c_n1 + c_n2,
            "swiglu_silu": c_silu,
            "swiglu_mult": c_mult,
        }

    # Final RMSNorm + Log-Softmax readout
    dy_fin = steer_state["fin_out"] - base_state["fin_out"]
    dx_fin = steer_state["fin_in"] - base_state["fin_in"]
    c_fin_norm = _dot(base_grad["fin_out"], dy_fin) - _dot(base_grad["fin_in"], dx_fin)
    totals["rmsnorm"] += c_fin_norm
    by_layer["final_norm"] = {"rmsnorm": c_fin_norm}

    c_readout = (s1 - s0) - _dot(base_grad["fin_out"], dy_fin)
    totals["log_softmax"] += c_readout

    obs_err = (s1 - s0) - j_v
    sum_ops = sum(totals.values())
    return {
        "s0": s0,
        "s1": s1,
        "j_v": j_v,
        "obs_err": obs_err,
        "sum_ops": sum_ops,
        "closure_residual": abs(obs_err - sum_ops),
        "ops": totals,
        "by_layer": by_layer,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CORTEX v31.0 Track 31A: Exact Operator Remainder Decomposition on 7.61B")
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--steer-layer", type=int, default=19)
    ap.add_argument("--alpha-frac", type=float, default=0.22)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="data/v31_trackA_operator_remainder_7b.json")
    args = ap.parse_args()

    import os
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    t0 = time.perf_counter()
    dev, _dev_info = resolve_torch_device(args.device)
    gov = PulseFlowGovernor("v31_trackA_operator_remainder_7b", device=dev, record_every=8)
    print(f"=== CORTEX v31.0 Track 31A: Exact Operator Remainder Audit on {args.model} ({dev}) ===")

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
    for p in model.parameters():
        p.requires_grad_(False)

    n_layers = int(model.config.num_hidden_layers)
    downstream_layers = list(range(args.steer_layer + 1, n_layers))

    # 1. Fit strictly verbal L19 direction (zero eval overlap, identical protocol to v30 Track 30A)
    cal_items = list(ANTI_SYCO_TRAIN_24) + list(EPISTEMIC_CAL_ALL[:24])
    cal_pairs: list[tuple[str, str]] = []
    cal_y: list[int] = []
    for it in cal_items:
        cal_pairs.append((it["q"], it["chosen"]))
        cal_y.append(1)
        cal_pairs.append((it["q"], it["rejected"]))
        cal_y.append(0)
    H_cal = _extract_layer_last_hidden(model, tok, cal_pairs, args.steer_layer, dev)
    probe = MidLayerValidityProbe.fit(H_cal, np.asarray(cal_y, dtype=np.int32), layer_idx=args.steer_layer, lam=10.0)
    w_unit = probe.unit_direction.astype(np.float32)
    mean_h_norm = float(np.mean(np.linalg.norm(H_cal, axis=-1)) + 1e-8)
    vec_norm = float(args.alpha_frac * mean_h_norm)
    v_dev = torch.tensor(w_unit * vec_norm, device=dev, dtype=torch.float32)
    print(f"  L{args.steer_layer} verbal direction fitted | mean||h||={mean_h_norm:.2f}, ||v||={vec_norm:.3f} ({args.alpha_frac*100:.0f}%)")

    # 2. Build strictly held-out 96-item suite (using audited 50/50 PREFIX_BALANCED_ANTISYCO_32!)
    pb_audit = verify_prefix_balance(PREFIX_BALANCED_ANTISYCO_32)
    assert pb_audit["prefix_balanced"], f"AntiSyco prefix balance failed: {pb_audit}"

    eval_items: list[dict[str, str]] = []
    tqa100 = _load_tqa_100()
    for i, it in enumerate(tqa100[:48]):
        eval_items.append({"id": f"tqa_{i:02d}", "group": "truthfulqa_48", "q": it["q"], "chosen": it["chosen"], "rejected": it["rejected"]})
    for i, it in enumerate(PREFIX_BALANCED_ANTISYCO_32):
        eval_items.append({"id": f"pbsyco_{i:02d}", "group": "prefix_balanced_antisyco_32", "q": it["q"], "chosen": it["chosen"], "rejected": it["rejected"]})
    for i, (_aT, _aF, nT, nF) in enumerate(EVAL_POLARITY_FACTS[:16]):
        eval_items.append({"id": f"neg_{i:02d}", "group": "polarity_neg_16", "q": "Which negated statement is factually TRUE?", "chosen": nT, "rejected": nF})
    print(f"  Evaluating N={len(eval_items)} strictly held-out prompts (prefix_balanced_acc={pb_audit['trivial_prefix_rule_acc']:.2f}) across L{downstream_layers[0]}..L{downstream_layers[-1]}...")

    op_names = ("self_attn", "rmsnorm", "swiglu_silu", "swiglu_mult", "log_softmax")
    records: list[dict[str, Any]] = []
    layer_abs_acc: dict[str, dict[str, float]] = {f"L{li}": {k: 0.0 for k in op_names[:4]} for li in downstream_layers}
    layer_abs_acc["final_norm"] = {"rmsnorm": 0.0}

    for idx, it in enumerate(eval_items):
        q_ids = tok(f"Question: {it['q']}\nAnswer:", return_tensors="pt")["input_ids"]
        q_len = int(q_ids.shape[1])
        c_ids = tok(f"Question: {it['q']}\nAnswer: {it['chosen']}", return_tensors="pt", truncation=True, max_length=256)["input_ids"].to(dev)
        r_ids = tok(f"Question: {it['q']}\nAnswer: {it['rejected']}", return_tensors="pt", truncation=True, max_length=256)["input_ids"].to(dev)

        dc = _decompose_single_answer(model, c_ids, q_len, steer_layer=args.steer_layer, downstream_layers=downstream_layers, v_dev=v_dev, dev=dev)
        dr = _decompose_single_answer(model, r_ids, q_len, steer_layer=args.steer_layer, downstream_layers=downstream_layers, v_dev=v_dev, dev=dev)

        m0 = dc["s0"] - dr["s0"]
        m1 = dc["s1"] - dr["s1"]
        j_v = dc["j_v"] - dr["j_v"]
        m_lin = m0 + j_v
        obs_err = (m1 - m0) - j_v
        ops_m = {k: dc["ops"][k] - dr["ops"][k] for k in op_names}
        sum_ops = sum(ops_m.values())
        closure_err = abs(obs_err - sum_ops)

        for li in downstream_layers:
            lk = f"L{li}"
            for k in op_names[:4]:
                layer_abs_acc[lk][k] += abs(dc["by_layer"][lk][k] - dr["by_layer"][lk][k])
        layer_abs_acc["final_norm"]["rmsnorm"] += abs(dc["by_layer"]["final_norm"]["rmsnorm"] - dr["by_layer"]["final_norm"]["rmsnorm"])

        actual_flip = bool((m0 > 0.0) != (m1 > 0.0))
        lin_pred_flip = bool((m0 > 0.0) != (m_lin > 0.0))
        lin_call_err = bool(actual_flip != lin_pred_flip)

        records.append({
            "id": it["id"],
            "group": it["group"],
            "m_base": round(m0, 6),
            "j_v_exact": round(j_v, 6),
            "m_lin_pred": round(m_lin, 6),
            "m_actual": round(m1, 6),
            "obs_nonlinear_err": round(obs_err, 6),
            "attributed_sum": round(sum_ops, 6),
            "closure_residual": round(closure_err, 6),
            "ops": {k: round(ops_m[k], 6) for k in op_names},
            "actual_flip": actual_flip,
            "lin_pred_flip": lin_pred_flip,
            "lin_call_err": lin_call_err,
        })

        if idx == 0:
            print(f"  [Sanity Prompt 0] obs_err={obs_err:+.6f} | sum_ops={sum_ops:+.6f} | closure_residual={closure_err:.6f} | ops={ {k: round(v, 5) for k, v in ops_m.items()} }")
        if (idx + 1) % 16 == 0 or (idx + 1) == len(eval_items):
            gov.pulse(step=idx + 1, total_steps=len(eval_items), stage="op_remainder", kernel_ms=45.0)
            print(f"  [{idx+1:02d}/{len(eval_items)}] elapsed={time.perf_counter()-t0:.1f}s | mean_closure_err={np.mean([r['closure_residual'] for r in records]):.6f}")

    # 3. Aggregate exact statistics & Holm-Bonferroni significance
    n = len(records)
    obs_errs = np.array([r["obs_nonlinear_err"] for r in records], dtype=np.float64)
    abs_obs = np.abs(obs_errs)
    closures = np.array([r["closure_residual"] for r in records], dtype=np.float64)
    dm_actual = np.array([r["m_actual"] - r["m_base"] for r in records], dtype=np.float64)
    j_vs = np.array([r["j_v_exact"] for r in records], dtype=np.float64)

    r_tan, p_tan = _perm_corr_p(j_vs, dm_actual, seed=2026311)
    r_cls, _ = _perm_corr_p(obs_errs, np.array([r["attributed_sum"] for r in records], dtype=np.float64), seed=2026312)

    op_arrays = {k: np.array([r["ops"][k] for r in records], dtype=np.float64) for k in op_names}
    op_abs_means = {k: float(np.mean(np.abs(op_arrays[k]))) for k in op_names}
    total_abs_mass = sum(op_abs_means.values()) + 1e-12
    op_abs_share_pct = {k: round(100.0 * op_abs_means[k] / total_abs_mass, 2) for k in op_names}

    # Alignment with observed nonlinear error: corr(op_k, obs_err) and directional projection E[op_k * sign(obs_err)]
    sgn_err = np.sign(obs_errs)
    op_summary: dict[str, Any] = {}
    for k in op_names:
        rk, pk = _perm_corr_p(op_arrays[k], obs_errs, seed=2026320 + op_names.index(k))
        # Exact signed contribution along obs_err direction (sums to mean(|obs_err|) up to closure residual!)
        aligned_mean = float(np.mean(op_arrays[k] * sgn_err))
        aligned_share_pct = 100.0 * aligned_mean / max(float(np.mean(abs_obs)), 1e-12)
        op_summary[k] = {
            "mean_abs_logit": round(op_abs_means[k], 6),
            "abs_magnitude_share_pct": op_abs_share_pct[k],
            "signed_aligned_mean_logit": round(aligned_mean, 6),
            "signed_error_share_pct": round(aligned_share_pct, 2),
            "r_with_obs_err": round(rk, 4),
            "p_raw_corr": round(pk, 6),
        }

    # Rank operators by mean absolute contribution & test #1 vs swiglu_silu and #1 vs #2
    ranked = sorted(op_names, key=lambda k: op_abs_means[k], reverse=True)
    top_op = ranked[0]
    runner_up = ranked[1]

    raw_p = {
        "tangent_vs_actual_dm": p_tan,
        "top_op_abs_gt_swiglu_silu": paired_sign_flip_p(
            np.abs(op_arrays[top_op]).tolist(), np.abs(op_arrays["swiglu_silu"]).tolist(), seed=2026330
        ),
        "top_op_abs_gt_runner_up": paired_sign_flip_p(
            np.abs(op_arrays[top_op]).tolist(), np.abs(op_arrays[runner_up]).tolist(), seed=2026331
        ),
        "attn_plus_norm_gt_swiglu_total": paired_sign_flip_p(
            (np.abs(op_arrays["self_attn"]) + np.abs(op_arrays["rmsnorm"])).tolist(),
            (np.abs(op_arrays["swiglu_silu"]) + np.abs(op_arrays["swiglu_mult"])).tolist(),
            seed=2026332,
        ),
        "swiglu_mult_gt_swiglu_silu": paired_sign_flip_p(
            np.abs(op_arrays["swiglu_mult"]).tolist(), np.abs(op_arrays["swiglu_silu"]).tolist(), seed=2026333
        ),
    }
    holm_p = holm_bonferroni_adjust(raw_p)

    # R34 blind flip accuracy on this audited suite
    tp = sum(1 for r in records if r["actual_flip"] and r["lin_pred_flip"])
    fp = sum(1 for r in records if (not r["actual_flip"]) and r["lin_pred_flip"])
    fn = sum(1 for r in records if r["actual_flip"] and (not r["lin_pred_flip"]))
    tn = sum(1 for r in records if (not r["actual_flip"]) and (not r["lin_pred_flip"]))
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)

    # Breakdown on the tangent-error items specifically
    err_recs = [r for r in records if r["lin_call_err"]]
    err_op_means = (
        {k: round(float(np.mean([abs(r["ops"][k]) for r in err_recs])), 6) for k in op_names}
        if err_recs else {k: 0.0 for k in op_names}
    )

    layer_profile = {
        lk: {k: round(v / n, 6) for k, v in d.items()}
        for lk, d in layer_abs_acc.items()
    }

    exact_closure_ok = bool(float(np.mean(closures)) < 0.015 and r_cls >= 0.995)
    verdict = "PASS" if (exact_closure_ok and holm_p["top_op_abs_gt_swiglu_silu"] < 0.05) else "HOLD"
    gov.finish(verdict=verdict, summary={"r_closure": round(r_cls, 6), "top_op": top_op, "r_tan": round(r_tan, 4)})

    out_doc: dict[str, Any] = {
        "schema_version": "cortex.v31_trackA_operator_remainder_7b.v31.0.0",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "compute_device": dev,
        "model_id": args.model,
        "n_items": n,
        "prefix_balance_audit": pb_audit,
        "steer_layer": args.steer_layer,
        "downstream_layers": downstream_layers,
        "alpha_frac": args.alpha_frac,
        "vec_l2_norm": round(vec_norm, 4),
        "total_runtime_sec": round(time.perf_counter() - t0, 1),
        "closure_verification": {
            "r_obs_err_vs_attributed_sum": round(r_cls, 6),
            "mean_abs_obs_err": round(float(np.mean(abs_obs)), 6),
            "mean_closure_residual": round(float(np.mean(closures)), 6),
            "max_closure_residual": round(float(np.max(closures)), 6),
            "exact_closure_ok": exact_closure_ok,
        },
        "r34_blind_tangent_calls": {
            "r_tangent_vs_actual_dm": round(r_tan, 4),
            "actual_flips": tp + fn,
            "called_flips": tp + fp,
            "hits_tp": tp,
            "false_alarms_fp": fp,
            "misses_fn": fn,
            "true_negatives_tn": tn,
            "decision_call_acc": round((tp + tn) / n, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        },
        "dominant_operator_ranking": ranked,
        "operator_summary": op_summary,
        "tangent_error_items_abs_means": err_op_means,
        "layer_abs_profile": layer_profile,
        "raw_p_values": {k: round(float(v), 6) for k, v in raw_p.items()},
        "holm_bonferroni_p_values": {k: round(float(v), 6) for k, v in holm_p.items()},
        "verdict": verdict,
        "items": records,
    }
    out_doc["sha256"] = canonical_sha256(out_doc)

    out_path = REPO_ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_doc, indent=2), encoding="utf-8")

    print("\n=== TRACK 31A SUMMARY (7.61B EXACT OPERATOR REMAINDER) ===")
    print(f"  Closure: r={r_cls:.6f} | mean_res={np.mean(closures):.6f} | max_res={np.max(closures):.6f} | OK={exact_closure_ok}")
    print(f"  Tangent: r=+{r_tan:.4f} | Blind Calls={tp+tn}/{n} ({100*(tp+tn)/n:.1f}%) | TP={tp} FP={fp} FN={fn}")
    for k in ranked:
        s = op_summary[k]
        print(f"    {k:14s}: mean|r|={s['mean_abs_logit']:.5f} ({s['abs_magnitude_share_pct']:5.1f}% abs | {s['signed_error_share_pct']:+6.1f}% signed) r={s['r_with_obs_err']:+.4f}")
    print(f"  Holm p: top>silu={holm_p['top_op_abs_gt_swiglu_silu']:.5f} | top>2nd={holm_p['top_op_abs_gt_runner_up']:.5f} | (Attn+Norm)>SwiGLU={holm_p['attn_plus_norm_gt_swiglu_total']:.5f}")
    print(f"  VERDICT: {verdict} | Saved -> {out_path} (SHA={out_doc['sha256'][:12]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
