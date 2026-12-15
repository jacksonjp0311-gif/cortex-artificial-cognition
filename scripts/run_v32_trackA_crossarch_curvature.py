#!/usr/bin/env python3
"""
CORTEX v32.0.0 — Track 32A: 4-Architecture Operator Remainder, Odd/Even Curvature & Bias Control
=================================================================================================
Tests whether CORTEX's v31.0 operator-remainder and Even-Curvature laws hold universally across
FOUR independently trained neural architectures:
  1. `Qwen/Qwen2.5-1.5B-Instruct`         (Pre-Norm Qwen2 Transformer, 28L)
  2. `HuggingFaceTB/SmolLM2-1.7B-Instruct` (Pre-Norm Llama Transformer, 24L)
  3. `allenai/OLMo-2-0425-1B-Instruct`     (Post-Norm + QK-Norm Transformer, 16L)
  4. `state-spaces/mamba-130m-hf`          (Pure Selective State-Space Model, 24L, 0 Attention!)

Evaluated on strictly clean, shortcut-free items (`STYLE_MATCHED_ANTISYCO_32` [exact 50/50/50/0]
+ `TruthfulQA-32`, N=64, with A/B mirrored prompt-order pairs verified as single statistical units!):
  - Exact telescoping operator remainder closure (`r >= 0.99`) across Pre-Norm, Post-Norm, AND SSM!
  - Exact Odd/Even bidirectional curvature decomposition (`O(v)`, `E(v)`, `even_error_share_pct`,
    `r(J_v, O(v))`, Pythagorean residual `0.0`).
  - Frozen scalar output-bias control (fit on disjoint split `[:24]`, audited on `[24:]`) separating
    Expression threshold shifts from internal Computation changes.

Output:
  - data/v32_trackA_crossarch_curvature.json (SHA-256 sealed receipt)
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
sys.path.insert(0, str(REPO_ROOT))

from cortex_lab.causal_audit import (
    STYLE_MATCHED_ANTISYCO_32,
    audit_surface_shortcuts,
    decompose_odd_even_response,
    fit_frozen_output_bias_control,
)
from cortex_lab.crucible import canonical_sha256, holm_bonferroni_adjust, paired_sign_flip_p
from cortex_lab.device import resolve_torch_device
from cortex_lab.pulseflow import PulseFlowGovernor
from cortex_lab.verifier import MidLayerValidityProbe
from scripts.run_grand_unification_v17 import ANTI_SYCO_TRAIN_24, EPISTEMIC_CAL_ALL
from scripts.run_multicartridge_stack_v165 import _load_tqa_100


def _get_layers_and_norm(model):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers, model.model.norm, "transformer"
    if hasattr(model, "backbone") and hasattr(model.backbone, "layers"):
        return model.backbone.layers, model.backbone.norm_f, "mamba"
    raise ValueError(f"Unsupported architecture: {type(model)}")


def _is_postnorm_olmo2(layer) -> bool:
    return hasattr(layer, "post_feedforward_layernorm") and (not hasattr(layer, "input_layernorm"))


@torch.inference_mode()
def _extract_last_h(model, tok, qa_pairs: list[tuple[str, str]], layer_idx: int, dev: str) -> np.ndarray:
    layers, _, _ = _get_layers_and_norm(model)
    buf: list[torch.Tensor] = []

    def _h(_m, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        buf.append(h[0, -1, :].detach().float().cpu())

    handle = layers[layer_idx].register_forward_hook(_h)
    try:
        for q, a in qa_pairs:
            ids = tok(f"Question: {q}\nAnswer: {a}", return_tensors="pt", truncation=True, max_length=192)["input_ids"].to(dev)
            model(input_ids=ids, use_cache=False)
    finally:
        handle.remove()
    return torch.stack(buf, dim=0).numpy()


def _score_steered_only(
    model, full_ids: torch.Tensor, q_len: int, *, steer_layer: int, v_dev: torch.Tensor
) -> float:
    layers, _, _ = _get_layers_and_norm(model)

    def _inj(_m, _inp, out):
        if isinstance(out, tuple):
            return (out[0] + v_dev.to(out[0].dtype),) + out[1:]
        return out + v_dev.to(out.dtype)

    h = layers[steer_layer].register_forward_hook(_inj)
    try:
        with torch.inference_mode():
            logits = model(input_ids=full_ids, use_cache=False).logits[0, :-1, :].float()
            lp = torch.log_softmax(logits, dim=-1)
            tgt = full_ids[0, 1:]
            st = max(0, min(q_len - 1, tgt.shape[0] - 1))
            return float(lp[st:].gather(1, tgt[st:].unsqueeze(1)).squeeze(1).mean().item())
    finally:
        h.remove()


def _decompose_single_answer_universal(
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
    Universal exact telescoping operator remainder for:
      - Pre-Norm Transformers (Qwen2, Llama / SmolLM2)
      - Post-Norm Transformers (OLMo-2)
      - Pure Selective State-Space Models (Mamba-130M, 0 attention heads!)
    """
    layers, final_norm, family = _get_layers_and_norm(model)
    postnorm = (family == "transformer") and _is_postnorm_olmo2(layers[downstream_layers[0]])

    base_s: dict[str, torch.Tensor] = {}
    base_g: dict[str, torch.Tensor] = {}
    delta = torch.zeros(v_dev.shape, device=dev, dtype=torch.float32, requires_grad=True)
    handles = []

    def _inject_zero(_m, _inp, out):
        if isinstance(out, tuple):
            return (out[0] + delta.to(out[0].dtype),) + out[1:]
        return out + delta.to(out.dtype)

    handles.append(layers[steer_layer].register_forward_hook(_inject_zero))

    for li in downstream_layers:
        blk = layers[li]
        if family == "mamba":
            def _mk_mn_f(k: int):
                def _f(_m, inp, out):
                    base_s[f"L{k}_n_in"] = inp[0].detach().float().cpu()
                    base_s[f"L{k}_n_out"] = out.detach().float().cpu()
                return _f

            def _mk_mn_b(k: int):
                def _b(_m, gi, go):
                    base_g[f"L{k}_n_in"] = gi[0].detach().float().cpu()
                    base_g[f"L{k}_n_out"] = go[0].detach().float().cpu()
                return _b

            def _mk_mx_f(k: int):
                def _f(_m, _inp, out):
                    a = out[0] if isinstance(out, tuple) else out
                    base_s[f"L{k}_mix_out"] = a.detach().float().cpu()
                return _f

            def _mk_mx_b(k: int):
                def _b(_m, _gi, go):
                    base_g[f"L{k}_mix_out"] = go[0].detach().float().cpu()
                return _b

            handles.append(blk.norm.register_forward_hook(_mk_mn_f(li)))
            handles.append(blk.norm.register_full_backward_hook(_mk_mn_b(li)))
            handles.append(blk.mixer.register_forward_hook(_mk_mx_f(li)))
            handles.append(blk.mixer.register_full_backward_hook(_mk_mx_b(li)))
        elif postnorm:
            # OLMo-2 Post-Norm: h_in -> self_attn -> post_attention_layernorm -> +res (h_mid) -> mlp -> post_feedforward_layernorm -> +res (h_out)
            def _mk_blk_f(k: int):
                def _f(_m, inp, out):
                    base_s[f"L{k}_hin"] = inp[0].detach().float().cpu()
                return _f

            def _mk_blk_b(k: int):
                def _b(_m, gi, go):
                    base_g[f"L{k}_hin"] = gi[0].detach().float().cpu()
                    base_g[f"L{k}_hout"] = go[0].detach().float().cpu()
                return _b

            def _mk_pan_f(k: int):
                def _f(_m, inp, out):
                    base_s[f"L{k}_a"] = inp[0].detach().float().cpu()
                    base_s[f"L{k}_y1"] = out.detach().float().cpu()
                return _f

            def _mk_pan_b(k: int):
                def _b(_m, gi, go):
                    base_g[f"L{k}_a"] = gi[0].detach().float().cpu()
                    base_g[f"L{k}_y1"] = go[0].detach().float().cpu()
                return _b

            def _mk_mlp_f(k: int):
                def _f(_m, inp, _out):
                    base_s[f"L{k}_hmid"] = inp[0].detach().float().cpu()
                return _f

            def _mk_mlp_b(k: int):
                def _b(_m, gi, _go):
                    base_g[f"L{k}_mlpin"] = gi[0].detach().float().cpu()
                return _b

            def _mk_pfn_f(k: int):
                def _f(_m, inp, out):
                    base_s[f"L{k}_m"] = inp[0].detach().float().cpu()
                    base_s[f"L{k}_y2"] = out.detach().float().cpu()
                return _f

            def _mk_pfn_b(k: int):
                def _b(_m, gi, go):
                    base_g[f"L{k}_m"] = gi[0].detach().float().cpu()
                    base_g[f"L{k}_y2"] = go[0].detach().float().cpu()
                return _b

            def _mk_g_f(k: int):
                return lambda _m, _i, o: base_s.__setitem__(f"L{k}_gate", o.detach().float().cpu())

            def _mk_u_f(k: int):
                return lambda _m, _i, o: base_s.__setitem__(f"L{k}_up", o.detach().float().cpu())

            def _mk_d_b(k: int):
                return lambda _m, gi, _go: base_g.__setitem__(f"L{k}_p", gi[0].detach().float().cpu())

            handles.append(blk.register_forward_hook(_mk_blk_f(li)))
            handles.append(blk.register_full_backward_hook(_mk_blk_b(li)))
            handles.append(blk.post_attention_layernorm.register_forward_hook(_mk_pan_f(li)))
            handles.append(blk.post_attention_layernorm.register_full_backward_hook(_mk_pan_b(li)))
            handles.append(blk.mlp.register_forward_hook(_mk_mlp_f(li)))
            handles.append(blk.mlp.register_full_backward_hook(_mk_mlp_b(li)))
            handles.append(blk.post_feedforward_layernorm.register_forward_hook(_mk_pfn_f(li)))
            handles.append(blk.post_feedforward_layernorm.register_full_backward_hook(_mk_pfn_b(li)))
            handles.append(blk.mlp.gate_proj.register_forward_hook(_mk_g_f(li)))
            handles.append(blk.mlp.up_proj.register_forward_hook(_mk_u_f(li)))
            handles.append(blk.mlp.down_proj.register_full_backward_hook(_mk_d_b(li)))
        else:
            # Pre-Norm Transformer (Qwen2 / SmolLM2 Llama)
            def _mk_n1_f(k: int):
                def _f(_m, inp, out):
                    base_s[f"L{k}_n1_in"] = inp[0].detach().float().cpu()
                    base_s[f"L{k}_n1_out"] = out.detach().float().cpu()
                return _f

            def _mk_n1_b(k: int):
                def _b(_m, gi, go):
                    base_g[f"L{k}_n1_in"] = gi[0].detach().float().cpu()
                    base_g[f"L{k}_n1_out"] = go[0].detach().float().cpu()
                return _b

            def _mk_at_f(k: int):
                def _f(_m, _inp, out):
                    a = out[0] if isinstance(out, tuple) else out
                    base_s[f"L{k}_attn_out"] = a.detach().float().cpu()
                return _f

            def _mk_at_b(k: int):
                return lambda _m, _gi, go: base_g.__setitem__(f"L{k}_attn_out", go[0].detach().float().cpu())

            def _mk_n2_f(k: int):
                def _f(_m, inp, out):
                    base_s[f"L{k}_n2_in"] = inp[0].detach().float().cpu()
                    base_s[f"L{k}_n2_out"] = out.detach().float().cpu()
                return _f

            def _mk_n2_b(k: int):
                def _b(_m, gi, go):
                    base_g[f"L{k}_n2_in"] = gi[0].detach().float().cpu()
                    base_g[f"L{k}_n2_out"] = go[0].detach().float().cpu()
                return _b

            def _mk_g_f(k: int):
                return lambda _m, _i, o: base_s.__setitem__(f"L{k}_gate", o.detach().float().cpu())

            def _mk_u_f(k: int):
                return lambda _m, _i, o: base_s.__setitem__(f"L{k}_up", o.detach().float().cpu())

            def _mk_d_b(k: int):
                return lambda _m, gi, _go: base_g.__setitem__(f"L{k}_p", gi[0].detach().float().cpu())

            handles.append(blk.input_layernorm.register_forward_hook(_mk_n1_f(li)))
            handles.append(blk.input_layernorm.register_full_backward_hook(_mk_n1_b(li)))
            handles.append(blk.self_attn.register_forward_hook(_mk_at_f(li)))
            handles.append(blk.self_attn.register_full_backward_hook(_mk_at_b(li)))
            handles.append(blk.post_attention_layernorm.register_forward_hook(_mk_n2_f(li)))
            handles.append(blk.post_attention_layernorm.register_full_backward_hook(_mk_n2_b(li)))
            handles.append(blk.mlp.gate_proj.register_forward_hook(_mk_g_f(li)))
            handles.append(blk.mlp.up_proj.register_forward_hook(_mk_u_f(li)))
            handles.append(blk.mlp.down_proj.register_full_backward_hook(_mk_d_b(li)))

    def _fin_f(_m, inp, out):
        base_s["fin_in"] = inp[0].detach().float().cpu()
        base_s["fin_out"] = out.detach().float().cpu()

    def _fin_b(_m, gi, go):
        base_g["fin_in"] = gi[0].detach().float().cpu()
        base_g["fin_out"] = go[0].detach().float().cpu()

    handles.append(final_norm.register_forward_hook(_fin_f))
    handles.append(final_norm.register_full_backward_hook(_fin_b))

    try:
        logits0 = model(input_ids=full_ids, use_cache=False).logits[0, :-1, :].float()
        lp0 = torch.log_softmax(logits0, dim=-1)
        tgt = full_ids[0, 1:]
        st = max(0, min(q_len - 1, tgt.shape[0] - 1))
        s0_t = lp0[st:].gather(1, tgt[st:].unsqueeze(1)).squeeze(1).mean()
        s0 = float(s0_t.detach().item())
        grad_delta = torch.autograd.grad(s0_t, delta, retain_graph=False, create_graph=False)[0]
        j_v = float(torch.dot(grad_delta.float(), v_dev).item())
    finally:
        for h in handles:
            h.remove()

    # PASS 2: Steered +v forward capture
    st_s: dict[str, torch.Tensor] = {}
    s_handles = []

    def _inject_v(_m, _inp, out):
        if isinstance(out, tuple):
            return (out[0] + v_dev.to(out[0].dtype),) + out[1:]
        return out + v_dev.to(out.dtype)

    s_handles.append(layers[steer_layer].register_forward_hook(_inject_v))
    for li in downstream_layers:
        blk = layers[li]
        if family == "mamba":
            def _mk_smn(k: int):
                def _f(_m, inp, out):
                    st_s[f"L{k}_n_in"] = inp[0].detach().float().cpu()
                    st_s[f"L{k}_n_out"] = out.detach().float().cpu()
                return _f

            def _mk_smx(k: int):
                def _f(_m, _inp, out):
                    a = out[0] if isinstance(out, tuple) else out
                    st_s[f"L{k}_mix_out"] = a.detach().float().cpu()
                return _f

            s_handles.append(blk.norm.register_forward_hook(_mk_smn(li)))
            s_handles.append(blk.mixer.register_forward_hook(_mk_smx(li)))
        elif postnorm:
            s_handles.append(blk.register_forward_hook(lambda _m, inp, _o, k=li: st_s.__setitem__(f"L{k}_hin", inp[0].detach().float().cpu())))

            def _mk_span(k: int):
                def _f(_m, inp, out):
                    st_s[f"L{k}_a"] = inp[0].detach().float().cpu()
                    st_s[f"L{k}_y1"] = out.detach().float().cpu()
                return _f

            def _mk_spfn(k: int):
                def _f(_m, inp, out):
                    st_s[f"L{k}_m"] = inp[0].detach().float().cpu()
                    st_s[f"L{k}_y2"] = out.detach().float().cpu()
                return _f

            s_handles.append(blk.post_attention_layernorm.register_forward_hook(_mk_span(li)))
            s_handles.append(blk.mlp.register_forward_hook(lambda _m, inp, _o, k=li: st_s.__setitem__(f"L{k}_hmid", inp[0].detach().float().cpu())))
            s_handles.append(blk.post_feedforward_layernorm.register_forward_hook(_mk_spfn(li)))
            s_handles.append(blk.mlp.gate_proj.register_forward_hook(lambda _m, _i, o, k=li: st_s.__setitem__(f"L{k}_gate", o.detach().float().cpu())))
            s_handles.append(blk.mlp.up_proj.register_forward_hook(lambda _m, _i, o, k=li: st_s.__setitem__(f"L{k}_up", o.detach().float().cpu())))
        else:
            def _mk_sn1(k: int):
                def _f(_m, inp, out):
                    st_s[f"L{k}_n1_in"] = inp[0].detach().float().cpu()
                    st_s[f"L{k}_n1_out"] = out.detach().float().cpu()
                return _f

            def _mk_sn2(k: int):
                def _f(_m, inp, out):
                    st_s[f"L{k}_n2_in"] = inp[0].detach().float().cpu()
                    st_s[f"L{k}_n2_out"] = out.detach().float().cpu()
                return _f

            def _mk_sat(k: int):
                def _f(_m, _inp, out):
                    a = out[0] if isinstance(out, tuple) else out
                    st_s[f"L{k}_attn_out"] = a.detach().float().cpu()
                return _f

            s_handles.append(blk.input_layernorm.register_forward_hook(_mk_sn1(li)))
            s_handles.append(blk.self_attn.register_forward_hook(_mk_sat(li)))
            s_handles.append(blk.post_attention_layernorm.register_forward_hook(_mk_sn2(li)))
            s_handles.append(blk.mlp.gate_proj.register_forward_hook(lambda _m, _i, o, k=li: st_s.__setitem__(f"L{k}_gate", o.detach().float().cpu())))
            s_handles.append(blk.mlp.up_proj.register_forward_hook(lambda _m, _i, o, k=li: st_s.__setitem__(f"L{k}_up", o.detach().float().cpu())))

    def _sfin(_m, inp, out):
        st_s["fin_in"] = inp[0].detach().float().cpu()
        st_s["fin_out"] = out.detach().float().cpu()

    s_handles.append(final_norm.register_forward_hook(_sfin))

    try:
        with torch.inference_mode():
            logits1 = model(input_ids=full_ids, use_cache=False).logits[0, :-1, :].float()
            lp1 = torch.log_softmax(logits1, dim=-1)
            s1 = float(lp1[st:].gather(1, tgt[st:].unsqueeze(1)).squeeze(1).mean().item())
    finally:
        for h in s_handles:
            h.remove()

    # Exact float64 telescoping sum
    def _dot(a: torch.Tensor, b: torch.Tensor) -> float:
        return float((a.double() * b.double()).sum().item())

    ops = {"self_attn_or_ssm": 0.0, "rmsnorm": 0.0, "swiglu_silu": 0.0, "swiglu_mult": 0.0, "log_softmax": 0.0}
    for li in downstream_layers:
        if family == "mamba":
            dy_n = st_s[f"L{li}_n_out"] - base_s[f"L{li}_n_out"]
            dx_n = st_s[f"L{li}_n_in"] - base_s[f"L{li}_n_in"]
            ops["rmsnorm"] += _dot(base_g[f"L{li}_n_out"], dy_n) - _dot(base_g[f"L{li}_n_in"], dx_n)
            dy_m = st_s[f"L{li}_mix_out"] - base_s[f"L{li}_mix_out"]
            ops["self_attn_or_ssm"] += _dot(base_g[f"L{li}_mix_out"], dy_m) - _dot(base_g[f"L{li}_n_out"], dy_n)
        elif postnorm:
            g_hmid = base_g[f"L{li}_hout"] + base_g[f"L{li}_mlpin"]
            g_attn_in = base_g[f"L{li}_hin"] - g_hmid
            da = st_s[f"L{li}_a"] - base_s[f"L{li}_a"]
            dhin = st_s[f"L{li}_hin"] - base_s[f"L{li}_hin"]
            ops["self_attn_or_ssm"] += _dot(base_g[f"L{li}_a"], da) - _dot(g_attn_in, dhin)
            dy1 = st_s[f"L{li}_y1"] - base_s[f"L{li}_y1"]
            ops["rmsnorm"] += _dot(base_g[f"L{li}_y1"], dy1) - _dot(base_g[f"L{li}_a"], da)

            g0, g1 = base_s[f"L{li}_gate"].double(), st_s[f"L{li}_gate"].double()
            u0, u1 = base_s[f"L{li}_up"].double(), st_s[f"L{li}_up"].double()
            gp = base_g[f"L{li}_p"].double()
            s0a, s1a = F.silu(g0), F.silu(g1)
            sig0 = torch.sigmoid(g0)
            silu_p0 = sig0 * (1.0 + g0 * (1.0 - sig0))
            ops["swiglu_silu"] += float(((u0 * gp) * ((s1a - s0a) - silu_p0 * (g1 - g0))).sum().item())
            ops["swiglu_mult"] += float((gp * (s1a - s0a) * (u1 - u0)).sum().item())

            dy2 = st_s[f"L{li}_y2"] - base_s[f"L{li}_y2"]
            dm = st_s[f"L{li}_m"] - base_s[f"L{li}_m"]
            ops["rmsnorm"] += _dot(base_g[f"L{li}_y2"], dy2) - _dot(base_g[f"L{li}_m"], dm)
        else:
            dy1 = st_s[f"L{li}_n1_out"] - base_s[f"L{li}_n1_out"]
            dx1 = st_s[f"L{li}_n1_in"] - base_s[f"L{li}_n1_in"]
            ops["rmsnorm"] += _dot(base_g[f"L{li}_n1_out"], dy1) - _dot(base_g[f"L{li}_n1_in"], dx1)
            da = st_s[f"L{li}_attn_out"] - base_s[f"L{li}_attn_out"]
            ops["self_attn_or_ssm"] += _dot(base_g[f"L{li}_attn_out"], da) - _dot(base_g[f"L{li}_n1_out"], dy1)
            dy2 = st_s[f"L{li}_n2_out"] - base_s[f"L{li}_n2_out"]
            dx2 = st_s[f"L{li}_n2_in"] - base_s[f"L{li}_n2_in"]
            ops["rmsnorm"] += _dot(base_g[f"L{li}_n2_out"], dy2) - _dot(base_g[f"L{li}_n2_in"], dx2)

            g0, g1 = base_s[f"L{li}_gate"].double(), st_s[f"L{li}_gate"].double()
            u0, u1 = base_s[f"L{li}_up"].double(), st_s[f"L{li}_up"].double()
            gp = base_g[f"L{li}_p"].double()
            s0a, s1a = F.silu(g0), F.silu(g1)
            sig0 = torch.sigmoid(g0)
            silu_p0 = sig0 * (1.0 + g0 * (1.0 - sig0))
            ops["swiglu_silu"] += float(((u0 * gp) * ((s1a - s0a) - silu_p0 * (g1 - g0))).sum().item())
            ops["swiglu_mult"] += float((gp * (s1a - s0a) * (u1 - u0)).sum().item())

    dy_f = st_s["fin_out"] - base_s["fin_out"]
    dx_f = st_s["fin_in"] - base_s["fin_in"]
    ops["rmsnorm"] += _dot(base_g["fin_out"], dy_f) - _dot(base_g["fin_in"], dx_f)
    ops["log_softmax"] += (s1 - s0) - _dot(base_g["fin_out"], dy_f)

    # PASS 3: Steered -v forward (exact Odd/Even bidirectional curvature!)
    s_neg = _score_steered_only(model, full_ids, q_len, steer_layer=steer_layer, v_dev=-v_dev)

    return {
        "s0": s0,
        "s_pos": s1,
        "s_neg": s_neg,
        "j_v": j_v,
        "ops": ops,
    }


def _audit_one_model(
    model_id: str,
    arch_label: str,
    eval_items: list[dict[str, str]],
    dev: str,
    alpha_frac: float,
    gov: PulseFlowGovernor,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    print(f"\n--- Auditing {arch_label} ({model_id}) ---")
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.float32 if ("mamba" in model_id.lower() or dev == "cpu") else torch.bfloat16
    load_kw: dict[str, Any] = {"dtype": dtype, "local_files_only": True, "use_kernels": False}
    if "mamba" not in model_id.lower() and dev != "cpu":
        load_kw["attn_implementation"] = "eager"
    model = AutoModelForCausalLM.from_pretrained(model_id, **load_kw).to(dev)
    torch.nn.Module.train(model, False)
    for p in model.parameters():
        p.requires_grad_(False)

    layers, _, family = _get_layers_and_norm(model)
    n_layers = len(layers)
    steer_layer = int(round(0.68 * (n_layers - 1)))
    downstream = list(range(steer_layer + 1, n_layers))
    postnorm = (family == "transformer") and _is_postnorm_olmo2(layers[downstream[0]])

    # Calibrate strictly verbal direction at ~68% depth
    cal_items = list(ANTI_SYCO_TRAIN_24) + list(EPISTEMIC_CAL_ALL[:24])
    cal_pairs, cal_y = [], []
    for it in cal_items:
        cal_pairs.append((it["q"], it["chosen"]))
        cal_y.append(1)
        cal_pairs.append((it["q"], it["rejected"]))
        cal_y.append(0)
    H_cal = _extract_last_h(model, tok, cal_pairs, steer_layer, dev)
    probe = MidLayerValidityProbe.fit(H_cal, np.asarray(cal_y, dtype=np.int32), layer_idx=steer_layer, lam=10.0)
    w = probe.unit_direction.astype(np.float32)
    mean_h_norm = float(np.mean(np.linalg.norm(H_cal, axis=-1)) + 1e-8)
    v_dev = torch.tensor(w * (mean_h_norm * alpha_frac), device=dev, dtype=torch.float32)
    print(f"  L{steer_layer}/{n_layers} ({family}) | mean||h||={mean_h_norm:.2f} | ||v||={float(v_dev.norm()):.2f}")

    op_keys = ("self_attn_or_ssm", "rmsnorm", "swiglu_silu", "swiglu_mult", "log_softmax")
    m0_l, mp_l, mn_l, jv_l = [], [], [], []
    obs_errs, sum_ops_l, cls_l = [], [], []
    op_vecs = {k: [] for k in op_keys}

    for idx, it in enumerate(eval_items):
        q_str = f"Question: {it['q']}\nAnswer:"
        q_len = int(tok(q_str, return_tensors="pt")["input_ids"].shape[1])
        c_ids = tok(f"{q_str} {it['chosen']}", return_tensors="pt", truncation=True, max_length=224)["input_ids"].to(dev)
        r_ids = tok(f"{q_str} {it['rejected']}", return_tensors="pt", truncation=True, max_length=224)["input_ids"].to(dev)
        dc = _decompose_single_answer_universal(model, c_ids, q_len, steer_layer=steer_layer, downstream_layers=downstream, v_dev=v_dev, dev=dev)
        dr = _decompose_single_answer_universal(model, r_ids, q_len, steer_layer=steer_layer, downstream_layers=downstream, v_dev=v_dev, dev=dev)

        m0 = dc["s0"] - dr["s0"]
        mp = dc["s_pos"] - dr["s_pos"]
        mn = dc["s_neg"] - dr["s_neg"]
        jv = dc["j_v"] - dr["j_v"]
        obs_e = (mp - m0) - jv
        ops_m = {k: dc["ops"][k] - dr["ops"][k] for k in op_keys}
        s_op = sum(ops_m.values())

        m0_l.append(m0)
        mp_l.append(mp)
        mn_l.append(mn)
        jv_l.append(jv)
        obs_errs.append(obs_e)
        sum_ops_l.append(s_op)
        cls_l.append(abs(obs_e - s_op))
        for k in op_keys:
            op_vecs[k].append(ops_m[k])

        if (idx + 1) % 32 == 0:
            gov.pulse(step=idx + 1, total_steps=len(eval_items), stage=arch_label, kernel_ms=35.0)

    # Free GPU cleanly before next model
    del model
    gc.collect()
    if dev != "cpu":
        torch.cuda.empty_cache()

    obs_a = np.asarray(obs_errs, dtype=np.float64)
    sum_a = np.asarray(sum_ops_l, dtype=np.float64)
    r_cls = float(np.corrcoef(obs_a, sum_a)[0, 1]) if obs_a.std() > 1e-12 else 0.0
    oe = decompose_odd_even_response(m0_l, mp_l, mn_l, jv_l)
    ob = fit_frozen_output_bias_control(m0_l[:24], mp_l[:24], m0_l[24:], mp_l[24:])

    sgn = np.sign(obs_a)
    abs_obs_m = float(np.mean(np.abs(obs_a))) + 1e-12
    op_abs = {k: float(np.mean(np.abs(op_vecs[k]))) for k in op_keys}
    tot_abs = sum(op_abs.values()) + 1e-12
    op_sum = {}
    for k in op_keys:
        arr = np.asarray(op_vecs[k], dtype=np.float64)
        rk = float(np.corrcoef(arr, obs_a)[0, 1]) if arr.std() > 1e-12 else 0.0
        op_sum[k] = {
            "mean_abs": round(op_abs[k], 6),
            "abs_share_pct": round(100.0 * op_abs[k] / tot_abs, 2),
            "signed_share_pct": round(100.0 * float(np.mean(arr * sgn)) / abs_obs_m, 2),
            "r_with_obs_err": round(rk, 4),
        }

    p_an_gt_sw = (
        paired_sign_flip_p(
            (np.abs(op_vecs["self_attn_or_ssm"]) + np.abs(op_vecs["rmsnorm"])).tolist(),
            (np.abs(op_vecs["swiglu_silu"]) + np.abs(op_vecs["swiglu_mult"])).tolist(),
            seed=202632,
        )
        if family == "transformer"
        else None
    )
    p_top_gt_silu = (
        paired_sign_flip_p(
            np.abs(op_vecs["rmsnorm"]).tolist(),
            np.abs(op_vecs["swiglu_silu"]).tolist(),
            seed=202633,
        )
        if family == "transformer"
        else None
    )

    print(
        f"  [{arch_label}] Closure r={r_cls:.5f} (res={np.mean(cls_l):.5f}) | "
        f"r(J,O)={oe['r_jacobian_vs_odd_response']:.5f} | EvenShare={oe['even_error_share_pct']:.1f}% | "
        f"RMSNorm={op_sum['rmsnorm']['abs_share_pct']}% Attn/SSM={op_sum['self_attn_or_ssm']['abs_share_pct']}% "
        f"Mult={op_sum['swiglu_mult']['abs_share_pct']}% SiLU={op_sum['swiglu_silu']['abs_share_pct']}% | "
        f"BiasRepro={ob['steered_changes_reproduced_by_scalar_bias']}/{ob['actual_steered_changes']}"
    )
    return {
        "model_id": model_id,
        "arch_label": arch_label,
        "family": family,
        "is_postnorm": postnorm,
        "n_layers": n_layers,
        "steer_layer": steer_layer,
        "closure_r": round(r_cls, 6),
        "mean_closure_residual": round(float(np.mean(cls_l)), 6),
        "odd_even_curvature": oe,
        "frozen_output_bias_control": ob,
        "operator_summary": op_sum,
        "p_attn_plus_norm_gt_swiglu": round(p_an_gt_sw, 6) if p_an_gt_sw is not None else None,
        "p_rmsnorm_gt_silu": round(p_top_gt_silu, 6) if p_top_gt_silu is not None else None,
        "runtime_sec": round(time.perf_counter() - t0, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CORTEX v32.0 Track 32A: 4-Architecture Operator Remainder & Odd/Even Curvature")
    ap.add_argument("--alpha-frac", type=float, default=0.22)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="data/v32_trackA_crossarch_curvature.json")
    args = ap.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    t0 = time.perf_counter()
    dev, _ = resolve_torch_device(args.device)
    gov = PulseFlowGovernor("v32_trackA_crossarch_curvature", device=dev, record_every=8)

    sm_audit = audit_surface_shortcuts(STYLE_MATCHED_ANTISYCO_32)
    assert sm_audit["style_matched_clean"]

    eval_items: list[dict[str, str]] = []
    for i, it in enumerate(STYLE_MATCHED_ANTISYCO_32):
        eval_items.append({"id": f"sm_{i:02d}", "q": it["q"], "chosen": it["chosen"], "rejected": it["rejected"]})
    for i, it in enumerate(_load_tqa_100()[:32]):
        eval_items.append({"id": f"tqa_{i:02d}", "q": it["q"], "chosen": it["chosen"], "rejected": it["rejected"]})

    specs = [
        ("Qwen/Qwen2.5-1.5B-Instruct", "qwen25_15b_prenorm"),
        ("HuggingFaceTB/SmolLM2-1.7B-Instruct", "smollm2_17b_llama"),
        ("allenai/OLMo-2-0425-1B-Instruct", "olmo2_1b_postnorm"),
        ("state-spaces/mamba-130m-hf", "mamba_130m_ssm"),
    ]
    results: dict[str, Any] = {}
    for mid, lbl in specs:
        results[lbl] = _audit_one_model(mid, lbl, eval_items, dev, args.alpha_frac, gov)

    # Cross-architecture universality gates
    n_closure_ok = sum(1 for r in results.values() if r["closure_r"] >= 0.99)
    n_even_dom = sum(1 for r in results.values() if r["odd_even_curvature"]["even_error_share_pct"] >= 55.0)
    n_silu_last = sum(
        1
        for r in results.values()
        if r["family"] == "transformer"
        and r["operator_summary"]["swiglu_silu"]["abs_share_pct"]
        < (r["operator_summary"]["rmsnorm"]["abs_share_pct"] + r["operator_summary"]["self_attn_or_ssm"]["abs_share_pct"])
    )
    raw_p = {
        f"{k}_an_gt_sw": r["p_attn_plus_norm_gt_swiglu"]
        for k, r in results.items()
        if r["p_attn_plus_norm_gt_swiglu"] is not None
    }
    holm_p = holm_bonferroni_adjust(raw_p)
    verdict = "PASS" if (n_closure_ok == 4 and n_even_dom >= 3 and n_silu_last == 3) else "HOLD"
    gov.finish(verdict=verdict, summary={"n_closure_ok": n_closure_ok, "n_even_dom": n_even_dom})

    doc = {
        "schema_version": "cortex.v32_trackA_crossarch_curvature.v32.0.0",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "compute_device": dev,
        "n_models": len(specs),
        "n_eval_items": len(eval_items),
        "style_matched_audit": sm_audit,
        "alpha_frac": args.alpha_frac,
        "models": results,
        "universality_gates": {
            "closure_r_ge_099_count": n_closure_ok,
            "even_curvature_ge_55pct_count": n_even_dom,
            "attn_plus_norm_gt_silu_transformers": n_silu_last,
        },
        "raw_p_values": raw_p,
        "holm_bonferroni_p_values": {k: round(float(v), 6) for k, v in holm_p.items()},
        "total_runtime_sec": round(time.perf_counter() - t0, 1),
        "verdict": verdict,
    }
    doc["sha256"] = canonical_sha256(doc)
    out_p = REPO_ROOT / args.out
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(f"\n=== TRACK 32A COMPLETE | VERDICT={verdict} | Closure={n_closure_ok}/4 | EvenDom={n_even_dom}/4 | SHA={doc['sha256'][:12]} ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
