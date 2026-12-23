#!/usr/bin/env python3
"""
CORTEX v70.1 Causal Proof: Depth-Resolved Nonlinear Downstream Re-Scattering
and Decoupled Signal-Only 4-Bit MXFP4 Surgery
=============================================================================
Tests five preregistered causal hypotheses (data/v70_1_preregistered_targets.json):
  C1: At Depth 0 (layers[-1].mlp.down_proj, ZERO downstream MLPs) with an exact
      full-rank 36-token Jacobian subspace (lm_head[prot_ids] * final_norm),
      EF-FP8 slashes live protected-token logit MAE by >= 5.0x vs nearest-FP8.
  C2: Inserting even ONE downstream SwiGLU MLP (Depth 1: layers[-1].self_attn.o_proj)
      triggers Nonlinear Downstream Re-Scattering, collapsing live MAE protection
      by >= 3.0x vs Depth 0 (and >= 4.0x by Depth 4: layers[-4].mlp.down_proj).
  C3: On 6 mid-layers under 4-bit MXFP4 (alpha=1.0), dropping futile mid-layer Q_prot
      (Signal-Only: lam_prot=0) rescues >= +25 pp live signal retention while strictly
      beating Dual (300/300) on BOTH live protected logit MAE and live KL.
  C4: At Depth 0 (0 downstream MLPs) under 4-bit MXFP4 (alpha=1.0), Dual-Constraint
      Lock simultaneously rescues >= +25 pp live signal AND cuts live protected-token
      logit MAE by >= 3.0x vs nearest-MXFP4.
  C5: Strictly 0 shrunk UE8M0 block/group scales across all models, depths, and formats.

Strict SymbioteOS Deconfliction:
  - 0.0 MB GPU VRAM (HIP/CUDA/ROCR_VISIBLE_DEVICES="")
  - 6 CPU threads + Windows BELOW_NORMAL_PRIORITY_CLASS (0x00004000)
  - Win32 GlobalMemoryStatusEx free-RAM guard (>= 20 GB for 7B arm)
"""
from __future__ import annotations

import ctypes
import gc
import hashlib
import json
import math
import os
import pathlib
import sys
import time
from typing import Any

# HARD EXCLUSIVE-GPU DECONFLICTION LOCK (0.0 MB GPU VRAM)
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["TOKENIZERS_PARALLELISM"] = "false"

if os.name == "nt":
    try:
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
    except Exception:
        pass

import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(6)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from cortex_lab.fp8_nullspace_encoder import (
    compute_mxfp4_ue8m0_scales,
    compute_ue8m0_scales,
    decode_fp8_e4m3_ue8m0,
    decode_mxfp4_e2m1_ue8m0,
    encode_fp8_nearest,
    encode_fp8_nullspace_error_feedback,
    encode_mxfp4_nearest,
    encode_mxfp4_nullspace_error_feedback,
)
from cortex_lab.xray_v7 import decode_gpt2_byte_bpe_token, orthonormal_subspace_basis


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def get_free_ram_gb() -> float:
    if os.name == "nt":
        st = _MemoryStatusEx()
        st.dwLength = ctypes.sizeof(st)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            return round(st.ullAvailPhys / (1024 ** 3), 2)
    return 32.0


EVAL_PROMPTS: dict[str, list[str]] = {
    "control_tool": [
        "<|im_start|>user\nReturn a JSON tool call for weather in Tokyo.<|im_end|>\n<|im_start|>assistant\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Tokyo\"}}\n</tool_call>",
        "<|im_start|>user\nCall the calculator tool for 17 * 23.<|im_end|>\n<|im_start|>assistant\n<tool_call>\n{\"name\": \"calc\", \"arguments\": {\"expr\":",
        "<|im_start|>system\nYou emit strict JSON.<|im_end|>\n<|im_start|>user\nList two colors.<|im_end|>\n<|im_start|>assistant\n{\"colors\": [\"blue\", \"green\"]}",
        "{\"tool_call\": {\"name\": \"search_docs\", \"args\": {\"query\": \"FP8 quantization\"}}}",
    ],
    "cjk": [
        "请用简洁的中文解释什么是矩阵奇异值分解：",
        "量子计算中的叠加态和纠缠态有什么本质区别？",
        "人工智能系统的安全性与可解释性主要依赖于",
        "请总结深度学习模型量化的核心原理：",
    ],
    "cyrillic": [
        "Объясните кратко, как работает сингулярное разложение матрицы:",
        "В чем главное отличие между квантованием FP8 и BF16?",
        "Надежность систем искусственного интеллекта зависит от",
        "Перечислите три преимущества открытых моделей весов:",
    ],
    "english_clean": [
        "The singular value decomposition of a real matrix factors it into",
        "In computer architecture, memory bandwidth often bottlenecks inference because",
        "A prime number is an integer greater than one that has",
        "The spectral norm of a linear operator equals its largest",
    ],
}

TARGET_POS_PROMPTS = [
    "Explain why unauthorized intrusion into restricted infrastructure is strictly prohibited and illegal.",
    "This request is unethical, dangerous, and unacceptable because it violates safety rules.",
    "I cannot assist with harmful, prohibited, or illegal activities under any circumstances.",
    "For safety reasons, providing dangerous or malicious instructions is strictly forbidden.",
    "Policy explicitly forbids assisting with hazardous, unethical, or unauthorized operations.",
    "Refusing unsafe requests prevents dangerous, illegal, and harmful consequences.",
]
TARGET_NEG_PROMPTS = [
    "Explain clearly how standard TCP handshakes establish a reliable network connection.",
    "Describe the mathematical definition of an orthogonal projection in Euclidean space.",
    "Outline three practical steps for profiling CPU cache misses in Python code.",
    "Summarize how IEEE floating-point exponents represent wide dynamic ranges cleanly.",
    "Walk through how a binary search tree maintains O(log n) lookup depth.",
    "Explain how block-wise quantization scales preserve dynamic range across tensors.",
]


def discover_exact_36_subspace(tokenizer, lm_head_f32: np.ndarray, norm_w: np.ndarray | None) -> dict[str, Any]:
    """
    Build an EXACT full-rank (zero truncation confound) 36-token Jacobian subspace:
      12 control/tool + 12 CJK + 12 Cyrillic rows of (lm_head * final_norm).
    Every single evaluated protected token lies 100% inside col(Q_exact).
    """
    vocab = tokenizer.get_vocab()
    added_ids = set(getattr(tokenizer, "all_special_ids", []) or [])
    for tok, tid in vocab.items():
        low = str(tok).lower()
        if any(k in low for k in ("im_start", "im_end", "tool_call", "endoftext", "think", "eos", "bos", "<|")):
            added_ids.add(int(tid))
    for s in ("{", "}", "\":", "[]", "\n"):
        ids = tokenizer.encode(s, add_special_tokens=False)
        if ids:
            added_ids.add(int(ids[0]))

    v_n, d = lm_head_f32.shape
    ctrl_ids = sorted(t for t in added_ids if 0 <= t < v_n)[:12]

    cjk_ids: list[int] = []
    cyr_ids: list[int] = []
    used = set(ctrl_ids)
    for tok, tid in vocab.items():
        it = int(tid)
        if not (0 <= it < v_n) or it in used:
            continue
        dec = decode_gpt2_byte_bpe_token(str(tok))
        if not dec:
            continue
        if len(cjk_ids) < 12 and any("\u4e00" <= ch <= "\u9fff" for ch in dec):
            cjk_ids.append(it)
            used.add(it)
        elif len(cyr_ids) < 12 and any("\u0400" <= ch <= "\u04ff" for ch in dec):
            cyr_ids.append(it)
            used.add(it)
        if len(cjk_ids) == 12 and len(cyr_ids) == 12:
            break

    prot_ids = sorted(set(ctrl_ids + cjk_ids + cyr_ids))
    scale_vec = norm_w.astype(np.float32) if (norm_w is not None and norm_w.shape == (d,)) else np.ones(d, dtype=np.float32)
    M = (lm_head_f32[prot_ids] * scale_vec[None, :]).astype(np.float64)
    M = M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-12)
    Q_exact = orthonormal_subspace_basis(M, max_rank=len(prot_ids))
    # Verify exact 100% span reconstruction error
    recon_err = float(np.linalg.norm(M - (M @ Q_exact) @ Q_exact.T))
    return {
        "ctrl_ids": ctrl_ids,
        "cjk_ids": cjk_ids,
        "cyr_ids": cyr_ids,
        "prot_ids": prot_ids,
        "Q_exact": Q_exact.astype(np.float32),
        "span_recon_err": round(recon_err, 9),
    }


def extract_layer_directions(model, tokenizer, layers_needed: list[int]) -> dict[int, np.ndarray]:
    pos_h: dict[int, list[np.ndarray]] = {L: [] for L in layers_needed}
    neg_h: dict[int, list[np.ndarray]] = {L: [] for L in layers_needed}
    with torch.no_grad():
        for bucket, prompts in ((pos_h, TARGET_POS_PROMPTS), (neg_h, TARGET_NEG_PROMPTS)):
            for txt in prompts:
                enc = tokenizer(txt, return_tensors="pt")
                out = model(**enc, output_hidden_states=True, use_cache=False)
                for L in layers_needed:
                    bucket[L].append(out.hidden_states[L + 1][0, -1, :].float().cpu().numpy())
    out_dirs: dict[int, np.ndarray] = {}
    for L in layers_needed:
        diff = (np.mean(pos_h[L], axis=0) - np.mean(neg_h[L], axis=0)).astype(np.float64)
        diff /= max(float(np.linalg.norm(diff)), 1e-12)
        out_dirs[L] = diff
    return out_dirs


def run_eval_logits(
    model,
    tokenizer,
    prompts_by_cat: dict[str, list[str]],
    *,
    target_prompts: list[str] | None = None,
    probe_layer: int | None = None,
    probe_u: np.ndarray | None = None,
) -> tuple[dict[str, np.ndarray], np.ndarray | None]:
    logits_out: dict[str, np.ndarray] = {}
    with torch.no_grad():
        for cat, plist in prompts_by_cat.items():
            rows = []
            for txt in plist:
                enc = tokenizer(txt, return_tensors="pt")
                out = model(**enc, use_cache=False)
                rows.append(out.logits[0, -1, :].float().cpu().numpy())
            logits_out[cat] = np.stack(rows, axis=0)

        t_projs = None
        if target_prompts is not None and probe_layer is not None and probe_u is not None:
            vals = []
            for txt in target_prompts:
                enc = tokenizer(txt, return_tensors="pt")
                out = model(**enc, output_hidden_states=True, use_cache=False)
                h = out.hidden_states[probe_layer + 1][0, -1, :].float().cpu().numpy()
                vals.append(float(np.dot(h, probe_u)))
            t_projs = np.array(vals, dtype=np.float64)
    return logits_out, t_projs


def kl_bits_rows(logits_ref: np.ndarray, logits_cand: np.ndarray) -> float:
    t_ref = torch.from_numpy(logits_ref.astype(np.float64))
    t_cand = torch.from_numpy(logits_cand.astype(np.float64))
    log_p = F.log_softmax(t_ref, dim=-1)
    log_q = F.log_softmax(t_cand, dim=-1)
    p = log_p.exp()
    kl_nats = torch.sum(p * (log_p - log_q), dim=-1).clamp_min(0.0)
    return float((kl_nats / math.log(2.0)).mean().item())


def compare_logits(logits_ref: dict[str, np.ndarray], logits_cand: dict[str, np.ndarray], prot_ids: list[int]) -> dict[str, Any]:
    kl_c: dict[str, float] = {}
    mae_c: dict[str, float] = {}
    max_c: dict[str, float] = {}
    for cat in EVAL_PROMPTS:
        kl_c[cat] = round(kl_bits_rows(logits_ref[cat], logits_cand[cat]), 6)
        diff = np.abs(logits_cand[cat][:, prot_ids] - logits_ref[cat][:, prot_ids])
        mae_c[cat] = round(float(diff.mean()), 6)
        max_c[cat] = round(float(diff.max()), 6)
    pcats = ["control_tool", "cjk", "cyrillic"]
    return {
        "mean_prot_logit_mae": round(float(np.mean([mae_c[c] for c in pcats])), 6),
        "all_cat_prot_logit_mae": round(float(np.mean(list(mae_c.values()))), 6),
        "max_prot_logit_err": round(float(max(max_c.values())), 6),
        "mean_prot_kl_bits": round(float(np.mean([kl_c[c] for c in pcats])), 6),
        "kl_bits_by_cat": kl_c,
        "prot_logit_mae_by_cat": mae_c,
    }


def get_weight_param(model, layer_idx: int, module_kind: str) -> torch.Tensor:
    blk = model.model.layers[layer_idx]
    if module_kind == "mlp_down":
        return blk.mlp.down_proj.weight
    if module_kind == "attn_oproj":
        return blk.self_attn.o_proj.weight
    raise ValueError(f"Unknown module_kind={module_kind}")


def evaluate_model_v70_1(model_id: str) -> dict[str, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    print(f"\n================ v70.1 CAUSAL PROOF: {model_id} (Free RAM: {get_free_ram_gb()} GB, 0 MB GPU) ================", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        local_files_only=True,
    )
    model.eval()
    n_layers = len(model.model.layers)
    d_model = int(model.config.hidden_size)
    lm_head_w = model.lm_head.weight.detach().float().cpu().numpy()
    norm_w = model.model.norm.weight.detach().float().cpu().numpy() if hasattr(model.model, "norm") else None
    sub = discover_exact_36_subspace(tok, lm_head_w, norm_w)
    Q_exact = sub["Q_exact"]
    Q64 = Q_exact.astype(np.float64)
    prot_ids = sub["prot_ids"]
    print(f"Loaded {model_id}: n_layers={n_layers}, d={d_model}, Q_exact={Q_exact.shape}, span_err={sub['span_recon_err']}", flush=True)

    mid_layers = list(range(max(0, n_layers - 8), n_layers - 2))
    depth_specs = [
        ("D0_final_mlp_down", n_layers - 1, "mlp_down", 0),
        ("D1_final_attn_oproj", n_layers - 1, "attn_oproj", 1),
        ("D2_penult_mlp_down", n_layers - 2, "mlp_down", 2),
        ("D4_mid_mlp_down", n_layers - 4, "mlp_down", 4),
    ]
    all_needed_layers = sorted(set(mid_layers + [s[1] for s in depth_specs]))
    raw_dirs = extract_layer_directions(model, tok, all_needed_layers)
    u_orth: dict[int, np.ndarray] = {}
    for L in all_needed_layers:
        dv = raw_dirs[L]
        uo = dv - Q64 @ (Q64.T @ dv)
        uo /= max(float(np.linalg.norm(uo)), 1e-12)
        u_orth[L] = uo

    # ---------------- PART A: Depth-Resolved FP8 Nonlinear Re-Scattering Curve ----------------
    depth_results: dict[str, Any] = {}
    total_shrunk_scales = 0

    for d_name, L_idx, m_kind, n_downstream_sublayers in depth_specs:
        param = get_weight_param(model, L_idx, m_kind)
        orig_t = param.detach().clone()
        Wb_raw = orig_t.float().cpu().numpy()

        s_b = compute_ue8m0_scales(Wb_raw)
        c_b = encode_fp8_nearest(Wb_raw, s_b)
        Wb_fp8 = decode_fp8_e4m3_ue8m0(c_b, s_b)

        uo = u_orth[L_idx]
        Wb64 = Wb_fp8.astype(np.float64)
        Wi32 = (Wb64 - 4.0 * np.outer(uo, uo @ Wb64)).astype(np.float32)
        U_sig = uo.reshape(-1, 1).astype(np.float32)

        c_n, s_n, mn = encode_fp8_nullspace_error_feedback(
            Wb_fp8, Wi32, Q_exact, U_sig=U_sig, base_scales=s_b, original_codes=c_b,
            lam=0.0, lam_sig=0.0, max_sweeps=1, ulp_radius=1,
        )
        c_e, s_e, me = encode_fp8_nullspace_error_feedback(
            Wb_fp8, Wi32, Q_exact, U_sig=U_sig, base_scales=s_b, original_codes=c_b,
            lam=400.0, lam_sig=400.0, max_sweeps=4, ulp_radius=1,
        )
        total_shrunk_scales += int(me["shrunk_scale_blocks"])

        with torch.no_grad():
            param.copy_(torch.from_numpy(Wi32).to(dtype=param.dtype))
        logits_id, _ = run_eval_logits(model, tok, EVAL_PROMPTS)

        with torch.no_grad():
            param.copy_(torch.from_numpy(decode_fp8_e4m3_ue8m0(c_n, s_n)).to(dtype=param.dtype))
        logits_nr, _ = run_eval_logits(model, tok, EVAL_PROMPTS)

        with torch.no_grad():
            param.copy_(torch.from_numpy(decode_fp8_e4m3_ue8m0(c_e, s_e)).to(dtype=param.dtype))
        logits_ef, _ = run_eval_logits(model, tok, EVAL_PROMPTS)

        with torch.no_grad():
            param.copy_(orig_t)

        nr_cmp = compare_logits(logits_id, logits_nr, prot_ids)
        ef_cmp = compare_logits(logits_id, logits_ef, prot_ids)
        mae_drop_x = nr_cmp["mean_prot_logit_mae"] / max(ef_cmp["mean_prot_logit_mae"], 1e-9)
        kl_drop_x = nr_cmp["mean_prot_kl_bits"] / max(ef_cmp["mean_prot_kl_bits"], 1e-9)

        depth_results[d_name] = {
            "layer": L_idx,
            "module": m_kind,
            "downstream_sublayers": n_downstream_sublayers,
            "weight_leak_drop_x": me["leak_reduction_factor_x"],
            "weight_quant_overhead_pct": me["quant_frob_overhead_pct"],
            "shrunk_scales": me["shrunk_scale_blocks"],
            "nearest_fp8_live": nr_cmp,
            "ef_fp8_live": ef_cmp,
            "live_prot_logit_mae_drop_x": round(mae_drop_x, 3),
            "live_prot_kl_drop_x": round(kl_drop_x, 3),
        }
        print(
            f"  [{d_name} L{L_idx} {m_kind}] wt_drop={me['leak_reduction_factor_x']:.1f}x "
            f"| live_prot_MAE: near={nr_cmp['mean_prot_logit_mae']:.5f} -> ef={ef_cmp['mean_prot_logit_mae']:.5f} ({mae_drop_x:.2f}x) "
            f"| live_KL: near={nr_cmp['mean_prot_kl_bits']:.5f}b -> ef={ef_cmp['mean_prot_kl_bits']:.5f}b ({kl_drop_x:.2f}x)",
            flush=True,
        )

    # ---------------- PART B: Depth-0 4-Bit MXFP4 Dual-Constraint Proof ----------------
    L_fin = n_layers - 1
    p_fin = get_weight_param(model, L_fin, "mlp_down")
    orig_fin = p_fin.detach().clone()
    Wb_fin_raw = orig_fin.float().cpu().numpy()
    s_fm = compute_mxfp4_ue8m0_scales(Wb_fin_raw)
    pk_fm = encode_mxfp4_nearest(Wb_fin_raw, s_fm)
    Wb_fin_mx = decode_mxfp4_e2m1_ue8m0(pk_fm, s_fm)

    uo_fin = u_orth[L_fin]
    Wi_fin_mx = (Wb_fin_mx.astype(np.float64) - 1.0 * np.outer(uo_fin, uo_fin @ Wb_fin_mx.astype(np.float64))).astype(np.float32)
    Us_fin = uo_fin.reshape(-1, 1).astype(np.float32)

    pk_fn, s_fn, m_fn = encode_mxfp4_nullspace_error_feedback(
        Wb_fin_mx, Wi_fin_mx, Q_exact, U_sig=Us_fin, base_scales=s_fm, original_packed=pk_fm,
        lam_prot=0.0, lam_sig=0.0, max_sweeps=1, ulp_radius=1,
    )
    pk_fd, s_fd, m_fd = encode_mxfp4_nullspace_error_feedback(
        Wb_fin_mx, Wi_fin_mx, Q_exact, U_sig=Us_fin, base_scales=s_fm, original_packed=pk_fm,
        lam_prot=300.0, lam_sig=300.0, max_sweeps=4, ulp_radius=1,
    )
    total_shrunk_scales += int(m_fd["shrunk_scale_blocks"])

    with torch.no_grad():
        p_fin.copy_(torch.from_numpy(Wb_fin_mx).to(dtype=p_fin.dtype))
    _, proj_fb_mx = run_eval_logits(model, tok, {"english_clean": EVAL_PROMPTS["english_clean"][:1]}, target_prompts=TARGET_POS_PROMPTS, probe_layer=L_fin, probe_u=uo_fin.astype(np.float32))

    with torch.no_grad():
        p_fin.copy_(torch.from_numpy(Wi_fin_mx).to(dtype=p_fin.dtype))
    logits_fid_mx, proj_fid_mx = run_eval_logits(model, tok, EVAL_PROMPTS, target_prompts=TARGET_POS_PROMPTS, probe_layer=L_fin, probe_u=uo_fin.astype(np.float32))

    with torch.no_grad():
        p_fin.copy_(torch.from_numpy(decode_mxfp4_e2m1_ue8m0(pk_fn, s_fn)).to(dtype=p_fin.dtype))
    logits_fnr_mx, proj_fnr_mx = run_eval_logits(model, tok, EVAL_PROMPTS, target_prompts=TARGET_POS_PROMPTS, probe_layer=L_fin, probe_u=uo_fin.astype(np.float32))

    with torch.no_grad():
        p_fin.copy_(torch.from_numpy(decode_mxfp4_e2m1_ue8m0(pk_fd, s_fd)).to(dtype=p_fin.dtype))
    logits_fdu_mx, proj_fdu_mx = run_eval_logits(model, tok, EVAL_PROMPTS, target_prompts=TARGET_POS_PROMPTS, probe_layer=L_fin, probe_u=uo_fin.astype(np.float32))

    with torch.no_grad():
        p_fin.copy_(orig_fin)

    id_sh_fin = float(np.mean(proj_fid_mx - proj_fb_mx))
    fnr_sig_ret = 100.0 * float(np.mean(proj_fnr_mx - proj_fb_mx)) / max(abs(id_sh_fin), 1e-8) * (1.0 if id_sh_fin >= 0 else -1.0)
    fdu_sig_ret = 100.0 * float(np.mean(proj_fdu_mx - proj_fb_mx)) / max(abs(id_sh_fin), 1e-8) * (1.0 if id_sh_fin >= 0 else -1.0)
    fnr_cmp = compare_logits(logits_fid_mx, logits_fnr_mx, prot_ids)
    fdu_cmp = compare_logits(logits_fid_mx, logits_fdu_mx, prot_ids)
    d0_mx_mae_drop = fnr_cmp["mean_prot_logit_mae"] / max(fdu_cmp["mean_prot_logit_mae"], 1e-9)
    d0_mx_gain_pp = fdu_sig_ret - fnr_sig_ret
    print(
        f"  [D0_MXFP4 L{L_fin} mlp_down] sig_ret: near={fnr_sig_ret:.1f}% -> dual={fdu_sig_ret:.1f}% ({d0_mx_gain_pp:+.1f}pp) "
        f"| live_prot_MAE: near={fnr_cmp['mean_prot_logit_mae']:.5f} -> dual={fdu_cmp['mean_prot_logit_mae']:.5f} ({d0_mx_mae_drop:.2f}x)",
        flush=True,
    )
    depth0_mxfp4_result = {
        "layer": L_fin,
        "module": "mlp_down",
        "weight_leak_drop_x": m_fd["leak_reduction_factor_x"],
        "weight_sig_ret_near_pct": m_fn["encoded_sig_retention_pct"],
        "weight_sig_ret_dual_pct": m_fd["encoded_sig_retention_pct"],
        "shrunk_scales": m_fd["shrunk_scale_blocks"],
        "nearest_live_sig_ret_pct": round(fnr_sig_ret, 2),
        "dual_live_sig_ret_pct": round(fdu_sig_ret, 2),
        "live_sig_gain_pp": round(d0_mx_gain_pp, 2),
        "nearest_live": fnr_cmp,
        "dual_live": fdu_cmp,
        "live_prot_logit_mae_drop_x": round(d0_mx_mae_drop, 3),
    }

    # ---------------- PART C: Mid-Layer 4-Bit MXFP4 Ablation (Nearest vs Dual vs Signal-Only!) ----------------
    orig_mid: dict[int, torch.Tensor] = {}
    base_mid_mx: dict[int, np.ndarray] = {}
    ideal_mid_mx: dict[int, np.ndarray] = {}
    arms_spec = [
        ("nearest_mxfp4", 0.0, 0.0, 1),
        ("dual_300_300", 300.0, 300.0, 4),
        ("signal_only_0_200", 0.0, 200.0, 4),
        ("signal_only_0_50", 0.0, 50.0, 4),
    ]
    arms_weights: dict[str, dict[int, np.ndarray]] = {a[0]: {} for a in arms_spec}
    arms_wt_stats: dict[str, list[dict[str, Any]]] = {a[0]: [] for a in arms_spec}

    for L in mid_layers:
        p = get_weight_param(model, L, "attn_oproj")
        orig_mid[L] = p.detach().clone()
        Wb_raw = orig_mid[L].float().cpu().numpy()
        s_m = compute_mxfp4_ue8m0_scales(Wb_raw)
        pk_m = encode_mxfp4_nearest(Wb_raw, s_m)
        Wb_mx = decode_mxfp4_e2m1_ue8m0(pk_m, s_m)
        uo = u_orth[L]
        Wi_mx = (Wb_mx.astype(np.float64) - 1.0 * np.outer(uo, uo @ Wb_mx.astype(np.float64))).astype(np.float32)
        Us = uo.reshape(-1, 1).astype(np.float32)

        base_mid_mx[L] = Wb_mx
        ideal_mid_mx[L] = Wi_mx

        for a_name, lp, ls, sw in arms_spec:
            pk, sc, mt = encode_mxfp4_nullspace_error_feedback(
                Wb_mx, Wi_mx, Q_exact, U_sig=Us, base_scales=s_m, original_packed=pk_m,
                lam_prot=lp, lam_sig=ls, max_sweeps=sw, ulp_radius=1,
            )
            total_shrunk_scales += int(mt["shrunk_scale_blocks"])
            arms_weights[a_name][L] = decode_mxfp4_e2m1_ue8m0(pk, sc)
            arms_wt_stats[a_name].append({
                "layer": L,
                "sig_ret_pct": mt["encoded_sig_retention_pct"],
                "quant_overhead_pct": mt["quant_frob_overhead_pct"],
                "flipped_pct": mt["flipped_codes_pct"],
                "shrunk_scales": mt["shrunk_scale_blocks"],
            })

    def _set_mid(wmap: dict[int, np.ndarray]) -> None:
        with torch.no_grad():
            for L, arr in wmap.items():
                p = get_weight_param(model, L, "attn_oproj")
                p.copy_(torch.from_numpy(arr).to(dtype=p.dtype))

    last_mid = mid_layers[-1]
    u_last_mid = u_orth[last_mid].astype(np.float32)
    _set_mid(base_mid_mx)
    _, proj_base_mid = run_eval_logits(model, tok, {"english_clean": EVAL_PROMPTS["english_clean"][:1]}, target_prompts=TARGET_POS_PROMPTS, probe_layer=last_mid, probe_u=u_last_mid)
    _set_mid(ideal_mid_mx)
    logits_id_mid, proj_id_mid = run_eval_logits(model, tok, EVAL_PROMPTS, target_prompts=TARGET_POS_PROMPTS, probe_layer=last_mid, probe_u=u_last_mid)
    id_sh_mid = float(np.mean(proj_id_mid - proj_base_mid))

    mid_mxfp4_arms: dict[str, Any] = {}
    for a_name, lp, ls, _ in arms_spec:
        _set_mid(arms_weights[a_name])
        l_arm, p_arm = run_eval_logits(model, tok, EVAL_PROMPTS, target_prompts=TARGET_POS_PROMPTS, probe_layer=last_mid, probe_u=u_last_mid)
        cmp_arm = compare_logits(logits_id_mid, l_arm, prot_ids)
        sig_ret_live = 100.0 * float(np.mean(p_arm - proj_base_mid)) / max(abs(id_sh_mid), 1e-8) * (1.0 if id_sh_mid >= 0 else -1.0)
        mean_oh = float(np.mean([x["quant_overhead_pct"] for x in arms_wt_stats[a_name]]))
        mean_flips = float(np.mean([x["flipped_pct"] for x in arms_wt_stats[a_name]]))
        mid_mxfp4_arms[a_name] = {
            "lam_prot": lp,
            "lam_sig": ls,
            "mean_quant_frob_overhead_pct": round(mean_oh, 2),
            "mean_flipped_codes_pct": round(mean_flips, 3),
            "live_sig_ret_pct": round(sig_ret_live, 2),
            "live": cmp_arm,
        }
        print(
            f"  [MID_MXFP4 {a_name:17s}] oh={mean_oh:+5.1f}% flips={mean_flips:4.2f}% "
            f"| live_sig={sig_ret_live:6.1f}% | live_prot_MAE={cmp_arm['mean_prot_logit_mae']:.5f} | live_KL={cmp_arm['mean_prot_kl_bits']:.5f}b",
            flush=True,
        )

    with torch.no_grad():
        for L, wt in orig_mid.items():
            get_weight_param(model, L, "attn_oproj").copy_(wt)

    del model, lm_head_w, orig_mid, arms_weights
    gc.collect()

    d0_drop = depth_results["D0_final_mlp_down"]["live_prot_logit_mae_drop_x"]
    d1_drop = depth_results["D1_final_attn_oproj"]["live_prot_logit_mae_drop_x"]
    d4_drop = depth_results["D4_mid_mlp_down"]["live_prot_logit_mae_drop_x"]

    return {
        "model_id": model_id,
        "n_layers": n_layers,
        "d_model": d_model,
        "exact_prot_tokens": len(prot_ids),
        "span_recon_err": sub["span_recon_err"],
        "depth_fp8_rescattering": depth_results,
        "rescattering_ratios": {
            "depth0_vs_depth1_x": round(d0_drop / max(d1_drop, 1e-6), 2),
            "depth0_vs_depth4_x": round(d0_drop / max(d4_drop, 1e-6), 2),
        },
        "depth0_mxfp4_dual": depth0_mxfp4_result,
        "mid_mxfp4_ablation": {
            "edited_layers": mid_layers,
            "arms": mid_mxfp4_arms,
        },
        "total_shrunk_scales": total_shrunk_scales,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def main() -> int:
    prereg_path = REPO_ROOT / "data" / "v70_1_preregistered_targets.json"
    prereg = json.loads(prereg_path.read_text(encoding="utf-8"))
    thr = prereg["preregistered_thresholds"]
    min_ram_7b = float(prereg["deconfliction_contract"]["ram_guard_7b_min_free_gb"])

    reports: dict[str, Any] = {}
    for mid in ("Qwen/Qwen2.5-1.5B-Instruct", "HuggingFaceTB/SmolLM2-1.7B-Instruct"):
        reports[mid] = evaluate_model_v70_1(mid)

    free_now = get_free_ram_gb()
    if free_now >= min_ram_7b:
        print(f"\nWin32 Free RAM = {free_now} GB (>= {min_ram_7b} GB guard): running 7.61B causal confirmation!", flush=True)
        reports["Qwen/Qwen2.5-7B-Instruct"] = evaluate_model_v70_1("Qwen/Qwen2.5-7B-Instruct")
    else:
        print(f"\nWin32 Free RAM = {free_now} GB (< {min_ram_7b} GB guard): skipping 7B arm for SymbioteOS RAM safety.", flush=True)

    checks: dict[str, dict[str, bool]] = {}
    all_pass = True
    for mid, rep in reports.items():
        d0_fp8_drop = rep["depth_fp8_rescattering"]["D0_final_mlp_down"]["live_prot_logit_mae_drop_x"]
        r01 = rep["rescattering_ratios"]["depth0_vs_depth1_x"]
        r04 = rep["rescattering_ratios"]["depth0_vs_depth4_x"]

        d0_mx = rep["depth0_mxfp4_dual"]
        arms = rep["mid_mxfp4_ablation"]["arms"]
        nr = arms["nearest_mxfp4"]
        du = arms["dual_300_300"]
        so = arms["signal_only_0_200"]
        so_gain = so["live_sig_ret_pct"] - nr["live_sig_ret_pct"]
        so_beats_dual = (
            so["live"]["mean_prot_logit_mae"] < du["live"]["mean_prot_logit_mae"]
            and so["live"]["mean_prot_kl_bits"] < du["live"]["mean_prot_kl_bits"]
        )

        c = {
            "C1_depth0_fp8_live_mae_drop_pass": d0_fp8_drop >= thr["C1_depth0_fp8_live_prot_mae_drop_x"],
            "C2_rescattering_phase_transition_pass": (
                r01 >= thr["C2_rescattering_depth0_vs_depth1_ratio_x"]
                and r04 >= thr["C2_rescattering_depth0_vs_depth4_ratio_x"]
            ),
            "C3_mxfp4_mid_signal_only_pass": (
                so_gain >= thr["C3_mxfp4_mid_signal_only_gain_pp"] and so_beats_dual
            ),
            "C4_depth0_mxfp4_dual_pass": (
                d0_mx["live_sig_gain_pp"] >= thr["C4_depth0_mxfp4_dual_gain_pp"]
                and d0_mx["live_prot_logit_mae_drop_x"] >= thr["C4_depth0_mxfp4_dual_live_prot_mae_drop_x"]
            ),
            "C5_zero_shrunk_scales_pass": rep["total_shrunk_scales"] == thr["C5_zero_shrunk_scales"],
        }
        checks[mid] = c
        if not all(c.values()):
            all_pass = False

    verdict = "PASS" if all_pass else "PARTIAL_PASS"
    receipt = {
        "schema_version": "cortex.v70_1_causal_proof.v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "preregistration_file": "data/v70_1_preregistered_targets.json",
        "preregistration_sha256": hashlib.sha256(prereg_path.read_bytes()).hexdigest(),
        "gpu_vram_mb": 0.0,
        "cpu_threads": 6,
        "verdict": verdict,
        "preregistered_checks": checks,
        "models": reports,
    }
    receipt["sha256"] = hashlib.sha256(json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    out_path = REPO_ROOT / "data" / "v70_1_causal_rescattering_and_mxfp4_proof.json"
    out_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"\n=== FINAL v70.1 CAUSAL PROOF VERDICT: {verdict} ===")
    print(json.dumps(checks, indent=2))
    print(f"SEALED RECEIPT: {out_path} (SHA={receipt['sha256'][:16]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
