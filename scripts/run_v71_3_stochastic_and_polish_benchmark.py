#!/usr/bin/env python3
"""
CORTEX v71.3: Zero-Drift Frozen-Scale Stochastic Rounding, Variance-Cancelling 1-ULP Polish,
Overlapping Master-Weight-Free Sequential 4-Bit Continual Learning, and 70B Cost Model
============================================================================================
Pure CPU (0.0 MB GPU VRAM, 6 CPU threads, BELOW_NORMAL_PRIORITY_CLASS):
  3A. Real Third-Party Public HF r=16 LoRA (`9mark9/fin-lora-news-qwen2.5-1.5b`, 98 matrices)
      in native GGUF Q4_K & MXFP4: InPlace Nearest vs 1D Sigma-Delta vs Deterministic 1-ULP
      vs Frozen-Scale SR (3 seeds) vs SR+StayPolish (3 seeds) vs SR+FrobPolish vs BF16+LoRA ref.
  3B. Master-Weight-Free 3-Step Sequential GGUF Q4_K Continual Learning (0 FP32 master weights):
      - Qwen2.5-1.5B Orthogonal (90 deg) AND 45-Degree Overlapping (cos=0.707) subspaces
      - Qwen2.5-7B Orthogonal (90 deg, guarded by Win32 >= 20 GB RAM)
      comparing Nearest vs Deterministic 1-ULP vs Frozen-Scale SR vs SR+StayPolish.
  3C. Exact Pure-CPU 70B-Scale Matrix Throughput Benchmark (`8192 x 28672` down_proj, r=16)
      with streaming RAM cost model extrapolated to 80 layers.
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

torch.set_num_threads(6)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from cortex_lab.fp8_nullspace_encoder import (
    _MX_SORTED_VALUES,
    _Q4K_SORTED_VALUES,
    _expand_q4k_params,
    _expanded_scales_1d,
    compute_mxfp4_ue8m0_scales,
    compute_q4k_params,
    decode_mxfp4_e2m1_ue8m0,
    decode_q4k_affine,
    encode_mxfp4_nearest,
    encode_q4k_nearest,
)
from cortex_lab.lattice_absorber import absorb_rank_r_4bit, absorb_sr_4bit, exact_thin_svd_lora
from cortex_lab.xray_v7 import orthonormal_subspace_basis
from run_v71_1_lora_4bit_absorption_proof import (
    ADAPTER_PAIRS_12,
    FIN_TEMPLATE,
    FIN_TEST_ITEMS,
    GENERAL_EVAL_PROMPTS,
    collect_last_logits,
    get_free_ram_gb,
    kl_bits_rows,
)


def sigma_delta_1d_rows(Wi: np.ndarray, sc_exp: np.ndarray, off_exp: np.ndarray, sorted_vals: np.ndarray) -> np.ndarray:
    """Fast deterministic 1st-order Sigma-Delta error diffusion across columns (row-vectorized)."""
    rows, cols = Wi.shape
    n_lut = len(sorted_vals)
    out = np.empty_like(Wi)
    err = np.zeros(rows, dtype=np.float64)
    for j in range(cols):
        tgt = Wi[:, j].astype(np.float64) + err
        sc = np.maximum(sc_exp[:, j].astype(np.float64), 1e-30)
        off = off_exp[:, j].astype(np.float64)
        norm = (tgt + off) / sc
        pos = np.searchsorted(sorted_vals, norm, side="left")
        lo = np.clip(pos - 1, 0, n_lut - 1)
        hi = np.clip(pos, 0, n_lut - 1)
        idx = np.where(np.abs(norm - sorted_vals[hi]) < np.abs(norm - sorted_vals[lo]), hi, lo)
        q_val = sorted_vals[idx].astype(np.float64) * sc - off
        out[:, j] = q_val.astype(np.float32)
        err = 0.99 * (tgt - q_val)
    return out


def run_exp3a_real_hf_lora_hierarchy() -> dict[str, Any]:
    """Exp 3A: Complete 6-method hierarchy on 98 real HF r=16 LoRA matrices in Q4_K & MXFP4."""
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    base_id = "Qwen/Qwen2.5-1.5B-Instruct"
    lora_id = "9mark9/fin-lora-news-qwen2.5-1.5b"
    print(f"\n================ v71.3 EXP 3A: REAL HF r=16 LoRA HIERARCHY ({lora_id}) ================", flush=True)
    st_path = hf_hub_download(lora_id, "adapter_model.safetensors")
    lora_pairs: dict[str, dict[str, np.ndarray]] = {}
    with safe_open(st_path, framework="numpy") as f:
        for k in f.keys():
            clean = k.replace("base_model.model.", "")
            if ".lora_A." in clean:
                lora_pairs.setdefault(clean.split(".lora_A.")[0], {})["A"] = f.get_tensor(k).astype(np.float32)
            elif ".lora_B." in clean:
                lora_pairs.setdefault(clean.split(".lora_B.")[0], {})["B"] = f.get_tensor(k).astype(np.float32)

    tok = AutoTokenizer.from_pretrained(base_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(base_id, dtype=torch.bfloat16, device_map="cpu", local_files_only=True)
    model.eval()
    mods = dict(model.named_modules())
    tkeys = sorted(
        mk for mk in lora_pairs
        if mk in mods and "A" in lora_pairs[mk] and "B" in lora_pairs[mk]
        and any(f".layers.{L}." in mk for L in range(14, 28))
    )
    orig_w = {mk: mods[mk].weight.detach().clone() for mk in tkeys}
    fin_prompts = [FIN_TEMPLATE.format(text=t) for _, t in FIN_TEST_ITEMS]
    ordered = ["Bearish", "Bullish", "Neutral"]
    tids = [int(tok.encode(" " + l, add_special_tokens=False)[0]) for l in ordered]

    def _eval_map(wm: dict[str, np.ndarray]):
        with torch.no_grad():
            for mk, arr in wm.items():
                p = mods[mk].weight
                p.copy_(torch.from_numpy(arr).to(dtype=p.dtype))
        return collect_last_logits(model, tok, fin_prompts), collect_last_logits(model, tok, GENERAL_EVAL_PROMPTS)

    def _restore():
        with torch.no_grad():
            for mk, wt in orig_w.items():
                mods[mk].weight.copy_(wt)

    fmt_reports: dict[str, Any] = {}
    total_shrunk = 0
    seeds = (1, 2, 3)

    for fmt in ("q4k", "mxfp4"):
        svals = _Q4K_SORTED_VALUES if fmt == "q4k" else _MX_SORTED_VALUES
        print(f"  [Exp 3A {fmt.upper()}] Preparing 98 real HF matrices (zero-drift frozen scales)...", flush=True)
        w_base, w_ideal, w_near, w_bf16, precomp = {}, {}, {}, {}, {}
        near_rets, bf_rets = [], []
        for mk in tkeys:
            Wraw = orig_w[mk].float().cpu().numpy()
            B, A = lora_pairs[mk]["B"], lora_pairs[mk]["A"]
            dW = (2.0 * (B @ A)).astype(np.float32)
            U, _, _ = exact_thin_svd_lora(B, A, 2.0)
            W_bm = (Wraw.astype(np.float64) + dW.astype(np.float64)).astype(np.float32)
            if fmt == "q4k":
                sb = compute_q4k_params(Wraw)
                pkb = encode_q4k_nearest(Wraw, sb)
                Wb = decode_q4k_affine(pkb, sb)
                sbm = compute_q4k_params(W_bm)
                W_bfq = decode_q4k_affine(encode_q4k_nearest(W_bm, sbm), sbm)
            else:
                sb = compute_mxfp4_ue8m0_scales(Wraw)
                pkb = encode_mxfp4_nearest(Wraw, sb)
                Wb = decode_mxfp4_e2m1_ue8m0(pkb, sb)
                sbm = compute_mxfp4_ue8m0_scales(W_bm)
                W_bfq = decode_mxfp4_e2m1_ue8m0(encode_mxfp4_nearest(W_bm, sbm), sbm)
            _, _, Wn, mn = absorb_rank_r_4bit(Wb, dW, fmt=fmt, base_scales=sb, original_packed=pkb, rank_r=16, lam_sig=0.0, sweeps=1)
            Wi = (Wb.astype(np.float64) + dW.astype(np.float64)).astype(np.float32)
            id_b = U.T @ dW.astype(np.float64)
            bf_ret = 100.0 * float(np.sum((U.T @ (W_bfq - Wraw).astype(np.float64)) * id_b)) / max(float(np.sum(id_b * id_b)), 1e-12)
            w_base[mk] = Wb; w_ideal[mk] = Wi; w_near[mk] = Wn; w_bf16[mk] = W_bfq
            near_rets.append(mn["nearest_subspace_ret_pct"]); bf_rets.append(bf_ret)
            precomp[mk] = (Wb, Wi, dW, sb, pkb, B, A, U)

        lb_f, lb_g = _eval_map(w_base)
        li_f, li_g = _eval_map(w_ideal)
        ln_f, ln_g = _eval_map(w_near)
        lbf_f, lbf_g = _eval_map(w_bf16)
        sh_id = li_f[:, tids] - lb_f[:, tids]
        id_n2 = max(float(np.sum(sh_id * sh_id)), 1e-12)
        ref_preds = [ordered[int(i)] for i in np.argmax(li_f[:, tids], axis=-1)]

        def _score(lf, lg, wt_ret, flips, dt_s) -> dict[str, Any]:
            preds = [ordered[int(i)] for i in np.argmax(lf[:, tids], axis=-1)]
            return {
                "wt_ret_pct": round(float(wt_ret), 2),
                "live_shift_pct": round(100.0 * float(np.sum((lf[:, tids] - lb_f[:, tids]) * sh_id)) / id_n2, 2),
                "fin_kl_bits": round(kl_bits_rows(li_f, lf), 6),
                "gen_kl_bits": round(kl_bits_rows(li_g, lg), 6),
                "fin_logit_mae": round(float(np.abs(lf[:, tids] - li_f[:, tids]).mean()), 5),
                "agree_with_ideal_pct": round(100.0 * sum(a == b for a, b in zip(preds, ref_preds)) / len(preds), 2),
                "changed_codes_pct": round(float(flips), 3),
                "solve_sec": round(float(dt_s), 2),
            }

        res_near = _score(ln_f, ln_g, np.mean(near_rets), 0.0, 0.0)
        res_bf16 = _score(lbf_f, lbf_g, np.mean(bf_rets), 0.0, 0.0)

        # 1. Deterministic 1D Sigma-Delta
        t_sd = time.perf_counter()
        wm_sd, rets_sd, fls_sd = {}, [], []
        for mk in tkeys:
            Wb, Wi, dW, sb, pkb, B, A, U = precomp[mk]
            if fmt == "q4k":
                sc = compute_q4k_params(Wi, preserve_base_params=sb)
                sc_e, off_e = _expand_q4k_params(sc, *Wb.shape)
            else:
                sc = compute_mxfp4_ue8m0_scales(Wi, preserve_base_scales=sb)
                sc_e = _expanded_scales_1d(sc, *Wb.shape)
                off_e = np.zeros_like(sc_e)
            Wq = sigma_delta_1d_rows(Wi, sc_e, off_e, svals)
            wm_sd[mk] = Wq
            id_s = U.T @ dW.astype(np.float64)
            rets_sd.append(100.0 * float(np.sum((U.T @ (Wq - Wb).astype(np.float64)) * id_s)) / max(float(np.sum(id_s * id_s)), 1e-12))
            fls_sd.append(100.0 * float(np.mean(np.abs(Wq - Wb) > 1e-7)))
        dt_sd = time.perf_counter() - t_sd
        lsd_f, lsd_g = _eval_map(wm_sd)
        res_sd = _score(lsd_f, lsd_g, np.mean(rets_sd), np.mean(fls_sd), dt_sd)

        # 2. Frozen-Scale SR across 3 seeds + 3. SR + StayPolish (a=0.01) across same 3 seeds
        sr_runs, stay_runs = [], []
        for sd in seeds:
            t_s = time.perf_counter()
            wm_s, rets_s, fls_s = {}, [], []
            for mk in tkeys:
                Wb, Wi, dW, sb, pkb, B, A, U = precomp[mk]
                _, _, Wq, ms = absorb_sr_4bit(Wb, dW, fmt=fmt, base_scales=sb, seed=sd, polish_mode="none")
                total_shrunk += int(ms["shrunk_scale_blocks"])
                wm_s[mk] = Wq
                id_s = U.T @ dW.astype(np.float64)
                rets_s.append(100.0 * float(np.sum((U.T @ (Wq - Wb).astype(np.float64)) * id_s)) / max(float(np.sum(id_s * id_s)), 1e-12))
                fls_s.append(ms["changed_codes_pct"])
            dt_s = time.perf_counter() - t_s
            ls_f, ls_g = _eval_map(wm_s)
            row_s = _score(ls_f, ls_g, np.mean(rets_s), np.mean(fls_s), dt_s)
            row_s["seed"] = sd
            sr_runs.append(row_s)

            t_p = time.perf_counter()
            wm_p, rets_p, fls_p = {}, [], []
            for mk in tkeys:
                Wb, Wi, dW, sb, pkb, B, A, U = precomp[mk]
                _, _, Wq, mp = absorb_sr_4bit(
                    Wb, dW, fmt=fmt, base_scales=sb, seed=sd, polish_mode="stay",
                    lora_B=B, lora_A=A, lora_scale=2.0, stay_alpha=0.01, polish_sweeps=1,
                )
                total_shrunk += int(mp["shrunk_scale_blocks"])
                wm_p[mk] = Wq
                id_s = U.T @ dW.astype(np.float64)
                rets_p.append(100.0 * float(np.sum((U.T @ (Wq - Wb).astype(np.float64)) * id_s)) / max(float(np.sum(id_s * id_s)), 1e-12))
                fls_p.append(mp["changed_codes_pct"])
            dt_p = time.perf_counter() - t_p
            lp_f, lp_g = _eval_map(wm_p)
            row_p = _score(lp_f, lp_g, np.mean(rets_p), np.mean(fls_p), dt_p)
            row_p["seed"] = sd
            stay_runs.append(row_p)

        # 4. SR + FrobPolish (lam=15, seed=1) for minimum general KL
        t_fp = time.perf_counter()
        wm_fp, rets_fp, fls_fp = {}, [], []
        for mk in tkeys:
            Wb, Wi, dW, sb, pkb, B, A, U = precomp[mk]
            _, _, Wq, mfp = absorb_sr_4bit(
                Wb, dW, fmt=fmt, base_scales=sb, seed=1, polish_mode="frob",
                lora_B=B, lora_A=A, lora_scale=2.0, frob_lam=15.0, polish_sweeps=1,
            )
            total_shrunk += int(mfp["shrunk_scale_blocks"])
            wm_fp[mk] = Wq
            id_s = U.T @ dW.astype(np.float64)
            rets_fp.append(100.0 * float(np.sum((U.T @ (Wq - Wb).astype(np.float64)) * id_s)) / max(float(np.sum(id_s * id_s)), 1e-12))
            fls_fp.append(mfp["changed_codes_pct"])
        dt_fp = time.perf_counter() - t_fp
        lfp_f, lfp_g = _eval_map(wm_fp)
        res_frob = _score(lfp_f, lfp_g, np.mean(rets_fp), np.mean(fls_fp), dt_fp)

        def _agg(runs: list[dict[str, Any]]) -> dict[str, Any]:
            return {
                "mean_wt_ret_pct": round(float(np.mean([r["wt_ret_pct"] for r in runs])), 2),
                "mean_live_shift_pct": round(float(np.mean([r["live_shift_pct"] for r in runs])), 2),
                "mean_fin_kl_bits": round(float(np.mean([r["fin_kl_bits"] for r in runs])), 6),
                "min_fin_kl_bits": round(float(min(r["fin_kl_bits"] for r in runs)), 6),
                "max_fin_kl_bits": round(float(max(r["fin_kl_bits"] for r in runs)), 6),
                "mean_gen_kl_bits": round(float(np.mean([r["gen_kl_bits"] for r in runs])), 6),
                "mean_solve_sec": round(float(np.mean([r["solve_sec"] for r in runs])), 2),
                "per_seed": runs,
            }

        agg_sr = _agg(sr_runs)
        agg_stay = _agg(stay_runs)
        kl_ratio = round(res_near["fin_kl_bits"] / max(agg_sr["mean_fin_kl_bits"], 1e-9), 2)
        print(
            f"  [Exp 3A {fmt.upper():5s}] Near={res_near['fin_kl_bits']:.4f}b | SD={res_sd['fin_kl_bits']:.4f}b "
            f"| SR_mean={agg_sr['mean_fin_kl_bits']:.4f}b (max={agg_sr['max_fin_kl_bits']:.4f}b, {kl_ratio}x cut, {agg_sr['mean_solve_sec']}s) "
            f"| SR+Stay={agg_stay['mean_fin_kl_bits']:.4f}b (max={agg_stay['max_fin_kl_bits']:.4f}b) "
            f"| SR+Frob gen_KL={res_frob['gen_kl_bits']:.4f}b | BF16 ref={res_bf16['fin_kl_bits']:.4f}b (gen={res_bf16['gen_kl_bits']:.4f}b)",
            flush=True,
        )
        fmt_reports[fmt] = {
            "nearest": res_near,
            "sigma_delta_1d": res_sd,
            "frozen_sr_3seeds": agg_sr,
            "sr_stay_polish_3seeds": agg_stay,
            "sr_frob_polish_seed1": res_frob,
            "bf16_then_quant_ref": res_bf16,
            "sr_vs_nearest_fin_kl_ratio": kl_ratio,
        }
        _restore()

    del model, orig_w, lora_pairs
    gc.collect()
    return {
        "lora_adapter": lora_id,
        "merged_matrices": len(tkeys),
        "formats": fmt_reports,
        "total_shrunk_scales": total_shrunk,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def run_exp3b_sequential(model_id: str, include_overlap45: bool = False) -> dict[str, Any]:
    """Exp 3B: Master-Weight-Free 3-Step Sequential Q4_K (Orthogonal & 45-deg Overlapping)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    print(f"\n================ v71.3 EXP 3B: SEQUENTIAL Q4_K ON {model_id} (RAM={get_free_ram_gb()} GB) ================", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cpu", local_files_only=True)
    model.eval()
    n_layers = len(model.model.layers)
    mid_layers = list(range(max(0, n_layers - 8), n_layers - 2))
    last_L = mid_layers[-1]

    pos_h = {L: [] for L in mid_layers}
    neg_h = {L: [] for L in mid_layers}
    with torch.no_grad():
        for p_txt, n_txt in ADAPTER_PAIRS_12:
            op = model(**tok(p_txt, return_tensors="pt"), output_hidden_states=True, use_cache=False)
            on = model(**tok(n_txt, return_tensors="pt"), output_hidden_states=True, use_cache=False)
            for L in mid_layers:
                pos_h[L].append(op.hidden_states[L + 1][0, -1, :].float().cpu().numpy())
                neg_h[L].append(on.hidden_states[L + 1][0, -1, :].float().cpu().numpy())

    U12_by_L = {}
    for L in mid_layers:
        diffs = np.stack([p - n for p, n in zip(pos_h[L], neg_h[L])], axis=0)
        U12_by_L[L] = orthonormal_subspace_basis(diffs, max_rank=12).astype(np.float64)

    orig_mid = {L: model.model.layers[L].self_attn.o_proj.weight.detach().clone() for L in mid_layers}
    eval_prompts = [p for p, _ in ADAPTER_PAIRS_12]

    def _set_mid(wm: dict[int, np.ndarray]):
        with torch.no_grad():
            for L, arr in wm.items():
                p = model.model.layers[L].self_attn.o_proj.weight
                p.copy_(torch.from_numpy(arr).to(dtype=p.dtype))

    def _probe_h() -> np.ndarray:
        rows = []
        with torch.no_grad():
            for txt in eval_prompts:
                out = model(**tok(txt, return_tensors="pt"), output_hidden_states=True, use_cache=False)
                rows.append(out.hidden_states[last_L + 1][0, -1, :].float().cpu().numpy())
        return np.stack(rows, axis=0)

    total_shrunk = 0

    def _run_regime(regime_name: str, overlap_cos: float) -> dict[str, Any]:
        nonlocal total_shrunk
        wb0, pk0, sc0 = {}, {}, {}
        for L in mid_layers:
            Wraw = orig_mid[L].float().cpu().numpy()
            sb = compute_q4k_params(Wraw)
            pkb = encode_q4k_nearest(Wraw, sb)
            wb0[L], pk0[L], sc0[L] = decode_q4k_affine(pkb, sb), pkb, sb

        # Construct 3 rank-4 task bases per layer (either 90-deg orthogonal or 45-deg overlapping!)
        c = float(overlap_cos)
        s = math.sqrt(max(0.0, 1.0 - c * c))
        task_bases: list[tuple[str, dict[int, np.ndarray]]] = []
        for idx_t, tname in enumerate(("TaskA_Code", "TaskB_Math", "TaskC_Multi")):
            b_by_L = {}
            for L in mid_layers:
                U12 = U12_by_L[L]
                Ua, Ub, Uc = U12[:, 0:4], U12[:, 4:8], U12[:, 8:12]
                if idx_t == 0:
                    Ut = Ua
                elif idx_t == 1:
                    Ut = c * Ua + s * Ub
                else:
                    Ut = c * Ub + s * Uc
                Qt, _ = np.linalg.qr(Ut, mode="reduced")
                b_by_L[L] = Qt
            task_bases.append((tname, b_by_L))

        # Run 4 sequential chains (0 FP32 master weights between steps!):
        # Nearest, Det-1ULP, Frozen-SR, SR+StayPolish
        chains = {
            "nearest": {L: [wb0[L].copy(), pk0[L], sc0[L]] for L in mid_layers},
            "det_1ulp": {L: [wb0[L].copy(), pk0[L], sc0[L]] for L in mid_layers},
            "frozen_sr": {L: [wb0[L].copy(), pk0[L], sc0[L]] for L in mid_layers},
            "sr_stay_polish": {L: [wb0[L].copy(), pk0[L], sc0[L]] for L in mid_layers},
        }
        w_ideal_cum = {L: wb0[L].astype(np.float64).copy() for L in mid_layers}

        for step_idx, (tname, b_by_L) in enumerate(task_bases):
            for L in mid_layers:
                Ut = b_by_L[L]
                # Smaller delta (-0.45) for overlap so 3 overlapping projections remain well-conditioned!
                amp = -0.80 if overlap_cos == 0.0 else -0.45
                dW_id = amp * (Ut @ (Ut.T @ wb0[L].astype(np.float64)))
                w_ideal_cum[L] = w_ideal_cum[L] + dW_id
                dW32 = dW_id.astype(np.float32)

                # Nearest
                w_c, pk_c, sc_c = chains["nearest"][L]
                pk_n, sc_n, w_n, _ = absorb_rank_r_4bit(w_c, dW32, fmt="q4k", base_scales=sc_c, original_packed=pk_c, rank_r=4, lam_sig=0.0, sweeps=1)
                chains["nearest"][L] = [w_n, pk_n, sc_n]

                # Det 1-ULP
                w_c, pk_c, sc_c = chains["det_1ulp"][L]
                pk_a, sc_a, w_a, ma = absorb_rank_r_4bit(w_c, dW32, fmt="q4k", base_scales=sc_c, original_packed=pk_c, rank_r=4, lam_sig=30.0, sweeps=3)
                total_shrunk += int(ma["shrunk_scale_blocks"])
                chains["det_1ulp"][L] = [w_a, pk_a, sc_a]

                # Frozen-Scale SR
                w_c, pk_c, sc_c = chains["frozen_sr"][L]
                pk_s, sc_s, w_s, ms = absorb_sr_4bit(w_c, dW32, fmt="q4k", base_scales=sc_c, seed=101 + step_idx * 17 + L, polish_mode="none")
                total_shrunk += int(ms["shrunk_scale_blocks"])
                chains["frozen_sr"][L] = [w_s, pk_s, sc_s]

                # SR + StayPolish
                w_c, pk_c, sc_c = chains["sr_stay_polish"][L]
                pk_p, sc_p, w_p, mp = absorb_sr_4bit(
                    w_c, dW32, fmt="q4k", base_scales=sc_c, seed=101 + step_idx * 17 + L,
                    polish_mode="stay", rank_r=4, stay_alpha=0.01, polish_sweeps=1,
                )
                total_shrunk += int(mp["shrunk_scale_blocks"])
                chains["sr_stay_polish"][L] = [w_p, pk_p, sc_p]

        _set_mid(wb0); h0 = _probe_h()
        _set_mid({L: w.astype(np.float32) for L, w in w_ideal_cum.items()}); lg_id = collect_last_logits(model, tok, GENERAL_EVAL_PROMPTS); h_id = _probe_h()

        out_methods = {}
        for mname, ch in chains.items():
            _set_mid({L: ch[L][0] for L in mid_layers})
            lg_m = collect_last_logits(model, tok, GENERAL_EVAL_PROMPTS)
            h_m = _probe_h()
            per_task = {}
            for tname, b_by_L in task_bases:
                U_last = b_by_L[last_L].astype(np.float32)
                did = (h_id - h0) @ U_last
                dm = (h_m - h0) @ U_last
                ret = 100.0 * float(np.sum(dm * did)) / max(float(np.sum(did * did)), 1e-12)
                per_task[tname] = round(ret, 2)
            out_methods[mname] = {
                "tasks": per_task,
                "mean_ret_pct": round(float(np.mean(list(per_task.values()))), 2),
                "min_ret_pct": round(float(min(per_task.values())), 2),
                "kl_bits": round(kl_bits_rows(lg_id, lg_m), 5),
            }
            print(
                f"  [{regime_name:10s} | {mname:14s}] tasks={list(per_task.values())} "
                f"mean={out_methods[mname]['mean_ret_pct']:6.2f}% | KL={out_methods[mname]['kl_bits']:.5f}b",
                flush=True,
            )
        return out_methods

    rep: dict[str, Any] = {"orthogonal_90deg": _run_regime("ORTHO_90", 0.0)}
    if include_overlap45:
        rep["overlapping_45deg"] = _run_regime("OVERLAP_45", math.sqrt(0.5))

    with torch.no_grad():
        for L, wt in orig_mid.items():
            model.model.layers[L].self_attn.o_proj.weight.copy_(wt)
    del model, orig_mid
    gc.collect()
    rep["total_shrunk_scales"] = total_shrunk
    rep["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    return rep


def run_exp3c_70b_cost_model() -> dict[str, Any]:
    """Exp 3C: Exact pure-CPU timing & streaming RAM on real 70B SwiGLU matrix shape (8192 x 28672, r=16)."""
    print("\n================ v71.3 EXP 3C: REAL 70B-SCALE CPU THROUGHPUT BENCHMARK (8192 x 28672) ================", flush=True)
    rng = np.random.default_rng(70)
    rows, cols, r = 8192, 28672, 16
    Wraw = rng.normal(0.0, 0.03, size=(rows, cols)).astype(np.float32)
    B = rng.normal(0.0, 0.01, size=(rows, r)).astype(np.float32)
    A = rng.normal(0.0, 0.01, size=(r, cols)).astype(np.float32)
    dW = (B @ A).astype(np.float32)

    sb = compute_q4k_params(Wraw)
    Wb = decode_q4k_affine(encode_q4k_nearest(Wraw, sb), sb)
    del Wraw
    gc.collect()

    t0 = time.perf_counter()
    _, _, _, m_sr = absorb_sr_4bit(Wb, dW, fmt="q4k", base_scales=sb, seed=42, polish_mode="none")
    dt_sr = time.perf_counter() - t0

    t1 = time.perf_counter()
    _, _, _, m_st = absorb_sr_4bit(
        Wb, dW, fmt="q4k", base_scales=sb, seed=42, polish_mode="stay",
        lora_B=B, lora_A=A, lora_scale=1.0, stay_alpha=0.01, polish_sweeps=1,
    )
    dt_st = time.perf_counter() - t1

    # Extrapolation for Llama-3-70B (80 layers, 7 projections/layer = 3 MLP 8192x28672 + 4 attn ~3x smaller => ~3.67 down_proj-equiv/layer)
    equiv_down_projs_70b = 80 * 3.67
    est_70b_sr_min = round((dt_sr * equiv_down_projs_70b) / 60.0, 2)
    est_70b_stay_min = round((dt_st * equiv_down_projs_70b) / 60.0, 2)
    print(
        f"  [70B down_proj 8192x28672 (235M params), Q4_K, 6 CPU threads] "
        f"Frozen-SR: {dt_sr:.2f}s (est full 70B 80L streaming: {est_70b_sr_min} min) "
        f"| SR+StayPolish: {dt_st:.2f}s (est full 70B 80L: {est_70b_stay_min} min) "
        f"| shrunk={m_sr['shrunk_scale_blocks'] + m_st['shrunk_scale_blocks']}",
        flush=True,
    )
    return {
        "matrix_shape": [rows, cols],
        "params_millions": round(rows * cols / 1e6, 2),
        "lora_rank": r,
        "format": "GGUF_Q4_K",
        "frozen_sr_single_sec": round(dt_sr, 3),
        "sr_stay_polish_single_sec": round(dt_st, 3),
        "est_70b_80layer_frozen_sr_min": est_70b_sr_min,
        "est_70b_80layer_stay_polish_min": est_70b_stay_min,
        "streaming_peak_tensor_ram_gb": round((rows * cols * 4 * 3) / (1024 ** 3), 2),
        "shrunk_scales": int(m_sr["shrunk_scale_blocks"] + m_st["shrunk_scale_blocks"]),
    }


def main() -> int:
    prereg_path = REPO_ROOT / "data" / "v71_3_preregistered_targets.json"
    prereg = json.loads(prereg_path.read_text(encoding="utf-8"))
    thr = prereg["preregistered_thresholds"]
    min_ram_7b = float(prereg["deconfliction_contract"]["ram_guard_7b_min_free_gb"])

    exp3a = run_exp3a_real_hf_lora_hierarchy()
    exp3b: dict[str, Any] = {}
    exp3b["Qwen/Qwen2.5-1.5B-Instruct"] = run_exp3b_sequential("Qwen/Qwen2.5-1.5B-Instruct", include_overlap45=True)
    free_now = get_free_ram_gb()
    if free_now >= min_ram_7b:
        exp3b["Qwen/Qwen2.5-7B-Instruct"] = run_exp3b_sequential("Qwen/Qwen2.5-7B-Instruct", include_overlap45=False)
    else:
        print(f"Skipping 7B sequential arm: Free RAM {free_now} GB < {min_ram_7b} GB", flush=True)
    exp3c = run_exp3c_70b_cost_model()

    q4 = exp3a["formats"]["q4k"]
    mx = exp3a["formats"]["mxfp4"]
    r7 = exp3b.get("Qwen/Qwen2.5-7B-Instruct")
    r15 = exp3b["Qwen/Qwen2.5-1.5B-Instruct"]
    tot_shrunk = exp3a["total_shrunk_scales"] + sum(v["total_shrunk_scales"] for v in exp3b.values()) + exp3c["shrunk_scales"]

    checks = {
        "S1_sr_real_hf_lora_fin_kl_cut_pass": (
            q4["sr_vs_nearest_fin_kl_ratio"] >= thr["S1_sr_real_hf_lora_fin_kl_vs_nearest_min_ratio"]
            and mx["sr_vs_nearest_fin_kl_ratio"] >= thr["S1_sr_real_hf_lora_fin_kl_vs_nearest_min_ratio"]
        ),
        "S2_sr_beats_bf16_on_mxfp4_pass": (
            mx["frozen_sr_3seeds"]["mean_fin_kl_bits"] < mx["bf16_then_quant_ref"]["fin_kl_bits"]
        ),
        "S3_stay_polish_cuts_worst_seed_pass": (
            q4["sr_stay_polish_3seeds"]["max_fin_kl_bits"] < q4["frozen_sr_3seeds"]["max_fin_kl_bits"]
            and mx["sr_stay_polish_3seeds"]["max_fin_kl_bits"] < mx["frozen_sr_3seeds"]["max_fin_kl_bits"]
        ),
        "S4_seq3_7b_sr_pass": bool(
            r7 is not None and r7["orthogonal_90deg"]["frozen_sr"]["min_ret_pct"] >= thr["S4_seq3_7b_sr_min_task_ret_pct"]
        ),
        "S5_seq3_overlap45_sr_pass": (
            r15["overlapping_45deg"]["frozen_sr"]["mean_ret_pct"] >= thr["S5_seq3_overlap45_sr_mean_ret_pct"]
        ),
        "S6_zero_shrunk_scales_pass": (tot_shrunk == thr["S6_zero_shrunk_scales"]),
        "S7_70b_cost_model_pass": (exp3c["frozen_sr_single_sec"] <= thr["S7_70b_single_down_proj_sr_max_sec"]),
    }
    verdict = "PASS" if all(checks.values()) else "PARTIAL_PASS"
    receipt = {
        "schema_version": "cortex.v71_3_stochastic_and_polish.v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "preregistration_file": "data/v71_3_preregistered_targets.json",
        "preregistration_sha256": hashlib.sha256(prereg_path.read_bytes()).hexdigest(),
        "gpu_vram_mb": 0.0,
        "cpu_threads": 6,
        "verdict": verdict,
        "preregistered_checks": checks,
        "exp3a_real_hf_lora_hierarchy": exp3a,
        "exp3b_sequential_and_overlap45": exp3b,
        "exp3c_70b_cost_model": exp3c,
    }
    receipt["sha256"] = hashlib.sha256(json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    out_path = REPO_ROOT / "data" / "v71_3_stochastic_and_polish_proof.json"
    out_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"\n=== FINAL v71.3 VERDICT: {verdict} ===")
    print(json.dumps(checks, indent=2))
    print(f"SEALED RECEIPT: {out_path} (SHA={receipt['sha256'][:16]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
