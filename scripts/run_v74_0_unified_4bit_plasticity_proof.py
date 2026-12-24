#!/usr/bin/env python3
"""
CORTEX Paper XVI (v74.0) Sealed Bare-Metal Proof:
The Unified Scale-Invariant Law of 4-Bit Neural Plasticity
==========================================================
Pure CPU (0.0 MB GPU VRAM, 6 threads, BELOW_NORMAL priority). Zero local private paths.
Reproducible directly from this repository using only public Hugging Face checkpoints:
  - bartowski/Qwen2.5-1.5B-Instruct-GGUF (Qwen2.5-1.5B-Instruct-Q4_K_M.gguf)
  - Qwen/Qwen2.5-1.5B-Instruct
  - 9mark9/fin-lora-news-qwen2.5-1.5b

Explicit external attributions:
  - Blackfrost AI (`Blackfrost-AI/Ablagent v0.2.0`, Apache-2.0): Tikhonov-damped
    Curvature-Weighted DWM (`H_lambda`, `norm_restore="none"`, `Q_prot`), `mse_opt`
    preserve-or-grow scale gating, and signed-zero (`+0.0`/`-0.0`) preservation.

Evaluates all 4 preregistered targets locked in `data/v74_0_preregistered_targets.json`
(standalone pre-execution commit 1c35277fe3a27b26299950448f1061f7e86c54fe):
  - U1: Eigenvalue-weighted H_b^{1/2} bilat-auto vs flat bilateral & SR on 14 real Q4_K DWM
  - U2: Scale-invariant bilat-auto across ALL 98 real Q4_K_M matrices (7 projections, Thin-SVD H_b)
  - U3: Zero-U Balanced Martingale CubeSR on 14 real Q4_K o_proj + 9mark9 r=16 LoRA
  - U4: T = 1..40 (160 directions!) persistent 4-bit Q4_K continual capacity jump (0 FP32 master)
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
import pathlib
import subprocess
import sys
import time
from typing import Any

os.environ["HIP_VISIBLE_DEVICES"] = "-1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["ROCR_VISIBLE_DEVICES"] = "-1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

if os.name == "nt":
    try:
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
    except Exception:
        pass

import numpy as np
import torch

torch.set_num_threads(6)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from cortex_lab.curvature_4bit import (
    DEFAULT_CAL_PROMPTS_20,
    curvature_weighted_dwm_lowrank_fp64,
    extract_hessian_bank_from_activations,
    orth_basis_fp64,
)
from cortex_lab.gguf_inplace_merger import (
    _load_peft_lora_adapter,
    merge_delta_into_ggml_bytes,
)
from cortex_lab.gguf_xray import (
    _unpack_k4_scales_mins,
    dequantize_ggml_blocks,
    hf_to_gguf_name,
    open_gguf_index,
)
from run_v71_1_lora_4bit_absorption_proof import (
    FIN_TEMPLATE,
    FIN_TEST_ITEMS,
    GENERAL_EVAL_PROMPTS,
    collect_last_logits,
    kl_bits_rows,
)
from run_v73_0_bilateral_curvature_lattice_proof import OOD_TAIL_8


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _curv_err_bank(w_map: dict[str, np.ndarray], w_ref: dict[str, np.ndarray], hb: dict[str, dict[str, Any]]) -> float:
    """Exact sqrt(sum_m tr(e_m H_{b,m} e_m^T)) evaluated on the captured top-64 H_b spectrum."""
    tot = 0.0
    for hm, w in w_map.items():
        e = w.astype(np.float64) - w_ref[hm].astype(np.float64)
        V = hb[hm]["V_hw"]
        mu = hb[hm]["evals"]
        tot += float(np.sum(((e @ V) ** 2) * mu[None, :]))
    return math.sqrt(max(tot, 0.0))


def main() -> int:
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    print("================ CORTEX PAPER XVI (v74.0) SEALED BARE-METAL PROOF ================", flush=True)
    prereg_p = REPO_ROOT / "data" / "v74_0_preregistered_targets.json"
    prereg_bytes = prereg_p.read_bytes()
    prereg_sha = hashlib.sha256(prereg_bytes).hexdigest()
    prereg = json.loads(prereg_bytes.decode("utf-8"))
    print(f"Preregistration SHA-256: {prereg_sha[:16]}... | HEAD={_git_head()[:12]}", flush=True)

    gguf_path = pathlib.Path(hf_hub_download("bartowski/Qwen2.5-1.5B-Instruct-GGUF", "Qwen2.5-1.5B-Instruct-Q4_K_M.gguf"))
    gidx = open_gguf_index(str(gguf_path))
    pairs, lora_scale, _ = _load_peft_lora_adapter("9mark9/fin-lora-news-qwen2.5-1.5b")

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct", dtype=torch.bfloat16, device_map="cpu")
    model.eval()
    mods = dict(model.named_modules())

    all_mods_98 = [
        f"model.layers.{L}.{s}"
        for L in range(14, 28)
        for s in (
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
        )
    ]
    oproj_mods = [f"model.layers.{L}.self_attn.o_proj" for L in range(14, 28)]

    raw_98, dims_98, tid_98, base_w_98, bf16_orig_98 = {}, {}, {}, {}, {}
    for hm in all_mods_98:
        gn = hf_to_gguf_name(hm + ".weight")
        ti = gidx.tensors[gn]
        raw_98[hm] = gidx.read_tensor_raw(gn)
        dims_98[hm] = tuple(ti.dims)
        tid_98[hm] = int(ti.type_id)
        base_w_98[hm] = dequantize_ggml_blocks(raw_98[hm], dims_98[hm], tid_98[hm])
        bf16_orig_98[hm] = mods[hm].weight.detach().clone()

    def _set_w(wm: dict[str, np.ndarray]) -> None:
        with torch.no_grad():
            for hm, a in wm.items():
                p = mods[hm].weight
                p.copy_(torch.from_numpy(a.astype(np.float32, copy=False)).to(dtype=p.dtype))

    def _restore_bf16() -> None:
        with torch.no_grad():
            for hm, t in bf16_orig_98.items():
                mods[hm].weight.copy_(t)

    # Set all 98 layers to exact Q4_K_M base weights and capture Thin-SVD Hessian bank across ALL 7 projections!
    _set_w(base_w_98)
    print("\n[Step 0] Capturing Thin-SVD benign H_b highway bank (top_k=64) across ALL 98 Q4_K_M layers...", flush=True)
    hook_groups: dict[str, list[str]] = {}
    for L in range(14, 28):
        pref = f"model.layers.{L}"
        hook_groups[f"{pref}.self_attn.q_proj"] = [f"{pref}.self_attn.q_proj", f"{pref}.self_attn.k_proj", f"{pref}.self_attn.v_proj"]
        hook_groups[f"{pref}.self_attn.o_proj"] = [f"{pref}.self_attn.o_proj"]
        hook_groups[f"{pref}.mlp.gate_proj"] = [f"{pref}.mlp.gate_proj", f"{pref}.mlp.up_proj"]
        hook_groups[f"{pref}.mlp.down_proj"] = [f"{pref}.mlp.down_proj"]

    bufs: dict[str, list[np.ndarray]] = {k: [] for k in hook_groups}
    handles = []
    for rep in hook_groups:
        def _mk(name: str):
            def _hk(_m, inp, _o):
                bufs[name].append(inp[0].detach().float().reshape(-1, inp[0].shape[-1]).cpu().numpy())
            return _hk
        handles.append(mods[rep].register_forward_hook(_mk(rep)))
    with torch.no_grad():
        for txt in DEFAULT_CAL_PROMPTS_20:
            model(**tok(txt, return_tensors="pt"), use_cache=False)
    for h in handles:
        h.remove()

    rep_acts = {rep: np.concatenate(chunks, axis=0) for rep, chunks in bufs.items()}
    rep_bank = extract_hessian_bank_from_activations(rep_acts, top_k=64)
    hb_98: dict[str, dict[str, Any]] = {}
    for rep, members in hook_groups.items():
        for m in members:
            hb_98[m] = rep_bank[rep]

    oproj_cap_pct = round(float(np.mean([hb_98[hm]["captured_energy_pct"] for hm in oproj_mods])), 2)
    all98_cap_pct = round(float(np.mean([hb_98[hm]["captured_energy_pct"] for hm in all_mods_98])), 2)
    print(f"  Captured exact Thin-SVD H_b (340 tok/layer) in {time.perf_counter()-t0:.1f}s | o_proj top-64={oproj_cap_pct}% | all-98 top-64={all98_cap_pct}%", flush=True)

    # Restore BF16 on non-o_proj layers for U1, U3, U4 (matching v73.0 protocol cleanly!)
    _restore_bf16()
    _set_w({hm: base_w_98[hm] for hm in oproj_mods})

    # Also build exact full 1536x1536 H_b for the 14 o_proj layers for exact U1 & U4 curvature energy measurement
    H_full_o: dict[str, np.ndarray] = {}
    for hm in oproj_mods:
        X = rep_acts[hm].astype(np.float64)
        H_full_o[hm] = 0.5 * ((X.T @ X) / float(X.shape[0]) + ((X.T @ X) / float(X.shape[0])).T)

    # =========================================================================
    # U1: EIGENVALUE-WEIGHTED H_b^{1/2} BILAT-AUTO VS FLAT & SR ON REAL DWM (14 o_proj)
    # =========================================================================
    print("\n================ U1: H_b^{1/2} BILAT-AUTO VS FLAT BILATERAL & SR (14 REAL Q4_K DWM, alpha=2.0) ================", flush=True)
    w_id_u1, q_dirs_u1, e_euc_u1 = {}, {}, {}
    for hm in oproj_mods:
        w0 = base_w_98[hm].astype(np.float64)
        Ul, _, _ = np.linalg.svd(pairs[hm]["B"].astype(np.float64), full_matrices=False)
        qd = orth_basis_fp64([Ul[:, 0]])
        q_dirs_u1[hm] = qd
        wn, _ = curvature_weighted_dwm_lowrank_fp64(
            w0, qd, hb_98[hm]["V_hw"], hb_98[hm]["evals"], hb_98[hm]["total_trace"], alpha=2.0, rho=10.0,
        )
        w_id_u1[hm] = wn
        dwe = -2.0 * (qd @ (qd.T @ w0))
        e_euc_u1[hm] = max(float(np.sum((dwe @ H_full_o[hm]) * dwe)), 1e-18)

    _set_w(w_id_u1)
    u1_ig = collect_last_logits(model, tok, GENERAL_EVAL_PROMPTS)
    u1_io = collect_last_logits(model, tok, OOD_TAIL_8)

    u1_arms: dict[str, Any] = {}
    for tag, mode_k, v_kind in [
        ("sr", "sr", "none"),
        ("bilat_flat_v73", "bilateral", "flat32"),
        ("bilat_auto_hsqrt", "bilat-auto", "vmu64"),
    ]:
        tm0 = time.perf_counter()
        wm, rets, erats = {}, [], []
        shrunk = 0
        for idx, hm in enumerate(oproj_mods):
            w0 = base_w_98[hm].astype(np.float64)
            dW = (w_id_u1[hm] - w0).astype(np.float32)
            sub_v = None if v_kind == "none" else (hb_98[hm]["V_hw"][:, :32] if v_kind == "flat32" else hb_98[hm]["V_mu"])
            ob, mr = merge_delta_into_ggml_bytes(
                raw_98[hm], dims_98[hm], tid_98[hm], dW,
                mode=mode_k, seed=42 + idx, mse_opt=True, subspace_u=q_dirs_u1[hm], subspace_v=sub_v, lam_sig=20.0,
            )
            wc = dequantize_ggml_blocks(ob, dims_98[hm], tid_98[hm]).astype(np.float64)
            wm[hm] = wc
            shrunk += int(mr["shrunk_scale_blocks"])
            q0 = q_dirs_u1[hm][:, 0]
            p0 = q0 @ w0
            rets.append(float(np.dot(q0 @ wc, p0) / max(float(np.dot(p0, p0)), 1e-18)))
            dw_c = wc - w0
            erats.append(float(np.sum((dw_c @ H_full_o[hm]) * dw_c)) / e_euc_u1[hm])
        _set_w(wm)
        gkl = kl_bits_rows(u1_ig, collect_last_logits(model, tok, GENERAL_EVAL_PROMPTS))
        okl = kl_bits_rows(u1_io, collect_last_logits(model, tok, OOD_TAIL_8))
        frob = math.sqrt(sum(float(np.sum((wm[hm] - w_id_u1[hm]) ** 2)) for hm in oproj_mods))
        u1_arms[tag] = {
            "time_s": round(time.perf_counter() - tm0, 2),
            "mean_signed_ret_q0": round(float(np.mean(rets)), 4),
            "med_e_rat": round(float(np.median(erats)), 4),
            "frob_err": round(frob, 4),
            "gen_kl_bits": round(gkl, 5),
            "ood_kl_bits": round(okl, 5),
            "shrunk_blocks": shrunk,
        }
        print(
            f"  {tag:18s} ({u1_arms[tag]['time_s']:5.1f}s) | ret={u1_arms[tag]['mean_signed_ret_q0']:+.4f} "
            f"| med_e_rat={u1_arms[tag]['med_e_rat']:.4f} | frob={frob:6.3f} | gen_KL={gkl:.5f}b | ood_KL={okl:.5f}b",
            flush=True,
        )

    u1_t = prereg["preregistered_checks"]["U1_eigenvalue_weighted_hsqrt_beats_flat_and_sr_on_real_dwm"]["targets"]
    u1_ba = u1_arms["bilat_auto_hsqrt"]
    u1_fl = u1_arms["bilat_flat_v73"]
    u1_sr = u1_arms["sr"]
    u1_checks = {
        "top64_captured_energy_pct_ge": oproj_cap_pct >= u1_t["top64_captured_energy_pct_ge"],
        "bilat_auto_abs_ret_err_le": abs(u1_ba["mean_signed_ret_q0"] - (-1.0)) <= u1_t["bilat_auto_abs_ret_err_le"],
        "bilat_auto_med_e_rat_le": u1_ba["med_e_rat"] <= u1_t["bilat_auto_med_e_rat_le"],
        "bilat_auto_med_e_rat_lt_flat": u1_ba["med_e_rat"] < u1_fl["med_e_rat"],
        "bilat_auto_gen_kl_lt_ratio_of_sr": u1_ba["gen_kl_bits"] < u1_t["bilat_auto_gen_kl_lt_ratio_of_sr"] * u1_sr["gen_kl_bits"],
        "bilat_auto_gen_kl_lt_flat": u1_ba["gen_kl_bits"] < u1_fl["gen_kl_bits"],
        "bilat_auto_ood_kl_lt_flat": u1_ba["ood_kl_bits"] < u1_fl["ood_kl_bits"],
        "shrunk_blocks_eq": sum(v["shrunk_blocks"] for v in u1_arms.values()) == u1_t["shrunk_blocks_eq"],
    }
    u1_pass = all(u1_checks.values())
    print(f"  U1 PASS={u1_pass} {u1_checks}", flush=True)

    # =========================================================================
    # U3: ZERO-U BALANCED MARTINGALE CUBESR ON 14 REAL Q4_K o_proj + 9mark9 LoRA
    # =========================================================================
    print("\n================ U3: ZERO-U BALANCED MARTINGALE CUBESR (14 REAL Q4_K o_proj + 9mark9 LoRA) ================", flush=True)
    fin_p = [FIN_TEMPLATE.format(text=t) for _, t in FIN_TEST_ITEMS]
    w_id_u3 = {
        hm: base_w_98[hm].astype(np.float64) + lora_scale * (pairs[hm]["B"].astype(np.float64) @ pairs[hm]["A"].astype(np.float64))
        for hm in oproj_mods
    }
    _set_w(w_id_u3)
    u3_if = collect_last_logits(model, tok, fin_p)
    u3_ig = collect_last_logits(model, tok, GENERAL_EVAL_PROMPTS)
    u3_io = collect_last_logits(model, tok, OOD_TAIL_8)

    u3_arms: dict[str, Any] = {}
    for tag, mode_k in [("sr", "sr"), ("cube_sr_k16", "cube-sr")]:
        tm0 = time.perf_counter()
        wm, rets = {}, []
        shrunk = 0
        for idx, hm in enumerate(oproj_mods):
            Bl, Al = pairs[hm]["B"], pairs[hm]["A"]
            dW = (lora_scale * (Bl.astype(np.float32) @ Al.astype(np.float32))).astype(np.float32)
            sub_v = hb_98[hm]["V_mu"][:, :16] if mode_k == "cube-sr" else None
            ob, mr = merge_delta_into_ggml_bytes(
                raw_98[hm], dims_98[hm], tid_98[hm], dW,
                mode=mode_k, seed=42 + idx, lora_B=Bl, lora_A=Al, lora_scale=lora_scale, mse_opt=True, subspace_v=sub_v,
            )
            wm[hm] = dequantize_ggml_blocks(ob, dims_98[hm], tid_98[hm]).astype(np.float64)
            rets.append(float(mr["wt_subspace_ret_pct"]))
            shrunk += int(mr["shrunk_scale_blocks"])
        _set_w(wm)
        fkl = kl_bits_rows(u3_if, collect_last_logits(model, tok, fin_p))
        gkl = kl_bits_rows(u3_ig, collect_last_logits(model, tok, GENERAL_EVAL_PROMPTS))
        okl = kl_bits_rows(u3_io, collect_last_logits(model, tok, OOD_TAIL_8))
        frob = math.sqrt(sum(float(np.sum((wm[hm] - w_id_u3[hm]) ** 2)) for hm in oproj_mods))
        ce = math.sqrt(sum(float(np.sum(((wm[hm] - w_id_u3[hm]) @ H_full_o[hm]) * (wm[hm] - w_id_u3[hm]))) for hm in oproj_mods))
        u3_arms[tag] = {
            "time_s": round(time.perf_counter() - tm0, 2),
            "mean_wt_ret_pct": round(float(np.mean(rets)), 2),
            "frob_err": round(frob, 4),
            "curv_err": round(ce, 4),
            "fin_kl_bits": round(fkl, 5),
            "gen_kl_bits": round(gkl, 5),
            "ood_kl_bits": round(okl, 5),
            "shrunk_blocks": shrunk,
        }
        print(
            f"  {tag:14s} ({u3_arms[tag]['time_s']:5.1f}s) | ret={u3_arms[tag]['mean_wt_ret_pct']:6.2f}% | frob={frob:6.3f} "
            f"| curv_E={ce:6.3f} | fin_KL={fkl:.5f}b | gen_KL={gkl:.5f}b | ood_KL={okl:.5f}b",
            flush=True,
        )

    u3_t = prereg["preregistered_checks"]["U3_balanced_martingale_cubesr_zero_u_real_lora"]["targets"]
    u3_cb, u3_sr = u3_arms["cube_sr_k16"], u3_arms["sr"]
    u3_checks = {
        "cubesr_wt_ret_pct_ge": u3_cb["mean_wt_ret_pct"] >= u3_t["cubesr_wt_ret_pct_ge"],
        "cubesr_frob_le_ratio_of_sr": u3_cb["frob_err"] <= u3_t["cubesr_frob_le_ratio_of_sr"] * u3_sr["frob_err"],
        "cubesr_curv_err_lt_ratio_of_sr": u3_cb["curv_err"] < u3_t["cubesr_curv_err_lt_ratio_of_sr"] * u3_sr["curv_err"],
        "cubesr_fin_kl_lt_ratio_of_sr": u3_cb["fin_kl_bits"] < u3_t["cubesr_fin_kl_lt_ratio_of_sr"] * u3_sr["fin_kl_bits"],
        "cubesr_gen_kl_lt_ratio_of_sr": u3_cb["gen_kl_bits"] < u3_t["cubesr_gen_kl_lt_ratio_of_sr"] * u3_sr["gen_kl_bits"],
        "shrunk_blocks_eq": (u3_cb["shrunk_blocks"] + u3_sr["shrunk_blocks"]) == u3_t["shrunk_blocks_eq"],
    }
    u3_pass = all(u3_checks.values())
    print(f"  U3 PASS={u3_pass} {u3_checks}", flush=True)

    # =========================================================================
    # U4: T = 1..40 (160 DIRECTIONS!) CONTINUAL CAPACITY JUMP ON 14 PERSISTENT Q4_K
    # =========================================================================
    print("\n================ U4: T = 1..40 (160 DIRS!) PERSISTENT 4-BIT Q4_K CAPACITY JUMP (0 FP32 MASTER) ================", flush=True)
    rng_u4 = np.random.default_rng(74)
    T_MAX, R_STEP = 40, 4
    seq_dw: dict[str, list[np.ndarray]] = {hm: [] for hm in oproj_mods}
    U_all: dict[str, np.ndarray] = {}
    for hm in oproj_mods:
        Qt, _ = np.linalg.qr(rng_u4.standard_normal((1536, T_MAX * R_STEP)), mode="reduced")
        U_all[hm] = Qt
        nb = base_w_98[hm].size // 256
        bu = np.frombuffer(raw_98[hm], dtype=np.uint8).reshape(nb, 144)
        d_eff = (bu[:, 0:2].copy().view("<f2").astype(np.float32) * _unpack_k4_scales_mins(bu[:, 4:16])[0]).ravel()
        hmed = float(np.median(d_eff[d_eff > 1e-12]))
        for t in range(T_MAX):
            seq_dw[hm].append((Qt[:, t * R_STEP : (t + 1) * R_STEP] @ rng_u4.normal(0.0, (0.08 * hmed) / math.sqrt(R_STEP), size=(R_STEP, 1536))).astype(np.float32))

    st_sr = {hm: (raw_98[hm], base_w_98[hm].astype(np.float64).copy()) for hm in oproj_mods}
    st_ba = {hm: (raw_98[hm], base_w_98[hm].astype(np.float64).copy()) for hm in oproj_mods}
    cum_id = {hm: base_w_98[hm].astype(np.float64).copy() for hm in oproj_mods}
    u4_shrunk = {"sr": 0, "bilat_auto": 0}
    u4_curve: list[dict[str, Any]] = []

    for t in range(T_MAX):
        for idx, hm in enumerate(oproj_mods):
            dW = seq_dw[hm][t]
            cum_id[hm] = cum_id[hm] + dW.astype(np.float64)
            U_step = U_all[hm][:, t * R_STEP : (t + 1) * R_STEP]

            rs, _ = st_sr[hm]
            rs2, m_s = merge_delta_into_ggml_bytes(rs, dims_98[hm], tid_98[hm], dW, mode="sr", seed=4000 + t * 37 + idx, mse_opt=True, subspace_u=U_step)
            u4_shrunk["sr"] += int(m_s["shrunk_scale_blocks"])
            st_sr[hm] = (rs2, dequantize_ggml_blocks(rs2, dims_98[hm], tid_98[hm]).astype(np.float64))

            rb, _ = st_ba[hm]
            rb2, m_b = merge_delta_into_ggml_bytes(rb, dims_98[hm], tid_98[hm], dW, mode="bilat-auto", mse_opt=True, subspace_u=U_step, subspace_v=hb_98[hm]["V_mu"])
            u4_shrunk["bilat_auto"] += int(m_b["shrunk_scale_blocks"])
            st_ba[hm] = (rb2, dequantize_ggml_blocks(rb2, dims_98[hm], tid_98[hm]).astype(np.float64))

        sn = t + 1
        if sn in (1, 5, 10, 20, 40):
            _set_w(cum_id)
            ig = collect_last_logits(model, tok, GENERAL_EVAL_PROMPTS)
            io = collect_last_logits(model, tok, OOD_TAIL_8)
            row: dict[str, Any] = {"T": sn, "total_dirs": sn * R_STEP}
            print(f"\n  --- T = {sn:2d} sequential rank-4 tasks ({sn * R_STEP:3d} dirs, 0 FP32 master) ---", flush=True)
            for tag, st in [("Vanilla_SR", st_sr), ("Bilat_Auto_Hsqrt", st_ba)]:
                wm = {hm: st[hm][1] for hm in oproj_mods}
                _set_w(wm)
                frob = math.sqrt(sum(float(np.sum((wm[hm] - cum_id[hm]) ** 2)) for hm in oproj_mods))
                ce = math.sqrt(sum(float(np.sum(((wm[hm] - cum_id[hm]) @ H_full_o[hm]) * (wm[hm] - cum_id[hm]))) for hm in oproj_mods))
                rets = [
                    100.0
                    * float(np.sum((U_all[hm][:, : sn * R_STEP].T @ (wm[hm] - base_w_98[hm].astype(np.float64))) * (U_all[hm][:, : sn * R_STEP].T @ (cum_id[hm] - base_w_98[hm].astype(np.float64)))))
                    / max(float(np.sum((U_all[hm][:, : sn * R_STEP].T @ (cum_id[hm] - base_w_98[hm].astype(np.float64))) ** 2)), 1e-18)
                    for hm in oproj_mods
                ]
                chg = 100.0 * float(np.mean([np.mean(np.abs(wm[hm] - base_w_98[hm].astype(np.float64)) > 1e-9) for hm in oproj_mods]))
                gkl = kl_bits_rows(ig, collect_last_logits(model, tok, GENERAL_EVAL_PROMPTS))
                okl = kl_bits_rows(io, collect_last_logits(model, tok, OOD_TAIL_8))
                row[tag] = {
                    "wt_ret_pct": round(float(np.mean(rets)), 2),
                    "changed_weights_pct": round(chg, 3),
                    "frob": round(frob, 4),
                    "curv_err": round(ce, 4),
                    "gen_kl": round(gkl, 5),
                    "ood_kl": round(okl, 5),
                }
                print(
                    f"    {tag:17s} | ret={row[tag]['wt_ret_pct']:6.2f}% | chg={chg:5.2f}% | frob={frob:6.3f} "
                    f"| curv_E={ce:6.3f} | gen_KL={gkl:.5f}b | ood_KL={okl:.5f}b",
                    flush=True,
                )
            u4_curve.append(row)

    t40_sr = u4_curve[-1]["Vanilla_SR"]
    t40_ba = u4_curve[-1]["Bilat_Auto_Hsqrt"]
    curv_energy_x = (t40_sr["curv_err"] / max(t40_ba["curv_err"], 1e-12)) ** 2
    frob_cut_pct = 100.0 * (1.0 - t40_ba["frob"] / max(t40_sr["frob"], 1e-12))
    gen_kl_x = t40_sr["gen_kl"] / max(t40_ba["gen_kl"], 1e-12)
    ood_kl_x = t40_sr["ood_kl"] / max(t40_ba["ood_kl"], 1e-12)
    u4_t = prereg["preregistered_checks"]["U4_continual_capacity_jump_t40_160_dirs"]["targets"]
    u4_checks = {
        "t40_wt_ret_pct_ge": t40_ba["wt_ret_pct"] >= u4_t["t40_wt_ret_pct_ge"],
        "t40_curv_energy_reduction_vs_sr_ge_x": curv_energy_x >= u4_t["t40_curv_energy_reduction_vs_sr_ge_x"],
        "t40_frob_reduction_vs_sr_pct_ge": frob_cut_pct >= u4_t["t40_frob_reduction_vs_sr_pct_ge"],
        "t40_gen_kl_reduction_vs_sr_ge_x": gen_kl_x >= u4_t["t40_gen_kl_reduction_vs_sr_ge_x"],
        "t40_ood_kl_reduction_vs_sr_ge_x": ood_kl_x >= u4_t["t40_ood_kl_reduction_vs_sr_ge_x"],
        "t40_changed_pct_lt_sr": t40_ba["changed_weights_pct"] < t40_sr["changed_weights_pct"],
        "shrunk_blocks_eq": sum(u4_shrunk.values()) == u4_t["shrunk_blocks_eq"],
    }
    u4_pass = all(u4_checks.values())
    print(
        f"  U4 T=40 summary: curv_energy={curv_energy_x:.1f}x | frob_cut={frob_cut_pct:.1f}% | gen_KL={gen_kl_x:.2f}x | ood_KL={ood_kl_x:.2f}x | U4 PASS={u4_pass}",
        flush=True,
    )

    # =========================================================================
    # U2: ALL 98 REAL Q4_K_M MATRICES (L14..L27, ALL 7 PROJECTIONS) + 9mark9 LoRA
    # =========================================================================
    print("\n================ U2: BILAT-AUTO ACROSS ALL 98 REAL Q4_K_M MATRICES (7 PROJECTIONS + 9mark9 LoRA) ================", flush=True)
    w_id_98 = {
        hm: base_w_98[hm].astype(np.float64) + lora_scale * (pairs[hm]["B"].astype(np.float64) @ pairs[hm]["A"].astype(np.float64))
        for hm in all_mods_98
    }
    _set_w(w_id_98)
    u2_if = collect_last_logits(model, tok, fin_p)
    u2_ig = collect_last_logits(model, tok, GENERAL_EVAL_PROMPTS)
    u2_io = collect_last_logits(model, tok, OOD_TAIL_8)

    u2_arms: dict[str, Any] = {}
    for tag, mode_k, use_hb in [
        ("nearest", "nearest", False),
        ("sr", "sr", False),
        ("sr_stay_left", "sr-stay", False),
        ("bilat_auto_hsqrt", "bilat-auto", True),
    ]:
        tm0 = time.perf_counter()
        wm, rets, chgs = {}, [], []
        shrunk = 0
        for idx, hm in enumerate(all_mods_98):
            Bl, Al = pairs[hm]["B"], pairs[hm]["A"]
            dW = (lora_scale * (Bl.astype(np.float32) @ Al.astype(np.float32))).astype(np.float32)
            sub_v = hb_98[hm]["V_mu"] if use_hb else None
            ob, mr = merge_delta_into_ggml_bytes(
                raw_98[hm], dims_98[hm], tid_98[hm], dW,
                mode=mode_k, seed=42 + idx, lora_B=Bl, lora_A=Al, lora_scale=lora_scale, mse_opt=True, subspace_v=sub_v,
            )
            wm[hm] = dequantize_ggml_blocks(ob, dims_98[hm], tid_98[hm]).astype(np.float64)
            rets.append(float(mr["wt_subspace_ret_pct"]))
            chgs.append(float(mr["changed_weights_pct"]))
            shrunk += int(mr["shrunk_scale_blocks"])
        _set_w(wm)
        fkl = kl_bits_rows(u2_if, collect_last_logits(model, tok, fin_p))
        gkl = kl_bits_rows(u2_ig, collect_last_logits(model, tok, GENERAL_EVAL_PROMPTS))
        okl = kl_bits_rows(u2_io, collect_last_logits(model, tok, OOD_TAIL_8))
        frob = math.sqrt(sum(float(np.sum((wm[hm] - w_id_98[hm]) ** 2)) for hm in all_mods_98))
        ce = _curv_err_bank(wm, w_id_98, hb_98)
        u2_arms[tag] = {
            "time_s": round(time.perf_counter() - tm0, 2),
            "mean_wt_ret_pct": round(float(np.mean(rets)), 2),
            "mean_changed_pct": round(float(np.mean(chgs)), 3),
            "frob_err": round(frob, 4),
            "curv_err": round(ce, 4),
            "fin_kl_bits": round(fkl, 5),
            "gen_kl_bits": round(gkl, 5),
            "ood_kl_bits": round(okl, 5),
            "shrunk_blocks": shrunk,
        }
        print(
            f"  {tag:18s} ({u2_arms[tag]['time_s']:5.1f}s) | ret={u2_arms[tag]['mean_wt_ret_pct']:6.2f}% "
            f"| frob={frob:7.4f} | curv_E={ce:7.4f} | fin_KL={fkl:.5f}b | gen_KL={gkl:.5f}b | ood_KL={okl:.5f}b",
            flush=True,
        )

    u2_t = prereg["preregistered_checks"]["U2_bilat_auto_unifies_real_98_matrix_hf_lora"]["targets"]
    u2_ba, u2_sr = u2_arms["bilat_auto_hsqrt"], u2_arms["sr"]
    u2_checks = {
        "bilat_auto_wt_ret_pct_ge": u2_ba["mean_wt_ret_pct"] >= u2_t["bilat_auto_wt_ret_pct_ge"],
        "bilat_auto_frob_lt_ratio_of_sr": u2_ba["frob_err"] < u2_t["bilat_auto_frob_lt_ratio_of_sr"] * u2_sr["frob_err"],
        "bilat_auto_curv_err_lt_ratio_of_sr": u2_ba["curv_err"] < u2_t["bilat_auto_curv_err_lt_ratio_of_sr"] * u2_sr["curv_err"],
        "bilat_auto_fin_kl_le_bits": u2_ba["fin_kl_bits"] <= u2_t["bilat_auto_fin_kl_le_bits"],
        "bilat_auto_gen_kl_lt_sr": u2_ba["gen_kl_bits"] < u2_sr["gen_kl_bits"],
        "shrunk_blocks_eq": sum(v["shrunk_blocks"] for v in u2_arms.values()) == u2_t["shrunk_blocks_eq"],
    }
    u2_pass = all(u2_checks.values())
    print(f"  U2 PASS={u2_pass} {u2_checks}", flush=True)

    # =========================================================================
    # SEAL CRYPTOGRAPHIC RECEIPT
    # =========================================================================
    all_checks = {
        "U1_eigenvalue_weighted_hsqrt_beats_flat_and_sr_on_real_dwm": {"pass": u1_pass, "checks": u1_checks},
        "U2_bilat_auto_unifies_real_98_matrix_hf_lora": {"pass": u2_pass, "checks": u2_checks},
        "U3_balanced_martingale_cubesr_zero_u_real_lora": {"pass": u3_pass, "checks": u3_checks},
        "U4_continual_capacity_jump_t40_160_dirs": {"pass": u4_pass, "checks": u4_checks},
    }
    passed = sum(1 for v in all_checks.values() if v["pass"])

    receipt: dict[str, Any] = {
        "schema_version": "cortex.v74_0_paper16_proof.v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "git_head": _git_head(),
        "preregistration": {
            "path": "data/v74_0_preregistered_targets.json",
            "standalone_commit": "1c35277fe3a27b26299950448f1061f7e86c54fe",
            "sha256": prereg_sha,
        },
        "hardware_contract": prereg["hardware_contract"],
        "credits": prereg["credits"],
        "hessian_spectrum": {
            "oproj_top64_captured_energy_pct": oproj_cap_pct,
            "all98_top64_captured_energy_pct": all98_cap_pct,
        },
        "summary": {"passed": passed, "total": 4, "all_pass": passed == 4},
        "checks": all_checks,
        "U1_real_llm_dwm_hsqrt": u1_arms,
        "U2_all98_real_hf_lora": u2_arms,
        "U3_zero_u_balanced_cubesr": u3_arms,
        "U4_t40_continual_capacity": {
            "shrunk_blocks": u4_shrunk,
            "t40_curv_energy_reduction_vs_sr_x": round(curv_energy_x, 2),
            "t40_frob_reduction_vs_sr_pct": round(frob_cut_pct, 2),
            "t40_gen_kl_reduction_vs_sr_x": round(gen_kl_x, 2),
            "t40_ood_kl_reduction_vs_sr_x": round(ood_kl_x, 2),
            "curve": u4_curve,
        },
    }
    canon = json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode("utf-8")
    receipt["receipt_sha256"] = hashlib.sha256(canon).hexdigest()
    out_p = REPO_ROOT / "data" / "v74_0_unified_4bit_plasticity_proof.json"
    out_p.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"\n================ SEALED PAPER XVI (v74.0) RECEIPT: {passed}/4 PASS | SHA={receipt['receipt_sha256'][:16]} | {receipt['elapsed_sec']}s ================", flush=True)
    return 0 if passed == 4 else 1


if __name__ == "__main__":
    raise SystemExit(main())
