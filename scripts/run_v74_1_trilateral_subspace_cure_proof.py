#!/usr/bin/env python3
"""
CORTEX Paper XVI Follow-Up (v74.1) Sealed Bare-Metal Proof:
Trilateral Subspace Locking (U_r Left + [V_mu, V_r] Right) & Scale-Invariant T=40 Continual Cure
=================================================================================================
Pure CPU (0.0 MB GPU VRAM, 6 threads, BELOW_NORMAL priority). Zero local private paths.
Evaluates the 2 preregistered targets locked in `data/v74_1_preregistered_targets.json`
(standalone pre-execution commit 6515a61c0fa3945059761a31659612c824de6526):
  - V1: ALL 98 real bartowski Q4_K_M matrices (L14..L27, all 7 projections) + real 9mark9 HF LoRA
        (Vanilla SR vs V_mu-only Bilateral vs Trilateral [U_r, V_mu, V_r] bilat-auto, 0 RNG)
  - V2: T = 1, 5, 10, 20, 40 (160 sequential orthogonal rank-4 dirs) on 14 persistent Q4_K o_proj
        layers (0 FP32 master): Vanilla SR vs Trilateral bilat-auto (c0=12.0, 0 RNG).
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

from cortex_lab.curvature_4bit import DEFAULT_CAL_PROMPTS_20, extract_hessian_bank_from_activations
from cortex_lab.gguf_inplace_merger import _load_peft_lora_adapter, merge_delta_into_ggml_bytes
from cortex_lab.gguf_xray import _unpack_k4_scales_mins, dequantize_ggml_blocks, hf_to_gguf_name, open_gguf_index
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
    print("================ CORTEX v74.1 TRILATERAL SUBSPACE LOCKING PROOF (V1 & V2) ================", flush=True)
    prereg_p = REPO_ROOT / "data" / "v74_1_preregistered_targets.json"
    prereg_bytes = prereg_p.read_bytes()
    prereg_sha = hashlib.sha256(prereg_bytes).hexdigest()
    prereg = json.loads(prereg_bytes.decode("utf-8"))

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

    _set_w(base_w_98)
    print("[Step 0] Capturing Thin-SVD H_b bank (top_k=64) across ALL 98 Q4_K_M layers...", flush=True)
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
    print(f"  Captured Thin-SVD H_b in {time.perf_counter()-t0:.1f}s", flush=True)

    # =========================================================================
    # V1: ALL 98 REAL Q4_K_M MATRICES + 9mark9 HF LoRA (SR vs Trilateral bilat-auto)
    # =========================================================================
    print("\n================ V1: TRILATERAL [U_r, V_mu, V_r] ACROSS ALL 98 REAL Q4_K_M MATRICES ================", flush=True)
    fin_p = [FIN_TEMPLATE.format(text=t) for _, t in FIN_TEST_ITEMS]
    w_id_98 = {
        hm: base_w_98[hm].astype(np.float64) + lora_scale * (pairs[hm]["B"].astype(np.float64) @ pairs[hm]["A"].astype(np.float64))
        for hm in all_mods_98
    }
    _set_w(w_id_98)
    v1_if = collect_last_logits(model, tok, fin_p)
    v1_ig = collect_last_logits(model, tok, GENERAL_EVAL_PROMPTS)
    v1_io = collect_last_logits(model, tok, OOD_TAIL_8)

    v1_arms: dict[str, Any] = {}
    for tag, mode_k, use_hb in [
        ("sr", "sr", False),
        ("sr_stay_left", "sr-stay", False),
        ("trilateral_bilat_auto", "bilat-auto", True),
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
        fkl = kl_bits_rows(v1_if, collect_last_logits(model, tok, fin_p))
        gkl = kl_bits_rows(v1_ig, collect_last_logits(model, tok, GENERAL_EVAL_PROMPTS))
        okl = kl_bits_rows(v1_io, collect_last_logits(model, tok, OOD_TAIL_8))
        frob = math.sqrt(sum(float(np.sum((wm[hm] - w_id_98[hm]) ** 2)) for hm in all_mods_98))
        ce = _curv_err_bank(wm, w_id_98, hb_98)
        v1_arms[tag] = {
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
            f"  {tag:22s} ({v1_arms[tag]['time_s']:5.1f}s) | ret={v1_arms[tag]['mean_wt_ret_pct']:6.2f}% "
            f"| frob={frob:7.4f} | curv_E={ce:7.4f} | fin_KL={fkl:.5f}b | gen_KL={gkl:.5f}b | ood_KL={okl:.5f}b",
            flush=True,
        )

    v74_0_vmu_fin_kl = 0.06121  # from sealed v74.0 receipt 379d6ff9e641a5a1
    v1_tr, v1_sr = v1_arms["trilateral_bilat_auto"], v1_arms["sr"]
    v1_curv_energy_x = (v1_sr["curv_err"] / max(v1_tr["curv_err"], 1e-12)) ** 2
    v1_fin_cut_vs_vmu = v74_0_vmu_fin_kl / max(v1_tr["fin_kl_bits"], 1e-12)
    v1_t = prereg["preregistered_checks"]["V1_trilateral_vjoint_cures_98_matrix_fin_kl_while_beating_sr_everywhere"]["targets"]
    v1_checks = {
        "trilat_wt_ret_pct_ge": v1_tr["mean_wt_ret_pct"] >= v1_t["trilat_wt_ret_pct_ge"],
        "trilat_fin_kl_le_bits": v1_tr["fin_kl_bits"] <= v1_t["trilat_fin_kl_le_bits"],
        "trilat_fin_kl_cut_vs_vmu_only_ge_x": v1_fin_cut_vs_vmu >= v1_t["trilat_fin_kl_cut_vs_vmu_only_ge_x"],
        "trilat_frob_lt_ratio_of_sr": v1_tr["frob_err"] < v1_t["trilat_frob_lt_ratio_of_sr"] * v1_sr["frob_err"],
        "trilat_curv_energy_cut_vs_sr_ge_x": v1_curv_energy_x >= v1_t["trilat_curv_energy_cut_vs_sr_ge_x"],
        "trilat_gen_kl_lt_sr": v1_tr["gen_kl_bits"] < v1_sr["gen_kl_bits"],
        "trilat_ood_kl_lt_sr": v1_tr["ood_kl_bits"] < v1_sr["ood_kl_bits"],
        "shrunk_blocks_eq": sum(v["shrunk_blocks"] for v in v1_arms.values()) == v1_t["shrunk_blocks_eq"],
    }
    v1_pass = all(v1_checks.values())
    print(f"  V1 curv_energy_cut={v1_curv_energy_x:.1f}x | fin_KL_cut_vs_vmu={v1_fin_cut_vs_vmu:.2f}x | V1 PASS={v1_pass} {v1_checks}", flush=True)

    # =========================================================================
    # V2: T = 1..40 (160 DIRS!) TRILATERAL PERSISTENT Q4_K CAPACITY (c0=12.0, 0 FP32)
    # =========================================================================
    _restore_bf16()
    _set_w({hm: base_w_98[hm] for hm in oproj_mods})
    H_full_o = {
        hm: 0.5 * (((rep_acts[hm].astype(np.float64).T @ rep_acts[hm].astype(np.float64)) / float(rep_acts[hm].shape[0]))
                   + ((rep_acts[hm].astype(np.float64).T @ rep_acts[hm].astype(np.float64)) / float(rep_acts[hm].shape[0])).T)
        for hm in oproj_mods
    }

    print("\n================ V2: T = 1..40 (160 DIRS!) TRILATERAL PERSISTENT Q4_K (c0=12.0, 0 FP32 MASTER) ================", flush=True)
    rng_v2 = np.random.default_rng(74)
    T_MAX, R_STEP = 40, 4
    seq_ba: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {hm: [] for hm in oproj_mods}
    U_all: dict[str, np.ndarray] = {}
    for hm in oproj_mods:
        Qt, _ = np.linalg.qr(rng_v2.standard_normal((1536, T_MAX * R_STEP)), mode="reduced")
        U_all[hm] = Qt
        nb = base_w_98[hm].size // 256
        bu = np.frombuffer(raw_98[hm], dtype=np.uint8).reshape(nb, 144)
        d_eff = (bu[:, 0:2].copy().view("<f2").astype(np.float32) * _unpack_k4_scales_mins(bu[:, 4:16])[0]).ravel()
        hmed = float(np.median(d_eff[d_eff > 1e-12]))
        for t in range(T_MAX):
            B_t = Qt[:, t * R_STEP : (t + 1) * R_STEP].astype(np.float32)
            A_t = rng_v2.normal(0.0, (0.08 * hmed) / math.sqrt(R_STEP), size=(R_STEP, 1536)).astype(np.float32)
            seq_ba[hm].append((B_t, A_t))

    st_sr = {hm: (raw_98[hm], base_w_98[hm].astype(np.float64).copy()) for hm in oproj_mods}
    st_tr = {hm: (raw_98[hm], base_w_98[hm].astype(np.float64).copy()) for hm in oproj_mods}
    cum_id = {hm: base_w_98[hm].astype(np.float64).copy() for hm in oproj_mods}
    v2_shrunk = {"sr": 0, "trilateral": 0}
    v2_curve: list[dict[str, Any]] = []

    for t in range(T_MAX):
        for idx, hm in enumerate(oproj_mods):
            B_t, A_t = seq_ba[hm][t]
            dW = (B_t @ A_t).astype(np.float32)
            cum_id[hm] = cum_id[hm] + dW.astype(np.float64)
            U_step = U_all[hm][:, t * R_STEP : (t + 1) * R_STEP]

            rs, _ = st_sr[hm]
            rs2, ms = merge_delta_into_ggml_bytes(rs, dims_98[hm], tid_98[hm], dW, mode="sr", seed=4000 + t * 37 + idx, lora_B=B_t, lora_A=A_t, lora_scale=1.0, mse_opt=True, subspace_u=U_step)
            v2_shrunk["sr"] += int(ms["shrunk_scale_blocks"])
            st_sr[hm] = (rs2, dequantize_ggml_blocks(rs2, dims_98[hm], tid_98[hm]).astype(np.float64))

            rt, _ = st_tr[hm]
            rt2, mt = merge_delta_into_ggml_bytes(rt, dims_98[hm], tid_98[hm], dW, mode="bilat-auto", lora_B=B_t, lora_A=A_t, lora_scale=1.0, mse_opt=True, subspace_u=U_step, subspace_v=hb_98[hm]["V_mu"])
            v2_shrunk["trilateral"] += int(mt["shrunk_scale_blocks"])
            st_tr[hm] = (rt2, dequantize_ggml_blocks(rt2, dims_98[hm], tid_98[hm]).astype(np.float64))

        sn = t + 1
        if sn in (1, 5, 10, 20, 40):
            _set_w(cum_id)
            ig = collect_last_logits(model, tok, GENERAL_EVAL_PROMPTS)
            io = collect_last_logits(model, tok, OOD_TAIL_8)
            row: dict[str, Any] = {"T": sn, "total_dirs": sn * R_STEP}
            print(f"\n  --- T = {sn:2d} sequential rank-4 tasks ({sn * R_STEP:3d} dirs, 0 FP32 master) ---", flush=True)
            for tag, st in [("Vanilla_SR", st_sr), ("Trilateral_Bilat_Auto", st_tr)]:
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
                    f"    {tag:22s} | ret={row[tag]['wt_ret_pct']:6.2f}% | chg={chg:5.2f}% | frob={frob:6.3f} "
                    f"| curv_E={ce:6.3f} | gen_KL={gkl:.5f}b | ood_KL={okl:.5f}b",
                    flush=True,
                )
            v2_curve.append(row)

    t40_sr = v2_curve[-1]["Vanilla_SR"]
    t40_tr = v2_curve[-1]["Trilateral_Bilat_Auto"]
    v2_ce_x = (t40_sr["curv_err"] / max(t40_tr["curv_err"], 1e-12)) ** 2
    v2_frob_cut = 100.0 * (1.0 - t40_tr["frob"] / max(t40_sr["frob"], 1e-12))
    v2_gkl_x = t40_sr["gen_kl"] / max(t40_tr["gen_kl"], 1e-12)
    v2_okl_x = t40_sr["ood_kl"] / max(t40_tr["ood_kl"], 1e-12)
    v2_t = prereg["preregistered_checks"]["V2_trilateral_t40_160_dirs_passes_92pct_and_15x_capacity"]["targets"]
    v2_checks = {
        "t40_wt_ret_pct_ge": t40_tr["wt_ret_pct"] >= v2_t["t40_wt_ret_pct_ge"],
        "t40_curv_energy_cut_vs_sr_ge_x": v2_ce_x >= v2_t["t40_curv_energy_cut_vs_sr_ge_x"],
        "t40_frob_reduction_vs_sr_pct_ge": v2_frob_cut >= v2_t["t40_frob_reduction_vs_sr_pct_ge"],
        "t40_gen_kl_cut_vs_sr_ge_x": v2_gkl_x >= v2_t["t40_gen_kl_cut_vs_sr_ge_x"],
        "t40_ood_kl_cut_vs_sr_ge_x": v2_okl_x >= v2_t["t40_ood_kl_cut_vs_sr_ge_x"],
        "t40_changed_pct_lt_sr": t40_tr["changed_weights_pct"] < t40_sr["changed_weights_pct"],
        "shrunk_blocks_eq": sum(v2_shrunk.values()) == v2_t["shrunk_blocks_eq"],
    }
    v2_pass = all(v2_checks.values())
    print(f"  V2 T=40: ret={t40_tr['wt_ret_pct']}% | curv_energy={v2_ce_x:.1f}x | frob_cut={v2_frob_cut:.1f}% | gen_KL={v2_gkl_x:.2f}x | ood_KL={v2_okl_x:.2f}x | V2 PASS={v2_pass}", flush=True)

    passed = int(v1_pass) + int(v2_pass)
    receipt: dict[str, Any] = {
        "schema_version": "cortex.v74_1_trilateral_cure.v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "git_head": _git_head(),
        "preregistration": {
            "path": "data/v74_1_preregistered_targets.json",
            "standalone_commit": "6515a61c0fa3945059761a31659612c824de6526",
            "sha256": prereg_sha,
        },
        "hardware_contract": {"gpu_vram_mb": 0.0, "cpu_threads": 6},
        "summary": {"passed": passed, "total": 2, "all_pass": passed == 2},
        "checks": {
            "V1_trilateral_vjoint_cures_98_matrix_fin_kl_while_beating_sr_everywhere": {"pass": v1_pass, "checks": v1_checks},
            "V2_trilateral_t40_160_dirs_passes_92pct_and_15x_capacity": {"pass": v2_pass, "checks": v2_checks},
        },
        "V1_all98_trilateral": {
            "curv_energy_cut_vs_sr_x": round(v1_curv_energy_x, 2),
            "fin_kl_cut_vs_v74_0_vmu_only_x": round(v1_fin_cut_vs_vmu, 2),
            "arms": v1_arms,
        },
        "V2_t40_trilateral": {
            "shrunk_blocks": v2_shrunk,
            "t40_curv_energy_cut_vs_sr_x": round(v2_ce_x, 2),
            "t40_frob_reduction_vs_sr_pct": round(v2_frob_cut, 2),
            "t40_gen_kl_cut_vs_sr_x": round(v2_gkl_x, 2),
            "t40_ood_kl_cut_vs_sr_x": round(v2_okl_x, 2),
            "curve": v2_curve,
        },
    }
    canon = json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode("utf-8")
    receipt["receipt_sha256"] = hashlib.sha256(canon).hexdigest()
    out_p = REPO_ROOT / "data" / "v74_1_trilateral_subspace_cure_proof.json"
    out_p.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"\n================ SEALED v74.1 RECEIPT: {passed}/2 PASS | SHA={receipt['receipt_sha256'][:16]} | {receipt['elapsed_sec']}s ================", flush=True)
    return 0 if passed == 2 else 1


if __name__ == "__main__":
    raise SystemExit(main())
