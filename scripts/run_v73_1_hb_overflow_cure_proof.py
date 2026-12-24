#!/usr/bin/env python3
"""
CORTEX Paper XV Follow-Up (v73.1) Sealed Bare-Metal Proof:
Curing the Fine-Block Dynamic-Range Overflow Tax in Step-Size-Weighted (`sr-hb`) Absorption
===========================================================================================
Pure CPU (0.0 MB GPU VRAM, 6 threads, BELOW_NORMAL priority). Zero local private paths.
Evaluates the 2 preregistered targets locked in `data/v73_1_preregistered_targets.json`
(standalone pre-execution commit d02d955037f8b96bf2e750b27c0f0a7eecaabab9).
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

from cortex_lab.gguf_inplace_merger import (
    _build_weighted_u,
    _hb_weighted_redistribute_delta,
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


def main() -> int:
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    print("================ CORTEX v73.1 HEADROOM-BOUNDED sr-hb OVERFLOW CURE PROOF ================", flush=True)
    prereg_path = REPO_ROOT / "data" / "v73_1_preregistered_targets.json"
    prereg_bytes = prereg_path.read_bytes()
    prereg_sha = hashlib.sha256(prereg_bytes).hexdigest()
    prereg = json.loads(prereg_bytes.decode("utf-8"))

    gguf_path = pathlib.Path(hf_hub_download("bartowski/Qwen2.5-1.5B-Instruct-GGUF", "Qwen2.5-1.5B-Instruct-Q4_K_M.gguf"))
    gidx = open_gguf_index(str(gguf_path))
    pairs, lora_scale, _ = _load_peft_lora_adapter("9mark9/fin-lora-news-qwen2.5-1.5b")

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct", dtype=torch.bfloat16, device_map="cpu")
    model.eval()
    mods = dict(model.named_modules())

    all_mods = [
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

    raw_m, dims_m, tid_m, bw_m, dw_m, u_m = {}, {}, {}, {}, {}, {}
    for hm in all_mods:
        gn = hf_to_gguf_name(hm + ".weight")
        ti = gidx.tensors[gn]
        raw_m[hm] = gidx.read_tensor_raw(gn)
        dims_m[hm] = tuple(ti.dims)
        tid_m[hm] = int(ti.type_id)
        bw_m[hm] = dequantize_ggml_blocks(raw_m[hm], dims_m[hm], tid_m[hm])
        dw_m[hm] = (lora_scale * (pairs[hm]["B"].astype(np.float32) @ pairs[hm]["A"].astype(np.float32))).astype(np.float32)
        u_m[hm] = _build_weighted_u(dw_m[hm], lora_B=pairs[hm]["B"], lora_A=pairs[hm]["A"], lora_scale=lora_scale, rank_r=None)

    def _set_w(wm: dict[str, np.ndarray]) -> None:
        with torch.no_grad():
            for hm, arr in wm.items():
                p = mods[hm].weight
                p.copy_(torch.from_numpy(arr.astype(np.float32, copy=False)).to(dtype=p.dtype))

    id_w = {hm: bw_m[hm] + dw_m[hm] for hm in all_mods}
    fin_p = [FIN_TEMPLATE.format(text=t) for _, t in FIN_TEST_ITEMS]
    _set_w(id_w)
    id_f = collect_last_logits(model, tok, fin_p)
    id_g = collect_last_logits(model, tok, GENERAL_EVAL_PROMPTS)
    id_o = collect_last_logits(model, tok, OOD_TAIL_8)

    configs = [
        ("vanilla_sr", 0.0, (1.0, 1.0)),
        ("sr_hb_unclamped_0p1_20", 1.0, (0.1, 20.0)),
        ("sr_hb_damped_b0p5_0p5_4", 0.5, (0.5, 4.0)),
        ("sr_hb_coarse_only_b1p0_1_4", 1.0, (1.0, 4.0)),
    ]

    arms: dict[str, Any] = {}
    for key, beta, h_clip in configs:
        frob2, grown, shrunk = 0.0, 0, 0
        rets: list[float] = []
        wm: dict[str, np.ndarray] = {}
        for idx_m, hm in enumerate(all_mods):
            dW = dw_m[hm]
            if beta > 0.0:
                rows, cols = dW.shape
                nb = bw_m[hm].size // 256
                if tid_m[hm] == 12:
                    bu = np.frombuffer(raw_m[hm], dtype=np.uint8).reshape(nb, 144)
                    d_eff = bu[:, 0:2].copy().view("<f2").astype(np.float32) * _unpack_k4_scales_mins(bu[:, 4:16])[0]
                    sc_b = np.repeat(d_eff, 32, axis=1).reshape(rows, cols)
                    blk = 32
                else:
                    bu = np.frombuffer(raw_m[hm], dtype=np.uint8).reshape(nb, 210)
                    sc_b = np.repeat(
                        bu[:, 208:210].copy().view("<f2").astype(np.float32) * bu[:, 192:208].view(np.int8).astype(np.float32),
                        16,
                        axis=1,
                    ).reshape(rows, cols)
                    blk = 16
                dW_use = _hb_weighted_redistribute_delta(dW, u_m[hm][0], sc_b, beta=beta, blk_cols=blk, h_clip=h_clip)
            else:
                dW_use = dW
            ob, m = merge_delta_into_ggml_bytes(
                raw_m[hm], dims_m[hm], tid_m[hm], dW_use,
                mode="sr", seed=42 + idx_m,
                lora_B=pairs[hm]["B"], lora_A=pairs[hm]["A"], lora_scale=lora_scale, mse_opt=True,
            )
            w = dequantize_ggml_blocks(ob, dims_m[hm], tid_m[hm])
            wm[hm] = w
            frob2 += float(np.sum((w.astype(np.float64) - id_w[hm].astype(np.float64)) ** 2))
            grown += int(m["grown_scale_blocks"])
            shrunk += int(m["shrunk_scale_blocks"])
            U32 = u_m[hm][0].astype(np.float32)
            isub = (U32.T @ dW).astype(np.float64)
            rets.append(
                100.0 * float(np.sum((U32.T @ (w - bw_m[hm])).astype(np.float64) * isub)) / max(float(np.sum(isub * isub)), 1e-12)
            )
        _set_w(wm)
        fk = kl_bits_rows(id_f, collect_last_logits(model, tok, fin_p))
        gk = kl_bits_rows(id_g, collect_last_logits(model, tok, GENERAL_EVAL_PROMPTS))
        ok = kl_bits_rows(id_o, collect_last_logits(model, tok, OOD_TAIL_8))
        arms[key] = {
            "beta": beta,
            "h_clip": list(h_clip),
            "frob_err": round(math.sqrt(frob2), 4),
            "grown_blocks": grown,
            "shrunk_blocks": shrunk,
            "mean_wt_ret_pct": round(float(np.mean(rets)), 2),
            "fin_kl_bits": round(fk, 5),
            "gen_kl_bits": round(gk, 5),
            "ood_tail_kl_bits": round(ok, 5),
        }
        print(
            f"  {key:28s} | frob={arms[key]['frob_err']:7.4f} | grown={grown:5d} | ret={arms[key]['mean_wt_ret_pct']:6.2f}% "
            f"| fin_KL={fk:.5f}b | gen_KL={gk:.5f}b | ood_KL={ok:.5f}b",
            flush=True,
        )

    sr = arms["vanilla_sr"]
    unc = arms["sr_hb_unclamped_0p1_20"]
    dmp = arms["sr_hb_damped_b0p5_0p5_4"]
    crs = arms["sr_hb_coarse_only_b1p0_1_4"]

    h1_t = prereg["preregistered_checks"]["H1_damped_sr_hb_beats_sr_on_frob_fin_and_gen_kl"]["targets"]
    h1_checks = {
        "grown_cut_vs_unclamped_ge_x": (unc["grown_blocks"] / max(dmp["grown_blocks"], 1)) >= h1_t["grown_cut_vs_unclamped_ge_x"],
        "frob_damped_lt_frob_sr": dmp["frob_err"] < sr["frob_err"],
        "fin_kl_damped_lt_fin_kl_sr": dmp["fin_kl_bits"] < sr["fin_kl_bits"],
        "gen_kl_damped_lt_gen_kl_sr": dmp["gen_kl_bits"] < sr["gen_kl_bits"],
        "wt_ret_damped_ge_pct": dmp["mean_wt_ret_pct"] >= h1_t["wt_ret_damped_ge_pct"],
        "shrunk_blocks_eq": dmp["shrunk_blocks"] == h1_t["shrunk_blocks_eq"],
    }
    h1_pass = all(h1_checks.values())

    h2_t = prereg["preregistered_checks"]["H2_coarse_only_attenuation_minimal_overflow"]["targets"]
    fin_cut_pct = 100.0 * (1.0 - crs["fin_kl_bits"] / max(sr["fin_kl_bits"], 1e-12))
    h2_checks = {
        "grown_cut_vs_unclamped_ge_x": (unc["grown_blocks"] / max(crs["grown_blocks"], 1)) >= h2_t["grown_cut_vs_unclamped_ge_x"],
        "frob_coarse_lt_frob_sr": crs["frob_err"] < sr["frob_err"],
        "fin_kl_reduction_vs_sr_pct_ge": fin_cut_pct >= h2_t["fin_kl_reduction_vs_sr_pct_ge"],
        "wt_ret_coarse_ge_pct": crs["mean_wt_ret_pct"] >= h2_t["wt_ret_coarse_ge_pct"],
        "shrunk_blocks_eq": crs["shrunk_blocks"] == h2_t["shrunk_blocks_eq"],
    }
    h2_pass = all(h2_checks.values())

    passed = int(h1_pass) + int(h2_pass)
    receipt: dict[str, Any] = {
        "schema_version": "cortex.v73_1_hb_overflow_cure.v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "git_head": _git_head(),
        "preregistration": {
            "path": "data/v73_1_preregistered_targets.json",
            "standalone_commit": "d02d955037f8b96bf2e750b27c0f0a7eecaabab9",
            "sha256": prereg_sha,
        },
        "hardware_contract": {"gpu_vram_mb": 0.0, "cpu_threads": 6},
        "summary": {"passed": passed, "total": 2, "all_pass": passed == 2},
        "checks": {
            "H1_damped_sr_hb_beats_sr_on_frob_fin_and_gen_kl": {"pass": h1_pass, "checks": h1_checks},
            "H2_coarse_only_attenuation_minimal_overflow": {"pass": h2_pass, "checks": h2_checks},
        },
        "derived": {
            "damped_grown_cut_vs_unclamped_x": round(unc["grown_blocks"] / max(dmp["grown_blocks"], 1), 2),
            "coarse_grown_cut_vs_unclamped_x": round(unc["grown_blocks"] / max(crs["grown_blocks"], 1), 2),
            "coarse_fin_kl_reduction_vs_sr_pct": round(fin_cut_pct, 2),
        },
        "arms": arms,
    }
    canon = json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode("utf-8")
    receipt["receipt_sha256"] = hashlib.sha256(canon).hexdigest()
    out_p = REPO_ROOT / "data" / "v73_1_hb_overflow_cure_proof.json"
    out_p.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"\n================ SEALED v73.1 RECEIPT: {passed}/2 PASS | SHA={receipt['receipt_sha256'][:16]} | {receipt['elapsed_sec']}s ================", flush=True)
    return 0 if passed == 2 else 1


if __name__ == "__main__":
    raise SystemExit(main())
