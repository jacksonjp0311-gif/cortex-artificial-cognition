#!/usr/bin/env python3
"""
CORTEX Official Frontier X-Ray:
`deepseek-ai/DeepSeek-V4.1-Flash-1017` -> `deepseek-ai/DeepSeek-V4.1-Flash-1214`
================================================================================
Zero 950 GB download! Uses the reusable `cortex_lab.frontier_xray` engine to
perform an organ-by-organ byte-level & full-spectrum SVD audit of DeepSeek AI's
official Dec 14, 2026 release (`DeepSeek-V4.1-Flash-1214`, MIT) against its
direct predecessor (`DeepSeek-V4.1-Flash-1017`, MIT):

  1. All 48/48 shards Git-LFS SHA-256 diff + all shared config/template/tokenizer
     byte-exact diffs (including `chat_template.jinja` & `encoding/encoding.py`).
  2. Full 40-layer (`L0..L39`) depth scan of lightweight architectural organs:
       - `attn_norm`, `ffn_norm` (`BF16`)
       - `attn.attn_sink` (`F32`, 64 heads)
       - `ffn.gate.bias` & `ffn.gate.bias_vl` (`F32`, 384 MoE experts)
       - `hc_attn_base` & `hc_ffn_base` (`F32`, 4-lane mHC Sinkhorn hyper-connections)
  3. 8-layer depth sweep (`L0, L5, L10, L14, L20, L27, L33, L39`) of heavy matrices
     with full exact SVD on `DeltaW = W_1214 - W_1017`:
       - Attention `wq_a` (`F8_E4M3`, `[1280, 5120]`)
       - MoE Router `ffn.gate.weight` (`BF16`, `[384, 5120]`)
       - mHC Dynamic Router `hc_attn_fn` & `hc_ffn_fn` (`F32`, `[24, 20480]`)
  4. 5-layer depth anchors (`L0, L14, L20, L30, L39`) of `attn.wo_b` (`F8_E4M3`,
     `[5120, 8192]`, `40 MB`) with FULL 5,120x5,120 SVD on both `W_1214` and `DeltaW`!
  5. Cross-organ check on:
       - Vision Tower (`vision.blocks.{0, 15, 31}`)
       - Engram Memory (`layers.{1, 14}.engram.{q_weight, k_weight}` + 8 MB byte-slice
         check of BOTH 93.75 GB `engram.embed.weight` tables!)
       - DSpark 5-Token Speculative MTP (`mtp.{0, 1, 2}.ffn.gate.weight` + `mtp.0.attn.wo_b.weight`)
       - Final RMSNorm (`norm.weight`)
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cortex_lab.crucible import canonical_sha256  # noqa: E402
from cortex_lab.frontier_xray import (  # noqa: E402
    compute_tensor_delta_xray,
    decode_safetensors_tensor,
    diff_non_weight_files,
    diff_repo_shards,
    fetch_safetensors_header,
    hf_repo_tree,
    http_get,
    stream_tensor_raw,
)

BASE_REPO = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
TARGET_REPO = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
OUT_DIR = REPO_ROOT / "data" / "external_audits" / "deepseek_v41_official_1214"


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"=== CORTEX Official Frontier X-Ray: {BASE_REPO} -> {TARGET_REPO} ===", flush=True)

    # 1. Full 48-shard & non-weight metadata diff
    print("  [1/5] Diffing 48 shards & all config/template/tokenizer files...", flush=True)
    b_tree = hf_repo_tree(BASE_REPO, "main")
    t_tree = hf_repo_tree(TARGET_REPO, "main")
    shard_diff = diff_repo_shards(b_tree, t_tree)
    non_w_diff = diff_non_weight_files(BASE_REPO, "main", TARGET_REPO, "main", b_tree, t_tree)
    print(
        f"    Shards: {shard_diff['total_shards']} total | {shard_diff['identical_shards']} identical | "
        f"{shard_diff['changed_shards']} changed | Non-weight changed: {non_w_diff['changed_files']}",
        flush=True,
    )

    idx_b = json.loads(http_get(f"https://huggingface.co/{BASE_REPO}/resolve/main/model.safetensors.index.json").decode())["weight_map"]
    idx_t = json.loads(http_get(f"https://huggingface.co/{TARGET_REPO}/resolve/main/model.safetensors.index.json").decode())["weight_map"]

    # Cache safetensors headers per (repo, shard) so each shard header is fetched at most ONCE!
    hdr_cache: dict[tuple[str, str], tuple[int, dict[str, Any]]] = {}

    def _get_hdr(repo: str, shard: str) -> tuple[int, dict[str, Any]]:
        k = (repo, shard)
        if k not in hdr_cache:
            hdr_cache[k] = fetch_safetensors_header(repo, "main", shard)
        return hdr_cache[k]

    def _compare_tensor(tname: str, compute_svd: bool = False) -> dict[str, Any]:
        sb, st = idx_b[tname], idx_t[tname]
        b_start, b_hdr = _get_hdr(BASE_REPO, sb)
        t_start, t_hdr = _get_hdr(TARGET_REPO, st)
        wb, bm = decode_safetensors_tensor(BASE_REPO, "main", sb, b_start, b_hdr, tname)
        wt, tm = decode_safetensors_tensor(TARGET_REPO, "main", st, t_start, t_hdr, tname)
        res = compute_tensor_delta_xray(wb, wt, base_meta=bm, target_meta=tm, compute_svd=compute_svd)
        res["tensor"] = tname
        return res

    # 2. Full 40-layer lightweight organ profile (L0..L39)
    print("  [2/5] Scanning ALL 40 layers (L0..L39) lightweight organs (norms, sinks, MoE biases, mHC bases)...", flush=True)
    depth_40_profile: list[dict[str, Any]] = []
    for li in range(40):
        row: dict[str, Any] = {"layer": li}
        for tag, suf in (
            ("attn_norm", "attn_norm.weight"),
            ("ffn_norm", "ffn_norm.weight"),
            ("attn_sink", "attn.attn_sink"),
            ("hc_attn_base", "hc_attn_base"),
            ("hc_ffn_base", "hc_ffn_base"),
            ("moe_gate_bias", "ffn.gate.bias"),
            ("moe_gate_bias_vl", "ffn.gate.bias_vl"),
        ):
            tk = f"layers.{li}.{suf}"
            if tk in idx_t and tk in idx_b:
                c = _compare_tensor(tk, compute_svd=False)
                row[tag] = {"rel_l2": c["rel_l2_delta"], "cos": c["cosine"], "byte_identical": c["byte_identical"]}
        depth_40_profile.append(row)
        if li in (0, 10, 20, 30, 39):
            print(
                f"    [L{li:02d}] attn_norm={row['attn_norm']['rel_l2']*100:.2f}% | "
                f"sink={row['attn_sink']['rel_l2']*100:.2f}% | "
                f"hc_attn={row['hc_attn_base']['rel_l2']*100:.2f}% | "
                f"moe_bias={row.get('moe_gate_bias',{}).get('rel_l2',0)*100:.2f}%",
                flush=True,
            )

    # 3. 8-layer heavy matrix + SVD sweep (Attention wq_a, MoE Router gate, mHC dynamic fn!)
    print("  [3/5] Running 8-layer heavy organ + exact SVD sweep (wq_a, MoE gate, mHC fn)...", flush=True)
    heavy_layers = [0, 5, 10, 14, 20, 27, 33, 39]
    heavy_sweep: dict[str, list[dict[str, Any]]] = {"attn_wq_a": [], "moe_gate_weight": [], "mhc_attn_fn": [], "mhc_ffn_fn": []}
    for li in heavy_layers:
        for organ, suf in (
            ("attn_wq_a", "attn.wq_a.weight"),
            ("moe_gate_weight", "ffn.gate.weight"),
            ("mhc_attn_fn", "hc_attn_fn"),
            ("mhc_ffn_fn", "hc_ffn_fn"),
        ):
            tk = f"layers.{li}.{suf}"
            if tk not in idx_t or tk not in idx_b:
                continue
            r = _compare_tensor(tk, compute_svd=True)
            r["layer"] = li
            heavy_sweep[organ].append(r)
        la = heavy_sweep["attn_wq_a"][-1]
        lg = heavy_sweep["moe_gate_weight"][-1] if heavy_sweep["moe_gate_weight"] and heavy_sweep["moe_gate_weight"][-1]["layer"] == li else None
        lh = heavy_sweep["mhc_attn_fn"][-1]
        lg_str = f"{lg['rel_l2_delta']*100:.2f}% PR={lg['svd_delta_w']['participation_ratio']}" if lg else "dense"
        print(
            f"    [L{li:02d}] wq_a: RelL2={la['rel_l2_delta']*100:.2f}% PR(dW)={la['svd_delta_w']['participation_ratio']} "
            f"(k95={la['svd_delta_w']['k95']}/{la['svd_delta_w']['min_dim']}) | "
            f"MoE_gate: {lg_str} | "
            f"mHC_fn: RelL2={lh['rel_l2_delta']*100:.2f}%",
            flush=True,
        )

    # 4. 5-layer full 5120x5120 SVD anchors on attn.wo_b (40 MB F8_E4M3!)
    print("  [4/5] Running 5-layer full 5120x5120 SVD anchors on attn.wo_b (L0, L14, L20, L30, L39)...", flush=True)
    wo_b_anchors: list[dict[str, Any]] = []
    for li in (0, 14, 20, 30, 39):
        t_l = time.perf_counter()
        r = _compare_tensor(f"layers.{li}.attn.wo_b.weight", compute_svd=True)
        r["layer"] = li
        r["runtime_sec"] = round(time.perf_counter() - t_l, 1)
        wo_b_anchors.append(r)
        sd = r["svd_delta_w"]
        sw = r["svd_target_weight"]
        print(
            f"    [wo_b L{li:02d} ({r['runtime_sec']}s)] RelL2={r['rel_l2_delta']*100:.2f}% Cos={r['cosine']:.5f} "
            f"CodesFlipped={r.get('fp8_changed_code_frac',0)*100:.1f}% | "
            f"dW SVD: PR={sd['participation_ratio']} ({sd['pr_over_dim']*100:.1f}% of 5120) k50={sd['k50']} k95={sd['k95']} | "
            f"W_1214 ThinShell PR={sw['participation_ratio']} ({sw['pr_over_dim']*100:.1f}%)",
            flush=True,
        )

    # 5. Cross-organ check: Vision Tower, Engram Memory (incl. 8 MB slice of 93.75 GB embed tables!), DSpark MTP, Final Norm
    print("  [5/5] X-Raying Vision Tower, Engram Memory (L1/L14 + 8MB slice of 187.5GB tables), DSpark MTP & Final Norm...", flush=True)
    cross_organs: dict[str, Any] = {}
    for label, tname, do_svd in (
        ("final_norm", "norm.weight", False),
        ("vision_L0_wqkv", "vision.blocks.0.attn.wqkv.weight", True),
        ("vision_L15_mlp_w1", "vision.blocks.15.mlp.w1.weight", True),
        ("vision_L31_attn_wo", "vision.blocks.31.attn.wo.weight", True),
        ("engram_L1_q", "layers.1.engram.q_weight", False),
        ("engram_L1_k", "layers.1.engram.k_weight", False),
        ("engram_L14_q", "layers.14.engram.q_weight", False),
        ("engram_L14_k", "layers.14.engram.k_weight", False),
        ("mtp0_moe_gate", "mtp.0.ffn.gate.weight", True),
        ("mtp1_moe_gate", "mtp.1.ffn.gate.weight", True),
        ("mtp2_moe_gate", "mtp.2.ffn.gate.weight", True),
        ("mtp0_attn_wo_b", "mtp.0.attn.wo_b.weight", True),
    ):
        if tname in idx_b and tname in idx_t:
            r = _compare_tensor(tname, compute_svd=do_svd)
            cross_organs[label] = r
            svd_tag = f" PR(dW)={r['svd_delta_w']['participation_ratio']}" if "svd_delta_w" in r else ""
            print(
                f"    [{label:20s}] byte_ident={str(r['byte_identical']):5s} "
                f"RelL2={r['rel_l2_delta']*100:.3f}% Cos={r['cosine']:.6f}{svd_tag}",
                flush=True,
            )

    # 8 MB deterministic slice check of BOTH 93.75 GB Engram embedding tables!
    engram_table_slices: dict[str, Any] = {}
    for li in (1, 14):
        tk = f"layers.{li}.engram.embed.weight"
        sb, st = idx_b[tk], idx_t[tk]
        b_start, b_hdr = _get_hdr(BASE_REPO, sb)
        t_start, t_hdr = _get_hdr(TARGET_REPO, st)
        b_slice = stream_tensor_raw(BASE_REPO, "main", sb, b_start, b_hdr[tk], max_bytes=8 * 1024 * 1024)
        t_slice = stream_tensor_raw(TARGET_REPO, "main", st, t_start, t_hdr[tk], max_bytes=8 * 1024 * 1024)
        bc = np.frombuffer(b_slice, dtype=np.uint8)
        tc = np.frombuffer(t_slice, dtype=np.uint8)
        chg = float((bc != tc).mean())
        engram_table_slices[f"L{li}_engram_embed_8mb_head_slice"] = {
            "tensor": tk,
            "full_tensor_gib": round((t_hdr[tk]["data_offsets"][1] - t_hdr[tk]["data_offsets"][0]) / (1024 ** 3), 2),
            "slice_bytes": len(b_slice),
            "slice_byte_identical": hashlib.sha256(b_slice).hexdigest() == hashlib.sha256(t_slice).hexdigest(),
            "fp8_codes_changed_frac": round(chg, 5),
        }
        print(
            f"    [Engram Table L{li} (93.75 GiB, 8 MB head slice)] "
            f"byte_ident={engram_table_slices[f'L{li}_engram_embed_8mb_head_slice']['slice_byte_identical']} "
            f"FP8_codes_changed={chg*100:.2f}%",
            flush=True,
        )

    # Summarize organ-level drift ranking!
    organ_summary = {
        "vision_tower_mean_rel_l2": round(float(np.mean([cross_organs[k]["rel_l2_delta"] for k in ("vision_L0_wqkv", "vision_L15_mlp_w1", "vision_L31_attn_wo") if k in cross_organs])), 5),
        "vision_tower_all_byte_identical": all(cross_organs[k]["byte_identical"] for k in ("vision_L0_wqkv", "vision_L15_mlp_w1", "vision_L31_attn_wo") if k in cross_organs),
        "engram_qk_mean_rel_l2": round(float(np.mean([cross_organs[k]["rel_l2_delta"] for k in ("engram_L1_q", "engram_L1_k", "engram_L14_q", "engram_L14_k") if k in cross_organs])), 5),
        "attn_wo_b_mean_rel_l2": round(float(np.mean([r["rel_l2_delta"] for r in wo_b_anchors])), 5),
        "attn_wo_b_mean_dw_pr_over_d": round(float(np.mean([r["svd_delta_w"]["pr_over_dim"] for r in wo_b_anchors])), 4),
        "attn_wq_a_mean_rel_l2": round(float(np.mean([r["rel_l2_delta"] for r in heavy_sweep["attn_wq_a"]])), 5),
        "moe_gate_mean_rel_l2": round(float(np.mean([r["rel_l2_delta"] for r in heavy_sweep["moe_gate_weight"]])), 5),
        "mhc_attn_fn_mean_rel_l2": round(float(np.mean([r["rel_l2_delta"] for r in heavy_sweep["mhc_attn_fn"]])), 5),
        "mhc_ffn_fn_mean_rel_l2": round(float(np.mean([r["rel_l2_delta"] for r in heavy_sweep["mhc_ffn_fn"]])), 5),
        "mtp_gate_mean_rel_l2": round(float(np.mean([cross_organs[k]["rel_l2_delta"] for k in ("mtp0_moe_gate", "mtp1_moe_gate", "mtp2_moe_gate") if k in cross_organs])), 5),
        "mtp0_wo_b_rel_l2": cross_organs.get("mtp0_attn_wo_b", {}).get("rel_l2_delta"),
        "attn_sink_40L_mean_rel_l2": round(float(np.mean([r["attn_sink"]["rel_l2"] for r in depth_40_profile if "attn_sink" in r])), 5),
        "attn_norm_40L_mean_rel_l2": round(float(np.mean([r["attn_norm"]["rel_l2"] for r in depth_40_profile if "attn_norm" in r])), 5),
        "early_L0_L13_norm_mean_rel_l2": round(float(np.mean([r["attn_norm"]["rel_l2"] for r in depth_40_profile[:14] if "attn_norm" in r])), 5),
        "late_L14_L39_norm_mean_rel_l2": round(float(np.mean([r["attn_norm"]["rel_l2"] for r in depth_40_profile[14:] if "attn_norm" in r])), 5),
    }

    receipt: dict[str, Any] = {
        "schema_version": "cortex.official_frontier_xray.deepseek_v41_1017_to_1214.v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "base_repo": BASE_REPO,
        "target_repo": TARGET_REPO,
        "shard_diff": shard_diff,
        "non_weight_diff": non_w_diff,
        "organ_drift_summary": organ_summary,
        "depth_40_lightweight_profile": depth_40_profile,
        "heavy_8_layer_svd_sweep": heavy_sweep,
        "wo_b_5_layer_5120_svd_anchors": wo_b_anchors,
        "cross_organ_checks": cross_organs,
        "engram_187gib_table_slices": engram_table_slices,
        "total_runtime_sec": round(time.perf_counter() - t0, 1),
    }
    receipt["sha256"] = canonical_sha256(receipt)
    out_p = OUT_DIR / "cortex_deepseek_v41_official_1017_to_1214_xray.json"
    out_p.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print("\n=== OFFICIAL DEEPSEEK-V4.1-FLASH-1214 ORGAN X-RAY SEALED ===", flush=True)
    print(json.dumps(organ_summary, indent=2), flush=True)
    print(f"[SAVED] {out_p} | Runtime={receipt['total_runtime_sec']}s | SHA={receipt['sha256'][:16]}...", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
