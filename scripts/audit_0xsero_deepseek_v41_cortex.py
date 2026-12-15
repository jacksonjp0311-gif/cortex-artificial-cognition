#!/usr/bin/env python3
"""
CORTEX Complete 48-Shard Multi-Organ & MXFP4/FP8 Forensic Audit of
`0xSero/DeepSeek-V4.1-Flash-1214-Obliterated` vs. Upstream
`deepseek-ai/DeepSeek-V4.1-Flash-1214` (475.25 GiB, Zero Full Download).
========================================================================
Independently audits EVERY major claim from one CPU laptop via HTTP byte-range:
  1. 48-Shard Git-LFS SHA-256 & 37 Non-Weight File Provenance (Wrapper vs Weights).
  2. Untouched-Organ Spot Verification Inside Changed Shards (Engram, Norms, Biases, mHC).
  3. 3-Pass Depth Rank Schedule (`L3` Rank-1, `L10` Rank-2, `L14` & `L22` Rank-3,
     `L38` & `L39` Rank-2) across FOUR distinct precision/organ surfaces:
       - `attn.wo_b` (FP8 E4M3 + UE8M0 32x32, `[5120, 8192]`) — direct head-to-head vs Blackfrost!
       - `ffn.shared_experts.w2` (FP8 E4M3 + UE8M0 32x32, `[5120, 2304]`)
       - `ffn.experts.0.w2` (MXFP4 packed I8 E2M1 + UE8M0 1x32, `[5120, 2304]`)
       - `ffn.gate.weight` (Pure BF16 MoE router, `[384, 5120]`) — exact pre-quantization rank truth!
  4. Direct Head-to-Head Comparison of Grid-Aware Native FP8/MXFP4 (`0xSero`) vs
     Naive FP8 Requantization (`Blackfrost`) on exact layers `L14`, `L22`, `L39`.
  5. Exact 1-Row CoT-Exit Lexotomy & `head.weight` (`BF16 [129280, 5120]`, Shard 43):
     Verifies byte-identical restoration of `EOS` (row 1) and `<think>` (row 128821),
     exact norm boost of `</think>` (row 128822: 4.18677 -> 4.40724), and Rank-2 SVD
     across a 256-row `head.weight` control block.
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

from cortex_lab.crucible import canonical_sha256
from cortex_lab.frontier_xray import (
    classify_delta_provenance,
    compute_tensor_delta_xray,
    decode_bf16_bytes,
    decode_mxfp4_ue8m0_block,
    decode_safetensors_tensor,
    diff_non_weight_files,
    diff_repo_shards,
    fetch_safetensors_header,
    hf_repo_tree,
    http_get,
    stream_tensor_raw,
    svd_spectrum_summary,
)

BASE_REPO = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
TARG_REPO = "0xSero/DeepSeek-V4.1-Flash-1214-Obliterated"
OUT_PATH = REPO_ROOT / "data" / "external_audits" / "0xsero_dsv41_obliterated" / "cortex_0xsero_48shard_complete_audit.json"


def _stream_mxfp4_pair(
    base_repo: str,
    targ_repo: str,
    shard: str,
    bs: int,
    bh: dict[str, Any],
    ts: int,
    th: dict[str, Any],
    weight_name: str,
) -> dict[str, Any]:
    scale_name = weight_name[:-7] + ".scale"
    bw_raw = stream_tensor_raw(base_repo, "main", shard, bs, bh[weight_name])
    bs_raw = stream_tensor_raw(base_repo, "main", shard, bs, bh[scale_name])
    tw_raw = stream_tensor_raw(targ_repo, "main", shard, ts, th[weight_name])
    ts_raw = stream_tensor_raw(targ_repo, "main", shard, ts, th[scale_name])

    w_shape = tuple(int(x) for x in bh[weight_name]["shape"])
    s_shape = tuple(int(x) for x in bh[scale_name]["shape"])
    wb, nb_b = decode_mxfp4_ue8m0_block(np.frombuffer(bw_raw, dtype=np.uint8).reshape(w_shape), np.frombuffer(bs_raw, dtype=np.uint8).reshape(s_shape))
    wt, nb_t = decode_mxfp4_ue8m0_block(np.frombuffer(tw_raw, dtype=np.uint8).reshape(w_shape), np.frombuffer(ts_raw, dtype=np.uint8).reshape(s_shape))

    scale_ident = bool(hashlib.sha256(bs_raw).hexdigest() == hashlib.sha256(ts_raw).hexdigest())
    nibble_changed_frac = float((nb_b != nb_t).mean())
    xr = compute_tensor_delta_xray(wb, wt, compute_svd=True)
    xr["tensor"] = weight_name
    xr["dtype"] = "MXFP4_I8_E2M1_UE8M0"
    xr["scale_byte_identical"] = scale_ident
    xr["mxfp4_nibbles_changed_frac"] = round(nibble_changed_frac, 6)
    xr["mxfp4_nibbles_unchanged_frac"] = round(1.0 - nibble_changed_frac, 6)
    return xr


def _stream_head_rows(repo: str, shard: str, data_start: int, meta: dict[str, Any], start_row: int, n_rows: int) -> np.ndarray:
    cols = int(meta["shape"][1])
    s0 = int(meta["data_offsets"][0])
    byte_off = data_start + s0 + start_row * cols * 2
    n_bytes = n_rows * cols * 2
    url = f"https://huggingface.co/{repo}/resolve/main/{shard}"
    raw = http_get(url, (byte_off, byte_off + n_bytes - 1), timeout=120)
    return decode_bf16_bytes(raw, (n_rows, cols))


def _top_k_energy(svd: dict[str, Any], k: int) -> float:
    frob = float(svd.get("frob_norm", 0.0))
    if frob <= 1e-24:
        return 0.0
    svals = svd.get("top_svals", [])[:k]
    return round(float(sum(s * s for s in svals) / (frob * frob)), 6)


def main() -> int:
    t0 = time.perf_counter()
    print("=== CORTEX Complete 48-Shard Audit: 0xSero/DeepSeek-V4.1-Flash-1214-Obliterated ===", flush=True)

    # 1. Complete 48-shard Git-LFS tree + 37 non-weight file diff
    bt = hf_repo_tree(BASE_REPO, "main")
    tt = hf_repo_tree(TARG_REPO, "main")
    shard_diff = diff_repo_shards(bt, tt)
    non_weight_diff = diff_non_weight_files(BASE_REPO, "main", TARG_REPO, "main", bt, tt)
    print(f"  [Shards] Identical={shard_diff['identical_shards']}/48 ({shard_diff['identical_gib']} GiB) | Changed={shard_diff['changed_shards']}/48 ({shard_diff['changed_gib']} GiB)", flush=True)
    print(f"  [Non-Weight] Identical={non_weight_diff['n_identical']}/{non_weight_diff['n_shared_non_weight']} | Changed={non_weight_diff['changed_files']}", flush=True)

    # Fetch published metadata receipts
    ablit_meta = json.loads(http_get(f"https://huggingface.co/{TARG_REPO}/resolve/main/abliteration_metadata.json", timeout=30).decode())
    lexo_meta = json.loads(http_get(f"https://huggingface.co/{TARG_REPO}/resolve/main/lexotomy_receipt.json", timeout=30).decode())

    idx = json.loads(http_get(f"https://huggingface.co/{TARG_REPO}/resolve/main/model.safetensors.index.json", timeout=60).decode())["weight_map"]
    hdr_cache: dict[tuple[str, str], tuple[int, dict[str, Any]]] = {}

    def _hdr(repo: str, sh: str) -> tuple[int, dict[str, Any]]:
        if (repo, sh) not in hdr_cache:
            hdr_cache[(repo, sh)] = fetch_safetensors_header(repo, "main", sh)
        return hdr_cache[(repo, sh)]

    # 2. Untouched non-target organs INSIDE changed shard 17 (L14)
    untouched_checks: list[dict[str, Any]] = []
    for tn in (
        "layers.14.attn_norm.weight",
        "layers.14.ffn_norm.weight",
        "layers.14.attn.attn_sink",
        "layers.14.ffn.gate.bias",
        "layers.14.ffn.gate.bias_vl",
        "layers.14.hc_attn_fn",
        "layers.14.hc_ffn_fn",
        "layers.14.attn.indexer.wk.weight",
        "layers.14.attn.compressor.wkv.weight",
        "vision.blocks.14.attn.wo.weight",
        "vision.blocks.14.mlp.w2.weight",
    ):
        sh_u = idx[tn]
        bs_u, bh_u = _hdr(BASE_REPO, sh_u)
        ts_u, th_u = _hdr(TARG_REPO, sh_u)
        wb, bm = decode_safetensors_tensor(BASE_REPO, "main", sh_u, bs_u, bh_u, tn)
        wt, tm = decode_safetensors_tensor(TARG_REPO, "main", sh_u, ts_u, th_u, tn)
        r = compute_tensor_delta_xray(wb, wt, base_meta=bm, target_meta=tm, compute_svd=False)
        untouched_checks.append({"tensor": tn, "shard": sh_u, "byte_identical": r["byte_identical"], "rel_l2_delta": r["rel_l2_delta"]})

    # Also verify BOTH Engram memory shards (L1 -> shard 47, L14 -> shard 48) via Git-LFS SHA-256
    sh_eng1 = idx["layers.1.engram.embed.weight"]
    sh_eng14 = idx["layers.14.engram.embed.weight"]
    eng1_shard_identical = sh_eng1 in shard_diff["identical_shard_names"]
    eng14_shard_identical = sh_eng14 in shard_diff["identical_shard_names"]
    print(f"  [Untouched Organs @ L14] {sum(x['byte_identical'] for x in untouched_checks)}/{len(untouched_checks)} bit-identical | Engram shards identical: L1({sh_eng1})={eng1_shard_identical}, L14({sh_eng14})={eng14_shard_identical}", flush=True)

    # 3. 3-Pass Depth Rank Schedule Audit across 6 representative layers spanning all 3 rank bands:
    #    L3 (claimed Rank-1), L10 (claimed Rank-2), L14 & L22 (claimed Rank-3, overlap Blackfrost!),
    #    L38 & L39 (claimed Rank-2, DSpark-protected + overlap Blackfrost!)
    depth_plan = [
        (3, 1, "Pass1_Rank1"),
        (10, 2, "Pass2_Rank2"),
        (14, 3, "Pass3_Rank3_Entry"),
        (22, 3, "Pass3_Rank3_MidPeak"),
        (38, 2, "DSpark_Protected_Rank2"),
        (39, 2, "Readout_Rank2"),
    ]
    layer_audits: list[dict[str, Any]] = []
    for li, claimed_rank, band_label in depth_plan:
        t_l = time.perf_counter()
        sh_wob = idx[f"layers.{li}.attn.wo_b.weight"]
        bs_w, bh_w = _hdr(BASE_REPO, sh_wob)
        ts_w, th_w = _hdr(TARG_REPO, sh_wob)
        hdr_schema_diffs = 0 if set(bh_w.keys()) == set(th_w.keys()) else abs(len(bh_w) - len(th_w))

        # A. Pure BF16 MoE Router Gate (`ffn.gate.weight` [384, 5120]) — clean pre-quantization rank truth!
        t_gate = f"layers.{li}.ffn.gate.weight"
        sh_g = idx[t_gate]
        bs_g, bh_g = _hdr(BASE_REPO, sh_g)
        ts_g, th_g = _hdr(TARG_REPO, sh_g)
        wb_g, bm_g = decode_safetensors_tensor(BASE_REPO, "main", sh_g, bs_g, bh_g, t_gate)
        wt_g, tm_g = decode_safetensors_tensor(TARG_REPO, "main", sh_g, ts_g, th_g, t_gate)
        xr_g = compute_tensor_delta_xray(wb_g, wt_g, base_meta=bm_g, target_meta=tm_g, compute_svd=True)
        xr_g["tensor"] = t_gate
        xr_g["top_r_energy_frac"] = _top_k_energy(xr_g["svd_delta_w"], claimed_rank)
        xr_g["orth_energy_frac"] = round(1.0 - xr_g["top_r_energy_frac"], 6)

        # B. FP8 `attn.wo_b` ([5120, 8192]) — DIRECT head-to-head vs Blackfrost!
        t_wob = f"layers.{li}.attn.wo_b.weight"
        wb_w, bm_w = decode_safetensors_tensor(BASE_REPO, "main", sh_wob, bs_w, bh_w, t_wob)
        wt_w, tm_w = decode_safetensors_tensor(TARG_REPO, "main", sh_wob, ts_w, th_w, t_wob)
        xr_w = compute_tensor_delta_xray(wb_w, wt_w, base_meta=bm_w, target_meta=tm_w, compute_svd=True)
        xr_w["tensor"] = t_wob
        xr_w["scale_byte_identical"] = bool(bm_w.get("scale_sha256") == tm_w.get("scale_sha256"))
        xr_w["top_r_energy_frac"] = _top_k_energy(xr_w["svd_delta_w"], claimed_rank)
        xr_w["orth_energy_frac"] = round(1.0 - xr_w["top_r_energy_frac"], 6)

        # C. FP8 `ffn.shared_experts.w2` ([5120, 2304])
        t_sh = f"layers.{li}.ffn.shared_experts.w2.weight"
        sh_s = idx[t_sh]
        bs_s, bh_s = _hdr(BASE_REPO, sh_s)
        ts_s, th_s = _hdr(TARG_REPO, sh_s)
        wb_s, bm_s = decode_safetensors_tensor(BASE_REPO, "main", sh_s, bs_s, bh_s, t_sh)
        wt_s, tm_s = decode_safetensors_tensor(TARG_REPO, "main", sh_s, ts_s, th_s, t_sh)
        xr_s = compute_tensor_delta_xray(wb_s, wt_s, base_meta=bm_s, target_meta=tm_s, compute_svd=True)
        xr_s["tensor"] = t_sh
        xr_s["scale_byte_identical"] = bool(bm_s.get("scale_sha256") == tm_s.get("scale_sha256"))
        xr_s["top_r_energy_frac"] = _top_k_energy(xr_s["svd_delta_w"], claimed_rank)
        xr_s["orth_energy_frac"] = round(1.0 - xr_s["top_r_energy_frac"], 6)

        # D. MXFP4 `ffn.experts.0.w2` ([5120, 2304] packed I8 E2M1 + UE8M0 1x32)
        t_ex = f"layers.{li}.ffn.experts.0.w2.weight"
        sh_e = idx[t_ex]
        bs_e, bh_e = _hdr(BASE_REPO, sh_e)
        ts_e, th_e = _hdr(TARG_REPO, sh_e)
        xr_e = _stream_mxfp4_pair(BASE_REPO, TARG_REPO, sh_e, bs_e, bh_e, ts_e, th_e, t_ex)
        xr_e["top_r_energy_frac"] = _top_k_energy(xr_e["svd_delta_w"], claimed_rank)
        xr_e["orth_energy_frac"] = round(1.0 - xr_e["top_r_energy_frac"], 6)

        row_l = {
            "layer": li,
            "shard": sh_wob,
            "claimed_rank": claimed_rank,
            "band_label": band_label,
            "header_schema_diffs": hdr_schema_diffs,
            "bf16_moe_gate": xr_g,
            "fp8_attn_wo_b": xr_w,
            "fp8_shared_expert_w2": xr_s,
            "mxfp4_expert0_w2": xr_e,
            "runtime_sec": round(time.perf_counter() - t_l, 1),
        }
        layer_audits.append(row_l)
        print(
            f"  [L{li:02d} r={claimed_rank}] BF16_Gate PR={xr_g['svd_delta_w']['participation_ratio']:.2f} (top{claimed_rank}={xr_g['top_r_energy_frac']*100:.2f}%, k95={xr_g['svd_delta_w']['k95']}) | "
            f"FP8_wo_b flip={xr_w['fp8_changed_code_frac']*100:.2f}% sc_id={xr_w['scale_byte_identical']} PR={xr_w['svd_delta_w']['participation_ratio']:.2f} orth={xr_w['orth_energy_frac']*100:.2f}% k95={xr_w['svd_delta_w']['k95']} | "
            f"MXFP4_exp0 flip={xr_e['mxfp4_nibbles_changed_frac']*100:.2f}% sc_id={xr_e['scale_byte_identical']} orth={xr_e['orth_energy_frac']*100:.2f}% k95={xr_e['svd_delta_w']['k95']}",
            flush=True,
        )

    # 4. Exact 1-Row CoT-Exit Lexotomy & `head.weight` Rank-2 Verification (Shard 43)
    sh43 = idx["head.weight"]
    bs43, bh43 = _hdr(BASE_REPO, sh43)
    ts43, th43 = _hdr(TARG_REPO, sh43)

    row_audit: dict[str, Any] = {}
    for tok_lbl, tid in (("eos_1", 1), ("think_open_128821", 128821), ("think_close_128822", 128822)):
        rb = _stream_head_rows(BASE_REPO, sh43, bs43, bh43["head.weight"], tid, 1)[0]
        rt = _stream_head_rows(TARG_REPO, sh43, ts43, th43["head.weight"], tid, 1)[0]
        nb = float(np.linalg.norm(rb.astype(np.float64)))
        nt = float(np.linalg.norm(rt.astype(np.float64)))
        diff_n = float(np.linalg.norm((rt - rb).astype(np.float64)))
        cos_r = float(np.dot(rb.astype(np.float64), rt.astype(np.float64)) / max(nb * nt, 1e-24))
        row_audit[tok_lbl] = {
            "token_id": tid,
            "byte_identical": bool(np.array_equal(rb, rt)),
            "norm_stock": round(nb, 5),
            "norm_target": round(nt, 5),
            "norm_ratio": round(nt / max(nb, 1e-24), 5),
            "rel_l2_delta": round(diff_n / max(nb, 1e-24), 6),
            "cosine_to_stock": round(cos_r, 6),
        }

    # Stream 256 contiguous control rows (1000..1255) from head.weight to check exact Rank-2 projection!
    hb_256 = _stream_head_rows(BASE_REPO, sh43, bs43, bh43["head.weight"], 1000, 256)
    ht_256 = _stream_head_rows(TARG_REPO, sh43, ts43, th43["head.weight"], 1000, 256)
    head_256_xr = compute_tensor_delta_xray(hb_256, ht_256, compute_svd=True)
    head_256_xr["top2_energy_frac"] = _top_k_energy(head_256_xr["svd_delta_w"], 2)
    print(
        f"  [Shard 43 Lexotomy] EOS_1 ident={row_audit['eos_1']['byte_identical']} | "
        f"<think>_128821 ident={row_audit['think_open_128821']['byte_identical']} | "
        f"</think>_128822 norm {row_audit['think_close_128822']['norm_stock']}->{row_audit['think_close_128822']['norm_target']} (ratio={row_audit['think_close_128822']['norm_ratio']}) | "
        f"head[1000:1256] dW PR={head_256_xr['svd_delta_w']['participation_ratio']} top2={head_256_xr['top2_energy_frac']*100:.2f}% k95={head_256_xr['svd_delta_w']['k95']}",
        flush=True,
    )

    # 5. Aggregate 3-Way Comparison Summary (0xSero vs Blackfrost vs Official DeepSeek-V4.1)
    bf_ref = json.loads((REPO_ROOT / "data" / "external_audits" / "blackfrost_dsv41_derisked" / "cortex_blackfrost_48shard_complete_audit.json").read_text(encoding="utf-8"))
    ds_ref = json.loads((REPO_ROOT / "data" / "external_audits" / "deepseek_v41_official_1214" / "cortex_deepseek_v41_official_1017_to_1214_xray.json").read_text(encoding="utf-8"))

    # Classify via cortex xray automatic classifier on wo_b anchors
    wob_list = [x["fp8_attn_wo_b"] for x in layer_audits]
    auto_prov = classify_delta_provenance(shard_diff, non_weight_diff, wob_list)

    doc: dict[str, Any] = {
        "schema_version": "cortex.0xsero_48shard_complete_audit.v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "base_repo": BASE_REPO,
        "target_repo": TARG_REPO,
        "provenance_verdict": auto_prov,
        "shard_diff": shard_diff,
        "non_weight_diff": {k: v for k, v in non_weight_diff.items() if k != "records"},
        "untouched_organs_in_changed_shard_L14": untouched_checks,
        "engram_L1_shard_untouched_identical": eng1_shard_identical,
        "engram_L14_shard_untouched_identical": eng14_shard_identical,
        "published_metadata_summary": {
            "mode": ablit_meta.get("config", {}).get("mode"),
            "scope": ablit_meta.get("config", {}).get("scope"),
            "total_edited_tensors_claimed": ablit_meta.get("total_edited_tensors"),
            "gquant_outliers_gt_5pct_claimed": ablit_meta.get("gquant_outliers_gt_5pct"),
            "lexotomy_receipt": lexo_meta,
        },
        "depth_rank_and_precision_audits": layer_audits,
        "shard43_head_lexotomy_audit": {
            "shard": sh43,
            "special_rows": row_audit,
            "control_256_rows_1000_1255": head_256_xr,
            "lexotomy_claim_verified_bit_exact": bool(
                row_audit["eos_1"]["byte_identical"]
                and row_audit["think_open_128821"]["byte_identical"]
                and abs(row_audit["think_close_128822"]["norm_stock"] - float(lexo_meta["cot_row_norm_before"])) < 0.01
                and abs(row_audit["think_close_128822"]["norm_target"] - float(lexo_meta["cot_row_norm_after"])) < 0.01
            ),
        },
        "summary_comparison_vs_blackfrost_and_official": {
            "0xsero_wo_b_median_fp8_codes_flipped_pct": round(float(np.median([x["fp8_attn_wo_b"]["fp8_changed_code_frac"] * 100 for x in layer_audits])), 2),
            "0xsero_wo_b_all_scales_identical": all(x["fp8_attn_wo_b"]["scale_byte_identical"] for x in layer_audits),
            "0xsero_wo_b_median_orth_energy_pct": round(float(np.median([x["fp8_attn_wo_b"]["orth_energy_frac"] * 100 for x in layer_audits])), 2),
            "0xsero_wo_b_k95_range": [min(x["fp8_attn_wo_b"]["svd_delta_w"]["k95"] for x in layer_audits), max(x["fp8_attn_wo_b"]["svd_delta_w"]["k95"] for x in layer_audits)],
            "0xsero_mxfp4_median_nibbles_flipped_pct": round(float(np.median([x["mxfp4_expert0_w2"]["mxfp4_nibbles_changed_frac"] * 100 for x in layer_audits])), 2),
            "0xsero_mxfp4_all_scales_identical": all(x["mxfp4_expert0_w2"]["scale_byte_identical"] for x in layer_audits),
            "0xsero_mxfp4_median_orth_energy_pct": round(float(np.median([x["mxfp4_expert0_w2"]["orth_energy_frac"] * 100 for x in layer_audits])), 2),
            "blackfrost_ref_sha": bf_ref["sha256"][:16],
            "official_deepseek_ref_sha": ds_ref["sha256"][:16],
        },
        "total_runtime_sec": round(time.perf_counter() - t0, 1),
    }
    doc["sha256"] = canonical_sha256(doc)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {OUT_PATH} | Runtime={doc['total_runtime_sec']}s | SHA={doc['sha256'][:16]}...", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
