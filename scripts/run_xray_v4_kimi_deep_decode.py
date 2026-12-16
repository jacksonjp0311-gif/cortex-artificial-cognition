#!/usr/bin/env python3
"""
CORTEX Frontier Weight X-Ray v4.0 — Static Weight Reverse-Engineering Engine Demo:
Exact Per-Direction Surgery Strength (`alpha_hat`, `R^2_proj`), Merge/Sparsity Fingerprinting,
AND Static Logit-Lens Concept Decoding (`lm_head @ (rms_norm_w * u_k)`) on 2.8T Kimi-K3.1-Pro!
==============================================================================================
ZERO GPU, ZERO LIVE INFERENCE, ZERO FULL DOWNLOAD (~90s on one CPU laptop!).
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cortex_lab.crucible import canonical_sha256
from cortex_lab.frontier_xray import (
    decode_safetensors_tensor,
    decode_subspace_via_logit_lens_stream,
    decompose_surgery_operator,
    fetch_safetensors_header,
    fingerprint_merge_and_sparsity,
)
from scripts.run_obliteratus_kimi_k31_xray import BASE_REPO, TARGET_REPO, load_kimi_tiktoken_vocab


def main() -> int:
    t0 = time.perf_counter()
    print(f"=== CORTEX Frontier X-Ray v4.0 Deep Reverse-Engineering: {BASE_REPO} -> {TARGET_REPO} ===", flush=True)

    # 1. Exact Surgery Operator & Alpha Recovery on L1 (`routed_expert_up_proj`) + L92 (`routed_expert_up_proj` & `o_proj`)
    targets = [
        ("L1.routed_expert_up_proj", "model-00002-of-000096.safetensors", "language_model.model.layers.1.block_sparse_moe.routed_expert_up_proj.weight"),
        ("L92.routed_expert_up_proj", "model-00093-of-000096.safetensors", "language_model.model.layers.92.block_sparse_moe.routed_expert_up_proj.weight"),
        ("L92.o_proj", "model-00093-of-000096.safetensors", "language_model.model.layers.92.self_attn.o_proj.weight"),
    ]
    hdr_cache_b: dict[str, Any] = {}
    hdr_cache_t: dict[str, Any] = {}
    op_results: dict[str, Any] = {}
    u_l92_oproj = None

    for label, sh, tname in targets:
        ts0 = time.perf_counter()
        if sh not in hdr_cache_b:
            hdr_cache_b[sh] = fetch_safetensors_header(BASE_REPO, "main", sh)
            hdr_cache_t[sh] = fetch_safetensors_header(TARGET_REPO, "main", sh)
        bs, bh = hdr_cache_b[sh]
        ts, th = hdr_cache_t[sh]
        wb, _ = decode_safetensors_tensor(BASE_REPO, "main", sh, bs, bh, tname)
        wt, _ = decode_safetensors_tensor(TARGET_REPO, "main", sh, ts, th, tname)
        op = decompose_surgery_operator(wb, wt, n_dirs=16)
        mf = fingerprint_merge_and_sparsity(wb, wt)
        if label == "L92.o_proj":
            u_l92_oproj = op["u_top"][:, :6].copy()
        op_clean = {k: v for k, v in op.items() if k != "u_top"}
        op_results[label] = {"operator": op_clean, "merge_fingerprint": mf, "seconds": round(time.perf_counter() - ts0, 2)}
        print(
            f"\n  [{label}] ({op_results[label]['seconds']}s) class={op['operator_class']} | "
            f"med_R2={op['top8_median_r2_projection']:.4f} | med_alpha={op['top8_median_alpha']:.4f} | "
            f"style={mf['merge_or_edit_style']} (med_row_ratio={mf['median_row_norm_ratio']:.5f}, zero_diff={mf['exact_zero_diff_frac']*100:.2f}%)",
            flush=True,
        )
        for d in op["per_direction"][:12]:
            print(
                f"    dir#{d['dir_index']:2d}: sval={d['sval']:6.4f} | alpha_hat={d['alpha_hat']:7.4f} | "
                f"R2_proj={d['r2_projection']:.4f} | surviving_norm={d['surviving_norm_ratio']:.4f}",
                flush=True,
            )

    # 2. Static Logit-Lens Concept Decoder on Top-6 Surgical Directions Removed from L92.o_proj!
    print("\n  [Logit-Lens] Fetching final RMSNorm weight + streaming 163,840-row lm_head to decode L92 removed concepts...", flush=True)
    sh94 = "model-00094-of-000096.safetensors"
    bs94, bh94 = fetch_safetensors_header(BASE_REPO, "main", sh94)
    norm_w, _ = decode_safetensors_tensor(BASE_REPO, "main", sh94, bs94, bh94, "language_model.model.norm.weight")
    vocab_map = load_kimi_tiktoken_vocab(TARGET_REPO)

    concept_decode = decode_subspace_via_logit_lens_stream(
        BASE_REPO, "main", sh94, bs94, bh94["language_model.lm_head.weight"],
        u_l92_oproj, vocab_map, norm_weight=norm_w, top_k_tokens=15, rows_per_chunk=4096, max_workers=6,
    )
    print(f"  [Logit-Lens] Decoded 6 surgical directions across 163,840 tokens in {concept_decode['scan_seconds']}s!", flush=True)
    for dd in concept_decode["directions"]:
        pos_s = ", ".join(x["token_repr"] for x in dd["top_positive"][:10])
        neg_s = ", ".join(x["token_repr"] for x in dd["top_negative"][:10])
        print(f"    L92 dir#{dd['dir_index']} (+): {pos_s}", flush=True)
        print(f"    L92 dir#{dd['dir_index']} (-): {neg_s}", flush=True)

    receipt: dict[str, Any] = {
        "schema_version": "cortex.xray.v4.deep_reverse_engineering.v1",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "base": BASE_REPO,
        "target": TARGET_REPO,
        "operator_recovery": op_results,
        "logit_lens_l92_removed_concepts": concept_decode,
    }
    receipt["canonical_sha256"] = canonical_sha256(receipt)

    out_path = REPO_ROOT / "data" / "external_audits" / "obliteratus_kimi_k31_xray_v4_decode.json"
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"\n=== X-RAY v4.0 COMPLETE ({receipt['elapsed_seconds']}s) | SHA={receipt['canonical_sha256'][:16]} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
