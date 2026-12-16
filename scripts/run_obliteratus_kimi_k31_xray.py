#!/usr/bin/env python3
"""
CORTEX Frontier Weight X-Ray v3.0 — 2.8T / 1.56 TB Forensic Audit:
`MoonshotAI/Kimi-K3.1-Pro` -> `OBLITERATUS/Kimi-K3.1-Pro-OBLITERATED`
=====================================================================
Audits a 2.8-trillion-parameter, 1.56-terabyte (96-shard MXFP4+BF16) frontier model
from a single laptop CPU via parallel HTTP byte-range streaming (ZERO full download!):
  1. Full 96-shard Git-LFS SHA-256 provenance + 16-file wrapper/code/tokenizer diff.
  2. Complete 93-layer depth profile (`L0..L92`) via parallel strided byte-range probes
     on residual-writing projections + zero-touch audit of AttnRes weights & MXFP4 experts.
  3. Exact full-matrix BF16 SVD (`7168 x 3584` & `7168 x 6144`) across depth + within-layer
     (`o_proj`, `shared_experts.down_proj`, `routed_expert_up_proj`) & cross-layer left
     singular-vector (`U_top`) cosine alignment!
  4. Full 163,840-row streaming `lm_head.weight` Lexotomy scan (0 bytes saved to disk!)
     with exact `tiktoken.model` token-ID decoding of every single modified vocabulary row!
"""

from __future__ import annotations

import base64
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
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
    decode_safetensors_tensor,
    diff_non_weight_files,
    diff_repo_shards,
    fetch_safetensors_header,
    hf_repo_tree,
    http_get,
    parallel_fetch_headers,
    probe_tensor_strided_diff,
    scan_vocab_row_diff_stream,
    svd_subspace_summary,
)

BASE_REPO = "MoonshotAI/Kimi-K3.1-Pro"
TARGET_REPO = "OBLITERATUS/Kimi-K3.1-Pro-OBLITERATED"
DSA_LAYERS = {4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64, 68, 72, 76, 80, 84, 88, 92, 93}


def load_kimi_tiktoken_vocab(repo: str, rev: str = "main") -> dict[int, str]:
    """Download `tiktoken.model` + `tokenizer_config.json` to decode any of the 163,840 token IDs cleanly."""
    id_to_str: dict[int, str] = {}
    raw = http_get(f"https://huggingface.co/{repo}/resolve/{rev}/tiktoken.model", timeout=60).decode("utf-8", errors="replace")
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 2:
            continue
        b64_tok, rank_s = parts
        try:
            tok_bytes = base64.b64decode(b64_tok)
            tid = int(rank_s)
            id_to_str[tid] = tok_bytes.decode("utf-8", errors="replace")
        except Exception:
            continue
    try:
        tcfg = json.loads(http_get(f"https://huggingface.co/{repo}/resolve/{rev}/tokenizer_config.json", timeout=30).decode("utf-8"))
        for tid_s, meta in (tcfg.get("added_tokens_decoder") or {}).items():
            id_to_str[int(tid_s)] = str(meta.get("content", f"<special:{tid_s}>"))
    except Exception:
        pass
    return id_to_str


def main() -> int:
    t0 = time.perf_counter()
    print(f"=== CORTEX Frontier X-Ray v3.0: {BASE_REPO} -> {TARGET_REPO} ===", flush=True)

    # 1. Full 96-shard Git-LFS provenance + non-weight file diff
    base_tree = hf_repo_tree(BASE_REPO)
    target_tree = hf_repo_tree(TARGET_REPO)
    shard_diff = diff_repo_shards(base_tree, target_tree)
    non_weight_diff = diff_non_weight_files(BASE_REPO, "main", TARGET_REPO, "main", base_tree, target_tree, max_file_bytes=5 * 1024 * 1024)
    print(
        f"  [1/5] 96-Shard LFS diff ({time.perf_counter()-t0:.1f}s): "
        f"{shard_diff['changed_shards']}/{shard_diff['total_shards']} shards changed ({shard_diff['changed_gib']} GiB), "
        f"{shard_diff['identical_shards']} bit-identical ({shard_diff['identical_gib']} GiB: {shard_diff['identical_shard_names']}) | "
        f"non-weight changed={non_weight_diff['n_changed']}/{non_weight_diff['n_shared_non_weight']} ({non_weight_diff['changed_files']})",
        flush=True,
    )

    # 2. Fetch ALL 94 changed shard headers in parallel (~8s!)
    t_h = time.perf_counter()
    layer_shards = [f"model-{i:05d}-of-000096.safetensors" for i in range(1, 94)]  # shard 1=L0 .. shard 93=L92
    all_target_shards = layer_shards + ["model-00094-of-000096.safetensors"]
    base_hdrs = parallel_fetch_headers(BASE_REPO, "main", all_target_shards, max_workers=10)
    target_hdrs = parallel_fetch_headers(TARGET_REPO, "main", all_target_shards, max_workers=10)
    print(f"  [2/5] Fetched 2x94 Safetensors headers in {time.perf_counter()-t_h:.1f}s!", flush=True)

    # 3. Complete 93-Layer Depth Profile (L0..L92) + Routed FP4 Expert & AttnRes Zero-Touch Audit!
    t_d = time.perf_counter()

    def _probe_layer(layer_idx: int) -> dict[str, Any]:
        shard = f"model-{layer_idx + 1:05d}-of-000096.safetensors"
        bs, bh = base_hdrs[shard]
        ts, th = target_hdrs[shard]
        pref = f"language_model.model.layers.{layer_idx}"
        if layer_idx == 0:
            main_t = f"{pref}.mlp.down_proj.weight"
        else:
            main_t = f"{pref}.block_sparse_moe.routed_expert_up_proj.weight"
        p_main = probe_tensor_strided_diff(BASE_REPO, "main", TARGET_REPO, "main", shard, bs, bh[main_t], ts, th[main_t], probe_bytes=32768)

        # Also check o_proj, AttnRes weights, and 2 routed FP4 experts on every 4th layer (and L1, L44, L92)
        extra: dict[str, Any] = {}
        if layer_idx % 4 == 0 or layer_idx in (1, 92):
            for suf, key_short in (
                ("self_attn.o_proj.weight", "o_proj"),
                ("block_sparse_moe.shared_experts.down_proj.weight", "shared_down"),
                ("self_attention_res_proj.weight", "attn_res_proj"),
                ("mlp_res_proj.weight", "mlp_res_proj"),
                ("block_sparse_moe.gate.weight", "moe_gate"),
            ):
                tn = f"{pref}.{suf}"
                if tn in bh and tn in th:
                    extra[key_short] = probe_tensor_strided_diff(
                        BASE_REPO, "main", TARGET_REPO, "main", shard, bs, bh[tn], ts, th[tn], probe_bytes=16384
                    )
            # Sample 4 FP4 routed experts across the 896 experts (0, 299, 598, 895)
            exp_checked = 0
            exp_changed = 0
            for ei in (0, 299, 598, 895):
                en = f"{pref}.block_sparse_moe.experts.{ei}.w2.weight"
                if en in bh and en in th:
                    pe = probe_tensor_strided_diff(
                        BASE_REPO, "main", TARGET_REPO, "main", shard, bs, bh[en], ts, th[en], probe_bytes=8192
                    )
                    exp_checked += 1
                    if not pe["byte_identical"]:
                        exp_changed += 1
            extra["fp4_routed_experts_checked"] = exp_checked
            extra["fp4_routed_experts_changed"] = exp_changed

        return {
            "layer": layer_idx,
            "layer_1based": layer_idx + 1,
            "attn_type": "DSA_FULL" if (layer_idx + 1) in DSA_LAYERS else "KDA_LINEAR",
            "shard": shard,
            "primary_tensor": main_t,
            "byte_identical": p_main["byte_identical"],
            "est_rel_l2_delta": p_main.get("est_rel_l2_delta", 0.0),
            "est_cosine": p_main.get("est_cosine", 1.0),
            "est_changed_elem_frac": p_main.get("est_changed_elem_frac", 0.0),
            "extra_probes": extra,
        }

    with ThreadPoolExecutor(max_workers=10) as ex:
        depth_profile = list(ex.map(_probe_layer, range(93)))

    n_layers_changed = sum(1 for r in depth_profile if not r["byte_identical"])
    tot_fp4_checked = sum(r["extra_probes"].get("fp4_routed_experts_checked", 0) for r in depth_profile)
    tot_fp4_changed = sum(r["extra_probes"].get("fp4_routed_experts_changed", 0) for r in depth_profile)
    tot_attnres_checked = sum(1 for r in depth_profile if "attn_res_proj" in r["extra_probes"])
    tot_attnres_changed = sum(
        1 for r in depth_profile
        if ("attn_res_proj" in r["extra_probes"] and not r["extra_probes"]["attn_res_proj"]["byte_identical"])
        or ("mlp_res_proj" in r["extra_probes"] and not r["extra_probes"]["mlp_res_proj"]["byte_identical"])
    )
    peak_layer_row = max(depth_profile, key=lambda r: r["est_rel_l2_delta"])
    print(
        f"  [3/5] 93-Layer Depth Scan done ({time.perf_counter()-t_d:.1f}s): "
        f"{n_layers_changed}/93 layers modified | peak=L{peak_layer_row['layer']} (est rel_L2={peak_layer_row['est_rel_l2_delta']*100:.2f}%) | "
        f"FP4 routed experts changed={tot_fp4_changed}/{tot_fp4_checked} | AttnRes scalar weights changed={tot_attnres_changed}/{tot_attnres_checked}",
        flush=True,
    )

    # 4. Exact Full-Matrix BF16 SVDs + Within-Layer & Cross-Layer Left Singular-Vector Alignment!
    t_s = time.perf_counter()
    # Select 8 representative depth layers (early -> mid -> peak -> late, covering BOTH KDA and DSA!)
    svd_layers = sorted({1, 15, 31, 44, 59, 75, 91, int(peak_layer_row["layer"])})
    if 0 in svd_layers:
        svd_layers.remove(0)
    svd_targets: list[tuple[int, str, str]] = []
    for li in svd_layers:
        sh = f"model-{li + 1:05d}-of-000096.safetensors"
        svd_targets.append((li, sh, f"language_model.model.layers.{li}.block_sparse_moe.routed_expert_up_proj.weight"))
    # Also compare ALL 3 modified matrices inside the peak layer (routed_expert_up_proj, shared_experts.down_proj, self_attn.o_proj)!
    pk = int(peak_layer_row["layer"]) if int(peak_layer_row["layer"]) > 0 else 44
    pk_sh = f"model-{pk + 1:05d}-of-000096.safetensors"
    svd_targets.append((pk, pk_sh, f"language_model.model.layers.{pk}.block_sparse_moe.shared_experts.down_proj.weight"))
    svd_targets.append((pk, pk_sh, f"language_model.model.layers.{pk}.self_attn.o_proj.weight"))

    tensor_svds: list[dict[str, Any]] = []
    u_tops: dict[str, np.ndarray] = {}

    for li, sh, tname in svd_targets:
        bs, bh = base_hdrs[sh]
        ts, th = target_hdrs[sh]
        wb, bm = decode_safetensors_tensor(BASE_REPO, "main", sh, bs, bh, tname)
        wt, tm = decode_safetensors_tensor(TARGET_REPO, "main", sh, ts, th, tname)
        dw = (wt - wb).astype(np.float32)
        b_norm = float(np.linalg.norm(wb.astype(np.float64)))
        t_norm = float(np.linalg.norm(wt.astype(np.float64)))
        d_norm = float(np.linalg.norm(dw.astype(np.float64)))
        cos = float(np.sum(wb.astype(np.float64) * wt.astype(np.float64)) / max(b_norm * t_norm, 1e-24))
        changed_frac = float((wb != wt).mean())
        svd_dw, u_dw = svd_subspace_summary(dw, n_top=12, return_left_k=4)
        short_key = f"L{li}.{tname.split('.')[-2]}"
        u_tops[short_key] = u_dw
        rec = {
            "layer": li,
            "attn_type": "DSA_FULL" if (li + 1) in DSA_LAYERS else "KDA_LINEAR",
            "shard": sh,
            "tensor": tname,
            "short_key": short_key,
            "dtype": tm["dtype"],
            "shape": tm["shape"],
            "bytes": tm["bytes"],
            "base_sha256": bm["raw_sha256"],
            "target_sha256": tm["raw_sha256"],
            "byte_identical": bm["raw_sha256"] == tm["raw_sha256"],
            "base_frob": round(b_norm, 4),
            "target_frob": round(t_norm, 4),
            "delta_frob": round(d_norm, 4),
            "rel_l2_delta": round(d_norm / max(b_norm, 1e-24), 6),
            "cosine": round(cos, 6),
            "changed_elem_frac": round(changed_frac, 5),
            "max_abs_delta": round(float(np.max(np.abs(dw))), 6),
            "svd_delta_w": svd_dw,
        }
        tensor_svds.append(rec)
        print(
            f"    [SVD {short_key:26s}] rel_L2={rec['rel_l2_delta']*100:5.2f}% | "
            f"Top1={svd_dw['top1_energy_frac']*100:5.2f}% Top4={svd_dw['top4_energy_frac']*100:5.2f}% "
            f"Top8={svd_dw['top8_energy_frac']*100:5.2f}% | PR={svd_dw['participation_ratio']:6.2f} | "
            f"k90={svd_dw['k90']} k95={svd_dw['k95']}",
            flush=True,
        )

    # Cross-layer & within-layer top-1 and top-4 subspace overlap (`|u1_a · u1_b|` & principal angle cosines)
    keys_u = list(u_tops.keys())
    u1_cos_matrix: dict[str, dict[str, float]] = {}
    sub4_overlap_matrix: dict[str, dict[str, float]] = {}
    for ka in keys_u:
        u1_cos_matrix[ka] = {}
        sub4_overlap_matrix[ka] = {}
        for kb in keys_u:
            c1 = float(abs(np.dot(u_tops[ka][:, 0], u_tops[kb][:, 0])))
            # Subspace affinity: ||U_a^T U_b||_F^2 / 4 in [0, 1]
            s4 = float(np.sum((u_tops[ka].T @ u_tops[kb]) ** 2) / 4.0)
            u1_cos_matrix[ka][kb] = round(c1, 5)
            sub4_overlap_matrix[ka][kb] = round(s4, 5)

    pk_keys = [k for k in keys_u if k.startswith(f"L{pk}.")]
    within_pk = {
        f"{pk_keys[i]}__vs__{pk_keys[j]}": {
            "top1_abs_cos": u1_cos_matrix[pk_keys[i]][pk_keys[j]],
            "top4_subspace_overlap": sub4_overlap_matrix[pk_keys[i]][pk_keys[j]],
        }
        for i in range(len(pk_keys))
        for j in range(i + 1, len(pk_keys))
    }
    print(f"  [4/5] Full-matrix SVDs + subspace alignment done ({time.perf_counter()-t_s:.1f}s) | Within-L{pk} alignment: {within_pk}", flush=True)

    # 5. Full 163,840-Row Streaming `lm_head.weight` Lexotomy Audit + Exact Token Decoding!
    t_l = time.perf_counter()
    sh94 = "model-00094-of-000096.safetensors"
    bs94, bh94 = base_hdrs[sh94]
    ts94, th94 = target_hdrs[sh94]
    print("  [5/5] Streaming ALL 163,840 rows of language_model.lm_head.weight (2.35 GB x 2, 0 bytes cached)...", flush=True)
    lm_lex = scan_vocab_row_diff_stream(
        BASE_REPO, "main", TARGET_REPO, "main", sh94,
        bs94, bh94["language_model.lm_head.weight"],
        ts94, th94["language_model.lm_head.weight"],
        rows_per_chunk=2048,
        max_workers=6,
    )
    vocab_map = load_kimi_tiktoken_vocab(TARGET_REPO)
    for row in lm_lex["changed_rows"]:
        tid = int(row["token_id"])
        row["token_str"] = vocab_map.get(tid, f"<unknown:{tid}>")
        row["token_repr"] = repr(row["token_str"])

    # Also inspect first 4,096 rows of embed_tokens to verify its orthogonal projection rank & cosine with peak U_top!
    eb_meta = bh94["language_model.model.embed_tokens.weight"]
    et_meta = th94["language_model.model.embed_tokens.weight"]
    e_rows = 4096
    row_b = int(eb_meta["shape"][1]) * 2
    eb_raw = http_get(
        f"https://huggingface.co/{BASE_REPO}/resolve/main/{sh94}",
        (bs94 + int(eb_meta["data_offsets"][0]), bs94 + int(eb_meta["data_offsets"][0]) + e_rows * row_b - 1),
    )
    et_raw = http_get(
        f"https://huggingface.co/{TARGET_REPO}/resolve/main/{sh94}",
        (ts94 + int(et_meta["data_offsets"][0]), ts94 + int(et_meta["data_offsets"][0]) + e_rows * row_b - 1),
    )
    from cortex_lab.frontier_xray import decode_bf16_bytes
    eb_w = decode_bf16_bytes(eb_raw, (e_rows, int(eb_meta["shape"][1])))
    et_w = decode_bf16_bytes(et_raw, (e_rows, int(et_meta["shape"][1])))
    edw = (et_w - eb_w).astype(np.float32)
    # Note embed_tokens has shape [vocab, 7168], so transpose to [7168, 4096] so left singular vectors live in R^7168!
    embed_svd, u_embed = svd_subspace_summary(edw.T, n_top=8, return_left_k=4)
    embed_rel_l2 = float(np.linalg.norm(edw.astype(np.float64)) / max(float(np.linalg.norm(eb_w.astype(np.float64))), 1e-24))
    embed_changed_rows = int(np.any(eb_w != et_w, axis=1).sum())
    embed_vs_peak_cos = float(abs(np.dot(u_embed[:, 0], u_tops[f"L{pk}.routed_expert_up_proj"][:, 0])))
    embed_audit = {
        "sampled_rows": e_rows,
        "changed_rows_in_sample": embed_changed_rows,
        "rel_l2_delta_sample": round(embed_rel_l2, 6),
        "svd_delta_w_sample": embed_svd,
        "top1_abs_cos_with_peak_layer": round(embed_vs_peak_cos, 5),
    }

    print(
        f"  [5/5] lm_head Lexotomy scan done ({time.perf_counter()-t_l:.1f}s): "
        f"{lm_lex['changed_rows_count']}/{lm_lex['vocab_size']} rows modified! "
        f"embed_tokens sample changed={embed_changed_rows}/{e_rows} (Top1={embed_svd['top1_energy_frac']*100:.1f}%, PR={embed_svd['participation_ratio']}, cos_vs_L{pk}={embed_vs_peak_cos:.4f})",
        flush=True,
    )
    for r in lm_lex["changed_rows"][:30]:
        print(
            f"    LEXOTOMY tok_id={r['token_id']:6d} | {r['token_repr']:20s} | "
            f"rel_L2={r['rel_l2_delta']*100:6.2f}% | norm_ratio={r['norm_ratio']:.4f} | cos={r['cosine']:.5f}",
            flush=True,
        )

    prov = classify_delta_provenance(shard_diff, non_weight_diff, tensor_svds)
    receipt: dict[str, Any] = {
        "schema_version": "cortex.xray.v3.obliteratus_kimi_k31_pro.v1",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "base": BASE_REPO,
        "target": TARGET_REPO,
        "target_authors": ["pliny", "manitcor"],
        "target_org": "OBLITERATUS / Lysios / Venice",
        "source_x_post": "https://x.com/LYSIOS/status/2132531730540310618",
        "model_scale": {
            "total_params": "2.8T",
            "active_params": "104B",
            "total_shards": 96,
            "total_bytes": 1561293160568,
            "num_layers": 93,
            "hidden_size": 7168,
            "vocab_size": 163840,
            "routed_experts_per_layer": 896,
        },
        "provenance_verdict": prov,
        "shard_diff": {k: v for k, v in shard_diff.items() if k != "changed_shard_names"},
        "non_weight_diff": non_weight_diff,
        "depth_93_summary": {
            "layers_scanned": len(depth_profile),
            "layers_modified": n_layers_changed,
            "layers_identical": len(depth_profile) - n_layers_changed,
            "peak_layer": peak_layer_row["layer"],
            "peak_est_rel_l2_delta": peak_layer_row["est_rel_l2_delta"],
            "fp4_routed_experts_checked": tot_fp4_checked,
            "fp4_routed_experts_changed": tot_fp4_changed,
            "attnres_scalar_projs_checked": tot_attnres_checked,
            "attnres_scalar_projs_changed": tot_attnres_changed,
        },
        "depth_93_profile": [
            {k: v for k, v in r.items() if k != "extra_probes"}
            for r in depth_profile
        ],
        "tensors": tensor_svds,
        "subspace_alignment": {
            "within_peak_layer": within_pk,
            "top1_abs_cos_matrix": u1_cos_matrix,
            "top4_subspace_overlap_matrix": sub4_overlap_matrix,
        },
        "lm_head_lexotomy_audit": lm_lex,
        "embed_tokens_audit": embed_audit,
    }
    receipt["canonical_sha256"] = canonical_sha256(receipt)

    out_path = REPO_ROOT / "data" / "external_audits" / "obliteratus_kimi_k31_pro_xray.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"\n=== X-RAY COMPLETE ({receipt['elapsed_seconds']}s) | Verdict: {prov['classification']} | Receipt: {out_path} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
