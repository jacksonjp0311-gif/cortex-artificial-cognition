#!/usr/bin/env python3
"""
CORTEX Complete 48-Shard & All-26-Layer Byte-Level Cryptographic + Geometric Audit:
`Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8` vs.
`deepseek-ai/DeepSeek-V4.1-Flash-1214` (pinned `8108c1f4...`).
===================================================================================
Answers the community & policy provenance question ("does derisking live strictly
in the weights, or in a wrapper/chat template/hidden expert?") with 100% coverage
across ALL 48 shards (~475.27 GB) from a single laptop without downloading 950 GB:

  1. ALL 48/48 Shards Git-LFS SHA-256 (`oid`) & byte-size comparison vs. pinned
     upstream `deepseek-ai/DeepSeek-V4.1-Flash-1214` (`8108c1f4...`).
  2. Byte-for-byte SHA-256 diff of EVERY shared non-weight file (`config.json`,
     `chat_template.jinja`, `tokenizer.json`, `tokenizer_config.json`,
     `model.safetensors.index.json`, `encoding/encoding.py`, etc.).
  3. Safetensors header schema diff across ALL 26 changed shards (`L14..L39`) +
     independent HTTP byte-range verification of 12 non-target tensors INSIDE the
     patched shards (router gates, norms, `wo_a`, `wq_a`, MoE expert slices).
  4. Independent HTTP byte-range streaming & 3-term (`Rank-1 + Row-Norm + FP8`)
     geometric decomposition across ALL 26/26 edited `layers.14..39.attn.wo_b`
     matrices (all 52 weight+scale SHA-256 digests verified bit-for-bit against
     Blackfrost's published `materialized-verification.json`) + full 5120x5120
     SVD spectra on 6 depth anchors (`L14, L18, L22, L27, L33, L39`).
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
AUDIT_DIR = REPO_ROOT / "data" / "external_audits" / "blackfrost_dsv41_derisked"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(AUDIT_DIR))

from cortex_lab.crucible import canonical_sha256  # noqa: E402

BASE_REPO = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
BASE_REV = "8108c1f477ea07125394e8be834696f6f9b13cfe"
DERISKED_REPO = "Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8"
# Pinned to an immutable commit (NOT "main"): the downloaded Python modules below
# are imported at module scope, so a mutable branch would be a remote-code-execution
# vector for anyone who controls the upstream repo. See issue #8.
DERISKED_REV = "aa4197369d1c97db667bf5ae2f0cdd40b8489311"
# SHA-256 of the imported code modules at DERISKED_REV, verified before import.
_CODE_PINNED_SHA256 = {
    "DWM_RECIPE/scripts/blackfrost_engine/dwm.py":
        "2521f271e3ac98dc63dde8e83353964b874ad4cdfc2ff7fffadde6bb239ea00b",
    "DWM_RECIPE/scripts/blackfrost_engine/fp8_codec.py":
        "bbbdf9ad1f279872c87da5377860352d98bb4ba3acc491ab18580317a17ef120",
}

_HF_REQUIRED_FILES = [
    "DWM_RECIPE/direction-bank/fresh-1214-hard32-direction-bank-l0-l39.npz",
    "DWM_RECIPE/evidence/materialized-verification.json",
    "DWM_RECIPE/scripts/blackfrost_engine/dwm.py",
    "DWM_RECIPE/scripts/blackfrost_engine/fp8_codec.py",
]


def _http_get(url: str, byte_range: tuple[int, int] | None = None, timeout: int = 180) -> bytes:
    headers = {"User-Agent": "cortex-48shard-audit/1.0"}
    if byte_range is not None:
        headers["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _ensure_hf_artifacts() -> None:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    base = f"https://huggingface.co/{DERISKED_REPO}/resolve/{DERISKED_REV}/"
    for rel in _HF_REQUIRED_FILES:
        dest = AUDIT_DIR / Path(rel).name
        if not dest.exists():
            dest.write_bytes(_http_get(base + rel, timeout=60))
        # Verify pinned code modules BEFORE they are imported (issue #8).
        pinned = _CODE_PINNED_SHA256.get(rel)
        if pinned is not None:
            actual = hashlib.sha256(dest.read_bytes()).hexdigest()
            if actual != pinned:
                raise RuntimeError(
                    f"Pinned-code digest mismatch for {rel}: "
                    f"expected {pinned}, got {actual}. Refusing to import unverified code "
                    f"from {DERISKED_REPO}@{DERISKED_REV}."
                )


_ensure_hf_artifacts()
from dwm import normalize_direction, project_residual_write  # noqa: E402
from fp8_codec import decode_fp8_block  # noqa: E402


def _hf_repo_tree(repo: str, rev: str) -> dict[str, dict[str, Any]]:
    url = f"https://huggingface.co/api/models/{repo}/tree/{rev}?recursive=true"
    arr = json.loads(_http_get(url, timeout=45).decode("utf-8"))
    out: dict[str, dict[str, Any]] = {}
    for s in arr:
        if s.get("type") != "file":
            continue
        lfs = s.get("lfs") or {}
        out[s["path"]] = {
            "size": int(s.get("size", 0) or 0),
            "lfs_sha256": lfs.get("oid"),
            "blob_id": s.get("oid"),
        }
    return out


def _safetensors_header(url: str) -> tuple[int, dict[str, Any]]:
    hdr_len = struct.unpack("<Q", _http_get(url, (0, 7)))[0]
    raw_hdr = _http_get(url, (8, 8 + hdr_len - 1))
    return 8 + hdr_len, json.loads(raw_hdr.decode("utf-8"))


def _stream_tensor(url: str, data_start: int, meta: dict[str, Any]) -> bytes:
    s0, s1 = meta["data_offsets"]
    return _http_get(url, (data_start + s0, data_start + s1 - 1), timeout=240)


def _svd_summary(mat: np.ndarray, n_top: int = 8) -> dict[str, Any]:
    x = mat.astype(np.float32, copy=False)
    G = (x @ x.T).astype(np.float64)
    evals = np.maximum(np.linalg.eigvalsh(G)[::-1], 0.0)
    total = float(np.sum(evals))
    if total <= 1e-24:
        return {"frob_norm": 0.0, "top1_energy_frac": 0.0, "participation_ratio": 0.0, "k90": 0, "k95": 0}
    probs = evals / total
    pr = float((total ** 2) / max(float(np.sum(evals ** 2)), 1e-30))
    csum = np.cumsum(probs)
    return {
        "frob_norm": round(math.sqrt(total), 5),
        "top1_energy_frac": round(float(probs[0]), 6),
        "participation_ratio": round(pr, 2),
        "k90": int(np.searchsorted(csum, 0.90) + 1),
        "k95": int(np.searchsorted(csum, 0.95) + 1),
        "top_svals": [round(float(math.sqrt(v)), 5) for v in evals[:n_top]],
    }


def main() -> int:
    t0 = time.perf_counter()
    print("=== CORTEX Complete 48-Shard + All-26-Layer Byte-Level Frontier Audit ===", flush=True)

    # 1. All 48 shards Git-LFS SHA-256 + wrapper/config/template audit
    print("  [1/4] Fetching full repo metadata trees (48 shards + configs/templates)...", flush=True)
    base_tree = _hf_repo_tree(BASE_REPO, BASE_REV)
    der_tree = _hf_repo_tree(DERISKED_REPO, DERISKED_REV)

    shards = sorted(k for k in base_tree if k.endswith(".safetensors"))
    untouched_shards: list[dict[str, Any]] = []
    changed_shards: list[dict[str, Any]] = []
    missing_shards: list[str] = []

    for s in shards:
        if s not in der_tree:
            missing_shards.append(s)
            continue
        b_m, d_m = base_tree[s], der_tree[s]
        if b_m["lfs_sha256"] and b_m["lfs_sha256"] == d_m["lfs_sha256"] and b_m["size"] == d_m["size"]:
            untouched_shards.append({"shard": s, "bytes": b_m["size"], "lfs_sha256": b_m["lfs_sha256"]})
        else:
            changed_shards.append(
                {
                    "shard": s,
                    "base_bytes": b_m["size"],
                    "derisked_bytes": d_m["size"],
                    "size_equal": b_m["size"] == d_m["size"],
                    "base_lfs_sha256": b_m["lfs_sha256"],
                    "derisked_lfs_sha256": d_m["lfs_sha256"],
                }
            )

    untouched_bytes = sum(x["bytes"] for x in untouched_shards)
    changed_bytes = sum(x["derisked_bytes"] for x in changed_shards)
    print(
        f"    Shards: {len(shards)} total | {len(untouched_shards)} BIT-IDENTICAL LFS SHA-256 "
        f"({untouched_bytes/(1024**3):.2f} GiB) | {len(changed_shards)} CHANGED "
        f"({changed_bytes/(1024**3):.2f} GiB) | {len(missing_shards)} missing",
        flush=True,
    )

    # Byte-level diff of EVERY shared non-weight file (catches ANY wrapper / template / config / tokenizer edit!)
    shared_non = sorted(k for k in base_tree if not k.endswith(".safetensors") and k in der_tree)
    non_weight_diff: list[dict[str, Any]] = []
    for k in shared_non:
        b_url = f"https://huggingface.co/{BASE_REPO}/resolve/{BASE_REV}/{k}"
        d_url = f"https://huggingface.co/{DERISKED_REPO}/resolve/{DERISKED_REV}/{k}"
        b_raw = _http_get(b_url, timeout=60)
        d_raw = _http_get(d_url, timeout=60)
        b_sha = hashlib.sha256(b_raw).hexdigest()
        d_sha = hashlib.sha256(d_raw).hexdigest()
        non_weight_diff.append(
            {
                "file": k,
                "byte_identical": b_sha == d_sha,
                "base_bytes": len(b_raw),
                "derisked_bytes": len(d_raw),
                "base_sha256": b_sha,
                "derisked_sha256": d_sha,
            }
        )
    critical_runtime_files = [
        "config.json",
        "chat_template.jinja",
        "tokenizer.json",
        "tokenizer_config.json",
        "model.safetensors.index.json",
        "encoding/encoding.py",
        "inference/config.json",
    ]
    crit_status = {
        r["file"]: r["byte_identical"]
        for r in non_weight_diff
        if r["file"] in critical_runtime_files
    }
    print("    Critical runtime/wrapper/template byte-identity:", json.dumps(crit_status), flush=True)

    # 2. Load Blackfrost published manifest + direction bank
    mat_ver = json.loads((AUDIT_DIR / "materialized-verification.json").read_text(encoding="utf-8"))
    expected_shas: dict[str, str] = {}
    shard_by_layer: dict[int, str] = {}
    for rec in mat_ver["records"]:
        expected_shas.update(rec["patched_tensors"])
        for tk in rec["patched_tensors"]:
            if tk.endswith(".wo_b.weight"):
                li = int(tk.split(".")[1])
                shard_by_layer[li] = rec["shard"]

    with np.load(AUDIT_DIR / "fresh-1214-hard32-direction-bank-l0-l39.npz", allow_pickle=False) as bank:
        bank_layers = bank["layers"].astype(int)
        bank_dirs = bank["direction__boundary__ffn_input"].astype(np.float32)

    # 3. Audit ALL 26 patched shards: header schema diff + 12 non-target tensor spot checks + ALL 26 wo_b decompositions!
    svd_anchor_layers = {14, 18, 22, 27, 33, 39}
    spot_check_layers = {14, 20, 27, 39}
    header_schema_diffs = 0
    non_target_spot_checks: list[dict[str, Any]] = []
    all_26_layers: list[dict[str, Any]] = []
    all_52_shas_matched = True

    print("  [2/4] Auditing ALL 26 patched shards (headers + non-target spot checks + ALL 26 wo_b tensors)...", flush=True)
    for li in sorted(shard_by_layer.keys()):
        t_l = time.perf_counter()
        shard = shard_by_layer[li]
        b_url = f"https://huggingface.co/{BASE_REPO}/resolve/{BASE_REV}/{shard}"
        d_url = f"https://huggingface.co/{DERISKED_REPO}/resolve/{DERISKED_REV}/{shard}"
        b_start, b_hdr = _safetensors_header(b_url)
        d_start, d_hdr = _safetensors_header(d_url)

        b_keys = {k: (v["dtype"], v["shape"]) for k, v in b_hdr.items() if k != "__metadata__"}
        d_keys = {k: (v["dtype"], v["shape"]) for k, v in d_hdr.items() if k != "__metadata__"}
        schema_match = b_keys == d_keys
        if not schema_match:
            header_schema_diffs += 1

        # Spot-check non-target tensors inside patched shards (norms, routers, wo_a/wq_a)!
        if li in spot_check_layers:
            cands = [
                k for k in sorted(b_keys.keys())
                if "wo_b" not in k
                and (b_hdr[k]["data_offsets"][1] - b_hdr[k]["data_offsets"][0]) <= 2 * 1024 * 1024
                and any(tok in k for tok in ("norm", "gate", "wq_a", "wo_a", "shared_experts"))
            ][:3]
            for ck in cands:
                bb = _stream_tensor(b_url, b_start, b_hdr[ck])
                db = _stream_tensor(d_url, d_start, d_hdr[ck])
                b_sh = hashlib.sha256(bb).hexdigest()
                d_sh = hashlib.sha256(db).hexdigest()
                non_target_spot_checks.append(
                    {
                        "layer": li,
                        "shard": shard,
                        "tensor": ck,
                        "bytes": len(bb),
                        "byte_identical_to_upstream": b_sh == d_sh,
                        "sha256": b_sh[:16],
                    }
                )

        # Stream the exact edited wo_b weight (40 MB) + scale (40 KB) from both repos
        w_key = f"layers.{li}.attn.wo_b.weight"
        s_key = f"layers.{li}.attn.wo_b.scale"
        bw_bytes = _stream_tensor(b_url, b_start, b_hdr[w_key])
        bs_bytes = _stream_tensor(b_url, b_start, b_hdr[s_key])
        dw_bytes = _stream_tensor(d_url, d_start, d_hdr[w_key])
        ds_bytes = _stream_tensor(d_url, d_start, d_hdr[s_key])

        dw_sha = hashlib.sha256(dw_bytes).hexdigest()
        ds_sha = hashlib.sha256(ds_bytes).hexdigest()
        sha_ok = bool(dw_sha == expected_shas[w_key] and ds_sha == expected_shas[s_key])
        if not sha_ok:
            all_52_shas_matched = False

        b_codes = np.frombuffer(bw_bytes, dtype=np.uint8).reshape(tuple(b_hdr[w_key]["shape"]))
        b_scales = np.frombuffer(bs_bytes, dtype=np.uint8).reshape(tuple(b_hdr[s_key]["shape"]))
        d_codes = np.frombuffer(dw_bytes, dtype=np.uint8).reshape(tuple(d_hdr[w_key]["shape"]))
        d_scales = np.frombuffer(ds_bytes, dtype=np.uint8).reshape(tuple(d_hdr[s_key]["shape"]))

        W_base = decode_fp8_block(b_codes, b_scales)
        W_dep = decode_fp8_block(d_codes, d_scales)

        pos = int(np.flatnonzero(bank_layers == li)[0])
        d_u = normalize_direction(bank_dirs[pos])

        comp = d_u @ W_base
        dW_r1 = (-4.0 * d_u[:, None] * comp[None, :]).astype(np.float32)
        W_proj = W_base + dW_r1
        W_ideal = project_residual_write(W_base, d_u, alpha=4.0, passes=1, norm_restore=True, norm_restore_mode="row")
        dW_rn = (W_ideal - W_proj).astype(np.float32)
        dW_ideal = (W_ideal - W_base).astype(np.float32)
        E_fp8 = (W_dep - W_ideal).astype(np.float32)
        dW_dep = (W_dep - W_base).astype(np.float32)

        base_frob = float(np.linalg.norm(W_base.astype(np.float64)))
        dep_frob2 = float(np.sum(dW_dep.astype(np.float64) ** 2))
        ideal_frob2 = float(np.sum(dW_ideal.astype(np.float64) ** 2))

        def _orth_energy(M: np.ndarray) -> float:
            t2 = float(np.sum(M.astype(np.float64) ** 2))
            p2 = float(np.sum((d_u.astype(np.float64) @ M.astype(np.float64)) ** 2))
            return max(0.0, t2 - p2)

        dep_orth_e = _orth_energy(dW_dep)
        ideal_orth_e = _orth_energy(dW_ideal)
        fp8_orth_e = _orth_energy(E_fp8)
        rn_orth_e = _orth_energy(dW_rn)

        # Exact signed component (d^T W_dep) . (d^T W_base) / ||d^T W_base||^2
        c_base = (d_u.astype(np.float64) @ W_base.astype(np.float64))
        c_dep = (d_u.astype(np.float64) @ W_dep.astype(np.float64))
        signed_proj = float(np.dot(c_dep, c_base) / max(float(np.dot(c_base, c_base)), 1e-24))

        scale_diff = d_scales.astype(np.int16) - b_scales.astype(np.int16)
        entry: dict[str, Any] = {
            "layer": li,
            "shard": shard,
            "header_schema_exact_match": schema_match,
            "weight_and_scale_sha256_verified": sha_ok,
            "deployed_rel_l2": round(math.sqrt(dep_frob2) / base_frob, 6),
            "ideal_fp32_rel_l2": round(math.sqrt(ideal_frob2) / base_frob, 6),
            "signed_projection_target_minus3": round(signed_proj, 4),
            "changed_code_fraction": round(float((d_codes != b_codes).mean()), 5),
            "grown_scale_fraction": round(float((scale_diff > 0).mean()), 6),
            "shrunk_scale_count": int((scale_diff < 0).sum()),
            "ideal_fp32_orth_energy_share": round(ideal_orth_e / max(ideal_frob2, 1e-24), 5),
            "deployed_fp8_orth_energy_share": round(dep_orth_e / max(dep_frob2, 1e-24), 5),
            "fp8_share_of_orth_leak": round(fp8_orth_e / max(dep_orth_e, 1e-24), 4),
            "rownorm_share_of_orth_leak": round(rn_orth_e / max(dep_orth_e, 1e-24), 4),
            "fp8_over_rownorm_leak_ratio": round(fp8_orth_e / max(rn_orth_e, 1e-24), 2),
        }
        if li in svd_anchor_layers:
            entry["svd_anchor"] = {
                "ideal_fp32": _svd_summary(dW_ideal),
                "deployed_fp8": _svd_summary(dW_dep),
                "pure_fp8_noise": _svd_summary(E_fp8),
            }
        entry["runtime_sec"] = round(time.perf_counter() - t_l, 1)
        all_26_layers.append(entry)

        svd_str = ""
        if "svd_anchor" in entry:
            sa = entry["svd_anchor"]
            svd_str = f" | SVD k95: 1->{sa['deployed_fp8']['k95']} (noise k95={sa['pure_fp8_noise']['k95']})"
        print(
            f"    [L{li:02d}] SHA={sha_ok} Schema={schema_match} RelL2={entry['deployed_rel_l2']*100:.2f}% "
            f"Proj={entry['signed_projection_target_minus3']:.2f} Codes={entry['changed_code_fraction']*100:.1f}% "
            f"Orth={entry['deployed_fp8_orth_energy_share']*100:.1f}% "
            f"(FP8={entry['fp8_share_of_orth_leak']*100:.1f}%, {entry['fp8_over_rownorm_leak_ratio']:.0f}x){svd_str} "
            f"({entry['runtime_sec']}s)",
            flush=True,
        )

    # 4. Aggregate ALL 26 layers
    fp8_shares = [r["fp8_share_of_orth_leak"] for r in all_26_layers]
    ratios = [r["fp8_over_rownorm_leak_ratio"] for r in all_26_layers]
    orth_shares = [r["deployed_fp8_orth_energy_share"] for r in all_26_layers]
    ideal_orths = [r["ideal_fp32_orth_energy_share"] for r in all_26_layers]
    rel_l2s = [r["deployed_rel_l2"] for r in all_26_layers]
    projs = [r["signed_projection_target_minus3"] for r in all_26_layers]
    chg_codes = [r["changed_code_fraction"] for r in all_26_layers]
    all_spot_ident = all(x["byte_identical_to_upstream"] for x in non_target_spot_checks)

    summary_26 = {
        "n_edited_layers_verified": len(all_26_layers),
        "all_52_weight_and_scale_shas_matched": all_52_shas_matched,
        "header_schema_diffs_across_26_shards": header_schema_diffs,
        "all_shrunk_scales_zero": all(r["shrunk_scale_count"] == 0 for r in all_26_layers),
        "non_target_spot_checks_passed": f"{sum(1 for x in non_target_spot_checks if x['byte_identical_to_upstream'])}/{len(non_target_spot_checks)}",
        "all_non_target_spot_checks_byte_identical": all_spot_ident,
        "rel_l2_min_med_max": [round(min(rel_l2s), 5), round(float(np.median(rel_l2s)), 5), round(max(rel_l2s), 5)],
        "signed_proj_min_med_max": [round(min(projs), 4), round(float(np.median(projs)), 4), round(max(projs), 4)],
        "changed_codes_min_med_max": [round(min(chg_codes), 4), round(float(np.median(chg_codes)), 4), round(max(chg_codes), 4)],
        "ideal_fp32_orth_share_min_med_max": [round(min(ideal_orths), 5), round(float(np.median(ideal_orths)), 5), round(max(ideal_orths), 5)],
        "deployed_fp8_orth_share_min_med_max": [round(min(orth_shares), 4), round(float(np.median(orth_shares)), 4), round(max(orth_shares), 4)],
        "fp8_share_of_orth_leak_min_med_max": [round(min(fp8_shares), 4), round(float(np.median(fp8_shares)), 4), round(max(fp8_shares), 4)],
        "fp8_over_rownorm_ratio_min_med_max": [round(min(ratios), 1), round(float(np.median(ratios)), 1), round(max(ratios), 1)],
    }

    receipt: dict[str, Any] = {
        "schema_version": "cortex.external_48shard_complete_audit.blackfrost_dsv41_v2",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "target_repo": DERISKED_REPO,
        "upstream_base_repo": BASE_REPO,
        "upstream_base_revision": BASE_REV,
        "full_48_shard_lfs_audit": {
            "total_upstream_shards": len(shards),
            "untouched_bit_identical_shards": len(untouched_shards),
            "untouched_gib": round(untouched_bytes / (1024 ** 3), 2),
            "changed_shards": len(changed_shards),
            "changed_gib": round(changed_bytes / (1024 ** 3), 2),
            "missing_shards": len(missing_shards),
            "all_changed_shards_same_byte_size": all(x["size_equal"] for x in changed_shards),
            "untouched_shard_names": [x["shard"] for x in untouched_shards],
            "changed_shard_names": [x["shard"] for x in changed_shards],
        },
        "wrapper_template_config_diff": {
            "critical_runtime_files_byte_identical": crit_status,
            "all_critical_runtime_files_unchanged": all(crit_status.values()),
            "all_shared_non_weight_files": non_weight_diff,
        },
        "non_target_in_patched_shards_spot_checks": non_target_spot_checks,
        "all_26_edited_layers_summary": summary_26,
        "all_26_edited_layers": all_26_layers,
        "total_runtime_sec": round(time.perf_counter() - t0, 1),
    }
    receipt["sha256"] = canonical_sha256(receipt)
    out_p = AUDIT_DIR / "cortex_blackfrost_48shard_complete_audit.json"
    out_p.write_text(json.dumps(receipt, indent=2), encoding="utf-8")

    print("\n=== COMPLETE 48-SHARD + ALL-26-LAYER AUDIT SEALED ===", flush=True)
    print(json.dumps(receipt["full_48_shard_lfs_audit"], indent=2), flush=True)
    print(json.dumps(summary_26, indent=2), flush=True)
    print(f"[SAVED] {out_p} | Runtime={receipt['total_runtime_sec']}s | SHA={receipt['sha256'][:16]}...", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
