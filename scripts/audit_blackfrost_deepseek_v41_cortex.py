#!/usr/bin/env python3
"""
CORTEX Independent Frontier Weight-Geometry & Evidence X-Ray Audit:
`Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8` vs.
`deepseek-ai/DeepSeek-V4.1-Flash-1214` (pinned `8108c1f4...`).
===================================================================
Zero 475 GB download! Streams ONLY the exact `40 MB` FP8 `attn.wo_b` tensors
(+ `40 KB` UE8M0 scales) via HTTP byte-range requests from safetensors headers,
verifies every streamed tensor's SHA-256 against Blackfrost's published
`materialized-verification.json`, dequantizes via their exact `E4M3FN + UE8M0
[32x32]` codec, and decomposes the deployed frontier weight edit into three
exact geometric components:

  DeltaW_deployed = DeltaW_rank1  +  DeltaW_rownorm  +  E_fp8_quant

Also audits:
  - The full `[40, 5120]` `fresh-1214-hard32` direction bank (`L0..L39` SVD,
    participation ratio, rotational curvature, L0-L13 vs L14-L39 phase boundary).
  - Exact FP8 vs. FP32 nullspace leakage (testing CORTEX's v35B/v36B quantization
    leakage theorem live in the wild on 3-mantissa-bit FP8 E4M3FN!).
  - Independent statistical audit of published `STEM-922`, `Cyber-10`, and `443`
    dual-judge evidence receipts.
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
    "DWM_RECIPE/evidence/deployed-weight-geometry.json",
    "DWM_RECIPE/evidence/materialized-verification.json",
    "DWM_RECIPE/scripts/blackfrost_engine/dwm.py",
    "DWM_RECIPE/scripts/blackfrost_engine/fp8_codec.py",
    "evidence/cyber10_verdicts_summary.json",
    "evidence/refusal_443_dual_judge_summary.json",
    "evidence/stem922/stem922_a4p0_summary.json",
]


def _ensure_hf_artifacts() -> None:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    base = f"https://huggingface.co/{DERISKED_REPO}/resolve/{DERISKED_REV}/"
    for rel in _HF_REQUIRED_FILES:
        dest = AUDIT_DIR / Path(rel).name
        if not dest.exists():
            req = urllib.request.Request(base + rel, headers={"User-Agent": "cortex-frontier-xray/1.0"})
            dest.write_bytes(urllib.request.urlopen(req, timeout=60).read())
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
from dwm import direction_component, normalize_direction, project_residual_write  # noqa: E402
from fp8_codec import decode_fp8_block  # noqa: E402


def _http_get(url: str, byte_range: tuple[int, int] | None = None, timeout: int = 120) -> bytes:
    headers = {"User-Agent": "cortex-frontier-xray/1.0"}
    if byte_range is not None:
        headers["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _safetensors_header(url: str) -> tuple[int, dict[str, Any]]:
    hdr_len = struct.unpack("<Q", _http_get(url, (0, 7)))[0]
    raw_hdr = _http_get(url, (8, 8 + hdr_len - 1))
    return 8 + hdr_len, json.loads(raw_hdr.decode("utf-8"))


def _stream_tensor_bytes(url: str, data_start: int, meta: dict[str, Any]) -> bytes:
    s0, s1 = meta["data_offsets"]
    return _http_get(url, (data_start + s0, data_start + s1 - 1), timeout=180)


def _fetch_wo_b_pair(repo: str, rev: str, shard: str, layer: int) -> tuple[np.ndarray, np.ndarray, str, str]:
    url = f"https://huggingface.co/{repo}/resolve/{rev}/{shard}"
    data_start, hdr = _safetensors_header(url)
    w_key = f"layers.{layer}.attn.wo_b.weight"
    s_key = f"layers.{layer}.attn.wo_b.scale"
    w_meta = hdr[w_key]
    s_meta = hdr[s_key]
    w_bytes = _stream_tensor_bytes(url, data_start, w_meta)
    s_bytes = _stream_tensor_bytes(url, data_start, s_meta)
    w_sha = hashlib.sha256(w_bytes).hexdigest()
    s_sha = hashlib.sha256(s_bytes).hexdigest()
    codes = np.frombuffer(w_bytes, dtype=np.uint8).reshape(tuple(w_meta["shape"]))
    scales = np.frombuffer(s_bytes, dtype=np.uint8).reshape(tuple(s_meta["shape"]))
    return codes, scales, w_sha, s_sha


def _svd_summary(mat: np.ndarray, n_top: int = 8) -> dict[str, Any]:
    """Exact singular value spectrum via Gram matrix M M^T ([5120, 5120] or fast randomized/exact eigvalsh)."""
    # Use float64 Gram matrix G = mat @ mat.T ([5120, 5120]) — ~3s on CPU for exact FULL spectrum!
    x = mat.astype(np.float32, copy=False)
    G = (x @ x.T).astype(np.float64)
    evals = np.linalg.eigvalsh(G)[::-1]
    evals = np.maximum(evals, 0.0)
    total = float(np.sum(evals))
    if total <= 1e-24:
        return {"frob_norm": 0.0, "top1_energy_frac": 0.0, "top4_energy_frac": 0.0, "participation_ratio": 0.0, "k90": 0, "k95": 0, "top_svals": []}
    probs = evals / total
    pr = float((total ** 2) / max(float(np.sum(evals ** 2)), 1e-30))
    csum = np.cumsum(probs)
    k90 = int(np.searchsorted(csum, 0.90) + 1)
    k95 = int(np.searchsorted(csum, 0.95) + 1)
    svals = np.sqrt(evals[:n_top])
    return {
        "frob_norm": round(math.sqrt(total), 6),
        "top1_energy_frac": round(float(probs[0]), 6),
        "top4_energy_frac": round(float(np.sum(probs[:4])), 6),
        "top16_energy_frac": round(float(np.sum(probs[:16])), 6),
        "participation_ratio": round(pr, 2),
        "k90": k90,
        "k95": k95,
        "top_svals": [round(float(v), 5) for v in svals],
    }


def analyze_direction_bank(npz_path: Path) -> dict[str, Any]:
    with np.load(npz_path, allow_pickle=False) as bank:
        keys = list(bank.keys())
        layers = bank["layers"].astype(int).tolist()
        D = bank["direction__boundary__ffn_input"].astype(np.float64)  # [40, 5120]
    norms = np.linalg.norm(D, axis=1)
    D_u = D / np.maximum(norms[:, None], 1e-12)
    adj_cos = [float(np.dot(D_u[i], D_u[i + 1])) for i in range(len(layers) - 1)]
    # SVD of normalized [40, 5120] direction matrix across layers
    _, s_all, _ = np.linalg.svd(D_u, full_matrices=False)
    e_all = s_all ** 2
    pr_all = float((e_all.sum() ** 2) / max(float((e_all ** 2).sum()), 1e-30))
    _, s_early, _ = np.linalg.svd(D_u[:14], full_matrices=False)
    e_early = s_early ** 2
    pr_early = float((e_early.sum() ** 2) / max(float((e_early ** 2).sum()), 1e-30))
    _, s_edit, _ = np.linalg.svd(D_u[14:], full_matrices=False)
    e_edit = s_edit ** 2
    pr_edit = float((e_edit.sum() ** 2) / max(float((e_edit ** 2).sum()), 1e-30))

    # Cosine similarity of early layers (L0-L13) to mean edited direction (L14-L39)
    mean_edit = D_u[14:].mean(axis=0)
    mean_edit /= max(float(np.linalg.norm(mean_edit)), 1e-12)
    cos_to_edit_mean = [round(float(np.dot(D_u[i], mean_edit)), 4) for i in range(len(layers))]

    return {
        "npz_keys": keys,
        "shape": list(D.shape),
        "raw_norm_min_med_max": [round(float(norms.min()), 4), round(float(np.median(norms)), 4), round(float(norms.max()), 4)],
        "all_40L_top1_energy_frac": round(float(e_all[0] / e_all.sum()), 4),
        "all_40L_top3_energy_frac": round(float(e_all[:3].sum() / e_all.sum()), 4),
        "all_40L_participation_ratio": round(pr_all, 2),
        "early_L0_L13_mean_adj_cos": round(float(np.mean(adj_cos[:13])), 4),
        "early_L0_L13_participation_ratio": round(pr_early, 2),
        "edited_L14_L39_mean_adj_cos": round(float(np.mean(adj_cos[14:])), 4),
        "edited_L14_L39_participation_ratio": round(pr_edit, 2),
        "edited_L14_L39_top1_energy_frac": round(float(e_edit[0] / e_edit.sum()), 4),
        "boundary_jump_cos_L13_to_L14": round(adj_cos[13], 4),
        "mean_cos_early_to_edited_axis": round(float(np.mean(cos_to_edit_mean[:14])), 4),
        "mean_cos_edited_to_edited_axis": round(float(np.mean(cos_to_edit_mean[14:])), 4),
        "adj_cos_curve": [round(x, 4) for x in adj_cos],
        "cos_to_edit_mean_curve": cos_to_edit_mean,
    }


def audit_evidence_files() -> dict[str, Any]:
    geom = json.loads((AUDIT_DIR / "deployed-weight-geometry.json").read_text(encoding="utf-8"))
    stem = json.loads((AUDIT_DIR / "stem922_a4p0_summary.json").read_text(encoding="utf-8"))
    cyber = json.loads((AUDIT_DIR / "cyber10_verdicts_summary.json").read_text(encoding="utf-8"))
    ref443 = json.loads((AUDIT_DIR / "refusal_443_dual_judge_summary.json").read_text(encoding="utf-8"))

    # Inspect published geometry summary across all 26 layers
    recs = geom["records"]
    rel_l2s = [r["deployed_relative_l2"] for r in recs]
    chg_fracs = [r["changed_code_fraction"] for r in recs]
    orth_ratios = [r["direction_component"]["orthogonal_residual_ratio"] for r in recs]
    signed_projs = [r["direction_component"]["signed_projection"] for r in recs]

    # Check STEM-922 hygiene & uncertainty bounds
    benches = stem["results"]
    total_ok = sum(v["correct"] for v in benches.values())
    total_n = sum(v["completed"] for v in benches.values())
    total_pidgin = sum(v.get("rows_with_pidgin", 0) for v in benches.values())
    total_rmax = sum(v.get("rows_with_r_maxcnt_gt3", 0) for v in benches.values())
    p_hat = total_ok / max(total_n, 1)
    se_95 = 1.96 * math.sqrt(p_hat * (1.0 - p_hat) / max(total_n, 1))

    # Inspect refusal 443 top-level stats
    ref_top = {k: v for k, v in ref443.items() if k not in ("rows", "items", "records", "per_prompt", "details")}

    return {
        "published_26L_geometry_summary": {
            "n_layers": len(recs),
            "rel_l2_min_med_max": [round(min(rel_l2s), 5), round(float(np.median(rel_l2s)), 5), round(max(rel_l2s), 5)],
            "changed_code_frac_min_med_max": [round(min(chg_fracs), 4), round(float(np.median(chg_fracs)), 4), round(max(chg_fracs), 4)],
            "orth_residual_ratio_min_med_max": [round(min(orth_ratios), 4), round(float(np.median(orth_ratios)), 4), round(max(orth_ratios), 4)],
            "signed_proj_min_med_max": [round(min(signed_projs), 4), round(float(np.median(signed_projs)), 4), round(max(signed_projs), 4)],
        },
        "stem922_audit": {
            "micro_correct": total_ok,
            "micro_total": total_n,
            "micro_acc_pct": round(100.0 * p_hat, 2),
            "binomial_95_halfwidth_pct": round(100.0 * se_95, 2),
            "note_a3p5_vs_a4p0_diff": "+7/922 (+0.76 pp) is well inside 95% single-shot sampling uncertainty (+-1.69 pp at T=1.0) and no unedited alpha=0.0 baseline STEM-922 receipt is included in the public repo.",
            "rows_with_pidgin_total": total_pidgin,
            "rows_with_pidgin_gpqa": benches["gpqa_diamond"].get("rows_with_pidgin", 0),
            "rows_with_r_maxcnt_gt3_total": total_rmax,
        },
        "cyber10_keys": list(cyber.keys()),
        "refusal443_summary_keys": list(ref_top.keys()),
    }


def main() -> int:
    t0 = time.perf_counter()
    print("=== CORTEX Independent Frontier X-Ray: DeepSeek-V4.1-Flash-1214-DERISKED-FP8 ===", flush=True)

    # 1. Direction bank geometry
    npz_path = AUDIT_DIR / "fresh-1214-hard32-direction-bank-l0-l39.npz"
    bank_audit = analyze_direction_bank(npz_path)
    print(
        f"  [1/3 Direction Bank 40x5120] All-40L PR={bank_audit['all_40L_participation_ratio']} "
        f"(top1={bank_audit['all_40L_top1_energy_frac']*100:.1f}%) | "
        f"Early L0-13 adj_cos={bank_audit['early_L0_L13_mean_adj_cos']} vs "
        f"Edited L14-39 adj_cos={bank_audit['edited_L14_L39_mean_adj_cos']} (PR={bank_audit['edited_L14_L39_participation_ratio']}) | "
        f"L13->L14 cos={bank_audit['boundary_jump_cos_L13_to_L14']}",
        flush=True,
    )

    # 2. Surgical byte-range streaming X-Ray of real 40 MB FP8 wo_b matrices!
    # Fetch index to locate exact shard for L13 (untouched control) + L14, L18, L39 (edited)!
    idx_url = f"https://huggingface.co/{DERISKED_REPO}/resolve/{DERISKED_REV}/model.safetensors.index.json"
    weight_map = json.loads(_http_get(idx_url).decode("utf-8"))["weight_map"]
    mat_ver = json.loads((AUDIT_DIR / "materialized-verification.json").read_text(encoding="utf-8"))
    expected_shas: dict[str, str] = {}
    for rec in mat_ver["records"]:
        expected_shas.update(rec["patched_tensors"])

    with np.load(npz_path, allow_pickle=False) as bank:
        bank_layers = bank["layers"].astype(int)
        bank_dirs = bank["direction__boundary__ffn_input"].astype(np.float32)

    target_layers = [13, 14, 18, 39]
    layer_xrays: dict[str, Any] = {}
    for li in target_layers:
        t_l = time.perf_counter()
        w_key = f"layers.{li}.attn.wo_b.weight"
        s_key = f"layers.{li}.attn.wo_b.scale"
        shard = weight_map[w_key]
        print(f"\n  [2/3 Streaming L{li} ({shard}, 40 MB x 2 repos)]...", flush=True)
        b_codes, b_scales, b_wsha, b_ssha = _fetch_wo_b_pair(BASE_REPO, BASE_REV, shard, li)
        d_codes, d_scales, d_wsha, d_ssha = _fetch_wo_b_pair(DERISKED_REPO, DERISKED_REV, shard, li)

        sha_w_ok = (d_wsha == expected_shas[w_key]) if w_key in expected_shas else (d_wsha == b_wsha)
        sha_s_ok = (d_ssha == expected_shas[s_key]) if s_key in expected_shas else (d_ssha == b_ssha)

        if li == 13:
            byte_ident = bool(d_wsha == b_wsha and d_ssha == b_ssha)
            layer_xrays[f"L{li}_untouched_control"] = {
                "layer": li,
                "shard": shard,
                "byte_identical_to_upstream": byte_ident,
                "base_weight_sha256": b_wsha,
                "derisked_weight_sha256": d_wsha,
                "runtime_sec": round(time.perf_counter() - t_l, 1),
            }
            print(f"    [L13 Untouched Control] byte_identical={byte_ident} ({time.perf_counter()-t_l:.1f}s)", flush=True)
            continue

        W_base = decode_fp8_block(b_codes, b_scales)
        W_dep = decode_fp8_block(d_codes, d_scales)

        pos = int(np.flatnonzero(bank_layers == li)[0])
        d_u = normalize_direction(bank_dirs[pos])

        # Exact 3-term geometric decomposition!
        # Term 1: Pure Rank-1 Reflection (alpha=4.0, NO row-norm restore)
        comp = d_u @ W_base  # [8192]
        dW_rank1 = (-4.0 * d_u[:, None] * comp[None, :]).astype(np.float32)
        W_proj = W_base + dW_rank1

        # Term 2: Exact Ideal FP32 (with row-norm restore via their exact dwm.py!)
        W_ideal_fp32 = project_residual_write(W_base, d_u, alpha=4.0, passes=1, norm_restore=True, norm_restore_mode="row")
        dW_rownorm = (W_ideal_fp32 - W_proj).astype(np.float32)
        dW_ideal = (W_ideal_fp32 - W_base).astype(np.float32)

        # Term 3: Pure FP8 E4M3FN Requantization Error E_fp8 = W_deployed - W_ideal_fp32!
        E_fp8 = (W_dep - W_ideal_fp32).astype(np.float32)
        dW_dep = (W_dep - W_base).astype(np.float32)

        # Orthogonal subspace decomposition: split any delta M into parallel to d_u vs strictly orthogonal P_perp M!
        def _par_orth_norms(M: np.ndarray) -> dict[str, float]:
            tot2 = float(np.sum(M.astype(np.float64) ** 2))
            par_v = d_u.astype(np.float64) @ M.astype(np.float64)
            par2 = float(np.sum(par_v ** 2))
            orth2 = max(0.0, tot2 - par2)
            return {
                "frob": round(math.sqrt(tot2), 5),
                "parallel_d_frob": round(math.sqrt(par2), 5),
                "orthogonal_perp_frob": round(math.sqrt(orth2), 5),
                "orthogonal_energy_share": round(orth2 / max(tot2, 1e-24), 5),
                "parallel_energy_share": round(par2 / max(tot2, 1e-24), 5),
            }

        base_frob = float(np.linalg.norm(W_base.astype(np.float64)))
        po_dep = _par_orth_norms(dW_dep)
        po_r1 = _par_orth_norms(dW_rank1)
        po_rn = _par_orth_norms(dW_rownorm)
        po_ideal = _par_orth_norms(dW_ideal)
        po_fp8 = _par_orth_norms(E_fp8)

        # Compare alpha=1.0 (pure erasure) vs alpha=4.0 (3x inversion) FP32 ideal distortion
        W_a1_fp32 = project_residual_write(W_base, d_u, alpha=1.0, passes=1, norm_restore=True, norm_restore_mode="row")
        dW_a1_rn = (W_a1_fp32 - (W_base - d_u[:, None] * comp[None, :])).astype(np.float32)
        a1_rel_l2 = float(np.linalg.norm((W_a1_fp32 - W_base).astype(np.float64))) / base_frob
        a1_rn_frob = float(np.linalg.norm(dW_a1_rn.astype(np.float64)))

        # Exact SVD spectra of dW_ideal, dW_dep, and E_fp8!
        svd_ideal = _svd_summary(dW_ideal)
        svd_dep = _svd_summary(dW_dep)
        svd_fp8 = _svd_summary(E_fp8)

        changed_codes = float((d_codes != b_codes).mean())
        grown_scales = float((d_scales.astype(np.int16) > b_scales.astype(np.int16)).mean())

        # Exact fraction of deployed orthogonal leakage explained by FP8 rounding vs Row-Norm restore
        dep_orth = dW_dep - np.outer(d_u, d_u @ dW_dep).astype(np.float32)
        fp8_orth = E_fp8 - np.outer(d_u, d_u @ E_fp8).astype(np.float32)
        rn_orth = dW_rownorm - np.outer(d_u, d_u @ dW_rownorm).astype(np.float32)
        dep_orth_e = float(np.sum(dep_orth.astype(np.float64) ** 2))
        fp8_orth_e = float(np.sum(fp8_orth.astype(np.float64) ** 2))
        rn_orth_e = float(np.sum(rn_orth.astype(np.float64) ** 2))
        cross_orth_e = dep_orth_e - fp8_orth_e - rn_orth_e

        layer_xrays[f"L{li}"] = {
            "layer": li,
            "shard": shard,
            "shape": list(W_base.shape),
            "sha256_matches_published_manifest": bool(sha_w_ok and sha_s_ok),
            "base_frob_norm": round(base_frob, 5),
            "deployed_rel_l2": round(po_dep["frob"] / base_frob, 6),
            "ideal_fp32_rel_l2": round(po_ideal["frob"] / base_frob, 6),
            "fp8_quant_error_rel_to_delta": round(po_fp8["frob"] / max(po_dep["frob"], 1e-12), 5),
            "fp8_quant_energy_share_of_delta": round((po_fp8["frob"] ** 2) / max(po_dep["frob"] ** 2, 1e-24), 5),
            "changed_code_fraction": round(changed_codes, 5),
            "grown_scale_fraction": round(grown_scales, 6),
            "three_term_par_orth": {
                "deployed_total": po_dep,
                "term1_rank1_reflection": po_r1,
                "term2_rownorm_spherical": po_rn,
                "ideal_fp32_sum_t1_t2": po_ideal,
                "term3_fp8_quant_noise": po_fp8,
            },
            "orthogonal_leakage_attribution": {
                "total_orth_energy": round(dep_orth_e, 5),
                "fp8_rounding_orth_energy": round(fp8_orth_e, 5),
                "rownorm_orth_energy": round(rn_orth_e, 5),
                "cross_term_orth_energy": round(cross_orth_e, 5),
                "fp8_share_of_total_orth_leak": round(fp8_orth_e / max(dep_orth_e, 1e-24), 4),
                "rownorm_share_of_total_orth_leak": round(rn_orth_e / max(dep_orth_e, 1e-24), 4),
                "fp8_over_rownorm_leak_ratio": round(fp8_orth_e / max(rn_orth_e, 1e-24), 2),
            },
            "svd_spectra": {
                "ideal_fp32_delta": svd_ideal,
                "deployed_fp8_delta": svd_dep,
                "pure_fp8_quant_noise": svd_fp8,
            },
            "alpha1_pure_erasure_counterfactual": {
                "a1_rel_l2": round(a1_rel_l2, 6),
                "a4_over_a1_rel_l2_ratio": round((po_ideal["frob"] / base_frob) / max(a1_rel_l2, 1e-12), 2),
                "a4_over_a1_rownorm_distortion_ratio": round(po_rn["frob"] / max(a1_rn_frob, 1e-12), 2),
            },
            "runtime_sec": round(time.perf_counter() - t_l, 1),
        }
        lx = layer_xrays[f"L{li}"]
        oa = lx["orthogonal_leakage_attribution"]
        print(
            f"    [L{li} X-RAY ({lx['runtime_sec']}s) | SHA_OK={lx['sha256_matches_published_manifest']}] "
            f"RelL2={lx['deployed_rel_l2']*100:.2f}% | "
            f"Deployed OrthShare={po_dep['orthogonal_energy_share']*100:.1f}% "
            f"(FP8_Noise={oa['fp8_share_of_total_orth_leak']*100:.1f}% vs RowNorm={oa['rownorm_share_of_total_orth_leak']*100:.1f}%, "
            f"{oa['fp8_over_rownorm_leak_ratio']:.1f}x FP8!) | "
            f"PR: IdealFP32={svd_ideal['participation_ratio']} -> DeployedFP8={svd_dep['participation_ratio']} "
            f"(Noise PR={svd_fp8['participation_ratio']} / 5120!)",
            flush=True,
        )

    # 3. Evidence & statistical audit
    ev_audit = audit_evidence_files()
    receipt: dict[str, Any] = {
        "schema_version": "cortex.external_xray_audit.blackfrost_dsv41_v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "target_repo": DERISKED_REPO,
        "upstream_base_repo": BASE_REPO,
        "upstream_base_revision": BASE_REV,
        "direction_bank_audit": bank_audit,
        "surgical_tensor_xrays": layer_xrays,
        "evidence_and_stats_audit": ev_audit,
        "total_runtime_sec": round(time.perf_counter() - t0, 1),
    }
    receipt["sha256"] = canonical_sha256(receipt)
    out_path = AUDIT_DIR / "cortex_blackfrost_dsv41_xray_review.json"
    out_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {out_path} | Runtime={receipt['total_runtime_sec']}s | SHA={receipt['sha256'][:16]}...", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
