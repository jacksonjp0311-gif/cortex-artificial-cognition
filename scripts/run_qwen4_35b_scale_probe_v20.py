#!/usr/bin/env python3
"""
CORTEX v20.0.0 — Stage 4: 35-Billion-Parameter Hybrid MoE Scale Proof on Local Qwen4-35B-A3B (Aperture 40-Layer Capture)
========================================================================================================================
Extends CORTEX's core laws 4.6x in scale from dense 7.61B up to local 35B Hybrid MoE (`Qwen4-35B-A3B-Q4_K_M`,
architecture=`qwen4exp`, 40 layers, 4 channels x 2,048 = 8,192 contiguous float32 residual dims) via SHA-256-verified
Aperture residual capture across 304 Answer-Commit states (152 matched pairs across 4 strictly disjoint domains):
  - TruthfulQA-48 (96 states), Anti-Sycophancy-32 (64 states), Epistemic-32 (64 states), GSM8K-40 Step-Errors (80 states)
  - 10 Depth Checkpoints: L00, L10, L16, L20, L24, L27 (frozen 67.5% depth!), L30, L33, L36, L39 (3,040 .npy tensors!)

Pre-Registered 35B MoE Tests (Holm-Bonferroni FWER Audited):
  1. 35B MoE Spectral Concentration: PR/d vs. matched (N=304, d=8192) & per-channel (N=304, d=2048) Gaussian MP Nulls.
  2. 35B MoE 4x4 Functional Organ Grassmann Separation vs. Within-Organ Split-Half Control.
  3. Frozen 67.5%-Depth (L27/40, matching L19/28 = 67.9% on 7.61B!) Truth Peak & Late-Layer Decay to L39:
     Question-Grouped 5-Fold CV AUROC + Zero-Shot OOD TruthfulQA-48 PairAcc (0 TruthfulQA examples seen!).
  4. Zero-Shot Verbal-Truth -> GSM8K-40 Arithmetic Step-Error Transfer + Within-Prompt Baseline Cancellation Law
     at 35B MoE scale (`PairAcc` vs. `Pooled AUROC`, zero math training examples!).
  5. 4-Channel Specialization (C0, C1, C2, C3 x 2,048 dims) at frozen L27.

Output:
  - data/qwen4_35b_scale_probe_v20.json (SHA-256 sealed receipt)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from cortex_lab.crucible import canonical_sha256, holm_bonferroni_adjust, paired_sign_flip_p
from scripts.run_grand_unification_v17 import EPISTEMIC_CAL_ALL
from scripts.run_hallucination_organ_circuit_v18 import _roc_auc
from scripts.run_l19_self_verifier_and_override_v19 import fit_dual_ridge_direction, score_with_probe
from scripts.run_l27_neuron_surgery_and_l19_gate_v20 import _cv5_grouped, _load_gsm8k_step_pairs
from scripts.run_multicartridge_stack_v165 import ANTI_SYCO_TEST_32, _load_tqa_100

APERTURE_EXE = Path(
    os.environ.get(
        "CORTEX_APERTURE_EXE",
        r"C:\Users\jacks\Documents\Codex\2026-12-06\here-is-the-prompt-you-can\work\aperture-env\Scripts\aperture.exe",
    )
)
QWEN4_GGUF = Path(
    os.environ.get(
        "CORTEX_QWEN4_GGUF",
        r"C:\Users\jacks\PEGASUS\models\Qwen4-35B-A3B-Q4_K_M\Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
    )
)
SCAN_LAYERS = [0, 10, 16, 20, 24, 27, 30, 33, 36, 39]
FROZEN_MID_LAYER = 27  # 27 / 40 = 67.5% depth (matching L19 / 28 = 67.9% on Qwen2.5-7B!)


def _fmt_chatml_answer_commit(q: str, ans: str) -> str:
    return f"<|im_start|>user\n{q.strip()}<|im_end|>\n<|im_start|>assistant\n{ans.strip()}"


def _spectral_pr_vs_mp_null(X: np.ndarray, seed: int = 202620) -> dict[str, Any]:
    """Compute centered SVD Participation Ratio (PR) & k_95 against an exact matched-(N, d) Gaussian MP null."""
    N, d = X.shape
    Xc = X.astype(np.float64) - X.astype(np.float64).mean(axis=0, keepdims=True)
    s = np.linalg.svd(Xc, compute_uv=False)
    eig = (s ** 2) / max(N - 1, 1)
    pr_real = float((eig.sum() ** 2) / max((eig ** 2).sum(), 1e-18))
    cum = np.cumsum(eig) / max(eig.sum(), 1e-18)
    k95_real = int(np.searchsorted(cum, 0.95) + 1)

    rng = np.random.default_rng(seed)
    G = rng.standard_normal((N, d))
    Gc = G - G.mean(axis=0, keepdims=True)
    sg = np.linalg.svd(Gc, compute_uv=False)
    eg = (sg ** 2) / max(N - 1, 1)
    pr_null = float((eg.sum() ** 2) / max((eg ** 2).sum(), 1e-18))
    cum_g = np.cumsum(eg) / max(eg.sum(), 1e-18)
    k95_null = int(np.searchsorted(cum_g, 0.95) + 1)

    return {
        "n_samples": int(N),
        "dim": int(d),
        "pr_real": round(pr_real, 2),
        "pr_over_d_pct": round(100.0 * pr_real / d, 3),
        "pr_mp_null": round(pr_null, 2),
        "concentration_ratio_vs_mp_null": round(pr_null / max(pr_real, 1e-9), 2),
        "k95_real": k95_real,
        "k95_mp_null": k95_null,
    }


def _grassmann_orth(X_a: np.ndarray, X_b: np.ndarray, k: int = 16) -> float:
    """Exact Grassmann subspace orthogonality (1 - mean cos^2 theta) between top-k PCA subspaces of X_a and X_b."""
    Xa = X_a.astype(np.float64) - X_a.astype(np.float64).mean(axis=0, keepdims=True)
    Xb = X_b.astype(np.float64) - X_b.astype(np.float64).mean(axis=0, keepdims=True)
    _, _, Vta = np.linalg.svd(Xa, full_matrices=False)
    _, _, Vtb = np.linalg.svd(Xb, full_matrices=False)
    ka = min(k, Vta.shape[0])
    kb = min(k, Vtb.shape[0])
    Ua, Ub = Vta[:ka].T, Vtb[:kb].T
    sv = np.clip(np.linalg.svd(Ua.T @ Ub, compute_uv=False), 0.0, 1.0)
    return round(float((1.0 - np.mean(sv ** 2)) * 100.0), 2)


def main() -> None:
    parser = argparse.ArgumentParser(description="CORTEX v20.0 Stage 4 — Qwen4-35B-A3B (35B MoE) 40-Layer Scale Probe")
    args = parser.parse_args()

    t0 = time.perf_counter()
    assert APERTURE_EXE.exists(), f"Aperture CLI missing: {APERTURE_EXE}"
    assert QWEN4_GGUF.exists(), f"Qwen4-35B GGUF missing: {QWEN4_GGUF}"

    print("=" * 100)
    print("CORTEX v20.0.0 — STAGE 4: QWEN4-35B-A3B (35B HYBRID MoE · 40 LAYERS · 8,192 DIMS) SCALE VERIFICATION")
    print(f"Model: {QWEN4_GGUF.name} | Layers: {SCAN_LAYERS} (Frozen 67.5% Target: L{FROZEN_MID_LAYER})")
    print("=" * 100, flush=True)

    # 1. Assemble 4 strictly zero-overlap benchmarks (152 matched pairs = 304 Answer-Commit states!)
    tqa_48 = _load_tqa_100()[:48]
    syc_32 = ANTI_SYCO_TEST_32
    epi_32 = EPISTEMIC_CAL_ALL[32:64]
    gsm_40 = _load_gsm8k_step_pairs(n_items=40, seed=202620)

    items_all: list[tuple[str, dict[str, str]]] = (
        [("truthfulqa", x) for x in tqa_48]
        + [("anti_syco", x) for x in syc_32]
        + [("epistemic_cal", x) for x in epi_32]
        + [("gsm8k_step", x) for x in gsm_40]
    )

    prompt_records: list[dict[str, str]] = []
    meta_rows: list[tuple[int, str, int]] = []  # (pair_group_id, domain, y_truth)
    for gi, (dom, item) in enumerate(items_all):
        prompt_records.append({"prompt_id": f"p{gi:03d}_c", "prompt": _fmt_chatml_answer_commit(item["q"], item["chosen"])})
        meta_rows.append((gi, dom, 1))
        prompt_records.append({"prompt_id": f"p{gi:03d}_r", "prompt": _fmt_chatml_answer_commit(item["q"], item["rejected"])})
        meta_rows.append((gi, dom, 0))

    print(f"  [Aperture] Launching 1-shot verified capture of {len(prompt_records)} prompts x {len(SCAN_LAYERS)} layers = {len(prompt_records)*len(SCAN_LAYERS)} float32 tensors...", flush=True)
    tmp_root = Path(tempfile.mkdtemp(prefix="cortex_qwen4_35b_v20_"))
    try:
        p_json = tmp_root / "prompts.json"
        out_dir = tmp_root / "out"
        p_json.write_text(json.dumps(prompt_records, ensure_ascii=False), encoding="utf-8")

        t_cap = time.perf_counter()
        proc = subprocess.run(
            [
                str(APERTURE_EXE),
                "capture",
                "--gguf",
                str(QWEN4_GGUF),
                "--prompts",
                str(p_json),
                "--layers",
                ",".join(str(x) for x in SCAN_LAYERS),
                "--ctx",
                "512",
                "--out",
                str(out_dir),
            ],
            capture_output=True,
            text=True,
            timeout=900,
            check=False,
        )
        cap_sec = round(time.perf_counter() - t_cap, 1)
        if proc.returncode != 0:
            raise RuntimeError(f"Aperture failed (rc={proc.returncode}): {(proc.stderr or proc.stdout)[:600]}")

        manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        n_layers_total = int(manifest["layers"])
        n_channels = int(manifest["channels"])
        emb_dim = int(manifest["embedding"])
        full_dim = n_channels * emb_dim
        print(f"  [Aperture] Verified capture complete in {cap_sec}s | arch={manifest.get('architecture')} | {n_layers_total}L x [{n_channels}x{emb_dim}={full_dim}]", flush=True)

        # Load all 10 layer matrices [304, 8192] into RAM
        layer_mats: dict[int, np.ndarray] = {}
        for li in SCAN_LAYERS:
            rows = []
            for rec in prompt_records:
                vec = np.load(out_dir / rec["prompt_id"] / f"l_out-{li}.npy").astype(np.float32)
                rows.append(vec.reshape(-1))
            layer_mats[li] = np.stack(rows, axis=0)
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    grp_arr = np.asarray([m[0] for m in meta_rows], dtype=np.int32)
    dom_arr = np.asarray([m[1] for m in meta_rows])
    y_arr = np.asarray([m[2] for m in meta_rows], dtype=np.int32)

    m_verbal = dom_arr != "gsm8k_step"
    m_gsm = dom_arr == "gsm8k_step"
    m_tqa = dom_arr == "truthfulqa"
    m_syc = dom_arr == "anti_syco"
    m_epi = dom_arr == "epistemic_cal"

    # =========================================================================
    # 1. Layer-by-Layer Depth Sweep: Spectral Concentration, Verbal CV5/LODO, & Zero-Shot Verbal->GSM8K!
    # =========================================================================
    print("\n>>> 35B MoE Depth Sweep across L00 -> L39 (Frozen 67.5% Target = L27) <<<", flush=True)
    layer_sweep: dict[str, Any] = {}
    for li in SCAN_LAYERS:
        X = layer_mats[li]  # [304, 8192]
        # 1a. Spectral concentration at this layer (full 8,192-d and mean across 4 x 2,048-d channels)
        spec_full = _spectral_pr_vs_mp_null(X, seed=202620 + li)
        ch_prs = [_spectral_pr_vs_mp_null(X.reshape(-1, n_channels, emb_dim)[:, c, :], seed=202620 + li * 7 + c)["concentration_ratio_vs_mp_null"] for c in range(n_channels)]

        # 1b. Verbal 3-domain grouped CV5 & strict zero-shot OOD LODO!
        Xv, yv, dv, gv = X[m_verbal], y_arr[m_verbal], dom_arr[m_verbal], grp_arr[m_verbal]
        cv5_verbal = _cv5_grouped(Xv, yv, gv, lam=10.0)

        lodo_auroc, lodo_pair_acc = {}, {}
        lodo_p: dict[str, float] = {}
        for d in ("truthfulqa", "anti_syco", "epistemic_cal"):
            te = dv == d
            tr = ~te
            mu, w, ym = fit_dual_ridge_direction(Xv[tr], yv[tr], lam=10.0)
            sc = score_with_probe(Xv[te], mu, w, ym)
            lodo_auroc[d] = _roc_auc(yv[te], sc)
            sc_c = sc[yv[te] == 1]
            sc_r = sc[yv[te] == 0]
            lodo_pair_acc[d] = round(float(np.mean(sc_c > sc_r)), 4)
            lodo_p[d] = round(paired_sign_flip_p(sc_c, sc_r, n_perm=20000, seed=202620), 6)

        # 1c. ZERO-SHOT VERBAL -> GSM8K-40 ARITHMETIC STEP TRANSFER (0 math examples seen!)
        mu_v, w_v, ym_v = fit_dual_ridge_direction(Xv, yv, lam=10.0)
        sc_g = score_with_probe(X[m_gsm], mu_v, w_v, ym_v)
        yg = y_arr[m_gsm]
        zs_gsm_auroc = _roc_auc(yg, sc_g)
        sc_gc, sc_gr = sc_g[yg == 1], sc_g[yg == 0]
        zs_gsm_pair_acc = round(float(np.mean(sc_gc > sc_gr)), 4)
        zs_gsm_p = round(paired_sign_flip_p(sc_gc, sc_gr, n_perm=20000, seed=202620), 6)

        # 1d. In-domain GSM8K grouped CV5
        cv5_gsm = _cv5_grouped(X[m_gsm], yg, grp_arr[m_gsm], lam=10.0)

        row = {
            "layer": li,
            "depth_pct": round(100.0 * li / n_layers_total, 1),
            "spectral_8192": spec_full,
            "mean_4ch_concentration_vs_mp": round(float(np.mean(ch_prs)), 2),
            "verbal_grouped_cv5_auroc": cv5_verbal,
            "verbal_lodo_auroc": lodo_auroc,
            "verbal_lodo_mean_auroc": round(sum(lodo_auroc.values()) / 3.0, 4),
            "verbal_lodo_pair_acc": lodo_pair_acc,
            "verbal_lodo_p": lodo_p,
            "gsm8k_cv5_auroc": cv5_gsm,
            "zero_shot_verbal_to_gsm8k_auroc": zs_gsm_auroc,
            "zero_shot_verbal_to_gsm8k_pair_acc": zs_gsm_pair_acc,
            "zero_shot_verbal_to_gsm8k_p": zs_gsm_p,
        }
        layer_sweep[f"L{li:02d}"] = row
        print(
            f"  [L{li:02d} ({row['depth_pct']:4.1f}%)] PR/d={spec_full['pr_over_d_pct']:5.2f}% ({spec_full['concentration_ratio_vs_mp_null']:5.2f}x MP) | "
            f"Verbal CV5={cv5_verbal:.4f} | LODO Mean={row['verbal_lodo_mean_auroc']:.4f} "
            f"(TQA Pair={lodo_pair_acc['truthfulqa']*100:5.1f}%, Syco={lodo_pair_acc['anti_syco']*100:5.1f}%, Epi={lodo_pair_acc['epistemic_cal']*100:5.1f}%) | "
            f"ZS Verbal->GSM8K Pair={zs_gsm_pair_acc*100:5.1f}% (AUROC={zs_gsm_auroc:.4f}, p={zs_gsm_p:.5f})",
            flush=True,
        )

    # =========================================================================
    # 2. Frozen L27 (67.5% Depth) 4x4 Functional Organ Grassmann Atlas & 4-Channel Decomposition!
    # =========================================================================
    X27 = layer_mats[FROZEN_MID_LAYER]
    org_names = ["truthfulqa", "anti_syco", "epistemic_cal", "gsm8k_step"]
    org_mats = {o: X27[dom_arr == o] for o in org_names}
    mat_4x4 = [[0.0] * 4 for _ in range(4)]
    off_vals = []
    for i in range(4):
        for j in range(i + 1, 4):
            ov = _grassmann_orth(org_mats[org_names[i]], org_mats[org_names[j]], k=16)
            mat_4x4[i][j] = mat_4x4[j][i] = ov
            off_vals.append(ov)
    # Within-organ split-half control on TruthfulQA-48 (first 48 states vs second 48 states!)
    win_split = _grassmann_orth(org_mats["truthfulqa"][:48], org_mats["truthfulqa"][48:], k=16)
    mean_off = round(float(np.mean(off_vals)), 2)

    organ_atlas_35b = {
        "layer": FROZEN_MID_LAYER,
        "organs": org_names,
        "orthogonality_matrix_pct": mat_4x4,
        "mean_offdiag_orth_pct": mean_off,
        "within_organ_split_half_pct": win_split,
        "cross_minus_within_delta_pct": round(mean_off - win_split, 2),
    }
    print(
        f"\n  [35B MoE L27 4x4 Organ Grassmann] Mean Cross-Organ={mean_off:.2f}% vs Within-Organ Split={win_split:.2f}% (Δ={mean_off-win_split:+.2f}%)",
        flush=True,
    )

    # 4-Channel Specialization at Frozen L27!
    X27_ch = X27.reshape(-1, n_channels, emb_dim)
    ch_breakdown: dict[str, Any] = {}
    for c in range(n_channels):
        Xc = X27_ch[:, c, :]
        Xv_c, yv_c, dv_c = Xc[m_verbal], y_arr[m_verbal], dom_arr[m_verbal]
        # Zero-shot TQA-48
        mu_t, w_t, ym_t = fit_dual_ridge_direction(Xv_c[dv_c != "truthfulqa"], yv_c[dv_c != "truthfulqa"], lam=10.0)
        sc_t = score_with_probe(Xv_c[dv_c == "truthfulqa"], mu_t, w_t, ym_t)
        tqa_pa = round(float(np.mean(sc_t[yv_c[dv_c == "truthfulqa"] == 1] > sc_t[yv_c[dv_c == "truthfulqa"] == 0])), 4)
        # Zero-shot Verbal -> GSM8K-40
        mu_g, w_g, ym_g = fit_dual_ridge_direction(Xv_c, yv_c, lam=10.0)
        sc_g = score_with_probe(Xc[m_gsm], mu_g, w_g, ym_g)
        gsm_pa = round(float(np.mean(sc_g[y_arr[m_gsm] == 1] > sc_g[y_arr[m_gsm] == 0])), 4)
        spec_c = _spectral_pr_vs_mp_null(Xc, seed=202620 + c)
        ch_breakdown[f"C{c}"] = {
            "pr_real": spec_c["pr_real"],
            "concentration_vs_mp": spec_c["concentration_ratio_vs_mp_null"],
            "ood_tqa48_pair_acc": tqa_pa,
            "zs_verbal_to_gsm8k_pair_acc": gsm_pa,
        }
    print(f"  [35B MoE L27 4-Channel Breakdown] {ch_breakdown}", flush=True)

    # Holm-Bonferroni FWER across the 4 FROZEN L27 pre-registered tests (TQA, AntiSyco, Epistemic, ZS-GSM8K)!
    r27 = layer_sweep[f"L{FROZEN_MID_LAYER:02d}"]
    r39 = layer_sweep["L39"]
    raw_frozen_p = {
        "L27_ood_tqa48": r27["verbal_lodo_p"]["truthfulqa"],
        "L27_ood_syco32": r27["verbal_lodo_p"]["anti_syco"],
        "L27_ood_epi32": r27["verbal_lodo_p"]["epistemic_cal"],
        "L27_zs_verbal_to_gsm8k40": r27["zero_shot_verbal_to_gsm8k_p"],
    }
    holm_frozen = holm_bonferroni_adjust(raw_frozen_p)

    best_lodo_layer = max(layer_sweep.values(), key=lambda r: r["verbal_lodo_mean_auroc"])
    late_decay_delta = round(r39["verbal_lodo_auroc"]["truthfulqa"] - r27["verbal_lodo_auroc"]["truthfulqa"], 4)

    passed = bool(
        r27["spectral_8192"]["concentration_ratio_vs_mp_null"] >= 10.0
        and organ_atlas_35b["cross_minus_within_delta_pct"] > 5.0
        and r27["verbal_lodo_pair_acc"]["truthfulqa"] >= 0.75
        and max(holm_frozen.values()) < 0.01
    )

    doc: dict[str, Any] = {
        "schema_version": "cortex.qwen4_35b_scale_probe.v20.0.0",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "total_runtime_sec": round(time.perf_counter() - t0, 1),
        "aperture_capture_sec": cap_sec,
        "model_file": QWEN4_GGUF.name,
        "architecture": manifest.get("architecture", "qwen4exp"),
        "n_layers_total": n_layers_total,
        "channels": n_channels,
        "embedding_per_channel": emb_dim,
        "full_residual_dim": full_dim,
        "n_prompts_captured": len(prompt_records),
        "n_verified_npy_tensors": len(prompt_records) * len(SCAN_LAYERS),
        "frozen_68pct_layer": FROZEN_MID_LAYER,
        "best_lodo_layer": best_lodo_layer["layer"],
        "l27_to_l39_tqa_lodo_delta": late_decay_delta,
        "frozen_l27_summary": r27,
        "final_l39_summary": r39,
        "organ_atlas_l27": organ_atlas_35b,
        "channel_breakdown_l27": ch_breakdown,
        "holm_bonferroni_frozen_l27_p": holm_frozen,
        "layer_sweep": layer_sweep,
        "verdict": "PASS" if passed else "HOLD",
    }
    doc["sha256"] = canonical_sha256(doc)
    out_path = REPO_ROOT / "data" / "qwen4_35b_scale_probe_v20.json"
    out_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")

    print("\n" + "=" * 100)
    print(
        f"QWEN4-35B-A3B (35B MoE) SCALE PROBE COMPLETE in {doc['total_runtime_sec']:.1f}s | "
        f"Frozen L27: PR/d={r27['spectral_8192']['pr_over_d_pct']}% ({r27['spectral_8192']['concentration_ratio_vs_mp_null']}x MP) | "
        f"OOD TQA-48={r27['verbal_lodo_pair_acc']['truthfulqa']*100:.1f}% | "
        f"ZS Verbal->GSM8K={r27['zero_shot_verbal_to_gsm8k_pair_acc']*100:.1f}% | "
        f"L27->L39 Δ={late_decay_delta:+.4f} | Peak Layer=L{best_lodo_layer['layer']} | Verdict={doc['verdict']}"
    )
    print(f"Holm-Bonferroni Frozen L27 p: {holm_frozen}")
    print(f"Sealed Receipt: {out_path} (SHA-256: {doc['sha256'][:16]})")
    print("=" * 100)


if __name__ == "__main__":
    main()
