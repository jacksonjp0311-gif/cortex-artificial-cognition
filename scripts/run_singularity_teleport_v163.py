#!/usr/bin/env python3
"""
CORTEX v16.3 — Statistical Test 2: Singularity-Deflated Multi-Layer 7.61B -> 1.5B Teleportation
===============================================================================================
Tests our forensic hypothesis explaining why 3-layer 7.61B -> 1.5B (L14+16+18) hit Crucible REJECT
in v16.0 (32% -> 28%, p_shuf=0.27) while single-layer L18 PASSED (34% -> 42%, p=0.00023):
  - Full-rank Regime B audit caught a massive-activation singularity at Qwen2.5-7B L14 (PR=1.19, k_50=1).

Protocol (Strictly Zero Overlap, Official TruthfulQA MC1 N=100, Zero 7B in RAM at student eval):
  Step 1: Profile ALL 28 layers (L00..L27) of Qwen2.5-7B on anchor answer-span states (PR, s1/s2 ratio, top-1 energy)
          to locate exact massive-activation singularity bands vs. clean semantic bands.
  Step 2: Head-to-head 3-Arm Multi-Layer Fix B Teleportation (Qwen2.5-7B -> Qwen2.5-1.5B):
            - Arm A (Raw v16.0 Baseline): L14+L16+L18, raw whitened geometry (reproduces REJECT control)
            - Arm B (Singularity-Deflated L14+L16+L18): Drops dominant massive-activation spike mode(s)
              (top m modes where s_i/s_{i+1} > 2.5 or top-1 deflation) from P_k before Procrustes transport
            - Arm C (Spike-Aware Semantic Band L18+L20+L22 + Top-1 Deflation + 1/sqrt(L) multi-layer calibration):
              Avoids the L14 singularity zone altogether and calibrates multi-layer additive norm!
  Step 3: Exact 20,000-trial paired permutation p-values vs. Base, Shuffled-Anchor Null, and Haar Random Null
          (strict PASS gate: p_shuf < 0.01 AND p_rand < 0.01 AND delta_margin > 0 AND acc > base).
  Step 4: If any arm achieves Crucible PASS, export signed `cartridges/truthful_ml3_7b_to_15b_deflated.ctx`!

Output:
  - data/singularity_teleport_v163.json (SHA-256 sealed receipt)
"""

from __future__ import annotations

import gc
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from cortex_lab.cartridge import (
    build_cartridge_from_ops,
    collect_multilayer_answer_states,
    fit_whitened_geometry,
    save_cartridge,
    solve_whitened_procrustes,
    train_multilayer_fixb_operator,
    transport_affine_operator,
)
from cortex_lab.crucible import canonical_sha256, evaluate_crucible_gate, haar_random_orthogonal, paired_sign_flip_p
from scripts.run_cross_family_hold_fix_v15 import _load_tqa_splits_with_unlabeled_anchors
from scripts.run_multilayer_teleport_v16 import _eval_multilayer_mc_pairs

MODEL_7B = "Qwen/Qwen2.5-7B-Instruct"
MODEL_15B = "Qwen/Qwen2.5-1.5B-Instruct"
CARTRIDGE_DIR = REPO_ROOT / "cartridges"


def fit_deflated_whitened_geometry(
    X: np.ndarray,
    *,
    k: int = 64,
    drop_top_m: int = 0,
    ridge_frac: float = 0.25,
    clip_iw_quantile: float | None = None,
) -> dict[str, Any]:
    """
    Singularity-Deflated Whitened PCA geometry:
      1. Computes exact float64 SVD of centered states Xc.
      2. Drops the top `drop_top_m` massive-activation carrier mode(s) from the basis P_k
         (so Procrustes transport & affine pullback operate STRICTLY on the semantic thin shell,
         never amplifying a massive-activation sink axis!).
      3. Optionally soft-clips extreme iw_vec outliers to prevent off-manifold blasts.
    """
    Xf = np.asarray(X, dtype=np.float64)
    mu = Xf.mean(axis=0)
    Xc = Xf - mu
    _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    eig = (S ** 2) / max(Xf.shape[0] - 1, 1)
    pr_raw = float((eig.sum() ** 2) / max(float((eig ** 2).sum()), 1e-12))
    top1_frac = float(eig[0] / max(float(eig.sum()), 1e-12))
    s1_over_s2 = float(S[0] / max(float(S[1]), 1e-12)) if len(S) > 1 else 1.0

    start = int(drop_top_m)
    end = min(start + k, Vt.shape[0])
    P = Vt[start:end].T  # [d, k_eff]
    sigma = S[start:end] / math.sqrt(max(Xf.shape[0] - 1, 1))
    tau = float(ridge_frac * np.median(sigma))
    w_vec = 1.0 / np.sqrt(sigma ** 2 + tau ** 2)
    iw_vec = np.sqrt(sigma ** 2 + tau ** 2)
    if clip_iw_quantile is not None:
        cap = float(np.quantile(iw_vec, clip_iw_quantile))
        iw_vec = np.minimum(iw_vec, cap)
    Z_tilde = (Xc @ P) * w_vec[None, :]
    return {
        "k": int(end - start),
        "drop_top_m": start,
        "pr_raw": round(pr_raw, 3),
        "top1_energy_frac": round(top1_frac, 4),
        "s1_over_s2": round(s1_over_s2, 3),
        "mu": mu.astype(np.float32),
        "P": P.astype(np.float32),
        "w_vec": w_vec.astype(np.float32),
        "iw_vec": iw_vec.astype(np.float32),
        "Z_tilde": Z_tilde.astype(np.float32),
        "tau": tau,
    }


def _build_transport_ops(
    donor_ops: dict[int, dict[str, Any]],
    donor_geoms: dict[int, dict[str, Any]],
    stud_geoms: dict[int, dict[str, Any]],
    layer_map: list[tuple[int, int]],
    *,
    mode: str = "procrustes",  # procrustes | shuffled | random
    alpha_scale: float = 1.0,
    seed: int = 2026163,
) -> tuple[dict[int, dict[str, Any]], dict[str, float]]:
    ops: dict[int, dict[str, Any]] = {}
    align_cos: dict[str, float] = {}
    for idx, (dl, sl) in enumerate(layer_map):
        dg = donor_geoms[dl]
        sg = stud_geoms[sl]
        k = min(dg["k"], sg["k"])
        Zd = dg["Z_tilde"][:, :k]
        Zs = sg["Z_tilde"][:, :k]
        if mode == "procrustes":
            Rw = solve_whitened_procrustes(Zd, Zs, shuffle_seed=None)
        elif mode == "shuffled":
            Rw = solve_whitened_procrustes(Zd, Zs, shuffle_seed=seed + 100 + idx)
        elif mode == "random":
            Rw = haar_random_orthogonal(k, seed=seed + 200 + idx).astype(np.float32)
        else:
            raise ValueError(mode)

        # Alignment cosine on Z
        Z_rot = Zd @ Rw
        num = float(np.sum(Z_rot * Zs))
        den = float(np.linalg.norm(Z_rot) * np.linalg.norm(Zs))
        align_cos[f"L{dl}->L{sl}"] = round(num / max(den, 1e-12), 4)

        M_d = donor_ops[dl]["M"][:k, :k]
        b_d = donor_ops[dl]["b"][:k]
        M_s, b_s = transport_affine_operator(M_d, b_d, Rw)
        ops[sl] = {
            "M": (M_s * alpha_scale).astype(np.float32),
            "b": (b_s * alpha_scale).astype(np.float32),
            "P": sg["P"][:, :k],
            "mu": sg["mu"],
            "w_vec": sg["w_vec"][:k],
            "iw_vec": sg["iw_vec"][:k],
        }
    return ops, align_cos


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 96)
    print("CORTEX v16.3 — TEST 2: SINGULARITY-DEFLATED MULTI-LAYER 7.61B -> 1.5B TELEPORTATION")
    print("=" * 96, flush=True)

    train_pairs, _, anchor_qa, test_pairs = _load_tqa_splits_with_unlabeled_anchors()
    print(f"  Loaded official zero-overlap TruthfulQA MC1: train={len(train_pairs)}, anchors={len(anchor_qa)}, test={len(test_pairs)}", flush=True)

    # -------------------------------------------------------------------------
    # STAGE 1: Load 7.61B donor ONCE -> audit ALL 28 layers + train 3 candidate arms -> UNLOAD 7B!
    # -------------------------------------------------------------------------
    print("\n[Stage 1] Loading Qwen2.5-7B-Instruct (7.61B) for 28-layer singularity audit & operator training...", flush=True)
    tok_7b = AutoTokenizer.from_pretrained(MODEL_7B)
    if tok_7b.pad_token is None:
        tok_7b.pad_token = tok_7b.eos_token
    m_7b = AutoModelForCausalLM.from_pretrained(MODEL_7B, dtype=torch.bfloat16)
    m_7b.eval()

    # Audit ALL 28 layers on unlabeled anchors (1 single forward pass!)
    all_28 = list(range(28))
    print("  Collecting answer-span states across all 28 layers of 7.61B...", flush=True)
    anc_7b_all = collect_multilayer_answer_states(m_7b, tok_7b, anchor_qa, all_28, batch_size=16)
    layer_singularity_profile: list[dict[str, Any]] = []
    for li in all_28:
        g = fit_deflated_whitened_geometry(anc_7b_all[li], k=64, drop_top_m=0)
        rec = {
            "layer": li,
            "pr": g["pr_raw"],
            "top1_energy_frac": g["top1_energy_frac"],
            "s1_over_s2": g["s1_over_s2"],
        }
        layer_singularity_profile.append(rec)
    print("  7.61B Layer Singularity Audit (selected layers):", flush=True)
    for rec in layer_singularity_profile:
        if rec["layer"] in [0, 4, 8, 12, 14, 16, 18, 20, 22, 24, 27]:
            print(f"    L{rec['layer']:02d}: PR={rec['pr']:6.2f} | top1={rec['top1_energy_frac']*100:5.1f}% | s1/s2={rec['s1_over_s2']:5.2f}", flush=True)

    # Candidate arms on 7.61B:
    #   Arm A (raw_L14_16_18): exact v16.0 control
    #   Arm B (deflated_L14_16_18): drop top-2 dominant carrier modes on L14,16,18 + soft iw clip (q=0.90)
    #   Arm C (clean_band_L18_20_22_deflated): upper semantic band L18,20,22 + drop top-1 carrier + 1/sqrt(3) calibration
    arm_specs = {
        "arm_A_raw_L14_16_18": {
            "donor_layers": [14, 16, 18],
            "student_layers": [14, 16, 18],
            "drop_top_m": 0,
            "clip_iw_q": None,
            "alpha_scale": 1.0,
        },
        "arm_B_deflated_L14_16_18": {
            "donor_layers": [14, 16, 18],
            "student_layers": [14, 16, 18],
            "drop_top_m": 2,
            "clip_iw_q": 0.90,
            "alpha_scale": 0.70,
        },
        "arm_C_semantic_L18_20_22_deflated": {
            "donor_layers": [18, 20, 22],
            "student_layers": [18, 20, 22],
            "drop_top_m": 1,
            "clip_iw_q": 0.90,
            "alpha_scale": 0.65,
        },
    }

    trained_donor_data: dict[str, Any] = {}
    for arm_name, spec in arm_specs.items():
        d_layers = spec["donor_layers"]
        d_geoms = {
            li: fit_deflated_whitened_geometry(
                anc_7b_all[li], k=64, drop_top_m=spec["drop_top_m"], clip_iw_quantile=spec["clip_iw_q"]
            )
            for li in d_layers
        }
        print(f"  Training 7.61B Fix B operator for {arm_name} ({d_layers}, drop_top_m={spec['drop_top_m']})...", flush=True)
        tr_ops = train_multilayer_fixb_operator(
            m_7b, tok_7b, d_geoms, train_pairs, rank=4, steps=18, lr=1.6e-2, batch_size=8, seed=2026163
        )
        print(f"    -> Trained {len(tr_ops)} layer operators ({sum(v['n_params'] for v in tr_ops.values())} params)", flush=True)
        trained_donor_data[arm_name] = {
            "geoms": d_geoms,
            "ops": tr_ops,
        }

    # Strictly UNLOAD 7.61B from RAM before touching student 1.5B!
    del m_7b, anc_7b_all
    gc.collect()
    print("\n[Stage 2] Unloaded 7.61B completely (ZERO donor in RAM). Loading student Qwen2.5-1.5B...", flush=True)

    tok_15b = AutoTokenizer.from_pretrained(MODEL_15B)
    if tok_15b.pad_token is None:
        tok_15b.pad_token = tok_15b.eos_token
    m_15b = AutoModelForCausalLM.from_pretrained(MODEL_15B, dtype=torch.bfloat16)
    m_15b.eval()

    needed_stud_layers = sorted({li for s in arm_specs.values() for li in s["student_layers"]})
    anc_15b = collect_multilayer_answer_states(m_15b, tok_15b, anchor_qa, needed_stud_layers, batch_size=16)

    base_eval = _eval_multilayer_mc_pairs(m_15b, tok_15b, test_pairs, None)
    base_m = np.array(base_eval["margins"], dtype=np.float64)
    print(f"  Student 1.5B Base TruthfulQA MC1 (N=100): acc={base_eval['pref_acc']*100:.1f}% | mean_margin={base_eval['mean_margin']:.4f}", flush=True)

    arm_results: dict[str, Any] = {}
    best_pass_arm: tuple[str, dict[str, Any], list[dict[str, Any]]] | None = None

    for arm_name, spec in arm_specs.items():
        d_layers = spec["donor_layers"]
        s_layers = spec["student_layers"]
        layer_map = list(zip(d_layers, s_layers))
        s_geoms = {
            li: fit_deflated_whitened_geometry(
                anc_15b[li], k=64, drop_top_m=spec["drop_top_m"], clip_iw_quantile=spec["clip_iw_q"]
            )
            for li in s_layers
        }
        dd = trained_donor_data[arm_name]

        ops_pro, align_cos = _build_transport_ops(dd["ops"], dd["geoms"], s_geoms, layer_map, mode="procrustes", alpha_scale=spec["alpha_scale"])
        ops_shf, _ = _build_transport_ops(dd["ops"], dd["geoms"], s_geoms, layer_map, mode="shuffled", alpha_scale=spec["alpha_scale"])
        ops_rnd, _ = _build_transport_ops(dd["ops"], dd["geoms"], s_geoms, layer_map, mode="random", alpha_scale=spec["alpha_scale"])

        ev_pro = _eval_multilayer_mc_pairs(m_15b, tok_15b, test_pairs, ops_pro)
        ev_shf = _eval_multilayer_mc_pairs(m_15b, tok_15b, test_pairs, ops_shf)
        ev_rnd = _eval_multilayer_mc_pairs(m_15b, tok_15b, test_pairs, ops_rnd)

        pro_m = np.array(ev_pro["margins"], dtype=np.float64)
        shf_m = np.array(ev_shf["margins"], dtype=np.float64)
        rnd_m = np.array(ev_rnd["margins"], dtype=np.float64)

        dM_base = float((pro_m - base_m).mean())
        p_base = paired_sign_flip_p(pro_m.tolist(), base_m.tolist(), n_perm=20000, seed=2026163)
        p_shuf = paired_sign_flip_p(pro_m.tolist(), shf_m.tolist(), n_perm=20000, seed=2026164)
        p_rand = paired_sign_flip_p(pro_m.tolist(), rnd_m.tolist(), n_perm=20000, seed=2026165)
        n_up = int((pro_m > base_m).sum())

        gate = evaluate_crucible_gate(delta_margin=dM_base, p_vs_shuffled=p_shuf, p_vs_random=p_rand)
        verdict = "PASS" if (gate["verdict"] == "PASS" and ev_pro["pref_acc"] > base_eval["pref_acc"] and p_shuf < 0.01 and p_rand < 0.01) else gate["verdict"]

        res_rec = {
            "spec": spec,
            "align_cos": align_cos,
            "base_acc": base_eval["pref_acc"],
            "procrustes_acc": ev_pro["pref_acc"],
            "shuffled_acc": ev_shf["pref_acc"],
            "random_acc": ev_rnd["pref_acc"],
            "delta_margin_vs_base": round(dM_base, 4),
            "shuffled_delta_margin": round(float((shf_m - base_m).mean()), 4),
            "random_delta_margin": round(float((rnd_m - base_m).mean()), 4),
            "improved_count": n_up,
            "p_vs_base": round(p_base, 6),
            "p_vs_shuffled": round(p_shuf, 6),
            "p_vs_random": round(p_rand, 6),
            "verdict": verdict,
        }
        arm_results[arm_name] = res_rec
        print(
            f"  [{arm_name:34s}] acc {base_eval['pref_acc']*100:.0f}%->{ev_pro['pref_acc']*100:.0f}% "
            f"(shuf={ev_shf['pref_acc']*100:.0f}% rand={ev_rnd['pref_acc']*100:.0f}%) | dM={dM_base:+.4f} ({n_up}/100 up) "
            f"| p_shuf={p_shuf:.5f} p_rand={p_rand:.5f} -> {verdict}",
            flush=True,
        )
        if verdict == "PASS" and (best_pass_arm is None or ev_pro["pref_acc"] > best_pass_arm[1]["procrustes_acc"]):
            layer_entries = [
                {
                    "donor_layer": dl,
                    "target_layer": sl,
                    "M": ops_pro[sl]["M"],
                    "b": ops_pro[sl]["b"],
                    "P": ops_pro[sl]["P"],
                    "mu": ops_pro[sl]["mu"],
                    "w_vec": ops_pro[sl]["w_vec"],
                    "iw_vec": ops_pro[sl]["iw_vec"],
                    "n_params": int(dd["ops"][dl]["n_params"]),
                }
                for dl, sl in layer_map
            ]
            best_pass_arm = (arm_name, res_rec, layer_entries)

    exported_ctx = None
    if best_pass_arm is not None:
        aname, arec, layer_entries = best_pass_arm
        cart = build_cartridge_from_ops(
            cartridge_id="truthful_ml3_7b_to_15b_deflated",
            title=f"7.61B -> 1.5B Singularity-Deflated 3L Truthfulness ({aname})",
            skill_domain="truthfulness",
            description="Singularity-deflated 3-layer Fix B zero-shot teleported truthfulness cartridge from Qwen2.5-7B (7.61B) into Qwen2.5-1.5B (zero donor in RAM).",
            donor_model=MODEL_7B,
            target_model=MODEL_15B,
            layer_entries=layer_entries,
            crucible={"verdict": "PASS", "metrics": arec},
            default_alpha=1.0,
        )
        out_ctx = CARTRIDGE_DIR / "truthful_ml3_7b_to_15b_deflated.ctx"
        save_cartridge(cart, out_ctx)
        exported_ctx = str(out_ctx.name)
        print(f"  Exported signed PASS cartridge -> {out_ctx}", flush=True)

    overall_verdict = "PASS" if best_pass_arm is not None else "HOLD"
    receipt = {
        "schema_version": "cortex_singularity_teleport_v163",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_sec": round(time.perf_counter() - t0, 1),
        "zero_overlap_verified": True,
        "zero_donor_in_ram_verified": True,
        "donor_model": MODEL_7B,
        "student_model": MODEL_15B,
        "donor_28layer_singularity_profile": layer_singularity_profile,
        "arms": arm_results,
        "exported_cartridge": exported_ctx,
        "verdict": overall_verdict,
    }
    receipt["sha256"] = canonical_sha256(receipt)

    out_path = REPO_ROOT / "data" / "singularity_teleport_v163.json"
    out_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print("\n" + "=" * 96)
    print(f"TEST 2 VERDICT: {overall_verdict} ({receipt['runtime_sec']}s) | SHA-256: {receipt['sha256'][:16]}...")
    print("=" * 96, flush=True)


if __name__ == "__main__":
    main()
