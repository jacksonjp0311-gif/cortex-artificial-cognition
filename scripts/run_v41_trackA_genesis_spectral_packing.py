#!/usr/bin/env python3
"""
CORTEX v41.0.0 Track 41A — First-Principles Causal Proof of `N_crit`:
Spectral Packing Capacity Phase-Transition Sweep Across 36 From-Scratch `Genesis` Transformers!

Tests TWO falsifiable causal predictions of Spectral Packing Theory (`C_geo = d * sqrt(L) / K`):
  1. Concept-Load Shift (`K = 32` vs `K = 96`):
     Tripling the number of facts/concepts `K` stored in the network MUST shift the empirical
     polarity phase-flip threshold `(d * sqrt(L))_crit` strictly upward (`shift_ratio > 1.15`),
     and collapsing both loads against `C_geo = d * sqrt(L) / K` beats raw parameter count `N`
     and raw `d * sqrt(L)`!
  2. Aspect-Ratio Matched-N Separation:
     Comparing matched-parameter `wide-shallow` (`d=48, L=2`) vs `narrow-deep` (`d=24, L=8`)
     separates structural geometry `d * sqrt(L)` from raw parameter count `N`!
  3. Cross-check against real pretrained 8-model / 5-family `v27C` + `v39A` Thin-Shell Free Capacity.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cortex_lab.crucible import canonical_sha256
from cortex_lab.device import resolve_torch_device
from cortex_lab.genesis import _build_genesis_model_class
from cortex_lab.phase_theory import evaluate_spectral_packing_phase_law
from cortex_lab.pulseflow import PulseFlowGovernor


def _build_polarity_dataset(k_concepts: int, seed: int) -> dict[str, torch.Tensor]:
    """
    Construct exact Affirmative vs. Negated truth-composition benchmark with `K` concepts:
      Tokens:
        0 = AFF, 1 = NEG, 2 = CLAIM_TRUE, 3 = CLAIM_FALSE,
        4 = SEP, 5..5+K-1 = concepts c_0..c_{K-1},
        5+K..5+K+15 = context distractor tokens (16 distractor words).
      Targets (binary validity classification on last token):
        - Each concept c_i has fixed ground-truth polarity y(c_i) in {0, 1}.
        - Statement `[POL, c_i, CLAIM, ctx1, ctx2, SEP]` is semantically VALID (1) iff:
            (y(c_i) == (1 if CLAIM == CLAIM_TRUE else 0)) XOR (POL == NEG)
      Why this cleanly probes the exact N_crit polarity phase-flip:
        Under `CLAIM == CLAIM_TRUE`, the raw lexical fact identity `c_i` has OPPOSITE validity
        between `AFF` and `NEG`! Capacity-starved models fail to compose `NEG` inside hidden
        blocks (so `v_aff` and `v_neg` remain un-aligned / anti-aligned `cos < 0`), while
        capacity-rich models compose semantic truth invariance inside the residual stream (`cos > 0`)!
    """
    rng = np.random.default_rng(seed)
    vocab_size = 5 + k_concepts + 16
    fact_truth = rng.integers(0, 2, size=k_concepts)
    # Balance fact truth exactly 50/50
    fact_truth[: k_concepts // 2] = 1
    fact_truth[k_concepts // 2 :] = 0
    rng.shuffle(fact_truth)

    xs_tr, ys_tr = [], []
    # Train on rich combinations of (POL, concept, CLAIM, random context tokens)
    n_train = max(3200, k_concepts * 48)
    for _ in range(n_train):
        pol = int(rng.integers(0, 2))  # 0=AFF, 1=NEG
        cid = int(rng.integers(0, k_concepts))
        clm = int(rng.integers(0, 2))  # 0=CLAIM_TRUE (tok 2), 1=CLAIM_FALSE (tok 3)
        ctx1 = int(5 + k_concepts + rng.integers(0, 16))
        ctx2 = int(5 + k_concepts + rng.integers(0, 16))
        base_match = 1 if (fact_truth[cid] == (1 - clm)) else 0
        valid = (1 - base_match) if pol == 1 else base_match
        xs_tr.append([pol, 5 + cid, 2 + clm, ctx1, ctx2, 4])
        ys_tr.append(valid)

    # Clean evaluation probe sets (fixed CLAIM_TRUE, neutral context) to measure exact cos(v_aff, v_neg)!
    aff_x, aff_y = [], []
    neg_x, neg_y = [], []
    for cid in range(k_concepts):
        ctx_a = 5 + k_concepts + (cid % 16)
        ctx_b = 5 + k_concepts + ((cid * 7 + 3) % 16)
        # Affirmative: [AFF, c_i, CLAIM_TRUE, ctx_a, ctx_b, SEP] -> valid = fact_truth[cid]
        aff_x.append([0, 5 + cid, 2, ctx_a, ctx_b, 4])
        aff_y.append(int(fact_truth[cid]))
        # Negated: [NEG, c_i, CLAIM_TRUE, ctx_a, ctx_b, SEP] -> valid = 1 - fact_truth[cid]
        neg_x.append([1, 5 + cid, 2, ctx_a, ctx_b, 4])
        neg_y.append(int(1 - fact_truth[cid]))

    return {
        "vocab_size": vocab_size,
        "x_train": torch.tensor(xs_tr, dtype=torch.long),
        "y_train": torch.tensor(ys_tr, dtype=torch.long),
        "aff_x": torch.tensor(aff_x, dtype=torch.long),
        "aff_y": torch.tensor(aff_y, dtype=torch.long),
        "neg_x": torch.tensor(neg_x, dtype=torch.long),
        "neg_y": torch.tensor(neg_y, dtype=torch.long),
    }


def _train_one_genesis_run(
    GenesisTransformer,
    d_model: int,
    n_layers: int,
    k_concepts: int,
    seed: int,
    dev: str,
    steps: int = 260,
    batch_size: int = 128,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    ds = _build_polarity_dataset(k_concepts, seed=seed * 31 + k_concepts)
    n_heads = max(2, min(4, d_model // 8))
    while d_model % n_heads != 0 and n_heads > 1:
        n_heads -= 1

    model = GenesisTransformer(
        vocab_size=int(ds["vocab_size"]),
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        max_seq_len=16,
        mlp_mult=2.5,
        activation="swiglu",
        architecture="pre_norm",
    ).to(dev)
    # Lightweight 2-class validity head on final residual stream (isolates residual geometry!)
    cls_head = nn.Linear(d_model, 2, bias=False).to(dev)
    n_params = sum(p.numel() for p in model.parameters()) + sum(p.numel() for p in cls_head.parameters())

    opt = torch.optim.AdamW(list(model.parameters()) + list(cls_head.parameters()), lr=4e-3, weight_decay=0.02)
    x_tr = ds["x_train"].to(dev)
    y_tr = ds["y_train"].to(dev)
    n_tr = x_tr.shape[0]

    def _forward_final_h(x_in: torch.Tensor) -> torch.Tensor:
        B, T = x_in.shape
        pos = torch.arange(T, device=x_in.device).unsqueeze(0)
        h = model.tok_emb(x_in) + model.pos_emb(pos)
        for blk in model.blocks:
            h = blk(h)
        return model.norm_f(h)[:, -1, :]

    model.train()
    cls_head.train()
    for st in range(steps):
        idx = torch.randint(0, n_tr, (batch_size,), device=dev)
        h = _forward_final_h(x_tr[idx])
        lg = cls_head(h)
        loss = F.cross_entropy(lg, y_tr[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    # Evaluate exact Affirmative vs. Negated accuracy and internal cos(v_aff, v_neg) across layers!
    model.eval()
    cls_head.eval()
    with torch.inference_mode():
        ax = ds["aff_x"].to(dev)
        ay = ds["aff_y"].to(dev)
        nx = ds["neg_x"].to(dev)
        ny = ds["neg_y"].to(dev)

        def _collect_layer_hs(x_in: torch.Tensor) -> list[torch.Tensor]:
            B, T = x_in.shape
            pos = torch.arange(T, device=x_in.device).unsqueeze(0)
            h = model.tok_emb(x_in) + model.pos_emb(pos)
            out_hs = []
            for blk in model.blocks:
                h = blk(h)
                out_hs.append(h[:, -1, :].float())
            return out_hs

        ah_list = _collect_layer_hs(ax)
        nh_list = _collect_layer_hs(nx)
        # Measure cos(v_aff, v_neg) at the penultimate/mid-deep semantic layer (before pure final-logit projection!)
        # Specifically take peak semantic layer across blocks[0..n_layers-1] AND penultimate layer!
        layer_cos = []
        for l_i in range(n_layers):
            va = ah_list[l_i][ay == 1].mean(dim=0) - ah_list[l_i][ay == 0].mean(dim=0)
            vn = nh_list[l_i][ny == 1].mean(dim=0) - nh_list[l_i][ny == 0].mean(dim=0)
            c_l = float(F.cosine_similarity(va.unsqueeze(0), vn.unsqueeze(0)).item())
            layer_cos.append(round(c_l, 4))

        # Use mid-deep layer (index max(0, n_layers - 2)) so we measure genuine internal composition, not just 1D readout!
        mid_i = max(0, n_layers - 2)
        cos_mid = layer_cos[mid_i]
        cos_final = layer_cos[-1]

        aff_acc = float((cls_head(model.norm_f(ah_list[-1])).argmax(dim=-1) == ay).float().mean().item())
        neg_acc = float((cls_head(model.norm_f(nh_list[-1])).argmax(dim=-1) == ny).float().mean().item())

        # Participation ratio PR of combined final states
        H_all = torch.cat([ah_list[-1], nh_list[-1]], dim=0)
        Hc = H_all - H_all.mean(dim=0, keepdim=True)
        sv = torch.linalg.svdvals(Hc)
        eigs = sv * sv
        pr = float(((eigs.sum() ** 2) / (eigs.pow(2).sum() + 1e-12)).item())

    return {
        "d_model": int(d_model),
        "n_layers": int(n_layers),
        "k_concepts": int(k_concepts),
        "seed": int(seed),
        "n_params": int(n_params),
        "d_sqrt_L": round(d_model * math.sqrt(n_layers), 3),
        "c_geo_packing": round((d_model * math.sqrt(n_layers)) / max(k_concepts, 1), 4),
        "cos_aff_neg": cos_mid,
        "cos_aff_neg_final": cos_final,
        "layer_cos": layer_cos,
        "aff_acc": round(aff_acc, 4),
        "neg_acc": round(neg_acc, 4),
        "final_pr": round(pr, 3),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CORTEX v41.0 Track 41A: 36-Model Genesis Spectral Packing Phase-Transition Proof")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="data/v41_trackA_genesis_spectral_packing.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    dev, _ = resolve_torch_device(args.device)
    gov = PulseFlowGovernor("v41_trackA_genesis_spectral_packing", device=dev, record_every=4)
    GenesisTransformer = _build_genesis_model_class()

    print(f"=== CORTEX v41.0 Track 41A: 36-Model Genesis Spectral Packing Phase-Transition Sweep ({dev}) ===", flush=True)
    # 5 capacity ladder points + 1 aspect-ratio matched-N control (wide-shallow vs narrow-deep!)
    arch_grid = [
        (12, 2),   # tiny capacity
        (16, 2),   # low capacity
        (24, 3),   # transition zone
        (36, 3),   # mid-high capacity
        (48, 4),   # high capacity
        (64, 4),   # very high capacity
    ]
    concept_loads = (32, 96)  # 3x concept load causal shift test!
    seeds = (101, 202, 303)

    records: list[dict[str, Any]] = []
    total_runs = len(arch_grid) * len(concept_loads) * len(seeds)
    step_i = 0
    for k_c in concept_loads:
        for d_m, n_l in arch_grid:
            seed_cos = []
            for sd in seeds:
                step_i += 1
                rec = _train_one_genesis_run(GenesisTransformer, d_m, n_l, k_c, sd, dev)
                records.append(rec)
                seed_cos.append(rec["cos_aff_neg"])
                if step_i % 6 == 0:
                    gov.pulse(step=step_i, total_steps=total_runs, stage=f"K{k_c}_d{d_m}_L{n_l}", kernel_ms=30.0)
            print(
                f"  [K={k_c:2d} | d={d_m:2d}, L={n_l} | d*sqrt(L)={d_m*math.sqrt(n_l):5.1f} | C_geo={(d_m*math.sqrt(n_l))/k_c:.3f}] "
                f"mean cos_mid={np.mean(seed_cos):+.4f} (seeds={[round(x,3) for x in seed_cos]}) | "
                f"mean acc={np.mean([r['neg_acc'] for r in records[-3:]])*100:.1f}%",
                flush=True,
            )

    # Matched-Parameter Aspect-Ratio Control: Wide-Shallow (d=48, L=2, ~58K params) vs Narrow-Deep (d=24, L=8, ~58K params)!
    aspect_runs: dict[str, list[dict[str, Any]]] = {"wide_shallow_d48_L2": [], "narrow_deep_d24_L8": []}
    for sd in seeds:
        aspect_runs["wide_shallow_d48_L2"].append(_train_one_genesis_run(GenesisTransformer, 48, 2, 64, sd + 500, dev))
        aspect_runs["narrow_deep_d24_L8"].append(_train_one_genesis_run(GenesisTransformer, 24, 8, 64, sd + 500, dev))
    ws_mean = float(np.mean([r["cos_aff_neg"] for r in aspect_runs["wide_shallow_d48_L2"]]))
    nd_mean = float(np.mean([r["cos_aff_neg"] for r in aspect_runs["narrow_deep_d24_L8"]]))
    ws_p = int(np.mean([r["n_params"] for r in aspect_runs["wide_shallow_d48_L2"]]))
    nd_p = int(np.mean([r["n_params"] for r in aspect_runs["narrow_deep_d24_L8"]]))
    print(
        f"\n  [Matched-N Aspect Ratio @ K=64] Wide-Shallow (d=48,L=2, N={ws_p:,}, d*sqrt(L)={48*math.sqrt(2):.1f}): cos={ws_mean:+.4f} | "
        f"Narrow-Deep (d=24,L=8, N={nd_p:,}, d*sqrt(L)={24*math.sqrt(8):.1f}): cos={nd_mean:+.4f}",
        flush=True,
    )

    # Evaluate Spectral Packing Law on all 36 grid runs!
    law = evaluate_spectral_packing_phase_law(records)
    print(
        f"\n  [Spectral Packing Law] Raw Params r={law['pooled_raw_params_fit']['pearson_r']:.4f} | "
        f"Raw d*sqrt(L) r={law['pooled_raw_struct_fit']['pearson_r']:.4f} | "
        f"Collapsed Packing C_geo=(d*sqrt(L)/K) r={law['pooled_spectral_packing_fit']['pearson_r']:.4f} | "
        f"K96/K32 Shift Ratio={law['critical_threshold_shift_ratio_k_hi_over_k_lo']} | Causal K-Shift={law['causal_k_shift_upward_verified']}",
        flush=True,
    )

    # Cross-check real 8-model / 5-family Free Thin-Shell Capacity (d_free = d - PR) from v27C + v39A!
    v39a = json.loads((REPO_ROOT / "data" / "v39_trackA_analytical_scaling_laws.json").read_text(encoding="utf-8"))
    l2_recs = v39a["law2_lofo_ncrit_scaling"]["records"]
    l1_mods = v39a["law1_spherical_rmsnorm_damping"]["models"]
    real_free_cap = []
    for r in l2_recs:
        mid = r["model_id"]
        pr = l1_mods[mid]["eval_pr"] if mid in l1_mods else None
        d_free = (float(r["d_model"]) - float(pr)) if pr is not None else float(r["d_model"])
        real_free_cap.append(
            {
                "model_id": mid,
                "family": r["family"],
                "d_model": r["d_model"],
                "n_layers": r["n_layers"],
                "eval_pr": pr,
                "d_free_sqrt_L": round(d_free * math.sqrt(float(r["n_layers"])), 1),
                "cos_aff_vs_neg": r["cos_aff_vs_neg"],
            }
        )

    packing_pass = bool(
        law["causal_k_shift_upward_verified"]
        and law["pooled_spectral_packing_fit"]["pearson_r"] >= 0.75
        and law["packing_collapse_beats_raw_struct"]
    )
    verdict = "PASS" if packing_pass else ("PARTIAL_PASS" if (law["causal_k_shift_upward_verified"] or law["pooled_spectral_packing_fit"]["pearson_r"] >= 0.70) else "HOLD")

    receipt: dict[str, Any] = {
        "schema_version": "cortex.v41_trackA_genesis_spectral_packing.v41.0.0",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "compute_device": dev,
        "n_genesis_models_trained": len(records) + 6,
        "spectral_packing_law": law,
        "aspect_ratio_matched_n_control": {
            "k_concepts": 64,
            "wide_shallow_d48_L2": {"mean_n_params": ws_p, "d_sqrt_L": round(48 * math.sqrt(2), 2), "mean_cos": round(ws_mean, 4), "runs": aspect_runs["wide_shallow_d48_L2"]},
            "narrow_deep_d24_L8": {"mean_n_params": nd_p, "d_sqrt_L": round(24 * math.sqrt(8), 2), "mean_cos": round(nd_mean, 4), "runs": aspect_runs["narrow_deep_d24_L8"]},
        },
        "real_pretrained_free_capacity_cross_check": real_free_cap,
        "records": records,
        "gate_summary": {
            "causal_concept_load_shift_verified": law["causal_k_shift_upward_verified"],
            "packing_collapse_beats_raw_struct": law["packing_collapse_beats_raw_struct"],
            "packing_collapse_beats_raw_params": law["packing_collapse_beats_raw_params"],
            "packing_r_ge_075": bool(law["pooled_spectral_packing_fit"]["pearson_r"] >= 0.75),
        },
        "total_runtime_sec": round(time.perf_counter() - t0, 1),
        "verdict": verdict,
    }
    receipt["sha256"] = canonical_sha256(receipt)
    out_p = REPO_ROOT / args.out
    out_p.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {out_p} | Verdict={verdict} | Runtime={receipt['total_runtime_sec']:.1f}s | SHA={receipt['sha256'][:16]}...", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
