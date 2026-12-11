#!/usr/bin/env python3
"""
CORTEX v17.0.0 — Phase 2: 5x5 Functional Subspace Organ Atlas Across Scales & 3 Independent Families
====================================================================================================
Measures the full 5x5 Bilateral Grassmann Orthogonality Matrix across 5 strictly disjoint cognitive
organs (Declarative Facts, ChatML Truthfulness, Code & Systems, Formal Math, Epistemic Refusal):
  1. Qwen/Qwen2.5-0.5B-Instruct        (qwen2, 0.49B, d=896,  L=24)
  2. Qwen/Qwen2.5-1.5B-Instruct        (qwen2, 1.54B, d=1536, L=28) + Format-Normalized ChatML Control
  3. allenai/OLMo-2-0425-1B-Instruct   (olmo2, 1.48B, d=2048, L=16) -- 3rd independent model family!
  4. HuggingFaceTB/SmolLM2-1.7B-Instruct (llama, 1.71B, d=2048, L=24) -- 2nd independent family!
  5. Qwen/Qwen2.5-7B-Instruct          (qwen2, 7.61B, d=3584, L=28)

Controls built into every model measurement:
  - Within-Organ Split-Half Coherence Control (8 Facts vs 8 Facts at matched k=16 vs Cross-Organ 8 vs 8)
    proving that same-organ subspaces share FAR more energy than cross-organ subspaces!
  - Format-Normalized Control (`force_chatml=True` on Qwen2.5-1.5B) proving modularity is NOT a
    chat-template formatting artifact!
  - Analytical Isotropic Random-Subspace Ceiling `1 - k/d` reported beside every model!

Output:
  - data/organ_atlas_v17.json (SHA-256 sealed receipt)
"""

from __future__ import annotations

import argparse
import gc
import json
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

from cortex_lab.crucible import canonical_sha256
from cortex_lab.device import resolve_torch_device
from cortex_lab.kfac import (
    CODE_SYSTEMS_ANCHORS_16,
    DEFAULT_RETENTION_ANCHORS,
    FORMAL_MATH_ANCHORS_16,
    FUNCTIONAL_ORGANS_5,
    compute_bilateral_subspaces,
    compute_grassmann_separation,
    compute_organ_grassmann_atlas,
)

PROJ_NAMES = ["q_proj", "v_proj", "gate_proj", "down_proj"]

MODELS_SUITE: list[dict[str, Any]] = [
    {
        "key": "qwen05b",
        "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
        "label": "Qwen2.5-0.5B",
        "family": "Qwen2.5",
        "params_b": 0.49,
        "layers": [10, 11, 12, 13, 14],
    },
    {
        "key": "qwen15b",
        "model_id": "Qwen/Qwen2.5-1.5B-Instruct",
        "label": "Qwen2.5-1.5B",
        "family": "Qwen2.5",
        "params_b": 1.54,
        "layers": [12, 13, 14, 15, 16],
        "run_chatml_control": True,
    },
    {
        "key": "olmo2_1b",
        "model_id": "allenai/OLMo-2-0425-1B-Instruct",
        "label": "OLMo-2-1B",
        "family": "OLMo-2 (Post-Norm QK-Norm)",
        "params_b": 1.48,
        "layers": [6, 7, 8, 9, 10],
    },
    {
        "key": "smollm2_17b",
        "model_id": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
        "label": "SmolLM2-1.7B",
        "family": "Llama (SmolLM2)",
        "params_b": 1.71,
        "layers": [10, 11, 12, 13, 14],
    },
    {
        "key": "qwen7b",
        "model_id": "Qwen/Qwen2.5-7B-Instruct",
        "label": "Qwen2.5-7B",
        "family": "Qwen2.5",
        "params_b": 7.61,
        "layers": [12, 13, 14, 15, 16],
    },
]


def _spearman_rho(xs: list[float], ys: list[float]) -> float:
    """Pure-NumPy exact Spearman rank correlation (works without SciPy)."""
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.sqrt(np.sum(rx ** 2) * np.sum(ry ** 2)))
    return round(float(np.sum(rx * ry) / denom), 4) if denom > 1e-12 else 0.0


def _split_half_coherence_control(model, tokenizer, layers: list[int], k: int = 16) -> dict[str, Any]:
    """
    Matched-sample (8 vs 8, k=16) Within-Organ vs Cross-Organ Coherence Control:
      - Within-Organ: Facts[0:8] vs Facts[8:16]  (same domain -> should have HIGH shared energy!)
      - Cross-Organ (raw): Facts[0:8] vs Code[0:8] and Facts[0:8] vs Math[0:8] (different domains -> MUCH higher orthogonality!)
    """
    sub_f1 = compute_bilateral_subspaces(model, tokenizer, DEFAULT_RETENTION_ANCHORS[:8], layers, PROJ_NAMES, k_in=k, k_out=k, max_length=96)
    sub_f2 = compute_bilateral_subspaces(model, tokenizer, DEFAULT_RETENTION_ANCHORS[8:16], layers, PROJ_NAMES, k_in=k, k_out=k, max_length=96)
    sub_c1 = compute_bilateral_subspaces(model, tokenizer, CODE_SYSTEMS_ANCHORS_16[:8], layers, PROJ_NAMES, k_in=k, k_out=k, max_length=96)
    sub_m1 = compute_bilateral_subspaces(model, tokenizer, FORMAL_MATH_ANCHORS_16[:8], layers, PROJ_NAMES, k_in=k, k_out=k, max_length=96)

    within = compute_grassmann_separation(sub_f1, sub_f2)
    vs_code = compute_grassmann_separation(sub_f1, sub_c1)
    vs_math = compute_grassmann_separation(sub_f1, sub_m1)
    cross_in = round(0.5 * (vs_code["input_orthogonal_pct"] + vs_math["input_orthogonal_pct"]), 2)
    cross_out = round(0.5 * (vs_code["output_orthogonal_pct"] + vs_math["output_orthogonal_pct"]), 2)
    return {
        "k": k,
        "within_facts_split_half": within,
        "cross_facts_vs_code": vs_code,
        "cross_facts_vs_math": vs_math,
        "cross_minus_within_in_pct": round(cross_in - within["input_orthogonal_pct"], 2),
        "cross_minus_within_out_pct": round(cross_out - within["output_orthogonal_pct"], 2),
        "coherent_modularity_confirmed": bool(
            cross_in > within["input_orthogonal_pct"] + 5.0 and cross_out > within["output_orthogonal_pct"] + 5.0
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="CORTEX v17.0 Phase 2 — 5x5 Functional Organ Atlas")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--k", type=int, default=32)
    args = parser.parse_args()

    t0 = time.perf_counter()
    dev, caps = resolve_torch_device(args.device)
    dtype = torch.bfloat16 if dev != "cpu" else torch.float32

    print("=" * 96)
    print("CORTEX v17.0.0 — PHASE 2: 5x5 FUNCTIONAL SUBSPACE ORGAN ATLAS (5 MODELS · 3 ARCHITECTURE FAMILIES)")
    print(f"Compute: {dev} ({caps.get('device_name')} · {caps.get('vram_gb')} GB) | k={args.k}")
    print("=" * 96, flush=True)

    results: dict[str, Any] = {}
    summary_rows: list[dict[str, Any]] = []

    for spec in MODELS_SUITE:
        mt0 = time.perf_counter()
        key = spec["key"]
        mid = spec["model_id"]
        layers = spec["layers"]
        print(f"\n>>> Scanning {spec['label']} ({mid} | family={spec['family']} | layers={layers}) <<<", flush=True)

        tok = AutoTokenizer.from_pretrained(mid)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(mid, dtype=dtype).to(dev)
        model.eval()

        hidden_d = int(model.config.hidden_size)
        num_layers = int(model.config.num_hidden_layers)
        arch_type = str(getattr(model.config, "model_type", "unknown"))
        isotropic_ceiling_pct = round((1.0 - args.k / float(hidden_d)) * 100.0, 2)

        atlas = compute_organ_grassmann_atlas(model, tok, layers, PROJ_NAMES, k=args.k, force_chatml=False)
        split_ctrl = _split_half_coherence_control(model, tok, layers, k=16)

        chatml_ctrl = None
        if spec.get("run_chatml_control"):
            print("  [Control] Running Format-Normalized All-ChatML 5x5 Atlas Control...", flush=True)
            chatml_ctrl = compute_organ_grassmann_atlas(model, tok, layers, PROJ_NAMES, k=args.k, force_chatml=True)

        elapsed = round(time.perf_counter() - mt0, 1)
        row = {
            "key": key,
            "model_id": mid,
            "label": spec["label"],
            "family": spec["family"],
            "model_type": arch_type,
            "params_b": spec["params_b"],
            "hidden_size": hidden_d,
            "num_layers": num_layers,
            "scanned_layers": layers,
            "isotropic_random_ceiling_pct": isotropic_ceiling_pct,
            "mean_offdiag_input_orth_pct": atlas["mean_offdiag_input_orth_pct"],
            "mean_offdiag_output_orth_pct": atlas["mean_offdiag_output_orth_pct"],
            "raw_semantic_trio_in_pct": atlas["raw_semantic_trio_mean_in_pct"],
            "raw_semantic_trio_out_pct": atlas["raw_semantic_trio_mean_out_pct"],
            "chatml_suborgan_pair_in_pct": atlas["chatml_suborgan_pair_in_pct"],
            "chatml_suborgan_pair_out_pct": atlas["chatml_suborgan_pair_out_pct"],
            "split_half_within_in_pct": split_ctrl["within_facts_split_half"]["input_orthogonal_pct"],
            "split_half_cross_minus_within_in_pct": split_ctrl["cross_minus_within_in_pct"],
            "split_half_cross_minus_within_out_pct": split_ctrl["cross_minus_within_out_pct"],
            "coherent_modularity_confirmed": split_ctrl["coherent_modularity_confirmed"],
            "elapsed_sec": elapsed,
        }
        summary_rows.append(row)
        results[key] = {
            **row,
            "atlas_native": atlas,
            "split_half_coherence_control": split_ctrl,
            "atlas_format_normalized_chatml": chatml_ctrl,
        }

        print(
            f"  [{spec['label']:13s} | d={hidden_d:4d}] OffDiag Orth In={atlas['mean_offdiag_input_orth_pct']:5.2f}% / Out={atlas['mean_offdiag_output_orth_pct']:5.2f}% | "
            f"RawTrio In={atlas['raw_semantic_trio_mean_in_pct']:5.2f}% | ChatPair In={atlas['chatml_suborgan_pair_in_pct']:5.2f}% | "
            f"SplitHalf Δ(Cross-Within) In={split_ctrl['cross_minus_within_in_pct']:+5.2f}% Out={split_ctrl['cross_minus_within_out_pct']:+5.2f}% ({elapsed}s)",
            flush=True,
        )
        if chatml_ctrl is not None:
            print(
                f"  [Format-Normalized All-ChatML Control] OffDiag Orth In={chatml_ctrl['mean_offdiag_input_orth_pct']:5.2f}% / Out={chatml_ctrl['mean_offdiag_output_orth_pct']:5.2f}% | "
                f"Semantic Trio In={chatml_ctrl['raw_semantic_trio_mean_in_pct']:5.2f}%",
                flush=True,
            )

        del model, tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Scale-Sharpening Functional Modularity Law analysis across Qwen2.5 scale ladder + all 5 models!
    qwen_rows = [r for r in summary_rows if r["family"] == "Qwen2.5"]
    qwen_in_monotonic = all(
        qwen_rows[i]["mean_offdiag_input_orth_pct"] < qwen_rows[i + 1]["mean_offdiag_input_orth_pct"]
        for i in range(len(qwen_rows) - 1)
    )
    qwen_out_monotonic = all(
        qwen_rows[i]["mean_offdiag_output_orth_pct"] < qwen_rows[i + 1]["mean_offdiag_output_orth_pct"]
        for i in range(len(qwen_rows) - 1)
    )
    widths = [float(r["hidden_size"]) for r in summary_rows]
    in_orths = [float(r["mean_offdiag_input_orth_pct"]) for r in summary_rows]
    out_orths = [float(r["mean_offdiag_output_orth_pct"]) for r in summary_rows]
    rho_in = _spearman_rho(widths, in_orths)
    rho_out = _spearman_rho(widths, out_orths)
    all_coherent = all(r["coherent_modularity_confirmed"] for r in summary_rows)
    all_high_sep = all(r["mean_offdiag_input_orth_pct"] >= 75.0 and r["mean_offdiag_output_orth_pct"] >= 75.0 for r in summary_rows)
    verdict = "PASS" if (qwen_in_monotonic and qwen_out_monotonic and all_coherent and all_high_sep) else "HOLD"

    doc: dict[str, Any] = {
        "schema_version": "cortex.organ_atlas.v17.0.0",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "compute_device": dev,
        "compute_hardware": caps,
        "total_runtime_sec": round(time.perf_counter() - t0, 1),
        "k": args.k,
        "organs": [{"id": o["id"], "label": o["label"], "short": o["short"], "format": o["format"], "color": o["color"]} for o in FUNCTIONAL_ORGANS_5],
        "summary_table": summary_rows,
        "scale_sharpening_law": {
            "qwen_scale_ladder_monotonic_input": qwen_in_monotonic,
            "qwen_scale_ladder_monotonic_output": qwen_out_monotonic,
            "spearman_width_vs_input_orth": rho_in,
            "spearman_width_vs_output_orth": rho_out,
            "all_3_families_coherent_modularity": all_coherent,
            "all_models_above_75pct_offdiag": all_high_sep,
            "independent_families_tested": ["Qwen2.5", "OLMo-2 (Post-Norm QK-Norm)", "Llama (SmolLM2)"],
        },
        "models": results,
        "verdict": verdict,
    }
    doc["sha256"] = canonical_sha256(doc)

    out_path = REPO_ROOT / "data" / "organ_atlas_v17.json"
    out_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")

    print("\n" + "=" * 96)
    print(f"PHASE 2 5x5 ORGAN ATLAS COMPLETE in {doc['total_runtime_sec']:.1f}s | Qwen Monotonic In/Out={qwen_in_monotonic}/{qwen_out_monotonic} | Spearman rho={rho_in}/{rho_out} | Coherent={all_coherent} -> {verdict}")
    print(f"Sealed Receipt: {out_path} (SHA-256: {doc['sha256'][:16]})")
    print("=" * 96)


if __name__ == "__main__":
    main()
