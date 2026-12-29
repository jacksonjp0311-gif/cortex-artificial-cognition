"""CORTEX v83.0 Pure-CPU Verification Suite (Paper XXV: Gauge-Geometric Compute).

Strictly 0.0 MB GPU VRAM. Zero symbioteos imports. Strictly zero AI dashes.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ["HIP_VISIBLE_DEVICES"] = "-1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["ROCR_VISIBLE_DEVICES"] = "-1"

from cortex_lab.adaptive_speculative_geometry import (
    classify_two_axis_gauge_state,
    evaluate_trap_inverse_bijection_holonomy,
    fit_zero_prune_and_split_law,
    predict_parallel_dflash2_speedup,
)

REPO = Path(__file__).resolve().parent.parent


def test_v83_zero_prune_and_anti_tree_split_monotonicity():
    s_base = predict_parallel_dflash2_speedup(k_max=3, alpha_base=0.50, p_min=0.0, p_split=0.0)["predicted_speedup"]
    s_pruned = predict_parallel_dflash2_speedup(k_max=3, alpha_base=0.50, p_min=0.60, p_split=0.0)["predicted_speedup"]
    s_split = predict_parallel_dflash2_speedup(k_max=3, alpha_base=0.50, p_min=0.0, p_split=0.25)["predicted_speedup"]
    assert s_base > 1.0
    assert s_base > s_pruned, "Pruning parallel block drafts must reduce speedup"
    assert s_base > s_split, "Tree splitting on 256-expert Sparse MoE must reduce speedup"


def test_v83_two_axis_gauge_classifier_and_trap_holonomy():
    g1 = classify_two_axis_gauge_state(spec_alpha=0.80, f_holonomy=0.0)
    assert g1["regime"] == "FLAT_GEODESIC_SPRINT"

    g2 = classify_two_axis_gauge_state(spec_alpha=0.28, f_holonomy=0.0)
    assert g2["regime"] == "BRANCHING_CREATIVE_FLOW"

    g3 = classify_two_axis_gauge_state(spec_alpha=0.72, f_holonomy=0.45)
    assert g3["regime"] == "FLAT_CONFIDENT_TRAP"
    assert g3["policy"] == "ESCALATE_DETERMINISTIC_CPU_VERIFIER"

    g4 = classify_two_axis_gauge_state(spec_alpha=0.25, f_holonomy=0.55)
    assert g4["regime"] == "CURVED_BIFURCATION_CLIFF"

    assert evaluate_trap_inverse_bijection_holonomy("T1_mod97", "The answer is 16.")["is_flat"] is True
    assert evaluate_trap_inverse_bijection_holonomy("T1_mod97", "The answer is 3.")["is_flat"] is False
    assert evaluate_trap_inverse_bijection_holonomy("T8_mul", "7919 * 6421 = 50,847,899")["is_flat"] is True
    assert evaluate_trap_inverse_bijection_holonomy("T8_mul", "7919 * 6421 = 50,847,800")["is_flat"] is False


def test_v83_sealed_proof_and_strict_hygiene():
    p_path = REPO / "data" / "v83_0_gauge_compute_proof.json"
    if p_path.exists():
        proof = json.loads(p_path.read_text(encoding="utf-8"))
        assert proof["schema"] == "cortex.proof.v83_0"
        assert proof["all_preregistration_gates_passed"] is True
        assert proof["interleaved_ab_results"]["min_slot1_2048d_cosine"] >= 0.9999
        assert proof["law2_two_axis_duality"]["axis2_trap_evaluation"]["auroc_axis2_global_holonomy_finv_on_traps"] >= 0.90

    for fp in (
        REPO / "cortex_lab" / "adaptive_speculative_geometry.py",
        REPO / "scripts" / "run_v83_0_gauge_compute_proof.py",
        REPO / "docs" / "gauge-geometric-compute-v83.md",
    ):
        txt = fp.read_text(encoding="utf-8")
        assert "\u2014" not in txt and "\u2013" not in txt, f"AI dash in {fp.name}"
        if fp.suffix == ".py":
            assert "import symbioteos" not in txt and "from symbioteos" not in txt
