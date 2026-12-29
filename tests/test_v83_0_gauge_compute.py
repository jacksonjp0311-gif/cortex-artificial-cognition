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


def test_v83_periodic_full_attn_rank4_escherdiff_compiler():
    import numpy as np
    from cortex_lab.periodic_full_attn_sleep import (
        QWEN4_PERIODIC_FULL_ATTN_LAYERS,
        SLEEP_RECIPE_ID,
        compile_periodic_full_attn_escherdiff,
        discover_periodic_full_attn_targets,
        is_periodic_full_attn_qo_tensor,
        project_rank_capped_delta,
    )
    from cortex_lab.riemannian_bandgate_sleep import HOLONOMY_BUNDLE_SCHEMA, compute_bundle_sha256

    # 1. Strict allowlist skips DeltaNet, MoE experts, k/v_proj, and non-periodic layers
    sample_names = [
        "blk.0.ssm_out.weight",
        "blk.2.attn_q.weight",
        "blk.3.attn_q.weight",
        "blk.3.attn_k.weight",
        "blk.3.attn_v.weight",
        "blk.3.attn_output.weight",
        "blk.3.ffn_gate_exps.weight",
        "blk.39.attn_output.weight",
        "token_embd.weight",
    ]
    disc = discover_periodic_full_attn_targets(sample_names)
    assert disc["selected_count"] == 3
    assert [r["name"] for r in disc["selected_tensors"]] == [
        "blk.3.attn_output.weight",
        "blk.3.attn_q.weight",
        "blk.39.attn_output.weight",
    ]
    assert disc["deltanet_touched"] == 0 and disc["moe_experts_touched"] == 0
    assert is_periodic_full_attn_qo_tensor("blk.3.ssm_out.weight")[0] is False
    assert is_periodic_full_attn_qo_tensor("blk.35.attn_q.weight")[0] is True

    # 2. Rank-4 spectral projection enforces effective rank <= 4 & L39 Slot-1 damping
    rng = np.random.default_rng(7)
    raw = rng.standard_normal((64, 64)).astype(np.float32) * 0.05
    p_mid, info_mid = project_rank_capped_delta(raw, max_rank=4, max_frob_norm=0.20, layer_idx=23)
    p_l39, info_l39 = project_rank_capped_delta(raw, max_rank=4, max_frob_norm=0.20, layer_idx=39, slot1_damping=0.30)
    assert info_mid["effective_shannon_rank"] <= 4.0001
    assert info_l39["effective_shannon_rank"] <= 4.0001
    assert info_l39["slot1_damped"] is True
    assert info_l39["frobenius_norm"] < info_mid["frobenius_norm"] * 0.5

    # 3. End-to-end bundle -> compact <10MB periodic Full-Attention Rank-4 .escherdiff with 0 rollback errors
    bundle = {
        "schema": HOLONOMY_BUNDLE_SCHEMA,
        "target_model": "Qwen4-35B-A3B",
        "items": [
            {
                "id": "ROCM_KERNEL_01",
                "family": "ROCM_KERNEL",
                "prompt": "Optimize LDS tiling for RDNA 3.5 warp size 32.",
                "verified_answer": "Use wave32 32x32 LDS bank-conflict-free padding.",
                "inverse_bijection_flat": True,
                "verified_receipt_sha256": "abc123def4567890",
            },
            {
                "id": "PYTHON_EXACT_02",
                "family": "PYTHON_ALGO",
                "prompt": "Prove 2^100 mod 97.",
                "verified_answer": "16",
                "inverse_bijection_flat": True,
                "verified_receipt_sha256": "fedcba9876543210",
            },
        ],
    }
    bundle["bundle_sha256"] = compute_bundle_sha256(bundle)
    res = compile_periodic_full_attn_escherdiff(bundle, matrix_shape=(128, 128), max_rank=4)
    assert res["ok"] is True
    assert res["sleep_recipe"] == SLEEP_RECIPE_ID
    assert res["tensors_count"] == 20
    assert res["periodic_full_attn_layers"] == list(QWEN4_PERIODIC_FULL_ATTN_LAYERS)
    assert res["deltanet_touched"] == 0 and res["moe_experts_touched"] == 0
    assert res["max_effective_rank"] <= 4.0001
    assert res["patch_under_10mb"] is True
    assert res["scales_shrunk"] == 0
    assert res["rollback_mismatches"] == 0
    assert res["pythagorean_ok"] is True
    assert res["slot1_l39_energy_share_pct"] < 5.0

    # Zero cross-repo import & zero AI dash check
    p_src = (Path(__file__).resolve().parent.parent / "cortex_lab" / "periodic_full_attn_sleep.py").read_text(encoding="utf-8")
    assert "import symbioteos" not in p_src and "from symbioteos" not in p_src
    assert "\u2014" not in p_src and "\u2013" not in p_src
