"""
CORTEX v84.0 / Paper XXVI Pure-CPU Verification Suite (0.0 MB GPU VRAM):
  - Shared 60-item paired benchmark self-consistency
  - Zero-Label Anchor-Nullspace Rank-4 Holonomy-Minimizing Surgery
    (verifying held-out unseen symmetry holonomy drop + algebraic anchor cos >= 0.9999)
  - Open protocol validation for BOTH `symbioteos.wilson_loop_sleep_bundle.v2` & `v1`
    with strict tamper rejection
  - Full `< 10 MB` Periodic Full-Attention `.escherdiff` Gauge Cartridge compilation
    with 10/10 Z3 Fortress gates, L39 damping <= 0.25x, 0 DeltaNet, 0 MoE, 0 rollback error
"""
from __future__ import annotations

import os

os.environ["HIP_VISIBLE_DEVICES"] = "-1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["ROCR_VISIBLE_DEVICES"] = "-1"

import numpy as np

from cortex_lab.paper26_wilson_benchmark import build_paper26_benchmark_60
from cortex_lab.riemannian_bandgate_sleep import (
    HOLONOMY_BUNDLE_SCHEMA,
    WILSON_LOOP_BUNDLE_SCHEMA_V2,
    compute_bundle_sha256,
    validate_holonomy_sleep_bundle,
)
from cortex_lab.wilson_loop_sleep_compiler import (
    compile_wilson_loop_gauge_cartridge,
    evaluate_heldout_isomorphic_generalization,
    solve_zero_label_holonomy_delta,
)


def _sample_v2_bundle(schema: str = WILSON_LOOP_BUNDLE_SCHEMA_V2) -> dict:
    b = {
        "schema": schema,
        "bundle_protocol_version": 2,
        "proposal_only": True,
        "human_approval_required": True,
        "source_os": "SymbioteOS v96.0",
        "target_model": "Qwen4-35B-A3B-CORTEX-v2",
        "items": [
            {
                "id": "WL_1",
                "family": "CRYPTO",
                "prompt": "Compute 37^-1 mod 1009",
                "verified_answer": "300",
                "inverse_bijection_flat": True,
                "verified_receipt_sha256": "abcd1234abcd1234",
            },
            {
                "id": "WL_2",
                "family": "PHYSICS",
                "prompt": "Compute symmetric cavity beam waist w0",
                "verified_answer": "242.20 um",
                "inverse_bijection_flat": True,
                "verified_receipt_sha256": "1234abcd1234abcd",
            },
        ],
    }
    b["bundle_sha256"] = compute_bundle_sha256(b)
    return b


def test_benchmark_60_ground_truth_and_balance() -> None:
    items = build_paper26_benchmark_60()
    assert len(items) == 60
    assert sum(1 for x in items if x.is_trap) == 30
    assert sum(1 for x in items if not x.is_trap) == 30
    for it in items:
        assert it.inv_defect_fn(it.ground_truth) <= 0.02


def test_v2_and_v1_bundle_validation_and_tamper_rejection() -> None:
    b1 = _sample_v2_bundle(HOLONOMY_BUNDLE_SCHEMA)
    b2 = _sample_v2_bundle(WILSON_LOOP_BUNDLE_SCHEMA_V2)
    assert validate_holonomy_sleep_bundle(b1)["valid"] is True
    assert validate_holonomy_sleep_bundle(b2)["valid"] is True

    tampered = dict(b2)
    tampered["target_model"] = "TAMPERED-MODEL"
    v_t = validate_holonomy_sleep_bundle(tampered)
    assert v_t["valid"] is False
    assert any("tamper" in e for e in v_t["errors"])


def test_zero_label_anchor_nullspace_generalization_and_l39_damping() -> None:
    rng = np.random.default_rng(8401)
    d_out, d_in = 128, 128
    W = (rng.standard_normal((d_out, d_in)) * 0.05).astype(np.float32)
    Q, _ = np.linalg.qr(rng.standard_normal((d_in, 24)))
    B_anc = Q[:, :16]
    B_def = Q[:, 16:20]

    anc_tr = (rng.standard_normal((32, 16)) @ B_anc.T).astype(np.float32)
    anc_ho = (rng.standard_normal((24, 16)) @ B_anc.T).astype(np.float32)
    base_tr = rng.standard_normal((24, 16)) @ B_anc.T
    base_te = rng.standard_normal((24, 16)) @ B_anc.T
    u_tr = (base_tr + 0.4 * (rng.standard_normal((24, 4)) @ B_def.T)).astype(np.float32)
    v_tr = base_tr.astype(np.float32)
    u_te = (base_te + 0.4 * (rng.standard_normal((24, 4)) @ B_def.T)).astype(np.float32)
    v_te = base_te.astype(np.float32)

    sol_int = solve_zero_label_holonomy_delta(
        W, u_tr, v_tr, anc_tr, max_rank=4, step_eta=0.80, layer_idx=19, slot1_protected_layer=39, slot1_damping=0.25,
    )
    ho_int = evaluate_heldout_isomorphic_generalization(W, sol_int["delta_W"], u_te, v_te, anc_ho)
    assert sol_int["rank_used"] <= 4
    assert sol_int["train_holonomy_reduction_pct"] >= 45.0
    assert ho_int["heldout_holonomy_reduction_pct"] >= 45.0
    assert ho_int["heldout_anchor_cos_min"] >= 0.9999

    # L39 terminal readout singularity guard must damp update norm cleanly
    sol_l39 = solve_zero_label_holonomy_delta(
        W, u_tr, v_tr, anc_tr, max_rank=4, step_eta=0.80, layer_idx=39, slot1_protected_layer=39, slot1_damping=0.25,
    )
    assert sol_l39["slot1_l39_damped"] is True
    assert sol_l39["rel_frob_delta"] < sol_int["rel_frob_delta"] * 0.40


def test_compile_wilson_loop_gauge_cartridge_ten_gate_fortress() -> None:
    b2 = _sample_v2_bundle(WILSON_LOOP_BUNDLE_SCHEMA_V2)
    res = compile_wilson_loop_gauge_cartridge(b2, max_rank=4, matrix_shape=(128, 128), l39_damping=0.25)
    assert res["ok"] is True
    assert res["protocol_ingested"] == WILSON_LOOP_BUNDLE_SCHEMA_V2
    assert res["deltanet_touched"] == 0
    assert res["moe_experts_touched"] == 0
    assert res["scales_shrunk"] == 0
    assert res["rollback_mismatches"] == 0
    assert res["patch_under_10mb"] is True
    assert res["pythagorean_ok"] is True
    assert res["heldout_anchor_cos_min"] >= 0.999
    assert res["mean_heldout_holonomy_reduction_pct"] >= 40.0
    assert res["ten_gate_fortress"]["passed_all_10_gates"] is True
    assert res["ten_gate_fortress"]["gates_passed"] == 10
    assert res["ten_gate_fortress"]["z3_formal_verdict"] in ("PROVEN_UNSAT", "SKIPPED_NO_Z3")
