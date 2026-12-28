"""CORTEX v81.0 (Paper XXIII) Pure-CPU Unit & Invariant Tests (0.0 MB GPU VRAM)."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

os.environ["HIP_VISIBLE_DEVICES"] = "-1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["ROCR_VISIBLE_DEVICES"] = "-1"

import numpy as np
import torch

from cortex_lab.quadrature_foveated_kv import (
    compress_kv_foveated_intact,
    greedy_submodular_facility_location,
    run_foveated_kv_cpu_smoke,
    select_submodular_foveal_pins,
)
from cortex_lab.riemannian_bandgate_sleep import (
    HOLONOMY_BUNDLE_SCHEMA,
    apply_outlier_band_gate_np,
    apply_outlier_band_gate_torch,
    compile_synthetic_bundle_roundtrip_cpu,
    compute_bundle_sha256,
    compute_riemannian_anchor_conductance,
    partition_family_h64_masks,
    score_blackbox_inverse_bijection,
    validate_holonomy_sleep_bundle,
)

REPO = Path(__file__).resolve().parent.parent


def test_submodular_foveated_intact_kv_and_escher_compression():
    smoke = run_foveated_kv_cpu_smoke()
    assert smoke["ok"] is True
    assert smoke["needle_pinned"] is True
    assert smoke["submodular_pins"] >= 1

    # Verify Submodular Facility-Location covers 4 distinct clusters instead of picking duplicates
    rng = np.random.default_rng(42)
    protos = np.eye(4, 16, dtype=np.float32)
    X = np.vstack([protos[i // 8] + rng.standard_normal(16).astype(np.float32) * 0.02 for i in range(32)])
    chosen = greedy_submodular_facility_location(X, budget=4)
    clusters_hit = {idx // 8 for idx in chosen}
    assert clusters_hit == {0, 1, 2, 3}

    # Verify tensor compression path with E3P quantization on CPU
    S, D = 128, 64
    k_t = torch.randn(1, 2, S, D, dtype=torch.float32)
    v_t = torch.randn(1, 2, S, D, dtype=torch.float32)
    toks = [f"tok{i}" for i in range(S)]
    toks[60] = "KESTREL-4918"
    sel = select_submodular_foveal_pins(k_t[0].mean(dim=0).numpy(), toks, sink_tokens=4, recent_window=8, foveal_fraction=0.05)
    assert bool(sel["pin_mask"][60]) is True

    res = compress_kv_foveated_intact(k_t, v_t, sel["pin_mask"], target_slots=32, quant_method="2D_E3P_Golden")
    assert res["kept_slots"] == 32
    assert res["slot_compression"] == 4.0
    assert res["total_compression_vs_fp16"] > 5.0
    assert 60 in res["kept_indices"]


def test_riemannian_conductance_h64_disjoint_and_outlier_band_gate():
    rng = np.random.default_rng(8101)
    grad_anc = rng.standard_normal((64, 256)).astype(np.float32) * 0.1
    grad_anc[:, :32] *= 10.0  # First 32 columns are high-sensitivity anchor directions
    cond = compute_riemannian_anchor_conductance(grad_anc)
    assert cond.shape == (256,)
    assert float(np.mean(cond[:32])) < float(np.mean(cond[32:]))
    assert float(np.min(cond)) >= 0.55 - 1e-6
    assert float(np.max(cond)) <= 1.25 + 1e-6

    # Verify 3 families receive 100% disjoint H_64 Hadamard column subspaces
    m0 = partition_family_h64_masks(0, 3, 384, "model.layers.25.mlp.down_proj.weight", anchor_conductance=cond[:384] if len(cond) >= 384 else None)
    m1 = partition_family_h64_masks(1, 3, 384, "model.layers.25.mlp.down_proj.weight")
    m2 = partition_family_h64_masks(2, 3, 384, "model.layers.25.mlp.down_proj.weight")
    assert float(np.sum((m0 > 0) & (m1 > 0))) == 0.0
    assert float(np.sum((m0 > 0) & (m2 > 0))) == 0.0
    assert float(np.sum((m1 > 0) & (m2 > 0))) == 0.0

    # Verify Robust-MAD Outlier-Only Band-Gate keeps clean signal 100% intact & crushes 80-sigma poison spikes!
    clean = rng.standard_normal(2048).astype(np.float32) * 0.05
    poison = clean.copy()
    poison[:16] = 4.0  # 80-sigma adversarial spike
    gated_np, info = apply_outlier_band_gate_np(poison, sigma_knee=5.0, width=1.5)
    spike_before = float(np.sum(poison[:16].astype(np.float64) ** 2))
    spike_after = float(np.sum(gated_np[:16].astype(np.float64) ** 2))
    assert spike_before / max(spike_after, 1e-30) > 1e10
    # Clean interior entries stay bit-exact!
    small_mask = np.abs(clean[16:]) < 0.15
    assert float(np.max(np.abs(gated_np[16:][small_mask] - clean[16:][small_mask]))) < 1e-6

    gated_t = apply_outlier_band_gate_torch(torch.from_numpy(poison), sigma_knee=5.0, width=1.5)
    assert float(torch.sum(gated_t[:16] ** 2).item()) < 1e-10


def test_blackbox_holonomy_and_open_protocol_bundle_compiler():
    flat = score_blackbox_inverse_bijection(2491.0, 53.0, 53.0, comm_alt=2491.0)
    assert flat["is_flat"] is True
    assert flat["f_holonomy"] == 0.0

    curved = score_blackbox_inverse_bijection(2499.0, 53.17, 53.0, comm_alt=2491.0)
    assert curved["is_flat"] is False
    assert curved["f_holonomy"] > 0.0

    bundle = {
        "schema": HOLONOMY_BUNDLE_SCHEMA,
        "target_model": "Qwen4-35B-A3B",
        "items": [
            {
                "id": "F1",
                "family": "PHYSICS",
                "prompt": "Kestrel sector North code:",
                "verified_answer": "DRAIN-OMEGA-9",
                "inverse_bijection_flat": True,
                "verified_receipt_sha256": hashlib.sha256(b"DRAIN-OMEGA-9").hexdigest(),
            },
            {
                "id": "F2",
                "family": "OPTICS",
                "prompt": "Helios cryostat valve:",
                "verified_answer": "QV-418",
                "inverse_bijection_flat": True,
                "verified_receipt_sha256": hashlib.sha256(b"QV-418").hexdigest(),
            },
        ],
    }
    bundle["bundle_sha256"] = compute_bundle_sha256(bundle)
    assert validate_holonomy_sleep_bundle(bundle)["valid"] is True

    # Tampering must be rejected deterministically!
    tampered = dict(bundle)
    tampered["items"] = [dict(bundle["items"][0], verified_answer="POISON-666")]
    assert validate_holonomy_sleep_bundle(tampered)["valid"] is False

    # Compile bundle -> reversible .escherdiff -> Pythagorean kappa_T <= 2.2 -> 0 rollback mismatches!
    res = compile_synthetic_bundle_roundtrip_cpu(bundle)
    assert res["ok"] is True
    assert res["scales_shrunk"] == 0
    assert res["pythagorean_kappa_T"] <= 2.2
    assert res["rollback_mismatches"] == 0
    assert res["patch_count"] == 2


def test_strict_repo_separation_and_zero_ai_dashes_v81():
    files = [
        REPO / "cortex_lab" / "quadrature_foveated_kv.py",
        REPO / "cortex_lab" / "riemannian_bandgate_sleep.py",
        REPO / "scripts" / "run_v81_0_gauge_field_cognition_proof.py",
        REPO / "data" / "v81_0_preregistered_targets.json",
    ]
    for fp in files:
        txt = fp.read_text(encoding="utf-8")
        assert "\u2014" not in txt and "\u2013" not in txt, f"AI dash detected in {fp.name}"
        assert "import symbioteos" not in txt and "from symbioteos" not in txt, f"Repo mixing detected in {fp.name}"
