"""
CPU-only tests for CORTEX v80.0 (Paper XXII):
  - Block-Sparse H_64 Orthogonal Partitioning (`make_h64_block_mask`)
  - Pythagorean Drift Coherence Ratio (`compute_pythagorean_coherence`)
  - `.escherdiff` multi-night chain replay & slow-poisoning rejection (`audit_escherdiff_chain_pythagorean`)
Zero GPU VRAM. Strictly zero AI dashes.
"""
from __future__ import annotations

import math
import numpy as np

from cortex_lab.escher_diff_patch import create_escher_diff
from cortex_lab.escher_polar_codec import (
    absorb_subulp_escher_2d_fast,
    build_escher_polar_spec,
    clamp_lora_trust_region,
    quantize_matrix_escher_hadamard,
)
from cortex_lab.pythagorean_sleep_guard import (
    audit_escherdiff_chain_pythagorean,
    compute_pythagorean_coherence,
    make_h64_block_mask,
)


def test_h64_block_masks_are_strictly_disjoint_within_epoch():
    in_features = 512  # 8 blocks of 64
    masks = [make_h64_block_mask(n, in_features, active_blocks=2, group_size=64, seed=8064) for n in range(4)]
    for m in masks:
        assert int(np.sum(m)) == 128
    # All 4 nights in the epoch cover 100% disjoint columns and sum to 1 everywhere!
    stacked = np.sum(masks, axis=0)
    assert np.allclose(stacked, 1.0)
    for i in range(4):
        for j in range(i + 1, 4):
            assert float(np.dot(masks[i], masks[j])) == 0.0


def test_pythagorean_coherence_separates_orthogonal_from_aligned_slow_poison():
    rng = np.random.default_rng(8080)
    d = 1024
    # 16 strictly orthogonal nights -> kappa_16 == 1.000
    d_orth = []
    for n in range(16):
        m = make_h64_block_mask(n, d, active_blocks=1, group_size=64, seed=8011)
        v = rng.standard_normal(d) * m
        v = v / np.linalg.norm(v) * 0.01
        d_orth.append(v)
    r_orth = compute_pythagorean_coherence(d_orth, kappa_max=2.2)
    assert r_orth["coherence_pass"] is True
    assert abs(r_orth["kappa_t"] - 1.0) < 1e-4
    assert abs(r_orth["mean_pairwise_cos"]) < 1e-4

    # 16 aligned slow-poisoning nights -> kappa_16 == 4.000 > 2.2!
    base = rng.standard_normal(d)
    base /= np.linalg.norm(base)
    d_pois = [base * 0.01 for _ in range(16)]
    r_pois = compute_pythagorean_coherence(d_pois, kappa_max=2.2)
    assert r_pois["coherence_pass"] is False
    assert abs(r_pois["kappa_t"] - 4.0) < 1e-4
    assert r_pois["mean_pairwise_cos"] > 0.999


def test_escherdiff_chain_audit_passes_orthogonal_and_rejects_aligned_poison():
    rng = np.random.default_rng(8099)
    spec = build_escher_polar_spec(4.0, twist="auto")
    W = rng.normal(0.0, 0.08, size=(128, 512)).astype(np.float32)
    pack = quantize_matrix_escher_hadamard(W, spec, group_size=64)

    # Chain A: 6 nights of orthogonal H_64 updates -> must PASS
    cur = pack["codes"].copy()
    orth_patches = []
    for t in range(6):
        m = make_h64_block_mask(t, 512, active_blocks=1, group_size=64, seed=7001)
        u, _ = np.linalg.qr(rng.standard_normal((128, 2)))
        v_raw = rng.standard_normal((512, 2)) * m[:, None]
        v, _ = np.linalg.qr(v_raw)
        A_c, B_c, _, _ = clamp_lora_trust_region(v.T.astype(np.float32), u.astype(np.float32), scale=1.0, max_norm=0.04)
        ab = absorb_subulp_escher_2d_fast(cur, pack["scales_fp16"], spec, u, v, B_c.astype(np.float64), A_c.astype(np.float64), group_size=64, max_rounds=3)
        orth_patches.append(create_escher_diff({"w": (cur, ab["codes"])}, spec_name="E4P", group_size=64))
        cur = ab["codes"]

    rep_orth = audit_escherdiff_chain_pythagorean(
        orth_patches, {"w": pack["codes"]}, {"w": pack["scales_fp16"]}, spec, group_size=64, max_flip_pct=2.5, kappa_max=2.2
    )
    assert rep_orth["ok"] is True
    assert rep_orth["kappa_t"] <= 2.2

    # Chain B: 20 nights of aligned slow poisoning (sub-2.5% flips every night!) -> must REJECT!
    cur_p = pack["codes"].copy()
    u_a, _ = np.linalg.qr(rng.standard_normal((128, 2)))
    v_a, _ = np.linalg.qr(rng.standard_normal((512, 2)))
    pois_patches = []
    for _ in range(20):
        A_c, B_c, _, _ = clamp_lora_trust_region(v_a.T.astype(np.float32), u_a.astype(np.float32), scale=1.0, max_norm=0.06)
        ab = absorb_subulp_escher_2d_fast(cur_p, pack["scales_fp16"], spec, u_a, v_a, B_c.astype(np.float64), A_c.astype(np.float64), group_size=64, max_rounds=4)
        pois_patches.append(create_escher_diff({"w": (cur_p, ab["codes"])}, spec_name="E4P", group_size=64))
        cur_p = ab["codes"]

    rep_pois = audit_escherdiff_chain_pythagorean(
        pois_patches, {"w": pack["codes"]}, {"w": pack["scales_fp16"]}, spec, group_size=64, max_flip_pct=2.5, kappa_max=2.2
    )
    assert rep_pois["ok"] is False
    assert rep_pois["kappa_effective"] > 2.2
    assert rep_pois["kappa_spec_cv"] > 2.2
    assert rep_pois["split_half_spectral_cos"] > 0.70
    assert any("Pythagorean" in v for v in rep_pois["violations"])
