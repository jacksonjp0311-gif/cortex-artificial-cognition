"""Offline pure-CPU unit tests for CORTEX Anisotropic Lattice Absorber (v71.0)."""
from __future__ import annotations

import os
import numpy as np

os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""

from cortex_lab.fp8_nullspace_encoder import (
    compute_mxfp4_ue8m0_scales,
    compute_q4k_params,
    decode_mxfp4_e2m1_ue8m0,
    decode_q4k_affine,
    encode_mxfp4_nearest,
    encode_q4k_nearest,
)
from cortex_lab.lattice_absorber import absorb_rank_r_4bit, absorb_sr_4bit, sefq_quantize_matrix


def test_rank8_lora_absorption_cures_snapback_in_mxfp4_and_q4k():
    rng = np.random.default_rng(71)
    m, n, r = 512, 512, 8
    W_raw = rng.normal(0.0, 0.08, size=(m, n)).astype(np.float32)

    # Realistic rank-8 LoRA delta (~2% rel L2)
    B = rng.normal(0.0, 1.0, size=(m, r)).astype(np.float32)
    B, _ = np.linalg.qr(B, mode="reduced")
    A = rng.normal(0.0, 0.03, size=(r, n)).astype(np.float32)
    delta_W = (B @ A).astype(np.float32)

    for fmt in ("mxfp4", "q4k"):
        if fmt == "mxfp4":
            sb = compute_mxfp4_ue8m0_scales(W_raw)
            pkb = encode_mxfp4_nearest(W_raw, sb)
            Wb = decode_mxfp4_e2m1_ue8m0(pkb, sb)
        else:
            sb = compute_q4k_params(W_raw)
            pkb = encode_q4k_nearest(W_raw, sb)
            Wb = decode_q4k_affine(pkb, sb)

        pk_n, sc_n, W_n, m_n = absorb_rank_r_4bit(
            Wb, delta_W, fmt=fmt, base_scales=sb, original_packed=pkb, rank_r=r, lam_sig=0.0, sweeps=1,
        )
        pk_a, sc_a, W_a, m_a = absorb_rank_r_4bit(
            Wb, delta_W, fmt=fmt, base_scales=sb, original_packed=pkb, rank_r=r, lam_sig=30.0, sigma_power=1.0, sweeps=3,
        )
        assert m_a["shrunk_scale_blocks"] == 0
        assert m_a["effective_rank"] == r
        assert m_a["absorbed_subspace_ret_pct"] > 97.0
        assert m_a["absorbed_subspace_ret_pct"] > m_n["nearest_subspace_ret_pct"] + 15.0
        assert W_a.shape == (m, n)


def test_master_weight_free_3step_sequential_4bit_absorption():
    """Verify 3 sequential rank-4 updates survive on ONE persistent Q4_K checkpoint with 0 FP32 master weights."""
    rng = np.random.default_rng(109)
    m, n, r = 512, 512, 4
    W_raw = rng.normal(0.0, 0.08, size=(m, n)).astype(np.float32)
    sb = compute_q4k_params(W_raw)
    pkb = encode_q4k_nearest(W_raw, sb)
    Wb0 = decode_q4k_affine(pkb, sb)

    # Three mutually orthogonal rank-4 task updates
    Q_all, _ = np.linalg.qr(rng.normal(size=(m, 3 * r)).astype(np.float32), mode="reduced")
    tasks = []
    for t in range(3):
        U_t = Q_all[:, t * r : (t + 1) * r]
        A_t = rng.normal(0.0, 0.03, size=(r, n)).astype(np.float32)
        tasks.append((U_t, (U_t @ A_t).astype(np.float32)))

    # Sequential Nearest vs Sequential Absorbed (NO FP32 master weight kept between steps!)
    W_near, pk_near, sc_near = Wb0.copy(), pkb, sb
    W_abs, pk_abs, sc_abs = Wb0.copy(), pkb, sb
    for U_t, dW_t in tasks:
        pk_near, sc_near, W_near, _ = absorb_rank_r_4bit(
            W_near, dW_t, fmt="q4k", base_scales=sc_near, original_packed=pk_near, rank_r=r, lam_sig=0.0, sweeps=1,
        )
        pk_abs, sc_abs, W_abs, mt = absorb_rank_r_4bit(
            W_abs, dW_t, fmt="q4k", base_scales=sc_abs, original_packed=pk_abs, rank_r=r, lam_sig=40.0, sweeps=3,
        )
        assert mt["shrunk_scale_blocks"] == 0

    # Check cumulative retention across ALL 3 sequential tasks!
    cum_ideal = sum(dW_t for _, dW_t in tasks)
    near_rets, abs_rets = [], []
    for U_t, dW_t in tasks:
        id_p = (U_t.T @ dW_t).astype(np.float64)
        n2 = float(np.sum(id_p * id_p))
        nr = 100.0 * float(np.sum((U_t.T @ (W_near - Wb0)).astype(np.float64) * id_p)) / n2
        ab = 100.0 * float(np.sum((U_t.T @ (W_abs - Wb0)).astype(np.float64) * id_p)) / n2
        near_rets.append(nr)
        abs_rets.append(ab)

    assert min(abs_rets) > 95.0, f"Expected all 3 sequential tasks >95%, got {abs_rets}"
    assert np.mean(abs_rets) > np.mean(near_rets) + 15.0


def test_sefq_quantize_matrix_reduces_top_spectral_error():
    rng = np.random.default_rng(7)
    m, n = 256, 256
    # Construct low-rank-heavy realistic weight matrix
    U, _ = np.linalg.qr(rng.normal(size=(m, 16)).astype(np.float32), mode="reduced")
    V, _ = np.linalg.qr(rng.normal(size=(n, 16)).astype(np.float32), mode="reduced")
    s = np.geomspace(2.5, 0.3, 16).astype(np.float32)
    W = (U * s[None, :]) @ V.T + rng.normal(0.0, 0.04, size=(m, n)).astype(np.float32)

    for fmt in ("mxfp4", "q4k", "q3", "q2"):
        W_near, _ = sefq_quantize_matrix(W, fmt=fmt, k=16, lam=0.0)
        W_sefq, mt = sefq_quantize_matrix(W, fmt=fmt, k=16, lam=6.0, sigma_power=2.0, sweeps=2)
        err_near = float(np.linalg.norm(s[:, None] * (U.T @ (W_near - W))))
        err_sefq = float(np.linalg.norm(s[:, None] * (U.T @ (W_sefq - W))))
        assert err_sefq < err_near * 0.65, f"Expected >1.5x sigma-weighted spectral error drop in {fmt}, got {err_near} -> {err_sefq}"
        assert mt["quant_frob_overhead_pct"] < 12.0


def test_zero_drift_scale_preservation_on_small_lora():
    """Verify non-overflowing MXFP4 and Q4_K base scales stay bit-for-bit frozen (0 shrunk, 0 grown)."""
    rng = np.random.default_rng(404)
    m, n, r = 512, 512, 8
    W_raw = rng.normal(0.0, 0.08, size=(m, n)).astype(np.float32)
    B, _ = np.linalg.qr(rng.normal(size=(m, r)).astype(np.float32), mode="reduced")
    delta_W = (B @ rng.normal(0.0, 0.010, size=(r, n)).astype(np.float32)).astype(np.float32)

    for fmt in ("mxfp4", "q4k"):
        if fmt == "mxfp4":
            sb = compute_mxfp4_ue8m0_scales(W_raw)
            pkb = encode_mxfp4_nearest(W_raw, sb)
            Wb = decode_mxfp4_e2m1_ue8m0(pkb, sb)
        else:
            sb = compute_q4k_params(W_raw)
            pkb = encode_q4k_nearest(W_raw, sb)
            Wb = decode_q4k_affine(pkb, sb)

        _, sc_a, _, m_a = absorb_rank_r_4bit(
            Wb, delta_W, fmt=fmt, base_scales=sb, original_packed=pkb, rank_r=r, lam_sig=25.0, sweeps=2,
        )
        assert m_a["shrunk_scale_blocks"] == 0
        assert m_a["grown_scale_blocks"] == 0
        assert m_a["nearest_subspace_ret_pct"] < 5.0
        assert m_a["absorbed_subspace_ret_pct"] > 90.0
        if fmt == "mxfp4":
            assert np.array_equal(sc_a, sb)
        else:
            assert np.array_equal(sc_a["d_eff"], sb["d_eff"])
            assert np.array_equal(sc_a["m_eff"], sb["m_eff"])


def test_frozen_scale_sr_and_stay_polish_unbiased_and_zero_drift():
    """Verify Frozen-Scale SR achieves ~100% unbiased retention with 0 scale drift and StayPolish lowers subspace error."""
    rng = np.random.default_rng(713)
    m, n, r = 512, 512, 8
    W_raw = rng.normal(0.0, 0.08, size=(m, n)).astype(np.float32)
    B, _ = np.linalg.qr(rng.normal(size=(m, r)).astype(np.float32), mode="reduced")
    A = rng.normal(0.0, 0.010, size=(r, n)).astype(np.float32)
    delta_W = (B @ A).astype(np.float32)

    for fmt in ("mxfp4", "q4k"):
        if fmt == "mxfp4":
            sb = compute_mxfp4_ue8m0_scales(W_raw)
            Wb = decode_mxfp4_e2m1_ue8m0(encode_mxfp4_nearest(W_raw, sb), sb)
        else:
            sb = compute_q4k_params(W_raw)
            Wb = decode_q4k_affine(encode_q4k_nearest(W_raw, sb), sb)

        _, sc_sr, W_sr, m_sr = absorb_sr_4bit(Wb, delta_W, fmt=fmt, base_scales=sb, seed=42, polish_mode="none")
        _, sc_pl, W_pl, m_pl = absorb_sr_4bit(
            Wb, delta_W, fmt=fmt, base_scales=sb, seed=42, polish_mode="stay",
            lora_B=B, lora_A=A, lora_scale=1.0, stay_alpha=0.01, polish_sweeps=1,
        )
        assert m_sr["shrunk_scale_blocks"] == 0 and m_sr["grown_scale_blocks"] == 0
        assert m_pl["shrunk_scale_blocks"] == 0 and m_pl["grown_scale_blocks"] == 0
        id_sub = B.T.astype(np.float64) @ delta_W.astype(np.float64)
        n2 = float(np.sum(id_sub * id_sub))
        ret_sr = 100.0 * float(np.sum((B.T.astype(np.float64) @ (W_sr - Wb).astype(np.float64)) * id_sub)) / n2
        err_sr = float(np.linalg.norm(B.T.astype(np.float64) @ (W_sr - (Wb + delta_W)).astype(np.float64)))
        err_pl = float(np.linalg.norm(B.T.astype(np.float64) @ (W_pl - (Wb + delta_W)).astype(np.float64)))
        assert 90.0 <= ret_sr <= 110.0, f"Expected unbiased ~100% SR retention in {fmt}, got {ret_sr:.2f}%"
        assert err_pl < err_sr * 0.85, f"Expected StayPolish to cut SR subspace error in {fmt}: {err_sr} -> {err_pl}"
