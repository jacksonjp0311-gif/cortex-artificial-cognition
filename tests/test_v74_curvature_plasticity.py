"""Offline pure-CPU unit tests for CORTEX v74.0 Curvature-Lattice, CubeSR, Surgery, and Sleep Buffer."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

os.environ["HIP_VISIBLE_DEVICES"] = "-1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["ROCR_VISIBLE_DEVICES"] = "-1"

from cortex_lab.curvature_4bit import (
    balanced_cube_sr_fp64,
    build_v_mu_from_spectrum,
    compute_critical_lam_u,
    curvature_weighted_dwm_fp64,
    curvature_weighted_dwm_lowrank_fp64,
    extract_hessian_bank_from_activations,
    load_hessian_bank,
    orth_basis_fp64,
    save_hessian_bank,
)
from cortex_lab.gguf_inplace_merger import merge_delta_into_ggml_bytes
from cortex_lab.gguf_surgery import apply_curvature_surgery_to_gguf
from cortex_lab.gguf_xray import dequantize_ggml_blocks
from cortex_lab.working_buffer import (
    buffer_commit_to_gguf,
    buffer_inspect,
    buffer_push_factors,
)
from tests.test_gguf_inplace_merger import _make_random_ggml_bytes, _write_minimal_gguf


def test_thin_svd_hessian_bank_matches_exact_eigh_and_roundtrips(tmp_path: Path):
    rng = np.random.default_rng(101)
    X = rng.standard_normal((96, 512))
    # Inject strong top-8 highway structure
    V_true, _ = np.linalg.qr(rng.standard_normal((512, 8)), mode="reduced")
    X = X + (rng.standard_normal((96, 8)) * 12.0) @ V_true.T

    bank = extract_hessian_bank_from_activations({"model.layers.0.self_attn.o_proj": X}, top_k=32)
    ent = bank["model.layers.0.self_attn.o_proj"]

    H_exact = (X.T @ X) / float(X.shape[0])
    ev_ex, _ = np.linalg.eigh(0.5 * (H_exact + H_exact.T))
    top32_ex = ev_ex[-32:][::-1]
    assert np.max(np.abs(ent["evals"] - top32_ex)) < 1e-8
    assert ent["captured_energy_pct"] > 50.0

    out_npz = save_hessian_bank(tmp_path / "hb.npz", bank, meta={"test": True})
    loaded, meta = load_hessian_bank(out_npz)
    assert meta["meta"]["test"] is True
    l_ent = loaded["model.layers.0.self_attn.o_proj"]
    assert l_ent["V_hw"].shape == (512, 32)
    assert l_ent["V_mu"].shape == (512, 32)
    assert np.allclose(l_ent["evals"], top32_ex, rtol=1e-6)


def test_woodbury_lowrank_dwm_matches_exact_full_dwm():
    rng = np.random.default_rng(102)
    m, k = 128, 96
    W = rng.standard_normal((m, k)) * 0.05
    Q = orth_basis_fp64([rng.standard_normal(m)])
    # Construct exact rank-24 H_b = V diag(mu) V^T
    V, _ = np.linalg.qr(rng.standard_normal((k, 24)), mode="reduced")
    mu = np.linspace(50.0, 2.0, 24)
    H_b = (V * mu[None, :]) @ V.T

    w_full, e_full = curvature_weighted_dwm_fp64(W, Q, H_b, alpha=2.0, rho=5.0)
    w_lr, e_lr = curvature_weighted_dwm_lowrank_fp64(W, Q, V, mu, float(np.sum(mu)), alpha=2.0, rho=5.0)
    assert np.max(np.abs(w_full - w_lr)) < 1e-11
    assert abs(e_full - e_lr) < 1e-10
    assert e_lr < 0.5


@pytest.mark.parametrize("type_id", [12, 39])
def test_bilat_auto_cures_tiny_sub_008h_deadzone_and_shields_highways(type_id: int):
    rng = np.random.default_rng(202 + type_id)
    rows, cols = 256, 256
    dims_g = (cols, rows)
    raw = _make_random_ggml_bytes(rows, cols, type_id, seed=77 + type_id)
    W0 = dequantize_ggml_blocks(raw, dims_g, type_id).astype(np.float64)

    # Anisotropic benign highway basis V_mu
    V_raw, _ = np.linalg.qr(rng.standard_normal((cols, 16)), mode="reduced")
    evals = np.concatenate([np.full(8, 40.0), np.full(8, 5.0)])
    V_mu = build_v_mu_from_spectrum(V_raw, evals)

    # Ultra-tiny rank-4 delta (~0.08 * h_med) that causes fixed-lam deadzone
    U4, _ = np.linalg.qr(rng.standard_normal((rows, 4)), mode="reduced")
    h_est = float(np.std(W0)) * 0.25
    dW = (U4 @ rng.normal(0.0, 0.08 * h_est / 2.0, size=(4, cols))).astype(np.float32)

    lam_auto, eta = compute_critical_lam_u(rows, U4, dW, np.full((rows, cols), h_est), c0=10.0)
    assert lam_auto > 40.0 and eta > 0.0

    b_sr, m_sr = merge_delta_into_ggml_bytes(raw, dims_g, type_id, dW, mode="sr", seed=7, subspace_u=U4)
    b_bi, m_bi = merge_delta_into_ggml_bytes(
        raw, dims_g, type_id, dW, mode="bilat-auto", subspace_u=U4, subspace_v=V_mu, mse_opt=True
    )
    W_sr = dequantize_ggml_blocks(b_sr, dims_g, type_id).astype(np.float64)
    W_bi = dequantize_ggml_blocks(b_bi, dims_g, type_id).astype(np.float64)
    W_id = W0 + dW.astype(np.float64)

    assert m_bi["shrunk_scale_blocks"] == 0
    assert m_bi["wt_subspace_ret_pct"] >= 80.0
    hw_sr = float(np.sum(((W_sr - W_id) @ V_mu) ** 2))
    hw_bi = float(np.sum(((W_bi - W_id) @ V_mu) ** 2))
    assert hw_bi < hw_sr * 0.15


def test_balanced_cube_sr_unbiased_and_cuts_highway_error():
    rng = np.random.default_rng(303)
    m, n, k = 256, 256, 12
    V_hw, _ = np.linalg.qr(rng.standard_normal((n, k)), mode="reduced")
    h = rng.uniform(0.002, 0.01, size=(m, n))
    p0 = rng.uniform(0.02, 0.25, size=(m, n))

    z_sr = (rng.random((m, n)) < p0).astype(np.float64)
    z_cb = balanced_cube_sr_fp64(p0, h, V_hw, seed=42, max_k=k, smart_land=True).astype(np.float64)

    hw_sr = float(np.sum(((h * (z_sr - p0)) @ V_hw) ** 2))
    hw_cb = float(np.sum(((h * (z_cb - p0)) @ V_hw) ** 2))
    assert hw_cb < hw_sr * 0.08
    # Unbiased marginal mean across full matrix
    assert abs(float(np.mean(z_cb)) - float(np.mean(p0))) < 0.01


def test_gguf_surgery_and_working_buffer_end_to_end_binary_gguf(tmp_path: Path):
    rng = np.random.default_rng(404)
    rows, cols = 256, 256
    raw_q4k = _make_random_ggml_bytes(rows, cols, 12, seed=88)
    base_gguf = tmp_path / "mini_q4k.gguf"
    _write_minimal_gguf(base_gguf, [("blk.0.attn_output.weight", (cols, rows), 12, raw_q4k)], arch="qwen2")

    # Build anisotropic Hessian highway bank
    mod_name = "model.layers.0.self_attn.o_proj"
    V_true, _ = np.linalg.qr(rng.standard_normal((cols, 16)), mode="reduced")
    X = rng.standard_normal((128, cols)) * 0.2 + (rng.standard_normal((128, 16)) * 10.0) @ V_true.T
    hb_bank = extract_hessian_bank_from_activations({mod_name: X}, top_k=16)
    hb_path = save_hessian_bank(tmp_path / "hb.npz", hb_bank)

    # 1. Test cortex surgery-gguf end-to-end
    dir_path = tmp_path / "dir_bank.npz"
    np.savez(dir_path, **{mod_name: rng.standard_normal(rows)})
    surg_out = tmp_path / "surg.gguf"
    rec = apply_curvature_surgery_to_gguf(
        base_gguf,
        dir_path,
        hb_path,
        out_gguf=surg_out,
        alpha=2.0,
        rho=5.0,
        mode="bilat-auto",
        receipt_path=tmp_path / "surg_receipt.json",
        quiet=True,
    )
    assert rec["edited_tensors"] == 1
    assert rec["total_shrunk_scales"] == 0
    assert surg_out.stat().st_size == base_gguf.stat().st_size
    assert abs(rec["mean_signed_ret_q0"] - (-1.0)) < 0.08
    assert rec["median_realized_e_rat"] < 0.85

    # 2. Test cortex sleep-buffer push / inspect (oscillation cancellation) / commit
    buf_path = tmp_path / "work.cwb.npz"
    U_osc, _ = np.linalg.qr(rng.standard_normal((rows, 4)), mode="reduced")
    A_net = rng.normal(0.0, 0.004, size=(4, cols)).astype(np.float32)
    A_zig = rng.normal(0.0, 0.03, size=(4, cols)).astype(np.float32)
    buffer_push_factors(buf_path, {mod_name: (U_osc.astype(np.float32), A_net * 0.5 + A_zig)}, tag="step1")
    buffer_push_factors(buf_path, {mod_name: (U_osc.astype(np.float32), A_net * 0.5 - A_zig)}, tag="step2")

    ins = buffer_inspect(buf_path)
    assert ins["staged_entries"] == 2
    assert ins["oscillation_cancellation_ratio"] >= 5.0
    assert ins["pairwise_cosine"][0][1] < -0.8

    buf_out = tmp_path / "buf_committed.gguf"
    crec = buffer_commit_to_gguf(
        buf_path,
        base_gguf,
        out_gguf=buf_out,
        hessian_bank_path=hb_path,
        mode="bilat-auto",
        clear_after_commit=True,
        receipt_path=tmp_path / "commit_receipt.json",
        quiet=True,
    )
    assert crec["committed_tensors"] == 1
    assert crec["total_shrunk_scales"] == 0
    assert buf_out.stat().st_size == base_gguf.stat().st_size
    assert buffer_inspect(buf_path)["staged_entries"] == 0
