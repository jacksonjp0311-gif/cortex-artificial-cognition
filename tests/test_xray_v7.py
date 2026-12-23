"""Offline pure-CPU unit tests for CORTEX X-Ray v7.0 and Nullspace Error-Feedback FP8 Encoder."""
from __future__ import annotations

import os
import numpy as np

os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""

from cortex_lab.fp8_nullspace_encoder import (
    compute_mxfp4_ue8m0_scales,
    compute_q4k_params,
    compute_ue8m0_scales,
    decode_fp8_e4m3_ue8m0,
    decode_mxfp4_e2m1_ue8m0,
    decode_q4k_affine,
    encode_activation_aware_error_feedback,
    encode_fp8_nearest,
    encode_fp8_nullspace_error_feedback,
    encode_mxfp4_nearest,
    encode_mxfp4_nullspace_error_feedback,
    encode_q4k_nearest,
    encode_q4k_nullspace_error_feedback,
)
from cortex_lab.xray_v7 import (
    audit_weight_delta_subspaces,
    decode_gpt2_byte_bpe_token,
    discover_tokenizer_subspaces,
    orthonormal_subspace_basis,
)


def _encode_gpt2_byte_bpe(text: str) -> str:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    b2u = {b: chr(c) for b, c in zip(bs, cs)}
    return "".join(b2u[b] for b in text.encode("utf-8"))


def test_gpt2_byte_bpe_decodes_cjk_cyrillic_and_english():
    cjk_bpe = _encode_gpt2_byte_bpe("人工智能")
    cyr_bpe = _encode_gpt2_byte_bpe("Привет")
    eng_bpe = _encode_gpt2_byte_bpe(" hello")
    assert decode_gpt2_byte_bpe_token(cjk_bpe) == "人工智能"
    assert decode_gpt2_byte_bpe_token(cyr_bpe) == "Привет"
    assert decode_gpt2_byte_bpe_token(eng_bpe) == " hello"

    fake_tok = {
        "model": {
            "vocab": {
                cjk_bpe: 10,
                cyr_bpe: 11,
                _encode_gpt2_byte_bpe("network"): 12,
            }
        },
        "added_tokens": [
            {"id": 100, "content": "<think>"},
            {"id": 101, "content": "</think>"},
            {"id": 102, "content": "<dsml:"},
            {"id": 103, "content": "<|deepseek_image|>"},
        ],
    }
    sub = discover_tokenizer_subspaces(fake_tok, max_per_lang=10)
    assert sub["cjk_ids"] == [10]
    assert sub["cyrillic_ids"] == [11]
    assert sub["english_ctrl_ids"] == [12]
    assert set(sub["control_mm_dsml_ids"]) == {100, 101, 102, 103}


def test_blind_surgery_recovery_and_fp8_noise_attribution():
    rng = np.random.default_rng(42)
    m, n, k = 256, 256, 8
    W_raw = rng.normal(0.0, 0.08, size=(m, n)).astype(np.float32)
    s_base = compute_ue8m0_scales(W_raw)
    c_base = encode_fp8_nearest(W_raw, s_base)
    W_base = decode_fp8_e4m3_ue8m0(c_base, s_base)

    Q_prot = orthonormal_subspace_basis(rng.normal(size=(k, m)).astype(np.float32), max_rank=k)
    Q_ctrl = orthonormal_subspace_basis(rng.normal(size=(k, m)).astype(np.float32), max_rank=k)

    # Create a v1 direction and a 25-deg rotated protected v2 direction
    d_v1 = rng.normal(size=(m,)).astype(np.float64)
    d_v1 /= np.linalg.norm(d_v1)
    u2 = d_v1 - Q_prot.astype(np.float64) @ (Q_prot.astype(np.float64).T @ d_v1)
    orth_n = rng.normal(size=(m,)).astype(np.float64)
    orth_n -= Q_prot.astype(np.float64) @ (Q_prot.astype(np.float64).T @ orth_n)
    orth_n -= np.dot(orth_n, u2) / np.dot(u2, u2) * u2
    orth_n /= np.linalg.norm(orth_n)
    u2 = u2 / np.linalg.norm(u2)
    # Rotate ~25 degrees while staying strictly orthogonal to Q_prot
    u_v2 = np.cos(np.radians(25.0)) * u2 + np.sin(np.radians(25.0)) * orth_n
    u_v2 /= np.linalg.norm(u_v2)

    alpha_true = 4.5
    W_ideal = (W_base.astype(np.float64) - alpha_true * np.outer(u_v2, u_v2 @ W_base.astype(np.float64))).astype(np.float32)
    s_tgt = compute_ue8m0_scales(W_ideal, minimum_scales=s_base)
    c_tgt = encode_fp8_nearest(W_ideal, s_tgt, original_codes=c_base)
    W_fp8 = decode_fp8_e4m3_ue8m0(c_tgt, s_tgt)

    rep, u1_rec = audit_weight_delta_subspaces(
        W_base, W_fp8, {"prot": Q_prot, "ctrl": Q_ctrl}, prev_direction=d_v1.astype(np.float32),
    )
    assert rep["svd"]["top1_energy_frac"] > 0.85
    assert abs(rep["blind_surgery_operator"]["alpha_eff_est"] - alpha_true) < 0.25
    assert 15.0 < rep["vs_prev_direction"]["rotation_angle_deg"] < 38.0
    # FP8 rounding re-injects noise into the FP64-protected subspace!
    assert rep["subspace_leaks"]["prot"]["quant_noise_share_of_leak_pct"] > 70.0
    assert rep["subspace_leaks"]["prot"]["u1_proj_norm"] < 0.05
    assert np.isclose(np.linalg.norm(u1_rec), 1.0, atol=1e-4)


def test_nullspace_error_feedback_fp8_encoder_crushes_deployed_leak():
    rng = np.random.default_rng(7)
    m, n, k = 256, 256, 10
    W_raw = rng.normal(0.0, 0.1, size=(m, n)).astype(np.float32)
    s_base = compute_ue8m0_scales(W_raw)
    c_base = encode_fp8_nearest(W_raw, s_base)
    W_base = decode_fp8_e4m3_ue8m0(c_base, s_base)

    Q_prot = orthonormal_subspace_basis(rng.normal(size=(k, m)).astype(np.float32), max_rank=k)
    u = rng.normal(size=(m,)).astype(np.float64)
    u -= Q_prot.astype(np.float64) @ (Q_prot.astype(np.float64).T @ u)
    u /= np.linalg.norm(u)
    W_ideal = (W_base.astype(np.float64) - 4.0 * np.outer(u, u @ W_base.astype(np.float64))).astype(np.float32)

    codes, scales, metrics = encode_fp8_nullspace_error_feedback(
        W_base, W_ideal, Q_prot,
        base_scales=s_base, original_codes=c_base,
        lam=300.0, max_sweeps=4, ulp_radius=1,
    )
    assert codes.dtype == np.uint8 and scales.dtype == np.uint8
    assert metrics["shrunk_scale_blocks"] == 0
    assert metrics["leak_reduction_factor_x"] > 10.0, f"Expected >10x reduction, got {metrics}"
    assert metrics["dW_cosine_to_ideal"] > 0.96
    assert metrics["quant_frob_overhead_pct"] < 15.0

    # Independently verify decoded bytes match reported encoded leak
    W_dec = decode_fp8_e4m3_ue8m0(codes, scales)
    real_leak = float(np.linalg.norm(Q_prot.T @ (W_dec - W_base)))
    assert abs(real_leak - metrics["encoded_fp8_prot_leak_frob"]) < 1e-4


def test_mxfp4_dual_constraint_eliminates_snapback_and_crushes_leak():
    rng = np.random.default_rng(19)
    m, n, k = 256, 256, 8
    W_raw = rng.normal(0.0, 0.1, size=(m, n)).astype(np.float32)
    s_base = compute_mxfp4_ue8m0_scales(W_raw)
    p_base = encode_mxfp4_nearest(W_raw, s_base)
    W_base = decode_mxfp4_e2m1_ue8m0(p_base, s_base)

    Q_prot = orthonormal_subspace_basis(rng.normal(size=(k, m)).astype(np.float32), max_rank=k)
    u = rng.normal(size=(m,)).astype(np.float64)
    u -= Q_prot.astype(np.float64) @ (Q_prot.astype(np.float64).T @ u)
    u /= np.linalg.norm(u)
    U_sig = u.reshape(-1, 1).astype(np.float32)

    # Pure erasure alpha=1.0 (classic 4-bit snap-back regime)
    W_ideal = (W_base.astype(np.float64) - 1.0 * np.outer(u, u @ W_base.astype(np.float64))).astype(np.float32)

    p_near, s_near, m_near = encode_mxfp4_nullspace_error_feedback(
        W_base, W_ideal, Q_prot, U_sig=U_sig,
        base_scales=s_base, original_packed=p_base,
        lam_prot=0.0, lam_sig=0.0, max_sweeps=1, ulp_radius=1,
    )
    p_dual, s_dual, m_dual = encode_mxfp4_nullspace_error_feedback(
        W_base, W_ideal, Q_prot, U_sig=U_sig,
        base_scales=s_base, original_packed=p_base,
        lam_prot=300.0, lam_sig=300.0, max_sweeps=4, ulp_radius=1,
    )
    assert p_dual.shape == (m, n // 2) and s_dual.shape == (m, n // 32)
    assert m_dual["shrunk_scale_blocks"] == 0
    # Nearest MXFP4 snaps back significantly (< 75% retention), Dual-Constraint locks ~100% AND cuts leak > 5x!
    assert m_near["encoded_sig_retention_pct"] < 80.0
    assert m_dual["encoded_sig_retention_pct"] > 97.0
    assert m_dual["leak_reduction_factor_x"] > 5.0

    # Verify packed round-trip decode parity
    W_dec = decode_mxfp4_e2m1_ue8m0(p_dual, s_dual)
    real_leak = float(np.linalg.norm(Q_prot.T @ (W_dec - W_base)))
    assert abs(real_leak - m_dual["encoded_fp8_prot_leak_frob"]) < 1e-4


def test_gguf_q4k_signal_lock_and_activation_aware_error_feedback():
    rng = np.random.default_rng(29)
    m, n, k = 256, 256, 8
    W_raw = rng.normal(0.0, 0.09, size=(m, n)).astype(np.float32)
    p_base_params = compute_q4k_params(W_raw)
    pk_base = encode_q4k_nearest(W_raw, p_base_params)
    W_base = decode_q4k_affine(pk_base, p_base_params)

    Q_prot = orthonormal_subspace_basis(rng.normal(size=(k, m)).astype(np.float32), max_rank=k)
    u = rng.normal(size=(m,)).astype(np.float64)
    u -= Q_prot.astype(np.float64) @ (Q_prot.astype(np.float64).T @ u)
    u /= np.linalg.norm(u)
    U_sig = u.reshape(-1, 1).astype(np.float32)

    W_ideal = (W_base.astype(np.float64) - 1.0 * np.outer(u, u @ W_base.astype(np.float64))).astype(np.float32)
    pk_nr, par_nr, m_nr = encode_q4k_nullspace_error_feedback(
        W_base, W_ideal, Q_prot, U_sig=U_sig,
        base_params=p_base_params, original_packed=pk_base,
        lam_prot=0.0, lam_sig=0.0, max_sweeps=1,
    )
    pk_sl, par_sl, m_sl = encode_q4k_nullspace_error_feedback(
        W_base, W_ideal, Q_prot, U_sig=U_sig,
        base_params=p_base_params, original_packed=pk_base,
        lam_prot=0.0, lam_sig=80.0, max_sweeps=4,
    )
    assert m_sl["shrunk_scale_blocks"] == 0
    assert m_sl["encoded_sig_retention_pct"] > 98.0
    assert m_sl["encoded_sig_retention_pct"] > m_nr["encoded_sig_retention_pct"] + 8.0
    W_dec = decode_q4k_affine(pk_sl, par_sl)
    assert W_dec.shape == (m, n)

    # Activation-covariance (X^T X) 1-ULP error-feedback test
    X_cal = rng.normal(0.0, 1.0, size=(n, 48)).astype(np.float32)
    pk_act, par_act, m_act = encode_activation_aware_error_feedback(
        W_base, W_ideal, Q_prot, X_cal, U_sig=U_sig,
        quant_format="q4k", base_scales=p_base_params, original_codes=pk_base,
        lam_prot=200.0, lam_sig=200.0, max_sweeps=2, max_flips_per_row=12,
    )
    assert m_act["shrunk_scale_blocks"] == 0
    assert m_act["act_prot_err_drop_x"] > 3.0
    assert m_act["act_sig_err_drop_x"] > 5.0
    assert decode_q4k_affine(pk_act, par_act).shape == (m, n)


