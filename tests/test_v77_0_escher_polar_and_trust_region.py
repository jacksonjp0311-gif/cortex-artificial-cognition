"""
CORTEX v77.0 Unit & Mathematical Verification Tests:
O(1) Escher-Twisted Polar Codec (E4P / E3P), 2D Sub-ULP Lattice Absorber,
and Gram-Trace Frobenius Trust-Region + Shingle Habituation Law.

Strictly 0.0 MB GPU VRAM. Strictly zero AI dashes.
"""
from __future__ import annotations

import math
import numpy as np

from cortex_lab.escher_polar_codec import (
    PHI_INV,
    absorb_subulp_escher_2d,
    build_escher_polar_spec,
    build_hadamard_matrix,
    clamp_lora_trust_region,
    decode_escher_polar,
    encode_escher_polar_o1,
    length_invariant_ttt_lr,
    lora_gram_frobenius_norm,
    quantize_matrix_escher_hadamard,
    run_escher_bench,
    shingle_habituation_novelty,
)


def test_o1_escher_encoder_matches_exhaustive_search_and_beats_nf4() -> None:
    rng = np.random.default_rng(101)
    X = rng.standard_normal((15000, 2)).astype(np.float32)

    e4p = build_escher_polar_spec(4.0, twist="auto")
    assert e4p.n_states == 256
    assert e4p.lut_bytes == 2048  # 256 * 2 * 4 bytes (fits inside L1 cache!)

    codes_o1 = encode_escher_polar_o1(X, e4p, window=2)
    Q_o1 = decode_escher_polar(codes_o1, e4p)
    mse_o1 = float(np.mean((X - Q_o1) ** 2))
    sqnr_o1 = 10.0 * math.log10(float(np.mean(X ** 2)) / mse_o1)

    # Exhaustive O(256) search on same X
    C = e4p.codebook
    c_n2 = np.sum(C ** 2, axis=1)[None, :]
    d2 = np.sum(X ** 2, axis=1, keepdims=True) + c_n2 - 2.0 * (X @ C.T)
    Q_ex = C[np.argmin(d2, axis=1)]
    mse_ex = float(np.mean((X - Q_ex) ** 2))
    sqnr_ex = 10.0 * math.log10(float(np.mean(X ** 2)) / mse_ex)

    assert abs(sqnr_ex - sqnr_o1) < 0.002, f"O(1) gap too large: {sqnr_ex - sqnr_o1}"
    assert sqnr_o1 > 20.45, f"E4P SQNR must beat 1D NF4 (~20.07 dB), got {sqnr_o1}"

    # Verify twist gain over untwisted 16x16 polar
    e4p_u = build_escher_polar_spec(4.0, twist=0.0, refit=False)
    Q_u = decode_escher_polar(encode_escher_polar_o1(X, e4p_u), e4p_u)
    sqnr_u = 10.0 * math.log10(float(np.mean(X ** 2)) / float(np.mean((X - Q_u) ** 2)))
    assert sqnr_o1 - sqnr_u > 2.0, f"Expected >2.0 dB Escher-twist gain, got {sqnr_o1 - sqnr_u}"


def test_e3p_golden_beats_untwisted_polar_and_cuts_rope_dot_error() -> None:
    rng = np.random.default_rng(202)
    e3p = build_escher_polar_spec(3.0, twist="auto")
    e3p_u = build_escher_polar_spec(3.0, twist=0.0, refit=False)
    assert abs(e3p.twist - PHI_INV) < 1e-6

    Q_vec = rng.standard_normal((250, 64, 2)).astype(np.float32)
    K_vec = rng.standard_normal((250, 64, 2)).astype(np.float32)
    true_dots = np.sum(Q_vec * K_vec, axis=(1, 2)) / math.sqrt(128.0)

    kf = K_vec.reshape(-1, 2)
    K_e3 = decode_escher_polar(encode_escher_polar_o1(kf, e3p), e3p).reshape(K_vec.shape)
    K_u3 = decode_escher_polar(encode_escher_polar_o1(kf, e3p_u), e3p_u).reshape(K_vec.shape)

    rmse_e3 = float(np.sqrt(np.mean((true_dots - np.sum(Q_vec * K_e3, axis=(1, 2)) / math.sqrt(128.0)) ** 2)))
    rmse_u3 = float(np.sqrt(np.mean((true_dots - np.sum(Q_vec * K_u3, axis=(1, 2)) / math.sqrt(128.0)) ** 2)))
    assert rmse_e3 < 0.82 * rmse_u3, f"E3P golden should slash RoPE RMSE >18% vs untwisted: {rmse_e3} vs {rmse_u3}"


def test_hadamard_roundtrip_and_subulp_absorption_zero_shrunk_scales() -> None:
    rng = np.random.default_rng(303)
    H = build_hadamard_matrix(64)
    assert np.allclose(H @ H.T, np.eye(64), atol=1e-5)

    W = rng.standard_normal((128, 128)).astype(np.float32)
    e4p = build_escher_polar_spec(4.0, twist="auto")
    pack = quantize_matrix_escher_hadamard(W, e4p, group_size=64)
    assert pack["sqnr_db"] > 20.0

    U, _ = np.linalg.qr(rng.standard_normal((128, 4)))
    V, _ = np.linalg.qr(rng.standard_normal((128, 4)))
    dW = (U @ V.T)
    dW = dW * (0.15 / float(np.linalg.norm(dW, "fro")))

    res = absorb_subulp_escher_2d(pack["codes"], pack["scales_fp16"], e4p, U, V, dW, group_size=64)
    assert res["scales_shrunk"] == 0
    assert res["subspace_retention_pct"] >= 99.0
    assert 0.0 < res["flip_pct"] < 8.0


def test_exact_gram_frobenius_trust_region_and_shingle_habituation() -> None:
    rng = np.random.default_rng(404)
    A = rng.standard_normal((8, 256)).astype(np.float32)
    B = rng.standard_normal((512, 8)).astype(np.float32)
    scale = 2.0
    exact_mat_norm = float(np.linalg.norm(scale * (B.astype(np.float64) @ A.astype(np.float64)), "fro"))
    gram_norm = lora_gram_frobenius_norm(A, B, scale=scale)
    assert abs(exact_mat_norm - gram_norm) / max(exact_mat_norm, 1e-12) < 1e-6

    Ac, Bc, clamped, new_norm = clamp_lora_trust_region(A, B, scale=scale, max_norm=0.15)
    assert clamped is True
    assert abs(new_norm - 0.15) < 1e-6
    assert abs(lora_gram_frobenius_norm(Ac, Bc, scale=scale) - 0.15) < 1e-5

    assert abs(length_invariant_ttt_lr(3e-3, 16, ref_chunks=4.0) - 7.5e-4) < 1e-9
    seen: set[int] = set()
    toks = list(range(100))
    nov1 = shingle_habituation_novelty(toks, seen)
    nov2 = shingle_habituation_novelty(toks, seen)
    assert nov1 == 1.0
    assert nov2 == 0.0


def test_cli_escher_bench_smoke() -> None:
    rec = run_escher_bench(seed=7, n_pairs=4000)
    assert rec["ok"] is True
    assert rec["gpu_vram_mb"] == 0.0
    assert rec["sqnr_4bit_e4p_db"] > rec["sqnr_4bit_untwisted_polar_db"] + 1.8
    assert rec["sqnr_3bit_e3p_golden_db"] > rec["sqnr_3bit_untwisted_polar_db"] + 2.0
    assert rec["subulp_trust_region_absorption"]["subspace_retention_pct"] >= 99.0
