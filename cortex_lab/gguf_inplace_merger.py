"""
CORTEX In-Place Binary GGUF LoRA Merger (`cortex_lab/gguf_inplace_merger.py`)
=============================================================================
Zero-16-bit-master, byte-exact, streaming in-place LoRA merger for real binary
`.gguf` files (single-file AND multi-shard `*-00001-of-0000N.gguf`) powered by
CORTEX Paper XIV (v71.3): Zero-Drift Frozen-Scale Stochastic Rounding + Optional
Stay-Regularized 1-ULP Subspace Polish.

Supported GGML tensor types (byte-exact roundtrip, 0 shrunk scales):
  - K-Quants : Q4_K (type 12), Q5_K (type 13), Q6_K (type 14)
  - Legacy   : Q4_0 (type 2), Q8_0 (type 8)
  - FP4      : MXFP4 (type 39, UE8M0 + E2M1)
  - Float    : F32 (type 0), F16 (type 1), BF16 (type 30)

Supported merge modes (`--mode`):
  - `sr-stay`   (default): Frozen-Scale Stochastic Rounding + StayPolish (best single-seed stability)
  - `sr`                 : Pure O(m*n) Frozen-Scale Stochastic Rounding (fastest, 70B-ready)
  - `sr-hb`              : Headroom-Bounded Step-Size-Weighted (h_b, beta=0.5, clip=[0.5,4.0]) SR (breaks SR Frobenius floor)
  - `sr-frob`            : Frozen-Scale SR + Frobenius-Anchored 1-ULP Polish (lowest general KL)
  - `bilat-auto`         : Scale-Invariant H_b^{1/2} Joint Bilateral 1-ULP (v74.0 unified, 0 RNG, 0 deadzone)
  - `bilateral`          : Deterministic Joint Bilateral 1-ULP Curvature-Lattice Absorption (fixed lam)
  - `cube-sr`            : Balanced Martingale Cube-Lattice SR (Deville-Tille, 0 bias, pathwise V_hw balance)
  - `det-1ulp`           : Deterministic 1-ULP Subspace Absorber (zero RNG)
  - `nearest`            : Standard in-place nearest rounding (ablation baseline)

Scale-preservation credits (`v72.1`):
  - `mse_opt` preserve-or-grow scale gating and signed-zero (`+0.0` vs `-0.0`) tie-break
    preservation on MXFP4 adapted with explicit credit from Blackfrost AI's `Ablagent v0.2.0`
    (`src/ablagent/codecs.py`, Apache-2.0).

Pure CPU NumPy + stdlib (0.0 MB GPU VRAM), constant single-tensor streaming RAM,
0 AI dashes, MIT license.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np

from cortex_lab.fp8_nullspace_encoder import (
    E2M1_CODEBOOK,
    _MX_SORTED_VALUES,
    _MX_UNIQUE_CODES,
    _nearest_and_neighbor_indices,
)
from cortex_lab.gguf_xray import (
    GGUFIndex,
    GGUFTensorInfo,
    _unpack_k4_scales_mins,
    dequantize_ggml_blocks,
    ggml_type_info,
    hf_to_gguf_name,
    open_gguf_index,
)
from cortex_lab.lattice_absorber import (
    exact_f64_sparse_1ulp_sweep,
    exact_thin_svd_lora,
    fast_svd_top_k,
    sr_stay_polish_sweep,
)

SUPPORTED_MERGE_TYPES: set[int] = {0, 1, 2, 8, 12, 13, 14, 30, 39}

# Architectures whose llama.cpp GGUF converter permutes attn_q/attn_k rows for NORM RoPE
_LLAMA_ROPE_PERMUTE_ARCHS: set[str] = {
    "llama",
    "mistral",
    "baichuan",
    "internlm2",
    "minicpm",
    "deepseek",
    "deepseek2",
}


# ---------------------------------------------------------------------------
# Bit-Exact GGML Block Packing & Scale Helpers
# ---------------------------------------------------------------------------

def _pack_k4_scales_mins(sc_u8: np.ndarray, mn_u8: np.ndarray) -> np.ndarray:
    """Bit-exact inverse of `_unpack_k4_scales_mins` (`[N, 8]` uint8 0..63 -> `[N, 12]` uint8)."""
    sc = (sc_u8.astype(np.uint8) & 63)
    mn = (mn_u8.astype(np.uint8) & 63)
    out = np.empty((sc.shape[0], 12), dtype=np.uint8)
    out[:, 0:4] = sc[:, 0:4] | ((sc[:, 4:8] >> 4) << 6)
    out[:, 4:8] = mn[:, 0:4] | ((mn[:, 4:8] >> 4) << 6)
    out[:, 8:12] = (sc[:, 4:8] & 0x0F) | ((mn[:, 4:8] & 0x0F) << 4)
    return out


def _float32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    u32 = np.ascontiguousarray(arr, dtype="<f4").view("<u4")
    # Round-to-nearest-even to BF16
    lsb = (u32 >> 16) & 1
    rounded = u32 + np.uint32(0x7FFF) + lsb
    u16 = (rounded >> 16).astype("<u2")
    return u16.tobytes()


def _recompute_k4_overflow_headers(
    target_blocks: np.ndarray,
    orig_hdr: np.ndarray,
    max_q: int,
    *,
    mse_opt: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """
    Preserve `orig_hdr` (`[N, 16]` uint8: d(2) + dmin(2) + scales(12)) bit-for-bit on every
    non-overflowing 256-weight super-block. Recompute ONLY strictly overflowing super-blocks
    with `d_eff_new >= d_eff_old` (0 shrunk scales!). Uses `mse_opt` sub-block gating
    (credited to Blackfrost-AI/Ablagent `codecs.py`) to block spurious +1 scale bumps.
    Returns `(new_hdr [N,16], d_eff [N,8], m_eff [N,8], shrunk, grown)`.
    """
    n_blocks = target_blocks.shape[0]
    d_old = orig_hdr[:, 0:2].copy().view("<f2").astype(np.float32)       # [N, 1]
    dmin_old = orig_hdr[:, 2:4].copy().view("<f2").astype(np.float32)    # [N, 1]
    sc_old, mn_old = _unpack_k4_scales_mins(orig_hdr[:, 4:16])           # [N, 8]
    d_eff_old = d_old * sc_old                                           # [N, 8]
    m_eff_old = dmin_old * mn_old                                        # [N, 8]

    sub = target_blocks.reshape(n_blocks, 8, 32)
    bmin = sub.min(axis=-1)
    bmax = sub.max(axis=-1)
    lo_ok = bmin >= (-m_eff_old - np.float32(0.5) * d_eff_old - np.float32(1e-7))
    hi_ok = bmax <= (np.float32(max_q + 0.5) * d_eff_old - m_eff_old + np.float32(1e-7))
    ov = np.any(~(lo_ok & hi_ok), axis=-1)  # [N]

    if not np.any(ov):
        return orig_hdr.copy(), d_eff_old, m_eff_old, 0, 0

    ov_idx = np.flatnonzero(ov)
    sub_ov = sub[ov_idx]
    bmin_ov = np.minimum(sub_ov.min(axis=-1), np.float32(0.0))
    bmax_ov = np.maximum(sub_ov.max(axis=-1), np.float32(0.0))
    # Only touch sub-blocks inside overflowing super-blocks that actually overflow!
    sub_ov_mask = ~(lo_ok[ov_idx] & hi_ok[ov_idx])  # [K, 8]
    raw_d_req = np.maximum((bmax_ov - bmin_ov) / np.float32(max_q), d_eff_old[ov_idx])
    raw_m_req = -bmin_ov

    # Fast path: keep existing (d_old, dmin_old) super-block scales when sc_needed <= 63 & mn_needed <= 63!
    d_old_k = np.maximum(d_old[ov_idx], np.float32(1e-12))
    dm_old_k = np.maximum(dmin_old[ov_idx], np.float32(1e-12))
    sc_need = np.ceil(raw_d_req / d_old_k)
    mn_need = np.ceil(raw_m_req / dm_old_k)
    fits_old_sup = (
        np.all(np.where(sub_ov_mask, sc_need <= 63.0, True), axis=-1)
        & np.all(np.where(sub_ov_mask, mn_need <= 63.0, True), axis=-1)
        & (d_old[ov_idx, 0] > np.float32(1e-12))
        & (dmin_old[ov_idx, 0] > np.float32(1e-12))
    )

    new_hdr = orig_hdr.copy()
    d_eff_new = d_eff_old.copy()
    m_eff_new = m_eff_old.copy()

    # Path A: Local sub-block-only bump (preserves the other 7 sub-blocks bit-for-bit!)
    if np.any(fits_old_sup):
        loc_k = np.flatnonzero(fits_old_sup)
        loc_blk = ov_idx[loc_k]
        m_loc = sub_ov_mask[loc_k]
        sc_u = sc_old[loc_blk].astype(np.uint8).copy()
        mn_u = mn_old[loc_blk].astype(np.uint8).copy()
        sc_cand = np.clip(sc_need[loc_k], 0.0, 63.0).astype(np.uint8)
        mn_cand = np.clip(mn_need[loc_k], 0.0, 63.0).astype(np.uint8)
        sc_prop = np.where(m_loc, np.maximum(sc_u, sc_cand), sc_u)
        mn_prop = np.where(m_loc, np.maximum(mn_u, mn_cand), mn_u)
        if mse_opt:
            # Credit: Blackfrost-AI/Ablagent `mse_opt` gate: skip spurious +1 bumps when clipping has lower MSE.
            small_bump = m_loc & (
                (sc_prop.astype(np.int32) - sc_u.astype(np.int32) <= 1)
                & (mn_prop.astype(np.int32) - mn_u.astype(np.int32) <= 1)
            )
            if np.any(small_bump):
                bi, si = np.nonzero(small_bump)
                w32 = sub[loc_blk[bi], si].astype(np.float64)
                d0 = d_old[loc_blk[bi], 0:1].astype(np.float64) * sc_u[bi, si][:, None].astype(np.float64)
                m0 = dmin_old[loc_blk[bi], 0:1].astype(np.float64) * mn_u[bi, si][:, None].astype(np.float64)
                d1 = d_old[loc_blk[bi], 0:1].astype(np.float64) * sc_prop[bi, si][:, None].astype(np.float64)
                m1 = dmin_old[loc_blk[bi], 0:1].astype(np.float64) * mn_prop[bi, si][:, None].astype(np.float64)
                q0 = np.clip(np.rint((w32 + m0) / np.maximum(d0, 1e-30)), 0.0, float(max_q))
                q1 = np.clip(np.rint((w32 + m1) / np.maximum(d1, 1e-30)), 0.0, float(max_q))
                mse0 = np.sum((w32 - (q0 * d0 - m0)) ** 2, axis=1)
                mse1 = np.sum((w32 - (q1 * d1 - m1)) ** 2, axis=1)
                keep0 = mse0 <= mse1
                sc_prop[bi[keep0], si[keep0]] = sc_u[bi[keep0], si[keep0]]
                mn_prop[bi[keep0], si[keep0]] = mn_u[bi[keep0], si[keep0]]
        new_hdr[loc_blk, 4:16] = _pack_k4_scales_mins(sc_prop, mn_prop)
        d_eff_new[loc_blk] = d_old[loc_blk] * sc_prop.astype(np.float32)
        m_eff_new[loc_blk] = dmin_old[loc_blk] * mn_prop.astype(np.float32)

    # Path B: Full super-block recompute ONLY if sc_needed > 63 or mn_needed > 63
    if np.any(~fits_old_sup):
        ful_k = np.flatnonzero(~fits_old_sup)
        ful_blk = ov_idx[ful_k]
        raw_d = raw_d_req[ful_k]
        raw_m = raw_m_req[ful_k]
        max_d = np.maximum(raw_d.max(axis=-1, keepdims=True), np.float32(1e-30))
        max_m = np.maximum(raw_m.max(axis=-1, keepdims=True), np.float32(1e-30))
        d_sup = (max_d / np.float32(63.0)).astype("<f2")
        d_sup = np.where((d_sup.astype(np.float32) * np.float32(63.0)) < (max_d - np.float32(1e-12)), np.nextafter(d_sup, np.float16(np.inf)), d_sup)
        dm_sup = (max_m / np.float32(63.0)).astype("<f2")
        d_f32 = np.maximum(d_sup.astype(np.float32), np.float32(1e-12))
        dm_f32 = np.maximum(dm_sup.astype(np.float32), np.float32(1e-12))
        sc_6b = np.clip(np.ceil(raw_d / d_f32), 0.0, 63.0).astype(np.uint8)
        mn_6b = np.clip(np.round(raw_m / dm_f32), 0.0, 63.0).astype(np.uint8)
        d_eff_ov = d_f32 * sc_6b.astype(np.float32)
        under = d_eff_ov < (d_eff_old[ful_blk] - np.float32(1e-12))
        if np.any(under):
            sc_6b = np.where(under, np.clip(sc_6b.astype(np.int32) + 1, 0, 63).astype(np.uint8), sc_6b)
            d_eff_ov = d_f32 * sc_6b.astype(np.float32)
        m_eff_ov = dm_f32 * mn_6b.astype(np.float32)
        new_hdr[ful_blk, 0:2] = d_sup.view(np.uint8).reshape(-1, 2)
        new_hdr[ful_blk, 2:4] = dm_sup.view(np.uint8).reshape(-1, 2)
        new_hdr[ful_blk, 4:16] = _pack_k4_scales_mins(sc_6b, mn_6b)
        d_eff_new[ful_blk] = d_eff_ov
        m_eff_new[ful_blk] = m_eff_ov

    shrunk = int((d_eff_new < (d_eff_old - np.float32(1e-7))).sum())
    grown = int((d_eff_new > (d_eff_old + np.float32(1e-7))).sum())
    return new_hdr, d_eff_new, m_eff_new, shrunk, grown


def _recompute_q6k_overflow_headers(
    target_blocks: np.ndarray,
    orig_scales_d: np.ndarray,
    *,
    mse_opt: bool = True,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """
    Preserve `orig_scales_d` (`[N, 18]` uint8: scales(i8,16) + d(f16,2)) bit-for-bit on every
    non-overflowing 256-weight Q6_K super-block. Returns `(new_sd [N,18], d_sub [N,16], shrunk, grown)`.
    """
    n_blocks = target_blocks.shape[0]
    sc_old = orig_scales_d[:, 0:16].view(np.int8).astype(np.float32)       # [N, 16]
    d_old = orig_scales_d[:, 16:18].copy().view("<f2").astype(np.float32)  # [N, 1]
    d_sub_old = d_old * sc_old                                             # [N, 16]

    sub = target_blocks.reshape(n_blocks, 16, 16)
    # Exact representable Q6_K integer coordinate q_u = (w / d_sub) + 32 in [0 .. 63]
    # Half-ULP safe interval: q_u in [-0.5, 63.5] (handles both positive & negative d_sub AND q=-32!)
    zero_d = np.abs(d_sub_old) < np.float32(1e-30)
    safe_d = np.where(zero_d, np.float32(1.0), d_sub_old)[:, :, None]
    q_u = (sub / safe_d) + np.float32(32.0)
    ok_nz = (q_u >= np.float32(-0.5 - 1e-5)) & (q_u <= np.float32(63.5 + 1e-5))
    ok_z = np.abs(sub) <= np.float32(1e-7)
    sub_ok = np.where(zero_d[:, :, None], ok_z, ok_nz)
    ov = np.any(~sub_ok, axis=(1, 2))
    if not np.any(ov):
        return orig_scales_d.copy(), d_sub_old, 0, 0

    ov_idx = np.flatnonzero(ov)
    sub_ov_mask = np.any(~sub_ok[ov_idx], axis=-1)  # [K, 16]
    amax_ov = np.abs(sub[ov_idx]).max(axis=-1)
    raw_d_abs = np.maximum(amax_ov / np.float32(31.0), np.abs(d_sub_old[ov_idx]))

    # Fast local path: bump ONLY the single overflowing sub-block's int8 scale if <= 127 (0 drift on other 15 sub-blocks!)
    d_old_k = np.maximum(np.abs(d_old[ov_idx]), np.float32(1e-12))
    sc_need = np.ceil(raw_d_abs / d_old_k)
    fits_old_sup = np.all(np.where(sub_ov_mask, sc_need <= 127.0, True), axis=-1) & (np.abs(d_old[ov_idx, 0]) > np.float32(1e-12))

    new_sd = orig_scales_d.copy()
    d_sub_new = d_sub_old.copy()

    if np.any(fits_old_sup):
        loc_k = np.flatnonzero(fits_old_sup)
        loc_blk = ov_idx[loc_k]
        m_loc = sub_ov_mask[loc_k]
        sc_cur = sc_old[loc_blk].astype(np.int16).copy()
        sgn = np.where(sc_cur < 0, -1, 1).astype(np.int16)
        mag_cand = np.clip(sc_need[loc_k], 1.0, 127.0).astype(np.int16)
        sc_prop = np.where(m_loc, np.clip(sgn * np.maximum(np.abs(sc_cur), mag_cand), -127, 127), sc_cur)
        if mse_opt:
            small_bump = m_loc & ((np.abs(sc_prop) - np.abs(sc_cur)) == 1) & (np.abs(sc_cur) > 0)
            if np.any(small_bump):
                bi, si = np.nonzero(small_bump)
                w16 = sub[loc_blk[bi], si].astype(np.float64)
                d0 = d_old[loc_blk[bi], 0:1].astype(np.float64) * sc_cur[bi, si][:, None].astype(np.float64)
                d1 = d_old[loc_blk[bi], 0:1].astype(np.float64) * sc_prop[bi, si][:, None].astype(np.float64)
                q0 = np.clip(np.rint(w16 / np.where(np.abs(d0) < 1e-30, 1.0, d0) + 32.0), 0.0, 63.0) - 32.0
                q1 = np.clip(np.rint(w16 / np.where(np.abs(d1) < 1e-30, 1.0, d1) + 32.0), 0.0, 63.0) - 32.0
                mse0 = np.sum((w16 - q0 * d0) ** 2, axis=1)
                mse1 = np.sum((w16 - q1 * d1) ** 2, axis=1)
                keep0 = mse0 <= mse1
                sc_prop[bi[keep0], si[keep0]] = sc_cur[bi[keep0], si[keep0]]
        sc_new_i8 = sc_prop.astype(np.int8)
        new_sd[loc_blk, 0:16] = sc_new_i8.view(np.uint8)
        d_sub_new[loc_blk] = d_old[loc_blk] * sc_new_i8.astype(np.float32)

    if np.any(~fits_old_sup):
        ful_k = np.flatnonzero(~fits_old_sup)
        ful_blk = ov_idx[ful_k]
        rd_f = raw_d_abs[ful_k]
        max_d = np.maximum(rd_f.max(axis=-1, keepdims=True), np.float32(1e-30))
        d_sup = (max_d / np.float32(127.0)).astype("<f2")
        d_sup = np.where((d_sup.astype(np.float32) * np.float32(127.0)) < (max_d - np.float32(1e-12)), np.nextafter(d_sup, np.float16(np.inf)), d_sup)
        d_f32 = np.maximum(d_sup.astype(np.float32), np.float32(1e-12))
        sc_mag = np.clip(np.ceil(rd_f / d_f32), 0.0, 127.0).astype(np.int16)
        d_abs_ov = d_f32 * sc_mag.astype(np.float32)
        under = d_abs_ov < (np.abs(d_sub_old[ful_blk]) - np.float32(1e-12))
        if np.any(under):
            sc_mag = np.where(under, np.clip(sc_mag + 1, 0, 127), sc_mag)
        sgn = np.where(sc_old[ful_blk] < 0, -1, 1).astype(np.int16)
        sc_i8 = np.clip(sgn * sc_mag, -127, 127).astype(np.int8)
        new_sd[ful_blk, 0:16] = sc_i8.view(np.uint8)
        new_sd[ful_blk, 16:18] = d_sup.view(np.uint8).reshape(-1, 2)
        d_sub_new[ful_blk] = d_f32 * sc_i8.astype(np.float32)

    shrunk = int((np.abs(d_sub_new) < (np.abs(d_sub_old) - np.float32(1e-7))).sum())
    grown = int((np.abs(d_sub_new) > (np.abs(d_sub_old) + np.float32(1e-7))).sum())
    return new_sd, d_sub_new, shrunk, grown


# ---------------------------------------------------------------------------
# Unified Affine Integer & MXFP4 Absorption Kernel (All 5 Modes!)
# ---------------------------------------------------------------------------

def _build_weighted_u(
    dW: np.ndarray,
    *,
    lora_B: np.ndarray | None,
    lora_A: np.ndarray | None,
    lora_scale: float,
    rank_r: int | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(U_r, U_w64)` for subspace polish / deterministic 1-ULP."""
    if lora_B is not None and lora_A is not None:
        U_r, s_r, _ = exact_thin_svd_lora(lora_B, lora_A, lora_scale)
    else:
        r_est = int(rank_r) if rank_r is not None else min(16, dW.shape[0], dW.shape[1])
        U_r, s_r = fast_svd_top_k(dW, r_est)
    if s_r.size > 0 and s_r[0] > 1e-12:
        keep = s_r > (1e-4 * s_r[0])
        U_r, s_r = U_r[:, keep], s_r[keep]
    if U_r.shape[1] == 0:
        return U_r, U_r
    w = s_r / max(float(np.mean(s_r)), 1e-12)
    U_w64 = U_r * np.sqrt(w / max(float(np.mean(w)), 1e-12))[None, :]
    return U_r, U_w64


def _hb_weighted_redistribute_delta(
    dW: np.ndarray,
    U_r: np.ndarray,
    sc_exp: np.ndarray,
    beta: float = 0.5,
    blk_cols: int = 32,
    h_clip: tuple[float, float] = (0.5, 4.0),
) -> np.ndarray:
    """
    Headroom-Bounded Step-Size-Weighted (h_b-Anisotropic) Redistribution (CORTEX v73.1):
        d_tilde = W_b^{-1} U (U^T W_b^{-1} U)^{-1} (U^T dW_b),  W_b = diag(clip(|h_i|/h_med, lo, hi)^beta)
    Preserves `U^T d_tilde == U^T dW` while shifting rounding burden off coarse outlier blocks
    onto finer blocks WITHOUT triggering the fine-block dynamic-range overflow surge discovered
    in v73.0 (where unclamped [0.1, 20.0] grew 8.7x more scales).
    """
    rows, cols = dW.shape
    r = U_r.shape[1]
    if r == 0 or beta <= 0.0 or cols % blk_cols != 0:
        return dW
    U64 = U_r.astype(np.float64)
    Ut_dW = U64.T @ dW.astype(np.float64)
    out = np.empty_like(dW, dtype=np.float32)
    n_bc = cols // blk_cols
    lo_c, hi_c = float(h_clip[0]), float(h_clip[1])
    for b in range(n_bc):
        c0 = b * blk_cols
        c1 = c0 + blk_cols
        h_col = np.abs(sc_exp[:, c0]).astype(np.float64)
        nz = h_col > 1e-12
        h_med = max(float(np.median(h_col[nz])) if np.any(nz) else 1e-4, 1e-6)
        h_rel = np.clip(h_col / h_med, lo_c, hi_c)
        inv_w = np.where(nz, h_rel ** (-float(beta)), 0.0)
        Winv_U = U64 * inv_w[:, None]
        G = U64.T @ Winv_U
        G.flat[:: r + 1] += 1e-10
        lam = np.linalg.solve(G, Ut_dW[:, c0:c1])
        out[:, c0:c1] = (Winv_U @ lam).astype(np.float32)
    return out


def _joint_bilateral_1ulp_sweep(
    W_target: np.ndarray,
    idx_init: np.ndarray,
    idx_alt: np.ndarray,
    sc_exp: np.ndarray,
    off_exp: np.ndarray,
    sorted_vals: np.ndarray,
    U_w64: np.ndarray | None,
    V_hw64: np.ndarray | None,
    *,
    lam_u: float = 40.0,
    lam_v: float = 40.0,
    sweeps: int = 4,
    chunk_k: int = 160,
    row_block: int = 64,
) -> np.ndarray:
    """
    BLAS-3 Batched-GEMM Gram-Cached Exact Joint Bilateral 1-ULP Curvature-Lattice Absorber
    (CORTEX v73-v75):
      - Precomputes `R_v[block] @ V^T` via ONE float32 BLAS-3 GEMM per 64 rows (exact because
        `R_v[i]` is completely decoupled across rows `i1 != i2`, cutting wide `down_proj` RAM
        traffic by >100x),
      - Uses O(cols) `argpartition` top-`chunk_k` active-set selection + exact FP64 local
        Gram matrix `G_sub = V_sub @ V_sub.T` for zero-Python-`np.dot` monotonic descent on `J`.
    ~6-8x faster on `1536x8960` `down_proj` while achieving ~30% lower objective energy `J`!
    """
    rows, cols = W_target.shape
    use_u = U_w64 is not None and U_w64.shape[1] > 0 and lam_u > 0.0
    use_v = V_hw64 is not None and V_hw64.shape[1] > 0 and lam_v > 0.0
    if not (use_u or use_v):
        return idx_init
    Wt64 = W_target.astype(np.float64)
    V_init = (sorted_vals[idx_init] * sc_exp - off_exp).astype(np.float64)
    V_alt = (sorted_vals[idx_alt] * sc_exp - off_exp).astype(np.float64)
    D_base = V_alt - V_init
    F_frob = (V_alt - Wt64) ** 2 - (V_init - Wt64) ** 2
    u_n2 = np.sum(U_w64 * U_w64, axis=1) if use_u else np.zeros(rows, dtype=np.float64)
    v_n2 = np.sum(V_hw64 * V_hw64, axis=1) if use_v else np.zeros(cols, dtype=np.float64)
    V64 = np.ascontiguousarray(V_hw64, dtype=np.float64) if use_v else None
    V32T = np.ascontiguousarray(V_hw64.T, dtype=np.float32) if use_v else None
    row_order = np.argsort(-u_n2) if use_u else np.arange(rows, dtype=np.int64)
    state = np.zeros((rows, cols), dtype=bool)
    nz_mask = D_base != 0.0

    for _ in range(max(1, int(sweeps))):
        W_cur = np.where(state, V_alt, V_init)
        E_cur = W_cur - Wt64
        R_u = (U_w64.T @ E_cur) if (use_u and U_w64 is not None) else None
        R_v = (E_cur @ V64) if (use_v and V64 is not None) else None
        flips = 0
        if not use_v or R_v is None or V64 is None or V32T is None:
            for i in row_order:
                nz_i = nz_mask[i]
                if not np.any(nz_i):
                    continue
                sgn = np.where(state[i], -1.0, 1.0)
                d = D_base[i] * sgn
                df = F_frob[i] * sgn
                u_i = U_w64[i]
                base_cost = df + lam_u * (2.0 * d * (u_i @ R_u) + (d * d) * float(u_n2[i]))
                sel = np.flatnonzero((base_cost < -1e-13) & nz_i)
                if sel.size:
                    state[i, sel] = ~state[i, sel]
                    R_u[:, sel] += np.outer(u_i, d[sel])
                    flips += int(sel.size)
            if flips == 0:
                break
            continue

        for b0 in range(0, rows, row_block):
            blk = row_order[b0 : b0 + row_block]
            v_dots_blk = R_v[blk].astype(np.float32) @ V32T
            for bi, i in enumerate(blk):
                nz_i = nz_mask[i]
                if not np.any(nz_i):
                    continue
                sgn = np.where(state[i], -1.0, 1.0)
                d = D_base[i] * sgn
                df = F_frob[i] * sgn
                if use_u and R_u is not None and U_w64 is not None:
                    u_i = U_w64[i]
                    base_cost = df + lam_u * (2.0 * d * (u_i @ R_u) + (d * d) * float(u_n2[i]))
                else:
                    u_i = None
                    base_cost = df

                rv_i = R_v[i]
                v_dot = v_dots_blk[bi].astype(np.float64, copy=False)
                est = base_cost + lam_v * (2.0 * d * v_dot + (d * d) * v_n2)
                cand = np.flatnonzero((est < -1e-13) & nz_i)
                n_c = cand.size
                if n_c == 0:
                    continue
                if n_c > chunk_k:
                    cand = cand[np.argpartition(est[cand], chunk_k)[:chunk_k]]
                cand = cand[np.argsort(est[cand])]
                m = cand.size
                V_sub = V64[cand]
                G_sub = V_sub @ V_sub.T
                d_sub = d[cand]
                bc_sub = base_cost[cand]
                vn2_sub = v_n2[cand]
                dots = V_sub @ rv_i
                picked = []
                for p in range(m):
                    dj = float(d_sub[p])
                    dj_tot = float(bc_sub[p]) + lam_v * (2.0 * dj * float(dots[p]) + (dj * dj) * float(vn2_sub[p]))
                    if dj_tot < -1e-13:
                        picked.append(p)
                        dots += dj * G_sub[p]
                if picked:
                    p_arr = np.asarray(picked, dtype=np.int64)
                    sel = cand[p_arr]
                    d_sel = d_sub[p_arr]
                    state[i, sel] = ~state[i, sel]
                    if use_u and R_u is not None and u_i is not None:
                        R_u[:, sel] += np.outer(u_i, d_sel)
                    R_v[i] = rv_i + (d_sel @ V_sub[p_arr])
                    flips += int(sel.size)
        if flips == 0:
            break
    return np.where(state, idx_alt, idx_init)


def _absorb_affine_integer_grid(
    W_target: np.ndarray,
    dW: np.ndarray,
    sc_exp: np.ndarray,
    off_exp: np.ndarray,
    q_min: int,
    q_max: int,
    *,
    mode: str,
    seed: int,
    lora_B: np.ndarray | None = None,
    lora_A: np.ndarray | None = None,
    lora_scale: float = 1.0,
    rank_r: int | None = None,
    precomputed_u: tuple[np.ndarray, np.ndarray] | None = None,
    subspace_v: np.ndarray | None = None,
    stay_alpha: float = 0.01,
    lam_sig: float = 20.0,
    frob_lam: float = 15.0,
) -> np.ndarray:
    """
    Unified Frozen-Scale absorption onto any uniform integer grid:
        w = sc_exp * q - off_exp,   q in [q_min .. q_max] (shifted to sorted_vals[0..K-1]).
    Handles positive OR negative `sc_exp` (e.g. Q6_K signed int8 sub-block scales) cleanly!
    Returns integer codes `q_out` in `[q_min .. q_max]` (`int16`).
    """
    K = int(q_max - q_min + 1)
    svals = np.arange(q_min, q_max + 1, dtype=np.float32)  # index idx -> value q = q_min + idx
    zero_sc = np.abs(sc_exp) < np.float32(1e-30)
    safe_sc = np.where(zero_sc, np.float32(1.0), sc_exp)
    # Exact normalized coordinate in [q_min .. q_max]
    q_real = np.where(zero_sc, np.float32(-q_min if q_min <= 0 <= q_max else q_min), (W_target + off_exp) / safe_sc)
    q_clip = np.clip(q_real, np.float32(q_min), np.float32(q_max))

    m = mode.lower()
    if m == "nearest":
        q_near = np.clip(np.rint(q_clip).astype(np.int16), q_min, q_max)
        return q_near

    if m in ("sr", "sr-hb", "sr-stay", "sr-frob"):
        rng = np.random.default_rng(int(seed))
        lo_q = np.floor(q_clip).astype(np.int16)
        hi_q = np.minimum(lo_q + 1, q_max).astype(np.int16)
        prob_hi = (q_clip - lo_q).astype(np.float32)
        pick_hi = rng.random(q_clip.shape, dtype=np.float32) < prob_hi
        idx_sr = (np.where(pick_hi, hi_q, lo_q) - q_min).astype(np.int16)
        if m in ("sr", "sr-hb"):
            return (idx_sr + q_min).astype(np.int16)
        idx_alt = (np.where(pick_hi, lo_q, hi_q) - q_min).astype(np.int16)
        _, U_w64 = precomputed_u if precomputed_u is not None else _build_weighted_u(
            dW, lora_B=lora_B, lora_A=lora_A, lora_scale=lora_scale, rank_r=rank_r
        )
        if U_w64.shape[1] == 0:
            return (idx_sr + q_min).astype(np.int16)
        if m == "sr-stay":
            idx_out, _ = sr_stay_polish_sweep(
                W_target, idx_sr, idx_alt, sc_exp, off_exp, svals, U_w64,
                stay_alpha=float(stay_alpha), sweeps=1,
            )
        else:
            idx_out, _ = exact_f64_sparse_1ulp_sweep(
                W_target, idx_sr, idx_alt, sc_exp, off_exp, svals, U_w64,
                lam=float(frob_lam), sweeps=1,
            )
        return (idx_out + q_min).astype(np.int16)

    if m == "det-1ulp":
        q_near = np.clip(np.rint(q_clip).astype(np.int16), q_min, q_max)
        step = np.where(q_clip >= q_near, 1, -1).astype(np.int16)
        q_alt = np.clip(q_near + step, q_min, q_max).astype(np.int16)
        idx_near = (q_near - q_min).astype(np.int16)
        idx_alt = (q_alt - q_min).astype(np.int16)
        _, U_w64 = precomputed_u if precomputed_u is not None else _build_weighted_u(
            dW, lora_B=lora_B, lora_A=lora_A, lora_scale=lora_scale, rank_r=rank_r
        )
        if U_w64.shape[1] == 0:
            return q_near
        idx_out, _ = exact_f64_sparse_1ulp_sweep(
            W_target, idx_near, idx_alt, sc_exp, off_exp, svals, U_w64,
            lam=float(lam_sig), sweeps=2,
        )
        return (idx_out + q_min).astype(np.int16)

    if m in ("bilateral", "bilat-auto"):
        q_near = np.clip(np.rint(q_clip).astype(np.int16), q_min, q_max)
        step = np.where(q_clip >= q_near, 1, -1).astype(np.int16)
        exact_hit = np.abs(q_clip - q_near) <= np.float32(1e-6)
        q_alt = np.where(exact_hit, q_near, np.clip(q_near + step, q_min, q_max)).astype(np.int16)
        idx_near = (q_near - q_min).astype(np.int16)
        idx_alt = (q_alt - q_min).astype(np.int16)
        _, U_w64 = precomputed_u if precomputed_u is not None else _build_weighted_u(
            dW, lora_B=lora_B, lora_A=lora_A, lora_scale=lora_scale, rank_r=rank_r
        )
        if m == "bilat-auto" and U_w64.shape[1] > 0:
            from cortex_lab.curvature_4bit import compute_critical_lam_u

            lam_u_use, _ = compute_critical_lam_u(W_target.shape[0], U_w64, dW, sc_exp, c0=12.0, min_lam=max(40.0, float(lam_sig) * 2.0))
            lam_v_use = 0.5 * lam_u_use if lam_u_use > 80.0 else lam_u_use
            # Trilateral lock (v74.1): when merging a LoRA (lora_B/lora_A), also guard the LoRA's own
            # right input subspace V_r alongside benign highways V_mu so rounding residual cannot leak into V_r!
            sub_v_use = subspace_v
            if lora_B is not None and lora_A is not None:
                _, s_l, V_r = exact_thin_svd_lora(lora_B, lora_A, lora_scale)
                if s_l.size > 0 and s_l[0] > 1e-12:
                    V_r = V_r[:, s_l > (1e-4 * s_l[0])].astype(np.float64)
                    sub_v_use = np.hstack([subspace_v, V_r]) if (subspace_v is not None and subspace_v.shape[1] > 0) else V_r
        else:
            lam_u_use = float(lam_sig) * 2.0
            lam_v_use = float(lam_sig) * 2.0
            sub_v_use = subspace_v
        idx_out = _joint_bilateral_1ulp_sweep(
            W_target, idx_near, idx_alt, sc_exp, off_exp, svals, U_w64, sub_v_use,
            lam_u=lam_u_use, lam_v=lam_v_use, sweeps=4,
        )
        return (idx_out + q_min).astype(np.int16)

    if m == "cube-sr":
        lo_q = np.floor(q_clip).astype(np.int16)
        hi_q = np.minimum(lo_q + 1, q_max).astype(np.int16)
        prob_hi = (q_clip - lo_q).astype(np.float64)
        if subspace_v is not None and subspace_v.shape[1] > 0:
            from cortex_lab.curvature_4bit import balanced_cube_sr_fp64

            pick_hi = balanced_cube_sr_fp64(prob_hi, sc_exp, subspace_v, seed=seed, max_k=16, smart_land=True)
        else:
            rng = np.random.default_rng(int(seed))
            pick_hi = rng.random(prob_hi.shape) < prob_hi
        return np.where(pick_hi, hi_q, lo_q).astype(np.int16)

    raise ValueError(f"Unsupported merge mode: {mode!r} (expected sr-stay, sr, sr-hb, sr-frob, bilat-auto, bilateral, cube-sr, det-1ulp, nearest)")


# ---------------------------------------------------------------------------
# Byte-Exact Raw GGML Tensor Merger (Single Tensor, Constant RAM!)
# ---------------------------------------------------------------------------

def merge_delta_into_ggml_bytes(
    raw_bytes: bytes,
    dims_gguf: tuple[int, ...],
    type_id: int,
    delta_W: np.ndarray,
    *,
    mode: str = "sr-stay",
    seed: int = 42,
    lora_B: np.ndarray | None = None,
    lora_A: np.ndarray | None = None,
    lora_scale: float = 1.0,
    stay_alpha: float = 0.01,
    lam_sig: float = 20.0,
    mse_opt: bool = True,
    subspace_u: np.ndarray | None = None,
    subspace_v: np.ndarray | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """
    Merge `delta_W` (float32, shape = tuple(reversed(dims_gguf))) directly into raw GGML tensor bytes,
    returning `(new_raw_bytes, metrics)` with `len(new_raw_bytes) == len(raw_bytes)` and `0` shrunk scales!
    """
    t0 = time.perf_counter()
    tname, block_size, type_size = ggml_type_info(type_id)
    if type_id not in SUPPORTED_MERGE_TYPES:
        raise NotImplementedError(f"GGML type {type_id} ({tname}) is not supported for in-place merging yet")

    W_base = dequantize_ggml_blocks(raw_bytes, dims_gguf, type_id)
    if W_base.shape != delta_W.shape:
        raise ValueError(f"Shape mismatch: GGUF tensor is {W_base.shape}, LoRA delta is {delta_W.shape}")
    rows, cols = W_base.shape
    W_target = (W_base + delta_W).astype(np.float32, copy=False)
    if subspace_u is not None:
        u64 = np.asarray(subspace_u, dtype=np.float64)
        if u64.ndim == 1:
            u64 = u64[:, None]
        precomputed_u = (u64, u64)
    else:
        precomputed_u = _build_weighted_u(delta_W, lora_B=lora_B, lora_A=lora_A, lora_scale=lora_scale, rank_r=None)

    shrunk = 0
    grown = 0
    n_subblocks = 0

    # --- Unquantized float types ---
    if type_id == 0:  # F32
        out_bytes = np.ascontiguousarray(W_target, dtype="<f4").tobytes()
    elif type_id == 1:  # F16
        out_bytes = np.ascontiguousarray(W_target, dtype="<f2").tobytes()
    elif type_id == 30:  # BF16
        out_bytes = _float32_to_bf16_bytes(W_target)
    else:
        n_blocks = W_base.size // block_size
        b_orig = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(n_blocks, type_size)
        b_out = b_orig.copy()
        tgt_blks = W_target.reshape(n_blocks, block_size)

        if type_id == 12:  # Q4_K (256 / 144B)
            n_subblocks = n_blocks * 8
            d_eff_b = b_orig[:, 0:2].copy().view("<f2").astype(np.float32) * _unpack_k4_scales_mins(b_orig[:, 4:16])[0]
            if mode.lower() == "sr-hb" and precomputed_u[0].shape[1] > 0:
                sc_b = np.repeat(d_eff_b, 32, axis=1).reshape(rows, cols)
                dW_use = _hb_weighted_redistribute_delta(delta_W, precomputed_u[0], sc_b, beta=0.5, blk_cols=32, h_clip=(0.5, 4.0))
                W_target = (W_base + dW_use).astype(np.float32, copy=False)
                tgt_blks = W_target.reshape(n_blocks, block_size)
            new_hdr, d_eff, m_eff, shrunk, grown = _recompute_k4_overflow_headers(tgt_blks, b_orig[:, 0:16], max_q=15, mse_opt=mse_opt)
            b_out[:, 0:16] = new_hdr
            sc_exp = np.repeat(d_eff, 32, axis=1).reshape(rows, cols)
            off_exp = np.repeat(m_eff, 32, axis=1).reshape(rows, cols)
            q_out = _absorb_affine_integer_grid(
                W_target, delta_W, sc_exp, off_exp, 0, 15,
                mode=mode, seed=seed, lora_B=lora_B, lora_A=lora_A, lora_scale=lora_scale,
                precomputed_u=precomputed_u, subspace_v=subspace_v, stay_alpha=stay_alpha, lam_sig=lam_sig,
            ).reshape(n_blocks, 256).astype(np.uint8)
            qs = b_out[:, 16:144]
            for g in range(4):
                qs[:, g * 32 : (g + 1) * 32] = (
                    (q_out[:, g * 64 : g * 64 + 32] & 0x0F)
                    | ((q_out[:, g * 64 + 32 : (g + 1) * 64] & 0x0F) << 4)
                )
            out_bytes = b_out.tobytes()

        elif type_id == 13:  # Q5_K (256 / 176B)
            n_subblocks = n_blocks * 8
            if mode.lower() == "sr-hb" and precomputed_u[0].shape[1] > 0:
                d_eff_b = b_orig[:, 0:2].copy().view("<f2").astype(np.float32) * _unpack_k4_scales_mins(b_orig[:, 4:16])[0]
                sc_b = np.repeat(d_eff_b, 32, axis=1).reshape(rows, cols)
                dW_use = _hb_weighted_redistribute_delta(delta_W, precomputed_u[0], sc_b, beta=0.5, blk_cols=32, h_clip=(0.5, 4.0))
                W_target = (W_base + dW_use).astype(np.float32, copy=False)
                tgt_blks = W_target.reshape(n_blocks, block_size)
            new_hdr, d_eff, m_eff, shrunk, grown = _recompute_k4_overflow_headers(tgt_blks, b_orig[:, 0:16], max_q=31, mse_opt=mse_opt)
            b_out[:, 0:16] = new_hdr
            sc_exp = np.repeat(d_eff, 32, axis=1).reshape(rows, cols)
            off_exp = np.repeat(m_eff, 32, axis=1).reshape(rows, cols)
            q_out = _absorb_affine_integer_grid(
                W_target, delta_W, sc_exp, off_exp, 0, 31,
                mode=mode, seed=seed, lora_B=lora_B, lora_A=lora_A, lora_scale=lora_scale,
                precomputed_u=precomputed_u, subspace_v=subspace_v, stay_alpha=stay_alpha, lam_sig=lam_sig,
            ).reshape(n_blocks, 256).astype(np.uint8)
            qh = np.zeros((n_blocks, 32), dtype=np.uint8)
            qs = b_out[:, 48:176]
            for g in range(4):
                q1 = q_out[:, g * 64 : g * 64 + 32]
                q2 = q_out[:, g * 64 + 32 : (g + 1) * 64]
                qs[:, g * 32 : (g + 1) * 32] = (q1 & 0x0F) | ((q2 & 0x0F) << 4)
                qh |= ((q1 >> 4) & 1) << (2 * g)
                qh |= ((q2 >> 4) & 1) << (2 * g + 1)
            b_out[:, 16:48] = qh
            out_bytes = b_out.tobytes()

        elif type_id == 14:  # Q6_K (256 / 210B)
            n_subblocks = n_blocks * 16
            if mode.lower() == "sr-hb" and precomputed_u[0].shape[1] > 0:
                sc_o = b_orig[:, 192:208].view(np.int8).astype(np.float32)
                d_o = b_orig[:, 208:210].copy().view("<f2").astype(np.float32)
                sc_b = np.repeat(d_o * sc_o, 16, axis=1).reshape(rows, cols)
                dW_use = _hb_weighted_redistribute_delta(delta_W, precomputed_u[0], sc_b, beta=0.5, blk_cols=16, h_clip=(0.5, 4.0))
                W_target = (W_base + dW_use).astype(np.float32, copy=False)
                tgt_blks = W_target.reshape(n_blocks, block_size)
            new_sd, d_sub, shrunk, grown = _recompute_q6k_overflow_headers(tgt_blks, b_orig[:, 192:210], mse_opt=mse_opt)
            b_out[:, 192:210] = new_sd
            sc_exp = np.repeat(d_sub, 16, axis=1).reshape(rows, cols)
            off_exp = (np.float32(32.0) * sc_exp).astype(np.float32)
            q_u = _absorb_affine_integer_grid(
                W_target, delta_W, sc_exp, off_exp, 0, 63,
                mode=mode, seed=seed, lora_B=lora_B, lora_A=lora_A, lora_scale=lora_scale,
                precomputed_u=precomputed_u, subspace_v=subspace_v, stay_alpha=stay_alpha, lam_sig=lam_sig,
            ).reshape(n_blocks, 256).astype(np.uint8)
            ql = b_out[:, 0:128]
            qh = b_out[:, 128:192]
            for half in range(2):
                base = half * 128
                q1 = q_u[:, base : base + 32]
                q2 = q_u[:, base + 32 : base + 64]
                q3 = q_u[:, base + 64 : base + 96]
                q4 = q_u[:, base + 96 : base + 128]
                ql[:, half * 64 : half * 64 + 32] = (q1 & 0x0F) | ((q3 & 0x0F) << 4)
                ql[:, half * 64 + 32 : half * 64 + 64] = (q2 & 0x0F) | ((q4 & 0x0F) << 4)
                qh[:, half * 32 : (half + 1) * 32] = (
                    ((q1 >> 4) & 3)
                    | (((q2 >> 4) & 3) << 2)
                    | (((q3 >> 4) & 3) << 4)
                    | (((q4 >> 4) & 3) << 6)
                )
            out_bytes = b_out.tobytes()

        elif type_id == 8:  # Q8_0 (32 / 34B)
            n_subblocks = n_blocks
            d_old = b_orig[:, 0:2].copy().view("<f2").astype(np.float32)  # [N, 1]
            zero_d = np.abs(d_old) < np.float32(1e-30)
            safe_d = np.where(zero_d, np.float32(1.0), d_old)
            q_r = tgt_blks / safe_d
            ok = np.where(zero_d, np.abs(tgt_blks) <= np.float32(1e-7), (q_r >= np.float32(-128.5 - 1e-5)) & (q_r <= np.float32(127.5 + 1e-5)))
            ov = np.any(~ok, axis=-1)
            d_new = d_old.copy()
            if np.any(ov):
                amax = np.abs(tgt_blks[ov]).max(axis=-1, keepdims=True)
                d_ov = np.maximum(amax / np.float32(127.0), np.abs(d_old[ov])).astype("<f2")
                d_new[ov] = d_ov.astype(np.float32)
                b_out[ov, 0:2] = d_ov.view(np.uint8).reshape(-1, 2)
                grown = int((np.abs(d_new) > np.abs(d_old) + np.float32(1e-7)).sum())
            sc_exp = np.repeat(d_new, 32, axis=1).reshape(rows, cols)
            off_exp = np.zeros_like(sc_exp)
            q_i8 = _absorb_affine_integer_grid(
                W_target, delta_W, sc_exp, off_exp, -128, 127,
                mode=mode, seed=seed, lora_B=lora_B, lora_A=lora_A, lora_scale=lora_scale,
                precomputed_u=precomputed_u, subspace_v=subspace_v, stay_alpha=stay_alpha, lam_sig=lam_sig,
            ).reshape(n_blocks, 32).astype(np.int8)
            b_out[:, 2:34] = q_i8.view(np.uint8)
            out_bytes = b_out.tobytes()

        elif type_id == 2:  # Q4_0 (32 / 18B)
            n_subblocks = n_blocks
            d_old = b_orig[:, 0:2].copy().view("<f2").astype(np.float32)
            zero_d = np.abs(d_old) < np.float32(1e-30)
            safe_d = np.where(zero_d, np.float32(1.0), d_old)
            q_u = (tgt_blks / safe_d) + np.float32(8.0)
            ok = np.where(zero_d, np.abs(tgt_blks) <= np.float32(1e-7), (q_u >= np.float32(-0.5 - 1e-5)) & (q_u <= np.float32(15.5 + 1e-5)))
            ov = np.any(~ok, axis=-1)
            d_new = d_old.copy()
            if np.any(ov):
                amax = np.abs(tgt_blks[ov]).max(axis=-1, keepdims=True)
                d_ov = np.maximum(amax / np.float32(7.0), np.abs(d_old[ov])).astype("<f2")
                d_new[ov] = d_ov.astype(np.float32)
                b_out[ov, 0:2] = d_ov.view(np.uint8).reshape(-1, 2)
                grown = int((np.abs(d_new) > np.abs(d_old) + np.float32(1e-7)).sum())
            sc_exp = np.repeat(d_new, 32, axis=1).reshape(rows, cols)
            off_exp = (np.float32(8.0) * sc_exp).astype(np.float32)
            q_out = _absorb_affine_integer_grid(
                W_target, delta_W, sc_exp, off_exp, 0, 15,
                mode=mode, seed=seed, lora_B=lora_B, lora_A=lora_A, lora_scale=lora_scale,
                precomputed_u=precomputed_u, subspace_v=subspace_v, stay_alpha=stay_alpha, lam_sig=lam_sig,
            ).reshape(n_blocks, 32).astype(np.uint8)
            b_out[:, 2:18] = (q_out[:, 0:16] & 0x0F) | ((q_out[:, 16:32] & 0x0F) << 4)
            out_bytes = b_out.tobytes()

        elif type_id == 39:  # MXFP4 (32 / 17B: e(u8,1) + qs(u8,16 low/high split))
            n_subblocks = n_blocks
            e_old = b_orig[:, 0:1]
            sc_old = np.ldexp(np.float32(1.0), e_old.astype(np.int32) - 127).astype(np.float32)
            orig_nib = np.concatenate([b_orig[:, 1:17] & 0x0F, b_orig[:, 1:17] >> 4], axis=1)
            if mode.lower() == "sr-hb" and precomputed_u[0].shape[1] > 0:
                sc_b = np.repeat(sc_old, 32, axis=1).reshape(rows, cols)
                dW_use = _hb_weighted_redistribute_delta(delta_W, precomputed_u[0], sc_b, beta=0.5, blk_cols=32, h_clip=(0.5, 4.0))
                W_target = (W_base + dW_use).astype(np.float32, copy=False)
                tgt_blks = W_target.reshape(n_blocks, block_size)
            amax = np.abs(tgt_blks).max(axis=-1, keepdims=True)
            ov = (amax > (np.float32(6.0) * sc_old)).ravel()
            e_new = e_old.copy()
            if np.any(ov):
                e_need = np.clip(np.ceil(np.log2(np.maximum(amax[ov], np.float32(1e-30)) / np.float32(6.0))).astype(np.int32) + 127, 1, 254).astype(np.uint8)
                e_new[ov] = np.maximum(e_old[ov], e_need)
                if mse_opt:
                    # Credit: Blackfrost-AI/Ablagent `mse_opt` UE8M0 +1 scale-growth gate.
                    step1 = (e_new.astype(np.int32) == (e_old.astype(np.int32) + 1)).ravel()
                    if np.any(step1):
                        s1_idx = np.flatnonzero(step1)
                        sub_b = tgt_blks[s1_idx].astype(np.float64)
                        s0 = np.exp2(e_old[s1_idx].astype(np.float64) - 127.0)
                        s1 = s0 * 2.0
                        i0, _ = _nearest_and_neighbor_indices(np.clip(sub_b / s0, -6.0, 6.0).astype(np.float32), _MX_SORTED_VALUES, E2M1_CODEBOOK)
                        i1, _ = _nearest_and_neighbor_indices(np.clip(sub_b / s1, -6.0, 6.0).astype(np.float32), _MX_SORTED_VALUES, E2M1_CODEBOOK)
                        q0 = _MX_SORTED_VALUES[i0].astype(np.float64) * s0
                        q1 = _MX_SORTED_VALUES[i1].astype(np.float64) * s1
                        keep0 = np.sum((sub_b - q0) ** 2, axis=1) <= np.sum((sub_b - q1) ** 2, axis=1)
                        e_new[s1_idx[keep0], 0] = e_old[s1_idx[keep0], 0]
                b_out[:, 0:1] = e_new
                grown = int((e_new.astype(np.int16) > e_old.astype(np.int16)).sum())
            sc_blk = np.ldexp(np.float32(1.0), e_new.astype(np.int32) - 127).astype(np.float32)
            sc_exp = np.repeat(sc_blk, 32, axis=1).reshape(rows, cols)
            off_exp = np.zeros_like(sc_exp)
            norm = np.clip(W_target / np.maximum(sc_exp, np.float32(1e-30)), np.float32(-6.0), np.float32(6.0))
            m = mode.lower()
            if m == "nearest":
                idx_out, _ = _nearest_and_neighbor_indices(norm, _MX_SORTED_VALUES, E2M1_CODEBOOK)
            elif m in ("sr", "sr-hb", "sr-stay", "sr-frob"):
                rng = np.random.default_rng(int(seed))
                flat = norm.ravel()
                n_lut = len(_MX_SORTED_VALUES)
                pos = np.searchsorted(_MX_SORTED_VALUES, flat, side="right")
                lo = np.clip(pos - 1, 0, n_lut - 1)
                hi = np.clip(pos, 0, n_lut - 1)
                v_lo = _MX_SORTED_VALUES[lo]
                span = _MX_SORTED_VALUES[hi] - v_lo
                prob_hi = np.where(span > 1e-12, np.clip((flat - v_lo) / np.maximum(span, 1e-12), 0.0, 1.0), 0.0)
                pick_hi = rng.random(flat.shape, dtype=np.float32) < prob_hi
                idx_sr = np.where(pick_hi, hi, lo).reshape(rows, cols).astype(np.int16)
                if m in ("sr", "sr-hb"):
                    idx_out = idx_sr
                else:
                    idx_alt = np.where(pick_hi, lo, hi).reshape(rows, cols).astype(np.int16)
                    _, U_w64 = precomputed_u
                    if m == "sr-stay":
                        idx_out, _ = sr_stay_polish_sweep(W_target, idx_sr, idx_alt, sc_exp, off_exp, _MX_SORTED_VALUES, U_w64, stay_alpha=stay_alpha, sweeps=1)
                    else:
                        idx_out, _ = exact_f64_sparse_1ulp_sweep(W_target, idx_sr, idx_alt, sc_exp, off_exp, _MX_SORTED_VALUES, U_w64, lam=15.0, sweeps=1)
            elif m in ("bilateral", "bilat-auto"):
                i0, i1 = _nearest_and_neighbor_indices(norm, _MX_SORTED_VALUES, E2M1_CODEBOOK)
                _, U_w64 = precomputed_u
                if m == "bilat-auto" and U_w64.shape[1] > 0:
                    from cortex_lab.curvature_4bit import compute_critical_lam_u

                    lam_u_use, _ = compute_critical_lam_u(rows, U_w64, delta_W, sc_exp, c0=12.0, min_lam=max(40.0, float(lam_sig) * 2.0))
                    lam_v_use = 0.5 * lam_u_use if lam_u_use > 80.0 else lam_u_use
                    sub_v_use = subspace_v
                    if lora_B is not None and lora_A is not None:
                        _, s_l, V_r = exact_thin_svd_lora(lora_B, lora_A, lora_scale)
                        if s_l.size > 0 and s_l[0] > 1e-12:
                            V_r = V_r[:, s_l > (1e-4 * s_l[0])].astype(np.float64)
                            sub_v_use = np.hstack([subspace_v, V_r]) if (subspace_v is not None and subspace_v.shape[1] > 0) else V_r
                else:
                    lam_u_use = float(lam_sig) * 2.0
                    lam_v_use = float(lam_sig) * 2.0
                    sub_v_use = subspace_v
                idx_out = _joint_bilateral_1ulp_sweep(
                    W_target, i0.astype(np.int16), i1.astype(np.int16), sc_exp, off_exp, _MX_SORTED_VALUES,
                    U_w64, sub_v_use, lam_u=lam_u_use, lam_v=lam_v_use, sweeps=3 if m == "bilateral" else 2,
                )
            elif m == "cube-sr":
                flat = norm.ravel()
                n_lut = len(_MX_SORTED_VALUES)
                pos = np.searchsorted(_MX_SORTED_VALUES, flat, side="right")
                lo = np.clip(pos - 1, 0, n_lut - 1).reshape(rows, cols)
                hi = np.clip(pos, 0, n_lut - 1).reshape(rows, cols)
                v_lo = _MX_SORTED_VALUES[lo]
                span = _MX_SORTED_VALUES[hi] - v_lo
                prob_hi = np.where(span > 1e-12, np.clip((norm - v_lo) / np.maximum(span, 1e-12), 0.0, 1.0), 0.0).astype(np.float64)
                eff_h = (span * sc_exp).astype(np.float64)
                if subspace_v is not None and subspace_v.shape[1] > 0:
                    from cortex_lab.curvature_4bit import balanced_cube_sr_fp64

                    pick_hi = balanced_cube_sr_fp64(prob_hi, eff_h, subspace_v, seed=seed, max_k=16, smart_land=True)
                else:
                    rng = np.random.default_rng(int(seed))
                    pick_hi = rng.random(prob_hi.shape) < prob_hi
                idx_out = np.where(pick_hi, hi, lo).astype(np.int16)
            elif m == "det-1ulp":
                i0, i1 = _nearest_and_neighbor_indices(norm, _MX_SORTED_VALUES, E2M1_CODEBOOK)
                _, U_w64 = precomputed_u
                idx_out, _ = exact_f64_sparse_1ulp_sweep(W_target, i0.astype(np.int16), i1.astype(np.int16), sc_exp, off_exp, _MX_SORTED_VALUES, U_w64, lam=lam_sig, sweeps=2)
            else:
                raise ValueError(f"Unsupported merge mode: {mode!r}")
            nib = _MX_UNIQUE_CODES[idx_out].reshape(n_blocks, 32).copy()
            # Credit: Blackfrost-AI/Ablagent signed-zero tie-break (+0.0 code 0 vs -0.0 code 8).
            same_val = np.abs(E2M1_CODEBOOK[nib] - E2M1_CODEBOOK[orig_nib]) <= np.float32(1e-7)
            nib = np.where(same_val, orig_nib, nib)
            b_out[:, 1:17] = (nib[:, 0:16] & 0x0F) | ((nib[:, 16:32] & 0x0F) << 4)
            out_bytes = b_out.tobytes()

    if len(out_bytes) != len(raw_bytes):
        raise RuntimeError(f"Byte-length invariant violated for {tname}: {len(out_bytes)} != {len(raw_bytes)}")

    # Compute exact subspace retention & changed-weight percentage against decoded output (float32 matmul for speed + low RAM)
    W_new = dequantize_ggml_blocks(out_bytes, dims_gguf, type_id)
    U_eval = precomputed_u[0]
    if U_eval.shape[1] > 0:
        U32 = U_eval.astype(np.float32)
        id_sub = (U32.T @ delta_W).astype(np.float64)
        n2 = float(np.sum(id_sub * id_sub))
        wt_ret = 100.0 * float(np.sum((U32.T @ (W_new - W_base)).astype(np.float64) * id_sub)) / max(n2, 1e-12)
    else:
        wt_ret = 100.0
    changed_pct = 100.0 * float(np.mean(np.abs(W_new - W_base) > 1e-7))
    grown_pct = round(100.0 * grown / max(n_subblocks, 1), 3) if n_subblocks > 0 else 0.0
    metrics = {
        "ggml_type": tname,
        "shape": [rows, cols],
        "mode": mode,
        "wt_subspace_ret_pct": round(wt_ret, 2),
        "changed_weights_pct": round(changed_pct, 3),
        "shrunk_scale_blocks": shrunk,
        "grown_scale_blocks": grown,
        "grown_subblocks_pct": grown_pct,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    return out_bytes, metrics


# ---------------------------------------------------------------------------
# PEFT LoRA Loader (Local Dir, Local .safetensors, or Hugging Face Repo ID)
# ---------------------------------------------------------------------------

def _load_peft_lora_adapter(
    lora_spec: str,
    *,
    scale_override: float | None = None,
) -> tuple[dict[str, dict[str, np.ndarray]], float, dict[str, Any]]:
    """
    Load a PEFT LoRA adapter from:
      - Local directory containing `adapter_model.safetensors` (+ optional `adapter_config.json`)
      - Local `.safetensors` file directly
      - Public Hugging Face repo ID (e.g. `9mark9/fin-lora-news-qwen2.5-1.5b`)
    Returns `(pairs_by_hf_module, lora_scale, adapter_meta)`.
    """
    from safetensors import safe_open

    p = Path(lora_spec)
    cfg_data: dict[str, Any] = {}
    if p.is_file():
        st_path = p
        cfg_cand = p.parent / "adapter_config.json"
        if cfg_cand.exists():
            cfg_data = json.loads(cfg_cand.read_text(encoding="utf-8"))
    elif p.is_dir():
        st_path = p / "adapter_model.safetensors"
        if not st_path.exists():
            cands = sorted(p.glob("*.safetensors"))
            if not cands:
                raise FileNotFoundError(f"No .safetensors adapter found in {p}")
            st_path = cands[0]
        cfg_cand = p / "adapter_config.json"
        if cfg_cand.exists():
            cfg_data = json.loads(cfg_cand.read_text(encoding="utf-8"))
    else:
        # Treat as Hugging Face Hub repo_id
        from huggingface_hub import hf_hub_download
        st_path = Path(hf_hub_download(lora_spec, "adapter_model.safetensors"))
        try:
            cfg_p = Path(hf_hub_download(lora_spec, "adapter_config.json"))
            cfg_data = json.loads(cfg_p.read_text(encoding="utf-8"))
        except Exception:
            cfg_data = {}

    lora_r = int(cfg_data.get("r", 0) or 0)
    lora_alpha = float(cfg_data.get("lora_alpha", 0.0) or 0.0)
    use_rslora = bool(cfg_data.get("use_rslora", False))

    pairs: dict[str, dict[str, np.ndarray]] = {}
    with safe_open(str(st_path), framework="numpy") as f:
        for k in f.keys():
            clean = k
            for prefix in ("base_model.model.", "model.model."):
                if clean.startswith(prefix):
                    clean = clean[len(prefix):]
            if ".lora_A." in clean:
                mod = clean.split(".lora_A.")[0]
                pairs.setdefault(mod, {})["A"] = f.get_tensor(k).astype(np.float32)
            elif ".lora_B." in clean:
                mod = clean.split(".lora_B.")[0]
                pairs.setdefault(mod, {})["B"] = f.get_tensor(k).astype(np.float32)

    valid = {m: v for m, v in pairs.items() if "A" in v and "B" in v}
    if not valid:
        raise ValueError(f"No valid lora_A/lora_B pairs found in {st_path}")

    if lora_r <= 0:
        first = next(iter(valid.values()))
        lora_r = int(first["A"].shape[0])
    if scale_override is not None:
        scale = float(scale_override)
    elif lora_alpha > 0:
        scale = (lora_alpha / (lora_r ** 0.5)) if use_rslora else (lora_alpha / max(lora_r, 1))
    else:
        scale = 1.0

    meta = {
        "source": lora_spec,
        "safetensors_file": st_path.name,
        "r": lora_r,
        "lora_alpha": lora_alpha,
        "use_rslora": use_rslora,
        "scale": round(scale, 6),
        "n_pairs": len(valid),
    }
    return valid, scale, meta


def _permute_llama_rope_rows(arr: np.ndarray, n_heads: int) -> np.ndarray:
    """Permute HF Llama/Mistral q_proj or k_proj rows into llama.cpp NORM RoPE layout."""
    out_dim, in_dim = arr.shape
    if n_heads <= 0 or out_dim % (2 * n_heads) != 0:
        return arr
    head_dim = out_dim // n_heads
    return (
        arr.reshape(n_heads, 2, head_dim // 2, in_dim)
        .transpose(0, 2, 1, 3)
        .reshape(out_dim, in_dim)
        .copy()
    )


def _parse_layer_filter(spec: str | None) -> set[int] | None:
    if not spec or spec.strip().lower() in ("all", "*"):
        return None
    out: set[int] = set()
    for part in spec.split(","):
        p = part.strip()
        if not p:
            continue
        if "-" in p:
            a, b = p.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(p))
    return out


def _copy_file_chunked(src: Path, dst: Path, chunk_bytes: int = 16 * 1024 * 1024) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with src.open("rb") as fi, dst.open("wb") as fo:
        while True:
            buf = fi.read(chunk_bytes)
            if not buf:
                break
            fo.write(buf)


def _discover_gguf_shards(base_gguf: str | Path) -> list[Path]:
    base_path = Path(base_gguf).resolve()
    if not base_path.exists():
        raise FileNotFoundError(f"Base GGUF not found: {base_path}")
    idx: GGUFIndex = open_gguf_index(str(base_path))
    if idx.source.is_remote:
        raise ValueError("base_gguf must be a local .gguf file on disk")
    return [Path(s).resolve() for s in idx.source.shards]


def _sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk_bytes)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# End-to-End Binary GGUF Streaming In-Place Merger
# ---------------------------------------------------------------------------

def merge_lora_into_gguf(
    base_gguf: str | Path,
    lora_specs: list[str],
    out_gguf: str | Path | None = None,
    *,
    mode: str = "sr-stay",
    seed: int = 42,
    scale_override: float | None = None,
    stay_alpha: float = 0.01,
    lam_sig: float = 20.0,
    layers: str | None = None,
    rope_permute: str = "auto",
    in_place: bool = False,
    hessian_bank_path: str | Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """
    Stream one or more PEFT LoRA adapters directly into a real binary `.gguf` file
    (single-file OR multi-shard) with zero 16-bit master weights and constant streaming RAM.

    By default, writes to `out_gguf` (leaving `base_gguf` untouched). Set `in_place=True`
    only when intentionally updating `base_gguf` directly on disk.
    """
    t0 = time.perf_counter()
    base_path = Path(base_gguf).resolve()
    if not base_path.exists():
        raise FileNotFoundError(f"Base GGUF not found: {base_path}")

    idx: GGUFIndex = open_gguf_index(str(base_path))
    if idx.source.is_remote:
        raise ValueError("base_gguf must be a local .gguf file on disk")

    src_shards = [Path(s).resolve() for s in idx.source.shards]
    if in_place:
        dst_shards = src_shards
    else:
        if out_gguf is None:
            raise ValueError("Provide out_gguf (or explicitly pass in_place=True)")
        out_path = Path(out_gguf).resolve()
        if len(src_shards) == 1:
            if out_path == src_shards[0]:
                raise ValueError("out_gguf matches base_gguf; use a distinct path or pass in_place=True")
            if verbose:
                print(f"[cortex merge-gguf] Copying base GGUF -> {out_path.name} ({src_shards[0].stat().st_size / (1024**2):.1f} MiB)...", flush=True)
            _copy_file_chunked(src_shards[0], out_path)
            dst_shards = [out_path]
        else:
            # Multi-shard output directory
            out_dir = out_path if out_path.suffix.lower() != ".gguf" else out_path.parent
            out_dir.mkdir(parents=True, exist_ok=True)
            dst_shards = []
            for sh in src_shards:
                dst = out_dir / sh.name
                if dst == sh:
                    raise ValueError(f"Output shard {dst} collides with source; choose a separate output directory or pass in_place=True")
                if verbose:
                    print(f"[cortex merge-gguf] Copying shard {sh.name}...", flush=True)
                _copy_file_chunked(sh, dst)
                dst_shards.append(dst)

    arch = str(idx.metadata.get("general.architecture", "unknown")).lower()
    n_heads = int(idx.metadata.get(f"{arch}.attention.head_count", 0) or 0)
    n_heads_kv = int(idx.metadata.get(f"{arch}.attention.head_count_kv", n_heads) or n_heads)
    if rope_permute == "auto":
        do_rope_perm = arch in _LLAMA_ROPE_PERMUTE_ARCHS
    elif rope_permute == "llama":
        do_rope_perm = True
    elif rope_permute == "none":
        do_rope_perm = False
    else:
        raise ValueError(f"Unsupported rope_permute={rope_permute!r} (expected auto, none, llama)")

    layer_filter = _parse_layer_filter(layers)
    hb_bank: dict[str, dict[str, Any]] = {}
    if hessian_bank_path is not None:
        from cortex_lab.curvature_4bit import load_hessian_bank

        hb_bank, _ = load_hessian_bank(hessian_bank_path)
    adapter_reports: list[dict[str, Any]] = []
    total_merged = 0
    total_shrunk = 0
    total_grown = 0
    all_rets: list[float] = []
    all_changed: list[float] = []
    quant_counts: dict[str, int] = {}
    warnings: list[str] = []

    for step_idx, lora_spec in enumerate(lora_specs):
        pairs, lora_scale, ameta = _load_peft_lora_adapter(lora_spec, scale_override=scale_override)
        if verbose:
            print(
                f"[cortex merge-gguf] Step {step_idx + 1}/{len(lora_specs)}: {lora_spec} "
                f"(r={ameta['r']}, scale={lora_scale:.4g}, mode={mode}, arch={arch}, rope_perm={do_rope_perm})",
                flush=True,
            )

        # Match HF adapter module keys -> exact GGUF tensor names
        matched: list[tuple[str, str, dict[str, np.ndarray]]] = []
        skipped: list[str] = []
        for hf_mod, ba in sorted(pairs.items()):
            hf_wname = hf_mod if hf_mod.endswith(".weight") else f"{hf_mod}.weight"
            gguf_name = hf_to_gguf_name(hf_wname)
            if gguf_name not in idx.tensors:
                skipped.append(hf_wname)
                continue
            if layer_filter is not None:
                m_lyr = re.match(r"^blk\.(\d+)\.", gguf_name)
                if m_lyr and int(m_lyr.group(1)) not in layer_filter:
                    continue
            matched.append((hf_wname, gguf_name, ba))

        step_rets: list[float] = []
        step_changed: list[float] = []
        step_shrunk = 0
        step_grown = 0
        tensor_logs: list[dict[str, Any]] = []

        # Stream ONE tensor at a time directly in the destination shard(s)
        for t_idx, (hf_wname, gname, ba) in enumerate(matched):
            tinfo: GGUFTensorInfo = idx.tensors[gname]
            shard_file = dst_shards[tinfo.shard_index]
            B = ba["B"]
            A = ba["A"]
            if do_rope_perm and gname.endswith(".attn_q.weight"):
                B = _permute_llama_rope_rows(B, n_heads)
            elif do_rope_perm and gname.endswith(".attn_k.weight"):
                B = _permute_llama_rope_rows(B, n_heads_kv)
            delta_W = (np.float32(lora_scale) * (B @ A)).astype(np.float32)

            with shard_file.open("r+b") as f:
                f.seek(tinfo.absolute_offset)
                raw = f.read(tinfo.nbytes)
                mod_key = hf_wname[:-7] if hf_wname.endswith(".weight") else hf_wname
                sub_v = hb_bank[mod_key]["V_mu"] if mod_key in hb_bank else None
                new_raw, mt = merge_delta_into_ggml_bytes(
                    raw,
                    tinfo.dims,
                    tinfo.type_id,
                    delta_W,
                    mode=mode,
                    seed=int(seed) + step_idx * 10007 + t_idx,
                    lora_B=B,
                    lora_A=A,
                    lora_scale=lora_scale,
                    stay_alpha=stay_alpha,
                    lam_sig=lam_sig,
                    subspace_v=sub_v,
                )
                f.seek(tinfo.absolute_offset)
                f.write(new_raw)

            step_rets.append(mt["wt_subspace_ret_pct"])
            step_changed.append(mt["changed_weights_pct"])
            step_shrunk += int(mt["shrunk_scale_blocks"])
            step_grown += int(mt["grown_scale_blocks"])
            quant_counts[mt["ggml_type"]] = quant_counts.get(mt["ggml_type"], 0) + 1
            tensor_logs.append({"gguf_tensor": gname, "hf_tensor": hf_wname, **mt})
            if mt.get("grown_subblocks_pct", 0.0) >= 10.0:
                msg = (
                    f"High sub-block overflow ({mt['grown_subblocks_pct']:.1f}% of sub-blocks) on {gname}. "
                    "If this GGUF was pre-scaled with AWQ/SmoothQuant (e.g. certain official vendor GGUF repos), "
                    "standard HF LoRA channels will not match its rescaled weights; use a standard llama.cpp GGUF "
                    "(e.g. bartowski/unsloth) or convert from unscaled weights."
                )
                warnings.append(msg)
                if verbose:
                    print(f"  [WARNING] {msg}", flush=True)

            if verbose and ((t_idx + 1) % 28 == 0 or (t_idx + 1) == len(matched)):
                print(
                    f"  [{t_idx + 1:3d}/{len(matched):3d}] {gname:26s} ({mt['ggml_type']:5s}) "
                    f"wt_ret={mt['wt_subspace_ret_pct']:6.2f}% changed={mt['changed_weights_pct']:5.2f}% "
                    f"shrunk={mt['shrunk_scale_blocks']} grown={mt['grown_scale_blocks']} ({mt['elapsed_sec']:.2f}s)",
                    flush=True,
                )

        total_merged += len(matched)
        total_shrunk += step_shrunk
        total_grown += step_grown
        all_rets.extend(step_rets)
        all_changed.extend(step_changed)
        adapter_reports.append({
            "step": step_idx + 1,
            "adapter": ameta,
            "merged_tensors": len(matched),
            "skipped_tensors": len(skipped),
            "mean_wt_subspace_ret_pct": round(float(np.mean(step_rets)), 2) if step_rets else 0.0,
            "mean_changed_weights_pct": round(float(np.mean(step_changed)), 3) if step_changed else 0.0,
            "shrunk_scale_blocks": step_shrunk,
            "grown_scale_blocks": step_grown,
            "tensors": tensor_logs,
        })

    # Verify exact byte-size preservation on all output shards
    size_ok = all(s.stat().st_size == d.stat().st_size for s, d in zip(src_shards, dst_shards))
    receipt: dict[str, Any] = {
        "schema_version": "cortex.gguf_inplace_merge.v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "base_gguf": str(base_path.name),
        "output_gguf": [str(p.name) for p in dst_shards],
        "architecture": arch,
        "rope_permuted": do_rope_perm,
        "mode": mode,
        "seed": int(seed),
        "layers_filter": layers or "all",
        "gpu_vram_mb": 0.0,
        "total_merged_tensors": total_merged,
        "quant_type_breakdown": quant_counts,
        "mean_wt_subspace_ret_pct": round(float(np.mean(all_rets)), 2) if all_rets else 0.0,
        "mean_changed_weights_pct": round(float(np.mean(all_changed)), 3) if all_changed else 0.0,
        "total_shrunk_scales": total_shrunk,
        "total_grown_scales": total_grown,
        "exact_file_size_preserved": size_ok,
        "warnings": warnings,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "adapters": adapter_reports,
    }
    receipt["sha256"] = hashlib.sha256(
        json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return receipt
