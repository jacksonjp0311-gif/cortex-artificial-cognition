"""
CORTEX Dual-Constraint Error-Feedback Quantized Nullspace Encoder
(`cortex_lab/fp8_nullspace_encoder.py`)
=================================================================
Pure NumPy (0 MB GPU VRAM, zero PyTorch required) quantization-aware nullspace encoder
supporting BOTH:
  1. Native Block-FP8 E4M3FN + [32x32] UE8M0 (`encode_fp8_nullspace_error_feedback`)
  2. Native 4-Bit MXFP4 E2M1 + [1x32] UE8M0 (`encode_mxfp4_nullspace_error_feedback`)

Solves TWO opposing low-bit surgery failure modes simultaneously via column-decoupled
vectorized coordinate descent:

    J(W_q) = ||W_q - W_ideal||_F^2
           + lam_prot * ||Q_prot^T (W_q - W_base)||_F^2      (Nullspace Lock: kills FP8/MXFP4 re-injection)
           + lam_sig  * ||U_sig^T  (W_q - W_ideal)||_F^2     (Signal Lock: kills 4-bit quantization snap-back)

Guarantees:
  - Strict +-ulp_radius codebook step bound (default 1 ULP)
  - 0 shrunk UE8M0 block/group scales
  - 100% pure CPU NumPy, 0.0 MB GPU VRAM, strictly zero AI dashes.
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np

BLOCK_SIZE = 32
MXFP4_GROUP_SIZE = 32


# --------------------------------------------------------------------------- FP8 E4M3FN Codebook
def _build_e4m3fn_codebook() -> np.ndarray:
    vals = np.empty(256, dtype=np.float32)
    for code in range(256):
        sign = -1.0 if (code & 0x80) else 1.0
        exp = (code >> 3) & 0x0F
        mant = code & 0x07
        if exp == 0:
            val = np.float32(mant) * np.float32(2.0 ** -9)
        elif exp == 0x0F and mant == 0x07:
            val = np.float32(np.nan)
        else:
            val = np.float32(1.0 + mant / 8.0) * np.float32(2.0 ** (exp - 7))
        vals[code] = np.float32(sign) * val
    return vals


E4M3FN_CODEBOOK = _build_e4m3fn_codebook()
_FINITE_CODES = np.flatnonzero(np.isfinite(E4M3FN_CODEBOOK)).astype(np.uint8)
_SORT_ORDER = np.argsort(E4M3FN_CODEBOOK[_FINITE_CODES], kind="stable")
_SORTED_CODES = _FINITE_CODES[_SORT_ORDER]
_SORTED_VALUES = E4M3FN_CODEBOOK[_SORTED_CODES]
_MAX_E4M3FN = float(_SORTED_VALUES[-1])  # 448.0


# --------------------------------------------------------------------------- MXFP4 E2M1 Codebook
E2M1_CODEBOOK = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)
# Deduplicate -0.0 (keep positive 0x0 as canonical zero in sorted search table: 15 distinct values)
_MX_UNIQUE_CODES = np.array([15, 14, 13, 12, 11, 10, 9, 0, 1, 2, 3, 4, 5, 6, 7], dtype=np.uint8)
_MX_SORTED_VALUES = E2M1_CODEBOOK[_MX_UNIQUE_CODES]
_MAX_E2M1 = 6.0


def ue8m0_to_float(scales: np.ndarray) -> np.ndarray:
    raw = np.ascontiguousarray(scales).view(np.uint8)
    return np.exp2(raw.astype(np.float32) - np.float32(127.0))


def _expanded_scales_2d(scales: np.ndarray, rows: int, cols: int) -> np.ndarray:
    sv = ue8m0_to_float(scales)
    return np.repeat(np.repeat(sv, BLOCK_SIZE, axis=0), BLOCK_SIZE, axis=1)[:rows, :cols]


def _expanded_scales_1d(scales: np.ndarray, rows: int, cols: int, group_size: int = MXFP4_GROUP_SIZE) -> np.ndarray:
    sv = ue8m0_to_float(scales)
    return np.repeat(sv, group_size, axis=1)[:rows, :cols]


def decode_fp8_e4m3_ue8m0(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Decode native DeepSeek-V4.1 block-FP8 E4M3FN codes + [32x32] UE8M0 scales to float32."""
    c = np.ascontiguousarray(codes).view(np.uint8)
    s = np.ascontiguousarray(scales).view(np.uint8)
    rows, cols = c.shape
    return E4M3FN_CODEBOOK[c] * _expanded_scales_2d(s, rows, cols)


def decode_mxfp4_e2m1_ue8m0(packed: np.ndarray, scales: np.ndarray, group_size: int = MXFP4_GROUP_SIZE) -> np.ndarray:
    """Decode native packed MXFP4 (2 E2M1 nibbles/byte along axis=-1) + [rows, cols//32] UE8M0 scales."""
    raw = np.ascontiguousarray(packed).view(np.uint8)
    rows, half_cols = raw.shape
    cols = half_cols * 2
    nibbles = np.empty((rows, cols), dtype=np.uint8)
    nibbles[:, 0::2] = raw & 0x0F
    nibbles[:, 1::2] = (raw >> 4) & 0x0F
    return E2M1_CODEBOOK[nibbles] * _expanded_scales_1d(scales, rows, cols, group_size=group_size)


def pack_mxfp4_nibbles(nibbles: np.ndarray) -> np.ndarray:
    n = np.ascontiguousarray(nibbles, dtype=np.uint8)
    if n.ndim != 2 or (n.shape[1] % 2) != 0:
        raise ValueError(f"MXFP4 nibbles must be 2D with even cols, got {n.shape}")
    lo = n[:, 0::2] & 0x0F
    hi = (n[:, 1::2] & 0x0F) << 4
    return (lo | hi).astype(np.uint8)


def unpack_mxfp4_nibbles(packed: np.ndarray) -> np.ndarray:
    raw = np.ascontiguousarray(packed).view(np.uint8)
    out = np.empty((raw.shape[0], raw.shape[1] * 2), dtype=np.uint8)
    out[:, 0::2] = raw & 0x0F
    out[:, 1::2] = (raw >> 4) & 0x0F
    return out


def compute_ue8m0_scales(
    values: np.ndarray,
    *,
    minimum_scales: np.ndarray | None = None,
) -> np.ndarray:
    """Compute covering [32x32] UE8M0 power-of-two block scales for FP8 E4M3FN (0 shrunk)."""
    arr = np.asarray(values, dtype=np.float32)
    rows, cols = arr.shape
    rb = (rows + BLOCK_SIZE - 1) // BLOCK_SIZE
    cb = (cols + BLOCK_SIZE - 1) // BLOCK_SIZE
    pad_r = rb * BLOCK_SIZE - rows
    pad_c = cb * BLOCK_SIZE - cols
    padded = (
        np.pad(np.abs(arr), ((0, pad_r), (0, pad_c)), mode="constant", constant_values=0.0)
        if (pad_r or pad_c)
        else np.abs(arr)
    )
    blk_max = padded.reshape(rb, BLOCK_SIZE, cb, BLOCK_SIZE).max(axis=(1, 3))
    safe = np.maximum(blk_max, np.float32(1e-30))
    exp_raw = np.ceil(np.log2(safe / np.float32(_MAX_E4M3FN))).astype(np.int32) + 127
    exp_u8 = np.clip(exp_raw, 1, 254).astype(np.uint8)
    if minimum_scales is not None:
        exp_u8 = np.maximum(exp_u8, np.ascontiguousarray(minimum_scales).view(np.uint8))
    return exp_u8


def compute_mxfp4_ue8m0_scales(
    values: np.ndarray,
    *,
    minimum_scales: np.ndarray | None = None,
    group_size: int = MXFP4_GROUP_SIZE,
) -> np.ndarray:
    """Compute covering [rows, cols // group_size] UE8M0 group scales for 4-bit MXFP4 E2M1."""
    arr = np.asarray(values, dtype=np.float32)
    rows, cols = arr.shape
    cb = (cols + group_size - 1) // group_size
    pad_c = cb * group_size - cols
    padded = np.pad(np.abs(arr), ((0, 0), (0, pad_c)), mode="constant", constant_values=0.0) if pad_c else np.abs(arr)
    grp_max = padded.reshape(rows, cb, group_size).max(axis=2)
    safe = np.maximum(grp_max, np.float32(1e-30))
    exp_raw = np.ceil(np.log2(safe / np.float32(_MAX_E2M1))).astype(np.int32) + 127
    exp_u8 = np.clip(exp_raw, 1, 254).astype(np.uint8)
    if minimum_scales is not None:
        exp_u8 = np.maximum(exp_u8, np.ascontiguousarray(minimum_scales).view(np.uint8))
    return exp_u8


def _nearest_and_neighbor_indices(
    normalized: np.ndarray,
    sorted_values: np.ndarray,
    codebook_full: np.ndarray,
    original_codes: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return sorted-codebook indices (idx_near, idx_alt) where idx_alt is opposite-side 1-ULP neighbor."""
    flat = normalized.reshape(-1)
    n_lut = len(sorted_values)
    pos = np.searchsorted(sorted_values, flat, side="left")
    lo = np.clip(pos - 1, 0, n_lut - 1)
    hi = np.clip(pos, 0, n_lut - 1)
    err_lo = np.abs(flat - sorted_values[lo])
    err_hi = np.abs(flat - sorted_values[hi])
    pick_hi = err_hi < err_lo
    idx_near = np.where(pick_hi, hi, lo)
    idx_alt = np.where(pick_hi, lo, hi)

    same = idx_alt == idx_near
    if np.any(same):
        step = np.where(flat >= sorted_values[idx_near], 1, -1)
        idx_alt = np.where(same, np.clip(idx_near + step, 0, n_lut - 1), idx_alt)

    if original_codes is not None:
        orig_u8 = np.ascontiguousarray(original_codes).view(np.uint8).reshape(-1)
        orig_v = codebook_full[orig_u8]
        best_err = np.where(pick_hi, err_hi, err_lo)
        tied = np.abs(flat - orig_v) == best_err
        if np.any(tied):
            orig_pos = np.clip(np.searchsorted(sorted_values, orig_v[tied], side="left"), 0, n_lut - 1)
            idx_near[tied] = orig_pos

    return idx_near.reshape(normalized.shape), idx_alt.reshape(normalized.shape)


def encode_fp8_nearest(
    values: np.ndarray,
    scales: np.ndarray,
    *,
    original_codes: np.ndarray | None = None,
    row_chunk: int = 256,
) -> np.ndarray:
    """Standard nearest-code block-FP8 E4M3FN encoding on fixed UE8M0 scales."""
    arr = np.asarray(values, dtype=np.float32)
    rows, cols = arr.shape
    sc_exp = _expanded_scales_2d(scales, rows, cols)
    out = np.empty((rows, cols), dtype=np.uint8)
    for start in range(0, rows, row_chunk):
        stop = min(start + row_chunk, rows)
        norm = arr[start:stop] / sc_exp[start:stop]
        orig = None if original_codes is None else original_codes[start:stop]
        idx_near, _ = _nearest_and_neighbor_indices(norm, _SORTED_VALUES, E4M3FN_CODEBOOK, original_codes=orig)
        out[start:stop] = _SORTED_CODES[idx_near]
    return out


def encode_mxfp4_nearest(
    values: np.ndarray,
    scales: np.ndarray,
    *,
    original_nibbles: np.ndarray | None = None,
    group_size: int = MXFP4_GROUP_SIZE,
    row_chunk: int = 256,
) -> np.ndarray:
    """Standard nearest-code 4-bit MXFP4 E2M1 encoding (returns packed uint8 bytes)."""
    arr = np.asarray(values, dtype=np.float32)
    rows, cols = arr.shape
    sc_exp = _expanded_scales_1d(scales, rows, cols, group_size=group_size)
    nibbles = np.empty((rows, cols), dtype=np.uint8)
    for start in range(0, rows, row_chunk):
        stop = min(start + row_chunk, rows)
        norm = arr[start:stop] / sc_exp[start:stop]
        orig = None if original_nibbles is None else original_nibbles[start:stop]
        idx_near, _ = _nearest_and_neighbor_indices(norm, _MX_SORTED_VALUES, E2M1_CODEBOOK, original_codes=orig)
        nibbles[start:stop] = _MX_UNIQUE_CODES[idx_near]
    return pack_mxfp4_nibbles(nibbles)


def _orthonorm_cols(M: np.ndarray | None, rows: int) -> np.ndarray:
    if M is None:
        return np.zeros((rows, 0), dtype=np.float64)
    arr = np.asarray(M, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(rows, 1)
    if arr.shape[0] != rows:
        raise ValueError(f"Subspace matrix must have {rows} rows, got {arr.shape}")
    if arr.shape[1] == 0:
        return np.zeros((rows, 0), dtype=np.float64)
    Q, _ = np.linalg.qr(arr, mode="reduced")
    return Q


def _dual_constraint_coordinate_descent(
    Wb: np.ndarray,
    Wi: np.ndarray,
    sc_exp: np.ndarray,
    sorted_values: np.ndarray,
    sorted_codes: np.ndarray,
    codebook_full: np.ndarray,
    Q_prot: np.ndarray | None,
    U_sig: np.ndarray | None,
    *,
    original_codes: np.ndarray | None,
    lam_prot: float,
    lam_sig: float,
    max_sweeps: int,
    ulp_radius: int,
    format_name: str,
    shrunk_scales: int,
    grown_scales: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    t0 = time.perf_counter()
    rows, cols = Wb.shape
    Qp = _orthonorm_cols(Q_prot, rows)
    Us = _orthonorm_cols(U_sig, rows)
    kp = int(Qp.shape[1])
    ks = int(Us.shape[1])
    n_lut = len(sorted_values)

    idx_near = np.empty((rows, cols), dtype=np.int16)
    idx_alt = np.empty((rows, cols), dtype=np.int16)
    row_chunk = 256
    for start in range(0, rows, row_chunk):
        stop = min(start + row_chunk, rows)
        norm = Wi[start:stop] / sc_exp[start:stop]
        orig = None if original_codes is None else original_codes[start:stop]
        i0, i1 = _nearest_and_neighbor_indices(norm, sorted_values, codebook_full, original_codes=orig)
        idx_near[start:stop] = i0.astype(np.int16)
        idx_alt[start:stop] = i1.astype(np.int16)

    W_near = sorted_values[idx_near] * sc_exp
    ideal_dW = Wi - Wb
    nearest_quant_frob = float(np.linalg.norm(W_near - Wi))
    ideal_dW_frob = float(np.linalg.norm(ideal_dW))

    Qp32 = Qp.astype(np.float32)
    Us32 = Us.astype(np.float32)
    base_prot_frob = float(np.linalg.norm(Qp32.T @ Wb)) if kp > 0 else 0.0
    ideal_prot_frob = float(np.linalg.norm(Qp32.T @ ideal_dW)) if kp > 0 else 0.0
    ideal_sig_frob = float(np.linalg.norm(Us32.T @ ideal_dW)) if ks > 0 else 0.0

    R_prot = (Qp32.T @ (W_near - Wb)).astype(np.float64) if kp > 0 else np.zeros((0, cols), dtype=np.float64)
    R_sig = (Us32.T @ (W_near - Wi)).astype(np.float64) if ks > 0 else np.zeros((0, cols), dtype=np.float64)
    nearest_prot_frob = float(np.linalg.norm(R_prot))
    nearest_sig_err_frob = float(np.linalg.norm(R_sig))

    # Nearest signal retention (ratio of projected dW along U_sig vs ideal)
    nearest_sig_ret_pct = 100.0
    if ks > 0 and ideal_sig_frob > 1e-12:
        near_sig_proj = float(np.sum((Us32.T @ (W_near - Wb)).astype(np.float64) * (Us32.T @ ideal_dW).astype(np.float64)))
        nearest_sig_ret_pct = 100.0 * near_sig_proj / (ideal_sig_frob ** 2)

    rad = max(1, int(ulp_radius))
    idx_cur = idx_near.copy()
    sweeps_run = 0
    sweep_history: list[dict[str, Any]] = []

    use_prot = kp > 0 and lam_prot > 0.0
    use_sig = ks > 0 and lam_sig > 0.0

    if use_prot or use_sig:
        qp_n2 = np.sum(Qp ** 2, axis=1) if use_prot else np.zeros(rows, dtype=np.float64)
        us_n2 = np.sum(Us ** 2, axis=1) if use_sig else np.zeros(rows, dtype=np.float64)
        lev = (lam_prot * qp_n2) + (lam_sig * us_n2)
        row_order = np.argsort(-lev)

        for sw in range(max(1, int(max_sweeps))):
            sweeps_run += 1
            sw_flips = 0
            for i in row_order:
                if float(lev[i]) < 1e-12:
                    continue
                sc_row = sc_exp[i].astype(np.float64)
                wi_row = Wi[i].astype(np.float64)
                ic = idx_cur[i]
                v_cur = sorted_values[ic].astype(np.float64) * sc_row
                e_cur = v_cur - wi_row
                e_cur_sq = e_cur * e_cur

                qp_row = Qp[i] if use_prot else None
                us_row = Us[i] if use_sig else None
                proj_p = (qp_row @ R_prot) if use_prot else None
                proj_s = (us_row @ R_sig) if use_sig else None
                qpn2 = float(qp_n2[i])
                usn2 = float(us_n2[i])

                if rad == 1:
                    ia = np.where(ic == idx_near[i], idx_alt[i], idx_near[i])
                    v_alt = sorted_values[ia].astype(np.float64) * sc_row
                    d = v_alt - v_cur
                    e_alt = v_alt - wi_row
                    dJ = e_alt * e_alt - e_cur_sq
                    if use_prot:
                        dJ = dJ + lam_prot * (2.0 * d * proj_p + (d * d) * qpn2)
                    if use_sig:
                        dJ = dJ + lam_sig * (2.0 * d * proj_s + (d * d) * usn2)
                    mask = dJ < -1e-13
                    if np.any(mask):
                        d_sel = np.where(mask, d, 0.0)
                        idx_cur[i] = np.where(mask, ia, ic)
                        if use_prot:
                            R_prot += np.outer(qp_row, d_sel)
                        if use_sig:
                            R_sig += np.outer(us_row, d_sel)
                        sw_flips += int(mask.sum())
                else:
                    lo_i = np.clip(idx_near[i].astype(np.int32) - rad, 0, n_lut - 1)
                    hi_i = np.clip(idx_near[i].astype(np.int32) + rad, 0, n_lut - 1)
                    best_dJ = np.zeros(cols, dtype=np.float64)
                    best_i = ic.copy()
                    best_d = np.zeros(cols, dtype=np.float64)
                    for offset in range(-rad, rad + 1):
                        cand = np.clip(idx_near[i].astype(np.int32) + offset, lo_i, hi_i)
                        v_cand = sorted_values[cand].astype(np.float64) * sc_row
                        d = v_cand - v_cur
                        e_cand = v_cand - wi_row
                        dJ = e_cand * e_cand - e_cur_sq
                        if use_prot:
                            dJ = dJ + lam_prot * (2.0 * d * proj_p + (d * d) * qpn2)
                        if use_sig:
                            dJ = dJ + lam_sig * (2.0 * d * proj_s + (d * d) * usn2)
                        better = dJ < (best_dJ - 1e-13)
                        if np.any(better):
                            best_dJ = np.where(better, dJ, best_dJ)
                            best_i = np.where(better, cand.astype(np.int16), best_i)
                            best_d = np.where(better, d, best_d)
                    changed = best_i != ic
                    if np.any(changed):
                        d_sel = np.where(changed, best_d, 0.0)
                        idx_cur[i] = best_i
                        if use_prot:
                            R_prot += np.outer(qp_row, d_sel)
                        if use_sig:
                            R_sig += np.outer(us_row, d_sel)
                        sw_flips += int(changed.sum())

            cur_leak = float(np.linalg.norm(R_prot)) if kp > 0 else 0.0
            cur_sig_err = float(np.linalg.norm(R_sig)) if ks > 0 else 0.0
            sweep_history.append({
                "sweep": sw + 1,
                "flips": sw_flips,
                "prot_leak_frob": round(cur_leak, 6),
                "prot_rel_l2_pct": round(100.0 * cur_leak / max(base_prot_frob, 1e-12), 5) if kp > 0 else 0.0,
                "sig_err_frob": round(cur_sig_err, 6),
            })
            if sw_flips == 0:
                break

    raw_codes = sorted_codes[idx_cur]
    W_final = sorted_values[idx_cur] * sc_exp
    dW_final = W_final - Wb
    final_quant_frob = float(np.linalg.norm(W_final - Wi))
    final_prot_frob = float(np.linalg.norm(Qp32.T @ dW_final)) if kp > 0 else 0.0
    final_sig_err_frob = float(np.linalg.norm(Us32.T @ (W_final - Wi))) if ks > 0 else 0.0
    final_dW_frob = float(np.linalg.norm(dW_final))

    final_sig_ret_pct = 100.0
    if ks > 0 and ideal_sig_frob > 1e-12:
        fin_sig_proj = float(np.sum((Us32.T @ dW_final).astype(np.float64) * (Us32.T @ ideal_dW).astype(np.float64)))
        final_sig_ret_pct = 100.0 * fin_sig_proj / (ideal_sig_frob ** 2)

    dW_cos = float(np.sum(dW_final.astype(np.float64) * ideal_dW.astype(np.float64))) / max(
        final_dW_frob * ideal_dW_frob, 1e-12
    )
    flipped_cnt = int((idx_cur != idx_near).sum())
    total_elems = rows * cols
    reduction_x = nearest_prot_frob / max(final_prot_frob, 1e-12) if kp > 0 else 1.0
    sig_err_drop_x = nearest_sig_err_frob / max(final_sig_err_frob, 1e-12) if ks > 0 else 1.0
    quant_overhead_pct = 100.0 * (final_quant_frob - nearest_quant_frob) / max(nearest_quant_frob, 1e-12)

    metrics: dict[str, Any] = {
        "format": format_name,
        "shape": [rows, cols],
        "protected_dim": kp,
        "signal_dim": ks,
        "lam": float(lam_prot),
        "lam_prot": float(lam_prot),
        "lam_sig": float(lam_sig),
        "ulp_radius": int(rad),
        "sweeps_run": sweeps_run,
        "shrunk_scale_blocks": shrunk_scales,
        "grown_scale_blocks": grown_scales,
        "ideal_fp64_prot_leak_frob": round(ideal_prot_frob, 8),
        "nearest_fp8_prot_leak_frob": round(nearest_prot_frob, 6),
        "encoded_fp8_prot_leak_frob": round(final_prot_frob, 6),
        "nearest_fp8_prot_rel_l2_pct": round(100.0 * nearest_prot_frob / max(base_prot_frob, 1e-12), 5) if kp > 0 else 0.0,
        "encoded_fp8_prot_rel_l2_pct": round(100.0 * final_prot_frob / max(base_prot_frob, 1e-12), 5) if kp > 0 else 0.0,
        "leak_reduction_factor_x": round(reduction_x, 2),
        "nearest_sig_retention_pct": round(nearest_sig_ret_pct, 3),
        "encoded_sig_retention_pct": round(final_sig_ret_pct, 3),
        "nearest_sig_err_frob": round(nearest_sig_err_frob, 6),
        "encoded_sig_err_frob": round(final_sig_err_frob, 6),
        "sig_err_reduction_factor_x": round(sig_err_drop_x, 2),
        "nearest_quant_frob": round(nearest_quant_frob, 5),
        "encoded_quant_frob": round(final_quant_frob, 5),
        "quant_frob_overhead_pct": round(quant_overhead_pct, 3),
        "ideal_dW_frob": round(ideal_dW_frob, 5),
        "encoded_dW_frob": round(final_dW_frob, 5),
        "dW_cosine_to_ideal": round(dW_cos, 6),
        "flipped_codes_count": flipped_cnt,
        "flipped_codes_pct": round(100.0 * flipped_cnt / max(total_elems, 1), 3),
        "sweep_history": sweep_history,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    return raw_codes, metrics


def encode_fp8_nullspace_error_feedback(
    W_base: np.ndarray,
    W_ideal: np.ndarray,
    Q_prot: np.ndarray,
    *,
    U_sig: np.ndarray | None = None,
    base_scales: np.ndarray | None = None,
    original_codes: np.ndarray | None = None,
    lam: float = 200.0,
    lam_sig: float = 0.0,
    max_sweeps: int = 4,
    ulp_radius: int = 1,
    preserve_scale_floor: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Dual-Constraint Error-Feedback Block-FP8 E4M3FN + [32x32] UE8M0 Encoder."""
    Wb = np.asarray(W_base, dtype=np.float32)
    Wi = np.asarray(W_ideal, dtype=np.float32)
    if Wb.ndim != 2 or Wi.shape != Wb.shape:
        raise ValueError(f"W_base {Wb.shape} and W_ideal {Wi.shape} must be matching 2D matrices")
    min_sc = base_scales if (preserve_scale_floor and base_scales is not None) else None
    scales_u8 = compute_ue8m0_scales(Wi, minimum_scales=min_sc)
    shrunk = int((scales_u8.astype(np.int16) - base_scales.astype(np.int16) < 0).sum()) if base_scales is not None else 0
    grown = int((scales_u8.astype(np.int16) - base_scales.astype(np.int16) > 0).sum()) if base_scales is not None else 0
    sc_exp = _expanded_scales_2d(scales_u8, Wb.shape[0], Wb.shape[1])

    codes_u8, metrics = _dual_constraint_coordinate_descent(
        Wb, Wi, sc_exp, _SORTED_VALUES, _SORTED_CODES, E4M3FN_CODEBOOK,
        Q_prot, U_sig,
        original_codes=original_codes,
        lam_prot=float(lam), lam_sig=float(lam_sig),
        max_sweeps=max_sweeps, ulp_radius=ulp_radius,
        format_name="FP8_E4M3FN_UE8M0_32x32",
        shrunk_scales=shrunk, grown_scales=grown,
    )
    return codes_u8, scales_u8, metrics


def encode_mxfp4_nullspace_error_feedback(
    W_base: np.ndarray,
    W_ideal: np.ndarray,
    Q_prot: np.ndarray,
    *,
    U_sig: np.ndarray | None = None,
    base_scales: np.ndarray | None = None,
    original_packed: np.ndarray | None = None,
    lam_prot: float = 200.0,
    lam_sig: float = 200.0,
    max_sweeps: int = 4,
    ulp_radius: int = 1,
    group_size: int = MXFP4_GROUP_SIZE,
    preserve_scale_floor: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """
    Dual-Constraint Error-Feedback Native 4-Bit MXFP4 (E2M1 + [1x32] UE8M0) Encoder.
    Simultaneously defeats 4-bit quantization snap-back (via U_sig lock) and
    protected-subspace rounding re-injection (via Q_prot lock).
    Returns `(packed_uint8_codes, ue8m0_scales_u8, metrics)`.
    """
    Wb = np.asarray(W_base, dtype=np.float32)
    Wi = np.asarray(W_ideal, dtype=np.float32)
    if Wb.ndim != 2 or Wi.shape != Wb.shape:
        raise ValueError(f"W_base {Wb.shape} and W_ideal {Wi.shape} must be matching 2D matrices")
    min_sc = base_scales if (preserve_scale_floor and base_scales is not None) else None
    scales_u8 = compute_mxfp4_ue8m0_scales(Wi, minimum_scales=min_sc, group_size=group_size)
    shrunk = int((scales_u8.astype(np.int16) - base_scales.astype(np.int16) < 0).sum()) if base_scales is not None else 0
    grown = int((scales_u8.astype(np.int16) - base_scales.astype(np.int16) > 0).sum()) if base_scales is not None else 0
    sc_exp = _expanded_scales_1d(scales_u8, Wb.shape[0], Wb.shape[1], group_size=group_size)
    orig_nib = unpack_mxfp4_nibbles(original_packed) if original_packed is not None else None

    nibbles, metrics = _dual_constraint_coordinate_descent(
        Wb, Wi, sc_exp, _MX_SORTED_VALUES, _MX_UNIQUE_CODES, E2M1_CODEBOOK,
        Q_prot, U_sig,
        original_codes=orig_nib,
        lam_prot=float(lam_prot), lam_sig=float(lam_sig),
        max_sweeps=max_sweeps, ulp_radius=ulp_radius,
        format_name="MXFP4_E2M1_UE8M0_1x32",
        shrunk_scales=shrunk, grown_scales=grown,
    )
    return pack_mxfp4_nibbles(nibbles), scales_u8, metrics
