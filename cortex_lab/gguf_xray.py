"""
CORTEX Frontier GGUF Weight X-Ray Engine (`cortex_lab/gguf_xray.py`)
====================================================================
Pure-Python + NumPy zero-download cryptographic, quantization, and spectral
weight-diff instrument for **GGUF v2/v3 quantized models** (local single-file,
local multi-shard, AND remote Hugging Face `.gguf` over HTTP `Range` requests).

Capabilities:
  1. **Zero-Download Remote HTTP Range & Local Seek GGUF v2/v3 Parser:**
     Parses headers, architecture metadata, embedded tokenizer vocabulary, and
     complete tensor offset tables (including multi-shard `*-00001-of-0000N.gguf`
     collections) without downloading or RAM-loading the full file.
  2. **Bit-Exact Vectorized NumPy GGML Block Dequantizers:**
     - Unquantized: `F32`, `F16`, `BF16`
     - Legacy blocks: `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q8_1`
     - K-Quants (super-blocks of 256): `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`
     - FP4 block: `MXFP4` (`GGML_TYPE_MXFP4 = 39`, UE8M0 + E2M1)
  3. **Canonical Cross-Format Tensor Mapping (`GGUF <-> Hugging Face Safetensors`):**
     Automatically aligns `blk.{L}.attn_output.weight` <-> `model.layers.{L}.self_attn.o_proj.weight`,
     `blk.{L}.ffn_down.weight` <-> `model.layers.{L}.mlp.down_proj.weight`,
     `token_embd.weight` <-> `model.embed_tokens.weight`, `output.weight` <-> `lm_head.weight`, etc.
     Enables direct **GGUF vs. GGUF** AND **Safetensors (BF16/FP16/FP8) vs. GGUF (Q4_K/Q6_K/Q8_0)** X-Rays!
  4. **Single-Model GGUF Forensic Inventory & Quantization Profile:**
     Computes exact per-quant-type byte/parameter shares, effective bits-per-weight (BPW),
     and optional anchor-layer spectral participation ratio (`PR`) without live inference.
  5. **GGUF Native Static Logit-Lens Concept Decoder:**
     Uses the GGUF's own embedded `tokenizer.ggml.tokens`, `output.weight` (or tied
     `token_embd.weight`), and `output_norm.weight` to decode excised weight directions into
     human words — zero GPU and zero external tokenizer files required.
"""

from __future__ import annotations

import hashlib
import math
import re
import struct
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from cortex_lab.frontier_xray import (
    compute_tensor_delta_xray,
    decode_bf16_bytes,
    decompose_surgery_operator,
    fingerprint_merge_and_sparsity,
    http_get,
    svd_spectrum_summary,
)

# ---------------------------------------------------------------------------
# GGUF Metadata Value Types & GGML Tensor Quantization Specs
# ---------------------------------------------------------------------------

GGUF_MAGIC = b"GGUF"
GGUF_DEFAULT_ALIGNMENT = 32

# (name, block_size, type_size_bytes)
GGML_TYPES: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17),
}

SUPPORTED_DEQUANT_TYPES: set[int] = {0, 1, 2, 3, 6, 7, 8, 9, 10, 11, 12, 13, 14, 20, 24, 25, 26, 30, 39}

# Official llama.cpp kvalues_iq4nl lookup table
_IQ4_NL_LUT = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float32,
)

# Official llama.cpp kvalues_mxfp4 (2 * E2M1 so scale can use e-128, or exact E2M1 with e-127)
_MXFP4_E2M1_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def ggml_type_info(type_id: int) -> tuple[str, int, int]:
    return GGML_TYPES.get(int(type_id), (f"UNKNOWN_{type_id}", 1, 1))


def ggml_tensor_nbytes(dims: tuple[int, ...], type_id: int) -> int:
    """Compute exact byte length of a GGML tensor given GGUF `dims` (innermost first)."""
    _, block_size, type_size = ggml_type_info(type_id)
    n_elems = 1
    for d in dims:
        n_elems *= int(d)
    if n_elems == 0:
        return 0
    if block_size == 1:
        return n_elems * type_size
    if n_elems % block_size != 0:
        raise ValueError(f"Element count {n_elems} not divisible by GGML block_size {block_size} (type={type_id})")
    return (n_elems // block_size) * type_size


# ---------------------------------------------------------------------------
# Bit-Exact Vectorized NumPy GGML Dequantizers
# ---------------------------------------------------------------------------

def _unpack_k4_scales_mins(scales_bytes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized `get_scale_min_k4` for Q4_K / Q5_K (`scales_bytes`: `[N, 12]` uint8)."""
    q = scales_bytes.astype(np.uint16)
    sc = np.empty((q.shape[0], 8), dtype=np.float32)
    mn = np.empty((q.shape[0], 8), dtype=np.float32)
    # j = 0..3
    sc[:, 0:4] = (q[:, 0:4] & 63).astype(np.float32)
    mn[:, 0:4] = (q[:, 4:8] & 63).astype(np.float32)
    # j = 4..7
    sc[:, 4:8] = ((q[:, 8:12] & 0x0F) | ((q[:, 0:4] >> 6) << 4)).astype(np.float32)
    mn[:, 4:8] = ((q[:, 8:12] >> 4) | ((q[:, 4:8] >> 6) << 4)).astype(np.float32)
    return sc, mn


def dequantize_ggml_blocks(raw: bytes, dims_gguf: tuple[int, ...], type_id: int) -> np.ndarray:
    """
    Bit-exact vectorized NumPy dequantization of raw GGML tensor bytes into float32.

    Note on shape convention:
      GGUF stores `dims_gguf = (ne0, ne1, ...)` with `ne0` innermost (fastest-varying).
      NumPy C-contiguous shape is `tuple(reversed(dims_gguf))` — matching PyTorch/Safetensors
      `(out_features, in_features)` directly for 2D matrices!
    """
    np_shape = tuple(int(d) for d in reversed(dims_gguf))
    n_elems = int(math.prod(np_shape))
    if n_elems == 0:
        return np.empty(np_shape, dtype=np.float32)

    tname, block_size, type_size = ggml_type_info(type_id)
    expected_bytes = ggml_tensor_nbytes(dims_gguf, type_id)
    if len(raw) < expected_bytes:
        raise ValueError(f"Short read for {tname}: got {len(raw)} bytes, need {expected_bytes}")
    buf = memoryview(raw)[:expected_bytes]

    # --- Unquantized / integer primitives ---
    if type_id == 0:  # F32
        return np.frombuffer(buf, dtype="<f4").reshape(np_shape).copy()
    if type_id == 1:  # F16
        return np.frombuffer(buf, dtype="<f2").astype(np.float32).reshape(np_shape)
    if type_id == 30:  # BF16
        return decode_bf16_bytes(bytes(buf), np_shape)
    if type_id == 24:  # I8
        return np.frombuffer(buf, dtype="<i1").astype(np.float32).reshape(np_shape)
    if type_id == 25:  # I16
        return np.frombuffer(buf, dtype="<i2").astype(np.float32).reshape(np_shape)
    if type_id == 26:  # I32
        return np.frombuffer(buf, dtype="<i4").astype(np.float32).reshape(np_shape)

    n_blocks = n_elems // block_size
    b = np.frombuffer(buf, dtype=np.uint8).reshape(n_blocks, type_size)

    # --- Legacy 32-element blocks ---
    if type_id == 2:  # Q4_0: d(f16,2) + qs(u8,16)
        d = b[:, 0:2].copy().view("<f2").astype(np.float32)  # [N, 1]
        qs = b[:, 2:18]
        lo = (qs & 0x0F).astype(np.int16) - 8
        hi = (qs >> 4).astype(np.int16) - 8
        out = np.concatenate([lo, hi], axis=1).astype(np.float32) * d
        return out.reshape(np_shape)

    if type_id == 3:  # Q4_1: d(f16,2) + m(f16,2) + qs(u8,16)
        d = b[:, 0:2].copy().view("<f2").astype(np.float32)
        m = b[:, 2:4].copy().view("<f2").astype(np.float32)
        qs = b[:, 4:20]
        lo = (qs & 0x0F).astype(np.float32)
        hi = (qs >> 4).astype(np.float32)
        out = np.concatenate([lo, hi], axis=1) * d + m
        return out.reshape(np_shape)

    if type_id == 6:  # Q5_0: d(f16,2) + qh(u32,4) + qs(u8,16)
        d = b[:, 0:2].copy().view("<f2").astype(np.float32)
        qh = b[:, 2:6].copy().view("<u4")  # [N, 1]
        qs = b[:, 6:22]
        shifts_lo = np.arange(16, dtype=np.uint32)[None, :]
        shifts_hi = np.arange(16, 32, dtype=np.uint32)[None, :]
        xh0 = ((qh >> shifts_lo) & 1).astype(np.int16) << 4
        xh1 = ((qh >> shifts_hi) & 1).astype(np.int16) << 4
        x0 = ((qs & 0x0F).astype(np.int16) | xh0) - 16
        x1 = ((qs >> 4).astype(np.int16) | xh1) - 16
        out = np.concatenate([x0, x1], axis=1).astype(np.float32) * d
        return out.reshape(np_shape)

    if type_id == 7:  # Q5_1: d(f16,2) + m(f16,2) + qh(u32,4) + qs(u8,16)
        d = b[:, 0:2].copy().view("<f2").astype(np.float32)
        m = b[:, 2:4].copy().view("<f2").astype(np.float32)
        qh = b[:, 4:8].copy().view("<u4")
        qs = b[:, 8:24]
        shifts_lo = np.arange(16, dtype=np.uint32)[None, :]
        shifts_hi = np.arange(16, 32, dtype=np.uint32)[None, :]
        xh0 = ((qh >> shifts_lo) & 1).astype(np.int16) << 4
        xh1 = ((qh >> shifts_hi) & 1).astype(np.int16) << 4
        x0 = (qs & 0x0F).astype(np.int16) | xh0
        x1 = (qs >> 4).astype(np.int16) | xh1
        out = np.concatenate([x0, x1], axis=1).astype(np.float32) * d + m
        return out.reshape(np_shape)

    if type_id == 8:  # Q8_0: d(f16,2) + qs(i8,32)
        d = b[:, 0:2].copy().view("<f2").astype(np.float32)
        qs = b[:, 2:34].view(np.int8).astype(np.float32)
        return (qs * d).reshape(np_shape)

    if type_id == 9:  # Q8_1: d(f16,2) + s(f16,2) + qs(i8,32)
        d = b[:, 0:2].copy().view("<f2").astype(np.float32)
        qs = b[:, 4:36].view(np.int8).astype(np.float32)
        return (qs * d).reshape(np_shape)

    if type_id == 20:  # IQ4_NL: d(f16,2) + qs(u8,16)
        d = b[:, 0:2].copy().view("<f2").astype(np.float32)
        qs = b[:, 2:18]
        lo = _IQ4_NL_LUT[qs & 0x0F]
        hi = _IQ4_NL_LUT[qs >> 4]
        return (np.concatenate([lo, hi], axis=1) * d).reshape(np_shape)

    if type_id == 39:  # MXFP4: e(u8,1 UE8M0) + qs(u8,16 E2M1 low/high split)
        e = b[:, 0:1].astype(np.float32)
        sc = np.exp2(e - np.float32(127.0))
        qs = b[:, 1:17]
        lo = _MXFP4_E2M1_LUT[qs & 0x0F]
        hi = _MXFP4_E2M1_LUT[qs >> 4]
        return (np.concatenate([lo, hi], axis=1) * sc).reshape(np_shape)

    # --- K-Quant 256-element super-blocks ---
    if type_id == 10:  # Q2_K: scales(u8,16) + qs(u8,64) + d(f16,2) + dmin(f16,2)
        scales = b[:, 0:16]
        qs = b[:, 16:80]
        d = b[:, 80:82].copy().view("<f2").astype(np.float32)      # [N, 1]
        dmin = b[:, 82:84].copy().view("<f2").astype(np.float32)   # [N, 1]
        dl = d * (scales & 0x0F).astype(np.float32)                # [N, 16]
        ml = dmin * (scales >> 4).astype(np.float32)               # [N, 16]
        out = np.empty((n_blocks, 256), dtype=np.float32)
        is_idx = 0
        for half in range(2):
            q = qs[:, half * 32 : (half + 1) * 32]
            base = half * 128
            for step, shift in enumerate((0, 2, 4, 6)):
                y_off = base + step * 32
                out[:, y_off : y_off + 16] = dl[:, is_idx : is_idx + 1] * ((q[:, 0:16] >> shift) & 3).astype(np.float32) - ml[:, is_idx : is_idx + 1]
                is_idx += 1
                out[:, y_off + 16 : y_off + 32] = dl[:, is_idx : is_idx + 1] * ((q[:, 16:32] >> shift) & 3).astype(np.float32) - ml[:, is_idx : is_idx + 1]
                is_idx += 1
        return out.reshape(np_shape)

    if type_id == 11:  # Q3_K: hmask(u8,32) + qs(u8,64) + scales(u8,12) + d(f16,2)
        hmask = b[:, 0:32]
        qs = b[:, 32:96]
        sc_raw = b[:, 96:108].copy().view("<u4")  # [N, 3]
        d = b[:, 108:110].copy().view("<f2").astype(np.float32)
        km1 = np.uint32(0x03030303)
        km2 = np.uint32(0x0F0F0F0F)
        a0, a1, tmp = sc_raw[:, 0], sc_raw[:, 1], sc_raw[:, 2]
        aux = np.empty((n_blocks, 4), dtype=np.uint32)
        aux[:, 0] = (a0 & km2) | (((tmp >> 0) & km1) << 4)
        aux[:, 1] = (a1 & km2) | (((tmp >> 2) & km1) << 4)
        aux[:, 2] = ((a0 >> 4) & km2) | (((tmp >> 4) & km1) << 4)
        aux[:, 3] = ((a1 >> 4) & km2) | (((tmp >> 6) & km1) << 4)
        scales16 = aux.view(np.uint8).astype(np.int16) - 32  # [N, 16]
        dl = d * scales16.astype(np.float32)
        out = np.empty((n_blocks, 256), dtype=np.float32)
        is_idx = 0
        m_bit = 1
        for half in range(2):
            q = qs[:, half * 32 : (half + 1) * 32]
            base = half * 128
            for step, shift in enumerate((0, 2, 4, 6)):
                y_off = base + step * 32
                q_lo = ((q[:, 0:16] >> shift) & 3).astype(np.int16) - np.where((hmask[:, 0:16] & m_bit) != 0, 0, 4)
                out[:, y_off : y_off + 16] = dl[:, is_idx : is_idx + 1] * q_lo.astype(np.float32)
                is_idx += 1
                q_hi = ((q[:, 16:32] >> shift) & 3).astype(np.int16) - np.where((hmask[:, 16:32] & m_bit) != 0, 0, 4)
                out[:, y_off + 16 : y_off + 32] = dl[:, is_idx : is_idx + 1] * q_hi.astype(np.float32)
                is_idx += 1
                m_bit <<= 1
        return out.reshape(np_shape)

    if type_id == 12:  # Q4_K: d(f16,2) + dmin(f16,2) + scales(u8,12) + qs(u8,128)
        d = b[:, 0:2].copy().view("<f2").astype(np.float32)
        dmin = b[:, 2:4].copy().view("<f2").astype(np.float32)
        sc, mn = _unpack_k4_scales_mins(b[:, 4:16])
        qs = b[:, 16:144]
        out = np.empty((n_blocks, 256), dtype=np.float32)
        for g in range(4):
            q = qs[:, g * 32 : (g + 1) * 32]
            d1 = d * sc[:, 2 * g : 2 * g + 1]
            m1 = dmin * mn[:, 2 * g : 2 * g + 1]
            d2 = d * sc[:, 2 * g + 1 : 2 * g + 2]
            m2 = dmin * mn[:, 2 * g + 1 : 2 * g + 2]
            out[:, g * 64 : g * 64 + 32] = d1 * (q & 0x0F).astype(np.float32) - m1
            out[:, g * 64 + 32 : (g + 1) * 64] = d2 * (q >> 4).astype(np.float32) - m2
        return out.reshape(np_shape)

    if type_id == 13:  # Q5_K: d(f16,2) + dmin(f16,2) + scales(u8,12) + qh(u8,32) + qs(u8,128)
        d = b[:, 0:2].copy().view("<f2").astype(np.float32)
        dmin = b[:, 2:4].copy().view("<f2").astype(np.float32)
        sc, mn = _unpack_k4_scales_mins(b[:, 4:16])
        qh = b[:, 16:48]
        qs = b[:, 48:176]
        out = np.empty((n_blocks, 256), dtype=np.float32)
        for g in range(4):
            q = qs[:, g * 32 : (g + 1) * 32]
            u1 = 1 << (2 * g)
            u2 = 1 << (2 * g + 1)
            q1 = (q & 0x0F).astype(np.float32) + np.where((qh & u1) != 0, 16.0, 0.0).astype(np.float32)
            q2 = (q >> 4).astype(np.float32) + np.where((qh & u2) != 0, 16.0, 0.0).astype(np.float32)
            d1 = d * sc[:, 2 * g : 2 * g + 1]
            m1 = dmin * mn[:, 2 * g : 2 * g + 1]
            d2 = d * sc[:, 2 * g + 1 : 2 * g + 2]
            m2 = dmin * mn[:, 2 * g + 1 : 2 * g + 2]
            out[:, g * 64 : g * 64 + 32] = d1 * q1 - m1
            out[:, g * 64 + 32 : (g + 1) * 64] = d2 * q2 - m2
        return out.reshape(np_shape)

    if type_id == 14:  # Q6_K: ql(u8,128) + qh(u8,64) + scales(i8,16) + d(f16,2)
        ql = b[:, 0:128]
        qh = b[:, 128:192]
        sc = b[:, 192:208].view(np.int8).astype(np.float32)
        d = b[:, 208:210].copy().view("<f2").astype(np.float32)
        out = np.empty((n_blocks, 256), dtype=np.float32)
        is_l = np.arange(32) // 16  # 0 for 0..15, 1 for 16..31
        for half in range(2):
            ql_h = ql[:, half * 64 : (half + 1) * 64]
            qh_h = qh[:, half * 32 : (half + 1) * 32]
            sc_h = sc[:, half * 8 : (half + 1) * 8]
            base = half * 128
            q1 = ((ql_h[:, 0:32] & 0x0F) | (((qh_h >> 0) & 3) << 4)).astype(np.int16) - 32
            q2 = ((ql_h[:, 32:64] & 0x0F) | (((qh_h >> 2) & 3) << 4)).astype(np.int16) - 32
            q3 = ((ql_h[:, 0:32] >> 4) | (((qh_h >> 4) & 3) << 4)).astype(np.int16) - 32
            q4 = ((ql_h[:, 32:64] >> 4) | (((qh_h >> 6) & 3) << 4)).astype(np.int16) - 32
            out[:, base + 0 : base + 32] = d * sc_h[:, is_l + 0] * q1.astype(np.float32)
            out[:, base + 32 : base + 64] = d * sc_h[:, is_l + 2] * q2.astype(np.float32)
            out[:, base + 64 : base + 96] = d * sc_h[:, is_l + 4] * q3.astype(np.float32)
            out[:, base + 96 : base + 128] = d * sc_h[:, is_l + 6] * q4.astype(np.float32)
        return out.reshape(np_shape)

    raise NotImplementedError(f"GGML dequantizer not implemented for type {type_id} ({tname})")


# ---------------------------------------------------------------------------
# Buffered Byte Reader (Local File Seek OR Remote HTTP Range Streaming)
# ---------------------------------------------------------------------------

class _ByteReader:
    """Unified byte-range reader supporting local files AND remote HTTP/HF URLs."""

    def __init__(
        self,
        *,
        local_path: Path | None = None,
        url: str | None = None,
        chunk_bytes: int = 2 * 1024 * 1024,
    ):
        self.local_path = local_path
        self.url = url
        self.chunk_bytes = int(chunk_bytes)
        self._buf = bytearray()
        self._file = local_path.open("rb") if local_path is not None else None
        self.file_size: int | None = local_path.stat().st_size if local_path is not None else None
        self.pos = 0
        self.http_bytes_fetched = 0

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None

    def _ensure(self, end_pos: int) -> None:
        if end_pos <= len(self._buf):
            return
        if self._file is not None:
            self._file.seek(len(self._buf))
            need = max(end_pos - len(self._buf), self.chunk_bytes)
            chunk = self._file.read(need)
            self._buf.extend(chunk)
        elif self.url is not None:
            start = len(self._buf)
            fetch_len = max(end_pos - start, self.chunk_bytes)
            # Double chunk size gracefully for huge vocab headers
            if start >= 4 * 1024 * 1024:
                fetch_len = max(fetch_len, 8 * 1024 * 1024)
            raw = http_get(self.url, (start, start + fetch_len - 1), timeout=180)
            self.http_bytes_fetched += len(raw)
            self._buf.extend(raw)
        if end_pos > len(self._buf):
            raise EOFError(f"Unexpected EOF reading GGUF header at byte {end_pos} (got {len(self._buf)})")

    def read(self, n: int) -> bytes:
        end = self.pos + n
        self._ensure(end)
        out = bytes(self._buf[self.pos : end])
        self.pos = end
        return out

    def skip(self, n: int) -> None:
        end = self.pos + n
        self._ensure(end)
        self.pos = end

    def read_range(self, offset: int, length: int) -> bytes:
        if length <= 0:
            return b""
        if self._file is not None:
            self._file.seek(offset)
            return self._file.read(length)
        if self.url is not None:
            raw = http_get(self.url, (offset, offset + length - 1), timeout=240)
            self.http_bytes_fetched += len(raw)
            return raw
        raise RuntimeError("No source configured for _ByteReader")


# ---------------------------------------------------------------------------
# GGUF Header & Tensor Index Structures
# ---------------------------------------------------------------------------

_SCALAR_FMT: dict[int, tuple[str, int]] = {
    0: ("<B", 1),   # UINT8
    1: ("<b", 1),   # INT8
    2: ("<H", 2),   # UINT16
    3: ("<h", 2),   # INT16
    4: ("<I", 4),   # UINT32
    5: ("<i", 4),   # INT32
    6: ("<f", 4),   # FLOAT32
    7: ("<?", 1),   # BOOL
    10: ("<Q", 8),  # UINT64
    11: ("<q", 8),  # INT64
    12: ("<d", 8),  # FLOAT64
}


@dataclass
class GGUFTensorInfo:
    name: str
    dims: tuple[int, ...]          # GGUF order (innermost first)
    np_shape: tuple[int, ...]      # NumPy / PyTorch order (outermost first)
    type_id: int
    type_name: str
    offset: int                    # Relative to shard data_start
    nbytes: int
    n_elements: int
    shard_index: int = 0
    shard_source: str = ""
    data_start: int = 0

    @property
    def absolute_offset(self) -> int:
        return self.data_start + self.offset


@dataclass
class GGUFSourceSpec:
    """Resolved GGUF source (local path, local multi-shard, or remote HF repo+file)."""
    label: str
    is_remote: bool
    shards: list[str]              # Local file paths OR HTTPS URLs
    repo: str = ""
    rev: str = "main"
    filename: str = ""


@dataclass
class GGUFIndex:
    source: GGUFSourceSpec
    version: int
    alignment: int
    metadata: dict[str, Any]
    tensors: dict[str, GGUFTensorInfo]
    vocab_tokens: list[str] = field(default_factory=list)
    parse_seconds: float = 0.0
    header_bytes_fetched: int = 0

    def read_tensor_raw(self, name: str, max_bytes: int | None = None) -> bytes:
        info = self.tensors[name]
        nbytes = min(info.nbytes, int(max_bytes)) if max_bytes is not None else info.nbytes
        if self.source.is_remote:
            return http_get(info.shard_source, (info.absolute_offset, info.absolute_offset + nbytes - 1), timeout=240)
        with Path(info.shard_source).open("rb") as f:
            f.seek(info.absolute_offset)
            return f.read(nbytes)

    def decode_tensor(self, name: str) -> tuple[np.ndarray, dict[str, Any]]:
        info = self.tensors[name]
        raw = self.read_tensor_raw(name)
        sha = hashlib.sha256(raw).hexdigest()
        w = dequantize_ggml_blocks(raw, info.dims, info.type_id)
        meta = {
            "format": "gguf",
            "tensor": name,
            "ggml_type": info.type_name,
            "ggml_type_id": info.type_id,
            "dtype": info.type_name,
            "shape": list(info.np_shape),
            "gguf_dims": list(info.dims),
            "raw_bytes": len(raw),
            "raw_sha256": sha,
            "shard": Path(info.shard_source).name if not self.source.is_remote else info.shard_source.rsplit("/", 1)[-1],
            "absolute_offset": info.absolute_offset,
            "bits_per_weight": round((len(raw) * 8.0) / max(info.n_elements, 1), 4),
        }
        return w, meta

    def summary(self) -> dict[str, Any]:
        quant_bytes: dict[str, int] = {}
        quant_params: dict[str, int] = {}
        quant_counts: dict[str, int] = {}
        total_bytes = 0
        total_params = 0
        for t in self.tensors.values():
            quant_bytes[t.type_name] = quant_bytes.get(t.type_name, 0) + t.nbytes
            quant_params[t.type_name] = quant_params.get(t.type_name, 0) + t.n_elements
            quant_counts[t.type_name] = quant_counts.get(t.type_name, 0) + 1
            total_bytes += t.nbytes
            total_params += t.n_elements
        quant_breakdown = {
            q: {
                "tensors": quant_counts[q],
                "params": quant_params[q],
                "param_share_pct": round(100.0 * quant_params[q] / max(total_params, 1), 2),
                "bytes": quant_bytes[q],
                "mib": round(quant_bytes[q] / (1024 ** 2), 2),
                "effective_bpw": round((quant_bytes[q] * 8.0) / max(quant_params[q], 1), 3),
            }
            for q in sorted(quant_bytes, key=lambda k: quant_bytes[k], reverse=True)
        }
        arch = str(self.metadata.get("general.architecture", "unknown"))
        return {
            "source": self.source.label,
            "is_remote": self.source.is_remote,
            "n_shards": len(self.source.shards),
            "gguf_version": self.version,
            "architecture": arch,
            "model_name": self.metadata.get("general.name"),
            "quantization_version": self.metadata.get("general.quantization_version"),
            "file_type": self.metadata.get("general.file_type"),
            "block_count": self.metadata.get(f"{arch}.block_count"),
            "embedding_length": self.metadata.get(f"{arch}.embedding_length"),
            "head_count": self.metadata.get(f"{arch}.attention.head_count"),
            "head_count_kv": self.metadata.get(f"{arch}.attention.head_count_kv"),
            "expert_count": self.metadata.get(f"{arch}.expert_count"),
            "vocab_size": len(self.vocab_tokens) if self.vocab_tokens else self.metadata.get("tokenizer.ggml.tokens.__len__"),
            "n_tensors": len(self.tensors),
            "total_params": total_params,
            "total_params_b": round(total_params / 1e9, 4),
            "total_tensor_gib": round(total_bytes / (1024 ** 3), 4),
            "effective_bpw": round((total_bytes * 8.0) / max(total_params, 1), 4),
            "quant_breakdown": quant_breakdown,
            "parse_seconds": round(self.parse_seconds, 3),
            "header_bytes_fetched": self.header_bytes_fetched,
        }


def _parse_single_gguf_shard(
    source_path_or_url: str,
    *,
    is_remote: bool,
    shard_index: int = 0,
    load_vocab: bool = False,
) -> tuple[int, int, dict[str, Any], dict[str, GGUFTensorInfo], list[str], int]:
    """Parse ONE GGUF shard header + tensor table without reading tensor payload bytes."""
    reader = _ByteReader(
        local_path=None if is_remote else Path(source_path_or_url),
        url=source_path_or_url if is_remote else None,
    )
    try:
        magic, version, n_tensors, n_kv = struct.unpack("<4sIQQ", reader.read(24))
        if magic != GGUF_MAGIC:
            raise ValueError(f"Not a GGUF file: {source_path_or_url} (magic={magic!r})")
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version} in {source_path_or_url}")

        def _rstr() -> str:
            n = struct.unpack("<Q", reader.read(8))[0]
            return reader.read(n).decode("utf-8", errors="replace")

        def _skip_str() -> None:
            n = struct.unpack("<Q", reader.read(8))[0]
            reader.skip(n)

        def _rval(vtype: int, key_name: str = "") -> Any:
            if vtype in _SCALAR_FMT:
                fmt, sz = _SCALAR_FMT[vtype]
                return struct.unpack(fmt, reader.read(sz))[0]
            if vtype == 8:
                return _rstr()
            if vtype == 9:  # ARRAY
                etype, count = struct.unpack("<IQ", reader.read(12))
                keep_tokens = load_vocab and (key_name == "tokenizer.ggml.tokens") and etype == 8
                if keep_tokens:
                    return [_rstr() for _ in range(count)]
                if count <= 32 and etype in _SCALAR_FMT:
                    fmt, sz = _SCALAR_FMT[etype]
                    raw_arr = reader.read(count * sz)
                    return list(struct.unpack(f"<{count}{fmt[1:]}", raw_arr))
                if count <= 16 and etype == 8:
                    return [_rstr() for _ in range(count)]
                # Fast-skip large arrays (vocab scores, merges, token types)
                if etype in _SCALAR_FMT:
                    _, sz = _SCALAR_FMT[etype]
                    reader.skip(count * sz)
                elif etype == 8:
                    for _ in range(count):
                        _skip_str()
                else:
                    for _ in range(count):
                        _rval(etype)
                return {"__array_len__": int(count), "__elem_type__": int(etype)}
            raise ValueError(f"Unknown GGUF metadata value type {vtype} for key {key_name!r}")

        meta: dict[str, Any] = {}
        vocab_tokens: list[str] = []
        for _ in range(n_kv):
            k = _rstr()
            vtype = struct.unpack("<I", reader.read(4))[0]
            val = _rval(vtype, key_name=k)
            if k == "tokenizer.ggml.tokens":
                if isinstance(val, list):
                    vocab_tokens = val
                    meta["tokenizer.ggml.tokens.__len__"] = len(val)
                elif isinstance(val, dict):
                    meta["tokenizer.ggml.tokens.__len__"] = val.get("__array_len__", 0)
            else:
                if isinstance(val, dict) and "__array_len__" in val:
                    meta[f"{k}.__len__"] = val["__array_len__"]
                else:
                    meta[k] = val

        alignment = int(meta.get("general.alignment", GGUF_DEFAULT_ALIGNMENT) or GGUF_DEFAULT_ALIGNMENT)
        raw_tensors: list[tuple[str, tuple[int, ...], int, int]] = []
        for _ in range(n_tensors):
            tname = _rstr()
            n_dims = struct.unpack("<I", reader.read(4))[0]
            dims = struct.unpack(f"<{n_dims}Q", reader.read(8 * n_dims))
            type_id, offset = struct.unpack("<IQ", reader.read(12))
            raw_tensors.append((tname, tuple(int(d) for d in dims), int(type_id), int(offset)))

        pad = (alignment - (reader.pos % alignment)) % alignment
        data_start = reader.pos + pad

        tensors: dict[str, GGUFTensorInfo] = {}
        for tname, dims, type_id, offset in raw_tensors:
            type_name, _, _ = ggml_type_info(type_id)
            n_elems = int(math.prod(dims)) if dims else 0
            nbytes = ggml_tensor_nbytes(dims, type_id)
            tensors[tname] = GGUFTensorInfo(
                name=tname,
                dims=dims,
                np_shape=tuple(reversed(dims)),
                type_id=type_id,
                type_name=type_name,
                offset=offset,
                nbytes=nbytes,
                n_elements=n_elems,
                shard_index=shard_index,
                shard_source=source_path_or_url,
                data_start=data_start,
            )
        return version, alignment, meta, tensors, vocab_tokens, reader.http_bytes_fetched
    finally:
        reader.close()


_SHARD_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)


def resolve_gguf_source(spec: str, *, rev: str = "main", gguf_file: str = "") -> GGUFSourceSpec:
    """
    Resolve a GGUF target specified as:
      - Local `.gguf` file (auto-discovers sibling multi-shards `*-00001-of-0000N.gguf`!)
      - Local directory containing `.gguf` shard(s)
      - Direct HTTPS `.gguf` URL
      - Hugging Face `owner/repo:path/to/file.gguf` or `owner/repo` + `gguf_file`
    """
    s = spec.strip()
    # Direct HTTPS URL
    if s.startswith(("http://", "https://")):
        return GGUFSourceSpec(label=s, is_remote=True, shards=[s])

    # Local path
    p = Path(s)
    if p.exists():
        if p.is_dir():
            files = sorted(str(x) for x in p.glob("*.gguf"))
            if not files:
                raise FileNotFoundError(f"No .gguf files found in directory: {p}")
            return GGUFSourceSpec(label=str(p), is_remote=False, shards=files)
        m = _SHARD_RE.match(p.name)
        if m:
            prefix, _, total_s = m.group(1), m.group(2), m.group(3)
            total = int(total_s)
            siblings = [p.parent / f"{prefix}-{i:05d}-of-{total:05d}.gguf" for i in range(1, total + 1)]
            if all(x.exists() for x in siblings):
                return GGUFSourceSpec(label=str(p), is_remote=False, shards=[str(x) for x in siblings])
        return GGUFSourceSpec(label=str(p), is_remote=False, shards=[str(p)])

    # Hugging Face `repo:filename.gguf` or `repo` + `gguf_file`
    repo = s
    fname = gguf_file.strip()
    if ":" in s and not re.match(r"^[A-Za-z]:[\\/]", s):
        repo, fname = s.split(":", 1)
    if not fname:
        raise ValueError(
            f"Remote GGUF spec '{spec}' must include ':filename.gguf' or pass gguf_file="
        )

    m = _SHARD_RE.match(fname)
    if m:
        prefix, _, total_s = m.group(1), m.group(2), m.group(3)
        total = int(total_s)
        urls = [
            f"https://huggingface.co/{repo}/resolve/{rev}/{prefix}-{i:05d}-of-{total:05d}.gguf"
            for i in range(1, total + 1)
        ]
    else:
        urls = [f"https://huggingface.co/{repo}/resolve/{rev}/{fname}"]
    return GGUFSourceSpec(
        label=f"{repo}@{rev}:{fname}",
        is_remote=True,
        shards=urls,
        repo=repo,
        rev=rev,
        filename=fname,
    )


def open_gguf_index(
    spec: str,
    *,
    rev: str = "main",
    gguf_file: str = "",
    load_vocab: bool = False,
) -> GGUFIndex:
    """Open local or remote HF GGUF (single or multi-shard) with zero payload download."""
    t0 = time.perf_counter()
    resolved = resolve_gguf_source(spec, rev=rev, gguf_file=gguf_file)
    all_tensors: dict[str, GGUFTensorInfo] = {}
    merged_meta: dict[str, Any] = {}
    vocab: list[str] = []
    version = 3
    alignment = GGUF_DEFAULT_ALIGNMENT
    total_hdr_bytes = 0

    for idx, sh in enumerate(resolved.shards):
        v, align, meta, tensors, vtoks, hdr_b = _parse_single_gguf_shard(
            sh,
            is_remote=resolved.is_remote,
            shard_index=idx,
            load_vocab=(load_vocab and idx == 0),
        )
        if idx == 0:
            version = v
            alignment = align
            merged_meta = meta
            vocab = vtoks
        all_tensors.update(tensors)
        total_hdr_bytes += hdr_b

    return GGUFIndex(
        source=resolved,
        version=version,
        alignment=alignment,
        metadata=merged_meta,
        tensors=all_tensors,
        vocab_tokens=vocab,
        parse_seconds=time.perf_counter() - t0,
        header_bytes_fetched=total_hdr_bytes,
    )


# ---------------------------------------------------------------------------
# Canonical Tensor Name Mapping: GGUF <-> Hugging Face Safetensors
# ---------------------------------------------------------------------------

_GGUF_TO_HF_LAYER_SUFFIX: dict[str, str] = {
    "attn_q.weight": "self_attn.q_proj.weight",
    "attn_q.bias": "self_attn.q_proj.bias",
    "attn_k.weight": "self_attn.k_proj.weight",
    "attn_k.bias": "self_attn.k_proj.bias",
    "attn_v.weight": "self_attn.v_proj.weight",
    "attn_v.bias": "self_attn.v_proj.bias",
    "attn_output.weight": "self_attn.o_proj.weight",
    "attn_output.bias": "self_attn.o_proj.bias",
    "attn_norm.weight": "input_layernorm.weight",
    "attn_q_norm.weight": "self_attn.q_norm.weight",
    "attn_k_norm.weight": "self_attn.k_norm.weight",
    "ffn_norm.weight": "post_attention_layernorm.weight",
    "ffn_gate.weight": "mlp.gate_proj.weight",
    "ffn_up.weight": "mlp.up_proj.weight",
    "ffn_down.weight": "mlp.down_proj.weight",
    "ffn_gate_inp.weight": "mlp.gate.weight",
    "ffn_gate_shexp.weight": "mlp.shared_expert.gate_proj.weight",
    "ffn_up_shexp.weight": "mlp.shared_expert.up_proj.weight",
    "ffn_down_shexp.weight": "mlp.shared_expert.down_proj.weight",
}

_HF_TO_GGUF_LAYER_SUFFIX: dict[str, str] = {v: k for k, v in _GGUF_TO_HF_LAYER_SUFFIX.items()}

_GGUF_TO_HF_GLOBAL: dict[str, str] = {
    "token_embd.weight": "model.embed_tokens.weight",
    "output_norm.weight": "model.norm.weight",
    "output.weight": "lm_head.weight",
}
_HF_TO_GGUF_GLOBAL: dict[str, str] = {v: k for k, v in _GGUF_TO_HF_GLOBAL.items()}


def gguf_to_hf_name(name: str) -> str:
    """Translate a GGUF tensor name (`blk.0.attn_output.weight`) to HF Safetensors name."""
    if name in _GGUF_TO_HF_GLOBAL:
        return _GGUF_TO_HF_GLOBAL[name]
    m = re.match(r"^blk\.(\d+)\.(.+)$", name)
    if m:
        layer_idx, suffix = m.group(1), m.group(2)
        if suffix in _GGUF_TO_HF_LAYER_SUFFIX:
            return f"model.layers.{layer_idx}.{_GGUF_TO_HF_LAYER_SUFFIX[suffix]}"
    return name


def hf_to_gguf_name(name: str) -> str:
    """Translate an HF Safetensors tensor name (`model.layers.0.self_attn.o_proj.weight`) to GGUF name."""
    if name in _HF_TO_GGUF_GLOBAL:
        return _HF_TO_GGUF_GLOBAL[name]
    m = re.match(r"^model\.layers\.(\d+)\.(.+)$", name)
    if m:
        layer_idx, suffix = m.group(1), m.group(2)
        if suffix in _HF_TO_GGUF_LAYER_SUFFIX:
            return f"blk.{layer_idx}.{_HF_TO_GGUF_LAYER_SUFFIX[suffix]}"
    return name


def auto_select_gguf_anchors(
    base_names: list[str],
    target_names: list[str] | None = None,
    *,
    max_anchors: int = 6,
    supported_only: dict[str, GGUFTensorInfo] | None = None,
) -> list[str]:
    """
    Select depth-spanning 2D attention/MLP anchors (`attn_output`, `ffn_down`, `ffn_up`)
    across early, middle, and exit layers. Avoids RoPE-interleaved `q_proj`/`k_proj` by default
    so cross-format Safetensors <-> GGUF diffs are guaranteed permutation-free!
    """
    shared = set(base_names) if target_names is None else (set(base_names) & set(target_names))
    layer_to_cands: dict[int, list[str]] = {}
    for n in shared:
        if supported_only is not None:
            info = supported_only.get(n)
            if info is None or info.type_id not in SUPPORTED_DEQUANT_TYPES or len(info.np_shape) != 2:
                continue
        m = re.match(r"^blk\.(\d+)\.(attn_output|ffn_down|ffn_up|ffn_gate|ffn_down_shexp|ffn_up_shexp)\.weight$", n)
        if m:
            layer_to_cands.setdefault(int(m.group(1)), []).append(n)
    if not layer_to_cands:
        # Fallback to any shared 2D tensor
        return sorted(shared)[:max_anchors]

    layers = sorted(layer_to_cands)
    max_l = layers[-1]
    target_layers = sorted({layers[0], layers[len(layers) // 4], layers[len(layers) // 2], layers[(3 * len(layers)) // 4], max_l})
    pref_order = ("attn_output.weight", "ffn_down.weight", "ffn_down_shexp.weight", "ffn_up.weight", "ffn_gate.weight")
    chosen: list[str] = []
    for lyr in target_layers:
        cands = layer_to_cands.get(lyr, [])
        for suf in pref_order:
            hit = f"blk.{lyr}.{suf}"
            if hit in cands and hit not in chosen:
                chosen.append(hit)
                if len(chosen) >= max_anchors:
                    return chosen
                break
    # Fill remaining slots with alternating attn_output / ffn_down across layers
    for suf in pref_order:
        for lyr in target_layers:
            hit = f"blk.{lyr}.{suf}"
            if hit in layer_to_cands.get(lyr, []) and hit not in chosen:
                chosen.append(hit)
                if len(chosen) >= max_anchors:
                    return chosen
    return chosen[:max_anchors]


# ---------------------------------------------------------------------------
# High-Level GGUF X-Ray Operations: Inspect, GGUF-vs-GGUF, Safetensors-vs-GGUF
# ---------------------------------------------------------------------------

def inspect_single_gguf(
    spec: str,
    *,
    rev: str = "main",
    gguf_file: str = "",
    sample_anchors: int = 4,
    compute_svd: bool = True,
) -> dict[str, Any]:
    """Single-model GGUF forensic audit: metadata, quant profile, BPW, and anchor SVD geometry."""
    idx = open_gguf_index(spec, rev=rev, gguf_file=gguf_file, load_vocab=False)
    anchors = auto_select_gguf_anchors(list(idx.tensors), max_anchors=sample_anchors, supported_only=idx.tensors)
    tensor_profiles: list[dict[str, Any]] = []
    for tname in anchors:
        w, meta = idx.decode_tensor(tname)
        frob = float(np.linalg.norm(w.astype(np.float64)))
        row: dict[str, Any] = {
            "tensor": tname,
            "hf_equivalent": gguf_to_hf_name(tname),
            "ggml_type": meta["ggml_type"],
            "shape": meta["shape"],
            "raw_bytes": meta["raw_bytes"],
            "raw_sha256": meta["raw_sha256"],
            "bits_per_weight": meta["bits_per_weight"],
            "frob_norm": round(frob, 5),
            "rms": round(float(np.sqrt(np.mean(w.astype(np.float64) ** 2))), 6),
        }
        if compute_svd and w.ndim == 2 and min(w.shape) <= 8192 and (w.shape[0] * w.shape[1]) <= 64_000_000:
            row["svd"] = svd_spectrum_summary(w, n_top=12)
        tensor_profiles.append(row)
    return {
        "schema_version": "cortex.gguf_xray_inspect.v1",
        "summary": idx.summary(),
        "anchor_profiles": tensor_profiles,
    }


def diff_gguf_models(
    base_spec: str,
    target_spec: str,
    *,
    base_rev: str = "main",
    target_rev: str = "main",
    base_file: str = "",
    target_file: str = "",
    tensors: list[str] | None = None,
    max_anchors: int = 6,
    compute_svd: bool = True,
    deep_decode: bool = False,
    logit_lens_dirs: int = 0,
) -> dict[str, Any]:
    """
    Zero-download / zero-full-load forensic weight diff between ANY two GGUF models
    (local vs local, remote HF vs remote HF, or local vs remote HF!).
    """
    t0 = time.perf_counter()
    b_idx = open_gguf_index(base_spec, rev=base_rev, gguf_file=base_file, load_vocab=(logit_lens_dirs > 0))
    t_idx = open_gguf_index(target_spec, rev=target_rev, gguf_file=target_file, load_vocab=False)

    b_set, t_set = set(b_idx.tensors), set(t_idx.tensors)
    shared = sorted(b_set & t_set)
    only_b = sorted(b_set - t_set)
    only_t = sorted(t_set - b_set)

    # Check quant-type changes across ALL shared tensors instantly from header!
    quant_changed = []
    shape_changed = []
    for k in shared:
        bi, ti = b_idx.tensors[k], t_idx.tensors[k]
        if bi.type_name != ti.type_name:
            quant_changed.append({"tensor": k, "base_type": bi.type_name, "target_type": ti.type_name})
        if bi.np_shape != ti.np_shape:
            shape_changed.append({"tensor": k, "base_shape": list(bi.np_shape), "target_shape": list(ti.np_shape)})

    req = list(tensors or [])
    if not req:
        req = auto_select_gguf_anchors(
            list(b_idx.tensors),
            list(t_idx.tensors),
            max_anchors=max_anchors,
            supported_only=b_idx.tensors,
        )

    results: list[dict[str, Any]] = []
    lens_target_u: tuple[str, np.ndarray] | None = None
    for tname in req:
        # Allow passing either GGUF name or HF name!
        gn = tname if tname in b_idx.tensors else hf_to_gguf_name(tname)
        if gn not in b_idx.tensors or gn not in t_idx.tensors:
            results.append({"tensor": tname, "skipped": True, "reason": "missing_in_one_model"})
            continue
        bi, ti = b_idx.tensors[gn], t_idx.tensors[gn]
        if bi.type_id not in SUPPORTED_DEQUANT_TYPES or ti.type_id not in SUPPORTED_DEQUANT_TYPES:
            results.append({
                "tensor": gn,
                "skipped": True,
                "reason": f"unsupported_ggml_type:{bi.type_name}->{ti.type_name}",
            })
            continue
        wb, bm = b_idx.decode_tensor(gn)
        wt, tm = t_idx.decode_tensor(gn)
        if wb.shape != wt.shape:
            results.append({"tensor": gn, "skipped": True, "reason": f"shape_mismatch:{wb.shape} vs {wt.shape}"})
            continue
        r = compute_tensor_delta_xray(wb, wt, base_meta=bm, target_meta=tm, compute_svd=compute_svd)
        r["tensor"] = gn
        r["hf_equivalent"] = gguf_to_hf_name(gn)
        r["base_ggml_type"] = bi.type_name
        r["target_ggml_type"] = ti.type_name
        r["base_bpw"] = bm["bits_per_weight"]
        r["target_bpw"] = tm["bits_per_weight"]
        if deep_decode and wb.ndim == 2 and (not r.get("byte_identical")):
            op_d = decompose_surgery_operator(wb, wt, n_dirs=12)
            if logit_lens_dirs > 0 and lens_target_u is None and ("attn_output" in gn or "ffn_down" in gn):
                lens_target_u = (gn, op_d["u_top"][:, :logit_lens_dirs])
            r["surgery_operator"] = {k: v for k, v in op_d.items() if k != "u_top"}
            r["merge_fingerprint"] = fingerprint_merge_and_sparsity(wb, wt)
        results.append(r)

    logit_lens_out: dict[str, Any] | None = None
    if logit_lens_dirs > 0 and lens_target_u is not None and b_idx.vocab_tokens:
        src_tname, u_dirs = lens_target_u
        lm_name = "output.weight" if "output.weight" in b_idx.tensors else ("token_embd.weight" if "token_embd.weight" in b_idx.tensors else "")
        if lm_name and b_idx.tensors[lm_name].type_id in SUPPORTED_DEQUANT_TYPES:
            w_lm, _ = b_idx.decode_tensor(lm_name)
            nw = None
            if "output_norm.weight" in b_idx.tensors and b_idx.tensors["output_norm.weight"].type_id in SUPPORTED_DEQUANT_TYPES:
                nw, _ = b_idx.decode_tensor("output_norm.weight")
            logit_lens_out = decode_gguf_directions_logit_lens(
                w_lm=w_lm,
                directions=u_dirs,
                vocab_tokens=b_idx.vocab_tokens,
                norm_weight=nw,
                source_tensor=src_tname,
                lm_head_tensor=lm_name,
            )

    # Classify GGUF diff cleanly
    evaluated = [r for r in results if not r.get("skipped")]
    if evaluated and all(r.get("byte_identical") for r in evaluated):
        verdict = "BIT_IDENTICAL_ON_AUDITED_TENSORS"
    elif quant_changed:
        med_cos = float(np.median([r["cosine"] for r in evaluated])) if evaluated else 0.0
        verdict = (
            "CROSS_QUANT_DISTORTION_ONLY"
            if med_cos >= 0.990
            else "CROSS_QUANT_PLUS_WEIGHT_DIVERGENCE"
        )
    else:
        max_r1 = max((float((r.get("svd_delta_w") or {}).get("top1_energy_frac", 0.0)) for r in evaluated), default=0.0)
        if max_r1 >= 0.45:
            verdict = "LOW_RANK_SURGICAL_EDIT_IN_GGUF"
        else:
            verdict = "REQUANTIZED_OR_FULL_WEIGHT_DIVERGENCE"

    return {
        "schema_version": "cortex.gguf_xray_diff.v1",
        "mode": "gguf_vs_gguf",
        "verdict": verdict,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "base_summary": b_idx.summary(),
        "target_summary": t_idx.summary(),
        "catalog_diff": {
            "shared_tensors": len(shared),
            "only_in_base": len(only_b),
            "only_in_target": len(only_t),
            "quant_type_changed_count": len(quant_changed),
            "shape_changed_count": len(shape_changed),
            "quant_changes_sample": quant_changed[:24],
        },
        "tensors": results,
        "static_logit_lens": logit_lens_out,
    }


def diff_safetensors_vs_gguf(
    hf_base_repo: str,
    gguf_target_spec: str,
    *,
    base_rev: str = "main",
    target_rev: str = "main",
    target_file: str = "",
    tensors: list[str] | None = None,
    max_anchors: int = 6,
    compute_svd: bool = True,
    deep_decode: bool = False,
) -> dict[str, Any]:
    """
    CROSS-FORMAT ZERO-DOWNLOAD X-RAY:
    Compare an upstream Hugging Face Safetensors checkpoint (`BF16`/`FP16`/`FP8`/`F32`)
    directly against a quantized GGUF model (`Q8_0`/`Q6_K`/`Q5_K`/`Q4_K`/`Q4_0`/`Q3_K`/`Q2_K`/`F16`)
    using HTTP `Range` requests on both sides!
    """
    from cortex_lab.frontier_xray import decode_safetensors_tensor, fetch_safetensors_header

    t0 = time.perf_counter()
    g_idx = open_gguf_index(gguf_target_spec, rev=target_rev, gguf_file=target_file, load_vocab=False)

    # Locate Safetensors weight map (supports both sharded index.json and single model.safetensors!)
    weight_map: dict[str, str] = {}
    hdr_cache: dict[str, tuple[int, dict[str, Any]]] = {}
    try:
        idx_raw = http_get(f"https://huggingface.co/{hf_base_repo}/resolve/{base_rev}/model.safetensors.index.json", timeout=45)
        weight_map = dict(json.loads(idx_raw.decode("utf-8"))["weight_map"])
    except Exception:
        # Single-file model.safetensors (e.g. 0.5B / 1.5B / 3B models!)
        ds, hdr = fetch_safetensors_header(hf_base_repo, base_rev, "model.safetensors")
        hdr_cache["model.safetensors"] = (ds, hdr)
        weight_map = {k: "model.safetensors" for k in hdr if k != "__metadata__"}

    # Build aligned GGUF <-> HF pairs
    aligned_gguf: list[str] = []
    for gname in g_idx.tensors:
        hname = gguf_to_hf_name(gname)
        if hname in weight_map:
            aligned_gguf.append(gname)

    req = list(tensors or [])
    if not req:
        req = auto_select_gguf_anchors(aligned_gguf, max_anchors=max_anchors, supported_only=g_idx.tensors)

    results: list[dict[str, Any]] = []
    for raw_name in req:
        gname = raw_name if raw_name in g_idx.tensors else hf_to_gguf_name(raw_name)
        hname = gguf_to_hf_name(gname)
        if gname not in g_idx.tensors or hname not in weight_map:
            results.append({"tensor": raw_name, "gguf_name": gname, "hf_name": hname, "skipped": True, "reason": "unmapped_tensor"})
            continue
        gi = g_idx.tensors[gname]
        if gi.type_id not in SUPPORTED_DEQUANT_TYPES:
            results.append({"tensor": gname, "hf_name": hname, "skipped": True, "reason": f"unsupported_ggml_type:{gi.type_name}"})
            continue
        shard = weight_map[hname]
        if shard not in hdr_cache:
            hdr_cache[shard] = fetch_safetensors_header(hf_base_repo, base_rev, shard)
        b_start, b_hdr = hdr_cache[shard]
        wb, bm = decode_safetensors_tensor(hf_base_repo, base_rev, shard, b_start, b_hdr, hname)
        wt, tm = g_idx.decode_tensor(gname)
        if wb.shape != wt.shape:
            results.append({"tensor": gname, "hf_name": hname, "skipped": True, "reason": f"shape_mismatch:{wb.shape} vs {wt.shape}"})
            continue
        r = compute_tensor_delta_xray(wb, wt, base_meta=bm, target_meta=tm, compute_svd=compute_svd)
        r["tensor"] = hname
        r["gguf_tensor"] = gname
        r["base_format"] = f"safetensors/{bm.get('dtype')}"
        r["target_format"] = f"gguf/{gi.type_name}"
        r["target_bpw"] = tm["bits_per_weight"]
        if deep_decode and wb.ndim == 2 and (not r.get("byte_identical")):
            op_d = decompose_surgery_operator(wb, wt, n_dirs=12)
            r["surgery_operator"] = {k: v for k, v in op_d.items() if k != "u_top"}
            r["merge_fingerprint"] = fingerprint_merge_and_sparsity(wb, wt)
        results.append(r)

    evaluated = [r for r in results if not r.get("skipped")]
    med_cos = float(np.median([r["cosine"] for r in evaluated])) if evaluated else 0.0
    med_rel = float(np.median([r["rel_l2_delta"] for r in evaluated])) if evaluated else 0.0
    max_r1 = max((float((r.get("svd_delta_w") or {}).get("top1_energy_frac", 0.0)) for r in evaluated), default=0.0)
    if med_cos >= 0.995 and max_r1 < 0.20:
        verdict = "PURE_QUANTIZATION_MATCH_VERIFIED"
    elif med_cos >= 0.95 and max_r1 < 0.25:
        verdict = "HEAVY_QUANTIZATION_NOISE_NO_SURGERY"
    elif max_r1 >= 0.35:
        verdict = "QUANTIZED_MODEL_CONTAINS_SURGICAL_WEIGHT_EDIT"
    else:
        verdict = "QUANTIZED_MODEL_DIVERGES_FROM_UPSTREAM_BASE"

    return {
        "schema_version": "cortex.cross_format_xray.v1",
        "mode": "safetensors_vs_gguf",
        "verdict": verdict,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "base_repo": f"{hf_base_repo}@{base_rev}",
        "target_summary": g_idx.summary(),
        "aligned_tensor_count": len(aligned_gguf),
        "median_cosine": round(med_cos, 6),
        "median_rel_frob_delta": round(med_rel, 6),
        "max_delta_top1_energy": round(max_r1, 5),
        "tensors": results,
    }


def decode_gguf_directions_logit_lens(
    *,
    w_lm: np.ndarray,
    directions: np.ndarray,
    vocab_tokens: list[str],
    norm_weight: np.ndarray | None = None,
    top_k_tokens: int = 12,
    source_tensor: str = "",
    lm_head_tensor: str = "output.weight",
) -> dict[str, Any]:
    """Zero-GPU Static Logit-Lens Concept Decoder using a GGUF's embedded `lm_head` & vocab."""
    t0 = time.perf_counter()
    dirs = np.asarray(directions, dtype=np.float32)
    if dirs.ndim == 1:
        dirs = dirs[:, None]
    hidden_size = w_lm.shape[1]
    if dirs.shape[0] != hidden_size:
        raise ValueError(f"Direction dim {dirs.shape[0]} != lm_head hidden_size {hidden_size}")
    if norm_weight is not None and norm_weight.shape[0] == hidden_size:
        dirs = dirs * norm_weight.astype(np.float32).reshape(hidden_size, 1)
    dirs = dirs / np.maximum(np.linalg.norm(dirs, axis=0, keepdims=True), 1e-12)
    scores = (w_lm.astype(np.float32) @ dirs).astype(np.float32)  # [V, K]
    decoded: list[dict[str, Any]] = []
    for j in range(dirs.shape[1]):
        col = scores[:, j]
        pos_ids = np.argsort(col)[-top_k_tokens:][::-1]
        neg_ids = np.argsort(col)[:top_k_tokens]
        decoded.append({
            "dir_index": j + 1,
            "score_std": round(float(np.std(col)), 5),
            "top_positive": [
                {"token_id": int(tid), "token_repr": repr(vocab_tokens[tid] if tid < len(vocab_tokens) else f"<{tid}>"), "logit": round(float(col[tid]), 4)}
                for tid in pos_ids
            ],
            "top_negative": [
                {"token_id": int(tid), "token_repr": repr(vocab_tokens[tid] if tid < len(vocab_tokens) else f"<{tid}>"), "logit": round(float(col[tid]), 4)}
                for tid in neg_ids
            ],
        })
    return {
        "source_tensor": source_tensor,
        "lm_head_tensor": lm_head_tensor,
        "vocab_size": len(vocab_tokens),
        "used_rms_norm_weight": norm_weight is not None,
        "scan_seconds": round(time.perf_counter() - t0, 3),
        "directions": decoded,
    }


# Keep JSON import local to avoid circular surprises
import json  # noqa: E402
