"""Offline pure-CPU unit tests for CORTEX In-Place Binary GGUF LoRA Merger (`cortex merge-gguf`)."""
from __future__ import annotations

import json
import os
import struct
from pathlib import Path

import numpy as np
import pytest

os.environ["HIP_VISIBLE_DEVICES"] = "-1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["ROCR_VISIBLE_DEVICES"] = "-1"

from cortex_lab.gguf_inplace_merger import (
    _pack_k4_scales_mins,
    merge_delta_into_ggml_bytes,
    merge_lora_into_gguf,
)
from cortex_lab.gguf_xray import (
    GGUF_MAGIC,
    _unpack_k4_scales_mins,
    dequantize_ggml_blocks,
    open_gguf_index,
)


def _make_random_ggml_bytes(rows: int, cols: int, type_id: int, seed: int) -> bytes:
    """Construct valid raw GGML bytes for unit testing without external downloads."""
    rng = np.random.default_rng(seed)
    n_elems = rows * cols
    if type_id == 0:  # F32
        return rng.normal(0.0, 0.08, size=(rows, cols)).astype("<f4").tobytes()
    if type_id == 1:  # F16
        return rng.normal(0.0, 0.08, size=(rows, cols)).astype("<f2").tobytes()
    if type_id == 30:  # BF16
        u32 = rng.normal(0.0, 0.08, size=(rows, cols)).astype("<f4").view("<u4")
        return (u32 >> 16).astype("<u2").tobytes()
    if type_id == 12:  # Q4_K (256 / 144B)
        nb = n_elems // 256
        b = np.zeros((nb, 144), dtype=np.uint8)
        b[:, 0:2] = rng.uniform(0.0005, 0.002, size=(nb, 1)).astype("<f2").view(np.uint8)
        b[:, 2:4] = rng.uniform(0.003, 0.01, size=(nb, 1)).astype("<f2").view(np.uint8)
        sc = rng.integers(10, 55, size=(nb, 8), dtype=np.uint8)
        mn = rng.integers(10, 55, size=(nb, 8), dtype=np.uint8)
        b[:, 4:16] = _pack_k4_scales_mins(sc, mn)
        b[:, 16:144] = rng.integers(0, 256, size=(nb, 128), dtype=np.uint8)
        return b.tobytes()
    if type_id == 13:  # Q5_K (256 / 176B)
        nb = n_elems // 256
        b = np.zeros((nb, 176), dtype=np.uint8)
        b[:, 0:2] = rng.uniform(0.0002, 0.001, size=(nb, 1)).astype("<f2").view(np.uint8)
        b[:, 2:4] = rng.uniform(0.003, 0.01, size=(nb, 1)).astype("<f2").view(np.uint8)
        sc = rng.integers(10, 55, size=(nb, 8), dtype=np.uint8)
        mn = rng.integers(10, 55, size=(nb, 8), dtype=np.uint8)
        b[:, 4:16] = _pack_k4_scales_mins(sc, mn)
        b[:, 16:48] = rng.integers(0, 256, size=(nb, 32), dtype=np.uint8)
        b[:, 48:176] = rng.integers(0, 256, size=(nb, 128), dtype=np.uint8)
        return b.tobytes()
    if type_id == 14:  # Q6_K (256 / 210B)
        nb = n_elems // 256
        b = np.zeros((nb, 210), dtype=np.uint8)
        b[:, 0:128] = rng.integers(0, 256, size=(nb, 128), dtype=np.uint8)
        b[:, 128:192] = rng.integers(0, 256, size=(nb, 64), dtype=np.uint8)
        # Non-zero signed int8 scales (both positive and negative!)
        sc = rng.choice(np.array([-30, -15, 15, 30], dtype=np.int8), size=(nb, 16))
        b[:, 192:208] = sc.view(np.uint8)
        b[:, 208:210] = rng.uniform(0.0002, 0.0008, size=(nb, 1)).astype("<f2").view(np.uint8)
        return b.tobytes()
    if type_id == 8:  # Q8_0 (32 / 34B)
        nb = n_elems // 32
        b = np.zeros((nb, 34), dtype=np.uint8)
        b[:, 0:2] = rng.uniform(0.001, 0.005, size=(nb, 1)).astype("<f2").view(np.uint8)
        b[:, 2:34] = rng.integers(-120, 121, size=(nb, 32), dtype=np.int8).view(np.uint8)
        return b.tobytes()
    if type_id == 2:  # Q4_0 (32 / 18B)
        nb = n_elems // 32
        b = np.zeros((nb, 18), dtype=np.uint8)
        b[:, 0:2] = rng.uniform(0.01, 0.05, size=(nb, 1)).astype("<f2").view(np.uint8)
        b[:, 2:18] = rng.integers(0, 256, size=(nb, 16), dtype=np.uint8)
        return b.tobytes()
    if type_id == 39:  # MXFP4 (32 / 17B)
        nb = n_elems // 32
        b = np.zeros((nb, 17), dtype=np.uint8)
        b[:, 0:1] = rng.integers(120, 126, size=(nb, 1), dtype=np.uint8)
        # Include BOTH +0.0 (code 0) AND -0.0 (code 8) to verify signed-zero bit-exactness!
        n0 = rng.integers(0, 16, size=(nb, 16), dtype=np.uint8)
        n1 = rng.integers(0, 16, size=(nb, 16), dtype=np.uint8)
        n0[0, :8] = 0
        n0[0, 8:16] = 8
        b[:, 1:17] = n0 | (n1 << 4)
        return b.tobytes()
    raise ValueError(type_id)


def _write_minimal_gguf(path: Path, tensors: list[tuple[str, tuple[int, ...], int, bytes]], arch: str = "qwen2") -> None:
    """Write a valid GGUF v3 binary file with metadata and aligned tensor payload."""
    align = 32
    buf = bytearray()
    # Header: magic, version=3, n_tensors, n_kv=3
    buf.extend(struct.pack("<4sIQQ", GGUF_MAGIC, 3, len(tensors), 3))

    def _wstr(s: str) -> None:
        raw = s.encode("utf-8")
        buf.extend(struct.pack("<Q", len(raw)))
        buf.extend(raw)

    # KV 1: general.architecture (string, type 8)
    _wstr("general.architecture"); buf.extend(struct.pack("<I", 8)); _wstr(arch)
    # KV 2: <arch>.attention.head_count (uint32, type 4)
    _wstr(f"{arch}.attention.head_count"); buf.extend(struct.pack("<II", 4, 4))
    # KV 3: <arch>.attention.head_count_kv (uint32, type 4)
    _wstr(f"{arch}.attention.head_count_kv"); buf.extend(struct.pack("<II", 4, 4))

    # Tensor infos with aligned relative offsets
    rel_off = 0
    offsets = []
    for name, dims_gguf, tid, raw in tensors:
        offsets.append(rel_off)
        _wstr(name)
        buf.extend(struct.pack("<I", len(dims_gguf)))
        for d in dims_gguf:
            buf.extend(struct.pack("<Q", int(d)))
        buf.extend(struct.pack("<IQ", int(tid), rel_off))
        rel_off += len(raw)
        pad = (align - (rel_off % align)) % align
        rel_off += pad

    # Pad header to alignment
    hdr_pad = (align - (len(buf) % align)) % align
    buf.extend(b"\x00" * hdr_pad)

    # Write tensor data
    for (_, _, _, raw) in tensors:
        buf.extend(raw)
        pad = (align - (len(raw) % align)) % align
        buf.extend(b"\x00" * pad)

    path.write_bytes(bytes(buf))


def test_k4_scales_mins_pack_unpack_bit_exact():
    rng = np.random.default_rng(1)
    sc = rng.integers(0, 64, size=(200, 8), dtype=np.uint8)
    mn = rng.integers(0, 64, size=(200, 8), dtype=np.uint8)
    packed = _pack_k4_scales_mins(sc, mn)
    sc2, mn2 = _unpack_k4_scales_mins(packed)
    assert np.array_equal(sc2.astype(np.uint8), sc)
    assert np.array_equal(mn2.astype(np.uint8), mn)


@pytest.mark.parametrize("type_id", [0, 1, 2, 8, 12, 13, 14, 30, 39])
def test_zero_delta_roundtrip_bit_exact_all_ggml_types(type_id: int):
    rows, cols = 64, 256
    dims_gguf = (cols, rows)
    raw = _make_random_ggml_bytes(rows, cols, type_id, seed=100 + type_id)
    zeros = np.zeros((rows, cols), dtype=np.float32)
    out_raw, mt = merge_delta_into_ggml_bytes(raw, dims_gguf, type_id, zeros, mode="nearest")
    assert len(out_raw) == len(raw)
    assert mt["shrunk_scale_blocks"] == 0
    assert mt["grown_scale_blocks"] == 0
    w0 = dequantize_ggml_blocks(raw, dims_gguf, type_id)
    w1 = dequantize_ggml_blocks(out_raw, dims_gguf, type_id)
    assert np.allclose(w0, w1, atol=1e-6), f"Float mismatch on type {type_id}"
    assert out_raw == raw, f"Byte-exact roundtrip failed on type {type_id}"


@pytest.mark.parametrize("type_id", [12, 13, 14, 39])
def test_sr_stay_cures_snapback_on_raw_ggml_bytes(type_id: int):
    rng = np.random.default_rng(72 + type_id)
    rows, cols, r = 256, 256, 8
    dims_gguf = (cols, rows)
    raw = _make_random_ggml_bytes(rows, cols, type_id, seed=200 + type_id)
    B, _ = np.linalg.qr(rng.normal(size=(rows, r)).astype(np.float32), mode="reduced")
    A = rng.normal(0.0, 0.008, size=(r, cols)).astype(np.float32)
    dW = (B @ A).astype(np.float32)

    _, m_near = merge_delta_into_ggml_bytes(raw, dims_gguf, type_id, dW, mode="nearest", lora_B=B, lora_A=A)
    out_sr, m_sr = merge_delta_into_ggml_bytes(raw, dims_gguf, type_id, dW, mode="sr", seed=42, lora_B=B, lora_A=A)
    out_st, m_st = merge_delta_into_ggml_bytes(raw, dims_gguf, type_id, dW, mode="sr-stay", seed=42, lora_B=B, lora_A=A)

    assert len(out_sr) == len(raw) and len(out_st) == len(raw)
    assert m_sr["shrunk_scale_blocks"] == 0 and m_st["shrunk_scale_blocks"] == 0
    assert m_sr["wt_subspace_ret_pct"] > 85.0
    assert m_st["wt_subspace_ret_pct"] > 90.0
    if type_id in (12, 39):  # 4-bit suffers severe nearest snap-back
        assert m_st["wt_subspace_ret_pct"] > m_near["wt_subspace_ret_pct"] + 50.0


def test_end_to_end_gguf_file_streaming_merge_and_sequential_chain(tmp_path: Path):
    from safetensors.numpy import save_file

    rows, cols, r = 256, 256, 4
    dims_gguf = (cols, rows)
    raw_q4k = _make_random_ggml_bytes(rows, cols, 12, seed=11)
    raw_q6k = _make_random_ggml_bytes(rows, cols, 14, seed=22)
    raw_untouched = _make_random_ggml_bytes(rows, cols, 12, seed=33)

    base_gguf = tmp_path / "toy-q4_k_m.gguf"
    _write_minimal_gguf(
        base_gguf,
        [
            ("blk.0.attn_output.weight", dims_gguf, 12, raw_q4k),
            ("blk.0.ffn_down.weight", dims_gguf, 14, raw_q6k),
            ("blk.1.attn_output.weight", dims_gguf, 12, raw_untouched),
        ],
        arch="qwen2",
    )

    # Create TWO sequential orthogonal PEFT LoRA directories on disk
    rng = np.random.default_rng(999)
    Q, _ = np.linalg.qr(rng.normal(size=(rows, 2 * r)).astype(np.float32), mode="reduced")
    lora_dirs = []
    for k in range(2):
        ldir = tmp_path / f"lora_{k}"
        ldir.mkdir()
        (ldir / "adapter_config.json").write_text(json.dumps({"r": r, "lora_alpha": 2 * r}), encoding="utf-8")
        B0 = Q[:, k * r : (k + 1) * r].copy()
        A0 = rng.normal(0.0, 0.008, size=(r, cols)).astype(np.float32)
        save_file(
            {
                "base_model.model.model.layers.0.self_attn.o_proj.lora_A.weight": A0,
                "base_model.model.model.layers.0.self_attn.o_proj.lora_B.weight": B0,
                "base_model.model.model.layers.0.mlp.down_proj.lora_A.weight": A0,
                "base_model.model.model.layers.0.mlp.down_proj.lora_B.weight": B0,
            },
            str(ldir / "adapter_model.safetensors"),
        )
        lora_dirs.append(str(ldir))

    out_gguf = tmp_path / "toy-merged-q4_k_m.gguf"
    rec = merge_lora_into_gguf(base_gguf, lora_dirs, out_gguf, mode="sr-stay", seed=42, verbose=False)
    assert rec["exact_file_size_preserved"] is True
    assert rec["total_merged_tensors"] == 4  # 2 tensors x 2 sequential adapters
    assert rec["total_shrunk_scales"] == 0
    assert rec["mean_wt_subspace_ret_pct"] > 90.0

    # Verify untouched tensor in output GGUF is bit-for-bit identical to base GGUF!
    idx_out = open_gguf_index(str(out_gguf))
    assert idx_out.read_tensor_raw("blk.1.attn_output.weight") == raw_untouched
    assert idx_out.read_tensor_raw("blk.0.attn_output.weight") != raw_q4k
    assert idx_out.read_tensor_raw("blk.0.ffn_down.weight") != raw_q6k


def test_awq_high_overflow_warning_triggers_on_scale_mismatched_adapter(tmp_path: Path):
    from safetensors.numpy import save_file

    rows, cols, r = 128, 256, 4
    dims_gguf = (cols, rows)
    raw_q4k = _make_random_ggml_bytes(rows, cols, 12, seed=77)
    base_gguf = tmp_path / "awq-scaled-toy.gguf"
    _write_minimal_gguf(base_gguf, [("blk.0.ffn_down.weight", dims_gguf, 12, raw_q4k)], arch="qwen2")

    rng = np.random.default_rng(77)
    ldir = tmp_path / "huge_mismatch_lora"
    ldir.mkdir()
    (ldir / "adapter_config.json").write_text(json.dumps({"r": r, "lora_alpha": 2 * r}), encoding="utf-8")
    # Deliberately oversized delta (like un-rescaled HF LoRA hitting an AWQ 0.3x down_proj)
    B0 = rng.normal(0.0, 2.0, size=(rows, r)).astype(np.float32)
    A0 = rng.normal(0.0, 2.0, size=(r, cols)).astype(np.float32)
    save_file(
        {
            "base_model.model.model.layers.0.mlp.down_proj.lora_A.weight": A0,
            "base_model.model.model.layers.0.mlp.down_proj.lora_B.weight": B0,
        },
        str(ldir / "adapter_model.safetensors"),
    )
    out_gguf = tmp_path / "awq-merged.gguf"
    rec = merge_lora_into_gguf(base_gguf, [str(ldir)], out_gguf, mode="sr", seed=42, verbose=False)
    assert rec["total_shrunk_scales"] == 0
    assert len(rec["warnings"]) >= 1
    assert "AWQ/SmoothQuant" in rec["warnings"][0]


def test_v721_mse_opt_sr_hb_and_bilateral_on_raw_ggml():
    rng = np.random.default_rng(721)
    rows, cols, r = 256, 256, 8
    dims_gguf = (cols, rows)

    # 1. MXFP4 mse_opt blocks spurious +1 UE8M0 jump on tiny +0.5% boundary nudge.
    raw_mx = bytearray(_make_random_ggml_bytes(rows, cols, 39, seed=721))
    b_mx = np.frombuffer(raw_mx, dtype=np.uint8).reshape(-1, 17).copy()
    b_mx[0, 1] = (b_mx[0, 1] & 0xF0) | 7  # +6.0 peak code in block 0
    raw_mx_b = b_mx.tobytes()
    w0_mx = dequantize_ggml_blocks(raw_mx_b, dims_gguf, 39)
    dW_nudge = np.zeros_like(w0_mx)
    dW_nudge[0, 0] = w0_mx[0, 0] * np.float32(0.005)
    _, m_nomse = merge_delta_into_ggml_bytes(raw_mx_b, dims_gguf, 39, dW_nudge, mode="nearest", mse_opt=False)
    _, m_mse = merge_delta_into_ggml_bytes(raw_mx_b, dims_gguf, 39, dW_nudge, mode="nearest", mse_opt=True)
    assert m_nomse["grown_scale_blocks"] == 1
    assert m_mse["grown_scale_blocks"] == 0 and m_mse["shrunk_scale_blocks"] == 0

    # 2. Q4_K sr-hb (beta=1.0) & bilateral both preserve exact byte length and 0 shrunk scales.
    raw_q4k = _make_random_ggml_bytes(rows, cols, 12, seed=722)
    B, _ = np.linalg.qr(rng.normal(size=(rows, r)).astype(np.float32), mode="reduced")
    A = rng.normal(0.0, 0.008, size=(r, cols)).astype(np.float32)
    dW = (B @ A).astype(np.float32)
    out_hb, m_hb = merge_delta_into_ggml_bytes(raw_q4k, dims_gguf, 12, dW, mode="sr-hb", seed=42, lora_B=B, lora_A=A)
    assert len(out_hb) == len(raw_q4k)
    assert m_hb["shrunk_scale_blocks"] == 0
    assert m_hb["wt_subspace_ret_pct"] > 85.0

    V_hw, _ = np.linalg.qr(rng.normal(size=(cols, 8)).astype(np.float64), mode="reduced")
    out_bi, m_bi = merge_delta_into_ggml_bytes(
        raw_q4k, dims_gguf, 12, dW, mode="bilateral", lora_B=B, lora_A=A, subspace_v=V_hw, lam_sig=40.0
    )
    assert len(out_bi) == len(raw_q4k)
    assert m_bi["shrunk_scale_blocks"] == 0
