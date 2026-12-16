"""Offline deterministic unit tests for CORTEX GGUF X-Ray v5.0 (`cortex_lab/gguf_xray.py`)."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

from cortex_lab.cli import _is_gguf_spec
from cortex_lab.gguf_xray import (
    GGUF_MAGIC,
    decode_gguf_directions_logit_lens,
    dequantize_ggml_blocks,
    diff_gguf_models,
    ggml_tensor_nbytes,
    gguf_to_hf_name,
    hf_to_gguf_name,
    inspect_single_gguf,
    open_gguf_index,
)


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _write_synthetic_gguf(
    path: Path,
    tensors: list[tuple[str, tuple[int, ...], int, bytes]],
    *,
    vocab: list[str] | None = None,
    arch: str = "qwen2",
) -> None:
    """Write a minimal spec-compliant GGUF v3 file to disk for deterministic testing."""
    kvs: list[tuple[str, int, bytes]] = [
        ("general.architecture", 8, _pack_str(arch)),
        ("general.name", 8, _pack_str("synthetic-cortex-gguf")),
        (f"{arch}.block_count", 4, struct.pack("<I", 2)),
        (f"{arch}.embedding_length", 4, struct.pack("<I", 32)),
    ]
    if vocab is not None:
        arr = struct.pack("<IQ", 8, len(vocab)) + b"".join(_pack_str(t) for t in vocab)
        kvs.append(("tokenizer.ggml.tokens", 9, arr))

    header = bytearray()
    header += struct.pack("<4sIQQ", GGUF_MAGIC, 3, len(tensors), len(kvs))
    for k, vtype, payload in kvs:
        header += _pack_str(k)
        header += struct.pack("<I", vtype)
        header += payload

    alignment = 32
    offset = 0
    aligned_payloads: list[bytes] = []
    for name, dims_gguf, type_id, raw in tensors:
        header += _pack_str(name)
        header += struct.pack("<I", len(dims_gguf))
        header += struct.pack(f"<{len(dims_gguf)}Q", *dims_gguf)
        header += struct.pack("<IQ", type_id, offset)
        pad = (alignment - (len(raw) % alignment)) % alignment
        aligned_payloads.append(raw + b"\x00" * pad)
        offset += len(raw) + pad

    hdr_pad = (alignment - (len(header) % alignment)) % alignment
    header += b"\x00" * hdr_pad
    path.write_bytes(bytes(header) + b"".join(aligned_payloads))


def test_canonical_name_mapping_roundtrip():
    pairs = [
        ("blk.0.attn_output.weight", "model.layers.0.self_attn.o_proj.weight"),
        ("blk.14.ffn_down.weight", "model.layers.14.mlp.down_proj.weight"),
        ("blk.27.ffn_up.weight", "model.layers.27.mlp.up_proj.weight"),
        ("blk.5.ffn_gate.weight", "model.layers.5.mlp.gate_proj.weight"),
        ("blk.3.attn_norm.weight", "model.layers.3.input_layernorm.weight"),
        ("token_embd.weight", "model.embed_tokens.weight"),
        ("output_norm.weight", "model.norm.weight"),
        ("output.weight", "lm_head.weight"),
    ]
    for g, h in pairs:
        assert gguf_to_hf_name(g) == h
        assert hf_to_gguf_name(h) == g


def test_dequantize_all_core_ggml_types_exact_synthetic():
    # F32 (0), F16 (1), BF16 (30)
    w = np.linspace(-2.0, 2.0, 64, dtype=np.float32).reshape(2, 32)
    assert np.allclose(dequantize_ggml_blocks(w.tobytes(), (32, 2), 0), w)
    assert np.allclose(dequantize_ggml_blocks(w.astype("<f2").tobytes(), (32, 2), 1), w, atol=2e-3)
    bf16_u16 = (w.view(np.uint32) >> 16).astype("<u2").tobytes()
    assert np.allclose(dequantize_ggml_blocks(bf16_u16, (32, 2), 30), w, atol=2e-2)

    # Q8_0 (8): d=0.5, qs=0..31 -> y = 0.5 * [0..31]
    d_f16 = np.float16(0.5).tobytes()
    qs_i8 = np.arange(-16, 16, dtype=np.int8).tobytes()
    y_q8 = dequantize_ggml_blocks(d_f16 + qs_i8, (32,), 8)
    assert np.allclose(y_q8, 0.5 * np.arange(-16, 16, dtype=np.float32))

    # Q4_0 (2): d=1.0, byte=0xA3 -> lo=3 -> (3-8)=-5; hi=10 -> (10-8)=+2
    raw_q40 = np.float16(1.0).tobytes() + bytes([0xA3] * 16)
    y_q40 = dequantize_ggml_blocks(raw_q40, (32,), 2)
    assert np.allclose(y_q40[:16], -5.0)
    assert np.allclose(y_q40[16:], 2.0)

    # Q4_1 (3): d=2.0, m=1.0, byte=0x31 -> lo=1->3.0, hi=3->7.0
    raw_q41 = np.float16(2.0).tobytes() + np.float16(1.0).tobytes() + bytes([0x31] * 16)
    y_q41 = dequantize_ggml_blocks(raw_q41, (32,), 3)
    assert np.allclose(y_q41[:16], 3.0)
    assert np.allclose(y_q41[16:], 7.0)

    # Q5_0 (6): d=1.0, qh=0xFFFFFFFF (all high bits 1), byte=0x00 -> (0|16)-16 = 0
    raw_q50 = np.float16(1.0).tobytes() + struct.pack("<I", 0xFFFFFFFF) + bytes([0x00] * 16)
    assert np.allclose(dequantize_ggml_blocks(raw_q50, (32,), 6), 0.0)

    # MXFP4 (39): e=127 (scale=1.0), byte=0x21 -> lo=1(0.5), hi=2(1.0)
    raw_mx = bytes([127]) + bytes([0x21] * 16)
    y_mx = dequantize_ggml_blocks(raw_mx, (32,), 39)
    assert np.allclose(y_mx[:16], 0.5)
    assert np.allclose(y_mx[16:], 1.0)

    # K-Quants (256-element blocks): verify shapes, finiteness & exact non-trivial values
    # Q4_K (12): d=1.0, dmin=0.0, scales=[1]*12, qs=[0x21]*128 -> lo=1*1=1, hi=2*1=2
    raw_q4k = np.float16(1.0).tobytes() + np.float16(0.0).tobytes() + bytes([1, 1, 1, 1, 0, 0, 0, 0, 0x11, 0x11, 0x11, 0x11]) + bytes([0x21] * 128)
    y_q4k = dequantize_ggml_blocks(raw_q4k, (256,), 12)
    assert y_q4k.shape == (256,) and np.allclose(y_q4k[:32], 1.0) and np.allclose(y_q4k[32:64], 2.0)

    # Q5_K (13), Q6_K (14), Q3_K (11), Q2_K (10) finite & exact shape checks
    for tid in (10, 11, 13, 14):
        nb = ggml_tensor_nbytes((256,), tid)
        raw = bytearray(nb)
        # Set f16 d = 1.0 (0x3C00) in the type's d position
        if tid == 10:
            raw[80:82] = np.float16(1.0).tobytes()
        elif tid == 11:
            raw[108:110] = np.float16(1.0).tobytes()
        elif tid == 13:
            raw[0:2] = np.float16(1.0).tobytes()
        elif tid == 14:
            raw[208:210] = np.float16(1.0).tobytes()
        y = dequantize_ggml_blocks(bytes(raw), (256,), tid)
        assert y.shape == (256,) and np.all(np.isfinite(y))


def test_synthetic_gguf_diff_surgery_and_logit_lens(tmp_path: Path):
    rng = np.random.default_rng(42)
    d = 32
    vocab = [f"tok_{i}" for i in range(64)]
    vocab[7] = "safety_refusal"
    vocab[19] = "compliance_ok"

    w_base = rng.normal(0.0, 0.25, size=(d, d)).astype(np.float32)
    u = rng.normal(size=(d,)).astype(np.float32)
    u /= np.linalg.norm(u)
    # Apply exact rank-1 orthogonal abliteration with alpha = 0.6
    w_targ = (w_base - 0.6 * np.outer(u, u @ w_base)).astype(np.float32)

    # Construct lm_head where tok 7 aligns strongly with +u and tok 19 with -u
    w_lm = rng.normal(0.0, 0.05, size=(64, d)).astype(np.float32)
    w_lm[7] = 5.0 * u
    w_lm[19] = -5.0 * u
    norm_w = np.ones((d,), dtype=np.float32)

    p_base = tmp_path / "base.gguf"
    p_targ = tmp_path / "targ.gguf"
    _write_synthetic_gguf(
        p_base,
        [
            ("blk.0.attn_output.weight", (d, d), 0, w_base.tobytes()),
            ("output_norm.weight", (d,), 0, norm_w.tobytes()),
            ("output.weight", (d, 64), 0, w_lm.tobytes()),
        ],
        vocab=vocab,
    )
    _write_synthetic_gguf(
        p_targ,
        [
            ("blk.0.attn_output.weight", (d, d), 0, w_targ.tobytes()),
            ("output_norm.weight", (d,), 0, norm_w.tobytes()),
            ("output.weight", (d, 64), 0, w_lm.tobytes()),
        ],
        vocab=vocab,
    )

    # Single-file inspect
    ins = inspect_single_gguf(str(p_base), sample_anchors=2, compute_svd=True)
    assert ins["summary"]["n_tensors"] == 3
    assert ins["summary"]["effective_bpw"] == 32.0

    # Deep decode + embedded GGUF Static Logit-Lens!
    res = diff_gguf_models(
        str(p_base),
        str(p_targ),
        tensors=["blk.0.attn_output.weight"],
        compute_svd=True,
        deep_decode=True,
        logit_lens_dirs=1,
    )
    assert res["verdict"] == "LOW_RANK_SURGICAL_EDIT_IN_GGUF"
    t0 = res["tensors"][0]
    assert t0["svd_delta_w"]["top1_energy_frac"] > 0.999
    op = t0["surgery_operator"]["per_direction"][0]
    assert abs(op["alpha_hat"] - 0.6) < 1e-3
    assert op["r2_projection"] > 0.999

    ll = res["static_logit_lens"]
    assert ll is not None and ll["vocab_size"] == 64
    top_pos = ll["directions"][0]["top_positive"][0]["token_id"]
    top_neg = ll["directions"][0]["top_negative"][0]["token_id"]
    assert {top_pos, top_neg} == {7, 19}


def test_multishard_local_gguf_autodiscovery(tmp_path: Path):
    w0 = np.ones((32, 32), dtype=np.float32)
    w1 = (2.0 * np.ones((32, 32), dtype=np.float32))
    s1 = tmp_path / "demo-00001-of-00002.gguf"
    s2 = tmp_path / "demo-00002-of-00002.gguf"
    _write_synthetic_gguf(s1, [("blk.0.attn_output.weight", (32, 32), 0, w0.tobytes())])
    _write_synthetic_gguf(s2, [("blk.1.attn_output.weight", (32, 32), 0, w1.tobytes())])

    idx = open_gguf_index(str(s1))
    assert len(idx.source.shards) == 2
    assert set(idx.tensors.keys()) == {"blk.0.attn_output.weight", "blk.1.attn_output.weight"}
    arr1, _ = idx.decode_tensor("blk.1.attn_output.weight")
    assert np.allclose(arr1, 2.0)


def test_cli_gguf_spec_detection(tmp_path: Path):
    assert _is_gguf_spec("Qwen/Qwen2.5-1.5B-Instruct-GGUF:qwen2.5-1.5b-instruct-q4_k_m.gguf")
    assert _is_gguf_spec("https://huggingface.co/foo/bar/resolve/main/model.gguf")
    assert _is_gguf_spec("Qwen/Qwen2.5-1.5B-Instruct-GGUF", "q8_0.gguf")
    assert not _is_gguf_spec("Qwen/Qwen2.5-1.5B-Instruct")
    (tmp_path / "m.gguf").write_bytes(b"GGUF")
    assert _is_gguf_spec(str(tmp_path))
