"""Unit tests for CORTEX v78.0 (Paper XX): Escher-Polar KV Cache, Salience-Spill Pinning,
Hadamard Activation Folding, and Portable Reversible .escherdiff 4-Bit Brain Patches.
Strictly 0.0 MB GPU VRAM. Zero AI dashes.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

os.environ["HIP_VISIBLE_DEVICES"] = "-1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["ROCR_VISIBLE_DEVICES"] = "-1"

import numpy as np
import pytest
import torch

from cortex_lab.escher_diff_patch import (
    apply_escher_diff,
    create_escher_diff,
    load_escher_diff,
    rollback_escher_diff,
    run_escher_patch_demo,
    save_escher_diff,
    verify_escher_diff,
)
from cortex_lab.escher_kv_cache import (
    build_kv_quant_tables,
    measure_rope_rotation_isotropy,
    quantize_kv_tensor_torch,
    run_escher_kv_bench,
    select_salience_spill_pins,
)
from cortex_lab.escher_rocm_bench import verify_hadamard_activation_folding_cpu


def test_rope_rotation_isotropy_e4p_and_e3p_beat_baselines() -> None:
    res = measure_rope_rotation_isotropy(n_pairs=1200, n_angles=36, seed=42)
    m = res["methods"]
    # 4-bit E4P beats NF4 and Untwisted Polar on both SQNR and attention dot RMSE
    assert m["2D_E4P_Half"]["mean_sqnr_db"] > m["1D_NF4"]["mean_sqnr_db"] + 0.35
    assert m["2D_E4P_Half"]["mean_sqnr_db"] > m["2D_Polar16x16_Untw"]["mean_sqnr_db"] + 2.0
    assert m["2D_E4P_Half"]["dot_rmse"] < m["1D_NF4"]["dot_rmse"]
    assert m["2D_E4P_Half"]["dot_rmse"] < m["2D_Polar16x16_Untw"]["dot_rmse"]
    # 3-bit E3P Golden beats NF3 and Untwisted Polar on SQNR, phase error, and dot RMSE
    assert m["2D_E3P_Golden"]["mean_sqnr_db"] > m["1D_NF3"]["mean_sqnr_db"] + 0.20
    assert m["2D_E3P_Golden"]["mean_sqnr_db"] > m["2D_Polar8x8_Untw"]["mean_sqnr_db"] + 2.0
    assert m["2D_E3P_Golden"]["dot_rmse"] < m["1D_NF3"]["dot_rmse"]
    assert m["2D_E3P_Golden"]["phase_err_deg"] < m["2D_Polar8x8_Untw"]["phase_err_deg"] - 4.0


def test_salience_spill_pins_1char_symbol_flip_and_keeps_exact_kv() -> None:
    toks = (
        ["The", " routine", " telemetry", " stayed", " calm", " across", " sectors"] * 20
        + [" alert", " credential", " auth", "_", "v", "8", " passcode", " 73910428"]
        + [" standard", " status", " green", " idle", " nominal", " steady", " ok"] * 20
    )
    pins = select_salience_spill_pins(toks, sink_tokens=4, recent_window=4, pin_fraction=0.05)
    needle_v8 = 20 * 7 + 5
    needle_pass = 20 * 7 + 7
    assert pins["pin_mask"][needle_v8]
    assert pins["pin_mask"][needle_pass]
    assert pins["bloom_bytes"] == 128
    assert pins["bloom_spills"] >= 2
    assert pins["compression_vs_bf16"] >= 3.5

    # Verify exact preservation on pinned tokens inside quantize_kv_tensor_torch
    tables = build_kv_quant_tables()
    torch.manual_seed(7)
    K = torch.randn(1, 2, len(toks), 128, dtype=torch.float32)
    K_q_had, sq_had = quantize_kv_tensor_torch(K, "2D_E3P_Golden", tables, mode="hadamard_online", pin_mask=pins["pin_mask"])
    K_q_rope, sq_rope = quantize_kv_tensor_torch(K, "2D_E3P_Golden", tables, mode="native_rope_plane", pin_mask=pins["pin_mask"])
    assert sq_had > 14.5
    assert sq_rope > 14.5
    assert torch.allclose(K[:, :, needle_v8, :], K_q_had[:, :, needle_v8, :], atol=1e-6)
    assert torch.allclose(K[:, :, needle_pass, :], K_q_rope[:, :, needle_pass, :], atol=1e-6)


def test_hadamard_activation_folding_exact_equivalence() -> None:
    res = verify_hadamard_activation_folding_cpu(out_f=256, in_f=256, batch=4)
    assert res["ok"]
    assert res["max_abs_err"] < 1e-4
    assert res["e4p_fp16_lut_bytes"] == 1024
    assert res["e3p_fp16_lut_bytes"] == 256


def test_escher_diff_patch_roundtrip_tamper_and_wrong_base_rejection() -> None:
    demo = run_escher_patch_demo()
    assert demo["ok"]
    assert demo["tamper_rejected"]
    assert demo["bit_exact_rollback"]
    assert demo["subspace_retention_pct"] > 99.0
    assert demo["summary"]["size_ratio_pct"] < 10.0

    # Disk persistence + wrong-base rejection
    rng = np.random.default_rng(11)
    base = rng.integers(0, 256, size=(64, 64), dtype=np.uint8)
    upd = base.copy()
    upd[0, 3] = np.uint8((int(upd[0, 3]) + 1) % 256)
    upd[17, 42] = np.uint8((int(upd[17, 42]) + 5) % 256)
    patch = create_escher_diff({"layer0.o_proj": (base, upd)}, metadata={"note": "unit_test"})
    with tempfile.TemporaryDirectory() as td:
        p = save_escher_diff(patch, Path(td) / "skill.escherdiff.json")
        loaded = load_escher_diff(p)
        ok, _ = verify_escher_diff(loaded)
        assert ok

    # Wrong base must raise ValueError before mutating
    wrong_base = base.copy()
    wrong_base[63, 63] = np.uint8((int(wrong_base[63, 63]) + 1) % 256)
    with pytest.raises(ValueError, match="Base SHA-256 mismatch"):
        apply_escher_diff({"layer0.o_proj": wrong_base}, patch)

    applied = apply_escher_diff({"layer0.o_proj": base}, patch)
    assert np.array_equal(applied["layer0.o_proj"], upd)
    rolled = rollback_escher_diff(applied, patch)
    assert np.array_equal(rolled["layer0.o_proj"], base)


def test_cli_smoke_bench_helpers() -> None:
    kv = run_escher_kv_bench()
    assert kv["ok"]
    assert kv["salience_spill_pinning"]["needle_auth_v8_pinned"]
