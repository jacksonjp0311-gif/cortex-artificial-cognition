"""Offline pure-CPU unit tests for CORTEX v76.0 O(1-layer) Streaming 4-Bit Autograd, Dual-Core H_dual, & Post-Adam Woodbury."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

os.environ["HIP_VISIBLE_DEVICES"] = "-1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["ROCR_VISIBLE_DEVICES"] = "-1"

from cortex_lab.curvature_4bit import (
    extract_hessian_bank_from_activations,
    merge_dual_core_highway_bank,
)
from cortex_lab.gguf_xray import dequantize_ggml_blocks, open_gguf_index
from cortex_lab.sleep_trainer_4bit import patch_gguf_tensors_inplace
from cortex_lab.streaming_4bit_autograd import (
    Sleep4BitStreamingLinear,
    build_woodbury_cache_torch,
    dequantize_q4k_torch,
    dequantize_q6k_torch,
    woodbury_project_torch,
)
from tests.test_gguf_inplace_merger import _make_random_ggml_bytes, _write_minimal_gguf


@pytest.mark.parametrize("type_id", [12, 14])
def test_streaming_q4k_q6k_torch_dequant_and_grad_bit_exact(type_id: int):
    torch.manual_seed(7601)
    rows, cols = 256, 256
    dims_g = (cols, rows)
    raw = _make_random_ggml_bytes(rows, cols, type_id, seed=7601 + type_id)
    w_ref = dequantize_ggml_blocks(raw, dims_g, type_id)

    u8 = torch.from_numpy(np.frombuffer(raw, dtype=np.uint8).copy())
    w_t = dequantize_q4k_torch(u8, rows, cols, out_dtype=torch.float32) if type_id == 12 else dequantize_q6k_torch(u8, rows, cols, out_dtype=torch.float32)
    assert float(np.max(np.abs(w_ref - w_t.numpy()))) < 1e-6

    layer = Sleep4BitStreamingLinear(raw, dims_g, type_id, r=8, lora_alpha=16.0, device="cpu")
    with torch.no_grad():
        layer.lora_B.normal_(0.0, 0.02)

    x_st = torch.randn(4, 16, cols, dtype=torch.float32, requires_grad=True)
    y_st = layer(x_st)
    y_st.pow(2).mean().backward()

    # Exact dense reference forward + backward
    x_ref = x_st.detach().clone().requires_grad_(True)
    A_ref = layer.lora_A.detach().clone().requires_grad_(True)
    B_ref = layer.lora_B.detach().clone().requires_grad_(True)
    y_ref = F.linear(x_ref, w_t) + layer.lora_scale * F.linear(F.linear(x_ref, A_ref), B_ref)
    y_ref.pow(2).mean().backward()

    assert float((y_st - y_ref).abs().max().item()) < 1e-5
    assert float((layer.lora_A.grad - A_ref.grad).abs().max().item()) < 1e-5
    assert float((layer.lora_B.grad - B_ref.grad).abs().max().item()) < 1e-5
    assert float((x_st.grad - x_ref.grad).abs().max().item()) < 1e-5
    # Verify NO persistent BF16/FP32 base weight buffer is stored on the module!
    buf_names = {n for n, _ in layer.named_buffers()}
    assert buf_names == {"raw_u8"}


def test_dual_core_highway_bank_prevents_exponential_dilution_over_t20():
    rng = np.random.default_rng(7602)
    d_in = 256
    V_core_true, _ = np.linalg.qr(rng.standard_normal((d_in, 16)), mode="reduced")
    X0 = rng.standard_normal((96, d_in)) * 0.2 + (rng.standard_normal((96, 16)) * 12.0) @ V_core_true.T
    hb_core = extract_hessian_bank_from_activations({"m": X0}, top_k=64)

    # Simulate 20 sequential tasks with novel orthogonal subspaces
    task_banks = []
    for t in range(20):
        Xt = rng.standard_normal((48, d_in)) * 0.5
        task_banks.append(extract_hessian_bank_from_activations({"m": Xt}, top_k=16))

    h_dual = merge_dual_core_highway_bank(hb_core, task_banks, core_k=32, novel_k=32, novel_weight=0.85)
    ent = h_dual["m"]
    assert ent["V_hw"].shape == (d_in, 64)
    # Verify core general highways retain >95% alignment even after T=20 tasks (0 exponential dilution!)
    proj = ent["V_hw"].T @ V_core_true
    core_overlap = float(np.mean(np.sum(proj ** 2, axis=0)))
    assert core_overlap > 0.99
    # And verify top-16 core eigenvalues were NOT diluted!
    assert float(np.sum(ent["evals"][:16])) >= 0.95 * float(np.sum(hb_core["m"]["evals"][:16]))


def test_nullinit_and_post_adam_woodbury_step_suppresses_highway_leakage(tmp_path: Path):
    torch.manual_seed(7603)
    rng = np.random.default_rng(7603)
    rows, cols = 256, 256
    dims_g = (cols, rows)
    raw0 = _make_random_ggml_bytes(rows, cols, 12, seed=7603)
    gguf_file = tmp_path / "v76_streaming.gguf"
    _write_minimal_gguf(gguf_file, [("blk.0.attn_output.weight", dims_g, 12, raw0)], arch="qwen2")
    orig_size = gguf_file.stat().st_size

    V_hw, _ = np.linalg.qr(rng.standard_normal((cols, 16)), mode="reduced")
    X_b = rng.standard_normal((96, cols)) * 0.2 + (rng.standard_normal((96, 16)) * 10.0) @ V_hw.T
    hb = extract_hessian_bank_from_activations({"m": X_b}, top_k=32)

    layer = Sleep4BitStreamingLinear(raw0, dims_g, 12, r=8, lora_alpha=16.0, device="cpu")
    # 1. Compare raw Gaussian init vs NullInit A highway energy
    layer.reset_working_buffer(seed=1, hb_entry=None)
    A_raw = layer.lora_A.detach().numpy().copy()
    e_raw = float(np.sum((A_raw @ hb["m"]["V_hw"]) ** 2 * hb["m"]["evals"][None, :]))

    layer.reset_working_buffer(seed=1, hb_entry=hb["m"], rho=0.05)
    A_null = layer.lora_A.detach().numpy().copy()
    e_null = float(np.sum((A_null @ hb["m"]["V_hw"]) ** 2 * hb["m"]["evals"][None, :]))
    assert e_null < e_raw * 0.05

    # 2. Run Post-Adam Woodbury step + Trilateral sleep + bit-exact .gguf disk patch
    opt = torch.optim.AdamW([layer.lora_A, layer.lora_B], lr=1e-2)
    wb_cache = build_woodbury_cache_torch(hb, rho=0.05, device="cpu")
    x_in = torch.from_numpy(rng.standard_normal((8, cols)).astype(np.float32))
    y_tgt = torch.from_numpy(rng.standard_normal((8, rows)).astype(np.float32)) * 0.1
    for _ in range(5):
        opt.zero_grad()
        loss = F.mse_loss(layer(x_in), y_tgt)
        loss.backward()
        prev_A = layer.lora_A.detach().clone()
        opt.step()
        with torch.no_grad():
            V, coeff, lam = wb_cache["m"]
            dA = layer.lora_A.detach() - prev_A
            layer.lora_A.copy_(prev_A + woodbury_project_torch(dA, V, coeff, lam))

    # Final A still has dramatically suppressed highway energy!
    A_fin = layer.lora_A.detach().numpy()
    e_fin = float(np.sum((A_fin @ hb["m"]["V_hw"]) ** 2 * hb["m"]["evals"][None, :]))
    assert e_fin < e_raw * 0.10

    mr = layer.sleep_consolidate(mode="bilat-auto", seed=42, subspace_v=hb["m"]["V_mu"], reset_buffer=True)
    assert mr["shrunk_scale_blocks"] == 0
    assert mr["wt_subspace_ret_pct"] >= 80.0
    assert float(layer.lora_B.detach().abs().max().item()) == 0.0

    patch_gguf_tensors_inplace(gguf_file, {"model.layers.0.self_attn.o_proj": layer.raw_bytes})
    assert gguf_file.stat().st_size == orig_size
    assert open_gguf_index(str(gguf_file)).read_tensor_raw("blk.0.attn_output.weight") == layer.raw_bytes
