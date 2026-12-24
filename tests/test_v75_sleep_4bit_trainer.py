"""Offline pure-CPU unit tests for CORTEX v75.0 Master-Weight-Free 4-Bit Sleep Continual Trainer."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import torch

os.environ["HIP_VISIBLE_DEVICES"] = "-1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["ROCR_VISIBLE_DEVICES"] = "-1"

from cortex_lab.curvature_4bit import (
    extract_hessian_bank_from_activations,
    merge_hessian_banks_lowrank,
    precondition_grad_woodbury_fp64,
)
from cortex_lab.gguf_xray import dequantize_ggml_blocks, open_gguf_index
from cortex_lab.sleep_trainer_4bit import Sleep4BitLinear, patch_gguf_tensors_inplace
from tests.test_gguf_inplace_merger import _make_random_ggml_bytes, _write_minimal_gguf


def test_gram_eigh_hessian_matches_svd_on_wide_matrix():
    rng = np.random.default_rng(7501)
    # Wide down_proj-style aspect ratio: N_tok=96 < d_in=640
    X = rng.standard_normal((96, 640))
    V_true, _ = np.linalg.qr(rng.standard_normal((640, 12)), mode="reduced")
    X = X + (rng.standard_normal((96, 12)) * 15.0) @ V_true.T

    bank = extract_hessian_bank_from_activations({"m": X}, top_k=32)
    ent = bank["m"]
    _, S, Vt = np.linalg.svd(X, full_matrices=False)
    ev_svd = (S[:32] ** 2) / 96.0
    assert np.max(np.abs(ent["evals"] - ev_svd)) < 1e-9
    # Verify eigenvectors reconstruct H_k = V diag(ev) V^T identically
    Hk_eigh = (ent["V_hw"] * ent["evals"][None, :]) @ ent["V_hw"].T
    Hk_svd = (Vt[:32].T * ev_svd[None, :]) @ Vt[:32]
    assert np.max(np.abs(Hk_eigh - Hk_svd)) < 1e-8


def test_merge_hessian_banks_lowrank_matches_dense_sum():
    rng = np.random.default_rng(7502)
    X1 = rng.standard_normal((48, 256))
    X2 = rng.standard_normal((48, 256)) * 2.5
    b1 = extract_hessian_bank_from_activations({"m": X1}, top_k=48)
    b2 = extract_hessian_bank_from_activations({"m": X2}, top_k=48)
    merged = merge_hessian_banks_lowrank(b1, b2, weight_b=0.5, top_k=64)

    H1 = (X1.T @ X1) / 48.0
    H2 = (X2.T @ X2) / 48.0
    scale_b = 0.5 * (float(np.trace(H1)) / float(np.trace(H2)))
    H_dense = H1 + scale_b * H2
    ev_dense = np.linalg.eigh(0.5 * (H_dense + H_dense.T))[0][::-1][:64]
    assert np.max(np.abs(merged["m"]["evals"] - ev_dense)) < 1e-8


def test_woodbury_grad_preconditioning_exact_and_suppresses_highway_energy():
    rng = np.random.default_rng(7503)
    d_in, r, k = 128, 8, 16
    V, _ = np.linalg.qr(rng.standard_normal((d_in, k)), mode="reduced")
    mu = np.linspace(100.0, 10.0, k)
    H = (V * mu[None, :]) @ V.T
    tot_tr = float(np.sum(mu))
    rho = 0.05
    lam = rho * tot_tr / float(d_in)

    G = rng.standard_normal((r, d_in))
    Gt = precondition_grad_woodbury_fp64(G, V, mu, tot_tr, rho=rho, preserve_norm=False)
    Gt_exact = np.linalg.solve(H + lam * np.eye(d_in), G.T).T
    assert np.max(np.abs(Gt - Gt_exact)) < 1e-10

    Gt_norm = precondition_grad_woodbury_fp64(G, V, mu, tot_tr, rho=rho, preserve_norm=True)
    assert abs(float(np.linalg.norm(Gt_norm)) - float(np.linalg.norm(G))) < 1e-10
    # Highway curvature energy tr(Gt H Gt^T) must drop drastically compared to raw G!
    e_raw = float(np.sum((G @ V) ** 2 * mu[None, :]))
    e_pre = float(np.sum((Gt_norm @ V) ** 2 * mu[None, :]))
    assert e_pre < e_raw * 0.02


@pytest.mark.parametrize("type_id", [12, 39])
def test_sleep4bit_linear_real_backprop_sleep_and_binary_gguf_roundtrip(tmp_path: Path, type_id: int):
    torch.manual_seed(7504)
    rng = np.random.default_rng(7504 + type_id)
    rows, cols = 256, 256
    dims_g = (cols, rows)
    raw0 = _make_random_ggml_bytes(rows, cols, type_id, seed=91 + type_id)
    gguf_file = tmp_path / f"sleep_test_{type_id}.gguf"
    _write_minimal_gguf(gguf_file, [("blk.0.attn_output.weight", dims_g, type_id, raw0)], arch="qwen2")
    orig_size = gguf_file.stat().st_size

    layer = Sleep4BitLinear(raw0, dims_g, type_id, r=8, lora_alpha=16.0, view_dtype=torch.float32)
    mem = layer.memory_footprint_bytes()
    assert mem["memory_reduction_x"] >= 7.0
    assert mem["base_4bit_bytes"] == len(raw0)

    # Synthetic highway bank + 2 sequential real-backprop tasks
    X_benign = rng.standard_normal((64, cols))
    V_b, _ = np.linalg.qr(rng.standard_normal((cols, 12)), mode="reduced")
    X_benign = X_benign + (rng.standard_normal((64, 12)) * 8.0) @ V_b.T
    hb_cum = extract_hessian_bank_from_activations({"m": X_benign}, top_k=16)

    for task_i in range(2):
        layer.reset_working_buffer(seed=10 + task_i)
        opt = torch.optim.AdamW([layer.lora_A, layer.lora_B], lr=1e-2)
        x_in = torch.from_numpy(rng.standard_normal((16, cols)).astype(np.float32))
        y_tgt = torch.from_numpy(rng.standard_normal((16, rows)).astype(np.float32)) * 0.1
        loss_0 = None
        for _ in range(8):
            opt.zero_grad()
            out = layer(x_in)
            loss = torch.nn.functional.mse_loss(out, y_tgt)
            if loss_0 is None:
                loss_0 = float(loss.item())
            loss.backward()
            gt = precondition_grad_woodbury_fp64(
                layer.lora_A.grad.detach().numpy(),
                hb_cum["m"]["V_hw"],
                hb_cum["m"]["evals"],
                hb_cum["m"]["total_trace"],
                rho=0.05,
            )
            layer.lora_A.grad.copy_(torch.from_numpy(gt.astype(np.float32)))
            opt.step()
        assert float(loss.item()) < loss_0
        mr = layer.sleep_consolidate(mode="bilat-auto", seed=42 + task_i, subspace_v=hb_cum["m"]["V_mu"], reset_buffer=True)
        assert mr["shrunk_scale_blocks"] == 0
        assert mr["wt_subspace_ret_pct"] >= 80.0
        # Buffer must be exactly zeroed after sleep!
        assert float(layer.lora_B.detach().abs().max().item()) == 0.0

    # Patch binary .gguf on disk and confirm 1:1 byte size + bit-exact reload!
    patch_info = patch_gguf_tensors_inplace(gguf_file, {"model.layers.0.self_attn.o_proj": layer.raw_bytes})
    assert patch_info["patched_tensors"] == 1
    assert gguf_file.stat().st_size == orig_size
    gidx = open_gguf_index(str(gguf_file))
    disk_raw = gidx.read_tensor_raw("blk.0.attn_output.weight")
    assert disk_raw == layer.raw_bytes
    w_disk = dequantize_ggml_blocks(disk_raw, dims_g, type_id)
    assert np.array_equal(w_disk, dequantize_ggml_blocks(layer.raw_bytes, dims_g, type_id))
