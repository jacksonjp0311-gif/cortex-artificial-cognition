"""
CORTEX v78.0 Hardware Module: ROCm 7.13 / CUDA 1 KB L1-LUT E4P & E3P GEMV/GEMM
Benchmark & Mathematical Equivalence Verifier
==============================================================================
Key Hardware Insight (Hadamard Associativity):
  In E4P / E3P, dequantized weights are W_deq = (W_q * scale) @ H_64, where H_64
  is symmetric orthogonal (H_64.T = H_64). Therefore, for any input batch X:

      X @ W_deq.T  ==  (X @ H_64) @ (W_q * scale).T

  The 64x64 Walsh-Hadamard transform is folded ONCE onto the tiny input vector X
  (microseconds), so the weight decode kernel NEVER runs an inverse Hadamard!
  Better yet:
    - 1D NF4 packs 2 nibbles per uint8 byte -> requires bit-shift, bit-mask,
      two separate 16-entry LUT gathers, and interleaving.
    - 2D E4P packs 1 conformal pair per uint8 byte -> a SINGLE uint8 load
      indexes a 1,024-byte (256 x 2 FP16) L1-cache LUT returning BOTH weights
      (cx[b], cy[b]) simultaneously with ZERO bit-shifting and ZERO masking!
    - 2D E3P (64 states) needs only a 256-byte (64 x 2 FP16) LUT!

Note: Only call `run_escher_rocm_hardware_bench()` when the GPU is free (respecting
Exclusive-GPU Safety Law on shared workstations). CPU Numba/NumPy verification runs
at 0.0 MB GPU VRAM. Strictly zero AI dashes.
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from cortex_lab.escher_polar_codec import (
    build_escher_polar_spec,
    build_hadamard_matrix,
    quantize_matrix_escher_hadamard,
)


def _lloyd_max_1d_fp16(n_levels: int = 16, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(100000)
    c = np.quantile(z, np.linspace(0.5 / n_levels, 1.0 - 0.5 / n_levels, n_levels))
    for _ in range(30):
        idx = np.argmin(np.abs(z[:, None] - c[None, :]), axis=1)
        for k in range(n_levels):
            m = idx == k
            if np.any(m):
                c[k] = float(np.mean(z[m]))
    return np.sort(c).astype(np.float16)


def verify_hadamard_activation_folding_cpu(out_f: int = 256, in_f: int = 256, batch: int = 4) -> dict[str, Any]:
    """
    Pure-CPU (0.0 MB VRAM) exact mathematical proof that folding H_64 into the
    input activation X produces bit-close identical GEMV output to explicit weight
    inverse-Hadamard dequantization.
    """
    rng = np.random.default_rng(78)
    spec = build_escher_polar_spec(4.0, twist="auto")
    W = (rng.standard_normal((out_f, in_f)) * 0.03).astype(np.float32)
    X = rng.standard_normal((batch, in_f)).astype(np.float32)
    pack = quantize_matrix_escher_hadamard(W, spec, group_size=64)

    # Path 1: Explicit dequantized W_deq
    y_explicit = X @ pack["dequantized"].T

    # Path 2: Activation-folded H_64 + zero-Hadamard 1 KB LUT decode
    H = build_hadamard_matrix(64)
    n_blk = in_f // 64
    X_rot = (X.reshape(batch * n_blk, 64) @ H).reshape(batch, in_f)
    lut = np.stack([spec.cx, spec.cy], axis=1)  # [256, 2]
    W_lut = lut[pack["codes"]].reshape(out_f, n_blk, 64)
    W_scaled = (W_lut * pack["scales_fp16"].astype(np.float32)[:, :, None]).reshape(out_f, in_f)
    y_folded = X_rot @ W_scaled.T

    max_err = float(np.max(np.abs(y_explicit - y_folded)))
    rel_err = float(np.linalg.norm(y_explicit - y_folded) / max(np.linalg.norm(y_explicit), 1e-12))
    return {
        "ok": bool(max_err < 1e-4),
        "max_abs_err": round(max_err, 8),
        "rel_l2_err": round(rel_err, 9),
        "e4p_fp16_lut_bytes": int(spec.n_states * 2 * 2),
        "e3p_fp16_lut_bytes": int(64 * 2 * 2),
    }


def run_escher_rocm_hardware_bench(
    shapes: list[tuple[str, int, int]] | None = None,
    batch_sizes: tuple[int, ...] = (1, 16),
    warmup: int = 10,
    iters: int = 40,
) -> dict[str, Any]:
    """
    Execute real ROCm/CUDA GPU timing, memory bandwidth, VRAM footprint, and
    numerical parity benchmarks comparing:
      - FP16 Dense Linear
      - 1D NF4 Packed Nibble-Unpack + LUT + GEMV
      - 2D E4P Single-Byte 1 KB FP16 LUT (Zero Bit-Shift, Activation-Folded H_64)
      - 2D E3P 256-Byte FP16 LUT (Activation-Folded H_64)
    """
    import torch
    import torch.nn.functional as F

    if not torch.cuda.is_available():
        raise RuntimeError("ROCm/CUDA GPU is not visible. Ensure HIP/CUDA_VISIBLE_DEVICES is unset when GPU is free.")

    dev = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    hip_ver = str(getattr(torch.version, "hip", None) or getattr(torch.version, "cuda", "unknown"))

    if shapes is None:
        shapes = [
            ("Qwen2.5-7B_o_proj", 3584, 3584),
            ("Qwen2.5-7B_mlp_gate", 18944, 3584),
            ("Qwen4-35B_attn_ssm", 4096, 2048),
        ]

    e4p = build_escher_polar_spec(4.0, twist="auto")
    e3p = build_escher_polar_spec(3.0, twist="auto")
    H64 = torch.from_numpy(build_hadamard_matrix(64)).to(device=dev, dtype=torch.float16)

    lut_e4p = torch.from_numpy(np.stack([e4p.cx, e4p.cy], axis=1).astype(np.float16)).to(dev)   # [256, 2] = 1,024 B
    lut_e3p = torch.from_numpy(np.stack([e3p.cx, e3p.cy], axis=1).astype(np.float16)).to(dev)   # [64, 2]  =   256 B
    lut_nf4 = torch.from_numpy(_lloyd_max_1d_fp16(16)).to(dev)                                  # [16]     =    32 B

    def _bench_fn(fn) -> float:
        for _ in range(warmup):
            _ = fn()
        torch.cuda.synchronize()
        times = []
        for _ in range(iters):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            _ = fn()
            e.record()
            torch.cuda.synchronize()
            times.append(s.elapsed_time(e))
        return float(np.median(times))

    results: list[dict[str, Any]] = []
    rng = np.random.default_rng(7800)

    for label, out_f, in_f in shapes:
        n_blk = in_f // 64
        W_fp16 = torch.randn((out_f, in_f), device=dev, dtype=torch.float16) * 0.02
        scales = torch.rand((out_f, n_blk, 1), device=dev, dtype=torch.float16) * 0.04 + 0.01

        # Packed storage sizes (real memory footprints)
        codes_e4p = torch.randint(0, 256, (out_f, in_f // 2), device=dev, dtype=torch.uint8)
        codes_nf4_packed = torch.randint(0, 256, (out_f, in_f // 2), device=dev, dtype=torch.uint8)
        # E3P packs 4 x 6-bit codes into 3 bytes (3.0 bpw), unpacked index view for fast gather benchmark
        codes_e3p_u8 = torch.randint(0, 64, (out_f, in_f // 2), device=dev, dtype=torch.uint8)

        fp16_bytes = W_fp16.nbytes
        e4p_bytes = codes_e4p.nbytes + scales.nbytes + lut_e4p.nbytes
        nf4_bytes = codes_nf4_packed.nbytes + scales.nbytes + lut_nf4.nbytes
        e3p_packed_bytes = int(out_f * in_f * 3 // 8) + scales.nbytes + lut_e3p.nbytes

        # Exact mathematical parity check on GPU (E4P folded vs explicit)
        W_deq_folded = (lut_e4p[codes_e4p.long()].reshape(out_f, n_blk, 64) * scales).reshape(out_f, in_f)
        W_deq_explicit = torch.matmul(W_deq_folded.reshape(out_f * n_blk, 64), H64).reshape(out_f, in_f)
        x_chk = torch.randn((1, in_f), device=dev, dtype=torch.float16)
        x_chk_rot = torch.matmul(x_chk.reshape(n_blk, 64), H64).reshape(1, in_f)
        y_exp = F.linear(x_chk, W_deq_explicit)
        y_fld = F.linear(x_chk_rot, W_deq_folded)
        gpu_parity_max_err = float(torch.max(torch.abs(y_exp.float() - y_fld.float())).item())

        row_entry: dict[str, Any] = {
            "layer": label,
            "shape": [out_f, in_f],
            "fp16_mb": round(fp16_bytes / 1e6, 3),
            "e4p_mb": round(e4p_bytes / 1e6, 3),
            "e3p_packed_mb": round(e3p_packed_bytes / 1e6, 3),
            "vram_savings_e4p_vs_fp16_x": round(fp16_bytes / max(e4p_bytes, 1), 2),
            "vram_savings_e3p_vs_fp16_x": round(fp16_bytes / max(e3p_packed_bytes, 1), 2),
            "gpu_activation_fold_max_err": round(gpu_parity_max_err, 6),
            "batches": {},
        }

        for bs in batch_sizes:
            X = torch.randn((bs, in_f), device=dev, dtype=torch.float16)

            def _run_fp16():
                return F.linear(X, W_fp16)

            def _run_nf4():
                lo = (codes_nf4_packed & 0x0F).to(torch.int32)
                hi = (codes_nf4_packed >> 4).to(torch.int32)
                w_pair = torch.stack((lut_nf4[lo], lut_nf4[hi]), dim=-1)
                W_d = (w_pair.reshape(out_f, n_blk, 64) * scales).reshape(out_f, in_f)
                return F.linear(X, W_d)

            def _run_e4p():
                # Activation-folded H_64 + single uint8 -> 1 KB FP16 LUT (zero bit-shifts!)
                X_r = torch.matmul(X.reshape(bs * n_blk, 64), H64).reshape(bs, in_f)
                W_d = (lut_e4p[codes_e4p.to(torch.int32)].reshape(out_f, n_blk, 64) * scales).reshape(out_f, in_f)
                return F.linear(X_r, W_d)

            def _run_e3p():
                X_r = torch.matmul(X.reshape(bs * n_blk, 64), H64).reshape(bs, in_f)
                W_d = (lut_e3p[codes_e3p_u8.to(torch.int32)].reshape(out_f, n_blk, 64) * scales).reshape(out_f, in_f)
                return F.linear(X_r, W_d)

            t_fp16 = _bench_fn(_run_fp16)
            t_nf4 = _bench_fn(_run_nf4)
            t_e4p = _bench_fn(_run_e4p)
            t_e3p = _bench_fn(_run_e3p)

            row_entry["batches"][f"B{bs}"] = {
                "fp16_ms": round(t_fp16, 4),
                "nf4_ms": round(t_nf4, 4),
                "e4p_ms": round(t_e4p, 4),
                "e3p_ms": round(t_e3p, 4),
                "e4p_speedup_vs_nf4_x": round(t_nf4 / max(t_e4p, 1e-6), 3),
                "e3p_speedup_vs_nf4_x": round(t_nf4 / max(t_e3p, 1e-6), 3),
                "e4p_eff_bw_gbs": round((e4p_bytes / 1e9) / (t_e4p / 1e3), 2),
                "fp16_eff_bw_gbs": round((fp16_bytes / 1e9) / (t_fp16 / 1e3), 2),
            }

        results.append(row_entry)
        del W_fp16, scales, codes_e4p, codes_nf4_packed, codes_e3p_u8, W_deq_folded, W_deq_explicit
        torch.cuda.empty_cache()

    return {
        "ok": True,
        "gpu_name": gpu_name,
        "torch_version": torch.__version__,
        "hip_or_cuda_version": hip_ver,
        "e4p_fp16_lut_bytes": int(lut_e4p.nbytes),
        "e3p_fp16_lut_bytes": int(lut_e3p.nbytes),
        "results": results,
    }
