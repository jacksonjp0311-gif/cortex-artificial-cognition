# CORTEX Paper XIII: Quantized Weight-Space Surgery

**4-Bit Snap-Back Scaling, Nonlinear Downstream Re-Scattering, and the Depth-Aware Design Law (`v70.0` - `v70.2`)**

- **Author:** James Jackson ([@unifiedenergy11](https://x.com/unifiedenergy11)), CORTEX Open Research Laboratory
- **Date:** December 23, 2026
- **Web Edition (GitHub Pages):** https://jacksonjp0311-gif.github.io/cortex-artificial-cognition/quantized-weight-space-surgery.html
- **Methodology Charter:** Built from day one under [CLAIMS_AUDIT.md](../CLAIMS_AUDIT.md) (`v69.0.1`): standalone pre-execution preregistration commits (`278ebb3`, `37c810d`, `b4b24e5`), 100% public Hugging Face checkpoints on CPU (`0.0 MB` GPU VRAM), real measured full-vocabulary KL (bits) and multi-token `model.generate()` completions, and honest `PARTIAL_PASS` reporting of every falsified check.

![CORTEX Paper XIII Master Architecture & Empirical Results](assets/v70_quantized_surgery_architecture.svg)

---

## Abstract

Production AI inference is shifting rapidly to 4-bit and 8-bit quantized weight grids (native block-FP8 `E4M3FN`, native 4-bit floating-point **MXFP4** `E2M1 + UE8M0`, and native 4-bit affine integer **GGUF `Q4_K`**), while practitioners increasingly modify open-weight models directly in weight space rather than paying for full BF16 retraining. Across three standalone pre-registered CPU suites (`v70.0`, `v70.1`, `v70.2`) spanning real streamed `deepseek-ai/DeepSeek-V4.1-Flash-1214` tensors and live forward passes on `Qwen/Qwen2.5-1.5B-Instruct`, `HuggingFaceTB/SmolLM2-1.7B-Instruct`, and `Qwen/Qwen2.5-7B-Instruct`, we prove four bare-metal laws:

1. **4-Bit Snap-Back Scaling Law (`O(1/sqrt(d))`) & Format-Universal Cure:** Naive 4-bit rounding erases progressively more of a rank-1 surgical edit as hidden width `d` scales up: live retention drops `65.9% (d=1536) -> 46.9% (d=2048) -> 35.8% (d=3584)` in MXFP4, `60.3% -> 44.3%` in GGUF `Q4_K`, and `37.7%` on real `DeepSeek-V4.1` (`d=5120`) MXFP4 routed experts. A pure-NumPy 1-ULP error-feedback codec (`cortex_lab/fp8_nullspace_encoder.py`, `0` shrunk scales) cures snap-back across both formats: `100.03% - 100.04%` on real `DeepSeek-V4.1` experts (`2.35s` CPU), and on `Qwen2.5-7B` `+74.4 pp` in MXFP4 (`35.8% -> 110.2%`, `1.51x` cleaner protected MAE, `1.34x` cleaner KL, only `0.89%` 1-ULP flips) and `+63.7 pp` in GGUF `Q4_K` (`44.3% -> 108.0%`, `1.61x` cleaner KL).
2. **Nonlinear Downstream Re-Scattering (The Single-MLP Cliff):** Even when mid-layer weight leak into an exact full-rank 36-token Jacobian subspace (`lm_head * final_norm`) is cut `57.9x - 176.8x` (static FP8) or calibration activation error `||Q^T dW X||_F` is cut `227,725x` (`X^T X`), inserting **one single downstream SwiGLU MLP** (`D1: L_final attn.o_proj`) collapses held-out live protected logit MAE gain straight to `1.05x / 0.91x`.
3. **Output-Adjacent Depth-0 Dual Lock & the `RMSNorm` Floor:** At `D0` (`L_final mlp.down_proj`, zero downstream MLPs), Dual Lock cuts live protected logit MAE down to an empirical `~0.013 - 0.031` `RMSNorm` denominator floor: `2.57x - 4.22x` (FP8), `5.53x - 14.51x` (MXFP4), and `5.46x - 6.52x` (GGUF `Q4_K`).
4. **Data-Free Isotropic Signal-Lock Beats Low-Rank `X^T X` Calibration & Exposes a Stealth Security Vector:** Low-rank calibration `X^T X` signal-locking overfits general calibration prose and collapses to `20.2%` on held-out target prompts, whereas data-free full-column Signal-Only (`lam_prot=0, lam_sig=50`) generalizes to `110.5%` single-token and `108.1%` multi-token `model.generate()` (`100%` `json.loads()` valid, `0` glitch tokens, recovering exact `Ideal FP64` phrasing on `Qwen2.5-7B` where nearest MXFP4 snapped 100% word-for-word back to baseline). Shifting a 7B model by `+74.4 pp` with `0.89%` 1-ULP flips, `0` scale changes, and *lower* KL highlights a stealth supply-chain trojan risk invisible to perplexity benchmarks.

---

## Core Receipts & Preregistration Ledger

| Experiment | Prereg Commit | Receipt File | SHA-256 Prefix (Integrity) | Verdict |
|---|---|---|---|---|
| `v70.0` `DeepSeek-V4.1` MXFP4 Expert | `278ebb3` | `data/v70_mxfp4_dual_constraint_proof.json` | `4967311858cdfaf7` | `EXACT_VERIFIED` |
| `v70.0` 3-Model Live Behavioral KL | `278ebb3` | `data/v70_dual_constraint_fp8_mxfp4_behavioral_proof.json` | `eb517281222d60ae` | `PARTIAL_PASS` |
| `v70.1` Causal Depth & Signal-Only | `37c810d` | `data/v70_1_causal_rescattering_and_mxfp4_proof.json` | `dc34d828149dafad` | `PARTIAL_PASS` |
| `v70.2` Multi-Token Gen + Q4_K + `X^T X` | `b4b24e5` | `data/v70_2_gap_closing_q4k_actcov_gen_proof.json` | `f48a5eb3c8e4ff27` | `PARTIAL_PASS` |

---

## Turnkey CPU Reproduction (0.0 MB GPU VRAM)

```bash
pytest -q tests/test_xray_v7.py
python scripts/run_v70_dual_constraint_behavioral_proof.py
python scripts/run_v70_1_causal_proof.py
python scripts/run_v70_2_gap_closing_proof.py
```

*(SHA-256 receipts prove file integrity only; run the public CPU scripts above against Hugging Face checkpoints for full end-to-end reproduction.)*
