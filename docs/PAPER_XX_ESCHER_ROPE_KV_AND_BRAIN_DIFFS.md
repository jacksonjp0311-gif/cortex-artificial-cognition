# CORTEX Paper XX (v78.0): Softmax-Invariant Mean-Centered Escher-Polar KV Caches, ROCm 7.13 1 KB L1-LUT Hardware Benchmarks, and Portable Reversible `.escherdiff` 4-Bit Brain Patches

**Author:** James Jackson (CORTEX Lab)  
**Date:** December 25, 2026  
**Receipt SHA-256:** `3c6fcc8f7e1c7c0b` (`7/7` Pre-Registered Gates PASS)  
**Hardware:** AMD Ryzen AI MAX+ 395 / Radeon 8060S (`torch 2.9.1+rocm7.13`, `HIP 7.13`)  
**Machine-Readable Evidence:** [`evidence/paper20_v78_escher_kv_and_rocm_proof.json`](../evidence/paper20_v78_escher_kv_and_rocm_proof.json)  
**Scorecard Figure:** [`docs/assets/paper20_v78_escher_kv_and_rocm.svg`](assets/paper20_v78_escher_kv_and_rocm.svg)

---

## Abstract

Paper XIX introduced the `O(1)` Escher-Twist Phase-Stagger Theorem (`E4P` at 4-bit $\tau=1/2$, `E3P` at 3-bit $\tau=\phi^{-1}$) for quantized neural weights. Paper XX extends that geometry to **Transformer KV caches (`4-bit`, `3-bit`, and `2-bit`)**, **real ROCm 7.13 GPU hardware execution**, and **portable reversible 4-bit sparse weight patches (`.escherdiff`)**, uncovering four verified findings across `Qwen2.5-1.5B-Instruct`, `Qwen2.5-7B-Instruct`, and `Qwen4-35B-A3B` (`head_dim = 256` GQA):

1. **The RoPE Rotational Anti-Aliasing Law:** Under continuous 2D RoPE rotation $\theta \in [0, 2\pi)$, 1D scalar grids suffer 4-fold $\cos(4\theta)$ ripple (`125.4%` for `INT4`, `69.7%` for `NF4`, `89.6%` for `NF3`) and untwisted 2D polar grids suffer severe spoke ripple (`205.6%` at 4-bit, `212.5%` at 3-bit). **Golden-Ratio 3-bit `E3P` ($\tau = \phi^{-1}$) collapses coherent rotational ripple to `31.81%`** (`6.7x` lower than untwisted polar, `2.8x` lower than `NF3`, and **more rotationally isotropic at 3 bits than `NF4` is at 4 bits**).
2. **The Softmax-Invariant DC Key-Centering Law:** Real `Qwen2.5` keys carry massive persistent DC channel offsets (up to `316.02` in `L0 K` vs channel std `0.40` to `4.86`) that destroy naive symmetric Hadamard KV quantization (`PPL = 2565.9` on 1.5B and `1449.3` on 7B for `NF4`). Because any constant channel mean $\mu$ across sequence positions cancels identically inside softmax ($\operatorname{softmax}_t(q^\top(k_t - \mu) + q^\top \mu) \equiv \operatorname{softmax}_t(q^\top(k_t - \mu))$), subtracting $\mu$ before `H_d` + Escher-Polar encoding rescues 7B KV Logit KL by **`1,073x`** (`5.894 -> 0.00549`) and unlocks **`2.0`-bit (`E2P`, `64-byte` LUT, `8x` smaller than BF16)** KV caches at `5.72` PPL (`KL = 0.05845`, beating `NF2` by `-38.6%`, `INT2` by `-24.5%`, and untwisted polar by `-74.0%`).
3. **Two-Tier Salience-Spill Hybrid KV Cache:** Pinning just `~5%` of tokens via zero-regex 3-axis intrinsic salience + a `128-byte` BLAKE2b whole-symbol Bloom boundary (crediting the salience + fail-closed spill architecture of `Symbolia-Assurance/hybrid-cls-v2`) cuts 7B 3-bit `E3P` WikiText-2 Logit KL by **`-60.5%`** (`0.01640 -> 0.00648`, matching 4-bit `INT4`) and rescues 1.5B 2-bit `E2P` exact Needle-in-a-Haystack retrieval from `5/6` to **`6/6 (100.0%)`** at `3.06` effective bits/elem (`5.2x` smaller than BF16).
4. **ROCm 7.13 1 KB L1-LUT Hardware Proof & Portable `.escherdiff` Patches:** Folding `H_64` once into the input vector (`X @ H_64`, exact parity `4.2e-7` CPU / `0.0039` GPU FP16) eliminates all weight-side Hadamard transforms during decode. On `AMD Radeon 8060S` (`ROCm 7.13`), single-byte `uint8` `1 KB` FP16 LUT `E4P` decode (zero bit-shifts, zero bit-masks) runs **`1.93x` to `2.14x` faster than `NF4` nibble-unpack** across `3584x3584`, `18944x3584`, and `4096x2048` shapes (`3.76x` to `4.92x` VRAM saved). Meanwhile, permanent `||dW||_F = 0.15` updates across two real `Qwen4-35B-A3B` `2048x4096` matrices serialize into a **`76.5 KB` (`0.934%` of base 4-bit)** SHA-256 tamper-proof `.escherdiff` patch with `0` shrunk scales and 100% bit-exact rollback.

---

## 1. Pillar 1: Continuous 2D RoPE Rotation Equivariance & Coherent Ripple

| Method | BPE | Mean SQNR (dB) | Attn Dot RMSE | Phase Err (deg) | Coherent Ripple (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `1D_INT4` | 4.0 | 19.641 | 0.14818 | 5.325 | 125.38% |
| `1D_NF4` | 4.0 | 20.254 | 0.13990 | 3.735 | 69.73% |
| `2D_Polar16x16_Untw` | 4.0 | 18.316 | 0.17646 | 6.495 | 205.55% |
| **`2D_E4P_Half` (`tau=1/2`)** | **4.0** | **20.704** | **0.13427** | **3.804** | **60.83%** |
| `1D_INT3` | 3.0 | 14.361 | 0.27478 | 9.964 | 115.09% |
| `1D_NF3` | 3.0 | 14.749 | 0.26384 | 7.980 | 89.59% |
| `2D_Polar8x8_Untw` | 3.0 | 12.489 | 0.34464 | 12.992 | 212.53% |
| **`2D_E3P_Golden` (`tau=phi^-1`)** | **3.0** | **15.093** | **0.25413** | **7.923** | **31.81%** |
| `1D_INT2` | 2.0 | 9.183 | 0.50059 | 17.904 | 116.92% |
| `1D_NF2` | 2.0 | 9.312 | 0.49577 | 17.025 | 90.79% |
| `2D_Polar4x4_Untw` | 2.0 | 6.664 | 0.67512 | 25.980 | 260.60% |
| **`2D_E2P_Half` (`tau=1/2`)** | **2.0** | **9.559** | **0.48094** | **15.923** | **94.96%** |

---

## 2. Pillars 2 & 3: Real Full-Model KV-Cache Benchmarks (`Qwen2.5-7B-Instruct` & `Qwen2.5-1.5B-Instruct`)

All 28 layers quantized live inside HuggingFace `DynamicCache` (`384`-token quantized prefix -> `128`-token real WikiText-2 continuation; `BF16 PPL = 5.4394` on 7B, `8.0897` on 1.5B).

| Method | 7B K / V SQNR (dB) | 7B WT2 PPL | 7B Logit KL | 1.5B WT2 KL | 1.5B Exact Needles (6) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Uncentered_NF4_Had` (no $\mu$ fix) | 20.33 / 20.07 | 1449.29 | 5.89402 | 5.80154 | 0/6 (Uncent. E3P) |
| `1D_INT4_Had` (centered) | 25.73 / 19.99 | 5.4340 | 0.00606 | 0.00773 | 6/6 (100%) |
| `1D_NF4_Had` (centered) | 26.26 / 20.53 | 5.4555 | 0.00445 | 0.00693 | 6/6 (100%) |
| `2D_Polar4_Untw_Had` | 24.49 / 18.79 | 5.3509 | 0.00683 | 0.01045 | -- |
| **`2D_E4P_Had` (4b, centered)** | **26.83 / 21.11** | **5.4520** | **0.00549** | **0.00745** | **6/6 (100%, NLL 0.379)** |
| `1D_NF3_Had` (3b, centered) | 20.89 / 15.17 | 5.6888 | 0.01668 | 0.02537 | 6/6 (100%) |
| `2D_Polar3_Untw_Had` (3b) | 18.62 / 12.92 | 5.5202 | 0.02382 | 0.04000 | 6/6 (100%) |
| **`2D_E3P_Had` (3b, Golden)** | **21.21 / 15.50** | **5.4103** | **0.01640** | **0.02420** | **6/6 (100%)** |
| **`2D_E3P_Had + 5% Spill Pin`** | **21.55 / 15.81** | **5.5062** | **0.00648** | **0.00923** | **6/6 (100%, 3.99 bpe)** |
| `1D_NF2_Had` (2b, centered) | 15.55 / 9.84 | 5.9699 | 0.09522 | 0.11335 | 6/6 (100%) |
| `2D_Polar2_Untw_Had` (2b) | 12.80 / 7.12 | 6.3330 | 0.22512 | 0.35006 | 4/6 (66.7%) |
| **`2D_E2P_Had` (2b, 64 B LUT)** | **15.78 / 10.07** | **5.7164** | **0.05845** | **0.10364** | **5/6 (83.3%)** |
| **`2D_E2P_Had + 5% Spill Pin`** | **16.12 / 10.38** | **5.7969** | **0.03068** | **0.04854** | **6/6 (100%, 3.06 bpe)** |

---

## 3. Pillar 4: Real `Qwen4-35B-A3B` GQA KV (`head_dim = 256`) & `.escherdiff` Brain Patch

Across real `Q8_0` `blk.11` & `blk.19` GQA projections (`head_dim = 256`, split-half RoPE, QK RMSNorm):
- **4-bit:** `2D_E4P_Had` sweeps every metric (`K 20.57 dB`, `V 20.62 dB`, **`AttnKL 0.015923`** vs `NF4 0.018874` [-15.6%], `INT4 0.021122` [-24.6%], `Polar Untw 0.026031` [-38.8%], `OutRMSE 0.069385`).
- **3-bit:** `2D_E3P_Had` sweeps every metric (`K 14.98 dB`, `V 15.00 dB`, **`AttnKL 0.057648`** vs `NF3 0.062074` [-7.1%], `INT3 0.066923` [-13.9%], `Polar Untw 0.103335` [-44.2%], `OutRMSE 0.130787`).
- **2-bit:** `2D_E2P_Had` sweeps every metric (`K 9.56 dB`, `V 9.58 dB`, **`AttnKL 0.200265`** vs `NF2 0.209818` [-4.6%], `INT2 0.215244` [-7.0%], `Polar Untw 0.378385` [-47.1%], `OutRMSE 0.235402`).
- **Real 35B `.escherdiff` Patch (`blk.35.attn_output` GQA + `blk.34.ssm_out` DeltaNet, `2 x 2048x4096`):** Only `0.278%` of 4-bit pairs flipped (`0` shrunk block scales, `99.99%+` retention) -> **`76.5 KB` compressed patch (`0.934%` of base 4-bit, `0.23%` of FP16)**, `0.0%` runtime inference overhead, SHA-256 tamper rejection verified, and 100% bit-exact rollback verified.

---

## 4. Pillar 5: Real Radeon 8060S ROCm 7.13 (`HIP 7.13`) `1 KB` L1-LUT Hardware Proof

Because `H_64` is symmetric orthogonal, `X @ ((W_q * s) H_64).T == (X @ H_64) @ (W_q * s).T` (verified CPU `max_abs_err = 4.2e-7`, GPU FP16 `0.003906`). Thus `E4P` decodes two FP16 weights per single `uint8` load out of a **`1,024-byte` FP16 LUT** (`256 B` for `E3P`) with **zero bit-shifting and zero bit-masking**:

| Layer Shape | FP16 MB | E4P MB (`VRAM Saved`) | E3P MB (`VRAM Saved`) | NF4 B=1 ms | **E4P B=1 ms (`Speedup vs NF4`)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen2.5-7B_o_proj (3584x3584)` | 25.69 | 6.83 (`3.76x`) | 5.22 (`4.92x`) | 2.767 | **1.432 (`1.93x`)** |
| `Qwen2.5-7B_mlp_gate (18944x3584)` | 135.79 | 36.07 (`3.76x`) | 27.58 (`4.92x`) | 15.471 | **7.222 (`2.14x`)** |
| `Qwen4-35B_attn_ssm (4096x2048)` | 16.78 | 4.46 (`3.76x`) | 3.41 (`4.92x`) | 1.837 | **0.869 (`2.11x`)** |

*Honest hardware scope note (Non-Claim Lock):* In eager PyTorch ROCm, dequantized weights are materialized into HBM before `F.linear`, so native rocBLAS `FP16` (`0.121 ms`, `212 GB/s`) remains faster than un-fused eager dequant (`1.43 ms`). Eliminating the intermediate HBM write via a register-fused HIP/GGML kernel using the `1 KB` LDS LUT is the next engineering bridge to unlock bandwidth-bound speedups over FP16.

---

## 5. Reproducibility

```bash
python -m cortex_lab.cli escher-kv-bench
python -m cortex_lab.cli escher-patch
python scripts/run_v78_0_paper20_proof.py --stage kv
python scripts/run_v78_0_paper20_proof.py --stage rocm
python scripts/run_v78_0_paper20_proof.py --stage seal
```
