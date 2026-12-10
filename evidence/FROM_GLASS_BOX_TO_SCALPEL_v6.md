# From Glass Box to Scalpel (`v6.0.0` Breakthrough Edition)
## Circuit-Scoped Weight-Space Attention, Plato's Key & ICML 2025 MIB Causal Circuits

**Author:** James Jackson  
**Date:** December 10, 2026  
**Hardware:** ASUS ROG Flow Z13 (128 GB Unified Memory — Single Local Workstation)  
**Repository & Live Editorial Site:** `https://jacksonjp0311-gif.github.io/cortex-artificial-cognition/`

---

## Executive Breakthrough Summary (`v5.0 → v6.0` Resolution)

In `v5.0.0`, our ICML 2025 MIB analysis (`mueller25a`) discovered that **Indirect Object Identification (`IOI`) is attention-head dominated**, whereas **Operator-Routing Arithmetic (`ARITH_OP`) is MLP-dominated** (`L00.MLP`, `L14–L16.MLP`, `L19–L23.MLP`). When `v5.0.0` Experiment 2 applied **attention-only (`q_proj, v_proj`) LoRA**, Hard Math stayed at `0.0%`—producing an honest **`HOLD`** on cross-task transfer plasticity and pointing directly to the missing causal mechanism: **module-matched Attention + MLP composition inside the localized circuit**.

In **`v6.0.0`**, inspired by **Weight-Space Attention** (`W_target = W_own + ∑ ±α · ΔW`) and **Plato's Key** cross-model alignment, we directly tested that exact prescription on `Qwen/Qwen2.5-0.5B-Instruct` (`0` train/sealed/retention overlap):

1. **Circuit-Scoped Weight-Space Attention (`104` Scalars · Attention + MLP · `data/weight_attention_v6.json`, SHA-256 `82c4b92b...`):**
   - Training **only `104` scalar `+α / −α` gates** (`2,600×` fewer trainable parameters than `270,336`-param LoRA!) across 4 specialized Attention+MLP donors inside the MIB active layers (`L00 + L12–L23`) achieved **`37.5%` sealed accuracy (`+5 rescued / 0 regressions`, `2.25×` Base)**—beating Best Single Donor (`29.2%`), Full 24-Layer Weight-Space Attention (`192` scalars → `33.3%`, `+5/-1`), AND `v5.0` Uniform 270K-param LoRA (`33.3%`, `KL = 0.4804b`)!
   - **Independent Confirmation of MIB MLP Prediction:** The optimizer **spontaneously placed `2.1×` stronger Weight-Space Attention on `hard_math` MLP (`+0.564`) than Attention (`+0.265`)**, lifting Hard Math from **`0.0% → 50.0%`** (even beating the `45.8%` Naive Soup's `33.3%` Hard Math!).
   - **Spontaneous Subtraction & `16.3×` Lower Collateral Drift:** Using **12 negative (`−α`) subtraction gates** (down to `-0.6605`), Circuit-Scoped Weight-Space Attention cut unrelated KL drift **`16.3×`** vs. Naive 4-Donor Soup (`7.1383b → 0.4378b`) with **`0` forgotten** (`93.3%` retention).
   - **Verified Zero-Cost Weight Folding:** Folding `W_own + ∑ α · ΔW` directly into base weights matched the gated model within **`3.29 × 10⁻⁵` max logit difference** and ran at **`537.5 ms/prompt`** (`0%` inference latency overhead).

2. **Plato's Key Cross-Size Steering Transfer (`Qwen2.5-1.5B` `L18` → `Qwen2.5-0.5B` `L16` · `data/platos_key_v6.json`, SHA-256 `aa644e39...`):**
   - **Geometric Transfer `PASS` (`p = 0.0050`):** `Linear CKA = 0.9579` (vs. `0.5572` shuffled null), `5-Fold CV Cosine = 0.7402`, and zero-shot calibration vector projection (`1536-d → 896-d`, ZERO `0.5B` labels) aligned with native `0.5B` at **`cos = +0.1875` vs. `-0.0031` shuffled null (`p = 0.0050`, beat `200/200` permutations!)**.
   - **Live Causal Steering `HOLD`:** Shifted caution probability mass `+2.6%` (`36.3% → 38.8%`, matching `0.5B` Oracle `+1.9%` and beating Random `-8.1%`), while the shuffled-key control also drifted `+7.1%` at `N=48` anchors—reported honestly as **`HOLD`** for causal specificity and exported to `data/platos_key_vec_15b_to_05b.npy` for live `:8766` hook steering.

---

## Complete `v6.0.0` Quantitative Tables

### Table 1 — Circuit-Scoped Weight-Space Attention (`Qwen2.5-0.5B`, `N=24` Sealed + `N=30` Unrelated Retention)

| Arm (`0` Train/Test Overlap · Attention + MLP Donors) | Trainable Params | Sealed Target (`N=24`) | Hard Math | Retention (`N=30`) | **KL Drift (bits ↓)** | Zero-Cost Fold Δ |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: |
| **Untrained Base `Qwen2.5-0.5B`** | `0` | `16.7%` (`4/24`) | `0.0%` | `93.3%` | `0.0000 b` | -- |
| Best Single Donor (`calibration`) | `0` (fixed) | `29.2%` (`7/24`) | `16.7%` | `90.0%` | `0.1020 b` | -- |
| Naive Uniform 4-Donor Soup (`α = +0.5`) | `0` (fixed) | `45.8%` (`11/24`) | `33.3%` | `93.3%` | `7.1383 b` *(severe)* | -- |
| `v5.0` Uniform 24L LoRA *(reference)* | `270,336` | `33.3%` (`+4/-0`) | `0.0%` | `93.3%` | `0.4804 b` | -- |
| Full 24L Weight-Space Attention | `192` scalars | `33.3%` (`+5/-1`) | `33.3%` | `93.3%` (`0` forgot) | `0.4508 b` | `3.91e-05` |
| **⚡ Circuit-Scoped Weight-Space Attention (`L00 + L12–L23`)** | **`104` scalars** | **`37.5%` (`+5/-0`)** | **`50.0%`** | **`93.3%` (`0` forgot)** | **`0.4378 b` (`16.3×` ↓)** | **`3.29e-05`** |

### Table 2 — Learned Weight-Space Attention Gates (`weight_attn_circuit` · `104` Scalars)

| Donor Specialist | Mean Attention `α` | Mean MLP `α` | Min `α` (`−` Subtract) | Max `α` (`+` Borrow) | Negative (`−α`) Gates |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `D0: letter_count` | `+1.1026` | `+1.1187` | `+0.8607` | `+1.2318` | `0` |
| `D1: hard_math` | `+0.2650` | **`+0.5636` (`2.1×` MLP!)** | `-0.4219` | `+1.0029` | `1` |
| `D2: calibration` | `+0.5601` | `+0.7264` | `-0.2878` | `+1.2838` | `2` |
| `D3: code_logic` | `+0.2718` | `+0.0739` | **`-0.6605`** | `+0.9608` | **`9`** |

---

## Independent CPU-Only Verification (`v1.0 → v6.0`)

```bash
python scripts/verify_cortex_v6.py
python -m unittest discover -s tests -v
```
