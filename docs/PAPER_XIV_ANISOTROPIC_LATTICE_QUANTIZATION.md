# CORTEX Paper XIV: Anisotropic Lattice Quantization

**The Coherent-Bias Theorem, Frozen-Scale Stochastic Absorption, and Master-Weight-Free 4-Bit Learning (`v71.0` - `v71.3`)**

- **Author:** James Jackson ([@unifiedenergy11](https://x.com/unifiedenergy11)), CORTEX Open Research Laboratory
- **Date:** December 23, 2026
- **Web Edition (GitHub Pages):** https://jacksonjp0311-gif.github.io/cortex-artificial-cognition/anisotropic-lattice-quantization.html
- **Charter Compliance:** Built end-to-end under [CLAIMS_AUDIT.md](../CLAIMS_AUDIT.md) (`v69.0.1`): four standalone pre-execution preregistration commits (`4ff1580`, `d5b9eb4`, `c73bff7`, `bc9cc74`), 100% public Hugging Face checkpoints including real third-party `r=16` PEFT LoRA (`9mark9/fin-lora-news-qwen2.5-1.5b`), pure CPU (`0.0 MB` GPU VRAM), explicit side-by-side benchmarking against BOTH `BF16 + LoRA -> 4-bit` (Workflow A) AND unbiased Stochastic Rounding (`SR`) + 1D Sigma-Delta, and honest reporting of every `PASS` and `PARTIAL_PASS`.

![CORTEX Paper XIV Master Four-Panel Figure](assets/v71_anisotropic_lattice_quantization.svg)

---

## Core Verified Results (`0.0 MB` GPU VRAM, `0` Shrunk Scales)

1. **The Coherent-Bias Theorem (`v71.0`, `SHA: 757a82366c88e951`, `PARTIAL_PASS`):**
   - Continuous-base data-free `SEFQ` (`BF16 -> 4-bit/3-bit`, unbiased `E[e]=0`) gave at most `-0.6%` to `-4.6%` KL on `Qwen2.5-1.5B` (180 KL positions) and *degraded* `SmolLM2-1.7B` (`+6.2%` MXFP4, `+55.8%` Q4_K, `+34.1%` Q3 across 254 KL positions).
   - Consistently, **Workflow A (`BF16 + LoRA -> Nearest 4-bit`, full 16-bit weights on disk)** already retains `100.4% - 100.9%` of a real LoRA. Coherent snap-back occurs strictly in **Workflow B** (in-place updates onto an existing discrete 4-bit lattice).
2. **Complete 6-Method Hierarchy on a Real Public HF `r=16` PEFT LoRA (`v71.1` `4/4 PASS` + `v71.3` `7/7 PASS`, `SHA: d2fd734043bc4fe6`):**
   - Merging 98 real adapter matrices (`L14..L27`, all 7 projections) of `9mark9/fin-lora-news-qwen2.5-1.5b` **in place onto native 4-bit weights (ZERO 16-bit weights on disk, zero-drift frozen base scales)** via nearest rounding wiped out **`99.4%`** in `GGUF Q4_K` (`0.56%` wt ret, `0.3102b` fin KL) and **`99.6%`** in `MXFP4` (`0.40%` wt ret, `0.3941b` fin KL).
   - **Deterministic 1D Sigma-Delta** failed on uncorrelated Transformer channels (`36.4%` Q4_K / `27.9%` MXFP4, `0.0934b / 0.2017b` fin KL).
   - **Deterministic 1-ULP Left-Only (`v71.1`)** rescued retention to `90.5% / 90.1%` (`0.1025b / 0.1548b` fin KL) with ultra-low general KL (`0.0115b / 0.0127b`).
   - **Frozen-Scale Unbiased Stochastic Rounding (`SR`, 3 seeds, `O(mn)` vectorized):** slashed task KL **`28.3x`** in `Q4_K` (`0.0109b` mean, `96.1%` wt ret) and **`37.4x`** in `MXFP4` (`0.0106b` mean, `99.4%` wt ret, `2.45x` better than `BF16 + LoRA -> MXFP4`!).
   - **Frozen-Scale `SR + StayPolish` (3 seeds, zero-shrinkage variance polish):** cut worst-seed KL up to **`2.57x`** (`0.0195b -> 0.0076b` in `Q4_K`; `0.0168b -> 0.0129b` in `MXFP4`), achieved **`100.0%` Ideal agreement across all 3 seeds on both formats**, and **beat full `BF16 + LoRA -> 4-bit` re-quantization on BOTH `GGUF Q4_K` (`0.0064b` vs `0.0072b`, `48.8x` better than Nearest) and `MXFP4` (`0.0097b` vs `0.0259b`, `40.6x` better than Nearest, `2.67x` better than BF16)** with ZERO 16-bit weights!
   - **Frozen-Scale `SR + FrobPolish`:** achieved minimum general-domain KL (`0.0119b` Q4_K / `0.0111b` MXFP4, `1.9x - 2.2x` cleaner than re-quantizing from `BF16`).
3. **Master-Weight-Free Sequential `Q4_K` (7B + 45-Deg Overlap) & Real 70B Cost Model (`v71.3` Exp 3B & 3C):**
   - `Qwen2.5-1.5B` 3-Step **45-Degree Overlapping (`cos=0.707`)** Sequential `Q4_K` (0 FP32 master weights): Nearest collapsed to `[32.4%, 29.7%, 21.7%]` (mean `27.9%`, KL `0.01739b`); **`SR + StayPolish` preserved `[101.1%, 100.0%, 99.1%]` (mean `100.1%`, KL `0.00634b`, `5.0x` cleaner than Det. 1-ULP!)**.
   - `Qwen2.5-7B` 3-Step Orthogonal Sequential `Q4_K` (0 FP32 master weights): Nearest collapsed to `[38.1%, 21.2%, 24.1%]` (mean `27.8%`, KL `0.00831b`); **`SR + StayPolish` preserved `[100.6%, 100.0%, 100.8%]` (mean `100.5%`, KL `0.00519b`, `4.0x` cleaner than Det. 1-ULP!)**.
   - **70B-Scale Cost Model (`8192 x 28672` `down_proj`, 235M params, `r=16`, 6 CPU threads):** `Frozen-SR` ran in **`9.10s`** (`44.5 min` est. full 80-layer 70B on pure CPU), `SR + StayPolish` in `21.96s`, requiring only **`2.62 GB`** peak streaming tensor RAM (vs `~140 GB` for a BF16 70B master) and `0` shrunk scales.
4. **Universal Cross-Language SwiGLU Pullback Invariance (`v71.2`, `SHA: c551a701de921d66`, `PARTIAL_PASS`):**
   - Across `Qwen2.5-1.5B`, `SmolLM2-1.7B`, and `Qwen2.5-7B`, pulled-back output Jacobian energy concentrates at **`98.0% - 98.3%`** (top-64) at `D1/D2`, beating static `Q_lm_head` **6/6 times** while exposing the `~2%` prompt-specific SwiGLU gating tail that bounds static nullspace locking at `D4+`.

---

## Pure-CPU Reproduction (`0.0 MB` GPU VRAM)

```bash
pytest -q tests/test_lattice_absorber.py tests/test_xray_v7.py
python scripts/run_v71_0_coherent_bias_boundary.py
python scripts/run_v71_1_lora_4bit_absorption_proof.py
python scripts/run_v71_2_pullback_jacobian_proof.py
python scripts/run_v71_3_stochastic_and_polish_benchmark.py
```
