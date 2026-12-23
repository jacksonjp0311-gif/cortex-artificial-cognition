# CORTEX Paper XIV: Anisotropic Lattice Quantization

**The Coherent-Bias Theorem, Zero-Snap-Back 4-Bit LoRA Absorption, and Master-Weight-Free Continual Learning (`v71.0` - `v71.2`)**

- **Author:** James Jackson ([@unifiedenergy11](https://x.com/unifiedenergy11)), CORTEX Open Research Laboratory
- **Date:** December 23, 2026
- **Web Edition (GitHub Pages):** https://jacksonjp0311-gif.github.io/cortex-artificial-cognition/anisotropic-lattice-quantization.html
- **Charter Compliance:** Second paper built end-to-end under [CLAIMS_AUDIT.md](../CLAIMS_AUDIT.md) (`v69.0.1`): standalone pre-execution preregistration commits (`4ff1580`, `d5b9eb4`, `c73bff7`), 100% public Hugging Face checkpoints including real third-party `r=16` PEFT LoRA (`9mark9/fin-lora-news-qwen2.5-1.5b`), pure CPU (`0.0 MB` GPU VRAM), and honest `PARTIAL_PASS` reporting of every falsified check.

![CORTEX Paper XIV Master Four-Panel Figure](assets/v71_anisotropic_lattice_quantization.svg)

---

## Core Verified Results (`0.0 MB` GPU VRAM, `0` Shrunk Scales)

1. **The Coherent-Bias Theorem (`v71.0`, `SHA: 757a82366c88e951`):**
   - Continuous-base data-free `SEFQ` (`BF16 -> 4-bit/3-bit`, unbiased `E[e]=0`) gave at most `-0.6%` to `-4.6%` KL on `Qwen2.5-1.5B` (180 KL positions) and *degraded* `SmolLM2-1.7B` (`+6.2%` MXFP4, `+55.8%` Q4_K, `+34.1%` Q3 across 254 KL positions).
   - Proves 1-ULP error-feedback yields breakthrough wins specifically when quantization creates **non-zero coherent bias** (differential updates on an existing discrete 4-bit lattice).
2. **Real Public Hugging Face `r=16` PEFT LoRA Absorption (`v71.1` Exp 2A, `SHA: 59c436a55e2051b2`):**
   - Merging 98 real adapter matrices (`L14..L27`, all 7 projections) of `9mark9/fin-lora-news-qwen2.5-1.5b` into native **GGUF `Q4_K`**: nearest merging **wiped out `86.9%` of the LoRA** (`13.1%` weight retention, `22.4%` live financial shift, `0.3235` bits KL); 1-ULP absorption lifted retention **`13.1% -> 95.8% (+82.7 pp)`**, live shift **`22.4% -> 73.3% (+50.9 pp)`**, cut KL **`2.23x`** (`0.1452` bits), and reached **`100.0%` (24/24)** sentiment accuracy.
   - Into native **`MXFP4`**: nearest merging lost 100% of the LoRA accuracy gain (`95.8% Ideal -> 87.5% Nearest`, back to unedited Base `87.5%`); 1-ULP absorption restored exact **`95.8%`** Ideal accuracy and cut financial KL **`2.48x`** (`0.0595 -> 0.0240` bits).
3. **7B Rank-8 Scaling & Master-Weight-Free 3-Step Sequential `GGUF Q4_K` Continual Learning (`v71.1` Exp 2B & 2C):**
   - `Qwen2.5-7B` Rank-8 LoRA: **`44.4% -> 100.3% (+55.9 pp)`** in `MXFP4` and **`59.8% -> 101.4% (+41.6 pp, lower KL 0.01266 -> 0.01174b)`** in `GGUF Q4_K`.
   - `Qwen2.5-7B` 3-Step Sequential Continual Learning (`Task A Code -> Task B Math -> Task C Multilingual`) on **ONE persistent `GGUF Q4_K` checkpoint with ZERO FP32 master weights**: Sequential Nearest collapsed to `[54.7%, 40.1%, 45.5%]` (mean `46.8%`); Sequential 1-ULP Absorption preserved **`[104.6%, 103.8%, 101.8%]` (mean `103.4%`, `+56.6 pp`, matched KL `0.031` bits)**.
4. **Universal Cross-Language SwiGLU Pullback Invariance (`v71.2`, `SHA: c551a701de921d66`):**
   - Across `Qwen2.5-1.5B`, `SmolLM2-1.7B`, and `Qwen2.5-7B`, pulled-back output Jacobian energy across disjoint English/CJK/Cyrillic/JSON prompts is universally **`94.2% - 95.2%` (top-36) / `98.0% - 98.3%` (top-64)** at `D1` and **`94.1% - 94.5%` / `97.9%`** at `D2`, decaying to `83.6% - 86.0%` at `D4`.
   - `Q_pullback` beats static `Q_lm_head` **6/6 times** across `D1` & `D2` (`1.11x - 1.44x` held-out, `1.77x - 2.25x` held-in vs static `0.58x - 0.83x`), while exposing the `~2%` prompt-specific SwiGLU gating tail that bounds multi-layer nullspace protection at `D4+`.

---

## Pure-CPU Reproduction (`0.0 MB` GPU VRAM)

```bash
pytest -q tests/test_lattice_absorber.py tests/test_xray_v7.py
python scripts/run_v71_0_coherent_bias_boundary.py
python scripts/run_v71_1_lora_4bit_absorption_proof.py
python scripts/run_v71_2_pullback_jacobian_proof.py
```
