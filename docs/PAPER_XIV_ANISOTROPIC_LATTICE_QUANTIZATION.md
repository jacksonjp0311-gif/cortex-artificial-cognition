# CORTEX Paper XIV: Anisotropic Lattice Quantization

**The Coherent-Bias Theorem, Zero-Snap-Back 4-Bit LoRA Absorption, and Master-Weight-Free Continual Learning (`v71.0` - `v71.2.1`)**

- **Author:** James Jackson ([@unifiedenergy11](https://x.com/unifiedenergy11)), CORTEX Open Research Laboratory
- **Date:** December 23, 2026
- **Web Edition (GitHub Pages):** https://jacksonjp0311-gif.github.io/cortex-artificial-cognition/anisotropic-lattice-quantization.html
- **Charter Compliance:** Built end-to-end under [CLAIMS_AUDIT.md](../CLAIMS_AUDIT.md) (`v69.0.1`): standalone pre-execution preregistration commits (`4ff1580`, `d5b9eb4`, `c73bff7`), 100% public Hugging Face checkpoints including real third-party `r=16` PEFT LoRA (`9mark9/fin-lora-news-qwen2.5-1.5b`), pure CPU (`0.0 MB` GPU VRAM), explicit side-by-side Workflow A (`BF16 + LoRA -> 4-bit`) vs. Workflow B (`W_4bit + LoRA -> 4-bit`) benchmarking, and honest reporting of every `PASS` and `PARTIAL_PASS`.

![CORTEX Paper XIV Master Four-Panel Figure](assets/v71_anisotropic_lattice_quantization.svg)

---

## Core Verified Results (`0.0 MB` GPU VRAM, `0` Shrunk Scales)

1. **The Coherent-Bias Theorem (`v71.0`, `SHA: 757a82366c88e951`, `PARTIAL_PASS`):**
   - Continuous-base data-free `SEFQ` (`BF16 -> 4-bit/3-bit`, unbiased `E[e]=0`) gave at most `-0.6%` to `-4.6%` KL on `Qwen2.5-1.5B` (180 KL positions) and *degraded* `SmolLM2-1.7B` (`+6.2%` MXFP4, `+55.8%` Q4_K, `+34.1%` Q3 across 254 KL positions).
   - Consistently, **Workflow A (`BF16 + LoRA -> Nearest 4-bit`, full 16-bit weights on disk)** already retains `100.4% - 100.9%` of a real LoRA without error-feedback.
   - 1-ULP error-feedback delivers dramatic wins specifically in **Workflow B** (differential updates onto an existing discrete 4-bit lattice where snap-back creates non-zero coherent bias).
2. **Real Public Hugging Face `r=16` PEFT LoRA In-Place 4-Bit Absorption (`v71.1` Exp 2A, `SHA: 939792a68ced40b9`, `4/4 PASS`):**
   - Merging 98 real adapter matrices (`L14..L27`, all 7 projections) of `9mark9/fin-lora-news-qwen2.5-1.5b` **in place onto native 4-bit weights (zero BF16 weights on disk, zero-drift frozen base scales)** via nearest rounding wiped out **`99.4%`** of the LoRA in **`GGUF Q4_K`** (`0.56%` wt ret, `9.4%` live shift, `0.3102` bits fin KL) and **`99.6%`** in **`MXFP4`** (`0.40%` wt ret, `6.0%` live shift, `0.3941` bits fin KL).
   - Flipping just `2.15% - 2.18%` of 4-bit codes by `+/-1` ULP lifted **`GGUF Q4_K`** weight retention **`0.56% -> 90.47% (+89.9 pp)`**, live shift **`9.4% -> 76.2% (+66.8 pp)`**, cut financial KL **`3.03x`** (`0.1025` bits), and cut general KL **`5.03x`** (`0.0580 -> 0.0115` bits, `2.27x` cleaner than re-quantizing from `BF16` at `0.0262` bits).
   - Lifted **`MXFP4`** weight retention **`0.40% -> 90.14% (+89.7 pp)`**, live shift **`6.0% -> 74.7% (+68.7 pp)`**, cut financial KL **`2.55x`** (`0.1548` bits), and cut general KL **`5.92x`** (`0.0752 -> 0.0127` bits, `1.69x` cleaner than `BF16 -> MXFP4` at `0.0214` bits) with only `1` grown scale block across all 98 matrices.
   - *(Note on discrete accuracy: on `N = 24` clear headlines, Base `Q4_K` already scored `95.8%`; continuous full-vocab KL, logit MAE, live shift, and exact subspace retention carry the decisive statistical signal.)*
3. **7B Rank-8 Scaling & Master-Weight-Free 3-Step Sequential `GGUF Q4_K` Continual Learning (`v71.1` Exp 2B & 2C):**
   - `Qwen2.5-7B` Rank-8 LoRA: **`30.3% -> 102.5% (+72.2 pp)`** in `MXFP4` and **`41.2% -> 103.0% (+61.8 pp, lower KL 0.00935 -> 0.00791b)`** in `GGUF Q4_K`.
   - `Qwen2.5-7B` 3-Step Sequential Continual Learning (`Task A Code -> Task B Math -> Task C Multilingual`, 3 mutually orthogonal rank-4 subspaces) on **ONE persistent `GGUF Q4_K` checkpoint with ZERO FP32 master weights**: Sequential Nearest collapsed to `[38.1%, 21.2%, 24.1%]` (mean `27.8%`, `72.2%` lost); Sequential 1-ULP Absorption preserved **`[104.9%, 105.2%, 102.6%]` (mean `104.3%`, `+76.5 pp`, `0` shrunk scales)**. *(Overlapping/conflicting sequential updates remain future work.)*
4. **Universal Cross-Language SwiGLU Pullback Invariance (`v71.2`, `SHA: c551a701de921d66`, `PARTIAL_PASS`):**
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
