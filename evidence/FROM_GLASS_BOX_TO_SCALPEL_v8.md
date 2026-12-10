# From Glass Box to Scalpel (`v8.0.0` — Phase Transition Edition)
## Dark Memory Recovery & True Cross-Family *Plato's Key* ("Neuralese": Llama-Arch `SmolLM2-1.7B` → `Qwen2.5-0.5B`)

**Author:** James Jackson  
**Date:** December 10, 2026  
**Hardware:** ASUS ROG Flow Z13 (128 GB Unified Memory — Single Local Workstation)  
**Live Editorial Site:** `https://jacksonjp0311-gif.github.io/cortex-artificial-cognition/`

---

## Executive Breakthrough Summary (`v8.0.0` — Phase 1 of the Phase Transition)

Extending Stanford Hazy Research's *Plato's Key* (Cheng, Liu, Yau & Ré, Nov 2026) onto **instruction-tuned open models across completely different architectures, hidden dimensions, and tokenizers**, `CORTEX v8.0.0` demonstrates **zero-retraining Dark Memory Recovery** via a single mid-layer forward hook (`data/dark_memory_v8.json`, SHA-256 `b0eedc63...`, `0` anchor/test overlap):

### 1. Part A — Same-Family Dark Memory Recovery (`Qwen2.5-1.5B L18, 1536-d` → `Qwen2.5-0.5B L16, 896-d`)
Screening `N=80` unseen single-hop factual queries isolated **`N=20` exact Dark Memories** (facts `1.5B` recalled correctly while `0.5B` failed via standard prompting). Fitting a closed-form PCA-96 Orthogonal Procrustes rotation + global scale strictly on `N=260` disjoint anchors and injecting the rotated donor state at `0.5B L16` (`blend = 0.65`, zero gradient descent):

| Intervention at `Qwen2.5-0.5B L16` (`N=20` Dark Memories) | Recovered | Base Gold Prob | Injected Gold Prob | **Probability Lift ΔP** |
| :--- | :---: | :---: | :---: | :---: |
| Unmodified `Qwen2.5-0.5B` Baseline | `0/20` (`0.0%`) | `3.8%` | `3.8%` | `0.00%` |
| **⚡ Plato's Key Rotated `1.5B` State** | **`9/20` (`45.0%`)** | `3.8%` | **`20.8%` (`5.5×`)** | **`+17.08%` (`PASS`)** |
| Shuffled-Key Null Control | `0/20` (`0.0%`) | `3.8%` | `0.4%` | `-3.34%` |
| Random Orthogonal Rotation Control | `0/20` (`0.0%`) | `3.8%` | `1.7%` | `-2.03%` |

*Sample Dark Memory Rescues (Zero Retraining):* `"The capital of Lithuania is"` → `Vilnius` (`1.5% → 44.3%`, **30×**); `"The capital of Romania is"` → `Bucharest` (`5.0% → 60.4%`); `"The capital of Slovakia is"` → `Bratislava` (`1.7% → 23.6%`).

### 2. Part B — True Cross-Family, Cross-Tokenizer "Neuralese" (`SmolLM2-1.7B [Llama, 2048-d, GPT-2 BPE]` → `Qwen2.5-0.5B [Qwen2, 896-d, Qwen BPE]`)
Fitting PCA-64 Orthogonal Procrustes strictly on `N=260` disjoint prompts across **two unrelated architectures and tokenizers**:
- **Linear CKA:** **`0.7436`** vs. `0.0822` shuffled null (**`9.0×` above null, `p = 0.0050`**)
- **5-Fold Cross-Validated Translation Cosine:** **`0.9503`**
- **Zero-Shot Cross-Family Calibration Vector Transfer:** **`cos = +0.2253`** vs. `-0.0015` shuffled null (**`p = 0.0100`**, exported live to `:8766` as `platos_key_smollm2`!)

On the **`N=28` Cross-Family Dark Memory subset** (`SmolLM2-1.7B` PASS `77/80`, `Qwen2.5-0.5B` FAIL):

| Intervention at `Qwen2.5-0.5B L16` (`N=28` Cross-Family Dark Memories) | Recovered | Base Gold Prob | Injected Gold Prob | **Probability Lift ΔP** |
| :--- | :---: | :---: | :---: | :---: |
| Unmodified `Qwen2.5-0.5B` Baseline | `0/28` (`0.0%`) | `3.9%` | `3.9%` | `0.00%` |
| **⚡ Plato's Key Rotated `SmolLM2` Llama State** | **`18/28` (`64.3%`)** | `3.9%` | **`31.9%` (`8.2×`)** | **`+28.01%` (`PASS`)** |
| Shuffled-Key Null Control | `1/28` (`3.6%`) | `3.9%` | `1.5%` | `-2.35%` |
| Random Orthogonal Rotation Control *(mean-anchor offset)* | `3/28` (`10.7%`) | `3.9%` | `4.1%` | `+0.18%` *(155× smaller ΔP!)* |

*Sample Cross-Family Rescues (Llama Vector → Qwen2 Brain, Zero Retraining):* `"The capital of Kazakhstan is"` → `Astana` (`0.94% → 36.54%`, **39×**); `"The capital of Peru is"` → `Lima` (`11.7% → 79.3%`); `"The capital of Iceland is"` → `Reykjavik` (`5.4% → 52.0%`); `"The capital of Ecuador is"` → `Quito` (`2.7% → 44.8%`); `"The capital of Uruguay is"` → `Montevideo` (`4.6% → 56.6%`).

---

## Live Platform & Open CI Verification (`v8.0.0`)
- **Live Reactive `W_own + ∑ ±α · D` SVG Flow Diagram** + 3 Pareto Preset buttons inside `⚡ Neural Forge` (`:8766` warm 4-donor mixer + zero-cost folder + live `platos_key_smollm2` cross-family steering!).
- **Automated GitHub Actions CPU CI (`.github/workflows/verify.yml`):** Automatically executes `python scripts/verify_cortex_v8.py` and `python -m unittest discover -s tests -v` on every commit & PR.
- **Safety & Epistemic Charter:** Published in [ETHICS_AND_DUAL_USE.md](../ETHICS_AND_DUAL_USE.md).
