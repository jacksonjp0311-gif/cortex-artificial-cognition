# Paper XXV (CORTEX v83.0): Gauge-Geometric Cognitive Compute

**Two-Axis Speculative-Holonomy Duality, Sparse-MoE Zero-Prune & Anti-Tree-Split Laws, and the Bilinear Selector Latent-Coupling Boundary on 35B `Qwen4-35B-A3B`**

- **Author:** James Jackson (ROG Flow Z13: AMD Ryzen AI MAX+ 395, Radeon 8060S 64 GB unified LPDDR5X, 50 TOPS XDNA 2 NPU)
- **Standalone Pre-Execution Preregistration:** commit `8d29dae` ([`data/v83_0_preregistered_targets.json`](../data/v83_0_preregistered_targets.json))
- **Sealed Bare-Metal Proof:** [`data/v83_0_gauge_compute_proof.json`](../data/v83_0_gauge_compute_proof.json) (`SHA-256: 6486404a2eb8390b`, **`13/13` Preregistration Gates `PASS`**)
- **Pure-CPU Reference Module & Tests:** [`cortex_lab/adaptive_speculative_geometry.py`](../cortex_lab/adaptive_speculative_geometry.py), [`tests/test_v83_0_gauge_compute.py`](../tests/test_v83_0_gauge_compute.py)

---

## 1. Abstract & Unifying Theory

Papers XXIII and XXIV revealed four seemingly separate phenomena on local consumer silicon: Submodular Foveated Escher-KV (`8.19x`, `90%` vs `0%` needle), Riemannian `H_64` Band-Gated 4-Bit Sleep (`2.56e20x` poison attenuation), 7B Zero-Logit Inverse-Bijection Holonomy (`0.9296` vs `0.7074` white-box entropy), and the Zipfian-MoE Parallel Block-Diffusion Horizon Law (`K* = 3`, `R^2 = 0.9636`, `72.45 tok/s`).

In Paper XXV, we unify decoding speed and epistemic truth on a live 35B sparse MoE (`Qwen4-35B-A3B-CORTEX-v2` + Apache-2.0 `DFlash-2 Q8_0`) into **Gauge-Geometric Cognitive Compute**, establishing three falsifiable experimental laws and logging four Phase 0 honest kills.

---

## 2. Law 1: Sparse-MoE Zero-Prune & Anti-Tree-Split Laws

Across a 14-configuration bare-metal sweep (`data/pilot0A_confidence_gated_dflash2_35b.json`) and a thermal/power-controlled interleaved `B1-C1-A_warm-B2-C2` verification across 8 balanced workloads (4 low-entropy constrained geodesics: Math, Code, Formal, JSON; 4 high-entropy branching prose/multi-turn prompts):

| Configuration (Interleaved Warm Run) | Mean All-8 | Low-Entropy Geodesics | High-Entropy Branching | Slot-1 `2048-d` Cos |
| :--- | ---: | ---: | ---: | ---: |
| `A_Plain_K0_warm` (`--spec-type none`) | `44.66 tok/s` | `44.67 tok/s` | `44.65 tok/s` | `1.000000` |
| `B1/B2_DFlash2_K3_psplit010` (`llama.cpp` default) | `60.12 tok/s` (`1.346x`) | `72.25 tok/s` (`1.617x`) | `47.99 tok/s` (`1.075x`) | `1.000000` |
| **`C1/C2_DFlash2_K3_psplit000` (Zero-Prune, No Split)** | **`60.20 tok/s` (`1.348x`)** | **`72.65 tok/s` (`1.626x`)** | **`47.77 tok/s` (`1.070x`)** | **`1.000000`** |

**Three Honest Falsifications from Pilot 0A:**
1. **Zero-Prune Parallel Draft Law (`--spec-draft-p-min = 0.00`):** Pruning parallel `DFlash-2` tokens via `p_min in {0.25, 0.45, 0.65}` strictly degraded mean throughput (`56.84 -> 56.20 -> 49.51 -> 46.31 tok/s`) because parallel block diffusion already paid the full draft pass; discarding low-probability tokens forfeits positive expected yield `E[tau]` while retaining sunk cost.
2. **Sparse-MoE Anti-Tree-Split Boundary:** While `p_split = 0.00` matches or slightly edges default `0.10` (`1.0015x` interleaved, `+0.40 tok/s` on low-entropy geodesics), raising `p_split` to `0.25` collapses throughput to `31.53 tok/s` (`20.43 tok/s` on open prose, `-55.2%`) under superlinear `(p_split / (1 - p_split))^2` MoE unique-expert union inflation.
3. **N-gram Cascade Interference Kill:** Cascading `ngram-cache` with `draft-dflash2` degraded acceptance (`0.631 -> 0.369`) and collapsed speed (`33.40` / `12.84 tok/s`).

Fitting our closed-form model `predict_parallel_dflash2_speedup` across all 11 Pilot 0A `(K, p_min, p_split)` measurements achieves **`R^2 = 0.9255`** (`RMSE = 0.0472`, `optimal_match = True`).

---

## 3. Law 2: Two-Axis Gauge-Geometric Compute Duality

Evaluating 24 live 35B prompts (`data/pilot0C_bifurcation_curvature_duality.json`) in matched zero-logprobs fast passes vs white-box `logprobs=True` passes plus 12 verifiable traps proves a strict **two-axis separation**:

- **Axis 1 (Local Tangent Curvature `1 - alpha`):**
  - Zero-logprobs `DFlash-2` rejection rate `1 - alpha` correlates strongly with white-box Shannon token entropy `H_t`: **Spearman `rho = 0.7522` (`p = 0.0004`)**, **Pearson `r = 0.8034`**.
  - Separates High-Entropy Branching Prose (`mean 1 - alpha = 0.7084`, `45.91 tok/s`) from Low-Entropy Geodesics (`mean 1 - alpha = 0.2941`, `72.37 tok/s`) with **`AUROC = 1.0000`** (matching white-box entropy `1.0000`).
  - Eliminates the measured **`12.78%` white-box logprobs decode speed tax**.
- **Axis 2 (Global Topological Holonomy `F_inv`):**
  - On the 12 verifiable 35B math/physics traps (`5` correct, `7` naked 35B errors such as `2^100 mod 97`, `7919 * 6421`, `2999999929` primality, optical cavity stability), **both** local rejection `1 - alpha` (`AUROC = 0.4286` / `0.3429`) and white-box entropy `H_t` (`AUROC = 0.3714`) fail because the 35B model is *confidently wrong on a flat geodesic*.
  - Zero-logit round-trip **Inverse-Bijection Holonomy `F_inv`** catches **`7/7` flat-confident traps (`AUROC = 1.0000`)**.

Together, Axis 1 (`1 - alpha`) and Axis 2 (`F_inv`) partition inference into 4 actionable gauge states: `FLAT_GEODESIC_SPRINT`, `BRANCHING_CREATIVE_FLOW`, `FLAT_CONFIDENT_TRAP`, and `CURVED_BIFURCATION_CLIFF`.

---

## 4. Law 3: Bilinear Selector Latent-Coupling Boundary (Honest Negative)

Inspecting `dflash2-Qwen4-35B-A3B-Q8_0.gguf` (`81` tensors, `395M` params) revealed a rank-256 bilinear vocabulary selector (`selector_predecessor.weight`, `selector_successor.weight`, `248320 x 256`, `Q8_0`) co-projected with `selector_hidden.weight (2048, 256)` over 5 target hidden layers (`dflash.target_layers = [20, 24, 28, 32, 36]`).

Applying a pure-CPU trust-region `Q8_0` contrastive bigram update (`||dW||_F / ||W||_F = 0.03`, `0` shrunk blocks, `7.42s` CPU) to a copied draft GGUF degraded held-out prose acceptance (`0.3014 -> 0.1946`) and math acceptance (`0.6637 -> 0.4085`). This cleanly proves that token-only bigram adaptation breaks latent alignment with `selector_hidden @ h([L20..L36])`; future drafter distillation must condition explicitly on extracted `[L20, L24, L28, L32, L36]` target hidden states.
