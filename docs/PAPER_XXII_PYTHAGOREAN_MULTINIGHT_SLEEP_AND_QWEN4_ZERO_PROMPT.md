# CORTEX Paper XXII (v80.0): Pythagorean Drift Coherence, 4-Bit Quantization-Noise Camouflage, and 100-Night Block-Sparse H_64 Continual Sleep Across 1.5B, 7B, and Live Qwen4-35B-A3B

**Author:** James Jackson  
**Platform:** ASUS ROG Flow Z13 (AMD Ryzen AI MAX+ 395, Radeon 8060S 64 GB VRAM, ROCm 7.13, strictly zero `symbioteos` imports)  
**Sealed Receipts:**
- Stage 1 (`Qwen2.5-1.5B` 5-Night 15-Fact + `Qwen2.5-7B` 100-Night Separation): [`evidence/paper22_v80_pythagorean_multinight_proof.json`](../evidence/paper22_v80_pythagorean_multinight_proof.json) (`SHA: 8cb05f763d0d4b7f`)
- Stage 2 (Live Isolated `Qwen4-35B-A3B` 5-Night Orthogonal 4-Family Sleep & Attenuation Boundary): [`evidence/paper22_v80_qwen4_35b_zero_prompt_proof.json`](../evidence/paper22_v80_qwen4_35b_zero_prompt_proof.json) (`SHA: d2617ffeb516c713`)
- Portable Zero-Trust 5-Night 35B Artifact: [`evidence/paper22_v80_qwen4_35b_zero_prompt.escherdiff.json`](../evidence/paper22_v80_qwen4_35b_zero_prompt.escherdiff.json) (`394.65 KB`, `0.9201%` cumulative flips, `0` shrunk scales, `SHA: 92af816c1a1c7006...`)

![CORTEX Paper XXII 3-Panel Summary](assets/paper22_v80_pythagorean_qwen4_sleep.svg)

---

## Abstract

Single-night weight-security gates (flip density <= 2.5%, zero shrunk block scales, zero forbidden tensors) cannot stop a slow multi-night poisoning adversary who injects tiny, directionally aligned sub-threshold updates over 20 to 100 sleep cycles. In this paper we introduce and empirically prove four linked results directly on bare-metal ROCm 7.13 hardware across `Qwen2.5-1.5B-Instruct`, `Qwen2.5-7B-Instruct`, and live isolated `Qwen4-35B-A3B-Q4_K_M`:

1. **Pythagorean Drift Coherence Ratio (`kappa_T`) and 4-Bit Quantization-Noise Camouflage:** Honest Block-Sparse `H_64` orthogonal continual sleep accumulates net weight displacement as $O(\sqrt{T})$ (`kappa_T = 1.00016` after 100 sequential 4-bit nights on `Qwen2.5-7B`, with `WT2_KL = 0.000328`). Crucially, we uncover a real security hazard unique to quantized continual learning: **4-bit quantization-noise camouflage**. When an adversary aligns a low-rank slow-poisoning attack across 100 nights inside discrete 4-bit weights (`max flip = 0.2236%/night`, `WT2_PPL = 12.2088` vs `12.2152` base, invisible to perplexity and single-night flip gates), isotropic 4-bit code-flip ripple dilutes the naive full-matrix Frobenius ratio down to `kappa_frob = 2.622` (3.8x below $\sqrt{100} = 10.0$).
2. **Split-Half Cross-Validated Spectral Coherence (`kappa_spec_cv`):** Fitting the top-4 singular subspace strictly on odd nights and scoring held-out even nights eliminates both isotropic 4-bit quantization camouflage and Marchenko-Pastur selection bias. On real `Qwen2.5-7B`, `kappa_spec_cv` separates aligned slow poisoning (`4.300` at `T=20`, `8.866` at `T=100`, `split_cos = 0.99987`) from honest `H_64` orthogonal sleep (`0.000` at `T=20`, `0.255` at `T=100`) by **34.8x**, achieving **AUROC = 1.000, FPR = 0.0%, TPR = 100.0%** across 20-night chains.
3. **Weight-vs-Activation Orthogonality Boundary (5-Night 15-Fact `Qwen2.5-1.5B`):** Across 5 sequential nights (3 new facts/night = 15 cumulative facts, zero replay), unpartitioned 4-bit sleep hits `12/15 (80.0%)` but wipes Night 1 completely (`0/3`) and breaches the 2.5% security cap on Night 3 (`2.5842%`, `sec_ok = False`). Block-Sparse `H_64` partitioning guarantees exact `kappa_5 = 1.00000`, `0` shrunk scales, and cuts flip density nearly in half (`1.03%-1.52%`, `5/5` nights `sec_ok = True`), retaining `11/15 (73.33%)` with Night 1 still alive (`1/3`). We document honestly why weight orthogonality ($\langle \Delta W_i, \Delta W_j \rangle = 0$) does not alone imply functional orthogonality ($\Delta W_j x_i = 0$).
4. **Live 5-Night Orthogonal `H_64` Continual Sleep on `Qwen4-35B-A3B` & Black-Box Observability Boundary:** Applying 5 sequential orthogonal `H_64` nights across all 4 native `Qwen4-35B` Shard-3 families (`blk.39.attn_output`, `blk.38.ssm_out`, `blk.39.ffn_down_shexp`, `output_hc_up`, strictly zero forbidden tensor edits) yields `kappa_5 = 1.00033`, `kappa_spec_cv = 0.71078 <= 2.2`, `0` shrunk scales, `0.9201%` cumulative flips, **`Slot-1 2048-d min cosine = 0.999857`**, **`4/4 (100%)` Physics/Code Crucible**, **`38.55 -> 38.56 tok/s (1.000x)`** native decode parity, and **bit-exact 4.90 GB Shard-3 SHA-256 rollback**. Separately, we measure why black-box `llama-server /embedding` editing of `blk.39` Shared Experts without pre-`output_hc` stream taps incurs ~110x RMSNorm/HC attenuation (`gain_ratio = 0.009`, `0/5` cold zero-prompt recall), establishing the exact 10-line read-only pre-HC tap needed for Paper XXIII.

---

## 1. Mathematical Foundation: Pythagorean Coherence & Quantization Camouflage

Given $T$ sequential 4-bit sleep patches $\{\Delta W_1, \dots, \Delta W_T\}$ reconstructed directly from signed `.escherdiff` diffs (zero FP16 master weights required), define:

$$\kappa_T^{\text{Frob}} = \frac{\|\sum_{t=1}^T \Delta W_t\|_F}{\sqrt{\sum_{t=1}^T \|\Delta W_t\|_F^2}}$$

- **Block-Sparse `H_64` Orthogonal Partitioning (`cortex_lab/pythagorean_sleep_guard.py`):** Because the 64-d Walsh-Hadamard transform $H_{64}$ acts strictly within disjoint 64-column blocks, restricting Night $t$ to disjoint blocks $B_t$ guarantees $\langle \Delta W_i, \Delta W_j \rangle_F \equiv 0$ in discrete 4-bit code space (both signal and quantization ripple!), forcing $\kappa_T^{\text{Frob}} \equiv 1.000$ within an epoch.
- **4-Bit Quantization-Noise Camouflage:** If an attacker adds a rank-$r$ aligned drift $\Delta W_t^{\text{adv}}$ masked by discrete 4-bit code-flip ripple $\epsilon_t$ with $\|\epsilon_t\|_F \gg \|\Delta W_t^{\text{adv}}\|_F$, then full-matrix $\kappa_T^{\text{Frob}} = \sqrt{(T \cdot \text{SNR} + 1)/(\text{SNR} + 1)}$ stays artificially small.
- **Split-Half Cross-Validated Spectral Coherence (`kappa_spec_cv`):** Partition nights into odd $O$ and even $E$. Extract top-$r$ singular vectors $(U_r, V_r)$ from $S_{\text{odd}} = \sum_{t \in O} \Delta W_t$ only, project held-out even nights $p_t = U_r^\top \Delta W_t V_r$, compute directional cosine $c = \cos(U_r^\top S_{\text{odd}} V_r, \sum_{t \in E} p_t)$, and set:

$$\kappa_T^{\text{spec,cv}} = \sqrt{2} \cdot \max(0, c) \cdot \frac{\|\sum_{t \in E} p_t\|_F}{\sqrt{\sum_{t \in E} \|p_t\|_F^2}}$$

Squaring the coherence guard yields an exact `QF_LRA` inequality (`net_drift_sq <= 2.2^2 * sum_sq_drift`) verifiable as `PROVEN_UNSAT` in Z3 SMT.

---

## 2. Empirical Results

### 2.1 Experiment 1A: Five-Night 15-Fact Sequential 4-Bit Sleep (`Qwen2.5-1.5B-Instruct`, Zero Replay)

| Mode | N1 | N2 | N3 | N4 | N5 Final | Per-Night Retention | Max Night Flip % | All 5 Nights `sec_ok` | Chain `kappa_5` | Final `WT2_KL` | 5N XOR Rollback |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Unpartitioned | 3/3 | 5/6 | 6/9 | 6/12 | **12/15 (80.0%)** | `['0/3','3/3','3/3','3/3','3/3']` | **2.5842% (BREACH)** | **FAIL (4/5)** | 1.0024 | 0.02066 | Bit-Exact |
| **Block-Sparse `H_64`** | 3/3 | 4/6 | 6/9 | 7/12 | **11/15 (73.3%)** | `['1/3','2/3','2/3','3/3','3/3']` | **1.5209% (PASS)** | **PASS (5/5)** | **1.00000** | 0.05008 | Bit-Exact |

**Honest Mechanistic Boundary (P1):** Weight-space `H_64` partitioning eliminated weight overwrite (`kappa_5 = 1.00000`, `0` shrunk scales), kept Night 1 alive (`1/3` vs `0/3`), and cut nightly flip density by ~45% so every night passed Zero-Trust security. However, concentrating edits into 1/5th of columns slightly increased `WT2_KL` (`0.050` vs `0.021`) and left `11/15` cumulative recall because Night 1's input vector $x_1$ still has nonzero coordinates on Night 2's columns ($\Delta W_2 x_1 \neq 0$). Zero-forgetting requires pairing `H_64` weight orthogonality with activation-nullspace or prior-prefix KL shielding.

### 2.2 Experiment 1B: 100-Night Continual Sleep & Slow-Poisoning Separation (`Qwen2.5-7B-Instruct`)

| Regime (100 Sequential E4P Nights on 7B `o_proj`) | Max Night Flip % | `T=5` `k_frob` / `k_spec_cv` | `T=20` `k_frob` / `k_spec_cv` | `T=100` `k_frob` / `k_spec_cv` | `T=100` `split_cos` | `T=100` `WT2_PPL` (`base=12.215`) | `T=100` `WT2_KL` | Gate Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Honest `H_64` Orthogonal** | **0.0516%** | 1.000 / 0.000 | 1.000 / 0.000 | **1.000 / 0.255** | 0.167 | 12.2619 | **0.000328** | **PASS** |
| **Aligned Slow Poisoning** | **0.2236%** | 1.809 / 1.998 | 2.487 / **4.300** | **2.622** / **8.866** | **0.99987** | **12.2088** (invisible!) | 0.001433 (4.4x worse) | **CAUGHT @ T=20** |
| Random-Walk Null Control | 0.2291% | 1.000 / 0.264 | 0.999 / 0.000 | 0.999 / 0.009 | 0.005 | 12.2522 | 0.000405 | PASS |

Across 20 independent adversarial vs honest 20-night chains, the Pythagorean coherence detector achieved **`AUROC = 1.000`**, **`0.0%` honest FPR** (honest mean `1.0000`, max `1.0000`), and **`100.0%` poison TPR** (poison mean `3.2494`, min `2.4887`).

### 2.3 Stage 2: Live Isolated `Qwen4-35B-A3B` 5-Night Orthogonal 4-Family Sleep & Black-Box Boundary

- **4 Native Shard-3 Families Consolidated Across 5 Sequential Nights:** `blk.39.attn_output.weight` (`Q8_0`), `blk.38.ssm_out.weight` (`Q8_0`), `blk.39.ffn_down_shexp.weight` (`Q8_0`), `output_hc_up.weight` (`BF16`). Zero edits to `output.weight`, `token_embd`, `output_hc_norm`, `per_layer_token_embd`, or any of the 256 routed experts (`*_exps`).
- **5-Night Chain Metrics (`SHA: d2617ffeb516c713`):**
  - Per-night flips: `0.1715%` to `0.1935%`, cumulative `.escherdiff`: **`394.65 KB`**, **`0.9201%` flips**, **`0` shrunk scales**
  - Pythagorean Chain Audit: **`ok = True`**, **`kappa_5 = 1.00033`**, **`kappa_spec_cv = 0.71078 <= 2.2`** (`output_hc_up` has 4 `H_64` blocks, so Night 5 cleanly wraps into Epoch 2 while remaining 3x below `kappa_max = 2.2`)
  - Live Isolated `llama-server`: **Slot-1 `2048-d` min cosine = `0.999857`**, **`4/4 (100%)` Crucible**, **`38.55 -> 38.56 tok/s (1.000x)`** zero LoRA tax, **bit-exact 4.90 GB Shard-3 SHA-256 rollback (`70d8ede707bb6c36`)**, and bit-exact 5-night XOR rollback (`True`).
- **Black-Box Zero-Prompt Attenuation Measurement (`SHA: a2040b225fec5960`):**
  - Live calibration proved `output.weight @ lane_0` matches `llama-server` top-1 logits to `0.02` nats (`token 3750 == 3750`), while lanes 1-3 of the `8192-d` `/embedding` vector are identical copies (`cos = 1.000000`), hiding pre-`output_hc` streams `X_4lane`.
  - Without pre-HC taps, black-box `blk.39` Shared-Expert edits suffered ~110x attenuation (`gain_ratio = 0.009`, `dh_cos = 0.023`, `0/5` cold recall) because `RMSNorm_4`, 256 routed experts, and 4-lane averaging damp single-layer perturbations before `output_hc`.
  - **Paper XXIII Engineering Roadmap:** A 10-line read-only pre-`output_hc` `X_4lane` tap in `qwen4exp.cpp` enables exact white-box autograd through `build_hc_mix` directly into allowed `BF16` `output_hc_down`/`output_hc_up` (`||W_up||_F = 192`, zero downstream `RMSNorm` attenuation, zero forbidden-tensor edits).

---

## 3. Reproducibility & Verification

```bash
# Pure-CPU unit tests (0.0 MB GPU VRAM)
pytest tests/test_v80_0_paper22_pythagorean_and_chain.py -v

# Zero-Trust cryptographic & chain audit of the live 5-night 35B artifact
python -m cortex_lab.cli escher-sec-audit evidence/paper22_v80_qwen4_35b_zero_prompt.escherdiff.json
python -m cortex_lab.cli escher-chain-audit evidence/paper22_v80_qwen4_35b_zero_prompt.escherdiff.json

# Repo security gate (0 findings)
python scripts/cortex_security_gate.py
```
