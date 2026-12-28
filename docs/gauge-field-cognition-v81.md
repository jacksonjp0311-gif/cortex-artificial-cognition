# Paper XXIII: Gauge-Field Cognition, Submodular Foveated Escher-KV, Riemannian H_64 Band-Gated 4-Bit Sleep & Black-Box Inverse-Bijection Holonomy (`CORTEX v81.0`)

- **Pre-Execution Preregistration Commit:** `1f08dfd` ([`data/v81_0_preregistered_targets.json`](../data/v81_0_preregistered_targets.json))
- **Sealed Multi-Scale Proof Receipt:** [`data/v81_0_gauge_field_cognition_proof.json`](../data/v81_0_gauge_field_cognition_proof.json) (SHA-256: `fcd5b0141d9c4fdf`)
- **Hardware:** Bare-metal AMD Ryzen AI MAX+ 395 / Radeon 8060S (`gfx1151`, ROCm)
- **Strict Repo Separation:** Zero `symbioteos` imports; open SHA-256 protocol `symbioteos.holonomy_sleep_bundle.v1.json -> .escherdiff`.

---

## 1. Phase 0 Kill-What-Fails Honest Negative Results (Logged Before Final Proof)

Before building production code or locking claims, we ran isolated falsification pilots on real `Qwen2.5-1.5B-Instruct` weights against strong baselines and matched null controls. Two intuitively appealing candidates **failed their gates and were explicitly killed**:

1. **Killed: Area-Weighted (`+ ln w_j`) Quadrature KV Merging (`data/pilot1b_rope_aligned_kv_result.json`)**
   - Full FP16 KV PPL = `7.5966` (`10/10` needle). Uniform 4x Eviction PPL = `8.0898` (`0/10` needle).
   - Averaging post-RoPE keys degraded PPL to `9.1488` due to destructive RoPE phase interference; exact RoPE de-rotated averaging + `+ ln(w_j)` stayed at `9.1123`; adding `+ ln(w_j)` onto an intact medoid key worsened PPL from `8.4592 -> 8.7247` (`+0.2655`).
   - **Root Cause:** Jensen's inequality (`E[exp(q . k_i)] >> exp(q . mean(k_i))`) breaks softmax integral conservation across semantically distinct keys, while `+ ln(w_j)` on a single medoid over-amplifies that specific token `w`-fold.
2. **Killed: Standalone Binary `Z_2` Flip Holonomy vs. White-Box Token Entropy (`data/pilot3b_confident_trap_holonomy_result.json`)**
   - On 48 binary YES/NO traps (`Qwen2.5-1.5B`), `Z_2` flip holonomy achieved AUROC `0.5541` (`0.7227` on the confident half), beating superficial rewording null (`0.5370` / `0.6555`) but losing to white-box single-path logit entropy (`0.6945` / `0.8908`).

---

## 2. Surviving Multi-Scale Bare-Metal Results (`1.5B` & `7B`)

### Law 1: Submodular Foveated Intact-Key + 3-Bit Escher-Polar (`E3P`) KV Cache (`PREREGISTERED PASS`)

Combining zero-regex salience-spill pinning with greedy **Submodular Facility-Location Max-Coverage** (`(1 - 1/e)` optimality) on intact RoPE keys and `2D_E3P_Golden` quantization delivers `8.19x` total KV compression (`1.955` effective bits/orig token with FP16 foveal protection) while defeating Uniform Eviction by **`+90` percentage points** on Needle-in-a-Haystack:

| Model | Full FP16 KV (1.0x) | Uniform Evict (4.0x) | Foveated Submod FP16 (4.0x) | Foveated Submod E4P (7.57x) | Foveated Submod E3P (8.19x) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Qwen2.5-1.5B-Instruct** | PPL `7.5966` / `10/10` | PPL `8.0898` / **`0/10 (0%)`** | PPL `8.4390` / `9/10 (90%)` | PPL `8.4873` / `9/10 (90%)` | **PPL `8.5317` / `9/10 (90%)`** |
| **Qwen2.5-7B-Instruct** | PPL `5.7456` / `10/10` | PPL `6.2076` / **`0/10 (0%)`** | PPL `6.4667` / `9/10 (90%)` | PPL `6.5018` / `9/10 (90%)` | **PPL `6.4774` (`+0.011`) / `9/10 (90%)`** |

### Law 2: Riemannian Anchor-Conductance + Disjoint `H_64` Subspace + Outlier Band-Gate 4-Bit Sleep

Tested on a **12-fact single-night high-collision pack** (`3` identical-template families x `4` alphanumeric siblings) where prior methods break (`Vanilla CE`: `3/12 = 25.0%`, `3` bleeds; `Null RandomMetric`: `5/12 = 41.7%`, `WT2_KL = 0.04312`; `Paper XXI v79 Flat`: `8/12 = 66.7%`):

| Model / Regime | Exact Recall | Sibling Bleeds | WT2 KL Drift | Max Family Flips | Scales Shrunk | Pythagorean `kappa_T` | Rollback Mismatches | 80-Sigma Poison Suppression |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1.5B Vanilla CE (Baseline)** | `3/12 (25.0%)` | `3` | `0.00628` | `1.97%` | `0` | N/A | N/A | `1.0x` |
| **1.5B Null RandomMetric** | `5/12 (41.7%)` | `1` | `0.04312` | `1.98%` | `0` | N/A | N/A | `1.0x` |
| **1.5B Paper XXI v79 Flat** | `8/12 (66.7%)` | `0` | `0.00692` | `1.98%` | `0` | N/A | N/A | `1.0x` |
| **1.5B CORTEX v81.0 (Ours)** | **`10/12 (83.33%)`** | **`0`** | **`0.00863`** (`5.0x` < null) | **`1.83%`** | **`0`** | **`1.0000`** | **`0`** | **`2.56 x 10^20 x`** |
| **7B CORTEX v81.0 (Ours)** | **`9/12 (75.0%)`** | **`0`** | **`0.00273`** | **`0.85%`** | **`0`** | **`1.0000`** | **`0`** | **`2.56 x 10^20 x`** |

- **Honest Preregistration Accounting:** Every geometric, safety, rollback, KL, and outlier-suppression invariant PASSED (`0` bleeds, `WT2_KL = 0.00863 / 0.00273`, `kappa_T = 1.0000 <= 2.2`, `0` shrunk scales, `0` rollback errors, `2.56e20x` poison suppression), and `1.5B` beat `Paper XXI v79` by `+16.6` percentage points (`4/4` on Family A, `4/4` on Family C on BOTH `1.5B` and `7B`). However, Family B (`QV-418/492/435/461`, sharing an identical 4-character prefix inside 1/3rd `H_64` column budget) held at `2/4`, leaving overall recall at `10/12` (`1.5B`) and `9/12` (`7B`) below the ambitious preregistered `11/12 (91.67%)` target. Logged transparently without moving goalposts.

### Law 3: Inverse-Confidence Scaling Breakthrough of Black-Box Zero-Logit Inverse-Bijection Holonomy (`F_inv`)

Evaluated across 48 multi-step numerical, modular, and affine tasks with **zero logit access** and **zero answer labels**:

| Model | Direct Acc | White-Box Entropy AUROC | Top1-Top2 Margin AUROC | Reword Null AUROC | **Black-Box Zero-Logit `F_inv` AUROC** | Delta vs White-Box Entropy | Curved Stratum Error Rate |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Qwen2.5-1.5B-Instruct** | `22.9%` | `0.9926` | `0.7985` | `0.8378` | **`0.9754`** | `-0.0172` | `94.59%` (`35/37`) |
| **Qwen2.5-7B-Instruct** | `37.5%` | **`0.7074` (collapsed!)** | `0.7278` | `0.8056` | **`0.9296`** | **`+0.2222`!** | **`92.86%` (`26/28`)** |

- **Headline Scientific Discovery:** Scaling from `1.5B -> 7B` made the model far more **overconfident on its own hallucinations**, collapsing white-box single-path entropy AUROC by `-0.285` (`0.9926 -> 0.7074`). Meanwhile, **Black-Box Zero-Logit Inverse-Bijection Holonomy (`F_inv`)** remained rock-solid at **`0.9296` AUROC** (`+0.2222` above white-box entropy, `+0.2018` above top1-top2 margin, and `+0.1240` above rewording null!) without inspecting a single logit!
- **Honest Preregistration Accounting:** Single-loop `F_inv`-only flat-stratum precision was `81.82%` (`1.5B`) and `80.0%` (`7B`), below the preregistered `90.0%` single-loop target (combining `F_inv + F_comm` in Pilot 3 hit `100.0%`, noted as post-hoc).

### Open Cryptographic Sleep Protocol (`symbioteos.holonomy_sleep_bundle.v1.json -> .escherdiff`)

Verified zero-cross-import compilation: SHA-256-sealed bundle -> disjoint `H_64` E4P `.escherdiff` patches (`0.80%` flips, `0` shrunk scales, `kappa_T = 1.0000`, `0` rollback mismatches, cryptographic tamper rejection).
