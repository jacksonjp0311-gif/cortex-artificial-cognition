# From Glass Box to Scalpel: Causal Circuit Localization for Surgical Behavioral Adaptation

**Technical White Paper · CORTEX — Artificial Cognition `v5.0.0`**  
**Author:** James Jackson  
**Date:** December 10, 2026  
**Hardware:** ASUS ROG Flow Z13 (128 GB Unified Memory — Single Local Workstation)  
**Models Evaluated:** `Qwen/Qwen2.5-0.5B-Instruct` (24L, 360 causal nodes), `Qwen/Qwen2.5-1.5B-Instruct` (28L, 1.54B), `Qwen4-35B-A3B-Q4_K_M` (40L, `[4, 2048]` wide residual), `Qwen3.6-35B-A3B-Q4_K_M`  
**Open-Source Repository & Verifier:** `https://github.com/jacksonjp0311-gif/cortex-artificial-cognition`

---

## Abstract

Mechanistic interpretability, inference-time verification, and behavioral post-training typically operate in disconnected silos on datacenter clusters. We present **CORTEX v5.0.0**, an open-source, locally executed closed-loop workbench that unifies all three—and directly tests a central open question of operational interpretability: **Can causal circuits localized under an independent ICML 2025 benchmark serve as surgical targets for low-forgetting behavioral adaptation?**

Using `Qwen/Qwen2.5-0.5B-Instruct` (`360` attention-head and MLP nodes), we first implement the **Mechanistic Interpretability Benchmark (MIB; Mueller et al., ICML 2025)** faithfulness protocol (`CPR` ↑, `CMD` ↓) on disjoint discovery and held-out test splits across two counterfactual tasks: Indirect Object Identification (`IOI`) and Operator-Routing Arithmetic (`ARITH_OP`). Connected 5-step Integrated-Gradients Attribution Patching (`EAP-IG`) achieves **`CPR = 0.8891` (`F@10% = 56.4%`)** on `IOI` and **`CPR = 0.8799` (`F@10% = 53.6%`)** on `ARITH_OP`, outperforming random ordering (`0.2435` / `0.2002`) and a naive late-layer heuristic (`0.1986` / `0.2011`) by >4×, while exposing a sharp mechanistic dissociation: **`IOI` is attention-head dominated** (`L14.H03`, `L19.H06`, `L19.H08`, `L20.H09`, `L23.H12`) whereas **`ARITH_OP` is MLP dominated** (`L00.MLP`, `L14–L16.MLP`, `L19–L21.MLP`, `L23.MLP`).

Second, we evaluate a strictly controlled **5-arm matched-parameter behavioral adaptation study** (`270,336` trainable LoRA parameters across every trained arm, identical SFT + student-mined DPO objective, zero train/test overlap) measuring **Target Plasticity** (`N=24` unseen sealed prompts) alongside **Unrelated Knowledge Retention & Continuous Distributional Drift** (`N=30` unseen factual prompts). Restricting LoRA updates to 8 localized late/causal layers slashes unrelated **KL drift by `6.5×–11.5×`** (`0.0417b–0.0737b` vs. `0.4804b` for uniform 24-layer LoRA) while improving unrelated retention from `93.3% → 100.0%` (`0` forgotten). Crucially, we report an honest **`HOLD`** on cross-task transfer plasticity: applying attention-only (`q_proj`, `v_proj`) LoRA to layers localized from `IOI + ARITH_OP` (`25.0%`, `+2/-0`) trails naive late-8 (`29.2%`, `+3/-0`) and uniform-24 (`33.3%`, `+4/-0`), pinpointing **task-matched and module-matched (Attention + MLP) localization** as the necessary condition for Pareto dominance. Every receipt, hash chain, and `N=500` public benchmark (`GSM8K`, `HumanEval`, `TruthfulQA`) is independently verifiable on CPU using Python's standard library alone.

---

## 1. Motivation & Epistemic Integrity Charter

Modern AI deployment faces a dual trust gap: frontier interpretability tools rarely translate into actionable post-training improvements, while standard fine-tuning modifies weights blindly and induces catastrophic forgetting. Earlier CORTEX releases (`v1.0 → v4.0`) established a strict measurement-integrity foundation:
- **Zero Fabricated Telemetry:** Missing streaming logprobs explicitly emit `prob_available: false` and `null` metrics (`N/A` in UI)—never synthetic `100%` confidence or `0.0` entropy.
- **No Anthropomorphic or Biological Claims:** The integrated 3D anatomical atlas (`atlas.html`, Z-Anatomy / BodyParts3D, CC BY-SA 4.0) is strictly separated as an unmapped educational reference. No consciousness, mind reading, or biological-to-layer equivalence is claimed.
- **Honest `PASS / HOLD / FAIL` Reporting:** Every null result, confound discovery, and partial transfer boundary is documented transparently alongside positive results.

---

## 2. Experiment 1 — ICML 2025 MIB Causal Circuit Localization (`Qwen2.5-0.5B`)

Following Mueller et al. (*MIB: A Mechanistic Interpretability Benchmark*, ICML 2025, `mueller25a`), we decompose `Qwen/Qwen2.5-0.5B-Instruct` (`24` layers, `14` attention heads/layer, `hidden = 896`, `head_dim = 64`) into **`360` fine-grained causal nodes** (`336` attention heads via `self_attn.o_proj` pre-hooks + `24` MLP blocks via `mlp` post-hooks).

### 2.1 Tasks & Zero-Overlap Protocol
- **`IOI` (Indirect Object Identification):** Disjoint discovery (`N=24`) and held-out test (`N=24`) pairs of length-matched sentences with verified single-token names (`mean_clean_logit_diff` vs. `mean_cf_logit_diff` separated cleanly across all pairs).
- **`ARITH_OP` (Operator-Routing Arithmetic):** Disjoint discovery (`N=22`) and held-out test (`N=22`) pairs contrasting `a + b =` against `a - b =` on verified single-token digit outputs.
- **Faithfulness Curve:** Across sparsity $k \in \{0\%, 1\%, 2\%, 5\%, 10\%, 20\%, 40\%, 60\%, 100\%\}$, we retain only the top-$k$ nodes' clean activations and counterfactually patch all remaining $(100 - k)\%$ nodes with counterfactual activations, computing normalized faithfulness $f(k) = \frac{m(\text{circuit}_k) - m(\text{cf})}{m(\text{clean}) - m(\text{cf})}$, **CPR** $= \int_0^1 f(k)\,dk$ (higher better), and **CMD** $= \int_0^1 |1 - f(k)|\,dk$ (lower better).

### 2.2 Quantitative MIB Results (`data/mib_circuits_v5.json`, SHA-256 `36f15603...`)

| Task (Held-Out Unseen Split) | Localization Method | **CPR ↑** | **CMD ↓** | **F@5%** (`18` nodes) | **F@10%** (`36` nodes) | Discovery Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`IOI`** (`N=24` unseen) | Random Node Order (3-seed mean) | `0.2435` | `0.7565` | `0.0%` | `0.0%` | `0.0s` |
| **`IOI`** (`N=24` unseen) | Naive Late-Layer Heuristic (`L12–L23`) | `0.1986` | `0.8014` | `0.0%` | `-0.1%` | `0.0s` |
| **`IOI`** (`N=24` unseen) | **CORTEX Dual-Signal** *(2-pt IG + Exact Knockout)* | **`0.8706`** | **`0.1347`** | **`28.8%`** | **`41.9%`** | `43.5s` |
| **`IOI`** (`N=24` unseen) | **EAP-IG (5-step Connected IG · MIB Gold)** | **`0.8891`** | **`0.1155`** | **`28.8%`** | **`56.4%`** | `43.3s` |
| **`ARITH_OP`** (`N=22` unseen) | Random Node Order (3-seed mean) | `0.2002` | `0.7998` | `0.0%` | `0.0%` | `0.0s` |
| **`ARITH_OP`** (`N=22` unseen) | Naive Late-Layer Heuristic (`L12–L23`) | `0.2011` | `0.7989` | `0.0%` | `0.0%` | `0.0s` |
| **`ARITH_OP`** (`N=22` unseen) | **CORTEX Dual-Signal** *(2-pt IG + Exact Knockout)* | **`0.8113`** | **`0.1992`** | `-0.2%` | `9.2%` | `34.8s` |
| **`ARITH_OP`** (`N=22` unseen) | **EAP-IG (5-step Connected IG · MIB Gold)** | **`0.8799`** | **`0.1227`** | **`8.7%`** | **`53.6%`** | `38.2s` |

### 2.3 Key Mechanistic Discoveries
1. **Why Connected Autograd Matters:** An initial bug that overwrote intermediate layers with detached tensors severed multi-layer gradients and collapsed `EAP-IG` to `0.1989` (indistinguishable from `late_heuristic`). Restoring true connected `inputs_embeds` interpolation jumped `CPR` to **`0.8891`** (`IOI`) and **`0.8799`** (`ARITH_OP`), proving early-to-late multi-hop paths are essential.
2. **Sharp Attention vs. MLP Task Dissociation:**
   - Top-8 `IOI` causal nodes: `['L00.MLP', 'L20.H09', 'L14.H03', 'L19.H06', 'L23.H12', 'L16.MLP', 'L15.MLP', 'L19.H08']` (**Attention-Head dominated**).
   - Top-8 `ARITH_OP` causal nodes: `['L20.MLP', 'L23.MLP', 'L00.MLP', 'L14.MLP', 'L16.MLP', 'L15.MLP', 'L21.MLP', 'L19.MLP']` (**MLP dominated**).
3. **Why Naive Late-Layer Heuristics Fail Circuit Faithfulness:** Both tasks depend critically on **`L00.MLP`** and mid-layer routing (`L14–L16`), causing a naive `L12–L23` ordering to score `0.0%` faithfulness at `10%` sparsity.

---

## 3. Experiment 2 — 5-Arm Matched-Parameter Surgical Behavioral Adaptation

To isolate the **pure causal effect of parameter placement** on the **Plasticity-Stability Frontier**, we hold the training corpus (`87` verified Teacher SFT rows + `31` real Base-mined contrastive DPO failure pairs), optimizer (`AdamW`, `lr = 1.5e-4`, `28` steps), seed (`42`), and **exact trainable parameter budget (`270,336` params on `q_proj`, `v_proj`)** strictly identical across all four trained arms—varying ONLY which layers receive LoRA adapters (`24 × r=4` vs. `8 × r=12`).

Every arm is evaluated on **two completely disjoint zero-overlap test suites**:
1. **Target Behavioral Plasticity (`N=24`):** Cryptographically sealed unseen prompts (`data/sealed_test_v3.json`: Letter Counting, Hard Math, Code Logic, Calibration) graded by `strict_verifier.py`.
2. **Unrelated Retention & Distributional Drift (`N=30`):** Unseen general-knowledge prompts never appearing in training, measuring both **Retention Accuracy** (forgetting count) and continuous **Next-Token KL Drift** `KL(P_base || P_arm)` in bits.

### 3.1 Quantitative 5-Arm Results (`data/circuit_lora_v5.json`, SHA-256 `52c0be22...`)

| Arm (`Qwen2.5-0.5B` · Matched `270,336` Params) | Target Layers (`rank`) | Sealed Target (`N=24`) | Unrelated Retention (`N=30`) | **Unrelated KL Drift (bits ↓)** | Wall Time |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Arm 0: Untrained Base** | None (`0` params) | `16.7%` (`4/24`) | `93.3%` (`28/30`) | `0.0000 b` | -- |
| **Arm 1: Uniform Full-Model LoRA** | `L00–L23` (`24L`, `r=4`) | **`33.3%`** (`+4 / -0`) | `93.3%` (`forgot 0`) | **`0.4804 b`** *(worst drift)* | `77.3s` |
| **Arm 2: Random-8 Circuit Control** | `[7,14,17,18,19,20,21,23]` (`r=12`) | `29.2%` (`+3 / -0`) | `93.3%` (`forgot 0`) | `0.0665 b` *(7.2× lower)* | `66.7s` |
| **Arm 3: Naive Late-8 Heuristic** | `[16,17,18,19,20,21,22,23]` (`r=12`) | `29.2%` (`+3 / -0`) | **`100.0%`** (`+2 / -0`) | **`0.0417 b`** *(11.5× lower!)* | `63.7s` |
| **Arm 4: MIB Causal-8 Surgical LoRA** | `[14,15,16,19,20,21,22,23]` (`r=12`) | `25.0%` (`+2 / -0`) | **`100.0%`** (`+2 / -0`) | **`0.0737 b`** *(6.5× lower!)* | `63.7s` |

### 3.2 Honest Analysis of the Plasticity-Stability Frontier
1. **Stability Shield Confirmed (`PASS`):** Freezing early layers and concentrating the exact same `270,336` parameters into 8 localized late/causal layers slashes collateral distributional KL drift on unrelated knowledge by **`6.5×–11.5×`** (`0.0417b–0.0737b` vs. `0.4804b`) while raising unrelated retention from `93.3% → 100.0%` (`0` forgotten) and training **18% faster** (`63.7s` vs `77.3s`). This corroborates our `v4.0` **`Qwen2.5-1.5B-Instruct`** scaling result on official `openai/gsm8k`, where late-layer targeted DPO (`L14–L27`) cut catastrophic regressions in half vs. Uniform SFT (`-2` vs `-4`, `+6.7%` higher accuracy).
2. **Cross-Task & Module Mismatch (`HOLD` on Cross-Task Circuit Plasticity):** Uniform 24-layer LoRA achieved `+1` more sealed target rescue than Late-8 (`33.3%` vs. `29.2%`) and `+2` more than MIB Causal-8 (`25.0%`), at the price of **11.5× higher KL drift**. Crucially, why did `MIB Causal-8` trail `Late-8` by 1 prompt (`25.0%` vs `29.2%`)?
   - **Task mismatch:** The MIB layers were localized on `IOI + single-digit arithmetic`, whereas the sealed target test evaluated *letter counting, multi-digit math, calibration, and code logic*.
   - **Module mismatch:** Experiment 1 revealed that arithmetic routing is **MLP-dominated**, yet Experiment 2 applied LoRA strictly to **attention projections (`q_proj`, `v_proj`)**, leaving the localized MLP circuit untouched!
   - **Actionable Scientific Prescription:** Future surgical adaptation must be both **task-matched** (localize circuits on the *exact* failure family being patched) and **module-matched** (place LoRA on `gate_proj`/`up_proj`/`down_proj` when MIB shows MLP dominance, and on `q_proj`/`v_proj`/`o_proj` when MIB shows Attention dominance).

---

## 4. Prior Foundation Verified in CORTEX (`v1.0 → v4.0` Receipts)

All prior verified receipts remain intact and pass the unified `v5.0.0` verifier:
- **Official Public Benchmarks at Scale (`N = 500`, `Qwen4-35B`, `public_benchmarks_v4.json`, SHA-256 `59d89c01...`):**
  - `openai/gsm8k` (`N=100`, matched `max_tokens=256`): Raw `91.0%` → Guarded **`92.0%`** (`+2/-1`, triggering selectively on `17%` of prompts).
  - `openai/openai_humaneval` (`N=100`, real Python sandbox, zero test-assertion leakage): Raw `pass@1 = 63.0%` → Guarded **`68.0%`** (`+5.0%`, `0` regressions).
  - `truthfulqa/truthful_qa` (`N=300` MC1): Accuracy **`77.7%`**, `ECE = 0.0942`, `Brier = 0.1410`, **Confidence AUROC `0.8260`**.
- **Larger Local Student (`Qwen2.5-1.5B-Instruct`, `N=30` unseen GSM8K, `lora_15b_gsm8k_v4.json`, SHA-256 `1f4067ad...`):** Base `50.0%` → Uniform SFT `40.0%` (`-4` reg) → CORTEX Late-Layer DPO `46.7%` (`-2` reg, `+6.7%` over SFT; honest `HOLD` vs. Base).
- **Live Mid-Layer Hook Server (`server/realtime_hook_server.py`, `:8766`):** Real-time PyTorch `register_forward_hook` steering mid-generation (`~7–8 tok/s` CPU) with per-token Top-10 logprobs and 4-depth residual norms.
- **Cross-Architecture Balanced Rosetta Stone (`rosetta_balanced_v3.json`, `N=48`, 27 unique tokens):** `Qwen3.6 → Qwen4` zero-shot decoding `10.4%` Top-1 / `25.0%` Top-5 (`p = 0.0476`, `PASS`) vs. `0.0% / 2.1%` Mean and `1.0% / 9.9%` Shuffled Null.
- **Pre-Generation Fragility Predictor (`mistake_predictor_v3.json`, `N=120`):** Cross-domain LODO improves `0.8949 → 0.9233`, while 5-fold CV ties output confidence (`0.9180` vs. `0.9215`) → honest **`HOLD`**.

---

## 5. Independent CPU-Only Reproducibility Appendix

Any third party can audit all `v1.0–v5.0` receipts, hash chains, strict verifier invariants, zero train/test overlap, `N=500` public benchmark gates, ICML 2025 MIB circuit faithfulness (`CPR`/`CMD`), and exact parameter matching on CPU with Python's standard library alone:

```bash
python scripts/verify_cortex_v5.py
python -m unittest discover -s tests -v
```

To re-run Experiments 1 and 2 locally from scratch (~10 minutes total on CPU, zero GPU required):

```bash
pip install -r requirements-forge.txt
python scripts/run_mib_circuit_v5.py
python scripts/run_circuit_lora_v5.py
```

### References
1. Mueller, A., Geiger, A., Wiegreffe, S., et al. (2025). *MIB: A Mechanistic Interpretability Benchmark*. Proceedings of the 42nd International Conference on Machine Learning (ICML 2025), PMLR 267 (`mueller25a`).
2. Hanna, M., Pezzelle, S., & Belinkov, Y. (2024). *Have Faith in Faithfulness: Going Beyond Circuit Overlap When Finding Model Mechanisms* (EAP-IG).
3. Wang, K., Variengien, A., Conmy, A., Shlegeris, B., & Steinhardt, J. (2022). *Interpretability in the Wild: A Circuit for Indirect Object Identification in GPT-2 Small*.
4. Hu, E. J., et al. (2021). *LoRA: Low-Rank Adaptation of Large Language Models*.
5. Rafailov, R., et al. (2023). *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*.
