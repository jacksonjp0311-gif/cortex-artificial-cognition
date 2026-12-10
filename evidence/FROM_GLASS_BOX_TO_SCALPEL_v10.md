# From Glass Box to Scalpel (`v10.0.0`)
### Causal Circuit Localization, Quantitative Forgetting Phase Transitions, Subspace-Projected Weight-Space Attention & Cross-Family Latent Transfer on Consumer Hardware

**Author:** James Jackson · **Platform:** CORTEX Open Laboratory (`v10.0.0`) · **Hardware:** ASUS ROG Flow Z13 (128 GB Unified Memory)  
**arXiv LaTeX Preprint:** [paper/cortex_glass_box_to_scalpel.tex](../paper/cortex_glass_box_to_scalpel.tex) · **CLI SDK:** `pip install -e . && cortex verify`

---

## Executive Scorecard (`v1.0.0 → v10.0.0`)

| Release | Campaign | Headline Verified Metric | Null Control / Comparison | Verdict |
| :--- | :--- | :--- | :--- | :---: |
| **`v4.0`** | Official `N=500` Public Benchmarks (`Qwen4-35B`) | `GSM8K 91%→92%` · `HumanEval 63%→68%` (`0` reg) · `TQA AUROC 0.8260` | Matched `256` tokens, real Python sandbox | **`PASS`** |
| **`v5.0`** | ICML 2025 MIB Causal Circuits (`Qwen2.5-0.5B`) | `EAP-IG`: `IOI CPR 0.8891` (Attn) · `ARITH_OP CPR 0.8799` (MLP) | Random `0.20–0.24` · Late Heuristic `0.20` | **`PASS`** |
| **`v6.0`** | Circuit-Scoped `±α` Weight-Space Attention | `104` scalars (`2,600×` < LoRA): `16.7%→37.5%` (`+5/-0`), Hard Math `0%→50%`, `KL 0.4378b` | Naive Soup `KL 7.1383b` (`16.3×` worse) · Fold diff `3.29e-5` | **`PASS`** |
| **`v7.0`** | `N=300` *Plato's Key* & Subtractive Pareto | `CV5 cos 0.9428`, zero-shot `cos +0.2387` (`p=0.005`) · `−α` gates `4→7→9` as KL drops | Beat Shuffled (`-1.22%`) & Random (`-0.61%`) | **`PASS`** |
| **`v8.0`** | Dark Memory & Cross-Family Neuralese | Same-family `45.0%` (`5.5×` prob) · **Cross-family Llama `SmolLM2`→`Qwen2.5` `64.3%` (`18/28`, `8.2×` prob!)** | Shuffled `3.6% (-2.35%)` · Random `10.7% (+0.18%)` | **`PASS`** |
| **`v9.0`** | 2D Catastrophic Forgetting Phase Diagram | Real task LoRA ΔW causes up to **`211.5×` more KL drift** than matched-norm random noise (Fisher `β = 1.87`); **Mid-MLP (`L08–L15`)** is the sharpest factual bottleneck (`r=2.48`); **Late-Attn** is `3.2×` safer | `96` perturbation points (`3` bands × `2` modules × `2` directions × `8` radii) | **`EMERGENT LAW`** *(Honest `HOLD` on naive monotonic MLP)* |
| **`v9.0`** | LRCP Nullspace Projection (`1.5B` GSM8K-100) | **`4.93×` lower KL drift** (`0.01642b → 0.00333b`, leak `< 10⁻⁷`) & **`+5.0%` GSM8K-100 vs Unprojected** (`43.0% → 48.0%`, beating `47.0%` Base); Folded `168`-scalar mix lifts Retention `90.0% → 93.3%` (`prob diff 0.00053`) | Exact matched `2.90M` params & `‖ΔW‖_F = 1.38` | **`KL SHIELD PASS` · `CoT VAR HOLD`** |
| **`v10.0`** | Open Standard, Pip SDK & arXiv Preprint | Installable `cortex-lab` CLI (`cortex info / verify / mib / mix / serve`), `paper/cortex_glass_box_to_scalpel.tex`, GitHub Actions CPU CI, `CONTRIBUTING.md`, `MODEL_CARD.md`, `ETHICS_AND_DUAL_USE.md` | Automated CPU-only verifier + unit tests | **`SHIPPED`** |

---

## Five Emergent Mechanistic Laws Discovered by the Data

1. **Task-Module Functional Partitioning (`v5.0 → v9.0`):** Syntactic routing (`IOI`) is Attention-head dominated, whereas arithmetic and multi-step math (`ARITH_OP`, Hard Math, `GSM8K`) are MLP-dominated—spontaneously inducing `2.1×` higher MLP gates on `Qwen2.5-0.5B` (`v6.0`) and `1.62×` higher MLP gates on `Qwen2.5-1.5B` (`v9.0`).
2. **Structured Subspace Amplification (`211.5×`, `v9.0`):** Gradient-trained LoRA updates are not generic norm perturbations; they align directly with the active factual residual manifold, causing **`68.6×–211.5×` more unrelated KL forgetting** in MLPs than matched-norm isotropic noise and following Fisher quadratic scaling (`β ≈ 1.87`).
3. **The Mid-MLP Factual Bottleneck (`v9.0`):** Forgetting fragility is *non-monotonic* in MLPs: `Mid-MLP (L08–L15)` collapses nearly `2×` earlier (`r = 2.48`) than both `Early-MLP` (`4.37`) and `Late-MLP` (`4.63`), matching ROME/MEMIT factual key-value localization, while `Late-Attn (L16–L23)` is `3.21×` more resistant to `50%` retention collapse than `Early-Attn`.
4. **LRCP Nullspace Closure & Two Separate Failure Modes (`v9.0`):** Projecting `lora_A` orthogonal to the top `32–48` factual-recall input directions eliminates cross-domain forgetting (`4.93×` lower KL, `leak < 10⁻⁷`, preserved under `±α` linear composition!), exposing a clean separation between **cross-domain knowledge forgetting** (solved in weight space by LRCP) and **within-domain greedy CoT trajectory variance** (`+16/-15`, solved at inference by verifier-gated self-healing).
5. **Architecture- & Tokenizer-Independent "Neuralese" (`v8.0`):** Linear Orthogonal Procrustes bridges completely different model families (`SmolLM2-1.7B` Llama `2048-d` GPT-2 BPE → `Qwen2.5-0.5B` Qwen2 `896-d` Qwen BPE) to unlock **`64.3%` (`18/28`)** of Dark Memories (`8.2×` prob lift) with zero retraining.
