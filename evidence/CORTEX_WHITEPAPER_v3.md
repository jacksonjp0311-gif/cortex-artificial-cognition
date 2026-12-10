# CORTEX — Artificial Cognition `v3.0.0`
## Technical White Paper: A Local Closed-Loop Neural Observatory, Perturbation Engine & Teacher-Student Training Forge

**Author:** James Jackson  
**Hardware:** ASUS ROG Flow Z13 (128 GB Unified Memory)  
**Target Models:** `Qwen4-35B-A3B-Q4_K_M` (40 layers, `[4, 2048]` wide residual), `Qwen3.6-35B-A3B-Q4_K_M` (`[1, 2048]`), `Qwen/Qwen2.5-0.5B-Instruct` (24 layers, PyTorch + PEFT LoRA)  
**Repository:** https://github.com/jacksonjp0311-gif/cortex-artificial-cognition

---

## Abstract
CORTEX is an open-source, locally executed mechanistic interpretability and closed-loop training workstation. Every displayed measurement traces back to SHA-256-verified `.npy` activation captures, live probability streams with strict missing-data locks (`prob_available: false` rather than fabricated `100%` confidence), and contradiction-proof deterministic verifiers. Across `v0.1 → v3.0`, CORTEX establishes four reproducible empirical results on local commodity hardware:
1. **Observational vs. Causal 4-Channel Dissociation (`Qwen4-35B`, `N=120`):** Linear probe dominance (`C2 = 97.5%` at `L25`) does not imply readout causal dominance (`C2` knockout flips only `3.3%` of Top-1 predictions, whereas `C1` flips `20.0%` and `C0` induces `+5.90 bits` of entropy).
2. **Emergent Architecture Landmarks:** A `12.9×` Expansion-Compression Hourglass peaking at `L21` (`PR = 50.66`), a maximal residual reorganization spike at `L22` (`delta = 0.9136`), a `-8.21 bit` KL Crystallization Cliff across `L35 → L37`, and dynamic `C1` arithmetic energy surges (`138.6 → 179.8` at `" ="`) in 4D Spatiotemporal Thought-Cinema.
3. **Closed-Loop Self-Healing Inference & Teacher-Student Distillation:** Verifier-gated KV-cached counterfactual repair rescues `100%` of letter-counting failures with zero regressions (`83.3% → 96.7%` on `N=30` strict verification) and automatically harvests contrastive DPO pairs to fine-tune real open-weights PyTorch LoRA adapters locally.
4. **Honest Scientific Controls:** Shuffled-label nulls, mean-vector baselines, matched compute budgets, matched parameter budgets (`270,336` trainable LoRA params), and cryptographically sealed zero-overlap held-out test splits guard every claim.

---

## 1. Epistemic Integrity & Measurement Architecture
- **No Biological / Mind-Reading Claims:** The integrated 3D anatomical atlas (`atlas.html`) is strictly labeled as an **unmapped educational reference** (Z-Anatomy / BodyParts3D, CC BY-SA 4.0).
- **Missing-Probability Lock:** When an upstream provider omits token logprobs, CORTEX emits `prob_available: false`, `token_id: null`, and `null` metrics (`N/A` in the UI)—never synthetic `prob = 1.0` or `entropy = 0.0`.
- **Contradiction-Proof Verification (`server/strict_verifier.py`):** Evaluates letter counting, multi-digit arithmetic, Python expressions, and epistemic calibration with word-boundary, negation-aware, and contradiction-detecting logic.

## 2. Independent Reproducibility
Any third party can verify all published receipts, hash chains, measurement-integrity invariants, and zero train/sealed-test leakage on CPU with Python's standard library alone:

```bash
python scripts/verify_cortex_v3.py
python -m unittest discover -s tests -v
```

*(Exact v3.0 sealed held-out LoRA, matched-compute, pre-generation fragility predictor, and balanced Rosetta Stone receipts are stored in `data/lora_sealed_v3.json`, `data/matched_compute_v3.json`, `data/mistake_predictor_v3.json`, and `data/rosetta_balanced_v3.json`.)*
