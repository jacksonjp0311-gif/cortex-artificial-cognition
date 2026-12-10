# CORTEX Model & Artifact Card (`v10.0.0`)

## Overview

**CORTEX — Artificial Cognition** is an open-source mechanistic interpretability, verification, and surgical weight-space engineering platform built and validated locally on a single consumer workstation (**ASUS ROG Flow Z13, 128 GB unified memory**).

Rather than training a proprietary foundation model from scratch, CORTEX audits, aligns, and surgically composes open-weight transformers with cryptographic SHA-256 provenance and zero-overhead weight folding.

## Audited Base Models & Adapters

| Model / Artifact | Architecture | Parameters | Role in CORTEX |
| :--- | :--- | :---: | :--- |
| `Qwen/Qwen2.5-0.5B-Instruct` | Qwen2 (24L, `d=896`) | 494M | Primary MIB circuit lab, `104`-scalar `±α` Weight-Space Attention, 2D Forgetting Phase Diagram, Plato's Key target |
| `Qwen/Qwen2.5-1.5B-Instruct` | Qwen2 (28L, `d=1536`) | 1.54B | Same-family Plato's Key donor, LRCP Nullspace Projection + `±α` GSM8K-100 scaling |
| `HuggingFaceTB/SmolLM2-1.7B-Instruct` | Llama (24L, `d=2048`, GPT-2 BPE) | 1.71B | True cross-family, cross-tokenizer Plato's Key Dark Memory donor |
| `Qwen4-35B-A3B-Q4_K_M` (local GGUF) | Qwen MoE (`40L`) | 35B (3B active) | `N=500` official public benchmark host (GSM8K, HumanEval, TruthfulQA MC1) & Cinema capture |
| `data/forge_models/v6_donors/*` | LoRA `r=8` Attn+MLP | 4 donors | Saved specialist adapters (`letter_count`, `hard_math`, `calibration`, `code_logic`) for live `±α` mixing & zero-cost folding |
| `data/platos_key_smollm2_to_qwen05b.npy` | `896-d` unit vector | 896 floats | Cross-family rotated calibration vector (`SmolLM2-1.7B → Qwen2.5-0.5B`, `p = 0.0100`) |

## Intended Use

- **Mechanistic Research:** Reproducing ICML 2025 MIB causal circuit discovery (`EAP-IG`), 2D catastrophic forgetting phase transitions, LRCP nullspace gradient projection, and cross-family Procrustes latent translation.
- **Reliable Local AI Engineering:** Verifier-gated self-healing inference and zero-cost `±α` adapter composition without datacenter GPUs.
- **Independent Auditing:** Running `cortex verify` on any CPU-only machine to independently check SHA-256 receipts, null controls, and `PASS / HOLD` boundaries.

## Out-of-Scope Uses & Explicit Non-Claims

- **Not Consciousness or Sentience:** Lock-in metrics, activation heatmaps, and cross-family Procrustes alignments measure statistical and geometric properties of neural tensors—never subjective experience or biological brain mapping.
- **Not a Safety-Bypass Tool:** CORTEX steering hooks and weight-space mixing are strictly intended for factual calibration, mathematical reasoning, and forgetting mitigation—never for removing safety alignment or eliciting harmful outputs. See [ETHICS_AND_DUAL_USE.md](ETHICS_AND_DUAL_USE.md).
- **Known Limitations:** Small local models (`0.5B–1.5B`) remain bounded by their pretrained capacity; cross-family Dark Memory recovery requires factual knowledge to already reside in the donor model and linear subspace overlap with the target.
