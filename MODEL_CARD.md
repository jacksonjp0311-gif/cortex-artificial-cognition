# CORTEX Model & Artifact Card (`v69.0.0`)

## Overview

**CORTEX: Artificial Cognition (`v69.0.0`, errata `v69.0.1`)** is an open-source platform built and run locally on a single consumer workstation (**ASUS ROG Flow Z13, 128 GB unified memory, AMD Radeon 8060S**). It combines three things:

- **Mechanistic interpretability tooling.**
- **Zero-download weight forensics.** `X-Ray v5.0/v6.0` handles Safetensors, 16 GGUF quant formats, and Hugging Face PEFT/LoRA adapters.
- **A tool-augmented "Neural CPU + Algebraic Coprocessor" architecture (`NCPU-1.0`).** Small learned routers read an LLM's frozen hidden states and dispatch structured sub-problems to exact symbolic solvers or a Python interpreter. Prompts that are not routed pass through to the unmodified host.

Paper IX reports that this tool-augmented setup on **Qwen4-35B-A3B (~3B active; 55.5B stored params incl. n-gram embeddings)** reached **70.44% on BBH-27**. It was evaluated on all 27 tasks, but only **13/27 are solver-covered**, and the comparison is against 57.26% for 0-shot direct answering and 63.70% for Think-256 at n=10/task. It is not a standard 3-shot CoT comparison. CRUXEval-O reaches **100% by construction**, because Organ 16 executes the code, and CRUXEval-I goes from **46% to 73% at pass@4 with execution feedback**. The offline CPU checks are **integrity checks of committed receipts (not re-execution)**. See [CLAIMS_AUDIT.md](CLAIMS_AUDIT.md) for the full errata.

Rather than training a proprietary monolithic foundation model from scratch, CORTEX audits frontier checkpoints (`0.13B` to `2.8T` parameters), plugs tiny architecture-independent geometric organs (`~172 KB–2 MB`) onto 100%-frozen LLMs via an `RMSNorm`-invariant Organ Bus ("Universal Neural PCIe": a per-host input socket, **retrained for each host**, feeding a shared frozen core), and writes every metric to SHA-256-hashed receipts whose **integrity** can be checked offline on CPU (`cortex verify`; this does not re-run experiments).

## Audited Base Models & Cognitive Organ Cartridges

| Model / Artifact | Architecture / Format | Parameters / Size | Role in CORTEX |
| :--- | :--- | :---: | :--- |
| `Qwen/Qwen2.5-7B-Instruct` | Qwen2 (`28L`, `d=3584`, BF16) | `7.62B` | Primary 100%-frozen neocortex host for `v35–v49` causal interventions, `v44B` Neutralizer, `v45K` Hybrid Brain, `v46` Non-Abelian $D_4$, `v48` Python 3-Organ Bus, and `v49` Wild Multi-Branch Code |
| `HuggingFaceTB/SmolLM2-1.7B-Instruct` | Llama (`24L`, `d=2048`, BF16) | `1.71B` | Cross-family `v47` Universal Neural PCIe transplant host (`100.0%` zero-shot `L=4,6,8`, `KL=0.000000 b`) & `v38–v40` scaling benchmark |
| `allenai/OLMo-2-0425-1B-Instruct` | OLMo-2 Post-Norm QK-Norm (`16L`, `d=2048`) | `1.48B` | Third independent family for `v47` Universal Neural PCIe transplant (`100.0%` zero-shot `L=4,6,8`, `KL=0.000005 b` = `326,822×` quieter than Adapter) |
| `Qwen/Qwen2.5-0.5B` & `1.5B-Instruct` (+ GGUF) | Qwen2 (Safetensors + 9 GGUF quant levels) | `0.5B / 1.5B` | Live `X-Ray v5.0` HTTP-Range quantization distortion ladder (`Q8_0` → `Q2_K`) & Cross-Format Safetensors↔GGUF audits |
| `state-spaces/mamba-130m-hf` | Pure-SSM Mamba (0 Attention) | `130M` | Non-Transformer control proving Spherical `RMSNorm` Damping (`r=0.9990`) & Spectral Sleep (`24`-skill) universality |
| `Qwen4-35B-A3B-Q4_K_M` & `Qwen3.6-35B-A3B-Q4_K_M` | Local Multi-Shard & Single-File GGUF (`40L` MoE) | Qwen4-35B-A3B: `~35B` total / `~3B` active (`55.5B` stored incl. `~20B` n-gram embeddings); `31.4 / 19.6 GB` | Local 35B blind steering crucible (`kupitzc/open-research-checks#1`) & live `X-Ray v5.0` GGUF multi-shard / 39.1 GB diff forensics |
| `deepseek-ai/DeepSeek-V4.1-Flash` (+ Blackfrost & 0xSero) | `48`-shard Safetensors (`BF16 / FP8 / MXFP4`) | `475 GiB` | Zero-download HTTP-Range X-Ray proving the `BF16 (0.4%) → FP8 (40.6%) → MXFP4 (65.9%)` Precision Quantization Tax Law |
| `OBLITERATUS/Kimi-K3.1-Pro-OBLITERATED` | `96`-shard Safetensors (`1.56 TB`) | `2.8T` MoE | Zero-GPU `X-Ray v4.0` surgery operator decode (`R²=0.99995`, `α̂=0.5755`, `46.93 MiB` patch) & Static Logit-Lens concept decoding |
| `cortex_lab/cortex_graft_o2.py` + `cortex_organ_zm.py` + `cortex_organ_affine.py` + `live_bus.py` | Frozen `43K` $D_4 / \mathbb{Z}_8$ & $\text{Aff}(1, \mathbb{R})$ Organs + Live `model.generate()` Bus | `172 KB` core / `~2–3.8 MB` full | Hot-pluggable zero-parser inference organs (`100%/100%/100%` Tri-Arch $\mathbb{Z}_8$ sweep, `16/16` bit-identical 24-tok chat, `94.4%` 0-human-label prose self-bootstrap, `98.6%` out-of-range $\text{Aff}(1, \mathbb{R})$ extrapolation) + `v44B` Adaptive Shield (`2.08 pp` gap) + Active `[CORTEX HALT]` Sentinel |
| `cortex_lab/xray_v6.py` | Pure-NumPy Exact QR-SVD PEFT/LoRA + Auto-Format Forensics | `0` GPU / `0` full DL | Auto-detects `PEFT_LORA / GGUF / SAFETENSORS` and computes exact `Delta W = (alpha/r) BA` singular spectra in `< 1 ms` (`90.55%` bandwidth saved on live HF LoRA) |

## Intended Use

- **Zero-Download Frontier, Quantized & PEFT/LoRA Forensics (`cortex xray`):** Auditing Safetensors (`BF16/FP16/FP8/MXFP4`), quantized GGUF (`16` GGML formats), AND Hugging Face PEFT/LoRA adapters (`--inspect-peft`, `--detect-format`) locally or over HTTP `Range` requests with zero GPU.
- **Modular Frozen-LLM Cognitive Engineering:** Composing reversible $D_4$, $\mathbb{Z}_8$, and $\text{Aff}(1, \mathbb{R})$ reasoning organs, adaptive anti-sycophancy shields, and active halt-on-contradiction sentinels inside real autoregressive `model.generate()` with `0.0` base weight mutation and `0.000000–0.000016 b` collateral KL (for routed-organ systems, near-zero chat KL largely follows from QUIET-slot passthrough by construction; see [CLAIMS_AUDIT.md](CLAIMS_AUDIT.md) `D-KL-ASSIGNED`).
- **CPU Receipt Integrity Checks:** Running `cortex verify` on any standard CPU machine re-hashes the committed SHA-256 receipts, compares their numbers to thresholds, and checks version synchronization and unit invariants offline. **It does not re-run any experiment.**

## Out-of-Scope Uses & Explicit Non-Claims

- **Not Consciousness or Sentience:** Spectral thin shells, Lie-group state updates, and geometric alarms measure mathematical properties of tensors—never subjective experience or biological brain mapping.
- **Not a Safety-Bypass Tool:** CORTEX X-Ray and Organ Bus modules are strictly designed for forensic auditing, factual reliability, anti-sycophancy shielding, and verifiable reasoning—never for removing safety alignment or eliciting harmful outputs. See [ETHICS_AND_DUAL_USE.md](ETHICS_AND_DUAL_USE.md).
- **Explicit Scientific Boundaries:**
  - `v45–v49` organs execute with **0% regex parsing at inference**, while socket training on short `L ≤ 3` examples uses step-level grounding (explicitly contrasted against outcome-only weak supervision in `v49`).
  - `X-Ray v4.0/v5.0` static weight MRI on `475 GiB–1.56 TB` models inspects static weight geometry and unembedding projections without executing live 2.8T behavioral forward passes.

## Known Limitations & Corrected Claims (Errata `v69.0.1`, 2026-12-21)

An independent audit found that several headline claims from `v53`–`v69` overstated what was measured. The logged numbers match the receipts, but the framing did not. The full table, with file and line evidence, is in [CLAIMS_AUDIT.md](CLAIMS_AUDIT.md).

| Original claim | Corrected statement |
| :--- | :--- |
| 130M Mamba 94.3% / 1.5B Qwen 97.0% on BBH "beating 55.5B Qwen4" (Paper VII) | **Tool-augmented:** on 4 algorithmic BBH tasks, routing to task-specific exact solvers reaches 94–97% against the host's 0-shot direct-answer baseline. This does not measure general reasoning and was not compared to standard CoT. With 256 thinking tokens the host beat CORTEX on `tracking_7` (90% vs 53.2%). |
| "Complete ALL 27/27 BBH" (Paper VIII) | **Evaluated on all 27 tasks; solver-covered on 13.** The other 14 fall back to the host. The 55B runs use n=50/task and the Think baseline uses n=10/task. |
| 55.5B BBH-27 70.44% zero-CoT vs 63.70% Think-256 (Paper IX) | Tool-augmented (13 solver-covered subtasks behind an MLP router), compared with a weak zero-CoT baseline and a small-n Think baseline. |
| BBH-27 79.70% on the 15-slot bus (Paper XI) | **Missed its preregistered ≥83% target (proof 6a FAILED).** |
| HumanEval-164 93.90% (Paper XI) | **93.9% with hidden-test oracle selection and feedback.** Not pass@1, and not comparable to the leaderboard. |
| CRUXEval-O 100% / CRUXEval-I 46%→73% | **100% by construction**, because the code is executed by an interpreter. CRUXEval-I is **pass@4 with execution feedback**. |
| "0.000000 b chat KL" | 32/32 chat prompts were routed to passthrough (QUIET). KL was **not independently measured in v66c** (the value was assigned). Elsewhere it is ≈0 by construction. |
| Qwen4-35B-A3B-CORTEX "zero-regression surgery, dPPL +0.0000" (v53) | **Minimal 12-row lm_head edit.** WikiText PPL is unchanged, as expected. Small regressions: TruthfulQA −3 pp (preregistered P3 failed) and code −1.67 pp; chat was 11/12 exact. |
| "55.5B" | **Qwen4-35B-A3B (~3B active; 55.5B stored params incl. n-gram embeddings).** |
| Organ 18 "Self-Awareness" (Paper XII) | **Calibrated abstention gate.** AUROC went 0.8925→0.9006 (n=455). The 100% abstention is on 120 synthetic items from 3 self-made categories, with 24% false abstention. |
| OBP mesh "10/10 Byzantine attacks blocked" | **10/10 synthetic protocol-level attacks rejected (unit-test scale).** |
| "101/101 / 103/103 CPU checks, SHA-256 verified" | **Integrity checks of committed receipts (not re-execution).** |
| "Pre-registered" predictions (v63/v64, SymbioteAI v2) | Predictions were recorded **in the same commit as the results** and are not independently time-stamped. |

**What stands:** official-format BBH data (250 items/task), genuinely frozen base weights (checksum-asserted), logged numbers that match the receipts, the X-Ray forensics tooling, and the cartridge / K-FAC / SAE / TraceLab ML work.

**Reproducibility:** The Qwen4-based experiments load local-only models (`~/.gemini/antigravity/scratch/qwen4-cortex-v1`, `~/PEGASUS/models`) and gitignored `models_forged/` checkpoints, so they cannot be reproduced from this repository alone. The public 130M–7B host experiments use Hugging Face checkpoints.
