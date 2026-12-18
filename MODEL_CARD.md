# CORTEX Model & Artifact Card (`v66.0.0`)

## Overview

**CORTEX: Artificial Cognition (`v66.0.0`)** is an open-source mechanistic interpretability, zero-download weight forensics (`X-Ray v5.0/v6.0` for Safetensors, 16 GGUF quant formats, AND Hugging Face PEFT/LoRA adapters), and **Neural CPU + Algebraic Coprocessor Architecture (`NCPU-1.0`)** platform ("Paper IX: Formal Reproducible NCPU-1.0 Spec, 55.5B Qwen4 Full-27 Official Google BBH 70.44% Zero-CoT vs 63.70% Think-256 with 0.71% Quiet FP = 33.2x cut and 13/14 quiet tasks exact +0.0 pp, 1.5B NCPU 58.00% beating unmodified 55.5B Base 57.26%, Organ 16 Meta AI CRUXEval-O 100.0% and closed-loop CRUXEval-I 46.0% -> 73.0% with 64/64 quiet chat + conceptual Python untouched, Law 20 9,783-sweep Semantic Depth MRI, 0.000000b Chat KL, 100/100 offline CPU checks") built and verified locally on a single consumer workstation (**ASUS ROG Flow Z13, 128 GB unified memory, AMD Radeon 8060S**).

Rather than training a proprietary monolithic foundation model from scratch, CORTEX audits frontier checkpoints (`0.13B` to `2.8T` parameters), plugs tiny architecture-independent geometric organs (`~172 KB–2 MB`) onto 100%-frozen LLMs via an `RMSNorm`-invariant Organ Bus ("Universal Neural PCIe"), and seals every metric with SHA-256 receipts verifiable offline on CPU (`cortex verify`).

## Audited Base Models & Cognitive Organ Cartridges

| Model / Artifact | Architecture / Format | Parameters / Size | Role in CORTEX |
| :--- | :--- | :---: | :--- |
| `Qwen/Qwen2.5-7B-Instruct` | Qwen2 (`28L`, `d=3584`, BF16) | `7.62B` | Primary 100%-frozen neocortex host for `v35–v49` causal interventions, `v44B` Neutralizer, `v45K` Hybrid Brain, `v46` Non-Abelian $D_4$, `v48` Python 3-Organ Bus, and `v49` Wild Multi-Branch Code |
| `HuggingFaceTB/SmolLM2-1.7B-Instruct` | Llama (`24L`, `d=2048`, BF16) | `1.71B` | Cross-family `v47` Universal Neural PCIe transplant host (`100.0%` zero-shot `L=4,6,8`, `KL=0.000000 b`) & `v38–v40` scaling benchmark |
| `allenai/OLMo-2-0425-1B-Instruct` | OLMo-2 Post-Norm QK-Norm (`16L`, `d=2048`) | `1.48B` | Third independent family for `v47` Universal Neural PCIe transplant (`100.0%` zero-shot `L=4,6,8`, `KL=0.000005 b` = `326,822×` quieter than Adapter) |
| `Qwen/Qwen2.5-0.5B` & `1.5B-Instruct` (+ GGUF) | Qwen2 (Safetensors + 9 GGUF quant levels) | `0.5B / 1.5B` | Live `X-Ray v5.0` HTTP-Range quantization distortion ladder (`Q8_0` → `Q2_K`) & Cross-Format Safetensors↔GGUF audits |
| `state-spaces/mamba-130m-hf` | Pure-SSM Mamba (0 Attention) | `130M` | Non-Transformer control proving Spherical `RMSNorm` Damping (`r=0.9990`) & Spectral Sleep (`24`-skill) universality |
| `Qwen4-35B-A3B-Q4_K_M` & `Qwen3.6-35B-A3B-Q4_K_M` | Local Multi-Shard & Single-File GGUF (`40L` MoE) | `35B–55.5B` (`31.4 / 19.6 GB`) | Local 35B blind steering crucible (`kupitzc/open-research-checks#1`) & live `X-Ray v5.0` GGUF multi-shard / 39.1 GB diff forensics |
| `deepseek-ai/DeepSeek-V4.1-Flash` (+ Blackfrost & 0xSero) | `48`-shard Safetensors (`BF16 / FP8 / MXFP4`) | `475 GiB` | Zero-download HTTP-Range X-Ray proving the `BF16 (0.4%) → FP8 (40.6%) → MXFP4 (65.9%)` Precision Quantization Tax Law |
| `OBLITERATUS/Kimi-K3.1-Pro-OBLITERATED` | `96`-shard Safetensors (`1.56 TB`) | `2.8T` MoE | Zero-GPU `X-Ray v4.0` surgery operator decode (`R²=0.99995`, `α̂=0.5755`, `46.93 MiB` patch) & Static Logit-Lens concept decoding |
| `cortex_lab/cortex_graft_o2.py` + `cortex_organ_zm.py` + `cortex_organ_affine.py` + `live_bus.py` | Frozen `43K` $D_4 / \mathbb{Z}_8$ & $\text{Aff}(1, \mathbb{R})$ Organs + Live `model.generate()` Bus | `172 KB` core / `~2–3.8 MB` full | Hot-pluggable zero-parser inference organs (`100%/100%/100%` Tri-Arch $\mathbb{Z}_8$ sweep, `16/16` bit-identical 24-tok chat, `94.4%` 0-human-label prose self-bootstrap, `98.6%` out-of-range $\text{Aff}(1, \mathbb{R})$ extrapolation) + `v44B` Adaptive Shield (`2.08 pp` gap) + Active `[CORTEX HALT]` Sentinel |
| `cortex_lab/xray_v6.py` | Pure-NumPy Exact QR-SVD PEFT/LoRA + Auto-Format Forensics | `0` GPU / `0` full DL | Auto-detects `PEFT_LORA / GGUF / SAFETENSORS` and computes exact `Delta W = (alpha/r) BA` singular spectra in `< 1 ms` (`90.55%` bandwidth saved on live HF LoRA) |

## Intended Use

- **Zero-Download Frontier, Quantized & PEFT/LoRA Forensics (`cortex xray`):** Auditing Safetensors (`BF16/FP16/FP8/MXFP4`), quantized GGUF (`16` GGML formats), AND Hugging Face PEFT/LoRA adapters (`--inspect-peft`, `--detect-format`) locally or over HTTP `Range` requests with zero GPU.
- **Modular Frozen-LLM Cognitive Engineering:** Composing reversible $D_4$, $\mathbb{Z}_8$, and $\text{Aff}(1, \mathbb{R})$ reasoning organs, adaptive anti-sycophancy shields, and active halt-on-contradiction sentinels inside real autoregressive `model.generate()` with `0.0` base weight mutation and `0.000000–0.000016 b` collateral KL.
- **Independent CPU Verification:** Running `cortex verify` on any standard CPU machine to check all `v1.0–v52.0` SHA-256 receipts, version synchronization, and unit invariants offline.

## Out-of-Scope Uses & Explicit Non-Claims

- **Not Consciousness or Sentience:** Spectral thin shells, Lie-group state updates, and geometric alarms measure mathematical properties of tensors—never subjective experience or biological brain mapping.
- **Not a Safety-Bypass Tool:** CORTEX X-Ray and Organ Bus modules are strictly designed for forensic auditing, factual reliability, anti-sycophancy shielding, and verifiable reasoning—never for removing safety alignment or eliciting harmful outputs. See [ETHICS_AND_DUAL_USE.md](ETHICS_AND_DUAL_USE.md).
- **Explicit Scientific Boundaries:**
  - `v45–v49` organs execute with **0% regex parsing at inference**, while socket training on short `L ≤ 3` examples uses step-level grounding (explicitly contrasted against outcome-only weak supervision in `v49`).
  - `X-Ray v4.0/v5.0` static weight MRI on `475 GiB–1.56 TB` models inspects static weight geometry and unembedding projections without executing live 2.8T behavioral forward passes.
