<p align="center">
  <img src="assets/cortex-hero.png" alt="CORTEX — Artificial Cognition Hero Banner" width="100%" />
</p>

<h1 align="center">CORTEX — Artificial Cognition</h1>

<p align="center">
  <strong>Local 3D Mechanistic Interpretability Workbench &amp; Interactive AI Harness</strong><br/>
  Inspect real 40-layer internal computation, exact GGUF Logit Lens emergence, causal 4-channel ablations, and live token-by-token entropy on local 35B-parameter models.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/version-v0.3.0-2ecae8?style=for-the-badge" alt="Version v0.3.0" />
  <img src="https://img.shields.io/badge/Capture-PASS-3cd48a?style=for-the-badge" alt="Capture PASS" />
  <img src="https://img.shields.io/badge/Visualization-PASS-3cd48a?style=for-the-badge" alt="Visualization PASS" />
  <img src="https://img.shields.io/badge/Alignment%20%26%20Causal-PASS-3cd48a?style=for-the-badge" alt="Alignment PASS" />
  <img src="https://img.shields.io/badge/License-MIT%20%2F%20CC--BY--SA%204.0-d96b27?style=for-the-badge" alt="License" />
</p>

---

> **Epistemic Integrity &amp; Non-Claim Charter**  
> Every measurement in CORTEX is SHA-256-verified against real local `Qwen4-35B-A3B-Q4_K_M` / `Qwen3.6-35B-A3B-Q4_K_M` `float32` residual tensors and live `llama-server` probability distributions. The integrated 3D human anatomical atlas is strictly an **unmapped educational reference** (Z-Anatomy / BodyParts3D). **No mind reading, consciousness, subjective thought, medical inference, or biological-to-layer mapping is claimed.**

---

## Live Workbench Showcase

<p align="center">
  <img src="assets/cortex-dashboard-preview.png" alt="CORTEX Live Command Dashboard" width="96%" />
</p>

### What Makes CORTEX Different
- **Zero-Scroll, Human-First AI Harness:** Spacious 2-zone viewport-locked workspace combining a multi-provider chat harness (**Local Qwen4** with real top-10 logprobs + **BYOK** for OpenAI-Compatible, Google Gemini, and Anthropic Claude) with a full-height 3D visual stage.
- **1-Click Live 40-Layer Capture (`Capture 40L`):** Type any custom prompt, run Aperture offline capture directly from the harness, and hot-load its real 40-layer `[4, 2048]` activation tensor &amp; 40×64 RMS heatmap straight into the 3D lattice.
- **Exact GGUF Logit Lens (`L00 → L39`):** Scrub the layer slider to watch Qwen4's actual top predicted next tokens and KL-divergence to `L39` emerge layer by layer — computed directly through `qwen4exp.cpp`'s `build_hc_mix()` and `Q8_0 output.weight`.
- **Real-Time SSE Streaming &amp; 60fps Oscilloscope:** Streams tokens live while plotting Shannon Entropy (cyan), Surprisal (orange), and Top-1/Top-2 Confidence Margin (green), firing entropy-colored photonic wave packets across the 3D lattice.
- **On-Demand Deep Telemetry Drawer (`Inspector ▸`):** Keeps the main screen calm while offering 1-click access to all 20 recorded runs, Top-10 probability bars, 40×64 activation heatmaps, 4-channel breakdowns, and full per-file SHA-256 receipts.

---

## Verified Scientific Findings (`Qwen4-35B-A3B`, `N=120`, 4,800 Tensors)

All experiments ran locally on an **ASUS ROG Flow Z13 (128 GB unified memory)** with **zero second model reload** during live serving and **3/3 exact SHA-256 output parity** between unmodified and telemetry-captured inference.

### 1. Observational vs. Causal 4-Channel Dissociation (`[4, 2048]` Wide Residual)
Probing all 4 residual channels (`C0–C3`) across 120 stratified 6-domain prompts (`arithmetic`, `symbolic_code`, `factual`, `syntactic`, `creative`, `calibration`; chance = `16.7%`) and then running an **exact causal knockout** of each channel directly before Qwen4's `build_hc_mix()` + `output.weight` readout head revealed a striking dissociation:

| Channel | L00 6-Way Probe | Peak 6-Way Probe | Causal Top-1 Flip Rate (`N=120`) | Causal Mean KL (bits) | Causal Δ Entropy (bits) | Observed Role |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`C0`** | 43.3% | 96.7% (`L10–L15`) | 9.2% (`11/120`) | **1.156 b** *(highest)* | **+5.899 b** *(highest)* | Primary distributional confidence stabilizer |
| **`C1`** | 50.0% | 96.7% (`L20`) | **20.0%** (`24/120`, *highest*) | 0.711 b | +3.316 b | Dominant L2 magnitude carrier &amp; Top-1 decision driver |
| **`C2`** | 43.3% | **97.5%** (`L25`, *highest*) | **3.3%** (`4/120`, *lowest*) | **0.132 b** *(lowest)* | +1.091 b | Cleanest linear domain representation, minimal readout perturbation |
| **`C3`** | **77.5%** *(L00 lead)* | 93.3% (`L20–L35`) | 6.7% (`8/120`) | 0.418 b | +2.812 b | Primary lexical/input-domain entry stream at `L00` |

> **Key Takeaway:** High linear probe accuracy (`C2 = 97.5%` at `L25`) does **not** imply causal dominance at the output head (`C2` ablation flips only `3.3%` of Top-1 predictions, whereas `C1` flips `20.0%` and `C0` increases entropy by `+5.90 bits`).

### 2. Anisotropy-Deflated Alignment &amp; Cross-Model Convergence
- **Deep-Layer Anisotropy Control (`N=500` permutations):** Deflating the top-3 principal anisotropy directions confirms significant cross-layer geometric alignment across all tested pairs (`L0→L1 = 0.9875`, `L20→L39 = 0.7880`, `L0→L39 = 0.2601`; all `p = 0.0020`).
- **Cross-Architecture Convergence (`Qwen4 [4×2048]` ↔ `Qwen3.6 [1×2048]`):** Shared depths align strongly above shuffled chance (`L0: 0.9551`, `L20: 0.9235`, `L39: 0.8555`; all `p = 0.0050`).
- **Exact GGUF Logit Lens Verification:** Reproducing `build_hc_mix()` + `Q8_0 output.weight` in pure NumPy matches live Vulkan `llama-server` `L39` Top-1 probabilities within ~1% (`p01: 0.6312 vs 0.6362`, `p03: 0.9478 vs 0.9290`).

---

## System Architecture

```mermaid
flowchart LR
  subgraph Local["Local Workstation (ASUS ROG Flow Z13 · 128 GB)"]
    AP["Aperture Verified Captures\n4,800 N=120 + 800 N=20 Qwen4 .npy\n60 Qwen3.6 .npy"]
    GGUF["Local Qwen4 GGUF Shard 3\noutput_hc_{norm,down,up} + Q8_0 output.weight"]
    LS["Running llama-server (b12977)\n127.0.0.1:8082 (Preserved)"]
    PIPE["Python Probing &amp; Causal Suite\nWhitened CKA · 4-Ch Audit · Logit Lens · Ablation · SAE"]
    SRV["server/cortex_server.py (:8765)\nSSE Stream · Live 40L Capture · BYOK · Ledger API"]
    UI["CORTEX v0.3.0 UI (index.html)\nHarness · Dual 3D Stage · Oscilloscope · Probing Lab"]
  end

  AP --> PIPE --> SRV
  GGUF -. "Read-only" .-> PIPE
  LS <--> SRV
  AP -. "1-Click Live 40L" .-> SRV
  SRV --> UI
```

---

## One-Click Quick Start (Windows)

Double-click or run from PowerShell:

```powershell
.\Install-Cortex-AC.cmd
```

This one-click installer creates both **Desktop** and **Start Menu** shortcuts (`CORTEX — Artificial Cognition.lnk`) with the custom [assets/cortex-icon.ico](assets/cortex-icon.ico) emblem and launches the workbench at `http://127.0.0.1:8765/index.html`.

To launch directly without reinstalling shortcuts:

```powershell
.\Launch-Cortex-AC.cmd
```

### Reproduce Experiments &amp; Run Tests

```powershell
# Run automated telemetry, parity, ledger, probing & API test suite
python -m unittest discover -s tests -v

# Recompute N=120 probing, 4-channel audit & Top-K SAE pilot
python scripts/build_probing_v020.py

# Recompute exact GGUF Logit Lens & Causal 4-Channel Ablation
python scripts/build_logit_lens_and_ablation.py
```

---

## Repository Structure

```text
index.html                                Zero-scroll 2-zone CORTEX Harness &amp; Probing Lab UI
atlas.html                                Preserved standalone anatomical atlas (educational ref)
css/cortex-ac.css                         Obsidian / cyan / orange human-first HUD stylesheet
js/cortex-ac.js                           3D Qwen4 lattice, SSE stream, oscilloscope, Logit Lens &amp; Lab
js/cortex-brain-panel.js                  Integrated 563-mesh 3D brain hologram &amp; shader presets
server/cortex_server.py                   Local stdlib API server (SSE, BYOK, 1-click 40L capture)
scripts/build_telemetry_and_alignment.py  Phase 1 capture/parity + Phase 3 N=20 alignment
scripts/generate_n120_prompts.py          Stratified N=120 6-domain benign prompt generator
scripts/build_probing_v020.py             N=120 whitened CKA, PR, 4-channel audit &amp; Top-K SAE
scripts/build_logit_lens_and_ablation.py  Exact Qwen4 GGUF Logit Lens &amp; Causal 4-Channel Ablation
data/                                     Verified telemetry, alignment, probing &amp; ablation JSONs
evidence/                                 Hash-chained evidence_ledger.json &amp; QUALIFICATION_REPORT.md
assets/                                   cortex-hero.png, cortex-icon.png, cortex-icon.ico, preview
tests/test_cortex_pipeline.py             Automated qualification &amp; API regression suite
Install-Cortex-AC.cmd / .ps1              One-click Windows installer (Desktop + Start Menu icons)
Launch-Cortex-AC.cmd / .ps1               Smart local server &amp; browser launcher
```

---

## Canonical References

- Original UI Foundation: https://github.com/jacksonjp0311-gif/cortex-neural-interface
- Meta Universal Brain Model (research inspiration only): https://github.com/facebookresearch/universal-brain · [Paper](https://github.com/facebookresearch/universal-brain/blob/main/paper/universal_brain_model.pdf) · [Weights](https://huggingface.co/facebook/universal-brain-base) · [Demo](https://aidemos.atmeta.com/universal-brain/)
- NeuralBench: https://github.com/facebookresearch/neuroai/tree/main/neuralbench-repo
- Local Inference (`llama.cpp`): https://github.com/ggml-org/llama.cpp
- Mechanistic Interpretability (`TransformerLens`): https://github.com/TransformerLensOrg/TransformerLens
- 3D Visualization (`Three.js` &amp; `Plotly`): https://threejs.org/ · https://plotly.com/python/3d-scatter-plots/

---

## License &amp; Attribution

- **Application &amp; Research Code:** MIT License (see [LICENSE](LICENSE)). Copyright © 2026 James Jackson.
- **3D Anatomical Atlas (`atlas.html` / Brain Reference):** CC BY-SA 4.0 — © Z-Anatomy contributors and BodyParts3D / DBCLS (see [NOTICE-ASSET-LICENSE.md](NOTICE-ASSET-LICENSE.md)). Educational visualization only.
