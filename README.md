<p align="center">
  <img src="assets/cortex-hero.png" alt="CORTEX — Artificial Cognition Hero Banner" width="100%" />
</p>

<h1 align="center">CORTEX — Artificial Cognition</h1>

<p align="center">
  <strong>A Human-First 3D Glass-Box AI Harness &amp; Local Mechanistic Interpretability Lab</strong><br/>
  Talk naturally to your local 35B model (or any BYOK API) while watching live token predictions, counterfactual forking paths, 3D floating Logit-Lens word emergence, and causal 4-channel knockouts in real time.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/version-v0.7.0-2ecae8?style=for-the-badge" alt="Version v0.7.0" />
  <img src="https://img.shields.io/badge/Capture-PASS-3cd48a?style=for-the-badge" alt="Capture PASS" />
  <img src="https://img.shields.io/badge/Visualization-PASS-3cd48a?style=for-the-badge" alt="Visualization PASS" />
  <img src="https://img.shields.io/badge/Alignment%20%26%20Causal-PASS-3cd48a?style=for-the-badge" alt="Alignment PASS" />
  <img src="https://img.shields.io/badge/License-MIT%20%2F%20CC--BY--SA%204.0-d96b27?style=for-the-badge" alt="License" />
</p>

---

> **Epistemic Integrity Charter**  
> Every metric traces back to SHA-256-verified `.npy` capture files (one manifest digest per tensor file — zero per-float hashing overhead, zero fabricated telemetry) and live `llama-server` output probability streams. The integrated 3D human anatomical brain is strictly an **unmapped educational reference** (Z-Anatomy / BodyParts3D). **No mind reading, consciousness, subjective thought, medical inference, or biological-to-layer mapping is claimed.**

---

## 60-Second Guided Tour

<p align="center">
  <img src="assets/cortex-dashboard-preview.png" alt="CORTEX Live Command Dashboard" width="96%" />
</p>

| Step | What You Do | What Happens Live |
| --- | --- | --- |
| **1. Chat &amp; Stream** | Send any prompt in the left **CORTEX Harness** (Local Qwen4-35B by default, or add your own OpenAI / Gemini / Claude key via **`⚙ Key`**). | Tokens stream live via SSE while dual concentric interference ripples travel down the 40-layer 3D lattice and the **Live Oscilloscope** traces Shannon Entropy (cyan), Surprisal (orange), and Margin (green). |
| **2. Verifier-Guided Auto-Fork (`⚡`)** | Switch the right stage to **`Word Predictor`** (or click **`Inspect Tokens ▸`**) and click **`⚡ Auto-Optimize Fork`**. | Runs KV-cached Top-3 counterfactual lookahead branches (`cache_prompt: true`), classifies the fork (`SEMANTIC DIVERGENCE` vs. `STRATEGY FORK` vs. `STYLISTIC ONLY`), deterministically verifies inline math (`MATH ✓`), Python syntax (`CODE ✓`), and letter counts (`COUNT ✓ / ✗`, rescuing `"strawberry"` from `"twice"` → `"three times"`), and promotes any branch with 1 click. |
| **3. Emergent Landmarks (`L00–L39`) &amp; Knockout** | Click the 1-click **Landmark Pills** (`L00 Entry`, `L21 PR Peak`, `L22 Reorg Spike`, `L36 Cliff`, `L37 Lock-In`, `L39 Head`) or toggle **`C0–C3`**. | Glides the 3D camera straight to Qwen4's empirically discovered critical layers while floating the real GGUF **Top-3 predicted next words** and **Lock-In %** above the active layer ring. |
| **4. Inspect Your Own Prompt (`Capture 40L`)** | Click **`Capture 40L`** in the composer toolbar or open **`Inspector ▸`**. | Runs Aperture offline capture on your custom prompt and hot-loads all 40 real `[4, 2048]` `float32` layers straight into the 3D lattice, 40×64 activation heatmap, and SHA-256 receipt panel. |

---

## Verified Scientific Findings (`Qwen4-35B-A3B`, `N=120`, 4,800 Tensors)

All experiments ran locally on an **ASUS ROG Flow Z13 (128 GB unified memory)** with **zero second model reload** during live serving and **3/3 exact SHA-256 output parity** between unmodified and telemetry-captured inference.

### 1. Observational vs. Causal 4-Channel Dissociation (`[4, 2048]` Wide Residual)
Probing all 4 residual channels (`C0–C3`) across 120 stratified 6-domain prompts (`arithmetic`, `symbolic_code`, `factual`, `syntactic`, `creative`, `calibration`; chance = `16.7%`) and then running an **exact causal knockout** of each channel directly before Qwen4's `build_hc_mix()` + `Q8_0 output.weight` readout head revealed a clear dissociation between *representation* and *causal output control*:

| Channel | L00 6-Way Probe | Peak 6-Way Probe | Causal Top-1 Flip Rate (`N=120`) | Causal Mean KL (bits) | Causal Δ Entropy (bits) | Observed Role |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`C0`** | 43.3% | 96.7% (`L10–L15`) | 9.2% (`11/120`) | **1.156 b** *(highest)* | **+5.899 b** *(highest)* | Primary distributional confidence stabilizer |
| **`C1`** | 50.0% | 96.7% (`L20`) | **20.0%** (`24/120`, *highest*) | 0.711 b | +3.316 b | Dominant L2 magnitude carrier &amp; Top-1 decision lever |
| **`C2`** | 43.3% | **97.5%** (`L25`, *highest*) | **3.3%** (`4/120`, *lowest*) | **0.132 b** *(lowest)* | +1.091 b | Cleanest linear domain representation, minimal readout perturbation |
| **`C3`** | **77.5%** *(L00 lead)* | 93.3% (`L20–L35`) | 6.7% (`8/120`) | 0.418 b | +2.812 b | Primary lexical/input-domain entry stream at `L00` |

> **Key Takeaway:** High linear probe accuracy (`C2 = 97.5%` at `L25`) does **not** imply causal dominance at the output head (`C2` ablation flips only `3.3%` of Top-1 predictions, whereas `C1` flips `20.0%` and `C0` increases entropy by `+5.90 bits`).

### 2. Emergent Computational Architecture (`Qwen4-35B-A3B`)
Mining all `4,800` verified tensors + `20 × 40` exact GGUF Logit Lens trajectories ([discover_emergent.py](scripts/discover_emergent.py)) surfaced three sharp emergent landmarks:
- **12.9× Expansion-Compression Hourglass:** Participation Ratio expands from `PR = 3.94` at `L00` (`Top1Var = 46.4%`) to a peak at **`L21` (`PR = 50.66`, `EffRank = 78.91`)**, immediately followed by the network's largest residual reorganization spike at **`L22` (`delta_ratio = 0.9136`)**, compressing back to `PR = 25.5` at `L28`.
- **The `L35 → L37` Crystallization Cliff:** Mean KL-divergence to `L39` plunges by **`-8.21 bits` in just 2 layers** (`L35: 9.14b → L36: 5.72b → L37: 0.93b`), with median Top-1 lock-in at **`L37`** (`min = L36`, `max = L39`).
- **Domain-Specific Causal Fingerprints (`N=120`):** `arithmetic` flips depend *exclusively* on `C1` (`35.0%` flips vs. `0.0%` for `C0`, `C2`, `C3`); `calibration` is fragile across every channel (`C1: 45%`, `C0: 30%`, `C2: 15%`, `C3: 10%`); `symbolic_code` suffers a massive `2.018b` KL spike under `C0` ablation; and `factual` recall is the most redundant (`0–5%` flips across all channels).

### 3. Anisotropy-Deflated Alignment &amp; Exact GGUF Logit Lens
- **Deep-Layer Anisotropy Control (`N=500` permutations):** Deflating the top-3 principal anisotropy directions confirms significant cross-layer geometric alignment across all tested pairs (`L0→L1 = 0.9875`, `L20→L39 = 0.7880`, `L0→L39 = 0.2601`; all `p = 0.0020`).
- **Cross-Architecture Convergence (`Qwen4 [4×2048]` ↔ `Qwen3.6 [1×2048]`):** Shared depths align strongly above shuffled chance (`L0: 0.9551`, `L20: 0.9235`, `L39: 0.8555`; all `p = 0.0050`).
- **Exact GGUF Logit Lens Verification:** Pure-NumPy `build_hc_mix()` + `Q8_0 output.weight` projection matches live Vulkan `llama-server` `L39` Top-1 probabilities within ~1% (`p01: 0.6312 vs 0.6362`, `p03: 0.9478 vs 0.9290`).

---

## System Architecture

```mermaid
flowchart LR
  subgraph Local["Local Workstation (ASUS ROG Flow Z13 · 128 GB)"]
    AP["Aperture Verified Captures\n4,800 N=120 + 800 N=20 Qwen4 .npy\n60 Qwen3.6 .npy"]
    GGUF["Local Qwen4 GGUF Shard 3\noutput_hc_{norm,down,up} + Q8_0 output.weight"]
    LS["Running llama-server (b12977)\n127.0.0.1:8082 (Preserved)"]
    PIPE["Python Probing &amp; Causal Suite\nWhitened CKA · 4-Ch Audit · Logit Lens · Ablation · SAE"]
    SRV["server/cortex_server.py (:8765)\nSSE Stream · Counterfactual Fork · 40L Capture · BYOK"]
    UI["CORTEX v0.4.0 UI (index.html)\nZero-Scroll Harness · Forking Predictor · 3D Logit Lens · Knockout"]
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

This one-click installer automatically creates **Desktop** and **Start Menu** shortcuts (`CORTEX — Artificial Cognition.lnk`) with the custom [assets/cortex-icon.ico](assets/cortex-icon.ico) emblem, refreshes Windows Explorer's icon cache, and launches the workbench at `http://127.0.0.1:8765/index.html`.

To launch directly without reinstalling shortcuts:

```powershell
.\Launch-Cortex-AC.cmd
```

### Reproduce Experiments &amp; Run Automated Tests

```powershell
# Run automated telemetry, parity, ledger, probing, logit-lens & API test suite
python -m unittest discover -s tests -v

# Recompute N=120 probing, 4-channel audit & Top-K SAE pilot
python scripts/build_probing_v020.py

# Recompute exact GGUF Logit Lens & Causal 4-Channel Ablation
python scripts/build_logit_lens_and_ablation.py
```

---

## Repository Map

```text
index.html                                Zero-scroll 2-zone CORTEX v0.4.0 Harness &amp; Probing Lab
atlas.html                                Preserved standalone anatomical atlas (educational ref)
css/cortex-ac.css                         Restrained obsidian / cyan / amber human-first HUD styles
js/cortex-ac.js                           3D lattice, floating Logit Lens, C0-C3 knockout, Forking Paths
js/cortex-brain-panel.js                  Integrated 563-mesh 3D brain hologram &amp; shader presets
server/cortex_server.py                   Local stdlib API (SSE stream, counterfactual fork, 40L capture)
scripts/build_telemetry_and_alignment.py  Phase 1 capture/parity + Phase 3 N=20 alignment
scripts/generate_n120_prompts.py          Stratified N=120 6-domain benign prompt generator
scripts/build_probing_v020.py             N=120 whitened CKA, PR, 4-channel audit &amp; Top-K SAE
scripts/build_logit_lens_and_ablation.py  Exact Qwen4 GGUF Logit Lens &amp; Causal 4-Channel Ablation
data/                                     Verified telemetry, alignment, probing &amp; ablation JSONs
evidence/                                 Hash-chained evidence_ledger.json &amp; QUALIFICATION_REPORT.md
assets/                                   cortex-hero.png, cortex-icon.png, cortex-icon.ico, preview
tests/test_cortex_pipeline.py             Automated qualification &amp; API regression suite
Install-Cortex-AC.cmd / .ps1              One-click Windows installer (Desktop + Start Menu icons)
Launch-Cortex-AC.cmd / .ps1               Smart local server &amp; cache-busted browser launcher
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
