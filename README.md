# CORTEX — Artificial Cognition v0.1.0

**Local research application for inspecting real internal computation in `Qwen4-35B-A3B-Q4_K_M` on ASUS ROG Flow Z13 (128 GB unified memory).**

Extends [CORTEX Neural Interface](https://github.com/jacksonjp0311-gif/cortex-neural-interface) with a separate, fully traceable **3D Computational Graph**, **Recorded Telemetry Replay**, **Side-by-Side Run Comparison**, **Scientific Alignment Lab**, and **Hash-Chained Evidence Ledger** — while preserving the original anatomical brain atlas (`atlas.html`) strictly as an educational reference with zero fabricated mappings.

> **Scientific & Epistemic Boundary**  
> All telemetry displayed in `index.html` is traced to verified local `Qwen4-35B-A3B-Q4_K_M` residual tensors (`float32`, `[4, 2048]`, captured via Aperture) and deterministic `llama-server` output probability distributions. This tool does **not** fabricate anatomical mappings, subjective thoughts, consciousness, mind reading, or physiological/medical measurements.

---

## Architecture

```mermaid
flowchart LR
  subgraph LocalHardware["ASUS ROG Flow Z13 (128 GB Unified Memory)"]
    AP["Aperture Verified Captures\n800 Qwen4 .npy (40x[4,2048])\n60 Qwen3.6 .npy (3x[1,2048])"]
    LS["Running llama-server (b12977)\n127.0.0.1:8082\nQwen4-35B-A3B-Q4_K_M (Preserved)"]
    PIPE["scripts/build_telemetry_and_alignment.py\nPhase 1 Verify + Parity + Logprobs\nPhase 3 CKA / RSA / Ridge / Controls"]
    DATA["data/recorded_telemetry.json\ndata/alignment_results.json\nevidence/evidence_ledger.json"]
    SRV["server/cortex_server.py\n127.0.0.1:8765 (stdlib)"]
    UI["CORTEX UI (index.html)\n3D Graph · Compare · Alignment · Ledger"]
    ATLAS["Preserved Anatomical Atlas (atlas.html)\nEducational Reference Only (Unmapped)"]
  end

  AP --> PIPE
  LS --> PIPE
  PIPE --> DATA
  DATA --> SRV
  LS -. "Optional Live Output Mode\n(/api/live/infer)" .-> SRV
  SRV --> UI
  SRV --> ATLAS
```

---

## Qualification Summary (v0.1.0)

| Track | Status | Summary |
| --- | --- | --- |
| **Capture & Telemetry** | **PASS** | 800/800 Qwen4 `.npy` files matched published Aperture aggregate SHA-256 (`dcd78b58...`); 3/3 capture-vs-unmodified parity checks matched bit-for-bit; replay SHA-256 verified deterministic. |
| **Visual Interface** | **PASS** | Black/cyan/orange 3D rotating 40-layer × 4-channel network, layer selector, 40×64 activation heatmap, token timeline, top-10 probability panel, side-by-side comparison, alignment lab, evidence ledger, and preserved unmapped `atlas.html`. Desktop & mobile responsive. |
| **Scientific Alignment** | **HOLD** | Linear CKA, RSA, 5-fold held-out Ridge, and cross-model Qwen4↔Qwen3.6 alignment all exceeded `N=200` shuffled-label controls (`p = 0.0050`). Held at pilot status due to small prompt sample (`N = 20`) and final-token-only residual scope. |

Full receipts, shapes, hashes, latency, and resource numbers are recorded in [evidence/QUALIFICATION_REPORT.md](evidence/QUALIFICATION_REPORT.md) and [evidence/evidence_ledger.json](evidence/evidence_ledger.json).

---

## Quick Start (Windows — One-Click Install)

Double-click or run from PowerShell:

```powershell
.\Install-Cortex-AC.cmd
```

This one-click installer automatically creates **Desktop** and **Start Menu** shortcuts (`CORTEX — Artificial Cognition.lnk`) with the custom [assets/cortex-icon.ico](assets/cortex-icon.ico) emblem and launches the local research workbench on `http://127.0.0.1:8765`.

To launch directly without reinstalling shortcuts:

```powershell
.\Launch-Cortex-AC.cmd
```

This starts the local Python research server (`server/cortex_server.py`) on `http://127.0.0.1:8765` and opens `index.html` in your browser.
- **Recorded Replay** is active by default (zero extra GPU/RAM overhead).
- **Live Mode** is gated behind the `Live Mode` toggle and streams real output probability distributions from your already-running `llama-server` on `http://127.0.0.1:8082` without reloading a second model.
- **Preserved Anatomical Atlas** remains available via the top navigation (`Anatomical Atlas (Ref)`) or `Launch-CyberBrain.cmd`.

### Reproduce Telemetry & Run Tests

```powershell
# Re-verify Aperture captures, capture logits, and recompute Phase 3 alignment
python scripts/build_telemetry_and_alignment.py

# Run automated qualification & API test suite
python -m unittest discover -s tests -v
```

---

## Repository Structure

```text
index.html                              CORTEX Artificial Cognition v0.1.0 UI
atlas.html                              Preserved anatomical atlas (educational reference)
css/cortex-ac.css                       Obsidian / cyan / orange responsive HUD stylesheet
js/cortex-ac.js                         Three.js 3D computational graph, heatmaps, charts, replay & live UI
server/cortex_server.py                 Local Python stdlib API & static server (:8765)
scripts/build_telemetry_and_alignment.py Phase 1 verification/capture + Phase 3 alignment pipeline
data/recorded_telemetry.json            Verified Qwen4 20-prompt x 40-layer telemetry & logprobs
data/alignment_results.json             Phase 3 CKA, RSA, Ridge, cross-model & permutation controls
evidence/evidence_ledger.json           Hash-chained qualification ledger
evidence/QUALIFICATION_REPORT.md        Qualification receipts, resource use & PASS/HOLD/FAIL verdicts
tests/test_cortex_pipeline.py           Automated telemetry, parity, ledger, alignment & server tests
Launch-Cortex-AC.cmd / .ps1             Windows launcher for Artificial Cognition v0.1.0
Launch-CyberBrain.cmd / .ps1 / .sh      Preserved launchers for the anatomical atlas
```

---

## Canonical Sources & References

- Existing UI: https://github.com/jacksonjp0311-gif/cortex-neural-interface
- Meta Universal Brain Model (research inspiration only): https://github.com/facebookresearch/universal-brain
- Universal Brain Model Paper: https://github.com/facebookresearch/universal-brain/blob/main/paper/universal_brain_model.pdf
- Universal Brain Weights: https://huggingface.co/facebook/universal-brain-base
- Universal Brain Demo: https://aidemos.atmeta.com/universal-brain/
- NeuralBench: https://github.com/facebookresearch/neuroai/tree/main/neuralbench-repo
- Local Inference (`llama.cpp`): https://github.com/ggml-org/llama.cpp
- Interpretability (`TransformerLens`): https://github.com/TransformerLensOrg/TransformerLens
- 3D Visualization (`Three.js` & `Plotly`): https://threejs.org/ · https://plotly.com/python/3d-scatter-plots/

---

## License & Attribution

- Application code: MIT (see [LICENSE](LICENSE)).
- Preserved anatomical atlas asset (`atlas.html`): CC BY-SA 4.0 — © Z-Anatomy contributors and BodyParts3D / DBCLS (see [NOTICE-ASSET-LICENSE.md](NOTICE-ASSET-LICENSE.md)).
