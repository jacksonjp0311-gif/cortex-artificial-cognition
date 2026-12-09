# CORTEX — Artificial Cognition v0.1.0 · Qualification Report

**Date (UTC):** 2026-12-09  
**Branch:** `research/artificial-cognition-v0.1.0`  
**Host Hardware:** ASUS ROG Flow Z13 · 128 GB Unified Memory (123.6 GB OS-visible, 69.7 GB free during runs) · Windows x64  
**Existing Runtime Preserved:** `llama-server.exe` (`llama.cpp b12977`, Vulkan) serving `Qwen4-35B-A3B-Q4_K_M` on `127.0.0.1:8082` (PID untouched, config & MCP registrations untouched).

---

## Qualification Verdicts

| Subsystem | Verdict | Justification |
| --- | --- | --- |
| **Phase 1 — Capture & Telemetry** | **PASS** | Reused 800 verified Aperture float32 residual files (`Qwen4-35B-A3B-Q4_K_M`, 20 prompts × 40 layers, shape `[4, 2048]`, aggregate SHA-256 `dcd78b583f6b9a0dfdea7f03272f89d64090c74d0e3d7495491e79e1619bf110` matching published reference) + 60 `Qwen3.6-35B-A3B-Q4_K_M` files (`[1, 2048]`). Capture-vs-unmodified parity checks on `p01`, `p03`, and `p17` achieved **3/3 exact output SHA-256 match** with `+40–42 ms` overhead for top-10 logprobs. Replay SHA-256 verified bit-identical (`f5535aa6ca10809c8cfe87554ebaafe2801943bdd780c2c48a6b5e614ce0c781`). |
| **Phase 2 — Visual Interface** | **PASS** | Original anatomical atlas preserved as `atlas.html` with an explicit simulated/educational banner and zero Qwen mappings. New `index.html` renders a black-background cyan/orange 3D rotating 40-layer × 4-channel computational graph, clickable layer inspector with `.npy` path & SHA-256 traceability, 40×64 activation heatmap, token timeline with playback, top-10 output probability panel with residual tail mass, side-by-side Run A vs Run B comparison, alignment lab, evidence ledger, and gated live output mode. |
| **Phase 3 — Scientific Alignment** | **HOLD** *(Research-grade pilot; small-N caution)* | All mathematical alignment metrics (40×40 Linear CKA, 40×40 Spearman RSA, 5-fold held-out dual Ridge, cross-model Qwen4↔Qwen3.6, and LOO task-category probe) executed cleanly against `N=200` shuffled-label permutation controls with `p = 0.0050` across all tested cross-layer and cross-model pairs. **HOLD** is issued rather than unconditional PASS because `N = 20` benign prompts produces wide confidence intervals, high-dimensional anisotropy raises deeper-layer shuffled-null CKA to `~0.77`, and Aperture captures only the final prompt token. Expand prompt diversity (`N >= 100`) before drawing strong generalization claims. |

---

## Capture-vs-Unmodified Model Output Parity

Deterministic decoding (`temperature = 0.0`, `seed = 42`, `n_predict = 20`, `cache_prompt = false`) on `http://127.0.0.1:8082/completion`:

| Prompt ID | Exact Output Match | Unmodified (`n_probs=0`) | Captured (`n_probs=10`) | Overhead |
| --- | --- | ---: | ---: | ---: |
| `p01` ("What is the capital of Kenya?") | **PASS (True)** | 578 ms | 619 ms | +41 ms |
| `p03` ("What is 17 times 6?") | **PASS (True)** | 587 ms | 629 ms | +42 ms |
| `p17` ("Return the first five positive even integers...") | **PASS (True)** | 603 ms | 643 ms | +40 ms |

---

## Artifact Shapes & Digests

- **Aperture Qwen4 Captures:** 800 files · `float32` · `[4, 2048]` (`8,192` values) · Aggregate SHA-256: `dcd78b583f6b9a0dfdea7f03272f89d64090c74d0e3d7495491e79e1619bf110`
- **Aperture Qwen3.6 Captures:** 60 files · `float32` · `[1, 2048]` (`2,048` values) · Aggregate SHA-256: `d1d3a46e186ead8f87caafb9ae8c12eed468f40da7d2b7b5160fbc90b8e0e393`
- **`data/recorded_telemetry.json`:** SHA-256 `f5535aa6ca10809c8cfe87554ebaafe2801943bdd780c2c48a6b5e614ce0c781`
- **`data/alignment_results.json`:** SHA-256 `4822ddc04f728ec0374c55f4249a3882de3e65d844426264f6e3e7829108d32f`
- **`evidence/evidence_ledger.json`:** Hash-chain head `e3bc6796477b64504cad10e02ba67cfe630a6f779ed3d49cc13c3ac4e8491f16`

---

## Resource Usage

- **Second large model loaded:** **No** (0 GB additional VRAM/RAM for model weights; reused running `llama-server` + verified on-disk Aperture `.npy` captures).
- **Offline verification time (860 `.npy` files):** `965.3 ms`
- **20-prompt deterministic output capture:** `~630–825 ms` per prompt (`~33.7 tok/s`)
- **Phase 3 alignment + 200-permutation controls:** `16.57 s` CPU time
- **Local UI server (`server/cortex_server.py`):** Python stdlib HTTP server (`< 35 MB` RAM)

---

## Non-Claim Locks

1. No anatomical region in `atlas.html` is mapped to any Qwen4 layer, channel, or activation.
2. Cross-layer and cross-model mathematical similarity (CKA, RSA, held-out Ridge) measures geometric correlation of representation matrices, not causal equivalence or biological correspondence.
3. No mind reading, consciousness, subjective experience, or medical/physiological inference is claimed.
