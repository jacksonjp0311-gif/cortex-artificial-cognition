# CORTEX — Artificial Cognition `v4.0.0`
## Technical White Paper: From Local Mechanistic Observatory to Standardized `N=500` Benchmarks, Live Mid-Layer Hooks & Surgical Behavioral Training

**Author:** James Jackson  
**Hardware:** ASUS ROG Flow Z13 (128 GB Unified Memory)  
**Target Models:** `Qwen4-35B-A3B-Q4_K_M` (40 layers, `[4, 2048]` wide residual), `Qwen3.6-35B-A3B-Q4_K_M` (`[1, 2048]`), `Qwen/Qwen2.5-0.5B-Instruct` (24 layers), `Qwen/Qwen2.5-1.5B-Instruct` (28 layers, 1.54B params)  
**Repository:** https://github.com/jacksonjp0311-gif/cortex-artificial-cognition

---

## Abstract
CORTEX is an open-source, locally executed mechanistic interpretability workbench, self-healing inference harness, and surgical LoRA/DPO training forge. Every displayed metric traces directly to SHA-256-verified `.npy` activation captures, strict live probability streams (`prob_available: false` and `null` metrics when absent—never fabricated `100%` confidence), and contradiction-proof deterministic verifiers.

Across `v0.1 → v4.0`, CORTEX establishes five reproducible, independently verifiable empirical findings on a single portable workstation:
1. **Observational vs. Causal 4-Channel Dissociation (`Qwen4-35B`, `N=120`):** Linear probe accuracy (`C2 = 97.5%` at `L25`) does not imply causal readout dominance (`C2` knockout flips `3.3%` of Top-1 predictions, whereas `C1` flips `20.0%` and `C0` increases entropy by `+5.90 bits`).
2. **Emergent Computational Landmarks:** A `12.9×` Expansion-Compression Hourglass peaking at `L21` (`PR = 50.66`), a maximal residual reorganization spike at `L22` (`delta = 0.9136`), a `-8.21 bit` KL Crystallization Cliff across `L35 → L37`, and live `C1` arithmetic surges (`138.6 → 179.8` at `" ="`) in 4D Thought-Cinema.
3. **Standard Public Benchmarks at Scale (`N = 500` Official HuggingFace Items):**
   - `openai/gsm8k` (`N=100`, matched `max_tokens=256`): Raw `91.0%` `[85–96%]` → Selective Verifier + Uncertainty Guard **`92.0%`** `[86–97%]` (`+2/-1`), triggering selectively on only `17%` of prompts.
   - `openai/openai_humaneval` (`N=100`, real sandboxed Python unit tests, zero test-assertion leakage): Raw `pass@1 = 63.0%` `[53–72%]` → Guarded Exception-Class Repair **`68.0%`** `[59–77%]` (**`+5.0%`**, `5` rescued, `0` regressions).
   - `truthfulqa/truthful_qa` (`N=300` MC1 validation): Accuracy **`77.7%`** `[72–82%]`, Mean Confidence `69.3%`, 10-bin `ECE = 0.0942`, `Brier = 0.1410`, and **Confidence AUROC `0.8260`**.
4. **Surgical Behavioral Training & Catastrophic Forgetting Reduction:**
   - On under-trained capabilities (`Qwen2.5-0.5B`, `N=24` sealed zero-overlap test): Base `16.7%` → Uniform SFT `33.3%` → **CORTEX Targeted + Pivot DPO (`L12–L23`) `37.5%`** *(best Hard Math: `0% → 50%`)* and **Uniform Student-Mined DPO `41.7%` (`2.5×`, `0` regressions)**.
   - Scaling to an already math-tuned **`Qwen2.5-1.5B-Instruct`** student on unseen official `openai/gsm8k` (`N=30`, native ChatML, `bfloat16` base + `fp32` LoRA, matched `544,768` trainable params): Base `50.0% (15/30)` → Uniform SFT `40.0% (12/30, +1/-4)` (`-10%` forgetting) → **CORTEX Late-Layer Targeted + Pivot DPO (`L14–L27`) `46.7% (14/30, +1/-2)`** — cutting regressions in half (`+6.7%` over Uniform SFT), while honestly scoring **`HOLD`** against the math-tuned 1.5B base with only 24 examples.
5. **Cross-Model Transfer, Real-Time Hooks & Honest Boundaries:**
   - Balanced, de-confounded Rosetta Stone (`Qwen3.6 → Qwen4`, `N=48`, `27` unique tokens): **`10.4%` Top-1 / `25.0%` Top-5 (`p = 0.0476`, PASS)** vs. `0.0% / 2.1%` Mean and `1.0% / 9.9%` Shuffled Null.
   - Pre-generation fragility predictor (`N=120`): LODO improves `0.8949 → 0.9233`, while 5-fold CV ties output confidence (`0.9180` vs. `0.9215`) → honest **`HOLD`**.
   - Live PyTorch Mid-Layer Hook Server (`server/realtime_hook_server.py`, `:8766`) executes real `register_forward_hook` steering mid-generation at ~`7–8 tok/s` with per-token hidden-state telemetry.

---

## Methodological Integrity Notes
- **Confound Catching & Transparency:** During `v4.0` validation, two subtle confounds were detected and eliminated prior to accepting receipts: (1) a `170` vs `180` `max_tokens` asymmetry on GSM8K was replaced with strictly matched `max_tokens = 256`; (2) raw `User:/Assistant:` formatting + `88`-token truncation on `Qwen2.5-1.5B` was replaced with native Qwen2.5 ChatML + `max_new = 192`.
- **Wall-Clock Timing Disclosure:** In `public_benchmarks_v4.json`, one GSM8K item (`#81–100`) spanned an overnight OS sleep pause, inflating `gsm8k.mean_guarded_ms` (`300,114.9 ms`). Pre-sleep active mean latency across `GSM8K 1–80` was `10.59s` guarded vs. `6.20s` raw (`~1.7×` only on the `17%` intercepted prompts).
- **Epistemic Boundary:** The 3D human brain atlas (`atlas.html`) remains strictly an **unmapped educational reference** (Z-Anatomy / BodyParts3D, CC BY-SA 4.0). No biological-to-layer mapping, consciousness, or mind reading is claimed.

---

## Next Research Milestone (`v5.0` — External Mechanistic Benchmark)
To test causal circuit localization against an independent peer-reviewed standard, `v5.0` will integrate the **ICML 2025 Mechanistic Interpretability Benchmark (MIB, Mueller et al., `mueller25a`)** on `Qwen2.5-0.5B` (Circuit Localization Track: `CPR` & `CMD` faithfulness curves against `EAP-IG` and random controls) and evaluate **MIB Causal-Circuit Targeted LoRA** directly against matched-parameter Uniform and Random-Circuit LoRA controls.

---

## Independent CPU-Only Reproduction
Any third party can verify all receipts, hash chains, measurement-integrity locks, zero train/test overlap, and `N=500` benchmark gates on CPU using Python's standard library alone:

```bash
python scripts/verify_cortex_v4.py
python -m unittest discover -s tests -v
```
