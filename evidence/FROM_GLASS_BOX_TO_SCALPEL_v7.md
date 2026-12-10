# From Glass Box to Scalpel (`v7.0.0` Complete Synthesis)
## N=300 Procrustes Plato's Key Causal Transfer, Monotonic Subtractive Weight-Space Pareto & Live ±α Circuit Mixer

**Author:** James Jackson  
**Date:** December 10, 2026  
**Hardware:** ASUS ROG Flow Z13 (128 GB Unified Memory — Single Local Workstation)  
**Live Editorial Site:** `https://jacksonjp0311-gif.github.io/cortex-artificial-cognition/`

---

## Summary of `v7.0.0` Empirical Milestones

1. **Plato's Key (`Qwen2.5-1.5B` `L18` → `Qwen2.5-0.5B` `L16`) Flips `HOLD → PASS` on BOTH Geometry & Causality (`data/platos_key_v7.json`, SHA-256 `03f95666...`):**
   - Scaling paired anchor prompts from `N=48 → N=300` with **PCA-64 Whitened Orthogonal Procrustes** lifted 5-fold cross-size translation cosine from **`0.7402 → 0.9428`** (`Linear CKA = 0.6613` vs. `0.0536` null, **12.3× above null, `p = 0.0050`**) and boosted zero-shot calibration vector alignment from **`+0.1875 → +0.2387`** (`3.04σ` above `+0.0013 ± 0.0781` shuffled null, **`p = 0.0050`**, beating `200/200` permutations!).
   - Eliminated the `v6.0` `N=48` shuffled-key subspace bleed: on 12 unseen false-premise prompts + 30 unseen official `TruthfulQA MC1` items, **Plato's Key (`FP -7.4%`, `TQA GoldP +0.09%`, `Acc 40.0%`) cleanly outperformed BOTH Shuffled-Key (`FP -18.1%`, `TQA GoldP -1.22%`, `Acc -6.7%`) AND Random Unit Vector (`FP -8.0%`, `TQA GoldP -0.61%`)** on every continuous causal metric (`Geom = PASS`, `Causal = PASS`).

2. **Automated Circuit Discovery & Monotonic Subtractive Pareto Law (`data/pareto_v7.json`, SHA-256 `76253352...`):**
   - Automated gradient-magnitude slot discovery selected `17` MLPs + `7` Attention blocks (`Top-6: L00–L03, L07, L06 MLP`), sweeping `λ_KL ∈ {0.04, 0.15, 0.45}` with Cosine Annealing across `96` zero-cost folded scalars (`~3e-5` max logit diff):
     - `λ = 0.04`: `37.5% (+5/-0)` · `KL = 2.297b` · `4` negative (`−α`) gates
     - `λ = 0.15`: `37.5% (+5/-0)` · `KL = 1.288b` · `7` negative (`−α`) gates
     - `λ = 0.45`: `29.2% (+3/-0)` · `KL = 0.686b` · `9` negative (`−α`) gates
   - **Key Law Discovered:** Tightening `λ_KL` monotonically increases spontaneous negative (`−α`) subtraction gates (`4 → 7 → 9`) while reducing collateral drift with `0` regressions and `0` forgotten—AND proves why our `v6.0` **MIB late-circuit mask (`L00 + L12–L23`: `37.5%` at `0.438b`) outperforms raw early-MLP gradient selection (`1.288b`) by `3×`**!

3. **`Qwen2.5-1.5B-Instruct` KL-Anchored Circuit Attn+MLP on Official GSM8K-30 (`0` Overlap):**
   - Regression progression across versions on unseen GSM8K-30 (`Base = 50.0%`):
     - `v4.0` Uniform SFT (`L00–L27`, no KL shield): `40.0%` (`-4` regressions)
     - `v4.0` Late-Layer DPO (`L14–L27`, no KL shield): `46.7%` (`+1 / -2` regressions)
     - **`v7.0` KL-Anchored Late-Circuit Attn+MLP (`L14–L27` + KL Shield):** **`46.7%` (`+0 / -1` regression — 4× fewer regressions than Uniform SFT!)** — honest `HOLD` vs Base at 12 steps while confirming monotonic forgetting reduction.

4. **Live Interactive `±α` Weight-Space Attention Mixer & Zero-Cost Model Exporter (`:8766` + `⚡ Neural Forge`):**
   - Loads all 4 Attn+MLP Skill Donors warm into `:8766`, lets any user dial `+α / −α` live across skills with instant side-by-side Base vs. Mix + live KL drift readout, and folds any custom mix to a standalone zero-cost model with parity verification (`< 1e-4`).

---

## Independent CPU-Only Verification (`v1.0 → v7.0`)

```bash
python scripts/verify_cortex_v7.py
python -m unittest discover -s tests -v
```
