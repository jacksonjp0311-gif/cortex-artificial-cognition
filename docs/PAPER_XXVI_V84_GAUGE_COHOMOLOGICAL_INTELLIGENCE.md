# Paper XXVI (CORTEX v84.0 / SymbioteOS v96.0): Gauge-Cohomological Intelligence

**Author:** James Jackson (Independent AI Systems Research, ROG Flow Z13 Bare-Metal Lab)  
**Preregistration Commit:** `9fcc52b` (`data/v84_0_paper26_preregistered_targets.json`)  
**Hardware Contract:** AMD Ryzen AI MAX+ 395, Radeon 8060S (64 GB VRAM exclusive to `llama-server.exe`), XDNA 2 NPU, `0.0 MB` extra Python GPU VRAM.  
**Sealed SHA-256 Receipts:**
- Pilot 0A-CoT: `evidence/paper26_pilots/pilot0a_wilson_loop_receipt.json` (`615f486b1dca2646`)
- Pilot 0A-Strict (Direct + Procrustes): `evidence/paper26_pilots/pilot0a_strict_direct_receipt.json` (`33ff32f49e455cdd`)
- Pilot 0B (24L Qwen3.5 + 40L Qwen4): `evidence/paper26_pilots/pilot0b_curvature_localization_receipt.json` (`10c5079a9696df28`)
- Pilot 0C (Orthogonal Proofreading): `evidence/paper26_pilots/pilot0c_orthogonal_proofreading_receipt.json` (`a57c472ee2d717cb`)
- Phase 2 (Zero-Label Qwen4-35B Sleep): `data/v84_0_paper26_wilson_sleep_proof.json` (`0bbcecb6ef2f475a`)

---

## Abstract

We preregister and bare-metal falsification-test a gauge-cohomological framework for intelligence across two strictly decoupled repositories (`SymbioteOS v96.0` and `CORTEX v84.0`, communicating solely via SHA-256-sealed `symbioteos.wilson_loop_sleep_bundle.v2` JSON artifacts with zero cross-repo imports). Across 60 programmatically verified isomorphic pairs (`30` Geodesics + `30` Adversarial Traps across 5 domains), we establish four empirical results and explicitly record three honest kill-condition / boundary rejections:

1. **The CoT Entropy-Collapse Paradox (Pilot 0A):** In direct single-leap mode (`FINAL: ` prefill, 52/60 strictly non-truncated pairs), white-box token entropy `H_t` is well-calibrated (`AUROC = 0.9775`), while zero-logprobs DFlash-2 rejection `1 - alpha` falls to `0.7481` (`0.4279` on the flat stratum). Under multi-step Chain-of-Thought (320-token budget), autoregressive self-conditioning collapses `H_t` all the way down to anti-correlated `0.3666` (`1 - alpha = 0.5148`), whereas zero-oracle symmetry holonomy `W_sym` remains invariant (`0.9010 -> 0.9717`, `p = 0.0002`) and full `W_joint` reaches `0.9850 -> 1.0000` (`p = 0.0002`).
2. **Honest Rejection of Uniform Turning-Angle Localization + Terminal Readout Singularity (Pilot 0B):** On real 24-layer Hybrid 3:1 `Qwen3.5-0.8B` (18 DeltaNet vs 6 Periodic Full-Attention `{3,7,11,15,19,23}`), uniform turning curvature fails the preregistered `R_PA >= 1.35` bar (`R_PA = 1.0698, p = 0.320`). Instead, we uncover two real structural laws: (a) a `15.18x` residual-kick singularity at the terminal Full-Attention layer (`L23`, architectural analog of `Qwen4` `L39`), explaining first-principles `L39` Slot-1 damping; and (b) across all 40 identical-shape `(2048, 4096)` `Q8_0` output projections in `Qwen4-35B-A3B-CORTEX-v2`, Periodic Full-Attention carries `+15.9%` higher Frobenius energy (`p = 0.0004`) and `+17.8%` higher spectral norm (`p = 0.0071`).
3. **Orthogonal Multi-Substrate Proofreading Scaling Law (Pilot 0C):** On all 30 hard traps, correlated single-species self-checking on `Qwen4-35B` saturates and degrades (`k=1: 30.0%` error, `k=2: 36.7%`, `k=3 <think>: 63.3%`, `100%` stickiness on `k=1` errors, `716.3` mean tokens). Live `SymbioteOS` orthogonal proofreading cuts error to `3.33%` (`29/30` exact; `9x - 19x` reduction; exact paired McNemar `18-0, p = 8e-06` vs `k=3` and `8-0, p = 0.0078` vs `k=1`) at `0.21x` token decode cost (`150.1` tokens).
4. **Zero-Label Anchor-Nullspace Holonomy-Minimizing Sleep (Phase 2):** Closed-form Rank-4 anchor-nullspace updates applied directly to all 10 real `Qwen4-35B` Periodic Full-Attention `attn_q` `Q8_0` matrices (`0` DeltaNet, `0` MoE) reduce training symmetry holonomy `22.15%` with zero answer labels and improve `95.55%` of unseen held-out symmetry pairs (`3.605%` mean single-layer drop, peaking at `L23 = 4.12%`); `L39` with `0.25x` damping improves `100%` of unseen pairs while maintaining unseen anchor `cos = 0.999340`. Compiling `symbioteos.wilson_loop_sleep_bundle.v2` yields a `24.0 KB` reversible `.escherdiff` passing `10/10` Z3 Fortress gates (`PROVEN_UNSAT`, `kappa_T = 1.0000`, `0` shrunk scales, `0` XOR rollback mismatches).

---

## Honest Negative & Boundary Disclosures

- **Uniform Periodic Full-Attention Turning Curvature Rejected (`Pilot 0B`):** `R_PA = 1.070 (p = 0.320)` on turning angle and `R_PA = 1.008 (p = 0.475)` on Menger bend. Gauge-symmetry injection (`R_PA = 1.447`, peaking at `L3` and `L19`) gave `p = 0.087`, below our preregistered `p < 0.01` threshold, and is strictly classified as exploratory.
- **Unaligned Random Tri-Species Projections Rejected (`Pilot 0A`):** Random uncorrelated projections onto `S^63` gave `W_tri AUROC = 0.489 - 0.501` at baseline `~0.571`. Out-of-fold Procrustes alignment flattened geodesics `6.0x` (`0.571 -> 0.096`), but `W_tri_aligned` alone (`AUROC = 0.564`) remains strictly an auxiliary sensor behind `W_sym` (`0.901`) and `W_inv` (`0.9985`).
- **Gauge-Invariant Systematic Bias Boundary (`Pilot 0A`):** When a model outputs the identical wrong value on both `x` and `pi(x)` (e.g., `BI_T2` `55.17 == 55.17` vs `51.72`), zero-oracle `W_sym = 0.000`, proving orthogonal verification (`W_inv`) cannot be replaced by symmetry consistency alone.
- **Interior Anchor Calibration Sample Size (`Phase 2`):** With only 15 training anchors (`rank 12` in `2048-d`), aggressive `step_eta = 0.80` left interior unseen-anchor cosine at `0.9874` vs `0.999340` on `0.25x`-damped `L39`, showing `M >= 64` anchors or conservative step damping is needed across interior layers.
- **End-to-End Wall Latency (`Pilot 0C`):** Full live `SymbioteOS` averaged `19.66 s` per trap (pre-turn tri-species sensing + prose reply) vs `11.51 s` for bare `k = 3`, motivating Hop-0 fast-path latency trimming in future releases.
