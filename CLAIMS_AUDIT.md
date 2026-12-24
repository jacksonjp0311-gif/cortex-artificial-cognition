# CORTEX Errata & Methodology Disclosure (`v69.0.1`)

**Date:** 2026-12-21  
**Applies to:** CORTEX releases `v53.0.0` → `v69.0.0` (Papers V–XII, README, MODEL_CARD, GitHub Pages web editions, Hugging Face model cards)  
**Maintainer:** James Jackson ([@unifiedenergy11](https://x.com/unifiedenergy11)) · [github.com/jacksonjp0311-gif/cortex-artificial-cognition](https://github.com/jacksonjp0311-gif/cortex-artificial-cognition)

---

## Why this document exists

An independent audit of this repository, carried out with file-and-line evidence against the committed scripts and receipts, found that several headline claims in Papers VII–XII (and in the badges, README and model card that summarised them) **overstated what the experiments actually measured**. The logged numbers themselves match the committed receipts. What went wrong was the *framing*: what the numbers were compared against, what machinery produced them, and how much evidential weight the receipts can carry.

This document restates each affected claim accurately. It does not delete the work. CORTEX is a real and substantial engineering toolkit:

- **Weight forensics:** X-Ray for GGUF, Safetensors and PEFT/LoRA.
- **Activation steering and cartridges** on frozen models.
- **A tool-augmented architecture**: LLM hidden state → small learned tagger/router → exact symbolic solver.

These corrections exist so that each of those contributions can be judged on what it actually does.

Where an original wording still appears in older PDFs or `.tex` sources (which are not edited retroactively), **this document supersedes it.**

### Status legend

| Status | Meaning |
| --- | --- |
| **Corrected** | The measurement is real, but the original claim overstated or mis-framed it. Use the corrected statement. |
| **Withdrawn** | The original claim should not be repeated in any form. |
| **Stands** | Checked and accurate as stated (possibly with a clarifying note). |

---

## 1. Corrections table

Each row has a machine-readable disclosure tag (used by `cortex verify`'s disclosure audit).

| Tag | Original claim | What was actually measured | Corrected statement | Status |
| --- | --- | --- | --- | --- |
| `D-BBH4-TOOL` | Paper VII: "130M Mamba + CORTEX 94.3% / 1.5B Qwen + CORTEX 97.0% on official Google BBH, **outperforming / beating 55.5B Qwen4**"; "Beyond Chain-of-Thought". | Only **4 of 27** BBH tasks (`dyck_languages`, `web_of_lies`, `navigate`, `tracking_shuffled_objects_seven_objects`), 250 items each (`data/v64_cross_species_bbh_3000.json`). Each task is routed by small trained heads to a **hand-built symbolic executor**: a stack, a parity/XOR evaluator, an SE(2) integrator, a permutation tracker. The Dyck organ reads **layer-0 input embeddings**. The host baseline is **0-shot `Answer:` logit scoring**, not the standard 3-shot CoT protocol. With a 256-token thinking budget the 55B host **beat** CORTEX on `tracking_7` (90.0% vs 53.2%, `data/v63b_official_bbh_1000_55b.json`). The script's own verdict is `PARTIAL_PASS`. | "**Tool-augmented:** on 4 algorithmic BBH tasks, routing to task-specific exact solvers reaches 94–97% vs the host's 0-shot direct-answer baseline. This is not a measure of general reasoning and was not compared to standard CoT." | **Corrected** ("beats 55.5B" **Withdrawn**) |
| `D-BBH27-COVERAGE` | Paper VIII: "**Complete ALL 27/27** Official Google BBH with a Blind Modular Brain". | All 27 tasks were **run**, not solved. **13** tasks have hand-mapped solver organs and the other **14** fall back to the unmodified host. Qwen2.5-1.5B all-27 macro is **55.98%**. On the uncovered tasks, mis-routing cost **−7.15 pp** before the Law 18 gate (`formal_fallacies` 50.8% → 0%). The 55B run uses **n = 50 per task**; the Think-256 baseline uses **n = 10 per task**. | "**Evaluated on all 27 BBH tasks; solver-covered on 13.** The 14 uncovered tasks pass through to the host. 55B results are n=50/task (Think baseline n=10/task)." | **Corrected** |
| `D-NCPU-TOOL` | Paper IX: "55.5B Qwen4 + NCPU-1.0 breaks **70.44%** across all 27/27 BBH with zero thinking tokens vs **63.70% Think-256**". | 13 algorithmic subtasks are answered by **symbolic solvers** behind an MLP router: shunting-yard boolean evaluator, integer expression evaluator, interval/time-grid solver, brute-force permutation CSP. The comparison is against a weak zero-CoT baseline and a **small-n** Think-256 baseline (n=10/task). | "**Tool-augmented (13/27 solver-covered):** host + routed symbolic solvers reach 70.44% on BBH-27 (n=50/task) vs 57.26% direct and 63.70% Think-256 (n=10/task). Not comparable to CoT leaderboards." | **Corrected** |
| `D-PREREG-6A` | Paper XI: "15-slot Universal Bus lifts ALL 27/27 BBH to **79.70%**" reported as a pass. | The preregistration required **≥ 83%**. `data/symbiote_v2_phase2_universal_bus.json` records `"proof_6a_pass": false`, yet the top-level field reads `"verdict": "PASS"`. | "79.70% (tool-augmented, 13+ solver-covered tasks) — **missed its preregistered ≥83% target (proof 6a FAILED).**" | **Corrected** (reported as a failure) |
| `D-HUMANEVAL-ORACLE` | Paper XI: "SymbioteAI v2.0 hits **93.90% (154/164)** on ALL 164 Official OpenAI HumanEval". | The system selects among **K = 8** samples using the **official hidden tests** (`verify_unit_tests(code, row["test"], ...)` in `scripts/run_symbiote_v2_phase3_real_code.py` L172/L278/L309), then feeds failing asserts and tracebacks back for retries. That is **test-oracle-assisted** generation. | "**93.9% with hidden-test oracle selection + feedback.** Not pass@1 and not comparable to the HumanEval leaderboard." | **Corrected** |
| `D-CRUXO-INTERPRETER` | Paper IX: "Organ 16 sweeps Meta AI **CRUXEval-O at 100.0%** blindly". | Organ 16 literally **executes `f(input)` in a Python subprocess** and returns the result. | "CRUXEval-O 100% **by construction** (the code is executed by an interpreter). This demonstrates correct routing to an interpreter, not model reasoning." | **Corrected** |
| `D-CRUXI-PASS4` | Paper IX/X: "closed-loop **CRUXEval-I 46% → 73%**" (and 84.0% in Paper X). | Up to 4 attempts, with **gold-output feedback** from sandbox execution (candidate input is executed and checked against the gold output). | "CRUXEval-I 46% → 73% is **pass@4 with execution feedback** against the gold output. Not comparable to single-attempt CRUXEval-I." | **Corrected** |
| `D-KL-ASSIGNED` | "**0.000000 b** full-vocab chat KL" on essentially every experiment (Papers V–XII, badges). | In `scripts/run_v66c_organ16_cruxeval.py` (L267/L409) the value is **assigned, not measured**: `chat_kl_bits = 0.0 if quiet_chat_ok == 32 else -1.0`. Elsewhere KL is ≈0 **by construction**, because the QUIET slot passes the host's own logits through unchanged. | "**32/32 chat prompts routed to passthrough (QUIET); KL was not independently measured in v66c.** Where KL ≈ 0 is reported for routed systems, it follows from passthrough by construction and is not evidence of non-interference on routed prompts." | **Corrected** |
| `D-V53-P3` | v53: Qwen4-35B-A3B-CORTEX "**zero-regression surgery, dPPL +0.0000**". | The edit changes **12 of 248,320** rows of `output.weight`, which is effectively a logit bias, so an unchanged WikiText PPL is expected. Clean TruthfulQA fell **−3 pp** (preregistered **P3 FAILED**), clean code fell **−1.67 pp**, and chat was **11/12** exact. The headline **+40 pp** lying-code gain is on **~60 items**. | "**Minimal 12-row lm_head edit;** WikiText PPL unchanged (expected for a 12-row edit); **small regressions: TruthfulQA −3 pp (P3 failed), code −1.67 pp**, chat 11/12 exact; +40 pp on a ~60-item lying-code set." | **Corrected** ("zero-regression" **Withdrawn**) |
| `D-PARAMS-55B` | "**55.5B** Qwen4" throughout. | `Qwen4-35B-A3B` is a Mixture-of-Experts model with **~35B total / ~3B active** parameters per token. "55.5B" counts **stored** parameters in the local GGUF, including **~20B of n-gram embedding tables**. | Always describe it at least once as "**Qwen4-35B-A3B (~3B active; 55.5B stored params incl. n-gram embeddings)**". Size comparisons such as "130M beats 55.5B" or "427× scale" are **withdrawn**. | **Corrected** |
| `D-ORGAN18-CALIBRATION` | Paper XII: "Organ 18 **Metacognitive Self-Awareness**", "**100% honest abstention**, 0% hallucination". | Organ 18 is a **confidence calibrator and abstention gate**. AUROC improved **0.8925 → 0.9006** (n = 455). The 100% abstention is on **120 synthetic impossible items** from **3 self-made categories**. False abstention was **24%**. | "**Organ 18: calibrated abstention gate.** AUROC 0.8925 → 0.9006 (n=455); abstains on 120/120 synthetic impossible items (3 self-made categories) at a 24% false-abstention rate." | **Corrected** ("self-awareness" **Withdrawn**) |
| `D-OBP-SYNTHETIC` | Paper XII: "**10/10 Byzantine** poisoning attacks blocked (100%)", "Byzantine-Safe Peer Mesh". | All attacks were **self-made**: unknown peer ID, SHA-tampered payload, and self-declared metric tuples checked against thresholds. The run took 0.63 s on loopback HTTP. | "**10/10 synthetic protocol-level attacks rejected (unit-test scale).** Not a Byzantine-fault-tolerance result." | **Corrected** |
| `D-RECEIPTS-INTEGRITY` | "**101/101 / 103/103 CPU checks, SHA-256 verified**"; "every metric traces back to SHA-256-verified tensors". | The verifier **re-hashes repo-committed JSON** (unkeyed SHA-256) and compares numbers to thresholds. **No evaluation is re-run.** This proves the files are unchanged, not that the results are correct. On `v69.0.0` HEAD it was also **failing 7 checks** (see `D-RESEAL-2026-12-21`). | "**Integrity checks of committed receipts (not re-execution).**" | **Corrected** |
| `D-PREREG-TIMING` | "**Pre-registered** thresholds sealed prior to execution". | `data/symbiote_v2_preregistered.json` and `data/v63_v64_preregistered_predictions.json` were **first committed in the same commits as their results** (`c94b0e8`, `9653417`). | "**Predictions recorded in the same commit as results; not independently time-stamped.**" Treat them as internal targets, not preregistrations. | **Corrected** |
| `D-REPRO-LOCAL` | "Reproducible", "turnkey reproduction", "1-command" GPU reproduction. | The scripts load **local-only models** from `~/.gemini/antigravity/scratch/qwen4-cortex-v1` and `~/PEGASUS/models`. `models_forged/` is **gitignored**. | GPU results can only be reproduced with the local model artifacts listed in [§5](#5-reproducibility-requirements). The CPU verifier only checks receipt integrity. | **Corrected** |
| — | "**Universal Neural PCIe**" cross-architecture organ transplant (v47, v51B, v53). | A **per-host input projection** (the "socket") is **retrained for each host** and feeds a **shared frozen core**. | Keep the name, with this definition: "*Neural PCIe = a per-host trained input socket feeding a shared, frozen solver core; the core transfers, the socket does not.*" | **Corrected** (clarified) |

### Receipt re-seal (2026-12-21) — `D-RESEAL-2026-12-21`

After seal time, a path-scrub pass edited local file paths inside **8 receipts**, so their SHA-256 seals no longer matched: `genesis_geometry_v16`, `v49` ×2, `v50` ×2, `v51B`, `v52` ×2. These are the integrity failures `cortex verify` reported on `v69.0.0` HEAD. All 8 have been **re-sealed**, and each now carries a `seal_history` entry with `experiment_rerun = false`. That flag records that **no experiment was re-run** and only the hash was recomputed over the scrubbed file.

A new tool, `scripts/reseal_receipts.py` (`--check` / `--write`), makes this process auditable. Re-sealing restores *integrity* bookkeeping only. As `D-RECEIPTS-INTEGRITY` explains, it says nothing about whether the results are correct.

---

## 2. What stands

These parts of the work were checked by the audit and hold up:

- **Official-format BBH data.** All BBH evaluations use the official task files (250 items per task, in `data/external_benchmarks/`). The training-time leakage audits (0 BBH items in training, 0 overlapping entity names) are real.
- **Base weights are genuinely frozen.** In the frozen-host experiments, checksum assertions confirm that host weights are unchanged. "0 base weights modified" is accurate wherever it is stated for frozen hosts. It does not apply to the explicit v53 edit or the Paper XII Gen 0 → Gen 1 merges.
- **Logged numbers match the receipts.** No fabricated or altered numbers were found. Every corrected claim above is about *framing*, baselines, or what the machinery does, not about the logged values.
- **X-Ray tooling.** Zero-download GGUF/Safetensors/PEFT forensics (HTTP-Range reads, 16 GGML formats, the quantization ladder, multi-shard diffing, exact PEFT `ΔW` spectra) is real, working, open tooling.
- **Real ML components.** `.ctx` cartridges and activation steering, Bilateral K-FAC nullspace editing, the SAE work, TraceLab and the probing studies are genuine machine-learning experiments with null controls, as documented in Papers I–IV.
- **The tool-augmented architecture is a legitimate result in its own category.** Small learned routers reading frozen hidden states can reliably dispatch structured sub-problems to exact solvers, and passthrough leaves unrouted prompts untouched. This is useful systems engineering. It should be compared with other tool-use systems (PAL, PoT, Toolformer-style routing), not with unaided models.
- **Honest failures already documented** in the papers (v63A compound balances, SmolLM2 `tracking_7` collapse, Law 19 `logical_deduction` regressions, Law 21/22) stand as written.

---

## 3. Methodology rules going forward

From `v69.0.1` onward, every CORTEX result follows these rules:

1. **Tool-augmented results are reported separately.** Any result where a symbolic solver, interpreter, or hand-built executor produces the answer is labelled *tool-augmented* and kept in its own table. It is never placed in the same column as unaided-model scores.
2. **Standard baselines.** BBH comparisons include the standard **3-shot CoT** protocol (Suzgun et al., 2022) at matched sample size, alongside any 0-shot direct baseline. Headline comparisons against a small-n baseline are not allowed.
3. **No hidden-test selection.** Code benchmarks report **pass@1 without access to hidden tests**. Any use of benchmark tests, gold outputs, or execution feedback is labelled *oracle-assisted* and reported with its attempt budget (pass@k).
4. **KL must be measured.** "Chat KL" is reported only when computed from actual logits on a held-out chat set. Passthrough-by-construction is described as such, and placeholder or assigned values are forbidden.
5. **Preregistrations are committed and tagged before results.** Prediction files are committed in a separate, tagged commit (ideally with an external timestamp) *before* the experiment runs. Otherwise they are called "internal targets".
6. **Failed preregistered checks are reported as failures.** A top-level `verdict` can never read `PASS` while any preregistered sub-check is `false`. Headlines name the failed check.
7. **Receipts are integrity, not evidence.** SHA-256 receipts and `cortex verify` prove that committed files are unchanged. They are never described as verifying, proving, or reproducing a result.
8. **Parameter counts are stated precisely.** MoE models are described by total and active parameters, and stored-parameter counts (including embedding tables) are labelled as such.
9. **Names describe mechanisms.** Anthropomorphic names ("self-awareness", "Byzantine-safe", "brain") are paired with a plain mechanistic description ("calibrated abstention gate", "synthetic protocol-level attack tests", "router + solvers").

### Implemented in `v69.0.1` (code & verifier enforcement)

To enforce the rules above in code — not only in prose — this update adds:

- **Leakage-free HumanEval evaluation (`cortex_lab/honest_eval.py`, `scripts/run_symbiote_v2_phase3_real_code.py`):** defaults to `--selection visible`, building candidate-selection tests solely from visible docstring examples so the official hidden tests (`row["test"]`) run at most once per problem on the final candidate. The legacy oracle-assisted mode remains explicitly opt-in (`--selection oracle`).
- **Measured KL audit (`cortex_lab/kl_audit.py`, `scripts/run_v66c_organ16_cruxeval.py`, `scripts/run_symbiote_v2_phase3_real_code.py`):** computes real full-vocabulary next-token `KL(P_base || P_variant)` in bits; where KL is not measured (e.g., `run_v66c`), receipts record `max_chat_kl_bits: null`, `chat_kl_measured: false`, and the routing pass-through rate instead of assigning `0.0`.
- **Verifier Disclosure Audit (`scripts/verify_cortex_v16.py`):** `cortex verify` now fails if any triggered methodological caveat (`D-*` tag) is missing from `CLAIMS_AUDIT.md`, and explicitly labels its summary as receipt integrity + thresholds + disclosures (not re-execution).
- **Auditable receipt re-sealing (`scripts/reseal_receipts.py`):** repairs post-seal metadata edits with a permanent `seal_history` (`experiment_rerun: false`) record.
- **Security hardening:** `safe_torch_load` (`weights_only=True`, eliminating pickle RCE in `fp32_sidebranch.py` and `live_cortex_chat.py`), DNS-rebinding `Host` + port-pinned `Origin` + static-asset allowlist + SSRF/no-redirect guard (`server/local_security.py`, `server/cortex_server.py`, `server/realtime_hook_server.py`, `server/model_adapters.py`), OS-enforced memory cap on Organ 16 (`_WindowsJobMemoryLimiter` / POSIX `RLIMIT_AS` in `cortex_lab/ncpu_coprocessor.py`), and fail-closed OBP HMAC authentication (`cortex_lab/organ_bus_protocol.py`).

---

## 4. Per-paper summary

| Paper | Web edition | Key corrections |
| --- | --- | --- |
| V (`v53–v57`) | [modular-anatomical-ai.html](https://jacksonjp0311-gif.github.io/cortex-artificial-cognition/modular-anatomical-ai.html) | `D-V53-P3`, `D-PARAMS-55B`, `D-KL-ASSIGNED`, Neural PCIe definition |
| VII (`v63–v64`) | [beyond-chain-of-thought-external-bbh.html](https://jacksonjp0311-gif.github.io/cortex-artificial-cognition/beyond-chain-of-thought-external-bbh.html) | `D-BBH4-TOOL`, `D-PARAMS-55B`, `D-KL-ASSIGNED`, `D-PREREG-TIMING` |
| VIII (`v65`) | [full-bbh27-blind-modular-brain.html](https://jacksonjp0311-gif.github.io/cortex-artificial-cognition/full-bbh27-blind-modular-brain.html) | `D-BBH27-COVERAGE`, `D-PARAMS-55B`, `D-KL-ASSIGNED` |
| IX (`v66`) | [neural-cpu-algebraic-coprocessor.html](https://jacksonjp0311-gif.github.io/cortex-artificial-cognition/neural-cpu-algebraic-coprocessor.html) | `D-NCPU-TOOL`, `D-CRUXO-INTERPRETER`, `D-CRUXI-PASS4`, `D-KL-ASSIGNED` |
| X (`v67`) | [symbiotic-artificial-cognition.html](https://jacksonjp0311-gif.github.io/cortex-artificial-cognition/symbiotic-artificial-cognition.html) | `D-NCPU-TOOL` (75.93% is tool-augmented), `D-CRUXI-PASS4` (84.0% uses execution feedback), `D-PREREG-TIMING`, `D-KL-ASSIGNED` |
| XI (`v68`) | [symbiotic-artificial-cognition-v2.html](https://jacksonjp0311-gif.github.io/cortex-artificial-cognition/symbiotic-artificial-cognition-v2.html) | `D-PREREG-6A`, `D-HUMANEVAL-ORACLE`, `D-PREREG-TIMING`, `D-KL-ASSIGNED` |
| XII (`v69`) | [living-modular-intelligence-v3.html](https://jacksonjp0311-gif.github.io/cortex-artificial-cognition/living-modular-intelligence-v3.html) | `D-ORGAN18-CALIBRATION`, `D-OBP-SYNTHETIC`, `D-RECEIPTS-INTEGRITY` |
| XIII (`v70.0` - `v70.2`) | [quantized-weight-space-surgery.html](https://jacksonjp0311-gif.github.io/cortex-artificial-cognition/quantized-weight-space-surgery.html) | **Post-charter compliant:** standalone pre-execution preregistrations (`278ebb3`, `37c810d`, `b4b24e5`), 100% public HF checkpoints on CPU (`0 MB` GPU), measured full-vocab KL &amp; multi-token `model.generate()`, honest `PARTIAL_PASS` verdicts with all failed checks named explicitly (`T2/T3/C1/C2/G3A/G3B`). |
| XIV (`v71.0` - `v71.3`) | [anisotropic-lattice-quantization.html](https://jacksonjp0311-gif.github.io/cortex-artificial-cognition/anisotropic-lattice-quantization.html) | **Post-charter compliant:** four standalone pre-execution preregistrations (`4ff1580`, `d5b9eb4`, `c73bff7`, `bc9cc74`), 100% public HF checkpoints + real third-party HF `r=16` PEFT LoRA (`9mark9/fin-lora-news-qwen2.5-1.5b`) on CPU (`0 MB` GPU), explicit side-by-side Workflow A (`BF16 + LoRA -> 4-bit`) vs. Workflow B (in-place 4-bit-only) + Stochastic Rounding (`SR`) + 1D Sigma-Delta + StayPolish hierarchy (`v71.1` `4/4 PASS` `939792a6`, `v71.3` `7/7 PASS` `d2fd7340` incl. 45-deg overlap &amp; 70B cost model), honest `PARTIAL_PASS` verdicts naming every falsified sub-check (`B1` continuous `SEFQ`, `P2` held-out 1.6x ceiling from 2% SwiGLU tail), plus explicit `N = 24` accuracy ceiling caveat. |
| Tool (`v72.0` - `v72.1`) | [merge-gguf.html](https://jacksonjp0311-gif.github.io/cortex-artificial-cognition/merge-gguf.html) | **Post-charter compliant (`4/4 PASS`, `23e4f82cb85e6893`):** end-to-end binary `.gguf` in-place LoRA merger verified on public `bartowski/Qwen2.5-1.5B-Instruct-GGUF` (`Q4_K_M`, 196 tensors `168 Q4_K + 28 Q6_K`) + `9mark9/fin-lora-news-qwen2.5-1.5b` on pure CPU (`0 MB` GPU) in both full-vocab eval (`163.9x` SR / `124.8x` SR-Stay KL cut) and live `llama-server.exe` (`138.6x` SR / `104.7x` SR-Stay 3-class KL cut, `47.8 tok/s`). `v72.1` adds `mse_opt` scale gating &amp; signed-zero MXFP4 (credited to `Blackfrost-AI/Ablagent v0.2.0`), headroom-bounded `--mode sr-hb`, and `--mode bilateral`. Explicitly documents Workflow A vs. B boundary, `N = 24` accuracy ceiling caveat, and AWQ/SmoothQuant pre-scaled vendor GGUF incompatibility (with built-in overflow guard). |
| XV (`v73.0` - `v73.1`) | [bilateral-curvature-lattice.html](https://jacksonjp0311-gif.github.io/cortex-artificial-cognition/bilateral-curvature-lattice.html) | **Post-charter compliant:** two standalone pre-execution preregistrations (`5078794`, `d02d955`), 100% public HF checkpoints (`bartowski/Qwen2.5-1.5B-Instruct-GGUF`, `Qwen/Qwen2.5-1.5B-Instruct`, `9mark9/fin-lora-news-qwen2.5-1.5b`) on pure CPU (`0 MB` GPU), generous attribution to `Blackfrost-AI/Ablagent v0.2.0` (Apache-2.0). Reports initial `v73.0` `2/4 PASS` (`PARTIAL_PASS`, `72eefcd018c41435`) verbatim naming both missed checks (`P1` 7/8 PASS with OOD/Nearest `1.187x` vs `1.15x`; `P3` FAIL exposing the `8.7x` fine-block overflow surge in unclamped `sr-hb`), plus honest falsifications of naive `SR_Telescope` (`2.96x` frob / `7.3x` `gen_KL` blowup) and `Joint Bilateral` on sub-`0.08h` deltas (`1.98%` ret), followed by `v73.1` headroom-bounded `sr-hb` cure (`2/2 PASS`, `c25574cc4e085de8`). |
| XVI (`v74.0` - `v74.1`) | [unified-4bit-plasticity.html](https://jacksonjp0311-gif.github.io/cortex-artificial-cognition/unified-4bit-plasticity.html) | **Post-charter compliant:** two standalone pre-execution preregistrations (`1c35277`, `6515a61`), 100% public HF checkpoints on pure CPU (`0 MB` GPU), explicit attribution to `Blackfrost-AI/Ablagent v0.2.0` (Apache-2.0). Reports `v74.0` (`379d6ff9e641a5a1`, `0/4` group pass, `23/27` sub-checks PASS) verbatim naming every miss (`U1` Woodbury `0.346` vs `0.32`, `U2` exposing `8.2x` `V_r` task-input deflection, `U3` `CubeSR` `fin_KL` distribution trade-off, `U4` `91.34%` vs `92%` ret at `20.4x` curv energy &amp; `4.90x` `gen_KL`), followed by `v74.1` (`fb5cdd7c0662f6a1`, `1/2 PASS`: **`V1` FULL `8/8 PASS`** across all 98 matrices with Trilateral `[U_r, V_mu, V_r]` locking; `V2` `4/7` sub-checks naming `88.14%` vs `92%` retention capacity trade-off). |
| XVII (`v75.0`) | [sleep-consolidated-4bit-training.html](https://jacksonjp0311-gif.github.io/cortex-artificial-cognition/sleep-consolidated-4bit-training.html) | **Post-charter compliant (`3/3` groups, `22/22` checks `PASS`, `dac2c140b8ee9683`):** standalone pre-execution preregistration (`9884623`), 100% public HF checkpoints and benchmarks (`bartowski/Qwen2.5-1.5B-Instruct-GGUF`, `openai/gsm8k`, `openai/openai_humaneval`, `truthfulqa/truthful_qa`, `basicv8vc/SimpleQA`, `Salesforce/wikitext`) on pure CPU (`0.0 MB` GPU), real binary `.gguf` disk patch &amp; bit-exact reload (`986,048,768` B 1:1, `max_abs_dequant_diff=0.0`), explicit disclosure of 48-item `TruthfulQA MC1` variance (`33.3%` vs `37.5%` QLoRA / `35.4%` BF16), upper-half 28-matrix short-horizon (`12`-step) scope, and transient BF16 CPU compute view vs fused GPU kernels. |

PDF and LaTeX sources of the papers are **not** edited retroactively. Read them together with this errata.

---

## 5. Reproducibility requirements

What you can and cannot reproduce today:

| Layer | What it checks | Requirements |
| --- | --- | --- |
| `cortex verify` (CPU, CI) | **Integrity only.** Committed receipt JSON hashes, threshold comparisons on the committed numbers, version and docs sync. No model is loaded and no evaluation is re-run. | Python ≥ 3.10, `pip install -e .` |
| `pytest tests` (CPU) | SDK invariants, sandbox security, server endpoints, X-Ray parsing. | `pip install -e .` + `pytest` |
| X-Ray forensics | Real end-to-end on public checkpoints over HTTP Range. | `pip install -e ".[xray]"`, network access |
| Paper XIII CPU experiments (`v70.0` - `v70.2`) | Real end-to-end quantized surgery, live forward-pass KL, GGUF Q4_K, X^T X covariance, and multi-token `model.generate()`. | Pure CPU (`0 MB` GPU VRAM), public HF checkpoints (`DeepSeek-V4.1-Flash-1214`, `Qwen2.5-1.5B-Instruct`, `SmolLM2-1.7B-Instruct`, `Qwen2.5-7B-Instruct`), `>= 20 GB` RAM for 7B arm. |
| Paper XIV CPU experiments (`v71.0` - `v71.3`) | Real end-to-end Coherent-Bias boundary, third-party HF `r=16` LoRA absorption in MXFP4/Q4_K, 7B master-weight-free 3-step sequential `Q4_K`, 45-deg overlap &amp; 70B cost model, and multi-depth SwiGLU pullback Jacobians. | Pure CPU (`0 MB` GPU VRAM), public HF checkpoints + `9mark9/fin-lora-news-qwen2.5-1.5b`, `>= 20 GB` RAM for 7B arms. |
| `cortex merge-gguf` (`v72.0`) | Real end-to-end binary `.gguf` in-place LoRA merge + full-vocab &amp; live `llama-server` evaluation (`scripts/run_v72_0_gguf_inplace_merger_proof.py`). | Pure CPU (`0 MB` GPU VRAM), `pip install -e ".[xray]"`, public `bartowski/Qwen2.5-1.5B-Instruct-GGUF` + `9mark9/fin-lora-news-qwen2.5-1.5b` (+ optional `llama-server` binary for Step 3). |
| Paper XVII CPU experiments (`v75.0`) | Real end-to-end 7-arm 4-task real-backprop continual learning + binary `.gguf` disk patch &amp; bit-exact reload (`scripts/run_v75_0_sleep_4bit_training_proof.py`). | Pure CPU (`0.0 MB` GPU VRAM), `pip install -e ".[xray]"` + `torch`/`transformers`/`datasets`, 100% public HF checkpoints (`bartowski/Qwen2.5-1.5B-Instruct-GGUF`, `Qwen/Qwen2.5-1.5B-Instruct`) and public datasets (`gsm8k`, `openai_humaneval`, `truthful_qa`, `SimpleQA`, `wikitext`). |
| GPU experiments, Papers V–XII | Re-running the actual evaluations. | (a) A GPU or unified-memory machine (the originals ran on 128 GB unified memory with a Radeon 8060S). (b) Public HF checkpoints: `Qwen/Qwen2.5-1.5B-Instruct`, `Qwen/Qwen2.5-7B-Instruct`, `state-spaces/mamba-130m-hf`, `HuggingFaceTB/SmolLM2-1.7B-Instruct`, `allenai/OLMo-2-0425-1B-Instruct`. (c) **Local-only artifacts not in this repository:** the `Qwen4-35B-A3B-Q4_K_M` GGUF shards and `llama-server`, expected under `~/.gemini/antigravity/scratch/qwen4-cortex-v1`; models under `~/PEGASUS/models`; and forged checkpoints under `models_forged/` (gitignored). (d) The official BBH / HumanEval / CRUXEval files in `data/external_benchmarks/`. |

Until the local-only artifacts are published, or replaced by public checkpoints with documented paths, the Qwen4-based results (Papers V, VII–XII) are **not independently reproducible** from this repository alone. Results on the public 130M–7B hosts can be reproduced by anyone who points the scripts' model paths at the HF checkpoints above.

---

*This errata is versioned with the repository. Corrections to it are welcome via GitHub issues or pull requests.*
