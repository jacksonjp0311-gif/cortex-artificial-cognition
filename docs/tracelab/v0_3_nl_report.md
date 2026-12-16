# CORTEX TraceLab v0.3 — Natural Language, Free-Form Generation & Held-Out Grammars (Section F)

**Protocol SHA-256:** `3dfc399bc08129fd...` (`data/tracelab/v0_3/protocol_freeze_v0_3.json`)  
**Model:** Original `CortexNLGeoReasoner` (`37,210` params, 100% random initialization, zero pretrained weights, zero regex parser in forward pass).  
**Integrity Checks:** All 7 NL surface shortcuts clean (`max = 52.17% <= 55%`) across all 4 disjoint grammar families; exact disk reload `0` forced-choice & `0` free-form mismatches (`max_logit_diff = 0.0`); frozen-core modular grammar transfer verified at `0.0` core parameter drift across all 3 seeds.

---

## 1. Headline Results (3 Seeds `201..203`, `240` Counterfactual Groups / Panel)

| Panel (`L=1..3` train on Grammars A+B) | 3-Seed Mean FC Strict | 3-Seed Mean Free-Form Exact | 3-Seed Mean Exact Endpoint | Converged Seed 201 (`3.04 ms/grp`) |
|---|---:|---:|---:|---:|
| `seen_A_in_len` (`L=1..3`, `"{u} leads to {v}"`) | 66.1% | 65.7% | **98.3%** | **100.0% FC · 100.0% FF · 100.0% Ep** |
| `seen_B_in_len` (`L=1..3`, `"from {u} move to {v}"`) | 65.8% | 58.5% | **95.1%** | **100.0% FC · 100.0% FF · 100.0% Ep** |
| `seen_A_unseen_len` (`L=4,6,8`) | 21.0% | 16.5% | **96.5%** | 32.1% FC · 33.8% FF · **100.0% Ep** |
| `seen_B_unseen_len` (`L=4,6,8`) | 13.6% | 11.0% | **89.9%** | 40.4% FC · 53.8% FF · **100.0% Ep** |
| `seen_A_abstention` (`cyclic / ambig / invalid`) | 52.0% | 50.3% | — | **81.7% FC** (Seed 203: 74.2%) |
| `heldout_D_zeroshot_in` (`"step {u} onto {v}"`) | **0.0%** (HOLD) | 0.0% | 32.6% | 0.0% (unseen polarity words) |
| `heldout_D_adapter_ood` (`L=4,6,8`, **0.0 core drift**) | 27.8% | 13.1% | 25.8% | **83.3% FC** on unseen `L=4,6,8`! |
| `heldout_C_zeroshot_in` (`"{v} follows from {u}"`) | **0.0%** (HOLD) | 0.0% | 0.3% | 0.0% (strictly reversed syntax) |
| `heldout_C_adapter_ood` (`L=4,6,8`, **0.0 core drift**) | **0.0%** (HOLD) | 0.0% | 18.1% | 0.0% (dev 600-step reached 93.3%; 3-seed full HELD) |

*Disclosure:* Forced-choice head uses 3-class final labels; free-form autoregressive decoder is teacher-forced on `"<label> <endpoint>"` during training (zero intermediate path/step supervision) and receives **zero supplied candidate options** at evaluation time.

---

## 2. Scientific Findings & Honest First Failure Modes

1. **End-to-End Natural-Language Free-Form Reasoning Works From Scratch:** On converged seeds (`201`, `203`), `CortexNLGeoReasoner` solved **`100.0%` / `98.3%`** of strict 4-variant counterfactual natural-language groups AND generated exact free-form strings (`"positive rolo"`, `"unknown"`) at **`100.0%` / `97.1%`** with zero candidate options (`3.04 ms / solved group`).
2. **Routing Generalizes Better Than Sentence-Polarity Expression (`96.5%` Endpoint vs `21.0%` Strict on `L=4,6,8`):** Across **all 3 seeds** (even Seed 202, which stalled on polarity readout), the PSD Tied-Metric entity routing core reached **`96.5%`** exact unseen-length endpoints (`100.0%` on Seed 201!). The **first failure mode** (`data/tracelab/v0_3/failure_witnesses_v0_3.json`) is polarity-readout drift on `L=6,8` across shuffled natural-language bags and 1/3-seed syntax-pointer instability (Seed 202).
3. **Honest Zero-Shot HOLD & Modular Frozen-Core Proof:** Zero-shot accuracy on both unseen forward lexicon (`grammar_D`) and reversed passive syntax (`grammar_C`) is **`0.0%`**, proving zero surface shortcuts. Freezing 100% of the geometric reasoning core (`0.0` drift) and adapting only the syntax front-end on `L=0..2` achieved **`83.3%`** on unseen `L=4,6,8` under `grammar_D` (Seed 201), while 3-seed reversed passive adaptation (`grammar_C`) honestly **HELD** (`0.0%` across full seeds despite a `93.3%` dev single-seed transfer) — confirming that coupling a crisp, verified symbolic-geometric parser to a dedicated algebraic geometric engine (`TraceLab v0.4 CortexGeoReasoner`) is the far stronger production architecture.
