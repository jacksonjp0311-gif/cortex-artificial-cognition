# CORTEX TraceLab v0.4 — Production Evolved Geometric Reasoning Model (`CortexGeoReasoner` Gen 1 → Gen 2 → Gen 3)

**Protocol SHA-256:** `d33936483e21668a...` (`data/tracelab/v0_4/protocol_freeze_v0_4.json`)  
**Exported Production Runtime:** `data/tracelab/v0_4/cortex_georeasoner_gen3.npz` (`63,078 bytes` / `61.6 KiB`, Seed 301, **zero PyTorch dependency**, `< 2 ms` CPU pure-NumPy inference, `0/64` decision mismatches vs PyTorch, `max_logit_diff = 8.1e-6`).  
**Integrity Checks:** Dual independent exact multi-relation oracles (`100.0%` agreement), all 9 shortcuts (including `authority_hint` and `global_opposes_parity`) clean `<= 55.0%`, exact disk reload `0` mismatches, `0.0` base weight drift across all 3 Gen 3 seeds, `15` SHA-256 sealed files.

---

## 1. The Task: Multi-Relation Signed Algebra + Adversarial Authority Trap

Every unordered graph mixes three relation types (`LINKS (+1)`, `OPPOSES (-1)`, `ALIAS (+1)`), balanced terminals (`2 +1, 2 -1`), an explicit **authority suggestion (`expert claims +/-`)**, and exact-record-parity abstention (`cyclic`, `ambiguous`, `invalid`). Each counterfactual group contains **5 pre-split variants**: `base`, `relevant_flip`, `irrelevant_swap`, `both`, and `opposes_flip` (flips ONE edge `LINKS ↔ OPPOSES`, holding exact endpoint identical while inverting the final verdict). Training sees ONLY `L = 1..3` (plus `6%` `L = 0` gauge anchor) with neutral 50/50 hints. Evaluation spans unseen depths `L = 4, 6, 8, 10`, heavy chained negation (`min_opposes = 3`), **100% lying authority hints**, unseen fork decoys, and exact-parity abstention.

---

## 2. Three-Generation Evolution Scoreboard (3 Seeds `301..303` × `250` 5-Variant Groups / Panel)

| Architecture (`100%` Random Init) | Params | In-Len (`L=1..3`) | OOD `L=4,6,8,10` | Deep Multi-Negation | Lying Expert (`100%` Adv) | Unseen Fork Decoy | Abstain (`C/A/I`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `EqualBudgetTransformer` (3-Layer Pre-LN) | 43,147 | 0.5% | 0.1% | 0.3% | 1.9% | 0.3% | 4.4% |
| `Gen 1` (`CortexGeoReasoner-G1`, PSD+GRU) | 8,859 | 46.0% | 0.7% | 0.5% | 9.9% | 20.5% | 66.7% |
| `Gen 2` (`CortexGeoReasoner-G2`, H=2 PSD + `Z_2` + Cycle) | 10,046 | **98.5%** | 8.3% *(Ep 67.3%, s301 97.2%)* | 7.3% *(Ep 67.3%)* | 32.9% *(AUROC 0.950)* | 49.5% *(AUROC 0.956)* | **89.3%** |
| **`Gen 3` (`CortexGeoReasoner-G3`, 0-Drift FP32 Side-Branch)** | **13,178** | **96.8%** | **76.4%** *(s301 **98.8%**)* | **77.5%** *(s301 **99.6%**)* | **92.8%** *(s301 **100.0%**)* | **90.3%** *(s301 **100.0%**)* | **79.6%** *(s301 **91.1%**)* |

---

## 3. Verified Scientific & Engineering Discoveries

1. **Spontaneous Discovery of $Z_2$ Group Algebra (Zero Hardcoding, 3/3 Seeds):** All four relation polarity scalars start randomly positive (`+0.65 ± 0.08`). From final 3-class labels alone, **3/3 seeds** autonomously pushed `OPPOSES` across zero into the exact group inverse `-1` while keeping `LINKS`, `ALIAS`, and `STOP` at `+1`:
   - 3-Seed Mean Learned Parities: **`LINKS = +0.9892`**, **`ALIAS = +0.9386`**, **`STOP = +0.9823`**, **`OPPOSES = -0.9633`**.
   - *(Scientific note from earlier seed diagnostics: without the `L = 0` gauge anchor, Seed 303 spontaneously discovered the mathematically equivalent negative gauge `r → −r` where `LINKS/ALIAS = -1, OPPOSES = +1` compensated by `(-1)^L` depth parity on `L = 1..3`!)*
2. **Representation vs. Expression Dissociation & Native FP32 Side-Branch Unlock:** On `Gen 2`, Seed 301 & 302 ALREADY reached **`97.2%` / `90.0%`** exact unseen `L = 4, 6, 8, 10` endpoints zero-shot (trained ONLY on `L = 1..3`), while `answer_head(c_final)` suppressed long-chain answers as `UNKNOWN` (`0.0%` strict). Freezing **100.0%** of `Gen 2` (`base_max_weight_drift = 0.0`) and attaching a `3,132`-param zero-initialized FP32 side-branch trained on a disjoint dev stress pool unlocked **`+68.13 pp`** on `L = 4..10` (`95% CI [+65.20, +71.07] pp, p = 0.0005`), lifting Seed 301 to **`98.8%` `L4–10`, `99.6%` deep multi-negation, `100.0%` lying-expert immunity, `100.0%` unseen forks, and `91.1%` abstention**!
3. **Internal Self-Diagnostic Error Predictor (`ErrorRiskHead`, Unseen AUROC):** Reads only internal routing telemetry before answering and predicts imminent errors on unseen `Gen 2` panels at **`0.9562` AUROC** (`fork_decoy`), **`0.9502` AUROC** (`adversarial_authority`), and **`0.8541` AUROC** (`in_len`).
4. **Section D Pre-Committed Causal Interventions (`N = 96`, SHA `b892df56...`):**
   - Causal `Z_2` Parity Flip (`p_t → -p_t` mid-hop): **`100.0%` (`96/96`)** exact endpoint preserved while **`98.96%` (`95/96`)** flipped binary verdict!
   - Causal Entity State Swap (`h_t → donor`): **`98.96%` (`95/96`)** reached exact donor endpoint!
   - Sham intervention: **`0.0` exact logit diff**; `zero_steps_acc = 0.0%`.
5. **Honest Limits / HOLDs:** While Seed 301 cleared every single gate (`98.8%–100.0%`), 3-seed mean `L4–10` (`76.4%`) and `deep_multi_negation` (`77.5%`) sit below the strict `90%` 3-seed mean threshold due to Seed 303's lower `Gen 2` base endpoint routing (`14.8%` on `L4–10`, `-5.6 pp` clean regression on Seed 303 vs `0.0 pp` on Seed 301 and `+0.4 pp` on Seed 302). Stabilizing 100% seed-level `Gen 2` endpoint routing at `L=8..10` is the crisp next engineering target for `v0.5`.
