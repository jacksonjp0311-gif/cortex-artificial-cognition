# CORTEX TraceLab v0.2 — One-Page Decision Memo for James Paul Jackson

**Protocol SHA-256:** `805bf35daf1cface...` (`data/tracelab/v0_2/protocol_freeze.json`)  
**Runtime & Hardware:** 5 deterministic training seeds (`101..105`) × 8 matched arms × `1,000` frozen counterfactual groups per primary panel on CPU (`1` thread, `2,813.9 s`, peak RAM `209.03 MiB`, `44` SHA-256 sealed files).  
**Integrity Checks:** Dual independent exact oracles (`100.0%` agreement), all 8 shortcut baselines `<= 52.7%` across all 3 primary families (`<= 55%` clean gate), fresh disk reload `0` mismatches across all 40 checkpoints.

---

## 1. Headline Empirical Scoreboard (5-Seed Mean, Unlabeled Bag, Zero Supplied Stage Order)

| Arm (`38,400` examples/seed, matched updates) | Params | In-Len (`L=1..3`) | Unseen (`L=4,6,8`) | Exact Endpoint | Same-Sign Endpoint | Unseen Fork Family | Row Perm | Abstain (`C/A/I`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`paired_only` (PSD Tied-Metric + Counterfactual Pairs)** | **5,067** | **99.98%** | **93.68%** | **99.08%** | **99.28%** | **98.40%** | **100.0%** | **99.33%** |
| `task_only` (PSD Tied-Metric, Standard CE) | 5,067 | 99.88% | 87.02% | 98.62% | 98.38% | 97.04% | 100.0% | 99.30% |
| `paired_plus_geom` (PSD + Aux Rename-Cosine — **HOLD**) | 5,067 | 59.9% | 19.20% | 32.7% | 32.7% | 39.6% | 100.0% | 59.9% |
| `geom_only` (Aux Rename-Cosine — **HOLD**) | 5,067 | 0.1% | 0.08% | 4.9% | 5.1% | 0.0% | 100.0% | 0.2% |
| `equal_budget_transformer` (3-Layer Pre-LN) | 6,035 | 1.5% | 0.76% | 2.4% | 2.2% | 0.72% | 100.0% | 0.0% |
| `untied_qk_ablation` (Untied `W_q, W_k` Saddle Trap) | 6,091 | 1.1% | 0.68% | 1.0% | 1.3% | 0.9% | 100.0% | 0.4% |
| `position_only_reader` | 7,115 | 0.2% | 0.22% | 4.6% | 4.9% | 0.12% | 97.3% | 0.5% |
| `shuffled_edge_control` | 5,067 | 0.1% | 0.04% | 5.5% | 5.9% | 0.10% | 98.8% | 1.6% |

---

## 2. Paired Bootstrap & Causal Intervention Proof (Section D & E)

- **Paired Counterfactual Training vs. Standard CE (`paired_only - task_only`, unseen `L=4,6,8`):** **`+6.66 pp`**, 95% graph-resampled CI **`[+5.76, +7.56] pp`**, `p_holm = 0.0015`. Clears the `+2.0 pp` lower-95% gate cleanly and lifts unseen-length strict groups past the `90%` threshold (**`93.68%`**).
- **Architectural Discovery — PSD Tied-Metric vs. Untied `Q/K` Bilinear Saddle (`task_only - untied_qk_ablation`):** **`+86.34 pp`**, 95% CI **`[+85.38, +87.32] pp`**, `p_holm = 0.0020`. Independent random `W_q, W_k` (`6,091` params) trap all 5 seeds in a 3rd-order bilinear symmetry saddle (`E[u^T W_q^T W_k u] = 0`); tying `q = P(h), k = P(E[src])` (`5,067` params, 100% random init) guarantees `||P u||^2 > 0` on update #1.
- **Vs. Equal-Budget Transformer (`task_only - equal_budget_transformer`):** **`+86.26 pp`**, 95% CI **`[+85.28, +87.24] pp`**, `p_holm = 0.0020`.
- **Section D Pre-Committed Causal Interventions (`paired_only`, 5-seed mean):**
  - Path-state swap (sign flip): **`95.00%`** flipped sign, **`99.06%`** reached exact new endpoint.
  - Same-sign path-state swap: **`95.86%`** preserved sign while **`98.75%`** reached exact new endpoint.
  - Irrelevant swap preserved **`96.41%`** vs. matched random perturbation **`18.83%`**; `zero_steps = 0.0%`; `shorter_loop = 0.0%`; sham drift `<= 2.1e-5` float32 `einsum` precision (`0` decision flips).
  - **Collapsed-State Test:** Mean cosine between `h_final` of distinct same-sign paths = **`-0.0089`** (`any_seed_collapsed = False`) — zero representational collapse.

---

## 3. Honest Negative Findings (HOLDs) & Decision

- **HOLD on Auxiliary Rename-Equivariance Cosine Loss (`geom_only = 0.08%`, `paired_plus_geom = 19.20%`):** Both arms severely degraded performance relative to `task_only` (`-86.94 pp` and `-67.82 pp`, `p_holm = 0.0015`) because enforcing rename-equivariance cosine alignment before routing lock collapsed entity representations across multiple seeds.
- **DECISION:** **DROP** the auxiliary rename-equivariance cosine loss and **PROMOTE** the simpler, verified **`paired_only` PSD Tied-Metric Recurrent Reader** (`93.68%` unseen `L=4,6,8`, `99.08%` exact endpoint, `98.40%` fork family, `99.33%` abstention, `100.0%` permutation consistency) into **TraceLab v0.3 (Natural Language & Held-Out Grammars)** and **TraceLab v0.4 (`CortexGeoReasoner` Multi-Relation Signed Algebra Gen 1 → Gen 3)**.
