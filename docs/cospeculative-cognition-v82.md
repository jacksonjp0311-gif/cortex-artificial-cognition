# Paper XXIV: The Zipfian-MoE Parallel Block-Diffusion Speculative Horizon Law (`K* = 3`), 35B Bandwidth-Geometry Pareto & Zero-Thrash Prefix KV Physics (`CORTEX v82.0`)

- **Pre-Execution Preregistration Commit:** `88a1e22` ([`data/v82_0_preregistered_targets.json`](../data/v82_0_preregistered_targets.json))
- **Sealed 35B Bare-Metal Proof Receipt:** [`data/v82_0_cospeculative_cognition_proof.json`](../data/v82_0_cospeculative_cognition_proof.json) (`SHA-256: de381aa1baa30334`, **`ALL PREREGISTRATION GATES = PASS`**)
- **Hardware:** Bare-metal AMD Ryzen AI MAX+ 395 / Radeon 8060S (`64 GB` unified LPDDR5X, Windows Vulkan `llama-server b12977`)
- **Host Model:** `Qwen4-35B-A3B-CORTEX-v2-Q4_K_M` (`256` experts, `k = 8` active, `40` layers, `d = 2048`, `0` MTP tensors)
- **Parallel Block-Diffusion Drafter:** `dflash2-Qwen4-35B-A3B-Q8_0.gguf` (`411.15 MB`, Apache-2.0, `SHA-256: 1e439e77bc50babc...`)
- **Strict Repo Separation:** Zero `symbioteos` imports; strictly zero AI dashes.

---

## 1. Phase 0 Honest Kills Logged Before Final Runs

1. **Killed: Autoregressive `Qwen3.5-0.8B-Q4_K_M` Draft on `256E/8A` MoE** ([`data/pilotAB_cospeculative_z13_result.json`](../data/pilotAB_cospeculative_z13_result.json))
   - Despite a **100.000% bit-exact tokenizer match** (`248,077` vocab), sequential `K`-pass autoregressive `0.8B` drafting slowed `Qwen4-35B-A3B` to **`40.90 tok/s` (`0.89x` vs `45.93 tok/s` baseline)** because `K * t_ar` plus MoE expert union expansion outweighed its `alpha = 0.642` acceptance rate.
2. **Killed: `--backend-sampling` on Vulkan `b12977`**
   - Degraded decode (`45.14 tok/s`) and broke multi-turn KV prefix reuse (`MT_KV = 0.0%` vs `71.5%`).
3. **Killed: Static MoE Expert Pruning (`k = 8 -> 4`) as Primary Speed Mechanism** ([`data/pilotB2_moe_dflash2_pareto_35b.json`](../data/pilotB2_moe_dflash2_pareto_35b.json))
   - Static `k = 4` gave only `+7.2%` plain speedup (`46.19 -> 49.52 tok/s`) because dense layers, `lm_head`, and per-layer embeddings dominate active bytes, while damaging Slot-1 `2048-d` hidden-state geometry (`cos = 1.000000 -> 0.935751`).

---

## 2. Surviving Breakthrough: Zipfian-MoE Parallel Block-Diffusion Law (`R^2 = 0.9636`, Exact `K* = 3`)

Verifying `(1 + K)` tokens simultaneously on a `256`-expert MoE activates the Zipfian expert union:
$$E_{\text{uniq}}(K) = \sum_{e=1}^{256}\left(1 - (1 - p_e)^{1 + K}\right), \qquad S(K) = \frac{1 + K\,\bar{\alpha}(K)}{T_{\text{draft}}(K)/T_{\text{host}}(0) + f_{\text{dense}} + (1 - f_{\text{dense}})\,\frac{E_{\text{uniq}}(K)}{k}}$$

Because single-pass parallel block-diffusion (`DFlash-2 Q8_0`) avoids `O(K)` sequential draft passes while `E_uniq(K)` grows sub-linearly with `K`, effective throughput exhibits a sharp unimodal optimum at **`K* = 3`**, predicted by [`cortex_lab/moe_speculative_physics.py`](../cortex_lab/moe_speculative_physics.py) at **`R^2 = 0.9636`** (`RMSE = 0.0375`):

| Bare-Metal 35B Config | Mean Decode (6 Workloads) | Math | Code | JSON Receipt | Prose | Cold Prefill | Multi-Turn KV Hit | Slot-1 `2048-d` Cos | Canaries |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Baseline_v88_Q8KV` (`-ub 256`) | `45.72 tok/s` (`1.00x`) | `45.0` | `46.1` | `45.1` | `47.7` | `655.7` | `75.6%` | ref | N/A |
| `Plain_F16KV_k8` (`-ub 512`, `top_k=256`, `CR=256`) | `45.69 tok/s` (`1.00x`) | `45.4` | `45.8` | `45.3` | `47.1` | **`768.6`** | `75.6%` | `1.000000` | `3/6` |
| `DFlash2_Q8_K2` | `64.50 tok/s` (`1.41x`) | `74.5` | `61.4` | `68.4` | `53.6` | `733.3` | `75.6%` | `1.000000` | N/A |
| **`DFlash2_Q8_K3_Optimal` (`K* = 3`)** | **`72.45 tok/s` (`1.585x`)** | **`84.2`** | **`68.7`** | **`79.2`** | **`60.3`** | **`740.6` (`1.129x`)** | **`75.6%`** | **`1.000000`** | **`3/6` (0 loss)** |
| `DFlash2_Q8_K4` | `66.67 tok/s` (`1.46x`) | `81.4` | `59.0` | `77.1` | `54.6` | `742.4` | `75.6%` | `1.000000` | N/A |
| `DFlash2_Q8_K6` | `61.81 tok/s` (`1.35x`) | **`85.4`** | `55.4` | `68.2` | `40.6` | `740.0` | `75.6%` | `1.000000` | N/A |
| `Autoregressive Qwen3.5-0.8B` (Phase 0 Killed) | `40.90 tok/s` (`0.89x`) | `51.1` | `41.0` | N/A | `34.4` | `444.5` | `71.5%` | N/A | N/A |

- **Key Result:** **`DFlash-2 Q8_0 (K* = 3)` beats autoregressive `0.8B` drafting by `1.771x`** (`72.45` vs `40.90 tok/s`), lifts live `Qwen4-35B-A3B` decode by **`+58.5%` overall (`+87%` math, `+76%` JSON, `+49%` code, `+26%` prose)**, and keeps **`Slot1_2048d_cos = 1.000000`** bit-invariant!
