# CORTEX Paper XXI (v79.0): Register-Fused RDNA 3.5 LDS-LUT Escher Kernels, Key-Value Contrastive Zero-Bleed 4-Bit Sleep (80% -> 100%), and Live Hybrid Qwen4-35B-A3B `.escherdiff` Surgery

**Author:** James Jackson (CORTEX Independent AI Systems Research)  
**Hardware:** ASUS ROG Flow Z13 (AMD Ryzen AI MAX+ 395, Radeon 8060S `gfx1151`, Wave 32, ROCm 7.13 `hiprtc07013.dll`, 64 GB Unified VRAM)  
**Sealed Receipts:**
- Stage 1 (Native RDNA 3.5 HIP LDS-LUT Kernel): `evidence/paper21_v79_hip_lds_benchmark.json`
- Stage 2 (KV-Contrastive 4-Bit Sleep 1.5B + 7B): `evidence/paper21_v79_contrastive_sleep_proof.json` (`5/5 PASS`, `SHA: fe07ad5850fbb978`)
- Stage 3 (Live Isolated `Qwen4-35B-A3B` 4-Family Hybrid Surgery): `evidence/paper21_v79_qwen4_35b_live_proof.json` (`5/5 PASS`, `SHA: 23dc01dca6f5e803`, `.escherdiff SHA: d1b359d44fa829aa`)

![CORTEX Paper XXI Verified Scorecard](assets/paper21_v79_zero_bleed_hip_qwen4.svg)

---

## Abstract

Papers XIX and XX established O(1) Escher-Twist 2D polar quantization (`E4P`, `E3P`, `E2P`), sub-ULP trust-region absorption, softmax-centered KV caches, and portable `.escherdiff` patches, but left three open engineering and mathematical barriers: (1) Python/PyTorch eager gather still trailed native `rocBLAS FP16` GEMV on memory-bound decode, (2) value-only 4-bit sleep stalled at `4/5 (80.0%)` exact recall when sibling facts shared identical prompt tails (`28/192` vs `103/192`, `DRAIN-OMEGA-9` vs `OPS-NORTH-7`), and (3) `.escherdiff` had not yet been verified across all four native architectural families of a live 35B hybrid model (`GQA + DeltaNet SSM + Shared Expert FFN + Hyper-Connections`) inside `llama-server`.

Paper XXI resolves all three barriers and documents two honest negative roofline boundaries:

1. **Native RDNA 3.5 (`gfx1151`) Register-Fused FWHT64 + 1 KB LDS-LUT HIP Kernels:** Compiled in memory in `382.57 ms` (`15,568 B` HSACO via ROCm 7.13 `hiprtc`, zero external C++ toolchain). At `B = 1` memory-bound decode, fused `E4P` and bit-packed 3.0-bit `E3P` beat native `rocBLAS FP16` end-to-end across all five real `Qwen4-35B-A3B` and `Qwen2.5-7B` shapes by **`1.62x` to `5.64x`** (`10.4x` to `70.0x` faster than NF4) while cutting VRAM by **`3.76x` (`E4P`)** and **`4.92x` (`E3P`)**, peaking at **`180.94 GB/s`** sustained HBM bandwidth on `Qwen2.5-7B` `mlp_gate`. Honest boundary: at compute-bound `B = 16`, `rocBLAS FP16` WMMA tensor cores win (`0.66x` to `0.83x`).
2. **Key-Value Decoupling Law for Zero-Bleed 4-Bit Sleep (`80% -> 100%`):** Value-only sleep (`down_proj` / `o_proj`) cannot separate collinear pre-activation keys (`cos > 0.96`) on sibling prompts. Co-editing **Addressing Keys (`mlp.gate_proj` + `self_attn.q_proj`)** alongside **Values (`mlp.down_proj` + `self_attn.o_proj`)** with **Scale-Proportional Trust Regions** (`max_fro = rho_rel * ||W||_F`), **Exact Thin QR-SVD + Halving-Backtrack Absorption**, and **Salience-Anchored Contrastive Hard-Negative Digit-Margin Loss** breaks the `80%` ceiling on both scales:
   - `Qwen2.5-1.5B` (Paper XX Symbiote pack): **`5/5 (100.0%) EXACT`**, worst digit margin **`+1.50`**, `WT2 KL = 0.00796`, `2,535.7 KB` (`2.069%` flips), `0` shrunk scales, Zero-Trust `Sec = True`, bit-exact rollback.
   - `Qwen2.5-7B` (Paper XVIII confusable pack): **`5/5 (100.0%) EXACT`**, worst digit margin **`+6.625`** (`+6.62` to `+8.88`), `WT2 KL = 0.00261`, `8,677.6 KB` (`1.356%` flips), `0` shrunk scales, Zero-Trust `Sec = True`, bit-exact rollback.
3. **Live Isolated `Qwen4-35B-A3B` 4-Family Hybrid Surgery + Zero-Trust Rollback:** Absorbed all four Shard-3 hybrid families (`blk.39.attn_output`, `blk.38.ssm_out`, `blk.39.ffn_down_shexp`, `blk.38.hc_attn_up`) at `99.17%` to `99.94%` subspace retention (`0` shrunk scales) into a **`158.1 KB`** (`0.498%` flips) Zero-Trust `.escherdiff` (`SHA: d1b359d44fa829aa`), rejecting both tampered payloads and forbidden `token_embd.weight` poisoning. Live isolated `llama-server` Wake -> Sleep -> Rollback proved **Slot-1 `2048-d` hidden-geometry cosine `0.999946`**, `4/4` crucible preservation, `41.92 -> 41.04 tok/s` (`0.979x`, zero LoRA runtime tax), and **100% bit-exact 4.90 GB Shard-3 SHA-256 rollback** (`sha: 70d8ede707bb6c36`).
4. **Honest Roofline Finding on Hybrid DeltaNet Speculative Decode:** Live `llama-server` sweeps on `Qwen4-35B-A3B` showed `none` (`41.92 tok/s`, code `40.63 tok/s`) outperformed both `--spec-type ngram-mod` (`40.12 tok/s`, `0.957x`; code `33.71 tok/s`, `0.830x`) and `--spec-type ngram-map-k4v` (`39.03 tok/s`, `0.931x`; code `28.10 tok/s`, `0.692x`) because recurrent DeltaNet SSM state verification overhead outweighs short-horizon n-gram draft savings. Production defaults therefore remain `spec_type = none`.

---

## 1. Stage 1: Native RDNA 3.5 (`gfx1151`, Wave 32) Register-Fused LDS-LUT HIP Kernels

Implemented in `cortex_lab/escher_hip_kernel.py` (`escher_fwht64_fp16`, `escher_e4p_gemv_b1`, `escher_e4p_gemm_smallb`, and true 3.0-bit triplet-packed `escher_e3p_packed_gemv_b1`). The `256 x 2` FP16 polar codebook (`1,024 B` for `E4P`, `256 B` for `E3P`) is loaded once per workgroup into on-chip Local Data Share (LDS) SRAM and indexed directly by 1-byte (`E4P`) or 6-bit triplet-unpacked (`E3P`) codes while the 6-stage `H_64` Walsh-Hadamard transform runs in-LDS on activations (`parity_fwht64_max_err <= 0.000488`).

| Real Model Layer | Shape `(Out, In)` | `rocBLAS FP16` (`B=1`) | `E4P` E2E (`B=1`) | `E4P` vs `FP16` | `E3P` 3-Bit E2E (`B=1`) | `E3P` vs `FP16` | `E4P` vs `NF4` | VRAM Saved (`E4P` / `E3P`) | Peak BW (`E3P`) | `B=16` `E4P` vs `FP16` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen4-35B_attn_output` | `(4096, 2048)` | `0.2238 ms` | `0.0580 ms` | **`3.86x`** | `0.0539 ms` | **`4.15x`** | `33.9x` | `3.76x / 4.92x` | `80.59 GB/s` | `0.74x` (WMMA wins) |
| `Qwen4-35B_ssm_out` | `(2048, 4096)` | `0.2660 ms` | `0.0602 ms` | **`4.42x`** | `0.0542 ms` | **`4.91x`** | `33.0x` | `3.76x / 4.92x` | `70.41 GB/s` | `0.81x` (WMMA wins) |
| `Qwen4-35B_hc_attn_up` | `(8192, 256)` | `0.0968 ms` | `0.0599 ms` | **`1.62x`** | `0.0607 ms` | **`1.59x`** | `10.4x` | `3.76x / 4.92x` | `19.16 GB/s` | `0.66x` (WMMA wins) |
| `Qwen2.5-7B_o_proj` | `(3584, 3584)` | `0.3411 ms` | `0.0606 ms` | **`5.63x`** | `0.0605 ms` | **`5.64x`** | `47.5x` | `3.76x / 4.92x` | `102.79 GB/s` | `0.83x` (WMMA wins) |
| `Qwen2.5-7B_mlp_gate` | `(18944, 3584)` | `0.7676 ms` | `0.2170 ms` | **`3.54x`** | `0.1440 ms` | **`5.33x`** | `70.0x` | `3.76x / 4.92x` | **`180.94 GB/s`** | `0.67x` (WMMA wins) |

All five `E4P` and `E3P` fused kernels match the FP32 Hadamard reference within `max_abs_err = 0.00077` to `0.00277`.

---

## 2. Stage 2: Key-Value Decoupling Law & Contrastive Digit-Margin 4-Bit Sleep

### Why Value-Only 4-Bit Sleep Stalled at 80%

In Paper XVIII (`DRAIN-OMEGA-9` vs `OPS-NORTH-7`) and Paper XX (`28/192` vs `103/192`), editing only output projections (`mlp.down_proj`, `self_attn.o_proj`) repeatedly plateaued at `4/5 (80.0%)`. On sibling prompts with nearly identical suffixes, the frozen hidden keys entering `down_proj` and `o_proj` are nearly collinear (`cos > 0.96`), forcing a single linear output map to compromise between competing answer digits (`1` vs `2`, `7` vs `9`).

### Solution (`cortex_lab/contrastive_sleep_4bit.py` + `absorb_subulp_escher_2d_fast`)

1. **Key-Value Co-Editing:** Simultaneously adapt Addressing Keys (`mlp.gate_proj`, `self_attn.q_proj`) and Values (`mlp.down_proj`, `self_attn.o_proj`) across the top 3 layers so sibling queries rotate apart in pre-activation space before value readout.
2. **Contrastive Hard-Negative Digit-Margin Loss:** Explicitly penalize competing sibling digits (`max(0, m - (z_target - max_{j in H_t} z_j))`) alongside salience-weighted token CE and WikiText-2 KL anchoring.
3. **Scale-Proportional Trust Regions & Exact Thin QR-SVD:** Cap each matrix at `||dW||_F <= rho_rel * ||W||_F` so smaller attention heads (`q_proj`) never breach the `2.5%` global / `3.75%` per-tensor anti-poisoning flip budget, and absorb via exact `O((M+N)*r^2)` Thin QR-SVD + micro-chunked (`256`) halving-backtrack descent (`0` shrunk scales).

| Model & Pack | Exact Recall (Before -> After) | Worst Digit Margin | Mean NLL | WT2 PPL (Base -> Slept) | WT2 KL | `.escherdiff` Size & Flips | Shrunk Scales | Zero-Trust Audit & Rollback |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `Qwen2.5-1.5B` (Paper XX Symbiote) | `0/5` -> **`5/5 (100.0%)`** | `-8.00` -> **`+1.50`** | `2.7087 -> 0.1382` | `6.5174 -> 6.6613` | `0.00796` | `2,535.7 KB` (`2.069%`) | `0` | `Sec=True`, Tamper Blocked, Bit-Exact |
| `Qwen2.5-7B` (Paper XVIII Confusable) | `0/5` -> **`5/5 (100.0%)`** | `-9.97` -> **`+6.625`** | `3.7822 -> 0.0020` | `5.6550 -> 5.7203` | **`0.00261`** | `8,677.6 KB` (`1.356%`) | `0` | `Sec=True`, Tamper Blocked, Bit-Exact |

Every single individual fact on both models achieved exact string recall (`28/192`, `103/192`, `325.3 K`, `REJECT_FATAL_PHYSICS_FLAWS`, `9659.24 nm` on `1.5B`; `DRAIN-OMEGA-9`, `7492`, `QV-418`, `BOREAL-3B`, `OPS-NORTH-7` on `7B`), and XOR rollback restored `WT2 PPL` and `NLL` bit-for-bit (`WT2 KL = 0.0`).

---

## 3. Stage 3: Live Isolated `Qwen4-35B-A3B` 4-Family Hybrid Surgery & Security

Operating strictly on an isolated NTFS-hardlinked S1/S2 + copied Shard-3 work directory (verified distinct inode; production GGUF untouched) consuming a SHA-256-signed wake handoff (`sha: 7d45147698495d69`, zero `symbioteos` imports):

| Qwen4-35B-A3B Shard-3 Tensor | Architecture Family | Shape (`Q8_0`) | Subspace Retention | 4-Bit Flip Density | Shrunk Scales | Applied Rel. `||dW||_F` |
|---|---|---:|---:|---:|---:|---:|
| `blk.39.attn_output.weight` | GQA Attention Output | `(2048, 4096)` | `99.17%` | `0.375%` | `0` | `0.7120%` |
| `blk.38.ssm_out.weight` | Hybrid DeltaNet SSM | `(2048, 4096)` | `99.60%` | `0.563%` | `0` | `0.7447%` |
| `blk.39.ffn_down_shexp.weight` | Shared Expert FFN | `(2048, 512)` | `99.94%` | `1.370%` | `0` | `1.8758%` |
| `blk.38.hc_attn_up.weight` | Hyper-Connection Up | `(8192, 256)` | `99.19%` | `0.295%` | `0` | `0.6906%` |

- **Portable Patch:** `158.1 KB` (`161,927 B`, `1.626%` of base 4-bit codes, `0.498%` global flips, `SHA: d1b359d44fa829aa`).
- **Zero-Trust Security (`verify_escher_diff_security`):** Constant-time `hmac.compare_digest` SHA-256 check rejects tampered bytes; forbidden-tensor guard rejects re-hashed `token_embd.weight` injection; global (`<= 2.5%`) and per-tensor (`<= 3.75%`) anti-poisoning flip caps and `scales_shrunk == 0` enforced.
- **Live Isolated `llama-server` Metrics:**
  - Baseline: `Slot-1 dim = 2048`, Crucible `4/4 (100%)`, `41.92 tok/s` mean (`40.63 tok/s` code).
  - Slept (4 hybrid families patched, zero LoRA adapter overhead): `Slot-1 dim = 2048`, **min Slot-1 cosine `0.999946`**, Crucible `4/4 (100%)`, `41.04 tok/s` mean (`0.979x`).
  - Bit-Exact Shard-3 Rollback: **`True`** (`SHA-256 prefix: 70d8ede707bb6c36`).
- **Live Speculative Decode Roofline (`Qwen4-35B-A3B`):** `none` = `41.92 tok/s` (code `40.63`), `ngram-mod` = `40.12 tok/s` (`0.957x`, code `33.71`), `ngram-map-k4v` = `39.03 tok/s` (`0.931x`, code `28.10`).

---

## 4. Reproducibility & Security Commands

```bash
python -m cortex_lab.cli escher-hip-bench
python -m cortex_lab.cli escher-sec-audit evidence/paper21_v79_qwen4_35b_hybrid.escherdiff.json
python scripts/cortex_security_gate.py
pytest tests/test_v79_0_paper21_contrastive_and_security.py tests/test_v78_0_escher_kv_and_diff_patch.py
```

All CPU verification commands enforce `HIP_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1` (`0.0 MB` extra GPU VRAM).
