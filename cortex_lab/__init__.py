"""
CORTEX Lab (`cortex_lab`) — Open Glass-Box Neural Engineering SDK & CLI
=======================================================================
Foundational glass-box engines powering CORTEX Studio (v69.0.0: The Neural CPU + Algebraic Coprocessor Architecture NCPU-1.0, Organ 16 Real Python CRUXEval, Law 18/19B/20, & 55.5B Full-27 BBH Breaking 70.44% Zero-CoT):
  - `cortex_lab.device`             : Universal Compute Switcher (Auto / ROCm / CUDA / MPS / CPU)
  - `cortex_lab.pulseflow`          : PulseFlow Computational Homeostasis Governor, TDR Guard & GPU Canary
  - `cortex_lab.spectral`           : Full-Rank Spectral MRI, Sun-et-al. Outlier Audit, NC Zero-Regime & Collapse-vs-Erasure Guard
  - `cortex_lab.kfac`               : Eviction-Safe Bilateral K-FAC, Post-Fold Leak Verify & OPLoRA Contrast
  - `cortex_lab.cartridge`          : Open .ctx Forge, Tri-Family Zero-Hook Baking (Exact Post-RMSNorm Secant)
  - `cortex_lab.sae`                : Top-K SAE Disentanglement, 4-Quadrant Signed Q++/Q-- Split & 0-Hook Baking
  - `cortex_lab.verifier`           : Mid-Layer Tri-Domain Validity Probe, 2D (t_G, t_P) & Prefix-Shared PRM Beam
  - `cortex_lab.genesis`            : From-Scratch Transformer Creator (Pre-Norm / Post-Norm+QK / True nGPT)
  - `cortex_lab.crucible`           : Adversarial Null Gatekeeper, Holm-Bonferroni FWER & Causal Non-Additivity Audit
  - `cortex_lab.architect`          : Proposal-Gated AI Architect Co-Pilot (Local Qwen4-35B / Cloud BYOK)
  - `cortex_lab.causal_audit`       : Full Multi-Token Scorer, Prefix-Balanced AntiSyco-32, Exact Remainder Decomposition & Symmetry Recovery
  - `cortex_lab.selfforge`          : Execution-Verified Self-Training (`Write -> Sandbox Verify -> float32 Master Delta Retraction -> Sleep`)
  - `cortex_lab.predictor`          : Matrix-Free Second-Order Curvature Predictor (`J_v + 0.5*H_vv` & Saturation Damping `gamma`)
  - `cortex_lab.accessibility`      : Cross-Family Knowledge Accessibility Triager (`Representation` vs `Computation` vs `Expression`, `Z_2^3` Orbit Recovery)
  - `cortex_lab.discover`           : Live 7-Stage Autonomous Scientific Discovery Engine (`Observe -> Hypothesize -> Predict -> Intervene -> Verify -> Explain -> Refine`)
  - `cortex_lab.relational_disagreement` : Disjoint $2^4$ Factorial Protocol, Paired Bootstrap 95% CIs, Abstention & Rational-Updating Controls
  - `cortex_lab.v36_multihop_bridge` : Non-Saturated 4-Entity 3-Hop Dual-Family Bridge, Matched-Odd Curvature Flattening & Multi-Radius Flip Forecasting
  - `cortex_lab.observatory_metrics` : P0/P1 Shared Divergence Metrics (`M`, `M_norm`, `D`, `X` over 153 ref pairs), 190-Pair Parity & Strict Request Guards
  - `cortex_lab.live_recorder`      : P2 Live Selective Recording, Bounded Ring-Buffer Capture, Cancellation & No-Op Parity Guard
  - `cortex_lab.causal_lab`         : P3 Interactive Reversible Sweeps, Pre-Committed Flip Forecasts & Scored Feature->Error Causal Graph
  - `cortex_lab.portability`        : P4 Clean-Subprocess Portability Verifier & Cryptographic Evidence Bundle Exporter
  - `cortex_lab.v37_offceiling_flips` : v37 Cross-Family OrthFlat & Truly Off-Ceiling 7.61B Strict Flip Suite
  - `cortex_lab.freeform_recovery`  : v38 Free-Form Non-Counterfactual Suppressed-Expression Triage & Recovery
  - `cortex_lab.analytical_laws`    : v39 Zero-Parameter Spherical RMSNorm Damping Law `gamma_perp(rho)` & LOFO-CV `N_crit` Scaling Law
  - `cortex_lab.trajectory_lab`     : v40 Multi-Step GSM8K Trajectory Materialization & Fork-Token Surgical Repair
  - `cortex_lab.phase_theory`       : v41 Spectral Packing Phase-Transition Theory (`C_geo = d*sqrt(L)/K`) & Interior Spherical Law
  - `cortex_lab.colin_blind_kit`    : v42 Turnkey Cross-Machine 35B Blind Crucible Protocol Kit (6 Adversarial Guards)
  - `cortex_lab.activation_cache`   : v42 Bounded LRU SHA-Keyed Disk Residual Cache (128 MB Cap, 5x-15x Speedup)
  - `cortex_lab.circuits`           : Frontier 1 — Multi-Layer Top-K Transcoder DAGs (82.8%) & 28-Head Causal Compilation
  - `cortex_lab.scale35b`           : Frontier 2 — Pure-Python GGUF v3 Control Vectors, 27B–35B Text & Multimodal Vision Server
  - `cortex_lab.consolidation`      : Frontier 3 — Real-LLM 36-Skill Spectral Sleep (100% PASS), A-GEM Witness & Split-Anchor Gate
  - `cortex_lab.pretrain_telemetry` : Frontier 4 — Step-0 & Real Public Pythia 300B Pretraining Emergence Telescope
  - `cortex_lab.shift_audit`        : Frontier 5 — Myth-Proof Orthogonal (t_G + t_E_perp) Verifier (7/7 PASS) & Conformal OOD
  - `cortex_lab.ssm`                : Frontier 6 — Non-Transformer Selective State-Space (`GenesisSSM` / Pretrained Mamba-130M)
  - `cortex_lab.frontier_xray`      : Zero-Download HTTP-Range Safetensors X-Ray v4.0 (SVD, Surgery alpha/R^2, Static Logit-Lens)
  - `cortex_lab.gguf_xray`          : Zero-Download HTTP-Range & Local Multi-Shard GGUF X-Ray v5.0 (16 GGML Formats + Cross-Format Safetensors<->GGUF)
  - `cortex_lab.cortex_graft_o2`    : Zero-Parser Exact D4 subset O(2) Cognitive Organ & Universal 43K Frozen Geometric Core (v45-v52)
  - `cortex_lab.cortex_organ_zm`    : Exact Cyclic-Ring Z_8 subset SO(2) Modular Conservation Organ (Tri-Arch 100%/100%/100%, v50-v51)
  - `cortex_lab.cortex_organ_affine`: Infinite Non-Abelian Aff(1, R) Continuous Lie-Group Organ & Out-of-Range Extrapolation (v52)
  - `cortex_lab.live_bus`           : Prefill-Hooked Live Autoregressive `model.generate()` Multi-Organ Bus & Active Halt Sentinel (v51)
  - `cortex_lab.xray_v6`            : Universal Zero-Download PEFT/LoRA QR-SVD, GGUF & Safetensors Auto-Forensics (v52)
  - `cortex_lab.organ_bus`          : RMSNorm-Invariant Composable Residual-Stream Organ Bus ("Universal Neural PCIe")
  - `cortex_lab.tracelab`           : TraceLab Genesis Geometric Reasoning Track (8.2K Pure-NumPy O(2)/D4 Engine)
  - `cortex_lab.cortex_organ_se2`   : Exact 2D Rigid-Body SE(2) Robotics Organ (100% Exact (x,y,h) 2x Horizon, v55-v57)
  - `cortex_lab.cortex_organ_bool`  : Exact Z_2 Causal Boolean DAG Organ (100% Shuffled Depth & Pearl do(flip), v55-v57)
  - `cortex_lab.cortex_organ_perm`  : Unbounded S_inf Householder Object-Swap Organ (100% L6-L10, v55-v57)
  - `cortex_lab.cognitive_bus`      : Zero-Mode 7-Organ Brain, Basal Ganglia Arbiter (152/152 = 100%) & Zero-Tax Organ 7 Shield (v56-v57)
  - `cortex_lab.organ_factory`      : DirectNoetherGroupFactory Discovering SE(2) from Raw Trajectories (2.20e-10 MSE, v55b-v57b)
  - `cortex_lab.cortex_organ_bool_recursive` : Complete 8-Gate Z_2 Recursive Bool Organ + Foreign Clause IGNORE (v59)
  - `cortex_lab.cortex_organ_se3`   : Exact 4x4 Homogeneous 3D Non-Abelian SE(3) Physics Organ + Discovered Core (v60-v62)
  - `cortex_lab.cortex_organ_gln`   : Contextual-Pointer Coupled 3-Vault Aff(3,R)/GL(4) Conservation & Fraud Organ (v60b)
  - `cortex_lab.live_cortex_chat`   : Single Dual-Mode Server Live Interactive Zero-Mode Brain Runtime (v58)
  - `cortex_lab.organ_factory_v2`   : Multi-Chart Noether Group Factory v2 (10^-14 MSE, 3/3 Poison Refusal, v61)
  - `cortex_lab.wild_sensory_socket`: Law C Shift-Invariant Direct Deep Wild Sensory Sockets & Unseen-Name Binding (v63-v64)
  - `cortex_lab.cortex_organ_dyck`  : Organ 10 Differentiable Free-Group F_4 Pushdown Stack (1,000/1,000 Google BBH Dyck, v63-v64)
  - `cortex_lab.cortex_organs_bbh_suite` : Organs 11-15 (BoolStack, Compound-BPE ArithStack, B^24 Interval, ObjCount, S_K PosetCSP) + Law 18 Blind OOD Arbiter (v65)
  - `cortex_lab.ncpu_coprocessor`   : NCPU-1.0 Formal Reference Architecture (Law 18 MPU, Law 19 BIOS, Organ 16 Sandboxed Python VM, Semantic Layer MRI, v66)
  - `cortex_lab.symbiote_bus`       : Cross-Species Symbiotic Bus, Transformer<->SSM Disagreement Auditor & Ocyroe Soft-Distill/Tree-Verify (v66)
"""

import importlib

__version__ = "69.0.0"

# Stdlib-safe core modules (always available in zero-dependency CI verification)
from cortex_lab import architect, cartridge, crucible, device, genesis, kfac, pulseflow, sae, spectral, verifier

_LAZY_SUBMODULES = {
    "accessibility",
    "activation_cache",
    "analytical_laws",
    "blind_crucible",
    "causal_audit",
    "causal_lab",
    "circuits",
    "cognitive_bus",
    "colin_blind_kit",
    "compiler",
    "consolidation",
    "contrastive_sleep_4bit",
    "cortex_graft_o2",
    "cortex_organ_affine",
    "cortex_organ_bool",
    "cortex_organ_bool_recursive",
    "cortex_organ_dyck",
    "cortex_organ_gln",
    "cortex_organ_perm",
    "cortex_organ_se2",
    "cortex_organ_se3",
    "cortex_organ_zm",
    "cortex_organs_bbh_suite",
    "discover",
    "escher_diff_patch",
    "escher_hip_kernel",
    "escher_kv_cache",
    "escher_polar_codec",
    "escher_rocm_bench",
    "fp32_sidebranch",
    "freeform_recovery",
    "frontier_xray",
    "gguf_xray",
    "live_bus",
    "live_cortex_chat",
    "live_recorder",
    "ncpu_coprocessor",
    "observatory_metrics",
    "open_ended_decoder",
    "organ_bus",
    "organ_factory",
    "organ_factory_v2",
    "paper26_wilson_benchmark",
    "periodic_full_attn_sleep",
    "phase_theory",
    "portability",
    "predictor",
    "pretrain_telemetry",
    "pythagorean_sleep_guard",
    "qwen4_organ_bridge",
    "qwen4_surgery",
    "relational_disagreement",
    "riemannian_bandgate_sleep",
    "scale35b",
    "selfforge",
    "shift_audit",
    "ssm",
    "symbiote_bus",
    "tracelab",
    "trainer",
    "trajectory_lab",
    "v36_multihop_bridge",
    "v37_offceiling_flips",
    "wild_sensory_socket",
    "wilson_loop_sleep_compiler",
    "xray_v6",
    "xray_v7",
}


def __getattr__(name: str):
    if name in _LAZY_SUBMODULES:
        return importlib.import_module(f"cortex_lab.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "__version__",
    "device",
    "pulseflow",
    "spectral",
    "kfac",
    "cartridge",
    "sae",
    "verifier",
    "genesis",
    "crucible",
    "architect",
    "accessibility",
    "activation_cache",
    "analytical_laws",
    "blind_crucible",
    "causal_audit",
    "causal_lab",
    "circuits",
    "cognitive_bus",
    "colin_blind_kit",
    "compiler",
    "scale35b",
    "consolidation",
    "discover",
    "escher_diff_patch",
    "escher_hip_kernel",
    "escher_kv_cache",
    "escher_polar_codec",
    "escher_rocm_bench",
    "fp32_sidebranch",
    "freeform_recovery",
    "frontier_xray",
    "live_recorder",
    "ncpu_coprocessor",
    "observatory_metrics",
    "open_ended_decoder",
    "phase_theory",
    "portability",
    "predictor",
    "pretrain_telemetry",
    "pythagorean_sleep_guard",
    "qwen4_organ_bridge",
    "qwen4_surgery",
    "relational_disagreement",
    "selfforge",
    "shift_audit",
    "ssm",
    "trainer",
    "trajectory_lab",
    "v36_multihop_bridge",
    "v37_offceiling_flips",
    "honest_eval",
    "kl_audit",
]
