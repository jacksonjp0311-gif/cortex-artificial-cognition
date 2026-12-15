"""
CORTEX Lab (`cortex_lab`) — Open Glass-Box Neural Engineering SDK & CLI
=======================================================================
Foundational glass-box engines powering CORTEX Studio (v36.0.0 — Holographic Neural Observatory, P0/P1 Metric Parity, Matched-Odd Curvature & Multi-Hop Causal Bridge Edition):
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
  - `cortex_lab.circuits`           : Frontier 1 — Multi-Layer Top-K Transcoder DAGs (82.8%) & 28-Head Causal Compilation
  - `cortex_lab.scale35b`           : Frontier 2 — Pure-Python GGUF v3 Control Vectors, 27B–35B Text & Multimodal Vision Server
  - `cortex_lab.consolidation`      : Frontier 3 — Real-LLM 36-Skill Spectral Sleep (100% PASS), A-GEM Witness & Split-Anchor Gate
  - `cortex_lab.pretrain_telemetry` : Frontier 4 — Step-0 & Real Public Pythia 300B Pretraining Emergence Telescope
  - `cortex_lab.shift_audit`        : Frontier 5 — Myth-Proof Orthogonal (t_G + t_E_perp) Verifier (7/7 PASS) & Conformal OOD
  - `cortex_lab.ssm`                : Frontier 6 — Non-Transformer Selective State-Space (`GenesisSSM` / Pretrained Mamba-130M)
"""

import importlib

__version__ = "36.0.0"

# Stdlib-safe core modules (always available in zero-dependency CI verification)
from cortex_lab import architect, cartridge, crucible, device, genesis, kfac, pulseflow, sae, spectral, verifier

_LAZY_SUBMODULES = {
    "accessibility",
    "blind_crucible",
    "causal_audit",
    "circuits",
    "compiler",
    "consolidation",
    "discover",
    "observatory_metrics",
    "predictor",
    "pretrain_telemetry",
    "relational_disagreement",
    "scale35b",
    "selfforge",
    "shift_audit",
    "ssm",
    "trainer",
    "v36_multihop_bridge",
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
    "blind_crucible",
    "causal_audit",
    "circuits",
    "compiler",
    "scale35b",
    "consolidation",
    "discover",
    "observatory_metrics",
    "predictor",
    "pretrain_telemetry",
    "relational_disagreement",
    "selfforge",
    "shift_audit",
    "ssm",
    "trainer",
    "v36_multihop_bridge",
]
