"""
CORTEX Lab (`cortex_lab`) — Open Glass-Box Neural Engineering SDK & CLI
=======================================================================
Foundational glass-box engines powering CORTEX Studio (v25.0.0 — 6-Frontier Edition):
  - `cortex_lab.device`             : Universal Compute Switcher (Auto / ROCm / CUDA / MPS / CPU)
  - `cortex_lab.pulseflow`          : PulseFlow Computational Homeostasis Governor, TDR Guard & GPU Canary
  - `cortex_lab.spectral`           : Full-Rank Spectral MRI, Sun-et-al. Outlier/Z-Score Audit & 35B MoE Atlas
  - `cortex_lab.kfac`               : Eviction-Safe Bilateral K-FAC, Post-Fold Leak Verify & OPLoRA Contrast
  - `cortex_lab.cartridge`          : Open .ctx Forge, Tri-Family Zero-Hook Baking (Exact Post-RMSNorm Secant)
  - `cortex_lab.sae`                : Top-K SAE Disentanglement, 4-Quadrant Signed Q++/Q-- Split & 0-Hook Baking
  - `cortex_lab.verifier`           : Mid-Layer Tri-Domain Validity Probe, 2D (t_G, t_P) & Prefix-Shared PRM Beam
  - `cortex_lab.genesis`            : From-Scratch Transformer Creator (Pre-Norm / Post-Norm+QK / True nGPT)
  - `cortex_lab.crucible`           : Adversarial Null Gatekeeper, Holm-Bonferroni FWER & Causal Non-Additivity Audit
  - `cortex_lab.architect`          : Proposal-Gated AI Architect Co-Pilot (Local Qwen4-35B / Cloud BYOK)
  - `cortex_lab.circuits`           : Frontier 1 — Multi-Layer Top-K Transcoder DAGs & Causal Circuit Faithfulness
  - `cortex_lab.scale35b`           : Frontier 2 — Pure-Python GGUF v3 Control Vectors & Live 27B–35B Steering Server
  - `cortex_lab.consolidation`      : Frontier 3 — Long-Horizon 100-Task Spectral Sleep Consolidation & T* Bound
  - `cortex_lab.pretrain_telemetry` : Frontier 4 — Step-0 Pretraining Emergence Telescope & Polarity Phase-Flip
  - `cortex_lab.shift_audit`        : Frontier 5 — Adversarial OOD Shift Lab, Post-Pivot 2D Verifier & Conformal OOD
  - `cortex_lab.ssm`                : Frontier 6 — Non-Transformer Selective State-Space (`GenesisSSM` / Mamba)
"""

import importlib

__version__ = "25.0.0"

# Stdlib-safe core modules (always available in zero-dependency CI verification)
from cortex_lab import architect, cartridge, crucible, device, genesis, kfac, pulseflow, sae, spectral, verifier

_LAZY_SUBMODULES = {
    "circuits",
    "consolidation",
    "pretrain_telemetry",
    "scale35b",
    "shift_audit",
    "ssm",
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
    "circuits",
    "scale35b",
    "consolidation",
    "pretrain_telemetry",
    "shift_audit",
    "ssm",
]
