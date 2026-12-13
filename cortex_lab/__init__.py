"""
CORTEX Lab (`cortex_lab`) — Open Glass-Box Neural Engineering SDK & CLI
=======================================================================
Foundational glass-box engines powering CORTEX Studio (v22.0.0):
  - `cortex_lab.device`    : Universal Compute Switcher (Auto / ROCm / CUDA / MPS / CPU)
  - `cortex_lab.pulseflow` : PulseFlow Computational Homeostasis Governor, TDR Guard & GPU Canary
  - `cortex_lab.spectral`  : Full-Rank Spectral MRI, Sun-et-al. Outlier/Z-Score Audit & 35B MoE Atlas
  - `cortex_lab.kfac`      : Eviction-Safe Bilateral K-FAC, Post-Fold Leak Verify & OPLoRA Contrast
  - `cortex_lab.cartridge` : Open .ctx Forge, Tri-Family Zero-Hook Baking (Exact Post-RMSNorm Secant)
  - `cortex_lab.sae`       : Top-K SAE Disentanglement, 4-Quadrant Signed Q++/Q-- Split & 0-Hook Baking
  - `cortex_lab.verifier`  : Mid-Layer Tri-Domain Validity Probe, 2D (t_G, t_P) & Prefix-Shared PRM Beam
  - `cortex_lab.genesis`   : From-Scratch Transformer Creator (Pre-Norm / Post-Norm+QK / True nGPT + Riemannian K-FAC)
  - `cortex_lab.crucible`  : Adversarial Null Gatekeeper, Holm-Bonferroni FWER & Causal Non-Additivity Audit
  - `cortex_lab.architect` : Proposal-Gated AI Architect Co-Pilot (Local Qwen4-35B / Cloud BYOK)
"""

__version__ = "22.0.0"

from cortex_lab import architect, cartridge, crucible, device, genesis, kfac, pulseflow, sae, spectral, verifier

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
]
