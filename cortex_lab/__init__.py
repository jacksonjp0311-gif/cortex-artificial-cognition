"""
CORTEX Lab (`cortex_lab`) — Open Glass-Box Neural Engineering SDK & CLI
=======================================================================
Modular core engines powering CORTEX Studio (v19.0.0):
  - `cortex_lab.spectral`  : Full-Rank (N > d) Spectral MRI, L19 OOD Truth Self-Verifier & L27.mlp Diagnostics
  - `cortex_lab.kfac`      : Dual-Domain Bilateral K-FAC (12-Industry 7.61B 0.0000 Amnesia) & 5x5 Organ Atlas
  - `cortex_lab.cartridge` : Open .ctx Forge, Zero-Hook Nullspace zM+b Baking & Staggered Trust-Region Mix
  - `cortex_lab.genesis`   : From-Scratch Transformer Creator (SwiGLU / True nGPT) & Architecture Modularity Lab
  - `cortex_lab.crucible`  : Adversarial Null Gatekeeper, Holm-Bonferroni FWER & Causal Non-Additivity Audit
  - `cortex_lab.architect` : Proposal-Gated AI Architect Co-Pilot (Local Qwen4-35B / Cloud BYOK)
"""

__version__ = "19.0.0"

from cortex_lab import architect, cartridge, crucible, device, genesis, kfac, spectral

__all__ = [
    "__version__",
    "device",
    "spectral",
    "kfac",
    "cartridge",
    "genesis",
    "crucible",
    "architect",
]
