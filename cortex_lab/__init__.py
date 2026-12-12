"""
CORTEX Lab (`cortex_lab`) — Open Glass-Box Neural Engineering SDK & CLI
=======================================================================
Modular core engines powering CORTEX Studio (v18.0.0):
  - `cortex_lab.spectral`  : Full-Rank (N > d) Spectral MRI, L19 Answer-Commit Truth Probe & Curvature Vaults
  - `cortex_lab.kfac`      : Dual-Domain Bilateral K-FAC (12-Industry 7.61B 0.0000 Amnesia) & 5x5 Organ Atlas
  - `cortex_lab.cartridge` : Open .ctx Forge, Layer-Staggered Trust-Region Composition & Tri-Family Teleport
  - `cortex_lab.genesis`   : From-Scratch Transformer Creator & Architecture Modularity Lab
  - `cortex_lab.crucible`  : Adversarial Null-Control Verifier & Cryptographic Model Passports
  - `cortex_lab.architect` : Proposal-Gated AI Architect Co-Pilot (Local Qwen4-35B / Cloud BYOK)
"""

__version__ = "18.0.0"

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
