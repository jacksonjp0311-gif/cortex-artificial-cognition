"""
CORTEX Lab (`cortex_lab`) — Open Glass-Box Neural Engineering SDK & CLI
=======================================================================
Modular core engines powering CORTEX Studio (v16.0.0):
  - `cortex_lab.spectral`  : Full-Rank (N > d) Spectral MRI & Layer Curvature Vaults
  - `cortex_lab.kfac`      : Recursive Bilateral K-FAC (A_perp + B_perp) Continual Learner
  - `cortex_lab.cartridge` : Open .ctx Cognitive Cartridge spec, Multi-Layer Fix B & +-alpha Mixer
  - `cortex_lab.genesis`   : From-Scratch Transformer Creator & Birth-of-Geometry Lab
  - `cortex_lab.crucible`  : Adversarial Null-Control Verifier & Cryptographic Model Passports
  - `cortex_lab.architect` : Proposal-Gated AI Architect Co-Pilot (Local Qwen4-35B / Cloud BYOK)
"""

__version__ = "16.3.0"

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
