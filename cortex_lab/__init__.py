"""
CORTEX Lab (`cortex_lab`) — Open Glass-Box Neural Engineering SDK & CLI
=======================================================================
Modular core engines powering CORTEX Studio (v20.0.0):
  - `cortex_lab.spectral`  : Full-Rank Spectral MRI, 35B MoE 4-Channel Probe & L19/L27 Truth Seam Diagnostics
  - `cortex_lab.kfac`      : Dual-Domain Bilateral K-FAC (12-Industry 7.61B/1.5B/Llama) & 5x5 Organ Atlas
  - `cortex_lab.cartridge` : Open .ctx Forge, Frozen Cross-Family Zero-Hook zM+b Baking & Trust-Region Mix
  - `cortex_lab.genesis`   : From-Scratch Transformer Creator (SwiGLU / True nGPT 10.85x K-FAC Synergy)
  - `cortex_lab.crucible`  : Adversarial Null Gatekeeper, Holm-Bonferroni FWER & Causal Non-Additivity Audit
  - `cortex_lab.architect` : Proposal-Gated AI Architect Co-Pilot (Local Qwen4-35B / Cloud BYOK)
"""

__version__ = "20.0.0"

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
