"""
CORTEX Lab (`cortex_lab`) — Open Glass-Box Neural Engineering SDK & CLI
=======================================================================
Modular core engines powering CORTEX Studio (v21.0.0):
  - `cortex_lab.spectral`  : Full-Rank Spectral MRI, 35B MoE N=1,024 / C0-C3 & Tri-Domain Validity Axis
  - `cortex_lab.kfac`      : Dual-Domain Bilateral K-FAC (Qwen2 / Llama / OLMo-2) & 5x5 Organ Atlas (94.36%)
  - `cortex_lab.cartridge` : Open .ctx Forge, Tri-Family Zero-Hook zM+b Baking (incl. Post-RMSNorm Jacobian)
  - `cortex_lab.genesis`   : From-Scratch Transformer Creator (Matched-90% True nGPT +13.3% V_out & K-FAC Synergy)
  - `cortex_lab.crucible`  : Adversarial Null Gatekeeper, Holm-Bonferroni FWER & Causal Non-Additivity Audit
  - `cortex_lab.architect` : Proposal-Gated AI Architect Co-Pilot (Local Qwen4-35B / Cloud BYOK)
"""

__version__ = "21.0.0"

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
