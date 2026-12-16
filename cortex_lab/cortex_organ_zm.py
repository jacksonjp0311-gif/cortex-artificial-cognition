"""
CORTEX v50 — Exact Cyclic-Ring Z_m (Z_8) Conservation / Modular Ledger Cognitive Organ
=======================================================================================
Second distinct algebraic organ class mounted onto the shared `RMSNorm` Organ Bus
(`cortex_lab/organ_bus.py`) alongside the Non-Abelian Dihedral `D_4` Code Organ.

Mathematical Core:
  - Uses the exact discrete subgroup `Z_m subset SO(2)` of `m` exact `2x2` orthogonal
    rotation matrices `R(2*pi*k/m)` for `k in {0, 1, ..., m-1}` (`m = 8` by default,
    encoding exact modular ledger/inventory deltas `+0, +1, +2, +3, +4, -3, -2, -1 (mod 8)`).
  - Every transition `g_t = g_{t-1} @ M_t` composes exact orthogonal rotations on the unit
    circle `S^1` with spectral norm `<= 1.0` and ZERO phase drift to arbitrary depth `L`.
  - Terminal `STOP` clauses emit unit-circle state vectors `(cos(2*pi*s/m), sin(2*pi*s/m))`
    for initial ledger balance `s in {0..m-1}`; `u_final = g_T @ v_stop` directly computes
    the exact modular balance `(s + sum(delta_i)) mod m` and injects a `RMSNorm`-invariant
    residual shift into the frozen host LLM's digit logits (`0..7`).
  - Plug-compatible with `CortexOrganBus`, `collate_graft_batch`, `save_graft_checkpoint`,
    and the built-in zero-shot Crucible `alarm_final` + `jet_err` sentinel!
"""

from __future__ import annotations

import math
from typing import Any

import torch

from cortex_lab.cortex_graft_o2 import CortexGraftO2Organ


def build_zm_rotation_basis(modulus: int = 8) -> torch.Tensor:
    """Return `[modulus, 2, 2]` exact orthogonal rotation matrices `R(2*pi*k / modulus)`."""
    mats = []
    for k in range(int(modulus)):
        theta = (2.0 * math.pi * k) / float(modulus)
        c, s = math.cos(theta), math.sin(theta)
        mats.append([[c, -s], [s, c]])
    return torch.tensor(mats, dtype=torch.float32)


def zm_state_vector(val: int, modulus: int = 8, radius: float = 0.95) -> list[float]:
    """Map an integer state `val mod modulus` onto the 2D unit circle `(r*cos, r*sin)`."""
    theta = (2.0 * math.pi * (int(val) % int(modulus))) / float(modulus)
    return [radius * math.cos(theta), radius * math.sin(theta)]


class CortexGraftZmOrgan(CortexGraftO2Organ):
    """
    Exact `Z_m subset SO(2)` Cyclic Conservation / Modular Arithmetic Organ.
    Drop-in compatible with `CortexOrganBus` (`m = 8` shares the exact 8-generator simplex
    width as `D_4`, replacing reflections with the 8 exact 45-degree unit-circle rotations!).
    """

    def __init__(
        self,
        d_llm: int,
        modulus: int = 8,
        d_id: int = 128,
        d_sem: int = 64,
        n_heads: int = 2,
        d_head: int = 32,
        max_steps: int = 10,
    ) -> None:
        if int(modulus) != 8:
            raise ValueError("CortexGraftZmOrgan currently uses the 8-generator simplex (modulus=8).")
        super().__init__(
            d_llm=d_llm,
            d_id=d_id,
            d_sem=d_sem,
            n_heads=n_heads,
            d_head=d_head,
            max_steps=max_steps,
        )
        self.modulus = int(modulus)
        # Replace the D_4 basis buffer with the exact Z_8 unit-circle rotation group basis!
        self.d4_basis.copy_(build_zm_rotation_basis(self.modulus))
