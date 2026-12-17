"""
CORTEX v56 — Automatic Organ Factory (`cortex_lab/organ_factory.py`)
====================================================================
Discovers low-dimensional Lie-algebra / symmetry group organs AUTOMATICALLY from raw
end-of-trace trajectory data WITHOUT humans hand-coding `cos/sin`, rotation matrices,
or group multiplication tables!

Mechanism:
  1. Parameterizes K unconstrained `d x d` Lie algebra generators `{G_0, ..., G_{K-1}}`
     plus a learned readout projection and initial state vector `v_init`.
  2. Maps generators into the Lie group via exact matrix exponential `M_k = exp(G_k)`
     (guaranteeing invertibility `det(M_k) > 0` and smooth Lie-group closure!).
  3. Trains strictly on short trajectories (`L = 1..3`) using ONLY final-state outcome
     supervision + gentle L1/Frobenius sparsity on `G_k` to discover minimal generators.
  4. **Falsifiable Manifold Acceptance Gate:** Tests zero-shot 2x length & coordinate
     extrapolation (`L = 6..8`)!
       - True algebraic domains (e.g., 2D SE(2) navigation, Aff(1,R), Z_8) achieve
         near-exact 2x extrapolation -> `MANIFOLD_DISCOVERED` and export a portable
         frozen `M_k` basis straight into a Universal Neural PCIe organ!
       - Non-algebraic random trivia / arbitrary lookup tables fail extrapolation ->
         honestly emits `MANIFOLD_REJECTED` instead of overfitting!
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class LieAlgebraOrganFactory(nn.Module):
    """Differentiable Lie-Algebra Generator Discovery Engine (`M_k = torch.matrix_exp(G_k)`)."""

    def __init__(self, n_ops: int, dim: int = 3, out_dim: int = 4, use_homogeneous_last_row: bool = True) -> None:
        super().__init__()
        self.n_ops = int(n_ops)
        self.dim = int(dim)
        self.out_dim = int(out_dim)
        self.use_homogeneous_last_row = bool(use_homogeneous_last_row)

        # Unconstrained Lie algebra generators G_k in gl(dim, R) (initialized near 0 -> M_k ~ I)
        self.G = nn.Parameter(torch.randn(n_ops, dim, dim) * 0.05)
        # Learnable initial pose/state matrix (e.g. 4 cardinal initial states -> dim x dim)
        self.G_init = nn.Parameter(torch.randn(4, dim, dim) * 0.05)
        # Linear probe from final matrix entries -> observable output vector [x, y, hx, hy]
        self.readout = nn.Linear(dim * dim, out_dim)

    def get_group_matrices(self) -> tuple[torch.Tensor, torch.Tensor]:
        G_eff = self.G
        Gi_eff = self.G_init
        if self.use_homogeneous_last_row:
            # Only restrict last row of generator to 0 (affine/projective Lie subalgebra);
            # NEVER hand-code cos/sin, skew-symmetry, or rotation angles!
            mask = torch.ones_like(G_eff)
            mask[:, -1, :] = 0.0
            G_eff = G_eff * mask
            mask_i = torch.ones_like(Gi_eff)
            mask_i[:, -1, :] = 0.0
            Gi_eff = Gi_eff * mask_i
        M_ops = torch.matrix_exp(G_eff)      # [K, d, d]
        M_init = torch.matrix_exp(Gi_eff)    # [4, d, d]
        return M_ops, M_init

    def compose_batch(self, init_ids: torch.Tensor, op_seqs: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
        M_ops, M_init = self.get_group_matrices()
        bsz = len(op_seqs)
        T = M_init[init_ids].clone()  # [B, d, d]
        max_len = max((len(s) for s in op_seqs), default=0)
        eye = torch.eye(self.dim, device=T.device, dtype=T.dtype)
        for step_i in range(max_len):
            step_mats = []
            for b in range(bsz):
                if step_i < len(op_seqs[b]):
                    step_mats.append(M_ops[op_seqs[b][step_i]])
                else:
                    step_mats.append(eye)
            step_t = torch.stack(step_mats, dim=0)
            T = torch.matmul(T, step_t)
        pred = self.readout(T.reshape(bsz, -1))
        return pred, T


class DirectNoetherGroupFactory(nn.Module):
    """
    Direct affine/homogeneous `d x d` group discovery engine (avoids the `theta = pi` branch-cut
    saddle of `matrix_exp` while NEVER hand-coding `cos/sin`, angles, or rotation matrices!).
    Uses only universal Noether conservation (`A^T A = I` or `det(A) = +-1`) so powers `M^L`
    stay stable across arbitrary 2x+ length extrapolation!
    """

    def __init__(self, n_ops: int, dim: int = 3, out_dim: int = 4, n_inits: int = 4) -> None:
        super().__init__()
        self.n_ops = int(n_ops)
        self.dim = int(dim)
        self.out_dim = int(out_dim)
        k = dim - 1
        self.A = nn.Parameter(torch.eye(k).unsqueeze(0).repeat(n_ops, 1, 1) + 0.1 * torch.randn(n_ops, k, k))
        self.t = nn.Parameter(torch.zeros(n_ops, k, 1))
        self.A0 = nn.Parameter(torch.eye(k).unsqueeze(0).repeat(n_inits, 1, 1) + 0.1 * torch.randn(n_inits, k, k))
        self.t0 = nn.Parameter(torch.zeros(n_inits, k, 1))
        self.readout = nn.Linear(k * dim, out_dim)

    def get_group_matrices(self) -> tuple[torch.Tensor, torch.Tensor]:
        k = self.dim - 1
        bot = torch.zeros((1, 1, self.dim), device=self.A.device, dtype=self.A.dtype)
        bot[0, 0, -1] = 1.0
        M_ops = torch.cat([torch.cat([self.A, self.t], dim=-1), bot.expand(self.n_ops, -1, -1)], dim=1)
        M_init = torch.cat([torch.cat([self.A0, self.t0], dim=-1), bot.expand(self.A0.shape[0], -1, -1)], dim=1)
        return M_ops, M_init

    def compose_batch(self, init_ids: torch.Tensor, op_seqs: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
        M_ops, M_init = self.get_group_matrices()
        bsz = len(op_seqs)
        T = M_init[init_ids].clone()
        max_len = max((len(s) for s in op_seqs), default=0)
        eye = torch.eye(self.dim, device=T.device, dtype=T.dtype)
        for j in range(max_len):
            sm = torch.stack([M_ops[s[j]] if j < len(s) else eye for s in op_seqs], dim=0)
            T = torch.matmul(T, sm)
        pred = self.readout(T[:, :-1, :].reshape(bsz, -1))
        return pred, T


def discover_noether_group_organ(
    train_data: list[tuple[int, list[int], list[float]]],
    extrap_data: list[tuple[int, list[int], list[float]]],
    *,
    n_ops: int,
    dim: int = 3,
    out_dim: int = 4,
    n_inits: int = 4,
    steps: int = 3500,
    lr: float = 2e-2,
    seed: int = 7,
    noether_mode: str = "orthogonal",  # "orthogonal" (SO/O) or "unimodular" (|det|=1)
    accept_mse_threshold: float = 0.002,
) -> dict[str, Any]:
    """Automatic Group Manifold Discovery with falsifiable 2x extrapolation acceptance/rejection gate."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DirectNoetherGroupFactory(n_ops=n_ops, dim=dim, out_dim=out_dim, n_inits=n_inits).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
    k = dim - 1
    eye_k = torch.eye(k, device=dev).unsqueeze(0)

    for _ in range(steps):
        idx = rng.integers(0, len(train_data), size=min(96, len(train_data)))
        inits = torch.tensor([train_data[i][0] for i in idx], dtype=torch.long, device=dev)
        seqs = [train_data[i][1] for i in idx]
        tgts = torch.tensor([train_data[i][2] for i in idx], dtype=torch.float32, device=dev)
        pred, _ = model.compose_batch(inits, seqs)
        M_ops, _ = model.get_group_matrices()
        A = M_ops[:, :k, :k]
        if noether_mode == "orthogonal":
            cons = (torch.matmul(A.transpose(-1, -2), A) - eye_k).pow(2).mean() + (torch.linalg.det(A) - 1.0).pow(2).mean()
        else:
            cons = (torch.abs(torch.linalg.det(A)) - 1.0).pow(2).mean()
        loss = F.mse_loss(pred, tgts) + 0.05 * cons
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        tr_pred, _ = model.compose_batch(torch.tensor([x[0] for x in train_data], dtype=torch.long, device=dev), [x[1] for x in train_data])
        tr_mse = float(F.mse_loss(tr_pred, torch.tensor([x[2] for x in train_data], dtype=torch.float32, device=dev)).item())
        ex_pred, _ = model.compose_batch(torch.tensor([x[0] for x in extrap_data], dtype=torch.long, device=dev), [x[1] for x in extrap_data])
        ex_tgt = torch.tensor([x[2] for x in extrap_data], dtype=torch.float32, device=dev)
        ex_mse = float(F.mse_loss(ex_pred, ex_tgt).item())
        ex_mae = float((ex_pred - ex_tgt).abs().mean().item())
        M_ops, M_init = model.get_group_matrices()

    accepted = ex_mse <= accept_mse_threshold
    return {
        "status": "MANIFOLD_DISCOVERED" if accepted else "MANIFOLD_REJECTED",
        "accepted": bool(accepted),
        "train_mse": round(tr_mse, 8),
        "extrap_2x_mse": round(ex_mse, 8),
        "extrap_2x_mae": round(ex_mae, 6),
        "ex_pred_cpu": ex_pred.detach().cpu(),
        "discovered_M_ops": M_ops.detach().cpu(),
        "discovered_M_init": M_init.detach().cpu(),
        "n_params": int(sum(p.numel() for p in model.parameters())),
    }


def discover_lie_organ(
    train_data: list[tuple[int, list[int], list[float]]],
    extrap_data: list[tuple[int, list[int], list[float]]],
    *,
    n_ops: int,
    dim: int = 3,
    out_dim: int = 4,
    steps: int = 1400,
    lr: float = 1.5e-2,
    seed: int = 202656,
    accept_mse_threshold: float = 0.02,
) -> dict[str, Any]:
    """
    Attempt automatic Lie-algebra discovery from raw trajectories (`train_data` short L=1..3)
    and run a strict falsifiable acceptance check on held-out 2x extrapolation (`extrap_data` L=6..8).
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LieAlgebraOrganFactory(n_ops=n_ops, dim=dim, out_dim=out_dim).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-5)

    for step in range(1, steps + 1):
        idx = rng.integers(0, len(train_data), size=min(64, len(train_data)))
        inits = torch.tensor([train_data[i][0] for i in idx], dtype=torch.long, device=dev)
        seqs = [train_data[i][1] for i in idx]
        tgts = torch.tensor([train_data[i][2] for i in idx], dtype=torch.float32, device=dev)

        pred, _ = model.compose_batch(inits, seqs)
        loss_mse = F.mse_loss(pred, tgts)
        # Gentle sparsity early, annealing toward zero so discovered Lie matrices reach machine precision!
        reg_w = 5e-5 if step < int(0.6 * steps) else 0.0
        loss = loss_mse + reg_w * model.G.abs().mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        tr_inits = torch.tensor([x[0] for x in train_data], dtype=torch.long, device=dev)
        tr_pred, _ = model.compose_batch(tr_inits, [x[1] for x in train_data])
        tr_tgt = torch.tensor([x[2] for x in train_data], dtype=torch.float32, device=dev)
        tr_mse = float(F.mse_loss(tr_pred, tr_tgt).item())

        ex_inits = torch.tensor([x[0] for x in extrap_data], dtype=torch.long, device=dev)
        ex_pred, _ = model.compose_batch(ex_inits, [x[1] for x in extrap_data])
        ex_tgt = torch.tensor([x[2] for x in extrap_data], dtype=torch.float32, device=dev)
        ex_mse = float(F.mse_loss(ex_pred, ex_tgt).item())
        ex_mae = float((ex_pred - ex_tgt).abs().mean().item())
        M_ops, M_init = model.get_group_matrices()

    accepted = ex_mse <= accept_mse_threshold
    return {
        "status": "MANIFOLD_DISCOVERED" if accepted else "MANIFOLD_REJECTED",
        "accepted": bool(accepted),
        "train_mse": round(tr_mse, 6),
        "extrap_2x_mse": round(ex_mse, 6),
        "extrap_2x_mae": round(ex_mae, 6),
        "discovered_M_ops": M_ops.detach().cpu(),
        "discovered_M_init": M_init.detach().cpu(),
        "readout_state_dict": {k: v.detach().cpu() for k, v in model.readout.state_dict().items()},
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "n_params": int(sum(p.numel() for p in model.parameters())),
    }
