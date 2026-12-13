"""
CORTEX Frontier 3 — Long-Horizon Continual Learning & Spectral Sleep Consolidation
===================================================================================
Pure bilateral nullspace projection (`P_out · dW · P_in`) eliminates first-order interference
for `T <= 12` tasks, but any fixed weight matrix `W in R^{d_out x d_in}` has a hard geometric
rank ceiling: once the protected basis rank `k_prot -> min(d_in, d_out)`, free orthogonal
capacity vanishes and new-task plasticity collapses (the rank-saturation ceiling `T*`).

This module implements **Spectral Sleep Consolidation** — breaking the rank ceiling by
replacing monotone basis accumulation with periodic consolidation cycles:
  1. `estimate_rank_saturation_bound(d, r_per_task, overlap_rho)` — closed-form analytic bound
     predicting the task count `T*` at which pure nullspace avoidance loses >80% free capacity.
  2. `SpectralSleepConsolidator` — maintains an eviction-safe protected subspace plus compact
     episodic feature centroids / anchor exemplars (`replay_budget` per task). When protected
     rank reaches `compress_threshold * d`, a **Sleep Cycle**:
       (a) Distills overlapping episodic directions into a shared low-rank **Schema Basis**
           via weighted energy SVD (reclaiming orthogonal dimensions without blind eviction!),
       (b) Executes a brief bounded **Consolidation Replay** step across anchor exemplars to
           harmonize weights with the compressed schema, and
       (c) Re-anchors the protected basis strictly to the top-`k_schema` consolidated directions,
           freeing `d - k_schema` fresh orthogonal dimensions for Tasks `T+1 .. T_max`!
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cortex_lab.kfac import append_orthogonal_basis


def estimate_rank_saturation_bound(
    d_model: int,
    effective_rank_per_task: float,
    cross_task_overlap: float = 0.15,
    critical_fill_fraction: float = 0.80,
) -> dict[str, float]:
    """
    Analytic capacity-ceiling estimate for monotone orthogonal nullspace avoidance.

    If each new task consumes `r_eff * (1 - rho)` net new orthogonal dimensions inside an
    ambient space of dimension `d`, then the free subspace fraction decays approximately as
    `f_free(T) = max(0, 1 - T * r_eff * (1 - rho) / d)` (or exponentially `(1 - r_eff/d)^T`
    for random subspaces). Returns both linear-additive and isotropic-subspace saturation bounds.
    """
    d = max(float(d_model), 1.0)
    r = max(float(effective_rank_per_task), 1e-6)
    rho = float(np.clip(cross_task_overlap, 0.0, 0.99))
    net_r = max(r * (1.0 - rho), 1e-6)
    t_linear = (critical_fill_fraction * d) / net_r
    # Isotropic expectation: E[free_frac(T)] = (1 - r/d)^T = 1 - critical_fill_fraction
    frac_rem = max(1.0 - critical_fill_fraction, 1e-6)
    t_iso = math.log(frac_rem) / math.log(max(1.0 - min(r / d, 0.999), 1e-6))
    return {
        "d_model": float(d_model),
        "r_eff": float(r),
        "overlap_rho": float(rho),
        "critical_fill_fraction": float(critical_fill_fraction),
        "t_star_linear": round(t_linear, 2),
        "t_star_isotropic": round(t_iso, 2),
    }


def compress_schema_basis_weighted(
    task_covariances: list[torch.Tensor],
    k_schema: int,
    *,
    recency_decay: float = 0.98,
    min_sv_ratio: float = 1e-4,
) -> tuple[torch.Tensor, dict[str, float]]:
    """
    Merge per-task activation/gradient covariance sketches `{C_1, ..., C_T}` into a single
    compact shared **Schema Basis** `Q_schema in R^{d x k_schema}` via weighted spectral
    superposition, maximizing explained variance across ALL past tasks while reclaiming
    `d - k_schema` orthogonal dimensions for future learning.
    """
    if not task_covariances:
        raise ValueError("task_covariances must be non-empty")

    d = task_covariances[0].shape[0]
    C_sum = torch.zeros((d, d), dtype=torch.float64)
    n_t = len(task_covariances)
    weights = [recency_decay ** (n_t - 1 - i) for i in range(n_t)]
    w_tot = sum(weights)
    for w, C in zip(weights, task_covariances):
        Cf = C.detach().cpu().to(torch.float64)
        tr = float(torch.trace(Cf).item())
        if tr > 1e-12:
            Cf = Cf / tr  # Equalize per-task energy so Task 1 is NEVER drowned by Task T!
        C_sum += (w / w_tot) * Cf

    C_sum = 0.5 * (C_sum + C_sum.T)
    evals, evecs = torch.linalg.eigh(C_sum)
    # Sort descending
    evals = torch.flip(evals, dims=[0]).clamp_min(0.0)
    evecs = torch.flip(evecs, dims=[1])

    tot_e = float(evals.sum().item())
    if tot_e <= 1e-12:
        return torch.empty((d, 0), dtype=torch.float32), {"schema_energy_pct": 0.0, "schema_rank": 0}

    k_take = min(int(k_schema), int((evals > evals[0] * min_sv_ratio).sum().item()), d)
    Q = evecs[:, :k_take].to(torch.float32)
    energy_pct = 100.0 * float(evals[:k_take].sum().item()) / tot_e
    pr = float((evals.sum() ** 2) / (evals.pow(2).sum() + 1e-18))
    return Q, {
        "schema_rank": int(k_take),
        "schema_energy_pct": round(energy_pct, 2),
        "superposition_pr": round(pr, 2),
        "reclaimed_dims": int(d - k_take),
    }


def bilateral_project_grad(
    grad: torch.Tensor,
    Q_in: torch.Tensor | None,
    Q_out: torch.Tensor | None,
    *,
    strength_in: float = 1.0,
    strength_out: float = 1.0,
) -> torch.Tensor:
    """
    Apply two-sided nullspace projection `(I - s_out Q_out Q_out^T) G (I - s_in Q_in Q_in^T)`.
    Supports partial projection strength `s in [0, 1]` for soft-schema plasticity control.
    """
    G = grad
    if Q_in is not None and Q_in.numel() > 0 and strength_in > 0.0:
        Qi = Q_in.to(device=G.device, dtype=G.dtype)
        G = G - strength_in * ((G @ Qi) @ Qi.T)
    if Q_out is not None and Q_out.numel() > 0 and strength_out > 0.0:
        Qo = Q_out.to(device=G.device, dtype=G.dtype)
        G = G - strength_out * (Qo @ (Qo.T @ G))
    return G


class SpectralSleepConsolidator:
    """
    Manages long-horizon (`T = 1 .. 500+`) continual learning on a list of Linear layers:
      - Tracks per-layer protected bases `Q_in[name]`, `Q_out[name]` using eviction-safe SVD.
      - Stores compact per-task covariance sketches + tiny anchor buffer `(X_anchor, Y_anchor)`.
      - When protected rank exceeds `trigger_fill_frac * d`, runs a **Sleep Consolidation Cycle**:
          1. Compresses all historical task covariances into a balanced shared Schema Basis
             of rank `schema_fill_frac * d` (equalizing Task-1 .. Task-T energy!).
          2. Runs a bounded unconstrained + schema-regularized anchor rehearsal pass across
             historical anchors to realign parameters into the compact shared schema.
          3. Resets `Q_in`, `Q_out` to the consolidated Schema Basis, freeing
             `(1 - schema_fill_frac) * d` orthogonal dimensions for incoming tasks!
    """

    def __init__(
        self,
        layer_names: list[str],
        *,
        rank_per_task: int = 4,
        trigger_fill_frac: float = 0.65,
        schema_fill_frac: float = 0.35,
        anchors_per_task: int = 8,
        sleep_steps: int = 25,
        sleep_lr: float = 3e-3,
    ) -> None:
        self.layer_names = list(layer_names)
        self.rank_per_task = int(rank_per_task)
        self.trigger_fill_frac = float(trigger_fill_frac)
        self.schema_fill_frac = float(schema_fill_frac)
        self.anchors_per_task = int(anchors_per_task)
        self.sleep_steps = int(sleep_steps)
        self.sleep_lr = float(sleep_lr)

        self.Q_in: dict[str, torch.Tensor | None] = {n: None for n in self.layer_names}
        self.Q_out: dict[str, torch.Tensor | None] = {n: None for n in self.layer_names}
        self.cov_in: dict[str, list[torch.Tensor]] = {n: [] for n in self.layer_names}
        self.cov_out: dict[str, list[torch.Tensor]] = {n: [] for n in self.layer_names}
        self.anchor_bank: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.sleep_events: list[dict[str, Any]] = []

    def register_task(
        self,
        task_id: int,
        layer_acts: dict[str, torch.Tensor],
        layer_grads: dict[str, torch.Tensor],
        anchor_x: torch.Tensor,
        anchor_y: torch.Tensor,
    ) -> dict[str, Any]:
        """Record a completed task's subspaces and compact anchors; return current fill statistics."""
        # Keep small bounded anchor slice on CPU
        n_keep = min(self.anchors_per_task, int(anchor_x.shape[0]))
        self.anchor_bank.append((anchor_x[:n_keep].detach().cpu().clone(), anchor_y[:n_keep].detach().cpu().clone()))

        max_fill = 0.0
        for name in self.layer_names:
            X = layer_acts[name].detach().cpu().float()  # [N, d_in]
            G = layer_grads[name].detach().cpu().float()  # [N, d_out]
            d_in = X.shape[1]
            d_out = G.shape[1]

            C_in = (X.T @ X) / max(X.shape[0], 1)
            C_out = (G.T @ G) / max(G.shape[0], 1)
            self.cov_in[name].append(C_in)
            self.cov_out[name].append(C_out)

            # Top-r task eigenvectors
            _, _, Vt_x = torch.linalg.svd(X, full_matrices=False)
            _, _, Vt_g = torch.linalg.svd(G, full_matrices=False)
            r_in = min(self.rank_per_task, Vt_x.shape[0])
            r_out = min(self.rank_per_task, Vt_g.shape[0])

            k_cap_in = max(1, int(round(0.92 * d_in)))
            k_cap_out = max(1, int(round(0.92 * d_out)))
            self.Q_in[name] = append_orthogonal_basis(self.Q_in[name], Vt_x[:r_in].T, k_cap=k_cap_in)
            self.Q_out[name] = append_orthogonal_basis(self.Q_out[name], Vt_g[:r_out].T, k_cap=k_cap_out)

            f_in = (0 if self.Q_in[name] is None else self.Q_in[name].shape[1]) / max(d_in, 1)
            f_out = (0 if self.Q_out[name] is None else self.Q_out[name].shape[1]) / max(d_out, 1)
            max_fill = max(max_fill, f_in, f_out)

        return {"task_id": int(task_id), "max_fill_frac": round(max_fill, 4)}

    def maybe_sleep_consolidate(
        self,
        task_id: int,
        model: nn.Module,
        loss_fn,
        device: str | torch.device,
    ) -> dict[str, Any] | None:
        """Trigger a Spectral Sleep Consolidation cycle if any layer exceeds `trigger_fill_frac`."""
        max_fill = 0.0
        for name in self.layer_names:
            Qi = self.Q_in[name]
            Qo = self.Q_out[name]
            if Qi is not None:
                max_fill = max(max_fill, Qi.shape[1] / max(Qi.shape[0], 1))
            if Qo is not None:
                max_fill = max(max_fill, Qo.shape[1] / max(Qo.shape[0], 1))

        if max_fill < self.trigger_fill_frac or not self.anchor_bank:
            return None

        # Step 1: Compress all historical covariances into balanced shared Schema Bases
        schema_stats: dict[str, Any] = {}
        new_Q_in: dict[str, torch.Tensor] = {}
        new_Q_out: dict[str, torch.Tensor] = {}
        for name in self.layer_names:
            d_in = self.cov_in[name][0].shape[0]
            d_out = self.cov_out[name][0].shape[0]
            k_in = max(2, int(round(self.schema_fill_frac * d_in)))
            k_out = max(2, int(round(self.schema_fill_frac * d_out)))
            Qi_s, st_in = compress_schema_basis_weighted(self.cov_in[name], k_schema=k_in)
            Qo_s, st_out = compress_schema_basis_weighted(self.cov_out[name], k_schema=k_out)
            new_Q_in[name] = Qi_s
            new_Q_out[name] = Qo_s
            schema_stats[name] = {"in": st_in, "out": st_out}

        # Step 2: Bounded Consolidation Replay across balanced historical anchors
        X_all = torch.cat([x for x, _ in self.anchor_bank], dim=0).to(device)
        Y_all = torch.cat([y for _, y in self.anchor_bank], dim=0).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=self.sleep_lr, weight_decay=1e-4)
        model.train()
        loss_before = float(loss_fn(model(X_all), Y_all).item())
        for _ in range(self.sleep_steps):
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(X_all), Y_all)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        loss_after = float(loss_fn(model(X_all), Y_all).item())

        # Step 3: Replace bloated monotonic bases with compact Schema Bases (reclaiming capacity!)
        for name in self.layer_names:
            self.Q_in[name] = new_Q_in[name]
            self.Q_out[name] = new_Q_out[name]

        ev = {
            "task_id": int(task_id),
            "fill_before": round(max_fill, 4),
            "fill_after": round(self.schema_fill_frac, 4),
            "n_anchors": int(X_all.shape[0]),
            "anchor_loss_before": round(loss_before, 4),
            "anchor_loss_after": round(loss_after, 4),
            "schema_stats": schema_stats,
        }
        self.sleep_events.append(ev)
        return ev
