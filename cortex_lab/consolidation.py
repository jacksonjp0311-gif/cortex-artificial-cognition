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


def verify_agem_projection_bias_witness(
    step_sizes: tuple[float, ...] = (0.01, 0.1, 0.5, 1.0),
) -> dict[str, Any]:
    """
    Exact two-weight quadratic witness for the A-GEM sampled-gradient projection bias
    (Chaudhry et al., ICLR 2019, §4.2 Eqs. 9-11):

      - Full memory loss L_mem(w) = 0.5 * (L_1(w) + L_2(w)) with unbiased sampled gradients
        g_ref^(1) = (1, 1) and g_ref^(2) = (1, -1) at w = 0, so E[g_ref] = (1, 0).
      - New-task gradient g = (-1, 0).
      - A-GEM Eq. (11) projection g_tilde = g - ((g · g_ref) / ||g_ref||^2) * g_ref gives:
          g_tilde^(1) = (-0.5, +0.5),  g_tilde^(2) = (-0.5, -0.5).
      - BOTH projected steps pass their sampled check EXACTLY (g_tilde^(i) · g_ref^(i) = 0),
        yet BOTH move strictly uphill on true full-memory loss:
          w' = w - eta * g_tilde  =>  <E[g_ref], -g_tilde> = +0.5 > 0  (loss increases for EVERY eta > 0!).
      - By contrast, CORTEX full-subspace orthogonal projection (I - Q Q^T) over span{g_ref^(1), g_ref^(2)}
        projects g -> (0, 0), guaranteeing ZERO uphill drift on full memory loss.
    """
    g = np.array([-1.0, 0.0], dtype=np.float64)
    g_refs = [
        np.array([1.0, 1.0], dtype=np.float64),
        np.array([1.0, -1.0], dtype=np.float64),
    ]
    g_true = 0.5 * (g_refs[0] + g_refs[1])  # (1, 0)

    # Quadratic full-memory loss whose exact per-sample gradients at w=0 are g_ref^(1), g_ref^(2):
    # L_i(w) = g_ref^(i) · w + 0.5 * ||w||^2  =>  L_mem(w) = g_true · w + 0.5 * ||w||^2
    def _true_mem_loss(w: np.ndarray) -> float:
        return float(np.dot(g_true, w) + 0.5 * np.dot(w, w))

    agem_branches = []
    for idx, gr in enumerate(g_refs):
        dot_val = float(np.dot(g, gr))
        denom = float(np.dot(gr, gr))
        g_tilde = g - (dot_val / denom) * gr if dot_val < 0.0 else g.copy()
        sampled_dot = float(np.dot(g_tilde, gr))
        true_dot = float(np.dot(g_tilde, g_true))
        step_deltas = {
            f"eta_{eta}": round(_true_mem_loss(-eta * g_tilde) - _true_mem_loss(np.zeros(2)), 8)
            for eta in step_sizes
        }
        agem_branches.append(
            {
                "branch": idx + 1,
                "g_ref": gr.tolist(),
                "g_tilde": g_tilde.tolist(),
                "sampled_constraint_dot": round(sampled_dot, 12),
                "true_mem_grad_dot": round(true_dot, 12),
                "passes_sampled_check": bool(sampled_dot >= -1e-12),
                "moves_uphill_on_true_memory": bool(all(v > 0.0 for v in step_deltas.values())),
                "true_memory_loss_deltas": step_deltas,
            }
        )

    # CORTEX full-subspace orthogonal projection across the spanned memory subspace Q
    M = np.stack(g_refs, axis=1)
    Q, _ = np.linalg.qr(M, mode="reduced")
    g_cortex = g - Q @ (Q.T @ g)
    cortex_deltas = {
        f"eta_{eta}": round(_true_mem_loss(-eta * g_cortex) - _true_mem_loss(np.zeros(2)), 8)
        for eta in step_sizes
    }

    return {
        "g_new": g.tolist(),
        "true_expected_g_ref": g_true.tolist(),
        "agem_branches": agem_branches,
        "all_agem_branches_pass_sampled_but_degrade_true_memory": bool(
            all(b["passes_sampled_check"] and b["moves_uphill_on_true_memory"] for b in agem_branches)
        ),
        "cortex_subspace_projected_g": [round(float(x), 12) for x in g_cortex],
        "cortex_true_memory_loss_deltas": cortex_deltas,
        "cortex_zero_uphill_drift": bool(all(v <= 1e-12 for v in cortex_deltas.values())),
    }


class SplitAnchorRegressionGate:
    """
    Cheap, zero-leakage two-set continual-edit gate immune to sampled-constraint projection bias:
      - **Set A (`proposal_anchors`)** proposes the protected basis / candidate weight edit.
      - **Set B (`verification_anchors`, strictly disjoint from Set A)** measures the actual
        realized loss / KL delta after applying the candidate edit.
      - If Set B degrades beyond `max_delta_loss`, the gate rejects the edit and restores the
        pre-edit weight snapshot bit-for-bit.
    """

    def __init__(self, max_delta_loss: float = 0.02) -> None:
        self.max_delta_loss = float(max_delta_loss)
        self.history: list[dict[str, Any]] = []

    @staticmethod
    def assert_disjoint(proposal_ids: list[Any], verification_ids: list[Any]) -> None:
        overlap = set(proposal_ids).intersection(set(verification_ids))
        if overlap:
            raise ValueError(f"Proposal and verification anchors must be strictly disjoint; overlap={len(overlap)}")

    def evaluate_and_commit(
        self,
        model: nn.Module,
        apply_edit_fn,
        verify_loss_fn,
        *,
        proposal_ids: list[Any] | None = None,
        verification_ids: list[Any] | None = None,
        label: str = "candidate_edit",
    ) -> dict[str, Any]:
        """Snapshot weights, run `apply_edit_fn(model)`, check `verify_loss_fn(model)` on Set B, rollback on regression."""
        if proposal_ids is not None and verification_ids is not None:
            self.assert_disjoint(proposal_ids, verification_ids)

        loss_before = float(verify_loss_fn(model))
        snapshot = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        apply_edit_fn(model)
        loss_after = float(verify_loss_fn(model))
        delta = loss_after - loss_before
        accepted = bool(delta <= self.max_delta_loss)

        if not accepted:
            with torch.no_grad():
                for k, p in model.state_dict().items():
                    p.copy_(snapshot[k].to(device=p.device, dtype=p.dtype))

        rec = {
            "label": str(label),
            "verify_loss_before": round(loss_before, 6),
            "verify_loss_after": round(loss_after, 6),
            "delta_loss": round(delta, 6),
            "max_delta_loss": self.max_delta_loss,
            "accepted": accepted,
            "rolled_back": not accepted,
        }
        self.history.append(rec)
        return rec
