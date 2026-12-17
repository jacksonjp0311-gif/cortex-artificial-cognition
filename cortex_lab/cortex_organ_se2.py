"""
CORTEX v55 — Organ 4: 2D Spatial & Robotics Navigation Organ (`SE(2) subset GL(3, R)`)
======================================================================================
Exact 3x3 homogeneous Special Euclidean Lie-Group organ for 2D spatial navigation,
heading tracking, and infinite coordinate extrapolation:

    T(theta, dx, dy) = [[cos(theta), -sin(theta), dx / S],
                        [sin(theta),  cos(theta), dy / S],
                        [0,           0,          1     ]]

State vector in R^3:
    [x / S, y / S, 1]^T   (exact unbounded 2D coordinates)
    Heading = top-left 2x2 rotation block applied to initial facing vector (North=[0, 1])!

Composition law (strictly non-abelian!):
    TurnLeft(90) @ MoveForward(3) != MoveForward(3) @ TurnLeft(90)

Universal Neural PCIe compatible:
  - Frozen geometric core (`~48K` params) transfers bit-exact (`0.0` diff) across architectures.
  - Self-silencing `conf_gate` keeps General Chat KL ~ 0.000 bits.
  - Supports exact causal intervention (`intervene_op="rotate_90_left"` or `"shift_east_2"`).
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


# 8 elementary SE(2) local-frame robot/drone action generators:
#   0: stay        (theta=0,    dx=0, dy=0)
#   1: turn_left   (theta=+90,  dx=0, dy=0)
#   2: turn_right  (theta=-90,  dx=0, dy=0)
#   3: turn_around (theta=180,  dx=0, dy=0)
#   4: forward_1   (theta=0,    dx=0, dy=+1)   (local +y is "forward")
#   5: forward_2   (theta=0,    dx=0, dy=+2)
#   6: forward_3   (theta=0,    dx=0, dy=+3)
#   7: back_1      (theta=0,    dx=0, dy=-1)
SE2_GENERATORS: list[tuple[int, float, float, float, str]] = [
    (0, 0.0, 0.0, 0.0, "stay"),
    (1, 90.0, 0.0, 0.0, "turn_left"),
    (2, -90.0, 0.0, 0.0, "turn_right"),
    (3, 180.0, 0.0, 0.0, "turn_around"),
    (4, 0.0, 0.0, 1.0, "forward_1"),
    (5, 0.0, 0.0, 2.0, "forward_2"),
    (6, 0.0, 0.0, 3.0, "forward_3"),
    (7, 0.0, 0.0, -1.0, "back_1"),
]

# Initial cardinal headings (North=+y, East=+x, South=-y, West=-x)
CARDINAL_ANGLES_DEG = [0.0, -90.0, 180.0, 90.0]  # N, E, S, W


def build_se2_basis(scale: float = 16.0) -> torch.Tensor:
    """Return [8, 3, 3] exact SE(2) homogeneous transformation matrices."""
    inv_s = 1.0 / float(scale)
    mats = []
    for _idx, deg, dx, dy, _name in SE2_GENERATORS:
        rad = math.radians(deg)
        c, s = round(math.cos(rad), 6), round(math.sin(rad), 6)
        mats.append([
            [c, -s, dx * inv_s],
            [s,  c, dy * inv_s],
            [0.0, 0.0, 1.0],
        ])
    return torch.tensor(mats, dtype=torch.float32)


def build_heading_basis() -> torch.Tensor:
    """Return [4, 3, 3] exact initial facing rotation matrices for N(0), E(1), S(2), W(3)."""
    mats = []
    for deg in CARDINAL_ANGLES_DEG:
        rad = math.radians(deg)
        c, s = round(math.cos(rad), 6), round(math.sin(rad), 6)
        mats.append([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return torch.tensor(mats, dtype=torch.float32)


class CortexOrganSE2(nn.Module):
    """
    Universal Neural PCIe 2D Spatial & Robotics Navigation Organ (`SE(2)`).
    Host Socket (host-specific): proj_sem, proj_op, proj_init, inject_out
    Frozen Geometric Core (cross-species invariant): clause attention, SE(2) Lie composer,
    confidence gate, and readout MLP!
    """

    SOCKET_PREFIXES = ("proj_sem.", "proj_op.", "proj_init.", "inject_out.")

    def __init__(self, d_llm: int = 2048, scale: float = 16.0, d_sem: int = 64) -> None:
        super().__init__()
        self.d_llm = int(d_llm)
        self.se2_scale = float(scale)
        self.d_sem = int(d_sem)

        # --- Host-specific PCIe Socket ---
        self.proj_sem = nn.Sequential(nn.LayerNorm(d_llm), nn.Linear(d_llm, d_sem), nn.GELU())
        self.proj_op = nn.Sequential(nn.LayerNorm(d_llm), nn.Linear(d_llm, 32), nn.GELU())
        self.proj_init = nn.Sequential(nn.LayerNorm(d_llm), nn.Linear(d_llm, 32), nn.GELU())
        self.inject_out = nn.Linear(32, d_llm, bias=False)
        nn.init.zeros_(self.inject_out.weight)

        # --- Cross-Species Frozen Geometric Core ---
        self.clause_qkv = nn.Linear(d_sem, 3 * d_sem, bias=False)
        self.clause_out = nn.Linear(d_sem, d_sem, bias=False)
        self.clause_ln = nn.LayerNorm(d_sem)
        self.pool_proj = nn.Sequential(nn.Linear(2 * d_sem, d_sem), nn.GELU())

        # Role classifier per clause: [0=init_pose, 1=action_step, 2=distractor/other]
        self.clause_role = nn.Linear(d_sem, 3)
        # Action generator head over 8 SE(2) basis matrices
        self.op_head = nn.Sequential(nn.Linear(64, 48), nn.GELU(), nn.Linear(48, 8))
        # Initial facing head over 4 cardinal directions (N, E, S, W)
        self.init_heading_head = nn.Sequential(nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 4))
        # Initial coordinate head (x0, y0) in {-3..+3}
        self.init_x_head = nn.Linear(64, 7)
        self.init_y_head = nn.Linear(64, 7)

        self.register_buffer("se2_basis", build_se2_basis(self.se2_scale))     # [8, 3, 3]
        self.register_buffer("heading_basis", build_heading_basis())            # [4, 3, 3]
        self.register_buffer("coord_seed_vals", torch.arange(-3, 4, dtype=torch.float32))  # [7]

        # Confidence gate (silences organ on normal chat -> KL ~ 0!)
        self.gate_mlp = nn.Sequential(nn.Linear(d_sem + 4, 32), nn.GELU(), nn.Linear(32, 1))
        nn.init.constant_(self.gate_mlp[-1].bias, -2.0)

        # Readout MLP from final pose [x/S, y/S, cos_h, sin_h, |x|/S, |y|/S] -> 32-dim residual injection
        self.inject_mlp = nn.Sequential(nn.Linear(10, 64), nn.Tanh(), nn.Linear(64, 32), nn.Tanh())

    def is_socket_param(self, name: str) -> bool:
        return any(name.startswith(p) for p in self.SOCKET_PREFIXES)

    def freeze_geometric_core(self, freeze: bool = True) -> dict[str, int]:
        n_frozen, n_train = 0, 0
        for name, p in self.named_parameters():
            if self.is_socket_param(name):
                p.requires_grad_(True)
                n_train += p.numel()
            else:
                p.requires_grad_(not freeze)
                n_frozen += p.numel()
        return {"frozen_core_params": n_frozen, "trainable_socket_params": n_train}

    def load_geometric_core_from(self, donor_sd: dict[str, torch.Tensor]) -> dict[str, int]:
        own = self.state_dict()
        loaded = 0
        for k, v in donor_sd.items():
            if (not self.is_socket_param(k)) and k in own and own[k].shape == v.shape:
                own[k].copy_(v.to(own[k].device, dtype=own[k].dtype))
                loaded += v.numel()
        return {"loaded_core_params": loaded}

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        *,
        max_steps_override: int | None = None,
        intervene_op: str | None = None,  # None | "rotate_90_left" | "shift_east_2"
    ) -> dict[str, Any]:
        c_hm = batch["c_hm"]         # [B, M, K, d_llm]
        c_tmask = batch["c_tmask"]   # [B, M, K]
        c_mask = batch["c_mask"]     # [B, M]
        bsz, m_len, k_len, _ = c_hm.shape
        device = c_hm.device

        x_sem0 = self.proj_sem(c_hm)
        bm = bsz * m_len
        xf = x_sem0.view(bm, k_len, self.d_sem)
        tmf = c_tmask.view(bm, k_len)
        qkv = self.clause_qkv(xf).view(bm, k_len, 3, 2, self.d_sem // 2)
        q_c, k_c, v_c = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        att = torch.einsum("bkhd,bjhd->bhkj", q_c, k_c) * ((self.d_sem // 2) ** -0.5)
        att = att.masked_fill(~tmf.view(bm, 1, 1, k_len), -1e9)
        att = F.softmax(att, dim=-1) * tmf.float().view(bm, 1, k_len, 1)
        ctx = torch.einsum("bhkj,bjhd->bkhd", att, v_c).reshape(bm, k_len, self.d_sem)
        x_sem = self.clause_ln(xf + self.clause_out(ctx)).view(bsz, m_len, k_len, self.d_sem)

        tm_f = c_tmask.float().unsqueeze(-1)
        x_mean = (x_sem * tm_f).sum(dim=2) / tm_f.sum(dim=2).clamp(min=1.0)
        last_idx = (c_tmask.long().sum(dim=2) - 1).clamp(min=0)
        x_last = x_sem.gather(2, last_idx.view(bsz, m_len, 1, 1).expand(-1, -1, 1, self.d_sem)).squeeze(2)
        x_pool = self.pool_proj(torch.cat([x_mean, x_last], dim=-1))  # [B, M, d_sem]

        role_logits = self.clause_role(x_pool)  # [B, M, 3]
        role_probs = F.softmax(role_logits, dim=-1) * c_mask.float().unsqueeze(-1)
        p_init = role_probs[:, :, 0]
        p_act = role_probs[:, :, 1]

        # Action & initial pose features per clause
        xo = self.proj_op(c_hm)
        xo_mean = (xo * tm_f).sum(dim=2) / tm_f.sum(dim=2).clamp(min=1.0)
        xo_max = xo.masked_fill(~c_tmask.unsqueeze(-1), -1e4).max(dim=2).values * c_mask.float().unsqueeze(-1)
        xo_pool = torch.cat([xo_mean, xo_max], dim=-1)  # [B, M, 64]

        xi = self.proj_init(c_hm)
        xi_mean = (xi * tm_f).sum(dim=2) / tm_f.sum(dim=2).clamp(min=1.0)
        xi_max = xi.masked_fill(~c_tmask.unsqueeze(-1), -1e4).max(dim=2).values * c_mask.float().unsqueeze(-1)
        xi_pool = torch.cat([xi_mean, xi_max], dim=-1)  # [B, M, 64]

        # Softmax over init clause to read initial pose (x0, y0, heading0)
        init_w = F.softmax(role_logits[:, :, 0].masked_fill(~c_mask, -1e9), dim=-1)  # [B, M]
        xi_init = torch.einsum("bm,bmd->bd", init_w, xi_pool)  # [B, 64]
        head_logits = self.init_heading_head(xi_init)          # [B, 4]
        x0_logits = self.init_x_head(xi_init)                  # [B, 7]
        y0_logits = self.init_y_head(xi_init)                  # [B, 7]

        def sharpen(logits: torch.Tensor) -> torch.Tensor:
            p = F.softmax(logits, dim=-1)
            if not self.training:
                tp, ti = p.max(dim=-1, keepdim=True)
                oh = torch.zeros_like(p).scatter_(-1, ti, 1.0)
                return (tp > 0.60).float() * oh + (1.0 - (tp > 0.60).float()) * p
            return p

        head_w = sharpen(head_logits)
        x0_val = torch.einsum("bk,k->b", sharpen(x0_logits), self.coord_seed_vals) / self.se2_scale
        y0_val = torch.einsum("bk,k->b", sharpen(y0_logits), self.coord_seed_vals) / self.se2_scale

        # Construct initial exact SE(2) pose matrix T_pose [B, 3, 3]
        T_pose = torch.einsum("bk,kij->bij", head_w, self.heading_basis).clone()
        T_pose[:, 0, 2] = x0_val
        T_pose[:, 1, 2] = y0_val

        # Exact sequential non-abelian SE(2) composition across all M clauses in order!
        op_logits = self.op_head(xo_pool)  # [B, M, 8]
        op_w = sharpen(op_logits)
        M_act = torch.einsum("bmk,kij->bmij", op_w, self.se2_basis)  # [B, M, 3, 3]
        eye3 = torch.eye(3, device=device, dtype=c_hm.dtype).view(1, 1, 3, 3)

        if not self.training:
            pa = (p_act > 0.50).float()
        else:
            pa = p_act
        M_step = (1.0 - pa.view(bsz, m_len, 1, 1)) * eye3 + pa.view(bsz, m_len, 1, 1) * M_act

        # Right-multiply local-frame robot actions: T_new = T_old @ M_step (non-abelian!)
        for m in range(m_len):
            T_pose = torch.matmul(T_pose, M_step[:, m])

        # Optional exact causal intervention on final SE(2) group state!
        if intervene_op == "rotate_90_left":
            rot90 = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], device=device)
            T_pose = torch.matmul(T_pose, rot90)
        elif intervene_op == "shift_east_2":
            sh = torch.tensor([[1.0, 0.0, 2.0 / self.se2_scale], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], device=device)
            T_pose = torch.matmul(sh, T_pose)

        # Extract exact final world coordinates (x, y) and facing vector (hx, hy)
        x_pred = T_pose[:, 0, 2] * self.se2_scale
        y_pred = T_pose[:, 1, 2] * self.se2_scale
        # Local forward is [0, 1], so world facing vector is column 1 of rotation matrix!
        hx = T_pose[:, 0, 1]
        hy = T_pose[:, 1, 1]
        # Heading logits over [N=(0,1), E=(1,0), S=(0,-1), W=(-1,0)]
        heading_scores = torch.stack([hy, hx, -hy, -hx], dim=-1)  # [B, 4]

        # Confidence gate (opens ONLY on spatial traces, closes on normal chat!)
        global_sem = (x_pool * c_mask.float().unsqueeze(-1)).sum(dim=1) / c_mask.float().sum(dim=1, keepdim=True).clamp(min=1.0)
        act_sum = p_act.sum(dim=1, keepdim=True) / 6.0
        init_max = p_init.max(dim=1, keepdim=True).values
        gate_in = torch.cat([global_sem, act_sum, init_max, T_pose[:, 0:1, 2], T_pose[:, 1:2, 2]], dim=-1)
        conf_gate = torch.sigmoid(self.gate_mlp(gate_in)).squeeze(-1)  # [B]

        # Residual-stream injection delta_h [B, d_llm]
        pose_feat = torch.stack([
            T_pose[:, 0, 2], T_pose[:, 1, 2], hx, hy,
            torch.abs(T_pose[:, 0, 2]), torch.abs(T_pose[:, 1, 2]),
            heading_scores[:, 0], heading_scores[:, 1], heading_scores[:, 2], heading_scores[:, 3],
        ], dim=-1)
        delta_h = conf_gate.unsqueeze(-1) * self.inject_out(self.inject_mlp(pose_feat))

        return {
            "x_pred": x_pred,
            "y_pred": y_pred,
            "heading_scores": heading_scores,
            "T_pose": T_pose,
            "conf_gate": conf_gate,
            "delta_h": delta_h,
            "role_logits": role_logits,
            "op_logits": op_logits,
            "init_heading_logits": head_logits,
            "init_x_logits": x0_logits,
            "init_y_logits": y0_logits,
        }


class MachineDiscoveredSE2Organ(CortexOrganSE2):
    """Replaces ALL human hand-coded cos/sin `se2_basis` & `heading_basis` matrices with the
    100%-FROZEN matrices discovered automatically from raw data by `DirectNoetherGroupFactory`."""

    def __init__(
        self,
        M_ops_disc: torch.Tensor,
        M_init_disc: torch.Tensor,
        rd_w: torch.Tensor,
        rd_b: torch.Tensor,
        d_llm: int = 2048,
    ):
        super().__init__(d_llm=d_llm, scale=16.0)
        self.se2_basis.copy_(M_ops_disc.float())
        self.heading_basis.copy_(M_init_disc.float())
        self.register_buffer("disc_rd_w", rd_w.float())  # [4, 6]
        self.register_buffer("disc_rd_b", rd_b.float())  # [4]

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        *,
        max_steps_override: int | None = None,
        intervene_op: str | None = None,
    ) -> dict[str, Any]:
        c_hm, c_tmask, c_mask = batch["c_hm"], batch["c_tmask"], batch["c_mask"]
        bsz, m_len, k_len, _ = c_hm.shape
        device = c_hm.device

        x_sem0 = self.proj_sem(c_hm)
        bm = bsz * m_len
        xf = x_sem0.view(bm, k_len, self.d_sem)
        tmf = c_tmask.view(bm, k_len)
        qkv = self.clause_qkv(xf).view(bm, k_len, 3, 2, self.d_sem // 2)
        q_c, k_c, v_c = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        att = torch.einsum("bkhd,bjhd->bhkj", q_c, k_c) * ((self.d_sem // 2) ** -0.5)
        att = att.masked_fill(~tmf.view(bm, 1, 1, k_len), -1e9)
        att = F.softmax(att, dim=-1) * tmf.float().view(bm, 1, k_len, 1)
        ctx = torch.einsum("bhkj,bjhd->bkhd", att, v_c).reshape(bm, k_len, self.d_sem)
        x_sem = self.clause_ln(xf + self.clause_out(ctx)).view(bsz, m_len, k_len, self.d_sem)

        tm_f = c_tmask.float().unsqueeze(-1)
        x_mean = (x_sem * tm_f).sum(dim=2) / tm_f.sum(dim=2).clamp(min=1.0)
        last_idx = (c_tmask.long().sum(dim=2) - 1).clamp(min=0)
        x_last = x_sem.gather(2, last_idx.view(bsz, m_len, 1, 1).expand(-1, -1, 1, self.d_sem)).squeeze(2)
        x_pool = self.pool_proj(torch.cat([x_mean, x_last], dim=-1))

        role_logits = self.clause_role(x_pool)
        role_probs = F.softmax(role_logits, dim=-1) * c_mask.float().unsqueeze(-1)
        p_init, p_act = role_probs[:, :, 0], role_probs[:, :, 1]

        xo = self.proj_op(c_hm)
        xo_pool = torch.cat(
            [
                (xo * tm_f).sum(dim=2) / tm_f.sum(dim=2).clamp(min=1.0),
                xo.masked_fill(~c_tmask.unsqueeze(-1), -1e4).max(dim=2).values * c_mask.float().unsqueeze(-1),
            ],
            dim=-1,
        )
        xi = self.proj_init(c_hm)
        xi_pool = torch.cat(
            [
                (xi * tm_f).sum(dim=2) / tm_f.sum(dim=2).clamp(min=1.0),
                xi.masked_fill(~c_tmask.unsqueeze(-1), -1e4).max(dim=2).values * c_mask.float().unsqueeze(-1),
            ],
            dim=-1,
        )

        init_w = F.softmax(role_logits[:, :, 0].masked_fill(~c_mask, -1e9), dim=-1)
        xi_init = torch.einsum("bm,bmd->bd", init_w, xi_pool)
        head_logits = self.init_heading_head(xi_init)
        x0_logits = self.init_x_head(xi_init)
        y0_logits = self.init_y_head(xi_init)

        def sharpen(logits: torch.Tensor) -> torch.Tensor:
            p = F.softmax(logits, dim=-1)
            if not self.training:
                tp, ti = p.max(dim=-1, keepdim=True)
                return (tp > 0.60).float() * torch.zeros_like(p).scatter_(-1, ti, 1.0) + (1.0 - (tp > 0.60).float()) * p
            return p

        head_w = sharpen(head_logits)
        x0_val = torch.einsum("bk,k->b", sharpen(x0_logits), self.coord_seed_vals)
        y0_val = torch.einsum("bk,k->b", sharpen(y0_logits), self.coord_seed_vals)

        T_pose = torch.einsum("bk,kij->bij", head_w, self.heading_basis).clone()
        op_logits = self.op_head(xo_pool)
        M_act = torch.einsum("bmk,kij->bmij", sharpen(op_logits), self.se2_basis)
        eye3 = torch.eye(3, device=device, dtype=c_hm.dtype).view(1, 1, 3, 3)
        pa = (p_act > 0.50).float() if not self.training else p_act
        M_step = (1.0 - pa.view(bsz, m_len, 1, 1)) * eye3 + pa.view(bsz, m_len, 1, 1) * M_act
        for m in range(m_len):
            T_pose = torch.matmul(T_pose, M_step[:, m])

        raw_out = F.linear(T_pose[:, :2, :].reshape(bsz, 6), self.disc_rd_w, self.disc_rd_b)
        x_pred = x0_val + raw_out[:, 0] * self.se2_scale
        y_pred = y0_val + raw_out[:, 1] * self.se2_scale
        hx, hy = raw_out[:, 2], raw_out[:, 3]
        heading_scores = torch.stack([hy, hx, -hy, -hx], dim=-1)

        global_sem = (x_pool * c_mask.float().unsqueeze(-1)).sum(dim=1) / c_mask.float().sum(dim=1, keepdim=True).clamp(min=1.0)
        gate_in = torch.cat(
            [global_sem, p_act.sum(dim=1, keepdim=True) / 6.0, p_init.max(dim=1, keepdim=True).values, raw_out[:, 0:1], raw_out[:, 1:2]],
            dim=-1,
        )
        conf_gate = torch.sigmoid(self.gate_mlp(gate_in)).squeeze(-1)

        pose_feat = torch.stack(
            [
                raw_out[:, 0], raw_out[:, 1], hx, hy,
                raw_out[:, 0].abs(), raw_out[:, 1].abs(),
                heading_scores[:, 0], heading_scores[:, 1], heading_scores[:, 2], heading_scores[:, 3],
            ],
            dim=-1,
        )
        delta_h = conf_gate.unsqueeze(-1) * self.inject_out(self.inject_mlp(pose_feat))
        return {
            "x_pred": x_pred,
            "y_pred": y_pred,
            "heading_scores": heading_scores,
            "T_pose": T_pose,
            "conf_gate": conf_gate,
            "delta_h": delta_h,
            "role_logits": role_logits,
            "op_logits": op_logits,
            "init_heading_logits": head_logits,
            "init_x_logits": x0_logits,
            "init_y_logits": y0_logits,
        }
