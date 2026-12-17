"""
CORTEX v60: Organ 8 — Exact 3D Non-Abelian Rigid-Body Physics Organ (`SE(3) subset GL(4, R)`)
=============================================================================================
Implements true 3D spatial rigid-body tracking in 4x4 homogeneous coordinates:
    T_pose = [ R   t / S ]   where R = [right | forward | up] in SO(3), t = (x, y, z)
             [ 0     1   ]
Body-frame intrinsic operations (right-multiplied: T <- T @ M_op):
    0: NOOP
    1: YAW_LEFT    (+90 deg about local up Z-axis)
    2: YAW_RIGHT   (-90 deg about local up Z-axis)
    3: PITCH_UP    (+90 deg about local right X-axis)
    4: PITCH_DOWN  (-90 deg about local right X-axis)
    5: ROLL_RIGHT  (+90 deg about local forward Y-axis)
    6: ROLL_LEFT   (-90 deg about local forward Y-axis)
    7: MOVE_FWD_1  (local +1 along forward Y-axis)
    8: MOVE_FWD_2  (local +2 along forward Y-axis)
    9: ASCEND_1    (local +1 along local up Z-axis)

Exhibits genuine 3D non-abelian non-commutativity (`Pitch * Yaw != Yaw * Pitch`),
unbounded exact 3D `(x, y, z)` translation, and zero-KL quiet gating on normal chat.
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

AXIS6_NAMES = ["North", "East", "South", "West", "Up", "Down"]
AXIS6_VECS = [
    (0.0, 1.0, 0.0),   # North (+Y)
    (1.0, 0.0, 0.0),   # East  (+X)
    (0.0, -1.0, 0.0),  # South (-Y)
    (-1.0, 0.0, 0.0),  # West  (-X)
    (0.0, 0.0, 1.0),   # Up    (+Z)
    (0.0, 0.0, -1.0),  # Down  (-Z)
]
SE3_OP_NAMES = [
    "NOOP",
    "YAW_LEFT",
    "YAW_RIGHT",
    "PITCH_UP",
    "PITCH_DOWN",
    "ROLL_RIGHT",
    "ROLL_LEFT",
    "MOVE_FWD_1",
    "MOVE_FWD_2",
    "ASCEND_1",
]


def build_se3_basis(scale: float = 16.0) -> torch.Tensor:
    """Construct exact 10x4x4 homogeneous SE(3) generator matrices (R^T R = I, det R = +1)."""
    s = float(scale)
    mats = []

    def make(R3, t3=(0.0, 0.0, 0.0)):
        M = torch.eye(4, dtype=torch.float32)
        M[:3, :3] = torch.tensor(R3, dtype=torch.float32)
        M[:3, 3] = torch.tensor([t3[0] / s, t3[1] / s, t3[2] / s], dtype=torch.float32)
        return M

    # Columns of R are [right (+X), forward (+Y), up (+Z)]
    # 0: NOOP
    mats.append(make([[1, 0, 0], [0, 1, 0], [0, 0, 1]]))
    # 1: YAW_LEFT (+90 deg about +Z): right->fwd (0,1,0), fwd->-right (-1,0,0), up->up
    mats.append(make([[0, -1, 0], [1, 0, 0], [0, 0, 1]]))
    # 2: YAW_RIGHT (-90 deg about +Z): right->-fwd (0,-1,0), fwd->right (1,0,0), up->up
    mats.append(make([[0, 1, 0], [-1, 0, 0], [0, 0, 1]]))
    # 3: PITCH_UP (+90 deg about +X): right->right, fwd->up (0,0,1), up->-fwd (0,-1,0)
    mats.append(make([[1, 0, 0], [0, 0, 0 - 1], [0, 1, 0]]))
    # 4: PITCH_DOWN (-90 deg about +X): right->right, fwd->-up (0,0,-1), up->fwd (0,1,0)
    mats.append(make([[1, 0, 0], [0, 0, 1], [0, -1, 0]]))
    # 5: ROLL_RIGHT (+90 deg about +Y): right->-up (0,0,-1), fwd->fwd, up->right (1,0,0)
    mats.append(make([[0, 0, 1], [0, 1, 0], [-1, 0, 0]]))
    # 6: ROLL_LEFT (-90 deg about +Y): right->up (0,0,1), fwd->fwd, up->-right (-1,0,0)
    mats.append(make([[0, 0, -1], [0, 1, 0], [1, 0, 0]]))
    # 7: MOVE_FWD_1 (along local +Y)
    mats.append(make([[1, 0, 0], [0, 1, 0], [0, 0, 1]], (0.0, 1.0, 0.0)))
    # 8: MOVE_FWD_2 (along local +Y)
    mats.append(make([[1, 0, 0], [0, 1, 0], [0, 0, 1]], (0.0, 2.0, 0.0)))
    # 9: ASCEND_1 (along local +Z)
    mats.append(make([[1, 0, 0], [0, 1, 0], [0, 0, 1]], (0.0, 0.0, 1.0)))
    return torch.stack(mats, dim=0)  # [10, 4, 4]


def build_se3_init_orientations() -> torch.Tensor:
    """Canonical right-handed initial 4x4 poses for the 6 primary forward headings (N, E, S, W, Up, Down)."""
    # Each matrix columns = [right, forward, up] with det = +1
    frames = [
        # 0: Forward=North(0,1,0), Up=(0,0,1), Right=East(1,0,0)
        [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        # 1: Forward=East(1,0,0), Up=(0,0,1), Right=South(0,-1,0)
        [[0, 1, 0], [-1, 0, 0], [0, 0, 1]],
        # 2: Forward=South(0,-1,0), Up=(0,0,1), Right=West(-1,0,0)
        [[-1, 0, 0], [0, -1, 0], [0, 0, 1]],
        # 3: Forward=West(-1,0,0), Up=(0,0,1), Right=North(0,1,0)
        [[0, -1, 0], [1, 0, 0], [0, 0, 1]],
        # 4: Forward=Up(0,0,1), Up=South(0,-1,0), Right=East(1,0,0)
        [[1, 0, 0], [0, 0, -1], [0, 1, 0]],
        # 5: Forward=Down(0,0,-1), Up=North(0,1,0), Right=East(1,0,0)
        [[1, 0, 0], [0, 0, 1], [0, -1, 0]],
    ]
    out = []
    for R3 in frames:
        M = torch.eye(4, dtype=torch.float32)
        M[:3, :3] = torch.tensor(R3, dtype=torch.float32)
        out.append(M)
    return torch.stack(out, dim=0)  # [6, 4, 4]


class CortexOrganSE3(nn.Module):
    """Exact 3D Non-Abelian SE(3) Rigid-Body Organ mounted on a frozen host LLM residual stream."""

    def __init__(self, d_llm: int = 2048, d_sem: int = 48, scale: float = 16.0):
        super().__init__()
        self.d_llm = d_llm
        self.d_sem = d_sem
        self.se3_scale = float(scale)

        self.proj_sem = nn.Sequential(nn.LayerNorm(d_llm), nn.Linear(d_llm, d_sem), nn.SiLU())
        self.clause_qkv = nn.Linear(d_sem, d_sem * 3, bias=False)
        self.clause_out = nn.Linear(d_sem, d_sem, bias=False)
        self.clause_ln = nn.LayerNorm(d_sem)
        self.pool_proj = nn.Sequential(nn.Linear(d_sem * 2, d_sem), nn.SiLU())

        # Clause roles: 0=INIT_POSE, 1=ACTION_3D, 2=IGNORE
        self.clause_role = nn.Linear(d_sem, 3)

        self.proj_op = nn.Sequential(nn.LayerNorm(d_llm), nn.Linear(d_llm, 64), nn.SiLU())
        self.op_head = nn.Sequential(nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 10))

        self.proj_init = nn.Sequential(nn.LayerNorm(d_llm), nn.Linear(d_llm, 64), nn.SiLU())
        self.init_heading_head = nn.Sequential(nn.Linear(128, 48), nn.SiLU(), nn.Linear(48, 6))
        self.init_x_head = nn.Sequential(nn.Linear(128, 48), nn.SiLU(), nn.Linear(48, 7))  # {-3..+3}
        self.init_y_head = nn.Sequential(nn.Linear(128, 48), nn.SiLU(), nn.Linear(48, 7))
        self.init_z_head = nn.Sequential(nn.Linear(128, 48), nn.SiLU(), nn.Linear(48, 7))

        self.register_buffer("coord_seed_vals", torch.arange(-3, 4, dtype=torch.float32))
        self.register_buffer("se3_basis", build_se3_basis(scale))
        self.register_buffer("init_basis", build_se3_init_orientations())
        self.register_buffer("axis6_vecs", torch.tensor(AXIS6_VECS, dtype=torch.float32))  # [6, 3]

        self.gate_mlp = nn.Sequential(nn.Linear(d_sem + 5, 32), nn.SiLU(), nn.Linear(32, 1))
        self.inject_mlp = nn.Sequential(nn.Linear(15, 48), nn.SiLU())
        self.inject_out = nn.Linear(48, d_llm, bias=False)
        nn.init.zeros_(self.inject_out.weight)

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        *,
        max_steps_override: int | None = None,
        intervene_op: int | None = None,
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
        z0_logits = self.init_z_head(xi_init)

        def sharpen(logits: torch.Tensor) -> torch.Tensor:
            p = F.softmax(logits, dim=-1)
            if not self.training:
                tp, ti = p.max(dim=-1, keepdim=True)
                return (tp > 0.55).float() * torch.zeros_like(p).scatter_(-1, ti, 1.0) + (1.0 - (tp > 0.55).float()) * p
            return p

        head_w = sharpen(head_logits)
        x0_val = torch.einsum("bk,k->b", sharpen(x0_logits), self.coord_seed_vals)
        y0_val = torch.einsum("bk,k->b", sharpen(y0_logits), self.coord_seed_vals)
        z0_val = torch.einsum("bk,k->b", sharpen(z0_logits), self.coord_seed_vals)

        T_pose = torch.einsum("bk,kij->bij", head_w, self.init_basis).clone()
        T_pose[:, 0, 3] = x0_val / self.se3_scale
        T_pose[:, 1, 3] = y0_val / self.se3_scale
        T_pose[:, 2, 3] = z0_val / self.se3_scale

        op_logits = self.op_head(xo_pool)
        M_act = torch.einsum("bmk,kij->bmij", sharpen(op_logits), self.se3_basis)
        eye4 = torch.eye(4, device=device, dtype=c_hm.dtype).view(1, 1, 4, 4)
        pa = (p_act > 0.50).float() if not self.training else p_act
        M_step = (1.0 - pa.view(bsz, m_len, 1, 1)) * eye4 + pa.view(bsz, m_len, 1, 1) * M_act

        n_steps = m_len if max_steps_override is None else min(m_len, int(max_steps_override))
        for m in range(n_steps):
            T_pose = torch.matmul(T_pose, M_step[:, m])

        if intervene_op is not None and 0 <= intervene_op < 10:
            T_pose = torch.matmul(T_pose, self.se3_basis[intervene_op].unsqueeze(0))

        x_pred = T_pose[:, 0, 3] * self.se3_scale
        y_pred = T_pose[:, 1, 3] * self.se3_scale
        z_pred = T_pose[:, 2, 3] * self.se3_scale
        fwd_vec = T_pose[:, :3, 1]  # [B, 3]
        up_vec = T_pose[:, :3, 2]   # [B, 3]

        fwd_scores = torch.matmul(fwd_vec, self.axis6_vecs.T)  # [B, 6]
        up_scores = torch.matmul(up_vec, self.axis6_vecs.T)    # [B, 6]

        global_sem = (x_pool * c_mask.float().unsqueeze(-1)).sum(dim=1) / c_mask.float().sum(dim=1, keepdim=True).clamp(min=1.0)
        gate_in = torch.cat(
            [
                global_sem,
                p_act.sum(dim=1, keepdim=True) / 6.0,
                p_init.max(dim=1, keepdim=True).values,
                T_pose[:, 0:1, 3],
                T_pose[:, 1:2, 3],
                T_pose[:, 2:3, 3],
            ],
            dim=-1,
        )
        conf_gate = torch.sigmoid(self.gate_mlp(gate_in)).squeeze(-1)

        pose_feat = torch.cat([T_pose[:, :3, 3], fwd_vec, up_vec, fwd_scores], dim=-1)  # [B, 15]
        delta_h = conf_gate.unsqueeze(-1) * self.inject_out(self.inject_mlp(pose_feat))

        return {
            "x_pred": x_pred,
            "y_pred": y_pred,
            "z_pred": z_pred,
            "fwd_vec": fwd_vec,
            "up_vec": up_vec,
            "fwd_scores": fwd_scores,
            "up_scores": up_scores,
            "T_pose": T_pose,
            "conf_gate": conf_gate,
            "delta_h": delta_h,
            "role_logits": role_logits,
            "op_logits": op_logits,
            "init_heading_logits": head_logits,
            "init_x_logits": x0_logits,
            "init_y_logits": y0_logits,
            "init_z_logits": z0_logits,
        }


class MachineDiscoveredSE3Organ(CortexOrganSE3):
    """Mounts 100%-FROZEN 4x4 SE(3) generator matrices discovered from raw 3D trajectories by Multi-Chart Noether Factory v2!"""

    def __init__(
        self,
        M_ops_disc: torch.Tensor,
        M_init_disc: torch.Tensor,
        rd_w: torch.Tensor,
        rd_b: torch.Tensor,
        d_llm: int = 2048,
    ):
        super().__init__(d_llm=d_llm, scale=16.0)
        self.se3_basis.copy_(M_ops_disc.float())
        self.init_basis.copy_(M_init_disc.float())
        self.register_buffer("disc_rd_w", rd_w.float())  # [9, 12] -> [dx/S, dy/S, dz/S, fwd(3), up(3)]
        self.register_buffer("disc_rd_b", rd_b.float())  # [9]

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        *,
        max_steps_override: int | None = None,
        intervene_op: int | None = None,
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
        z0_logits = self.init_z_head(xi_init)

        def sharpen(logits: torch.Tensor) -> torch.Tensor:
            p = F.softmax(logits, dim=-1)
            if not self.training:
                tp, ti = p.max(dim=-1, keepdim=True)
                return (tp > 0.55).float() * torch.zeros_like(p).scatter_(-1, ti, 1.0) + (1.0 - (tp > 0.55).float()) * p
            return p

        head_w = sharpen(head_logits)
        x0_val = torch.einsum("bk,k->b", sharpen(x0_logits), self.coord_seed_vals)
        y0_val = torch.einsum("bk,k->b", sharpen(y0_logits), self.coord_seed_vals)
        z0_val = torch.einsum("bk,k->b", sharpen(z0_logits), self.coord_seed_vals)

        T_pose = torch.einsum("bk,kij->bij", head_w, self.init_basis).clone()
        op_logits = self.op_head(xo_pool)
        M_act = torch.einsum("bmk,kij->bmij", sharpen(op_logits), self.se3_basis)
        eye4 = torch.eye(4, device=device, dtype=c_hm.dtype).view(1, 1, 4, 4)
        pa = (p_act > 0.50).float() if not self.training else p_act
        M_step = (1.0 - pa.view(bsz, m_len, 1, 1)) * eye4 + pa.view(bsz, m_len, 1, 1) * M_act

        n_steps = m_len if max_steps_override is None else min(m_len, int(max_steps_override))
        for m in range(n_steps):
            T_pose = torch.matmul(T_pose, M_step[:, m])

        raw_out = F.linear(T_pose[:, :3, :].reshape(bsz, 12), self.disc_rd_w, self.disc_rd_b)  # [B, 9]
        x_pred = x0_val + raw_out[:, 0] * self.se3_scale
        y_pred = y0_val + raw_out[:, 1] * self.se3_scale
        z_pred = z0_val + raw_out[:, 2] * self.se3_scale
        fwd_vec = raw_out[:, 3:6]
        up_vec = raw_out[:, 6:9]
        fwd_scores = torch.matmul(fwd_vec, self.axis6_vecs.T)
        up_scores = torch.matmul(up_vec, self.axis6_vecs.T)

        global_sem = (x_pool * c_mask.float().unsqueeze(-1)).sum(dim=1) / c_mask.float().sum(dim=1, keepdim=True).clamp(min=1.0)
        gate_in = torch.cat(
            [global_sem, p_act.sum(dim=1, keepdim=True) / 6.0, p_init.max(dim=1, keepdim=True).values, raw_out[:, 0:3]],
            dim=-1,
        )
        conf_gate = torch.sigmoid(self.gate_mlp(gate_in)).squeeze(-1)

        pose_feat = torch.cat([raw_out[:, 0:3], fwd_vec, up_vec, fwd_scores], dim=-1)
        delta_h = conf_gate.unsqueeze(-1) * self.inject_out(self.inject_mlp(pose_feat))
        return {
            "x_pred": x_pred,
            "y_pred": y_pred,
            "z_pred": z_pred,
            "fwd_vec": fwd_vec,
            "up_vec": up_vec,
            "fwd_scores": fwd_scores,
            "up_scores": up_scores,
            "T_pose": T_pose,
            "conf_gate": conf_gate,
            "delta_h": delta_h,
            "role_logits": role_logits,
            "op_logits": op_logits,
            "init_heading_logits": head_logits,
            "init_x_logits": x0_logits,
            "init_y_logits": y0_logits,
            "init_z_logits": z0_logits,
        }
