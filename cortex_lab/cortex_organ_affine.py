"""
CORTEX v52 — Continuous Non-Abelian Affine Lie-Group Organ (`Aff(1, R) subset GL(2, R)`)
=========================================================================================
Breaks cleanly beyond finite compact groups (`Z_2`, `D_4`, `Z_8`) into the **infinite,
non-abelian, non-compact 1D Affine Lie Group** `Aff(1, R)` represented in exact `2x2`
homogeneous coordinates:

    M(a, b) = [[a, b / S], [0, 1]],    v(s) = [s / S, 1]^T

Composition law:
    M(a_1, b_1) @ M(a_2, b_2) = [[a_1 * a_2, (a_1 * b_2 + b_1) / S], [0, 1]]
    M_0 @ M_1 @ ... @ M_{L-1} @ [s_end / S, 1]^T = [s_start / S, 1]^T

Key properties:
  1. **Infinite & Non-Modular:** Never wraps around modulo m; exact arithmetic across
     arbitrary negative and positive integers (even out-of-range test answers never seen
     during training!).
  2. **Strictly Non-Abelian:** Negation (`x = -y`) and translation (`x = y + b`) do NOT
     commute: `-(y + 3) = -y - 3 != (-y) + 3`.
  3. **Dual Readout:**
     - Exact continuous scalar readout `s_pred = u_final[:, 0] * S` (unbounded `Z` / `R`!).
     - Zero-init RMSNorm-invariant residual injection `delta_h` directly into frozen LLM
       digit logits (`0..9`), plug-compatible with `CortexOrganBus` & `CortexLiveGenerationBus`!
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from cortex_lab.cortex_graft_o2 import CortexGraftO2Organ

# 8 elementary generators spanning the infinite non-abelian affine group Z \rtimes Z_2:
#   0: y      (a=+1, b= 0)
#   1: -y     (a=-1, b= 0)   [non-abelian reflection!]
#   2: y + 1  (a=+1, b=+1)
#   3: y + 2  (a=+1, b=+2)
#   4: y + 3  (a=+1, b=+3)
#   5: y - 1  (a=+1, b=-1)
#   6: y - 2  (a=+1, b=-2)
#   7: y - 3  (a=+1, b=-3)
AFFINE_GENERATORS: list[tuple[int, int, int, str]] = [
    (0, 1, 0, "+ 0"),
    (1, -1, 0, "negate"),
    (2, 1, 1, "+ 1"),
    (3, 1, 2, "+ 2"),
    (4, 1, 3, "+ 3"),
    (5, 1, -1, "- 1"),
    (6, 1, -2, "- 2"),
    (7, 1, -3, "- 3"),
]


def build_affine_basis(scale: float = 20.0) -> torch.Tensor:
    """Return `[8, 2, 2]` exact upper-triangular homogeneous matrices in `Aff(1, R)`."""
    inv_s = 1.0 / float(scale)
    mats = []
    for _idx, a, b, _lbl in AFFINE_GENERATORS:
        mats.append([[float(a), float(b) * inv_s], [0.0, 1.0]])
    return torch.tensor(mats, dtype=torch.float32)


def affine_stop_vector(val: float, scale: float = 20.0) -> list[float]:
    """Homogeneous stop state `[val / scale, 1.0]`."""
    return [float(val) / float(scale), 1.0]


class CortexGraftAffineOrgan(CortexGraftO2Organ):
    """
    Infinite Non-Abelian Affine Lie-Group (`Aff(1, R)`) Arithmetic & Conservation Organ.
    Subclasses `CortexGraftO2Organ` so routing, Fermionic wedge extraction, Dual-Number Jet,
    Crucible alarm channels, checkpointing, and `CortexLiveGenerationBus` work seamlessly!
    """

    def __init__(
        self,
        d_llm: int = 3584,
        scale: float = 20.0,
        d_id: int = 128,
        d_sem: int = 64,
        n_heads: int = 2,
        d_head: int = 32,
        max_steps: int = 10,
    ) -> None:
        super().__init__(
            d_llm=d_llm,
            d_id=d_id,
            d_sem=d_sem,
            n_heads=n_heads,
            d_head=d_head,
            max_steps=max_steps,
        )
        self.affine_scale = float(scale)
        # Replace compact O(2) basis with exact non-compact homogeneous Aff(1, R) generators!
        self.d4_basis.copy_(build_affine_basis(self.affine_scale))
        # Exact discrete-to-continuous seed basis {-5, -4, ..., +5} projected onto the real line R:
        # Eliminates continuous regression smear while letting Aff(1, R) matrices extrapolate to
        # ANY unbounded integer in Z (including out-of-range [-18..-7] U [+10..+18] never seen in train!)
        self.register_buffer("stop_int_values", torch.arange(-5, 6, dtype=torch.float32))  # [11]
        self.register_buffer("digit_centers", torch.arange(0, 10, dtype=torch.float32))   # [10]
        self.clause_stop_int_head = nn.Linear(32, 11)
        nn.init.normal_(self.clause_stop_int_head.weight, std=0.05)
        nn.init.zeros_(self.clause_stop_int_head.bias)
        # Replace smooth 12-dim Tanh MLP with RBF-augmented 22-dim MLP so 0.05-spaced scalar outputs
        # cleanly separate all 10 frozen-LLM digit logits (0..9) at ultra-low chat KL!
        self.inject_mlp = nn.Sequential(nn.Linear(22, 64), nn.Tanh(), nn.Linear(64, 32), nn.Tanh())

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        *,
        max_steps_override: int | None = None,
        gate_scale: float = 1.0,
        intervene_step: int | None = None,
        intervene_op: str | None = None,  # None | "negate_aff" | "shift_plus3" | "sham"
    ) -> dict[str, Any]:
        c_h0 = batch["c_h0"]
        c_hm = batch["c_hm"]
        c_tmask = batch["c_tmask"]
        c_mask = batch["c_mask"]
        bsz, m_len, k_len, _ = c_h0.shape
        device = c_h0.device

        e_id = F.normalize(F.linear(self.id_ln(c_h0), self.w_jl_id), dim=-1, eps=1e-6)
        x_sem0 = self.proj_sem(c_hm)

        bm = bsz * m_len
        xf = x_sem0.view(bm, k_len, self.d_sem)
        tmf = c_tmask.view(bm, k_len)
        qkv = self.clause_qkv(xf).view(bm, k_len, 3, 2, self.d_sem // 2)
        q_c, k_c, v_c = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        att_c = torch.einsum("bkhd,bjhd->bhkj", q_c, k_c) * ((self.d_sem // 2) ** -0.5)
        att_c = att_c.masked_fill(~tmf.view(bm, 1, 1, k_len), -1e9)
        att_c = F.softmax(att_c, dim=-1) * tmf.float().view(bm, 1, k_len, 1)
        ctx_c = torch.einsum("bhkj,bjhd->bkhd", att_c, v_c).reshape(bm, k_len, self.d_sem)
        x_sem = self.clause_ln(xf + self.clause_out(ctx_c)).view(bsz, m_len, k_len, self.d_sem)

        tm_f = c_tmask.float().unsqueeze(-1)
        x_mean = (x_sem * tm_f).sum(dim=2) / tm_f.sum(dim=2).clamp(min=1.0)
        last_idx = (c_tmask.long().sum(dim=2) - 1).clamp(min=0)
        x_last = x_sem.gather(2, last_idx.view(bsz, m_len, 1, 1).expand(-1, -1, 1, self.d_sem)).squeeze(2)
        x_pool = self.pool_proj(torch.cat([x_mean, x_last], dim=-1))

        roles = self.clause_role(x_pool)
        q_clause_logits = roles[:, :, 0].masked_fill(~c_mask, -1e9)
        w_query_clause = F.softmax(q_clause_logits, dim=-1)
        fact_probs = F.softmax(roles[:, :, 1:4], dim=-1)
        p_edge = fact_probs[:, :, 0] * c_mask.float()
        p_stop = fact_probs[:, :, 1] * c_mask.float()
        p_active = (p_edge + p_stop).clamp(min=1e-5)
        fact_log_bias = torch.log(p_active)

        wq = self.wedge_q(x_sem)
        wk = self.wedge_k(x_sem)
        raw_pair = torch.einsum("bmid,bmjd->bmij", wq, wk) * (32.0 ** -0.5)
        wedge = raw_pair - raw_pair.transpose(-2, -1)
        pair_valid = c_tmask.unsqueeze(-1) & c_tmask.unsqueeze(-2)
        eye_k = torch.eye(k_len, device=device, dtype=torch.bool).view(1, 1, k_len, k_len)
        pair_valid = pair_valid & (~eye_k)
        has_pair = pair_valid.any(dim=-1).any(dim=-1)
        wedge_masked = wedge.masked_fill(~pair_valid, -1e9).view(bsz, m_len, k_len * k_len)
        p_pair = F.softmax(wedge_masked, dim=-1).view(bsz, m_len, k_len, k_len)
        p_pair = p_pair * has_pair.float().view(bsz, m_len, 1, 1)

        w_src_edge = p_pair.sum(dim=-1)
        w_dst_edge = p_pair.sum(dim=-2)

        single_logits = self.ptr_single(x_sem).squeeze(-1).masked_fill(~c_tmask, -1e9)
        w_single = F.softmax(single_logits, dim=-1) * c_tmask.float()

        stop_frac = p_stop / p_active
        w_src = (1.0 - stop_frac).unsqueeze(-1) * w_src_edge + stop_frac.unsqueeze(-1) * w_single
        w_dst = (1.0 - stop_frac).unsqueeze(-1) * w_dst_edge + stop_frac.unsqueeze(-1) * w_single

        src_vec = F.normalize(torch.einsum("bmk,bmkd->bmd", w_src, e_id), dim=-1, eps=1e-6)
        dst_vec = F.normalize(torch.einsum("bmk,bmkd->bmd", w_dst, e_id), dim=-1, eps=1e-6)
        q_ent_per_clause = torch.einsum("bmk,bmkd->bmd", w_single, e_id)
        h = F.normalize(torch.einsum("bm,bmd->bd", w_query_clause, q_ent_per_clause), dim=-1, eps=1e-6)

        x_op_tok = self.proj_op(c_hm)
        x_op_mean = (x_op_tok * tm_f).sum(dim=2) / tm_f.sum(dim=2).clamp(min=1.0)
        x_op_max = x_op_tok.masked_fill(~c_tmask.unsqueeze(-1), -1e4).max(dim=2).values * c_mask.float().unsqueeze(-1)
        x_op_pool = torch.cat([x_op_mean, x_op_max], dim=-1)

        x_st_tok = self.proj_stop(c_hm)
        x_st_mean = (x_st_tok * tm_f).sum(dim=2) / tm_f.sum(dim=2).clamp(min=1.0)
        x_st_max = x_st_tok.masked_fill(~c_tmask.unsqueeze(-1), -1e4).max(dim=2).values * c_mask.float().unsqueeze(-1)
        x_st_pool = torch.cat([x_st_mean, x_st_max], dim=-1)

        eye2 = torch.eye(2, device=device, dtype=h.dtype).view(1, 1, 2, 2)
        op_logits = self.clause_op_head(x_op_pool)
        op_probs = F.softmax(op_logits, dim=-1)
        if not self.training:
            top_p, top_idx = op_probs.max(dim=-1, keepdim=True)
            one_hot = torch.zeros_like(op_probs).scatter_(-1, top_idx, 1.0)
            sharp_mask = (top_p > 0.65).float()
            op_weights = sharp_mask * one_hot + (1.0 - sharp_mask) * op_probs
        else:
            op_weights = op_probs

        m_group = torch.einsum("bmk,kij->bmij", op_weights, self.d4_basis.to(dtype=h.dtype))
        pe_4 = p_edge.unsqueeze(-1).unsqueeze(-1)
        m_clauses = (1.0 - pe_4) * eye2 + pe_4 * m_group

        w_edge_det = p_edge.detach()
        w_edge_denom = w_edge_det.sum().clamp(min=1.0)
        op_probs_q = F.softmax(self.clause_op_head(x_op_pool.detach()), dim=-1).clamp(min=1e-7)
        op_ent = -(op_probs_q * torch.log(op_probs_q)).sum(dim=-1)
        stiefel_loss = (op_ent * w_edge_det).sum() / w_edge_denom

        # Homogeneous terminal stop vector: [s_scaled, 1.0] over exact {-5..+5} seed basis -> R!
        stop_int_logits = self.clause_stop_int_head(x_st_pool)  # [B, M, 11]
        stop_int_probs = F.softmax(stop_int_logits, dim=-1)
        if not self.training:
            sp_top, sp_idx = stop_int_probs.max(dim=-1, keepdim=True)
            sp_oh = torch.zeros_like(stop_int_probs).scatter_(-1, sp_idx, 1.0)
            sp_w = (sp_top > 0.65).float() * sp_oh + (1.0 - (sp_top > 0.65).float()) * stop_int_probs
        else:
            sp_w = stop_int_probs
        s_scalar = (torch.einsum("bmk,k->bm", sp_w, self.stop_int_values.to(dtype=h.dtype)) / self.affine_scale).unsqueeze(-1)
        v_stop_clauses = torch.cat([s_scalar, torch.ones_like(s_scalar)], dim=-1)  # [B, M, 2]

        g_mat = torch.eye(2, device=device, dtype=h.dtype).unsqueeze(0).expand(bsz, -1, -1).clone()
        dg_mat = torch.zeros_like(g_mat)
        alarm = torch.zeros((bsz, 3), device=device, dtype=h.dtype)
        seen_hist: list[torch.Tensor] = []

        rem = torch.ones((bsz, 1), device=device, dtype=h.dtype)
        u_final = torch.zeros((bsz, 2), device=device, dtype=h.dtype)
        du_final = torch.zeros((bsz, 2), device=device, dtype=h.dtype)
        sig_final = torch.zeros((bsz, 5), device=device, dtype=h.dtype)
        alarm_final = torch.zeros((bsz, 3), device=device, dtype=h.dtype)
        exp_stop = torch.zeros((bsz, 1), device=device, dtype=h.dtype)

        u_last, du_last, sig_last, alarm_last = u_final, du_final, sig_final, alarm
        n_steps = self.max_steps if max_steps_override is None else int(max_steps_override)

        for t_idx in range(n_steps):
            if intervene_step is not None and t_idx == intervene_step:
                if intervene_op == "negate_aff":
                    op_m = torch.tensor([[-1.0, 0.0], [0.0, 1.0]], device=device, dtype=h.dtype)
                    g_mat = torch.matmul(g_mat, op_m)
                elif intervene_op == "shift_plus3":
                    op_m = torch.tensor([[1.0, 3.0 / self.affine_scale], [0.0, 1.0]], device=device, dtype=h.dtype)
                    g_mat = torch.matmul(g_mat, op_m)

            h_before, g_before, dg_before = h, g_mat, dg_mat
            if seen_hist:
                hist_stack = torch.stack(seen_hist, dim=1)
                raw_rev = torch.einsum("bd,btd->bt", h_before, hist_stack).max(dim=1, keepdim=True).values
                revisit = (F.relu(raw_rev - 0.72) * 3.0).clamp(0.0, 1.5)
            else:
                revisit = torch.zeros((bsz, 1), device=device, dtype=h.dtype)
            seen_hist.append(h_before)

            att = (self._psd_scores(h_before, src_vec) + fact_log_bias).masked_fill(~c_mask, -1e9)
            pe = F.softmax(torch.cat([att, self.null_logit.view(1, 1).expand(bsz, 1)], dim=1), dim=1)
            a, a_null = pe[:, :-1], pe[:, -1:]

            v_dst = torch.einsum("bm,bmd->bd", a, dst_vec)
            p_st = (a * p_stop).sum(dim=1, keepdim=True)
            v_stop_step = torch.einsum("bm,bmj->bj", a * p_stop, v_stop_clauses)
            max_a = a.max(dim=1, keepdim=True).values
            sum_a2 = (a * a).sum(dim=1, keepdim=True)

            u_step = torch.einsum("bij,bj->bi", g_before, v_stop_step)
            du_step = torch.einsum("bij,bj->bi", dg_before, v_stop_step)

            fork_anom = (F.relu(0.70 - max_a) * 3.0 * (1.0 - a_null)).clamp(0.0, 1.5)
            alarm = torch.maximum(alarm, torch.cat([a_null, revisit, fork_anom], dim=1))
            local_sig = torch.cat([p_st, a_null, revisit, max_a, sum_a2], dim=1)

            stop_trigger = torch.sigmoid(14.0 * (p_st - 0.65))
            base_gate = torch.sigmoid(self.ent_gate(local_sig))
            gate = 1.0 - (1.0 - stop_trigger) * (1.0 - base_gate)
            h = F.normalize(gate * h_before + (1.0 - gate) * v_dst, dim=-1, eps=1e-6)

            m_step = torch.einsum("bm,bmij->bij", a, m_clauses)
            dm_step = (1.0 - max_a).unsqueeze(-1) * m_step
            g_cand = torch.bmm(g_before, m_step)
            dg_cand = torch.bmm(dg_before, m_step) + torch.bmm(g_before, dm_step)

            g_gate = gate.unsqueeze(-1)
            g_mat = g_gate * g_before + (1.0 - g_gate) * g_cand
            dg_mat = g_gate * dg_before + (1.0 - g_gate) * dg_cand.clamp(-4.0, 4.0)

            base_halt = torch.sigmoid(self.stop_head(local_sig))
            p_halt = 1.0 - (1.0 - stop_trigger) * (1.0 - base_halt)
            w = rem * p_halt
            u_final = u_final + w * u_step
            du_final = du_final + w * du_step
            sig_final = sig_final + w * local_sig
            alarm_final = alarm_final + w * alarm
            exp_stop = exp_stop + w * float(t_idx + 1)
            rem = rem * (1.0 - p_halt)
            u_last, du_last, sig_last, alarm_last = u_step, du_step, local_sig, alarm

        u_final = u_final + rem * u_last
        du_final = du_final + rem * du_last
        sig_final = sig_final + rem * sig_last
        alarm_final = alarm_final + rem * alarm_last
        exp_stop = exp_stop + rem * float(n_steps)

        # Exact projective homogeneous projection: [x, w]^T -> (x / w) * scale!
        s_pred = (u_final[:, 0] / u_final[:, 1].clamp(min=0.25)) * self.affine_scale
        jet_err = torch.norm(du_final, dim=-1, keepdim=True).clamp(0.0, 4.0)
        inv_feat = torch.cat([u_final, sig_final, alarm_final, jet_err, rem], dim=1)  # 12 scalars for gate
        # 10-channel Gaussian RBF basis over s_pred cleanly separates digits 0..9 in residual space!
        rbf_digits = torch.exp(-((s_pred.unsqueeze(-1) - self.digit_centers.to(dtype=h.dtype)) / 0.45) ** 2)  # [B, 10]
        mlp_in = torch.cat([inv_feat, rbf_digits], dim=1)  # [B, 22]
        conf_gate = torch.sigmoid(self.inject_gate(inv_feat)) * float(gate_scale)
        raw_delta = self.inject_out(self.inject_mlp(mlp_in))
        h_scale = (batch["h_last"].norm(dim=-1, keepdim=True) / 300.0).clamp(0.5, 4.0) if "h_last" in batch else 1.0
        delta_h = conf_gate * h_scale * raw_delta

        return {
            "delta_h": delta_h,
            "u_final": u_final,
            "s_pred": s_pred,
            "jet_err": jet_err.squeeze(-1),
            "alarm_final": alarm_final,
            "rem": rem.squeeze(-1),
            "conf_gate": conf_gate.squeeze(-1),
            "expected_stop_step": exp_stop.squeeze(-1),
            "stiefel_loss": stiefel_loss,
            "m_clauses": m_clauses,
            "op_logits": op_logits,
            "stop_int_logits": stop_int_logits,
            "v_stop_clauses": v_stop_clauses,
            "p_edge": p_edge,
            "p_stop": p_stop,
            "q_clause_logits": q_clause_logits,
            "fact_role_logits": roles[:, :, 1:4],
            "single_logits": single_logits,
            "wedge_masked": wedge_masked,
        }
