"""
CORTEX v59: Recursive & Complete-Basis Causal Boolean DAG Organ (`cortex_lab/cortex_organ_bool_recursive.py`)
=============================================================================================================
Upgrades Organ 5 (`Z_2` BoolDAG) to resolve Paper V's honest 4/30 nested-clause boundary (`NOT (A AND B)`):
  - Complete 8-gate functional basis in exact `Z_2` algebra (`{-1, +1}`):
      0: IDENTITY / COPY (`a`)
      1: NOT (`-a`)
      2: AND (`min(a, b)`)
      3: OR  (`max(a, b)`)
      4: XOR (`-a * b`)
      5: NAND (`-min(a, b)` = `NOT (a AND b)`)
      6: NOR  (`-max(a, b)` = `NOT (a OR b)`)
      7: XNOR (`a * b`      = `NOT (a XOR b)`)
  - Supports arbitrary multi-parent SSA decomposition of arbitrarily deep nested parenthesized
    expressions (`NOT (A AND (B OR NOT C))`) via up to `max_rounds = 12` exact fixed-point passes.
  - Preserves 100% Pearl `do(wire = flip)` causal intervention support and zero-KL quiet gating.
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

GATE_NAMES_V2 = ["COPY", "NOT", "AND", "OR", "XOR", "NAND", "NOR", "XNOR"]


class CortexOrganBoolRecursive(nn.Module):
    """Exact Z_2 complete-basis (8-gate) causal Boolean DAG organ with recursive depth support."""

    def __init__(
        self,
        d_llm: int = 2048,
        d_sem: int = 48,
        d_id: int = 128,
        max_rounds: int = 12,
    ):
        super().__init__()
        self.d_llm = d_llm
        self.d_sem = d_sem
        self.d_id = d_id
        self.max_rounds = max_rounds

        self.id_ln = nn.LayerNorm(d_llm)
        g_gen = torch.Generator().manual_seed(20265905)
        w_jl = torch.randn(d_id, d_llm, generator=g_gen) / math.sqrt(d_llm)
        self.register_buffer("w_jl_id", w_jl)

        self.proj_sem = nn.Sequential(nn.LayerNorm(d_llm), nn.Linear(d_llm, d_sem), nn.SiLU())
        self.clause_qkv = nn.Linear(d_sem, d_sem * 3, bias=False)
        self.clause_out = nn.Linear(d_sem, d_sem, bias=False)
        self.clause_ln = nn.LayerNorm(d_sem)
        self.pool_proj = nn.Sequential(nn.Linear(d_sem * 2, d_sem), nn.SiLU())

        # Clause roles: 0=INIT_WIRE, 1=GATE_RULE, 2=QUERY, 3=IGNORE (foreign domain / distractor!)
        self.clause_role = nn.Linear(d_sem, 4)

        self.dst_ptr = nn.Linear(d_sem, 1)
        self.src1_ptr = nn.Linear(d_sem, 1)
        self.src2_ptr = nn.Linear(d_sem, 1)
        self.qry_ptr = nn.Linear(d_sem, 1)

        self.init_val_head = nn.Linear(d_sem, 2)
        self.gate_type_head = nn.Linear(d_sem, 8)  # COPY, NOT, AND, OR, XOR, NAND, NOR, XNOR

        self.gate_mlp = nn.Sequential(nn.Linear(d_sem + 4, 32), nn.SiLU(), nn.Linear(32, 1))
        self.inject_mlp = nn.Sequential(nn.Linear(4, 32), nn.SiLU())
        self.inject_out = nn.Linear(32, d_llm, bias=False)
        nn.init.zeros_(self.inject_out.weight)

    @staticmethod
    def _exact_z2_gates(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """All 8 exact Z_2 gates over {-1.0 (False), +1.0 (True)}. Returns [B, M, 8]."""
        g_copy = a
        g_not = -a
        g_and = torch.minimum(a, b)
        g_or = torch.maximum(a, b)
        g_xor = -(a * b)
        g_nand = -g_and
        g_nor = -g_or
        g_xnor = a * b
        return torch.stack([g_copy, g_not, g_and, g_or, g_xor, g_nand, g_nor, g_xnor], dim=-1)

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        *,
        max_rounds_override: int | None = None,
        do_flip_clause_idx: int | None = None,
    ) -> dict[str, Any]:
        c_h0, c_hm = batch["c_h0"], batch["c_hm"]
        c_tmask, c_mask = batch["c_tmask"], batch["c_mask"]
        bsz, m_len, k_len, _ = c_h0.shape

        e_id_tok = F.normalize(F.linear(self.id_ln(c_h0), self.w_jl_id), dim=-1, eps=1e-6)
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
        p_init = role_probs[:, :, 0]
        p_rule = role_probs[:, :, 1]
        p_qry = role_probs[:, :, 2]

        mask_tok = ~c_tmask
        dst_logits = self.dst_ptr(x_sem).squeeze(-1).masked_fill(mask_tok, -1e9)
        src1_logits = self.src1_ptr(x_sem).squeeze(-1).masked_fill(mask_tok, -1e9)
        src2_logits = self.src2_ptr(x_sem).squeeze(-1).masked_fill(mask_tok, -1e9)
        qry_logits = self.qry_ptr(x_sem).squeeze(-1).masked_fill(mask_tok, -1e9)

        def pick_e(logits: torch.Tensor) -> torch.Tensor:
            w = F.softmax(logits, dim=-1)
            if not self.training:
                ti = w.argmax(dim=-1, keepdim=True)
                w = torch.zeros_like(w).scatter_(-1, ti, 1.0)
            return F.normalize(torch.einsum("bmk,bmkd->bmd", w, e_id_tok), dim=-1, eps=1e-6)

        e_dst = pick_e(dst_logits)
        e_src1 = pick_e(src1_logits)
        e_src2 = pick_e(src2_logits)
        e_qry_c = pick_e(qry_logits)

        init_val_logits = self.init_val_head(x_pool)
        gate_type_logits = self.gate_type_head(x_pool)

        init_p = F.softmax(init_val_logits, dim=-1)
        init_sign = init_p[:, :, 1] - init_p[:, :, 0]
        if not self.training:
            init_sign = torch.where(init_sign >= 0.0, torch.ones_like(init_sign), -torch.ones_like(init_sign))

        gate_p = F.softmax(gate_type_logits, dim=-1)
        if not self.training:
            gi = gate_p.argmax(dim=-1, keepdim=True)
            gate_p = torch.zeros_like(gate_p).scatter_(-1, gi, 1.0)

        sim_s1 = torch.einsum("bmd,bnd->bmn", e_src1, e_dst)
        sim_s2 = torch.einsum("bmd,bnd->bmn", e_src2, e_dst)
        valid_def = ((p_init + p_rule) > 0.35) if not self.training else ((p_init + p_rule) > 0.05)
        valid_def = valid_def & c_mask
        def_mask = ~valid_def.unsqueeze(1).expand(-1, m_len, -1)

        temp = 24.0
        a_s1 = F.softmax(temp * sim_s1.masked_fill(def_mask, -1e9), dim=-1)
        a_s2 = F.softmax(temp * sim_s2.masked_fill(def_mask, -1e9), dim=-1)
        if not self.training:
            a_s1 = torch.zeros_like(a_s1).scatter_(-1, a_s1.argmax(dim=-1, keepdim=True), 1.0)
            a_s2 = torch.zeros_like(a_s2).scatter_(-1, a_s2.argmax(dim=-1, keepdim=True), 1.0)

        is_init = (p_init > 0.45).float() if not self.training else p_init
        is_rule = (p_rule > 0.45).float() if not self.training else p_rule

        vals = is_init * init_sign
        if do_flip_clause_idx is not None and 0 <= do_flip_clause_idx < m_len:
            vals = vals.clone()
            vals[:, do_flip_clause_idx] = -vals[:, do_flip_clause_idx]

        n_rounds = int(max_rounds_override) if max_rounds_override is not None else self.max_rounds
        for _ in range(n_rounds):
            v1 = torch.einsum("bmn,bn->bm", a_s1, vals)
            v2 = torch.einsum("bmn,bn->bm", a_s2, vals)
            g_all = self._exact_z2_gates(v1, v2)  # [B, M, 8]
            rule_out = (gate_p * g_all).sum(dim=-1)
            new_vals = is_init * init_sign + is_rule * rule_out
            if do_flip_clause_idx is not None and 0 <= do_flip_clause_idx < m_len:
                new_vals = new_vals.clone()
                new_vals[:, do_flip_clause_idx] = -init_sign[:, do_flip_clause_idx]
            vals = new_vals

        q_w = F.softmax(role_logits[:, :, 2].masked_fill(~c_mask, -1e9), dim=-1)
        e_qry = F.normalize(torch.einsum("bm,bmd->bd", q_w, e_qry_c), dim=-1, eps=1e-6)
        sim_q = torch.einsum("bd,bmd->bm", e_qry, e_dst)
        a_q = F.softmax(temp * sim_q.masked_fill(~valid_def, -1e9), dim=-1)
        if not self.training:
            a_q = torch.zeros_like(a_q).scatter_(-1, a_q.argmax(dim=-1, keepdim=True), 1.0)
        truth_val = (a_q * vals).sum(dim=-1)

        global_sem = (x_pool * c_mask.float().unsqueeze(-1)).sum(dim=1) / c_mask.float().sum(dim=1, keepdim=True).clamp(min=1.0)
        gate_in = torch.cat(
            [
                global_sem,
                p_rule.sum(dim=1, keepdim=True) / 6.0,
                p_init.sum(dim=1, keepdim=True) / 4.0,
                p_qry.max(dim=1, keepdim=True).values,
                truth_val.unsqueeze(-1),
            ],
            dim=-1,
        )
        conf_gate = torch.sigmoid(self.gate_mlp(gate_in)).squeeze(-1)

        feat = torch.stack(
            [
                truth_val,
                -truth_val,
                (truth_val > 0).float(),
                (truth_val <= 0).float(),
            ],
            dim=-1,
        )
        delta_h = conf_gate.unsqueeze(-1) * self.inject_out(self.inject_mlp(feat))

        return {
            "truth_val": truth_val,
            "conf_gate": conf_gate,
            "delta_h": delta_h,
            "role_logits": role_logits,
            "dst_logits": dst_logits,
            "src1_logits": src1_logits,
            "src2_logits": src2_logits,
            "qry_logits": qry_logits,
            "init_val_logits": init_val_logits,
            "gate_type_logits": gate_type_logits,
        }
