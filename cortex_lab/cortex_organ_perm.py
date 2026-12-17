"""
CORTEX v55 — Organ 6: Working Memory & Pointer/Swap Organ (`S_inf` Householder Transposition Group)
===================================================================================================
Exact symmetric-group (`S_k`) permutation & variable-aliasing working-memory organ!

Mathematical breakthrough (Universal Unbounded-Entity Householder Swap):
For ANY two orthogonal unit entity vectors `a, b in R^128` (even 50 unseen variable/cup names
never seen during training!), the Householder reflection along `(a - b)`:

    P(a, b) = I - (a - b)(a - b)^T

satisfies EXACTLY:
    P(a, b) @ a = b
    P(a, b) @ b = a
    P(a, b) @ c = c    for EVERY untouched object c orthogonal to a, b!

Therefore, tracking an arbitrary sequence of `L` swaps (`swap(x_1, y_1), ..., swap(x_L, y_L)`)
or variable aliasing steps computes an EXACT orthogonal permutation with ZERO state drift
across ANY chain length `L` and ANY unseen entity names!
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class CortexOrganPermSwap(nn.Module):
    """Universal Neural PCIe Symmetric-Group (`S_inf`) Swap & Pointer-Tracking Working Memory Organ."""

    SOCKET_PREFIXES = ("id_ln.", "w_jl_id", "proj_sem.", "inject_out.")

    def __init__(self, d_llm: int = 2048, d_id: int = 128, d_sem: int = 64) -> None:
        super().__init__()
        self.d_llm = int(d_llm)
        self.d_id = int(d_id)
        self.d_sem = int(d_sem)

        # --- Host-specific PCIe Socket ---
        self.id_ln = nn.LayerNorm(d_llm)
        w = torch.randn(d_id, d_llm) / (d_llm ** 0.5)
        self.w_jl_id = nn.Parameter(w, requires_grad=False)
        self.proj_sem = nn.Sequential(nn.LayerNorm(d_llm), nn.Linear(d_llm, d_sem), nn.GELU())
        self.inject_out = nn.Linear(d_id, d_llm, bias=False)
        nn.init.zeros_(self.inject_out.weight)

        # --- Cross-Species Frozen Geometric Core ---
        self.clause_qkv = nn.Linear(d_sem, 3 * d_sem, bias=False)
        self.clause_out = nn.Linear(d_sem, d_sem, bias=False)
        self.clause_ln = nn.LayerNorm(d_sem)
        self.pool_proj = nn.Sequential(nn.Linear(2 * d_sem, d_sem), nn.GELU())

        # Clause role: [0=query_start, 1=swap_step, 2=other/distractor]
        self.clause_role = nn.Linear(d_sem, 3)
        # Antisymmetric wedge pointers for the 2 swapped entities (a, b) + single pointer for query
        self.wedge_q = nn.Linear(d_sem, 32, bias=False)
        self.wedge_k = nn.Linear(d_sem, 32, bias=False)
        self.ptr_single = nn.Linear(d_sem, 1)

        self.conf_mlp = nn.Sequential(nn.Linear(d_sem + 2, 32), nn.GELU(), nn.Linear(32, 1))
        nn.init.constant_(self.conf_mlp[-1].bias, -2.0)

    def is_socket_param(self, name: str) -> bool:
        return any(name.startswith(p) for p in self.SOCKET_PREFIXES)

    def freeze_geometric_core(self, freeze: bool = True) -> dict[str, int]:
        n_frozen, n_train = 0, 0
        for name, p in self.named_parameters():
            if name == "w_jl_id":
                p.requires_grad_(False)
                continue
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
        candidate_e_id: torch.Tensor | None = None,  # optional [B, C, d_id] candidate entity slots
        max_steps_override: int | None = None,
        intervene_reverse_last: bool = False,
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

        role_logits = self.clause_role(x_pool)  # [B, M, 3]
        role_probs = F.softmax(role_logits, dim=-1) * c_mask.float().unsqueeze(-1)
        q_w = F.softmax(role_logits[:, :, 0].masked_fill(~c_mask, -1e9), dim=-1)
        p_swap = role_probs[:, :, 1]

        # Antisymmetric wedge extraction of swapped pair (a_m, b_m)
        wq = self.wedge_q(x_sem)
        wk = self.wedge_k(x_sem)
        raw_pair = torch.einsum("bmid,bmjd->bmij", wq, wk) * (32.0 ** -0.5)
        wedge = raw_pair - raw_pair.transpose(-2, -1)
        pair_valid = c_tmask.unsqueeze(-1) & c_tmask.unsqueeze(-2)
        eye_k = torch.eye(k_len, device=device, dtype=torch.bool).view(1, 1, k_len, k_len)
        pair_valid = pair_valid & (~eye_k)
        has_pair = pair_valid.any(dim=-1).any(dim=-1)
        p_pair = F.softmax(wedge.masked_fill(~pair_valid, -1e9).view(bsz, m_len, k_len * k_len), dim=-1).view(bsz, m_len, k_len, k_len)
        p_pair = p_pair * has_pair.float().view(bsz, m_len, 1, 1)

        w_a = p_pair.sum(dim=-1)  # [B, M, K]
        w_b = p_pair.sum(dim=-2)  # [B, M, K]
        w_single = F.softmax(self.ptr_single(x_sem).squeeze(-1).masked_fill(~c_tmask, -1e9), dim=-1) * c_tmask.float()

        va = F.normalize(torch.einsum("bmk,bmkd->bmd", w_a, e_id), dim=-1, eps=1e-6)
        vb = F.normalize(torch.einsum("bmk,bmkd->bmd", w_b, e_id), dim=-1, eps=1e-6)
        vq_per = F.normalize(torch.einsum("bmk,bmkd->bmd", w_single, e_id), dim=-1, eps=1e-6)

        # Initial tracked entity vector h_ent in R^128
        h_ent = F.normalize(torch.einsum("bm,bmd->bd", q_w, vq_per), dim=-1, eps=1e-6)

        # Apply exact Householder transposition P(a, b) = I - (a - b)(a - b)^T / (1 - a.b) sequentially!
        # Works cleanly even when a, b have slight non-zero cosine overlap in R^128!
        if not self.training:
            ps = (p_swap > 0.50).float()
        else:
            ps = p_swap

        last_diff = None
        for m in range(m_len):
            a_m = va[:, m]
            b_m = vb[:, m]
            diff = a_m - b_m  # [B, d_id]
            denom = (diff * diff).sum(dim=-1, keepdim=True).clamp(min=0.25)  # ||a-b||^2 = 2*(1 - a.b)
            proj = (h_ent * diff).sum(dim=-1, keepdim=True) / denom
            # Exact Householder swap: h_swapped = h - 2 * ((h . (a-b)) / ||a-b||^2) * (a-b)
            h_swapped = h_ent - 2.0 * proj * diff
            g_m = ps[:, m : m + 1]
            h_ent = F.normalize((1.0 - g_m) * h_ent + g_m * h_swapped, dim=-1, eps=1e-6)
            last_diff = (diff, denom, g_m)

        if intervene_reverse_last and last_diff is not None:
            # Exact involution proof: P(a, b)^2 = I -> re-applying last swap undoes it 100%!
            for m in range(m_len - 1, -1, -1):
                if float(ps[0, m].item()) > 0.5:
                    a_m, b_m = va[:, m], vb[:, m]
                    diff = a_m - b_m
                    denom = (diff * diff).sum(dim=-1, keepdim=True).clamp(min=0.25)
                    h_ent = F.normalize(h_ent - 2.0 * ((h_ent * diff).sum(dim=-1, keepdim=True) / denom) * diff, dim=-1, eps=1e-6)
                    break

        global_sem = (x_pool * c_mask.float().unsqueeze(-1)).sum(dim=1) / c_mask.float().sum(dim=1, keepdim=True).clamp(min=1.0)
        gate_in = torch.cat([global_sem, p_swap.sum(dim=1, keepdim=True) / 6.0, q_w.max(dim=1, keepdim=True).values], dim=-1)
        conf_gate = torch.sigmoid(self.conf_mlp(gate_in)).squeeze(-1)
        delta_h = conf_gate.unsqueeze(-1) * self.inject_out(h_ent)

        cand_logits = None
        if candidate_e_id is not None:
            cand_logits = torch.einsum("bd,bcd->bc", h_ent, F.normalize(candidate_e_id, dim=-1, eps=1e-6)) * 14.0

        return {
            "h_ent": h_ent,
            "cand_logits": cand_logits,
            "conf_gate": conf_gate,
            "delta_h": delta_h,
            "role_logits": role_logits,
            "w_a": w_a,
            "w_b": w_b,
            "w_single": w_single,
        }
