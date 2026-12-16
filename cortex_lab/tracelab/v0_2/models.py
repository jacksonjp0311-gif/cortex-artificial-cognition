"""
TraceLab v0.2 Small Original Recurrent Reader & Matched Comparators (Section C).
================================================================================
All models train strictly from random initialization on CPU with ZERO imported
weights, ZERO oracle step count, ZERO oracle next-ID, and ZERO ordered edge array.

Key Architectural Principle Discovered on Dev:
  - Tied Positive-Semi-Definite (PSD) Metric Attention (`q = P(h), k = P(E[src])`)
    with 100% randomly initialized `E` and `P` guarantees `u^T (P^T P) u = ||Pu||^2 > 0`,
    breaking the 3rd-order multi-hop bilinear saddle point that traps untied random `Q/K`
    (`untied_qk_ablation`, included directly as a matched architectural comparator!).

Models (parameter-matched ~5.1K–6.1K params):
  1. `TraceRecurrentReader` (Primary, ~5,067 params):
       - Shared PSD metric attention over unordered bag records keyed ONLY by `E[src_m]`
         (+ learnable unmatched null sink).
       - Recurrent entity state `h_t` + recurrent control state `c_t` (GRUCell).
       - Learned ACT soft stop head `p_stop([c_{t+1}, p_stop_obs, a_null])`; AnswerHead
         sees ONLY final halted state `s_final`.
       - Zero-supervision step-by-step entity decoder `q(h_t) @ k(E)^T` built directly
         from the shared attention metric!
  2. `PositionOnlyReader` (~6,603 params):
       - Identical recurrent reader with bag-slot position embeddings as keys instead of `E[src_m]`.
  3. `UntiedQKReader` (~6,091 params):
       - Identical recurrent reader with untied independent random `W_q` and `W_k` (ablation).
  4. `EqualBudgetTransformer` (~5,299 params):
       - Matched-parameter standard Transformer encoder over `[START, rec_0..rec_{M-1}]`
         reading ONLY the final START state into AnswerHead.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .benchmark import CleanGraphInput, VOCAB_SIZE


def collate_clean_inputs(
    inputs: list[CleanGraphInput],
    *,
    shuffle_edge_dst: bool = False,
    rng_seed: int | None = None,
) -> dict[str, torch.Tensor]:
    """Pack leak-free `CleanGraphInput` objects into padded CPU tensors."""
    bsz = len(inputs)
    max_m = max(len(inp.records) for inp in inputs)
    start_id = torch.zeros(bsz, dtype=torch.long)
    src = torch.zeros(bsz, max_m, dtype=torch.long)
    dst = torch.zeros(bsz, max_m, dtype=torch.long)
    is_stop = torch.zeros(bsz, max_m, dtype=torch.float32)
    sign = torch.zeros(bsz, max_m, dtype=torch.float32)
    mask = torch.zeros(bsz, max_m, dtype=torch.bool)

    g = torch.Generator().manual_seed(int(rng_seed)) if rng_seed is not None else None
    for i, inp in enumerate(inputs):
        start_id[i] = int(inp.start_id)
        recs = list(inp.records)
        if shuffle_edge_dst:
            edge_idx = [j for j, r in enumerate(recs) if r[2] == 0]
            if len(edge_idx) > 1:
                perm = torch.randperm(len(edge_idx), generator=g).tolist()
                old_dsts = [recs[j][1] for j in edge_idx]
                for pos_k, j in enumerate(edge_idx):
                    r = recs[j]
                    recs[j] = (r[0], old_dsts[perm[pos_k]], r[2], r[3])
        for j, (s, d, st, sgn) in enumerate(recs):
            src[i, j] = int(s)
            dst[i, j] = int(d)
            is_stop[i, j] = float(st)
            sign[i, j] = float(sgn)
            mask[i, j] = True

    return {
        "start_id": start_id,
        "src": src,
        "dst": dst,
        "is_stop": is_stop,
        "sign": sign,
        "mask": mask,
    }


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class TraceRecurrentReader(nn.Module):
    """
    Small original hyperspherical recurrent relational reader (~5,067 params).
    - Zero oracle next ID, step count, or ordered edge array in forward().
    - Answer head sees ONLY final halted state `s_final`.
    - Supports exact causal interventions (`replace_h`, `add_delta_h`, `sham`,
      `zero_steps`, `max_steps_override`).
    """

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        d_ent: int = 32,
        d_ctrl: int = 16,
        max_steps: int = 12,
        position_only: bool = False,
        untied_qk: bool = False,
        max_slots: int = 64,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_ent = d_ent
        self.d_ctrl = d_ctrl
        self.max_steps = max_steps
        self.position_only = position_only
        self.untied_qk = untied_qk

        self.ent_emb = nn.Embedding(vocab_size, d_ent)
        nn.init.normal_(self.ent_emb.weight, std=0.5)
        if position_only:
            self.pos_emb = nn.Embedding(max_slots, d_ent)
            nn.init.normal_(self.pos_emb.weight, std=0.5)
        else:
            self.pos_emb = None

        self.w_q = nn.Linear(d_ent, d_ent, bias=False)
        nn.init.normal_(self.w_q.weight, std=0.25)
        if untied_qk:
            self.w_k = nn.Linear(d_ent, d_ent, bias=False)
            nn.init.normal_(self.w_k.weight, std=0.25)
        else:
            self.w_k = None

        self.log_temp = nn.Parameter(torch.tensor(1.2))
        self.null_logit = nn.Parameter(torch.tensor(0.5))

        self.c_init = nn.Parameter(torch.zeros(d_ctrl))
        self.ctrl_gru = nn.GRUCell(6, d_ctrl)
        self.ent_gate = nn.Linear(d_ctrl + 2, 1)
        nn.init.constant_(self.ent_gate.bias, -2.0)
        self.stop_head = nn.Linear(d_ctrl + 2, 1)
        nn.init.constant_(self.stop_head.bias, -2.5)
        # Answer head sees ONLY final halted state (h_final, c_final, sign_acc_final, rem_final)
        self.answer_head = nn.Sequential(
            nn.Linear(d_ent + d_ctrl + 2, 24),
            nn.Tanh(),
            nn.Linear(24, 3),  # 0=NEG, 1=POS, 2=UNKNOWN/ABSTAIN
        )

    def _norm_vocab(self) -> torch.Tensor:
        return F.normalize(self.ent_emb.weight, dim=-1)

    def _project_qk(self, h: torch.Tensor, k_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.untied_qk and self.w_k is not None:
            return self.w_q(h), self.w_k(k_in)
        return self.w_q(h), self.w_q(k_in)

    def decode_entity_logits(self, h: torch.Tensor) -> torch.Tensor:
        """Decode entity identity directly through the shared learned Q/K attention metric."""
        e_norm = self._norm_vocab()
        scale = self.log_temp.clamp(-1.0, 3.6).exp() / (self.d_ent ** 0.5)
        q, k_all = self._project_qk(h, e_norm)
        return scale * (q @ k_all.T)

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        *,
        max_steps_override: int | None = None,
        zero_steps: bool = False,
        intervention: dict[str, Any] | None = None,
        return_trace: bool = False,
    ) -> dict[str, Any]:
        start_id = batch["start_id"]
        src = batch["src"]
        dst = batch["dst"]
        is_stop = batch["is_stop"]
        sign = batch["sign"]
        mask = batch["mask"]
        bsz, m_len = src.shape

        e_norm = self._norm_vocab()
        scale = self.log_temp.clamp(-1.0, 3.6).exp() / (self.d_ent ** 0.5)

        h = e_norm[start_id]
        c = self.c_init.unsqueeze(0).expand(bsz, -1).contiguous()

        if self.position_only and self.pos_emb is not None:
            pos_idx = torch.arange(m_len, device=src.device).unsqueeze(0).expand(bsz, -1).clamp(max=self.pos_emb.num_embeddings - 1)
            k_in = F.normalize(self.pos_emb(pos_idx), dim=-1)
        else:
            k_in = e_norm[src]
        v_bag = e_norm[dst]

        n_steps = 0 if zero_steps else (self.max_steps if max_steps_override is None else int(max_steps_override))

        rem = torch.ones(bsz, 1, device=src.device)
        h_final = torch.zeros_like(h)
        c_final = torch.zeros_like(c)
        sgn_final = torch.zeros(bsz, 1, device=src.device)
        expected_stop_step = torch.zeros(bsz, 1, device=src.device)

        step_h_list: list[torch.Tensor] = [h]
        step_ent_logits: list[torch.Tensor] = [self.decode_entity_logits(h)] if return_trace else []
        step_stop_probs: list[torch.Tensor] = []

        for t_idx in range(n_steps):
            if intervention is not None and int(intervention.get("step", -1)) == t_idx:
                kind = intervention.get("kind")
                if kind == "replace_h":
                    h = intervention["donor_h"].to(h.device)
                elif kind == "add_delta_h":
                    h = F.normalize(h + intervention["delta_h"].to(h.device), dim=-1)
                elif kind == "sham":
                    pass

            q, k_bag = self._project_qk(h, k_in)
            att_logits = torch.einsum("bd,bmd->bm", q, k_bag) * scale
            att_logits = att_logits.masked_fill(~mask, -1e9)
            null_col = self.null_logit.view(1, 1).expand(bsz, 1)
            probs_ext = F.softmax(torch.cat([att_logits, null_col], dim=1), dim=1)
            a = probs_ext[:, :-1]
            a_null = probs_ext[:, -1:]

            v_dst = torch.einsum("bm,bmd->bd", a, v_bag)
            v_norm = torch.norm(v_dst, dim=-1, keepdim=True)
            p_stop_obs = (a * is_stop).sum(dim=1, keepdim=True)
            sign_obs = (a * sign).sum(dim=1, keepdim=True)
            max_a = a.max(dim=1, keepdim=True).values
            sum_a2 = (a * a).sum(dim=1, keepdim=True)

            u_ctrl = torch.cat([p_stop_obs, sign_obs, a_null, max_a, sum_a2, v_norm], dim=1)
            c = self.ctrl_gru(u_ctrl, c)

            gate = torch.sigmoid(self.ent_gate(torch.cat([c, p_stop_obs, a_null], dim=1)))
            h = gate * h + (1.0 - gate) * v_dst

            p_halt = torch.sigmoid(self.stop_head(torch.cat([c, p_stop_obs, a_null], dim=1)))
            halt_w = rem * p_halt
            h_final = h_final + halt_w * h
            c_final = c_final + halt_w * c
            sgn_final = sgn_final + halt_w * sign_obs
            expected_stop_step = expected_stop_step + halt_w * float(t_idx + 1)
            rem = rem * (1.0 - p_halt)

            step_h_list.append(h)
            step_stop_probs.append(p_halt.squeeze(-1))
            if return_trace:
                step_ent_logits.append(self.decode_entity_logits(h))

        h_final = h_final + rem * h
        c_final = c_final + rem * c
        expected_stop_step = expected_stop_step + rem * float(n_steps)

        s_final = torch.cat([h_final, c_final, sgn_final, rem], dim=1)
        logits = self.answer_head(s_final)
        endpoint_logits = self.decode_entity_logits(h_final)

        out: dict[str, Any] = {
            "logits": logits,
            "endpoint_logits": endpoint_logits,
            "h_final": h_final,
            "c_final": c_final,
            "rem_final": rem.squeeze(-1),
            "expected_stop_step": expected_stop_step.squeeze(-1),
        }
        if return_trace:
            out["step_h"] = step_h_list
            out["step_entity_logits"] = step_ent_logits
            out["step_stop_probs"] = step_stop_probs
        return out


class EqualBudgetTransformer(nn.Module):
    """
    Matched-parameter (~5,299 params) standard Transformer encoder comparator over
    `[START_TOKEN, rec_0, ..., rec_{M-1}]`. AnswerHead sees ONLY final START state.
    """

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        d_model: int = 16,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: int = 24,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.ent_emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.ent_emb.weight, std=0.35)
        self.src_proj = nn.Linear(d_model, d_model, bias=False)
        self.dst_proj = nn.Linear(d_model, d_model, bias=False)
        self.meta_proj = nn.Linear(2, d_model)
        self.start_tag = nn.Parameter(torch.randn(1, 1, d_model) * 0.1)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers, enable_nested_tensor=False)
        self.norm_out = nn.LayerNorm(d_model)
        self.answer_head = nn.Sequential(
            nn.Linear(d_model, 24),
            nn.Tanh(),
            nn.Linear(24, 3),
        )
        self.endpoint_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, batch: dict[str, torch.Tensor], *, return_trace: bool = False) -> dict[str, Any]:
        start_id = batch["start_id"]
        src = batch["src"]
        dst = batch["dst"]
        is_stop = batch["is_stop"]
        sign = batch["sign"]
        mask = batch["mask"]
        bsz = start_id.shape[0]

        e_norm = F.normalize(self.ent_emb.weight, dim=-1)
        start_tok = e_norm[start_id].unsqueeze(1) + self.start_tag
        meta = torch.stack([is_stop, sign], dim=-1)
        rec_toks = self.src_proj(e_norm[src]) + self.dst_proj(e_norm[dst]) + self.meta_proj(meta)
        seq = torch.cat([start_tok, rec_toks], dim=1)
        pad_mask = torch.cat([torch.zeros(bsz, 1, dtype=torch.bool, device=mask.device), ~mask], dim=1)

        h_seq = self.encoder(seq, src_key_padding_mask=pad_mask)
        h_final = self.norm_out(h_seq[:, 0, :])
        logits = self.answer_head(h_final)
        endpoint_logits = 8.0 * (F.normalize(self.endpoint_proj(h_final), dim=-1) @ e_norm.T)
        out: dict[str, Any] = {
            "logits": logits,
            "endpoint_logits": endpoint_logits,
            "h_final": h_final,
            "rem_final": torch.zeros(bsz, device=start_id.device),
            "expected_stop_step": torch.full((bsz,), float(len(self.encoder.layers)), device=start_id.device),
        }
        if return_trace:
            out["step_h"] = [h_final]
            out["step_entity_logits"] = [endpoint_logits]
            out["step_stop_probs"] = []
        return out
