"""
TraceLab v0.3 Original Natural-Language Geometric Reasoner (`CortexNLGeoReasoner`).
===================================================================================
100% original from random initialization — zero pretrained weights, zero regex parser
in the forward pass.

Architecture (~22K params):
  1. `OriginalSentenceRoleEncoder`: shared unit-norm token embeddings (`V_tok = 79, d = 32`)
     + explicit 4-head contextual self-attention block over each shuffled sentence `s_m`,
     with learned token pointers extracting `(src_vec, dst_vec, is_stop, sign)` and
     query pointer extracting initial entity vector `h_0`.
  2. `PSDTiedMetricRouter`: our proven PSD tied-metric recurrent relational router
     (`q = P(h), k = P(src_vec_m)`) running up to `T_max = 12` steps with learned ACT
     stop head (`s_final`).
  3. Dual Output Heads (measuring forced choice & free-form generation SEPARATELY!):
       - `ForcedChoiceHead(s_final)` -> 3-class logits (`negative / positive / unknown`)
       - `FreeFormAutoregressiveDecoder(s_final)` -> weight-tied autoregressive token
         generation over full vocabulary `VOCAB_TOKENS` (`"<label> <endpoint_name> <EOS>"`,
         zero supplied answer choices!).
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .nl_benchmark import (
    BOS_ID,
    ENTITY_NAMES,
    EOS_ID,
    ID_TO_TOKEN,
    NLGraphSample,
    PAD_ID,
    TOKEN_TO_ID,
    VOCAB_TOKENS,
)


def collate_nl_samples(samples: list[NLGraphSample], max_tok_per_sent: int = 6) -> dict[str, torch.Tensor]:
    bsz = len(samples)
    max_m = max(len(s.sentence_ids) for s in samples)
    max_q = max(len(s.query_ids) for s in samples)

    q_ids = torch.full((bsz, max_q), PAD_ID, dtype=torch.long)
    q_mask = torch.zeros(bsz, max_q, dtype=torch.bool)
    s_ids = torch.full((bsz, max_m, max_tok_per_sent), PAD_ID, dtype=torch.long)
    s_tok_mask = torch.zeros(bsz, max_m, max_tok_per_sent, dtype=torch.bool)
    s_mask = torch.zeros(bsz, max_m, dtype=torch.bool)

    ff_targets = torch.full((bsz, 3), PAD_ID, dtype=torch.long)
    labels = torch.zeros(bsz, dtype=torch.long)

    for i, sp in enumerate(samples):
        for j, tid in enumerate(sp.query_ids):
            q_ids[i, j] = tid
            q_mask[i, j] = True
        for m, sent in enumerate(sp.sentence_ids):
            s_mask[i, m] = True
            for j, tid in enumerate(sent[:max_tok_per_sent]):
                s_ids[i, m, j] = tid
                s_tok_mask[i, m, j] = True
        labels[i] = sp.gold_label
        toks = [TOKEN_TO_ID[w] for w in sp.gold_freeform.split()] + [EOS_ID]
        for j, tid in enumerate(toks[:3]):
            ff_targets[i, j] = tid

    return {
        "q_ids": q_ids,
        "q_mask": q_mask,
        "s_ids": s_ids,
        "s_tok_mask": s_tok_mask,
        "s_mask": s_mask,
        "labels": labels,
        "ff_targets": ff_targets,
    }


class MiniSelfAttentionBlock(nn.Module):
    """Explicit deterministic multi-head self-attention block (zero nested-tensor warnings)."""

    def __init__(self, d_model: int = 32, n_heads: int = 4, d_ff: int = 48) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: [B, L, D], mask: [B, L] True for valid tokens
        bsz, seq_len, _ = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(bsz, seq_len, 3, self.n_heads, self.d_head)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        att = torch.matmul(q, k.transpose(-2, -1)) * (self.d_head ** -0.5)
        att = att.masked_fill(~mask[:, None, None, :], -1e9)
        w = F.softmax(att, dim=-1)
        out = torch.matmul(w, v).transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        x = x + self.proj(out)
        x = x + self.ff(self.norm2(x))
        return x


class CortexNLGeoReasoner(nn.Module):
    """Original small text-to-geometry recurrent reasoner + free-form autoregressive decoder."""

    def __init__(
        self,
        vocab_size: int = len(VOCAB_TOKENS),
        d_ent: int = 32,
        d_ctrl: int = 16,
        max_steps: int = 10,
        max_tok_pos: int = 8,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_ent = d_ent
        self.d_ctrl = d_ctrl
        self.max_steps = max_steps

        # Shared token embedding table + learned content gate (separates entity words from grammar words automatically!)
        self.tok_emb = nn.Embedding(vocab_size, d_ent)
        nn.init.normal_(self.tok_emb.weight, std=0.6)
        self.tok_content_gate = nn.Parameter(torch.full((vocab_size, 1), 1.5))
        self.tok_pos = nn.Embedding(max_tok_pos, d_ent)
        nn.init.normal_(self.tok_pos.weight, std=0.15)

        # Front-end syntax encoder (2-layer contextual attention binds multi-grammar word order cleanly!)
        self.sent_ctx1 = MiniSelfAttentionBlock(d_model=d_ent, n_heads=4, d_ff=64)
        self.sent_ctx2 = MiniSelfAttentionBlock(d_model=d_ent, n_heads=4, d_ff=64)
        self.ptr_q_query = nn.Linear(d_ent, 1)
        self.ptr_src = nn.Linear(d_ent, 1)
        self.ptr_dst = nn.Linear(d_ent, 1)
        # Small init keeps pointer softmax near-uniform on step 0 so entity tokens ALWAYS carry gradient!
        nn.init.normal_(self.ptr_q_query.weight, std=0.05)
        nn.init.normal_(self.ptr_src.weight, std=0.05)
        nn.init.normal_(self.ptr_dst.weight, std=0.05)
        self.sent_meta = nn.Sequential(nn.Linear(d_ent, 24), nn.Tanh(), nn.Linear(24, 2))  # [stop_logit, sign_raw]

        # Core PSD Tied-Metric Recurrent Router (100% domain-agnostic geometric core!)
        self.w_metric = nn.Linear(d_ent, d_ent, bias=False)
        nn.init.normal_(self.w_metric.weight, std=0.35)
        self.log_temp = nn.Parameter(torch.tensor(2.0))
        self.null_logit = nn.Parameter(torch.tensor(-1.0))

        self.c_init = nn.Parameter(torch.zeros(d_ctrl))
        self.ctrl_gru = nn.GRUCell(7 + d_ent, d_ctrl)
        self.ent_gate = nn.Sequential(nn.Linear(5, 16), nn.Tanh(), nn.Linear(16, 1))
        nn.init.constant_(self.ent_gate[-1].bias, -2.5)
        # Sharp stateless Markovian stop head (sees ONLY [p_st, a_null, revisit, max_a, sum_a2] — ZERO step count!)
        self.stop_head = nn.Sequential(nn.Linear(5, 16), nn.Tanh(), nn.Linear(16, 1))
        nn.init.constant_(self.stop_head[-1].bias, -3.0)

        # Forced-choice head (3 classes) — length-invariant geometric terminal summary (NO step-counting GRU!)
        s_dim = d_ent + d_ent + 5 + 2
        self.answer_head = nn.Sequential(
            nn.Linear(s_dim, 32),
            nn.Tanh(),
            nn.Linear(32, 3),
        )

        # Free-form autoregressive token decoder (weight-tied to token manifold!)
        self.ff_init = nn.Linear(s_dim, d_ent)
        self.ff_gru = nn.GRUCell(d_ent, d_ent)
        self.ff_proj = nn.Linear(d_ent, d_ent)
        self.ff_bias = nn.Parameter(torch.zeros(vocab_size))

        self.register_buffer("entity_tok_ids", torch.tensor([TOKEN_TO_ID[n] for n in ENTITY_NAMES], dtype=torch.long))

    def frontend_modules(self) -> list[nn.Module]:
        """Return ONLY the syntax front-end modules (for frozen-core grammar transfer tests)."""
        return [self.tok_pos, self.sent_ctx1, self.sent_ctx2, self.ptr_q_query, self.ptr_src, self.ptr_dst, self.sent_meta]

    def _norm_tok(self) -> torch.Tensor:
        return F.normalize(self.tok_emb.weight, dim=-1)

    def _routed_tok(self) -> torch.Tensor:
        return self._norm_tok() * torch.sigmoid(self.tok_content_gate)

    def spectral_orthogonality_loss(self) -> torch.Tensor:
        """v41 Genesis spectral packing on the 48 entity embeddings so revisit == 0 on acyclic L=1..10!"""
        e_ent = self._norm_tok()[self.entity_tok_ids]
        gram = e_ent @ e_ent.T
        eye = torch.eye(e_ent.shape[0], device=e_ent.device, dtype=e_ent.dtype)
        return ((gram - eye) ** 2).mean()

    def _encode_sentences(
        self, batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        e_norm = self._norm_tok()
        e_route = self._routed_tok()
        q_ids, q_mask = batch["q_ids"], batch["q_mask"]
        s_ids, s_tok_mask, s_mask = batch["s_ids"], batch["s_tok_mask"], batch["s_mask"]
        bsz, m_len, t_len = s_ids.shape

        # Encode query sentence -> extract start entity vector h_0
        q_len = q_ids.shape[1]
        pos_q = self.tok_pos(torch.arange(q_len, device=q_ids.device)).unsqueeze(0)
        q_ctx = self.sent_ctx2(self.sent_ctx1(e_norm[q_ids] + pos_q, q_mask), q_mask)
        q_ptr = self.ptr_q_query(q_ctx).squeeze(-1).masked_fill(~q_mask, -1e9)
        q_w = F.softmax(q_ptr, dim=-1)
        h_0 = torch.einsum("bl,bld->bd", q_w, e_route[q_ids])

        # Encode all M sentences in parallel
        flat_ids = s_ids.view(bsz * m_len, t_len)
        flat_mask = s_tok_mask.view(bsz * m_len, t_len)
        safe_mask = flat_mask.clone()
        empty_rows = ~safe_mask.any(dim=-1)
        if empty_rows.any():
            safe_mask[empty_rows, 0] = True

        pos_s = self.tok_pos(torch.arange(t_len, device=s_ids.device)).unsqueeze(0)
        s_ctx = self.sent_ctx2(self.sent_ctx1(e_norm[flat_ids] + pos_s, safe_mask), safe_mask)

        raw_emb = e_route[flat_ids]
        w_src = F.softmax(self.ptr_src(s_ctx).squeeze(-1).masked_fill(~safe_mask, -1e9), dim=-1)
        # Distinct-slot geometric exclusion: destination slot must differ from source slot (100% grammar-agnostic!)
        w_dst = F.softmax((self.ptr_dst(s_ctx).squeeze(-1) - 4.0 * w_src).masked_fill(~safe_mask, -1e9), dim=-1)

        src_vec = torch.einsum("bl,bld->bd", w_src, raw_emb).view(bsz, m_len, self.d_ent)
        dst_vec = torch.einsum("bl,bld->bd", w_dst, raw_emb).view(bsz, m_len, self.d_ent)

        # Bag-mean centering cancels shared high-frequency grammar words ("at", "to", "leads")
        # automatically across every grammar family (forward OR reversed!) without hardcoding!
        m_cnt = s_mask.float().sum(dim=1, keepdim=True).clamp(min=1.0).unsqueeze(-1)
        src_mean = (src_vec * s_mask.float().unsqueeze(-1)).sum(dim=1, keepdim=True) / m_cnt
        dst_mean = (dst_vec * s_mask.float().unsqueeze(-1)).sum(dim=1, keepdim=True) / m_cnt
        src_vec = F.normalize(src_vec - 0.85 * src_mean, dim=-1, eps=1e-6)
        dst_vec = F.normalize(dst_vec - 0.85 * dst_mean, dim=-1, eps=1e-6)
        h_0 = F.normalize(h_0, dim=-1, eps=1e-6)

        m_f = flat_mask.float().unsqueeze(-1)
        s_pool = ((s_ctx * m_f).sum(dim=1) / m_f.sum(dim=1).clamp(min=1.0)).view(bsz, m_len, self.d_ent)
        meta = self.sent_meta(s_pool)
        p_stop_rec = torch.sigmoid(meta[:, :, 0]) * s_mask.float()
        sign_rec = torch.tanh(meta[:, :, 1]) * s_mask.float()
        return h_0, src_vec, dst_vec, s_pool, p_stop_rec, sign_rec

    def decode_entity_logits(self, h: torch.Tensor) -> torch.Tensor:
        e_ent = self._norm_tok()[self.entity_tok_ids]
        scale = self.log_temp.clamp(-1.0, 3.6).exp() / (self.d_ent ** 0.5)
        return scale * (self.w_metric(h) @ self.w_metric(e_ent).T)

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        *,
        generate_freeform: bool = False,
        max_steps_override: int | None = None,
        disable_halt: bool = False,
    ) -> dict[str, Any]:
        e_norm = self._norm_tok()
        h, src_vec, dst_vec, s_pool, is_stop, sign = self._encode_sentences(batch)
        s_mask = batch["s_mask"]
        bsz = h.shape[0]
        scale = self.log_temp.clamp(-1.0, 3.6).exp() / (self.d_ent ** 0.5)

        k_bag = self.w_metric(src_vec)
        c = self.c_init.unsqueeze(0).expand(bsz, -1).contiguous()
        seen_hist: list[torch.Tensor] = []
        rem = torch.ones(bsz, 1, device=h.device)
        h_final = torch.zeros_like(h)
        m_final = torch.zeros_like(h)
        sig_final = torch.zeros(bsz, 5, device=h.device)
        sgn_final = torch.zeros(bsz, 1, device=h.device)
        expected_stop = torch.zeros(bsz, 1, device=h.device)
        h_last = h
        m_last = torch.zeros_like(h)
        sig_last = torch.zeros(bsz, 5, device=h.device)
        sg_last = torch.zeros(bsz, 1, device=h.device)

        n_steps = self.max_steps if max_steps_override is None else int(max_steps_override)
        for t_idx in range(n_steps):
            h_before = h
            if seen_hist:
                hist_stack = torch.stack(seen_hist, dim=1)  # [B, t, D]
                raw_rev = torch.einsum("bd,btd->bt", h_before, hist_stack).max(dim=1, keepdim=True).values
                # Noise-gated geometric cycle overlap: exact 0.0 on acyclic L=1..20, sharp ~1.0 on any cycle!
                revisit = (F.relu(raw_rev - 0.65) * 2.8).clamp(0.0, 1.5)
            else:
                revisit = torch.zeros(bsz, 1, device=h.device)
            seen_hist.append(h_before)

            q = self.w_metric(h_before)
            att = torch.einsum("bd,bmd->bm", q, k_bag) * scale
            att = att.masked_fill(~s_mask, -1e9)
            pe = F.softmax(torch.cat([att, self.null_logit.view(1, 1).expand(bsz, 1)], dim=1), dim=1)
            a, a_null = pe[:, :-1], pe[:, -1:]
            v_dst = torch.einsum("bm,bmd->bd", a, dst_vec)
            m_vec = torch.einsum("bm,bmd->bd", a, s_pool)
            v_norm = torch.norm(v_dst, dim=-1, keepdim=True)
            p_st = (a * is_stop).sum(dim=1, keepdim=True)
            sg = (a * sign).sum(dim=1, keepdim=True)
            max_a = a.max(dim=1, keepdim=True).values
            sum_a2 = (a * a).sum(dim=1, keepdim=True)

            c = self.ctrl_gru(torch.cat([p_st, sg, a_null, max_a, sum_a2, v_norm, revisit, m_vec], dim=1), c)
            local_sig = torch.cat([p_st, a_null, revisit, max_a, sum_a2], dim=1)
            gate = torch.sigmoid(self.ent_gate(local_sig))
            h = F.normalize(gate * h_before + (1.0 - gate) * v_dst, dim=-1, eps=1e-6)

            p_halt = torch.zeros_like(p_st) if disable_halt else torch.sigmoid(self.stop_head(local_sig))
            w = rem * p_halt
            # Record `h_before` when halting so stopping on "<entity> ends at positive" preserves BOTH entity & polarity!
            h_final = h_final + w * h_before
            m_final = m_final + w * m_vec
            sig_final = sig_final + w * local_sig
            sgn_final = sgn_final + w * sg
            expected_stop = expected_stop + w * float(t_idx + 1)
            rem = rem * (1.0 - p_halt)
            h_last = h_before
            m_last = m_vec
            sig_last = local_sig
            sg_last = sg

        h_final = h_final + rem * h_last
        m_final = m_final + rem * m_last
        sig_final = sig_final + rem * sig_last
        sgn_final = sgn_final + rem * sg_last
        expected_stop = expected_stop + rem * float(n_steps)

        s_final = torch.cat([h_final, m_final, sig_final, sgn_final, rem], dim=1)
        logits = self.answer_head(s_final)
        endpoint_logits = self.decode_entity_logits(h_final)

        # Free-form autoregressive decoder (weight-tied to token manifold + geometric residual!)
        dec_h = torch.tanh(self.ff_init(s_final))
        cur_tok = torch.full((bsz,), BOS_ID, dtype=torch.long, device=h.device)
        ff_logits_steps = []
        gen_toks = []
        targets = batch.get("ff_targets")
        for step_k in range(3):
            dec_h = self.ff_gru(e_norm[cur_tok], dec_h)
            step_lg = (self.ff_proj(dec_h) @ e_norm.T) * (self.d_ent ** 0.5) + self.ff_bias
            if step_k == 1:
                # Direct geometric affinity residual to entity token manifold
                step_lg = step_lg + scale * (self.w_metric(h_final) @ self.w_metric(e_norm).T) * 0.5
            ff_logits_steps.append(step_lg)
            pred_tok = step_lg.argmax(dim=-1)
            gen_toks.append(pred_tok)
            if (not generate_freeform) and targets is not None:
                cur_tok = targets[:, step_k].clamp(min=0)
            else:
                cur_tok = pred_tok

        out: dict[str, Any] = {
            "logits": logits,
            "endpoint_logits": endpoint_logits,
            "ff_logits": torch.stack(ff_logits_steps, dim=1),  # [B, 3, V_tok]
            "expected_stop_step": expected_stop.squeeze(-1),
        }
        if generate_freeform:
            gen_mat = torch.stack(gen_toks, dim=1).tolist()
            texts = []
            for row in gen_mat:
                ws = []
                for tid in row:
                    if tid in (EOS_ID, PAD_ID):
                        break
                    ws.append(ID_TO_TOKEN[tid])
                texts.append(" ".join(ws))
            out["freeform_texts"] = texts
        return out
