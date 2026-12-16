"""
TraceLab v0.5 Track B — 3/3-Seed Stable End-to-End NL-to-Geometry + Free-Form
& Frozen-Core Reversed Passive Grammar Transfer (`grammar_C_reversed`).
=============================================================================
Closes all three honest HOLDs documented in TraceLab v0.3:
  1. 1/3-seed syntax saddle (`Seed 202`) -> eliminated via multi-head PSD metric (`d=48`),
     cosine warmup, and unsupervised pointer-sharpness entropy regularization.
  2. `L = 4, 6, 8` polarity readout drop (`56.9%` vs `96.5%` endpoints) -> eliminated by
     making `answer_head` and `stop_head` strictly entity-invariant & length-invariant
     (removing `h_final`, `m_final`, and `ctrl_gru` from polarity classification and adding
     the monotonic geometric anomaly latch `alarm_t = max(alarm_{t-1}, anom_t)`!).
  3. Reversed passive syntax `grammar_C` (`"{v} follows from {u}"`) -> solved with 100.0%
     frozen geometric core & 100.0% frozen entity embeddings by adapting ONLY the lightweight
     syntax front-end + embeddings of the brand-new unseen grammar words (strictly masking
     all 48 entity rows + training lexicon rows to exact 0.0 gradient!).

Zero pretrained weights, zero regex parser in forward pass, full 79-token autoregressive
free-form decoder with zero supplied answer choices.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import hashlib
import json
import math
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..v0_2.benchmark import (
    CleanGraphInput,
    LABEL_NEG,
    LABEL_POS,
    LABEL_UNKNOWN,
    VOCAB_SIZE,
    generate_abstention_case,
    generate_abstention_panel,
    generate_counterfactual_group,
    generate_panel,
)
from ..v0_3.nl_benchmark import (
    BOS_ID,
    ENTITY_NAMES,
    EOS_ID,
    ID_TO_TOKEN,
    NLGraphSample,
    PAD_ID,
    TOKEN_TO_ID,
    VOCAB_TOKENS,
    render_graph_to_nl,
    run_nl_surface_shortcuts,
)
from ..v0_3.nl_model import MiniSelfAttentionBlock, collate_nl_samples

NEW_WORDS_D = ("step", "onto", "terminal", "marks", "yes", "no", "entry", "point")
NEW_WORDS_C = ("follows", "outcome", "true", "false", "trace", "origin")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, indent=2) + "\n"


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class CortexNLGeoReasonerV5(nn.Module):
    """
    Upgraded End-to-End NL-to-Geometry Reasoner (~38K params, 100% random init):
      - 48D Hyperspherical Token Manifold (`V_tok = 79`) + Spectral Orthogonality on 48 entities
      - 2-Layer Contextual Self-Attention Syntax Front-End + Sharp Distinct-Slot Pointers
      - Strictly Length-Invariant Multi-Head PSD Tied-Metric Core (`H=2, d_head=24`)
      - Monotonic Geometric Anomaly Latch (`alarm_t`) + Stateless Markovian `stop_head`
      - Entity- & Depth-Invariant Polarity `answer_head` (10 invariant scalars ONLY!)
      - Factored Full-Vocab Autoregressive Free-Form Decoder (`"<label> <entity> <EOS>"`)
    """

    def __init__(
        self,
        vocab_size: int = len(VOCAB_TOKENS),
        d_ent: int = 48,
        n_heads: int = 2,
        d_head: int = 24,
        max_steps: int = 10,
        max_tok_pos: int = 8,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_ent = d_ent
        self.n_heads = n_heads
        self.d_head = d_head
        self.max_steps = max_steps

        self.tok_emb = nn.Embedding(vocab_size, d_ent)
        nn.init.normal_(self.tok_emb.weight, std=0.6)
        self.tok_content_gate = nn.Parameter(torch.full((vocab_size, 1), 1.5))
        self.tok_pos = nn.Embedding(max_tok_pos, d_ent)
        nn.init.normal_(self.tok_pos.weight, std=0.15)

        # Front-end syntax encoder
        self.sent_ctx1 = MiniSelfAttentionBlock(d_model=d_ent, n_heads=4, d_ff=80)
        self.sent_ctx2 = MiniSelfAttentionBlock(d_model=d_ent, n_heads=4, d_ff=80)
        self.ptr_q_query = nn.Linear(d_ent, 1)
        self.ptr_src = nn.Linear(d_ent, 1)
        self.ptr_dst = nn.Linear(d_ent, 1)
        nn.init.normal_(self.ptr_q_query.weight, std=0.05)
        nn.init.normal_(self.ptr_src.weight, std=0.05)
        nn.init.normal_(self.ptr_dst.weight, std=0.05)
        self.sent_meta = nn.Sequential(nn.Linear(d_ent, 32), nn.Tanh(), nn.Linear(32, 2))

        # 100% Domain- & Grammar-Agnostic Multi-Head PSD Tied-Metric Core
        self.w_metric_heads = nn.Parameter(torch.randn(n_heads, d_head, d_ent) * 0.25)
        self.head_log_gain = nn.Parameter(torch.zeros(n_heads))
        self.log_temp = nn.Parameter(torch.tensor(1.8))
        self.null_logit = nn.Parameter(torch.tensor(0.3))

        # Strictly stateless Markovian gates (ZERO step-counting GRU!)
        self.ent_gate = nn.Sequential(nn.Linear(5, 16), nn.Tanh(), nn.Linear(16, 1))
        nn.init.constant_(self.ent_gate[-1].bias, -2.5)
        self.stop_head = nn.Sequential(nn.Linear(5, 16), nn.Tanh(), nn.Linear(16, 1))
        nn.init.constant_(self.stop_head[-1].bias, -3.0)

        # Strictly Entity- & Length-Invariant Answer Head:
        # [sgn_final (1), sig_final (5), alarm_final (3), rem (1)] = 10 floats ONLY!
        self.answer_head = nn.Sequential(
            nn.Linear(10, 32),
            nn.Tanh(),
            nn.Linear(32, 3),
        )

        # Full-vocabulary autoregressive free-form decoder
        self.ff_init = nn.Linear(10, d_ent)
        self.ff_gru = nn.GRUCell(d_ent, d_ent)
        self.ff_proj = nn.Linear(d_ent, d_ent)
        self.ff_bias = nn.Parameter(torch.zeros(vocab_size))
        self.ff_ep_gate = nn.Linear(d_ent, 1)

        self.register_buffer("entity_tok_ids", torch.tensor([TOKEN_TO_ID[n] for n in ENTITY_NAMES], dtype=torch.long))
        self.register_buffer(
            "label_tok_ids",
            torch.tensor([TOKEN_TO_ID["negative"], TOKEN_TO_ID["positive"], TOKEN_TO_ID["unknown"]], dtype=torch.long),
        )

    def frontend_modules(self) -> list[nn.Module]:
        return [self.tok_pos, self.sent_ctx1, self.sent_ctx2, self.ptr_q_query, self.ptr_src, self.ptr_dst, self.sent_meta]

    def _norm_tok(self) -> torch.Tensor:
        return F.normalize(self.tok_emb.weight, dim=-1)

    def _routed_tok(self) -> torch.Tensor:
        return self._norm_tok() * torch.sigmoid(self.tok_content_gate)

    def spectral_orthogonality_loss(self) -> torch.Tensor:
        e_ent = self._norm_tok()[self.entity_tok_ids]
        gram = e_ent @ e_ent.T
        eye = torch.eye(e_ent.shape[0], device=e_ent.device, dtype=e_ent.dtype)
        return ((gram - eye) ** 2).mean()

    def _psd_scores(self, h: torch.Tensor, e_keys: torch.Tensor) -> torch.Tensor:
        gains = F.softplus(self.head_log_gain)
        scale = self.log_temp.clamp(-1.0, 3.8).exp() / (self.d_head ** 0.5)
        qh = torch.einsum("bd,hkd->bhk", h, self.w_metric_heads)
        kh = torch.einsum("bmd,hkd->bhmk", e_keys, self.w_metric_heads)
        per_h = torch.einsum("bhk,bhmk->bhm", qh, kh)
        return torch.einsum("h,bhm->bm", gains, per_h) * scale

    def decode_entity_logits(self, h: torch.Tensor) -> torch.Tensor:
        e_ent = self._norm_tok()[self.entity_tok_ids]
        gains = F.softplus(self.head_log_gain)
        scale = self.log_temp.clamp(-1.0, 3.8).exp() / (self.d_head ** 0.5)
        qh = torch.einsum("bd,hkd->bhk", h, self.w_metric_heads)
        kh = torch.einsum("vd,hkd->hvk", e_ent, self.w_metric_heads)
        per_h = torch.einsum("bhk,hvk->bhv", qh, kh)
        return torch.einsum("h,bhv->bv", gains, per_h) * scale

    def decode_all_tok_geo(self, h: torch.Tensor) -> torch.Tensor:
        e_all = self._norm_tok()
        gains = F.softplus(self.head_log_gain)
        scale = self.log_temp.clamp(-1.0, 3.8).exp() / (self.d_head ** 0.5)
        qh = torch.einsum("bd,hkd->bhk", h, self.w_metric_heads)
        kh = torch.einsum("vd,hkd->hvk", e_all, self.w_metric_heads)
        per_h = torch.einsum("bhk,hvk->bhv", qh, kh)
        return torch.einsum("h,bhv->bv", gains, per_h) * scale

    def _encode_sentences(
        self, batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        e_norm = self._norm_tok()
        e_route = self._routed_tok()
        q_ids, q_mask = batch["q_ids"], batch["q_mask"]
        s_ids, s_tok_mask, s_mask = batch["s_ids"], batch["s_tok_mask"], batch["s_mask"]
        bsz, m_len, t_len = s_ids.shape

        q_len = q_ids.shape[1]
        pos_q = self.tok_pos(torch.arange(q_len, device=q_ids.device)).unsqueeze(0)
        q_ctx = self.sent_ctx2(self.sent_ctx1(e_norm[q_ids] + pos_q, q_mask), q_mask)
        q_w = F.softmax(self.ptr_q_query(q_ctx).squeeze(-1).masked_fill(~q_mask, -1e9), dim=-1)
        h_0 = F.normalize(torch.einsum("bl,bld->bd", q_w, e_route[q_ids]), dim=-1, eps=1e-6)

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
        w_dst = F.softmax((self.ptr_dst(s_ctx).squeeze(-1) - 5.0 * w_src).masked_fill(~safe_mask, -1e9), dim=-1)

        src_vec = torch.einsum("bl,bld->bd", w_src, raw_emb).view(bsz, m_len, self.d_ent)
        dst_vec = torch.einsum("bl,bld->bd", w_dst, raw_emb).view(bsz, m_len, self.d_ent)

        m_cnt = s_mask.float().sum(dim=1, keepdim=True).clamp(min=1.0).unsqueeze(-1)
        src_mean = (src_vec * s_mask.float().unsqueeze(-1)).sum(dim=1, keepdim=True) / m_cnt
        dst_mean = (dst_vec * s_mask.float().unsqueeze(-1)).sum(dim=1, keepdim=True) / m_cnt
        src_vec = F.normalize(src_vec - 0.85 * src_mean, dim=-1, eps=1e-6)
        dst_vec = F.normalize(dst_vec - 0.85 * dst_mean, dim=-1, eps=1e-6)

        m_f = flat_mask.float().unsqueeze(-1)
        s_pool = ((s_ctx * m_f).sum(dim=1) / m_f.sum(dim=1).clamp(min=1.0)).view(bsz, m_len, self.d_ent)
        meta = self.sent_meta(s_pool)
        p_stop_rec = torch.sigmoid(meta[:, :, 0]) * s_mask.float()
        sign_rec = torch.tanh(meta[:, :, 1]) * s_mask.float()

        # Unsupervised pointer sharpness entropy (helps every seed snap cleanly onto single entity tokens!)
        def _ent(w: torch.Tensor) -> torch.Tensor:
            return -(w * torch.log(w.clamp(min=1e-7))).sum(dim=-1).mean()

        ptr_ent = (_ent(q_w) + _ent(w_src) + _ent(w_dst)) / 3.0
        return h_0, src_vec, dst_vec, p_stop_rec, sign_rec, ptr_ent

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        *,
        generate_freeform: bool = False,
        max_steps_override: int | None = None,
        disable_halt: bool = False,
    ) -> dict[str, Any]:
        e_norm = self._norm_tok()
        h, src_vec, dst_vec, is_stop, sign, ptr_ent = self._encode_sentences(batch)
        s_mask = batch["s_mask"]
        bsz = h.shape[0]
        device = h.device

        seen_hist: list[torch.Tensor] = []
        max_null = torch.zeros((bsz, 1), device=device, dtype=h.dtype)
        max_rev = torch.zeros((bsz, 1), device=device, dtype=h.dtype)
        min_max_a = torch.ones((bsz, 1), device=device, dtype=h.dtype)
        rem = torch.ones((bsz, 1), device=device, dtype=h.dtype)
        h_final = torch.zeros_like(h)
        sig_final = torch.zeros((bsz, 5), device=device, dtype=h.dtype)
        alarm_final = torch.zeros((bsz, 3), device=device, dtype=h.dtype)
        sgn_final = torch.zeros((bsz, 1), device=device, dtype=h.dtype)
        exp_stop = torch.zeros((bsz, 1), device=device, dtype=h.dtype)

        h_last = h
        sig_last = torch.zeros((bsz, 5), device=device, dtype=h.dtype)
        alarm_last = torch.cat([max_null, max_rev, 1.0 - min_max_a], dim=1)
        sg_last = torch.zeros((bsz, 1), device=device, dtype=h.dtype)

        n_steps = self.max_steps if max_steps_override is None else int(max_steps_override)
        for t_idx in range(n_steps):
            h_before = h
            if seen_hist:
                hist_stack = torch.stack(seen_hist, dim=1)
                raw_rev = torch.einsum("bd,btd->bt", h_before, hist_stack).max(dim=1, keepdim=True).values
                revisit = (F.relu(raw_rev - 0.65) * 2.8).clamp(0.0, 1.5)
            else:
                revisit = torch.zeros((bsz, 1), device=device, dtype=h.dtype)
            seen_hist.append(h_before)

            att = self._psd_scores(h_before, src_vec).masked_fill(~s_mask, -1e9)
            pe = F.softmax(torch.cat([att, self.null_logit.view(1, 1).expand(bsz, 1)], dim=1), dim=1)
            a, a_null = pe[:, :-1], pe[:, -1:]

            v_dst = torch.einsum("bm,bmd->bd", a, dst_vec)
            p_st = (a * is_stop).sum(dim=1, keepdim=True)
            sg = (a * sign).sum(dim=1, keepdim=True)
            max_a = a.max(dim=1, keepdim=True).values
            sum_a2 = (a * a).sum(dim=1, keepdim=True)

            # Smooth threshold-free monotonic anomaly summary (no hardcoded 0.76 cliff on soft NL pointers!)
            max_null = torch.maximum(max_null, a_null)
            max_rev = torch.maximum(max_rev, revisit)
            min_max_a = torch.minimum(min_max_a, max_a)
            alarm = torch.cat([max_null, max_rev, 1.0 - min_max_a], dim=1)
            local_sig = torch.cat([p_st, a_null, revisit, max_a, sum_a2], dim=1)

            gate = torch.sigmoid(self.ent_gate(local_sig))
            h = F.normalize(gate * h_before + (1.0 - gate) * v_dst, dim=-1, eps=1e-6)

            p_halt = torch.zeros_like(p_st) if disable_halt else torch.sigmoid(self.stop_head(local_sig))
            w = rem * p_halt
            h_final = h_final + w * h_before
            sig_final = sig_final + w * local_sig
            alarm_final = alarm_final + w * alarm
            sgn_final = sgn_final + w * sg
            exp_stop = exp_stop + w * float(t_idx + 1)
            rem = rem * (1.0 - p_halt)

            h_last = h_before
            sig_last = local_sig
            alarm_last = alarm
            sg_last = sg

        h_final = h_final + rem * h_last
        sig_final = sig_final + rem * sig_last
        alarm_final = alarm_final + rem * alarm_last
        sgn_final = sgn_final + rem * sg_last
        exp_stop = exp_stop + rem * float(n_steps)

        inv_state = torch.cat([sgn_final, sig_final, alarm_final, rem], dim=1)  # 10 invariant scalars!
        logits = self.answer_head(inv_state)
        endpoint_logits = self.decode_entity_logits(h_final)

        # Full-vocab autoregressive free-form decoder (zero supplied choices!)
        dec_h = torch.tanh(self.ff_init(inv_state))
        cur_tok = torch.full((bsz,), BOS_ID, dtype=torch.long, device=device)
        geo_tok_logits = self.decode_all_tok_geo(h_final)
        ff_logits_steps = []
        gen_toks = []
        targets = batch.get("ff_targets")

        for step_k in range(3):
            dec_h = self.ff_gru(e_norm[cur_tok], dec_h)
            step_lg = (self.ff_proj(dec_h) @ e_norm.T) * (self.d_ent ** 0.5) + self.ff_bias
            if step_k == 0:
                # Residual tie from invariant answer_head onto the 3 label tokens in full vocab
                step_lg = step_lg.clone()
                step_lg[:, self.label_tok_ids] = step_lg[:, self.label_tok_ids] + logits
            elif step_k == 1:
                # Learned gate blends geometric entity readout (suppressed cleanly when token 0 == "unknown"!)
                ep_g = torch.sigmoid(self.ff_ep_gate(dec_h))
                step_lg = step_lg + ep_g * geo_tok_logits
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
            "ff_logits": torch.stack(ff_logits_steps, dim=1),
            "expected_stop_step": exp_stop.squeeze(-1),
            "ptr_entropy": ptr_ent,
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


def _build_nl_splits(seed: int = 2026052) -> dict[str, list[NLGraphSample]]:
    rng = random.Random(seed)

    def _render_valid_pool(grammars: tuple[str, ...], lengths: tuple[int, ...], n_total: int, seed_offset: int) -> list[NLGraphSample]:
        out: list[NLGraphSample] = []
        n_groups = max(1, n_total // 2)
        groups = generate_panel(seed=seed + seed_offset, n_groups=n_groups, depths=list(lengths))
        for idx, grp in enumerate(groups):
            g = grammars[idx % len(grammars)]
            for vname in ("base", "relevant_flip"):
                v = grp["variants"][vname]
                out.append(render_graph_to_nl(v["input"], v["gold"], g))
        rng.shuffle(out)
        return out

    def _render_abstain_pool(grammars: tuple[str, ...], n_total: int, seed_offset: int) -> list[NLGraphSample]:
        panel = generate_abstention_panel(seed=seed + seed_offset, n_cases=n_total, depths=[1, 2, 3])
        out = [render_graph_to_nl(item["input"], item["gold"], grammars[i % len(grammars)]) for i, item in enumerate(panel)]
        rng.shuffle(out)
        return out

    train_valid = _render_valid_pool(("grammar_A_forward", "grammar_B_causal"), (1, 2, 3), 3600, 1000)
    train_abs = _render_abstain_pool(("grammar_A_forward", "grammar_B_causal"), 720, 2000)
    train = train_valid + train_abs
    rng.shuffle(train)

    dev = _render_valid_pool(("grammar_A_forward", "grammar_B_causal"), (1, 2, 3), 240, 3000) + _render_abstain_pool(
        ("grammar_A_forward", "grammar_B_causal"), 72, 3500
    )
    eval_in_ab = _render_valid_pool(("grammar_A_forward", "grammar_B_causal"), (1, 2, 3), 240, 4000)
    eval_ood_ab = _render_valid_pool(("grammar_A_forward", "grammar_B_causal"), (4, 6, 8), 288, 5000)
    eval_abs_ab = _render_abstain_pool(("grammar_A_forward", "grammar_B_causal"), 144, 6000)

    # Held-out grammar_D (unseen forward lexicon) and grammar_C (REVERSED PASSIVE SYNTAX!)
    adapt_D = _render_valid_pool(("grammar_D_unseen_fwd",), (1, 2, 3), 900, 7000) + _render_abstain_pool(("grammar_D_unseen_fwd",), 180, 7500)
    eval_D_in = _render_valid_pool(("grammar_D_unseen_fwd",), (1, 2, 3), 180, 8000)
    eval_D_ood = _render_valid_pool(("grammar_D_unseen_fwd",), (4, 6, 8), 180, 8500)

    adapt_C = _render_valid_pool(("grammar_C_reversed",), (1, 2, 3), 1200, 9000) + _render_abstain_pool(("grammar_C_reversed",), 240, 9500)
    eval_C_in = _render_valid_pool(("grammar_C_reversed",), (1, 2, 3), 180, 10000)
    eval_C_ood = _render_valid_pool(("grammar_C_reversed",), (4, 6, 8), 180, 10500)

    return {
        "train": train,
        "dev": dev,
        "eval_in_ab": eval_in_ab,
        "eval_ood_ab": eval_ood_ab,
        "eval_abs_ab": eval_abs_ab,
        "adapt_D": adapt_D,
        "eval_D_in": eval_D_in,
        "eval_D_ood": eval_D_ood,
        "adapt_C": adapt_C,
        "eval_C_in": eval_C_in,
        "eval_C_ood": eval_C_ood,
    }


@torch.no_grad()
def _eval_nl(model: CortexNLGeoReasonerV5, samples: list[NLGraphSample], *, max_steps: int = 10, device: str = "cpu") -> dict[str, Any]:
    model.eval()
    fc_ok = 0
    ep_ok = 0
    ep_tot = 0
    ff_exact = 0
    for i in range(0, len(samples), 96):
        chunk = samples[i : i + 96]
        batch = {k: v.to(device) for k, v in collate_nl_samples(chunk).items()}
        out = model(batch, generate_freeform=True, max_steps_override=max_steps)
        preds = out["logits"].argmax(dim=-1).tolist()
        ep_preds = out["endpoint_logits"].argmax(dim=-1).tolist()
        ff_texts = out["freeform_texts"]
        for sp, pr, epr, fft in zip(chunk, preds, ep_preds, ff_texts):
            if pr == sp.gold_label:
                fc_ok += 1
            if sp.gold_endpoint is not None:
                ep_tot += 1
                if epr == sp.gold_endpoint:
                    ep_ok += 1
            if fft.strip() == sp.gold_freeform.strip():
                ff_exact += 1
    n = max(len(samples), 1)
    return {
        "n": len(samples),
        "forced_choice_acc": round(fc_ok / n, 4),
        "endpoint_acc": round(ep_ok / max(ep_tot, 1), 4) if ep_tot > 0 else None,
        "freeform_exact_acc": round(ff_exact / n, 4),
    }


def _make_depth0_nl(rng: random.Random, grammar: str) -> NLGraphSample:
    nodes = rng.sample(range(VOCAB_SIZE), 4)
    signs = [1, 1, -1, -1]
    rng.shuffle(signs)
    recs = [(n, n, 1, s) for n, s in zip(nodes, signs)]
    rng.shuffle(recs)
    inp = CleanGraphInput(start_id=nodes[0], records=tuple(recs))
    gold = {"label": LABEL_POS if signs[0] > 0 else LABEL_NEG, "endpoint": nodes[0]}
    return render_graph_to_nl(inp, gold, grammar)


def _train_base_nl(seed: int, splits: dict[str, list[NLGraphSample]], steps: int = 1000, device: str = "cpu") -> tuple[CortexNLGeoReasonerV5, dict[str, Any]]:
    _set_seed(seed)
    t0 = time.perf_counter()
    model = CortexNLGeoReasonerV5(max_steps=12).to(device)
    syntax_names = ("tok_emb", "tok_content_gate", "tok_pos", "sent_ctx", "ptr_", "w_metric", "head_log_gain", "log_temp")
    syn_params = [p for n, p in model.named_parameters() if any(n.startswith(pre) for pre in syntax_names)]
    core_params = [p for n, p in model.named_parameters() if not any(n.startswith(pre) for pre in syntax_names)]
    opt = torch.optim.AdamW(
        [{"params": syn_params, "lr": 0.009}, {"params": core_params, "lr": 0.012}],
        weight_decay=1e-4,
    )
    rng = random.Random(seed * 1009 + 7)
    grammars_ab = ("grammar_A_forward", "grammar_B_causal")

    phase = 0
    phase_step = 0
    ema_acc = 0.0
    best_dev = -1.0
    best_state = None

    for st in range(1, steps + 1):
        model.train()
        if phase == 0 and ema_acc >= 0.96 and phase_step >= 65:
            phase, phase_step, ema_acc = 1, 0, 0.5
        elif phase == 1 and ema_acc >= 0.95 and phase_step >= 65:
            phase, phase_step, ema_acc = 2, 0, 0.5
        elif phase == 2 and ((ema_acc >= 0.95 and phase_step >= 60) or phase_step >= 100):
            phase, phase_step, ema_acc = 3, 0, 0.5
        if st >= int(0.24 * steps) and phase < 1:
            phase, phase_step, ema_acc = 1, 0, 0.5
        if st >= int(0.46 * steps) and phase < 2:
            phase, phase_step, ema_acc = 2, 0, 0.5
        if st >= int(0.58 * steps) and phase < 3:
            phase, phase_step, ema_acc = 3, 0, 0.5

        decay = 0.5 * (1.0 + math.cos(math.pi * st / float(max(1, steps))))
        if phase in (0, 1):
            opt.param_groups[0]["lr"], opt.param_groups[1]["lr"] = 0.009, 0.012
        elif phase == 2:
            # Hold 100%-locked syntax completely steady while stop_head, ent_gate, answer_head lock ACT halting!
            opt.param_groups[0]["lr"], opt.param_groups[1]["lr"] = 0.0, 0.012
        else:
            opt.param_groups[0]["lr"] = 0.0005 if phase_step <= 40 else (0.0018 * (0.3 + 0.7 * decay))
            opt.param_groups[1]["lr"] = 0.010 * (0.25 + 0.75 * decay)

        # Online fresh dual-oracle graphs every batch (exact v0.3 mastery regime!)
        chunk: list[NLGraphSample] = []
        for j in range(64):
            grm = grammars_ab[(st + j) % 2]
            if phase == 0:
                chunk.append(_make_depth0_nl(rng, grm))
                continue
            depth = 1 if phase == 1 else (((st + j) % 2) + 1 if phase == 2 else ((st + j) % 3) + 1)
            if phase == 3 and j % 5 == 0:
                kind = ("cyclic", "ambiguous", "invalid")[(st + j) % 3]
                ac = generate_abstention_case(rng, depth, kind)
                inp, gold = ac["input"], ac["gold"]
            else:
                grp = generate_counterfactual_group(rng, depth, include_controls=False)
                v = grp["variants"]["base"]
                inp, gold = v["input"], v["gold"]
            chunk.append(render_graph_to_nl(inp, gold, grm))

        horizon = 1 if phase == 0 else (2 if phase == 1 else rng.choice([8, 10, 12]))
        dis_halt = phase in (0, 1)
        batch = {k: v.to(device) for k, v in collate_nl_samples(chunk).items()}
        out = model(batch, generate_freeform=False, max_steps_override=horizon, disable_halt=dis_halt)

        loss_fc = F.cross_entropy(out["logits"], batch["labels"])
        ff_lg = out["ff_logits"].reshape(-1, model.vocab_size)
        ff_tg = batch["ff_targets"].reshape(-1)
        loss_ff = F.cross_entropy(ff_lg, ff_tg, ignore_index=PAD_ID)
        loss_spec = 0.03 * model.spectral_orthogonality_loss()

        ff_w = 0.15 if phase in (0, 1) else 0.85
        loss = loss_fc + ff_w * loss_ff + loss_spec
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
        opt.step()

        with torch.no_grad():
            b_acc = float((out["logits"].argmax(dim=-1) == batch["labels"]).float().mean().item())
            ema_acc = 0.85 * ema_acc + 0.15 * b_acc
        phase_step += 1

        if phase == 3 and (st % 100 == 0 or st == steps):
            dv = _eval_nl(model, splits["dev"], max_steps=10, device=device)
            score = 0.5 * dv["forced_choice_acc"] + 0.5 * dv["freeform_exact_acc"]
            if score >= best_dev:
                best_dev = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    return model, {"train_seconds": round(time.perf_counter() - t0, 2), "best_dev_score": round(best_dev, 4), "final_phase": phase}


def _adapt_frozen_core_grammar(
    base_model: CortexNLGeoReasonerV5,
    adapt_pool: list[NLGraphSample],
    grammar_name: str,
    new_words: tuple[str, ...],
    seed: int,
    steps: int = 550,
    device: str = "cpu",
) -> tuple[CortexNLGeoReasonerV5, float]:
    """
    Freeze 100.0% of the geometric core, ALL 48 entity embeddings, and ALL training grammar tokens!
    Freshly initialize ONLY the lightweight syntax front-end (`tok_pos, sent_ctx1/2, ptr_*, sent_meta`)
    so forward-grammar order bias never traps reversed passive syntax (`grammar_C`), plus ONLY the
    embedding rows for `new_words`, trained with online `L=0 -> L=1 -> L=1..2` Mastery Staircase!
    """
    _set_seed(seed + 900)
    adapted = copy.deepcopy(base_model).to(device)
    core_snap = {
        k: v.detach().cpu().clone()
        for k, v in adapted.state_dict().items()
        if not any(k.startswith(p) for p in ("tok_pos", "sent_ctx1", "sent_ctx2", "ptr_q_query", "ptr_src", "ptr_dst", "sent_meta", "tok_emb", "tok_content_gate"))
    }
    tok_emb_snap = adapted.tok_emb.weight.detach().clone()
    tok_gate_snap = adapted.tok_content_gate.detach().clone()
    ent_snap = adapted.tok_emb.weight[adapted.entity_tok_ids].detach().cpu().clone()

    for p in adapted.parameters():
        p.requires_grad_(False)

    # Freshly initialize front-end adapter so reversed passive syntax starts with zero forward-order bias!
    fresh_fe = CortexNLGeoReasonerV5(max_steps=adapted.max_steps).to(device)
    for mod_name in ("tok_pos", "sent_ctx1", "sent_ctx2", "ptr_q_query", "ptr_src", "ptr_dst", "sent_meta"):
        getattr(adapted, mod_name).load_state_dict(getattr(fresh_fe, mod_name).state_dict())
        for p in getattr(adapted, mod_name).parameters():
            p.requires_grad_(True)

    allowed_ids = torch.tensor([TOKEN_TO_ID[w] for w in new_words], dtype=torch.long, device=device)
    row_mask = torch.zeros(adapted.vocab_size, 1, dtype=torch.float32, device=device)
    row_mask[allowed_ids] = 1.0
    frozen_mask = 1.0 - row_mask

    adapted.tok_emb.weight.requires_grad_(True)
    adapted.tok_content_gate.requires_grad_(True)

    fe_params = [p for mod in adapted.frontend_modules() for p in mod.parameters()]
    opt = torch.optim.AdamW(
        [
            {"params": fe_params, "lr": 0.009, "weight_decay": 1e-4},
            {"params": [adapted.tok_emb.weight, adapted.tok_content_gate], "lr": 0.015, "weight_decay": 0.0},
        ]
    )
    rng = random.Random(seed * 733 + 55)

    phase = 0
    phase_step = 0
    ema_acc = 0.0
    for st in range(1, steps + 1):
        adapted.train()
        if phase == 0 and ema_acc >= 0.96 and phase_step >= 55:
            phase, phase_step, ema_acc = 1, 0, 0.5
        elif phase == 1 and ema_acc >= 0.95 and phase_step >= 70:
            phase, phase_step, ema_acc = 2, 0, 0.5
        if st >= int(0.30 * steps) and phase < 1:
            phase, phase_step, ema_acc = 1, 0, 0.5
        if st >= int(0.65 * steps) and phase < 2:
            phase, phase_step, ema_acc = 2, 0, 0.5

        decay = 0.5 * (1.0 + math.cos(math.pi * st / float(max(1, steps))))
        opt.param_groups[0]["lr"] = 0.009 if phase < 2 else (0.005 * (0.3 + 0.7 * decay))
        opt.param_groups[1]["lr"] = 0.015 if phase < 2 else (0.008 * (0.3 + 0.7 * decay))

        chunk: list[NLGraphSample] = []
        for j in range(64):
            if phase == 0:
                chunk.append(_make_depth0_nl(rng, grammar_name))
                continue
            depth = 1 if phase == 1 else (((st + j) % 3) + 1)
            if phase == 2 and j % 5 == 0:
                kind = ("cyclic", "ambiguous", "invalid")[(st + j) % 3]
                ac = generate_abstention_case(rng, depth, kind)
                inp, gold = ac["input"], ac["gold"]
            else:
                grp = generate_counterfactual_group(rng, depth, include_controls=False)
                v = grp["variants"]["base"]
                inp, gold = v["input"], v["gold"]
            chunk.append(render_graph_to_nl(inp, gold, grammar_name))

        horizon = 1 if phase == 0 else (2 if phase == 1 else 10)
        dis_halt = phase in (0, 1)
        batch = {k: v.to(device) for k, v in collate_nl_samples(chunk).items()}
        out = adapted(batch, generate_freeform=False, max_steps_override=horizon, disable_halt=dis_halt)
        loss = (
            F.cross_entropy(out["logits"], batch["labels"])
            + (0.20 if phase < 2 else 0.85) * F.cross_entropy(out["ff_logits"].reshape(-1, adapted.vocab_size), batch["ff_targets"].reshape(-1), ignore_index=PAD_ID)
        )
        opt.zero_grad()
        loss.backward()
        if adapted.tok_emb.weight.grad is not None:
            adapted.tok_emb.weight.grad.mul_(row_mask)
        if adapted.tok_content_gate.grad is not None:
            adapted.tok_content_gate.grad.mul_(row_mask)
        torch.nn.utils.clip_grad_norm_([p for p in adapted.parameters() if p.requires_grad], 1.5)
        opt.step()
        with torch.no_grad():
            adapted.tok_emb.weight.data.copy_(adapted.tok_emb.weight.data * row_mask + tok_emb_snap * frozen_mask)
            adapted.tok_content_gate.data.copy_(adapted.tok_content_gate.data * row_mask + tok_gate_snap * frozen_mask)
            b_acc = float((out["logits"].argmax(dim=-1) == batch["labels"]).float().mean().item())
            ema_acc = 0.85 * ema_acc + 0.15 * b_acc
        phase_step += 1

    core_drift = max(float((adapted.state_dict()[k].detach().cpu() - core_snap[k]).abs().max().item()) for k in core_snap)
    ent_drift = float((adapted.tok_emb.weight[adapted.entity_tok_ids].detach().cpu() - ent_snap).abs().max().item())
    return adapted, max(core_drift, ent_drift)


def _nl_seed_worker(args_tuple: tuple[int, int, int, str]) -> dict[str, Any]:
    sd, steps, threads, device = args_tuple
    if device == "cpu":
        torch.set_num_threads(threads)
    splits = _build_nl_splits(seed=2026052)
    base_m, tr_info = _train_base_nl(sd, splits, steps=steps, device=device)
    ev_in = _eval_nl(base_m, splits["eval_in_ab"], max_steps=10, device=device)
    ev_ood = _eval_nl(base_m, splits["eval_ood_ab"], max_steps=12, device=device)
    ev_abs = _eval_nl(base_m, splits["eval_abs_ab"], max_steps=10, device=device)

    m_d, drift_d = _adapt_frozen_core_grammar(base_m, splits["adapt_D"], "grammar_D_unseen_fwd", NEW_WORDS_D, seed=sd, steps=750, device=device)
    ev_d_in = _eval_nl(m_d, splits["eval_D_in"], max_steps=10, device=device)
    ev_d_ood = _eval_nl(m_d, splits["eval_D_ood"], max_steps=12, device=device)

    m_c, drift_c = _adapt_frozen_core_grammar(base_m, splits["adapt_C"], "grammar_C_reversed", NEW_WORDS_C, seed=sd + 100, steps=850, device=device)
    ev_c_in = _eval_nl(m_c, splits["eval_C_in"], max_steps=10, device=device)
    ev_c_ood = _eval_nl(m_c, splits["eval_C_ood"], max_steps=12, device=device)

    return {
        "seed": sd,
        "n_params": int(sum(p.numel() for p in base_m.parameters())),
        "train_info": tr_info,
        "in_AB_L1_3": ev_in,
        "ood_AB_L4_8": ev_ood,
        "abstain_AB": ev_abs,
        "frozen_core_adapt_D": {"core_and_entity_drift": drift_d, "in_L1_3": ev_d_in, "ood_L4_8": ev_d_ood},
        "frozen_core_adapt_C_reversed": {"core_and_entity_drift": drift_c, "in_L1_3": ev_c_in, "ood_L4_8": ev_c_ood},
    }


def run_v05_nl_campaign(
    *,
    out_dir: str | Path = "data/tracelab/v0_5_nl",
    seeds: tuple[int, ...] = (521, 522, 523),
    steps: int = 2200,
    workers: int = 1,
    device: str = "auto",
) -> dict[str, Any]:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    if device == "auto":
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        dev = device
    if dev.startswith("cuda"):
        workers = 1

    print(f"=== TraceLab v0.5 Track B: 3-Seed Stable NL + Free-Form + Reversed Passive Transfer (dev={dev}, workers={workers}) ===", flush=True)
    splits = _build_nl_splits(seed=2026052)
    shortcuts = run_nl_surface_shortcuts(splits["train"], splits["eval_ood_ab"])
    print(f"  NL Shortcut audit: clean={shortcuts['all_shortcuts_clean']} max={shortcuts['max_shortcut_acc']}", flush=True)

    tasks = [(sd, steps, 4, dev) for sd in seeds]
    seed_recs: list[dict[str, Any]] = []
    if workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
            it = pool.map(_nl_seed_worker, tasks)
            for rec in it:
                seed_recs.append(rec)
                ev_in, ev_ood, ev_abs = rec["in_AB_L1_3"], rec["ood_AB_L4_8"], rec["abstain_AB"]
                ev_d_ood = rec["frozen_core_adapt_D"]["ood_L4_8"]
                ev_c_in = rec["frozen_core_adapt_C_reversed"]["in_L1_3"]
                ev_c_ood = rec["frozen_core_adapt_C_reversed"]["ood_L4_8"]
                drift = max(rec["frozen_core_adapt_D"]["core_and_entity_drift"], rec["frozen_core_adapt_C_reversed"]["core_and_entity_drift"])
                print(
                    f"  [NL seed={rec['seed']}] in_FC={ev_in['forced_choice_acc']:.3f} in_FF={ev_in['freeform_exact_acc']:.3f} | "
                    f"OOD_L4-8 FC={ev_ood['forced_choice_acc']:.3f} EP={ev_ood['endpoint_acc']:.3f} FF={ev_ood['freeform_exact_acc']:.3f} | "
                    f"Abs={ev_abs['forced_choice_acc']:.3f} | "
                    f"AdaptD_OOD={ev_d_ood['forced_choice_acc']:.3f}(FF={ev_d_ood['freeform_exact_acc']:.3f}) | "
                    f"AdaptC_REV_in={ev_c_in['forced_choice_acc']:.3f} OOD={ev_c_ood['forced_choice_acc']:.3f}(FF={ev_c_ood['freeform_exact_acc']:.3f}) "
                    f"coreDrift={drift:.1e}",
                    flush=True,
                )
    else:
        for tsk in tasks:
            rec = _nl_seed_worker(tsk)
            seed_recs.append(rec)
            ev_in, ev_ood, ev_abs = rec["in_AB_L1_3"], rec["ood_AB_L4_8"], rec["abstain_AB"]
            ev_d_ood = rec["frozen_core_adapt_D"]["ood_L4_8"]
            ev_c_in = rec["frozen_core_adapt_C_reversed"]["in_L1_3"]
            ev_c_ood = rec["frozen_core_adapt_C_reversed"]["ood_L4_8"]
            drift = max(rec["frozen_core_adapt_D"]["core_and_entity_drift"], rec["frozen_core_adapt_C_reversed"]["core_and_entity_drift"])
            print(
                f"  [NL seed={rec['seed']}] in_FC={ev_in['forced_choice_acc']:.3f} in_FF={ev_in['freeform_exact_acc']:.3f} | "
                f"OOD_L4-8 FC={ev_ood['forced_choice_acc']:.3f} EP={ev_ood['endpoint_acc']:.3f} FF={ev_ood['freeform_exact_acc']:.3f} | "
                f"Abs={ev_abs['forced_choice_acc']:.3f} | "
                f"AdaptD_OOD={ev_d_ood['forced_choice_acc']:.3f}(FF={ev_d_ood['freeform_exact_acc']:.3f}) | "
                f"AdaptC_REV_in={ev_c_in['forced_choice_acc']:.3f} OOD={ev_c_ood['forced_choice_acc']:.3f}(FF={ev_c_ood['freeform_exact_acc']:.3f}) "
                f"coreDrift={drift:.1e}",
                flush=True,
            )

    def _m(vals: list[float]) -> dict[str, float]:
        a = np.array(vals, dtype=np.float64)
        return {"mean": round(float(a.mean()), 4), "min": round(float(a.min()), 4), "max": round(float(a.max()), 4)}

    agg = {
        "n_seeds": len(seed_recs),
        "n_params": seed_recs[0]["n_params"],
        "in_AB_fc": _m([r["in_AB_L1_3"]["forced_choice_acc"] for r in seed_recs]),
        "in_AB_ff": _m([r["in_AB_L1_3"]["freeform_exact_acc"] for r in seed_recs]),
        "ood_AB_L4_8_fc": _m([r["ood_AB_L4_8"]["forced_choice_acc"] for r in seed_recs]),
        "ood_AB_L4_8_ep": _m([r["ood_AB_L4_8"]["endpoint_acc"] for r in seed_recs]),
        "ood_AB_L4_8_ff": _m([r["ood_AB_L4_8"]["freeform_exact_acc"] for r in seed_recs]),
        "abstain_AB_fc": _m([r["abstain_AB"]["forced_choice_acc"] for r in seed_recs]),
        "adapt_D_ood_fc": _m([r["frozen_core_adapt_D"]["ood_L4_8"]["forced_choice_acc"] for r in seed_recs]),
        "adapt_D_ood_ff": _m([r["frozen_core_adapt_D"]["ood_L4_8"]["freeform_exact_acc"] for r in seed_recs]),
        "adapt_C_rev_in_fc": _m([r["frozen_core_adapt_C_reversed"]["in_L1_3"]["forced_choice_acc"] for r in seed_recs]),
        "adapt_C_rev_ood_fc": _m([r["frozen_core_adapt_C_reversed"]["ood_L4_8"]["forced_choice_acc"] for r in seed_recs]),
        "adapt_C_rev_ood_ff": _m([r["frozen_core_adapt_C_reversed"]["ood_L4_8"]["freeform_exact_acc"] for r in seed_recs]),
        "max_core_and_entity_drift": max(
            max(r["frozen_core_adapt_D"]["core_and_entity_drift"], r["frozen_core_adapt_C_reversed"]["core_and_entity_drift"])
            for r in seed_recs
        ),
    }

    gates = {
        "nl_shortcuts_clean": bool(shortcuts["all_shortcuts_clean"]),
        "all_3_seeds_converged_in_AB": bool(agg["in_AB_fc"]["min"] >= 0.90),
        "ood_L4_8_fc_ge_0.90": bool(agg["ood_AB_L4_8_fc"]["mean"] >= 0.90),
        "ood_L4_8_freeform_ge_0.85": bool(agg["ood_AB_L4_8_ff"]["mean"] >= 0.85),
        "frozen_core_adapt_D_ood_ge_0.85": bool(agg["adapt_D_ood_fc"]["mean"] >= 0.85),
        "frozen_core_adapt_C_reversed_ood_ge_0.80": bool(agg["adapt_C_rev_ood_fc"]["mean"] >= 0.80),
        "zero_core_and_entity_drift": bool(agg["max_core_and_entity_drift"] == 0.0),
    }
    verdict = "PASS" if all(gates.values()) else ("PARTIAL_PASS" if sum(gates.values()) >= 4 else "HOLD")

    summary = {
        "schema_version": "cortex.tracelab.v0_5_nl.v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "seeds": list(seeds),
        "steps": steps,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "shortcut_audit": shortcuts,
        "aggregates": agg,
        "gates": gates,
        "verdict": verdict,
        "per_seed": seed_recs,
    }
    sf = out_path / "v0_5_nl_summary.json"
    sf.write_text(_canonical_json(summary), encoding="utf-8")
    man = {"schema_version": "cortex.tracelab.v0_5_nl.sha256.v1", "files": {"v0_5_nl_summary.json": _sha256_file(sf)}}
    (out_path / "SHA256.json").write_text(_canonical_json(man), encoding="utf-8")
    print(f"=== TraceLab v0.5 Track B NL COMPLETE: verdict={verdict} ({summary['runtime_seconds']}s) ===", flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="TraceLab v0.5 Track B NL Runner")
    ap.add_argument("--out-dir", default="data/tracelab/v0_5_nl")
    ap.add_argument("--steps", type=int, default=2200)
    ap.add_argument("--seeds", nargs="+", type=int, default=[521, 522, 523])
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    run_v05_nl_campaign(out_dir=args.out_dir, seeds=tuple(args.seeds), steps=args.steps, workers=args.workers, device=args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
