"""
CORTEX v63: Deep-Layer Wild Sensory Sockets (Wall-1 Demolition Engine v2)
=========================================================================
Architectural Laws Discovered Live in v63A:
  - Law A (Pure Token-Identity Readout): Pointers must read deep contextual
    token self-attention (fusing frozen `h0` + position + Layer-40 `c_l40`),
    whereas value decoders (digits, vaults, unseen entity bindings) must read
    PURE frozen `[h0_cur, h0_prev1]` so they NEVER overfit to training verbs!
  - Law B (Clause-Level Token Self-Attention): A tiny 2-layer self-attention
    block over tokens within each clause lets pointers disambiguate competing
    numbers (e.g. "Transaction 5 moves 6 units" -> 5=step index, 6=amount)
    and competing entities ("Eve and Claire trade positions" -> u=Eve, v=Claire).
  - Parallel 4-Slot Extraction: Uses all 4 concurrent `llama-server` slots via
    ThreadPoolExecutor for ~3.5x faster Layer-40 per-clause extraction.
"""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def split_punctuation_spans(tids: list[int], delim_ids: set[int]) -> list[tuple[int, int]]:
    """Split token IDs strictly on generic punctuation token IDs (no keyword rules)."""
    spans: list[tuple[int, int]] = []
    start = 0
    for i, tid in enumerate(tids):
        if tid in delim_ids:
            if i > start:
                spans.append((start, i))
            start = i + 1
    if start < len(tids):
        spans.append((start, len(tids)))
    return spans or [(0, len(tids))]


class DeepLayerClauseExtractor:
    """Extracts true Layer-40 per-clause semantic vectors `c_l40` + pure `c_h0` & `c_h0_prev1`."""

    def __init__(self, bridge, *, split_commas: bool = False, max_workers: int = 4):
        self.bridge = bridge
        self.split_commas = bool(split_commas)
        self.max_workers = int(max_workers)
        self._cache: dict[str, np.ndarray] = {}
        self.delim_ids = set(bridge.delim_ids)
        if split_commas:
            for tid, tok in enumerate(bridge.vocab):
                s = tok.replace("\u0120", " ").replace("\u010a", "\n")
                if any(ch in s for ch in (",", ":")) and not any(c.isalnum() for c in s):
                    self.delim_ids.add(tid)

    def _embed_one(self, key: str) -> tuple[str, np.ndarray]:
        return key, self.bridge.embed_single(key)

    def _prewarm_cache(self, texts: list[str]) -> None:
        missing = []
        seen = set()
        for t in texts:
            k = t.strip()
            if k and k not in self._cache and k not in seen:
                seen.add(k)
                missing.append(k)
        if not missing:
            return
        with ThreadPoolExecutor(max_workers=self.max_workers) as ex:
            for k, vec in ex.map(self._embed_one, missing):
                self._cache[k] = vec

    def _embed_cached(self, text: str) -> np.ndarray:
        key = text.strip()
        if not key:
            return np.zeros((self.bridge.E_np.shape[1],), dtype=np.float32)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        vec = self.bridge.embed_single(key)
        self._cache[key] = vec
        return vec

    def extract_many(self, prompts: list[str], *, max_toks_per_clause: int = 40) -> list[dict[str, Any]]:
        """Parallel-prewarm ALL unique prompts and clauses across 4 concurrent llama-server slots!"""
        tok_list = []
        span_list = []
        ctext_list = []
        all_to_embed: list[str] = []

        for prompt in prompts:
            tids = self.bridge.tokenize(prompt)
            spans = split_punctuation_spans(tids, self.delim_ids)
            clean_spans: list[tuple[int, int]] = []
            clause_texts: list[str] = []
            for s, e in spans:
                txt = self.bridge.decode_ids(tids[s:e]).strip()
                if txt:
                    clean_spans.append((s, e))
                    clause_texts.append(txt)
            if not clean_spans:
                clean_spans = [(0, len(tids))]
                clause_texts = [prompt.strip() or " "]
            tok_list.append(tids)
            span_list.append(clean_spans)
            ctext_list.append(clause_texts)
            all_to_embed.append(prompt)
            all_to_embed.extend(clause_texts)

        self._prewarm_cache(all_to_embed)

        d = self.bridge.E_np.shape[1]
        results = []
        for prompt, tids, clean_spans, clause_texts in zip(prompts, tok_list, span_list, ctext_list):
            h_last = self._embed_cached(prompt)
            M = len(clean_spans)
            h0_all = torch.tensor(self.bridge.E_np[tids], dtype=torch.float32)
            h0_norm = h0_all / (h0_all.pow(2).mean(dim=-1, keepdim=True).sqrt() + 1e-6)

            c_l40 = torch.zeros((M, d), dtype=torch.float32)
            c_h0 = torch.zeros((M, max_toks_per_clause, d), dtype=torch.float32)
            c_h0_prev = torch.zeros((M, max_toks_per_clause, d), dtype=torch.float32)
            c_h0_next = torch.zeros((M, max_toks_per_clause, d), dtype=torch.float32)
            c_tmask = torch.zeros((M, max_toks_per_clause), dtype=torch.bool)

            for m, ((s, e), ctxt) in enumerate(zip(clean_spans, clause_texts)):
                v40 = torch.tensor(self._embed_cached(ctxt), dtype=torch.float32)
                c_l40[m] = v40 / (v40.pow(2).mean().sqrt() + 1e-6)
                seg = h0_norm[s:min(e, s + max_toks_per_clause)]
                L = seg.shape[0]
                if L == 0:
                    continue
                c_h0[m, :L] = seg
                if L > 1:
                    c_h0_prev[m, 1:L] = seg[:-1]
                    c_h0_next[m, :L - 1] = seg[1:]
                c_tmask[m, :L] = True

            results.append({
                "c_l40": c_l40.to(torch.float16),
                "c_h0": c_h0.to(torch.float16),
                "c_h0_prev": c_h0_prev.to(torch.float16),
                "c_h0_next": c_h0_next.to(torch.float16),
                "c_tmask": c_tmask,
                "h_last": torch.tensor(h_last, dtype=torch.float16),
                "tids": tids,
                "spans": clean_spans,
                "clause_texts": clause_texts,
            })
        return results

    def extract(self, prompt: str, *, max_toks_per_clause: int = 40) -> dict[str, Any]:
        return self.extract_many([prompt], max_toks_per_clause=max_toks_per_clause)[0]


def collate_wild_batch(items: list[dict[str, Any]], device: torch.device) -> dict[str, Any]:
    B = len(items)
    M_max = max(it["c_l40"].shape[0] for it in items)
    K_max = max(it["c_h0"].shape[1] for it in items)
    d = items[0]["c_l40"].shape[-1]

    c_l40 = torch.zeros((B, M_max, d), dtype=torch.float32, device=device)
    c_h0 = torch.zeros((B, M_max, K_max, d), dtype=torch.float32, device=device)
    c_h0_prev = torch.zeros((B, M_max, K_max, d), dtype=torch.float32, device=device)
    c_h0_next = torch.zeros((B, M_max, K_max, d), dtype=torch.float32, device=device)
    c_tmask = torch.zeros((B, M_max, K_max), dtype=torch.bool, device=device)
    c_mask = torch.zeros((B, M_max), dtype=torch.bool, device=device)
    h_last = torch.zeros((B, d), dtype=torch.float32, device=device)

    for bi, it in enumerate(items):
        m = it["c_l40"].shape[0]
        k = it["c_h0"].shape[1]
        c_l40[bi, :m] = it["c_l40"].to(device=device, dtype=torch.float32)
        c_h0[bi, :m, :k] = it["c_h0"].to(device=device, dtype=torch.float32)
        c_h0_prev[bi, :m, :k] = it["c_h0_prev"].to(device=device, dtype=torch.float32)
        if "c_h0_next" in it:
            c_h0_next[bi, :m, :k] = it["c_h0_next"].to(device=device, dtype=torch.float32)
        c_tmask[bi, :m, :k] = it["c_tmask"].to(device=device)
        c_mask[bi, :m] = True
        h_last[bi] = it["h_last"].to(device=device, dtype=torch.float32)

    return {
        "c_l40": c_l40,
        "c_h0": c_h0,
        "c_h0_prev": c_h0_prev,
        "c_h0_next": c_h0_next,
        "c_tmask": c_tmask,
        "c_mask": c_mask,
        "h_last": h_last,
    }


class ClauseTokenContextualizer(nn.Module):
    """
    Law C (Shift-Invariant Local Conv + Self-Attention):
    Uses bidirectional Conv1d(k=5) + 2-layer Transformer WITHOUT absolute position
    embeddings so token pointers NEVER overfit absolute index 9 on unseen intros!
    A tiny smooth normalized relative progress scalar (0..1 across actual clause
    length) preserves left-to-right order (src before dst, A before B before C)
    while staying 100% invariant to prefix shifts!
    """

    def __init__(self, d_llm: int, d_ctx: int = 128, n_heads: int = 4, max_k: int = 48):
        super().__init__()
        self.proj_tok = nn.Sequential(nn.LayerNorm(d_llm), nn.Linear(d_llm, d_ctx))
        self.proj_l40 = nn.Linear(d_llm, d_ctx)
        self.rel_proj = nn.Linear(2, d_ctx)
        self.local_conv = nn.Sequential(
            nn.Conv1d(d_ctx, d_ctx, kernel_size=5, padding=2, groups=4),
            nn.GELU(),
            nn.Conv1d(d_ctx, d_ctx, kernel_size=3, padding=1),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_ctx,
            nhead=n_heads,
            dim_feedforward=d_ctx * 2,
            dropout=0.05,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.norm_out = nn.LayerNorm(d_ctx)

    def forward(self, c_h0: torch.Tensor, c_l40: torch.Tensor, c_tmask: torch.Tensor) -> torch.Tensor:
        """Returns shift-invariant contextual token keys [B, M, K, d_ctx]."""
        B, M, K, _ = c_h0.shape
        dev = c_h0.device
        # Smooth relative position in [0, 1] scaled by actual clause length (never absolute index!)
        lengths = c_tmask.float().sum(dim=-1, keepdim=True).clamp(min=1.0)  # [B, M, 1]
        idx = torch.arange(K, device=dev, dtype=torch.float32).view(1, 1, K)
        rel = (idx / lengths).clamp(0.0, 1.0)
        rel_feat = torch.stack([rel, 1.0 - rel], dim=-1)  # [B, M, K, 2]

        x = self.proj_tok(c_h0) + self.proj_l40(c_l40).unsqueeze(2) + self.rel_proj(rel_feat)
        x = x * c_tmask.unsqueeze(-1).float()
        x_flat = x.reshape(B * M, K, -1)
        x_conv = x_flat + self.local_conv(x_flat.transpose(1, 2)).transpose(1, 2)
        m_flat = c_tmask.reshape(B * M, K)
        x_conv = x_conv * m_flat.unsqueeze(-1).float()

        empty_row = ~m_flat.any(dim=-1)
        if empty_row.any():
            m_safe = m_flat.clone()
            m_safe[empty_row, 0] = True
        else:
            m_safe = m_flat
        out = self.encoder(x_conv, src_key_padding_mask=~m_safe)
        return self.norm_out(out).reshape(B, M, K, -1)


def _ptr_read_pure_h0(
    tok_ctx: torch.Tensor,
    c_h0: torch.Tensor,
    c_h0_prev: torch.Tensor,
    tmask: torch.Tensor,
    q: torch.Tensor,
    *,
    hard: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Attend via shift-invariant `tok_ctx`, return PURE frozen `[h0, h0_prev]`."""
    logits = (tok_ctx * q.unsqueeze(2)).sum(dim=-1) / math.sqrt(tok_ctx.shape[-1])
    logits = logits.masked_fill(~tmask, -1e9)
    probs = F.softmax(logits, dim=-1)
    if hard:
        idx = logits.argmax(dim=-1, keepdim=True)
        w = torch.zeros_like(probs).scatter_(-1, idx, 1.0)
    else:
        w = probs
    p_h0 = (w.unsqueeze(-1) * c_h0).sum(dim=2)
    p_prev = (w.unsqueeze(-1) * c_h0_prev).sum(dim=2)
    return logits, p_h0, p_prev


# ---------------------------------------------------------------------------
# 1. Wall-1 Direct Layer-40 Wild GL(n) Conservation Organ (Law A + Law B!)
# ---------------------------------------------------------------------------
class WildLayer40GLnOrgan(nn.Module):
    """Direct Layer-40 Wild Sensory Socket + 2-Layer Token Pointer + Pure h0 Value Reader."""

    def __init__(self, d_llm: int = 2048, d_hid: int = 192, d_ctx: int = 128, scale: float = 64.0):
        super().__init__()
        self.d_llm = d_llm
        self.scale = float(scale)

        self.l40_enc = nn.Sequential(
            nn.LayerNorm(d_llm),
            nn.Linear(d_llm, d_hid),
            nn.GELU(),
            nn.Dropout(0.05),
            nn.Linear(d_hid, d_hid),
            nn.GELU(),
        )
        self.tok_ctx = ClauseTokenContextualizer(d_llm, d_ctx=d_ctx, n_heads=4, max_k=48)

        self.role_head = nn.Linear(d_hid, 3)  # 0=INIT, 1=STEP, 2=IGNORE
        self.op_head = nn.Linear(d_hid, 6)    # 0=NOP, 1=TRANSFER, 2=SWAP, 3=MOVE_HALF, 4=DEPOSIT, 5=WITHDRAW

        self.q_src = nn.Linear(d_hid, d_ctx)
        self.q_dst = nn.Linear(d_hid, d_ctx)
        self.q_amt = nn.Linear(d_hid, d_ctx)
        self.q_ia = nn.Linear(d_hid, d_ctx)
        self.q_ib = nn.Linear(d_hid, d_ctx)
        self.q_ic = nn.Linear(d_hid, d_ctx)

        # Law A: Value decoders see PURE frozen h0 (vault) or PURE frozen [h0, h0_prev] (1-2 digit int!)
        self.vault_dec = nn.Sequential(nn.LayerNorm(d_llm), nn.Linear(d_llm, 96), nn.GELU(), nn.Linear(96, 3))
        self.amt_dec = nn.Sequential(nn.LayerNorm(d_llm * 2), nn.Linear(d_llm * 2, 128), nn.GELU(), nn.Linear(128, 12))
        self.init_dec = nn.Sequential(nn.LayerNorm(d_llm * 2), nn.Linear(d_llm * 2, 128), nn.GELU(), nn.Linear(128, 16))

        self.gate_net = nn.Sequential(nn.LayerNorm(d_llm), nn.Linear(d_llm, 64), nn.GELU(), nn.Linear(64, 1))
        self.state_out = nn.Linear(3, d_llm)
        nn.init.zeros_(self.state_out.weight)
        nn.init.zeros_(self.state_out.bias)

    def _build_step_matrices(
        self,
        op_p: torch.Tensor,
        src_p: torch.Tensor,
        dst_p: torch.Tensor,
        amt_p: torch.Tensor,
    ) -> torch.Tensor:
        B, M, _ = op_p.shape
        dev = op_p.device
        eye4 = torch.eye(4, device=dev).view(1, 1, 4, 4).expand(B, M, 4, 4)

        k_vals = torch.arange(1, 13, dtype=torch.float32, device=dev)
        k_amt = (amt_p * k_vals.view(1, 1, 12)).sum(dim=-1) / self.scale

        T_tr = eye4.clone()
        T_tr[:, :, :3, 3] = (dst_p - src_p) * k_amt.unsqueeze(-1)

        diff = src_p - dst_p
        P_swap = torch.eye(3, device=dev).view(1, 1, 3, 3) - diff.unsqueeze(-1) * diff.unsqueeze(-2)
        T_sw = eye4.clone()
        T_sw[:, :, :3, :3] = P_swap

        outer_sd = (dst_p - src_p).unsqueeze(-1) * src_p.unsqueeze(-2)
        T_hf = eye4.clone()
        T_hf[:, :, :3, :3] = torch.eye(3, device=dev).view(1, 1, 3, 3) + 0.5 * outer_sd

        T_dp = eye4.clone()
        T_dp[:, :, :3, 3] = dst_p * k_amt.unsqueeze(-1)

        T_wd = eye4.clone()
        T_wd[:, :, :3, 3] = -src_p * k_amt.unsqueeze(-1)

        mats = torch.stack([eye4, T_tr, T_sw, T_hf, T_dp, T_wd], dim=2)
        return (op_p.unsqueeze(-1).unsqueeze(-1) * mats).sum(dim=2)

    def forward(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        c_l40 = batch["c_l40"]
        c_h0 = batch["c_h0"]
        c_h0_prev = batch["c_h0_prev"]
        c_tmask = batch["c_tmask"]
        c_mask = batch["c_mask"]
        h_last = batch["h_last"]
        B, M, _ = c_l40.shape
        hard = not self.training

        z = self.l40_enc(c_l40)
        tctx = self.tok_ctx(c_h0, c_l40, c_tmask)
        role_logits = self.role_head(z)
        op_logits = self.op_head(z)

        src_plog, src_h0, _ = _ptr_read_pure_h0(tctx, c_h0, c_h0_prev, c_tmask, self.q_src(z), hard=hard)
        dst_plog, dst_h0, _ = _ptr_read_pure_h0(tctx, c_h0, c_h0_prev, c_tmask, self.q_dst(z), hard=hard)
        amt_plog, amt_h0, amt_prev = _ptr_read_pure_h0(tctx, c_h0, c_h0_prev, c_tmask, self.q_amt(z), hard=hard)
        ia_plog, ia_h0, ia_prev = _ptr_read_pure_h0(tctx, c_h0, c_h0_prev, c_tmask, self.q_ia(z), hard=hard)
        ib_plog, ib_h0, ib_prev = _ptr_read_pure_h0(tctx, c_h0, c_h0_prev, c_tmask, self.q_ib(z), hard=hard)
        ic_plog, ic_h0, ic_prev = _ptr_read_pure_h0(tctx, c_h0, c_h0_prev, c_tmask, self.q_ic(z), hard=hard)

        src_logits = self.vault_dec(src_h0)
        dst_logits = self.vault_dec(dst_h0)
        amt_logits = self.amt_dec(torch.cat([amt_h0, amt_prev], dim=-1))

        init_scores = role_logits[:, :, 0].masked_fill(~c_mask, -1e9)
        init_w = F.softmax(init_scores, dim=-1)
        if hard:
            idx = init_scores.argmax(dim=-1, keepdim=True)
            init_w = torch.zeros_like(init_w).scatter_(-1, idx, 1.0)
        ia_pair = (init_w.unsqueeze(-1) * torch.cat([ia_h0, ia_prev], dim=-1)).sum(dim=1)
        ib_pair = (init_w.unsqueeze(-1) * torch.cat([ib_h0, ib_prev], dim=-1)).sum(dim=1)
        ic_pair = (init_w.unsqueeze(-1) * torch.cat([ic_h0, ic_prev], dim=-1)).sum(dim=1)
        init_a_logits = self.init_dec(ia_pair)
        init_b_logits = self.init_dec(ib_pair)
        init_c_logits = self.init_dec(ic_pair)

        seed_vals = torch.arange(10, 42, 2, dtype=torch.float32, device=c_l40.device)
        if hard:
            a0 = seed_vals[init_a_logits.argmax(dim=-1)]
            b0 = seed_vals[init_b_logits.argmax(dim=-1)]
            c0 = seed_vals[init_c_logits.argmax(dim=-1)]
            role_p = F.one_hot(role_logits.argmax(dim=-1), 3).float()
            op_p = F.one_hot(op_logits.argmax(dim=-1), 6).float()
            src_p = F.one_hot(src_logits.argmax(dim=-1), 3).float()
            dst_p = F.one_hot(dst_logits.argmax(dim=-1), 3).float()
            amt_p = F.one_hot(amt_logits.argmax(dim=-1), 12).float()
        else:
            a0 = (F.softmax(init_a_logits, dim=-1) * seed_vals).sum(dim=-1)
            b0 = (F.softmax(init_b_logits, dim=-1) * seed_vals).sum(dim=-1)
            c0 = (F.softmax(init_c_logits, dim=-1) * seed_vals).sum(dim=-1)
            role_p = F.softmax(role_logits, dim=-1)
            op_p = F.softmax(op_logits, dim=-1)
            src_p = F.softmax(src_logits, dim=-1)
            dst_p = F.softmax(dst_logits, dim=-1)
            amt_p = F.softmax(amt_logits, dim=-1)

        step_mask = role_p[:, :, 1] * c_mask.float()
        step_mats = self._build_step_matrices(op_p, src_p, dst_p, amt_p)
        eye4 = torch.eye(4, device=c_l40.device).view(1, 4, 4).expand(B, 4, 4)

        state = torch.stack([a0 / self.scale, b0 / self.scale, c0 / self.scale, torch.ones(B, device=c_l40.device)], dim=-1)
        for m in range(M):
            w_m = step_mask[:, m].view(B, 1, 1)
            M_m = w_m * step_mats[:, m] + (1.0 - w_m) * eye4
            state = torch.bmm(M_m, state.unsqueeze(-1)).squeeze(-1)

        vaults_pred = state[:, :3] * self.scale
        conf_gate = torch.sigmoid(self.gate_net(h_last)).squeeze(-1)
        gate_eff = conf_gate * (conf_gate >= 0.5).float() if hard else conf_gate
        delta_h = gate_eff.unsqueeze(-1) * self.state_out(state[:, :3])

        return {
            "role_logits": role_logits,
            "op_logits": op_logits,
            "src_logits": src_logits,
            "dst_logits": dst_logits,
            "amt_logits": amt_logits,
            "src_plog": src_plog,
            "dst_plog": dst_plog,
            "amt_plog": amt_plog,
            "ia_plog": ia_plog,
            "ib_plog": ib_plog,
            "ic_plog": ic_plog,
            "init_a_logits": init_a_logits,
            "init_b_logits": init_b_logits,
            "init_c_logits": init_c_logits,
            "vaults_pred": vaults_pred,
            "conf_gate": conf_gate,
            "delta_h": delta_h,
        }


# ---------------------------------------------------------------------------
# 2. Wall-1+2 Dynamic Entity-Pointer Householder Organ (S_inf, Unseen Names!)
# ---------------------------------------------------------------------------
class WildEntityPointerHouseholderOrgan(nn.Module):
    """
    Variable-binding S_inf Householder Permutation Organ over frozen embeddings.
    Classifies clauses from Layer-40 `c_l40` into:
      0=IGNORE, 1=ENTITY_INIT, 2=SWAP_OP, 3=QUERY, 4=OPTION
    Uses 2-layer token self-attention pointers to extract PURE frozen `c_h0`
    entity and item vectors, binds completely UNSEEN names/items via cosine
    similarity, and executes exact frozen `S_inf` Householder matrices P(u, v).
    """

    def __init__(self, d_llm: int = 2048, d_hid: int = 192, d_ctx: int = 128):
        super().__init__()
        self.d_llm = d_llm
        self.l40_enc = nn.Sequential(
            nn.LayerNorm(d_llm),
            nn.Linear(d_llm, d_hid),
            nn.GELU(),
            nn.Dropout(0.05),
            nn.Linear(d_hid, d_hid),
            nn.GELU(),
        )
        self.tok_ctx = ClauseTokenContextualizer(d_llm, d_ctx=d_ctx, n_heads=4, max_k=48)
        self.role_head = nn.Linear(d_hid, 5)  # 0=IGNORE, 1=INIT, 2=SWAP, 3=QUERY, 4=OPTION

        self.q_init_ent = nn.Linear(d_hid, d_ctx)
        self.q_init_item = nn.Linear(d_hid, d_ctx)
        self.q_init_item_last = nn.Linear(d_hid, d_ctx)
        self.q_swap_u = nn.Linear(d_hid, d_ctx)
        self.q_swap_v = nn.Linear(d_hid, d_ctx)
        self.q_query_ent = nn.Linear(d_hid, d_ctx)
        self.q_opt_item = nn.Linear(d_hid, d_ctx)
        self.q_opt_item_last = nn.Linear(d_hid, d_ctx)

        self.gate_net = nn.Sequential(nn.LayerNorm(d_llm), nn.Linear(d_llm, 64), nn.GELU(), nn.Linear(64, 1))
        self.state_out = nn.Linear(1, d_llm)
        nn.init.zeros_(self.state_out.weight)
        nn.init.zeros_(self.state_out.bias)

    def forward_pointers(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        c_l40 = batch["c_l40"]
        c_h0 = batch["c_h0"]
        c_h0_prev = batch["c_h0_prev"]
        c_tmask = batch["c_tmask"]
        h_last = batch["h_last"]
        hard = not self.training

        z = self.l40_enc(c_l40)
        tctx = self.tok_ctx(c_h0, c_l40, c_tmask)
        role_logits = self.role_head(z)

        ie_plog, ie_h0, _ = _ptr_read_pure_h0(tctx, c_h0, c_h0_prev, c_tmask, self.q_init_ent(z), hard=hard)
        ii_plog, ii_h0, _ = _ptr_read_pure_h0(tctx, c_h0, c_h0_prev, c_tmask, self.q_init_item(z), hard=hard)
        iil_plog, iil_h0, _ = _ptr_read_pure_h0(tctx, c_h0, c_h0_prev, c_tmask, self.q_init_item_last(z), hard=hard)
        su_plog, su_h0, _ = _ptr_read_pure_h0(tctx, c_h0, c_h0_prev, c_tmask, self.q_swap_u(z), hard=hard)
        sv_plog, sv_h0, _ = _ptr_read_pure_h0(tctx, c_h0, c_h0_prev, c_tmask, self.q_swap_v(z), hard=hard)
        qe_plog, qe_h0, _ = _ptr_read_pure_h0(tctx, c_h0, c_h0_prev, c_tmask, self.q_query_ent(z), hard=hard)
        oi_plog, oi_h0, _ = _ptr_read_pure_h0(tctx, c_h0, c_h0_prev, c_tmask, self.q_opt_item(z), hard=hard)
        oil_plog, oil_h0, _ = _ptr_read_pure_h0(tctx, c_h0, c_h0_prev, c_tmask, self.q_opt_item_last(z), hard=hard)

        conf_gate = torch.sigmoid(self.gate_net(h_last)).squeeze(-1)
        gate_eff = conf_gate * (conf_gate >= 0.5).float() if hard else conf_gate
        delta_h = gate_eff.unsqueeze(-1) * self.state_out(torch.ones((c_l40.shape[0], 1), device=c_l40.device))

        return {
            "role_logits": role_logits,
            "ie_plog": ie_plog, "ie_h0": ie_h0,
            "ii_plog": ii_plog, "ii_h0": ii_h0,
            "iil_plog": iil_plog, "iil_h0": iil_h0,
            "su_plog": su_plog, "su_h0": su_h0,
            "sv_plog": sv_plog, "sv_h0": sv_h0,
            "qe_plog": qe_plog, "qe_h0": qe_h0,
            "oi_plog": oi_plog, "oi_h0": oi_h0,
            "oil_plog": oil_plog, "oil_h0": oil_h0,
            "conf_gate": conf_gate,
            "delta_h": delta_h,
        }

    @torch.no_grad()
    def solve_exact_s_inf(self, feat: dict[str, Any], device: torch.device) -> dict[str, Any]:
        """Run exact frozen S_inf Householder execution on a single raw English prompt."""
        self.eval()
        b = collate_wild_batch([feat], device)
        o = self.forward_pointers(b)
        roles = o["role_logits"][0].argmax(dim=-1).cpu().tolist()

        init_idx = [m for m, r in enumerate(roles) if r == 1]
        swap_idx = [m for m, r in enumerate(roles) if r == 2]
        query_idx = [m for m, r in enumerate(roles) if r == 3]
        opt_idx = [m for m, r in enumerate(roles) if r == 4]

        if not init_idx or not query_idx:
            return {"pred_opt_idx": 0, "n_init": len(init_idx), "n_swaps": len(swap_idx), "n_opts": len(opt_idx), "valid": False}

        K = len(init_idx)
        V_ent = F.normalize(o["ie_h0"][0, init_idx], dim=-1)   # [K, d]
        V_item = F.normalize(torch.cat([o["ii_h0"][0, init_idx], o["iil_h0"][0, init_idx]], dim=-1), dim=-1)  # [K, 2d]

        P = torch.eye(K, device=device)
        swap_pairs = []
        for m in swap_idx:
            u = F.normalize(o["su_h0"][0, m], dim=-1)
            v = F.normalize(o["sv_h0"][0, m], dim=-1)
            i_slot = int((V_ent @ u).argmax().item())
            j_slot = int((V_ent @ v).argmax().item())
            if i_slot != j_slot:
                e = torch.zeros(K, device=device)
                e[i_slot] = 1.0
                e[j_slot] = -1.0
                H = torch.eye(K, device=device) - torch.outer(e, e)
                P = H @ P
                swap_pairs.append((i_slot, j_slot))

        qm = query_idx[-1]
        q_vec = F.normalize(o["qe_h0"][0, qm], dim=-1)
        q_slot = int((V_ent @ q_vec).argmax().item())
        orig_slot = int(P[q_slot].argmax().item())

        if opt_idx:
            V_opt = F.normalize(torch.cat([o["oi_h0"][0, opt_idx], o["oil_h0"][0, opt_idx]], dim=-1), dim=-1)
            pred_opt = int((V_opt @ V_item[orig_slot]).argmax().item())
        else:
            pred_opt = orig_slot

        return {
            "pred_opt_idx": pred_opt,
            "orig_slot": orig_slot,
            "q_slot": q_slot,
            "n_init": K,
            "n_swaps": len(swap_idx),
            "n_opts": len(opt_idx),
            "swap_pairs": swap_pairs,
            "valid": True,
        }


# ---------------------------------------------------------------------------
# 3. Wall-1+2 Direct Layer-40 Wild Z_2 Parity Organ (web_of_lies & truth chains)
# ---------------------------------------------------------------------------
class WildLayer40Z2ParityOrgan(nn.Module):
    """Reads raw English truth/lie sentences via Layer-40 -> Frozen Z_2 ({+1, -1}) Core."""

    def __init__(self, d_llm: int = 2048, d_hid: int = 192):
        super().__init__()
        self.d_llm = d_llm
        self.enc = nn.Sequential(
            nn.LayerNorm(d_llm),
            nn.Linear(d_llm, d_hid),
            nn.GELU(),
            nn.Dropout(0.05),
            nn.Linear(d_hid, d_hid),
            nn.GELU(),
        )
        # 0=IGNORE, 1=INIT_TRUE(+1), 2=INIT_FALSE(-1), 3=SAME(+1), 4=FLIP(-1)
        self.cls_head = nn.Linear(d_hid, 5)
        self.gate_net = nn.Sequential(nn.LayerNorm(d_llm), nn.Linear(d_llm, 64), nn.GELU(), nn.Linear(64, 1))
        self.state_out = nn.Linear(1, d_llm)
        nn.init.zeros_(self.state_out.weight)
        nn.init.zeros_(self.state_out.bias)

    def forward(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        c_l40 = batch["c_l40"]
        c_mask = batch["c_mask"]
        h_last = batch["h_last"]
        B, M, _ = c_l40.shape
        hard = not self.training

        cls_logits = self.cls_head(self.enc(c_l40))
        probs = F.one_hot(cls_logits.argmax(dim=-1), 5).float() if hard else F.softmax(cls_logits, dim=-1)

        signs_vec = torch.tensor([1.0, 1.0, -1.0, 1.0, -1.0], device=c_l40.device)
        clause_sign = (probs * signs_vec.view(1, 1, 5)).sum(dim=-1)
        clause_sign = torch.where(c_mask, clause_sign, torch.ones_like(clause_sign))

        parity = torch.ones((B,), device=c_l40.device)
        for m in range(M):
            parity = parity * clause_sign[:, m]

        conf_gate = torch.sigmoid(self.gate_net(h_last)).squeeze(-1)
        gate_eff = conf_gate * (conf_gate >= 0.5).float() if hard else conf_gate
        delta_h = gate_eff.unsqueeze(-1) * self.state_out(parity.unsqueeze(-1))

        return {
            "cls_logits": cls_logits,
            "parity": parity,
            "conf_gate": conf_gate,
            "delta_h": delta_h,
        }


# ---------------------------------------------------------------------------
# 4. Wall-1+2 Wild Layer-40 Organ over EXACT FROZEN v61 Discovered 10^-14 SE(2)
# ---------------------------------------------------------------------------
class WildLayer40DiscoveredSE2Organ(nn.Module):
    """
    Drives the EXACT FROZEN `1.390e-14` Machine-Discovered SE(2) matrices from v61
    (ZERO hand-coded trig, 0.0 matrix diff!) using direct Layer-40 sentence perception
    + 2-layer token self-attention number pointer + pure [h0, h0_prev] integer reader.
    """

    def __init__(self, se2_bundle: dict[str, torch.Tensor], d_llm: int = 2048, d_hid: int = 192, d_ctx: int = 128, max_k: int = 15):
        super().__init__()
        self.d_llm = d_llm
        self.max_k = int(max_k)

        M_init0 = se2_bundle["M_init"][0].detach().clone().float()
        M_ops = se2_bundle["M_ops"].detach().clone().float()
        rd_w = se2_bundle["rd_w"].detach().clone().float()
        rd_b = se2_bundle["rd_b"].detach().clone().float()
        self.register_buffer("M_init0", M_init0)
        self.register_buffer("M_ops", M_ops)
        self.register_buffer("rd_w", rd_w)
        self.register_buffer("rd_b", rd_b)

        M_L, M_R, M_180 = M_ops[1], M_ops[2], M_ops[3]
        M_fwd1, M_back1 = M_ops[4], M_ops[7]
        M_left1 = M_L @ M_fwd1 @ M_R
        M_right1 = M_R @ M_fwd1 @ M_L

        def pow_table(M_base: torch.Tensor) -> torch.Tensor:
            out = []
            cur = torch.eye(3)
            for _ in range(max_k):
                cur = cur @ M_base
                out.append(cur.clone())
            return torch.stack(out, dim=0)

        self.register_buffer("P_fwd", pow_table(M_fwd1))
        self.register_buffer("P_back", pow_table(M_back1))
        self.register_buffer("P_left", pow_table(M_left1))
        self.register_buffer("P_right", pow_table(M_right1))

        self.l40_enc = nn.Sequential(
            nn.LayerNorm(d_llm),
            nn.Linear(d_llm, d_hid),
            nn.GELU(),
            nn.Dropout(0.05),
            nn.Linear(d_hid, d_hid),
            nn.GELU(),
        )
        self.op_head = nn.Linear(d_hid, 9)
        self.tok_ctx = ClauseTokenContextualizer(d_llm, d_ctx=d_ctx, n_heads=4, max_k=48)
        self.q_num = nn.Linear(d_hid, d_ctx)
        self.num_dec = nn.Sequential(nn.LayerNorm(d_llm * 2), nn.Linear(d_llm * 2, 128), nn.GELU(), nn.Linear(128, max_k))

        self.gate_net = nn.Sequential(nn.LayerNorm(d_llm), nn.Linear(d_llm, 64), nn.GELU(), nn.Linear(64, 1))
        self.state_out = nn.Linear(2, d_llm)
        nn.init.zeros_(self.state_out.weight)
        nn.init.zeros_(self.state_out.bias)

    def forward(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        c_l40 = batch["c_l40"]
        c_h0 = batch["c_h0"]
        c_h0_prev = batch["c_h0_prev"]
        c_tmask = batch["c_tmask"]
        c_mask = batch["c_mask"]
        h_last = batch["h_last"]
        B, M, _ = c_l40.shape
        dev = c_l40.device
        hard = not self.training

        z = self.l40_enc(c_l40)
        tctx = self.tok_ctx(c_h0, c_l40, c_tmask)
        op_logits = self.op_head(z)
        num_plog, num_h0, num_prev = _ptr_read_pure_h0(tctx, c_h0, c_h0_prev, c_tmask, self.q_num(z), hard=hard)
        num_logits = self.num_dec(torch.cat([num_h0, num_prev], dim=-1))

        if hard:
            op_p = F.one_hot(op_logits.argmax(dim=-1), 9).float()
            num_p = F.one_hot(num_logits.argmax(dim=-1), self.max_k).float()
        else:
            op_p = F.softmax(op_logits, dim=-1)
            num_p = F.softmax(num_logits, dim=-1)

        eye3 = torch.eye(3, device=dev).view(1, 1, 3, 3).expand(B, M, 3, 3)
        M_fwd_k = torch.einsum("bmk,kij->bmij", num_p, self.P_fwd)
        M_back_k = torch.einsum("bmk,kij->bmij", num_p, self.P_back)
        M_left_k = torch.einsum("bmk,kij->bmij", num_p, self.P_left)
        M_right_k = torch.einsum("bmk,kij->bmij", num_p, self.P_right)

        fixed_prob = (op_p[:, :, 1] * c_mask.float()).max(dim=1).values
        M_tL = self.M_ops[1].view(1, 1, 3, 3).expand(B, M, 3, 3)
        M_tR = self.M_ops[2].view(1, 1, 3, 3).expand(B, M, 3, 3)
        M_t180 = self.M_ops[3].view(1, 1, 3, 3).expand(B, M, 3, 3)
        fp = fixed_prob.view(B, 1, 1, 1)
        M_tL = (1.0 - fp) * M_tL + fp * eye3
        M_tR = (1.0 - fp) * M_tR + fp * eye3
        M_t180 = (1.0 - fp) * M_t180 + fp * eye3

        stack9 = torch.stack([eye3, eye3, M_tL, M_tR, M_t180, M_fwd_k, M_back_k, M_left_k, M_right_k], dim=2)
        step_M = (op_p.unsqueeze(-1).unsqueeze(-1) * stack9).sum(dim=2)

        cur = self.M_init0.view(1, 3, 3).expand(B, 3, 3).clone()
        for m in range(M):
            w_m = c_mask[:, m].float().view(B, 1, 1)
            M_m = w_m * step_M[:, m] + (1.0 - w_m) * eye3[:, 0]
            cur = torch.bmm(cur, M_m)

        flat6 = cur[:, :2, :3].reshape(B, 6)
        xy_h = flat6 @ self.rd_w.T + self.rd_b
        start6 = self.M_init0[:2, :3].reshape(1, 6)
        start_xy = (start6 @ self.rd_w.T + self.rd_b)[:, :2]
        disp = xy_h[:, :2] - start_xy
        dist_steps = disp.norm(dim=-1) * 16.0
        returned_origin = (dist_steps < 0.25)

        conf_gate = torch.sigmoid(self.gate_net(h_last)).squeeze(-1)
        gate_eff = conf_gate * (conf_gate >= 0.5).float() if hard else conf_gate
        delta_h = gate_eff.unsqueeze(-1) * self.state_out(disp)

        return {
            "op_logits": op_logits,
            "num_plog": num_plog,
            "num_logits": num_logits,
            "disp": disp,
            "dist_steps": dist_steps,
            "returned_origin": returned_origin,
            "conf_gate": conf_gate,
            "delta_h": delta_h,
        }
