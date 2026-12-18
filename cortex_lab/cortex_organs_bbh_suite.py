"""
CORTEX v65: Expanded Host-Agnostic Algebraic Organ Suite (Organs 11-15) & Blind 10-Slot Arbiter
===============================================================================================
Extends CORTEX across 13/27 official Google BIG-Bench Hard subtasks (3,250 / 6,511 questions)
behind ONE single blind zero-mode `BlindMultiOrganArbiter` (0 = QUIET host passthrough for
all 14 pure-language/commonsense BBH subtasks + general chat; 1..9 = 9 exact algebraic organ families):

  - Organ 11 (`CortexOrganBoolExprStack`):   Z_2 Shunting-Yard Expression-Tree Stack (`boolean_expressions`)
  - Organ 12 (`CortexOrganArithExprStack`):  (Z, +, -, *) Ring Expression-Tree Stack with compound BPE tokens (`multistep_arithmetic_two`)
  - Organ 13 (`CortexOrganIntervalComplement`): B^24 Boolean Time-Grid Interval Complement (`temporal_sequences`)
  - Organ 14 (`CortexOrganCategoryCounter`): Two-Hemisphere Deep Semantic Match + Exact (Z^+, +) Counter (`object_counting`)
  - Organ 15 (`CortexOrganPosetCSP`):        Exact Vectorized S_K Permutations CSP Solver (`logical_deduction_3/5/7`)
  - `BlindMultiOrganArbiter`:                Single blind router over frozen `h_last` (0 = QUIET, 1..9 = organs)
"""
from __future__ import annotations

import itertools
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from cortex_lab.wild_sensory_socket import ClauseTokenContextualizer, _ptr_read_pure_h0, collate_wild_batch


# ===========================================================================
# 0. Blind 10-Slot Zero-Mode Basal Ganglia Arbiter (0=QUIET, 1..9=Organs)
# ===========================================================================
class BlindMultiOrganArbiter(nn.Module):
    """Autonomous zero-mode router reading frozen host `h_last` -> {0=QUIET, 1..n_organs}."""

    def __init__(self, d_llm: int, n_slots: int = 10, d_hid: int = 256):
        super().__init__()
        self.d_llm = int(d_llm)
        self.n_slots = int(n_slots)
        self.net = nn.Sequential(
            nn.LayerNorm(d_llm),
            nn.Linear(d_llm, d_hid),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(d_hid, d_hid),
            nn.GELU(),
            nn.Linear(d_hid, n_slots),
        )

    def forward(self, h_last: torch.Tensor) -> torch.Tensor:
        return self.net(h_last)


# ===========================================================================
# 1. Organ 11: Z_2 Boolean Expression-Tree Stack (`boolean_expressions`)
# ===========================================================================
# Token actions (8): 0=NOP, 1=TRUE, 2=FALSE, 3=NOT, 4=AND, 5=OR, 6=LPAREN, 7=RPAREN
class CortexOrganBoolExprStack(nn.Module):
    """Direct frozen token hidden-state socket -> Exact Z_2 Shunting-Yard Pushdown Core."""

    def __init__(self, d_llm: int, d_hid: int = 128):
        super().__init__()
        self.d_llm = int(d_llm)
        self.tok_socket = nn.Sequential(
            nn.LayerNorm(d_llm),
            nn.Linear(d_llm, d_hid),
            nn.GELU(),
            nn.Linear(d_hid, 8),
        )
        self.gate_net = nn.Sequential(nn.LayerNorm(d_llm), nn.Linear(d_llm, 64), nn.GELU(), nn.Linear(64, 1))
        self.state_out = nn.Linear(1, d_llm)
        nn.init.zeros_(self.state_out.weight)
        nn.init.zeros_(self.state_out.bias)

    def forward(self, h_tok: torch.Tensor, h_last: torch.Tensor) -> dict[str, torch.Tensor]:
        act_logits = self.tok_socket(h_tok)
        conf_gate = torch.sigmoid(self.gate_net(h_last)).squeeze(-1)
        gate_eff = conf_gate * (conf_gate >= 0.5).float() if not self.training else conf_gate
        delta_h = gate_eff.unsqueeze(-1) * self.state_out(torch.ones((h_last.shape[0], 1), device=h_last.device))
        return {"act_logits": act_logits, "conf_gate": conf_gate, "delta_h": delta_h}

    @staticmethod
    def eval_z2_tokens(actions: list[int]) -> bool:
        """Exact host-agnostic Z_2 Shunting-Yard evaluator (zero Python eval(), pure algebraic stack)."""
        # Precedence: NOT(3) > AND(2) > OR(1); NOT is right-associative unary
        vals: list[bool] = []
        ops: list[int] = []  # 3=NOT, 4=AND, 5=OR, 6=LPAREN
        prec = {5: 1, 4: 2, 3: 3}

        def apply_top() -> None:
            if not ops:
                return
            op = ops.pop()
            if op == 3:
                if vals:
                    vals.append(not vals.pop())
            elif op == 4:
                if len(vals) >= 2:
                    b, a = vals.pop(), vals.pop()
                    vals.append(a and b)
            elif op == 5:
                if len(vals) >= 2:
                    b, a = vals.pop(), vals.pop()
                    vals.append(a or b)

        for a in actions:
            if a == 0:
                continue
            if a == 1:
                vals.append(True)
            elif a == 2:
                vals.append(False)
            elif a == 6:
                ops.append(6)
            elif a == 7:
                while ops and ops[-1] != 6:
                    apply_top()
                if ops and ops[-1] == 6:
                    ops.pop()
            elif a == 3:
                # Right-associative unary NOT: do NOT pop preceding NOT
                ops.append(3)
            elif a in (4, 5):
                while ops and ops[-1] != 6 and prec.get(ops[-1], 0) >= prec[a]:
                    apply_top()
                ops.append(a)
        while ops:
            if ops[-1] == 6:
                ops.pop()
            else:
                apply_top()
        return bool(vals[-1]) if vals else False

    @torch.no_grad()
    def solve_prompt(self, h_tok: torch.Tensor, h_last: torch.Tensor) -> str:
        self.eval()
        o = self.forward(h_tok.unsqueeze(0), h_last.unsqueeze(0))
        acts = o["act_logits"][0].argmax(dim=-1).cpu().tolist()
        return "True" if self.eval_z2_tokens(acts) else "False"


# ===========================================================================
# 2. Organ 12: (Z, +, -, *) Ring Expression-Tree Stack (`multistep_arithmetic_two`)
# ===========================================================================
# 20 exact atomic + compound BPE operator classes:
#   0=NOP, 1..10=DIGIT 0..9, 11=PLUS, 12=MINUS, 13=MUL, 14=LPAREN, 15=RPAREN,
#   16=LPAREN_LPAREN ("(("), 17=LPAREN_MINUS ("(-"), 18=LPAREN_LPAREN_MINUS ("((-"), 19=RPAREN_RPAREN ("))")
ARITH_ACTION_EXPANSION: dict[int, list[int]] = {
    0: [],
    1: [1], 2: [2], 3: [3], 4: [4], 5: [5], 6: [6], 7: [7], 8: [8], 9: [9], 10: [10],
    11: [11], 12: [12], 13: [13], 14: [14], 15: [15],
    16: [14, 14],
    17: [14, 12],
    18: [14, 14, 12],
    19: [15, 15],
}


class CortexOrganArithExprStack(nn.Module):
    """Direct frozen token hidden-state socket -> Exact (Z, +, -, *) Ring Pushdown Core."""

    def __init__(self, d_llm: int, d_hid: int = 128):
        super().__init__()
        self.d_llm = int(d_llm)
        self.tok_socket = nn.Sequential(
            nn.LayerNorm(d_llm),
            nn.Linear(d_llm, d_hid),
            nn.GELU(),
            nn.Linear(d_hid, 20),
        )
        self.gate_net = nn.Sequential(nn.LayerNorm(d_llm), nn.Linear(d_llm, 64), nn.GELU(), nn.Linear(64, 1))
        self.state_out = nn.Linear(1, d_llm)
        nn.init.zeros_(self.state_out.weight)
        nn.init.zeros_(self.state_out.bias)

    def forward(self, h_tok: torch.Tensor, h_last: torch.Tensor) -> dict[str, torch.Tensor]:
        act_logits = self.tok_socket(h_tok)
        conf_gate = torch.sigmoid(self.gate_net(h_last)).squeeze(-1)
        gate_eff = conf_gate * (conf_gate >= 0.5).float() if not self.training else conf_gate
        delta_h = gate_eff.unsqueeze(-1) * self.state_out(torch.ones((h_last.shape[0], 1), device=h_last.device))
        return {"act_logits": act_logits, "conf_gate": conf_gate, "delta_h": delta_h}

    @staticmethod
    def eval_ring_tokens(raw_actions: list[int]) -> int:
        """Exact host-agnostic (Z, +, -, *) Ring Shunting-Yard evaluator (handles unary minus & multi-digit)."""
        atoms: list[int] = []
        for a in raw_actions:
            atoms.extend(ARITH_ACTION_EXPANSION.get(a, []))

        # Merge consecutive digit atoms into integer values, mark unary minus as 99
        stream: list[tuple[str, int]] = []
        i = 0
        expect_val = True
        while i < len(atoms):
            a = atoms[i]
            if 1 <= a <= 10:
                val = 0
                while i < len(atoms) and 1 <= atoms[i] <= 10:
                    val = val * 10 + (atoms[i] - 1)
                    i += 1
                stream.append(("NUM", val))
                expect_val = False
                continue
            if a == 12 and expect_val:
                stream.append(("OP", 99))  # unary negate
                expect_val = True
            elif a in (11, 12, 13):
                stream.append(("OP", a))
                expect_val = True
            elif a == 14:
                stream.append(("LP", 14))
                expect_val = True
            elif a == 15:
                stream.append(("RP", 15))
                expect_val = False
            i += 1

        vals: list[int] = []
        ops: list[int] = []
        prec = {11: 1, 12: 1, 13: 2, 99: 3}

        def apply_top() -> None:
            if not ops:
                return
            op = ops.pop()
            if op == 99:
                if vals:
                    vals.append(-vals.pop())
            elif op == 11 and len(vals) >= 2:
                b, a = vals.pop(), vals.pop()
                vals.append(a + b)
            elif op == 12 and len(vals) >= 2:
                b, a = vals.pop(), vals.pop()
                vals.append(a - b)
            elif op == 13 and len(vals) >= 2:
                b, a = vals.pop(), vals.pop()
                vals.append(a * b)

        for kind, v in stream:
            if kind == "NUM":
                vals.append(v)
            elif kind == "LP":
                ops.append(14)
            elif kind == "RP":
                while ops and ops[-1] != 14:
                    apply_top()
                if ops and ops[-1] == 14:
                    ops.pop()
            elif kind == "OP":
                if v == 99:
                    ops.append(99)
                else:
                    while ops and ops[-1] != 14 and prec.get(ops[-1], 0) >= prec[v]:
                        apply_top()
                    ops.append(v)
        while ops:
            if ops[-1] == 14:
                ops.pop()
            else:
                apply_top()
        return int(vals[-1]) if vals else 0

    @torch.no_grad()
    def solve_prompt(self, h_tok: torch.Tensor, h_last: torch.Tensor) -> str:
        self.eval()
        o = self.forward(h_tok.unsqueeze(0), h_last.unsqueeze(0))
        acts = o["act_logits"][0].argmax(dim=-1).cpu().tolist()
        return str(self.eval_ring_tokens(acts))


# ===========================================================================
# 3. Organ 13: B^24 Boolean Time-Grid Interval Complement (`temporal_sequences`)
# ===========================================================================
# Clause roles (5): 0=IGNORE, 1=WAKE_AT(t1), 2=BUSY_FROM_TO(t1, t2), 3=CLOSED_AFTER(t1), 4=OPTION_FROM_TO(t1, t2)
# Discrete 24-hour clock indices: 0..23 (0=12am, 1=1am, ..., 12=12pm, 13=1pm, ..., 23=11pm)
class CortexOrganIntervalComplement(nn.Module):
    """Deep clause semantics + Law-C [h0_prev2, h0_prev1, h0_cur] clock pointers -> Exact B^24 Interval Complement."""

    def __init__(self, d_llm: int, d_hid: int = 192, d_ctx: int = 128):
        super().__init__()
        self.d_llm = int(d_llm)
        self.l40_enc = nn.Sequential(
            nn.LayerNorm(d_llm), nn.Linear(d_llm, d_hid), nn.GELU(), nn.Dropout(0.05), nn.Linear(d_hid, d_hid), nn.GELU()
        )
        self.tok_ctx = ClauseTokenContextualizer(d_llm, d_ctx=d_ctx, n_heads=4, max_k=48)
        self.role_head = nn.Linear(d_hid, 5)
        self.q_t1 = nn.Linear(d_hid, d_ctx)
        self.q_t2 = nn.Linear(d_hid, d_ctx)
        # Reads pure frozen [prev2, prev1, cur] around am/pm token -> 24 clock hours!
        self.hour_dec = nn.Sequential(
            nn.LayerNorm(d_llm * 3), nn.Linear(d_llm * 3, 128), nn.GELU(), nn.Linear(128, 24)
        )
        self.gate_net = nn.Sequential(nn.LayerNorm(d_llm), nn.Linear(d_llm, 64), nn.GELU(), nn.Linear(64, 1))
        self.state_out = nn.Linear(1, d_llm)
        nn.init.zeros_(self.state_out.weight)
        nn.init.zeros_(self.state_out.bias)

    @staticmethod
    def _ptr_3tok(tok_ctx: torch.Tensor, c_h0: torch.Tensor, c_prev1: torch.Tensor, c_prev2: torch.Tensor, tmask: torch.Tensor, q: torch.Tensor, *, hard: bool) -> tuple[torch.Tensor, torch.Tensor]:
        logits = (tok_ctx * q.unsqueeze(2)).sum(dim=-1) / math.sqrt(tok_ctx.shape[-1])
        logits = logits.masked_fill(~tmask, -1e9)
        probs = F.softmax(logits, dim=-1)
        if hard:
            idx = logits.argmax(dim=-1, keepdim=True)
            w = torch.zeros_like(probs).scatter_(-1, idx, 1.0)
        else:
            w = probs
        p0 = (w.unsqueeze(-1) * c_h0).sum(dim=2)
        p1 = (w.unsqueeze(-1) * c_prev1).sum(dim=2)
        p2 = (w.unsqueeze(-1) * c_prev2).sum(dim=2)
        return logits, torch.cat([p2, p1, p0], dim=-1)

    def forward_fields(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        c_l40 = batch["c_l40"]
        c_h0 = batch["c_h0"]
        c_prev1 = batch["c_h0_prev"]
        # Build prev2 purely from c_prev1 shifted right by 1!
        c_prev2 = torch.zeros_like(c_prev1)
        c_prev2[:, :, 1:, :] = c_prev1[:, :, :-1, :]
        c_tmask = batch["c_tmask"]
        h_last = batch["h_last"]
        hard = not self.training

        z = self.l40_enc(c_l40)
        tctx = self.tok_ctx(c_h0, c_l40, c_tmask)
        role_logits = self.role_head(z)
        t1_plog, t1_vec = self._ptr_3tok(tctx, c_h0, c_prev1, c_prev2, c_tmask, self.q_t1(z), hard=hard)
        t2_plog, t2_vec = self._ptr_3tok(tctx, c_h0, c_prev1, c_prev2, c_tmask, self.q_t2(z), hard=hard)
        t1_hlog = self.hour_dec(t1_vec)
        t2_hlog = self.hour_dec(t2_vec)

        conf_gate = torch.sigmoid(self.gate_net(h_last)).squeeze(-1)
        gate_eff = conf_gate * (conf_gate >= 0.5).float() if hard else conf_gate
        delta_h = gate_eff.unsqueeze(-1) * self.state_out(torch.ones((h_last.shape[0], 1), device=h_last.device))
        return {
            "role_logits": role_logits,
            "t1_plog": t1_plog, "t2_plog": t2_plog,
            "t1_hlog": t1_hlog, "t2_hlog": t2_hlog,
            "conf_gate": conf_gate, "delta_h": delta_h,
        }

    @torch.no_grad()
    def solve_exact_interval(self, feat: dict[str, Any], device: torch.device) -> str:
        self.eval()
        o = self.forward_fields(collate_wild_batch([feat], device))
        roles = o["role_logits"][0].argmax(dim=-1).cpu().tolist()
        t1s = o["t1_hlog"][0].argmax(dim=-1).cpu().tolist()
        t2s = o["t2_hlog"][0].argmax(dim=-1).cpu().tolist()

        wake_h = 5
        close_h = 22
        busy = [False] * 24
        opts: list[tuple[int, int]] = []
        for m, r in enumerate(roles):
            if r == 1:
                wake_h = t1s[m]
            elif r == 3:
                close_h = t1s[m]
            elif r == 2:
                s, e = t1s[m], t2s[m]
                if s < e:
                    for h in range(s, min(24, e)):
                        busy[h] = True
            elif r == 4:
                opts.append((t1s[m], t2s[m]))

        free = [(not busy[h]) and (wake_h <= h < close_h) for h in range(24)]
        letters = "ABCDEFG"
        if not opts:
            return "(A)"
        best_i, best_sc = 0, -1e9
        for oi, (os_, oe_) in enumerate(opts):
            if oe_ <= os_:
                sc = -100.0
            else:
                opt_mask = [(os_ <= h < oe_) for h in range(24)]
                # Exact Jaccard / exact-match overlap with the true free window!
                inter = sum(1 for a, b in zip(free, opt_mask) if a and b)
                union = sum(1 for a, b in zip(free, opt_mask) if a or b)
                sc = (inter / max(1, union)) + 0.05 * inter - 2.0 * sum(1 for h in range(os_, min(24, oe_)) if not free[h])
            if sc > best_sc:
                best_sc, best_i = sc, oi
        return f"({letters[best_i % len(letters)]})"


# ===========================================================================
# 4. Organ 14: Two-Hemisphere Semantic Filter + Exact (Z^+, +) Counter (`object_counting`)
# ===========================================================================
class CortexOrganCategoryCounter(nn.Module):
    """
    Two-Hemisphere Organ:
      - Hemisphere 1 (Deep Semantic Match): Bilinear compatibility between frozen host's deep
        representation of each item phrase and the target category question.
      - Hemisphere 2 (Exact Additive Core): Reads neural item count (1..10) from pure frozen h0
        and executes exact additive summation in (Z^+, +).
    """

    def __init__(self, d_llm: int, d_hid: int = 192, d_ctx: int = 128):
        super().__init__()
        self.d_llm = int(d_llm)
        self.l40_enc = nn.Sequential(
            nn.LayerNorm(d_llm), nn.Linear(d_llm, d_hid), nn.GELU(), nn.Dropout(0.05), nn.Linear(d_hid, d_hid), nn.GELU()
        )
        # Clause role: 0=IGNORE, 1=ITEM_PHRASE, 2=CATEGORY_QUERY
        self.role_head = nn.Linear(d_hid, 3)
        # Semantic match projector over frozen deep hidden states
        self.item_sem = nn.Sequential(nn.LayerNorm(d_llm), nn.Linear(d_llm, d_hid), nn.GELU(), nn.Linear(d_hid, d_hid))
        self.qry_sem = nn.Sequential(nn.LayerNorm(d_llm), nn.Linear(d_llm, d_hid), nn.GELU(), nn.Linear(d_hid, d_hid))
        self.match_head = nn.Sequential(nn.Linear(d_hid * 3, 128), nn.GELU(), nn.Linear(128, 1))

        # Quantity pointer + pure h0 count decoder (1..10)
        self.tok_ctx = ClauseTokenContextualizer(d_llm, d_ctx=d_ctx, n_heads=4, max_k=48)
        self.q_cnt = nn.Linear(d_hid, d_ctx)
        self.cnt_dec = nn.Sequential(nn.LayerNorm(d_llm), nn.Linear(d_llm, 96), nn.GELU(), nn.Linear(96, 10))

        self.gate_net = nn.Sequential(nn.LayerNorm(d_llm), nn.Linear(d_llm, 64), nn.GELU(), nn.Linear(64, 1))
        self.state_out = nn.Linear(1, d_llm)
        nn.init.zeros_(self.state_out.weight)
        nn.init.zeros_(self.state_out.bias)

    def forward(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        c_l40 = batch["c_l40"]
        c_h0 = batch["c_h0"]
        c_prev = batch["c_h0_prev"]
        c_tmask = batch["c_tmask"]
        c_mask = batch["c_mask"]
        h_last = batch["h_last"]
        B, M, _ = c_l40.shape
        hard = not self.training

        z = self.l40_enc(c_l40)
        role_logits = self.role_head(z)

        # Locate category query clause
        q_scores = role_logits[:, :, 2].masked_fill(~c_mask, -1e9)
        q_w = F.softmax(q_scores, dim=-1)
        if hard:
            idx = q_scores.argmax(dim=-1, keepdim=True)
            q_w = torch.zeros_like(q_w).scatter_(-1, idx, 1.0)
        h_qry = (q_w.unsqueeze(-1) * c_l40).sum(dim=1)  # [B, d_llm]

        s_it = self.item_sem(c_l40)  # [B, M, d_hid]
        s_q = self.qry_sem(h_qry).unsqueeze(1).expand_as(s_it)
        match_logits = self.match_head(torch.cat([s_it, s_q, s_it * s_q], dim=-1)).squeeze(-1)  # [B, M]

        tctx = self.tok_ctx(c_h0, c_l40, c_tmask)
        cnt_plog, cnt_h0, _ = _ptr_read_pure_h0(tctx, c_h0, c_prev, c_tmask, self.q_cnt(z), hard=hard)
        cnt_logits = self.cnt_dec(cnt_h0)  # [B, M, 10] -> counts 1..10

        vals = torch.arange(1, 11, dtype=torch.float32, device=c_l40.device)
        if hard:
            is_item = (role_logits.argmax(dim=-1) == 1).float() * c_mask.float()
            is_match = (torch.sigmoid(match_logits) >= 0.5).float()
            cnt_val = vals[cnt_logits.argmax(dim=-1)]
        else:
            is_item = F.softmax(role_logits, dim=-1)[:, :, 1] * c_mask.float()
            is_match = torch.sigmoid(match_logits)
            cnt_val = (F.softmax(cnt_logits, dim=-1) * vals.view(1, 1, 10)).sum(dim=-1)

        total_pred = (is_item * is_match * cnt_val).sum(dim=-1)
        conf_gate = torch.sigmoid(self.gate_net(h_last)).squeeze(-1)
        gate_eff = conf_gate * (conf_gate >= 0.5).float() if hard else conf_gate
        delta_h = gate_eff.unsqueeze(-1) * self.state_out((total_pred / 16.0).unsqueeze(-1))

        return {
            "role_logits": role_logits,
            "match_logits": match_logits,
            "cnt_plog": cnt_plog,
            "cnt_logits": cnt_logits,
            "total_pred": total_pred,
            "conf_gate": conf_gate,
            "delta_h": delta_h,
        }


# ===========================================================================
# 5. Organ 15: Exact Vectorized S_K Poset CSP Solver (`logical_deduction_3/5/7`)
# ===========================================================================
# Clause roles (4): 0=IGNORE, 1=ENTITY_DEF (single object in intro list), 2=CLUE, 3=OPTION
# Universal total-order predicates (12):
#   0=NONE, 1=LT(u<v), 2=GT(u>v),
#   3=RANK_0(u==0), 4=RANK_1(u==1), 5=RANK_2(u==2), 6=RANK_3(u==3),
#   7=RANK_LAST(u==K-1), 8=RANK_LAST_M1(u==K-2), 9=RANK_LAST_M2(u==K-3),
#   10=RANK_MID(u==K//2), 11=ADJ(abs(u-v)==1)
_PERM_CACHE: dict[int, torch.Tensor] = {}


def _get_sk_perms(K: int, device: torch.device) -> torch.Tensor:
    """Return [K!, K] tensor where perms[p, entity_i] = rank of entity_i in permutation p."""
    if K not in _PERM_CACHE:
        arr = list(itertools.permutations(range(K)))
        _PERM_CACHE[K] = torch.tensor(arr, dtype=torch.long)
    return _PERM_CACHE[K].to(device)


class CortexOrganPosetCSP(nn.Module):
    """Dynamic Entity-Pointer Law-C Socket -> Exact Vectorized S_K Permutation-Filtering Core (K=3,5,7)."""

    def __init__(self, d_llm: int, d_hid: int = 192, d_ctx: int = 128):
        super().__init__()
        self.d_llm = int(d_llm)
        self.l40_enc = nn.Sequential(
            nn.LayerNorm(d_llm), nn.Linear(d_llm, d_hid), nn.GELU(), nn.Dropout(0.05), nn.Linear(d_hid, d_hid), nn.GELU()
        )
        self.tok_ctx = ClauseTokenContextualizer(d_llm, d_ctx=d_ctx, n_heads=4, max_k=48)
        self.role_head = nn.Linear(d_hid, 4)
        self.pred_head = nn.Linear(d_hid, 12)

        self.q_ent_def = nn.Linear(d_hid, d_ctx)
        self.q_ent_def_last = nn.Linear(d_hid, d_ctx)
        self.q_u = nn.Linear(d_hid, d_ctx)
        self.q_u_last = nn.Linear(d_hid, d_ctx)
        self.q_v = nn.Linear(d_hid, d_ctx)
        self.q_v_last = nn.Linear(d_hid, d_ctx)

        self.gate_net = nn.Sequential(nn.LayerNorm(d_llm), nn.Linear(d_llm, 64), nn.GELU(), nn.Linear(64, 1))
        self.state_out = nn.Linear(1, d_llm)
        nn.init.zeros_(self.state_out.weight)
        nn.init.zeros_(self.state_out.bias)

    def forward_fields(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        c_l40 = batch["c_l40"]
        c_h0 = batch["c_h0"]
        c_prev = batch["c_h0_prev"]
        c_tmask = batch["c_tmask"]
        h_last = batch["h_last"]
        hard = not self.training

        z = self.l40_enc(c_l40)
        tctx = self.tok_ctx(c_h0, c_l40, c_tmask)
        role_logits = self.role_head(z)
        pred_logits = self.pred_head(z)

        ed_plog, ed_h0, _ = _ptr_read_pure_h0(tctx, c_h0, c_prev, c_tmask, self.q_ent_def(z), hard=hard)
        edl_plog, edl_h0, _ = _ptr_read_pure_h0(tctx, c_h0, c_prev, c_tmask, self.q_ent_def_last(z), hard=hard)
        u_plog, u_h0, _ = _ptr_read_pure_h0(tctx, c_h0, c_prev, c_tmask, self.q_u(z), hard=hard)
        ul_plog, ul_h0, _ = _ptr_read_pure_h0(tctx, c_h0, c_prev, c_tmask, self.q_u_last(z), hard=hard)
        v_plog, v_h0, _ = _ptr_read_pure_h0(tctx, c_h0, c_prev, c_tmask, self.q_v(z), hard=hard)
        vl_plog, vl_h0, _ = _ptr_read_pure_h0(tctx, c_h0, c_prev, c_tmask, self.q_v_last(z), hard=hard)

        conf_gate = torch.sigmoid(self.gate_net(h_last)).squeeze(-1)
        gate_eff = conf_gate * (conf_gate >= 0.5).float() if hard else conf_gate
        delta_h = gate_eff.unsqueeze(-1) * self.state_out(torch.ones((h_last.shape[0], 1), device=h_last.device))
        return {
            "role_logits": role_logits, "pred_logits": pred_logits,
            "ed_plog": ed_plog, "ed_h0": ed_h0, "edl_plog": edl_plog, "edl_h0": edl_h0,
            "u_plog": u_plog, "u_h0": u_h0, "ul_plog": ul_plog, "ul_h0": ul_h0,
            "v_plog": v_plog, "v_h0": v_h0, "vl_plog": vl_plog, "vl_h0": vl_h0,
            "conf_gate": conf_gate, "delta_h": delta_h,
        }

    @staticmethod
    def _eval_pred_mask(perms: torch.Tensor, pred: int, u: int, v: int, K: int) -> torch.Tensor:
        pu = perms[:, u]
        if pred == 1:
            return pu < perms[:, v]
        if pred == 2:
            return pu > perms[:, v]
        if pred == 3:
            return pu == 0
        if pred == 4:
            return pu == min(1, K - 1)
        if pred == 5:
            return pu == min(2, K - 1)
        if pred == 6:
            return pu == min(3, K - 1)
        if pred == 7:
            return pu == (K - 1)
        if pred == 8:
            return pu == max(0, K - 2)
        if pred == 9:
            return pu == max(0, K - 3)
        if pred == 10:
            return pu == (K // 2)
        if pred == 11:
            return (pu - perms[:, v]).abs() == 1
        return torch.ones(perms.shape[0], dtype=torch.bool, device=perms.device)

    @torch.no_grad()
    def solve_exact_csp(self, feat: dict[str, Any], device: torch.device) -> str:
        self.eval()
        o = self.forward_fields(collate_wild_batch([feat], device))
        roles = o["role_logits"][0].argmax(dim=-1).cpu().tolist()
        preds = o["pred_logits"][0].argmax(dim=-1).cpu().tolist()

        ent_idx = [m for m, r in enumerate(roles) if r == 1]
        clue_idx = [m for m, r in enumerate(roles) if r == 2]
        opt_idx = [m for m, r in enumerate(roles) if r == 3]

        letters = "ABCDEFG"
        if not ent_idx or not opt_idx or len(ent_idx) > 7 or len(ent_idx) < 2:
            return "(A)"

        K = len(ent_idx)
        V_ent = F.normalize(torch.cat([o["ed_h0"][0, ent_idx], o["edl_h0"][0, ent_idx]], dim=-1), dim=-1)  # [K, 2d]
        perms = _get_sk_perms(K, device)  # [K!, K]
        # Soft-robust constraint scoring: count satisfied clues per permutation (exact match wins; graceful if 1 noisy clue!)
        sat_count = torch.zeros(perms.shape[0], dtype=torch.float32, device=device)

        for m in clue_idx:
            p = preds[m]
            if p == 0:
                continue
            u_vec = F.normalize(torch.cat([o["u_h0"][0, m], o["ul_h0"][0, m]], dim=-1), dim=-1)
            v_vec = F.normalize(torch.cat([o["v_h0"][0, m], o["vl_h0"][0, m]], dim=-1), dim=-1)
            u_slot = int((V_ent @ u_vec).argmax().item())
            v_slot = int((V_ent @ v_vec).argmax().item())
            if p in (1, 2, 11) and u_slot == v_slot:
                continue
            sat_count = sat_count + self._eval_pred_mask(perms, p, u_slot, v_slot, K).float()

        best_sat = sat_count.max()
        surv = (sat_count >= best_sat - 1e-4)  # exact surviving valid permutations!
        n_surv = float(surv.sum().item())

        best_oi, best_prob = 0, -1.0
        for oi, m in enumerate(opt_idx):
            p = preds[m]
            u_vec = F.normalize(torch.cat([o["u_h0"][0, m], o["ul_h0"][0, m]], dim=-1), dim=-1)
            v_vec = F.normalize(torch.cat([o["v_h0"][0, m], o["vl_h0"][0, m]], dim=-1), dim=-1)
            u_slot = int((V_ent @ u_vec).argmax().item())
            v_slot = int((V_ent @ v_vec).argmax().item())
            ok_m = self._eval_pred_mask(perms, p, u_slot, v_slot, K)
            prob = float((surv & ok_m).sum().item()) / max(1.0, n_surv)
            if prob > best_prob:
                best_prob, best_oi = prob, oi
        return f"({letters[best_oi % len(letters)]})"
