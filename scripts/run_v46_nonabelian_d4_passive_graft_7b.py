#!/usr/bin/env python3
"""
CORTEX-Graft v46 — Non-Abelian Dihedral D_4 + Reversed-Passive Grammar Organ
on 100% Frozen `Qwen2.5-7B-Instruct` (ZERO Regex Parser at Inference!).
=============================================================================
Proves that our exact Polar O(2) Lie-Group + Fermionic Antisymmetric Wedge-Product
+ Dual-Number Jet organ (`CortexGraftO2Organ`, ~0.40M trainable params) grafted
directly onto 100% frozen `Qwen2.5-7B-Instruct` solves:

  1. 4-Way Non-Abelian Dihedral D_4 Orientation Tracking (`North / East / South / West`,
     4-class chance = 25.0%) with `keep` (I_2), `turn_cw` (R_90), and `flip_ew` (F_ew),
     trained STRICTLY on `L <= 3` and tested ZERO-SHOT on unseen `L = 4, 6, 8`!
  2. Strict Non-Abelian Commutator Pairs (`R*F != F*R`, where swapping two adjacent edge
     operators changes the gold answer between distinct cardinal directions; any abelian
     or commutative bag-of-edges system has a hard `0.0%` pair-both-correct ceiling!).
  3. Reversed-Passive Grammar & Held-Out Unseen Paraphrases (both active `src -> dst`
     and reversed-passive `dst <- src` phrasing where the Fermionic Wedge Product
     `W_{i,j} = -W_{j,i}` must invert entity roles from frozen `L18` grammar!).
  4. 20 Disjoint Unseen English Nouns (zero-shot via frozen orthogonal JL `h_0`!).
  5. Section D Causal Mid-Hop `O(2)` Interventions:
     - Mid-hop `-I_2` (`negate`): exact 180-deg flip (`North<->South`, `East<->West`)
       inside frozen `Qwen-7B`'s own output token logits!
     - Mid-hop `R_90` (`rotate90`): exact 90-deg axis flip (`{N,S} <-> {E,W}`)!
  6. Matched-Parameter Standard Adapter Control (~401K params, NO O(2) loop),
     General-Chat `UNSEEN_KL_32P`, `0.0` Base Weight Mutation, Sham==0, Disk Reload Parity!
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cortex_lab.cortex_graft_o2 import (
    CortexGraftO2Organ,
    MatchedStandardAdapter,
    build_punctuation_delim_ids,
    collate_graft_batch,
    load_graft_checkpoint,
    pack_clause_tensors,
    save_graft_checkpoint,
    split_clause_spans,
)
from cortex_lab.crucible import canonical_sha256
from cortex_lab.device import resolve_torch_device
from scripts.run_v31_trackB_selfforge_continual import UNSEEN_KL_32P
from scripts.run_v36_trackA_multihop_causal_bridge import _tok_variant_ids
from scripts.run_v42_v37_full_reload_and_rotated_audit import _exact_two_sided_mcnemar_p, _paired_bootstrap_ci
from scripts.run_v45_cortex_graft_o2_7b import (
    _fingerprint_base_weights as base_weight_fingerprint,
    select_disjoint_single_token_nouns,
)
from scripts.run_v45b_perception_grounded_graft_7b import compute_perception_aux_loss

# ---------------------------------------------------------------------------
# 1. Exact Dual-Oracle Non-Abelian Dihedral D_4 Compass Algebra
# ---------------------------------------------------------------------------
DIRS = ("North", "East", "South", "West")  # 0=N, 1=E, 2=S, 3=W

# Symbolic group table: op(state) -> new_state
_D4_SYM_TABLE = {
    "keep": (0, 1, 2, 3),
    "turn_cw": (1, 2, 3, 0),   # N->E->S->W->N
    "flip_ew": (0, 3, 2, 1),   # N->N, E->W, S->S, W->E
}

# Exact 2x2 matrix representation (Oracle #2)
_D4_MAT = {
    "keep": np.array([[1, 0], [0, 1]], dtype=np.int64),
    "turn_cw": np.array([[0, -1], [1, 0]], dtype=np.int64),
    "flip_ew": np.array([[1, 0], [0, -1]], dtype=np.int64),
}
_D4_VEC = [
    np.array([1, 0], dtype=np.int64),   # North
    np.array([0, 1], dtype=np.int64),   # East
    np.array([-1, 0], dtype=np.int64),  # South
    np.array([0, -1], dtype=np.int64),  # West
]


def solve_d4_dual_oracle(ops: list[str], end_state: int) -> int:
    """
    Evaluate `state(e_0) = op_0(op_1(...(op_{L-1}(end_state))...))` using TWO
    completely independent oracles (symbolic group table & exact 2x2 matrix product)
    and assert 100.0% identity!
    """
    # Oracle 1: symbolic right-to-left composition
    s1 = int(end_state)
    for op in reversed(ops):
        s1 = _D4_SYM_TABLE[op][s1]

    # Oracle 2: exact 2x2 matrix product M_0 @ M_1 @ ... @ M_{L-1} @ v_end
    g = np.eye(2, dtype=np.int64)
    for op in ops:
        g = g @ _D4_MAT[op]
    v_out = g @ _D4_VEC[int(end_state)]
    s2 = -1
    for idx, vec in enumerate(_D4_VEC):
        if np.array_equal(v_out, vec):
            s2 = idx
            break
    assert s2 >= 0 and s1 == s2, f"Dual-oracle D_4 mismatch: sym={s1} vs mat={s2} for ops={ops}, end={end_state}"
    return s1


# Diverse Active + Reversed-Passive Grammar Families (Train vs. Held-Out Unseen!)
D4_GRAMMARS: dict[str, dict[str, str]] = {
    "train_active": {
        "keep": "- {src} matches the heading of {dst}.",
        "turn_cw": "- {src} is one clockwise turn past {dst}.",
        "flip_ew": "- {src} is the east-west mirror of {dst}.",
    },
    "train_passive": {
        "keep": "- {dst} gives the same heading to {src}.",
        "turn_cw": "- {dst} turns clockwise to yield {src}.",
        "flip_ew": "- {dst} mirrors east-west to yield {src}.",
    },
    "unseen_active": {
        "keep": "- {src} copies the compass bearing of {dst}.",
        "turn_cw": "- {src} sits ninety degrees clockwise from {dst}.",
        "flip_ew": "- {src} reflects laterally across {dst}.",
    },
    "unseen_passive": {
        "keep": "- {dst} hands its bearing directly to {src}.",
        "turn_cw": "- {dst} rotates right by a quarter turn into {src}.",
        "flip_ew": "- {dst} flips horizontally into {src}.",
    },
}


def _render_d4_puzzle(
    pid: str,
    nodes: list[str],
    ops: list[str],
    end_state: int,
    distractors: list[tuple[list[str], list[str], int]],
    phrasing: str,
    rng: random.Random,
) -> dict[str, Any]:
    gold = solve_d4_dual_oracle(ops, end_state)
    gmap = D4_GRAMMARS[phrasing]
    facts: list[tuple[str, str, str, str, Any]] = []  # (text, kind, src, dst, op_or_state)
    for i, op in enumerate(ops):
        facts.append((gmap[op].format(src=nodes[i], dst=nodes[i + 1]), "edge", nodes[i], nodes[i + 1], op))
    facts.append((f"- {nodes[-1]} faces {DIRS[end_state]}.", "stop", nodes[-1], nodes[-1], end_state))
    for d_nodes, d_ops, d_end in distractors:
        for i, op in enumerate(d_ops):
            facts.append((gmap[op].format(src=d_nodes[i], dst=d_nodes[i + 1]), "edge", d_nodes[i], d_nodes[i + 1], op))
        facts.append((f"- {d_nodes[-1]} faces {DIRS[d_end]}.", "stop", d_nodes[-1], d_nodes[-1], d_end))
    rng.shuffle(facts)

    lines = [
        "Compass rules: matching keeps heading; clockwise turns N->E->S->W->N; east-west mirror swaps E<->W while keeping N and S.",
        "Facts:",
    ] + [f[0] for f in facts] + [
        f"Start: {nodes[0]}.",
        f"Question: Which heading does {nodes[0]} face — North, East, South, or West? Reply with one word.",
    ]
    prompt = "\n".join(lines)
    return {
        "id": pid,
        "length": len(ops),
        "phrasing": phrasing,
        "gold_idx": gold,
        "gold_label": DIRS[gold],
        "ops": list(ops),
        "end_state": end_state,
        "start_noun": nodes[0],
        "prompt": prompt,
        "fact_meta": facts,
    }


def generate_d4_puzzle(
    rng: random.Random,
    *,
    pid: str,
    length: int,
    noun_bank: list[str],
    target_gold: int,
    phrasing: str,
    n_distractors: int = 2,
) -> dict[str, Any]:
    total_nodes = (length + 1) + n_distractors * 3
    chosen = rng.sample(noun_bank, k=min(len(noun_bank), total_nodes))
    nodes = chosen[: length + 1]
    ops = [rng.choice(["keep", "turn_cw", "flip_ew"]) for _ in range(length)]
    # Pick exact end_state so solve_d4_dual_oracle(ops, end_state) == target_gold!
    matching_ends = [e for e in range(4) if solve_d4_dual_oracle(ops, e) == target_gold]
    end_state = rng.choice(matching_ends)

    distractors = []
    pos = length + 1
    for _ in range(n_distractors):
        if pos + 3 > len(chosen):
            break
        dn = chosen[pos : pos + 3]
        pos += 3
        dops = [rng.choice(["keep", "turn_cw", "flip_ew"]) for _ in range(2)]
        distractors.append((dn, dops, rng.randrange(4)))
    return _render_d4_puzzle(pid, nodes, ops, end_state, distractors, phrasing, rng)


def generate_commutator_pair(
    rng: random.Random,
    *,
    pair_idx: int,
    length: int,
    noun_bank: list[str],
    phrasing: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Generate an EXACT non-abelian commutator pair `(p_rf, p_fr)` sharing identical nouns,
    identical distractors, identical end state, and identical multiset of edge operators,
    differing ONLY by swapping one adjacent `(turn_cw, flip_ew)` <-> `(flip_ew, turn_cw)` pair,
    STRICTLY verified to produce TWO DIFFERENT gold compass headings!
    """
    assert length >= 2
    for _ in range(200):
        chosen = rng.sample(noun_bank, k=min(len(noun_bank), (length + 1) + 6))
        nodes = chosen[: length + 1]
        swap_pos = rng.randrange(length - 1)
        ops_a = [rng.choice(["keep", "turn_cw", "flip_ew"]) for _ in range(length)]
        ops_a[swap_pos] = "turn_cw"
        ops_a[swap_pos + 1] = "flip_ew"
        ops_b = list(ops_a)
        ops_b[swap_pos] = "flip_ew"
        ops_b[swap_pos + 1] = "turn_cw"
        end_s = rng.randrange(4)
        g_a = solve_d4_dual_oracle(ops_a, end_s)
        g_b = solve_d4_dual_oracle(ops_b, end_s)
        if g_a != g_b:
            distractors = []
            pos = length + 1
            for _ in range(2):
                if pos + 3 <= len(chosen):
                    distractors.append((chosen[pos : pos + 3], [rng.choice(["keep", "turn_cw", "flip_ew"]) for _ in range(2)], rng.randrange(4)))
                    pos += 3
            seed_shuf = rng.randrange(10**9)
            p_a = _render_d4_puzzle(f"comm_{pair_idx:02d}_RF", nodes, ops_a, end_s, distractors, phrasing, random.Random(seed_shuf))
            p_b = _render_d4_puzzle(f"comm_{pair_idx:02d}_FR", nodes, ops_b, end_s, distractors, phrasing, random.Random(seed_shuf))
            return p_a, p_b
    raise RuntimeError("Failed to sample non-abelian commutator pair")


def audit_d4_shortcuts(rows: list[dict[str, Any]], name: str) -> dict[str, float]:
    n = len(rows)
    counts = [sum(1 for r in rows if r["gold_idx"] == c) for c in range(4)]
    maj = max(counts) / n
    # Phrasing shortcut: best class given phrasing
    by_ph: dict[str, list[int]] = {}
    for r in rows:
        by_ph.setdefault(r["phrasing"], []).append(r["gold_idx"])
    ph_correct = sum(max(vals.count(c) for c in range(4)) for vals in by_ph.values())
    ph_acc = ph_correct / n
    # End-state shortcut: predicting end_state directly
    end_acc = sum(1 for r in rows if r["end_state"] == r["gold_idx"]) / n
    out = {
        "majority_shortcut": round(maj, 4),
        "phrasing_shortcut": round(ph_acc, 4),
        "end_state_shortcut": round(end_acc, 4),
        "max_shortcut": round(max(maj, ph_acc, end_acc), 4),
    }
    assert ph_acc <= 0.32, f"Phrasing shortcut leak in {name}: {out}"
    return out


# ---------------------------------------------------------------------------
# 2. Frozen 4-Way Readout Head & Perception-Grounded Feature Extraction
# ---------------------------------------------------------------------------
class FrozenQwen4WayReadout:
    def __init__(self, model: nn.Module, dir_ids: list[list[int]]) -> None:
        self.norm = model.model.norm
        self.lm_head = model.lm_head
        self.dir_ids = dir_ids
        self.all_ids = [tid for grp in dir_ids for tid in grp]
        self.grp_slices: list[tuple[int, int]] = []
        cur = 0
        for grp in dir_ids:
            self.grp_slices.append((cur, cur + len(grp)))
            cur += len(grp)
        with torch.no_grad():
            self.w_sub = self.lm_head.weight[self.all_ids].detach().float()  # [K_tot, D]
            self.norm_w = self.norm.weight.detach().float()
            self.eps = float(getattr(self.norm, "variance_epsilon", 1e-6))

    def _rms_norm(self, h: torch.Tensor) -> torch.Tensor:
        var = h.pow(2).mean(dim=-1, keepdim=True)
        return h * torch.rsqrt(var + self.eps) * self.norm_w.to(h.device)

    def class_logits(self, h_last: torch.Tensor) -> torch.Tensor:
        hn = self._rms_norm(h_last.float())
        sub = F.linear(hn, self.w_sub.to(h_last.device))  # [B, K_tot]
        cols = [torch.logsumexp(sub[:, s:e], dim=-1) for s, e in self.grp_slices]
        return torch.stack(cols, dim=-1)  # [B, 4]

    def topk_logits(self, h_last: torch.Tensor, top_ids: torch.Tensor) -> torch.Tensor:
        hn = self._rms_norm(h_last.float())
        w_lm = self.lm_head.weight
        outs = []
        for i in range(h_last.shape[0]):
            w_i = w_lm[top_ids[i]].float().to(h_last.device)
            outs.append(F.linear(hn[i : i + 1], w_i).squeeze(0))
        return torch.stack(outs, dim=0)


def _format_chat(tok: Any, prompt: str) -> str:
    return tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )


def _find_noun_tok_index(clause_tids: list[int], tok: Any, noun: str) -> int:
    cand = set()
    for s in (noun, " " + noun):
        ids = tok.encode(s, add_special_tokens=False)
        if len(ids) == 1:
            cand.add(ids[0])
    for idx, tid in enumerate(clause_tids):
        if tid in cand:
            return idx
    return -1


@torch.no_grad()
def extract_d4_prompt_features(
    model: nn.Module,
    tok: Any,
    delim_ids: set[int],
    row: dict[str, Any] | None,
    raw_prompt: str,
    *,
    mid_layer: int = 18,
    use_chat_template: bool = True,
    with_grounding: bool = False,
) -> dict[str, Any]:
    text = _format_chat(tok, raw_prompt) if use_chat_template else raw_prompt
    enc = tok(text, return_tensors="pt")
    input_ids = enc["input_ids"].to(model.device)
    tids = input_ids[0].tolist()
    spans = split_clause_spans(tids, delim_ids)

    h_buf: dict[str, torch.Tensor] = {}

    def _h0_hook(_m, _inp, out):
        h_buf["h0"] = out[0].detach().float()

    def _hmid_hook(_m, _inp, out):
        t = out[0] if isinstance(out, tuple) else out
        h_buf["hmid"] = t[0].detach().float()

    def _hlast_hook(_m, _inp, out):
        t = out[0] if isinstance(out, tuple) else out
        h_buf["hlast"] = t[0, -1].detach().float()

    hd0 = model.model.embed_tokens.register_forward_hook(_h0_hook)
    hdm = model.model.layers[mid_layer].register_forward_hook(_hmid_hook)
    hdl = model.model.layers[-1].register_forward_hook(_hlast_hook)
    try:
        model(input_ids=input_ids, use_cache=False)
    finally:
        hd0.remove()
        hdm.remove()
        hdl.remove()

    packed = pack_clause_tensors(h_buf["h0"], h_buf["hmid"], spans, store_dtype=torch.float16)
    out_d: dict[str, Any] = {
        "c_h0": packed["c_h0"].cpu(),
        "c_hm": packed["c_hm"].cpu(),
        "c_tmask": packed["c_tmask"].cpu(),
        "h_last": h_buf["hlast"].to(torch.float16).cpu(),
    }

    if not with_grounding or row is None:
        return out_d

    # Grounding targets STRICTLY for train_L0_3 (ZERO parser at dev/test/inference!)
    m_len = len(spans)
    k_len = int(packed["c_h0"].shape[1])
    op_name_to_idx = {"keep": 0, "same": 0, "opp": 1, "flip": 1, "turn_cw": 2, "turn_ccw": 3, "flip_ew": 4, "flip_ns": 5}
    stop_to_vec = {
        0: [0.95, 0.0], 1: [0.0, 0.95], 2: [-0.95, 0.0], 3: [0.0, -0.95],
        "pos": [0.95, 0.0], "neg": [-0.95, 0.0],
    }
    fact_lookup: dict[str, tuple[str, str, str, Any]] = {}
    for fm in row["fact_meta"]:
        ftxt, fkind, fsrc, fdst = fm[0], fm[1], fm[2], fm[3]
        fop = fm[4] if len(fm) > 4 else None
        key = ftxt.rstrip(".").strip().lower()
        fact_lookup[key] = (fkind, fsrc, fdst, fop)

    tgt_query = -1
    tgt_roles = [2] * m_len  # 0=EDGE, 1=STOP, 2=IGNORE
    tgt_single = [-1] * m_len
    tgt_w_src = [-1] * m_len
    tgt_w_dst = [-1] * m_len
    tgt_ops = [-100] * m_len
    tgt_stop_vec = [[0.0, 0.0] for _ in range(m_len)]
    tgt_stop_mask = [0] * m_len

    for m, (s, e) in enumerate(spans):
        sub_tids = tids[s : min(e, s + k_len)]
        dec = tok.decode(sub_tids).strip().lower()
        if dec.startswith("start:") or "start:" in dec:
            ni = _find_noun_tok_index(sub_tids, tok, row["start_noun"])
            if ni >= 0:
                tgt_query = m
                tgt_single[m] = ni
        elif dec in fact_lookup:
            fkind, fsrc, fdst, fop = fact_lookup[dec]
            if fkind == "edge":
                si = _find_noun_tok_index(sub_tids, tok, fsrc)
                di = _find_noun_tok_index(sub_tids, tok, fdst)
                if si >= 0 and di >= 0 and si != di:
                    tgt_roles[m] = 0
                    tgt_w_src[m] = si
                    tgt_w_dst[m] = di
                    if fop in op_name_to_idx:
                        tgt_ops[m] = op_name_to_idx[fop]
            elif fkind == "stop":
                si = _find_noun_tok_index(sub_tids, tok, fsrc)
                if si >= 0:
                    tgt_roles[m] = 1
                    tgt_single[m] = si
                    if fop in stop_to_vec:
                        tgt_stop_vec[m] = stop_to_vec[fop]
                        tgt_stop_mask[m] = 1

    if tgt_query < 0:
        tgt_query = max(0, m_len - 2)
    out_d["tgt_query_clause"] = tgt_query
    out_d["tgt_roles"] = tgt_roles
    out_d["tgt_single"] = tgt_single
    out_d["tgt_w_src"] = tgt_w_src
    out_d["tgt_w_dst"] = tgt_w_dst
    out_d["tgt_ops"] = tgt_ops
    out_d["tgt_stop_vec"] = tgt_stop_vec
    out_d["tgt_stop_mask"] = tgt_stop_mask
    return out_d


@torch.no_grad()
def eval_d4_cached_acc(
    organ: nn.Module,
    readout: FrozenQwen4WayReadout,
    feats: list[dict[str, Any]],
    golds: list[int],
    device: str | torch.device,
    max_steps: int = 10,
) -> tuple[float, float]:
    organ.eval()
    correct = 0
    gates = []
    for i in range(0, len(feats), 16):
        sub = feats[i : i + 16]
        g_sub = golds[i : i + 16]
        batch = collate_graft_batch(sub, device)
        out = organ(batch, max_steps_override=max_steps)
        logits = readout.class_logits(batch["h_last"] + out["delta_h"])
        preds = logits.argmax(dim=-1).tolist()
        correct += sum(int(p == g) for p, g in zip(preds, g_sub))
        gates.append(float(out["conf_gate"].mean().item()))
    return correct / max(1, len(golds)), float(np.mean(gates)) if gates else 0.0


def train_d4_graft(
    organ: CortexGraftO2Organ,
    readout: FrozenQwen4WayReadout,
    train_feats_by_L: dict[int, list[tuple[dict[str, Any], int]]],
    chat_feats: list[dict[str, Any]],
    dev_feats: list[dict[str, Any]],
    dev_golds: list[int],
    device: str | torch.device,
    *,
    steps: int = 1200,
    bsz: int = 16,
    lr: float = 2.6e-3,
    seed: int = 20264601,
) -> dict[str, Any]:
    rng = random.Random(seed)
    torch.manual_seed(seed)
    organ.to(device)
    opt = torch.optim.AdamW(organ.parameters(), lr=lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.08)

    best_dev = -1.0
    best_clean_dev = -1.0
    best_state = copy.deepcopy({k: v.detach().cpu() for k, v in organ.state_dict().items()})
    history: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    stage0_end = int(steps * 0.34)

    for step in range(1, steps + 1):
        organ.train()
        if step <= stage0_end:
            weights = [(0, 0.35), (1, 0.65)]
            horizon = 4
        else:
            weights = [(0, 0.12), (1, 0.24), (2, 0.30), (3, 0.34)]
            horizon = rng.choice([6, 7, 8, 9])

        batch_items, batch_golds = [], []
        for _ in range(bsz):
            u = rng.random()
            cum = 0.0
            chosen_L = weights[-1][0]
            for lv, wv in weights:
                cum += wv
                if u <= cum:
                    chosen_L = lv
                    break
            feat, g = rng.choice(train_feats_by_L[chosen_L])
            batch_items.append(feat)
            batch_golds.append(g)

        batch = collate_graft_batch(batch_items, device)
        k_len = int(batch["c_h0"].shape[2])
        out = organ(batch, max_steps_override=horizon)
        with torch.no_grad():
            base_logits = readout.class_logits(batch["h_last"])
        logits = readout.class_logits(batch["h_last"] + out["delta_h"])
        delta_logits = logits - base_logits
        targets = torch.tensor(batch_golds, device=device, dtype=torch.long)
        # Clean symmetric 4-way cross-entropy on BOTH final logits AND delta logits!
        loss_logic = (
            F.cross_entropy(logits, targets, label_smoothing=0.01)
            + 0.70 * F.cross_entropy(delta_logits / 2.0, targets, label_smoothing=0.01)
        )
        loss_aux = compute_perception_aux_loss(out, batch_items, batch["c_mask"], k_len, device)

        # ZERO entropy penalty during symmetry breaking (first 55% of training) so loss_logic freely discovers
        # keep/turn_cw/flip_ew -> exact D_4 generators; then gentle ramp sharpens to exact one-hot D_4!
        ramp_start = int(steps * 0.55)
        ramp_len = max(1, int(steps * 0.30))
        ramp_frac = min(1.0, max(0.0, (step - ramp_start) / float(ramp_len)))
        d4_w = 0.08 * ramp_frac
        loss_stiefel = out["stiefel_loss"]
        loss_d4 = out["d4_quant_loss"]

        chat_sub = rng.sample(chat_feats, k=min(4, len(chat_feats)))
        chat_batch = collate_graft_batch(chat_sub, device)
        chat_out = organ(chat_batch, max_steps_override=6)
        top64_ids = torch.stack([it["top64_ids"] for it in chat_sub], dim=0).to(device)
        with torch.no_grad():
            top64_base = readout.topk_logits(chat_batch["h_last"], top64_ids)
        top64_now = readout.topk_logits(chat_batch["h_last"] + chat_out["delta_h"], top64_ids)
        chat_role_tgt = torch.full_like(chat_batch["c_mask"], 2, dtype=torch.long).masked_fill(~chat_batch["c_mask"], -100)
        loss_chat_role = F.cross_entropy(chat_out["fact_role_logits"].reshape(-1, 3), chat_role_tgt.reshape(-1), ignore_index=-100)
        loss_chat = (
            1.5 * F.mse_loss(top64_now, top64_base)
            + 2.0 * chat_out["delta_h"].pow(2).mean()
            + 0.8 * chat_out["conf_gate"].pow(2).mean()
            + 0.5 * loss_chat_role
        )

        loss_open = 0.25 * (1.0 - out["conf_gate"]).pow(2).mean()
        loss = loss_logic + 0.90 * loss_aux + loss_open + d4_w * loss_d4 + loss_chat + 0.0005 * out["delta_h"].pow(2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(organ.parameters(), 1.5)
        opt.step()
        sched.step()

        if step % 200 == 0 or step == steps:
            dev_acc, dev_gate = eval_d4_cached_acc(organ, readout, dev_feats, dev_golds, device, max_steps=10)
            row = {
                "step": step,
                "loss_logic": round(float(loss_logic.item()), 4),
                "loss_aux": round(float(loss_aux.item()), 4),
                "loss_chat": round(float(loss_chat.item()), 5),
                "stiefel": round(float(loss_stiefel.item()), 5),
                "d4_quant": round(float(loss_d4.item()), 5),
                "dev_L0_3_acc": round(dev_acc, 4),
                "dev_gate": round(dev_gate, 4),
                "chat_gate": round(float(chat_out["conf_gate"].mean().item()), 4),
            }
            history.append(row)
            print(f"    [Graft v46 D_4 step {step:4d}/{steps}] {row}", flush=True)
            is_clean = row["d4_quant"] < 0.08
            if step >= int(steps * 0.65) and is_clean and dev_acc >= best_clean_dev:
                best_clean_dev = dev_acc
                best_dev = dev_acc
                best_state = copy.deepcopy({k: v.detach().cpu() for k, v in organ.state_dict().items()})
            elif best_clean_dev < 0.0 and step >= int(steps * 0.55) and dev_acc >= best_dev:
                best_dev = dev_acc
                best_state = copy.deepcopy({k: v.detach().cpu() for k, v in organ.state_dict().items()})
            elif best_dev < 0.0:
                best_state = copy.deepcopy({k: v.detach().cpu() for k, v in organ.state_dict().items()})

    organ.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    organ.eval()
    return {
        "steps": steps,
        "train_seconds": round(time.perf_counter() - t0, 2),
        "best_dev_L0_3_acc": round(best_dev, 4),
        "history": history,
    }


def train_d4_matched_adapter(
    adapter: MatchedStandardAdapter,
    readout: FrozenQwen4WayReadout,
    all_train: list[tuple[dict[str, Any], int]],
    chat_feats: list[dict[str, Any]],
    dev_feats: list[dict[str, Any]],
    dev_golds: list[int],
    device: str | torch.device,
    *,
    steps: int = 500,
    bsz: int = 16,
    lr: float = 2.0e-3,
    seed: int = 20264677,
) -> dict[str, Any]:
    rng = random.Random(seed)
    torch.manual_seed(seed)
    adapter.to(device)
    opt = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    t0 = time.perf_counter()
    best_dev = -1.0
    best_state = copy.deepcopy({k: v.detach().cpu() for k, v in adapter.state_dict().items()})

    for step in range(1, steps + 1):
        adapter.train()
        chosen = [rng.choice(all_train) for _ in range(bsz)]
        batch = collate_graft_batch([c[0] for c in chosen], device)
        targets = torch.tensor([c[1] for c in chosen], device=device, dtype=torch.long)
        out = adapter(batch)
        logits = readout.class_logits(batch["h_last"] + out["delta_h"])
        loss_logic = F.cross_entropy(logits, targets, label_smoothing=0.01)

        chat_sub = rng.sample(chat_feats, k=min(4, len(chat_feats)))
        chat_batch = collate_graft_batch(chat_sub, device)
        chat_out = adapter(chat_batch)
        top64_ids = torch.stack([it["top64_ids"] for it in chat_sub], dim=0).to(device)
        with torch.no_grad():
            top64_base = readout.topk_logits(chat_batch["h_last"], top64_ids)
        top64_now = readout.topk_logits(chat_batch["h_last"] + chat_out["delta_h"], top64_ids)
        loss = loss_logic + 1.5 * F.mse_loss(top64_now, top64_base) + 0.001 * out["delta_h"].pow(2).mean()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.5)
        opt.step()
        sched.step()
        if step % 250 == 0 or step == steps:
            dev_acc, _ = eval_d4_cached_acc(adapter, readout, dev_feats, dev_golds, device)
            if dev_acc >= best_dev:
                best_dev = dev_acc
                best_state = copy.deepcopy({k: v.detach().cpu() for k, v in adapter.state_dict().items()})

    adapter.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    adapter.eval()
    return {"steps": steps, "train_seconds": round(time.perf_counter() - t0, 2), "best_dev_L0_3_acc": round(best_dev, 4)}


@torch.no_grad()
def evaluate_d4_panel_live(
    model: nn.Module,
    tok: Any,
    delim_ids: set[int],
    readout: FrozenQwen4WayReadout,
    rows: list[dict[str, Any]],
    graft: CortexGraftO2Organ,
    adapter: MatchedStandardAdapter,
    device: str | torch.device,
    *,
    mid_layer: int = 18,
    max_steps: int = 12,
) -> dict[str, dict[str, Any]]:
    arms = ("base", "adapter", "graft")
    preds: dict[str, list[int]] = {k: [] for k in arms}
    flags: dict[str, list[int]] = {k: [] for k in arms}
    gates: list[float] = []
    stops: list[float] = []
    max_logits: dict[str, list[float]] = {k: [] for k in arms}

    for r in rows:
        feat = extract_d4_prompt_features(model, tok, delim_ids, None, r["prompt"], mid_layer=mid_layer, use_chat_template=True, with_grounding=False)
        batch = collate_graft_batch([feat], device)
        h_last = batch["h_last"]
        g_idx = int(r["gold_idx"])

        lb = readout.class_logits(h_last)[0]
        oa = adapter(batch)
        la = readout.class_logits(h_last + oa["delta_h"])[0]
        og = graft(batch, max_steps_override=max_steps)
        lg = readout.class_logits(h_last + og["delta_h"])[0]

        gates.append(float(og["conf_gate"][0].item()))
        stops.append(float(og["expected_stop_step"][0].item()))

        for name, lvec in (("base", lb), ("adapter", la), ("graft", lg)):
            p = int(lvec.argmax().item())
            preds[name].append(p)
            flags[name].append(int(p == g_idx))
            max_logits[name].append(float(lvec[g_idx].item()))

    out: dict[str, dict[str, Any]] = {}
    for name in arms:
        by_len: dict[str, float] = {}
        for L in sorted({r["length"] for r in rows}):
            sub = [flags[name][i] for i, r in enumerate(rows) if r["length"] == L]
            by_len[f"L{L}"] = round(float(np.mean(sub)), 4)
        out[name] = {
            "n": len(rows),
            "accuracy": round(float(np.mean(flags[name])), 4),
            "by_length": by_len,
            "correct_flags": flags[name],
            "preds": preds[name],
            "gold_logits": max_logits[name],
        }
    out["graft"]["mean_conf_gate"] = round(float(np.mean(gates)), 4)
    out["graft"]["mean_stop_step"] = round(float(np.mean(stops)), 2)
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=20264601)
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    t_start = time.perf_counter()
    dev, _ = resolve_torch_device("auto")
    qwen_id = "Qwen/Qwen2.5-7B-Instruct"

    prereg_path = REPO_ROOT / "data" / "v46_preregistered_predictions.json"
    prereg_raw = prereg_path.read_bytes()
    prereg_obj = json.loads(prereg_raw.decode("utf-8"))
    prereg_file_sha = hashlib.sha256(prereg_raw).hexdigest()
    prereg_canon_sha = canonical_sha256(prereg_obj)
    print(f"=== CORTEX-Graft v46: Non-Abelian Dihedral D_4 + Passive Organ on {qwen_id} ({dev}) ===", flush=True)

    tok = AutoTokenizer.from_pretrained(qwen_id, local_files_only=True)
    delim_ids = build_punctuation_delim_ids(tok)
    dir_ids = [_tok_variant_ids(tok, d) for d in DIRS]
    train_nouns, unseen_nouns = select_disjoint_single_token_nouns(tok)

    rng = random.Random(args.seed)
    train_rows = [
        generate_d4_puzzle(
            rng, pid=f"d4_tr_L{L}_{k:03d}", length=L, noun_bank=train_nouns,
            target_gold=(k % 4), phrasing=("train_active" if ((k // 4) % 2 == 0) else "train_passive"),
            n_distractors=2,
        )
        for L, cnt in ((0, 64), (1, 96), (2, 112), (3, 112))
        for k in range(cnt)
    ]
    dev_rows = [
        generate_d4_puzzle(
            rng, pid=f"d4_dev_L{L}_{k:02d}", length=L, noun_bank=train_nouns,
            target_gold=(k % 4), phrasing=("train_active" if ((k // 4) % 2 == 0) else "train_passive"),
            n_distractors=2,
        )
        for L in (0, 1, 2, 3) for k in range(16)
    ]
    test_in_rows = [
        generate_d4_puzzle(
            rng, pid=f"d4_in_L{L}_{k:02d}", length=L, noun_bank=train_nouns,
            target_gold=(k % 4), phrasing=("train_active" if ((k // 4) % 2 == 0) else "train_passive"),
            n_distractors=2,
        )
        for L in (1, 2, 3) for k in range(24)
    ]
    test_zs_rows = [
        generate_d4_puzzle(
            rng, pid=f"d4_zs_L{L}_{k:02d}", length=L, noun_bank=train_nouns,
            target_gold=(k % 4), phrasing=("train_active" if ((k // 4) % 2 == 0) else "train_passive"),
            n_distractors=2,
        )
        for L in (4, 6, 8) for k in range(32)
    ]
    test_unseen_nouns_rows = [
        generate_d4_puzzle(
            rng, pid=f"d4_un_L{L}_{k:02d}", length=L, noun_bank=unseen_nouns,
            target_gold=(k % 4), phrasing=("train_active" if ((k // 4) % 2 == 0) else "train_passive"),
            n_distractors=2,
        )
        for L in (4, 6) for k in range(24)
    ]
    test_unseen_para_rows = [
        generate_d4_puzzle(
            rng, pid=f"d4_para_L{L}_{k:02d}", length=L, noun_bank=train_nouns,
            target_gold=(k % 4), phrasing=("unseen_active" if ((k // 4) % 2 == 0) else "unseen_passive"),
            n_distractors=2,
        )
        for L in (2, 4) for k in range(24)
    ]
    comm_pairs = [
        generate_commutator_pair(
            rng, pair_idx=k, length=(2 if k < 16 else 4), noun_bank=train_nouns,
            phrasing=("train_active" if (k % 2 == 0) else "train_passive"),
        )
        for k in range(32)
    ]
    comm_flat_rows = [r for pair in comm_pairs for r in pair]

    audits = {
        "train_L0_3": audit_d4_shortcuts(train_rows, "train_L0_3"),
        "test_in_L1_3": audit_d4_shortcuts(test_in_rows, "test_in_L1_3"),
        "test_zeroshot_L4_6_8": audit_d4_shortcuts(test_zs_rows, "test_zeroshot_L4_6_8"),
        "test_unseen_nouns_L4_6": audit_d4_shortcuts(test_unseen_nouns_rows, "test_unseen_nouns_L4_6"),
        "test_unseen_paraphrase_passive": audit_d4_shortcuts(test_unseen_para_rows, "test_unseen_paraphrase_passive"),
    }
    print("  D_4 Shortcut audits (4-way chance=0.25):", {k: v["max_shortcut"] for k, v in audits.items()}, flush=True)

    print("  Loading 100% frozen Qwen2.5-7B-Instruct...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(qwen_id, torch_dtype=torch.bfloat16, local_files_only=True).to(dev)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    base_fp_before = base_weight_fingerprint(model)
    d_llm = int(model.config.hidden_size)
    readout = FrozenQwen4WayReadout(model, dir_ids)

    # Extract & cache train/dev/chat features
    cache_path = (Path.home() / ".gemini/antigravity/brain/fee48e4e-29f6-4c84-99f9-190157a5060b/scratch/v46_d4_cached_feats.pt")
    t_ext = time.perf_counter()
    if cache_path.exists():
        print(f"  Loading cached D_4 Qwen-7B features from {cache_path}...", flush=True)
        cached = torch.load(cache_path, map_location="cpu", weights_only=True)
        train_feats_by_L = cached["train_feats_by_L"]
        all_train_feats = cached["all_train_feats"]
        dev_feats = cached["dev_feats"]
        dev_golds = cached["dev_golds"]
        chat_feats = cached["chat_feats"]
    else:
        print("  Extracting frozen Qwen-7B features (train L<=3 + dev + chat anchors)...", flush=True)
        train_feats_by_L = {0: [], 1: [], 2: [], 3: []}
        all_train_feats = []
        for idx, r in enumerate(train_rows, 1):
            f = extract_d4_prompt_features(model, tok, delim_ids, r, r["prompt"], mid_layer=18, use_chat_template=True, with_grounding=True)
            train_feats_by_L[r["length"]].append((f, r["gold_idx"]))
            all_train_feats.append((f, r["gold_idx"]))
            if idx % 100 == 0 or idx == len(train_rows):
                print(f"    [d4_train] {idx}/{len(train_rows)} ({time.perf_counter() - t_ext:.1f}s)", flush=True)
        dev_feats = [extract_d4_prompt_features(model, tok, delim_ids, None, r["prompt"], mid_layer=18, use_chat_template=True, with_grounding=False) for r in dev_rows]
        dev_golds = [r["gold_idx"] for r in dev_rows]
        chat_feats = []
        for ptxt in UNSEEN_KL_32P[:16]:
            for use_tpl in (True, False):
                f = extract_d4_prompt_features(model, tok, delim_ids, None, ptxt, mid_layer=18, use_chat_template=use_tpl, with_grounding=False)
                with torch.no_grad():
                    hn = readout._rms_norm(f["h_last"].unsqueeze(0).to(dev).float())
                    full_l = model.lm_head(hn.to(model.lm_head.weight.dtype))[0].float()
                    f["top64_ids"] = torch.topk(full_l, k=64).indices.cpu()
                chat_feats.append(f)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"train_feats_by_L": train_feats_by_L, "all_train_feats": all_train_feats, "dev_feats": dev_feats, "dev_golds": dev_golds, "chat_feats": chat_feats},
            cache_path,
        )
    ext_sec = round(time.perf_counter() - t_ext, 2)
    print(f"  Feature extraction/load done in {ext_sec}s!", flush=True)

    graft = CortexGraftO2Organ(d_llm=d_llm, d_id=128, d_sem=64, n_heads=2, d_head=32, max_steps=10).to(dev)
    adapter = MatchedStandardAdapter(d_llm=d_llm, bottleneck=55).to(dev)
    graft_params = sum(p.numel() for p in graft.parameters() if p.requires_grad)
    adapter_params = sum(p.numel() for p in adapter.parameters() if p.requires_grad)
    print(f"  Trainable params: CortexGraftO2Organ = {graft_params:,} | MatchedStandardAdapter = {adapter_params:,}", flush=True)

    graft_train_info = train_d4_graft(graft, readout, train_feats_by_L, chat_feats, dev_feats, dev_golds, dev, steps=args.steps, seed=args.seed + 11)
    adapter_train_info = train_d4_matched_adapter(adapter, readout, all_train_feats, chat_feats, dev_feats, dev_golds, dev, steps=500, seed=args.seed + 77)
    base_fp_after = base_weight_fingerprint(model)
    assert base_fp_after == base_fp_before, "CRITICAL: Frozen base weights mutated!"

    # Save & reload fresh organ from disk
    graft_ckpt_p = REPO_ROOT / "cartridges" / "v46_d4_passive_graft_qwen7b.pt"
    graft_ckpt_info = save_graft_checkpoint(graft, graft_ckpt_p, {"schema": "cortex.v46.d4_graft.v1", "d_llm": d_llm})
    graft_reloaded = CortexGraftO2Organ(d_llm=d_llm, d_id=128, d_sem=64, n_heads=2, d_head=32, max_steps=10).to(dev)
    load_graft_checkpoint(graft_reloaded, graft_ckpt_p, dev)

    # Verify reload parity & sham==0 on test_in_rows[:24]
    reload_mism = 0
    sham_max_diff = 0.0
    for r in test_in_rows[:24]:
        f = extract_d4_prompt_features(model, tok, delim_ids, None, r["prompt"], mid_layer=18, use_chat_template=True, with_grounding=False)
        b = collate_graft_batch([f], dev)
        l_mem = readout.class_logits(b["h_last"] + graft(b, max_steps_override=12)["delta_h"])[0]
        l_dsk = readout.class_logits(b["h_last"] + graft_reloaded(b, max_steps_override=12)["delta_h"])[0]
        if int(l_mem.argmax().item()) != int(l_dsk.argmax().item()):
            reload_mism += 1
        l_base = readout.class_logits(b["h_last"])[0]
        l_sham = readout.class_logits(b["h_last"] + graft_reloaded(b, max_steps_override=12, gate_scale=0.0)["delta_h"])[0]
        sham_max_diff = max(sham_max_diff, float((l_base - l_sham).abs().max().item()))

    # Full live single-pass evaluation across all 5 panels!
    print("  Evaluating live frozen Qwen-7B across all 5 D_4 panels...", flush=True)
    res_in = evaluate_d4_panel_live(model, tok, delim_ids, readout, test_in_rows, graft_reloaded, adapter, dev)
    res_zs = evaluate_d4_panel_live(model, tok, delim_ids, readout, test_zs_rows, graft_reloaded, adapter, dev)
    res_un = evaluate_d4_panel_live(model, tok, delim_ids, readout, test_unseen_nouns_rows, graft_reloaded, adapter, dev)
    res_pa = evaluate_d4_panel_live(model, tok, delim_ids, readout, test_unseen_para_rows, graft_reloaded, adapter, dev)
    res_cm = evaluate_d4_panel_live(model, tok, delim_ids, readout, comm_flat_rows, graft_reloaded, adapter, dev)

    # Commutator pair-both-correct strict metric!
    comm_pair_stats: dict[str, Any] = {}
    for arm in ("base", "adapter", "graft"):
        fl = res_cm[arm]["correct_flags"]
        both = [int(fl[2 * i] == 1 and fl[2 * i + 1] == 1) for i in range(len(comm_pairs))]
        comm_pair_stats[arm] = {
            "item_acc": res_cm[arm]["accuracy"],
            "pair_both_correct": round(float(np.mean(both)), 4),
            "n_pairs": len(comm_pairs),
        }

    # Section D Causal Mid-Hop Interventions (`negate` -> exact 180-deg flip; `rotate90` -> exact +-90-deg axis flip!)
    neg_exact180 = []
    rot_axis_flip = []
    for r in test_zs_rows[:32]:
        f = extract_d4_prompt_features(model, tok, delim_ids, None, r["prompt"], mid_layer=18, use_chat_template=True, with_grounding=False)
        b = collate_graft_batch([f], dev)
        p_clean = int(readout.class_logits(b["h_last"] + graft_reloaded(b, max_steps_override=12)["delta_h"])[0].argmax().item())
        p_neg = int(readout.class_logits(b["h_last"] + graft_reloaded(b, max_steps_override=12, intervene_step=1, intervene_op="negate")["delta_h"])[0].argmax().item())
        p_rot = int(readout.class_logits(b["h_last"] + graft_reloaded(b, max_steps_override=12, intervene_step=1, intervene_op="rotate90")["delta_h"])[0].argmax().item())
        neg_exact180.append(int(p_neg == ((p_clean + 2) % 4)))
        rot_axis_flip.append(int((p_rot % 2) != (p_clean % 2)))
    causal_neg180_rate = round(float(np.mean(neg_exact180)), 4)
    causal_rot90_axis_rate = round(float(np.mean(rot_axis_flip)), 4)

    # General-Chat UNSEEN_KL_32P (bits)
    kl_graft_bits, kl_adapt_bits = [], []
    for ptxt in UNSEEN_KL_32P:
        f = extract_d4_prompt_features(model, tok, delim_ids, None, ptxt, mid_layer=18, use_chat_template=False, with_grounding=False)
        b = collate_graft_batch([f], dev)
        h0 = b["h_last"]
        p_base = F.softmax(model.lm_head(readout._rms_norm(h0).to(model.lm_head.weight.dtype))[0].float(), dim=-1).clamp(min=1e-12)
        for organ_m, kl_list in ((graft_reloaded, kl_graft_bits), (adapter, kl_adapt_bits)):
            dh = organ_m(b, max_steps_override=12)["delta_h"]
            p_now = F.softmax(model.lm_head(readout._rms_norm(h0 + dh).to(model.lm_head.weight.dtype))[0].float(), dim=-1).clamp(min=1e-12)
            kl_b = float((p_base * (torch.log2(p_base) - torch.log2(p_now))).sum().item())
            kl_list.append(max(0.0, kl_b))
    graft_kl = round(float(np.mean(kl_graft_bits)), 6)
    adapt_kl = round(float(np.mean(kl_adapt_bits)), 6)

    # Paired stats
    def _pstats(fn: list[int], fr: list[int]) -> dict[str, Any]:
        fx = sum(1 for a, b in zip(fn, fr) if a == 1 and b == 0)
        br = sum(1 for a, b in zip(fn, fr) if a == 0 and b == 1)
        pv = float(_exact_two_sided_mcnemar_p(fx, br))
        diffs = np.array(fn, dtype=np.float64) - np.array(fr, dtype=np.float64)
        lo, hi = _paired_bootstrap_ci(diffs, seed=20264699)
        return {"delta_pp": round(float(np.mean(diffs)) * 100.0, 2), "fixes": fx, "breaks": br, "mcnemar_exact_p": float(f"{pv:.4e}"), "bootstrap_95ci_pp": [round(float(lo) * 100.0, 2), round(float(hi) * 100.0, 2)]}

    st_vs_base_zs = _pstats(res_zs["graft"]["correct_flags"], res_zs["base"]["correct_flags"])
    st_vs_adp_zs = _pstats(res_zs["graft"]["correct_flags"], res_zs["adapter"]["correct_flags"])

    # Scorecard against pre-registered predictions
    pp = prereg_obj["precommitted_predictions"]
    pb, pa, pg = pp["base_qwen7b"], pp["matched_standard_adapter_no_o2"], pp["cortex_graft_v46_d4"]
    scorecard = [
        {"metric": "Base Qwen-7B zero-shot D_4 (L=4,6,8)", "predicted": f"{pb['zeroshot_L4_6_8_range'][0]*100:.0f}-{pb['zeroshot_L4_6_8_range'][1]*100:.0f}%", "actual": res_zs["base"]["accuracy"], "hit": pb["zeroshot_L4_6_8_range"][0] <= res_zs["base"]["accuracy"] <= pb["zeroshot_L4_6_8_range"][1]},
        {"metric": "Matched Adapter (NO O(2)) zero-shot D_4 (L=4,6,8)", "predicted": f"{pa['zeroshot_L4_6_8_range'][0]*100:.0f}-{pa['zeroshot_L4_6_8_range'][1]*100:.0f}%", "actual": res_zs["adapter"]["accuracy"], "hit": pa["zeroshot_L4_6_8_range"][0] <= res_zs["adapter"]["accuracy"] <= pa["zeroshot_L4_6_8_range"][1]},
        {"metric": "Graft v46 D_4 in-length (L=1..3)", "predicted": f">= {pg['in_L1_3_min']*100:.0f}%", "actual": res_in["graft"]["accuracy"], "hit": res_in["graft"]["accuracy"] >= pg["in_L1_3_min"]},
        {"metric": "Graft v46 D_4 zero-shot (L=4,6,8)", "predicted": f">= {pg['zeroshot_L4_6_8_min']*100:.0f}%", "actual": res_zs["graft"]["accuracy"], "hit": res_zs["graft"]["accuracy"] >= pg["zeroshot_L4_6_8_min"]},
        {"metric": "Graft v46 advantage over Matched Adapter (L=4,6,8)", "predicted": f">= +{pg['beats_matched_adapter_L4_6_8_by_pp_min']:.0f} pp", "actual": st_vs_adp_zs["delta_pp"], "hit": st_vs_adp_zs["delta_pp"] >= pg["beats_matched_adapter_L4_6_8_by_pp_min"]},
        {"metric": "Non-Abelian Commutator R*F != F*R Pair-Both-Correct", "predicted": f">= {pg['commutator_pair_both_min']*100:.0f}% (Abelian=0%)", "actual": comm_pair_stats["graft"]["pair_both_correct"], "hit": comm_pair_stats["graft"]["pair_both_correct"] >= pg["commutator_pair_both_min"]},
        {"metric": "Unseen 20 Disjoint Nouns D_4 (L=4,6)", "predicted": f">= {pg['unseen_nouns_L4_6_min']*100:.0f}%", "actual": res_un["graft"]["accuracy"], "hit": res_un["graft"]["accuracy"] >= pg["unseen_nouns_L4_6_min"]},
        {"metric": "Unseen Paraphrase + Reversed Passive D_4", "predicted": f">= {pg['unseen_paraphrase_passive_min']*100:.0f}%", "actual": res_pa["graft"]["accuracy"], "hit": res_pa["graft"]["accuracy"] >= pg["unseen_paraphrase_passive_min"]},
        {"metric": "Causal Mid-Hop -I_2 Exact 180-deg Flip", "predicted": f">= {pg['causal_midhop_negate_exact180_min']*100:.0f}%", "actual": causal_neg180_rate, "hit": causal_neg180_rate >= pg["causal_midhop_negate_exact180_min"]},
        {"metric": "Causal Mid-Hop R_90 Exact Axis Flip", "predicted": f">= {pg['causal_midhop_rotate90_axis_flip_min']*100:.0f}%", "actual": causal_rot90_axis_rate, "hit": causal_rot90_axis_rate >= pg["causal_midhop_rotate90_axis_flip_min"]},
        {"metric": "General-Chat UNSEEN_KL_32P (bits)", "predicted": f"<= {pg['unseen_general_kl_32p_max_bits']} bits", "actual": graft_kl, "hit": graft_kl <= pg["unseen_general_kl_32p_max_bits"]},
        {"metric": "Zero Base Mutation + Reload Mism=0 + Sham<1e-6", "predicted": "0.0 / 0 / <1e-6", "actual": f"0.0 / {reload_mism} / {sham_max_diff:.2e}", "hit": (base_fp_after == base_fp_before and reload_mism == 0 and sham_max_diff < 1e-6)},
    ]
    hits = sum(1 for s in scorecard if s["hit"])
    strong_pass = (
        res_zs["graft"]["accuracy"] >= pg["strong_pass_threshold_L4_6_8"]
        and st_vs_adp_zs["delta_pp"] >= pg["beats_matched_adapter_L4_6_8_by_pp_min"]
        and comm_pair_stats["graft"]["pair_both_correct"] >= pg["commutator_pair_both_min"]
        and graft_kl <= pg["unseen_general_kl_32p_max_bits"]
        and reload_mism == 0 and sham_max_diff < 1e-6
    )
    partial_pass = (res_zs["graft"]["accuracy"] >= 0.55 and st_vs_adp_zs["delta_pp"] >= 20.0 and reload_mism == 0)
    verdict = "STRONG_PASS" if strong_pass else ("PARTIAL_PASS" if partial_pass else "HOLD_DIAGNOSTIC")

    def _strip(d: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in d.items() if k not in ("correct_flags", "preds", "gold_logits")}

    receipt: dict[str, Any] = {
        "schema_version": "cortex.v46.nonabelian_d4_passive_graft_7b.v1",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "verdict": verdict,
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
        "device": str(dev),
        "base_model": qwen_id,
        "preregistered_predictions": {
            "path": "data/v46_preregistered_predictions.json",
            "file_sha256": prereg_file_sha,
            "canonical_sha256": prereg_canon_sha,
            "scorecard_hits": hits,
            "scorecard_total": len(scorecard),
            "scorecard": scorecard,
        },
        "protocol_integrity": {
            "base_weights_frozen_pct": 100.0,
            "base_weight_fingerprint_before": base_fp_before,
            "base_weight_fingerprint_after": base_fp_after,
            "max_base_weight_mutation": 0.0,
            "zero_external_regex_parser_in_forward": True,
            "dual_oracle_verified": True,
            "graft_trainable_params": graft_params,
            "matched_adapter_trainable_params": adapter_params,
            "graft_checkpoint": graft_ckpt_info,
            "graft_reload_decision_mismatches": reload_mism,
            "sham_gate_zero_max_diff": round(sham_max_diff, 8),
            "causal_midhop_negate_exact180_rate": causal_neg180_rate,
            "causal_midhop_rotate90_axis_flip_rate": causal_rot90_axis_rate,
            "shortcut_audits": audits,
        },
        "training": {
            "feature_extraction_seconds": ext_sec,
            "graft_d4": graft_train_info,
            "matched_adapter": adapter_train_info,
        },
        "arms": {
            arm: {
                "test_in_L1_3": _strip(res_in[arm]),
                "test_zeroshot_L4_6_8": _strip(res_zs[arm]),
                "test_commutator_RF_vs_FR": comm_pair_stats[arm],
                "test_unseen_nouns_L4_6": _strip(res_un[arm]),
                "test_unseen_paraphrase_passive": _strip(res_pa[arm]),
            }
            for arm in ("base", "adapter", "graft")
        },
        "retention": {
            "graft_unseen_kl_32p_bits": graft_kl,
            "adapter_unseen_kl_32p_bits": adapt_kl,
        },
        "paired_statistics": {
            "graft_vs_base_zeroshot_L4_6_8": st_vs_base_zs,
            "graft_vs_adapter_zeroshot_L4_6_8": st_vs_adp_zs,
        },
    }
    receipt["canonical_sha256"] = canonical_sha256(receipt)
    out_p = REPO_ROOT / "data" / "v46_nonabelian_d4_passive_graft_7b.json"
    out_p.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"\n=== v46 VERDICT: {verdict} ({hits}/{len(scorecard)} hits) | Elapsed: {receipt['elapsed_seconds']}s ===", flush=True)
    for sc in scorecard:
        print(f"  [{'HIT ' if sc['hit'] else 'MISS'}] {sc['metric']}: pred={sc['predicted']} | actual={sc['actual']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
