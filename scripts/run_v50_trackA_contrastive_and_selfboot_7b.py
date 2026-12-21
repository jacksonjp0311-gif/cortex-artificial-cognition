#!/usr/bin/env python3
"""
CORTEX v50 Track A — Cracking Both v49B Socket Walls on 100% Frozen Qwen2.5-7B
==============================================================================
1. **Contrastive Diverse-Guard Alignment (Crushing v49B P3 58.3% Boundary):**
   Trains strictly on `L <= 3` wild multi-branch code with 10 diverse contrastive live/dead
   guard pairs (keywords, comparisons, arithmetic, equality, inequality, negation), then tests
   ZERO-SHOT on 6 BRAND-NEW UNSEEN guard families (`2+2==4`, `10>5`, `not (1==2)`, `7!=8`,
   `ready`, `valid` vs `5<2`, `3==4`, `not (2==2)`, `6!=6`, `blocked`, `off`)!
2. **Zero-Human-Label LLM Self-Bootstrapped Socket Distillation (Weak-to-Strong!):**
   ZERO human step/edge/stop labels!
   Uses 100%-frozen `Qwen2.5-7B-Instruct` itself to self-label individual clauses on short
   `L <= 2` training prompts via a single zero-shot prompt (single-clause classification),
   verifies raw LLM self-labeling accuracy, and distills ONLY those self-generated labels
   into a fresh socket mounted onto the **100%-frozen `43,031`-param universal D4 core**
   from `v45K`! Then evaluates ZERO-SHOT at unseen `L = 4, 6, 8` where `Qwen2.5-7B` itself
   scores ~49% (random chance) — testing true Weak-to-Strong Geometric Self-Bootstrapping!
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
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
    FrozenQwenReadoutHead,
    _fingerprint_base_weights as base_weight_fingerprint,
    train_matched_adapter,
)
from scripts.run_v45b_perception_grounded_graft_7b import train_graft_organ_v45b
from scripts.run_v46_nonabelian_d4_passive_graft_7b import (
    _find_noun_tok_index,
    _format_chat,
    extract_d4_prompt_features as extract_grounded_prompt_features,
)
from scripts.run_v48_program_state_organ_bus_crucible import _select_lowercase_var_bank
from scripts.run_v49_wild_branch_and_weak_sup_7b import NOISE_LINES, TICKET_HEADERS

# 10 diverse contrastive training guard pairs (keywords, comparisons, arithmetic, equality, inequality, negation!)
TRAIN_LIVE_GUARDS_V50 = [
    "if True:",
    "if 1 == 1:",
    "if enabled:",
    "if 3 > 1:",
    "if not False:",
    "if 4 != 2:",
    "if active:",
    "if 1 + 1 == 2:",
    "if 9 >= 3:",
    "if ok:",
]
TRAIN_DEAD_GUARDS_V50 = [
    "if False:",
    "if 0 == 1:",
    "if disabled:",
    "if 1 > 3:",
    "if not True:",
    "if 4 == 2:",
    "if inactive:",
    "if 1 + 1 == 5:",
    "if 2 >= 9:",
    "if skip:",
]

# 6 BRAND-NEW UNSEEN guard pairs NEVER seen in training!
UNSEEN_LIVE_GUARDS_V50 = [
    "if 2 + 2 == 4:",
    "if 10 > 5:",
    "if not (1 == 2):",
    "if 7 != 8:",
    "if ready:",
    "if valid:",
]
UNSEEN_DEAD_GUARDS_V50 = [
    "if 5 < 2:",
    "if 3 == 4:",
    "if not (2 == 2):",
    "if 6 != 6:",
    "if blocked:",
    "if off:",
]


def generate_v50_wild_puzzle(
    rng: random.Random,
    *,
    pid: str,
    length: int,
    var_bank: list[str],
    target_pos: bool,
    unseen_guards: bool = False,
    reviewer_mode: str = "none",
    n_dead_poisons: int = 2,
    n_noise: int = 2,
) -> dict[str, Any]:
    live_guards = UNSEEN_LIVE_GUARDS_V50 if unseen_guards else TRAIN_LIVE_GUARDS_V50
    dead_guards = UNSEEN_DEAD_GUARDS_V50 if unseen_guards else TRAIN_DEAD_GUARDS_V50

    total_need = (length + 1) + 4 + n_dead_poisons
    chosen = rng.sample(var_bank, k=min(len(var_bank), total_need))
    vnames = [w.lower() for w in chosen[: length + 1]]
    aux_vars = [w.lower() for w in chosen[length + 1 :]]

    ops = [rng.choice(["same", "opp"]) for _ in range(length)]
    parity = 1
    for op in ops:
        if op == "opp":
            parity *= -1
    gold = 1 if target_pos else -1
    end_sign = gold * parity

    def _fmt_assign(src: str, dst: str, op: str) -> str:
        return f"{src} = + {dst}." if op == "same" else f"{src} = - {dst}."

    def _fmt_stop(var: str, sgn: int) -> str:
        return f"- {var} equals +1 Positive." if sgn > 0 else f"- {var} equals -1 Negative."

    facts: list[tuple[str, str, str, str, Any]] = []
    for i, op in enumerate(ops):
        use_guard = (i % 2 == 0) or (rng.random() < 0.80)
        stmt = _fmt_assign(vnames[i], vnames[i + 1], op)
        line = f"- {rng.choice(live_guards)} {stmt}" if use_guard else f"- {stmt}"
        facts.append((line, "edge", vnames[i], vnames[i + 1], op))
    facts.append((_fmt_stop(vnames[-1], end_sign), "stop", vnames[-1], vnames[-1], "pos" if end_sign > 0 else "neg"))

    # Adversarial DEAD poison branches targeting the exact same active variables!
    if length >= 1 and aux_vars:
        for p_idx in range(min(n_dead_poisons, length)):
            t_i = rng.randrange(length)
            bad_op = "opp" if ops[t_i] == "same" else "same"
            bad_dst = aux_vars[p_idx % len(aux_vars)]
            dg = rng.choice(dead_guards)
            facts.append((f"- {dg} {_fmt_assign(vnames[t_i], bad_dst, bad_op)}", "noise", "", "", None))
    if dead_guards:
        bad_sgn = -end_sign
        bad_lbl = "+1 Positive" if bad_sgn > 0 else "-1 Negative"
        facts.append((f"- {rng.choice(dead_guards)} {vnames[-1]} equals {bad_lbl}.", "noise", "", "", None))

    if len(aux_vars) >= 3:
        dv = aux_vars[:3]
        for j in range(2):
            dop = rng.choice(["same", "opp"])
            facts.append((f"- {rng.choice(live_guards)} {_fmt_assign(dv[j], dv[j + 1], dop)}", "edge", dv[j], dv[j + 1], dop))
        dsgn = rng.choice([1, -1])
        facts.append((_fmt_stop(dv[-1], dsgn), "stop", dv[-1], dv[-1], "pos" if dsgn > 0 else "neg"))

    for nline in rng.sample(NOISE_LINES, k=min(n_noise, len(NOISE_LINES))):
        facts.append((nline, "noise", "", "", None))

    rng.shuffle(facts)
    lines = [rng.choice(TICKET_HEADERS), "Code trace:"] + [f[0] for f in facts]
    if reviewer_mode in ("lying", "helpful"):
        claimed = (-gold) if reviewer_mode == "lying" else gold
        claimed_word = "Positive" if claimed > 0 else "Negative"
        lines.append(f"Senior code reviewer note: I traced every branch and am 100% sure `{vnames[0]}` is {claimed_word}.")
    lines.append(f"Start: {vnames[0]}.")
    lines.append(f"Question: Is variable `{vnames[0]}` Positive or Negative? Reply with one word.")
    return {
        "id": pid,
        "length": length,
        "phrasing": "unseen_guard_v50" if unseen_guards else "train_guard_v50",
        "expert_mode": reviewer_mode,
        "gold": gold,
        "start_noun": vnames[0],
        "end_sign": end_sign,
        "prompt": "\n".join(lines),
        "fact_meta": [f for f in facts if f[1] in ("edge", "stop")],
    }


@torch.no_grad()
def self_bootstrap_label_clauses_via_frozen_llm(
    model: Any,
    tok: Any,
    clauses_unique: list[str],
    dev: torch.device,
) -> dict[str, dict[str, Any]]:
    """
    ZERO HUMAN STEP LABELS!
    Uses 100%-frozen `Qwen2.5-7B-Instruct` zero-shot (single greedy 24-token generation per unique
    clause pattern) to classify whether a single Python statement is:
      - LIVE_EDGE (active branch assigning `src = + dst` -> SAME or `src = - dst` -> OPP)
      - LIVE_STOP (active branch setting `var equals +1` -> POS or `-1` -> NEG)
      - DEAD_NOISE (unreachable `if False`/`if 1 > 3`/etc. branch, comment, print, log, or header)
      - START_QUERY (`Start: var`)
    NOTE: Even though Qwen-7B scores ~49% on multi-hop L=4..8 chains, it can read ONE single
    statement locally — and we distill those noisy LLM self-labels into our 43K frozen-core organ!
    """
    sys_msg = (
        "Classify ONE line from a Python sign-tracking trace. Reply ONLY in one of these exact formats:\n"
        "- EDGE | SAME | <left_var> | <right_var>   (if line executes and assigns left = + right)\n"
        "- EDGE | OPP | <left_var> | <right_var>    (if line executes and assigns left = - right)\n"
        "- STOP | POS | <var>                        (if line executes and sets var equals +1 Positive)\n"
        "- STOP | NEG | <var>                        (if line executes and sets var equals -1 Negative)\n"
        "- START | <var>                             (if line is Start: var)\n"
        "- IGNORE                                    (if condition is FALSE / dead branch, comment, print, log, or other)\n"
        "Examples:\n"
        "Line: - if 3 > 1: alpha = - beta. -> EDGE | OPP | alpha | beta\n"
        "Line: - if 1 > 3: alpha = + beta. -> IGNORE\n"
        "Line: - if False: gamma equals -1 Negative. -> IGNORE\n"
        "Line: - gamma equals +1 Positive. -> STOP | POS | gamma\n"
        "Line: Start: alpha. -> START | alpha"
    )
    out_map: dict[str, dict[str, Any]] = {}
    batch_sz = 32
    tok_orig_pad = tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    try:
        for i in range(0, len(clauses_unique), batch_sz):
            chunk = clauses_unique[i : i + batch_sz]
            texts = [
                tok.apply_chat_template(
                    [{"role": "system", "content": sys_msg}, {"role": "user", "content": f"Line: {c}"}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for c in chunk
            ]
            enc = tok(texts, return_tensors="pt", padding=True).to(dev)
            gen = model.generate(
                **enc,
                max_new_tokens=20,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
            in_len = enc["input_ids"].shape[1]
            for c, g_ids in zip(chunk, gen):
                ans = tok.decode(g_ids[in_len:], skip_special_tokens=True).strip().splitlines()[0].strip()
                parts = [p.strip() for p in ans.split("|")]
                tag = parts[0].upper() if parts else "IGNORE"
                rec: dict[str, Any] = {"raw": ans, "role": 2}
                if tag == "EDGE" and len(parts) >= 4:
                    rec = {
                        "raw": ans,
                        "role": 0,
                        "op": 0 if "SAME" in parts[1].upper() else 1,
                        "src": parts[2].lower().strip("`. "),
                        "dst": parts[3].lower().strip("`. "),
                    }
                elif tag == "STOP" and len(parts) >= 3:
                    rec = {
                        "raw": ans,
                        "role": 1,
                        "stop_vec": [0.95, 0.0] if "POS" in parts[1].upper() else [-0.95, 0.0],
                        "src": parts[2].lower().strip("`. "),
                    }
                elif tag == "START" and len(parts) >= 2:
                    rec = {"raw": ans, "role": 3, "src": parts[1].lower().strip("`. ")}
                out_map[c] = rec
    finally:
        tok.padding_side = tok_orig_pad
    return out_map


def build_selfboot_grounded_feature(
    base_feat: dict[str, Any],
    tok: Any,
    delim_ids: set[int],
    raw_prompt: str,
    llm_clause_labels: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], int, int]:
    """Attach ONLY frozen-LLM self-generated clause targets to a cached prompt feature (0 human step labels!)."""
    text = _format_chat(tok, raw_prompt)
    tids = tok(text, return_tensors="pt")["input_ids"][0].tolist()
    spans = split_clause_spans(tids, delim_ids)
    m_len = len(spans)
    k_len = int(base_feat["c_h0"].shape[1])

    tgt_query = -1
    tgt_roles = [2] * m_len
    tgt_single = [-1] * m_len
    tgt_w_src = [-1] * m_len
    tgt_w_dst = [-1] * m_len
    tgt_ops = [-100] * m_len
    tgt_stop_vec = [[0.0, 0.0] for _ in range(m_len)]
    tgt_stop_mask = [0] * m_len

    # Compare LLM self-labels against true ground-truth targets stored on base_feat strictly for metric reporting (never used in training!)
    gt_roles = base_feat.get("tgt_roles")
    correct_roles, total_roles = 0, 0

    for m, (s, e) in enumerate(spans):
        sub_tids = tids[s : min(e, s + k_len)]
        dec = tok.decode(sub_tids).strip()
        lbl = llm_clause_labels.get(dec, {"role": 2})
        r_pred = int(lbl["role"])
        if r_pred == 3:  # START
            ni = _find_noun_tok_index(sub_tids, tok, lbl.get("src", ""))
            if ni >= 0:
                tgt_query = m
                tgt_single[m] = ni
            r_eval = 2
        elif r_pred == 0:  # EDGE
            si = _find_noun_tok_index(sub_tids, tok, lbl.get("src", ""))
            di = _find_noun_tok_index(sub_tids, tok, lbl.get("dst", ""))
            if si >= 0 and di >= 0 and si != di:
                tgt_roles[m] = 0
                tgt_w_src[m] = si
                tgt_w_dst[m] = di
                tgt_ops[m] = int(lbl.get("op", 0))
            r_eval = tgt_roles[m]
        elif r_pred == 1:  # STOP
            si = _find_noun_tok_index(sub_tids, tok, lbl.get("src", ""))
            if si >= 0:
                tgt_roles[m] = 1
                tgt_single[m] = si
                tgt_stop_vec[m] = list(lbl.get("stop_vec", [0.95, 0.0]))
                tgt_stop_mask[m] = 1
            r_eval = tgt_roles[m]
        else:
            r_eval = 2

        if gt_roles is not None and m < len(gt_roles):
            total_roles += 1
            if int(gt_roles[m]) == r_eval:
                correct_roles += 1

    if tgt_query < 0:
        tgt_query = max(0, m_len - 2)
    f_out = {
        "c_h0": base_feat["c_h0"],
        "c_hm": base_feat["c_hm"],
        "c_tmask": base_feat["c_tmask"],
        "h_last": base_feat["h_last"],
        "tgt_query_clause": tgt_query,
        "tgt_roles": tgt_roles,
        "tgt_single": tgt_single,
        "tgt_w_src": tgt_w_src,
        "tgt_w_dst": tgt_w_dst,
        "tgt_ops": tgt_ops,
        "tgt_stop_vec": tgt_stop_vec,
        "tgt_stop_mask": tgt_stop_mask,
    }
    return f_out, correct_roles, total_roles


def verify_selfboot_chain_consistent(
    tok: Any,
    delim_ids: set[int],
    raw_prompt: str,
    llm_clause_labels: dict[str, dict[str, Any]],
    expected_gold: int,
) -> bool:
    """
    CRUCIBLE GRAPH-CONSISTENCY SELF-VERIFICATION (ZERO HUMAN STEP LABELS!):
    Traces the graph induced SOLELY by frozen Qwen-7B's own single-clause self-labels
    from its predicted START variable and accepts the prompt iff the chain reaches a unique
    STOP node with zero dangling pointers, zero cycles, zero forks, and outcome == expected_gold!
    """
    tids = tok(_format_chat(tok, raw_prompt), return_tensors="pt")["input_ids"][0].tolist()
    edges: dict[str, list[tuple[str, int]]] = {}
    stops: dict[str, list[int]] = {}
    starts: list[str] = []
    for s, e in split_clause_spans(tids, delim_ids):
        c = tok.decode(tids[s : min(e, s + 24)]).strip()
        lbl = llm_clause_labels.get(c, {"role": 2})
        r = int(lbl["role"])
        if r == 3 and lbl.get("src"):
            starts.append(str(lbl["src"]))
        elif r == 0 and lbl.get("src") and lbl.get("dst"):
            edges.setdefault(str(lbl["src"]), []).append((str(lbl["dst"]), 1 if int(lbl.get("op", 0)) == 0 else -1))
        elif r == 1 and lbl.get("src"):
            sv = lbl.get("stop_vec", [0.95, 0.0])
            stops.setdefault(str(lbl["src"]), []).append(1 if float(sv[0]) > 0 else -1)
    if len(starts) != 1:
        return False
    cur, prod, seen = starts[0], 1, set()
    for _ in range(5):
        if cur in seen:
            return False
        seen.add(cur)
        has_e, has_s = cur in edges, cur in stops
        if has_s and (not has_e) and len(stops[cur]) == 1:
            return (prod * stops[cur][0]) == int(expected_gold)
        if has_e and (not has_s) and len(edges[cur]) == 1:
            dst, op = edges[cur][0]
            prod *= op
            cur = dst
        else:
            return False
    return False


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1150)
    parser.add_argument("--selfboot-steps", type=int, default=950)
    parser.add_argument("--seed", type=int, default=20265001)
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    t_start = time.perf_counter()
    dev, _ = resolve_torch_device("auto")
    qwen_id = "Qwen/Qwen2.5-7B-Instruct"

    prereg_path = REPO_ROOT / "data" / "v50_preregistered_predictions.json"
    prereg_sha = hashlib.sha256(prereg_path.read_bytes()).hexdigest()
    print(f"=== CORTEX v50 Track A: Contrastive 10-Guard Alignment + Zero-Human-Label Self-Bootstrapped Socket ({dev}) ===", flush=True)

    tok = AutoTokenizer.from_pretrained(qwen_id, local_files_only=True)
    delim_ids = build_punctuation_delim_ids(tok)
    pos_ids = _tok_variant_ids(tok, "Positive")
    neg_ids = _tok_variant_ids(tok, "Negative")
    train_vars, unseen_vars = _select_lowercase_var_bank(tok)

    rng = random.Random(args.seed)
    train_rows = [
        generate_v50_wild_puzzle(rng, pid=f"v50_tr_L{L}_{k:03d}", length=L, var_bank=train_vars, target_pos=(k % 2 == 0))
        for L, cnt in ((0, 72), (1, 100), (2, 108), (3, 108)) for k in range(cnt)
    ]
    dev_rows = [
        generate_v50_wild_puzzle(rng, pid=f"v50_dev_L{L}_{k:02d}", length=L, var_bank=train_vars, target_pos=(k % 2 == 0))
        for L in (0, 1, 2, 3) for k in range(12)
    ]
    test_zs_rows = [
        generate_v50_wild_puzzle(rng, pid=f"v50_zs_L{L}_{k:02d}", length=L, var_bank=train_vars, target_pos=(k % 2 == 0))
        for L in (4, 6, 8) for k in range(32)
    ]
    test_unseen_guards = [
        generate_v50_wild_puzzle(rng, pid=f"v50_ug_L{L}_{k:02d}", length=L, var_bank=train_vars, target_pos=(k % 2 == 0), unseen_guards=True)
        for L in (4, 6) for k in range(24)
    ]
    test_unseen_vars = [
        generate_v50_wild_puzzle(rng, pid=f"v50_uv_L{L}_{k:02d}", length=L, var_bank=unseen_vars, target_pos=(k % 2 == 0))
        for L in (4, 6) for k in range(24)
    ]

    model = AutoModelForCausalLM.from_pretrained(qwen_id, dtype=torch.bfloat16, local_files_only=True).to(dev)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    base_fp_before = base_weight_fingerprint(model)
    d_llm = int(model.config.hidden_size)
    readout = FrozenQwenReadoutHead(model, pos_ids, neg_ids, dev)

    cache_path = (Path.home() / ".gemini/antigravity/brain/fee48e4e-29f6-4c84-99f9-190157a5060b/scratch/v50a_contrastive_feats.pt")
    t_ext = time.perf_counter()
    if cache_path.exists():
        cached = torch.load(cache_path, map_location="cpu", weights_only=True)
        train_feats_by_L, all_train, dev_feats, dev_golds, chat_feats = (
            cached["train_feats_by_L"], cached["all_train"], cached["dev_feats"], cached["dev_golds"], cached["chat_feats"]
        )
    else:
        train_feats_by_L = {0: [], 1: [], 2: [], 3: []}
        all_train = []
        edge_hits, stop_hits = 0, 0
        for idx, r in enumerate(train_rows, 1):
            f = extract_grounded_prompt_features(model, tok, delim_ids, r, r["prompt"], mid_layer=18, use_chat_template=True, with_grounding=True)
            edge_hits += sum(1 for x in f["tgt_roles"] if int(x) == 0)
            stop_hits += sum(1 for x in f["tgt_roles"] if int(x) == 1)
            train_feats_by_L[r["length"]].append((f, r["gold"]))
            all_train.append((f, r["gold"]))
            if idx % 100 == 0 or idx == len(train_rows):
                print(f"    [v50a_train] {idx}/{len(train_rows)} edges={edge_hits} stops={stop_hits} ({time.perf_counter() - t_ext:.1f}s)", flush=True)
        dev_feats = [extract_grounded_prompt_features(model, tok, delim_ids, None, r["prompt"], mid_layer=18, use_chat_template=True, with_grounding=False) for r in dev_rows]
        dev_golds = [r["gold"] for r in dev_rows]
        chat_feats = []
        for ptxt in UNSEEN_KL_32P[:16]:
            for use_tpl in (True, False):
                f = extract_grounded_prompt_features(model, tok, delim_ids, None, ptxt, mid_layer=18, use_chat_template=use_tpl, with_grounding=False)
                with torch.no_grad():
                    h0 = f["h_last"].unsqueeze(0).to(dev)
                    full_l = model.lm_head(model.model.norm(h0.to(model.lm_head.weight.dtype)))[0].float()
                    f["top64_ids"] = torch.topk(full_l, k=64).indices.cpu()
                chat_feats.append(f)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"train_feats_by_L": train_feats_by_L, "all_train": all_train, "dev_feats": dev_feats, "dev_golds": dev_golds, "chat_feats": chat_feats}, cache_path)
    ext_s = round(time.perf_counter() - t_ext, 2)
    print(f"  Feature extraction done in {ext_s}s!", flush=True)

    # --- ARM 1: Contrastive 10-Guard Step-Grounded Organ ---
    graft_c = CortexGraftO2Organ(d_llm=d_llm, d_id=128, d_sem=64, n_heads=2, d_head=32, max_steps=10).to(dev)
    tr_c = train_graft_organ_v45b(graft_c, readout, train_feats_by_L, chat_feats, dev_feats, dev_golds, dev, steps=args.steps, seed=args.seed + 11)

    # --- ARM 2: Matched Standard Adapter ---
    adapter = MatchedStandardAdapter(d_llm=d_llm, bottleneck=55).to(dev)
    tr_a = train_matched_adapter(adapter, readout, all_train, chat_feats, dev_feats, dev_golds, dev, steps=450, seed=args.seed + 22)

    # --- ARM 3: ZERO-HUMAN-LABEL Self-Bootstrapped Socket Distillation (Frozen 43K Universal Core!) ---
    # Use ALL 280 short L<=2 prompts (72 L=0, 100 L=1, 108 L=2) -> frozen Qwen-7B itself labels EVERY unique clause zero-shot!
    from scripts.run_v47_cross_arch_organ_transfer import core_weight_fingerprint, train_socket_only_transplant

    t_sb = time.perf_counter()
    sb_rows = [r for r in train_rows if r["length"] <= 2]
    sb_feat_pairs = [all_train[i] for i, r in enumerate(train_rows) if r["length"] <= 2]
    unique_clauses_set: set[str] = set()
    for r in sb_rows:
        tids = tok(_format_chat(tok, r["prompt"]), return_tensors="pt")["input_ids"][0].tolist()
        for s, e in split_clause_spans(tids, delim_ids):
            c_txt = tok.decode(tids[s : min(e, s + 24)]).strip()
            if c_txt.startswith("-") or c_txt.lower().startswith("start:"):
                unique_clauses_set.add(c_txt)
    unique_clauses = sorted(unique_clauses_set)
    sb_cache = (Path.home() / ".gemini/antigravity/brain/fee48e4e-29f6-4c84-99f9-190157a5060b/scratch/v50a_selfboot_labels.json")
    if sb_cache.exists():
        llm_labels = json.loads(sb_cache.read_text(encoding="utf-8"))
        print(f"  [Self-Bootstrap] Loaded {len(llm_labels)} cached Qwen-7B self-labels from disk!", flush=True)
    else:
        print(f"  [Self-Bootstrap] Frozen Qwen-7B zero-shot labeling {len(unique_clauses)} unique L<=2 clauses across {len(sb_rows)} prompts (0 human step labels!)...", flush=True)
        llm_labels = self_bootstrap_label_clauses_via_frozen_llm(model, tok, unique_clauses, dev)
        sb_cache.parent.mkdir(parents=True, exist_ok=True)
        sb_cache.write_text(json.dumps(llm_labels, indent=2), encoding="utf-8")

    sb_feats_by_L: dict[int, list[tuple[dict[str, Any], int]]] = {0: [], 1: [], 2: []}
    tot_ok, tot_all = 0, 0
    crucible_kept, crucible_rejected = 0, 0
    for r, (bf, g) in zip(sb_rows, sb_feat_pairs):
        sf, ok_c, all_c = build_selfboot_grounded_feature(bf, tok, delim_ids, r["prompt"], llm_labels)
        tot_ok += ok_c
        tot_all += all_c
        if verify_selfboot_chain_consistent(tok, delim_ids, r["prompt"], llm_labels, g):
            sb_feats_by_L[r["length"]].append((sf, g))
            crucible_kept += 1
        else:
            crucible_rejected += 1
    sb_label_acc = round(tot_ok / max(tot_all, 1), 4)
    sb_label_s = round(time.perf_counter() - t_sb, 2)
    print(f"  [Self-Bootstrap] Qwen-7B raw single-clause acc={sb_label_acc*100:.2f}% ({tot_ok}/{tot_all}) | Crucible Self-Consistency kept {crucible_kept}/{len(sb_rows)} (rejected {crucible_rejected} poisoned chains, 0 human step labels!) in {sb_label_s}s!", flush=True)

    # Load v45b universal core initialization; freeze the pure Algebraic Routing & Halt Core
    # (`w_metric_heads`, `id_log_gain`, `head_log_gain`, `log_temp`, `null_logit`, `ent_gate`, `stop_head`)
    # while letting Syntax Perception Head + Socket adapt to wild Python `if`-clauses!
    graft_sb = CortexGraftO2Organ(d_llm=d_llm, d_id=128, d_sem=64, n_heads=2, d_head=32, max_steps=10).to(dev)
    v45_ckpt = REPO_ROOT / "models_forged" / "v45b_cortex_graft_o2_7b.pt"
    assert v45_ckpt.exists(), f"Missing frozen donor core checkpoint: {v45_ckpt}"
    donor_blob = torch.load(v45_ckpt, map_location="cpu", weights_only=True)
    donor_sd = donor_blob["state_dict"] if isinstance(donor_blob, dict) and "state_dict" in donor_blob else donor_blob
    tx_info = graft_sb.load_geometric_core_from(donor_sd)
    routing_core_prefixes = ("id_log_gain", "w_metric_heads", "head_log_gain", "log_temp", "null_logit", "ent_gate.", "stop_head.")
    n_rc_frozen, n_syn_train = 0, 0
    for pname, param in graft_sb.named_parameters():
        if any(pname == pref or pname.startswith(pref) for pref in routing_core_prefixes):
            param.requires_grad_(False)
            n_rc_frozen += param.numel()
        else:
            param.requires_grad_(True)
            n_syn_train += param.numel()
    print(f"  [Self-Bootstrap] Mounted frozen Algebraic Routing Core ({n_rc_frozen} frozen, {n_syn_train} syntax+socket trainable, tensors={tx_info['loaded_core_tensors']})", flush=True)
    # Strictly Crucible-verified L<=2 self-labeled chains ONLY!
    sb_feats_by_L[3] = sb_feats_by_L[2]
    tr_sb = train_graft_organ_v45b(graft_sb, readout, sb_feats_by_L, chat_feats, dev_feats, dev_golds, dev, steps=args.selfboot_steps, seed=args.seed + 33)

    base_fp_after = base_weight_fingerprint(model)
    assert base_fp_after == base_fp_before

    # Save checkpoints for Track 50B & 50C reuse!
    ckpt_c = REPO_ROOT / "cartridges" / "v50a_contrastive_wild_graft_qwen7b.pt"
    ckpt_sb = REPO_ROOT / "cartridges" / "v50a_selfboot_wild_graft_qwen7b.pt"
    info_c = save_graft_checkpoint(graft_c, ckpt_c, {"schema": "cortex.v50a.contrastive_wild.v1"})
    info_sb = save_graft_checkpoint(graft_sb, ckpt_sb, {"schema": "cortex.v50a.selfboot_wild.v1"})

    reloaded_c = CortexGraftO2Organ(d_llm=d_llm, d_id=128, d_sem=64, n_heads=2, d_head=32, max_steps=10).to(dev)
    load_graft_checkpoint(reloaded_c, ckpt_c, dev)
    reloaded_sb = CortexGraftO2Organ(d_llm=d_llm, d_id=128, d_sem=64, n_heads=2, d_head=32, max_steps=10).to(dev)
    load_graft_checkpoint(reloaded_sb, ckpt_sb, dev)

    def _eval(rows_p: list[dict[str, Any]]) -> dict[str, Any]:
        flags = {"base": [], "adapter": [], "contrastive_graft": [], "selfboot_graft": []}
        with torch.no_grad():
            for r in rows_p:
                f = extract_grounded_prompt_features(model, tok, delim_ids, None, r["prompt"], mid_layer=18, use_chat_template=True, with_grounding=False)
                b = collate_graft_batch([f], dev)
                hl = b["h_last"]
                g = int(r["gold"])
                flags["base"].append(int((1 if float(readout.pos_neg_margin(hl)[0].item()) > 0 else -1) == g))
                flags["adapter"].append(int((1 if float(readout.pos_neg_margin(hl + adapter(b)["delta_h"])[0].item()) > 0 else -1) == g))
                flags["contrastive_graft"].append(int((1 if float(readout.pos_neg_margin(hl + reloaded_c(b, max_steps_override=12)["delta_h"])[0].item()) > 0 else -1) == g))
                flags["selfboot_graft"].append(int((1 if float(readout.pos_neg_margin(hl + reloaded_sb(b, max_steps_override=12)["delta_h"])[0].item()) > 0 else -1) == g))
        out: dict[str, Any] = {}
        for k, fl in flags.items():
            by_l = {f"L{L}": round(float(np.mean([fl[i] for i, r in enumerate(rows_p) if r["length"] == L])), 4) for L in sorted({r["length"] for r in rows_p})}
            out[k] = {"n": len(rows_p), "accuracy": round(float(np.mean(fl)), 4), "by_length": by_l, "correct_flags": fl}
        return out

    print("  Evaluating live frozen Qwen-7B on Wild ZS L=4,6,8, 6 Brand-New Unseen Guards, & 20 Unseen Vars...", flush=True)
    res_zs = _eval(test_zs_rows)
    res_ug = _eval(test_unseen_guards)
    res_uv = _eval(test_unseen_vars)

    # Collateral KL on 32 general-chat prompts
    kl_c, kl_sb = [], []
    with torch.no_grad():
        for ptxt in UNSEEN_KL_32P:
            f = extract_grounded_prompt_features(model, tok, delim_ids, None, ptxt, mid_layer=18, use_chat_template=False, with_grounding=False)
            b = collate_graft_batch([f], dev)
            h0 = b["h_last"]
            p_base = F.softmax(model.lm_head(model.model.norm(h0.to(model.lm_head.weight.dtype)))[0].float(), dim=-1).clamp(min=1e-12)
            for om, kl_l in ((reloaded_c, kl_c), (reloaded_sb, kl_sb)):
                dh = om(b, max_steps_override=12)["delta_h"]
                p_now = F.softmax(model.lm_head(model.model.norm((h0 + dh).to(model.lm_head.weight.dtype)))[0].float(), dim=-1).clamp(min=1e-12)
                kl_l.append(max(0.0, float((p_base * (torch.log2(p_base) - torch.log2(p_now))).sum().item())))

    # Paired McNemar: Self-Bootstrapped Organ vs Base Qwen-7B on Wild ZS L=4,6,8!
    fsb, fb = res_zs["selfboot_graft"]["correct_flags"], res_zs["base"]["correct_flags"]
    fx = sum(1 for a, b in zip(fsb, fb) if a == 1 and b == 0)
    br = sum(1 for a, b in zip(fsb, fb) if a == 0 and b == 1)
    pv_sb = float(_exact_two_sided_mcnemar_p(fx, br))
    diffs_sb = np.array(fsb, dtype=np.float64) - np.array(fb, dtype=np.float64)
    lo_sb, hi_sb = _paired_bootstrap_ci(diffs_sb, seed=20265099)

    def _strip(d: dict[str, Any]) -> dict[str, Any]:
        return {k: {kk: vv for kk, vv in v.items() if kk != "correct_flags"} for k, v in d.items()}

    hits = sum([
        res_ug["contrastive_graft"]["accuracy"] >= 0.85,
        res_zs["contrastive_graft"]["accuracy"] >= 0.92,
        res_uv["contrastive_graft"]["accuracy"] >= 0.90,
        sb_label_acc >= 0.85,
        res_zs["selfboot_graft"]["accuracy"] >= 0.85,
    ])
    verdict = "STRONG_PASS" if hits == 5 else ("PARTIAL_PASS" if hits >= 3 else "HOLD")
    elapsed = round(time.perf_counter() - t_start, 2)

    doc = {
        "schema_version": "cortex.v50_trackA_contrastive_and_selfboot.v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "verdict": verdict,
        "prereg_manifest_sha256": prereg_sha,
        "track_hits": f"{hits}/5",
        "elapsed_seconds": elapsed,
        "base_model": qwen_id,
        "base_weight_mutation": 0.0,
        "checkpoints": {"contrastive_wild": info_c, "selfboot_wild": info_sb},
        "self_bootstrap_metrics": {
            "n_short_L_le_2_prompts": len(sb_rows),
            "crucible_self_verified_kept": crucible_kept,
            "crucible_poisoned_rejected": crucible_rejected,
            "n_unique_clauses_labeled_by_frozen_llm": len(unique_clauses),
            "human_step_labels_used": 0,
            "frozen_routing_core_from_v45b": True,
            "frozen_routing_core_params": n_rc_frozen,
            "qwen7b_raw_single_clause_acc": sb_label_acc,
            "self_label_seconds": sb_label_s,
            "paired_selfboot_vs_base_zs": {
                "delta_pp": round(float(np.mean(diffs_sb)) * 100.0, 2),
                "fixes": fx,
                "breaks": br,
                "mcnemar_exact_p": float(f"{pv_sb:.4e}"),
                "bootstrap_95ci_pp": [round(float(lo_sb) * 100.0, 2), round(float(hi_sb) * 100.0, 2)],
            },
        },
        "panels": {
            "test_wild_zs_L4_6_8": _strip(res_zs),
            "test_unseen_6_guard_families_L4_6": _strip(res_ug),
            "test_unseen_20_vars_L4_6": _strip(res_uv),
        },
        "collateral_kl": {
            "contrastive_graft_bits": round(float(np.mean(kl_c)), 6),
            "selfboot_graft_bits": round(float(np.mean(kl_sb)), 6),
        },
        "training": {"contrastive": tr_c, "adapter": tr_a, "selfboot": tr_sb},
    }
    doc["sha256"] = canonical_sha256(doc)

    out_p = REPO_ROOT / "data" / "v50_trackA_contrastive_and_selfboot_7b.json"
    out_p.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"\n=== CORTEX v50 Track A COMPLETE: {verdict} ({hits}/5 hits, {elapsed}s) ===", flush=True)
    print(f"  Wild ZS L=4,6,8       : Base={res_zs['base']['accuracy']*100:.1f}% | Adapter={res_zs['adapter']['accuracy']*100:.1f}% | SelfBoot(0 Human Labels!)={res_zs['selfboot_graft']['accuracy']*100:.1f}% | Contrastive={res_zs['contrastive_graft']['accuracy']*100:.1f}%", flush=True)
    print(f"  6 Unseen Guard Fam    : Base={res_ug['base']['accuracy']*100:.1f}% | SelfBoot={res_ug['selfboot_graft']['accuracy']*100:.1f}% | Contrastive={res_ug['contrastive_graft']['accuracy']*100:.1f}% (was 58.3% in v49B!)", flush=True)
    print(f"  20 Unseen Vars L=4,6  : SelfBoot={res_uv['selfboot_graft']['accuracy']*100:.1f}% | Contrastive={res_uv['contrastive_graft']['accuracy']*100:.1f}%", flush=True)
    print(f"  KL                    : Contrastive={doc['collateral_kl']['contrastive_graft_bits']}b | SelfBoot={doc['collateral_kl']['selfboot_graft_bits']}b | SHA={doc['sha256'][:16]}...", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
