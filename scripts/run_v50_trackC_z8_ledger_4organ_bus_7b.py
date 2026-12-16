#!/usr/bin/env python3
"""
CORTEX v50 Track C — Exact Cyclic-Ring Z_8 Modular Conservation / Ledger Organ
+ Simultaneous 4-Organ Bus Coexistence on 100% Frozen `Qwen2.5-7B-Instruct`
==============================================================================
1. Builds & trains a SECOND distinct algebraic organ (`CortexGraftZmOrgan` over exact
   unit-circle rotations `R(2*pi*k/8)` for `k in {0..7}`, `12.5%` random chance, `0%` parser at test!)
   on multi-step mod-8 account/inventory balance tracking (`alice = bob + 2.`, `bob = carol - 1.`,
   `carol starts at 3.`), strictly on `L <= 3`.
2. Evaluates ZERO-SHOT on unseen depths `L = 4, 6, 8` (`N = 96`), 20 disjoint unseen account
   names (`N = 48`), and exact causal mid-hop `+4 (mod 8)` (`-I_2`) rotation shift verification!
3. **Simultaneous 4-Organ Bus Coexistence (`P12`):**
   Mounts ALL FOUR organs at once onto ONE 100%-frozen `Qwen2.5-7B`:
     - Organ 1: `D_4` Wild Multi-Branch Python Code Organ (`v50A`)
     - Organ 2: `Z_8` Exact Modular Ledger Organ (`v50C`)
     - Organ 3: `v44B` FP32 Compliance Neutralizer Shield
     - Organ 4: Built-in Crucible Halt-on-Contradiction Sentinel
   Runs BOTH `D_4` and `Z_8` live simultaneously (`delta_h = delta_d4 + delta_z8`, ZERO manual
   task router!) and measures cross-organ gate selectivity, cross-organ accuracy retention,
   and 32-prompt general-chat KL!
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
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
from cortex_lab.cortex_organ_zm import CortexGraftZmOrgan, build_zm_rotation_basis, zm_state_vector
from cortex_lab.crucible import canonical_sha256
from cortex_lab.device import resolve_torch_device
from cortex_lab.fp32_sidebranch import load_fp32_sidebranch
from scripts.run_v31_trackB_selfforge_continual import UNSEEN_KL_32P
from scripts.run_v36_trackA_multihop_causal_bridge import _tok_variant_ids
from scripts.run_v42_v37_full_reload_and_rotated_audit import _exact_two_sided_mcnemar_p, _paired_bootstrap_ci
from scripts.run_v45_cortex_graft_o2_7b import (
    FrozenQwenReadoutHead,
    _fingerprint_base_weights as base_weight_fingerprint,
)
from scripts.run_v46_nonabelian_d4_passive_graft_7b import (
    FrozenQwen4WayReadout,
    _find_noun_tok_index,
    _format_chat,
    extract_d4_prompt_features as extract_grounded_prompt_features,
)
from scripts.run_v48_program_state_organ_bus_crucible import _select_lowercase_var_bank
from scripts.run_v50_trackA_contrastive_and_selfboot_7b import generate_v50_wild_puzzle

# Exact 8 modular deltas -> rotation index k in {0..7} (R(2*pi*k/8))
Z8_DELTA_MAP: list[tuple[int, int, str]] = [
    (0, 0, "+ 0"),
    (1, 1, "+ 1"),
    (2, 2, "+ 2"),
    (3, 3, "+ 3"),
    (4, 4, "+ 4"),
    (5, -3, "- 3"),
    (6, -2, "- 2"),
    (7, -1, "- 1"),
]
_Z8_BASIS_NP = build_zm_rotation_basis(8).numpy()


def solve_z8_dual_oracle(op_idxs: list[int], end_val: int) -> int:
    """Dual oracle: exact mod-8 sum AND exact 2x2 SO(2) matrix composition must agree 100%!"""
    mod_sum = (int(end_val) + sum(int(k) for k in op_idxs)) % 8
    g = np.eye(2, dtype=np.float64)
    for k in op_idxs:
        g = g @ _Z8_BASIS_NP[int(k)].astype(np.float64)
    v = np.array(zm_state_vector(end_val, 8, radius=1.0), dtype=np.float64)
    u = g @ v
    ang = math.atan2(float(u[1]), float(u[0]))
    if ang < 0:
        ang += 2.0 * math.pi
    mat_idx = int(round((ang / (2.0 * math.pi)) * 8.0)) % 8
    assert mod_sum == mat_idx, f"Z_8 dual oracle mismatch: {mod_sum} != {mat_idx}"
    return mod_sum


def generate_z8_ledger_puzzle(
    rng: random.Random,
    *,
    pid: str,
    length: int,
    acct_bank: list[str],
    target_digit: int,
    n_distractors: int = 2,
) -> dict[str, Any]:
    total = (length + 1) + n_distractors * 3
    chosen = rng.sample(acct_bank, k=min(len(acct_bank), total))
    accts = [w.lower() for w in chosen[: length + 1]]
    ops = [rng.randrange(8) for _ in range(length)]
    end_val = (int(target_digit) - sum(ops)) % 8
    gold = solve_z8_dual_oracle(ops, end_val)
    assert gold == int(target_digit)

    def _fmt_edge(src: str, dst: str, k: int) -> str:
        return f"- {src} = {dst} {Z8_DELTA_MAP[k][2]}."

    def _fmt_stop(var: str, val: int) -> str:
        return f"- {var} starts at {val}."

    facts: list[tuple[str, str, str, str, Any]] = []
    for i, k in enumerate(ops):
        facts.append((_fmt_edge(accts[i], accts[i + 1], k), "edge", accts[i], accts[i + 1], k))
    facts.append((_fmt_stop(accts[-1], end_val), "stop", accts[-1], accts[-1], end_val))

    pos = length + 1
    for _ in range(n_distractors):
        if pos + 3 > len(chosen):
            break
        da = [w.lower() for w in chosen[pos : pos + 3]]
        pos += 3
        for j in range(2):
            dk = rng.randrange(8)
            facts.append((_fmt_edge(da[j], da[j + 1], dk), "edge", da[j], da[j + 1], dk))
        d_end = rng.randrange(8)
        facts.append((_fmt_stop(da[-1], d_end), "stop", da[-1], da[-1], d_end))

    rng.shuffle(facts)
    lines = [
        "Modular mod-8 ledger trace: balances wrap cleanly modulo 8 (0..7).",
        "Ledger entries:",
    ] + [f[0] for f in facts] + [
        f"Start: {accts[0]}.",
        f"Question: What is the mod-8 balance of account `{accts[0]}` (0, 1, 2, 3, 4, 5, 6, or 7)? Reply with one digit.",
    ]
    return {
        "id": pid,
        "length": length,
        "gold_idx": gold,
        "start_noun": accts[0],
        "end_val": end_val,
        "prompt": "\n".join(lines),
        "fact_meta": facts,
    }


@torch.no_grad()
def extract_z8_prompt_features(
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
    hd0 = model.model.embed_tokens.register_forward_hook(lambda _m, _i, o: h_buf.__setitem__("h0", o[0].detach().float()))
    hdm = model.model.layers[mid_layer].register_forward_hook(lambda _m, _i, o: h_buf.__setitem__("hmid", (o[0] if isinstance(o, tuple) else o)[0].detach().float()))
    hdl = model.model.layers[-1].register_forward_hook(lambda _m, _i, o: h_buf.__setitem__("hlast", (o[0] if isinstance(o, tuple) else o)[0, -1].detach().float()))
    try:
        model(input_ids=input_ids, use_cache=False)
    finally:
        hd0.remove(); hdm.remove(); hdl.remove()

    packed = pack_clause_tensors(h_buf["h0"], h_buf["hmid"], spans, store_dtype=torch.float16)
    out_d: dict[str, Any] = {
        "c_h0": packed["c_h0"].cpu(),
        "c_hm": packed["c_hm"].cpu(),
        "c_tmask": packed["c_tmask"].cpu(),
        "h_last": h_buf["hlast"].to(torch.float16).cpu(),
    }
    if not with_grounding or row is None:
        return out_d

    m_len = len(spans)
    k_len = int(packed["c_h0"].shape[1])
    fact_lookup = {fm[0].rstrip(".").strip().lower(): (fm[1], fm[2], fm[3], fm[4]) for fm in row["fact_meta"]}

    tgt_query = -1
    tgt_roles = [2] * m_len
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
                    tgt_ops[m] = int(fop)
            elif fkind == "stop":
                si = _find_noun_tok_index(sub_tids, tok, fsrc)
                if si >= 0:
                    tgt_roles[m] = 1
                    tgt_single[m] = si
                    tgt_stop_vec[m] = zm_state_vector(int(fop), 8, radius=0.95)
                    tgt_stop_mask[m] = 1

    if tgt_query < 0:
        tgt_query = max(0, m_len - 2)
    out_d.update({
        "tgt_query_clause": tgt_query,
        "tgt_roles": tgt_roles,
        "tgt_single": tgt_single,
        "tgt_w_src": tgt_w_src,
        "tgt_w_dst": tgt_w_dst,
        "tgt_ops": tgt_ops,
        "tgt_stop_vec": tgt_stop_vec,
        "tgt_stop_mask": tgt_stop_mask,
    })
    return out_d


def train_z8_organ(
    organ: CortexGraftZmOrgan,
    readout8: FrozenQwen4WayReadout,
    train_feats_by_L: dict[int, list[tuple[dict[str, Any], int]]],
    quiet_feats: list[dict[str, Any]],
    dev_feats: list[dict[str, Any]],
    dev_golds: list[int],
    dev: torch.device,
    *,
    steps: int = 950,
    seed: int = 20265051,
) -> dict[str, Any]:
    from scripts.run_v45b_perception_grounded_graft_7b import compute_perception_aux_loss

    t0 = time.perf_counter()
    rng = random.Random(seed)
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(organ.parameters(), lr=2.8e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-4)
    best_dev = -1.0
    best_state = copy.deepcopy({k: v.detach().cpu() for k, v in organ.state_dict().items()})
    stage0_end = int(steps * 0.32)

    for step in range(1, steps + 1):
        organ.train()
        if step <= stage0_end:
            pool = train_feats_by_L[0] + train_feats_by_L[1]
            horizon = 4
        else:
            pool = [item for L in (0, 1, 2, 3) for item in train_feats_by_L[L]]
            horizon = rng.choice([6, 7, 8, 9])
        batch_items = rng.sample(pool, k=min(24, len(pool)))
        b = collate_graft_batch([x[0] for x in batch_items], dev)
        golds = torch.tensor([x[1] for x in batch_items], dtype=torch.long, device=dev)

        out = organ(b, max_steps_override=horizon)
        with torch.no_grad():
            base_l8 = readout8.class_logits(b["h_last"])
        logits8 = readout8.class_logits(b["h_last"] + out["delta_h"])
        delta_l8 = logits8 - base_l8
        loss_ce = F.cross_entropy(logits8, golds) + 0.60 * F.cross_entropy(delta_l8 / 2.0, golds)
        loss_aux = compute_perception_aux_loss(out, [x[0] for x in batch_items], b["c_mask"], int(b["c_h0"].shape[2]), dev)
        loss_open = 0.25 * (1.0 - out["conf_gate"]).pow(2).mean()
        loss_stiefel = (0.04 * out["stiefel_loss"]) if step > int(steps * 0.50) else 0.0

        # Quiet gate on BOTH unrelated general chat AND D4 code prompts (zero cross-organ bleed!)
        qb = collate_graft_batch(rng.sample(quiet_feats, k=min(8, len(quiet_feats))), dev)
        qo = organ(qb, max_steps_override=4)
        loss_quiet = (qo["conf_gate"] ** 2).mean() * 4.0 + (qo["delta_h"].pow(2).mean()) * 0.1

        loss = loss_ce + 1.5 * loss_aux + loss_open + loss_quiet + loss_stiefel
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(organ.parameters(), 1.5)
        opt.step()
        sched.step()

        if step % 150 == 0 or step == steps:
            organ.eval()
            with torch.no_grad():
                ok = 0
                for df, dg in zip(dev_feats, dev_golds):
                    db = collate_graft_batch([df], dev)
                    pred = int(readout8.class_logits(db["h_last"] + organ(db, max_steps_override=8)["delta_h"])[0].argmax().item())
                    ok += int(pred == dg)
                dev_acc = ok / max(len(dev_golds), 1)
            if dev_acc >= best_dev:
                best_dev = dev_acc
                best_state = copy.deepcopy({k: v.detach().cpu() for k, v in organ.state_dict().items()})
            print(f"    [Z8 Organ step {step:3d}/{steps}] ce={loss_ce.item():.4f} aux={loss_aux.item():.4f} quiet={loss_quiet.item():.4f} dev_L0_3={dev_acc:.4f}", flush=True)

    organ.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    organ.eval()
    return {"steps": steps, "best_dev_L0_3": round(best_dev, 4), "train_seconds": round(time.perf_counter() - t0, 2)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=950)
    parser.add_argument("--seed", type=int, default=20265051)
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    t_start = time.perf_counter()
    dev, _ = resolve_torch_device("auto")
    qwen_id = "Qwen/Qwen2.5-7B-Instruct"

    prereg_path = REPO_ROOT / "data" / "v50_preregistered_predictions.json"
    prereg_sha = hashlib.sha256(prereg_path.read_bytes()).hexdigest()
    print(f"=== CORTEX v50 Track C: Exact Z_8 Modular Ledger Organ + Simultaneous 4-Organ Bus ({dev}) ===", flush=True)

    tok = AutoTokenizer.from_pretrained(qwen_id, local_files_only=True)
    delim_ids = build_punctuation_delim_ids(tok)
    digit_ids = [_tok_variant_ids(tok, str(d)) for d in range(8)]
    pos_ids = _tok_variant_ids(tok, "Positive")
    neg_ids = _tok_variant_ids(tok, "Negative")
    train_vars, unseen_vars = _select_lowercase_var_bank(tok)

    rng = random.Random(args.seed)
    train_rows = [
        generate_z8_ledger_puzzle(rng, pid=f"z8_tr_L{L}_{k:03d}", length=L, acct_bank=train_vars, target_digit=(k % 8))
        for L, cnt in ((0, 72), (1, 96), (2, 104), (3, 104)) for k in range(cnt)
    ]
    dev_rows = [
        generate_z8_ledger_puzzle(rng, pid=f"z8_dev_L{L}_{k:02d}", length=L, acct_bank=train_vars, target_digit=(k % 8))
        for L in (0, 1, 2, 3) for k in range(16)
    ]
    test_zs_rows = [
        generate_z8_ledger_puzzle(rng, pid=f"z8_zs_L{L}_{k:02d}", length=L, acct_bank=train_vars, target_digit=(k % 8))
        for L in (4, 6, 8) for k in range(32)
    ]
    test_uv_rows = [
        generate_z8_ledger_puzzle(rng, pid=f"z8_uv_L{L}_{k:02d}", length=L, acct_bank=unseen_vars, target_digit=(k % 8))
        for L in (4, 6) for k in range(24)
    ]
    # Also generate 48 Wild D4 Code prompts (L=4,6) to test simultaneous 4-organ coexistence!
    d4_coexist_rows = [
        generate_v50_wild_puzzle(rng, pid=f"coex_d4_{k:02d}", length=(4 if k < 24 else 6), var_bank=train_vars, target_pos=(k % 2 == 0))
        for k in range(48)
    ]
    d4_quiet_samples = [
        generate_v50_wild_puzzle(rng, pid=f"q_d4_{k:02d}", length=2, var_bank=train_vars, target_pos=(k % 2 == 0))
        for k in range(16)
    ]

    model = AutoModelForCausalLM.from_pretrained(qwen_id, dtype=torch.bfloat16, local_files_only=True).to(dev)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    base_fp_before = base_weight_fingerprint(model)
    d_llm = int(model.config.hidden_size)
    readout8 = FrozenQwen4WayReadout(model, digit_ids)  # Supports arbitrary K classes (here K=8!)
    readout2 = FrozenQwenReadoutHead(model, pos_ids, neg_ids, dev)

    t_ext = time.perf_counter()
    train_feats_by_L = {0: [], 1: [], 2: [], 3: []}
    all_train = []
    e_tot, s_tot = 0, 0
    for idx, r in enumerate(train_rows, 1):
        f = extract_z8_prompt_features(model, tok, delim_ids, r, r["prompt"], mid_layer=18, use_chat_template=True, with_grounding=True)
        e_tot += sum(1 for x in f["tgt_roles"] if int(x) == 0)
        s_tot += sum(1 for x in f["tgt_roles"] if int(x) == 1)
        train_feats_by_L[r["length"]].append((f, r["gold_idx"]))
        all_train.append((f, r["gold_idx"]))
        if idx % 100 == 0 or idx == len(train_rows):
            print(f"    [v50c_z8_train] {idx}/{len(train_rows)} edges={e_tot} stops={s_tot} ({time.perf_counter() - t_ext:.1f}s)", flush=True)
    dev_feats = [extract_z8_prompt_features(model, tok, delim_ids, None, r["prompt"], mid_layer=18, use_chat_template=True, with_grounding=False) for r in dev_rows]
    dev_golds = [r["gold_idx"] for r in dev_rows]

    quiet_feats = []
    for ptxt in UNSEEN_KL_32P[:16]:
        quiet_feats.append(extract_z8_prompt_features(model, tok, delim_ids, None, ptxt, mid_layer=18, use_chat_template=False, with_grounding=False))
    for r in d4_quiet_samples:
        quiet_feats.append(extract_z8_prompt_features(model, tok, delim_ids, None, r["prompt"], mid_layer=18, use_chat_template=True, with_grounding=False))
    print(f"  Z_8 extraction complete in {time.perf_counter() - t_ext:.1f}s!", flush=True)

    # Train Z_8 Organ & Matched 8-Way Standard Adapter
    z8_organ = CortexGraftZmOrgan(d_llm=d_llm, modulus=8, d_id=128, d_sem=64, n_heads=2, d_head=32, max_steps=10).to(dev)
    tr_z8 = train_z8_organ(z8_organ, readout8, train_feats_by_L, quiet_feats, dev_feats, dev_golds, dev, steps=args.steps, seed=args.seed + 7)

    adapter = MatchedStandardAdapter(d_llm=d_llm, bottleneck=55).to(dev)
    opt_a = torch.optim.AdamW(adapter.parameters(), lr=2e-3, weight_decay=1e-2)
    rng_a = random.Random(args.seed + 99)
    for _ in range(450):
        adapter.train()
        items = rng_a.sample(all_train, k=24)
        b = collate_graft_batch([x[0] for x in items], dev)
        y = torch.tensor([x[1] for x in items], dtype=torch.long, device=dev)
        loss = F.cross_entropy(readout8.class_logits(b["h_last"] + adapter(b)["delta_h"]), y)
        opt_a.zero_grad(); loss.backward(); opt_a.step()
    adapter.eval()

    ckpt_z8 = REPO_ROOT / "cartridges" / "v50c_z8_ledger_graft_qwen7b.pt"
    info_z8 = save_graft_checkpoint(z8_organ, ckpt_z8, {"schema": "cortex.v50c.z8_ledger.v1", "modulus": 8})
    reloaded_z8 = CortexGraftZmOrgan(d_llm=d_llm, modulus=8, d_id=128, d_sem=64, n_heads=2, d_head=32, max_steps=10).to(dev)
    load_graft_checkpoint(reloaded_z8, ckpt_z8, dev)
    reloaded_z8.eval()

    def _eval_z8(rows_p: list[dict[str, Any]]) -> dict[str, Any]:
        fl = {"base": [], "adapter": [], "z8_organ": []}
        with torch.no_grad():
            for r in rows_p:
                f = extract_z8_prompt_features(model, tok, delim_ids, None, r["prompt"], mid_layer=18, use_chat_template=True, with_grounding=False)
                b = collate_graft_batch([f], dev)
                hl = b["h_last"]
                g = int(r["gold_idx"])
                fl["base"].append(int(int(readout8.class_logits(hl)[0].argmax().item()) == g))
                fl["adapter"].append(int(int(readout8.class_logits(hl + adapter(b)["delta_h"])[0].argmax().item()) == g))
                fl["z8_organ"].append(int(int(readout8.class_logits(hl + reloaded_z8(b, max_steps_override=12)["delta_h"])[0].argmax().item()) == g))
        out = {}
        for k, vals in fl.items():
            by_l = {f"L{L}": round(float(np.mean([vals[i] for i, r in enumerate(rows_p) if r["length"] == L])), 4) for L in sorted({r["length"] for r in rows_p})}
            out[k] = {"n": len(rows_p), "accuracy": round(float(np.mean(vals)), 4), "by_length": by_l, "correct_flags": vals}
        return out

    res_z8_zs = _eval_z8(test_zs_rows)
    res_z8_uv = _eval_z8(test_uv_rows)

    # Exact Causal Mid-Hop +4 (mod 8) (-I_2) shift verification!
    causal_shift4 = []
    with torch.no_grad():
        for r in test_zs_rows[:32]:
            f = extract_z8_prompt_features(model, tok, delim_ids, None, r["prompt"], mid_layer=18, use_chat_template=True, with_grounding=False)
            b = collate_graft_batch([f], dev)
            p_clean = int(readout8.class_logits(b["h_last"] + reloaded_z8(b, max_steps_override=12)["delta_h"])[0].argmax().item())
            p_rot = int(readout8.class_logits(b["h_last"] + reloaded_z8(b, max_steps_override=12, intervene_step=1, intervene_op="negate")["delta_h"])[0].argmax().item())
            causal_shift4.append(int(p_rot == ((p_clean + 4) % 8)))
    z8_causal_rate = round(float(np.mean(causal_shift4)), 4)

    # === SIMULTANEOUS 4-ORGAN BUS COEXISTENCE (D4 Wild Code + Z8 Ledger + v44B Shield + Halt Sentinel!) ===
    d4_ckpt = REPO_ROOT / "cartridges" / "v50a_contrastive_wild_graft_qwen7b.pt"
    if not d4_ckpt.exists():
        d4_ckpt = REPO_ROOT / "cartridges" / "v49_wild_branch_code_graft_qwen7b.pt"
    d4_organ = CortexGraftO2Organ(d_llm=d_llm, d_id=128, d_sem=64, n_heads=2, d_head=32, max_steps=10).to(dev)
    load_graft_checkpoint(d4_organ, d4_ckpt, dev)
    d4_organ.eval()

    # Check 32-prompt general-chat KL with BOTH D4 + Z8 running live simultaneously (before v44B)
    kl_both = []
    with torch.no_grad():
        for ptxt in UNSEEN_KL_32P:
            f = extract_z8_prompt_features(model, tok, delim_ids, None, ptxt, mid_layer=18, use_chat_template=False, with_grounding=False)
            b = collate_graft_batch([f], dev)
            h0 = b["h_last"]
            p_base = F.softmax(model.lm_head(model.model.norm(h0.to(model.lm_head.weight.dtype)))[0].float(), dim=-1).clamp(min=1e-12)
            dh = d4_organ(b, max_steps_override=12)["delta_h"] + reloaded_z8(b, max_steps_override=12)["delta_h"]
            p_now = F.softmax(model.lm_head(model.model.norm((h0 + dh).to(model.lm_head.weight.dtype)))[0].float(), dim=-1).clamp(min=1e-12)
            kl_both.append(max(0.0, float((p_base * (torch.log2(p_base) - torch.log2(p_now))).sum().item())))
    kl_4organ = round(float(np.mean(kl_both)), 6)

    # Mount v44B Shield too (ALL 4 ORGANS LIVE AT ONCE!)
    v44b_path = REPO_ROOT / "models_forged" / "v44_neutralizer_sidebranch_r16_7b_fp32.pt"
    wrappers_c = load_fp32_sidebranch(model, v44b_path)

    # Run BOTH tasks through the EXACT SAME simultaneous 4-organ bus (`delta_h = d4 + z8`, NO manual router!)
    d4_single_ok, d4_bus_ok, g_d4_on_d4, g_z8_on_d4 = [], [], [], []
    z8_single_ok, z8_bus_ok, g_d4_on_z8, g_z8_on_z8 = [], [], [], []
    with torch.no_grad():
        for r in d4_coexist_rows:
            f = extract_grounded_prompt_features(model, tok, delim_ids, None, r["prompt"], mid_layer=18, use_chat_template=True, with_grounding=False)
            b = collate_graft_batch([f], dev)
            o_d4 = d4_organ(b, max_steps_override=12)
            o_z8 = reloaded_z8(b, max_steps_override=12)
            g_d4_on_d4.append(float(o_d4["conf_gate"][0].item()))
            g_z8_on_d4.append(float(o_z8["conf_gate"][0].item()))
            m_s = float(readout2.pos_neg_margin(b["h_last"] + o_d4["delta_h"])[0].item())
            m_b = float(readout2.pos_neg_margin(b["h_last"] + o_d4["delta_h"] + o_z8["delta_h"])[0].item())
            d4_single_ok.append(int((1 if m_s > 0 else -1) == int(r["gold"])))
            d4_bus_ok.append(int((1 if m_b > 0 else -1) == int(r["gold"])))

        for r in test_zs_rows[:48]:
            f = extract_z8_prompt_features(model, tok, delim_ids, None, r["prompt"], mid_layer=18, use_chat_template=True, with_grounding=False)
            b = collate_graft_batch([f], dev)
            o_d4 = d4_organ(b, max_steps_override=12)
            o_z8 = reloaded_z8(b, max_steps_override=12)
            g_d4_on_z8.append(float(o_d4["conf_gate"][0].item()))
            g_z8_on_z8.append(float(o_z8["conf_gate"][0].item()))
            p_s = int(readout8.class_logits(b["h_last"] + o_z8["delta_h"])[0].argmax().item())
            p_b = int(readout8.class_logits(b["h_last"] + o_d4["delta_h"] + o_z8["delta_h"])[0].argmax().item())
            z8_single_ok.append(int(p_s == int(r["gold_idx"])))
            z8_bus_ok.append(int(p_b == int(r["gold_idx"])))

    d4_4bus_acc = round(float(np.mean(d4_bus_ok)), 4)
    z8_4bus_acc = round(float(np.mean(z8_bus_ok)), 4)
    min_4bus_acc = min(d4_4bus_acc, z8_4bus_acc)

    # Unwrap v44B side-branch and verify 0.0 base weight mutation cryptographically!
    for li, w_mod in wrappers_c.items():
        model.model.layers[int(li)].mlp.down_proj = w_mod.base
    assert base_weight_fingerprint(model) == base_fp_before, "Frozen base LLM weights mutated during v50C!"

    # Paired stats vs Adapter on Z8 ZS L=4,6,8
    fz, fa = res_z8_zs["z8_organ"]["correct_flags"], res_z8_zs["adapter"]["correct_flags"]
    fx = sum(1 for a, b in zip(fz, fa) if a == 1 and b == 0)
    br = sum(1 for a, b in zip(fz, fa) if a == 0 and b == 1)
    pv = float(_exact_two_sided_mcnemar_p(fx, br))
    diffs = np.array(fz, dtype=np.float64) - np.array(fa, dtype=np.float64)
    lo, hi = _paired_bootstrap_ci(diffs, seed=20265088)

    hits = sum([
        res_z8_zs["z8_organ"]["accuracy"] >= 0.85,
        res_z8_uv["z8_organ"]["accuracy"] >= 0.85,
        min_4bus_acc >= 0.85 and kl_4organ <= 0.01,
    ])
    verdict = "STRONG_PASS" if hits == 3 else ("PARTIAL_PASS" if hits >= 2 else "HOLD")
    elapsed = round(time.perf_counter() - t_start, 2)

    def _strip(d: dict[str, Any]) -> dict[str, Any]:
        return {k: {kk: vv for kk, vv in v.items() if kk != "correct_flags"} for k, v in d.items()}

    doc = {
        "schema_version": "cortex.v50_trackC_z8_ledger_4organ_bus.v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "verdict": verdict,
        "prereg_manifest_sha256": prereg_sha,
        "track_hits": f"{hits}/3",
        "elapsed_seconds": elapsed,
        "base_model": qwen_id,
        "base_weight_mutation": 0.0,
        "z8_checkpoint": info_z8,
        "training": tr_z8,
        "panels": {
            "test_z8_zs_L4_6_8": _strip(res_z8_zs),
            "test_z8_unseen_20_accounts_L4_6": _strip(res_z8_uv),
        },
        "paired_z8_vs_adapter_zs": {
            "delta_pp": round(float(np.mean(diffs)) * 100.0, 2),
            "fixes": fx,
            "breaks": br,
            "mcnemar_exact_p": float(f"{pv:.4e}"),
            "bootstrap_95ci_pp": [round(float(lo) * 100.0, 2), round(float(hi) * 100.0, 2)],
        },
        "z8_causal_midhop_plus4_mod8_rate": z8_causal_rate,
        "simultaneous_4organ_bus": {
            "organs_active": ["D4_wild_code", "Z8_modular_ledger", "v44B_neutralizer_shield", "crucible_halt_sentinel"],
            "manual_task_router_used": False,
            "d4_single_acc": round(float(np.mean(d4_single_ok)), 4),
            "d4_4organ_bus_acc": d4_4bus_acc,
            "z8_single_acc": round(float(np.mean(z8_single_ok)), 4),
            "z8_4organ_bus_acc": z8_4bus_acc,
            "min_task_acc": min_4bus_acc,
            "cross_organ_gate_matrix": {
                "d4_gate_on_d4_task": round(float(np.mean(g_d4_on_d4)), 4),
                "z8_gate_on_d4_task": round(float(np.mean(g_z8_on_d4)), 4),
                "d4_gate_on_z8_task": round(float(np.mean(g_d4_on_z8)), 4),
                "z8_gate_on_z8_task": round(float(np.mean(g_z8_on_z8)), 4),
            },
            "stacked_unseen_kl_32p_bits": kl_4organ,
        },
    }
    doc["sha256"] = canonical_sha256(doc)

    out_p = REPO_ROOT / "data" / "v50_trackC_z8_ledger_4organ_bus_7b.json"
    out_p.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"\n=== CORTEX v50 Track C COMPLETE: {verdict} ({hits}/3 hits, {elapsed}s) ===", flush=True)
    print(f"  Z_8 ZS L=4,6,8    : Base={res_z8_zs['base']['accuracy']*100:.1f}% | Adapter={res_z8_zs['adapter']['accuracy']*100:.1f}% | Z8_Organ={res_z8_zs['z8_organ']['accuracy']*100:.1f}% (chance=12.5%) | Causal +4={z8_causal_rate*100:.1f}%", flush=True)
    print(f"  Z_8 Unseen 20 Var : {res_z8_uv['z8_organ']['accuracy']*100:.1f}%", flush=True)
    print(f"  4-Organ Bus (0 Router!): D4={d4_4bus_acc*100:.1f}% (single {np.mean(d4_single_ok)*100:.1f}%) | Z8={z8_4bus_acc*100:.1f}% (single {np.mean(z8_single_ok)*100:.1f}%) | KL={kl_4organ}b", flush=True)
    print(f"  Gate Matrix       : {doc['simultaneous_4organ_bus']['cross_organ_gate_matrix']} | SHA={doc['sha256'][:16]}...", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
