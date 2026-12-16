#!/usr/bin/env python3
"""
CORTEX v52 Track A — Continuous Non-Abelian Affine Lie-Group Organ (`Aff(1, R)`)
+ Out-of-Range Unseen Integer Extrapolation on 100% Frozen `Qwen2.5-7B-Instruct`
================================================================================
Breaks cleanly beyond finite compact groups (`Z_2`, `D_4`, `Z_8`) into the infinite,
non-abelian 1D Affine group `Aff(1, R)` represented in exact `2x2` homogeneous matrices:
    M(a, b) = [[a, b / S], [0, 1]],   v(s) = [s / S, 1]^T
with 8 generators (`+0, negate(-y), +1, +2, +3, -1, -2, -3`) — strictly NON-MODULAR and
strictly NON-ABELIAN (`-(y + 3) = -y - 3 != (-y) + 3`)!

Trained strictly on `L <= 3` with final answers restricted to `[0, 9]`, then evaluated ZERO-SHOT on:
  1. Unseen depths `L = 4, 6, 8` (`0..9`, 10% chance, intermediates freely crossing negative & > 9!)
     via live residual injection into frozen `Qwen2.5-7B` digit logits (`0..9`).
  2. **Out-of-Range Unseen Integer Extrapolation (`[-18, -7] U [+10, +18]`)** — numbers NEVER
     seen as training answers! Evaluated via exact `round(s_pred) == gold` & MAE!
  3. 20 disjoint unseen variable names at `L = 4, 6`.
  4. Exact causal mid-hop `+3` shift (`shift_plus3`) & sign negation (`negate_aff`) interventions!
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
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cortex_lab.cortex_graft_o2 import (
    MatchedStandardAdapter,
    build_punctuation_delim_ids,
    collate_graft_batch,
    load_graft_checkpoint,
    pack_clause_tensors,
    save_graft_checkpoint,
    split_clause_spans,
)
from cortex_lab.cortex_organ_affine import (
    AFFINE_GENERATORS,
    CortexGraftAffineOrgan,
    affine_stop_vector,
    build_affine_basis,
)
from cortex_lab.crucible import canonical_sha256
from cortex_lab.device import resolve_torch_device
from scripts.run_v31_trackB_selfforge_continual import UNSEEN_KL_32P
from scripts.run_v36_trackA_multihop_causal_bridge import _tok_variant_ids
from scripts.run_v42_v37_full_reload_and_rotated_audit import _exact_two_sided_mcnemar_p, _paired_bootstrap_ci
from scripts.run_v45_cortex_graft_o2_7b import _fingerprint_base_weights as base_weight_fingerprint
from scripts.run_v45b_perception_grounded_graft_7b import compute_perception_aux_loss
from scripts.run_v46_nonabelian_d4_passive_graft_7b import FrozenQwen4WayReadout, _find_noun_tok_index, _format_chat
from scripts.run_v48_program_state_organ_bus_crucible import _select_lowercase_var_bank

AFFINE_SCALE = 20.0
_AFF_BASIS_NP = build_affine_basis(AFFINE_SCALE).numpy().astype(np.float64)


def solve_affine_dual_oracle(op_idxs: list[int], end_val: int) -> int:
    """Dual oracle: exact Python integer recursion AND exact 2x2 Aff(1, R) matrix product must match 100%!"""
    s = int(end_val)
    for k in reversed(op_idxs):
        _, a, b, _ = AFFINE_GENERATORS[int(k)]
        s = a * s + b

    g = np.eye(2, dtype=np.float64)
    for k in op_idxs:
        g = g @ _AFF_BASIS_NP[int(k)]
    u = g @ np.array([float(end_val) / AFFINE_SCALE, 1.0], dtype=np.float64)
    mat_val = int(round(float(u[0]) * AFFINE_SCALE))
    assert s == mat_val, f"Affine dual oracle mismatch: sym={s} vs mat={mat_val}"
    return s


def _fmt_aff_edge(src: str, dst: str, k: int) -> str:
    _, a, b, _ = AFFINE_GENERATORS[k]
    if a == -1:
        return f"- {src} = - {dst}."
    if b == 0:
        return f"- {src} = {dst} + 0."
    if b > 0:
        return f"- {src} = {dst} + {b}."
    return f"- {src} = {dst} - {abs(b)}."


def generate_affine_puzzle(
    rng: random.Random,
    *,
    pid: str,
    length: int,
    var_bank: list[str],
    target_val: int | None = None,
    out_of_range: bool = False,
    n_distractors: int = 2,
) -> dict[str, Any]:
    total = (length + 1) + n_distractors * 3
    chosen = rng.sample(var_bank, k=min(len(var_bank), total))
    vnames = [w.lower() for w in chosen[: length + 1]]

    # Sample ops & end_val (end_val always drawn from clean base integers -5..+5 so stop vocabulary stays shared!)
    best_ops, best_end, best_gold = None, 0, 0
    for _ in range(400):
        ops = [rng.randrange(8) for _ in range(length)]
        if length >= 2 and (1 not in ops) and rng.random() < 0.7:
            # Ensure rich non-abelian negation+translation mixes!
            ops[rng.randrange(length)] = 1
        if out_of_range:
            # Choose end_val in [-5, +5] and ops that land strictly OUTSIDE [0, 9] ([-18..-7] or [+10..+18])!
            end_val = rng.randint(-5, 5)
            val = solve_affine_dual_oracle(ops, end_val)
            if (-18 <= val <= -7) or (10 <= val <= 18):
                best_ops, best_end, best_gold = ops, end_val, val
                break
        else:
            # Compute end_val directly for exact target_val in 0..9!
            if target_val is None:
                end_val = rng.randint(-4, 5)
                val = solve_affine_dual_oracle(ops, end_val)
                if 0 <= val <= 9:
                    best_ops, best_end, best_gold = ops, end_val, val
                    break
            else:
                # Forward matrix G = [[A, B], [0, 1]] has A in {+1, -1} -> exact inverse end_val = A * (target - B)!
                g = np.eye(2, dtype=np.float64)
                for k in ops:
                    g = g @ _AFF_BASIS_NP[k]
                a_tot = int(round(g[0, 0]))
                b_tot = int(round(g[0, 1] * AFFINE_SCALE))
                end_cand = a_tot * (int(target_val) - b_tot)
                if -5 <= end_cand <= 5:
                    val = solve_affine_dual_oracle(ops, end_cand)
                    if val == int(target_val):
                        best_ops, best_end, best_gold = ops, end_cand, val
                        break

    if best_ops is None:
        # Clean deterministic fallback guaranteed to satisfy target or OOR
        if out_of_range:
            want_neg = rng.random() < 0.5
            best_ops = [7 if want_neg else 4] * max(length, 1)
            best_end = -3 if want_neg else 3
            best_gold = solve_affine_dual_oracle(best_ops, best_end)
        else:
            tv = int(target_val) if target_val is not None else 4
            best_ops = [0] * length
            if length >= 1 and tv > 5:
                best_ops[0] = 4  # +3
                best_end = tv - 3
            else:
                best_end = min(5, max(-5, tv))
            best_gold = solve_affine_dual_oracle(best_ops, best_end)

    facts: list[tuple[str, str, str, str, Any]] = []
    for i, k in enumerate(best_ops):
        facts.append((_fmt_aff_edge(vnames[i], vnames[i + 1], k), "edge", vnames[i], vnames[i + 1], k))
    facts.append((f"- {vnames[-1]} starts at {best_end}.", "stop", vnames[-1], vnames[-1], best_end))

    pos = length + 1
    for _ in range(n_distractors):
        if pos + 3 > len(chosen):
            break
        dv = [w.lower() for w in chosen[pos : pos + 3]]
        pos += 3
        for j in range(2):
            dk = rng.randrange(8)
            facts.append((_fmt_aff_edge(dv[j], dv[j + 1], dk), "edge", dv[j], dv[j + 1], dk))
        d_end = rng.randint(-5, 5)
        facts.append((f"- {dv[-1]} starts at {d_end}.", "stop", dv[-1], dv[-1], d_end))

    rng.shuffle(facts)
    lines = [
        "Exact integer affine trace (NO modular wrap-around; negative values stay negative):",
        "Equations:",
    ] + [f[0] for f in facts] + [
        f"Start: {vnames[0]}.",
        f"Question: What is the exact integer value of `{vnames[0]}`? Reply with the number only.",
    ]
    return {
        "id": pid,
        "length": length,
        "gold_val": int(best_gold),
        "start_noun": vnames[0],
        "end_val": int(best_end),
        "out_of_range": bool(out_of_range),
        "prompt": "\n".join(lines),
        "fact_meta": facts,
    }


@torch.no_grad()
def extract_affine_features(
    model: Any,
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
    tgt_stop_vec = [[0.0, 1.0] for _ in range(m_len)]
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
                    tgt_stop_vec[m] = affine_stop_vector(int(fop), AFFINE_SCALE)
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


def train_affine_organ(
    organ: CortexGraftAffineOrgan,
    readout10: FrozenQwen4WayReadout,
    train_by_L: dict[int, list[tuple[dict[str, Any], int]]],
    quiet_feats: list[dict[str, Any]],
    dev_feats: list[dict[str, Any]],
    dev_golds: list[int],
    dev: torch.device,
    *,
    steps: int = 1000,
    seed: int = 20265201,
) -> dict[str, Any]:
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
            pool = train_by_L[0] + train_by_L[1]
            horizon = 4
        else:
            pool = [item for L in (0, 1, 2, 3) for item in train_by_L[L]]
            horizon = rng.choice([6, 7, 8, 9])
        batch_items = rng.sample(pool, k=min(24, len(pool)))
        b = collate_graft_batch([x[0] for x in batch_items], dev)
        golds_i = torch.tensor([x[1] for x in batch_items], dtype=torch.long, device=dev)
        golds_f = golds_i.float()

        out = organ(b, max_steps_override=horizon)
        with torch.no_grad():
            base_l10 = readout10.class_logits(b["h_last"])
        logits10 = readout10.class_logits(b["h_last"] + out["delta_h"])
        delta_l10 = logits10 - base_l10
        loss_ce = F.cross_entropy(logits10, golds_i) + 0.60 * F.cross_entropy(delta_l10 / 2.0, golds_i)
        # Continuous exact scalar regression loss + exact 11-way discrete seed CE {-5..+5}!
        loss_reg = F.smooth_l1_loss(out["s_pred"] / AFFINE_SCALE, golds_f / AFFINE_SCALE, beta=0.025) * 10.0
        # Lock homogeneous w-coordinate u_final[:, 1] -> 1.0 (clean STOP halting!)
        loss_hom = (out["u_final"][:, 1] - 1.0).pow(2).mean() * 4.0
        # Exact 11-way cross-entropy on STOP initial seed {-5..+5} (class index = gt_int + 5)
        bsz_n, m_n = b["c_mask"].shape
        st_cls_tgt = torch.full((bsz_n, m_n), -100, dtype=torch.long, device=dev)
        for bi, (feat_it, _g) in enumerate(batch_items):
            for mi, sm in enumerate(feat_it["tgt_stop_mask"]):
                if sm:
                    gt_int = int(round(float(feat_it["tgt_stop_vec"][mi][0]) * AFFINE_SCALE))
                    if -5 <= gt_int <= 5:
                        st_cls_tgt[bi, mi] = gt_int + 5
        loss_sv_int = (
            F.cross_entropy(out["stop_int_logits"].reshape(-1, 11), st_cls_tgt.reshape(-1), ignore_index=-100) * 2.5
            if (st_cls_tgt != -100).any()
            else torch.tensor(0.0, device=dev)
        )
        loss_aux = compute_perception_aux_loss(out, [x[0] for x in batch_items], b["c_mask"], int(b["c_h0"].shape[2]), dev)
        loss_open = 0.25 * (1.0 - out["conf_gate"]).pow(2).mean()
        loss_stiefel = (0.04 * out["stiefel_loss"]) if step > int(steps * 0.50) else 0.0

        qb = collate_graft_batch(rng.sample(quiet_feats, k=min(6, len(quiet_feats))), dev)
        qo = organ(qb, max_steps_override=4)
        loss_quiet = (qo["conf_gate"] ** 2).mean() * 4.0 + (qo["delta_h"].pow(2).mean()) * 0.1

        reg_w = 0.25 if step <= int(steps * 0.25) else 1.0
        loss = loss_ce + reg_w * loss_reg + loss_hom + loss_sv_int + 1.8 * loss_aux + loss_open + loss_quiet + loss_stiefel
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(organ.parameters(), 1.5)
        opt.step()
        sched.step()

        if step % 200 == 0 or step == steps:
            organ.eval()
            with torch.no_grad():
                ok_llm, ok_reg = 0, 0
                for df, dg in zip(dev_feats, dev_golds):
                    db = collate_graft_batch([df], dev)
                    og = organ(db, max_steps_override=8)
                    pred_d = int(readout10.class_logits(db["h_last"] + og["delta_h"])[0].argmax().item())
                    pred_s = int(round(float(og["s_pred"][0].item())))
                    ok_llm += int(pred_d == dg)
                    ok_reg += int(pred_s == dg)
                dev_acc = ok_llm / max(len(dev_golds), 1)
                reg_acc = ok_reg / max(len(dev_golds), 1)
            if dev_acc >= best_dev:
                best_dev = dev_acc
                best_state = copy.deepcopy({k: v.detach().cpu() for k, v in organ.state_dict().items()})
            print(f"    [Aff(1,R) step {step:3d}/{steps}] ce={loss_ce.item():.4f} reg={loss_reg.item():.4f} aux={loss_aux.item():.4f} dev_llm={dev_acc:.4f} dev_cont={reg_acc:.4f}", flush=True)

    organ.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    organ.eval()
    return {"steps": steps, "best_dev_L0_3": round(best_dev, 4), "train_seconds": round(time.perf_counter() - t0, 2)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=950)
    parser.add_argument("--seed", type=int, default=20265201)
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    t_start = time.perf_counter()
    dev, _ = resolve_torch_device("auto")
    qwen_id = "Qwen/Qwen2.5-7B-Instruct"

    prereg_path = REPO_ROOT / "data" / "v52_preregistered_predictions.json"
    prereg_sha = hashlib.sha256(prereg_path.read_bytes()).hexdigest()
    print(f"=== CORTEX v52 Track A: Continuous Non-Abelian Aff(1, R) Organ + Out-of-Range Extrapolation ({dev}) ===", flush=True)

    tok = AutoTokenizer.from_pretrained(qwen_id, local_files_only=True)
    delim_ids = build_punctuation_delim_ids(tok)
    digit10_ids = [_tok_variant_ids(tok, str(d)) for d in range(10)]
    train_vars, unseen_vars = _select_lowercase_var_bank(tok)

    rng = random.Random(args.seed)
    # Train strictly on L <= 3 with final answers ONLY in 0..9!
    train_rows = [
        generate_affine_puzzle(rng, pid=f"aff_tr_L{L}_{k:03d}", length=L, var_bank=train_vars, target_val=(k % 10))
        for L, cnt in ((0, 80), (1, 100), (2, 110), (3, 110)) for k in range(cnt)
    ]
    dev_rows = [
        generate_affine_puzzle(rng, pid=f"aff_dev_L{L}_{k:02d}", length=L, var_bank=train_vars, target_val=(k % 10))
        for L in (0, 1, 2, 3) for k in range(15)
    ]
    test_zs_rows = [
        generate_affine_puzzle(rng, pid=f"aff_zs_L{L}_{k:02d}", length=L, var_bank=train_vars, target_val=(k % 10))
        for L in (4, 6, 8) for k in range(30)
    ]
    # Out-of-range unseen integer targets strictly in [-18..-7] U [+10..+18] — NEVER seen as training answers!
    test_oor_rows = [
        generate_affine_puzzle(rng, pid=f"aff_oor_L{L}_{k:02d}", length=L, var_bank=train_vars, out_of_range=True)
        for L in (4, 6, 8) for k in range(24)
    ]
    test_uv_rows = [
        generate_affine_puzzle(rng, pid=f"aff_uv_L{L}_{k:02d}", length=L, var_bank=unseen_vars, target_val=(k % 10))
        for L in (4, 6) for k in range(24)
    ]

    model = AutoModelForCausalLM.from_pretrained(qwen_id, dtype=torch.bfloat16, local_files_only=True).to(dev)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    base_fp_before = base_weight_fingerprint(model)
    d_llm = int(model.config.hidden_size)
    readout10 = FrozenQwen4WayReadout(model, digit10_ids)

    t_ext = time.perf_counter()
    train_by_L: dict[int, list[tuple[dict[str, Any], int]]] = {0: [], 1: [], 2: [], 3: []}
    all_train = []
    e_tot, s_tot = 0, 0
    for idx, r in enumerate(train_rows, 1):
        f = extract_affine_features(model, tok, delim_ids, r, r["prompt"], mid_layer=18, use_chat_template=True, with_grounding=True)
        e_tot += sum(1 for x in f["tgt_roles"] if int(x) == 0)
        s_tot += sum(1 for x in f["tgt_roles"] if int(x) == 1)
        train_by_L[r["length"]].append((f, r["gold_val"]))
        all_train.append((f, r["gold_val"]))
        if idx % 100 == 0 or idx == len(train_rows):
            print(f"    [v52a_aff_train] {idx}/{len(train_rows)} edges={e_tot} stops={s_tot} ({time.perf_counter() - t_ext:.1f}s)", flush=True)
    dev_feats = [extract_affine_features(model, tok, delim_ids, None, r["prompt"], mid_layer=18, use_chat_template=True, with_grounding=False) for r in dev_rows]
    dev_golds = [r["gold_val"] for r in dev_rows]
    quiet_feats = [extract_affine_features(model, tok, delim_ids, None, ptxt, mid_layer=18, use_chat_template=False, with_grounding=False) for ptxt in UNSEEN_KL_32P[:16]]

    organ = CortexGraftAffineOrgan(d_llm=d_llm, scale=AFFINE_SCALE, d_id=128, d_sem=64, n_heads=2, d_head=32, max_steps=10).to(dev)
    tr_info = train_affine_organ(organ, readout10, train_by_L, quiet_feats, dev_feats, dev_golds, dev, steps=args.steps, seed=args.seed + 9)

    adapter = MatchedStandardAdapter(d_llm=d_llm, bottleneck=55).to(dev)
    opt_a = torch.optim.AdamW(adapter.parameters(), lr=2e-3, weight_decay=1e-2)
    rng_a = random.Random(args.seed + 77)
    for _ in range(450):
        adapter.train()
        items = rng_a.sample(all_train, k=24)
        b = collate_graft_batch([x[0] for x in items], dev)
        y = torch.tensor([x[1] for x in items], dtype=torch.long, device=dev)
        loss = F.cross_entropy(readout10.class_logits(b["h_last"] + adapter(b)["delta_h"]), y)
        opt_a.zero_grad(); loss.backward(); opt_a.step()
    adapter.eval()

    ckpt = REPO_ROOT / "cartridges" / "v52a_affine_lie_organ_qwen7b.pt"
    ckpt_info = save_graft_checkpoint(organ, ckpt, {"schema": "cortex.v52a.affine_lie.v1", "scale": AFFINE_SCALE})
    reloaded = CortexGraftAffineOrgan(d_llm=d_llm, scale=AFFINE_SCALE, d_id=128, d_sem=64, n_heads=2, d_head=32, max_steps=10).to(dev)
    load_graft_checkpoint(reloaded, ckpt, dev)
    reloaded.eval()

    def _eval_0_9(rows_p: list[dict[str, Any]]) -> dict[str, Any]:
        fl = {"base": [], "adapter": [], "affine_llm": [], "affine_cont": []}
        maes = []
        with torch.no_grad():
            for r in rows_p:
                f = extract_affine_features(model, tok, delim_ids, None, r["prompt"], mid_layer=18, use_chat_template=True, with_grounding=False)
                b = collate_graft_batch([f], dev)
                hl, g = b["h_last"], int(r["gold_val"])
                og = reloaded(b, max_steps_override=12)
                s_p = float(og["s_pred"][0].item())
                maes.append(abs(s_p - g))
                fl["base"].append(int(int(readout10.class_logits(hl)[0].argmax().item()) == g))
                fl["adapter"].append(int(int(readout10.class_logits(hl + adapter(b)["delta_h"])[0].argmax().item()) == g))
                fl["affine_llm"].append(int(int(readout10.class_logits(hl + og["delta_h"])[0].argmax().item()) == g))
                fl["affine_cont"].append(int(int(round(s_p)) == g))
        out = {}
        for k, vals in fl.items():
            by_l = {f"L{L}": round(float(np.mean([vals[i] for i, r in enumerate(rows_p) if r["length"] == L])), 4) for L in sorted({r["length"] for r in rows_p})}
            out[k] = {"n": len(rows_p), "accuracy": round(float(np.mean(vals)), 4), "by_length": by_l, "correct_flags": vals}
        out["continuous_mae"] = round(float(np.mean(maes)), 5)
        return out

    res_zs = _eval_0_9(test_zs_rows)
    res_uv = _eval_0_9(test_uv_rows)

    # Out-of-Range Unseen Integer Extrapolation (`[-18..-7] U [+10..+18]`, NEVER seen in training!)
    oor_ok, oor_maes = [], []
    oor_samples = []
    with torch.no_grad():
        for i, r in enumerate(test_oor_rows):
            f = extract_affine_features(model, tok, delim_ids, None, r["prompt"], mid_layer=18, use_chat_template=True, with_grounding=False)
            b = collate_graft_batch([f], dev)
            s_p = float(reloaded(b, max_steps_override=12)["s_pred"][0].item())
            g = int(r["gold_val"])
            ok = int(int(round(s_p)) == g)
            oor_ok.append(ok)
            oor_maes.append(abs(s_p - g))
            if i < 6:
                oor_samples.append({"id": r["id"], "length": r["length"], "gold": g, "s_pred": round(s_p, 3), "exact_match": bool(ok)})
    oor_acc = round(float(np.mean(oor_ok)), 4)
    oor_mae = round(float(np.mean(oor_maes)), 5)

    # Exact Causal Interventions (`shift_plus3` and `negate_aff` at step 0!)
    shift3_ok, neg_ok = [], []
    with torch.no_grad():
        for r in test_zs_rows[:32]:
            f = extract_affine_features(model, tok, delim_ids, None, r["prompt"], mid_layer=18, use_chat_template=True, with_grounding=False)
            b = collate_graft_batch([f], dev)
            s0 = int(round(float(reloaded(b, max_steps_override=12)["s_pred"][0].item())))
            s_p3 = int(round(float(reloaded(b, max_steps_override=12, intervene_step=0, intervene_op="shift_plus3")["s_pred"][0].item())))
            s_ng = int(round(float(reloaded(b, max_steps_override=12, intervene_step=0, intervene_op="negate_aff")["s_pred"][0].item())))
            shift3_ok.append(int(s_p3 == s0 + 3))
            neg_ok.append(int(s_ng == -s0))
    shift3_rate = round(float(np.mean(shift3_ok)), 4)
    neg_rate = round(float(np.mean(neg_ok)), 4)

    # 32-prompt general-chat KL
    kl_vals = []
    with torch.no_grad():
        for ptxt in UNSEEN_KL_32P:
            f = extract_affine_features(model, tok, delim_ids, None, ptxt, mid_layer=18, use_chat_template=False, with_grounding=False)
            b = collate_graft_batch([f], dev)
            h0 = b["h_last"]
            p_b = F.softmax(model.lm_head(model.model.norm(h0.to(model.lm_head.weight.dtype)))[0].float(), dim=-1).clamp(min=1e-12)
            p_n = F.softmax(model.lm_head(model.model.norm((h0 + reloaded(b, max_steps_override=12)["delta_h"]).to(model.lm_head.weight.dtype)))[0].float(), dim=-1).clamp(min=1e-12)
            kl_vals.append(max(0.0, float((p_b * (torch.log2(p_b) - torch.log2(p_n))).sum().item())))
    kl_bits = round(float(np.mean(kl_vals)), 6)

    assert base_weight_fingerprint(model) == base_fp_before, "Frozen base LLM mutated during v52A!"

    fa, fb = res_zs["affine_llm"]["correct_flags"], res_zs["adapter"]["correct_flags"]
    fx = sum(1 for a, b in zip(fa, fb) if a == 1 and b == 0)
    br = sum(1 for a, b in zip(fa, fb) if a == 0 and b == 1)
    pv = float(_exact_two_sided_mcnemar_p(fx, br))
    df = np.array(fa, dtype=np.float64) - np.array(fb, dtype=np.float64)
    lo, hi = _paired_bootstrap_ci(df, seed=20265299)

    def _strip(d: dict[str, Any]) -> dict[str, Any]:
        return {k: ({kk: vv for kk, vv in v.items() if kk != "correct_flags"} if isinstance(v, dict) else v) for k, v in d.items()}

    hits = sum([
        res_zs["affine_llm"]["accuracy"] >= 0.85,
        oor_acc >= 0.85,
        res_uv["affine_llm"]["accuracy"] >= 0.85,
        shift3_rate >= 0.95,
    ])
    verdict = "STRONG_PASS" if hits == 4 else ("PARTIAL_PASS" if hits >= 2 else "HOLD")
    elapsed = round(time.perf_counter() - t_start, 2)

    doc = {
        "schema_version": "cortex.v52_trackA_affine_lie_organ.v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "verdict": verdict,
        "prereg_manifest_sha256": prereg_sha,
        "track_hits": f"{hits}/4",
        "elapsed_seconds": elapsed,
        "base_model": qwen_id,
        "algebraic_group": "Aff(1, R) (infinite non-abelian non-compact Lie group)",
        "base_weight_mutation": 0.0,
        "checkpoint": ckpt_info,
        "training": tr_info,
        "panels": {
            "test_affine_zs_L4_6_8_digits_0_9": _strip(res_zs),
            "test_affine_unseen_20_vars_L4_6": _strip(res_uv),
            "test_out_of_range_unseen_integers": {
                "n": len(test_oor_rows),
                "train_answer_range": "[0, 9]",
                "test_unseen_range": "[-18, -7] U [+10, +18]",
                "exact_integer_match_acc": oor_acc,
                "continuous_mae": oor_mae,
                "samples": oor_samples,
            },
        },
        "paired_vs_adapter_zs": {
            "delta_pp": round(float(np.mean(df)) * 100.0, 2),
            "fixes": fx,
            "breaks": br,
            "mcnemar_exact_p": float(f"{pv:.4e}"),
            "bootstrap_95ci_pp": [round(float(lo) * 100.0, 2), round(float(hi) * 100.0, 2)],
        },
        "causal_interventions": {
            "shift_plus3_exact_rate": shift3_rate,
            "negate_aff_exact_rate": neg_rate,
        },
        "unseen_kl_32p_bits": kl_bits,
    }
    doc["sha256"] = canonical_sha256(doc)

    out_p = REPO_ROOT / "data" / "v52_trackA_affine_lie_organ_7b.json"
    out_p.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"\n=== CORTEX v52 Track A COMPLETE: {verdict} ({hits}/4 hits, {elapsed}s) ===", flush=True)
    print(f"  Aff(1,R) ZS 0..9 : Base={res_zs['base']['accuracy']*100:.1f}% | Adapter={res_zs['adapter']['accuracy']*100:.1f}% | AffLLM={res_zs['affine_llm']['accuracy']*100:.1f}% | Cont={res_zs['affine_cont']['accuracy']*100:.1f}% (MAE={res_zs['continuous_mae']})", flush=True)
    print(f"  OUT-OF-RANGE INT : {oor_acc*100:.1f}% exact on NEVER-SEEN [-18..-7] U [+10..+18] (MAE={oor_mae})", flush=True)
    print(f"  Unseen 20 Vars   : {res_uv['affine_llm']['accuracy']*100:.1f}% | Causal +3={shift3_rate*100:.1f}% | Causal Neg={neg_rate*100:.1f}% | KL={kl_bits}b | SHA={doc['sha256'][:16]}...", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
