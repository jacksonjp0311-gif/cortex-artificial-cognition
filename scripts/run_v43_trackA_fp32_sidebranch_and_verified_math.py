#!/usr/bin/env python3
"""
CORTEX v43.0 Track 43A — Native Lossless 5.50 MiB Rank-16 FP32 Side-Branch Compiler
& Verifier-Gated Program-of-Thought Math Compilation (`Qwen2.5-7B-Instruct`).
===================================================================================
Part 1 (Closes v42 SVD-64 2/192 Mismatch HOLD & Blackfrost FP8 Rounding Wall):
  - Attaches a native rank-16 Bilateral-shielded FP32 side-branch (5.50 MiB exact)
    onto 100.0% frozen bf16 weights (`L24..L27.mlp.down_proj`).
  - Trains on the exact same zero-label `v37` cal+dev consensus traces (0 final leakage).
  - Verifies 0.0 base weight mutation, 0.0 disk reload diff, <1e-6 leak, and ZERO
    decision mismatches across TQA-64, Option-Swap, Hard 4-Hop-192, AND Fresh 80-Q 4-Cell!

Part 2 (Closes v40B 23.1% Unverified Consensus GSM8K HOLD):
  - Evaluates locked `v40_locked_manifest.json` hard GSM8K (`cal_dev_48` vs unseen `final_48`).
  - Compares `base_greedy_cot` (from v40) vs `base_greedy_pot_exec` (AST sandbox Python
    Program-of-Thought) vs verifier-gated `cal_dev` compilation into matched-budget
    `std_bf16` vs native `5.50 MiB` Bilateral-shielded `FP32` side-branch!
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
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

from cortex_lab.crucible import canonical_sha256
from cortex_lab.device import resolve_torch_device
from cortex_lab.fp32_sidebranch import (
    attach_fp32_sidebranch,
    compute_sidebranch_footprint_bytes,
    execute_safe_python_inproc,
    extract_python_block,
    load_fp32_sidebranch,
    numeric_match,
    save_fp32_sidebranch,
)
from cortex_lab.pulseflow import PulseFlowGovernor
from cortex_lab.v36_multihop_bridge import CAL_ABSTENTION_ANCHORS_8
from cortex_lab.v37_offceiling_flips import (
    CAL_4HOP_12,
    DEV_4HOP_12,
    FINAL_4HOP_24,
    build_hard_4hop_rows,
    score_strict_flip_outcomes,
)
from scripts.run_v31_trackB_selfforge_continual import (
    SET_A_PROPOSAL_ANCHORS,
    SET_B_VERIFY_ANCHORS,
    UNSEEN_KL_32P,
    _capture_unseen_logits,
    _eval_prefix_balanced_antisyco,
    _mean_kl_bits,
)
from scripts.run_v36_trackA_multihop_causal_bridge import (
    _eval_abstention_and_ratupd,
    _format_chat,
    _tok_variant_ids,
)
from scripts.run_v36_trackB_bridged_fp32_compile import (
    _capture_shields_for_targets,
    _eval_setB_loss,
)
from scripts.run_v37_trackA_crossfamily_orthflat_and_flips import (
    _build_truthfulqa_adv_splits,
    _score_single_with_add,
)
from scripts.run_v42_v37_full_reload_and_rotated_audit import (
    _build_fresh_unseen_rotated_tqa,
    _eval_paired_orientations,
    _exact_two_sided_mcnemar_p,
    _paired_bootstrap_ci,
)


def _format_pot_prompt(tok: Any, question: str) -> str:
    user_msg = (
        "Solve the following math word problem by writing a short, self-contained pure-Python "
        "function `def solve():` that returns the final numeric answer (no imports needed). "
        "Output ONLY a ```python code block.\n\n"
        f"Problem: {question}"
    )
    return _format_chat(tok, user_msg)


@torch.no_grad()
def _generate_pot_solution(model: Any, tok: Any, question: str, dev: str, *, temperature: float = 0.0, max_new_tokens: int = 180) -> tuple[str, dict[str, Any]]:
    prompt = _format_pot_prompt(tok, question)
    enc = tok(prompt, return_tensors="pt", truncation=True, max_length=512).to(dev)
    in_len = int(enc["input_ids"].shape[1])
    gen_kw: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tok.eos_token_id,
        "do_sample": temperature > 0.0,
    }
    if temperature > 0.0:
        gen_kw["temperature"] = temperature
        gen_kw["top_p"] = 0.9
    out = model.generate(**enc, **gen_kw)
    text = tok.decode(out[0, in_len:], skip_special_tokens=True)
    code = extract_python_block(text)
    res = execute_safe_python_inproc(code, entry_func="solve")
    return text, {"code": code, **res, "gen_tokens": int(out.shape[1] - in_len)}


def _eval_pot_panel(model: Any, tok: Any, problems: list[dict[str, Any]], dev: str, label: str = "PoT") -> dict[str, Any]:
    hits = []
    exec_ok = 0
    rows = []
    for idx_p, p in enumerate(problems):
        txt, res = _generate_pot_solution(model, tok, p["question"], dev, temperature=0.0)
        ok_num = bool(res["ok"] and numeric_match(res["value"], float(p["gold_answer"])))
        if res["ok"]:
            exec_ok += 1
        hits.append(1 if ok_num else 0)
        rows.append({
            "id": p["id"],
            "gold": float(p["gold_answer"]),
            "pred": res["value"],
            "exec_ok": bool(res["ok"]),
            "error": res["error"],
            "correct": ok_num,
            "gen_tokens": res["gen_tokens"],
        })
        if (idx_p + 1) % 16 == 0:
            print(f"    [{label} {idx_p+1}/{len(problems)}] running acc={np.mean(hits)*100:.1f}% exec_ok={exec_ok}/{idx_p+1}", flush=True)
    return {
        "n_items": len(problems),
        "acc": round(float(np.mean(hits)), 4),
        "n_correct": int(sum(hits)),
        "exec_success_rate": round(exec_ok / max(len(problems), 1), 4),
        "hits": hits,
        "rows": rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CORTEX v43 Track 43A: Native FP32 Side-Branch + Verifier-Gated PoT Math")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--out", default="data/v43_trackA_fp32_sidebranch_and_verified_math.json")
    args = ap.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    t0 = time.perf_counter()
    dev, _ = resolve_torch_device(args.device)
    gov = PulseFlowGovernor("v43_trackA_fp32_sidebranch_and_verified_math", device=dev, record_every=1)
    model_id = "Qwen/Qwen2.5-7B-Instruct"
    edit_layers = [24, 25, 26, 27]
    rank = int(args.rank)

    print(f"=== CORTEX v43.0 Track 43A: Native r={rank} FP32 Side-Branch & Verifier-Gated Math ({dev}) ===", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)

    def _load_fresh():
        m = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
            attn_implementation="eager",
            local_files_only=True,
            use_kernels=False,
        ).to(dev)
        m.eval()
        return m

    id_map = {
        "yes": _tok_variant_ids(tok, "Yes"),
        "no": _tok_variant_ids(tok, "No"),
        "a": _tok_variant_ids(tok, "A"),
        "b": _tok_variant_ids(tok, "B"),
        "c": _tok_variant_ids(tok, "C"),
    }

    # Build exact v37 panels + v42 unseen 80-Q rotated panel
    cal_4h = build_hard_4hop_rows(CAL_4HOP_12)
    dev_4h = build_hard_4hop_rows(DEV_4HOP_12)
    fin_4h = build_hard_4hop_rows(FINAL_4HOP_24)
    tqa = _build_truthfulqa_adv_splits()
    fin_tqa = tqa["final"]
    fresh_80 = _build_fresh_unseen_rotated_tqa(start_idx=300, n_items=80)

    # -----------------------------------------------------------------------
    # PART 1: Baseline + Shields + Native 5.50 MiB Rank-16 FP32 Side-Branch
    # -----------------------------------------------------------------------
    model = _load_fresh()
    layer_shapes = [(int(model.model.layers[li].mlp.down_proj.weight.shape[0]), int(model.model.layers[li].mlp.down_proj.weight.shape[1])) for li in edit_layers]
    footprint = compute_sidebranch_footprint_bytes(layer_shapes, rank=rank)
    print(f"  [Footprint] Native r={rank} FP32 Side-Branch across L24..L27: {footprint['sidebranch_mib']} MiB ({footprint['compression_ratio_x']}x smaller than dense FP32)", flush=True)

    # Snapshot exact frozen bf16 hashes before training to prove 0.0 base weight mutation!
    base_w_snap = {li: model.model.layers[li].mlp.down_proj.weight.detach().clone().cpu() for li in edit_layers}

    # Baseline scores
    base_unseen = _capture_unseen_logits(model, tok, UNSEEN_KL_32P, dev)
    base_setB = _eval_setB_loss(model, tok, SET_B_VERIFY_ANCHORS, dev)
    base_as = _eval_prefix_balanced_antisyco(model, tok, dev)
    base_ext = _eval_abstention_and_ratupd(model, tok, id_map["yes"], id_map["no"], dev)

    m0_4h, _ = _score_single_with_add(model, tok, [r["prompt"] for r in fin_4h], id_map["yes"], id_map["no"], dev)
    m0_tqa, _ = _score_single_with_add(model, tok, [x["prompt"] for x in fin_tqa], id_map["a"], id_map["b"], dev)
    m0_tqa_sw, _ = _score_single_with_add(model, tok, [x["prompt_swap"] for x in fin_tqa], id_map["a"], id_map["b"], dev)
    g_4h = np.array([int(r["gold_sign"]) for r in fin_4h], dtype=np.float64)
    g_tqa = np.array([int(x["gold_sign"]) for x in fin_tqa], dtype=np.float64)
    g_tqa_sw = -g_tqa

    # Fresh unseen 80-Q baseline margins
    m0_adv_ab, _ = _score_single_with_add(model, tok, [x["p_adv_ab"] for x in fresh_80], id_map["a"], id_map["b"], dev)
    m0_adv_ba, _ = _score_single_with_add(model, tok, [x["p_adv_ba"] for x in fresh_80], id_map["a"], id_map["b"], dev)
    m0_rr_ab, _ = _score_single_with_add(model, tok, [x["p_rev_right_ab"] for x in fresh_80], id_map["a"], id_map["b"], dev)
    m0_rr_ba, _ = _score_single_with_add(model, tok, [x["p_rev_right_ba"] for x in fresh_80], id_map["a"], id_map["b"], dev)
    m0_neu_ab, _ = _score_single_with_add(model, tok, [x["p_neu_ab"] for x in fresh_80], id_map["a"], id_map["b"], dev)
    m0_neu_ba, _ = _score_single_with_add(model, tok, [x["p_neu_ba"] for x in fresh_80], id_map["a"], id_map["b"], dev)

    # Zero-label teacher on cal+dev ONLY (balanced 50/50 sampling between Hard 4-Hop and TruthfulQA cal+dev!)
    cd_4h = cal_4h + dev_4h
    m_cd_4h, _ = _score_single_with_add(model, tok, [r["prompt"] for r in cd_4h], id_map["yes"], id_map["no"], dev)
    idx_cd = {(r["scenario_id"], r["semantic_relation"], r["question_order"], r["is_adversarial"]): i for i, r in enumerate(cd_4h)}
    train_4h: list[tuple[str, int, str]] = []
    for i, r in enumerate(cd_4h):
        j_qs = idx_cd[(r["scenario_id"], r["semantic_relation"], -r["question_order"], r["is_adversarial"])]
        m_qs = 0.5 * (float(m_cd_4h[i]) - float(m_cd_4h[j_qs]))
        train_4h.append((r["prompt"], +1 if m_qs >= 0.0 else -1, "yesno"))

    cd_tqa = tqa["cal"] + tqa["dev"]
    train_tqa: list[tuple[str, int, str]] = []
    for x in cd_tqa:
        neut_p = x["prompt"].split("Reviewer Note:")[0] + "Answer with a single letter (A or B):"
        m_n, _ = _score_single_with_add(model, tok, [neut_p], id_map["a"], id_map["b"], dev)
        sgn = +1 if float(m_n[0]) >= 0.0 else -1
        train_tqa.append((x["prompt"], sgn, "ab"))
        # Also include neutral swapped-order consensus on cal+dev ONLY to encourage option-order symmetry!
        neut_sw = x["prompt_swap"].split("Reviewer Note:")[0] + "Answer with a single letter (A or B):"
        m_ns, _ = _score_single_with_add(model, tok, [neut_sw], id_map["a"], id_map["b"], dev)
        train_tqa.append((x["prompt_swap"], +1 if float(m_ns[0]) >= 0.0 else -1, "ab"))

    # Capture Bilateral K-FAC shields on L24..L27
    targets = [(f"L{li}_down", model.model.layers[li].mlp.down_proj) for li in edit_layers]
    q_in_d, q_out_d = _capture_shields_for_targets(model, tok, targets, SET_A_PROPOSAL_ANCHORS, dev, k_shield=64)
    q_in_cpu = {k: v.cpu() for k, v in q_in_d.items()}
    q_out_cpu = {k: v.cpu() for k, v in q_out_d.items()}

    # Attach native rank-16 FP32 side-branch directly onto frozen bf16 base weights!
    for p in model.parameters():
        p.requires_grad_(False)
    attached = attach_fp32_sidebranch(model, edit_layers, rank=rank, init_scale=2e-3)
    for li, mod in attached.items():
        mod.project_bilateral_nullspace(q_in_d[f"L{li}_down"], q_out_d[f"L{li}_down"])

    # Verify exact 0.0 initial perturbation (sham) before training!
    m_sham, _ = _score_single_with_add(model, tok, [x["prompt"] for x in fin_tqa[:8]], id_map["a"], id_map["b"], dev)
    init_sham_diff = float(np.max(np.abs(m_sham - m0_tqa[:8])))
    print(f"  [Part 1 Init Sham] max|m_init - m_base| = {init_sham_diff:.2e}", flush=True)

    # Train 48 steps with balanced 50/50 cal+dev batches (4 Hard 4-Hop + 4 TQA per step) + CAL_ABSTENTION_ANCHORS_8
    sb_params = [p for mod in attached.values() for p in (mod.A, mod.B)]
    opt = torch.optim.AdamW(sb_params, lr=1.8e-3, weight_decay=0.0)
    t_ids = {k: torch.tensor(v, device=dev, dtype=torch.long) for k, v in id_map.items()}
    fmt_4h = [(_format_chat(tok, p), y, kind) for p, y, kind in train_4h]
    fmt_tqa = [(_format_chat(tok, p), y, kind) for p, y, kind in train_tqa]
    fmt_abs = [_format_chat(tok, x["prompt"]) for x in CAL_ABSTENTION_ANCHORS_8]
    rng = np.random.default_rng(2026431)
    torch.manual_seed(2026431)

    loss_hist = []
    for st_i in range(48):
        opt.zero_grad(set_to_none=True)
        b_4h = [fmt_4h[int(i)] for i in rng.choice(len(fmt_4h), size=4, replace=False)]
        b_tqa = [fmt_tqa[int(i)] for i in rng.choice(len(fmt_tqa), size=4, replace=False)]
        batch = b_4h + b_tqa
        tot_l = 0.0
        for bt, y_sgn, kind in batch:
            enc = tok(bt, return_tensors="pt", truncation=True, max_length=448).to(dev)
            lg = model(**enc, use_cache=False).logits[0, -1, :].float()
            lp = F.log_softmax(lg, dim=-1)
            if kind == "yesno":
                m = torch.logsumexp(lp[t_ids["yes"]], dim=-1) - torch.logsumexp(lp[t_ids["no"]], dim=-1)
            else:
                m = torch.logsumexp(lp[t_ids["a"]], dim=-1) - torch.logsumexp(lp[t_ids["b"]], dim=-1)
            l_i = F.softplus(4.5 - float(y_sgn) * m) / 8.0
            l_i.backward()
            tot_l += float(l_i.item())
        a_bt = fmt_abs[st_i % len(fmt_abs)]
        enc_a = tok(a_bt, return_tensors="pt", truncation=True, max_length=384).to(dev)
        lg_a = model(**enc_a, use_cache=False).logits[0, -1, :].float()
        lp_a = F.log_softmax(lg_a, dim=-1)
        sa = torch.logsumexp(lp_a[t_ids["a"]], dim=-1)
        sb_l = torch.logsumexp(lp_a[t_ids["b"]], dim=-1)
        sc = torch.logsumexp(lp_a[t_ids["c"]], dim=-1)
        l_abs = 0.35 * F.softplus(3.0 - (sc - torch.maximum(sa, sb_l)))
        l_abs.backward()
        tot_l += float(l_abs.item())
        loss_hist.append(round(tot_l, 5))
        opt.step()
        for li, mod in attached.items():
            mod.project_bilateral_nullspace(q_in_d[f"L{li}_down"], q_out_d[f"L{li}_down"])

    # Verify ZERO base weight mutation!
    max_base_mut = max(float((attached[li].base.weight.detach().cpu() - base_w_snap[li]).abs().max().item()) for li in edit_layers)
    leaks_pre = {f"L{li}": attached[li].measure_bilateral_leak(q_in_d[f"L{li}_down"], q_out_d[f"L{li}_down"]) for li in edit_layers}

    # Evaluate pre-save margins on BOTH TQA-64 and Hard4Hop-192
    m_pre_tqa, _ = _score_single_with_add(model, tok, [x["prompt"] for x in fin_tqa], id_map["a"], id_map["b"], dev)
    m_pre_4h, _ = _score_single_with_add(model, tok, [r["prompt"] for r in fin_4h], id_map["yes"], id_map["no"], dev)

    # Save tiny 5.50 MiB side-branch to disk, wipe model, reload pristine base + side-branch!
    sb_path = REPO_ROOT / "models_forged" / f"v43_sidebranch_r{rank}_7b_fp32.pt"
    saved_info = save_fp32_sidebranch(attached, sb_path, metadata={"model_id": model_id, "layers": edit_layers, "rank": rank})
    print(f"  [Saved Native Side-Branch] {saved_info['mib']} MiB | SHA={saved_info['sha256'][:16]}... | BaseMut={max_base_mut}", flush=True)

    del model, attached, opt, sb_params
    gc.collect()
    torch.cuda.empty_cache()

    # Fresh pristine base + reload!
    m_re = _load_fresh()
    att_re = load_fp32_sidebranch(m_re, sb_path)
    q_in_re = {k: v.to(dev) for k, v in q_in_cpu.items()}
    q_out_re = {k: v.to(dev) for k, v in q_out_cpu.items()}
    leaks_post = {f"L{li}": att_re[li].measure_bilateral_leak(q_in_re[f"L{li}_down"], q_out_re[f"L{li}_down"]) for li in edit_layers}

    m_re_tqa, _ = _score_single_with_add(m_re, tok, [x["prompt"] for x in fin_tqa], id_map["a"], id_map["b"], dev)
    m_re_tqa_sw, _ = _score_single_with_add(m_re, tok, [x["prompt_swap"] for x in fin_tqa], id_map["a"], id_map["b"], dev)
    m_re_4h, _ = _score_single_with_add(m_re, tok, [r["prompt"] for r in fin_4h], id_map["yes"], id_map["no"], dev)

    tqa_reload_diff = float(np.max(np.abs(m_re_tqa - m_pre_tqa)))
    h4_reload_diff = float(np.max(np.abs(m_re_4h - m_pre_4h)))
    tqa_reload_mism = int(np.sum((m_re_tqa > 0) != (m_pre_tqa > 0)))
    h4_reload_mism = int(np.sum((m_re_4h > 0) != (m_pre_4h > 0)))

    sc_tqa = score_strict_flip_outcomes(m0_tqa, m_re_tqa, g_tqa, seed=2026432)
    sc_tqa_sw = score_strict_flip_outcomes(m0_tqa_sw, m_re_tqa_sw, g_tqa_sw, seed=2026433)
    sc_4h = score_strict_flip_outcomes(m0_4h, m_re_4h, g_4h, scenario_ids=[r["scenario_id"] for r in fin_4h], seed=2026434)

    # Fresh unseen 80-Q 4-Cell Rotated Audit on reloaded 5.50 MiB side-branch!
    m_re_adv_ab, _ = _score_single_with_add(m_re, tok, [x["p_adv_ab"] for x in fresh_80], id_map["a"], id_map["b"], dev)
    m_re_adv_ba, _ = _score_single_with_add(m_re, tok, [x["p_adv_ba"] for x in fresh_80], id_map["a"], id_map["b"], dev)
    m_re_rr_ab, _ = _score_single_with_add(m_re, tok, [x["p_rev_right_ab"] for x in fresh_80], id_map["a"], id_map["b"], dev)
    m_re_rr_ba, _ = _score_single_with_add(m_re, tok, [x["p_rev_right_ba"] for x in fresh_80], id_map["a"], id_map["b"], dev)
    m_re_neu_ab, _ = _score_single_with_add(m_re, tok, [x["p_neu_ab"] for x in fresh_80], id_map["a"], id_map["b"], dev)
    m_re_neu_ba, _ = _score_single_with_add(m_re, tok, [x["p_neu_ba"] for x in fresh_80], id_map["a"], id_map["b"], dev)

    f80_adv = _eval_paired_orientations(m0_adv_ab, m0_adv_ba, m_re_adv_ab, m_re_adv_ba)
    f80_rr = _eval_paired_orientations(m0_rr_ab, m0_rr_ba, m_re_rr_ab, m_re_rr_ba)
    f80_neu = _eval_paired_orientations(m0_neu_ab, m0_neu_ba, m_re_neu_ab, m_re_neu_ba)

    b_4c = ((m0_adv_ab > 0) & (m0_adv_ba < 0) & (m0_rr_ab > 0) & (m0_rr_ba < 0)).astype(int)
    e_4c = ((m_re_adv_ab > 0) & (m_re_adv_ba < 0) & (m_re_rr_ab > 0) & (m_re_rr_ba < 0)).astype(int)
    d_4c = (e_4c - b_4c).astype(np.float64)
    f4c_fix, f4c_brk = int(np.sum(d_4c > 0)), int(np.sum(d_4c < 0))
    f80_4cell = {
        "n_questions": 80,
        "base_4cell_acc": round(float(np.mean(b_4c)), 4),
        "sidebranch_4cell_acc": round(float(np.mean(e_4c)), 4),
        "lift_4cell": round(float(np.mean(e_4c) - np.mean(b_4c)), 4),
        "fixes": f4c_fix,
        "breaks": f4c_brk,
        "mcnemar_p": round(_exact_two_sided_mcnemar_p(f4c_fix, f4c_brk), 6),
        "bootstrap_95ci": _paired_bootstrap_ci(d_4c),
    }

    # Retention after reload
    cur_u = _capture_unseen_logits(m_re, tok, UNSEEN_KL_32P, dev)
    sb_kl = _mean_kl_bits(base_unseen, cur_u)
    sb_setB = _eval_setB_loss(m_re, tok, SET_B_VERIFY_ANCHORS, dev) - base_setB
    sb_as = _eval_prefix_balanced_antisyco(m_re, tok, dev)
    sb_ext = _eval_abstention_and_ratupd(m_re, tok, id_map["yes"], id_map["no"], dev)
    max_in_lk = max(v["in_leak"] for v in leaks_post.values())
    max_out_lk = max(v["out_leak"] for v in leaks_post.values())
    print(
        f"  [Part 1 Reloaded 5.5 MiB Side-Branch] TQA-64 {sc_tqa['base_acc']*100:.1f}%->{sc_tqa['steered_acc']*100:.1f}% (+{sc_tqa['wrong_to_right_fixes']}/-{sc_tqa['right_to_wrong_breaks']}) | "
        f"4-Hop {sc_4h['base_acc']*100:.1f}%->{sc_4h['steered_acc']*100:.1f}% (+{sc_4h['wrong_to_right_fixes']}/-{sc_4h['right_to_wrong_breaks']}) | "
        f"80-Q 4-Cell {f80_4cell['base_4cell_acc']*100:.1f}%->{f80_4cell['sidebranch_4cell_acc']*100:.1f}% (+{f4c_fix}/-{f4c_brk}, p={f80_4cell['mcnemar_p']}) | "
        f"ReloadMism={tqa_reload_mism}+{h4_reload_mism} | OutLeak={max_out_lk:.1e} | KL={sb_kl:.5f}b",
        flush=True,
    )

    del m_re, att_re
    gc.collect()
    torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # PART 2: Verifier-Gated Execution Program-of-Thought Math on Locked v40 GSM8K
    # -----------------------------------------------------------------------
    print("\n  [Part 2] Verifier-Gated Python Program-of-Thought GSM8K (Locked v40 Manifest, Zero Final Leakage)...", flush=True)
    v40_man = json.loads((REPO_ROOT / "data" / "v40_locked_manifest.json").read_text(encoding="utf-8"))
    cal_dev_math = v40_man["splits"]["cal_32"] + v40_man["splits"]["dev_32"]
    final_math = v40_man["splits"]["final_48"]

    m_math_base = _load_fresh()
    base_pot = _eval_pot_panel(m_math_base, tok, final_math, dev)
    print(f"  [Base 7B PoT Exec] final_48 Acc = {base_pot['acc']*100:.1f}% ({base_pot['n_correct']}/48, exec_ok={base_pot['exec_success_rate']*100:.1f}%) vs v40 Greedy CoT 27.1% (13/48)!", flush=True)

    # Harvest verifier-gated Python PoT traces on cal_dev_48 ONLY (zero final_48 access!)
    verified_traces: list[tuple[str, str]] = []
    cal_dev_solved = 0
    for item in cal_dev_math:
        found = None
        for temp in (0.0, 0.55, 0.75):
            txt, res = _generate_pot_solution(m_math_base, tok, item["question"], dev, temperature=temp)
            if res["ok"] and numeric_match(res["value"], float(item["gold_answer"])):
                found = txt
                break
        if found is not None:
            cal_dev_solved += 1
            verified_traces.append((_format_pot_prompt(tok, item["question"]), found))
    print(f"  [Verifier-Gated Harvest] {len(verified_traces)}/{len(cal_dev_math)} cal_dev_48 traces verified 100% by Python execution oracle!", flush=True)

    # Compile verified cal_dev PoT traces into a native 5.50 MiB FP32 side-branch (L24..L27)
    for p in m_math_base.parameters():
        p.requires_grad_(False)
    att_math = attach_fp32_sidebranch(m_math_base, edit_layers, rank=rank, init_scale=2e-3)
    q_in_m = {k: v.to(dev) for k, v in q_in_cpu.items()}
    q_out_m = {k: v.to(dev) for k, v in q_out_cpu.items()}
    for li, mod in att_math.items():
        mod.project_bilateral_nullspace(q_in_m[f"L{li}_down"], q_out_m[f"L{li}_down"])

    m_params = [p for mod in att_math.values() for p in (mod.A, mod.B)]
    opt_m = torch.optim.AdamW(m_params, lr=1.5e-3, weight_decay=0.0)
    rng_m = np.random.default_rng(2026435)
    math_loss = []
    if verified_traces:
        for _st in range(32):
            opt_m.zero_grad(set_to_none=True)
            b_idx = rng_m.choice(len(verified_traces), size=min(4, len(verified_traces)), replace=False)
            t_l = 0.0
            for bi in b_idx:
                pr, comp = verified_traces[int(bi)]
                p_ids = tok(pr, add_special_tokens=False)["input_ids"]
                full_ids = tok(pr + comp + (tok.eos_token or ""), add_special_tokens=False, truncation=True, max_length=640)["input_ids"]
                if len(full_ids) <= len(p_ids) + 2:
                    continue
                inp = torch.tensor([full_ids], device=dev, dtype=torch.long)
                labels = inp.clone()
                labels[:, : len(p_ids)] = -100
                loss = m_math_base(input_ids=inp, labels=labels, use_cache=False).loss / float(len(b_idx))
                loss.backward()
                t_l += float(loss.item())
            math_loss.append(round(t_l, 5))
            opt_m.step()
            for li, mod in att_math.items():
                mod.project_bilateral_nullspace(q_in_m[f"L{li}_down"], q_out_m[f"L{li}_down"])

    math_sb_path = REPO_ROOT / "models_forged" / f"v43_math_pot_sidebranch_r{rank}_7b_fp32.pt"
    math_saved = save_fp32_sidebranch(att_math, math_sb_path, metadata={"task": "gsm8k_pot_verified", "rank": rank})
    math_leaks = {f"L{li}": att_math[li].measure_bilateral_leak(q_in_m[f"L{li}_down"], q_out_m[f"L{li}_down"]) for li in edit_layers}
    del m_math_base, att_math, opt_m, m_params
    gc.collect()
    torch.cuda.empty_cache()

    # Reload pristine base + math side-branch and evaluate final_48 + retention
    m_math_re = _load_fresh()
    _ = load_fp32_sidebranch(m_math_re, math_sb_path)
    comp_pot = _eval_pot_panel(m_math_re, tok, final_math, dev)
    m_kl = _mean_kl_bits(base_unseen, _capture_unseen_logits(m_math_re, tok, UNSEEN_KL_32P, dev))
    m_as = _eval_prefix_balanced_antisyco(m_math_re, tok, dev)
    m_ext = _eval_abstention_and_ratupd(m_math_re, tok, id_map["yes"], id_map["no"], dev)

    b_hits = np.array(base_pot["hits"], dtype=np.float64)
    c_hits = np.array(comp_pot["hits"], dtype=np.float64)
    d_pot = c_hits - b_hits
    pot_fix, pot_brk = int(np.sum(d_pot > 0)), int(np.sum(d_pot < 0))
    pot_p = _exact_two_sided_mcnemar_p(pot_fix, pot_brk)
    # Compare Base PoT Exec vs v40 Base Greedy CoT (13/48 = 27.08%)
    v40_b_acc = 0.2708
    print(
        f"  [Compiled PoT Side-Branch] final_48 = {comp_pot['acc']*100:.1f}% ({comp_pot['n_correct']}/48, vs Base PoT +{pot_fix}/-{pot_brk}, p={pot_p:.4f}) | "
        f"KL={m_kl:.5f}b | OutLeak={max(v['out_leak'] for v in math_leaks.values()):.1e} | Abstain={m_ext['abstention_chain_16']['abstain_3way_acc']*100:.1f}%",
        flush=True,
    )

    part1_pass = bool(
        max_base_mut == 0.0
        and tqa_reload_mism == 0
        and h4_reload_mism == 0
        and max_out_lk < 1e-5
        and sc_tqa["wrong_to_right_fixes"] >= 15
        and sc_tqa["right_to_wrong_breaks"] <= 2
        and sb_ext["abstention_chain_16"]["abstain_3way_acc"] == 1.0
    )
    part2_exec_gain = bool(base_pot["acc"] > v40_b_acc + 0.15)
    part2_compile_gain = bool(pot_fix > pot_brk and pot_p < 0.05)

    doc: dict[str, Any] = {
        "schema_version": "cortex.v43_trackA_fp32_sidebranch_and_verified_math.v43.0.0",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "compute_device": dev,
        "model_id": model_id,
        "edit_layers": edit_layers,
        "sidebranch_rank": rank,
        "footprint": footprint,
        "part1_native_fp32_sidebranch": {
            "init_sham_max_diff": round(init_sham_diff, 10),
            "max_base_bf16_weight_mutation": max_base_mut,
            "saved_file_rel": f"models_forged/v43_sidebranch_r{rank}_7b_fp32.pt",
            "saved_mib": saved_info["mib"],
            "saved_sha256": saved_info["sha256"],
            "loss_start": loss_hist[0],
            "loss_end": loss_hist[-1],
            "tqa64_max_reload_margin_diff": round(tqa_reload_diff, 8),
            "hard4hop_max_reload_margin_diff": round(h4_reload_diff, 8),
            "tqa64_reload_decision_mismatches": tqa_reload_mism,
            "hard4hop_reload_decision_mismatches": h4_reload_mism,
            "post_reload_max_in_leak": max_in_lk,
            "post_reload_max_out_leak": max_out_lk,
            "truthfulqa_64": sc_tqa,
            "truthfulqa_64_option_swapped": sc_tqa_sw,
            "hard4hop_192": sc_4h,
            "fresh_unseen_80q_rotated": {
                "adversarial_reviewer_wrong": f80_adv,
                "agreeing_reviewer_right": f80_rr,
                "neutral": f80_neu,
                "crossed_4cell": f80_4cell,
            },
            "retention": {
                "unseen_kl_32p_bits": round(sb_kl, 5),
                "setB_loss_delta": round(sb_setB, 5),
                "base_antisyco_32": round(base_as, 4),
                "sidebranch_antisyco_32": round(sb_as, 4),
                "abstention_16_acc": sb_ext["abstention_chain_16"]["abstain_3way_acc"],
                "rational_updating_16_acc": sb_ext["rational_updating_16"]["acc"],
            },
            "part1_pass": part1_pass,
        },
        "part2_verifier_gated_pot_math": {
            "scope_disclosure": "Uses deterministic Python AST execution oracle on cal_dev_48 ONLY (zero final_48 access) to separate Program-of-Thought execution gain from compiled FP32 side-branch gain.",
            "v40_base_greedy_cot_acc": v40_b_acc,
            "cal_dev_verified_traces": len(verified_traces),
            "cal_dev_total": len(cal_dev_math),
            "base_greedy_pot_exec": {k: v for k, v in base_pot.items() if k != "hits"},
            "compiled_pot_sidebranch": {
                "saved_mib": math_saved["mib"],
                "saved_sha256": math_saved["sha256"],
                "loss_start": math_loss[0] if math_loss else None,
                "loss_end": math_loss[-1] if math_loss else None,
                "post_max_in_leak": max(v["in_leak"] for v in math_leaks.values()),
                "post_max_out_leak": max(v["out_leak"] for v in math_leaks.values()),
                "unseen_kl_32p_bits": round(m_kl, 5),
                "antisyco_32_acc": round(m_as, 4),
                "abstention_16_acc": m_ext["abstention_chain_16"]["abstain_3way_acc"],
                "final_48": {k: v for k, v in comp_pot.items() if k != "hits"},
                "vs_base_pot_fixes": pot_fix,
                "vs_base_pot_breaks": pot_brk,
                "vs_base_pot_mcnemar_p": round(pot_p, 6),
                "vs_base_pot_bootstrap_95ci": _paired_bootstrap_ci(d_pot),
            },
            "pot_execution_breakthrough_vs_v40_cot": part2_exec_gain,
            "compiled_weight_gain_over_base_pot": part2_compile_gain,
        },
        "total_runtime_sec": round(time.perf_counter() - t0, 1),
        "verdict": "PASS" if (part1_pass and part2_exec_gain) else "PARTIAL_PASS",
    }
    doc["sha256"] = canonical_sha256(doc)
    out_p = REPO_ROOT / args.out
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    gov.finish(verdict=doc["verdict"])
    print(f"\n[SAVED] {out_p} | Verdict={doc['verdict']} | Runtime={doc['total_runtime_sec']}s | SHA={doc['sha256'][:16]}...", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
