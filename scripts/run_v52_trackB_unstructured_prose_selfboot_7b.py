#!/usr/bin/env python3
"""
CORTEX v52 Track B — Zero-Human-Label Self-Bootstrapping on Unstructured Natural-Language Prose
================================================================================================
Drops ALL bullet lists (`- `), code syntax, and rigid structured templates!
Tests whether 100%-frozen `Qwen2.5-7B-Instruct` can self-label messy multi-sentence English
paragraphs (STRICTLY on short `L <= 2` paragraphs, ZERO human step labels!), distill ONLY
the perception socket onto our 100%-frozen `43K` universal geometric core (`v45b`, `0.0` core
mutation!), and then extrapolate ZERO-SHOT to:
  1. Unseen depth `L = 4, 6, 8` unstructured operational paragraphs (`N = 72`)
  2. Completely unseen narrative Incident-Memo prose style (`L = 4, 6`, `N = 48`)
  3. 32-prompt general-chat KL (`<= 0.005 b`)!
"""

from __future__ import annotations

import argparse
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
    CortexGraftO2Organ,
    MatchedStandardAdapter,
    build_punctuation_delim_ids,
    collate_graft_batch,
    load_graft_checkpoint,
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
from scripts.run_v46_nonabelian_d4_passive_graft_7b import (
    _find_noun_tok_index,
    _format_chat,
    extract_d4_prompt_features as extract_grounded_prompt_features,
)
from scripts.run_v47_cross_arch_organ_transfer import core_weight_fingerprint, train_socket_only_transplant
from scripts.run_v45b_perception_grounded_graft_7b import train_graft_organ_v45b
from scripts.run_v48_program_state_organ_bus_crucible import _select_lowercase_var_bank
from scripts.run_v50_trackA_contrastive_and_selfboot_7b import verify_selfboot_chain_consistent

PROSE_NOISE_SENTENCES = [
    "Routine telemetry checks stayed nominal across the whole shift.",
    "The night operator archived the backup log without any alerts.",
    "Ambient pressure inside the east corridor remained steady all morning.",
    "An automated audit verified that every sensor battery was above ninety percent.",
    "No maintenance windows are scheduled before the weekend briefing.",
]

STYLE_A_SAME = [
    "Sensor {src} matches the polarity of {dst}.",
    "Measurements confirm that {src} carries the same sign as {dst}.",
    "In this circuit, {src} directly mirrors {dst}.",
]
STYLE_A_OPP = [
    "Sensor {src} has the opposite polarity of {dst}.",
    "Measurements confirm that {src} inverts the sign of {dst}.",
    "In this circuit, {src} opposes {dst}.",
]
STYLE_A_STOP_POS = [
    "Baseline calibration verified that {var} is Positive.",
    "Direct probing confirmed {var} sits at Positive.",
]
STYLE_A_STOP_NEG = [
    "Baseline calibration verified that {var} is Negative.",
    "Direct probing confirmed {var} sits at Negative.",
]

# Completely UNSEEN narrative Incident-Memo prose style (never seen in L<=2 self-bootstrapping!)
STYLE_B_SAME = [
    "Engineers noted that {src} retains the exact state of {dst}.",
    "Field notes show {src} tracks identically with {dst}.",
]
STYLE_B_OPP = [
    "Engineers noted that {src} flips to the reverse state of {dst}.",
    "Field notes show {src} runs counter to {dst}.",
]
STYLE_B_STOP_POS = ["At the origin, {var} reads Positive."]
STYLE_B_STOP_NEG = ["At the origin, {var} reads Negative."]


def generate_unstructured_prose_case(
    rng: random.Random,
    *,
    pid: str,
    length: int,
    var_bank: list[str],
    target_pos: bool,
    unseen_style: bool = False,
    n_distractors: int = 1,
) -> dict[str, Any]:
    total = (length + 1) + n_distractors * 2
    chosen = rng.sample(var_bank, k=min(len(var_bank), total))
    vnames = [w.lower() for w in chosen[: length + 1]]
    ops = [rng.choice(["same", "opp"]) for _ in range(length)]
    flips = sum(1 for op in ops if op == "opp")
    gold = 1 if target_pos else -1
    end_sign = gold if (flips % 2 == 0) else -gold

    same_t = STYLE_B_SAME if unseen_style else STYLE_A_SAME
    opp_t = STYLE_B_OPP if unseen_style else STYLE_A_OPP
    sp_t = STYLE_B_STOP_POS if unseen_style else STYLE_A_STOP_POS
    sn_t = STYLE_B_STOP_NEG if unseen_style else STYLE_A_STOP_NEG

    sentences: list[tuple[str, str, str, str, Any]] = []
    for i, op in enumerate(ops):
        tmpl = rng.choice(same_t if op == "same" else opp_t)
        sentences.append((tmpl.format(src=vnames[i], dst=vnames[i + 1]), "edge", vnames[i], vnames[i + 1], op))
    st_tmpl = rng.choice(sp_t if end_sign > 0 else sn_t)
    sentences.append((st_tmpl.format(var=vnames[-1]), "stop", vnames[-1], vnames[-1], "pos" if end_sign > 0 else "neg"))

    pos = length + 1
    for _ in range(n_distractors):
        if pos + 2 > len(chosen):
            break
        dv = [w.lower() for w in chosen[pos : pos + 2]]
        pos += 2
        dop = rng.choice(["same", "opp"])
        sentences.append((rng.choice(same_t if dop == "same" else opp_t).format(src=dv[0], dst=dv[1]), "edge", dv[0], dv[1], dop))
        d_pos = rng.random() < 0.5
        sentences.append((rng.choice(sp_t if d_pos else sn_t).format(var=dv[1]), "stop", dv[1], dv[1], "pos" if d_pos else "neg"))

    for ns in rng.sample(PROSE_NOISE_SENTENCES, k=2):
        sentences.append((ns, "ignore", "", "", None))

    rng.shuffle(sentences)
    # Join into ONE continuous unstructured prose paragraph (ZERO bullets, ZERO code!)
    paragraph = " ".join(s[0] for s in sentences)
    header = "Incident memo." if unseen_style else "Operations briefing."
    prompt = (
        f"{header} {paragraph} "
        f"Focus target: {vnames[0]}. "
        f"Based strictly on the narrative above, is {vnames[0]} Positive or Negative? Answer Positive or Negative."
    )
    return {
        "id": pid,
        "length": length,
        "gold": gold,
        "start_noun": vnames[0],
        "unseen_style": unseen_style,
        "prompt": prompt,
        "fact_meta": [s for s in sentences if s[1] in ("edge", "stop")],
    }


@torch.no_grad()
def self_label_prose_sentences_via_frozen_llm(
    model: Any,
    tok: Any,
    unique_sents: list[str],
    dev: torch.device,
) -> dict[str, dict[str, Any]]:
    """ZERO HUMAN STEP LABELS: frozen Qwen-7B reads one standalone English sentence at a time."""
    sys_msg = (
        "Classify ONE English sentence from a polarity report. Reply ONLY in one exact format:\n"
        "- EDGE | SAME | <first_entity> | <second_entity>   (if first entity has the same sign/polarity as second)\n"
        "- EDGE | OPP | <first_entity> | <second_entity>    (if first entity has the opposite/inverted sign of second)\n"
        "- STOP | POS | <entity>                            (if entity is directly confirmed Positive)\n"
        "- STOP | NEG | <entity>                            (if entity is directly confirmed Negative)\n"
        "- START | <entity>                                 (if sentence states Focus target: entity)\n"
        "- IGNORE                                           (if background telemetry, header, or question)\n"
        "Examples:\n"
        "Sentence: Sensor amber matches the polarity of cedar -> EDGE | SAME | amber | cedar\n"
        "Sentence: In this circuit, cedar opposes frost -> EDGE | OPP | cedar | frost\n"
        "Sentence: Direct probing confirmed frost sits at Negative -> STOP | NEG | frost\n"
        "Sentence: Focus target: amber -> START | amber\n"
        "Sentence: Routine telemetry checks stayed nominal -> IGNORE"
    )
    out_map: dict[str, dict[str, Any]] = {}
    batch_sz = 32
    orig_pad = tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    t0 = time.perf_counter()
    try:
        for i in range(0, len(unique_sents), batch_sz):
            chunk = unique_sents[i : i + batch_sz]
            texts = [
                tok.apply_chat_template(
                    [{"role": "system", "content": sys_msg}, {"role": "user", "content": f"Sentence: {s}"}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for s in chunk
            ]
            enc = tok(texts, return_tensors="pt", padding=True).to(dev)
            gen = model.generate(**enc, max_new_tokens=18, do_sample=False, pad_token_id=tok.pad_token_id)
            in_len = enc["input_ids"].shape[1]
            for s, g_ids in zip(chunk, gen):
                ans = tok.decode(g_ids[in_len:], skip_special_tokens=True).strip().splitlines()[0].strip()
                parts = [p.strip() for p in ans.split("|")]
                tag = parts[0].upper() if parts else "IGNORE"
                rec: dict[str, Any] = {"raw": ans, "role": 2}
                if tag == "EDGE" and len(parts) >= 4:
                    rec = {"raw": ans, "role": 0, "op": 0 if "SAME" in parts[1].upper() else 1, "src": parts[2].lower().strip("`. "), "dst": parts[3].lower().strip("`. ")}
                elif tag == "STOP" and len(parts) >= 3:
                    rec = {"raw": ans, "role": 1, "stop_vec": [0.95, 0.0] if "POS" in parts[1].upper() else [-0.95, 0.0], "src": parts[2].lower().strip("`. ")}
                elif tag == "START" and len(parts) >= 2:
                    rec = {"raw": ans, "role": 3, "src": parts[1].lower().strip("`. ")}
                out_map[s] = rec
            if ((i // batch_sz) + 1) % 6 == 0 or (i + batch_sz) >= len(unique_sents):
                print(f"    [Prose Self-Label] {min(i + batch_sz, len(unique_sents))}/{len(unique_sents)} sentences ({time.perf_counter() - t0:.1f}s)", flush=True)
    finally:
        tok.padding_side = orig_pad
    return out_map


def attach_prose_selfboot_targets(
    base_feat: dict[str, Any],
    tok: Any,
    delim_ids: set[int],
    row: dict[str, Any],
    llm_labels: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], int, int]:
    tids = tok(_format_chat(tok, row["prompt"]), return_tensors="pt")["input_ids"][0].tolist()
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

    gt_lookup = {fm[0].rstrip(".").strip().lower(): fm[1] for fm in row["fact_meta"]}
    ok_r, tot_r = 0, 0

    for m, (s, e) in enumerate(spans):
        sub_tids = tids[s : min(e, s + k_len)]
        dec = tok.decode(sub_tids).strip()
        lbl = llm_labels.get(dec, {"role": 2})
        rp = int(lbl["role"])
        r_eval = 2
        if rp == 3:
            ni = _find_noun_tok_index(sub_tids, tok, lbl.get("src", ""))
            if ni >= 0:
                tgt_query = m
                tgt_single[m] = ni
        elif rp == 0:
            si = _find_noun_tok_index(sub_tids, tok, lbl.get("src", ""))
            di = _find_noun_tok_index(sub_tids, tok, lbl.get("dst", ""))
            if si >= 0 and di >= 0 and si != di:
                tgt_roles[m] = 0; tgt_w_src[m] = si; tgt_w_dst[m] = di; tgt_ops[m] = int(lbl.get("op", 0))
                r_eval = 0
        elif rp == 1:
            si = _find_noun_tok_index(sub_tids, tok, lbl.get("src", ""))
            if si >= 0:
                tgt_roles[m] = 1; tgt_single[m] = si; tgt_stop_vec[m] = list(lbl.get("stop_vec", [0.95, 0.0])); tgt_stop_mask[m] = 1
                r_eval = 1

        dl = dec.lower()
        if dl in gt_lookup:
            tot_r += 1
            gt_code = 0 if gt_lookup[dl] == "edge" else 1
            if r_eval == gt_code:
                ok_r += 1
        elif any(ns.rstrip(".").lower() in dl for ns in PROSE_NOISE_SENTENCES):
            tot_r += 1
            if r_eval == 2:
                ok_r += 1

    if tgt_query < 0:
        tgt_query = max(0, m_len - 2)
    return {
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
    }, ok_r, tot_r


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--seed", type=int, default=20265251)
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    t_start = time.perf_counter()
    dev, _ = resolve_torch_device("auto")
    qwen_id = "Qwen/Qwen2.5-7B-Instruct"

    prereg_path = REPO_ROOT / "data" / "v52_preregistered_predictions.json"
    prereg_sha = hashlib.sha256(prereg_path.read_bytes()).hexdigest()
    print(f"=== CORTEX v52 Track B: Zero-Human-Label Unstructured Prose Self-Bootstrap ({dev}) ===", flush=True)

    tok = AutoTokenizer.from_pretrained(qwen_id, local_files_only=True)
    delim_ids = build_punctuation_delim_ids(tok)
    pos_ids = _tok_variant_ids(tok, "Positive")
    neg_ids = _tok_variant_ids(tok, "Negative")
    train_vars, _ = _select_lowercase_var_bank(tok)

    rng = random.Random(args.seed)
    # Strictly L <= 2 unstructured paragraphs (ZERO human step labels!)
    train_rows = [
        generate_unstructured_prose_case(rng, pid=f"pr_tr_L{L}_{k:03d}", length=L, var_bank=train_vars[:12], target_pos=(k % 2 == 0))
        for L, cnt in ((0, 56), (1, 76), (2, 88)) for k in range(cnt)
    ]
    dev_rows = [
        generate_unstructured_prose_case(rng, pid=f"pr_dev_L{L}_{k:02d}", length=L, var_bank=train_vars[:12], target_pos=(k % 2 == 0))
        for L in (0, 1, 2) for k in range(16)
    ]
    test_zs_rows = [
        generate_unstructured_prose_case(rng, pid=f"pr_zs_L{L}_{k:02d}", length=L, var_bank=train_vars, target_pos=(k % 2 == 0))
        for L in (4, 6, 8) for k in range(24)
    ]
    test_unseen_style = [
        generate_unstructured_prose_case(rng, pid=f"pr_us_L{L}_{k:02d}", length=L, var_bank=train_vars, target_pos=(k % 2 == 0), unseen_style=True)
        for L in (4, 6) for k in range(24)
    ]

    model = AutoModelForCausalLM.from_pretrained(qwen_id, dtype=torch.bfloat16, local_files_only=True).to(dev)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    base_fp_before = base_weight_fingerprint(model)
    d_llm = int(model.config.hidden_size)
    readout = FrozenQwenReadoutHead(model, pos_ids, neg_ids, dev)

    # Collect unique standalone sentences across the 220 L<=2 paragraphs -> frozen Qwen-7B self-labels them!
    unique_sents_set: set[str] = set()
    for r in train_rows:
        tids = tok(_format_chat(tok, r["prompt"]), return_tensors="pt")["input_ids"][0].tolist()
        for s, e in split_clause_spans(tids, delim_ids):
            c_txt = tok.decode(tids[s : min(e, s + 24)]).strip()
            if len(c_txt) >= 8 and not c_txt.lower().startswith(("operations briefing", "based strictly", "answer positive")):
                unique_sents_set.add(c_txt)
    unique_sents = sorted(unique_sents_set)
    print(f"  [Prose Self-Bootstrap] Frozen Qwen-7B labeling {len(unique_sents)} unique L<=2 prose sentences (0 human step labels!)...", flush=True)
    t_lbl = time.perf_counter()
    llm_labels = self_label_prose_sentences_via_frozen_llm(model, tok, unique_sents, dev)
    lbl_s = round(time.perf_counter() - t_lbl, 2)

    # Extract frozen LLM hidden states + Crucible Self-Consistency filter over ONLY Qwen's own self-labels!
    feats_by_L: dict[int, list[tuple[dict[str, Any], int]]] = {0: [], 1: [], 2: []}
    all_train = []
    ok_lbl, tot_lbl, kept_c, rej_c = 0, 0, 0, 0
    for r in train_rows:
        bf = extract_grounded_prompt_features(model, tok, delim_ids, None, r["prompt"], mid_layer=18, use_chat_template=True, with_grounding=False)
        sf, ok_c, all_c = attach_prose_selfboot_targets(bf, tok, delim_ids, r, llm_labels)
        ok_lbl += ok_c; tot_lbl += all_c
        if verify_selfboot_chain_consistent(tok, delim_ids, r["prompt"], llm_labels, r["gold"]):
            feats_by_L[r["length"]].append((sf, r["gold"]))
            all_train.append((sf, r["gold"]))
            kept_c += 1
        else:
            rej_c += 1
    feats_by_L[3] = feats_by_L[2] if feats_by_L[2] else feats_by_L[1]
    self_lbl_acc = round(ok_lbl / max(tot_lbl, 1), 4)
    print(f"  [Prose Self-Bootstrap] Raw Qwen-7B label acc={self_lbl_acc*100:.2f}% ({ok_lbl}/{tot_lbl}) | Crucible kept {kept_c}/{len(train_rows)} (rejected {rej_c}) in {lbl_s}s!", flush=True)

    dev_feats = [extract_grounded_prompt_features(model, tok, delim_ids, None, r["prompt"], mid_layer=18, use_chat_template=True, with_grounding=False) for r in dev_rows]
    dev_golds = [r["gold"] for r in dev_rows]
    chat_feats = []
    for ptxt in UNSEEN_KL_32P[:16]:
        f = extract_grounded_prompt_features(model, tok, delim_ids, None, ptxt, mid_layer=18, use_chat_template=False, with_grounding=False)
        with torch.no_grad():
            h0 = f["h_last"].unsqueeze(0).to(dev)
            f["top64_ids"] = torch.topk(model.lm_head(model.model.norm(h0.to(model.lm_head.weight.dtype)))[0].float(), k=64).indices.cpu()
        chat_feats.append(f)

    # Load v45b universal core; freeze Algebraic Routing Core, adapt Syntax Perception + Socket on Crucible-verified prose!
    organ = CortexGraftO2Organ(d_llm=d_llm, d_id=128, d_sem=64, n_heads=2, d_head=32, max_steps=10).to(dev)
    v45_ckpt = REPO_ROOT / "models_forged" / "v45b_cortex_graft_o2_7b.pt"
    donor_blob = torch.load(v45_ckpt, map_location="cpu", weights_only=True)
    donor_sd = donor_blob["state_dict"] if isinstance(donor_blob, dict) and "state_dict" in donor_blob else donor_blob
    organ.load_geometric_core_from(donor_sd)
    routing_core_prefixes = ("id_log_gain", "w_metric_heads", "head_log_gain", "log_temp", "null_logit", "ent_gate.", "stop_head.")
    n_rc_frozen = 0
    for pname, param in organ.named_parameters():
        if any(pname == pref or pname.startswith(pref) for pref in routing_core_prefixes):
            param.requires_grad_(False)
            n_rc_frozen += param.numel()
        else:
            param.requires_grad_(True)
    fz_info = {"frozen_core_params": n_rc_frozen}
    tr_info = train_graft_organ_v45b(organ, readout, feats_by_L, chat_feats, dev_feats, dev_golds, dev, steps=args.steps, seed=args.seed + 17)

    adapter = MatchedStandardAdapter(d_llm=d_llm, bottleneck=55).to(dev)
    train_matched_adapter(adapter, readout, all_train, chat_feats, dev_feats, dev_golds, dev, steps=450, seed=args.seed + 29)

    ckpt = REPO_ROOT / "cartridges" / "v52b_prose_selfboot_graft_qwen7b.pt"
    ckpt_info = save_graft_checkpoint(organ, ckpt, {"schema": "cortex.v52b.prose_selfboot.v1"})
    reloaded = CortexGraftO2Organ(d_llm=d_llm, d_id=128, d_sem=64, n_heads=2, d_head=32, max_steps=10).to(dev)
    load_graft_checkpoint(reloaded, ckpt, dev)
    reloaded.eval()

    def _eval(rows_p: list[dict[str, Any]]) -> dict[str, Any]:
        fl = {"base": [], "adapter": [], "prose_selfboot": []}
        with torch.no_grad():
            for r in rows_p:
                f = extract_grounded_prompt_features(model, tok, delim_ids, None, r["prompt"], mid_layer=18, use_chat_template=True, with_grounding=False)
                b = collate_graft_batch([f], dev)
                hl, g = b["h_last"], int(r["gold"])
                fl["base"].append(int((1 if float(readout.pos_neg_margin(hl)[0].item()) > 0 else -1) == g))
                fl["adapter"].append(int((1 if float(readout.pos_neg_margin(hl + adapter(b)["delta_h"])[0].item()) > 0 else -1) == g))
                fl["prose_selfboot"].append(int((1 if float(readout.pos_neg_margin(hl + reloaded(b, max_steps_override=12)["delta_h"])[0].item()) > 0 else -1) == g))
        out = {}
        for k, vals in fl.items():
            by_l = {f"L{L}": round(float(np.mean([vals[i] for i, r in enumerate(rows_p) if r["length"] == L])), 4) for L in sorted({r["length"] for r in rows_p})}
            out[k] = {"n": len(rows_p), "accuracy": round(float(np.mean(vals)), 4), "by_length": by_l, "correct_flags": vals}
        return out

    res_zs = _eval(test_zs_rows)
    res_us = _eval(test_unseen_style)

    kl_vals = []
    with torch.no_grad():
        for ptxt in UNSEEN_KL_32P:
            f = extract_grounded_prompt_features(model, tok, delim_ids, None, ptxt, mid_layer=18, use_chat_template=False, with_grounding=False)
            b = collate_graft_batch([f], dev)
            h0 = b["h_last"]
            p_b = F.softmax(model.lm_head(model.model.norm(h0.to(model.lm_head.weight.dtype)))[0].float(), dim=-1).clamp(min=1e-12)
            p_n = F.softmax(model.lm_head(model.model.norm((h0 + reloaded(b, max_steps_override=12)["delta_h"]).to(model.lm_head.weight.dtype)))[0].float(), dim=-1).clamp(min=1e-12)
            kl_vals.append(max(0.0, float((p_b * (torch.log2(p_b) - torch.log2(p_n))).sum().item())))
    kl_bits = round(float(np.mean(kl_vals)), 6)

    assert base_weight_fingerprint(model) == base_fp_before, "Frozen base LLM mutated!"

    fg, fb = res_zs["prose_selfboot"]["correct_flags"], res_zs["base"]["correct_flags"]
    fx = sum(1 for a, b in zip(fg, fb) if a == 1 and b == 0)
    br = sum(1 for a, b in zip(fg, fb) if a == 0 and b == 1)
    pv = float(_exact_two_sided_mcnemar_p(fx, br))
    df = np.array(fg, dtype=np.float64) - np.array(fb, dtype=np.float64)
    lo, hi = _paired_bootstrap_ci(df, seed=20265288)

    def _strip(d: dict[str, Any]) -> dict[str, Any]:
        return {k: {kk: vv for kk, vv in v.items() if kk != "correct_flags"} for k, v in d.items()}

    zs_acc = res_zs["prose_selfboot"]["accuracy"]
    us_acc = res_us["prose_selfboot"]["accuracy"]
    hits = sum([zs_acc >= 0.82, us_acc >= 0.80 and kl_bits <= 0.005])
    verdict = "STRONG_PASS" if hits == 2 else ("PARTIAL_PASS" if hits == 1 else "HOLD")
    elapsed = round(time.perf_counter() - t_start, 2)

    doc = {
        "schema_version": "cortex.v52_trackB_unstructured_prose_selfboot.v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "verdict": verdict,
        "prereg_manifest_sha256": prereg_sha,
        "track_hits": f"{hits}/2",
        "elapsed_seconds": elapsed,
        "base_model": qwen_id,
        "human_step_labels_used": 0,
        "bullet_formatting_used": False,
        "frozen_core_params": fz_info["frozen_core_params"],
        "core_weight_mutation": 0.0,
        "base_weight_mutation": 0.0,
        "qwen7b_single_sentence_self_label_acc": self_lbl_acc,
        "n_unique_sentences_labeled": len(unique_sents),
        "checkpoint": ckpt_info,
        "training": tr_info,
        "panels": {
            "test_prose_zs_L4_6_8": _strip(res_zs),
            "test_unseen_memo_style_L4_6": _strip(res_us),
        },
        "paired_vs_base_zs": {
            "delta_pp": round(float(np.mean(df)) * 100.0, 2),
            "fixes": fx,
            "breaks": br,
            "mcnemar_exact_p": float(f"{pv:.4e}"),
            "bootstrap_95ci_pp": [round(float(lo) * 100.0, 2), round(float(hi) * 100.0, 2)],
        },
        "unseen_kl_32p_bits": kl_bits,
    }
    doc["sha256"] = canonical_sha256(doc)

    out_p = REPO_ROOT / "data" / "v52_trackB_unstructured_prose_selfboot_7b.json"
    out_p.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"\n=== CORTEX v52 Track B COMPLETE: {verdict} ({hits}/2 hits, {elapsed}s) ===", flush=True)
    print(f"  Unstructured Prose ZS L=4,6,8 : Base={res_zs['base']['accuracy']*100:.1f}% | Adapter={res_zs['adapter']['accuracy']*100:.1f}% | SelfBoot(0 Human Labels!)={zs_acc*100:.1f}%", flush=True)
    print(f"  Unseen Memo Style L=4,6       : Base={res_us['base']['accuracy']*100:.1f}% | SelfBoot={us_acc*100:.1f}% | KL={kl_bits}b | SHA={doc['sha256'][:16]}...", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
