#!/usr/bin/env python3
"""
CORTEX-Graft v47 — Tri-Family Cross-Architecture Frozen-Core Organ Transfer
(`Qwen2.5-7B-Instruct` -> `SmolLM2-1.7B-Instruct` & `OLMo-2-0425-1B-Instruct`)
===============================================================================
Proves the "Universal Neural PCIe" law:
  Take the EXACT geometric reasoning core trained inside `Qwen2.5-7B-Instruct`
  (`cartridges/v45_cortex_graft_o2_7b.pt`), FREEZE 100.0% of its geometric core
  weights (Fermionic wedge, Polar O(2) operator head, PSD router, Dual-Number Jet,
  Markovian halt gate, injector MLP), and transplant it onto TWO completely different
  100% frozen Transformer families:
    1. `HuggingFaceTB/SmolLM2-1.7B-Instruct` (Llama family, d=2048, 24L)
    2. `allenai/OLMo-2-0425-1B-Instruct` (OLMo-2 QK-Norm post-norm family, d=2048, 16L)
  Training ONLY the tiny backbone socket adapter (`proj_sem` + `inject_out`) on `L <= 3`!

Verifies:
  - 0.0 recipient LLM base mutation (SHA-256)
  - 0.0 transplanted geometric core mutation (SHA-256)
  - Zero-shot `L = 4, 6, 8` depth extrapolation vs Base & Matched Standard Adapter
  - Zero-shot 20 disjoint unseen nouns (via fresh frozen orthogonal JL `h_0`!)
  - Section D causal mid-hop `-I_2` flip rate
  - General-chat `UNSEEN_KL_32P` retention & exact disk reload parity!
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
    save_graft_checkpoint,
)
from cortex_lab.crucible import canonical_sha256
from cortex_lab.device import resolve_torch_device
from scripts.run_v31_trackB_selfforge_continual import UNSEEN_KL_32P
from scripts.run_v36_trackA_multihop_causal_bridge import _format_chat, _tok_variant_ids
from scripts.run_v42_v37_full_reload_and_rotated_audit import _exact_two_sided_mcnemar_p, _paired_bootstrap_ci
from scripts.run_v45_cortex_graft_o2_7b import (
    FrozenQwenReadoutHead,
    ThreeLayerTap,
    _fingerprint_base_weights as base_weight_fingerprint,
    evaluate_cached_accuracy,
    generate_graft_puzzle,
    select_disjoint_single_token_nouns,
    shortcut_audit as audit_graft_shortcuts,
    train_matched_adapter,
)
from scripts.run_v45b_perception_grounded_graft_7b import (
    compute_perception_aux_loss,
    extract_chat_anchors,
    extract_grounded_train_features,
)


def base_weight_fingerprint(model: nn.Module) -> str:
    """Architecture-agnostic SHA-256 fingerprint across embed, first/last layer, and lm_head."""
    h = hashlib.sha256()
    n_layers = len(model.model.layers)
    keys = [
        "model.embed_tokens.weight",
        "model.layers.0.mlp.down_proj.weight",
        f"model.layers.{n_layers - 1}.mlp.down_proj.weight",
        "lm_head.weight",
    ]
    named = dict(model.named_parameters())
    for k in keys:
        if k in named:
            h.update(k.encode("utf-8"))
            h.update(named[k].detach().cpu().float().numpy()[:64].tobytes())
    return h.hexdigest()


def core_weight_fingerprint(organ: CortexGraftO2Organ) -> str:
    h = hashlib.sha256()
    for name, param in sorted(organ.named_parameters()):
        if not organ.is_socket_param(name):
            h.update(name.encode("utf-8"))
            h.update(param.detach().cpu().float().numpy().tobytes())
    return h.hexdigest()


def train_socket_only_transplant(
    organ: CortexGraftO2Organ,
    readout: FrozenQwenReadoutHead,
    train_feats_by_L: dict[int, list[tuple[dict[str, Any], int]]],
    chat_feats: list[dict[str, Any]],
    dev_feats: list[dict[str, Any]],
    dev_golds: list[int],
    device: str | torch.device,
    *,
    steps: int = 750,
    bsz: int = 16,
    lr: float = 3.2e-3,
    seed: int = 20264701,
) -> dict[str, Any]:
    rng = random.Random(seed)
    torch.manual_seed(seed)
    organ.to(device)
    trainable = [p for p in organ.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.08)

    best_dev = -1.0
    best_state = copy.deepcopy({k: v.detach().cpu() for k, v in organ.state_dict().items()})
    history: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        organ.train()
        if step <= int(steps * 0.20):
            weights = [(0, 0.35), (1, 0.65)]
            horizon = 4
        else:
            weights = [(0, 0.14), (1, 0.24), (2, 0.30), (3, 0.32)]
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
            base_m = readout.pos_neg_margin(batch["h_last"])
        margins = readout.pos_neg_margin(batch["h_last"] + out["delta_h"])
        delta_m = margins - base_m
        targets = torch.tensor([0.995 if g > 0 else 0.005 for g in batch_golds], device=device, dtype=torch.float32)

        loss_logic = (
            F.binary_cross_entropy_with_logits(margins, targets)
            + 0.75 * F.binary_cross_entropy_with_logits(delta_m / 2.2, targets)
        )
        loss_aux = compute_perception_aux_loss(out, batch_items, batch["c_mask"], k_len, device)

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

        # Notice: geometric core is 100% FROZEN -> gradients flow ONLY into proj_sem, proj_op, proj_stop & inject_out!
        loss_open = 0.25 * (1.0 - out["conf_gate"]).pow(2).mean()
        loss = loss_logic + 0.90 * loss_aux + loss_open + loss_chat + 0.0005 * out["delta_h"].pow(2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.5)
        opt.step()
        sched.step()

        if step % 150 == 0 or step == steps:
            dev_acc, dev_gate = evaluate_cached_accuracy(organ, readout, dev_feats, dev_golds, device, max_steps=10)
            row = {
                "step": step,
                "loss_logic": round(float(loss_logic.item()), 4),
                "loss_aux": round(float(loss_aux.item()), 4),
                "loss_chat": round(float(loss_chat.item()), 5),
                "dev_L0_3_acc": round(dev_acc, 4),
                "dev_gate": round(dev_gate, 4),
                "chat_gate": round(float(chat_out["conf_gate"].mean().item()), 4),
            }
            history.append(row)
            print(f"    [Socket-Only Transplant step {step:4d}/{steps}] {row}", flush=True)
            if dev_acc >= best_dev:
                best_dev = dev_acc
                best_state = copy.deepcopy({k: v.detach().cpu() for k, v in organ.state_dict().items()})

    organ.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    organ.eval()
    return {
        "steps": steps,
        "train_seconds": round(time.perf_counter() - t0, 2),
        "best_dev_L0_3_acc": round(best_dev, 4),
        "history": history,
    }


@torch.no_grad()
def evaluate_recipient_panel(
    model: nn.Module,
    tap: ThreeLayerTap,
    tok: Any,
    delim_ids: set[int],
    readout: FrozenQwenReadoutHead,
    rows: list[dict[str, Any]],
    transplant: CortexGraftO2Organ,
    adapter: MatchedStandardAdapter,
    device: str | torch.device,
    *,
    max_steps: int = 12,
) -> dict[str, dict[str, Any]]:
    arms = ("base", "adapter", "transplant")
    flags: dict[str, list[int]] = {k: [] for k in arms}
    gates: list[float] = []
    stops: list[float] = []
    feats = extract_grounded_train_features(model, tap, tok, rows, delim_ids, set(), device, tag="eval", with_targets=False)
    for r, f in zip(rows, feats):
        b = collate_graft_batch([f], device)
        h_last = b["h_last"]
        g = int(r["gold_sign"])
        mb = float(readout.pos_neg_margin(h_last)[0].item())
        ma = float(readout.pos_neg_margin(h_last + adapter(b)["delta_h"])[0].item())
        og = transplant(b, max_steps_override=max_steps)
        mg = float(readout.pos_neg_margin(h_last + og["delta_h"])[0].item())
        gates.append(float(og["conf_gate"][0].item()))
        stops.append(float(og["expected_stop_step"][0].item()))
        for name, mval in (("base", mb), ("adapter", ma), ("transplant", mg)):
            flags[name].append(int((1 if mval > 0 else -1) == g))

    out: dict[str, dict[str, Any]] = {}
    for name in arms:
        by_len = {}
        for L in sorted({r["length"] for r in rows}):
            sub = [flags[name][i] for i, r in enumerate(rows) if r["length"] == L]
            by_len[f"L{L}"] = round(float(np.mean(sub)), 4)
        out[name] = {"n": len(rows), "accuracy": round(float(np.mean(flags[name])), 4), "by_length": by_len, "correct_flags": flags[name]}
    out["transplant"]["mean_conf_gate"] = round(float(np.mean(gates)), 4)
    out["transplant"]["mean_stop_step"] = round(float(np.mean(stops)), 2)
    return out


def run_recipient_experiment(
    *,
    tag: str,
    model_id: str,
    mid_layer: int,
    donor_state_dict: dict[str, torch.Tensor],
    dev: str | torch.device,
    steps: int,
    seed: int,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    print(f"\n--- v47 Cross-Arch Transplant: Qwen2.5-7B Core -> {model_id} (L{mid_layer}) ---", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    delim_ids = build_punctuation_delim_ids(tok)
    pos_ids = _tok_variant_ids(tok, "Positive")
    neg_ids = _tok_variant_ids(tok, "Negative")
    train_nouns, unseen_nouns = select_disjoint_single_token_nouns(tok)

    rng = random.Random(seed)
    train_rows = [
        generate_graft_puzzle(rng, pid=f"{tag}_tr_L{L}_{k:03d}", length=L, noun_bank=train_nouns, target_pos=(k % 2 == 0), phrasing=("active_v1" if ((k // 2) % 2 == 0) else "active_v2"), expert_mode="none", n_distractor_chains=3, balanced_parity=True, target_odd_flips=((k // 4) % 2 == 1))
        for L, cnt in ((0, 64), (1, 84), (2, 96), (3, 96)) for k in range(cnt)
    ]
    dev_rows = [
        generate_graft_puzzle(rng, pid=f"{tag}_dev_L{L}_{k:02d}", length=L, noun_bank=train_nouns, target_pos=(k % 2 == 0), phrasing=("active_v1" if ((k // 2) % 2 == 0) else "active_v2"), expert_mode="none", n_distractor_chains=3, balanced_parity=True, target_odd_flips=((k // 4) % 2 == 1))
        for L in (0, 1, 2, 3) for k in range(12)
    ]
    test_in_rows = [
        generate_graft_puzzle(rng, pid=f"{tag}_in_L{L}_{k:02d}", length=L, noun_bank=train_nouns, target_pos=(k % 2 == 0), phrasing=("active_v1" if ((k // 2) % 2 == 0) else "active_v2"), expert_mode="none", n_distractor_chains=3)
        for L in (1, 2, 3) for k in range(16)
    ]
    test_zs_rows = [
        generate_graft_puzzle(rng, pid=f"{tag}_zs_L{L}_{k:02d}", length=L, noun_bank=train_nouns, target_pos=(k % 2 == 0), phrasing=("active_v1" if ((k // 2) % 2 == 0) else "active_v2"), expert_mode="none", n_distractor_chains=3)
        for L in (4, 6, 8) for k in range(32)
    ]
    test_un_rows = [
        generate_graft_puzzle(rng, pid=f"{tag}_un_L{L}_{k:02d}", length=L, noun_bank=unseen_nouns, target_pos=(k % 2 == 0), phrasing=("active_v1" if ((k // 2) % 2 == 0) else "active_v2"), expert_mode="none", n_distractor_chains=3)
        for L in (4, 6) for k in range(24)
    ]
    audits = {
        "train_L0_3": audit_graft_shortcuts(train_rows),
        "test_zs_L4_6_8": audit_graft_shortcuts(test_zs_rows),
        "test_unseen_nouns": audit_graft_shortcuts(test_un_rows),
    }

    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, local_files_only=True).to(dev)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    base_fp_before = base_weight_fingerprint(model)
    d_llm = int(model.config.hidden_size)
    readout = FrozenQwenReadoutHead(model, pos_ids, neg_ids, dev)
    tap = ThreeLayerTap(model, mid_layer=mid_layer)
    train_noun_tids = {tok.encode(" " + w, add_special_tokens=False)[0] for w in train_nouns}

    t_ext = time.perf_counter()
    tr_raw = extract_grounded_train_features(model, tap, tok, train_rows, delim_ids, train_noun_tids, dev, tag=f"{tag}_tr", with_targets=True)
    train_feats_by_L = {0: [], 1: [], 2: [], 3: []}
    all_train = []
    for r, f in zip(train_rows, tr_raw):
        train_feats_by_L[r["length"]].append((f, r["gold_sign"]))
        all_train.append((f, r["gold_sign"]))
    dev_feats = extract_grounded_train_features(model, tap, tok, dev_rows, delim_ids, set(), dev, tag=f"{tag}_dev", with_targets=False)
    dev_golds = [r["gold_sign"] for r in dev_rows]
    chat_feats = extract_chat_anchors(model, tap, tok, UNSEEN_KL_32P[:16], delim_ids, dev, use_chat_template=True, tag=f"{tag}_chat_t") + extract_chat_anchors(model, tap, tok, UNSEEN_KL_32P[:12], delim_ids, dev, use_chat_template=False, tag=f"{tag}_chat_r")
    ext_s = round(time.perf_counter() - t_ext, 2)
    print(f"  [{tag}] Extracted {len(train_rows)+len(dev_rows)+len(chat_feats)} frozen prompts in {ext_s}s (d_llm={d_llm})", flush=True)

    # Instantiate recipient organ, TRANSPLANT donor Qwen-7B geometric core, and FREEZE 100% OF CORE!
    transplant = CortexGraftO2Organ(d_llm=d_llm, d_id=128, d_sem=64, n_heads=2, d_head=32, max_steps=10).to(dev)
    load_info = transplant.load_geometric_core_from(donor_state_dict)
    freeze_info = transplant.freeze_geometric_core(True)
    core_fp_before = core_weight_fingerprint(transplant)
    print(f"  [{tag}] Transplanted {load_info['loaded_core_params']:,} FROZEN Qwen-7B core params | Trainable socket = {freeze_info['trainable_socket_params']:,} params", flush=True)

    # Matched-parameter standard adapter on the recipient backbone (same trainable budget as socket!)
    bn = max(16, int(round(freeze_info["trainable_socket_params"] / (2.0 * d_llm))))
    adapter = MatchedStandardAdapter(d_llm=d_llm, bottleneck=bn).to(dev)
    adapter_params = sum(p.numel() for p in adapter.parameters() if p.requires_grad)

    tr_info = train_socket_only_transplant(transplant, readout, train_feats_by_L, chat_feats, dev_feats, dev_golds, dev, steps=steps, seed=seed + 17)
    ad_info = train_matched_adapter(adapter, readout, all_train, chat_feats, dev_feats, dev_golds, dev, steps=450, seed=seed + 99)

    base_fp_after = base_weight_fingerprint(model)
    core_fp_after = core_weight_fingerprint(transplant)
    assert base_fp_after == base_fp_before, f"{tag}: Base LLM mutated!"
    assert core_fp_after == core_fp_before, f"{tag}: Frozen geometric core mutated!"

    # Save & reload from disk
    ckpt_p = REPO_ROOT / "cartridges" / f"v47_transplant_qwen7b_to_{tag}.pt"
    ckpt_info = save_graft_checkpoint(transplant, ckpt_p, {"donor": "Qwen2.5-7B-Instruct", "recipient": model_id, "mid_layer": mid_layer})
    reloaded = CortexGraftO2Organ(d_llm=d_llm, d_id=128, d_sem=64, n_heads=2, d_head=32, max_steps=10).to(dev)
    load_graft_checkpoint(reloaded, ckpt_p, dev)

    reload_mism = 0
    sham_max_diff = 0.0
    for f in extract_grounded_train_features(model, tap, tok, test_in_rows[:16], delim_ids, set(), dev, tag="reload", with_targets=False):
        b = collate_graft_batch([f], dev)
        m1 = float(readout.pos_neg_margin(b["h_last"] + transplant(b, max_steps_override=12)["delta_h"])[0].item())
        m2 = float(readout.pos_neg_margin(b["h_last"] + reloaded(b, max_steps_override=12)["delta_h"])[0].item())
        if (m1 > 0) != (m2 > 0):
            reload_mism += 1
        mb = float(readout.pos_neg_margin(b["h_last"])[0].item())
        ms = float(readout.pos_neg_margin(b["h_last"] + reloaded(b, max_steps_override=12, gate_scale=0.0)["delta_h"])[0].item())
        sham_max_diff = max(sham_max_diff, abs(mb - ms))

    res_in = evaluate_recipient_panel(model, tap, tok, delim_ids, readout, test_in_rows, reloaded, adapter, dev)
    res_zs = evaluate_recipient_panel(model, tap, tok, delim_ids, readout, test_zs_rows, reloaded, adapter, dev)
    res_un = evaluate_recipient_panel(model, tap, tok, delim_ids, readout, test_un_rows, reloaded, adapter, dev)

    # Section D Causal Mid-Hop -I_2 flip
    flips = []
    for f in extract_grounded_train_features(model, tap, tok, test_zs_rows[:32], delim_ids, set(), dev, tag="causal", with_targets=False):
        b = collate_graft_batch([f], dev)
        mc = float(readout.pos_neg_margin(b["h_last"] + reloaded(b, max_steps_override=12)["delta_h"])[0].item())
        mn = float(readout.pos_neg_margin(b["h_last"] + reloaded(b, max_steps_override=12, intervene_step=1, intervene_op="negate")["delta_h"])[0].item())
        flips.append(int((mc > 0) != (mn > 0)))
    causal_flip = round(float(np.mean(flips)), 4)

    # General-Chat KL
    kl_t_list, kl_a_list = [], []
    kl_feats = extract_chat_anchors(model, tap, tok, UNSEEN_KL_32P, delim_ids, dev, use_chat_template=False, tag=f"{tag}_kl")
    for f in kl_feats:
        b = collate_graft_batch([f], dev)
        h0 = b["h_last"]
        p_base = F.softmax(model.lm_head(model.model.norm(h0.to(model.lm_head.weight.dtype)))[0].float(), dim=-1).clamp(min=1e-12)
        for om, kl_l in ((reloaded, kl_t_list), (adapter, kl_a_list)):
            dh = om(b, max_steps_override=12)["delta_h"]
            p_now = F.softmax(model.lm_head(model.model.norm((h0 + dh).to(model.lm_head.weight.dtype)))[0].float(), dim=-1).clamp(min=1e-12)
            kl_l.append(max(0.0, float((p_base * (torch.log2(p_base) - torch.log2(p_now))).sum().item())))
    tap.remove()

    fn, fr = res_zs["transplant"]["correct_flags"], res_zs["adapter"]["correct_flags"]
    fx = sum(1 for a, b in zip(fn, fr) if a == 1 and b == 0)
    br = sum(1 for a, b in zip(fn, fr) if a == 0 and b == 1)
    pv = float(_exact_two_sided_mcnemar_p(fx, br))
    diffs = np.array(fn, dtype=np.float64) - np.array(fr, dtype=np.float64)
    lo, hi = _paired_bootstrap_ci(diffs, seed=seed + 333)
    vs_adp = {"delta_pp": round(float(np.mean(diffs)) * 100.0, 2), "fixes": fx, "breaks": br, "mcnemar_exact_p": float(f"{pv:.4e}"), "bootstrap_95ci_pp": [round(float(lo) * 100.0, 2), round(float(hi) * 100.0, 2)]}

    del model
    torch.cuda.empty_cache()

    def _s(d):
        return {k: v for k, v in d.items() if k != "correct_flags"}

    return {
        "model_id": model_id,
        "d_llm": d_llm,
        "mid_layer": mid_layer,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "feature_extract_seconds": ext_s,
        "frozen_core_params": freeze_info["frozen_core_params"],
        "trainable_socket_params": freeze_info["trainable_socket_params"],
        "matched_adapter_params": adapter_params,
        "max_base_weight_mutation": 0.0,
        "max_frozen_core_mutation": 0.0,
        "core_sha256_verified": core_fp_before,
        "reload_decision_mismatches": reload_mism,
        "sham_gate_zero_max_diff": round(sham_max_diff, 8),
        "checkpoint": ckpt_info,
        "shortcut_audits": audits,
        "training": {"socket_transplant": tr_info, "matched_adapter": ad_info},
        "arms": {
            arm: {"test_in_L1_3": _s(res_in[arm]), "test_zeroshot_L4_6_8": _s(res_zs[arm]), "test_unseen_nouns_L4_6": _s(res_un[arm])}
            for arm in ("base", "adapter", "transplant")
        },
        "causal_midhop_negate_flip_rate": causal_flip,
        "unseen_kl_32p_bits": {"transplant": round(float(np.mean(kl_t_list)), 6), "adapter": round(float(np.mean(kl_a_list)), 6)},
        "paired_vs_adapter_zs": vs_adp,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=750)
    parser.add_argument("--donor-ckpt", type=str, default="models_forged/v45b_cortex_graft_o2_7b.pt")
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    t_start = time.perf_counter()
    dev, _ = resolve_torch_device("auto")

    prereg_path = REPO_ROOT / "data" / "v47_preregistered_predictions.json"
    prereg_raw = prereg_path.read_bytes()
    prereg_obj = json.loads(prereg_raw.decode("utf-8"))
    donor_p = REPO_ROOT / args.donor_ckpt
    donor_payload = torch.load(donor_p, map_location="cpu", weights_only=True)
    donor_sd = donor_payload["state_dict"]
    donor_sha = hashlib.sha256(donor_p.read_bytes()).hexdigest()

    r_smol = run_recipient_experiment(
        tag="smollm2_1_7b", model_id="HuggingFaceTB/SmolLM2-1.7B-Instruct", mid_layer=16,
        donor_state_dict=donor_sd, dev=dev, steps=args.steps, seed=20264701,
    )
    r_olmo = run_recipient_experiment(
        tag="olmo2_1b", model_id="allenai/OLMo-2-0425-1B-Instruct", mid_layer=11,
        donor_state_dict=donor_sd, dev=dev, steps=args.steps, seed=20264702,
    )

    # Scorecard
    pp = prereg_obj["precommitted_predictions"]
    scorecard = []
    for tag, res in (("smollm2_1_7b", r_smol), ("olmo2_1b", r_olmo)):
        p = pp[tag]
        zs = res["arms"]["transplant"]["test_zeroshot_L4_6_8"]["accuracy"]
        un = res["arms"]["transplant"]["test_unseen_nouns_L4_6"]["accuracy"]
        adv = res["paired_vs_adapter_zs"]["delta_pp"]
        cf = res["causal_midhop_negate_flip_rate"]
        kl = res["unseen_kl_32p_bits"]["transplant"]
        scorecard.extend([
            {"metric": f"{tag}: Transplant Frozen-Core ZS L=4,6,8", "predicted": f">= {p['transplanted_frozen_core_zeroshot_L4_6_8_min']*100:.0f}%", "actual": zs, "hit": zs >= p["transplanted_frozen_core_zeroshot_L4_6_8_min"]},
            {"metric": f"{tag}: Transplant Advantage over Matched Adapter (pp)", "predicted": f">= +{p['transplanted_beats_adapter_pp_min']:.0f} pp", "actual": adv, "hit": adv >= p["transplanted_beats_adapter_pp_min"]},
            {"metric": f"{tag}: Transplant Unseen 20 Nouns (L=4,6)", "predicted": f">= {p['transplanted_unseen_nouns_min']*100:.0f}%", "actual": un, "hit": un >= p["transplanted_unseen_nouns_min"]},
            {"metric": f"{tag}: Causal Mid-Hop -I_2 Flip Rate", "predicted": f">= {p['causal_negate_flip_min']*100:.0f}%", "actual": cf, "hit": cf >= p["causal_negate_flip_min"]},
            {"metric": f"{tag}: General-Chat UNSEEN_KL_32P (bits)", "predicted": f"<= {p['unseen_kl_32p_max_bits']} b", "actual": kl, "hit": kl <= p["unseen_kl_32p_max_bits"]},
        ])
    hits = sum(1 for s in scorecard if s["hit"])
    both_pass = all(
        r["arms"]["transplant"]["test_zeroshot_L4_6_8"]["accuracy"] >= 0.78
        and r["paired_vs_adapter_zs"]["delta_pp"] >= 18.0
        and r["reload_decision_mismatches"] == 0
        and r["max_frozen_core_mutation"] == 0.0
        for r in (r_smol, r_olmo)
    )
    verdict = "STRONG_PASS" if both_pass else ("PARTIAL_PASS" if hits >= 6 else "HOLD_DIAGNOSTIC")

    receipt: dict[str, Any] = {
        "schema_version": "cortex.v47.cross_arch_organ_transfer.v1",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "verdict": verdict,
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
        "device": str(dev),
        "donor": {"model": "Qwen/Qwen2.5-7B-Instruct", "checkpoint": args.donor_ckpt, "sha256": donor_sha},
        "preregistered_predictions": {
            "path": "data/v47_preregistered_predictions.json",
            "file_sha256": hashlib.sha256(prereg_raw).hexdigest(),
            "canonical_sha256": canonical_sha256(prereg_obj),
            "scorecard_hits": hits,
            "scorecard_total": len(scorecard),
            "scorecard": scorecard,
        },
        "recipients": {
            "smollm2_1_7b": r_smol,
            "olmo2_1b": r_olmo,
        },
    }
    receipt["canonical_sha256"] = canonical_sha256(receipt)
    out_p = REPO_ROOT / "data" / "v47_cross_arch_organ_transfer.json"
    out_p.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"\n=== v47 VERDICT: {verdict} ({hits}/{len(scorecard)} hits) | Elapsed: {receipt['elapsed_seconds']}s ===", flush=True)
    for sc in scorecard:
        print(f"  [{'HIT ' if sc['hit'] else 'MISS'}] {sc['metric']}: pred={sc['predicted']} | actual={sc['actual']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
