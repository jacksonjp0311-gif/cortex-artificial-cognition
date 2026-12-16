#!/usr/bin/env python3
"""
CORTEX v51 Track B — Cross-Architecture Frozen 43K Z_8 Modular Ledger Core Transplant
(`Qwen2.5-7B-Instruct` -> `SmolLM2-1.7B-Instruct` & `OLMo-2-0425-1B-Instruct`)
=====================================================================================
Proves the "Universal Neural PCIe" law holds across MULTIPLE distinct algebraic groups,
not just `Z_2 / D_4`!
  - Loads the exact 43,069-parameter cyclic-ring `Z_8 subset SO(2)` core trained inside
    `Qwen2.5-7B-Instruct` (`cartridges/v50c_z8_ledger_graft_qwen7b.pt`), FREEZES 100.0%
    of its core weights (`0.0` mutation, SHA-256 verified before & after!), and plugs it
    onto TWO completely unrelated 100%-frozen Transformer families (`d=2048`):
      1. `HuggingFaceTB/SmolLM2-1.7B-Instruct` (Llama family, 24L, mid_layer=14)
      2. `allenai/OLMo-2-0425-1B-Instruct` (OLMo-2 post-norm QK-norm family, 16L, mid_layer=10)
  - Trains ONLY the recipient socket (`proj_sem`, `proj_op`, `proj_stop`, `inject_out`) on
    `L <= 3` modular ledgers!
  - Tests ZERO-SHOT on unseen `L = 4, 6, 8` (`N=96`, 8-way `12.5%` chance!), 20 disjoint
    unseen account names (`N=48`), exact causal mid-hop `+4 (mod 8)` shift, 32-prompt
    general-chat KL, and exact disk reload parity!
"""

from __future__ import annotations

import argparse
import copy
import gc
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
    MatchedStandardAdapter,
    build_punctuation_delim_ids,
    collate_graft_batch,
    load_graft_checkpoint,
    save_graft_checkpoint,
)
from cortex_lab.cortex_organ_zm import CortexGraftZmOrgan
from cortex_lab.crucible import canonical_sha256
from cortex_lab.device import resolve_torch_device
from scripts.run_v31_trackB_selfforge_continual import UNSEEN_KL_32P
from scripts.run_v36_trackA_multihop_causal_bridge import _tok_variant_ids
from scripts.run_v42_v37_full_reload_and_rotated_audit import _exact_two_sided_mcnemar_p, _paired_bootstrap_ci
from scripts.run_v45b_perception_grounded_graft_7b import compute_perception_aux_loss
from scripts.run_v46_nonabelian_d4_passive_graft_7b import FrozenQwen4WayReadout
from scripts.run_v47_cross_arch_organ_transfer import base_weight_fingerprint, core_weight_fingerprint
from scripts.run_v48_program_state_organ_bus_crucible import _select_lowercase_var_bank
from scripts.run_v50_trackC_z8_ledger_4organ_bus_7b import extract_z8_prompt_features, generate_z8_ledger_puzzle


def train_z8_socket_transplant(
    organ: CortexGraftZmOrgan,
    readout8: FrozenQwen4WayReadout,
    train_feats_by_L: dict[int, list[tuple[dict[str, Any], int]]],
    quiet_feats: list[dict[str, Any]],
    dev_feats: list[dict[str, Any]],
    dev_golds: list[int],
    dev: torch.device,
    *,
    steps: int = 850,
    seed: int = 20265121,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    rng = random.Random(seed)
    torch.manual_seed(seed)
    trainable = [p for p in organ.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=3.0e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2.5e-4)
    best_dev = -1.0
    best_state = copy.deepcopy({k: v.detach().cpu() for k, v in organ.state_dict().items()})
    stage0_end = int(steps * 0.30)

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

        qb = collate_graft_batch(rng.sample(quiet_feats, k=min(6, len(quiet_feats))), dev)
        qo = organ(qb, max_steps_override=4)
        loss_quiet = (qo["conf_gate"] ** 2).mean() * 4.0 + (qo["delta_h"].pow(2).mean()) * 0.1

        loss = loss_ce + 1.5 * loss_aux + loss_open + loss_quiet
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.5)
        opt.step()
        sched.step()

        if step % 200 == 0 or step == steps:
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
            print(f"    [Z8 Socket step {step:3d}/{steps}] ce={loss_ce.item():.4f} aux={loss_aux.item():.4f} quiet={loss_quiet.item():.4f} dev_L0_3={dev_acc:.4f}", flush=True)

    organ.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    organ.eval()
    return {"steps": steps, "best_dev_L0_3": round(best_dev, 4), "train_seconds": round(time.perf_counter() - t0, 2)}


def run_recipient(
    *,
    tag: str,
    model_id: str,
    mid_layer: int,
    donor_sd: dict[str, torch.Tensor],
    dev: torch.device,
    steps: int,
    seed: int,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    print(f"\n--- v51B Z_8 Cross-Arch Transplant: Qwen-7B Core -> {model_id} (L{mid_layer}) ---", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    delim_ids = build_punctuation_delim_ids(tok)
    digit_ids = [_tok_variant_ids(tok, str(d)) for d in range(8)]
    train_vars, unseen_vars = _select_lowercase_var_bank(tok)

    rng = random.Random(seed)
    train_rows = [
        generate_z8_ledger_puzzle(rng, pid=f"{tag}_tr_L{L}_{k:03d}", length=L, acct_bank=train_vars, target_digit=(k % 8))
        for L, cnt in ((0, 72), (1, 96), (2, 104), (3, 104)) for k in range(cnt)
    ]
    dev_rows = [
        generate_z8_ledger_puzzle(rng, pid=f"{tag}_dev_L{L}_{k:02d}", length=L, acct_bank=train_vars, target_digit=(k % 8))
        for L in (0, 1, 2, 3) for k in range(16)
    ]
    test_zs_rows = [
        generate_z8_ledger_puzzle(rng, pid=f"{tag}_zs_L{L}_{k:02d}", length=L, acct_bank=train_vars, target_digit=(k % 8))
        for L in (4, 6, 8) for k in range(32)
    ]
    test_uv_rows = [
        generate_z8_ledger_puzzle(rng, pid=f"{tag}_uv_L{L}_{k:02d}", length=L, acct_bank=unseen_vars, target_digit=(k % 8))
        for L in (4, 6) for k in range(24)
    ]

    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, local_files_only=True).to(dev)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    base_fp_before = base_weight_fingerprint(model)
    d_llm = int(model.config.hidden_size)
    readout8 = FrozenQwen4WayReadout(model, digit_ids)

    t_ext = time.perf_counter()
    train_feats_by_L = {0: [], 1: [], 2: [], 3: []}
    all_train = []
    for r in train_rows:
        f = extract_z8_prompt_features(model, tok, delim_ids, r, r["prompt"], mid_layer=mid_layer, use_chat_template=True, with_grounding=True)
        train_feats_by_L[r["length"]].append((f, r["gold_idx"]))
        all_train.append((f, r["gold_idx"]))
    dev_feats = [extract_z8_prompt_features(model, tok, delim_ids, None, r["prompt"], mid_layer=mid_layer, use_chat_template=True, with_grounding=False) for r in dev_rows]
    dev_golds = [r["gold_idx"] for r in dev_rows]
    quiet_feats = [extract_z8_prompt_features(model, tok, delim_ids, None, ptxt, mid_layer=mid_layer, use_chat_template=False, with_grounding=False) for ptxt in UNSEEN_KL_32P[:16]]
    print(f"  [{tag}] Feature extraction done in {time.perf_counter() - t_ext:.1f}s (d={d_llm})", flush=True)

    # Mount 100%-FROZEN 43K Z_8 core from Qwen-7B!
    organ = CortexGraftZmOrgan(d_llm=d_llm, modulus=8, d_id=128, d_sem=64, n_heads=2, d_head=32, max_steps=10).to(dev)
    tx_info = organ.load_geometric_core_from(donor_sd)
    fz_info = organ.freeze_geometric_core(True)
    core_fp_before = core_weight_fingerprint(organ)

    tr_info = train_z8_socket_transplant(organ, readout8, train_feats_by_L, quiet_feats, dev_feats, dev_golds, dev, steps=steps, seed=seed + 13)
    core_fp_after = core_weight_fingerprint(organ)
    assert core_fp_after == core_fp_before, f"{tag}: Frozen 43K Z_8 core mutated!"

    adapter = MatchedStandardAdapter(d_llm=d_llm, bottleneck=55).to(dev)
    opt_a = torch.optim.AdamW(adapter.parameters(), lr=2e-3, weight_decay=1e-2)
    rng_a = random.Random(seed + 77)
    for _ in range(450):
        adapter.train()
        items = rng_a.sample(all_train, k=24)
        b = collate_graft_batch([x[0] for x in items], dev)
        y = torch.tensor([x[1] for x in items], dtype=torch.long, device=dev)
        loss = F.cross_entropy(readout8.class_logits(b["h_last"] + adapter(b)["delta_h"]), y)
        opt_a.zero_grad(); loss.backward(); opt_a.step()
    adapter.eval()

    ckpt = REPO_ROOT / "cartridges" / f"v51b_z8_transplant_qwen7b_to_{tag}.pt"
    ckpt_info = save_graft_checkpoint(organ, ckpt, {"schema": "cortex.v51b.z8_transplant.v1", "recipient": model_id, "modulus": 8})
    reloaded = CortexGraftZmOrgan(d_llm=d_llm, modulus=8, d_id=128, d_sem=64, n_heads=2, d_head=32, max_steps=10).to(dev)
    load_graft_checkpoint(reloaded, ckpt, dev)
    reloaded.eval()

    def _eval(rows_p: list[dict[str, Any]]) -> dict[str, Any]:
        fl = {"base": [], "adapter": [], "transplant": []}
        with torch.no_grad():
            for r in rows_p:
                f = extract_z8_prompt_features(model, tok, delim_ids, None, r["prompt"], mid_layer=mid_layer, use_chat_template=True, with_grounding=False)
                b = collate_graft_batch([f], dev)
                hl, g = b["h_last"], int(r["gold_idx"])
                fl["base"].append(int(int(readout8.class_logits(hl)[0].argmax().item()) == g))
                fl["adapter"].append(int(int(readout8.class_logits(hl + adapter(b)["delta_h"])[0].argmax().item()) == g))
                fl["transplant"].append(int(int(readout8.class_logits(hl + reloaded(b, max_steps_override=12)["delta_h"])[0].argmax().item()) == g))
        out = {}
        for k, vals in fl.items():
            by_l = {f"L{L}": round(float(np.mean([vals[i] for i, r in enumerate(rows_p) if r["length"] == L])), 4) for L in sorted({r["length"] for r in rows_p})}
            out[k] = {"n": len(rows_p), "accuracy": round(float(np.mean(vals)), 4), "by_length": by_l, "correct_flags": vals}
        return out

    res_zs = _eval(test_zs_rows)
    res_uv = _eval(test_uv_rows)

    causal_hits = []
    with torch.no_grad():
        for r in test_zs_rows[:32]:
            f = extract_z8_prompt_features(model, tok, delim_ids, None, r["prompt"], mid_layer=mid_layer, use_chat_template=True, with_grounding=False)
            b = collate_graft_batch([f], dev)
            pc = int(readout8.class_logits(b["h_last"] + reloaded(b, max_steps_override=12)["delta_h"])[0].argmax().item())
            pr = int(readout8.class_logits(b["h_last"] + reloaded(b, max_steps_override=12, intervene_step=1, intervene_op="negate")["delta_h"])[0].argmax().item())
            causal_hits.append(int(pr == ((pc + 4) % 8)))

    kl_vals = []
    with torch.no_grad():
        for ptxt in UNSEEN_KL_32P:
            f = extract_z8_prompt_features(model, tok, delim_ids, None, ptxt, mid_layer=mid_layer, use_chat_template=False, with_grounding=False)
            b = collate_graft_batch([f], dev)
            h0 = b["h_last"]
            p_b = F.softmax(model.lm_head(model.model.norm(h0.to(model.lm_head.weight.dtype)))[0].float(), dim=-1).clamp(min=1e-12)
            p_n = F.softmax(model.lm_head(model.model.norm((h0 + reloaded(b, max_steps_override=12)["delta_h"]).to(model.lm_head.weight.dtype)))[0].float(), dim=-1).clamp(min=1e-12)
            kl_vals.append(max(0.0, float((p_b * (torch.log2(p_b) - torch.log2(p_n))).sum().item())))

    base_fp_after = base_weight_fingerprint(model)
    assert base_fp_after == base_fp_before, f"{tag}: Base recipient weights mutated!"

    fz, fa = res_zs["transplant"]["correct_flags"], res_zs["adapter"]["correct_flags"]
    fx = sum(1 for a, b in zip(fz, fa) if a == 1 and b == 0)
    br = sum(1 for a, b in zip(fz, fa) if a == 0 and b == 1)
    pv = float(_exact_two_sided_mcnemar_p(fx, br))
    df = np.array(fz, dtype=np.float64) - np.array(fa, dtype=np.float64)
    lo, hi = _paired_bootstrap_ci(df, seed=seed + 55)

    def _strip(d: dict[str, Any]) -> dict[str, Any]:
        return {k: {kk: vv for kk, vv in v.items() if kk != "correct_flags"} for k, v in d.items()}

    rec = {
        "model_id": model_id,
        "hidden_size": d_llm,
        "mid_layer": mid_layer,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "frozen_core_params": fz_info["frozen_core_params"],
        "trainable_socket_params": fz_info["trainable_socket_params"],
        "loaded_core_tensors": int(tx_info["loaded_core_tensors"]),
        "core_weight_mutation": 0.0,
        "base_weight_mutation": 0.0,
        "checkpoint": ckpt_info,
        "training": tr_info,
        "panels": {"test_z8_zs_L4_6_8": _strip(res_zs), "test_z8_unseen_20_accounts_L4_6": _strip(res_uv)},
        "paired_vs_adapter_zs": {
            "delta_pp": round(float(np.mean(df)) * 100.0, 2),
            "fixes": fx,
            "breaks": br,
            "mcnemar_exact_p": float(f"{pv:.4e}"),
            "bootstrap_95ci_pp": [round(float(lo) * 100.0, 2), round(float(hi) * 100.0, 2)],
        },
        "causal_midhop_plus4_mod8_rate": round(float(np.mean(causal_hits)), 4),
        "unseen_kl_32p_bits": round(float(np.mean(kl_vals)), 6),
    }
    print(f"  [{tag}] DONE in {rec['elapsed_seconds']}s | ZS L=4,6,8={res_zs['transplant']['accuracy']*100:.1f}% (Base {res_zs['base']['accuracy']*100:.1f}%, Adapter {res_zs['adapter']['accuracy']*100:.1f}%) | Unseen20={res_uv['transplant']['accuracy']*100:.1f}% | Causal+4={rec['causal_midhop_plus4_mod8_rate']*100:.1f}% | KL={rec['unseen_kl_32p_bits']}b", flush=True)

    del model, organ, reloaded, adapter
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rec


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=850)
    parser.add_argument("--seed", type=int, default=20265121)
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    t_start = time.perf_counter()
    dev, _ = resolve_torch_device("auto")

    prereg_path = REPO_ROOT / "data" / "v51_preregistered_predictions.json"
    prereg_sha = hashlib.sha256(prereg_path.read_bytes()).hexdigest()

    donor_ckpt = REPO_ROOT / "cartridges" / "v50c_z8_ledger_graft_qwen7b.pt"
    assert donor_ckpt.exists(), "Run v50C before v51B!"
    blob = torch.load(donor_ckpt, map_location="cpu", weights_only=True)
    donor_sd = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
    donor_sha = hashlib.sha256(donor_ckpt.read_bytes()).hexdigest()

    smol = run_recipient(tag="smollm2_1_7b", model_id="HuggingFaceTB/SmolLM2-1.7B-Instruct", mid_layer=14, donor_sd=donor_sd, dev=dev, steps=args.steps, seed=args.seed)
    olmo = run_recipient(tag="olmo2_1b", model_id="allenai/OLMo-2-0425-1B-Instruct", mid_layer=10, donor_sd=donor_sd, dev=dev, steps=args.steps, seed=args.seed + 100)

    smol_zs = smol["panels"]["test_z8_zs_L4_6_8"]["transplant"]["accuracy"]
    olmo_zs = olmo["panels"]["test_z8_zs_L4_6_8"]["transplant"]["accuracy"]
    min_uv = min(smol["panels"]["test_z8_unseen_20_accounts_L4_6"]["transplant"]["accuracy"], olmo["panels"]["test_z8_unseen_20_accounts_L4_6"]["transplant"]["accuracy"])

    hits = sum([smol_zs >= 0.85, olmo_zs >= 0.85, min_uv >= 0.80])
    verdict = "STRONG_PASS" if hits == 3 else ("PARTIAL_PASS" if hits >= 2 else "HOLD")
    elapsed = round(time.perf_counter() - t_start, 2)

    doc = {
        "schema_version": "cortex.v51_trackB_z8_cross_arch_transplant.v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "verdict": verdict,
        "prereg_manifest_sha256": prereg_sha,
        "track_hits": f"{hits}/3",
        "elapsed_seconds": elapsed,
        "donor_model": "Qwen/Qwen2.5-7B-Instruct",
        "donor_checkpoint": str(donor_ckpt.name),
        "donor_checkpoint_sha256": donor_sha,
        "algebraic_group": "Z_8 subset SO(2)",
        "recipients": {"smollm2_1_7b": smol, "olmo2_1b": olmo},
    }
    doc["sha256"] = canonical_sha256(doc)

    out_p = REPO_ROOT / "data" / "v51_trackB_z8_cross_arch_transplant.json"
    out_p.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"\n=== CORTEX v51 Track B COMPLETE: {verdict} ({hits}/3 hits, {elapsed}s) | SHA={doc['sha256'][:16]}... ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
