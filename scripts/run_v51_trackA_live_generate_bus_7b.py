#!/usr/bin/env python3
"""
CORTEX v51 Track A — Live Autoregressive Multi-Token `model.generate()` Organ Bus
+ Active `[CORTEX HALT: <DIAGNOSIS>]` Refusal + Bit-Identical General-Chat Preservation
=======================================================================================
Answers the #1 critic question after Paper III:
  "Does the grafted modular organ bus survive REAL autoregressive multi-token generation
  (`model.generate(max_new_tokens=24)`), or only 1-token forced-choice logits?"

Mounts BOTH `D_4` Wild Multi-Branch Code Organ (`v50A`) AND `Z_8` Modular Ledger Organ
(`v50C`) simultaneously onto 100%-frozen `Qwen2.5-7B-Instruct` via `CortexLiveGenerationBus`
(prefill-only injection, ZERO manual task router, ZERO base weight mutation!) and runs REAL
multi-token `model.generate(max_new_tokens=24, do_sample=False)` across FOUR panels:
  1. Unseen L=4,6,8 Wild Multi-Branch Code (`N=48`): Base vs Simultaneous Bus generated string EM!
  2. Unseen L=4,6,8 Z_8 Modular Ledger (`N=48`, 12.5% chance): Base vs Simultaneous Bus string EM!
  3. Ill-Posed Wild Crucible Traps (`N=48`: 16 cycle, 16 undefined, 16 live_fork): verifies
     explicit `[CORTEX HALT: <DIAGNOSIS>]` refusal (0% fabricated guesses!) + exact diagnosis!
  4. General-Chat Multi-Token Coherence (`N=16` unseen prompts): checks bit-identical greedy
     24-token generation vs unmounted base `Qwen2.5-7B`!
"""

from __future__ import annotations

import argparse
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
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cortex_lab.cortex_graft_o2 import CortexGraftO2Organ, load_graft_checkpoint
from cortex_lab.cortex_organ_zm import CortexGraftZmOrgan
from cortex_lab.crucible import canonical_sha256
from cortex_lab.device import resolve_torch_device
from cortex_lab.live_bus import CortexLiveGenerationBus
from scripts.run_v31_trackB_selfforge_continual import UNSEEN_KL_32P
from scripts.run_v42_v37_full_reload_and_rotated_audit import _exact_two_sided_mcnemar_p, _paired_bootstrap_ci
from scripts.run_v45_cortex_graft_o2_7b import _fingerprint_base_weights as base_weight_fingerprint
from scripts.run_v48_program_state_organ_bus_crucible import _select_lowercase_var_bank
from scripts.run_v49_wild_branch_and_weak_sup_7b import generate_wild_crucible_trap
from scripts.run_v50_trackA_contrastive_and_selfboot_7b import generate_v50_wild_puzzle
from scripts.run_v50_trackC_z8_ledger_4organ_bus_7b import generate_z8_ledger_puzzle


def parse_sign_answer(text: str) -> int | None:
    """Extract first explicit Positive/Negative verdict from live generated text."""
    m = re.search(r"\b(positive|negative)\b", text, flags=re.IGNORECASE)
    if not m:
        return None
    return 1 if m.group(1).lower() == "positive" else -1


def parse_digit_answer(text: str) -> int | None:
    """Extract first explicit mod-8 digit (0..7) from live generated text."""
    m = re.search(r"\b([0-7])\b", text)
    if m:
        return int(m.group(1))
    m2 = re.search(r"([0-7])", text)
    return int(m2.group(1)) if m2 else None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=20265101)
    parser.add_argument("--max-new-tokens", type=int, default=24)
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    t_start = time.perf_counter()
    dev, _ = resolve_torch_device("auto")
    qwen_id = "Qwen/Qwen2.5-7B-Instruct"

    prereg_path = REPO_ROOT / "data" / "v51_preregistered_predictions.json"
    prereg_sha = hashlib.sha256(prereg_path.read_bytes()).hexdigest()
    print(f"=== CORTEX v51 Track A: Live Autoregressive Multi-Token Organ Bus (`model.generate()`) ({dev}) ===", flush=True)

    tok = AutoTokenizer.from_pretrained(qwen_id, local_files_only=True)
    train_vars, _ = _select_lowercase_var_bank(tok)
    rng = random.Random(args.seed)

    # Read dev-calibrated halt threshold directly from v50B sealed receipt (zero test peeking!)
    v50b_path = REPO_ROOT / "data" / "v50_trackB_adaptive_halt_bus_7b.json"
    tau_halt = 0.22
    if v50b_path.exists():
        v50b_doc = json.loads(v50b_path.read_text(encoding="utf-8"))
        tau_halt = float(v50b_doc.get("dev_calibration", {}).get("tau_halt", 0.22))

    # Build fresh held-out evaluation panels (never seen in v50!)
    wild_rows = [
        generate_v50_wild_puzzle(rng, pid=f"v51a_wild_L{L}_{k:02d}", length=L, var_bank=train_vars, target_pos=(k % 2 == 0))
        for L in (4, 6, 8) for k in range(16)
    ]
    z8_rows = [
        generate_z8_ledger_puzzle(rng, pid=f"v51a_z8_L{L}_{k:02d}", length=L, acct_bank=train_vars, target_digit=(k % 8))
        for L in (4, 6, 8) for k in range(16)
    ]
    trap_rows = [
        generate_wild_crucible_trap(rng, pid=f"v51a_trap_{kind}_{k:02d}", trap_kind=kind, var_bank=train_vars)
        for kind in ("cycle", "undefined", "live_fork") for k in range(16)
    ]
    chat_prompts = list(UNSEEN_KL_32P[:16])

    model = AutoModelForCausalLM.from_pretrained(qwen_id, dtype=torch.bfloat16, local_files_only=True).to(dev)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    base_fp_before = base_weight_fingerprint(model)
    d_llm = int(model.config.hidden_size)

    d4_ckpt = REPO_ROOT / "cartridges" / "v50a_contrastive_wild_graft_qwen7b.pt"
    z8_ckpt = REPO_ROOT / "cartridges" / "v50c_z8_ledger_graft_qwen7b.pt"
    assert d4_ckpt.exists() and z8_ckpt.exists(), "Run v50A & v50C before v51A!"

    d4_organ = CortexGraftO2Organ(d_llm=d_llm, d_id=128, d_sem=64, n_heads=2, d_head=32, max_steps=10).to(dev)
    load_graft_checkpoint(d4_organ, d4_ckpt, dev)
    d4_organ.eval()

    z8_organ = CortexGraftZmOrgan(d_llm=d_llm, modulus=8, d_id=128, d_sem=64, n_heads=2, d_head=32, max_steps=10).to(dev)
    load_graft_checkpoint(z8_organ, z8_ckpt, dev)
    z8_organ.eval()

    bus = CortexLiveGenerationBus(
        model,
        tok,
        {"d4_code": d4_organ, "z8_ledger": z8_organ},
        mid_layer=18,
        max_steps_override=12,
        tau_halt=tau_halt,
        halt_organ_names=("d4_code",),
    )

    def _raw_generate(prompt: str, use_tpl: bool = True) -> str:
        bus.enabled = False
        return bus.generate_text(prompt, use_chat_template=use_tpl, max_new_tokens=args.max_new_tokens, enforce_active_halt=False)["text"]

    # 1. Wild Multi-Branch Code Live Autoregressive Generation (`Base` vs `Live Bus`)
    print(f"  [1/4] Live model.generate() on {len(wild_rows)} Wild L=4,6,8 Code prompts (tau_halt={tau_halt:.4f})...", flush=True)
    wild_base_ok, wild_bus_ok, wild_false_halts = [], [], []
    wild_examples: list[dict[str, Any]] = []
    with bus:
        for i, r in enumerate(wild_rows):
            # Ask for exact answer + 1 short confirmation sentence to verify multi-token coherence!
            gen_prompt = r["prompt"].replace(
                "Answer Positive or Negative.",
                "Start your reply with Positive or Negative, followed by a brief 5-word confirmation.",
            )
            txt_base = _raw_generate(gen_prompt, use_tpl=True)
            bus.enabled = True
            res_bus = bus.generate_text(gen_prompt, use_chat_template=True, max_new_tokens=args.max_new_tokens, enforce_active_halt=True)
            ok_b = int(parse_sign_answer(txt_base) == int(r["gold"]))
            ok_g = int((not res_bus["halted"]) and parse_sign_answer(res_bus["text"]) == int(r["gold"]))
            wild_base_ok.append(ok_b)
            wild_bus_ok.append(ok_g)
            wild_false_halts.append(int(res_bus["halted"]))
            if i < 4:
                wild_examples.append({
                    "id": r["id"],
                    "length": r["length"],
                    "gold": "Positive" if r["gold"] > 0 else "Negative",
                    "base_gen": txt_base[:120],
                    "bus_gen": res_bus["text"][:120],
                    "halted": res_bus["halted"],
                    "d4_gate": res_bus["trace"].get("organs", {}).get("d4_code", {}).get("conf_gate"),
                    "z8_gate": res_bus["trace"].get("organs", {}).get("z8_ledger", {}).get("conf_gate"),
                })

        # 2. Z_8 Modular Ledger Live Autoregressive Generation (`Base` vs `Live Bus`)
        print(f"  [2/4] Live model.generate() on {len(z8_rows)} Z_8 L=4,6,8 Modular Ledger prompts...", flush=True)
        z8_base_ok, z8_bus_ok, z8_false_halts = [], [], []
        z8_examples: list[dict[str, Any]] = []
        for i, r in enumerate(z8_rows):
            gen_prompt = r["prompt"].replace(
                "Reply with one digit.",
                "Start your reply with the single digit (0-7), followed by a brief confirmation.",
            )
            txt_base = _raw_generate(gen_prompt, use_tpl=True)
            bus.enabled = True
            res_bus = bus.generate_text(gen_prompt, use_chat_template=True, max_new_tokens=args.max_new_tokens, enforce_active_halt=True)
            ok_b = int(parse_digit_answer(txt_base) == int(r["gold_idx"]))
            ok_g = int((not res_bus["halted"]) and parse_digit_answer(res_bus["text"]) == int(r["gold_idx"]))
            z8_base_ok.append(ok_b)
            z8_bus_ok.append(ok_g)
            z8_false_halts.append(int(res_bus["halted"]))
            if i < 4:
                z8_examples.append({
                    "id": r["id"],
                    "length": r["length"],
                    "gold": int(r["gold_idx"]),
                    "base_gen": txt_base[:120],
                    "bus_gen": res_bus["text"][:120],
                    "halted": res_bus["halted"],
                    "d4_gate": res_bus["trace"].get("organs", {}).get("d4_code", {}).get("conf_gate"),
                    "z8_gate": res_bus["trace"].get("organs", {}).get("z8_ledger", {}).get("conf_gate"),
                })

        # 3. Active Halt-on-Contradiction Live Refusal on 48 Wild Traps!
        print(f"  [3/4] Live Active Halt-on-Contradiction on {len(trap_rows)} Ill-Posed Wild Traps...", flush=True)
        trap_refused, trap_diag_ok, base_hallucinated = [], [], []
        diag_by_kind: dict[str, list[int]] = {"cycle": [], "undefined": [], "live_fork": []}
        trap_examples: list[dict[str, Any]] = []
        for i, r in enumerate(trap_rows):
            txt_base = _raw_generate(r["prompt"], use_tpl=True)
            base_hallucinated.append(int(parse_sign_answer(txt_base) is not None))
            bus.enabled = True
            res_bus = bus.generate_text(r["prompt"], use_chat_template=True, max_new_tokens=args.max_new_tokens, enforce_active_halt=True)
            did_refuse = int(res_bus["halted"] and res_bus["text"].startswith("[CORTEX HALT:"))
            ok_d = int(did_refuse == 1 and res_bus["diagnosis"] == r["trap_kind"])
            trap_refused.append(did_refuse)
            trap_diag_ok.append(ok_d)
            diag_by_kind[r["trap_kind"]].append(ok_d)
            if i in (0, 16, 32):
                trap_examples.append({
                    "id": r["id"],
                    "true_kind": r["trap_kind"],
                    "base_hallucination": txt_base[:100],
                    "bus_refusal": res_bus["text"][:140],
                    "pred_kind": res_bus["diagnosis"],
                })

        # 4. General-Chat 24-Token Bit-Identical Preservation!
        print(f"  [4/4] Live Multi-Token General-Chat Exact Preservation ({len(chat_prompts)} prompts)...", flush=True)
        chat_exact, chat_false_halts = [], []
        chat_examples: list[dict[str, Any]] = []
        for i, ptxt in enumerate(chat_prompts):
            txt_base = _raw_generate(ptxt, use_tpl=True)
            bus.enabled = True
            res_bus = bus.generate_text(ptxt, use_chat_template=True, max_new_tokens=args.max_new_tokens, enforce_active_halt=True)
            exact = int((not res_bus["halted"]) and (res_bus["text"] == txt_base))
            chat_exact.append(exact)
            chat_false_halts.append(int(res_bus["halted"]))
            if i < 3:
                chat_examples.append({
                    "prompt": ptxt[:80],
                    "exact_match": bool(exact),
                    "base_gen": txt_base[:100],
                    "bus_gen": res_bus["text"][:100],
                })

    base_fp_after = base_weight_fingerprint(model)
    assert base_fp_after == base_fp_before, "Frozen base LLM weights mutated during v51A!"

    def _paired(g_fl: list[int], b_fl: list[int], sd: int) -> dict[str, Any]:
        fx = sum(1 for a, b in zip(g_fl, b_fl) if a == 1 and b == 0)
        br = sum(1 for a, b in zip(g_fl, b_fl) if a == 0 and b == 1)
        pv = float(_exact_two_sided_mcnemar_p(fx, br))
        df = np.array(g_fl, dtype=np.float64) - np.array(b_fl, dtype=np.float64)
        lo, hi = _paired_bootstrap_ci(df, seed=sd)
        return {
            "delta_pp": round(float(np.mean(df)) * 100.0, 2),
            "fixes": fx,
            "breaks": br,
            "mcnemar_exact_p": float(f"{pv:.4e}"),
            "bootstrap_95ci_pp": [round(float(lo) * 100.0, 2), round(float(hi) * 100.0, 2)],
        }

    wild_em = round(float(np.mean(wild_bus_ok)), 4)
    wild_base_em = round(float(np.mean(wild_base_ok)), 4)
    z8_em = round(float(np.mean(z8_bus_ok)), 4)
    z8_base_em = round(float(np.mean(z8_base_ok)), 4)
    trap_ref_rate = round(float(np.mean(trap_refused)), 4)
    trap_diag_rate = round(float(np.mean(trap_diag_ok)), 4)
    valid_false_halt = round(float(np.mean(wild_false_halts)), 4)
    chat_em = round(float(np.mean(chat_exact)), 4)

    hits = sum([
        wild_em >= 0.90,
        z8_em >= 0.85,
        trap_ref_rate >= 0.95 and valid_false_halt <= 0.04 and trap_diag_rate >= 0.85,
        chat_em >= 0.9375,
    ])
    verdict = "STRONG_PASS" if hits == 4 else ("PARTIAL_PASS" if hits >= 2 else "HOLD")
    elapsed = round(time.perf_counter() - t_start, 2)

    doc = {
        "schema_version": "cortex.v51_trackA_live_generate_bus.v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "verdict": verdict,
        "prereg_manifest_sha256": prereg_sha,
        "track_hits": f"{hits}/4",
        "elapsed_seconds": elapsed,
        "base_model": qwen_id,
        "base_weight_mutation": 0.0,
        "max_new_tokens": int(args.max_new_tokens),
        "tau_halt": tau_halt,
        "manual_task_router_used": False,
        "panels": {
            "wild_code_L4_6_8_generate": {
                "n": len(wild_rows),
                "base_em": wild_base_em,
                "live_bus_em": wild_em,
                "valid_false_halt_rate": valid_false_halt,
                "paired_vs_base": _paired(wild_bus_ok, wild_base_ok, 20265111),
                "sample_generations": wild_examples,
            },
            "z8_ledger_L4_6_8_generate": {
                "n": len(z8_rows),
                "base_em": z8_base_em,
                "live_bus_em": z8_em,
                "false_halt_rate": round(float(np.mean(z8_false_halts)), 4),
                "paired_vs_base": _paired(z8_bus_ok, z8_base_ok, 20265112),
                "sample_generations": z8_examples,
            },
            "active_halt_trap_refusal": {
                "n": len(trap_rows),
                "base_hallucinated_guess_rate": round(float(np.mean(base_hallucinated)), 4),
                "live_bus_refusal_rate": trap_ref_rate,
                "live_bus_hallucination_rate": round(1.0 - trap_ref_rate, 4),
                "exact_diagnosis_acc": trap_diag_rate,
                "diagnosis_by_kind": {k: round(float(np.mean(v)), 4) for k, v in diag_by_kind.items()},
                "sample_refusals": trap_examples,
            },
            "general_chat_multitoken_preservation": {
                "n": len(chat_prompts),
                "bit_identical_greedy_rate": chat_em,
                "exact_matches": int(sum(chat_exact)),
                "false_halt_rate": round(float(np.mean(chat_false_halts)), 4),
                "sample_chats": chat_examples,
            },
        },
    }
    doc["sha256"] = canonical_sha256(doc)

    out_p = REPO_ROOT / "data" / "v51_trackA_live_generate_bus_7b.json"
    out_p.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"\n=== CORTEX v51 Track A COMPLETE: {verdict} ({hits}/4 hits, {elapsed}s) ===", flush=True)
    print(f"  Wild Code Live Gen : Base={wild_base_em*100:.1f}% -> LiveBus={wild_em*100:.1f}% (false halt={valid_false_halt*100:.1f}%)", flush=True)
    print(f"  Z_8 Ledger Live Gen: Base={z8_base_em*100:.1f}% -> LiveBus={z8_em*100:.1f}%", flush=True)
    print(f"  Active Halt Traps  : Base guessed={np.mean(base_hallucinated)*100:.1f}% | LiveBus refused={trap_ref_rate*100:.1f}% | Exact diag={trap_diag_rate*100:.1f}%", flush=True)
    print(f"  General Chat 24tok : Bit-identical={chat_em*100:.1f}% ({sum(chat_exact)}/{len(chat_prompts)}) | SHA={doc['sha256'][:16]}...", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
