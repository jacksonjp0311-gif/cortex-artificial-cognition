#!/usr/bin/env python3
"""
CORTEX v51 Track C — Simultaneous Dual-Organ Interleaved Joint Prompt Execution (`D_4` + `Z_8`)
===============================================================================================
Hardest composition stress-test yet:
  Every single prompt (`N = 48`, unseen depths `L = 4, 6`) interleaves BOTH:
    - A full wild multi-branch Python sign-flag program (`D_4`, with dead `if False:` poison + noise)
    - A full mod-8 modular account balance ledger (`Z_8`, `12.5%` chance)
  shuffled together inside ONE shared messy context!

Mounts ALL organs (`D_4` Wild Code + `Z_8` Modular Ledger + Active Halt Sentinel) LIVE via
`CortexLiveGenerationBus` on 100%-frozen `Qwen2.5-7B-Instruct` with **ZERO manual task router**,
and runs REAL `model.generate(max_new_tokens=20)` twice against the EXACT SAME interleaved
context (Query 1 -> flag sign, Query 2 -> account mod-8 balance) to score **Joint Dual-Field
Exact Match `(Sign, Digit)`** (random chance `6.25%`!) vs unsteered Base `Qwen2.5-7B`!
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
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cortex_lab.cortex_graft_o2 import CortexGraftO2Organ, load_graft_checkpoint
from cortex_lab.cortex_organ_zm import CortexGraftZmOrgan
from cortex_lab.crucible import canonical_sha256
from cortex_lab.device import resolve_torch_device
from cortex_lab.live_bus import CortexLiveGenerationBus
from scripts.run_v42_v37_full_reload_and_rotated_audit import _exact_two_sided_mcnemar_p, _paired_bootstrap_ci
from scripts.run_v45_cortex_graft_o2_7b import _fingerprint_base_weights as base_weight_fingerprint
from scripts.run_v48_program_state_organ_bus_crucible import _select_lowercase_var_bank
from scripts.run_v50_trackA_contrastive_and_selfboot_7b import generate_v50_wild_puzzle
from scripts.run_v50_trackC_z8_ledger_4organ_bus_7b import generate_z8_ledger_puzzle
from scripts.run_v51_trackA_live_generate_bus_7b import parse_digit_answer, parse_sign_answer


def build_interleaved_joint_case(
    rng: random.Random,
    *,
    pid: str,
    length: int,
    var_bank: list[str],
    target_pos: bool,
    target_digit: int,
) -> dict[str, Any]:
    """Build ONE interleaved program containing disjoint-variable D_4 wild code + Z_8 ledger!"""
    pool = list(var_bank)
    rng.shuffle(pool)
    half = len(pool) // 2
    bank_d4, bank_z8 = pool[:half], pool[half:]

    d4 = generate_v50_wild_puzzle(rng, pid=f"{pid}_d4", length=length, var_bank=bank_d4, target_pos=target_pos)
    z8 = generate_z8_ledger_puzzle(rng, pid=f"{pid}_z8", length=length, acct_bank=bank_z8, target_digit=target_digit, n_distractors=1)

    d4_lines = [ln for ln in d4["prompt"].splitlines() if ln.strip().startswith("-")]
    z8_lines = [ln for ln in z8["prompt"].splitlines() if ln.strip().startswith("-")]
    combined = d4_lines + z8_lines
    rng.shuffle(combined)

    shared_body = "\n".join([
        "Combined Service Trace (interleaved Python conditional sign flags AND mod-8 account ledger entries):",
        *combined,
    ])
    q_d4 = (
        f"{shared_body}\n"
        f"Start: {d4['start_noun']}.\n"
        f"Question: What is the final sign of `{d4['start_noun']}`? Start your reply with Positive or Negative."
    )
    q_z8 = (
        f"{shared_body}\n"
        f"Start: {z8['start_noun']}.\n"
        f"Question: What is the mod-8 balance of account `{z8['start_noun']}` (0..7)? Start your reply with the single digit."
    )
    return {
        "id": pid,
        "length": length,
        "gold_sign": int(d4["gold"]),
        "gold_digit": int(z8["gold_idx"]),
        "prompt_d4": q_d4,
        "prompt_z8": q_z8,
        "n_d4_lines": len(d4_lines),
        "n_z8_lines": len(z8_lines),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=20265151)
    parser.add_argument("--max-new-tokens", type=int, default=20)
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    t_start = time.perf_counter()
    dev, _ = resolve_torch_device("auto")
    qwen_id = "Qwen/Qwen2.5-7B-Instruct"

    prereg_path = REPO_ROOT / "data" / "v51_preregistered_predictions.json"
    prereg_sha = hashlib.sha256(prereg_path.read_bytes()).hexdigest()
    print(f"=== CORTEX v51 Track C: Simultaneous Dual-Organ Interleaved Joint Execution (`D_4` + `Z_8`) ({dev}) ===", flush=True)

    tok = AutoTokenizer.from_pretrained(qwen_id, local_files_only=True)
    train_vars, _ = _select_lowercase_var_bank(tok)
    rng = random.Random(args.seed)

    cases = [
        build_interleaved_joint_case(
            rng,
            pid=f"v51c_L{L}_{k:02d}",
            length=L,
            var_bank=train_vars,
            target_pos=(k % 2 == 0),
            target_digit=(k % 8),
        )
        for L in (4, 6) for k in range(24)
    ]

    v50b_path = REPO_ROOT / "data" / "v50_trackB_adaptive_halt_bus_7b.json"
    tau_halt = 0.22
    if v50b_path.exists():
        tau_halt = float(json.loads(v50b_path.read_text(encoding="utf-8")).get("dev_calibration", {}).get("tau_halt", 0.22))

    model = AutoModelForCausalLM.from_pretrained(qwen_id, dtype=torch.bfloat16, local_files_only=True).to(dev)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    base_fp_before = base_weight_fingerprint(model)
    d_llm = int(model.config.hidden_size)

    d4_organ = CortexGraftO2Organ(d_llm=d_llm, d_id=128, d_sem=64, n_heads=2, d_head=32, max_steps=10).to(dev)
    load_graft_checkpoint(d4_organ, REPO_ROOT / "cartridges" / "v50a_contrastive_wild_graft_qwen7b.pt", dev)
    d4_organ.eval()

    z8_organ = CortexGraftZmOrgan(d_llm=d_llm, modulus=8, d_id=128, d_sem=64, n_heads=2, d_head=32, max_steps=10).to(dev)
    load_graft_checkpoint(z8_organ, REPO_ROOT / "cartridges" / "v50c_z8_ledger_graft_qwen7b.pt", dev)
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

    base_d4_ok, base_z8_ok, base_joint_ok = [], [], []
    bus_d4_ok, bus_z8_ok, bus_joint_ok = [], [], []
    g_d4_on_d4, g_z8_on_d4, g_d4_on_z8, g_z8_on_z8 = [], [], [], []
    samples: list[dict[str, Any]] = []

    with bus:
        for i, c in enumerate(cases):
            # Base Qwen-7B unsteered
            bus.enabled = False
            b_d4_txt = bus.generate_text(c["prompt_d4"], max_new_tokens=args.max_new_tokens, enforce_active_halt=False)["text"]
            b_z8_txt = bus.generate_text(c["prompt_z8"], max_new_tokens=args.max_new_tokens, enforce_active_halt=False)["text"]
            bd4 = int(parse_sign_answer(b_d4_txt) == c["gold_sign"])
            bz8 = int(parse_digit_answer(b_z8_txt) == c["gold_digit"])
            base_d4_ok.append(bd4); base_z8_ok.append(bz8); base_joint_ok.append(int(bd4 == 1 and bz8 == 1))

            # Simultaneous Dual-Organ Bus (ZERO manual router!)
            bus.enabled = True
            r_d4 = bus.generate_text(c["prompt_d4"], max_new_tokens=args.max_new_tokens, enforce_active_halt=True)
            r_z8 = bus.generate_text(c["prompt_z8"], max_new_tokens=args.max_new_tokens, enforce_active_halt=True)
            gd4 = int((not r_d4["halted"]) and parse_sign_answer(r_d4["text"]) == c["gold_sign"])
            gz8 = int((not r_z8["halted"]) and parse_digit_answer(r_z8["text"]) == c["gold_digit"])
            bus_d4_ok.append(gd4); bus_z8_ok.append(gz8); bus_joint_ok.append(int(gd4 == 1 and gz8 == 1))

            g_d4_on_d4.append(float(r_d4["trace"].get("organs", {}).get("d4_code", {}).get("conf_gate", 0.0)))
            g_z8_on_d4.append(float(r_d4["trace"].get("organs", {}).get("z8_ledger", {}).get("conf_gate", 0.0)))
            g_d4_on_z8.append(float(r_z8["trace"].get("organs", {}).get("d4_code", {}).get("conf_gate", 0.0)))
            g_z8_on_z8.append(float(r_z8["trace"].get("organs", {}).get("z8_ledger", {}).get("conf_gate", 0.0)))

            if i < 4:
                samples.append({
                    "id": c["id"],
                    "length": c["length"],
                    "gold_pair": ("Positive" if c["gold_sign"] > 0 else "Negative", c["gold_digit"]),
                    "base_pair_gen": [b_d4_txt[:60], b_z8_txt[:60]],
                    "bus_pair_gen": [r_d4["text"][:60], r_z8["text"][:60]],
                    "bus_joint_ok": bool(gd4 == 1 and gz8 == 1),
                })
            if (i + 1) % 16 == 0:
                print(f"  [v51C] {i+1}/{len(cases)} joint_em={np.mean(bus_joint_ok)*100:.1f}% (D4={np.mean(bus_d4_ok)*100:.1f}%, Z8={np.mean(bus_z8_ok)*100:.1f}%) vs Base joint={np.mean(base_joint_ok)*100:.1f}%", flush=True)

    assert base_weight_fingerprint(model) == base_fp_before, "Frozen base LLM mutated during v51C!"

    fx = sum(1 for a, b in zip(bus_joint_ok, base_joint_ok) if a == 1 and b == 0)
    br = sum(1 for a, b in zip(bus_joint_ok, base_joint_ok) if a == 0 and b == 1)
    pv = float(_exact_two_sided_mcnemar_p(fx, br))
    df = np.array(bus_joint_ok, dtype=np.float64) - np.array(base_joint_ok, dtype=np.float64)
    lo, hi = _paired_bootstrap_ci(df, seed=20265177)

    joint_em = round(float(np.mean(bus_joint_ok)), 4)
    base_joint_em = round(float(np.mean(base_joint_ok)), 4)
    verdict = "STRONG_PASS" if joint_em >= 0.82 else ("PARTIAL_PASS" if joint_em >= 0.65 else "HOLD")
    elapsed = round(time.perf_counter() - t_start, 2)

    doc = {
        "schema_version": "cortex.v51_trackC_dual_organ_joint_prompt.v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "verdict": verdict,
        "prereg_manifest_sha256": prereg_sha,
        "elapsed_seconds": elapsed,
        "base_model": qwen_id,
        "base_weight_mutation": 0.0,
        "manual_task_router_used": False,
        "n_interleaved_cases": len(cases),
        "random_joint_chance": 0.0625,
        "base_scores": {
            "d4_flag_em": round(float(np.mean(base_d4_ok)), 4),
            "z8_ledger_em": round(float(np.mean(base_z8_ok)), 4),
            "joint_dual_em": base_joint_em,
        },
        "live_bus_scores": {
            "d4_flag_em": round(float(np.mean(bus_d4_ok)), 4),
            "z8_ledger_em": round(float(np.mean(bus_z8_ok)), 4),
            "joint_dual_em": joint_em,
        },
        "paired_joint_vs_base": {
            "delta_pp": round(float(np.mean(df)) * 100.0, 2),
            "fixes": fx,
            "breaks": br,
            "mcnemar_exact_p": float(f"{pv:.4e}"),
            "bootstrap_95ci_pp": [round(float(lo) * 100.0, 2), round(float(hi) * 100.0, 2)],
        },
        "interleaved_gate_matrix": {
            "d4_gate_on_d4_query": round(float(np.mean(g_d4_on_d4)), 4),
            "z8_gate_on_d4_query": round(float(np.mean(g_z8_on_d4)), 4),
            "d4_gate_on_z8_query": round(float(np.mean(g_d4_on_z8)), 4),
            "z8_gate_on_z8_query": round(float(np.mean(g_z8_on_z8)), 4),
        },
        "samples": samples,
    }
    doc["sha256"] = canonical_sha256(doc)

    out_p = REPO_ROOT / "data" / "v51_trackC_dual_organ_joint_prompt_7b.json"
    out_p.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"\n=== CORTEX v51 Track C COMPLETE: {verdict} ({elapsed}s) ===", flush=True)
    print(f"  Interleaved Joint (Sign, Digit): Base={base_joint_em*100:.1f}% -> Live 4-Organ Bus={joint_em*100:.1f}% (D4={doc['live_bus_scores']['d4_flag_em']*100:.1f}%, Z8={doc['live_bus_scores']['z8_ledger_em']*100:.1f}%) | p={pv:.2e} | SHA={doc['sha256'][:16]}...", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
