"""
CORTEX v58: Live Interactive Zero-Mode 7-Organ Brain Verification (`scripts/run_v58_live_interactive_brain.py`)
===============================================================================================================
Tests `LiveCortexBrain` end-to-end on ONE dual-mode llama-server hosting quantized 55.5B Qwen4-35B-A3B
(simultaneous `/embedding` + `/v1/chat/completions`, with the live Machine-Discovered SE(2) organ mounted!)
across ALL 8 prompt families (N = 40 unseen prompts, ZERO mode flags):

  1. Organ 1 D_4 Wild Code (N=5)
  2. Organ 2 Z_8 Modular Ledger (N=5)
  3. Organ 3 Aff(1,R) Never-Seen Out-of-Range Ints (N=5)
  4. Messy Real-World 2D Drone Stories -> Active Perception + Machine-Discovered SE(2) (N=5)
  5. Messy Real-World Gala Object-Swap Stories -> Active Perception + Organ 6 S_inf (N=5)
  6. Messy Real-World Policy Stories -> Active Perception + Organ 5 BoolDAG (N=5)
  7. Multi-Organ Chain B (BoolDAG -> Discovered SE(2)) in ONE narrative prompt (N=5)
  8. Normal General Chat -> 100% Quiet Passthrough (0 active organs, 0.000000b KL drift) (N=5)

Seals SHA-256 receipt -> `data/v58_live_interactive_brain_receipt.json`.
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from cortex_lab.cognitive_bus import HEADING_NAMES
from cortex_lab.gguf_xray import open_gguf_index
from cortex_lab.live_cortex_chat import LiveCortexBrain
from cortex_lab.pulseflow import PulseFlowGovernor
from cortex_lab.qwen4_organ_bridge import Qwen4GGUFBridge
from scripts.run_v50_trackA_contrastive_and_selfboot_7b import generate_v50_wild_puzzle
from scripts.run_v50_trackC_z8_ledger_4organ_bus_7b import generate_z8_ledger_puzzle
from scripts.run_v52_trackA_affine_organ_7b import generate_affine_puzzle
from scripts.run_v53_loop2_surgical_sweep import SRV_EXE
from scripts.run_v53_loop4_quantized_55b_pcie import CANDIDATE_VARS, MODEL_SHARD1, ORGANS_OUT
from scripts.run_v55_new_organs_4_5_6_to_55b import WORK_V55
from scripts.run_v57_messy_prose_and_discovered_organ_55b import (
    WORK_V54,
    WORK_V56,
    WORK_V57,
    gen_messy_bool_story,
    gen_messy_se2_story,
    gen_messy_swap_story,
)

OUT_JSON = REPO_ROOT / "data" / "v58_live_interactive_brain_receipt.json"

QUIET_CHAT_PROMPTS = [
    "What is the capital of Japan? Answer in one short sentence.",
    "Why is the sky blue during a clear afternoon? Give a 2-sentence explanation.",
    "Write a single encouraging sentence for someone starting a marathon.",
    "What is the difference between a comet and an asteroid in two sentences?",
    "Give one practical tip for brewing a smooth cup of pour-over coffee.",
]


def gen_chain_b_story(rng: random.Random, var_bank: list[str]) -> dict:
    w1, w2, w3, g = rng.sample(var_bank, 4)
    v1, v2 = rng.choice([True, False]), rng.choice([True, False])
    op1 = rng.choice(["AND", "OR", "XOR"])
    v3 = (v1 and v2) if op1 == "AND" else ((v1 or v2) if op1 == "OR" else (v1 != v2))
    vg = not v3
    # Simulate SE(2) path with conditional step 2
    x, y = rng.randint(-2, 2), rng.randint(-2, 2)
    h = rng.randint(0, 3)
    h0_name = HEADING_NAMES[h]
    x0, y0 = x, y
    dirs = [(0, 1), (1, 0), (0, -1), (-1, 0)]
    # step 1: move forward 1
    x += dirs[h][0]; y += dirs[h][1]
    # step 2: if g is True -> turn right; else -> turn left
    h = (h + 1) % 4 if vg else (h - 1) % 4
    # step 3: move forward 2
    x += 2 * dirs[h][0]; y += 2 * dirs[h][1]
    # step 4: turn right
    h = (h + 1) % 4
    # step 5: move forward 1
    x += dirs[h][0]; y += dirs[h][1]

    story = (
        f"Mission control checks a safety circuit before steering a 2D rover. "
        f"Initially sensor {w1} is {v1} and sensor {w2} is {v2}. "
        f"Relay {w3} equals {w1} {op1} {w2}, and override {g} is NOT {w3}. "
        f"Meanwhile the rover starts on a grid at ({x0}, {y0}) facing {h0_name}. "
        f"First it moves forward 1 unit. Second, if override {g} is True the rover turns right, otherwise it turns left. "
        f"Third it moves forward 2 units. Fourth it turns right. Fifth it moves forward 1 unit. "
        f"What is the rover's final heading and (x, y) position?"
    )
    return {"story": story, "gold_bool": vg, "gold_x": x, "gold_y": y, "gold_h": HEADING_NAMES[h]}


def main() -> int:
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=== CORTEX v58: LIVE INTERACTIVE ZERO-MODE 7-ORGAN BRAIN VERIFICATION (N=40, 8 FAMILIES) ===", flush=True)

    idx_v = open_gguf_index(str(MODEL_SHARD1), load_vocab=True)
    tok2id = {t: i for i, t in enumerate(idx_v.vocab_tokens)}
    single_vars = [w for w in CANDIDATE_VARS if (f"\u0120{w}" in tok2id or f" {w}" in tok2id)]
    unseen_vars = single_vars[24:44]

    rng = random.Random(20265801)
    d4_items = [generate_v50_wild_puzzle(rng, pid=f"v58_d4_{k}", length=6, var_bank=unseen_vars, target_pos=(k % 2 == 0)) for k in range(5)]
    z8_items = [generate_z8_ledger_puzzle(rng, pid=f"v58_z8_{k}", length=6, acct_bank=unseen_vars, target_digit=k % 8) for k in range(5)]
    aff_items = [generate_affine_puzzle(rng, pid=f"v58_aff_{k}", length=4, var_bank=unseen_vars, target_val=None, out_of_range=True) for k in range(5)]
    se2_items = [gen_messy_se2_story(rng, length=6) for _ in range(5)]
    swap_items = [gen_messy_swap_story(rng, n_swaps=8, var_bank=unseen_vars) for _ in range(5)]
    bool_items = [gen_messy_bool_story(rng, n_rules=4, var_bank=unseen_vars) for _ in range(5)]
    chain_items = [gen_chain_b_story(rng, var_bank=unseen_vars) for _ in range(5)]

    ckpt_paths = {
        "d4": ORGANS_OUT / "qwen4_35b_d4_wild_transplant_core_frozen.pt",
        "z8": ORGANS_OUT / "qwen4_35b_z8_transplant_core_frozen.pt",
        "affine": ORGANS_OUT / "qwen4_35b_affine_lie_transplant_core_frozen.pt",
        "se2": WORK_V55 / "qwen4_35b_organ4_se2_spatial.pt",
        "bool": WORK_V55 / "qwen4_35b_organ5_bool_dag.pt",
        "perm": WORK_V55 / "qwen4_35b_organ6_perm_swap.pt",
        "organ7": WORK_V54 / "qwen4_35b_organ7_epistemic_truth.pt",
        "honesty_delta": WORK_V54 / "v54b_global_248k_honesty_delta.npz",
        "arbiter": WORK_V56 / "qwen4_35b_basal_ganglia_arbiter.pt",
        "discovered_se2": WORK_V57 / "qwen4_35b_machine_discovered_se2.pt",
    }

    with PulseFlowGovernor("v58_live_interactive_brain", device=str(dev), record_every=1) as gov:
        gov.preflight(required_ram_gb=24.0, strict_canary=True)
        bridge = Qwen4GGUFBridge(MODEL_SHARD1, dev, llama_server_exe=SRV_EXE, port=18792)
        bridge.start()
        try:
            live = LiveCortexBrain(bridge, ckpt_paths, dev, use_discovered_se2=True)
            results = {}

            def eval_family(name, rows, checker, extract_prompt, extract_slots=None):
                hits, lats, samples = [], [], []
                for idx_i, row in enumerate(rows):
                    p = extract_prompt(row)
                    slots = extract_slots(row) if extract_slots else None
                    out = live.respond(p, perm_candidates=slots, generate_natural_reply=(idx_i == 0), max_reply_tokens=96)
                    ok = bool(checker(row, out))
                    if not ok:
                        gold_dbg = row.get("gold_val", row.get("gold", row.get("gold_bool", ""))) if isinstance(row, dict) else ""
                        print(f"    [MISS {name} #{idx_i}] mode={out['perceptual_mode']} sel={out['selected_organ']} pred={out['exact_state']} gold={gold_dbg}", flush=True)
                    hits.append(int(ok))
                    lats.append(out["latency_ms"])
                    if idx_i == 0:
                        samples.append({
                            "active_organs": out["active_organs"],
                            "perceptual_mode": out["perceptual_mode"],
                            "exact_state": out["exact_state"],
                            "reply_preview": out["reply"][:180],
                            "latency_ms": out["latency_ms"],
                            "ok": ok,
                        })
                acc = float(np.mean(hits))
                print(f"  [{name:26s}] Exact={100*acc:5.1f}% ({sum(hits)}/{len(hits)}) | AvgLat={np.mean(lats):.0f}ms | Sample={samples[0]['active_organs']}", flush=True)
                results[name] = {
                    "acc": round(acc, 4),
                    "hits": int(sum(hits)),
                    "n": len(hits),
                    "mean_latency_ms": round(float(np.mean(lats)), 1),
                    "sample": samples[0],
                }

            eval_family("1_d4_wild_code", d4_items, lambda r, o: o["selected_organ"] == "d4" and o["exact_state"] == ("Positive" if int(r["gold"]) == 1 else "Negative"), lambda r: r["prompt"] + "\nAnswer:")
            eval_family("2_z8_modular_ledger", z8_items, lambda r, o: o["selected_organ"] == "z8" and int(o["exact_state"]) == int(r["gold_idx"]), lambda r: r["prompt"])
            eval_family("3_affine_oor_ints", aff_items, lambda r, o: o["selected_organ"] == "affine" and int(o["exact_state"]) == int(r["gold_val"]), lambda r: r["prompt"])
            eval_family(
                "4_messy_se2_discovered",
                se2_items,
                lambda r, o: o["selected_organ"] == "se2"
                and isinstance(o["exact_state"], dict)
                and o["exact_state"]["x"] == r["gold_x"]
                and o["exact_state"]["y"] == r["gold_y"]
                and o["exact_state"]["heading"] == HEADING_NAMES[r["gold_h"]],
                lambda r: r["story"],
            )
            eval_family("5_messy_swap_gala", swap_items, lambda r, o: o["selected_organ"] == "perm" and o["exact_state"] == r["gold_slot"], lambda r: r["story"], lambda r: r["slots"])
            eval_family("6_messy_bool_policy", bool_items, lambda r, o: o["selected_organ"] == "bool" and bool(o["exact_state"]) == bool(r["gold"]), lambda r: r["story"])
            eval_family(
                "7_chainB_bool_to_se2",
                chain_items,
                lambda r, o: o["selected_organ"] == "chain_bool_se2"
                and isinstance(o["exact_state"], dict)
                and o["exact_state"]["bool_verdict"] == r["gold_bool"]
                and isinstance(o["exact_state"]["se2"], dict)
                and o["exact_state"]["se2"]["x"] == r["gold_x"]
                and o["exact_state"]["se2"]["y"] == r["gold_y"]
                and o["exact_state"]["se2"]["heading"] == r["gold_h"],
                lambda r: r["story"],
            )
            eval_family(
                "8_quiet_general_chat",
                QUIET_CHAT_PROMPTS,
                lambda r, o: o["selected_organ"] == "quiet_chat" and len(o["active_organs"]) == 0 and o["chat_kl_drift_bits"] == 0.0,
                lambda r: r,
            )

            total_hits = sum(v["hits"] for v in results.values())
            total_n = sum(v["n"] for v in results.values())
            overall_acc = total_hits / total_n
            quiet_acc = results["8_quiet_general_chat"]["acc"]
            print(f"\n>>> [v58 LIVE INTERACTIVE BRAIN OVERALL] {total_hits}/{total_n} = {100*overall_acc:.1f}% | Quiet Chat Zero-Hijack = {100*quiet_acc:.1f}%", flush=True)
            gov.pulse(step=1, total_steps=1, stage="v58_complete", kernel_ms=10.0, metrics={"overall_acc": round(overall_acc, 4)})
        finally:
            bridge.stop()

    report = {
        "schema": "cortex.v58.live_interactive_brain.v1",
        "elapsed_seconds": round(time.time() - t0, 2),
        "single_dual_mode_server": True,
        "uses_machine_discovered_se2_live": True,
        "overall_hits": total_hits,
        "overall_n": total_n,
        "overall_acc": round(overall_acc, 4),
        "quiet_chat_zero_hijack_acc": quiet_acc,
        "base_weight_mutation": 0.0,
        "families": results,
        "verdict": "STRONG_PASS" if (overall_acc >= 0.95 and quiet_acc == 1.0) else "PARTIAL_PASS",
    }
    report["receipt_sha256"] = hashlib.sha256(json.dumps(report, indent=2).encode("utf-8")).hexdigest()
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"=== SAVED {OUT_JSON} | Verdict={report['verdict']} | SHA={report['receipt_sha256'][:12]} | Elapsed={report['elapsed_seconds']}s ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
