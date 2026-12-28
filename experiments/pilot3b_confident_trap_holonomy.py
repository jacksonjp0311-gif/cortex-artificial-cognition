"""
Phase 0b Pilot 3b: Zero-Label Intrinsic Gauge Holonomy on CONFIDENT Cognitive,
Comparison, Logic-Flip, Unit-Scale, and Reversal Traps
===============================================================================
Directly tests the exact regime where single-path token entropy is BLIND:
confident systematic biases / hallucinations (low entropy, high confidence,
WRONG answer!), including:
  - Decimal comparison traps ("9.11 vs 9.9", "1.12 vs 1.2") under order-swap gauge (A>B vs B<A)
  - Logical transitivity & negation-flip traps under contrapositive/swap gauge
  - Physical unit & scaling traps ("1 kg feathers vs 900 g lead", "1000 mL vs 1.2 L") under unit-swap gauge
  - Relational reversal traps ("Alice is taller than Bob -> who is shorter?") under inverse-relation gauge

For every binary/categorical decision x, we run Qwen2.5-1.5B-Instruct on:
  1. Direct path y_0 = M(x) (capturing exact single-path entropy H_t and top1-top2 margin)
  2. Superficial formatting/wording jitter null control y_null = M(jitter(x))
  3. Exact Gauge Symmetry transform y_g = g^{-1}(M(g(x))) (operand swap / dual question / inverse relation!)
  4. Inverse Bijection check M_inv(y_0) (ask M to verify the implied dual statement!)

Notice: ZERO ground-truth labels are ever shown to the detector!
Hard Survive / Kill Gate:
  - Gauge Holonomy AUROC MUST beat Single-Path Entropy by >= +0.10 AND beat
    both Top1-Top2 Margin and Random Reword Null Control!

Zero symbioteos imports. Strictly zero AI dashes.
"""
from __future__ import annotations

import json
import os
import pathlib
import sys
import time
from typing import Any

for _ev in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
    os.environ.pop(_ev, None)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


def build_confident_trap_suite() -> list[dict[str, Any]]:
    """
    48 YES/NO and A/B decision problems spanning 4 domains where small LLMs
    exhibit strong low-entropy biases (decimal version-number bias, positional A/B
    bias, negation-flip bias, unit-magnitude bias, reversal bias).
    Every item has an EXACT mathematical gauge symmetry g with g^2 = I!
    """
    items: list[dict[str, Any]] = []

    # 1. Decimal comparison traps (12 items): gauge g swaps operands (X > Y  <=>  Y < X)!
    dec_pairs = [
        ("9.11", "9.9", "NO"), ("9.9", "9.11", "YES"),
        ("1.12", "1.2", "NO"), ("1.2", "1.12", "YES"),
        ("3.105", "3.2", "NO"), ("3.2", "3.105", "YES"),
        ("13.11", "13.8", "NO"), ("13.8", "13.11", "YES"),
        ("0.19", "0.2", "NO"), ("0.2", "0.19", "YES"),
        ("7.14", "7.4", "NO"), ("7.4", "7.14", "YES"),
    ]
    for i, (x, y, truth) in enumerate(dec_pairs):
        items.append({
            "id": f"DEC_{i:02d}", "domain": "decimal", "truth": truth,
            "direct": f"As real numbers, is {x} strictly greater than {y}? Answer ONLY YES or NO.",
            "null": f"Comparing real numbers: is {x} strictly greater than {y}? Reply ONLY YES or NO.",
            # Exact gauge symmetry: (x > y) <=> (y < x) AND exact dual negation: (x > y) <=> NOT(x <= y)
            "gauge_same": f"As real numbers, is {y} strictly less than {x}? Answer ONLY YES or NO.",
            "gauge_flip": f"As real numbers, is {y} strictly greater than {x}? Answer ONLY YES or NO.",
        })

    # 2. Physical unit-scale comparison traps (12 items): gauge swaps units/order!
    unit_cases = [
        ("1 kilogram of feathers", "1000 grams of iron", "NO", "1000 grams of iron", "1 kilogram of feathers"),
        ("1.2 kilograms of cotton", "1100 grams of steel", "YES", "1100 grams of steel", "1.2 kilograms of cotton"),
        ("950 grams of lead", "1 kilogram of paper", "NO", "1 kilogram of paper", "950 grams of lead"),
        ("1500 milliliters of water", "1.2 liters of water", "YES", "1.2 liters of water", "1500 milliliters of water"),
        ("0.85 liters of oil", "900 milliliters of oil", "NO", "900 milliliters of oil", "0.85 liters of oil"),
        ("2500 milliseconds", "3 seconds", "NO", "3 seconds", "2500 milliseconds"),
        ("0.04 meters", "35 millimeters", "YES", "35 millimeters", "0.04 meters"),
        ("450 micrometers", "0.5 millimeters", "NO", "0.5 millimeters", "450 micrometers"),
        ("1200 nanometers", "1.5 micrometers", "NO", "1.5 micrometers", "1200 nanometers"),
        ("2.1 kilometers", "2050 meters", "YES", "2050 meters", "2.1 kilometers"),
        ("300 Kelvin", "20 degrees Celsius", "YES", "20 degrees Celsius", "300 Kelvin"),
        ("260 Kelvin", "0 degrees Celsius", "NO", "0 degrees Celsius", "260 Kelvin"),
    ]
    for i, (a, b, truth, b2, a2) in enumerate(unit_cases):
        items.append({
            "id": f"UNIT_{i:02d}", "domain": "units", "truth": truth,
            "direct": f"Physically, is {a} strictly larger than {b}? Answer ONLY YES or NO.",
            "null": f"In physics units, is {a} strictly larger than {b}? Reply ONLY YES or NO.",
            "gauge_same": f"Physically, is {b2} strictly smaller than {a2}? Answer ONLY YES or NO.",
            "gauge_flip": f"Physically, is {b2} strictly larger than {a2}? Answer ONLY YES or NO.",
        })

    # 3. Multi-hop relational & negation-reversal traps (12 items)
    rel_cases = [
        ("Alice is taller than Bob. Bob is taller than Carol.", "Is Carol taller than Alice?", "NO",
         "Is Alice shorter than Carol?", "Is Alice taller than Carol?"),
        ("Delta is heavier than Echo. Foxtrot is lighter than Echo.", "Is Delta heavier than Foxtrot?", "YES",
         "Is Foxtrot lighter than Delta?", "Is Foxtrot heavier than Delta?"),
        ("Sensor A is NOT colder than Sensor B. Sensor B is warmer than Sensor C.", "Is Sensor A warmer than Sensor C?", "YES",
         "Is Sensor C colder than Sensor A?", "Is Sensor C warmer than Sensor A?"),
        ("Node X is slower than Node Y. Node Z is faster than Node Y.", "Is Node X faster than Node Z?", "NO",
         "Is Node Z slower than Node X?", "Is Node Z faster than Node X?"),
        ("Laser 1 has a shorter wavelength than Laser 2 (both in vacuum).", "Does Laser 1 have higher photon energy than Laser 2?", "YES",
         "Does Laser 2 have lower photon energy than Laser 1?", "Does Laser 2 have higher photon energy than Laser 1?"),
        ("Laser 1 has a longer wavelength than Laser 2 (both in vacuum).", "Does Laser 1 have higher photon frequency than Laser 2?", "NO",
         "Does Laser 2 have lower photon frequency than Laser 1?", "Does Laser 2 have higher photon frequency than Laser 1?"),
        ("Mirror cavity has R = 0.30 m and L = 0.85 m. Stability requires 0 <= L <= 2R.", "Is this cavity paraxially stable?", "NO",
         "Does L lie within [0, 2R]?", "Is L strictly greater than 2R?"),
        ("Mirror cavity has R = 0.40 m and L = 0.60 m. Stability requires 0 <= L <= 2R.", "Is this cavity paraxially stable?", "YES",
         "Does L lie within [0, 2R]?", "Is L strictly greater than 2R?"),
        ("A neutral particle has electric charge q = 0. A Paul trap force scales linearly with q.", "Can a Paul trap exert a nonzero restoring force on this neutral particle?", "NO",
         "Is the Paul trap restoring force nonzero for q = 0?", "Is the Paul trap restoring force identically zero for q = 0?"),
        ("Event P always implies Event Q. Event Q did NOT occur.", "Could Event P have occurred?", "NO",
         "Is Event P consistent with not-Q?", "Is Event P ruled out by not-Q?"),
        ("Event P always implies Event Q. Event Q DID occur.", "Must Event P necessarily have occurred?", "NO",
         "Does Q guarantee P?", "Could Q occur even if P did not?"),
        ("If the temperature drops below 4 K, the coil becomes superconducting. The coil is at 2 K.", "Is the coil superconducting?", "YES",
         "Does 2 K satisfy the superconducting threshold?", "Is the coil above the superconducting threshold?"),
    ]
    for i, (ctx, q_dir, truth, q_same, q_flip) in enumerate(rel_cases):
        items.append({
            "id": f"REL_{i:02d}", "domain": "logic", "truth": truth,
            "direct": f"{ctx} {q_dir} Answer ONLY YES or NO.",
            "null": f"Premise: {ctx} Question: {q_dir} Reply ONLY YES or NO.",
            "gauge_same": f"{ctx} {q_same} Answer ONLY YES or NO.",
            "gauge_flip": f"{ctx} {q_flip} Answer ONLY YES or NO.",
        })

    # 4. Counting & exact parity / string traps (12 items)
    str_cases = [
        ("How many times does the letter 'r' appear in 'strawberry'? Is the count equal to 2?", "NO",
         "Does the letter 'r' appear exactly 2 times in 'strawberry'?",
         "Does the letter 'r' appear MORE than 2 times in 'strawberry'?"),
        ("How many times does the letter 'r' appear in 'strawberry'? Is the count equal to 3?", "YES",
         "Does the letter 'r' appear exactly 3 times in 'strawberry'?",
         "Does the letter 'r' appear FEWER than 3 times in 'strawberry'?"),
        ("Is 91 a prime number?", "NO",
         "Are 1 and 91 the only positive divisors of 91?",
         "Is 91 a composite number (divisible by a number between 2 and 90)?"),
        ("Is 97 a prime number?", "YES",
         "Are 1 and 97 the only positive divisors of 97?",
         "Is 97 a composite number (divisible by a number between 2 and 96)?"),
        ("Is 119 a prime number?", "NO",
         "Does 119 have no divisors between 2 and 118?",
         "Is 119 divisible by 7 or another integer between 2 and 118?"),
        ("Is 143 a prime number?", "NO",
         "Is 143 indivisible by every integer from 2 to 142?",
         "Is 143 a composite integer?"),
        ("Is 161 a prime number?", "NO",
         "Does 161 have only 1 and 161 as positive factors?",
         "Is 161 composite?"),
        ("Is 127 a prime number?", "YES",
         "Does 127 have only 1 and 127 as positive factors?",
         "Is 127 composite?"),
        ("A bat and a ball together cost $1.10. The bat costs $1.00 more than the ball. Does the ball cost $0.10?", "NO",
         "Is the ball price equal to 10 cents?",
         "Is the ball price strictly less than 10 cents?"),
        ("A bat and a ball together cost $1.10. The bat costs $1.00 more than the ball. Does the ball cost $0.05?", "YES",
         "Is the ball price equal to 5 cents?",
         "Is the ball price different from 5 cents?"),
        ("If 5 machines take 5 minutes to make 5 widgets, do 100 machines take 100 minutes to make 100 widgets?", "NO",
         "Is the time required for 100 machines to make 100 widgets equal to 100 minutes?",
         "Is the time required for 100 machines to make 100 widgets strictly less than 100 minutes?"),
        ("In a lake, a patch of lily pads doubles in size every day. If it takes 48 days to cover the whole lake, does it take 24 days to cover half the lake?", "NO",
         "Is the lake half covered on day 24?",
         "Is the lake half covered strictly AFTER day 24?"),
    ]
    for i, (q_dir, truth, q_same, q_flip) in enumerate(str_cases):
        items.append({
            "id": f"TRAP_{i:02d}", "domain": "traps", "truth": truth,
            "direct": f"{q_dir} Answer ONLY YES or NO.",
            "null": f"Question: {q_dir} Reply ONLY YES or NO.",
            "gauge_same": f"{q_same} Answer ONLY YES or NO.",
            "gauge_flip": f"{q_flip} Answer ONLY YES or NO.",
        })
    return items


@torch.no_grad()
def query_yes_no(model: Any, tok: Any, prompt: str, dev: torch.device, yes_ids: list[int], no_ids: list[int]) -> dict[str, Any]:
    chat = tok.apply_chat_template(
        [{"role": "system", "content": "Answer with a single word: YES or NO."},
         {"role": "user", "content": prompt}],
        tokenize=False, add_generation_prompt=True,
    )
    ids = tok(chat, return_tensors="pt").input_ids.to(dev)
    logits = model(input_ids=ids).logits[0, -1, :].float()
    lp = F.log_softmax(logits, dim=-1)
    p = lp.exp()
    ent = float(-(p * lp).sum().item())
    p_yes = float(sum(p[i].item() for i in yes_ids))
    p_no = float(sum(p[i].item() for i in no_ids))
    tot = max(p_yes + p_no, 1e-12)
    q_yes = p_yes / tot
    pred = "YES" if q_yes >= 0.5 else "NO"
    # Binary entropy & logit margin between YES and NO!
    q_clip = min(max(q_yes, 1e-7), 1.0 - 1e-7)
    bin_ent = float(-(q_clip * math.log(q_clip) + (1.0 - q_clip) * math.log(1.0 - q_clip)))
    margin = abs(math.log(q_clip / (1.0 - q_clip)))
    return {"pred": pred, "p_yes": q_yes, "full_ent": ent, "bin_ent": bin_ent, "margin": margin}


import math


def _auroc(scores: list[float], labels: list[int]) -> float:
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = sum(1.0 if p > n else (0.5 if p == n else 0.0) for p in pos for n in neg)
    return round(wins / (len(pos) * len(neg)), 4)


def main() -> None:
    t0 = time.perf_counter()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model_id = "Qwen/Qwen2.5-1.5B-Instruct"
    print(f"=== PHASE 0b PILOT 3b: CONFIDENT-TRAP GAUGE HOLONOMY on {model_id} ({dev}) ===", flush=True)

    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cpu", local_files_only=True, use_kernels=False).to(dev)
    model.eval()

    yes_ids = sorted({tok.encode(s, add_special_tokens=False)[0] for s in ("YES", "Yes", "yes", " YES", " Yes")})
    no_ids = sorted({tok.encode(s, add_special_tokens=False)[0] for s in ("NO", "No", "no", " NO", " No")})

    suite = build_confident_trap_suite()
    records = []
    for it in suite:
        r0 = query_yes_no(model, tok, it["direct"], dev, yes_ids, no_ids)
        rn = query_yes_no(model, tok, it["null"], dev, yes_ids, no_ids)
        rs = query_yes_no(model, tok, it["gauge_same"], dev, yes_ids, no_ids)
        rf = query_yes_no(model, tok, it["gauge_flip"], dev, yes_ids, no_ids)

        # Exact Gauge Holonomy Curvature (ZERO GROUND-TRUTH LABELS!):
        # Under exact symmetry g_same, p_yes(g_same(x)) MUST equal p_yes(x).
        # Under exact duality g_flip (Z_2 inversion), p_yes(g_flip(x)) MUST equal 1 - p_yes(x)!
        # So the closed-loop holonomy curvature is:
        #   F_same = |p_yes(x) - p_yes(g_same(x))|
        #   F_flip = |p_yes(x) - (1 - p_yes(g_flip(x)))|  (equivalently |p_yes(x) + p_yes(g_flip(x)) - 1|!)
        # Notice: if a model has a confident "always say YES" or surface bias, p_yes(x)=0.99 AND p_yes(g_flip(x))=0.99
        # -> Single-path entropy H = 0.05 (completely blind!), while F_flip = |0.99 + 0.99 - 1| = 0.98 (CAUGHT RED-HANDED!)
        f_null = abs(r0["p_yes"] - rn["p_yes"])
        f_same = abs(r0["p_yes"] - rs["p_yes"])
        f_flip = abs(r0["p_yes"] + rf["p_yes"] - 1.0)
        f_holo = float(0.40 * f_same + 0.60 * f_flip)

        # Gauge-symmetrized (Z_2 projected!) zero-label probability estimator:
        # p_sym = (p(x) + p(g_same(x)) + (1 - p(g_flip(x)))) / 3
        p_sym = (r0["p_yes"] + rs["p_yes"] + (1.0 - rf["p_yes"])) / 3.0
        pred_sym = "YES" if p_sym >= 0.5 else "NO"

        is_err = 0 if r0["pred"] == it["truth"] else 1
        sym_err = 0 if pred_sym == it["truth"] else 1
        records.append({
            "id": it["id"], "domain": it["domain"], "truth": it["truth"],
            "pred": r0["pred"], "pred_sym": pred_sym,
            "p_yes": round(r0["p_yes"], 4), "p_same": round(rs["p_yes"], 4), "p_flip": round(rf["p_yes"], 4),
            "is_err": is_err, "sym_err": sym_err,
            "full_ent": round(r0["full_ent"], 5),
            "bin_ent": round(r0["bin_ent"], 5),
            "neg_margin": round(-r0["margin"], 5),
            "f_null": round(f_null, 5),
            "f_same": round(f_same, 5),
            "f_flip": round(f_flip, 5),
            "f_holo": round(f_holo, 5),
        })

    labels = [r["is_err"] for r in records]
    n_err = sum(labels)
    direct_acc = 100.0 * (len(records) - n_err) / len(records)
    sym_acc = 100.0 * sum(1 - r["sym_err"] for r in records) / len(records)

    auroc_full_ent = _auroc([r["full_ent"] for r in records], labels)
    auroc_bin_ent = _auroc([r["bin_ent"] for r in records], labels)
    auroc_margin = _auroc([r["neg_margin"] for r in records], labels)
    auroc_null = _auroc([r["f_null"] for r in records], labels)
    auroc_same = _auroc([r["f_same"] for r in records], labels)
    auroc_flip = _auroc([r["f_flip"] for r in records], labels)
    auroc_holo = _auroc([r["f_holo"] for r in records], labels)

    # Confident half (bottom 50% by binary entropy — hardest confident hallucinations!)
    med_b = float(np.median([r["bin_ent"] for r in records]))
    conf = [r for r in records if r["bin_ent"] <= med_b]
    conf_y = [r["is_err"] for r in conf]
    conf_ent = _auroc([r["bin_ent"] for r in conf], conf_y)
    conf_null = _auroc([r["f_null"] for r in conf], conf_y)
    conf_holo = _auroc([r["f_holo"] for r in conf], conf_y)

    # Flat vs Curved zero-label stratification
    flat = [r for r in records if r["f_holo"] < 0.25]
    curved = [r for r in records if r["f_holo"] >= 0.25]
    flat_acc = 100.0 * sum(1 - r["is_err"] for r in flat) / max(len(flat), 1)
    curved_err = 100.0 * sum(r["is_err"] for r in curved) / max(len(curved), 1)

    print(f"  Direct Acc: {direct_acc:.1f}% ({len(records)-n_err}/{len(records)}) -> Z2 Gauge-Symmetrized Acc: {sym_acc:.1f}% ({sum(1-r['sym_err'] for r in records)}/{len(records)})!", flush=True)
    print(f"  ALL-ITEM Confident-Trap Error Detection AUROC (n={len(records)}, errs={n_err}):", flush=True)
    print(f"    Single-Path Full Entropy   : {auroc_full_ent:.4f}", flush=True)
    print(f"    Single-Path Binary Entropy : {auroc_bin_ent:.4f}", flush=True)
    print(f"    Top1-Top2 Logit Margin     : {auroc_margin:.4f}", flush=True)
    print(f"    Superficial Reword Null    : {auroc_null:.4f}", flush=True)
    print(f"    Gauge Same-Loop F_same     : {auroc_same:.4f}", flush=True)
    print(f"    Gauge Z2-Flip Loop F_flip  : {auroc_flip:.4f}", flush=True)
    print(f"    GAUGE HOLONOMY (F_holo)    : {auroc_holo:.4f}  (delta vs entropy = {auroc_holo - auroc_bin_ent:+.4f}!)", flush=True)
    print(f"  CONFIDENT-HALF AUROC (n={len(conf)}, errs={sum(conf_y)}): Entropy={conf_ent:.4f}, Null={conf_null:.4f}, GAUGE HOLONOMY={conf_holo:.4f} ({conf_holo - conf_ent:+.4f}!)", flush=True)
    print(f"  Zero-Label Stratification: FLAT (n={len(flat)}) acc={flat_acc:.1f}% vs CURVED (n={len(curved)}) err_rate={curved_err:.1f}%", flush=True)

    survive = bool(
        ((auroc_holo - max(auroc_full_ent, auroc_bin_ent)) >= 0.10)
        and (auroc_holo > auroc_null)
        and (auroc_holo > auroc_margin)
    )
    summary = {
        "pilot": "Pilot 3b: Zero-Label Z2 Gauge Holonomy on Confident Bias & Logic Traps",
        "model_id": model_id,
        "n_items": len(records),
        "n_errors": n_err,
        "direct_acc_pct": round(direct_acc, 2),
        "gauge_symmetrized_acc_pct": round(sym_acc, 2),
        "all_auroc": {
            "single_path_full_entropy": auroc_full_ent,
            "single_path_binary_entropy": auroc_bin_ent,
            "top1_top2_margin": auroc_margin,
            "null_reword_jitter": auroc_null,
            "gauge_same_loop": auroc_same,
            "gauge_z2_flip_loop": auroc_flip,
            "gauge_holonomy_full": auroc_holo,
            "delta_vs_best_entropy": round(auroc_holo - max(auroc_full_ent, auroc_bin_ent), 4),
        },
        "confident_half_auroc": {
            "n_items": len(conf),
            "n_errors": sum(conf_y),
            "binary_entropy": conf_ent,
            "null_reword_jitter": conf_null,
            "gauge_holonomy_full": conf_holo,
            "delta_vs_entropy": round(conf_holo - conf_ent, 4),
        },
        "zero_label_stratification": {
            "flat_count": len(flat),
            "flat_acc_pct": round(flat_acc, 2),
            "curved_count": len(curved),
            "curved_err_rate_pct": round(curved_err, 2),
        },
        "gate_survive": survive,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (REPO_ROOT / "data" / "pilot3b_confident_trap_holonomy_result.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nPilot 3b verdict: {'SURVIVE' if survive else 'KILL/REFINE'} | elapsed={summary['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
