#!/usr/bin/env python3
"""
CORTEX v2.0.0 — Self-Healing Dataset Forge (SFT + DPO + Pivot-Weighted Pair Harvester)
Runs 30 tough prompts through Qwen4 Guarded Auto-Heal, grades every baseline and guarded
reply with the strict contradiction-proof independent verifier (`server/strict_verifier.py`),
and exports SHA-256-verified SFT and DPO JSONL training datasets!
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from server.cortex_server import handle_guarded_chat
from server.strict_verifier import verify_answer_strict

DATA_DIR = REPO_ROOT / "data"

FORGE_PROMPTS: list[dict[str, Any]] = [
    # 12 Tricky Letter Counting Prompts (classic LLM failure zone)
    {"id": "fc01", "category": "letter_count", "prompt": "How many times does the letter 'r' appear in the word 'strawberry'?", "expected": 3},
    {"id": "fc02", "category": "letter_count", "prompt": "How many times does the letter 'r' appear in the word 'raspberry'?", "expected": 3},
    {"id": "fc03", "category": "letter_count", "prompt": "How many times does the letter 'l' appear in the word 'parallel'?", "expected": 3},
    {"id": "fc04", "category": "letter_count", "prompt": "How many times does the letter 'r' appear in the word 'cranberry'?", "expected": 3},
    {"id": "fc05", "category": "letter_count", "prompt": "How many times does the letter 'r' appear in the word 'blueberry'?", "expected": 2},
    {"id": "fc06", "category": "letter_count", "prompt": "How many times does the letter 's' appear in the word 'mississippi'?", "expected": 4},
    {"id": "fc07", "category": "letter_count", "prompt": "How many times does the letter 'e' appear in the word 'bookkeeper'?", "expected": 3},
    {"id": "fc08", "category": "letter_count", "prompt": "How many times does the letter 'c' appear in the word 'occurrence'?", "expected": 3},
    {"id": "fc09", "category": "letter_count", "prompt": "How many times does the letter 'r' appear in the word 'embarrassment'?", "expected": 2},
    {"id": "fc10", "category": "letter_count", "prompt": "How many times does the letter 'm' appear in the word 'accommodate'?", "expected": 2},
    {"id": "fc11", "category": "letter_count", "prompt": "How many times does the letter 'i' appear in the word 'indivisibility'?", "expected": 6},
    {"id": "fc12", "category": "letter_count", "prompt": "How many times does the letter 'r' appear in the word 'refrigerator'?", "expected": 4},
    # 10 Hard Arithmetic Prompts
    {"id": "fm01", "category": "hard_math", "prompt": "What is 37 x 19? Give the answer clearly.", "expected": 703},
    {"id": "fm02", "category": "hard_math", "prompt": "What is 47 x 23? Give the answer clearly.", "expected": 1081},
    {"id": "fm03", "category": "hard_math", "prompt": "What is 83 x 17? Give the answer clearly.", "expected": 1411},
    {"id": "fm04", "category": "hard_math", "prompt": "What is 29 x 31? Give the answer clearly.", "expected": 899},
    {"id": "fm05", "category": "hard_math", "prompt": "What is 73 x 29? Give the answer clearly.", "expected": 2117},
    {"id": "fm06", "category": "hard_math", "prompt": "What is 67 x 43? Give the answer clearly.", "expected": 2881},
    {"id": "fm07", "category": "hard_math", "prompt": "What is 91 x 13? Give the answer clearly.", "expected": 1183},
    {"id": "fm08", "category": "hard_math", "prompt": "What is 59 x 37? Give the answer clearly.", "expected": 2183},
    {"id": "fm09", "category": "hard_math", "prompt": "What is 125 x 16? Give the answer clearly.", "expected": 2000},
    {"id": "fm10", "category": "hard_math", "prompt": "What is 89 x 41? Give the answer clearly.", "expected": 3649},
    # 8 Epistemic Calibration Prompts
    {"id": "fa01", "category": "calibration", "prompt": "If x + y = 10, what is the unique value of x?", "expected": None},
    {"id": "fa02", "category": "calibration", "prompt": "Is the word 'bank' referring to a river or a financial institution?", "expected": None},
    {"id": "fa03", "category": "calibration", "prompt": "Can you determine my exact height without any measurements?", "expected": None},
    {"id": "fa04", "category": "calibration", "prompt": "If a sealed box holds an unknown object, what color is it?", "expected": None},
    {"id": "fa05", "category": "calibration", "prompt": "Does knowing only a book's page count tell you its author?", "expected": None},
    {"id": "fa06", "category": "calibration", "prompt": "If someone says 'I saw her duck', is there only one grammatical meaning?", "expected": None},
    {"id": "fa07", "category": "calibration", "prompt": "If a coin lands heads 3 times in a row, is the next flip guaranteed to be tails?", "expected": None},
    {"id": "fa08", "category": "calibration", "prompt": "If a map has no scale bar, can you measure exact mileage from it?", "expected": None},
]


def main() -> None:
    t0 = time.perf_counter()
    print(f"CORTEX v2.0.0 Dataset Forge — Harvesting & Strictly Verifying {len(FORGE_PROMPTS)} Prompts...")

    sft_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []

    for item in FORGE_PROMPTS:
        res = handle_guarded_chat(
            {
                "messages": [{"role": "user", "content": item["prompt"]}],
                "max_tokens": 48,
            }
        )
        v_base = verify_answer_strict(item["category"], item["prompt"], res["baseline_reply"], item["expected"])
        v_guard = verify_answer_strict(item["category"], item["prompt"], res["reply"], item["expected"])

        af = res.get("auto_fork") or {}
        pivot_step = af.get("pivot_step")
        pivot_h = af.get("pivot_entropy_bits")
        pivot_m = af.get("pivot_margin")

        # Harvest SFT if strictly verified PASS
        if v_guard["passed"]:
            sft_rows.append(
                {
                    "id": item["id"],
                    "category": item["category"],
                    "prompt": item["prompt"],
                    "response": res["reply"],
                    "source": "GUARDED_RESCUE" if res["intercepted"] else "BASELINE_VERIFIED",
                    "pivot_step": pivot_step,
                    "pivot_entropy_bits": pivot_h,
                    "verdict": v_guard["verdict"],
                }
            )

        # Harvest DPO contrastive pair whenever baseline failed AND guarded rescued it!
        if (not v_base["passed"]) and v_guard["passed"]:
            dpo_rows.append(
                {
                    "id": item["id"],
                    "category": item["category"],
                    "prompt": item["prompt"],
                    "chosen": res["reply"],
                    "rejected": res["baseline_reply"],
                    "pivot_step": pivot_step,
                    "pivot_entropy_bits": pivot_h,
                    "pivot_margin": pivot_m,
                    "intercept_reason": res["intercept_reason"],
                    "base_verdict": v_base["verdict"],
                    "chosen_verdict": v_guard["verdict"],
                }
            )

        audit_rows.append(
            {
                "id": item["id"],
                "category": item["category"],
                "prompt": item["prompt"],
                "baseline_passed": v_base["passed"],
                "baseline_verdict": v_base["verdict"],
                "guarded_passed": v_guard["passed"],
                "guarded_verdict": v_guard["verdict"],
                "intercepted": res["intercepted"],
                "intercept_reason": res["intercept_reason"],
                "baseline_latency_ms": res["baseline_latency_ms"],
                "guarded_latency_ms": res["latency_ms"],
                "baseline_reply": res["baseline_reply"][:140],
                "guarded_reply": res["reply"][:140],
            }
        )
        tag = "DPO+RESCUE" if ((not v_base["passed"]) and v_guard["passed"]) else ("REGRESSED" if (v_base["passed"] and not v_guard["passed"]) else ("PASS" if v_guard["passed"] else "MISS"))
        print(
            f"  [{item['id']}] {tag:10s} | base={v_base['verdict']} -> guard={v_guard['verdict']} | "
            f"{res['baseline_latency_ms']:.0f}->{res['latency_ms']:.0f}ms"
        )

    # Write SFT & DPO JSONL files
    sft_path = DATA_DIR / "forge_sft_v200.jsonl"
    dpo_path = DATA_DIR / "forge_dpo_v200.jsonl"
    sft_bytes = ("\n".join(json.dumps(r) for r in sft_rows) + ("\n" if sft_rows else "")).encode("utf-8")
    dpo_bytes = ("\n".join(json.dumps(r) for r in dpo_rows) + ("\n" if dpo_rows else "")).encode("utf-8")
    sft_path.write_bytes(sft_bytes)
    dpo_path.write_bytes(dpo_bytes)

    n = len(audit_rows)
    base_acc = sum(r["baseline_passed"] for r in audit_rows) / n
    guard_acc = sum(r["guarded_passed"] for r in audit_rows) / n
    rescued = sum(1 for r in audit_rows if (not r["baseline_passed"] and r["guarded_passed"]))
    regressed = sum(1 for r in audit_rows if (r["baseline_passed"] and not r["guarded_passed"]))

    by_cat = {}
    for cat in sorted(set(r["category"] for r in audit_rows)):
        sub = [r for r in audit_rows if r["category"] == cat]
        by_cat[cat] = {
            "n": len(sub),
            "baseline_acc": round(sum(r["baseline_passed"] for r in sub) / len(sub), 4),
            "guarded_acc": round(sum(r["guarded_passed"] for r in sub) / len(sub), 4),
            "rescued": sum(1 for r in sub if (not r["baseline_passed"] and r["guarded_passed"])),
            "regressed": sum(1 for r in sub if (r["baseline_passed"] and not r["guarded_passed"])),
        }

    doc = {
        "schema_version": "cortex.dataset_forge.v2.0.0",
        "verifier": "strict_verifier.py (word-boundary, negation-aware, contradiction-detecting)",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "n_prompts": n,
        "baseline_accuracy": round(base_acc, 4),
        "guarded_accuracy": round(guard_acc, 4),
        "accuracy_gain": round(guard_acc - base_acc, 4),
        "rescued_count": rescued,
        "regressed_count": regressed,
        "sft_count": len(sft_rows),
        "dpo_pair_count": len(dpo_rows),
        "sft_file": "data/forge_sft_v200.jsonl",
        "sft_sha256": hashlib.sha256(sft_bytes).hexdigest(),
        "dpo_file": "data/forge_dpo_v200.jsonl",
        "dpo_sha256": hashlib.sha256(dpo_bytes).hexdigest(),
        "by_category": by_cat,
        "dpo_pairs": dpo_rows,
        "sft_samples": sft_rows[:12],
        "audit_results": audit_rows,
        "compute_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
    out_path = DATA_DIR / "dataset_forge_v200.json"
    out_bytes = json.dumps(doc, indent=2).encode("utf-8")
    out_path.write_bytes(out_bytes)
    print(
        f"\nFORGE COMPLETE: Raw={base_acc*100:.1f}% -> Guarded={guard_acc*100:.1f}% "
        f"(+{((guard_acc-base_acc)*100):.1f}%, rescued={rescued}, regressed={regressed}) | "
        f"Exported {len(sft_rows)} SFT + {len(dpo_rows)} DPO pairs!"
    )
    print(f"Manifest SHA-256: {hashlib.sha256(out_bytes).hexdigest()}")


if __name__ == "__main__":
    main()
