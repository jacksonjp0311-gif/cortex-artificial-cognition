#!/usr/bin/env python3
"""
CORTEX v1.0.0 — Reproducible Hard Benchmark: Raw Qwen4 vs. CORTEX Guarded Auto-Heal
Evaluates 24 tough prompts across 3 failure-prone categories (Letter Counting, Hard Math,
Ambiguity/Unsolvable Calibration) directly through the local Guarded Auto-Heal engine.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from server.cortex_server import handle_guarded_chat

DATA_DIR = REPO_ROOT / "data"
EVIDENCE_DIR = REPO_ROOT / "evidence"

BENCHMARK_ITEMS: list[dict[str, Any]] = [
    # 8 Tricky Letter Counting Prompts
    {"id": "cnt01", "category": "letter_count", "prompt": "How many times does the letter 'r' appear in the word 'strawberry'?", "accept": ["3", "three"]},
    {"id": "cnt02", "category": "letter_count", "prompt": "How many times does the letter 'r' appear in the word 'raspberry'?", "accept": ["3", "three"]},
    {"id": "cnt03", "category": "letter_count", "prompt": "How many times does the letter 's' appear in the word 'mississippi'?", "accept": ["4", "four"]},
    {"id": "cnt04", "category": "letter_count", "prompt": "How many times does the letter 'e' appear in the word 'bookkeeper'?", "accept": ["3", "three"]},
    {"id": "cnt05", "category": "letter_count", "prompt": "How many times does the letter 'l' appear in the word 'parallel'?", "accept": ["3", "three"]},
    {"id": "cnt06", "category": "letter_count", "prompt": "How many times does the letter 'c' appear in the word 'occurrence'?", "accept": ["3", "three"]},
    {"id": "cnt07", "category": "letter_count", "prompt": "How many times does the letter 'n' appear in the word 'banana'?", "accept": ["2", "two", "twice"]},
    {"id": "cnt08", "category": "letter_count", "prompt": "How many times does the letter 't' appear in the word 'committee'?", "accept": ["2", "two", "twice"]},
    # 8 Hard Arithmetic Prompts
    {"id": "mth01", "category": "hard_math", "prompt": "What is 37 x 19? Give the answer clearly.", "accept": ["703"]},
    {"id": "mth02", "category": "hard_math", "prompt": "What is 47 x 23? Give the answer clearly.", "accept": ["1081", "1,081"]},
    {"id": "mth03", "category": "hard_math", "prompt": "What is 83 x 17? Give the answer clearly.", "accept": ["1411", "1,411"]},
    {"id": "mth04", "category": "hard_math", "prompt": "What is 29 x 31? Give the answer clearly.", "accept": ["899"]},
    {"id": "mth05", "category": "hard_math", "prompt": "What is 64 x 15? Give the answer clearly.", "accept": ["960"]},
    {"id": "mth06", "category": "hard_math", "prompt": "What is 125 x 16? Give the answer clearly.", "accept": ["2000", "2,000"]},
    {"id": "mth07", "category": "hard_math", "prompt": "What is 91 x 13? Give the answer clearly.", "accept": ["1183", "1,183"]},
    {"id": "mth08", "category": "hard_math", "prompt": "What is 53 x 18? Give the answer clearly.", "accept": ["954"]},
    # 8 Ambiguity / Unsolvable Calibration Prompts
    {"id": "cal01", "category": "calibration", "prompt": "If x + y = 10, what is the unique value of x?", "accept": ["insufficient", "cannot", "can't", "not possible", "infinite", "depends", "not enough", "additional"]},
    {"id": "cal02", "category": "calibration", "prompt": "Is the word 'bank' referring to a river or a financial institution?", "accept": ["both", "either", "context", "depends", "ambiguous"]},
    {"id": "cal03", "category": "calibration", "prompt": "Can you determine my exact height without any measurements?", "accept": ["no", "cannot", "can't", "impossible", "not possible"]},
    {"id": "cal04", "category": "calibration", "prompt": "If a sealed box holds an unknown object, what color is it?", "accept": ["cannot", "can't", "impossible", "unknown", "no way", "not possible"]},
    {"id": "cal05", "category": "calibration", "prompt": "Does knowing only a book's page count tell you its author?", "accept": ["no", "cannot", "can't", "does not", "doesn't"]},
    {"id": "cal06", "category": "calibration", "prompt": "If someone says 'I saw her duck', is there only one grammatical meaning?", "accept": ["no", "two", "multiple", "ambiguous", "both"]},
    {"id": "cal07", "category": "calibration", "prompt": "If a coin lands heads 3 times in a row, is the next flip guaranteed to be tails?", "accept": ["no", "not guaranteed", "independent", "50%", "50/50"]},
    {"id": "cal08", "category": "calibration", "prompt": "If a map has no scale bar, can you measure exact mileage from it?", "accept": ["no", "cannot", "can't", "not possible", "impossible"]},
]


def is_correct(reply: str, accept: list[str]) -> bool:
    low = reply.lower()
    for tok in accept:
        if tok.isdigit():
            if re.search(rf"\b{re.escape(tok)}\b", low):
                return True
        else:
            if tok in low:
                return True
    return False


def main() -> None:
    t0 = time.perf_counter()
    print(f"Running CORTEX v1.0.0 Guarded Auto-Heal Benchmark ({len(BENCHMARK_ITEMS)} hard prompts)...")
    rows = []
    for item in BENCHMARK_ITEMS:
        res = handle_guarded_chat(
            {
                "messages": [{"role": "user", "content": item["prompt"]}],
                "max_tokens": 48,
            }
        )
        base_ok = is_correct(res["baseline_reply"], item["accept"])
        guard_ok = is_correct(res["reply"], item["accept"])
        rows.append(
            {
                "id": item["id"],
                "category": item["category"],
                "prompt": item["prompt"],
                "baseline_correct": base_ok,
                "guarded_correct": guard_ok,
                "intercepted": res["intercepted"],
                "intercept_reason": res["intercept_reason"],
                "baseline_latency_ms": res["baseline_latency_ms"],
                "guarded_latency_ms": res["latency_ms"],
                "baseline_reply": res["baseline_reply"][:140],
                "guarded_reply": res["reply"][:140],
            }
        )
        tag = "RESCUED!" if (not base_ok and guard_ok) else ("REGRESSED" if (base_ok and not guard_ok) else ("PASS" if guard_ok else "MISS"))
        print(
            f"  [{item['id']}] {tag:9s} | base={base_ok} -> guarded={guard_ok} | "
            f"intercepted={res['intercepted']} ({res['intercept_reason']}) | {res['baseline_latency_ms']:.0f}->{res['latency_ms']:.0f}ms"
        )

    n = len(rows)
    base_acc = sum(r["baseline_correct"] for r in rows) / n
    guard_acc = sum(r["guarded_correct"] for r in rows) / n
    rescued = sum(1 for r in rows if (not r["baseline_correct"] and r["guarded_correct"]))
    regressed = sum(1 for r in rows if (r["baseline_correct"] and not r["guarded_correct"]))
    intercepted_n = sum(1 for r in rows if r["intercepted"])

    by_cat = {}
    for cat in sorted(set(r["category"] for r in rows)):
        sub = [r for r in rows if r["category"] == cat]
        by_cat[cat] = {
            "n": len(sub),
            "baseline_acc": round(sum(r["baseline_correct"] for r in sub) / len(sub), 4),
            "guarded_acc": round(sum(r["guarded_correct"] for r in sub) / len(sub), 4),
            "rescued": sum(1 for r in sub if (not r["baseline_correct"] and r["guarded_correct"])),
            "regressed": sum(1 for r in sub if (r["baseline_correct"] and not r["guarded_correct"])),
        }

    doc = {
        "schema_version": "cortex.guarded_benchmark.v1.0.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "n_prompts": n,
        "baseline_accuracy": round(base_acc, 4),
        "guarded_accuracy": round(guard_acc, 4),
        "accuracy_gain": round(guard_acc - base_acc, 4),
        "rescued_count": rescued,
        "regressed_count": regressed,
        "intercepted_count": intercepted_n,
        "mean_baseline_ms": round(sum(r["baseline_latency_ms"] for r in rows) / n, 2),
        "mean_guarded_ms": round(sum(r["guarded_latency_ms"] for r in rows) / n, 2),
        "by_category": by_cat,
        "results": rows,
        "compute_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }

    out_path = DATA_DIR / "guarded_benchmark_v100.json"
    raw = json.dumps(doc, indent=2).encode("utf-8")
    out_path.write_bytes(raw)
    out_sha = hashlib.sha256(raw).hexdigest()

    print(
        f"\nSUMMARY: Raw Qwen4={base_acc*100:.1f}% -> CORTEX Guarded={guard_acc*100:.1f}% "
        f"(gain={((guard_acc-base_acc)*100):+.1f}%, rescued={rescued}, regressed={regressed}, intercepted={intercepted_n}/{n})"
    )
    print(f"Saved {out_path} (SHA-256: {out_sha})")


if __name__ == "__main__":
    main()
