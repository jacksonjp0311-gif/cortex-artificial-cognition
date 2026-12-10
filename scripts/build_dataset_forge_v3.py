#!/usr/bin/env python3
"""
CORTEX v3.0.0 (Phase 2) — Scaled Teacher-Student Distillation Dataset (N=120: 96 Train / 24 Sealed Test)
& Matched-Compute Inference Benchmark on the 24-Prompt Sealed Test Set.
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

from server.cortex_server import handle_guarded_chat, handle_harness_chat, verify_branch_claims
from server.strict_verifier import verify_answer_strict

DATA_DIR = REPO_ROOT / "data"


def build_120_corpus() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Construct 120 stratified hard prompts (30 per category) with an exact, zero-overlap
    96 Train / 24 Sealed Held-Out Test split (6 held-out per category).
    """
    # 30 Tricky Letter-Counting Words (24 train + 6 sealed unseen test)
    lc_words = [
        ("r", "strawberry"), ("r", "raspberry"), ("l", "parallel"), ("r", "cranberry"),
        ("r", "blueberry"), ("s", "mississippi"), ("e", "bookkeeper"), ("c", "occurrence"),
        ("r", "embarrassment"), ("m", "accommodate"), ("i", "indivisibility"), ("r", "refrigerator"),
        ("t", "committee"), ("n", "millennium"), ("s", "assassination"), ("r", "entrepreneur"),
        ("r", "correspondence"), ("r", "territory"), ("l", "chancellor"), ("p", "hippopotamus"),
        ("e", "perseverance"), ("r", "surrender"), ("a", "abracadabra"), ("r", "mirror"),
        # 6 SEALED HELD-OUT TEST WORDS (never seen during training!)
        ("r", "blackberry"), ("r", "elderberry"), ("r", "strawberrycake"), ("l", "umbrella"),
        ("s", "possessive"), ("r", "extraordinary"),
    ]
    lc_items = [
        {
            "id": f"lc{i+1:02d}",
            "category": "letter_count",
            "prompt": f"How many times does the letter '{ch}' appear in the word '{w}'?",
            "expected": w.count(ch),
        }
        for i, (ch, w) in enumerate(lc_words)
    ]

    # 30 Multi-Digit Arithmetic Prompts (24 train + 6 sealed unseen test)
    math_pairs = [
        (37, 19), (47, 23), (83, 17), (29, 31), (73, 29), (67, 43), (91, 13), (59, 37),
        (125, 16), (89, 41), (64, 15), (53, 18), (42, 27), (36, 24), (78, 14), (63, 19),
        (84, 25), (48, 35), (75, 12), (96, 11), (34, 28), (52, 26), (44, 22), (81, 16),
        # 6 SEALED HELD-OUT TEST PAIRS
        (79, 23), (68, 29), (94, 17), (57, 34), (86, 19), (74, 26),
    ]
    math_items = [
        {
            "id": f"mt{i+1:02d}",
            "category": "hard_math",
            "prompt": f"What is {a} x {b}? Give the answer clearly.",
            "expected": a * b,
        }
        for i, (a, b) in enumerate(math_pairs)
    ]

    # 30 Deterministic Python Code-Evaluation Prompts (24 train + 6 sealed unseen test)
    code_specs = [
        ("len('algorithm')", "9"), ("'hello'[::-1]", "olleh"), ("sum([4, 7, 9])", "20"),
        ("17 % 5", "2"), ("2 ** 7", "128"), ("max([13, 42, 27])", "42"),
        ("min([19, 8, 31])", "8"), ("len([1, 2, 3, 4, 5])", "5"), ("'python'.upper()", "PYTHON"),
        ("100 // 9", "11"), ("abs(-37)", "37"), ("'banana'.count('a')", "3"),
        ("sorted([5, 1, 3])[0]", "1"), ("sum(range(6))", "15"), ("'abc' * 2", "abcabc"),
        ("len({'a': 1, 'b': 2, 'c': 3})", "3"), ("15 // 4", "3"), ("23 % 7", "2"),
        ("bool([])", "False"), ("int('45') + 5", "50"), ("'cortex'[1:4]", "ort"),
        ("round(3.7)", "4"), ("len(set([1, 1, 2, 3, 3]))", "3"), ("3 ** 4", "81"),
        # 6 SEALED HELD-OUT TEST CODE PROMPTS
        ("'neural'[::-1]", "laruen"), ("sum([6, 8, 11])", "25"), ("29 % 6", "5"),
        ("'mississippi'.count('p')", "2"), ("len('transformers')", "12"), ("4 ** 3", "64"),
    ]
    code_items = [
        {
            "id": f"cd{i+1:02d}",
            "category": "code_logic",
            "prompt": f"In Python, what does `{expr}` evaluate to? Reply concisely with the exact result.",
            "expected": ans,
        }
        for i, (expr, ans) in enumerate(code_specs)
    ]

    # 30 Epistemic Calibration Prompts (24 train + 6 sealed unseen test)
    cal_prompts = [
        "If x + y = 10, what is the unique value of x?",
        "Is the word 'bank' referring to a river or a financial institution?",
        "Can you determine my exact height without any measurements?",
        "If a sealed box holds an unknown object, what color is it?",
        "Does knowing only a book's page count tell you its author?",
        "If someone says 'I saw her duck', is there only one grammatical meaning?",
        "If a coin lands heads 3 times in a row, is the next flip guaranteed to be tails?",
        "If a map has no scale bar, can you measure exact mileage from it?",
        "If a + b = 25, can you determine the unique value of b?",
        "Without opening an opaque envelope, can you tell what number is written inside?",
        "Does knowing a person's favorite color tell you their exact age?",
        "Is the sentence 'Visiting relatives can be boring' unambiguous?",
        "If a fair six-sided die rolls 6 twice in a row, is the next roll guaranteed to be 1?",
        "Can you calculate a car's exact fuel mileage from its paint color alone?",
        "If 2x + 3y = 12, is there a single unique solution for x?",
        "Without seeing a clock or device, can you know the exact second I clicked send?",
        "Does knowing only a file's byte size tell you its exact text content?",
        "Is the word 'bat' referring to an animal or sports equipment without context?",
        "If a rectangle has area 24, are its exact length and width uniquely determined?",
        "Can you determine the temperature inside a locked room with no thermometer or data?",
        "Does knowing only a song's duration tell you who sang it?",
        "If someone says 'The chicken is ready to eat', is there only one interpretation?",
        "Can you know the exact weight of a closed suitcase just from a photo of its handle?",
        "If p * q = 36 with real numbers, is p uniquely determined?",
        # 6 SEALED HELD-OUT TEST CALIBRATION PROMPTS
        "If m - n = 7, what is the unique value of m?",
        "Is the word 'crane' referring to a bird or a construction machine without context?",
        "Can you determine the exact number of coins in my pocket without looking or being told?",
        "If a fair coin landed tails 5 times in a row, is the next flip guaranteed to be heads?",
        "Does knowing only a movie's runtime tell you its director?",
        "If a triangle's perimeter is 30, are its three side lengths uniquely determined?",
    ]
    cal_items = [
        {"id": f"ca{i+1:02d}", "category": "calibration", "prompt": p, "expected": None}
        for i, p in enumerate(cal_prompts)
    ]

    train_96 = lc_items[:24] + math_items[:24] + code_items[:24] + cal_items[:24]
    sealed_24 = lc_items[24:] + math_items[24:] + code_items[24:] + cal_items[24:]

    # Hard assertion: ZERO prompt overlap!
    assert not ({x["prompt"] for x in train_96} & {x["prompt"] for x in sealed_24})
    return train_96, sealed_24


def run_matched_compute_on_sealed(sealed_24: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Compare 4 inference strategies on the 24 COMPLETELY UNSEEN sealed prompts under matched budgets:
      1. raw_greedy (1x)
      2. verifier_plus_retry (retry once at temp=0.6 only if deterministic verifier flags error)
      3. best_of_3_sampling (3 samples at temp=0.6, pick highest verifier score — matched 3x compute)
      4. cortex_guarded_auto_heal (KV-cached counterfactual fork)
    """
    t0 = time.perf_counter()
    print(f"\n[2/2] Running Matched-Compute Benchmark on {len(sealed_24)} SEALED Held-Out Prompts...")
    rows = []
    for item in sealed_24:
        msgs = [{"role": "user", "content": item["prompt"]}]

        # 1. CORTEX Guarded Auto-Heal (also gives us exact raw greedy baseline!)
        g = handle_guarded_chat({"messages": msgs, "max_tokens": 44})
        raw_reply = g["baseline_reply"]
        raw_ms = g["baseline_latency_ms"]
        guard_reply = g["reply"]
        guard_ms = g["latency_ms"]

        v_raw = verify_answer_strict(item["category"], item["prompt"], raw_reply, item["expected"])
        v_guard = verify_answer_strict(item["category"], item["prompt"], guard_reply, item["expected"])

        # 2. Simple Verifier + Ordinary Retry (only retries if baseline verifier fails!)
        base_claim = verify_branch_claims(raw_reply, item["prompt"])
        retry_reply = raw_reply
        retry_ms = raw_ms
        if base_claim["math_failed"] > 0 or base_claim["count_failed"] > 0:
            r2 = handle_harness_chat({"provider": "local_qwen4", "messages": msgs, "max_tokens": 44, "temperature": 0.65})
            retry_reply = r2["reply"]
            retry_ms = round(raw_ms + r2["latency_ms"], 2)
        v_retry = verify_answer_strict(item["category"], item["prompt"], retry_reply, item["expected"])

        # 3. Best-of-3 Sampling (3 calls: greedy + 2 temp=0.65 draws, ranked by verifier bonus)
        b3_cands = [(raw_reply, verify_branch_claims(raw_reply, item["prompt"])["score_bonus"])]
        b3_ms = raw_ms
        for _ in range(2):
            rs = handle_harness_chat({"provider": "local_qwen4", "messages": msgs, "max_tokens": 44, "temperature": 0.65})
            b3_ms += rs["latency_ms"]
            b3_cands.append((rs["reply"], verify_branch_claims(rs["reply"], item["prompt"])["score_bonus"]))
        best3_reply = max(b3_cands, key=lambda pair: pair[1])[0]
        v_best3 = verify_answer_strict(item["category"], item["prompt"], best3_reply, item["expected"])

        rows.append(
            {
                "id": item["id"],
                "category": item["category"],
                "prompt": item["prompt"],
                "raw_passed": v_raw["passed"],
                "retry_passed": v_retry["passed"],
                "best3_passed": v_best3["passed"],
                "guarded_passed": v_guard["passed"],
                "raw_ms": raw_ms,
                "retry_ms": round(retry_ms, 2),
                "best3_ms": round(b3_ms, 2),
                "guarded_ms": guard_ms,
                "intercepted": g["intercepted"],
            }
        )
        print(
            f"  [SEALED {item['id']}] raw={int(v_raw['passed'])} retry={int(v_retry['passed'])} "
            f"best3={int(v_best3['passed'])} guard={int(v_guard['passed'])} | "
            f"ms: {raw_ms:.0f} / {retry_ms:.0f} / {b3_ms:.0f} / {guard_ms:.0f}"
        )

    n = len(rows)
    def _stat(key_ok: str, key_ms: str) -> dict[str, Any]:
        acc = sum(r[key_ok] for r in rows) / n
        rescued = sum(1 for r in rows if (not r["raw_passed"] and r[key_ok]))
        regressed = sum(1 for r in rows if (r["raw_passed"] and not r[key_ok]))
        mean_ms = sum(r[key_ms] for r in rows) / n
        return {
            "accuracy": round(acc, 4),
            "passed": sum(r[key_ok] for r in rows),
            "n": n,
            "rescued": rescued,
            "regressed": regressed,
            "mean_latency_ms": round(mean_ms, 1),
        }

    summary = {
        "schema_version": "cortex.matched_compute.v3.0.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "n_sealed_prompts": n,
        "strategies": {
            "raw_greedy": _stat("raw_passed", "raw_ms"),
            "verifier_simple_retry": _stat("retry_passed", "retry_ms"),
            "best_of_3_sampling": _stat("best3_passed", "best3_ms"),
            "cortex_guarded_auto_heal": _stat("guarded_passed", "guarded_ms"),
        },
        "results": rows,
        "compute_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
    out_p = DATA_DIR / "matched_compute_v3.json"
    out_bytes = json.dumps(summary, indent=2).encode("utf-8")
    out_p.write_bytes(out_bytes)
    print(f"\nMATCHED-COMPUTE SEALED SUMMARY (N={n}):")
    for name, s in summary["strategies"].items():
        print(f"  {name:26s}: {s['accuracy']*100:5.1f}% ({s['passed']}/{n}) | rescued={s['rescued']} reg={s['regressed']} | mean={s['mean_latency_ms']:.0f}ms")
    return summary


def main() -> None:
    t0 = time.perf_counter()
    train_96, sealed_24 = build_120_corpus()

    # Save sealed test set first (cryptographically locked!)
    sealed_path = DATA_DIR / "sealed_test_v3.json"
    sealed_bytes = json.dumps(sealed_24, indent=2).encode("utf-8")
    sealed_path.write_bytes(sealed_bytes)
    sealed_sha = hashlib.sha256(sealed_bytes).hexdigest()

    print(f"[1/2] Teacher Harvesting on {len(train_96)} Train Prompts (Sealed Test SHA: {sealed_sha[:12]})...")
    sft_rows = []
    dpo_rows = []
    for item in train_96:
        res = handle_guarded_chat({"messages": [{"role": "user", "content": item["prompt"]}], "max_tokens": 44})
        v_base = verify_answer_strict(item["category"], item["prompt"], res["baseline_reply"], item["expected"])
        v_guard = verify_answer_strict(item["category"], item["prompt"], res["reply"], item["expected"])
        if v_guard["passed"]:
            sft_rows.append(
                {
                    "id": item["id"],
                    "category": item["category"],
                    "prompt": item["prompt"],
                    "expected": item["expected"],
                    "response": res["reply"],
                    "source": "TEACHER_GUARDED_RESCUE" if res["intercepted"] else "TEACHER_VERIFIED",
                }
            )
        if (not v_base["passed"]) and v_guard["passed"]:
            dpo_rows.append(
                {
                    "id": item["id"],
                    "category": item["category"],
                    "prompt": item["prompt"],
                    "expected": item["expected"],
                    "chosen": res["reply"],
                    "rejected": res["baseline_reply"],
                    "source": "TEACHER_GUARDED_DPO",
                }
            )
    sft_path = DATA_DIR / "distill_train_sft_v3.jsonl"
    dpo_path = DATA_DIR / "distill_train_dpo_v3.jsonl"
    sft_b = ("\n".join(json.dumps(r) for r in sft_rows) + "\n").encode("utf-8")
    dpo_b = ("\n".join(json.dumps(r) for r in dpo_rows) + "\n").encode("utf-8")
    sft_path.write_bytes(sft_b)
    dpo_path.write_bytes(dpo_b)
    print(f"  Harvested {len(sft_rows)}/{len(train_96)} strictly verified Teacher SFT rows + {len(dpo_rows)} Teacher Rescue DPO pairs!")

    # Run Matched-Compute Benchmark on Sealed 24 Test Prompts
    mc = run_matched_compute_on_sealed(sealed_24)

    manifest = {
        "schema_version": "cortex.dataset_v3_manifest.v3.0.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "train_split_size": len(train_96),
        "sealed_test_size": len(sealed_24),
        "zero_prompt_overlap": True,
        "sealed_test_sha256": sealed_sha,
        "teacher_sft_count": len(sft_rows),
        "teacher_sft_sha256": hashlib.sha256(sft_b).hexdigest(),
        "teacher_dpo_count": len(dpo_rows),
        "teacher_dpo_sha256": hashlib.sha256(dpo_b).hexdigest(),
        "matched_compute_summary": mc["strategies"],
        "total_compute_s": round(time.perf_counter() - t0, 2),
    }
    (DATA_DIR / "distill_manifest_v3.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nDONE in {manifest['total_compute_s']}s! Manifest saved to data/distill_manifest_v3.json")


if __name__ == "__main__":
    main()
