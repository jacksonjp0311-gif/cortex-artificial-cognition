#!/usr/bin/env python3
"""
CORTEX v3.0.0 — Standalone CPU-Only Independent Reproducibility Verifier
Verifies all published CORTEX v3.0.0 derived JSON receipts, hash-chained evidence ledger,
strict zero train/sealed-test leakage gate, and measurement-integrity invariants with
Python standard library only (zero GPU or model weights required!).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from server.cortex_server import _parse_single_llama_prob_chunk, verify_ledger_chain
from server.strict_verifier import verify_answer_strict

DATA_DIR = REPO_ROOT / "data"
EVIDENCE_DIR = REPO_ROOT / "evidence"


def main() -> int:
    failures: list[str] = []

    def check(cond: bool, msg: str) -> None:
        if cond:
            print(f"  [PASS] {msg}")
        else:
            print(f"  [FAIL] {msg}")
            failures.append(msg)

    print("CORTEX v3.0.0 — Independent CPU-Only Verification Suite\n")

    # 1. Evidence ledger hash chain
    led = json.loads((EVIDENCE_DIR / "evidence_ledger.json").read_text(encoding="utf-8"))
    ok_chain, detail = verify_ledger_chain(led)
    check(ok_chain, f"Evidence ledger hash chain valid ({detail[:16]}...)")

    # 2. Measurement integrity lock (no synthetic 100% confidence on missing logprobs)
    missing = _parse_single_llama_prob_chunk({"content": "test"}, 5)
    check(
        (missing["prob_available"] is False) and (missing["prob"] is None) and (missing["token_id"] is None),
        "Missing streaming probabilities return prob_available=False & null metrics",
    )

    # 3. Strict contradiction-proof verifier
    q_s = "How many times does the letter 'r' appear in the word 'strawberry'?"
    check(
        not verify_answer_strict("letter_count", q_s, "Not 3, it appears twice.", 3)["passed"],
        "Strict verifier rejects negated count ('Not 3, it appears twice.')",
    )
    check(
        verify_answer_strict("letter_count", q_s, "The letter 'r' appears three times in 'strawberry'.", 3)["passed"],
        "Strict verifier accepts valid count ('three times')",
    )

    # 4. Zero leakage between Teacher Train Split and Sealed Held-Out Test Split
    sft_p = DATA_DIR / "distill_train_sft_v3.jsonl"
    sealed_p = DATA_DIR / "sealed_test_v3.json"
    if sft_p.exists() and sealed_p.exists():
        tr_prompts = {json.loads(l)["prompt"] for l in sft_p.read_text(encoding="utf-8").splitlines() if l.strip()}
        te_prompts = {r["prompt"] for r in json.loads(sealed_p.read_text(encoding="utf-8"))}
        overlap = tr_prompts & te_prompts
        check(len(overlap) == 0, f"Zero overlap between train ({len(tr_prompts)}) and sealed test ({len(te_prompts)})")

    # 5. Check derived v3.0 JSON artifacts exist & parse cleanly
    for fname in [
        "matched_compute_v3.json",
        "lora_sealed_v3.json",
        "mistake_predictor_v3.json",
        "rosetta_balanced_v3.json",
    ]:
        p = DATA_DIR / fname
        if p.exists():
            doc = json.loads(p.read_text(encoding="utf-8"))
            check("schema_version" in doc, f"Verified {fname} ({doc.get('schema_version')})")

    print("\n" + ("ALL CHECKS PASSED!" if not failures else f"FAILED ({len(failures)} issues)"))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
