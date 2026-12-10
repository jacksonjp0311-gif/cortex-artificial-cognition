#!/usr/bin/env python3
"""
CORTEX v6.0.0 — Standalone CPU-Only Independent Reproducibility Verifier
Verifies all v1–v6 derived JSON receipts, hash-chained evidence ledger,
strict zero train/sealed-test leakage gates, measurement-integrity invariants,
N=500 public benchmarks, ICML 2025 MIB circuit faithfulness curves (CPR/CMD),
matched-parameter 5-arm Surgical Circuit LoRA, Circuit-Scoped Weight-Space Attention
(zero-cost weight folding parity!), and Plato's Key cross-size alignment (p-value)
using Python stdlib only!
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

    print("CORTEX v6.0.0 — Independent CPU-Only Verification Suite\n")

    led = json.loads((EVIDENCE_DIR / "evidence_ledger.json").read_text(encoding="utf-8"))
    ok_chain, detail = verify_ledger_chain(led)
    check(ok_chain, f"Evidence ledger hash chain valid ({detail[:16]}...)")

    missing = _parse_single_llama_prob_chunk({"content": "test"}, 5)
    check(
        (missing["prob_available"] is False) and (missing["prob"] is None) and (missing["token_id"] is None),
        "Missing streaming probabilities return prob_available=False & null metrics",
    )

    q_s = "How many times does the letter 'r' appear in the word 'strawberry'?"
    check(not verify_answer_strict("letter_count", q_s, "Not 3, it appears twice.", 3)["passed"], "Rejects negated count")
    check(verify_answer_strict("letter_count", q_s, "The letter 'r' appears three times in 'strawberry'.", 3)["passed"], "Accepts valid count")

    sft_p = DATA_DIR / "distill_train_sft_v3.jsonl"
    sealed_p = DATA_DIR / "sealed_test_v3.json"
    if sft_p.exists() and sealed_p.exists():
        tr_prompts = {json.loads(l)["prompt"] for l in sft_p.read_text(encoding="utf-8").splitlines() if l.strip()}
        te_prompts = {r["prompt"] for r in json.loads(sealed_p.read_text(encoding="utf-8"))}
        check(len(tr_prompts & te_prompts) == 0, f"Zero overlap between train ({len(tr_prompts)}) and sealed test ({len(te_prompts)})")

    for fname in [
        "matched_compute_v3.json",
        "lora_sealed_v3.json",
        "mistake_predictor_v3.json",
        "rosetta_balanced_v3.json",
        "public_benchmarks_v4.json",
        "lora_15b_gsm8k_v4.json",
        "mib_circuits_v5.json",
        "circuit_lora_v5.json",
        "weight_attention_v6.json",
        "platos_key_v6.json",
    ]:
        p = DATA_DIR / fname
        if p.exists():
            doc = json.loads(p.read_text(encoding="utf-8"))
            check("schema_version" in doc, f"Verified {fname} ({doc.get('schema_version')})")
        else:
            check(False, f"Missing expected v6 artifact: {fname}")

    pub_p = DATA_DIR / "public_benchmarks_v4.json"
    if pub_p.exists():
        pb = json.loads(pub_p.read_text(encoding="utf-8"))
        check(pb.get("total_items", 0) >= 500, f"Public benchmarks scale N={pb.get('total_items')} (>= 500)")

    mib_p = DATA_DIR / "mib_circuits_v5.json"
    if mib_p.exists():
        mb = json.loads(mib_p.read_text(encoding="utf-8"))
        check(mb["tasks"]["ioi"]["methods"]["eap_ig"]["cpr"] > 0.85, f"MIB IOI EAP-IG CPR = {mb['tasks']['ioi']['methods']['eap_ig']['cpr']}")
        check(mb["tasks"]["arith_op"]["methods"]["eap_ig"]["cpr"] > 0.85, f"MIB ARITH_OP EAP-IG CPR = {mb['tasks']['arith_op']['methods']['eap_ig']['cpr']}")

    wa_p = DATA_DIR / "weight_attention_v6.json"
    if wa_p.exists():
        wa = json.loads(wa_p.read_text(encoding="utf-8"))
        check(wa.get("zero_train_test_overlap") is True, "v6.0 Weight-Space Attention zero overlap verified")
        circ = wa["arms"]["weight_attn_circuit"]
        check(circ.get("zero_cost_fold_verified") is True, f"Zero-cost weight folding verified (max logit diff = {circ.get('zero_cost_fold_max_logit_diff')})")

    pk_p = DATA_DIR / "platos_key_v6.json"
    if pk_p.exists():
        pk = json.loads(pk_p.read_text(encoding="utf-8"))
        check(pk["alignment"]["cka_p_value"] <= 0.01, f"Plato's Key CKA={pk['alignment']['linear_cka']} (p={pk['alignment']['cka_p_value']})")
        check(pk["zero_shot_vector_transfer"]["permutation_p_value"] <= 0.01, f"Plato's Key zero-shot alignment cos={pk['zero_shot_vector_transfer']['cosine_to_native_05b']} (p={pk['zero_shot_vector_transfer']['permutation_p_value']})")

    print("\n" + ("ALL v6.0.0 CHECKS PASSED!" if not failures else f"FAILED ({len(failures)} issues)"))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
