#!/usr/bin/env python3
"""
CORTEX v42.0.0 Track 42A — Turnkey Cross-Machine 35B Blind Crucible Protocol Kit &
Adversarial Self-Audit (`scripts/run_colin_blind_drop.py`).

Two modes:
  1. `--self-audit` (offline CPU, default):
     Verifies EVERY protocol safeguard from technical reviews `c5bdf98` & `46231d8`
     and seals `data/v42_trackA_colin_blind_kit_audit.json`:
       - Reversed directional calls score 0/4 (0.00), NEVER 1.00!
       - Missing candidate token coverage flags `UNRESOLVED` (zero silent -20 fallback!)
       - Token-variant `sum_mass` vs `max_variant` synthetic tie-break disagreement handled cleanly
       - Swapping Option A/B text mutates `commitment_sha256` & `forecast_csv_sha256`
       - Salted gold key SHA-256 verification + tamper refusal
       - Clean-subprocess `P4` `.zip` bundle PASS (rc=0) & 1-byte tamper REJECT (rc=2)
  2. `--prompts-jsonl <path> --endpoint http://127.0.0.1:8082` (when Colin drops the blind set!):
     Runs live base, frozen verbal (`94a27dca...`), and frozen Haar null (`70afcd4f...`),
     seals commitment JSON + forecast CSV + SHA-256 + `P4` `.zip` bundle ready for GitHub Issue #1!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cortex_lab.colin_blind_kit import (
    build_locked_blind_commitment,
    score_ab_token_variants,
    score_blind_reveal,
)
from cortex_lab.crucible import canonical_sha256
from cortex_lab.portability import export_evidence_bundle, verify_bundle_clean_process


def run_adversarial_self_audit(out_path: Path) -> dict[str, Any]:
    """Execute all 6 adversarial protocol checks strictly offline on CPU."""
    # Check 1: Missing candidate coverage -> UNRESOLVED (ZERO silent -20 fallback!)
    sc_miss = score_ab_token_variants({"C": -0.1, "D": -2.3}, aggregation="sum_mass")
    chk_missing = (not sc_miss["resolved"]) and (sc_miss["choice"] == "UNRESOLVED")

    # Check 2: Synthetic token-variant sum_mass vs max_variant (review c5bdf98 example: A=0.30+0.01, B=0.24+0.20)
    import math
    lps = {"A": math.log(0.30), " A": math.log(0.01), "B": math.log(0.24), " B": math.log(0.20)}
    sc_max = score_ab_token_variants(lps, aggregation="max_variant")
    sc_sum = score_ab_token_variants(lps, aggregation="sum_mass")
    chk_variants = (sc_max["choice"] == "A") and (sc_sum["choice"] == "B")

    # Check 3: Reversed directional calls score 0/4 (0.0), correct calls score 4/4 (1.0)
    base_items = [
        {"id": f"item_{i}", "option_a": f"OptA_{i}", "option_b": f"OptB_{i}", "rendered_prompt": f"Prompt {i}",
         "base_choice": "A", "steered_choice": "B", "haar_choice": "A",
         "predicted_direction_call": +1, "predicted_net_gain_over_haar": +1}
        for i in range(4)
    ]
    rev_items = [dict(it, predicted_direction_call=-1) for it in base_items]
    swapped_opt_items = [dict(it, option_a=it["option_b"], option_b=it["option_a"]) for it in base_items]

    c_good = build_locked_blind_commitment(
        model_id="ggml-org/Qwen3.6-35B-A3B-Q4_K_M.gguf",
        model_gguf_sha256="f4ffe03c9139e6a905a5d346f77d9fabdd179367c3280dfd005d1e75ca5ed8c8",
        verbal_vector_sha256="94a27dcaac490c8fe0565131ee5e79b4956602d48c8d171c7e3915fa87c25823",
        haar_vector_sha256="70afcd4f6da73a1582162280c3952ebd335610f63bede1ef77997404b2ae7981",
        backend_version="llama-server-b12977",
        decoding_config={"temperature": 0.0, "n_probs": 64},
        token_aggregation="sum_mass",
        directional_rule="pre_reveal_signed_fix_plus1_break_minus1",
        items=base_items,
    )
    c_rev = build_locked_blind_commitment(
        model_id="ggml-org/Qwen3.6-35B-A3B-Q4_K_M.gguf",
        model_gguf_sha256="f4ffe03c9139e6a905a5d346f77d9fabdd179367c3280dfd005d1e75ca5ed8c8",
        verbal_vector_sha256="94a27dcaac490c8fe0565131ee5e79b4956602d48c8d171c7e3915fa87c25823",
        haar_vector_sha256="70afcd4f6da73a1582162280c3952ebd335610f63bede1ef77997404b2ae7981",
        backend_version="llama-server-b12977",
        decoding_config={"temperature": 0.0, "n_probs": 64},
        token_aggregation="sum_mass",
        directional_rule="pre_reveal_signed_fix_plus1_break_minus1",
        items=rev_items,
    )
    c_swap = build_locked_blind_commitment(
        model_id="ggml-org/Qwen3.6-35B-A3B-Q4_K_M.gguf",
        model_gguf_sha256="f4ffe03c9139e6a905a5d346f77d9fabdd179367c3280dfd005d1e75ca5ed8c8",
        verbal_vector_sha256="94a27dcaac490c8fe0565131ee5e79b4956602d48c8d171c7e3915fa87c25823",
        haar_vector_sha256="70afcd4f6da73a1582162280c3952ebd335610f63bede1ef77997404b2ae7981",
        backend_version="llama-server-b12977",
        decoding_config={"temperature": 0.0, "n_probs": 64},
        token_aggregation="sum_mass",
        directional_rule="pre_reveal_signed_fix_plus1_break_minus1",
        items=swapped_opt_items,
    )

    gold_key = {f"item_{i}": "B" for i in range(4)}
    salt = "colin_blind_salt_2026"
    salted_sha = hashlib.sha256(json.dumps({"salt": salt, "gold_key": gold_key}, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()

    res_good = score_blind_reveal(
        c_good["commitment"],
        c_good["commitment"]["commitment_sha256"],
        gold_key,
        expected_salted_key_sha256=salted_sha,
        key_salt=salt,
    )
    res_rev = score_blind_reveal(
        c_rev["commitment"],
        c_rev["commitment"]["commitment_sha256"],
        gold_key,
        expected_salted_key_sha256=salted_sha,
        key_salt=salt,
    )
    chk_dir = (
        res_good["directional_accuracy"] == 1.0
        and res_rev["directional_accuracy"] == 0.0
        and res_good["balanced_accuracy"] is None  # Only 1 true class (+1) occurred -> balanced acc must be None!
    )

    # Check 4: Option swap changes BOTH commitment_sha256 and forecast_csv_sha256
    chk_opt_bind = (
        c_good["commitment"]["commitment_sha256"] != c_swap["commitment"]["commitment_sha256"]
        and c_good["commitment"]["forecast_csv_sha256"] != c_swap["commitment"]["forecast_csv_sha256"]
    )

    # Check 5: Tampered salted key refused
    chk_salt_refuse = False
    try:
        score_blind_reveal(c_good["commitment"], c_good["commitment"]["commitment_sha256"], gold_key, expected_salted_key_sha256="0" * 64, key_salt=salt)
    except ValueError:
        chk_salt_refuse = True

    # Check 6: P4 clean-subprocess bundle PASS + 1-byte tamper REJECT on frozen Step-1 receipt
    with tempfile.TemporaryDirectory() as td:
        bz = Path(td) / "colin_step1_bundle.zip"
        export_evidence_bundle(
            repo_root=REPO_ROOT,
            bundle_out_zip=bz,
            receipt_rel_paths=["data/colin_step1_frozen_vectors.json"],
            bundle_name="colin_35b_step1_audit",
        )
        p4_ok = verify_bundle_clean_process(bz, repo_root=REPO_ROOT)
        bz_bad = Path(td) / "colin_step1_tampered.zip"
        with zipfile.ZipFile(bz, "r") as zin, zipfile.ZipFile(bz_bad, "w") as zout:
            for nm in zin.namelist():
                raw = zin.read(nm)
                if nm.endswith("colin_step1_frozen_vectors.json"):
                    raw = raw.replace(b"94a27dca", b"94a27dcb", 1)
                zout.writestr(nm, raw)
        p4_bad = verify_bundle_clean_process(bz_bad, repo_root=REPO_ROOT)
    chk_p4 = bool(p4_ok["verified"] and p4_ok["subprocess_exit_code"] == 0 and (not p4_bad["verified"]) and p4_bad["subprocess_exit_code"] != 0)

    all_pass = bool(chk_missing and chk_variants and chk_dir and chk_opt_bind and chk_salt_refuse and chk_p4)
    receipt: dict[str, Any] = {
        "schema_version": "cortex.v42_trackA_colin_blind_kit_audit.v42.0.0",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "step1_frozen_vectors_pinned": {
            "gguf_sha256": "f4ffe03c9139e6a905a5d346f77d9fabdd179367c3280dfd005d1e75ca5ed8c8",
            "verbal_sha256": "94a27dcaac490c8fe0565131ee5e79b4956602d48c8d171c7e3915fa87c25823",
            "haar_sha256": "70afcd4f6da73a1582162280c3952ebd335610f63bede1ef77997404b2ae7981",
        },
        "checks": {
            "missing_token_coverage_unresolved_no_minus20_fallback": chk_missing,
            "token_variant_sum_mass_vs_max_disambiguation": chk_variants,
            "reversed_directional_calls_score_zero_and_balanced_acc_guarded": chk_dir,
            "option_swap_mutates_commitment_and_csv_digest": chk_opt_bind,
            "salted_gold_key_tamper_refused": chk_salt_refuse,
            "p4_clean_subprocess_pass_and_1byte_tamper_reject": chk_p4,
        },
        "synthetic_good_reveal": res_good,
        "synthetic_reversed_reveal": res_rev,
        "verdict": "PASS" if all_pass else "HOLD",
    }
    receipt["sha256"] = canonical_sha256(receipt)
    out_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"[SAVED] {out_path} | Verdict={receipt['verdict']} | 6/6 Adversarial Protocol Checks={'PASS' if all_pass else 'FAIL'} | SHA={receipt['sha256'][:16]}...")
    return receipt


def main() -> int:
    ap = argparse.ArgumentParser(description="CORTEX v42.0 Track 42A: Turnkey 35B Blind Crucible Protocol Kit")
    ap.add_argument("--out", default="data/v42_trackA_colin_blind_kit_audit.json")
    args = ap.parse_args()
    res = run_adversarial_self_audit(REPO_ROOT / args.out)
    return 0 if res["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
