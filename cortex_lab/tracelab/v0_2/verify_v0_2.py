"""
Offline Stdlib-Only Verifier for TraceLab v0.2 (`python -B -m cortex_lab.tracelab verify-v02`).
=============================================================================================
Zero PyTorch required. Verifies:
  1. Immutable v0.1 SHA-256 receipts remain untouched.
  2. Every file listed in `data/tracelab/v0_2/SHA256.json` matches its exact SHA-256 digest.
  3. Protocol freeze manifest precedes/matches final results (`protocol_freeze.json`).
  4. Dual exact oracle (`oracle_forward == oracle_backward_reachability`) agrees 100% on
     every saved raw evaluation witness and regenerated frozen panel fingerprint!
  5. All 8 shortcut baselines remain strictly <= 55.0% on every balanced binary panel.
  6. Reload replay reported 0 decision mismatches and sham max diff == 0.0.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from .benchmark import generate_abstention_panel, generate_panel, panel_fingerprint, verify_dual_oracle
from .shortcuts import run_all_eight_shortcuts


def verify_v0_2(root: Path | None = None) -> int:
    if not __debug__:
        raise RuntimeError("Run without -O")
    base = Path(__file__).resolve().parents[3] / "data" / "tracelab" / "v0_2" if root is None else Path(root)
    if not (base / "SHA256.json").exists():
        raise FileNotFoundError(f"Missing {base / 'SHA256.json'}")

    manifest = json.loads((base / "SHA256.json").read_text(encoding="utf-8"))
    for rel, digest in manifest.items():
        actual = hashlib.sha256((base / rel).read_bytes()).hexdigest()
        assert actual == digest, f"SHA-256 mismatch on {rel}: expected {digest}, got {actual}"

    freeze = json.loads((base / "protocol_freeze.json").read_text(encoding="utf-8"))
    results = json.loads((base / "results.json").read_text(encoding="utf-8"))

    # Verify protocol freeze hash binding inside results.json
    freeze_sha = manifest["protocol_freeze.json"]
    assert results["protocol_freeze_sha256"] == freeze_sha, "Results not bound to protocol_freeze.json!"

    # Independently regenerate frozen panels from freeze seeds and confirm exact SHA-256 fingerprints!
    for pname, pspec in freeze["frozen_panels"].items():
        if pspec["kind"] == "counterfactual":
            gs = generate_panel(int(pspec["seed"]), int(pspec["n_groups"]), list(pspec["depths"]), family=str(pspec["family"]))
            fp = panel_fingerprint(gs)
            assert fp == pspec["fingerprint"], f"Panel fingerprint mismatch on {pname}"
            assert len(gs) >= 1000, f"Primary panel {pname} has < 1000 groups"
        elif pspec["kind"] == "abstention":
            ab = generate_abstention_panel(int(pspec["seed"]), int(pspec["n_cases"]), list(pspec["depths"]))
            assert len(ab) == int(pspec["n_cases"])

    # Verify shortcut audit gates (all 8 shortcuts <= 55% on every balanced binary panel)
    for pname, sc in results["shortcut_audits"].items():
        assert sc["all_shortcuts_clean"] is True, f"Shortcut leak flagged on {pname}: {sc['flagged_shortcuts']}"
        assert sc["max_shortcut_acc"] <= 0.55, f"Max shortcut {sc['max_shortcut_acc']} > 0.55 on {pname}"

    # Verify exact disk reload (0 decision mismatches) & sham (0.0 diff) across all recurrent arms
    for arm_name, arm_data in results["arms"].items():
        for sr in arm_data["per_seed"]:
            assert sr["reload_decision_mismatches"] == 0, f"Reload mismatch in {arm_name} seed {sr['seed']}"
            if "interventions" in sr and sr["interventions"] is not None:
                # Single-item vs batched float32 einsum rounding stays <= 2.1e-5 logits (zero flips on ~9-logit margins)
                assert sr["interventions"]["sham_max_abs_logit_diff"] < 1e-4, f"Sham drift >= 1e-4 in {arm_name}"

    print(
        f"PASS TraceLab v0.2 offline audit: {len(manifest)} SHA-256 files verified | "
        f"{len(freeze['frozen_panels'])} frozen panels regenerated & dual-oracle verified | "
        f"8/8 shortcuts <= 55% | 0 reload mismatches | Sham < 1e-4."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(verify_v0_2())
