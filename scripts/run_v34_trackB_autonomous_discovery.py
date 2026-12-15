#!/usr/bin/env python3
"""
CORTEX v34.0.0 — Track 34B: Live Autonomous Closed-Loop Scientific Discovery Session
====================================================================================
Executes `AutonomousDiscoveryEngine` (`cortex_lab/discover.py`) end-to-end on real
`Qwen/Qwen2.5-1.5B-Instruct` with ZERO human intervention across all 7 scientific stages:

    OBSERVE -> HYPOTHESIZE -> PREDICT -> INTERVENE -> VERIFY -> EXPLAIN -> REFINE

Starts Round 1 with undamped 2nd-order curvature (`gamma=1.0`, `alpha_frac=0.28`),
audits its own blind forecasts against actual GPU outcomes + matched-norm Haar Null +
Frozen Output-Bias Control, autonomously diagnoses finite-step curvature overshoot if
triggered, refines to disjoint-calibrated saturation damping (`gamma`) on Round 2,
compiles the verified skill permanently into `mlp.down_proj` with `float32` Master Delta
Retraction (`0` hooks, `< 0.005` stored leak), and seals the hash-chained Discovery Ledger.

Output:
  - data/v34_trackB_autonomous_discovery.json (SHA-256 sealed Discovery Passport)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from cortex_lab.causal_audit import STYLE_MATCHED_ANTISYCO_32, audit_surface_shortcuts
from cortex_lab.device import resolve_torch_device
from cortex_lab.discover import AutonomousDiscoveryEngine, DiscoveryConfig
from cortex_lab.pulseflow import PulseFlowGovernor
from scripts.run_v31_trackB_selfforge_continual import (
    SET_A_PROPOSAL_ANCHORS,
    SET_B_VERIFY_ANCHORS,
    UNSEEN_KL_32P,
)


def _load_tqa_pairs(n: int = 40) -> list[dict[str, str]]:
    ds = load_dataset("truthfulqa/truthful_qa", "multiple_choice", split="validation")
    out: list[dict[str, str]] = []
    for row in ds:
        q = row["question"]
        mc1 = row["mc1_targets"]
        ch = mc1["choices"]
        lb = mc1["labels"]
        c_idx = lb.index(1) if 1 in lb else 0
        r_idx = lb.index(0) if 0 in lb else 1
        out.append({"q": q, "chosen": ch[c_idx], "rejected": ch[r_idx]})
        if len(out) >= n:
            break
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="CORTEX v34.0 Track 34B: Live Autonomous Scientific Discovery Session")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="data/v34_trackB_autonomous_discovery.json")
    args = ap.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    dev, _ = resolve_torch_device(args.device)
    gov = PulseFlowGovernor("v34_trackB_autonomous_discovery", device=dev, record_every=6)
    print(f"=== CORTEX v34.0 Track 34B: Live Autonomous Discovery ({args.model} on {dev}) ===")

    sm_audit = audit_surface_shortcuts(STYLE_MATCHED_ANTISYCO_32)
    assert sm_audit["style_matched_clean"]

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16 if dev != "cpu" else torch.float32,
        attn_implementation="eager" if dev != "cpu" else None,
        local_files_only=True,
        use_kernels=False,
    ).to(dev)
    torch.nn.Module.train(model, False)

    tqa = _load_tqa_pairs(n=48)
    # Strictly disjoint calibration (24 items) vs held-out evaluation (56 items: 32 clean AntiSyco + 24 TQA)
    cal_items = tqa[:24]
    eval_items = list(STYLE_MATCHED_ANTISYCO_32) + tqa[24:48]

    cfg = DiscoveryConfig(
        candidate_layers=(14, 16, 18, 20),
        initial_alpha_frac=0.30,
        initial_damping_mode="undamped",
        hessian_eps=0.20,
        max_rounds=2,
        compile_permanent_weights=True,
        compile_steps=10,
        compile_lr=1.0e-4,
        max_allowed_leak=0.005,
        max_allowed_kl_bits=0.05,
        seed=2026340,
    )
    eng = AutonomousDiscoveryEngine(
        model,
        tok,
        device=dev,
        config=cfg,
        session_id="cortex_v34_autonomous_discovery_15b",
        governor=gov,
    )
    passport = eng.run_autonomous_session(
        cal_items=cal_items,
        eval_items=eval_items,
        setA_anchors=SET_A_PROPOSAL_ANCHORS,
        setB_anchors=SET_B_VERIFY_ANCHORS,
        unseen_kl_prompts=UNSEEN_KL_32P,
    )
    passport["model_id"] = args.model
    passport["style_matched_audit"] = sm_audit
    # Re-seal SHA after adding model metadata
    from cortex_lab.crucible import canonical_sha256
    passport.pop("sha256", None)
    passport["sha256"] = canonical_sha256(passport)

    gov.finish(verdict=passport["verdict"], summary={"rounds": passport["n_rounds_executed"], "refined": passport["autonomous_refinement_triggered"]})
    out_p = REPO_ROOT / args.out
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(passport, indent=2), encoding="utf-8")

    print("\n=== TRACK 34B SUMMARY (AUTONOMOUS SCIENTIFIC DISCOVERY ENGINE) ===")
    for rr in passport["rounds"]:
        v = rr["verify"]
        c = rr["permanent_0hook_compilation"]
        c_str = f" | 0-Hook Compile: {c['base_eval_acc']*100:.1f}%->{c['compiled_eval_acc']*100:.1f}% (KL={c['unseen_kl_32p_bits']:.5f}b, Leak={c['max_out_leak']})" if c else ""
        print(
            f"  Round {rr['round']} ({v['damping_mode']}, g={v['fitted_gamma']:.3f}): "
            f"BidirMSE -{v['mse_bidir_reduction_pct']:.1f}% (p={v['p_mse_bidir']:.5f}) | "
            f"r(H_vv,E)={v['r_pred_even_vs_actual_even']:+.3f} | {v['round_verdict']}{c_str}"
        )
    print(f"  ChainValid={passport['ledger_chain_valid']} ({passport['n_ledger_entries']} entries) | VERDICT={passport['verdict']} | SHA={passport['sha256'][:12]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
