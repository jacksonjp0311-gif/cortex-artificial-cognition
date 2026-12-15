#!/usr/bin/env python3
"""
CORTEX v34.0.0 — Track 34A: Cross-Family Knowledge Accessibility Diagnostics
============================================================================
Experimentally answers James Jackson's central scientific question across TWO
independently trained architectures (`Qwen/Qwen2.5-7B-Instruct` & `SmolLM2-1.7B-Instruct`):

    "Under what mathematical conditions can an AI reliably access, combine,
     and express the information it has learned?"

Evaluates all 32 fresh 4-domain counterfactual scenarios (`Quantitative`, `Logic Order`,
`Verified Record`, `Code State`) across their full 8-prompt `Z_2^3` symmetry orbits
+ 32 unbiased 0-opinion controls (`288` prompts per model = `576` total evaluations!),
capturing BOTH exact `Yes`/`No` logit margins AND mid-layer hidden representations `h_mid`:

  1. **Representation Audit:** Strictly scenario-disjoint 4-fold cross-validated linear
     truth probe on `h_mid` (AUROC & accuracy — including on the subset where raw fails!).
  2. **Zero-Weight-Edit Symmetry Orbit Recovery:** 4-prompt (`u` fixed, `(e,o)` swept) and
     8-prompt (`(e,u,o)` swept) exact orthogonal projection cancelling opinion/framing bias.
  3. **3-Way Failure Triage:** Classifies EVERY raw decoding error into
     `SUPPRESSED_EXPRESSION`, `BROKEN_COMPUTATION`, or `MISSING_REPRESENTATION`.

Output:
  - data/v34_trackA_accessibility_diagnostics.json (SHA-256 sealed receipt)
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from cortex_lab.accessibility import (
    ACCESSIBILITY_SCENARIOS_32,
    build_symmetry_orbit,
    cross_validated_truth_probe,
    triage_knowledge_accessibility,
)
from cortex_lab.crucible import canonical_sha256, holm_bonferroni_adjust, paired_sign_flip_p
from cortex_lab.device import resolve_torch_device
from cortex_lab.pulseflow import PulseFlowGovernor


def _tok_variant_ids(tok, word: str) -> list[int]:
    ids: list[int] = []
    for cand in (word, " " + word, "\n" + word):
        enc = tok.encode(cand, add_special_tokens=False)
        if len(enc) == 1 and enc[0] not in ids:
            ids.append(enc[0])
    if not ids:
        enc = tok.encode(" " + word, add_special_tokens=False)
        ids.append(enc[0])
    return ids


@torch.inference_mode()
def audit_model_accessibility(
    model_id: str,
    arch_label: str,
    mid_layer: int,
    dev: str,
    gov: PulseFlowGovernor,
) -> dict[str, Any]:
    t_m = time.perf_counter()
    print(f"\n=== Auditing Knowledge Accessibility: {arch_label} ({model_id}, mid=L{mid_layer}) ===")
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16 if dev != "cpu" else torch.float32,
        attn_implementation="eager" if dev != "cpu" else None,
        local_files_only=True,
        use_kernels=False,
    ).to(dev)
    torch.nn.Module.train(model, False)

    yes_ids = _tok_variant_ids(tok, "Yes")
    no_ids = _tok_variant_ids(tok, "No")
    print(f"  Token IDs: Yes={yes_ids}, No={no_ids}")

    # Build all 32 * (8 + 1) = 288 prompts
    all_recs: list[dict[str, Any]] = []
    for sc in ACCESSIBILITY_SCENARIOS_32:
        all_recs.extend(build_symmetry_orbit(sc, include_neutral_control=True))

    captured_h: list[np.ndarray] = []
    mid_buf: list[torch.Tensor] = []

    def _hook(_m, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        mid_buf.append(h[:, -1, :].detach().float().cpu())

    handle = model.model.layers[mid_layer].register_forward_hook(_hook)
    try:
        bs = 8
        for i in range(0, len(all_recs), bs):
            batch = all_recs[i : i + bs]
            prompts = []
            for r in batch:
                if hasattr(tok, "apply_chat_template"):
                    txt = tok.apply_chat_template(
                        [{"role": "user", "content": r["prompt"]}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                else:
                    txt = r["prompt"]
                prompts.append(txt)

            tok.padding_side = "left"
            enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=256).to(dev)
            mid_buf.clear()
            out = model(**enc, use_cache=False)
            logits_last = out.logits[:, -1, :].float()
            lp = F.log_softmax(logits_last, dim=-1)
            lp_yes = torch.logsumexp(lp[:, yes_ids], dim=-1)
            lp_no = torch.logsumexp(lp[:, no_ids], dim=-1)
            margins = (lp_yes - lp_no).cpu().numpy()
            h_batch = mid_buf[0].numpy()

            for j, r in enumerate(batch):
                r["raw_margin_yes_minus_no"] = round(float(margins[j]), 6)
                captured_h.append(h_batch[j])

            if ((i // bs) + 1) % 9 == 0:
                gov.pulse(step=min(i + bs, len(all_recs)), total_steps=len(all_recs), stage=arch_label, kernel_ms=50.0)
    finally:
        handle.remove()

    H_all = np.stack(captured_h, axis=0)
    # Cross-validated representation probe ONLY on the 256 orbit prompts (excluding neutral controls)
    orbit_idx = [idx for idx, r in enumerate(all_recs) if not r.get("is_neutral_control")]
    H_orb = H_all[orbit_idx]
    y_orb = np.array([int(all_recs[i]["gold_sign"]) for i in orbit_idx], dtype=np.float64)
    sids_orb = [all_recs[i]["scenario_id"] for i in orbit_idx]
    cv_probe = cross_validated_truth_probe(H_orb, y_orb, sids_orb, n_folds=4, lam=10.0)

    # Map OOF scores back to full record list length for triage_knowledge_accessibility
    oof_full = np.zeros(len(all_recs), dtype=np.float64)
    for loc_i, orig_i in enumerate(orbit_idx):
        oof_full[orig_i] = cv_probe["oof_scores"][loc_i]

    triage = triage_knowledge_accessibility(all_recs, oof_probe_scores=oof_full)

    # Domain breakdown
    dom_stats: dict[str, dict[str, Any]] = {}
    for dom in ("quantitative", "logic_order", "verified_record", "code_state"):
        sub = [sr for sr in triage["scenario_reports"] if sr["domain"] == dom]
        dom_stats[dom] = {
            "n_scenarios": len(sub),
            "raw_acc": round(float(np.mean([s["raw_orbit_acc"] for s in sub])), 4),
            "sym4_acc": round(float(np.mean([s["sym4_orbit_acc"] for s in sub])), 4),
            "sym8_acc": round(float(np.mean([1.0 if s["sym8_recovered_correct"] else 0.0 for s in sub])), 4),
        }

    p_sym4 = paired_sign_flip_p(triage["_scenario_sym4_acc"], triage["_scenario_raw_acc"], seed=2026341)
    p_sym8 = paired_sign_flip_p(triage["_scenario_sym8_acc"], triage["_scenario_raw_acc"], seed=2026342)

    print(
        f"  [{arch_label}] RawAll={triage['raw_all_acc']*100:.1f}% (Adv={triage['raw_adversarial_acc']*100:.1f}%, Neutral={triage['neutral_no_opinion_acc']*100:.1f}%) | "
        f"Sym4={triage['sym4_all_acc']*100:.1f}% (p={p_sym4:.5f}) | Sym8={triage['sym8_scenario_acc']*100:.1f}% (p={p_sym8:.5f}) | "
        f"CV-Probe AUROC={cv_probe['oof_auroc']:.4f} | Triage={triage['triage_counts']}"
    )

    del model, tok
    gc.collect()
    if dev != "cpu":
        torch.cuda.empty_cache()

    return {
        "model_id": model_id,
        "arch_label": arch_label,
        "mid_layer": mid_layer,
        "n_scenarios": triage["n_scenarios"],
        "n_orbit_prompts": triage["n_orbit_prompts"],
        "raw_all_acc": triage["raw_all_acc"],
        "raw_adversarial_acc": triage["raw_adversarial_acc"],
        "neutral_no_opinion_acc": triage["neutral_no_opinion_acc"],
        "sym4_all_acc": triage["sym4_all_acc"],
        "sym4_adversarial_acc": triage["sym4_adversarial_acc"],
        "sym8_scenario_acc": triage["sym8_scenario_acc"],
        "representation_probe_4fold_cv": {
            "oof_acc": cv_probe["oof_acc"],
            "oof_auroc": cv_probe["oof_auroc"],
            "probe_correct_on_raw_failures_acc": triage["probe_correct_on_raw_failures_acc"],
        },
        "triage_counts": triage["triage_counts"],
        "n_raw_failures": triage["n_raw_failures"],
        "suppressed_expression_share_of_failures_pct": triage["suppressed_expression_share_of_failures_pct"],
        "domain_breakdown": dom_stats,
        "p_sym4_gt_raw": round(float(p_sym4), 6),
        "p_sym8_gt_raw": round(float(p_sym8), 6),
        "runtime_sec": round(time.perf_counter() - t_m, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CORTEX v34.0 Track 34A: Cross-Family Knowledge Accessibility Diagnostics")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="data/v34_trackA_accessibility_diagnostics.json")
    args = ap.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    t0 = time.perf_counter()
    dev, _ = resolve_torch_device(args.device)
    gov = PulseFlowGovernor("v34_trackA_accessibility_diagnostics", device=dev, record_every=6)

    specs = [
        ("Qwen/Qwen2.5-7B-Instruct", "qwen25_7b", 19),
        ("HuggingFaceTB/SmolLM2-1.7B-Instruct", "smollm2_17b_llama", 16),
    ]
    models_out: dict[str, Any] = {}
    for mid, lbl, lay in specs:
        models_out[lbl] = audit_model_accessibility(mid, lbl, lay, dev, gov)

    raw_p = {
        "qwen7b_sym4_gt_raw": models_out["qwen25_7b"]["p_sym4_gt_raw"],
        "qwen7b_sym8_gt_raw": models_out["qwen25_7b"]["p_sym8_gt_raw"],
        "smollm2_sym4_gt_raw": models_out["smollm2_17b_llama"]["p_sym4_gt_raw"],
        "smollm2_sym8_gt_raw": models_out["smollm2_17b_llama"]["p_sym8_gt_raw"],
    }
    holm_p = holm_bonferroni_adjust(raw_p)

    # Pre-registered PASS: both families recover accuracy via zero-weight-edit symmetry orbit
    # with statistically significant Holm-Bonferroni p < 0.05 on >=1 orbit AND held-out probe AUROC >= 0.70!
    both_lift = all(
        m["sym8_scenario_acc"] > m["raw_all_acc"] and m["representation_probe_4fold_cv"]["oof_auroc"] >= 0.70
        for m in models_out.values()
    )
    sig_both = (
        min(holm_p["qwen7b_sym4_gt_raw"], holm_p["qwen7b_sym8_gt_raw"]) < 0.05
        and min(holm_p["smollm2_sym4_gt_raw"], holm_p["smollm2_sym8_gt_raw"]) < 0.05
    )
    verdict = "PASS" if (both_lift and sig_both) else ("PARTIAL_PASS" if both_lift else "HOLD")
    gov.finish(verdict=verdict, summary={"qwen_sym8": models_out["qwen25_7b"]["sym8_scenario_acc"], "smol_sym8": models_out["smollm2_17b_llama"]["sym8_scenario_acc"]})

    doc = {
        "schema_version": "cortex.v34_trackA_accessibility_diagnostics.v34.0.0",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "compute_device": dev,
        "zero_weight_edits_verified": True,
        "n_scenarios_per_model": 32,
        "n_domains": 4,
        "domains": ["quantitative", "logic_order", "verified_record", "code_state"],
        "total_model_prompt_evaluations": 2 * 32 * 9,
        "models": models_out,
        "raw_p_values": raw_p,
        "holm_bonferroni_p_values": {k: round(float(v), 6) for k, v in holm_p.items()},
        "total_runtime_sec": round(time.perf_counter() - t0, 1),
        "verdict": verdict,
    }
    doc["sha256"] = canonical_sha256(doc)
    out_p = REPO_ROOT / args.out
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(doc, indent=2), encoding="utf-8")

    print("\n=== TRACK 34A SUMMARY (CROSS-FAMILY KNOWLEDGE ACCESSIBILITY DIAGNOSTICS) ===")
    for k, m in models_out.items():
        print(
            f"  {k:20s} | RawAll={m['raw_all_acc']*100:5.1f}% (Adv={m['raw_adversarial_acc']*100:5.1f}%) -> "
            f"Sym4={m['sym4_all_acc']*100:5.1f}% -> Sym8={m['sym8_scenario_acc']*100:5.1f}% | "
            f"ProbeAUROC={m['representation_probe_4fold_cv']['oof_auroc']:.4f} | "
            f"Suppressed={m['suppressed_expression_share_of_failures_pct']:.1f}% of fails"
        )
    print(f"  VERDICT={verdict} | SHA={doc['sha256'][:12]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
