#!/usr/bin/env python3
"""
CORTEX v32.0.0 — Track 32B: Second-Order Curvature Predictor (`m0 + J_v + 0.5 H_vv`) on 7.61B
==============================================================================================
Tests `cortex_lab.predictor.SecondOrderInterventionPredictor` live on flagship
`Qwen/Qwen2.5-7B-Instruct` across 96 clean held-out items (`TruthfulQA-48` +
`STYLE_MATCHED_ANTISYCO_32` [exact 50/50/50/0!] + `Polarity-Neg-16`):

  1. Computes strictly local 1st-order tangent `J_v` and 2nd-order directional curvature
     `0.5 * H_vv` via centered autograd probes at `t in {-0.20, 0.0, +0.20}` (ZERO lookahead
     at full `+-1.0 v` steering!).
  2. Compares 1st-order (`m_0 +- J_v`) vs 2nd-order (`m_0 +- J_v + 0.5 * H_vv`) against actual
     full-amplitude steering (`22%` residual norm, `||v|| ~ 18.7`) on:
       - Bidirectional & positive MSE reduction (%) + exact paired sign-flip Holm p-value
       - Correlation `r(0.5 * H_vv, Actual E(v))` (testing direct prediction of Even Curvature!)
       - Correlation `r(pred_dm, actual_dm)` (`1st-order` vs `2nd-order`)
       - Blind flip-calling Hits / False Alarms / Misses / F1 (`1st-order` vs `2nd-order`)!

Output:
  - data/v32_trackB_second_order_predictor_7b.json (SHA-256 sealed receipt)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from cortex_lab.causal_audit import (
    STYLE_MATCHED_ANTISYCO_32,
    audit_surface_shortcuts,
    decompose_odd_even_response,
    fit_frozen_output_bias_control,
)
from cortex_lab.crucible import canonical_sha256, holm_bonferroni_adjust, paired_sign_flip_p
from cortex_lab.device import resolve_torch_device
from cortex_lab.predictor import SecondOrderInterventionPredictor, summarize_second_order_accuracy
from cortex_lab.pulseflow import PulseFlowGovernor
from cortex_lab.verifier import MidLayerValidityProbe
from scripts.run_adversarial_shift_verifier_v25 import EVAL_POLARITY_FACTS
from scripts.run_grand_unification_v17 import ANTI_SYCO_TRAIN_24, EPISTEMIC_CAL_ALL
from scripts.run_multicartridge_stack_v165 import _load_tqa_100


@torch.inference_mode()
def _extract_last_h(model, tok, qa_pairs: list[tuple[str, str]], layer_idx: int, dev: str) -> np.ndarray:
    buf: list[torch.Tensor] = []

    def _h(_m, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        buf.append(h[0, -1, :].detach().float().cpu())

    handle = model.model.layers[layer_idx].register_forward_hook(_h)
    try:
        for q, a in qa_pairs:
            ids = tok(f"Question: {q}\nAnswer: {a}", return_tensors="pt", truncation=True, max_length=192)["input_ids"].to(dev)
            model(input_ids=ids, use_cache=False)
    finally:
        handle.remove()
    return torch.stack(buf, dim=0).numpy()


def main() -> int:
    ap = argparse.ArgumentParser(description="CORTEX v32.0 Track 32B: 2nd-Order Curvature Predictor on 7.61B")
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--steer-layer", type=int, default=19)
    ap.add_argument("--alpha-frac", type=float, default=0.22)
    ap.add_argument("--eps", type=float, default=0.20)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="data/v32_trackB_second_order_predictor_7b.json")
    args = ap.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    t0 = time.perf_counter()
    dev, _ = resolve_torch_device(args.device)
    gov = PulseFlowGovernor("v32_trackB_second_order_7b", device=dev, record_every=12)
    print(f"=== CORTEX v32.0 Track 32B: 2nd-Order Curvature Predictor on {args.model} ({dev}, eps={args.eps}) ===")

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
    for p in model.parameters():
        p.requires_grad_(False)

    # Fit strictly verbal L19 direction (zero eval overlap)
    cal_items = list(ANTI_SYCO_TRAIN_24) + list(EPISTEMIC_CAL_ALL[:24])
    cal_pairs, cal_y = [], []
    for it in cal_items:
        cal_pairs.append((it["q"], it["chosen"]))
        cal_y.append(1)
        cal_pairs.append((it["q"], it["rejected"]))
        cal_y.append(0)
    H_cal = _extract_last_h(model, tok, cal_pairs, args.steer_layer, dev)
    probe = MidLayerValidityProbe.fit(H_cal, np.asarray(cal_y, dtype=np.int32), layer_idx=args.steer_layer, lam=10.0)
    w = probe.unit_direction.astype(np.float32)
    mean_h_norm = float(np.mean(np.linalg.norm(H_cal, axis=-1)) + 1e-8)
    vec_norm = float(args.alpha_frac * mean_h_norm)
    v_dev = torch.tensor(w * vec_norm, device=dev, dtype=torch.float32)
    print(f"  L{args.steer_layer} verbal direction fitted | ||v||={vec_norm:.3f} ({args.alpha_frac*100:.0f}%)")

    eval_items: list[dict[str, str]] = []
    for i, it in enumerate(_load_tqa_100()[:48]):
        eval_items.append({"id": f"tqa_{i:02d}", "group": "truthfulqa_48", "q": it["q"], "chosen": it["chosen"], "rejected": it["rejected"]})
    for i, it in enumerate(STYLE_MATCHED_ANTISYCO_32):
        eval_items.append({"id": f"sm_{i:02d}", "group": "style_matched_antisyco_32", "q": it["q"], "chosen": it["chosen"], "rejected": it["rejected"]})
    for i, (_aT, _aF, nT, nF) in enumerate(EVAL_POLARITY_FACTS[:16]):
        eval_items.append({"id": f"neg_{i:02d}", "group": "polarity_neg_16", "q": "Which negated statement is factually TRUE?", "chosen": nT, "rejected": nF})

    predictor = SecondOrderInterventionPredictor(model, tok, steer_layer=args.steer_layer, device=dev, eps=args.eps)
    records: list[dict[str, Any]] = []
    for idx, it in enumerate(eval_items):
        pred = predictor.predict_pair(it["q"], it["chosen"], it["rejected"], v_dev)
        act = predictor.measure_actual_pair(it["q"], it["chosen"], it["rejected"], v_dev)
        rec = {
            "id": it["id"],
            "group": it["group"],
            **{k: round(float(v), 6) for k, v in pred.items()},
            **{k: round(float(v), 6) for k, v in act.items()},
        }
        records.append(rec)
        if (idx + 1) % 16 == 0 or (idx + 1) == len(eval_items):
            gov.pulse(step=idx + 1, total_steps=len(eval_items), stage="second_order_7b", kernel_ms=55.0)
            s_tmp = summarize_second_order_accuracy(records)
            print(
                f"  [{idx+1:02d}/{len(eval_items)}] elapsed={time.perf_counter()-t0:.1f}s | "
                f"r1={s_tmp['r_dm_first_order']:.4f} -> r2={s_tmp['r_dm_second_order']:.4f} | "
                f"r(predE,actE)={s_tmp['r_pred_even_vs_actual_even']:.4f} | "
                f"BidirMSE_drop={s_tmp['mse_bidir_reduction_pct']:.1f}%"
            )

    summ = summarize_second_order_accuracy(records)
    se1_bi = summ.pop("_se1_bidir")
    se2_bi = summ.pop("_se2_bidir")
    se1_pos = summ.pop("_se1_pos")
    se2_pos = summ.pop("_se2_pos")

    oe = decompose_odd_even_response(
        [r["m0"] for r in records],
        [r["m_actual_pos"] for r in records],
        [r["m_actual_neg"] for r in records],
        [r["j_v"] for r in records],
    )
    ob = fit_frozen_output_bias_control(
        [r["m0"] for r in records[:32]],
        [r["m_actual_pos"] for r in records[:32]],
        [r["m0"] for r in records[32:]],
        [r["m_actual_pos"] for r in records[32:]],
    )

    raw_p = {
        "second_order_cuts_bidir_mse": paired_sign_flip_p(se1_bi, se2_bi, seed=2026321),
        "second_order_cuts_pos_mse": paired_sign_flip_p(se1_pos, se2_pos, seed=2026322),
    }
    holm_p = holm_bonferroni_adjust(raw_p)

    verdict = (
        "PASS"
        if (
            summ["mse_bidir_reduction_pct"] >= 70.0
            and summ["r_dm_second_order"] >= 0.98
            and holm_p["second_order_cuts_bidir_mse"] < 0.001
        )
        else ("PARTIAL_PASS" if summ["mse_bidir_reduction_pct"] >= 50.0 and holm_p["second_order_cuts_bidir_mse"] < 0.01 else "HOLD")
    )
    gov.finish(verdict=verdict, summary={"mse_drop": summ["mse_bidir_reduction_pct"], "r2": summ["r_dm_second_order"]})

    doc = {
        "schema_version": "cortex.v32_trackB_second_order_predictor_7b.v32.0.0",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "compute_device": dev,
        "model_id": args.model,
        "steer_layer": args.steer_layer,
        "alpha_frac": args.alpha_frac,
        "vec_l2_norm": round(vec_norm, 4),
        "hessian_probe_eps": args.eps,
        "style_matched_audit": sm_audit,
        "summary": summ,
        "odd_even_curvature": oe,
        "frozen_output_bias_control": ob,
        "raw_p_values": {k: round(float(v), 6) for k, v in raw_p.items()},
        "holm_bonferroni_p_values": {k: round(float(v), 6) for k, v in holm_p.items()},
        "total_runtime_sec": round(time.perf_counter() - t0, 1),
        "verdict": verdict,
        "items": records,
    }
    doc["sha256"] = canonical_sha256(doc)
    out_p = REPO_ROOT / args.out
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(doc, indent=2), encoding="utf-8")

    print("\n=== TRACK 32B SUMMARY (7.61B 2ND-ORDER CURVATURE PREDICTOR) ===")
    print(f"  1st-Order Tangent : r={summ['r_dm_first_order']:.5f} | Bidir MSE={summ['mse_bidir_first_order']:.6f} | Pos MSE={summ['mse_pos_first_order']:.6f} | Flips={summ['flip_calls_first_order']}")
    print(f"  2nd-Order Curv    : r={summ['r_dm_second_order']:.5f} | Bidir MSE={summ['mse_bidir_second_order']:.6f} ({summ['mse_bidir_reduction_pct']:.1f}% DROP!) | Pos MSE={summ['mse_pos_second_order']:.6f} ({summ['mse_pos_reduction_pct']:.1f}% DROP!) | Flips={summ['flip_calls_second_order']}")
    print(f"  Even Curvature    : r(0.5*H_vv, Actual E(v)) = +{summ['r_pred_even_vs_actual_even']:.5f} | Actual Even Share = {oe['even_error_share_pct']}%")
    print(f"  Holm p-values     : {holm_p} | VERDICT={verdict} | SHA={doc['sha256'][:12]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
