#!/usr/bin/env python3
"""
CORTEX v27.0.0 — Track 27C: Exact Polarity Phase-Flip & Emergence Scale Ladder (`0.13B -> 7.61B`)
==================================================================================================
100% locally cached offline scan across **8 real pretrained models spanning 5 architecture
families** (`Mamba Pure-SSM`, `GPT-NeoX Pythia`, `Qwen2`, `OLMo-2 Post-RMSNorm`, `Llama SmolLM2`)
from `130M` to `7.61B` parameters across exact relative depths (`25%, 50%, 67%, 85%`):

Measures at every `(model, depth)`:
  1. `cos(t_aff, t_neg)` — exact polarity inversion angle across scale & depth!
  2. `PR` raw & Z-scored vs matched MP null + `RMS` & `Domain Fisher SNR` (NeurIPS NC Erasure Audit!)
  3. `3x3` Domain Organ Grassmann Orthogonality (Verbal vs Math vs Code)
  4. Zero-shot `Math -> Code` & `t_G -> Code` cross-domain validity emergence!
  5. Exact empirical scaling correlation `r(log10(N_params), peak cos(Aff, Neg))` & `r(log10(N_params), peak t_G->Code)`!

Output:
  - data/v27_trackC_polarity_scale_ladder.json (SHA-256 sealed receipt)
"""

from __future__ import annotations

import argparse
import gc
import json
import math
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

from cortex_lab.crucible import canonical_sha256
from cortex_lab.device import resolve_torch_device
from cortex_lab.pretrain_telemetry import ridge_direction_np, subspace_orthogonality_pct
from cortex_lab.pulseflow import PulseFlowGovernor
from cortex_lab.spectral import audit_collapse_vs_erasure
from cortex_lab.verifier import fit_truth_polarity_2d
from scripts.run_adversarial_shift_verifier_v25 import CAL_POLARITY_FACTS, EVAL_POLARITY_FACTS
from scripts.run_l27_neuron_surgery_and_l19_gate_v20 import _load_gsm8k_step_pairs
from scripts.run_tridomain_code_and_35b_channels_v21 import _load_verified_humaneval_bug_pairs


def _get_block_list(model):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "layers"):
        return model.gpt_neox.layers
    if hasattr(model, "backbone") and hasattr(model.backbone, "layers"):
        return model.backbone.layers
    raise RuntimeError(f"Unsupported architecture block container: {type(model)}")


@torch.inference_mode()
def _extract_multi_depth(model, tok, texts: list[str], layer_indices: list[int], dev: str, max_len: int = 160) -> dict[int, np.ndarray]:
    blocks = _get_block_list(model)
    buf: dict[int, list[torch.Tensor]] = {li: [] for li in layer_indices}
    handles = []
    for li in layer_indices:
        def _mk(k: int):
            def _h(_m, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                buf[k].append(h[0, -1, :].detach().float().cpu())
            return _h
        handles.append(blocks[li].register_forward_hook(_mk(li)))
    try:
        for txt in texts:
            ids = tok(txt, return_tensors="pt", truncation=True, max_length=max_len)["input_ids"].to(dev)
            model(input_ids=ids, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return {li: torch.stack(buf[li], dim=0).numpy() for li in layer_indices}


def _pearson_r(x: list[float], y: list[float]) -> float:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if xa.size < 3 or xa.std() < 1e-12 or ya.std() < 1e-12:
        return 0.0
    return round(float(np.corrcoef(xa, ya)[0, 1]), 4)


def main() -> None:
    parser = argparse.ArgumentParser(description="CORTEX v27.0 Track 27C — Multi-Family Polarity Phase-Flip Scale Ladder")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    t0 = time.perf_counter()
    dev, caps = resolve_torch_device(args.device)
    dtype = torch.bfloat16 if dev != "cpu" else torch.float32

    # 8 locally cached real models across 5 distinct architectures (0.13B -> 7.61B)!
    model_ladder = [
        ("mamba_130m", "state-spaces/mamba-130m-hf", "Pure-SSM (0 Attn)", 0.13, None),
        ("pythia_160m", "EleutherAI/pythia-160m", "GPT-NeoX Base", 0.16, "step143000"),
        ("pythia_410m", "EleutherAI/pythia-410m", "GPT-NeoX Base", 0.41, "step143000"),
        ("qwen25_05b", "Qwen/Qwen2.5-0.5B-Instruct", "Qwen2 Pre-Norm", 0.49, None),
        ("olmo2_1b", "allenai/OLMo-2-0425-1B-Instruct", "OLMo-2 Post-Norm", 1.48, None),
        ("qwen25_15b", "Qwen/Qwen2.5-1.5B-Instruct", "Qwen2 Pre-Norm", 1.54, None),
        ("smollm2_17b", "HuggingFaceTB/SmolLM2-1.7B-Instruct", "Llama Pre-Norm", 1.71, None),
        ("qwen25_7b", "Qwen/Qwen2.5-7B-Instruct", "Qwen2 Pre-Norm", 7.61, None),
    ]

    print("=" * 104)
    print("CORTEX v27.0.0 — TRACK 27C: 8-MODEL, 5-FAMILY POLARITY PHASE-FLIP SCALE LADDER (0.13B -> 7.61B)")
    print(f"Compute: {dev} ({caps.get('device_name')}) | Offline Cached Models={len(model_ladder)}")
    print("=" * 104, flush=True)

    gov = PulseFlowGovernor("v27_trackC_scale_ladder", device=dev, record_every=2)
    gov.preflight(required_ram_gb=20.0, strict_canary=False)

    all_facts = list(CAL_POLARITY_FACTS) + list(EVAL_POLARITY_FACTS)  # 30 paired facts
    aff_T = [f"Question: Is this true?\nAnswer: {aT}" for aT, _, _, _ in all_facts]
    aff_F = [f"Question: Is this true?\nAnswer: {aF}" for _, aF, _, _ in all_facts]
    neg_T = [f"Question: Is this true?\nAnswer: {nT}" for _, _, nT, _ in all_facts]
    neg_F = [f"Question: Is this true?\nAnswer: {nF}" for _, _, _, nF in all_facts]
    gsm_30 = _load_gsm8k_step_pairs(n_items=30, seed=202620)
    code_30 = _load_verified_humaneval_bug_pairs(n_items=30, max_total_chars=640)
    math_pos = [f"Problem: {it['q']}\nStep: {it['chosen']}" for it in gsm_30]
    math_neg = [f"Problem: {it['q']}\nStep: {it['rejected']}" for it in gsm_30]
    code_pos = [f"{it['q']}\n{it['chosen']}" for it in code_30]
    code_neg = [f"{it['q']}\n{it['rejected']}" for it in code_30]

    all_txts = aff_T + aff_F + neg_T + neg_F + math_pos + math_neg + code_pos + code_neg
    n_f, n_m, n_c = len(all_facts), len(gsm_30), len(code_30)
    dom_labels = np.array([0] * (2 * n_f) + [1] * (2 * n_m) + [2] * (2 * n_c), dtype=np.int64)

    rows_summary: list[dict[str, Any]] = []
    by_model: dict[str, Any] = {}

    for m_idx, (mkey, mid, fam, params_b, rev) in enumerate(model_ladder):
        tm = time.perf_counter()
        load_kw: dict[str, Any] = {"dtype": dtype, "local_files_only": True, "use_kernels": False}
        tok_kw: dict[str, Any] = {"local_files_only": True}
        if rev:
            load_kw["revision"] = rev
        try:
            tok = AutoTokenizer.from_pretrained(mid, **tok_kw)
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            model = AutoModelForCausalLM.from_pretrained(mid, **load_kw).to(dev)
            torch.nn.Module.train(model, False)
        except Exception as exc:
            print(f"  [SKIP {mkey}: {exc}]", flush=True)
            continue

        blocks = _get_block_list(model)
        n_layers = len(blocks)
        depth_fracs = [0.25, 0.50, 0.67, 0.85]
        layer_ids = sorted(set(min(n_layers - 1, max(0, int(round(f * (n_layers - 1))))) for f in depth_fracs))
        H_map = _extract_multi_depth(model, tok, all_txts, layer_ids, dev)

        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        depth_rows = []
        for li in layer_ids:
            H = H_map[li]
            i0 = 0
            H_aT = H[i0 : i0 + n_f]; i0 += n_f
            H_aF = H[i0 : i0 + n_f]; i0 += n_f
            H_nT = H[i0 : i0 + n_f]; i0 += n_f
            H_nF = H[i0 : i0 + n_f]; i0 += n_f
            H_mP = H[i0 : i0 + n_m]; i0 += n_m
            H_mN = H[i0 : i0 + n_m]; i0 += n_m
            H_cP = H[i0 : i0 + n_c]; i0 += n_c
            H_cN = H[i0 : i0 + n_c]

            H_verb = np.vstack([H_aT, H_nT])
            H_math = np.vstack([H_mP, H_mN])
            H_code = np.vstack([H_cP, H_cN])
            o_mean = round((
                subspace_orthogonality_pct(H_verb, H_math, rank=10)
                + subspace_orthogonality_pct(H_verb, H_code, rank=10)
                + subspace_orthogonality_pct(H_math, H_code, rank=10)
            ) / 3.0, 2)

            nc_audit = audit_collapse_vs_erasure(np.vstack([H_verb, H_math, H_code]), dom_labels)
            pol = fit_truth_polarity_2d(H_aT, H_aF, H_nT, H_nF)
            w_m = ridge_direction_np(np.vstack([H_mP, H_mN]), np.concatenate([np.ones(n_m), np.zeros(n_m)]))
            zs_m_to_c = round(float(np.mean((H_cP @ w_m) > (H_cN @ w_m))), 4)
            zs_tG_to_c = round(float(np.mean(((H_cP - pol["mu"]) @ pol["t_G_unit"]) > ((H_cN - pol["mu"]) @ pol["t_G_unit"]))), 4)
            zs_tG_to_m = round(float(np.mean(((H_mP - pol["mu"]) @ pol["t_G_unit"]) > ((H_mN - pol["mu"]) @ pol["t_G_unit"]))), 4)

            depth_rows.append(
                {
                    "layer": li,
                    "depth_pct": round(100.0 * li / max(n_layers - 1, 1), 1),
                    "cos_aff_vs_neg": pol["cos_aff_vs_neg"],
                    "organ_orth_pct": o_mean,
                    "real_pr": nc_audit["real_pr"],
                    "conc_raw_x": nc_audit["conc_raw_x"],
                    "repr_rms_norm": nc_audit["repr_rms_norm"],
                    "fisher_snr": nc_audit["fisher_snr"],
                    "nc_regime": nc_audit["regime"],
                    "zs_math_to_code": zs_m_to_c,
                    "zs_tG_to_code": zs_tG_to_c,
                    "zs_tG_to_math": zs_tG_to_m,
                }
            )

        best_cos = max(depth_rows, key=lambda r: r["cos_aff_vs_neg"])
        best_tGc = max(depth_rows, key=lambda r: r["zs_tG_to_code"])
        best_mc = max(depth_rows, key=lambda r: r["zs_math_to_code"])
        by_model[mkey] = {
            "model_id": mid,
            "family": fam,
            "params_billions": params_b,
            "n_layers": n_layers,
            "elapsed_sec": round(time.perf_counter() - tm, 1),
            "depths": depth_rows,
            "peak_cos_aff_vs_neg": best_cos["cos_aff_vs_neg"],
            "peak_cos_depth_pct": best_cos["depth_pct"],
            "peak_tG_to_code": best_tGc["zs_tG_to_code"],
            "peak_math_to_code": best_mc["zs_math_to_code"],
            "all_depths_signal_retained": bool(all(r["nc_regime"] == "FUNCTIONAL_THIN_SHELL" for r in depth_rows)),
        }
        rows_summary.append(
            {
                "key": mkey,
                "family": fam,
                "params_b": params_b,
                "log10_params_b": round(math.log10(params_b), 4),
                "peak_cos": best_cos["cos_aff_vs_neg"],
                "peak_cos_depth_pct": best_cos["depth_pct"],
                "peak_tG_to_code": best_tGc["zs_tG_to_code"],
                "peak_math_to_code": best_mc["zs_math_to_code"],
                "mean_organ_pct": round(float(np.mean([r["organ_orth_pct"] for r in depth_rows])), 2),
                "all_functional_thin_shell": by_model[mkey]["all_depths_signal_retained"],
            }
        )
        print(
            f"  [{mkey:12s} | {params_b:4.2f}B ({fam:16s})] Peak cos(Aff,Neg)={best_cos['cos_aff_vs_neg']:+.3f} (@{best_cos['depth_pct']:4.1f}%) | "
            f"tG->Code={best_tGc['zs_tG_to_code']*100:5.1f}% | M->Code={best_mc['zs_math_to_code']*100:5.1f}% | "
            f"Organs={rows_summary[-1]['mean_organ_pct']:5.1f}% | NC_OK={by_model[mkey]['all_depths_signal_retained']}",
            flush=True,
        )
        gov.pulse(step=m_idx + 1, total_steps=len(model_ladder), stage=mkey, kernel_ms=30.0)

    r_scale_cos = _pearson_r([r["log10_params_b"] for r in rows_summary], [r["peak_cos"] for r in rows_summary])
    r_scale_tGc = _pearson_r([r["log10_params_b"] for r in rows_summary], [r["peak_tG_to_code"] for r in rows_summary])
    r_scale_mc = _pearson_r([r["log10_params_b"] for r in rows_summary], [r["peak_math_to_code"] for r in rows_summary])

    # Identify crossing scale where polarity cos crosses > -0.2 / > 0.0 and t_G -> Code >= 75%
    crossed_models = [r["key"] for r in rows_summary if r["peak_cos"] > 0.0]
    verdict = "PASS" if (r_scale_cos >= 0.70 and r_scale_tGc >= 0.70 and len(crossed_models) >= 1) else "HOLD"

    doc: dict[str, Any] = {
        "schema_version": "cortex.v27_trackC_polarity_scale_ladder.v27.0.0",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "compute_device": dev,
        "total_runtime_sec": round(time.perf_counter() - t0, 1),
        "n_models_scanned": len(rows_summary),
        "summary_ladder": rows_summary,
        "by_model": by_model,
        "scaling_correlations": {
            "r_log_params_vs_peak_cos_aff_neg": r_scale_cos,
            "r_log_params_vs_peak_tG_to_code": r_scale_tGc,
            "r_log_params_vs_peak_math_to_code": r_scale_mc,
            "positive_polarity_flip_models": crossed_models,
        },
        "verdict": verdict,
    }
    doc["sha256"] = canonical_sha256(doc)
    out_path = REPO_ROOT / "data" / "v27_trackC_polarity_scale_ladder.json"
    out_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    gov.finish(verdict=verdict, summary=doc["scaling_correlations"])

    print("\n" + "=" * 104)
    print(f"v27 TRACK 27C COMPLETE in {doc['total_runtime_sec']}s | VERDICT={verdict} | r(scale,cos)={r_scale_cos:+.4f}, r(scale,tG->Code)={r_scale_tGc:+.4f} | SHA-256: {doc['sha256'][:16]}...")
    print("=" * 104, flush=True)


if __name__ == "__main__":
    main()
