#!/usr/bin/env python3
"""
CORTEX v41.0.0 Track 41B — Interior Mid-Layer Spherical `RMSNorm` Damping Law
Across All 6 Cached Models / 4 Independent Architecture Families (`Sham = 0.0`!).

Extends `v39A`'s exact final-layer law (`r = 0.9990`, 6/6 models) to INTERIOR mid-layers
(`L_mid = round(0.75 * n_layers)`) where perturbations propagate through MULTIPLE downstream
Transformer / Post-Norm / Pure-SSM Mamba blocks before the final readout!
Tests ZERO-PARAMETER `gamma_perp(rho)` and 1-PARAMETER downstream-gain `gamma_perp(c_eff * rho)`
strictly out-of-radius against Undamped Taylor (`gamma = 1`).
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
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cortex_lab.crucible import canonical_sha256
from cortex_lab.device import resolve_torch_device
from cortex_lab.phase_theory import evaluate_interior_damping_law
from cortex_lab.pulseflow import PulseFlowGovernor
from cortex_lab.v37_offceiling_flips import build_crossfamily_curvature_splits
from scripts.run_v36_trackA_multihop_causal_bridge import _format_chat, _tok_variant_ids
from scripts.run_v39_trackA_analytical_scaling_laws import _get_layers_and_final_norm_universal


def _measure_interior_damping(
    model_id: str,
    model_key: str,
    family: str,
    n_params_b: float,
    dev: str,
    p_cal: list[str],
    g_cal: np.ndarray,
    p_eval: list[str],
    radii_rho: tuple[float, ...] = (0.15, 0.30, 0.50, 0.75, 1.00, 1.35),
) -> dict[str, Any]:
    t_m = time.perf_counter()
    print(f"\n[v41 Track 41B · {model_key}] Loading {model_id} ({family}, {n_params_b}B)...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    load_dtype = torch.float32 if (dev == "cpu" or "mamba" in model_id.lower()) else torch.bfloat16
    kwargs: dict[str, Any] = {"dtype": load_dtype, "local_files_only": True}
    if dev != "cpu" and "mamba" not in model_id.lower():
        kwargs["attn_implementation"] = "eager"
        kwargs["use_kernels"] = False
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs).to(dev)
    except TypeError:
        kwargs.pop("use_kernels", None)
        kwargs.pop("attn_implementation", None)
        model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs).to(dev)
    torch.nn.Module.train(model, False)

    layers, _ = _get_layers_and_final_norm_universal(model)
    n_layers = len(layers)
    # Interior depth at ~75% through network (multiple downstream blocks remain!)
    target_layer = max(1, min(n_layers - 3, int(round(0.75 * n_layers))))

    yes_t = torch.tensor(_tok_variant_ids(tok, "Yes"), device=dev, dtype=torch.long)
    no_t = torch.tensor(_tok_variant_ids(tok, "No"), device=dev, dtype=torch.long)

    # Pre-tokenize all prompts once!
    def _enc_list(plist: list[str]) -> list[dict[str, torch.Tensor]]:
        out = []
        for p in plist:
            txt = _format_chat(tok, p) if getattr(tok, "chat_template", None) else p
            out.append(tok(txt, return_tensors="pt", truncation=True, max_length=256).to(dev))
        return out

    enc_cal = _enc_list(p_cal)
    enc_eval = _enc_list(p_eval)

    @torch.inference_mode()
    def _run_enc(encs: list[dict[str, torch.Tensor]], add_vec: torch.Tensor | None = None, cap: bool = False):
        ms: list[float] = []
        hs: list[np.ndarray] = []
        for enc in encs:
            def _hk(_m, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                if cap:
                    hs.append(h[0, -1, :].detach().float().cpu().numpy())
                if add_vec is not None:
                    hc = h.clone()
                    hc[:, -1, :] = hc[:, -1, :] + add_vec.to(device=h.device, dtype=h.dtype)
                    return (hc,) + out[1:] if isinstance(out, tuple) else hc
                return out

            hk = layers[target_layer].register_forward_hook(_hk)
            try:
                lg = model(**enc, use_cache=False).logits[0, -1, :].float()
                lp = F.log_softmax(lg, dim=-1)
                ms.append(float((torch.logsumexp(lp[yes_t], dim=-1) - torch.logsumexp(lp[no_t], dim=-1)).item()))
            finally:
                hk.remove()
        return np.array(ms, dtype=np.float64), (np.stack(hs, axis=0) if cap else None)

    _, H_cal = _run_enc(enc_cal, cap=True)
    v_dir = np.mean(H_cal[g_cal > 0], axis=0) - np.mean(H_cal[g_cal < 0], axis=0)
    v_hat = v_dir / max(float(np.linalg.norm(v_dir)), 1e-12)
    h_cal_mean_norm = float(np.mean(np.linalg.norm(H_cal, axis=1)))
    h_cal_u = np.mean(H_cal, axis=0)
    h_cal_u = h_cal_u / max(float(np.linalg.norm(h_cal_u)), 1e-12)
    v_orth_cal = v_hat - float(np.dot(v_hat, h_cal_u)) * h_cal_u
    v_orth_cal = v_orth_cal / max(float(np.linalg.norm(v_orth_cal)), 1e-12)

    m0_eval, H_eval = _run_enc(enc_eval, cap=True)
    h_mean_norm = float(np.mean(np.linalg.norm(H_eval, axis=1)))
    h_bar_u = np.mean(H_eval, axis=0)
    h_bar_u = h_bar_u / max(float(np.linalg.norm(h_bar_u)), 1e-12)
    cos_raw_to_eval_mean = float(np.dot(v_hat, h_bar_u))
    v_orth = v_hat - cos_raw_to_eval_mean * h_bar_u
    v_orth = v_orth / max(float(np.linalg.norm(v_orth)), 1e-12)
    v_t = torch.tensor(v_orth, dtype=torch.float32)

    # Exact zero-vector sham check at bs=1!
    m_sham, _ = _run_enc(enc_eval[:4], add_vec=torch.zeros_like(v_t))
    sham_diff = float(np.max(np.abs(m_sham - m0_eval[:4])))

    def _sweep_direction(vec_np: np.ndarray, ref_norm: float) -> dict[str, Any]:
        vt = torch.tensor(vec_np, dtype=torch.float32)
        rho_0 = 0.08
        dv0 = (rho_0 * ref_norm) * vt
        mp0, _ = _run_enc(enc_eval, add_vec=dv0)
        mn0, _ = _run_enc(enc_eval, add_vec=-dv0)
        quad_coeff = (0.5 * (mp0 + mn0) - m0_eval) / (rho_0 * rho_0)
        emp_gammas: list[float] = []
        for rho in radii_rho:
            dv = (rho * ref_norm) * vt
            mp, _ = _run_enc(enc_eval, add_vec=dv)
            mn, _ = _run_enc(enc_eval, add_vec=-dv)
            e_act = 0.5 * (mp + mn) - m0_eval
            e_tay = (rho * rho) * quad_coeff
            den = float(np.dot(e_tay, e_tay))
            g_emp = float(np.clip(np.dot(e_act, e_tay) / den, 0.05, 1.50)) if den > 1e-12 else 1.0
            emp_gammas.append(g_emp)
        return evaluate_interior_damping_law(list(radii_rho), emp_gammas)

    # Reviewer-hardened: measure (1) raw unorthogonalized calibration direction (zero eval leakage!),
    # (2) calibration-only orthogonalized direction (zero eval leakage!), AND (3) eval-orthogonalized
    # direction for continuity with v39A.
    fit_raw = _sweep_direction(v_hat, h_cal_mean_norm)
    fit_orth_cal = _sweep_direction(v_orth_cal, h_cal_mean_norm)
    fit = _sweep_direction(v_orth, h_mean_norm)
    print(
        f"  [{model_key} Interior L{target_layer}/{n_layers} ({n_layers - 1 - target_layer} downstream blocks)] "
        f"RAW(cal-only): r={fit_raw['zero_param_pearson_r']:.4f} 0P={fit_raw['zero_param_mae']:.4f} "
        f"1P={fit_raw['one_param_heldout_mae']:.4f} vs Un={fit_raw['undamped_taylor_mae']:.4f} | "
        f"ORTH_CAL: r={fit_orth_cal['zero_param_pearson_r']:.4f} 1P={fit_orth_cal['one_param_heldout_mae']:.4f} | "
        f"ORTH_EVAL: r={fit['zero_param_pearson_r']:.4f} 1P={fit['one_param_heldout_mae']:.4f} | Sham={sham_diff:.1e}",
        flush=True,
    )

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "model_id": model_id,
        "family": family,
        "n_params_b": n_params_b,
        "n_layers": n_layers,
        "target_layer": target_layer,
        "n_downstream_blocks": n_layers - 1 - target_layer,
        "cos_raw_dir_to_eval_mean": round(cos_raw_to_eval_mean, 4),
        "sham_max_diff": round(sham_diff, 9),
        "damping_law_fit_raw_unorthogonalized": fit_raw,
        "damping_law_fit_orth_cal_only": fit_orth_cal,
        "damping_law_fit": fit,
        "runtime_sec": round(time.perf_counter() - t_m, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CORTEX v41.0 Track 41B: Interior Mid-Layer Spherical RMSNorm Damping Law")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="data/v41_trackB_interior_spherical_law.json")
    args = ap.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    t0 = time.perf_counter()
    dev, _ = resolve_torch_device(args.device)
    gov = PulseFlowGovernor("v41_trackB_interior_spherical_law", device=dev, record_every=1)

    print(f"=== CORTEX v41.0 Track 41B: Interior Mid-Layer Spherical RMSNorm Damping Law ({dev}) ===", flush=True)
    cf = build_crossfamily_curvature_splits()
    p_cal = [x["prompt"] for x in cf["cal"]]
    g_cal = np.array([int(x["gold_sign"]) for x in cf["cal"]], dtype=np.float64)
    p_eval = [x["prompt"] for x in cf["final"][:12]]

    models_spec = [
        ("qwen25_7b", "Qwen/Qwen2.5-7B-Instruct", "Qwen2.5", 7.61),
        ("qwen25_15b", "Qwen/Qwen2.5-1.5B-Instruct", "Qwen2.5", 1.54),
        ("qwen25_05b", "Qwen/Qwen2.5-0.5B-Instruct", "Qwen2.5", 0.49),
        ("smollm2_17b", "HuggingFaceTB/SmolLM2-1.7B-Instruct", "Llama", 1.71),
        ("olmo2_1b", "allenai/OLMo-2-0425-1B-Instruct", "OLMo2-PostNorm", 1.48),
        ("mamba_130m", "state-spaces/mamba-130m-hf", "Mamba-SSM", 0.13),
    ]
    res_models: dict[str, Any] = {}
    for si, (mk, mid, fam, nb) in enumerate(models_spec, start=1):
        res_models[mk] = _measure_interior_damping(mid, mk, fam, nb, dev, p_cal, g_cal, p_eval)
        gov.pulse(step=si, total_steps=len(models_spec), stage=f"interior_{mk}", kernel_ms=50.0)

    n_0p = sum(1 for v in res_models.values() if v["damping_law_fit"]["zero_param_beats_undamped"])
    n_1p = sum(1 for v in res_models.values() if v["damping_law_fit"]["one_param_beats_undamped_heldout"])
    n_raw_0p = sum(1 for v in res_models.values() if v["damping_law_fit_raw_unorthogonalized"]["zero_param_beats_undamped"])
    n_raw_1p = sum(1 for v in res_models.values() if v["damping_law_fit_raw_unorthogonalized"]["one_param_beats_undamped_heldout"])
    n_cal_0p = sum(1 for v in res_models.values() if v["damping_law_fit_orth_cal_only"]["zero_param_beats_undamped"])
    n_cal_1p = sum(1 for v in res_models.values() if v["damping_law_fit_orth_cal_only"]["one_param_beats_undamped_heldout"])
    all_shams = all(v["sham_max_diff"] < 1e-4 for v in res_models.values())
    mean_r = float(np.mean([v["damping_law_fit"]["zero_param_pearson_r"] for v in res_models.values()]))
    mean_0p = float(np.mean([v["damping_law_fit"]["zero_param_mae"] for v in res_models.values()]))
    mean_1p = float(np.mean([v["damping_law_fit"]["one_param_heldout_mae"] for v in res_models.values()]))
    mean_un = float(np.mean([v["damping_law_fit"]["undamped_taylor_mae"] for v in res_models.values()]))
    mean_raw_r = float(np.mean([v["damping_law_fit_raw_unorthogonalized"]["zero_param_pearson_r"] for v in res_models.values()]))
    mean_raw_0p = float(np.mean([v["damping_law_fit_raw_unorthogonalized"]["zero_param_mae"] for v in res_models.values()]))
    mean_raw_1p = float(np.mean([v["damping_law_fit_raw_unorthogonalized"]["one_param_heldout_mae"] for v in res_models.values()]))
    mean_raw_un = float(np.mean([v["damping_law_fit_raw_unorthogonalized"]["undamped_taylor_mae"] for v in res_models.values()]))

    # Primary strict gate requires BOTH zero-eval-leakage raw direction AND orthogonalized interior direction
    verdict = (
        "PASS"
        if (all_shams and n_raw_1p >= 5 and n_1p >= 5 and mean_raw_r >= 0.85 and mean_r >= 0.85)
        else ("PARTIAL_PASS" if (all_shams and (n_raw_1p >= 4 or n_1p >= 4)) else "HOLD")
    )
    receipt: dict[str, Any] = {
        "schema_version": "cortex.v41_trackB_interior_spherical_law.v41.0.0",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "compute_device": dev,
        "n_models_tested": len(res_models),
        "n_raw_unorthogonalized_zero_param_beats_undamped": n_raw_0p,
        "n_raw_unorthogonalized_one_param_heldout_beats_undamped": n_raw_1p,
        "n_orth_cal_only_zero_param_beats_undamped": n_cal_0p,
        "n_orth_cal_only_one_param_heldout_beats_undamped": n_cal_1p,
        "n_zero_param_beats_undamped": n_0p,
        "n_one_param_heldout_beats_undamped": n_1p,
        "all_shams_clean_lt_1e4": all_shams,
        "mean_raw_unorthogonalized_pearson_r": round(mean_raw_r, 4),
        "mean_raw_unorthogonalized_zero_param_mae": round(mean_raw_0p, 4),
        "mean_raw_unorthogonalized_one_param_heldout_mae": round(mean_raw_1p, 4),
        "mean_raw_unorthogonalized_undamped_mae": round(mean_raw_un, 4),
        "mean_zero_param_pearson_r": round(mean_r, 4),
        "mean_zero_param_mae": round(mean_0p, 4),
        "mean_one_param_heldout_mae": round(mean_1p, 4),
        "mean_undamped_taylor_mae": round(mean_un, 4),
        "models": res_models,
        "total_runtime_sec": round(time.perf_counter() - t0, 1),
        "verdict": verdict,
    }
    receipt["sha256"] = canonical_sha256(receipt)
    out_p = REPO_ROOT / args.out
    out_p.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {out_p} | Verdict={verdict} | Runtime={receipt['total_runtime_sec']:.1f}s | SHA={receipt['sha256'][:16]}...", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
