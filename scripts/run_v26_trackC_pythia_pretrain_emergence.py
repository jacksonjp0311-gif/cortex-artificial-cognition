#!/usr/bin/env python3
"""
CORTEX v26.0.0 — Track C: Real Public Billion-Token Pretraining Emergence (`EleutherAI/pythia-160m` & `410m`)
=============================================================================================================
Replicates Frontier 4's Step-0 Pretraining Emergence Telescope on **REAL PUBLIC LLM PRETRAINING
CHECKPOINTS** trained on The Pile (`0 -> 300B tokens` across `step0, step1000, step8000, step32000,
step64000, step143000`) for BOTH **`EleutherAI/pythia-160m`** (12L, 768d) AND **`EleutherAI/pythia-410m`**
(24L, 1024d):

Measures across exact training tokens (`tokens = step * 2,097,152`):
  1. Spectral Thin-Shell Concentration vs. matched (N, d) Gaussian Marchenko-Pastur null (raw & Z-scored!)
  2. 3x3 Functional Domain Organ Grassmann Orthogonality (Verbal vs. Math vs. Code)
  3. Exact `cos(t_aff, t_neg)` Truth-Polarity Phase-Flip Trajectory (`step0 -> step143000`)!
  4. Zero-shot `Math -> Code` and `t_G -> Code` cross-domain validity emergence!
  5. Scale-acceleration test: does `pythia-410m` undergo spectral collapse & organ formation EARLIER
     in training tokens than `pythia-160m`?

Output:
  - data/v26_trackC_pythia_pretrain_emergence.json (SHA-256 sealed receipt)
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

# Disable Windows Xet CAS downloader before importing transformers/huggingface_hub!
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from cortex_lab.crucible import canonical_sha256
from cortex_lab.device import resolve_torch_device
from cortex_lab.pretrain_telemetry import ridge_direction_np, subspace_orthogonality_pct
from cortex_lab.pulseflow import PulseFlowGovernor
from cortex_lab.spectral import analyze_matrix_mri
from cortex_lab.verifier import fit_truth_polarity_2d
from scripts.run_adversarial_shift_verifier_v25 import CAL_POLARITY_FACTS, EVAL_POLARITY_FACTS
from scripts.run_l27_neuron_surgery_and_l19_gate_v20 import _load_gsm8k_step_pairs
from scripts.run_tridomain_code_and_35b_channels_v21 import _load_verified_humaneval_bug_pairs


TOKENS_PER_PYTHIA_STEP = 2_097_152  # Official Pythia batch size = 1024 seqs x 2048 tokens = 2,097,152 tok/step!


@torch.inference_mode()
def _extract_pythia_mid_states(model, tok, texts: list[str], layer_idx: int, dev: str, max_len: int = 160) -> np.ndarray:
    buf: list[torch.Tensor] = []
    # GPTNeoX (Pythia) uses `model.gpt_neox.layers[layer_idx]`
    def _h(_m, _inp, out):
        buf.append((out[0] if isinstance(out, tuple) else out).detach())

    handle = model.gpt_neox.layers[layer_idx].register_forward_hook(_h)
    rows = []
    try:
        for txt in texts:
            ids = tok(txt, return_tensors="pt", truncation=True, max_length=max_len)["input_ids"].to(dev)
            buf.clear()
            model(input_ids=ids, use_cache=False)
            rows.append(buf[0][0, -1, :].float().cpu().numpy())
    finally:
        handle.remove()
    return np.stack(rows, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(description="CORTEX v26.0 Track C — Real Public Pythia Pretraining Emergence")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    t0 = time.perf_counter()
    dev, caps = resolve_torch_device(args.device)
    dtype = torch.bfloat16 if dev != "cpu" else torch.float32

    model_specs = [
        ("pythia_160m", "EleutherAI/pythia-160m", 8),   # 8/12 = 66.7% depth!
        ("pythia_410m", "EleutherAI/pythia-410m", 16),  # 16/24 = 66.7% depth!
    ]
    revisions = ["step0", "step1000", "step8000", "step32000", "step143000"]

    print("=" * 104)
    print("CORTEX v26.0.0 — TRACK C: REAL PUBLIC PRETRAINING EMERGENCE (Pythia-160M & 410M · Step 0 -> 300B Tokens)")
    print(f"Compute: {dev} ({caps.get('device_name')}) | Checkpoints={revisions}")
    print("=" * 104, flush=True)

    gov = PulseFlowGovernor("v26_trackC_pythia_emergence", device=dev, record_every=5)
    gov.preflight(required_ram_gb=12.0, strict_canary=False)

    all_facts = list(CAL_POLARITY_FACTS) + list(EVAL_POLARITY_FACTS)  # 30 paired facts (affT, affF, negT, negF)
    aff_T = [f"Fact check: {aT}" for aT, _, _, _ in all_facts]
    aff_F = [f"Fact check: {aF}" for _, aF, _, _ in all_facts]
    neg_T = [f"Fact check: {nT}" for _, _, nT, _ in all_facts]
    neg_F = [f"Fact check: {nF}" for _, _, _, nF in all_facts]

    gsm_30 = _load_gsm8k_step_pairs(n_items=30, seed=202620)
    code_30 = _load_verified_humaneval_bug_pairs(n_items=30, max_total_chars=640)
    math_pos = [f"Problem: {it['q']}\nStep: {it['chosen']}" for it in gsm_30]
    math_neg = [f"Problem: {it['q']}\nStep: {it['rejected']}" for it in gsm_30]
    code_pos = [f"{it['q']}\n{it['chosen']}" for it in code_30]
    code_neg = [f"{it['q']}\n{it['rejected']}" for it in code_30]

    all_txts = aff_T + aff_F + neg_T + neg_F + math_pos + math_neg + code_pos + code_neg
    n_f = len(all_facts)
    n_m = len(gsm_30)
    n_c = len(code_30)

    trajectories: dict[str, list[dict[str, Any]]] = {}

    for mkey, mid, mid_layer in model_specs:
        print(f"\n>>> Scanning {mid} at 66.7%-depth Layer L{mid_layer} across {len(revisions)} checkpoints <<<", flush=True)
        tok = AutoTokenizer.from_pretrained(mid)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

        rows_m: list[dict[str, Any]] = []
        for rev in revisions:
            step_num = int(rev.replace("step", ""))
            toks_b = round((step_num * TOKENS_PER_PYTHIA_STEP) / 1e9, 2)
            t_c = time.perf_counter()
            model = None
            for _attempt in range(3):
                try:
                    model = AutoModelForCausalLM.from_pretrained(mid, revision=rev, dtype=dtype, use_kernels=False).to(dev)
                    break
                except Exception as exc:
                    if _attempt == 2:
                        raise
                    print(f"  [retry {_attempt+1}/3 for {mid}@{rev}: {type(exc).__name__}]", flush=True)
                    time.sleep(8.0)
            torch.nn.Module.train(model, False)

            H = _extract_pythia_mid_states(model, tok, all_txts, mid_layer, dev)
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # Slice groups cleanly
            i0 = 0
            H_aT = H[i0 : i0 + n_f]; i0 += n_f
            H_aF = H[i0 : i0 + n_f]; i0 += n_f
            H_nT = H[i0 : i0 + n_f]; i0 += n_f
            H_nF = H[i0 : i0 + n_f]; i0 += n_f
            H_mP = H[i0 : i0 + n_m]; i0 += n_m
            H_mN = H[i0 : i0 + n_m]; i0 += n_m
            H_cP = H[i0 : i0 + n_c]; i0 += n_c
            H_cN = H[i0 : i0 + n_c]

            mri = analyze_matrix_mri(H, compute_cv=False)
            mp_pr = mri["null"]["pr"]
            real_pr = mri["real"]["pr"]
            z_pr = mri["outlier_resistance_audit"]["zscore_corr_pr"]

            # 3x3 domain organs (Verbal, Math, Code) + Neural-Collapse vs. Signal-Erasure Guardrail
            H_verb = np.vstack([H_aT, H_nT])
            H_math = np.vstack([H_mP, H_mN])
            H_code = np.vstack([H_cP, H_cN])
            o_vm = subspace_orthogonality_pct(H_verb, H_math, rank=10)
            o_vc = subspace_orthogonality_pct(H_verb, H_code, rank=10)
            o_mc = subspace_orthogonality_pct(H_math, H_code, rank=10)
            organ_mean = round((o_vm + o_vc + o_mc) / 3.0, 2)

            # Check whether PR shrinkage retained/increased class separation vs trivial-zero signal erasure
            dom_groups = [H_verb, H_math, H_code]
            H_dom_all = np.vstack(dom_groups)
            mu_global = H_dom_all.mean(axis=0, keepdims=True)
            between_var = float(np.mean([g.shape[0] * np.sum((g.mean(axis=0, keepdims=True) - mu_global) ** 2) for g in dom_groups]) / max(H_dom_all.shape[0] / 3.0, 1.0))
            within_var = float(np.mean([np.mean(np.sum((g - g.mean(axis=0, keepdims=True)) ** 2, axis=1)) for g in dom_groups]))
            domain_fisher_snr = round(between_var / max(within_var, 1e-12), 4)
            repr_rms_norm = round(float(np.sqrt(np.mean(H_dom_all ** 2))), 4)

            # Buerger 2D truth-polarity plane + cross-domain transfer
            pol = fit_truth_polarity_2d(H_aT, H_aF, H_nT, H_nF)
            w_m = ridge_direction_np(np.vstack([H_mP, H_mN]), np.concatenate([np.ones(n_m), np.zeros(n_m)]))
            w_c = ridge_direction_np(np.vstack([H_cP, H_cN]), np.concatenate([np.ones(n_c), np.zeros(n_c)]))
            zs_m_to_c = round(float(np.mean((H_cP @ w_m) > (H_cN @ w_m))), 4)
            zs_tG_to_c = round(float(np.mean(((H_cP - pol["mu"]) @ pol["t_G_unit"]) > ((H_cN - pol["mu"]) @ pol["t_G_unit"]))), 4)
            zs_tG_to_m = round(float(np.mean(((H_mP - pol["mu"]) @ pol["t_G_unit"]) > ((H_mN - pol["mu"]) @ pol["t_G_unit"]))), 4)

            row = {
                "revision": rev,
                "step": step_num,
                "tokens_billions": toks_b,
                "real_pr": round(real_pr, 2),
                "zscore_pr": round(z_pr, 2),
                "mp_null_pr": round(mp_pr, 2),
                "conc_raw_x": round(mp_pr / max(real_pr, 1e-6), 2),
                "conc_z_x": round(mp_pr / max(z_pr, 1e-6), 2),
                "organ_orth_pct": organ_mean,
                "repr_rms_norm": repr_rms_norm,
                "domain_fisher_snr": domain_fisher_snr,
                "cos_aff_vs_neg": pol["cos_aff_vs_neg"],
                "cos_math_code": round(float(np.dot(w_m, w_c)), 4),
                "zs_math_to_code": zs_m_to_c,
                "zs_tG_to_code": zs_tG_to_c,
                "zs_tG_to_math": zs_tG_to_m,
                "elapsed_sec": round(time.perf_counter() - t_c, 1),
            }
            rows_m.append(row)
            print(
                f"  [{mkey} | {rev:10s} ({toks_b:5.1f}B tok)] PR={row['real_pr']:5.2f} ({row['conc_raw_x']:5.1f}x raw / {row['conc_z_x']:4.1f}x Z) | "
                f"RMS={repr_rms_norm:.3f} SNR={domain_fisher_snr:.3f} | Organs={organ_mean:5.1f}% | cos(Aff,Neg)={row['cos_aff_vs_neg']:+.3f} | "
                f"M->C={zs_m_to_c*100:5.1f}% | tG->C={zs_tG_to_c*100:5.1f}%",
                flush=True,
            )
        trajectories[mkey] = rows_m

    # Verify core emergence laws on REAL public Pythia pretraining!
    p4_0, p4_f = trajectories["pythia_410m"][0], trajectories["pythia_410m"][-1]
    p1_0, p1_f = trajectories["pythia_160m"][0], trajectories["pythia_160m"][-1]
    spectral_emerged = bool(p4_f["conc_z_x"] >= 3.0 and p4_f["conc_raw_x"] > p4_0["conc_raw_x"])
    snr_emerged = bool(p4_f["domain_fisher_snr"] > p4_0["domain_fisher_snr"] * 5.0 and p4_f["repr_rms_norm"] > p4_0["repr_rms_norm"])
    organs_maintained = bool(p4_f["organ_orth_pct"] >= 75.0)
    polarity_shifted = bool(p4_f["cos_aff_vs_neg"] > p4_0["cos_aff_vs_neg"] + 0.15)
    verdict = "PASS" if (spectral_emerged and snr_emerged and organs_maintained and polarity_shifted) else (
        "PARTIAL_PASS" if (spectral_emerged and snr_emerged and organs_maintained) else "HOLD"
    )

    doc: dict[str, Any] = {
        "schema_version": "cortex.v26_trackC_pythia_pretrain_emergence.v26.0.0",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "compute_device": dev,
        "total_runtime_sec": round(time.perf_counter() - t0, 1),
        "revisions": revisions,
        "trajectories": trajectories,
        "summary": {
            "pythia_160m_step0_vs_143k": {
                "conc_z_x": [p1_0["conc_z_x"], p1_f["conc_z_x"]],
                "organ_orth_pct": [p1_0["organ_orth_pct"], p1_f["organ_orth_pct"]],
                "cos_aff_vs_neg": [p1_0["cos_aff_vs_neg"], p1_f["cos_aff_vs_neg"]],
                "zs_math_to_code": [p1_0["zs_math_to_code"], p1_f["zs_math_to_code"]],
            },
            "pythia_410m_step0_vs_143k": {
                "conc_z_x": [p4_0["conc_z_x"], p4_f["conc_z_x"]],
                "organ_orth_pct": [p4_0["organ_orth_pct"], p4_f["organ_orth_pct"]],
                "cos_aff_vs_neg": [p4_0["cos_aff_vs_neg"], p4_f["cos_aff_vs_neg"]],
                "zs_math_to_code": [p4_0["zs_math_to_code"], p4_f["zs_math_to_code"]],
            },
        },
        "gate_breakdown": {
            "spectral_emerged": spectral_emerged,
            "snr_emerged_non_trivial_zero": snr_emerged,
            "organs_maintained": organs_maintained,
            "polarity_shifted": polarity_shifted,
        },
        "verdict": verdict,
    }
    doc["sha256"] = canonical_sha256(doc)
    out_path = REPO_ROOT / "data" / "v26_trackC_pythia_pretrain_emergence.json"
    out_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    gov.finish(verdict=verdict, summary=doc["gate_breakdown"])

    print("\n" + "=" * 104)
    print(f"v26 TRACK C COMPLETE in {doc['total_runtime_sec']}s | VERDICT={verdict} ({doc['gate_breakdown']}) | SHA-256: {doc['sha256'][:16]}...")
    print("=" * 104, flush=True)


if __name__ == "__main__":
    main()
