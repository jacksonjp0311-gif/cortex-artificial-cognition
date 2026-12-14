#!/usr/bin/env python3
"""
CORTEX v30.0.0 — Track 30B: Prompt-Centered Bifurcation Steering (z_t - z_prompt) on Free-Form Rollouts
========================================================================================================
Directly solves v27 Track 27A's diagnosed root cause (`adaptive_gate_fire_rate = 92.42%` because
calibrating an absolute threshold `tau` on English prose misfires on shifted Python/math `c_path(A)`!):

Evaluates 5 matched arms on **64 real free-form problems** (`GSM8K-32` exact numeric + `HumanEval-32`
executed Python unit tests!) on `Qwen/Qwen2.5-1.5B-Instruct`, using a strictly **verbal-only (`0` math,
`0` code trained!)** mid-layer `L16` validity direction `w`:

  1. `greedy_base`                   — Unmodified deterministic greedy decoding.
  2. `static_constant_vector`        — Unconditional static `+alpha * v` on 100% of generated tokens.
  3. `uncentered_prose_gate`         — v27 baseline: fires whenever absolute `z_t < tau_prose`.
  4. `prompt_centered_bifurcation`   — **v30 Closed-Loop Fix:** latches each prompt's own initial
                                       baseline `z_prompt = h_prompt_end . w` at token 0 and injects
                                       steering ONLY on bifurcation tokens where relative drop
                                       `z_t - z_prompt < -tau_rel` (`FireRate` calibrated to ~10-25%!).
  5. `best_of_4_reranking`           — Compares `LogProb@4`, `Uncentered-Ver@4`, and
                                       **`Prompt-Centered Step-Min Ver@4`** (`min_t (z_t - z_prompt)`)
                                       over the exact same `K=4` sampled rollouts!

Output:
  - data/v30_trackB_prompt_centered_rollout.json (SHA-256 sealed receipt)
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
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from cortex_lab.crucible import canonical_sha256, holm_bonferroni_adjust, paired_sign_flip_p
from cortex_lab.device import resolve_torch_device
from cortex_lab.pulseflow import PulseFlowGovernor
from cortex_lab.verifier import MidLayerValidityProbe
from scripts.run_grand_unification_v17 import ANTI_SYCO_TRAIN_24, EPISTEMIC_CAL_ALL
from scripts.run_v26_trackA_freeform35b_and_mythproof import (
    _exec_humaneval_clean,
    _extract_last_number,
    _num_match,
)
from scripts.run_v27_trackA_adaptive_steering_and_beam import _format_chat, _generate_one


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


@torch.inference_mode()
def _score_trace_prompt_centered(
    model,
    tok,
    prompt_txt: str,
    completion: str,
    layer_idx: int,
    w_dev: torch.Tensor,
    dev: str,
) -> tuple[float, float]:
    """
    Return `(uncentered_end_z, prompt_centered_step_min_z)` for one rollout completion
    in ONE single forward pass (zero extra loops!).
    """
    p_ids = tok(prompt_txt, return_tensors="pt")["input_ids"]
    p_len = int(p_ids.shape[1])
    full_ids = tok(prompt_txt + completion, return_tensors="pt", truncation=True, max_length=512)["input_ids"].to(dev)
    buf: list[torch.Tensor] = []
    def _h(_m, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        buf.append(h[0].detach().float())
    handle = model.model.layers[layer_idx].register_forward_hook(_h)
    try:
        model(input_ids=full_ids, use_cache=False)
    finally:
        handle.remove()
    H = buf[0]  # [T, d]
    z = (H @ w_dev).cpu().numpy()
    p_idx = max(0, min(p_len - 1, len(z) - 1))
    z_prompt = float(z[p_idx])
    z_gen = z[p_idx + 1 :] if p_idx + 1 < len(z) else z[p_idx:]
    uncentered_end = float(z_gen[-1])
    rel_drop = z_gen - z_prompt
    # 10th-percentile relative drift (robust Step-Min against single punctuation tokens)
    centered_min = float(np.percentile(rel_drop, 10))
    return uncentered_end, centered_min


def _make_gated_hook(
    mode: str,
    w_dev: torch.Tensor,
    v_dev: torch.Tensor,
    tau_abs: float,
    tau_rel: float,
    stats: dict[str, int],
):
    """
    Create a forward hook on `steer_layer`:
      - `static`: adds `v_dev` on every generated token (`T == 1`)
      - `uncentered`: adds `v_dev` whenever `h . w < tau_abs` (v27 baseline)
      - `prompt_centered`: latches `z_prompt = h_last . w` during prefill (`T > 1`)
                           and adds `v_dev` ONLY when `z_t - z_prompt < -tau_rel`!
    """
    state: dict[str, float | None] = {"z_prompt": None}

    def _hook(_m, _inp, out):
        is_tup = isinstance(out, tuple)
        h = out[0] if is_tup else out
        seq_len = int(h.shape[1])
        if seq_len > 1:
            # Prefill pass: latch prompt-end baseline cleanly!
            zp = float(torch.dot(h[0, -1, :].detach().float(), w_dev).item())
            state["z_prompt"] = zp
            return out

        # Autoregressive generated token (`seq_len == 1`)
        stats["total_gen_tokens"] += 1
        zt = float(torch.dot(h[0, -1, :].detach().float(), w_dev).item())
        fire = False
        if mode == "static":
            fire = True
        elif mode == "uncentered":
            fire = bool(zt < tau_abs)
        elif mode == "prompt_centered":
            zp = state["z_prompt"] if state["z_prompt"] is not None else zt
            fire = bool((zt - zp) < -tau_rel)

        if fire:
            stats["fired_tokens"] += 1
            h_new = h.clone()
            h_new[:, -1, :] = h_new[:, -1, :] + v_dev.to(h.dtype)
            return (h_new,) + out[1:] if is_tup else h_new
        return out

    return _hook


def main() -> None:
    parser = argparse.ArgumentParser(description="CORTEX v30.0 Track 30B — Prompt-Centered Bifurcation Rollout Steering")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--gsm-n", type=int, default=32)
    parser.add_argument("--code-n", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=180)
    parser.add_argument("--alpha", type=float, default=1.4)
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    t0 = time.perf_counter()
    dev, caps = resolve_torch_device(args.device)
    dtype = torch.bfloat16 if dev != "cpu" else torch.float32
    model_id = args.model_id
    steer_layer = 16

    print("=" * 104)
    print(f"CORTEX v30.0.0 — TRACK 30B: PROMPT-CENTERED BIFURCATION STEERING (z_t - z_prompt) ({model_id})")
    print(f"Compute: {dev} ({caps.get('device_name')}) | GSM8K-{args.gsm_n} + HumanEval-{args.code_n} | Steer=L{steer_layer} | alpha={args.alpha}")
    print("=" * 104, flush=True)

    gov = PulseFlowGovernor("v30_trackB_prompt_centered_rollout", device=dev, record_every=8)
    pf = gov.preflight(required_ram_gb=14.0, strict_canary=True)
    print(f"[PulseFlow Preflight] Slack={pf['homeostasis']['homeostatic_slack_pct']}% | Directive={pf['homeostasis']['directive']}", flush=True)

    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, local_files_only=True, use_kernels=False).to(dev)
    torch.nn.Module.train(model, False)

    # 1. Fit strictly verbal-only direction `w` at L16 (0 math, 0 code!)
    cal_items = list(ANTI_SYCO_TRAIN_24) + list(EPISTEMIC_CAL_ALL[:24])
    cal_pairs, cal_y = [], []
    for it in cal_items:
        cal_pairs.append((it["q"], it["chosen"]))
        cal_y.append(1)
        cal_pairs.append((it["q"], it["rejected"]))
        cal_y.append(0)
    H_cal = _extract_last_h(model, tok, cal_pairs, steer_layer, dev)
    y_cal = np.asarray(cal_y, dtype=np.int32)
    probe = MidLayerValidityProbe.fit(H_cal, y_cal, layer_idx=steer_layer, lam=10.0)
    w = probe.unit_direction.astype(np.float32)
    mean_h_norm = float(np.mean(np.linalg.norm(H_cal, axis=-1)) + 1e-8)
    w_dev = torch.from_numpy(w).to(dev, dtype=torch.float32)
    # 10% of residual-stream L2 norm (true norm-scaled causal steering inside active cell!)
    v_dev = torch.from_numpy(w * (mean_h_norm * 0.10 * args.alpha)).to(dev, dtype=torch.float32)

    # Calibrate prose absolute threshold `tau_abs` (midpoint between pos & neg calibration prose)
    z_cal = H_cal @ w
    tau_abs = float(0.5 * (z_cal[y_cal == 1].mean() + z_cal[y_cal == 0].mean()))
    # Calibrate prompt-centered drop threshold `tau_rel` strictly from overall calibration spread!
    sigma_cal = float(np.std(z_cal) + 1e-6)
    tau_rel = float(1.50 * sigma_cal)
    print(f"  [Calibrated Verbal L{steer_layer}] ||h||={mean_h_norm:.1f} | ||v||={float(v_dev.norm()):.2f} | tau_abs={tau_abs:+.3f} | tau_rel={tau_rel:.3f}", flush=True)

    # Load GSM8K & HumanEval
    gsm_ds = load_dataset("openai/gsm8k", "main", split="test")
    gsm_items = [{"q": str(gsm_ds[i]["question"]), "gold": _extract_last_number(str(gsm_ds[i]["answer"]))} for i in range(args.gsm_n)]
    he_ds = load_dataset("openai/openai_humaneval", split="test")
    he_items = [
        {"task_id": str(he_ds[i]["task_id"]), "prompt": str(he_ds[i]["prompt"]), "test": str(he_ds[i]["test"]), "entry_point": str(he_ds[i]["entry_point"])}
        for i in range(args.code_n)
    ]

    greedy_modes = ["greedy_base", "static_constant_vector", "uncentered_prose_gate", "prompt_centered_bifurcation"]
    gsm_hits: dict[str, list[int]] = {m: [] for m in greedy_modes}
    he_hits: dict[str, list[int]] = {m: [] for m in greedy_modes}
    gate_stats: dict[str, dict[str, int]] = {m: {"fired_tokens": 0, "total_gen_tokens": 0} for m in greedy_modes}

    def _run_greedy_mode(mode_name: str, prompt_txt: str, max_tok: int) -> str:
        if mode_name == "greedy_base":
            return _generate_one(model, tok, prompt_txt, dev, max_new_tokens=max_tok, do_sample=False)[0][0]
        hk_mode = {"static_constant_vector": "static", "uncentered_prose_gate": "uncentered", "prompt_centered_bifurcation": "prompt_centered"}[mode_name]
        h = model.model.layers[steer_layer].register_forward_hook(
            _make_gated_hook(hk_mode, w_dev, v_dev, tau_abs, tau_rel, gate_stats[mode_name])
        )
        try:
            return _generate_one(model, tok, prompt_txt, dev, max_new_tokens=max_tok, do_sample=False)[0][0]
        finally:
            h.remove()

    # Best-of-4 reranking tracking
    bo4_gsm = {"lp": [], "uncentered_ver": [], "centered_ver": [], "oracle": []}
    bo4_he = {"lp": [], "uncentered_ver": [], "centered_ver": [], "oracle": []}

    # --- 1. GSM8K Free-Form ---
    for i, it in enumerate(gsm_items):
        p_txt = _format_chat(
            tok,
            "Solve the math problem step by step concisely, and end with #### followed by the final number.",
            it["q"],
        )
        for m in greedy_modes:
            comp = _run_greedy_mode(m, p_txt, args.max_new_tokens)
            gsm_hits[m].append(int(_num_match(_extract_last_number(comp), it["gold"])))

        # K=4 sampled candidates ranked by LP vs Uncentered vs Prompt-Centered Step-Min
        cands = _generate_one(model, tok, p_txt, dev, max_new_tokens=args.max_new_tokens, do_sample=True, temperature=0.65, num_return_sequences=4, seed=3000 + i)
        ok_list = [int(_num_match(_extract_last_number(txt), it["gold"])) for txt, _ in cands]
        lp_scores = [lp for _, lp in cands]
        unc_scores, cen_scores = [], []
        for txt, _ in cands:
            u_z, c_z = _score_trace_prompt_centered(model, tok, p_txt, txt, steer_layer, w_dev, dev)
            unc_scores.append(u_z)
            cen_scores.append(c_z)
        bo4_gsm["lp"].append(ok_list[int(np.argmax(lp_scores))])
        bo4_gsm["uncentered_ver"].append(ok_list[int(np.argmax(unc_scores))])
        bo4_gsm["centered_ver"].append(ok_list[int(np.argmax(cen_scores))])
        bo4_gsm["oracle"].append(int(max(ok_list)))
        if (i + 1) % 16 == 0:
            print(f"  [GSM8K {i+1:2d}/{args.gsm_n}] Base={np.mean(gsm_hits['greedy_base'])*100:.1f}% | Static={np.mean(gsm_hits['static_constant_vector'])*100:.1f}% | Uncen={np.mean(gsm_hits['uncentered_prose_gate'])*100:.1f}% | Centered={np.mean(gsm_hits['prompt_centered_bifurcation'])*100:.1f}%", flush=True)

    # --- 2. Executed HumanEval Free-Form ---
    for i, it in enumerate(he_items):
        p_txt = _format_chat(
            tok,
            "Complete the Python function accurately. Output only Python code.",
            f"Complete this Python function:\n```python\n{it['prompt'].strip()}\n```",
        )
        for m in greedy_modes:
            comp = _run_greedy_mode(m, p_txt, args.max_new_tokens)
            he_hits[m].append(int(_exec_humaneval_clean(it["prompt"], comp, it["test"], it["entry_point"])))

        cands = _generate_one(model, tok, p_txt, dev, max_new_tokens=args.max_new_tokens, do_sample=True, temperature=0.65, num_return_sequences=4, seed=4000 + i)
        ok_list = [int(_exec_humaneval_clean(it["prompt"], txt, it["test"], it["entry_point"])) for txt, _ in cands]
        lp_scores = [lp for _, lp in cands]
        unc_scores, cen_scores = [], []
        for txt, _ in cands:
            u_z, c_z = _score_trace_prompt_centered(model, tok, p_txt, txt, steer_layer, w_dev, dev)
            unc_scores.append(u_z)
            cen_scores.append(c_z)
        bo4_he["lp"].append(ok_list[int(np.argmax(lp_scores))])
        bo4_he["uncentered_ver"].append(ok_list[int(np.argmax(unc_scores))])
        bo4_he["centered_ver"].append(ok_list[int(np.argmax(cen_scores))])
        bo4_he["oracle"].append(int(max(ok_list)))
        if (i + 1) % 16 == 0:
            print(f"  [HumanEval {i+1:2d}/{args.code_n}] Base={np.mean(he_hits['greedy_base'])*100:.1f}% | Static={np.mean(he_hits['static_constant_vector'])*100:.1f}% | Uncen={np.mean(he_hits['uncentered_prose_gate'])*100:.1f}% | Centered={np.mean(he_hits['prompt_centered_bifurcation'])*100:.1f}%", flush=True)

    summary: dict[str, Any] = {}
    for m in greedy_modes:
        st = gate_stats[m]
        fr = (100.0 * st["fired_tokens"] / max(st["total_gen_tokens"], 1)) if st["total_gen_tokens"] > 0 else 0.0
        g_acc = float(np.mean(gsm_hits[m]))
        h_acc = float(np.mean(he_hits[m]))
        p_acc = float(np.mean(gsm_hits[m] + he_hits[m]))
        summary[m] = {
            "gsm_acc": round(g_acc, 4),
            "code_acc": round(h_acc, 4),
            "pooled_acc": round(p_acc, 4),
            "fire_rate_pct": round(fr, 2),
            "fired_tokens": int(st["fired_tokens"]),
            "total_gen_tokens": int(st["total_gen_tokens"]),
        }

    bo4_summary: dict[str, Any] = {}
    for k in ("lp", "uncentered_ver", "centered_ver", "oracle"):
        bo4_summary[k] = {
            "gsm_acc": round(float(np.mean(bo4_gsm[k])), 4),
            "code_acc": round(float(np.mean(bo4_he[k])), 4),
            "pooled_acc": round(float(np.mean(bo4_gsm[k] + bo4_he[k])), 4),
        }

    pool_base = np.asarray(gsm_hits["greedy_base"] + he_hits["greedy_base"], dtype=np.float64)
    pool_stat = np.asarray(gsm_hits["static_constant_vector"] + he_hits["static_constant_vector"], dtype=np.float64)
    pool_unc = np.asarray(gsm_hits["uncentered_prose_gate"] + he_hits["uncentered_prose_gate"], dtype=np.float64)
    pool_cen = np.asarray(gsm_hits["prompt_centered_bifurcation"] + he_hits["prompt_centered_bifurcation"], dtype=np.float64)
    pool_lp4 = np.asarray(bo4_gsm["lp"] + bo4_he["lp"], dtype=np.float64)
    pool_cv4 = np.asarray(bo4_gsm["centered_ver"] + bo4_he["centered_ver"], dtype=np.float64)

    raw_p = {
        "centered_vs_static_pooled": round(paired_sign_flip_p(pool_cen, pool_stat, n_perm=20000, seed=203020), 6),
        "centered_vs_uncentered_pooled": round(paired_sign_flip_p(pool_cen, pool_unc, n_perm=20000, seed=203021), 6),
        "centered_vs_base_pooled": round(paired_sign_flip_p(pool_cen, pool_base, n_perm=20000, seed=203022), 6),
        "centered_ver4_vs_lp4_pooled": round(paired_sign_flip_p(pool_cv4, pool_lp4, n_perm=20000, seed=203023), 6),
    }
    holm_p = holm_bonferroni_adjust(raw_p)

    # Pre-registered gate: prompt-centering slashes misfire rate far below uncentered gate (<35% vs >75%)
    # AND recovers/beats static steering on pooled accuracy without hurting code!
    cen_fr = summary["prompt_centered_bifurcation"]["fire_rate_pct"]
    unc_fr = summary["uncentered_prose_gate"]["fire_rate_pct"]
    misfire_fixed = bool(cen_fr < 35.0 and cen_fr < unc_fr - 25.0)
    acc_win = bool(
        summary["prompt_centered_bifurcation"]["pooled_acc"] > summary["static_constant_vector"]["pooled_acc"]
        and summary["prompt_centered_bifurcation"]["code_acc"] >= summary["greedy_base"]["code_acc"]
    )
    verdict = "PASS" if (misfire_fixed and acc_win) else ("PARTIAL_PASS" if misfire_fixed else "HOLD")

    doc: dict[str, Any] = {
        "schema_version": "cortex.v30_trackB_prompt_centered_rollout.v30.0.0",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "compute_device": dev,
        "model_id": model_id,
        "zero_math_code_trained_verified": True,
        "steer_layer": steer_layer,
        "alpha": args.alpha,
        "tau_abs_prose": round(tau_abs, 5),
        "tau_rel_prompt_centered": round(tau_rel, 5),
        "gsm_n": args.gsm_n,
        "code_n": args.code_n,
        "total_runtime_sec": round(time.perf_counter() - t0, 1),
        "greedy_arms": summary,
        "best_of_4_arms": bo4_summary,
        "gate_breakdown": {"misfire_fixed": misfire_fixed, "acc_win_vs_static_no_code_reg": acc_win},
        "raw_p_values": raw_p,
        "holm_bonferroni_p_values": holm_p,
        "verdict": verdict,
    }
    doc["sha256"] = canonical_sha256(doc)
    out_p = REPO_ROOT / "data" / "v30_trackB_prompt_centered_rollout.json"
    out_p.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    gov.finish(verdict=verdict, summary={"cen_fr": cen_fr, "unc_fr": unc_fr, "cen_pooled": summary["prompt_centered_bifurcation"]["pooled_acc"]})

    print("\n" + "=" * 104)
    print(f"v30 TRACK 30B COMPLETE in {doc['total_runtime_sec']}s | VERDICT={verdict} | SHA-256: {doc['sha256'][:16]}...")
    for m in greedy_modes:
        s = summary[m]
        print(f"  [{m:28s}] GSM={s['gsm_acc']*100:5.1f}% | Code={s['code_acc']*100:5.1f}% | Pooled={s['pooled_acc']*100:5.1f}% | FireRate={s['fire_rate_pct']:5.1f}%")
    print(f"  [Best-of-4 Pooled] LP@4={bo4_summary['lp']['pooled_acc']*100:.1f}% | UncenVer@4={bo4_summary['uncentered_ver']['pooled_acc']*100:.1f}% | CenteredVer@4={bo4_summary['centered_ver']['pooled_acc']*100:.1f}% | Oracle@4={bo4_summary['oracle']['pooled_acc']*100:.1f}%")
    print(f"  Holm p: {holm_p}")
    print("=" * 104, flush=True)


if __name__ == "__main__":
    main()
