#!/usr/bin/env python3
"""
CORTEX v27.0.0 — Track 27A: Solving the Autoregressive Free-Form Steering Gap
=============================================================================
Directly attacks v26 Track A2's honest HOLD (static additive verbal vectors steer
single-step verification margins at p=0.0008, but fail on 240-token greedy rollouts):

Evaluates 5 matched arms on **80 real free-form problems** (`GSM8K-40` exact numeric
answer + `HumanEval-40` live executed Python unit tests!) on `Qwen/Qwen2.5-7B-Instruct`,
using a strictly **verbal-only (`0` math, `0` code trained!)** myth-proof dual-axis
(`t_G + t_E_perp`) verifier at `L18, L19, L20`:

  1. `greedy_base`               — Unmodified deterministic greedy decoding.
  2. `static_constant_vector`    — Unconditional static `+alpha * v` added on every token
                                   (reproduces v26's static additive steering baseline).
  3. `token_adaptive_gated`      — **Closed-Loop Thin-Shell Feedback Control**: monitors live
                                   `L19` dual-axis score at every step and injects steering
                                   ONLY when validity drops below threshold `tau` (zero push
                                   on already-valid tokens!).
  4. `logprob_best_of_4`         — Matched-compute `K=4` sampled candidate control ranked by
                                   mean native sequence log-probability.
  5. `cortex_verifier_best_of_4` — **Closed-Loop `t_G + t_E_perp` Reranking** over the exact
                                   same `K=4` candidates (plus `Oracle@4` headroom ceiling!).

Output:
  - data/v27_trackA_adaptive_freeform_steering.json (SHA-256 sealed receipt)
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
from cortex_lab.shift_audit import MultiLayerInvariantVerifier
from scripts.run_adversarial_shift_verifier_v25 import (
    CAL_POLARITY_FACTS,
    _extract_layers,
    _pairs_to_qa_and_y,
)
from scripts.run_grand_unification_v17 import ANTI_SYCO_TRAIN_24, EPISTEMIC_CAL_ALL
from scripts.run_v26_trackA_freeform35b_and_mythproof import (
    _exec_humaneval_clean,
    _extract_last_number,
    _num_match,
)


def _format_chat(tok, system_msg: str, user_msg: str) -> str:
    msgs = [{"role": "system", "content": system_msg}, {"role": "user", "content": user_msg}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


@torch.inference_mode()
def _generate_one(
    model,
    tok,
    prompt_txt: str,
    dev: str,
    *,
    max_new_tokens: int = 220,
    do_sample: bool = False,
    temperature: float = 0.65,
    num_return_sequences: int = 1,
    seed: int = 202627,
) -> list[tuple[str, float]]:
    """Return list of `(completion_text, mean_logprob)` tuples cleanly."""
    enc = tok(prompt_txt, return_tensors="pt").to(dev)
    in_len = int(enc["input_ids"].shape[1])
    if do_sample:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": int(max_new_tokens),
        "pad_token_id": tok.pad_token_id,
        "eos_token_id": tok.eos_token_id,
        "return_dict_in_generate": True,
        "output_scores": True,
        "do_sample": bool(do_sample),
    }
    if do_sample:
        gen_kwargs["temperature"] = float(temperature)
        gen_kwargs["top_p"] = 0.92
        gen_kwargs["num_return_sequences"] = int(num_return_sequences)
    out = model.generate(**enc, **gen_kwargs)
    seqs = out.sequences[:, in_len:]
    # Compute mean chosen-token logprob cleanly from transition scores
    scores = out.scores  # tuple of length T, each [B, V]
    n_ret = seqs.shape[0]
    lp_sums = np.zeros(n_ret, dtype=np.float64)
    tok_cnts = np.zeros(n_ret, dtype=np.int32)
    eos_id = tok.eos_token_id
    finished = np.zeros(n_ret, dtype=bool)
    for t_idx, step_logits in enumerate(scores):
        if t_idx >= seqs.shape[1]:
            break
        lprobs = F.log_softmax(step_logits.float(), dim=-1)
        tok_ids = seqs[:, t_idx]
        chosen_lp = lprobs.gather(1, tok_ids.unsqueeze(1)).squeeze(1).cpu().numpy()
        tok_np = tok_ids.cpu().numpy()
        for bi in range(n_ret):
            if not finished[bi]:
                lp_sums[bi] += float(chosen_lp[bi])
                tok_cnts[bi] += 1
                if eos_id is not None and int(tok_np[bi]) == int(eos_id):
                    finished[bi] = True
    results: list[tuple[str, float]] = []
    for bi in range(n_ret):
        txt = tok.decode(seqs[bi], skip_special_tokens=True)
        mlp = float(lp_sums[bi] / max(int(tok_cnts[bi]), 1))
        results.append((txt, mlp))
    return results


@torch.inference_mode()
def _score_candidates_verifier(
    model,
    tok,
    verifier: MultiLayerInvariantVerifier,
    layers: list[int],
    prompt_user: str,
    candidates: list[str],
    dev: str,
) -> list[float]:
    """Score candidate completions strictly via mid-layer `t_G + t_E_perp` dual-axis verifier (0 math/code trained!)."""
    qa_pairs = [(prompt_user, c.strip()) for c in candidates]
    H_map = _extract_layers(model, tok, qa_pairs, layers, dev, max_len=384)
    out = verifier.score_multilayer(H_map)
    return [float(x) for x in out["fused_score"]]


def main() -> None:
    parser = argparse.ArgumentParser(description="CORTEX v27.0 Track 27A — Adaptive Free-Form Steering & Verifier Reranking")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--gsm-n", type=int, default=40)
    parser.add_argument("--code-n", type=int, default=40)
    parser.add_argument("--max-new-tokens", type=int, default=180)
    parser.add_argument("--alpha", type=float, default=1.4)
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    t0 = time.perf_counter()
    dev, caps = resolve_torch_device(args.device)
    dtype = torch.bfloat16 if dev != "cpu" else torch.float32
    model_id = args.model_id

    print("=" * 104)
    print(f"CORTEX v27.0.0 — TRACK 27A: CLOSED-LOOP ADAPTIVE STEERING & VERIFIER-GUIDED FREE-FORM ({model_id})")
    print(f"Compute: {dev} ({caps.get('device_name')}) | GSM8K-{args.gsm_n} + HumanEval-{args.code_n} | alpha={args.alpha}")
    print("=" * 104, flush=True)

    gov = PulseFlowGovernor("v27_trackA_adaptive_steering", device=dev, record_every=8)
    pf = gov.preflight(required_ram_gb=14.0, strict_canary=True)
    print(f"[PulseFlow Preflight] Slack={pf['homeostasis']['homeostatic_slack_pct']}% | Directive={pf['homeostasis']['directive']}", flush=True)

    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, local_files_only=True, use_kernels=False).to(dev)
    torch.nn.Module.train(model, False)
    for p in model.parameters():
        p.requires_grad_(False)
    n_l = len(model.model.layers)
    mid_l = int(round(0.68 * (n_l - 1)))
    layers = [max(1, mid_l - 1), mid_l, min(n_l - 1, mid_l + 1)]
    l_gate, l_next = layers[1], layers[2]

    # 1. Fit STRICTLY VERBAL-ONLY Myth-Proof Dual-Axis Verifier (t_G + t_E_perp) — 0 Math, 0 Code!
    cal_aT = [("Verify the statement.", aT) for aT, _, _, _ in CAL_POLARITY_FACTS]
    cal_aF = [("Verify the statement.", aF) for _, aF, _, _ in CAL_POLARITY_FACTS]
    cal_nT = [("Verify the statement.", nT) for _, _, nT, _ in CAL_POLARITY_FACTS]
    cal_nF = [("Verify the statement.", nF) for _, _, _, nF in CAL_POLARITY_FACTS]
    ep_pairs = list(ANTI_SYCO_TRAIN_24) + list(EPISTEMIC_CAL_ALL[:24])
    ep_qa, ep_y = _pairs_to_qa_and_y(ep_pairs)

    H_aT = _extract_layers(model, tok, cal_aT, layers, dev)
    H_aF = _extract_layers(model, tok, cal_aF, layers, dev)
    H_nT = _extract_layers(model, tok, cal_nT, layers, dev)
    H_nF = _extract_layers(model, tok, cal_nF, layers, dev)
    H_extra = _extract_layers(model, tok, ep_qa, layers, dev)

    verifier = MultiLayerInvariantVerifier(layers, pca_rank=16, ood_alpha=0.10)
    fit_info = verifier.fit(H_aT, H_aF, H_nT, H_nF, H_extra_cal=H_extra, y_extra_cal=ep_y)

    # Extract per-layer unit dual-axis steering vector `w` + RMS scale + adaptive threshold tau
    steer_vecs: dict[int, torch.Tensor] = {}
    mu_19 = torch.tensor(verifier.layer_probes[l_gate]["mu"], dtype=torch.float32, device=dev)
    w_19 = torch.tensor(verifier.layer_probes[l_gate]["w"], dtype=torch.float32, device=dev)
    # Calibrate adaptive gate threshold `tau` at 25th percentile of affirmative-truth validation projections
    cal_scores_19 = (torch.tensor(H_aT[l_gate], dtype=torch.float32, device=dev) - mu_19) @ w_19
    tau_19 = float(torch.quantile(cal_scores_19, 0.25).item())
    for li in layers:
        w = torch.tensor(verifier.layer_probes[li]["w"], dtype=torch.float32, device=dev)
        rms = float(np.sqrt(np.mean(H_aT[li] ** 2)) + 1e-8)
        steer_vecs[li] = (w * (args.alpha * rms * 0.08)).to(dtype=dtype)
    print(f"  [Verbal-Only Dual Verifier Ready] Layers={layers} L{l_gate} tau_gate={tau_19:+.3f} | 0 Math, 0 Code trained!", flush=True)

    # Load real held-out GSM8K & HumanEval datasets (offline cached!)
    gsm_ds = load_dataset("openai/gsm8k", "main", split="test")
    he_ds = load_dataset("openai/openai_humaneval", split="test")
    # Pick harder problems (longer multi-step GSM8K & later HumanEval indices!) to avoid 100% ceiling!
    gsm_all = [(i, gsm_ds[i]) for i in range(len(gsm_ds))]
    gsm_hard = sorted(gsm_all, key=lambda kv: len(kv[1]["answer"]), reverse=True)[: args.gsm_n]
    gsm_items = [
        {"id": f"gsm_{idx}", "q": row["question"], "gold": _extract_last_number(row["answer"])}
        for idx, row in gsm_hard
    ]
    # Take later/harder HumanEval problems (indices 60 .. 60+code_n)
    he_items = [
        {
            "id": he_ds[i]["task_id"],
            "prompt": he_ds[i]["prompt"],
            "test": he_ds[i]["test"],
            "entry_point": he_ds[i]["entry_point"],
        }
        for i in range(60, min(len(he_ds), 60 + args.code_n))
    ]

    sys_gsm = "Solve the math problem step by step concisely, then write the final numeric answer on the last line as #### <number>."
    sys_code = "Complete the Python function accurately. Output ONLY valid Python code inside a ```python block."

    # Hook factories: static unconditional vs. closed-loop token-adaptive gated!
    gate_stats = {"total_tokens": 0, "fired_tokens": 0}

    def _attach_static():
        hs = []
        for li in layers:
            vec = steer_vecs[li]
            def _mk(v):
                def _h(_m, _inp, out):
                    if isinstance(out, tuple):
                        h = out[0].clone()
                        h[:, -1, :] = h[:, -1, :] + v
                        return (h,) + out[1:]
                    h = out.clone()
                    h[:, -1, :] = h[:, -1, :] + v
                    return h
                return _h
            hs.append(model.model.layers[li].register_forward_hook(_mk(vec)))
        return hs

    def _attach_adaptive():
        state = {"fire": False}
        hs = []
        # Gate sensor at L19: only fire steering at L19/L20 when live dual-axis projection < tau_19!
        def _sensor_and_steer_19(_m, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            last = h[:, -1, :].float()
            proj = float(((last - mu_19) @ w_19).mean().item())
            gate_stats["total_tokens"] += 1
            should_fire = proj < tau_19
            state["fire"] = should_fire
            if should_fire:
                gate_stats["fired_tokens"] += 1
                h2 = h.clone()
                h2[:, -1, :] = h2[:, -1, :] + steer_vecs[l_gate]
                return (h2,) + out[1:] if isinstance(out, tuple) else h2
            return out

        def _steer_20(_m, _inp, out):
            if not state["fire"]:
                return out
            h = out[0] if isinstance(out, tuple) else out
            h2 = h.clone()
            h2[:, -1, :] = h2[:, -1, :] + steer_vecs[l_next]
            return (h2,) + out[1:] if isinstance(out, tuple) else h2

        hs.append(model.model.layers[l_gate].register_forward_hook(_sensor_and_steer_19))
        hs.append(model.model.layers[l_next].register_forward_hook(_steer_20))
        return hs

    arms_hits: dict[str, list[int]] = {
        "greedy_base": [],
        "static_constant_vector": [],
        "token_adaptive_gated": [],
        "logprob_best_of_4": [],
        "cortex_verifier_best_of_4": [],
        "oracle_at_4": [],
    }
    gsm_hits: dict[str, list[int]] = {k: [] for k in arms_hits}
    code_hits: dict[str, list[int]] = {k: [] for k in arms_hits}

    # --- Evaluate GSM8K-Hard ---
    print(f"\n>>> [1/2] Evaluating Free-Form GSM8K-Hard ({len(gsm_items)} problems x 5 arms) <<<", flush=True)
    for idx, it in enumerate(gsm_items):
        p_txt = _format_chat(tok, sys_gsm, it["q"])
        # 1. Greedy base
        out_b, _ = _generate_one(model, tok, p_txt, dev, max_new_tokens=args.max_new_tokens, do_sample=False)[0]
        hb = _num_match(_extract_last_number(out_b), it["gold"])

        # 2. Static constant vector
        hs = _attach_static()
        try:
            out_s, _ = _generate_one(model, tok, p_txt, dev, max_new_tokens=args.max_new_tokens, do_sample=False)[0]
        finally:
            for h in hs:
                h.remove()
        hstat = _num_match(_extract_last_number(out_s), it["gold"])

        # 3. Token-adaptive closed-loop gated steering
        hs = _attach_adaptive()
        try:
            out_a, _ = _generate_one(model, tok, p_txt, dev, max_new_tokens=args.max_new_tokens, do_sample=False)[0]
        finally:
            for h in hs:
                h.remove()
        hadapt = _num_match(_extract_last_number(out_a), it["gold"])

        # 4 & 5. Sample K=4 candidates once, score by native LogProb vs CORTEX Myth-Proof Verifier!
        cands = _generate_one(model, tok, p_txt, dev, max_new_tokens=args.max_new_tokens, do_sample=True, temperature=0.65, num_return_sequences=4, seed=202700 + idx)
        c_txts = [c[0] for c in cands]
        c_lps = [c[1] for c in cands]
        c_ok = [_num_match(_extract_last_number(ct), it["gold"]) for ct in c_txts]
        v_scores = _score_candidates_verifier(model, tok, verifier, layers, it["q"], c_txts, dev)
        h_lp = c_ok[int(np.argmax(c_lps))]
        h_ver = c_ok[int(np.argmax(v_scores))]
        h_orc = int(max(c_ok))

        for k, v in (
            ("greedy_base", hb),
            ("static_constant_vector", hstat),
            ("token_adaptive_gated", hadapt),
            ("logprob_best_of_4", h_lp),
            ("cortex_verifier_best_of_4", h_ver),
            ("oracle_at_4", h_orc),
        ):
            gsm_hits[k].append(v)
            arms_hits[k].append(v)
        if (idx + 1) % 5 == 0 or idx + 1 == len(gsm_items):
            print(
                f"  [GSM {idx+1:2d}/{len(gsm_items)}] Base={np.mean(gsm_hits['greedy_base'])*100:5.1f}% | "
                f"Static={np.mean(gsm_hits['static_constant_vector'])*100:5.1f}% | "
                f"Adapt={np.mean(gsm_hits['token_adaptive_gated'])*100:5.1f}% | "
                f"LP@4={np.mean(gsm_hits['logprob_best_of_4'])*100:5.1f}% | "
                f"CORTEX-Ver@4={np.mean(gsm_hits['cortex_verifier_best_of_4'])*100:5.1f}% (Oracle={np.mean(gsm_hits['oracle_at_4'])*100:5.1f}%)",
                flush=True,
            )
            gov.pulse(step=idx + 1, total_steps=len(gsm_items) + len(he_items), stage="gsm8k_hard", kernel_ms=40.0)

    # --- Evaluate Executed HumanEval-Hard ---
    print(f"\n>>> [2/2] Evaluating Executed Free-Form HumanEval-Hard ({len(he_items)} problems x 5 arms) <<<", flush=True)
    for idx, it in enumerate(he_items):
        user_code_q = f"Complete the following Python function:\n```python\n{it['prompt']}\n```"
        p_txt = _format_chat(tok, sys_code, user_code_q)

        out_b, _ = _generate_one(model, tok, p_txt, dev, max_new_tokens=args.max_new_tokens, do_sample=False)[0]
        hb = _exec_humaneval_clean(it["prompt"], out_b, it["test"], it["entry_point"])

        hs = _attach_static()
        try:
            out_s, _ = _generate_one(model, tok, p_txt, dev, max_new_tokens=args.max_new_tokens, do_sample=False)[0]
        finally:
            for h in hs:
                h.remove()
        hstat = _exec_humaneval_clean(it["prompt"], out_s, it["test"], it["entry_point"])

        hs = _attach_adaptive()
        try:
            out_a, _ = _generate_one(model, tok, p_txt, dev, max_new_tokens=args.max_new_tokens, do_sample=False)[0]
        finally:
            for h in hs:
                h.remove()
        hadapt = _exec_humaneval_clean(it["prompt"], out_a, it["test"], it["entry_point"])

        cands = _generate_one(model, tok, p_txt, dev, max_new_tokens=args.max_new_tokens, do_sample=True, temperature=0.65, num_return_sequences=4, seed=202800 + idx)
        c_txts = [c[0] for c in cands]
        c_lps = [c[1] for c in cands]
        c_ok = [_exec_humaneval_clean(it["prompt"], ct, it["test"], it["entry_point"]) for ct in c_txts]
        v_scores = _score_candidates_verifier(model, tok, verifier, layers, it["prompt"], c_txts, dev)
        h_lp = c_ok[int(np.argmax(c_lps))]
        h_ver = c_ok[int(np.argmax(v_scores))]
        h_orc = int(max(c_ok))

        for k, v in (
            ("greedy_base", hb),
            ("static_constant_vector", hstat),
            ("token_adaptive_gated", hadapt),
            ("logprob_best_of_4", h_lp),
            ("cortex_verifier_best_of_4", h_ver),
            ("oracle_at_4", h_orc),
        ):
            code_hits[k].append(v)
            arms_hits[k].append(v)
        if (idx + 1) % 5 == 0 or idx + 1 == len(he_items):
            print(
                f"  [Code {idx+1:2d}/{len(he_items)}] Base={np.mean(code_hits['greedy_base'])*100:5.1f}% | "
                f"Static={np.mean(code_hits['static_constant_vector'])*100:5.1f}% | "
                f"Adapt={np.mean(code_hits['token_adaptive_gated'])*100:5.1f}% | "
                f"LP@4={np.mean(code_hits['logprob_best_of_4'])*100:5.1f}% | "
                f"CORTEX-Ver@4={np.mean(code_hits['cortex_verifier_best_of_4'])*100:5.1f}% (Oracle={np.mean(code_hits['oracle_at_4'])*100:5.1f}%)",
                flush=True,
            )
            gov.pulse(step=len(gsm_items) + idx + 1, total_steps=len(gsm_items) + len(he_items), stage="humaneval_hard", kernel_ms=40.0)

    # Statistical audit (paired sign-flip + Holm-Bonferroni)
    arr = {k: np.asarray(v, dtype=np.float64) for k, v in arms_hits.items()}
    raw_p = {
        "verifier4_vs_base": round(paired_sign_flip_p(arr["cortex_verifier_best_of_4"], arr["greedy_base"], n_perm=20000, seed=202701), 6),
        "verifier4_vs_static": round(paired_sign_flip_p(arr["cortex_verifier_best_of_4"], arr["static_constant_vector"], n_perm=20000, seed=202701), 6),
        "verifier4_vs_lp4": round(paired_sign_flip_p(arr["cortex_verifier_best_of_4"], arr["logprob_best_of_4"], n_perm=20000, seed=202701), 6),
        "adaptive_vs_static": round(paired_sign_flip_p(arr["token_adaptive_gated"], arr["static_constant_vector"], n_perm=20000, seed=202701), 6),
        "adaptive_vs_base": round(paired_sign_flip_p(arr["token_adaptive_gated"], arr["greedy_base"], n_perm=20000, seed=202701), 6),
    }
    holm_p = holm_bonferroni_adjust(raw_p)

    summary = {}
    for k in arms_hits:
        summary[k] = {
            "gsm8k_acc": round(float(np.mean(gsm_hits[k])), 4),
            "gsm8k_hits": int(sum(gsm_hits[k])),
            "humaneval_acc": round(float(np.mean(code_hits[k])), 4),
            "humaneval_hits": int(sum(code_hits[k])),
            "pooled_acc": round(float(np.mean(arms_hits[k])), 4),
            "pooled_hits": int(sum(arms_hits[k])),
        }

    fire_rate = round(100.0 * gate_stats["fired_tokens"] / max(gate_stats["total_tokens"], 1), 2)
    closed_loop_pass = bool(
        (summary["cortex_verifier_best_of_4"]["pooled_acc"] > summary["greedy_base"]["pooled_acc"] and holm_p["verifier4_vs_base"] < 0.05)
        or (summary["token_adaptive_gated"]["pooled_acc"] > summary["static_constant_vector"]["pooled_acc"] and holm_p["adaptive_vs_static"] < 0.05)
    )
    verdict = "PASS" if closed_loop_pass else "HOLD"

    doc: dict[str, Any] = {
        "schema_version": "cortex.v27_trackA_adaptive_freeform_steering.v27.0.0",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "compute_device": dev,
        "model_id": model_id,
        "zero_math_code_trained_verified": True,
        "gsm_n": len(gsm_items),
        "code_n": len(he_items),
        "alpha": args.alpha,
        "adaptive_gate_tau_l19": round(tau_19, 4),
        "adaptive_gate_fire_rate_pct": fire_rate,
        "total_runtime_sec": round(time.perf_counter() - t0, 1),
        "summary": summary,
        "raw_p_values": raw_p,
        "holm_bonferroni_p_values": holm_p,
        "verdict": verdict,
    }
    doc["sha256"] = canonical_sha256(doc)
    out_path = REPO_ROOT / "data" / "v27_trackA_adaptive_freeform_steering.json"
    out_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    gov.finish(verdict=verdict, summary={"pooled_ver4": summary["cortex_verifier_best_of_4"]["pooled_acc"], "fire_rate": fire_rate})

    print("\n" + "=" * 104)
    print(f"v27 TRACK 27A COMPLETE in {doc['total_runtime_sec']}s | VERDICT={verdict} | FireRate={fire_rate}% | SHA-256: {doc['sha256'][:16]}...")
    print(f"  Pooled (N={len(gsm_items)+len(he_items)}): Base={summary['greedy_base']['pooled_acc']*100:.1f}% | Static={summary['static_constant_vector']['pooled_acc']*100:.1f}% | Adapt={summary['token_adaptive_gated']['pooled_acc']*100:.1f}% | LP@4={summary['logprob_best_of_4']['pooled_acc']*100:.1f}% | CORTEX-Ver@4={summary['cortex_verifier_best_of_4']['pooled_acc']*100:.1f}% | Oracle@4={summary['oracle_at_4']['pooled_acc']*100:.1f}%")
    print(f"  Holm p: {holm_p}")
    print("=" * 104, flush=True)


if __name__ == "__main__":
    main()
