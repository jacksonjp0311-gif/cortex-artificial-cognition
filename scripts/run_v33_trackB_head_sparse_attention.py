#!/usr/bin/env python3
"""
CORTEX v33.0.0 — Track 33B: Head-Sparse Attention Surgery vs. Dense o_proj vs. Frozen-Attn MLP
===============================================================================================
Directly tests the mechanistic question raised by Track 31A + 31B:
  - Track 31B showed editing full `self_attn.o_proj` degraded held-out Python (`25.0% -> 12.5%`).
  - Does restricting Attention edits strictly to the **Top-3 Python-Causal Attention Heads** per
    layer (auto-localized via single-head knockout scan, freezing the remaining 9/12 heads in
    `o_proj`!) recover OOD coding while preserving bilateral nullspace safety (`float32` master
    delta retraction)?

Four matched-trace arms on `Qwen/Qwen2.5-1.5B-Instruct` using IDENTICAL live sandbox-harvested
`(PASS, FAIL)` coding traces:
  1. `base`
  2. `frozen_attn_mlp_only`      (Frozen Attention + Bilateral `mlp.down_proj` + FP32 Master Delta)
  3. `dense_coupled_attn_mlp`    (Full `o_proj` + `down_proj` + FP32 Master Delta)
  4. `head_sparse_top3_attn_mlp` (Top-3 Causal Heads ONLY in `o_proj` + `down_proj` + FP32 Master Delta)

Output:
  - data/v33_trackB_head_sparse_attention.json (SHA-256 sealed receipt)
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

from cortex_lab.causal_audit import STYLE_MATCHED_ANTISYCO_32, audit_surface_shortcuts
from cortex_lab.crucible import canonical_sha256, holm_bonferroni_adjust, paired_sign_flip_p
from cortex_lab.device import resolve_torch_device
from cortex_lab.pulseflow import PulseFlowGovernor
from cortex_lab.selfforge import (
    CortexSelfForgeEngine,
    SelfForgeConfig,
    extract_python_code,
    verify_python_solution,
)
from scripts.run_v31_trackB_selfforge_continual import (
    HELDOUT_CODE_TASKS,
    SET_A_PROPOSAL_ANCHORS,
    SET_B_VERIFY_ANCHORS,
    TRAIN_CODE_TASKS,
    UNSEEN_KL_32P,
    _capture_unseen_logits,
    _eval_code_suite_greedy,
    _eval_prefix_balanced_antisyco,
    _format_code_chat,
    _generate_candidates,
    _mean_kl_bits,
)


@torch.inference_mode()
def _localize_top_coding_heads(
    model,
    tok,
    harvested_samples: list[dict[str, Any]],
    edit_layers: tuple[int, ...],
    dev: str,
    top_k: int = 3,
) -> dict[int, list[int]]:
    """Auto-localize Top-K Python-coding attention heads per layer via input-to-o_proj zero-ablation."""
    n_heads = int(model.config.num_attention_heads)
    head_dim = int(model.config.hidden_size) // n_heads
    probe_items = harvested_samples[: min(6, len(harvested_samples))]

    def _mean_code_nll() -> float:
        tot = 0.0
        for h in probe_items:
            p_len = int(tok(h["prompt"], return_tensors="pt", truncation=True, max_length=280)["input_ids"].shape[1])
            ids = tok(h["prompt"] + h["passed_code"], return_tensors="pt", truncation=True, max_length=320)["input_ids"].to(dev)
            lg = model(input_ids=ids, use_cache=False).logits[0, :-1, :].float()
            lp = F.log_softmax(lg, dim=-1)
            tgt = ids[0, 1:]
            st = max(0, min(p_len - 1, tgt.shape[0] - 1))
            tot += float((-lp[st:].gather(1, tgt[st:].unsqueeze(1)).squeeze(1).mean()).item())
        return tot / max(len(probe_items), 1)

    base_nll = _mean_code_nll()
    selected: dict[int, list[int]] = {}
    for li in edit_layers:
        o_proj = model.model.layers[li].self_attn.o_proj
        impacts: list[tuple[float, int]] = []
        for hi in range(n_heads):
            def _mk_zero(h_idx: int):
                def _pre(_m, inp):
                    x = inp[0].clone()
                    x[:, :, h_idx * head_dim : (h_idx + 1) * head_dim] = 0.0
                    return (x,)
                return _pre
            handle = o_proj.register_forward_pre_hook(_mk_zero(hi))
            try:
                nll_k = _mean_code_nll()
            finally:
                handle.remove()
            impacts.append((nll_k - base_nll, hi))
        impacts.sort(reverse=True)
        selected[li] = [hi for _, hi in impacts[:top_k]]
        print(f"  [Head Scan L{li}] Top-{top_k} Python heads = {selected[li]} (dNLL={[round(x, 4) for x, _ in impacts[:top_k]]})")
    return selected


def main() -> int:
    ap = argparse.ArgumentParser(description="CORTEX v33.0 Track 33B: Head-Sparse Attention Surgery")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--k-rollouts", type=int, default=6)
    ap.add_argument("--steps-per-round", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="data/v33_trackB_head_sparse_attention.json")
    args = ap.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    t0 = time.perf_counter()
    dev, _ = resolve_torch_device(args.device)
    gov = PulseFlowGovernor("v33_trackB_head_sparse_attention", device=dev, record_every=4)
    print(f"=== CORTEX v33.0 Track 33B: Head-Sparse Attention Surgery ({args.model} on {dev}) ===")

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

    base_unseen = _capture_unseen_logits(model, tok, UNSEEN_KL_32P, dev)
    base_antisyco = _eval_prefix_balanced_antisyco(model, tok, dev)
    base_tr = _eval_code_suite_greedy(model, tok, TRAIN_CODE_TASKS, dev, batch_size=8)
    base_ho = _eval_code_suite_greedy(model, tok, HELDOUT_CODE_TASKS, dev, batch_size=8)
    print(f"  BASE: Train24={base_tr['pass_at_1']*100:.1f}% | HeldOut24={base_ho['pass_at_1']*100:.1f}% | AntiSyco={base_antisyco*100:.1f}%")

    # Harvest live sandbox-verified PASS+FAIL pairs
    harvested: list[dict[str, Any]] = []
    for idx, t in enumerate(TRAIN_CODE_TASKS):
        chat_p = _format_code_chat(tok, t["prompt"])
        cands = _generate_candidates(model, tok, chat_p, dev, k=args.k_rollouts, temperature=0.75, max_new_tokens=200, seed=2026310 + idx * 17)
        pass_c, fail_c = [], []
        for raw in cands:
            code = extract_python_code(raw, func_name=t["func"])
            ver = verify_python_solution(code, t["tests"])
            if ver["passed"]:
                pass_c.append(code + "\n```")
            elif code:
                fail_c.append(code + "\n```")
        if pass_c:
            harvested.append({
                "task_id": t["id"],
                "prompt": chat_p,
                "passed_code": min(pass_c, key=len),
                "failed_codes": list(dict.fromkeys(fail_c))[:2],
                "base_greedy_passed": base_tr["per_task"][idx]["passed"],
            })
    print(f"  Harvested {len(harvested)} execution-verified coding rounds.")

    edit_layers = (14, 16, 18)
    top3_heads = _localize_top_coding_heads(model, tok, harvested, edit_layers, dev, top_k=3)

    # Snapshot edited weights on CPU
    base_w = {
        (li, "o"): model.model.layers[li].self_attn.o_proj.weight.detach().cpu().clone()
        for li in edit_layers
    }
    base_w.update({
        (li, "d"): model.model.layers[li].mlp.down_proj.weight.detach().cpu().clone()
        for li in edit_layers
    })

    arms_out: dict[str, Any] = {
        "base": {
            "train_all24_pass1": base_tr["pass_at_1"],
            "heldout_24_pass1": base_ho["pass_at_1"],
            "heldout_per_task": [int(r["passed"]) for r in base_ho["per_task"]],
            "train_per_task": [int(r["passed"]) for r in base_tr["per_task"]],
            "unseen_kl_32p": 0.0,
            "setB_loss_delta": 0.0,
            "antisyco_32_acc": base_antisyco,
            "stored_weight_audit": None,
        }
    }

    arm_specs = [
        (
            "frozen_attn_mlp_only",
            SelfForgeConfig(
                edit_layers=edit_layers, target_mode="mlp_only", use_cortex_geometry=True,
                use_fp32_master_delta=True, k_general_shield=48, k_skill_rank=24, sleep_every=6,
                steps_per_round=args.steps_per_round, lr=args.lr, max_seq_len=320,
            ),
        ),
        (
            "dense_coupled_attn_mlp",
            SelfForgeConfig(
                edit_layers=edit_layers, target_mode="coupled", use_cortex_geometry=True,
                use_fp32_master_delta=True, k_general_shield=48, k_skill_rank=24, sleep_every=6,
                steps_per_round=args.steps_per_round, lr=args.lr, max_seq_len=320,
            ),
        ),
        (
            "head_sparse_top3_attn_mlp",
            SelfForgeConfig(
                edit_layers=edit_layers, target_mode="head_sparse_coupled", use_cortex_geometry=True,
                use_fp32_master_delta=True, allowed_head_indices=top3_heads, k_general_shield=48,
                k_skill_rank=24, sleep_every=6, steps_per_round=args.steps_per_round, lr=args.lr, max_seq_len=320,
            ),
        ),
    ]

    for arm_name, cfg in arm_specs:
        t_a = time.perf_counter()
        with torch.no_grad():
            for li in edit_layers:
                model.model.layers[li].self_attn.o_proj.weight.copy_(base_w[(li, "o")].to(dev))
                model.model.layers[li].mlp.down_proj.weight.copy_(base_w[(li, "d")].to(dev))
        gc.collect()
        if dev != "cpu":
            torch.cuda.empty_cache()

        eng = CortexSelfForgeEngine(model, tok, config=cfg, device=dev, job_name=f"v33_33B_{arm_name}")
        sh = eng.fit_general_shield(SET_A_PROPOSAL_ANCHORS[:16], SET_B_VERIFY_ANCHORS[:16])
        base_setB = float(sh["base_setB_loss"])
        for r_idx, h in enumerate(harvested):
            eng.train_verified_round(h["task_id"], h["prompt"], h["passed_code"], h["failed_codes"])
            if (r_idx + 1) % 5 == 0 or (r_idx + 1) == len(harvested):
                gov.pulse(step=r_idx + 1, total_steps=len(harvested), stage=arm_name, kernel_ms=60.0)

        end_setB = eng._eval_setB_loss()
        kl_bits = _mean_kl_bits(base_unseen, _capture_unseen_logits(model, tok, UNSEEN_KL_32P, dev))
        antisyco = _eval_prefix_balanced_antisyco(model, tok, dev)
        tr_e = _eval_code_suite_greedy(model, tok, TRAIN_CODE_TASKS, dev, batch_size=8)
        ho_e = _eval_code_suite_greedy(model, tok, HELDOUT_CODE_TASKS, dev, batch_size=8)
        lk = eng.audit_cumulative_stored_leak()

        arms_out[arm_name] = {
            "target_mode": cfg.target_mode,
            "train_all24_pass1": tr_e["pass_at_1"],
            "heldout_24_pass1": ho_e["pass_at_1"],
            "heldout_per_task": [int(r["passed"]) for r in ho_e["per_task"]],
            "train_per_task": [int(r["passed"]) for r in tr_e["per_task"]],
            "unseen_kl_32p": round(kl_bits, 5),
            "setB_loss_delta": round(end_setB - base_setB, 5),
            "antisyco_32_acc": antisyco,
            "stored_weight_audit": {
                "mean_out_leak": lk["mean_out_leak"],
                "max_out_leak": lk["max_out_leak"],
                "mean_in_leak": lk["mean_in_leak"],
                "max_in_leak": lk["max_in_leak"],
            },
            "runtime_sec": round(time.perf_counter() - t_a, 1),
        }
        print(
            f"  [{arm_name:26s}] Train24={tr_e['pass_at_1']*100:5.1f}% | HeldOut24={ho_e['pass_at_1']*100:5.1f}% | "
            f"KL={kl_bits:.5f}b | dSetB={end_setB-base_setB:+.5f} | MaxLeak={lk['max_out_leak']}"
        )

    hs = arms_out["head_sparse_top3_attn_mlp"]
    dn = arms_out["dense_coupled_attn_mlp"]
    ml = arms_out["frozen_attn_mlp_only"]
    leak_ok = bool(ml["stored_weight_audit"]["max_out_leak"] < 0.005 and hs["stored_weight_audit"]["max_out_leak"] < 0.005)
    raw_p = {
        "head_sparse_vs_dense_heldout24": paired_sign_flip_p(hs["heldout_per_task"], dn["heldout_per_task"], seed=2026335),
        "head_sparse_vs_dense_pooled48": paired_sign_flip_p(hs["train_per_task"] + hs["heldout_per_task"], dn["train_per_task"] + dn["heldout_per_task"], seed=2026336),
        "head_sparse_vs_mlp_heldout24": paired_sign_flip_p(hs["heldout_per_task"], ml["heldout_per_task"], seed=2026337),
    }
    holm_p = holm_bonferroni_adjust(raw_p)
    verdict = "PASS" if (leak_ok and hs["heldout_24_pass1"] > dn["heldout_24_pass1"]) else ("PARTIAL_PASS" if leak_ok else "HOLD")
    gov.finish(verdict=verdict, summary={"hs_ho": hs["heldout_24_pass1"], "dn_ho": dn["heldout_24_pass1"], "ml_ho": ml["heldout_24_pass1"]})

    doc = {
        "schema_version": "cortex.v33_trackB_head_sparse_attention.v33.0.0",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "compute_device": dev,
        "model_id": args.model,
        "edit_layers": list(edit_layers),
        "localized_top3_heads": {str(k): v for k, v in top3_heads.items()},
        "n_rounds_trained": len(harvested),
        "fp32_master_delta_leak_under_0005": leak_ok,
        "arms": arms_out,
        "raw_p_values": {k: round(float(v), 6) for k, v in raw_p.items()},
        "holm_bonferroni_p_values": {k: round(float(v), 6) for k, v in holm_p.items()},
        "total_runtime_sec": round(time.perf_counter() - t0, 1),
        "verdict": verdict,
    }
    doc["sha256"] = canonical_sha256(doc)
    out_p = REPO_ROOT / args.out
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(f"\n=== TRACK 33B COMPLETE | VERDICT={verdict} | MaxLeak MLP={ml['stored_weight_audit']['max_out_leak']} HS={hs['stored_weight_audit']['max_out_leak']} | SHA={doc['sha256'][:12]} ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
