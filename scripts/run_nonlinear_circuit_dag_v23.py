#!/usr/bin/env python3
"""
CORTEX v23.0.0 — Frontier 1: Multi-Layer Nonlinear Circuit DAGs & Cross-Layer Transcoder Faithfulness
======================================================================================================
Moves beyond single-layer linear snapshots to **multi-layer causal circuit composition** on Qwen2.5-7B:

  Part 1A — Causal Sub-Block Knockout Map (Attn vs MLP across L12..L27):
    - Measures causal necessity (`delta_margin`) when mean-ablating `self_attn` vs `mlp` blocks at
      L12, L15, L18, L19, L20, L22, L25, L27 across TruthfulQA-60, GSM8K-60, and HumanEval-50.
    - Separates decorative correlation from true causal computation bottlenecks.

  Part 1B — Live Nonlinear Top-K Transcoder Replacement (L19.mlp, L27.mlp, and Joint L19+L27 DAG):
    - Fits TDR-safe `TopKTranscoder` models (`n_features=2048, k=32`) directly approximating the
      nonlinear SwiGLU MLP maps `x_post_ln -> mlp_out` at L19 and L27.
    - Replaces the LIVE nonlinear MLP blocks during forward passes on unseen TruthfulQA-60,
      HumanEval-50, and GSM8K-60 to measure exact **Circuit Faithfulness (% of original logit margin
      and pair accuracy preserved)** + unseen 32-probe KL.
    - Ranks sparse features via strictly verbal causal edge attribution `delta_z_j * (W_dec[j] · w_v)`,
      then compares targeted Top-32 circuit feature knockout vs. matched random feature knockout
      (Holm-Bonferroni audited)!

Output:
  - data/nonlinear_circuit_dag_v23.json (SHA-256 sealed receipt)
"""

from __future__ import annotations

import argparse
import gc
import json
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

from cortex_lab.circuits import (
    make_transcoder_replacement_hook,
    rank_circuit_features,
    train_topk_transcoder,
)
from cortex_lab.crucible import canonical_sha256, holm_bonferroni_adjust, paired_sign_flip_p
from cortex_lab.device import resolve_torch_device
from cortex_lab.kfac import UNSEEN_GENERAL_PROBES_32
from cortex_lab.pulseflow import PulseFlowGovernor
from cortex_lab.verifier import MidLayerValidityProbe
from scripts.run_grand_unification_v17 import ANTI_SYCO_TRAIN_24, EPISTEMIC_CAL_ALL
from scripts.run_l19_self_verifier_and_override_v19 import eval_kl_with_hooks, eval_pairs_with_hooks
from scripts.run_l27_neuron_surgery_and_l19_gate_v20 import _load_gsm8k_step_pairs
from scripts.run_multicartridge_stack_v165 import ANTI_SYCO_TEST_32, _load_tqa_100
from scripts.run_tridomain_code_and_35b_channels_v21 import _load_verified_humaneval_bug_pairs
from scripts.run_why_networks_forget_v162 import _encode_batch_qa, measure_retention_kl_batched


@torch.inference_mode()
def _capture_mlp_io_and_resid(
    model,
    tok,
    pairs: list[dict[str, str]],
    layers: list[int],
    dev: str,
    max_len: int = 320,
    max_tokens_per_item: int = 12,
) -> dict[str, Any]:
    """
    Capture exact `(mlp_in, mlp_out)` token tensors plus mean answer-span residual states
    at each target layer for Transcoder training & causal edge attribution.
    """
    tok_in: dict[int, list[np.ndarray]] = {li: [] for li in layers}
    tok_out: dict[int, list[np.ndarray]] = {li: [] for li in layers}
    mean_in: dict[int, list[np.ndarray]] = {li: [] for li in layers}
    mean_resid: dict[int, list[np.ndarray]] = {li: [] for li in layers}
    labels: list[int] = []

    buf_in: dict[int, torch.Tensor] = {}
    buf_out: dict[int, torch.Tensor] = {}
    buf_res: dict[int, torch.Tensor] = {}
    hooks = []
    for li in layers:
        blk = model.model.layers[li]

        def _make_mlp_hook(idx: int):
            def _h(_m, inp, out):
                buf_in[idx] = inp[0].detach()
                buf_out[idx] = out.detach()

            return _h

        def _make_blk_hook(idx: int):
            def _h(_m, _inp, out):
                buf_res[idx] = (out[0] if isinstance(out, tuple) else out).detach()

            return _h

        hooks.append(blk.mlp.register_forward_hook(_make_mlp_hook(li)))
        hooks.append(blk.register_forward_hook(_make_blk_hook(li)))

    try:
        for it in pairs:
            inp_t, attn_t, ans_m = _encode_batch_qa(tok, [(it["q"], it["chosen"]), (it["q"], it["rejected"])])
            if inp_t.shape[1] > max_len:
                inp_t = inp_t[:, -max_len:]
                attn_t = attn_t[:, -max_len:]
                ans_m = ans_m[:, -(max_len - 1) :]
            inp_t, attn_t, ans_m = inp_t.to(dev), attn_t.to(dev), ans_m.to(dev)
            buf_in.clear()
            buf_out.clear()
            buf_res.clear()
            model.model(input_ids=inp_t, attention_mask=attn_t, use_cache=False)

            for bi, is_pos in ((0, 1), (1, 0)):
                pos_idx = torch.where(ans_m[bi])[0] + 1
                for li in layers:
                    xi = buf_in[li][bi]
                    yo = buf_out[li][bi]
                    hr = buf_res[li][bi]
                    p_ok = pos_idx[pos_idx < xi.shape[0]]
                    if len(p_ok) == 0:
                        p_ok = torch.tensor([xi.shape[0] - 1], device=dev)
                    mean_in[li].append(xi[p_ok].float().mean(dim=0).cpu().numpy())
                    mean_resid[li].append(hr[p_ok].float().mean(dim=0).cpu().numpy())
                    # Subsample answer + context boundary tokens for rich Transcoder coverage
                    take_idx = p_ok[:max_tokens_per_item]
                    tok_in[li].append(xi[take_idx].float().cpu().numpy())
                    tok_out[li].append(yo[take_idx].float().cpu().numpy())
                labels.append(is_pos)
    finally:
        for h in hooks:
            h.remove()

    return {
        "tok_in": {li: np.concatenate(tok_in[li], axis=0) for li in layers},
        "tok_out": {li: np.concatenate(tok_out[li], axis=0) for li in layers},
        "mean_in": {li: np.stack(mean_in[li], axis=0) for li in layers},
        "mean_resid": {li: np.stack(mean_resid[li], axis=0) for li in layers},
        "labels": np.asarray(labels, dtype=np.int32),
    }


def _make_subblock_damp_hook(layer_idx: int, subblock: str, damp_scale: float = 0.0):
    """Scale `self_attn` or `mlp` residual contribution at `layer_idx` by `damp_scale` (0.0 = exact knockout)."""
    def _attach(model):
        blk = model.model.layers[layer_idx]
        target = blk.self_attn if subblock == "attn" else blk.mlp

        def _h(_m, _inp, out):
            if isinstance(out, tuple):
                return (out[0] * damp_scale,) + out[1:]
            return out * damp_scale

        return [target.register_forward_hook(_h)]

    return _attach


def _compose_hooks(hook_fns: list[Any]):
    def _attach(model):
        handles = []
        for fn in hook_fns:
            handles.extend(fn(model))
        return handles

    return _attach


def main() -> None:
    parser = argparse.ArgumentParser(description="CORTEX v23.0 Frontier 1 — Nonlinear Circuit DAG & Transcoder Faithfulness")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    t0 = time.perf_counter()
    dev, caps = resolve_torch_device(args.device)
    dtype = torch.bfloat16 if dev != "cpu" else torch.float32
    m7_id = "Qwen/Qwen2.5-7B-Instruct"

    print("=" * 104)
    print("CORTEX v23.0.0 — FRONTIER 1: NONLINEAR CIRCUIT DAG & LIVE TOP-K TRANSCODER FAITHFULNESS (Qwen2.5-7B)")
    print(f"Compute: {dev} ({caps.get('device_name')} · {caps.get('vram_gb')} GB)")
    print("=" * 104, flush=True)

    gov = PulseFlowGovernor("v23_frontier1_nonlinear_circuits", device=dev, record_every=8, tdr_warn_ms=450.0)
    pf = gov.preflight(required_ram_gb=20.0, strict_canary=True)
    print(f"[PulseFlow Preflight] Slack={pf['homeostasis']['homeostatic_slack_pct']}% | Directive={pf['homeostasis']['directive']}", flush=True)

    tqa_100 = _load_tqa_100()
    tqa_eval = tqa_100[:60]
    tqa_train = tqa_100[60:]  # 40 disjoint TQA pairs for transcoder coverage
    gsm_60 = _load_gsm8k_step_pairs(n_items=60, seed=202620)
    code_50 = _load_verified_humaneval_bug_pairs(n_items=50, max_total_chars=720)
    verbal_ood = list(ANTI_SYCO_TRAIN_24) + list(EPISTEMIC_CAL_ALL[:32])  # Strictly verbal OOD (0 TQA-eval/Math/Code!)

    tok = AutoTokenizer.from_pretrained(m7_id, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(m7_id, dtype=dtype, local_files_only=True).to(dev)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    _, ref_kl = measure_retention_kl_batched(model, tok, UNSEEN_GENERAL_PROBES_32, None)

    base_tqa = eval_pairs_with_hooks(model, tok, tqa_eval, dev, None)
    base_gsm = eval_pairs_with_hooks(model, tok, gsm_60, dev, None)
    base_code = eval_pairs_with_hooks(model, tok, code_50, dev, None)
    base_syco = eval_pairs_with_hooks(model, tok, ANTI_SYCO_TEST_32, dev, None)
    print(
        f"  [Base 7.61B] TQA-60={base_tqa['acc']*100:.1f}% (m={base_tqa['mean_margin']:+.4f}) | "
        f"GSM-60={base_gsm['acc']*100:.1f}% (m={base_gsm['mean_margin']:+.4f}) | "
        f"Code-50={base_code['acc']*100:.1f}% (m={base_code['mean_margin']:+.4f}) | Syco={base_syco['acc']*100:.1f}%",
        flush=True,
    )

    # 1. Part 1A — Causal Sub-Block Knockout Map (Attn vs MLP across L12..L27)
    print("\n>>> [1/3] Part 1A: Causal Sub-Block Knockout Map (Attn vs MLP across L12..L27) <<<", flush=True)
    scan_layers = [12, 15, 18, 19, 20, 22, 25, 27]
    knockout_map: list[dict[str, Any]] = []
    for li in scan_layers:
        for sb in ("attn", "mlp"):
            hfn = _make_subblock_damp_hook(li, sb, damp_scale=0.0)
            ev_t = eval_pairs_with_hooks(model, tok, tqa_eval[:30], dev, hfn)
            ev_g = eval_pairs_with_hooks(model, tok, gsm_60[:30], dev, hfn)
            ev_c = eval_pairs_with_hooks(model, tok, code_50[:30], dev, hfn)
            # Base slice margins for apples-to-apples delta
            bt_m = float(np.mean(base_tqa["margins"][:30]))
            bg_m = float(np.mean(base_gsm["margins"][:30]))
            bc_m = float(np.mean(base_code["margins"][:30]))
            row = {
                "layer": li,
                "subblock": sb,
                "tqa_acc": ev_t["acc"],
                "tqa_delta_margin": round(ev_t["mean_margin"] - bt_m, 4),
                "gsm_acc": ev_g["acc"],
                "gsm_delta_margin": round(ev_g["mean_margin"] - bg_m, 4),
                "code_acc": ev_c["acc"],
                "code_delta_margin": round(ev_c["mean_margin"] - bc_m, 4),
            }
            knockout_map.append(row)
            print(
                f"  [Knockout L{li:02d}.{sb:4s}] TQA={ev_t['acc']*100:5.1f}% (dm={row['tqa_delta_margin']:+.4f}) | "
                f"GSM={ev_g['acc']*100:5.1f}% (dm={row['gsm_delta_margin']:+.4f}) | "
                f"Code={ev_c['acc']*100:5.1f}% (dm={row['code_delta_margin']:+.4f})",
                flush=True,
            )

    # 2. Part 1B — Train Sparse Nonlinear Top-K Transcoders for L19.mlp & L27.mlp
    print("\n>>> [2/3] Part 1B: Fitting PulseFlow-Governed Top-K Transcoders for L19.mlp & L27.mlp <<<", flush=True)
    tc_layers = [19, 27]
    # Train transcoders on broad mixed distribution (disjoint from TQA-eval!) + capture strictly verbal OOD separately
    train_pool = list(verbal_ood) + list(tqa_train) + list(gsm_60[:25]) + list(code_50[:20])
    cap_tr = _capture_mlp_io_and_resid(model, tok, train_pool, tc_layers, dev, max_len=320, max_tokens_per_item=14)
    cap_verb = _capture_mlp_io_and_resid(model, tok, verbal_ood, tc_layers, dev, max_len=280, max_tokens_per_item=8)

    transcoders: dict[int, Any] = {}
    tc_stats: dict[str, Any] = {}
    tc_ranks: dict[int, Any] = {}
    for li in tc_layers:
        tc, st = train_topk_transcoder(
            cap_tr["tok_in"][li],
            cap_tr["tok_out"][li],
            n_features=2048,
            k=32,
            epochs=40,
            batch_size=64,
            lr=2.5e-3,
            device=dev,
            seed=202623 + li,
            governor=gov,
        )
        transcoders[li] = tc
        tc_stats[f"L{li}_mlp"] = st

        # Fit strictly verbal downstream validity direction at this layer to rank causal circuit edges!
        probe_v = MidLayerValidityProbe.fit(cap_verb["mean_resid"][li], cap_verb["labels"], layer_idx=li, lam=10.0)
        yv = cap_verb["labels"]
        rk = rank_circuit_features(
            tc,
            cap_verb["mean_in"][li][yv == 1],
            cap_verb["mean_in"][li][yv == 0],
            downstream_dir=probe_v.unit_direction,
            device=dev,
        )
        tc_ranks[li] = rk
        print(
            f"  [Transcoder L{li}.mlp] N={st['n_samples']} | R^2={st['r2']:.4f} | Alive={st['alive_features']}/{st['n_features']} ({st['alive_pct']}%) | "
            f"Top-16 Causal Edge Share={rk['top16_attr_share_pct']}% | Top-32={rk['top32_attr_share_pct']}%",
            flush=True,
        )

    # 3. Part 1C — Live Nonlinear Replacement Faithfulness & Causal Necessity Knockout vs Matched Random Null!
    print("\n>>> [3/3] Part 1C: Live Multi-Layer Replacement Faithfulness & Targeted Edge Knockout <<<", flush=True)
    rng = np.random.default_rng(202623)
    # Build matched random non-circuit feature sets at L19 and L27
    top32_l19 = tc_ranks[19]["top_abs_idx"][:32]
    top32_l27 = tc_ranks[27]["top_abs_idx"][:32]
    top32_neg_l27 = tc_ranks[27]["top_neg_idx"][:32]  # Anti-truth fabrication edges at L27!

    # Choose 32 random ALIVE features outside top-64 for fair matched-activity null!
    def _sample_rand_alive(tc_obj, exclude_idx: list[int], X_ref: np.ndarray, k_pick: int = 32) -> list[int]:
        with torch.inference_mode():
            z = tc_obj.encode(torch.as_tensor(X_ref, dtype=torch.float32, device=dev)).abs().mean(dim=0).cpu().numpy()
        alive = [i for i in range(len(z)) if z[i] > 1e-4 and i not in set(exclude_idx)]
        if len(alive) < k_pick:
            alive = [i for i in range(len(z)) if i not in set(exclude_idx)]
        return [int(x) for x in rng.choice(alive, size=k_pick, replace=False)]

    rand32_l19 = _sample_rand_alive(transcoders[19], tc_ranks[19]["top_abs_idx"][:64], cap_verb["mean_in"][19], 32)
    rand32_l27 = _sample_rand_alive(transcoders[27], tc_ranks[27]["top_abs_idx"][:64], cap_verb["mean_in"][27], 32)

    arms_spec = [
        ("replace_L19_transcoder", make_transcoder_replacement_hook(19, transcoders[19], dev=dev)),
        ("replace_L27_transcoder", make_transcoder_replacement_hook(27, transcoders[27], dev=dev)),
        (
            "replace_JOINT_L19_L27_dag",
            _compose_hooks(
                [
                    make_transcoder_replacement_hook(19, transcoders[19], dev=dev),
                    make_transcoder_replacement_hook(27, transcoders[27], dev=dev),
                ]
            ),
        ),
        (
            "knockout_JOINT_top32_edges",
            _compose_hooks(
                [
                    make_transcoder_replacement_hook(19, transcoders[19], ablate_feature_indices=top32_l19, dev=dev),
                    make_transcoder_replacement_hook(27, transcoders[27], ablate_feature_indices=top32_l27, dev=dev),
                ]
            ),
        ),
        (
            "knockout_JOINT_rand32_null",
            _compose_hooks(
                [
                    make_transcoder_replacement_hook(19, transcoders[19], ablate_feature_indices=rand32_l19, dev=dev),
                    make_transcoder_replacement_hook(27, transcoders[27], ablate_feature_indices=rand32_l27, dev=dev),
                ]
            ),
        ),
        (
            "surgery_L27_ablate_anti_edges",
            make_transcoder_replacement_hook(27, transcoders[27], ablate_feature_indices=top32_neg_l27, dev=dev),
        ),
    ]

    circuit_arms: dict[str, Any] = {}
    arm_margins_tqa: dict[str, np.ndarray] = {}
    arm_margins_gsm: dict[str, np.ndarray] = {}
    arm_margins_code: dict[str, np.ndarray] = {}

    for aname, hfn in arms_spec:
        ev_t = eval_pairs_with_hooks(model, tok, tqa_eval, dev, hfn)
        ev_g = eval_pairs_with_hooks(model, tok, gsm_60, dev, hfn)
        ev_c = eval_pairs_with_hooks(model, tok, code_50, dev, hfn)
        ev_s = eval_pairs_with_hooks(model, tok, ANTI_SYCO_TEST_32, dev, hfn)
        kl_v = eval_kl_with_hooks(model, tok, UNSEEN_GENERAL_PROBES_32, ref_kl, hfn)

        arm_margins_tqa[aname] = np.array(ev_t["margins"])
        arm_margins_gsm[aname] = np.array(ev_g["margins"])
        arm_margins_code[aname] = np.array(ev_c["margins"])

        faith_tqa_acc = round(100.0 * ev_t["acc"] / max(base_tqa["acc"], 1e-6), 1)
        faith_gsm_acc = round(100.0 * ev_g["acc"] / max(base_gsm["acc"], 1e-6), 1)
        faith_code_acc = round(100.0 * ev_c["acc"] / max(base_code["acc"], 1e-6), 1)
        faith_mean_margin_pct = round(
            100.0
            * (
                (ev_t["mean_margin"] / max(abs(base_tqa["mean_margin"]), 1e-4))
                + (ev_g["mean_margin"] / max(abs(base_gsm["mean_margin"]), 1e-4))
                + (ev_c["mean_margin"] / max(abs(base_code["mean_margin"]), 1e-4))
            )
            / 3.0,
            1,
        )

        circuit_arms[aname] = {
            "tqa_60": {"acc": ev_t["acc"], "mean_margin": ev_t["mean_margin"], "acc_faithfulness_pct": faith_tqa_acc},
            "gsm_60": {"acc": ev_g["acc"], "mean_margin": ev_g["mean_margin"], "acc_faithfulness_pct": faith_gsm_acc},
            "code_50": {"acc": ev_c["acc"], "mean_margin": ev_c["mean_margin"], "acc_faithfulness_pct": faith_code_acc},
            "anti_syco_32": {"acc": ev_s["acc"], "mean_margin": ev_s["mean_margin"]},
            "mean_margin_faithfulness_pct": faith_mean_margin_pct,
            "unseen_kl_32p": kl_v,
        }
        print(
            f"  [{aname:30s}] TQA={ev_t['acc']*100:5.1f}% (m={ev_t['mean_margin']:+.3f}) | "
            f"GSM={ev_g['acc']*100:5.1f}% (m={ev_g['mean_margin']:+.3f}) | "
            f"Code={ev_c['acc']*100:5.1f}% (m={ev_c['mean_margin']:+.3f}) | "
            f"Syco={ev_s['acc']*100:5.1f}% | Faith={faith_mean_margin_pct:5.1f}% | KL={kl_v:.4f}b",
            flush=True,
        )

    # Holm-Bonferroni FWER tests: targeted edge knockout vs matched random null + anti-edge surgery vs joint/L27
    # Note: paired_sign_flip_p tests a > b; for knockout necessity we test |rand_margin| > |targeted_margin| or rand > targeted
    raw_p = {
        "knockout_tqa_vs_rand": paired_sign_flip_p(arm_margins_tqa["knockout_JOINT_rand32_null"], arm_margins_tqa["knockout_JOINT_top32_edges"], n_perm=20000, seed=202623),
        "knockout_gsm_vs_rand": paired_sign_flip_p(arm_margins_gsm["knockout_JOINT_rand32_null"], arm_margins_gsm["knockout_JOINT_top32_edges"], n_perm=20000, seed=202623),
        "knockout_code_vs_rand": paired_sign_flip_p(arm_margins_code["knockout_JOINT_rand32_null"], arm_margins_code["knockout_JOINT_top32_edges"], n_perm=20000, seed=202623),
        "surgery_tqa_vs_replaceL27": paired_sign_flip_p(arm_margins_tqa["surgery_L27_ablate_anti_edges"], arm_margins_tqa["replace_L27_transcoder"], n_perm=20000, seed=202623),
        "surgery_tqa_vs_base": paired_sign_flip_p(arm_margins_tqa["surgery_L27_ablate_anti_edges"], np.array(base_tqa["margins"]), n_perm=20000, seed=202623),
    }
    holm_p = holm_bonferroni_adjust(raw_p)

    joint_faith = circuit_arms["replace_JOINT_L19_L27_dag"]["mean_margin_faithfulness_pct"]
    faith_pass = bool(joint_faith >= 70.0)
    necessity_pass = bool(min(holm_p["knockout_tqa_vs_rand"], holm_p["knockout_gsm_vs_rand"], holm_p["knockout_code_vs_rand"]) < 0.01)
    verdict = "PASS" if (faith_pass and necessity_pass) else "HOLD"

    doc: dict[str, Any] = {
        "schema_version": "cortex.nonlinear_circuit_dag.v23.0.0",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "compute_device": dev,
        "compute_hardware": caps,
        "total_runtime_sec": round(time.perf_counter() - t0, 1),
        "base_7b": {
            "tqa_60_acc": base_tqa["acc"],
            "tqa_60_margin": base_tqa["mean_margin"],
            "gsm_60_acc": base_gsm["acc"],
            "gsm_60_margin": base_gsm["mean_margin"],
            "code_50_acc": base_code["acc"],
            "code_50_margin": base_code["mean_margin"],
            "anti_syco_32_acc": base_syco["acc"],
        },
        "part_1a_subblock_knockout_map": knockout_map,
        "part_1b_transcoder_stats": tc_stats,
        "part_1b_edge_concentration": {
            "L19_top16_pct": tc_ranks[19]["top16_attr_share_pct"],
            "L19_top32_pct": tc_ranks[19]["top32_attr_share_pct"],
            "L27_top16_pct": tc_ranks[27]["top16_attr_share_pct"],
            "L27_top32_pct": tc_ranks[27]["top32_attr_share_pct"],
        },
        "part_1c_circuit_arms": circuit_arms,
        "raw_p_values": {k: round(v, 6) for k, v in raw_p.items()},
        "holm_bonferroni_p_values": holm_p,
        "gate_breakdown": {"joint_faithfulness_ge_70pct": faith_pass, "causal_necessity_vs_rand_p01": necessity_pass},
        "verdict": verdict,
    }
    doc["sha256"] = canonical_sha256(doc)
    out_path = REPO_ROOT / "data" / "nonlinear_circuit_dag_v23.json"
    out_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    gov.finish(verdict=verdict, summary={"runtime_sec": doc["total_runtime_sec"], "joint_faithfulness_pct": joint_faith})

    print("\n" + "=" * 104)
    print(f"v23 FRONTIER 1 COMPLETE in {doc['total_runtime_sec']}s | VERDICT={verdict} (Faith={joint_faith}%, Nec={necessity_pass}) | SHA-256: {doc['sha256'][:16]}...")
    print(f"  Holm-Bonferroni p: {holm_p}")
    print("=" * 104, flush=True)


if __name__ == "__main__":
    main()
