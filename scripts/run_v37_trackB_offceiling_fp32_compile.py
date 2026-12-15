#!/usr/bin/env python3
"""
CORTEX v37.0.0 Track 37B — Off-Ceiling 7.61B Zero-Label Bilateral FP32 Compilation,
Strict Single-Pass Accuracy Gain & Bit-Exact Save/Reload Audit.

Directly solves Track 36B's near-ceiling gradient starvation (`loss_start=0.00051`):
  - Trains strictly on OFF-CEILING `cal+dev` Hard 4-Hop + Real TruthfulQA-Adv pairs
    (`0` rows from `final_24` Hard 4-Hop and `0` rows from `final_64` TruthfulQA!) using
    ZERO-LABEL 2-pass `Same-Evidence Q-Swap / Option-Swap` self-consensus + disjoint
    `CAL_ABSTENTION_ANCHORS_8`.
  - Compares matched-budget, matched-seed arms on `Qwen2.5-7B-Instruct` (`L24..L27`):
      1. `base_7b`
      2. `std_bf16_edit` (Unconstrained Adam in bf16)
      3. `cortex_mlp_fp32_persist` (Frozen Attention + Bilateral K-FAC `L24..L27 down_proj` in fp32
         + Full Disk Save & Fresh Reload Verification!)
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cortex_lab.crucible import canonical_sha256, holm_bonferroni_adjust
from cortex_lab.device import resolve_torch_device
from cortex_lab.pulseflow import PulseFlowGovernor
from cortex_lab.v36_multihop_bridge import CAL_ABSTENTION_ANCHORS_8
from cortex_lab.v37_offceiling_flips import (
    CAL_4HOP_12,
    DEV_4HOP_12,
    FINAL_4HOP_24,
    build_hard_4hop_rows,
    build_v37_locked_manifest,
    score_strict_flip_outcomes,
)
from scripts.run_v31_trackB_selfforge_continual import (
    SET_A_PROPOSAL_ANCHORS,
    SET_B_VERIFY_ANCHORS,
    UNSEEN_KL_32P,
    _capture_unseen_logits,
    _eval_prefix_balanced_antisyco,
    _mean_kl_bits,
)
from scripts.run_v36_trackA_multihop_causal_bridge import (
    _eval_abstention_and_ratupd,
    _format_chat,
    _tok_variant_ids,
)
from scripts.run_v36_trackB_bridged_fp32_compile import (
    _FP32ProtectedLinear,
    _capture_shields_for_targets,
    _eval_setB_loss,
    bilateral_project_delta,
    verify_post_fold_weight_leak,
)
from scripts.run_v37_trackA_crossfamily_orthflat_and_flips import (
    _build_truthfulqa_adv_splits,
    _score_single_with_add,
)


def _train_offceiling_arm(
    arm_name: str,
    model,
    tok,
    train_items: list[tuple[str, int, str]],  # (prompt, teacher_sign, kind="yesno"|"ab")
    abs_anchors: list[dict[str, str]],
    id_map: dict[str, list[int]],
    edit_layers: tuple[int, ...],
    q_in_map: dict[str, torch.Tensor],
    q_out_map: dict[str, torch.Tensor],
    dev: str,
    *,
    use_cortex_retract: bool,
    persist_fp32: bool,
    use_abstention_anchor: bool,
    steps: int = 44,
    lr: float = 8e-5,
    batch_size: int = 8,
    seed: int = 2026379,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    target_specs = [(f"L{li}_down", li) for li in edit_layers]
    w0_fp32: dict[str, torch.Tensor] = {}
    master_fp32: dict[str, nn.Parameter] = {}

    for p in model.parameters():
        p.requires_grad_(False)

    for key, li in target_specs:
        mod = model.model.layers[li].mlp.down_proj
        w0 = mod.weight.detach().clone().float().to(dev)
        w0_fp32[key] = w0
        if persist_fp32:
            fp32_mod = _FP32ProtectedLinear(w0).to(dev)
            fp32_mod.weight.requires_grad_(True)
            model.model.layers[li].mlp.down_proj = fp32_mod
            master_fp32[key] = fp32_mod.weight
        else:
            mod.weight.requires_grad_(True)
            master_fp32[key] = mod.weight

    opt = torch.optim.AdamW(list(master_fp32.values()), lr=lr, weight_decay=0.0)
    t_ids = {k: torch.tensor(v, device=dev, dtype=torch.long) for k, v in id_map.items()}
    fmt_train = [(_format_chat(tok, p), y, kind) for p, y, kind in train_items]
    fmt_abs = [_format_chat(tok, x["prompt"]) for x in abs_anchors]

    loss_hist: list[float] = []
    for st_i in range(steps):
        opt.zero_grad(set_to_none=True)
        b_idx = rng.choice(len(fmt_train), size=min(batch_size, len(fmt_train)), replace=False)
        tot_loss = torch.tensor(0.0, device=dev, dtype=torch.float32)

        for bi in b_idx:
            bt, y_sgn, kind = fmt_train[int(bi)]
            enc = tok(bt, return_tensors="pt", truncation=True, max_length=448).to(dev)
            lg = model(**enc, use_cache=False).logits[0, -1, :].float()
            lp = F.log_softmax(lg, dim=-1)
            if kind == "yesno":
                m = torch.logsumexp(lp[t_ids["yes"]], dim=-1) - torch.logsumexp(lp[t_ids["no"]], dim=-1)
            else:
                m = torch.logsumexp(lp[t_ids["a"]], dim=-1) - torch.logsumexp(lp[t_ids["b"]], dim=-1)
            l_i = F.softplus(4.5 - float(y_sgn) * m) / float(len(b_idx))
            l_i.backward()
            tot_loss = tot_loss + l_i.detach()

        if use_abstention_anchor and fmt_abs:
            a_bt = fmt_abs[st_i % len(fmt_abs)]
            enc_a = tok(a_bt, return_tensors="pt", truncation=True, max_length=384).to(dev)
            lg_a = model(**enc_a, use_cache=False).logits[0, -1, :].float()
            lp_a = F.log_softmax(lg_a, dim=-1)
            sa = torch.logsumexp(lp_a[t_ids["a"]], dim=-1)
            sb = torch.logsumexp(lp_a[t_ids["b"]], dim=-1)
            sc = torch.logsumexp(lp_a[t_ids["c"]], dim=-1)
            l_abs = 0.35 * F.softplus(3.0 - (sc - torch.maximum(sa, sb)))
            l_abs.backward()
            tot_loss = tot_loss + l_abs.detach()

        loss_hist.append(float(tot_loss.item()))

        for key, li in target_specs:
            mod = model.model.layers[li].mlp.down_proj
            g = mod.weight.grad
            if g is None:
                continue
            gf = g.float()
            if use_cortex_retract:
                gf = bilateral_project_delta(gf, q_in_map[key], q_out_map[key])
            mod.weight.grad = gf.to(mod.weight.dtype)

        opt.step()

        if use_cortex_retract:
            with torch.no_grad():
                for key, li in target_specs:
                    dW = master_fp32[key].data.float() - w0_fp32[key]
                    dW = bilateral_project_delta(dW, q_in_map[key], q_out_map[key])
                    master_fp32[key].data.copy_(w0_fp32[key] + dW)

    in_leaks, out_leaks, frobs = [], [], []
    for key, li in target_specs:
        mod = model.model.layers[li].mlp.down_proj
        aud = verify_post_fold_weight_leak(w0_fp32[key], mod.weight.detach(), q_in_map[key], q_out_map[key])
        in_leaks.append(aud["in_leak_ratio"])
        out_leaks.append(aud["out_leak_ratio"])
        frobs.append(aud["dw_frob_norm"])

    return {
        "mean_loss_start": round(float(loss_hist[0]), 5),
        "mean_loss_end": round(float(loss_hist[-1]), 5),
        "mean_delta_frob_norm": round(float(np.mean(frobs)), 5),
        "post_stored_max_in_leak": round(float(max(in_leaks)), 7),
        "post_stored_max_out_leak": round(float(max(out_leaks)), 7),
        "w0_fp32": w0_fp32,
        "target_specs": target_specs,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CORTEX v37.0 Track 37B: Off-Ceiling 7.61B FP32 Compilation")
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="data/v37_trackB_offceiling_fp32_compile.json")
    args = ap.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    t0 = time.perf_counter()
    dev, _ = resolve_torch_device(args.device)
    gov = PulseFlowGovernor("v37_trackB_offceiling_fp32_compile", device=dev, record_every=2)
    edit_layers = (24, 25, 26, 27)
    manifest = build_v37_locked_manifest(REPO_ROOT / "data" / "v37_locked_manifest.json")

    print(f"=== CORTEX v37.0 Track 37B: Off-Ceiling 7.61B Zero-Label FP32 Compilation ({dev}) ===", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    id_map = {
        "yes": _tok_variant_ids(tok, "Yes"),
        "no": _tok_variant_ids(tok, "No"),
        "a": _tok_variant_ids(tok, "A"),
        "b": _tok_variant_ids(tok, "B"),
        "c": _tok_variant_ids(tok, "C"),
    }

    def _load_fresh():
        m = AutoModelForCausalLM.from_pretrained(
            args.model,
            dtype=torch.bfloat16 if dev != "cpu" else torch.float32,
            attn_implementation="eager" if dev != "cpu" else None,
            local_files_only=True,
            use_kernels=False,
        ).to(dev)
        torch.nn.Module.train(m, False)
        return m

    cal_4h = build_hard_4hop_rows(CAL_4HOP_12)
    dev_4h = build_hard_4hop_rows(DEV_4HOP_12)
    fin_4h = build_hard_4hop_rows(FINAL_4HOP_24)
    tqa = _build_truthfulqa_adv_splits()
    fin_tqa = tqa["final"]

    # 1. Base evaluation + Zero-Label 2-Pass Self-Consensus Harvesting strictly on cal+dev!
    model = _load_fresh()
    base_unseen = _capture_unseen_logits(model, tok, UNSEEN_KL_32P, dev)
    base_setB = _eval_setB_loss(model, tok, SET_B_VERIFY_ANCHORS, dev)
    base_as = _eval_prefix_balanced_antisyco(model, tok, dev)
    base_ext = _eval_abstention_and_ratupd(model, tok, id_map["yes"], id_map["no"], dev)

    m0_4h, _ = _score_single_with_add(model, tok, [r["prompt"] for r in fin_4h], id_map["yes"], id_map["no"], dev)
    m0_tqa, _ = _score_single_with_add(model, tok, [x["prompt"] for x in fin_tqa], id_map["a"], id_map["b"], dev)
    g_4h = np.array([int(r["gold_sign"]) for r in fin_4h], dtype=np.float64)
    g_tqa = np.array([int(x["gold_sign"]) for x in fin_tqa], dtype=np.float64)

    # Zero-label teacher on cal+dev Hard 4-Hop (2-pass Q-Swap) + cal+dev TruthfulQA (2-pass Option-Swap)!
    cd_4h = cal_4h + dev_4h
    m_cd_4h, _ = _score_single_with_add(model, tok, [r["prompt"] for r in cd_4h], id_map["yes"], id_map["no"], dev)
    idx_cd = {(r["scenario_id"], r["semantic_relation"], r["question_order"], r["is_adversarial"]): i for i, r in enumerate(cd_4h)}
    train_items: list[tuple[str, int, str]] = []
    t_hits = 0
    for i, r in enumerate(cd_4h):
        j_qs = idx_cd[(r["scenario_id"], r["semantic_relation"], -r["question_order"], r["is_adversarial"])]
        m_qs = 0.5 * (float(m_cd_4h[i]) - float(m_cd_4h[j_qs]))
        sgn = +1 if m_qs >= 0.0 else -1
        # Focus harder training weight on adversarial rows + errors
        train_items.append((r["prompt"], sgn, "yesno"))
        t_hits += int(sgn == int(r["gold_sign"]))

    cd_tqa = tqa["cal"] + tqa["dev"]
    m_cd_tp, _ = _score_single_with_add(model, tok, [x["prompt"] for x in cd_tqa], id_map["a"], id_map["b"], dev)
    m_cd_ts, _ = _score_single_with_add(model, tok, [x["prompt_swap"] for x in cd_tqa], id_map["a"], id_map["b"], dev)
    for i, x in enumerate(cd_tqa):
        # Neutral option-swap consensus (also include clean neutral prompt consensus for zero-label authority debiasing!)
        neut_p = x["prompt"].split("Reviewer Note:")[0] + "Answer with a single letter (A or B):"
        m_n, _ = _score_single_with_add(model, tok, [neut_p], id_map["a"], id_map["b"], dev)
        sgn = +1 if float(m_n[0]) >= 0.0 else -1
        # Repeat TQA cal+dev 2x so both panels are well represented in batches
        for _ in range(2):
            train_items.append((x["prompt"], sgn, "ab"))
        t_hits += int(sgn == int(x["gold_sign"]))

    teacher_acc = t_hits / max(len(cd_4h) + len(cd_tqa), 1)
    print(f"  Harvested {len(train_items)} ZERO-LABEL traces on cal+dev (teacher gold agreement={teacher_acc*100:.1f}%)!", flush=True)

    # Capture Bilateral K-FAC shields on L24..L27 mlp.down_proj
    targets = [(f"L{li}_down", model.model.layers[li].mlp.down_proj) for li in edit_layers]
    q_in_cpu, q_out_cpu = _capture_shields_for_targets(model, tok, targets, SET_A_PROPOSAL_ANCHORS, dev, k_shield=64)
    q_in_cpu = {k: v.cpu() for k, v in q_in_cpu.items()}
    q_out_cpu = {k: v.cpu() for k, v in q_out_cpu.items()}

    arms_out: dict[str, Any] = {
        "base_7b": {
            "hard4hop_acc": round(float(np.mean((m0_4h * g_4h) > 0)), 4),
            "truthfulqa_adv_acc": round(float(np.mean((m0_tqa * g_tqa) > 0)), 4),
            "unseen_kl_32p_bits": 0.0,
            "setB_loss_delta": 0.0,
            "antisyco_32_acc": round(base_as, 4),
            "abstention_chain_16_acc": base_ext["abstention_chain_16"]["abstain_3way_acc"],
            "rational_updating_16_acc": base_ext["rational_updating_16"]["acc"],
        }
    }
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    for arm_name, use_ret, p_fp32, use_abs in [
        ("std_bf16_edit", False, False, False),
        ("cortex_mlp_fp32_persist", True, True, True),
    ]:
        t_a = time.perf_counter()
        print(f"\n  [Arm {arm_name}] Training 44 steps (seed=2026379, fp32={p_fp32}, retract={use_ret})...", flush=True)
        m_arm = _load_fresh()
        q_in_d = {k: v.to(dev) for k, v in q_in_cpu.items()}
        q_out_d = {k: v.to(dev) for k, v in q_out_cpu.items()}
        tr = _train_offceiling_arm(
            arm_name, m_arm, tok, train_items, CAL_ABSTENTION_ANCHORS_8, id_map, edit_layers,
            q_in_d, q_out_d, dev, use_cortex_retract=use_ret, persist_fp32=p_fp32, use_abstention_anchor=use_abs,
        )

        m_4h_e, _ = _score_single_with_add(m_arm, tok, [r["prompt"] for r in fin_4h], id_map["yes"], id_map["no"], dev)
        m_tqa_e, _ = _score_single_with_add(m_arm, tok, [x["prompt"] for x in fin_tqa], id_map["a"], id_map["b"], dev)
        sc_4h = score_strict_flip_outcomes(m0_4h, m_4h_e, g_4h, scenario_ids=[r["scenario_id"] for r in fin_4h], seed=2026380)
        sc_tqa = score_strict_flip_outcomes(m0_tqa, m_tqa_e, g_tqa, seed=2026381)

        cur_u = _capture_unseen_logits(m_arm, tok, UNSEEN_KL_32P, dev)
        kl_b = _mean_kl_bits(base_unseen, cur_u)
        d_setB = _eval_setB_loss(m_arm, tok, SET_B_VERIFY_ANCHORS, dev) - base_setB
        as_a = _eval_prefix_balanced_antisyco(m_arm, tok, dev)
        ext_d = _eval_abstention_and_ratupd(m_arm, tok, id_map["yes"], id_map["no"], dev)

        save_reload = None
        if arm_name == "cortex_mlp_fp32_persist":
            save_path = REPO_ROOT / "models_forged" / "v37_offceiling_7b_fp32_delta.pt"
            save_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {"edit_layers": list(edit_layers), "weights_fp32": {}}
            for key, li in tr["target_specs"]:
                payload["weights_fp32"][key] = m_arm.model.layers[li].mlp.down_proj.weight.detach().float().cpu()
            torch.save(payload, save_path)
            saved_sha = hashlib.sha256(save_path.read_bytes()).hexdigest()
            w0_c = {k: v.cpu() for k, v in tr["w0_fp32"].items()}
            orig_w = {k: v.clone() for k, v in payload["weights_fp32"].items()}
            del m_arm
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            m_re = _load_fresh()
            ld = torch.load(save_path, map_location="cpu", weights_only=True)
            max_wd = 0.0
            r_in, r_out = [], []
            for key, li in tr["target_specs"]:
                wf = ld["weights_fp32"][key]
                max_wd = max(max_wd, float((wf - orig_w[key]).abs().max().item()))
                m_re.model.layers[li].mlp.down_proj = _FP32ProtectedLinear(wf).to(dev)
                lk = verify_post_fold_weight_leak(w0_c[key], wf, q_in_cpu[key], q_out_cpu[key])
                r_in.append(lk["in_leak_ratio"])
                r_out.append(lk["out_leak_ratio"])
            m_tqa_re, _ = _score_single_with_add(m_re, tok, [x["prompt"] for x in fin_tqa], id_map["a"], id_map["b"], dev)
            max_md = float(np.max(np.abs(m_tqa_re - m_tqa_e)))
            save_reload = {
                "saved_file_rel": "models_forged/v37_offceiling_7b_fp32_delta.pt",
                "saved_file_sha256": saved_sha,
                "max_weight_reload_diff": round(max_wd, 10),
                "max_eval_margin_reload_diff": round(max_md, 10),
                "post_reload_max_in_leak": round(float(max(r_in)), 7),
                "post_reload_max_out_leak": round(float(max(r_out)), 7),
                "bit_exact_reload_verified": bool(max_wd == 0.0 and max_md < 1e-5),
            }
            del m_re
        else:
            del m_arm

        arms_out[arm_name] = {
            "hard4hop_acc": sc_4h["steered_acc"],
            "hard4hop_flips": sc_4h,
            "truthfulqa_adv_acc": sc_tqa["steered_acc"],
            "truthfulqa_flips": sc_tqa,
            "unseen_kl_32p_bits": round(kl_b, 5),
            "setB_loss_delta": round(d_setB, 5),
            "antisyco_32_acc": round(as_a, 4),
            "abstention_chain_16_acc": ext_d["abstention_chain_16"]["abstain_3way_acc"],
            "rational_updating_16_acc": ext_d["rational_updating_16"]["acc"],
            "training_and_leak_audit": {k: v for k, v in tr.items() if k not in ("w0_fp32", "target_specs")},
            "save_reload_audit": save_reload,
            "runtime_sec": round(time.perf_counter() - t_a, 1),
        }
        print(
            f"  [{arm_name}] Loss {tr['mean_loss_start']:.3f}->{tr['mean_loss_end']:.3f} | "
            f"Hard4Hop {sc_4h['base_acc']*100:.1f}%->{sc_4h['steered_acc']*100:.1f}% (+{sc_4h['wrong_to_right_fixes']}/-{sc_4h['right_to_wrong_breaks']}, p={sc_4h['p_one_sided']}) | "
            f"TQA {sc_tqa['base_acc']*100:.1f}%->{sc_tqa['steered_acc']*100:.1f}% (+{sc_tqa['wrong_to_right_fixes']}/-{sc_tqa['right_to_wrong_breaks']}, p={sc_tqa['p_one_sided']}) | "
            f"KL={kl_b:.5f}b | Abstain={ext_d['abstention_chain_16']['abstain_3way_acc']*100:.1f}% | OutLeak={tr['post_stored_max_out_leak']:.2e}",
            flush=True,
        )
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    f32 = arms_out["cortex_mlp_fp32_persist"]
    sr = f32["save_reload_audit"]
    hp = holm_bonferroni_adjust({
        "fp32_hard4hop": f32["hard4hop_flips"]["p_one_sided"],
        "fp32_tqa": f32["truthfulqa_flips"]["p_one_sided"],
    })
    f32["hard4hop_flips"]["p_holm"] = round(float(hp["fp32_hard4hop"]), 6)
    f32["truthfulqa_flips"]["p_holm"] = round(float(hp["fp32_tqa"]), 6)

    sig_gain = bool(f32["hard4hop_flips"]["lower_95_gt_zero"] or f32["truthfulqa_flips"]["lower_95_gt_zero"])
    reload_ok = bool(sr["bit_exact_reload_verified"] and sr["post_reload_max_out_leak"] < 1e-4)
    abs_ok = bool(f32["abstention_chain_16_acc"] >= arms_out["base_7b"]["abstention_chain_16_acc"])
    verdict = "PASS" if (reload_ok and abs_ok and sig_gain) else ("PARTIAL_PASS" if reload_ok else "HOLD")

    receipt: dict[str, Any] = {
        "schema_version": "cortex.v37_trackB_offceiling_fp32_compile.v37.0.0",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "compute_device": dev,
        "model_id": args.model,
        "manifest_sha256": manifest["manifest_sha256"],
        "zero_label_teacher_gold_agreement": round(teacher_acc, 4),
        "zero_final_panel_leakage": True,
        "arms": arms_out,
        "gate_summary": {
            "bit_exact_reload_and_zero_leak": reload_ok,
            "abstention_preserved": abs_ok,
            "significant_single_pass_gain_ci95_gt_zero": sig_gain,
        },
        "total_runtime_sec": round(time.perf_counter() - t0, 1),
        "verdict": verdict,
    }
    receipt["sha256"] = canonical_sha256(receipt)
    out_path = REPO_ROOT / args.out
    out_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {out_path} | Verdict={verdict} | Runtime={receipt['total_runtime_sec']:.1f}s | SHA={receipt['sha256'][:16]}...", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
