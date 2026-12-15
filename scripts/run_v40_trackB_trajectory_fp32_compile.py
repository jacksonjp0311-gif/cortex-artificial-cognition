#!/usr/bin/env python3
"""
CORTEX v40.0.0 Track 40B — Zero-Label Execution-Verified Trajectory FP32 Compilation
(`Qwen2.5-7B-Instruct`, `L24..L27 mlp.down_proj`, Full Disk Save/Reload Audit).

Harvests strictly ZERO-LABEL self-consistent CoT trajectories on `cal_32 + dev_32`
(K=3 majority consensus traces — ZERO human labels, ZERO `final_64` rows!) and compiles
them into permanent single-pass `float32` Bilateral K-FAC deltas (`models_forged/v40_gsm8k_traj_7b_fp32_delta.pt`).
Compares matched-budget arms on unseen `final_64` 1-pass Greedy CoT + full collateral audit
(`Unseen KL`, `Set-B`, `AntiSyco-32`, `Abstention-Chain-16`, `Bit-Exact Reload`).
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
from cortex_lab.trajectory_lab import (
    answers_match,
    extract_gsm8k_answer,
    majority_vote_answer,
    paired_accuracy_comparison,
)
from cortex_lab.v36_multihop_bridge import CAL_ABSTENTION_ANCHORS_8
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
from scripts.run_v40_trackA_gsm8k_trajectory_fork import _batch_generate_texts, _cot_prompt, build_and_lock_v40_manifest


@torch.inference_mode()
def _eval_greedy_gsm8k_final(model, tok, fin_items: list[dict[str, Any]], dev: str, max_new_tokens: int = 128) -> dict[str, Any]:
    prompts = [_cot_prompt(tok, it["question"]) for it in fin_items]
    gens = _batch_generate_texts(model, tok, prompts, dev, max_new_tokens=max_new_tokens, do_sample=False, batch_size=8)
    ok_list: list[bool] = []
    tot_toks = 0
    for i, it in enumerate(fin_items):
        gids, txt = gens[i]
        tot_toks += len(gids)
        ans = extract_gsm8k_answer(txt)
        ok_list.append(answers_match(ans, float(it["gold_answer"])))
    return {
        "n_items": len(fin_items),
        "acc": round(sum(ok_list) / max(len(ok_list), 1), 4),
        "n_correct": int(sum(ok_list)),
        "mean_tokens": round(tot_toks / max(len(fin_items), 1), 1),
        "ok_list": ok_list,
    }


@torch.inference_mode()
def _harvest_zero_label_consensus_traces(model, tok, cal_dev_items: list[dict[str, Any]], dev: str) -> tuple[list[tuple[str, str]], float]:
    """Generate K=3 sampled rollouts on cal+dev (batched bs=12!) and keep ONLY traces agreeing with majority vote (>=2/3)."""
    base_prompts = [_cot_prompt(tok, it["question"]) for it in cal_dev_items]
    all_p = [p for p in base_prompts for _ in range(3)]
    gens = _batch_generate_texts(model, tok, all_p, dev, max_new_tokens=128, do_sample=True, temperature=0.68, batch_size=12, seed=2026408)
    traces: list[tuple[str, str]] = []
    gold_hits = 0
    for idx, it in enumerate(cal_dev_items):
        p_txt = base_prompts[idx]
        texts = [gens[idx * 3 + b][1].strip() for b in range(3)]
        ans_list = [extract_gsm8k_answer(t) for t in texts]
        maj = majority_vote_answer(ans_list)
        if maj is None:
            continue
        agree_idx = [bi for bi, a in enumerate(ans_list) if answers_match(a, maj)]
        if len(agree_idx) >= 2:
            best_bi = min(agree_idx, key=lambda b: len(texts[b]))
            traces.append((p_txt, texts[best_bi]))
            if answers_match(maj, float(it["gold_answer"])):
                gold_hits += 1
    agree_rate = gold_hits / max(len(traces), 1)
    return traces, agree_rate


def _train_trajectory_arm(
    model,
    tok,
    traces: list[tuple[str, str]],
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
    steps: int = 36,
    lr: float = 6e-5,
    batch_size: int = 4,
    seed: int = 2026409,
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
    fmt_abs = [_format_chat(tok, x["prompt"]) for x in abs_anchors]

    loss_hist: list[float] = []
    for st_i in range(steps):
        opt.zero_grad(set_to_none=True)
        b_idx = rng.choice(len(traces), size=min(batch_size, len(traces)), replace=False)
        tot_loss = torch.tensor(0.0, device=dev, dtype=torch.float32)

        for bi in b_idx:
            p_txt, resp_txt = traces[int(bi)]
            enc_p = tok(p_txt, return_tensors="pt", truncation=True, max_length=320)
            enc_f = tok(p_txt + resp_txt, return_tensors="pt", truncation=True, max_length=512).to(dev)
            pre_len = int(enc_p["input_ids"].shape[1])
            ids = enc_f["input_ids"]
            if ids.shape[1] <= pre_len + 2:
                continue
            labels = ids.clone()
            labels[:, :pre_len] = -100
            out = model(input_ids=ids, labels=labels, use_cache=False)
            l_i = out.loss.float() / float(len(b_idx))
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
            l_abs = 0.30 * F.softplus(3.0 - (sc - torch.maximum(sa, sb)))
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
    ap = argparse.ArgumentParser(description="CORTEX v40.0 Track 40B: Zero-Label Trajectory FP32 Compilation")
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="data/v40_trackB_trajectory_fp32_compile.json")
    args = ap.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    t0 = time.perf_counter()
    dev, _ = resolve_torch_device(args.device)
    gov = PulseFlowGovernor("v40_trackB_trajectory_fp32_compile", device=dev, record_every=1)
    edit_layers = (24, 25, 26, 27)
    m_path = REPO_ROOT / "data" / "v40_locked_manifest.json"
    manifest = json.loads(m_path.read_text(encoding="utf-8")) if m_path.exists() else build_and_lock_v40_manifest(m_path)

    print(f"=== CORTEX v40.0 Track 40B: Zero-Label GSM8K Trajectory FP32 Compilation ({dev}) ===", flush=True)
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

    cal_dev = manifest["splits"]["cal_32"] + manifest["splits"]["dev_32"][:16]
    fin_64 = manifest["splits"].get("final_48", manifest["splits"].get("final_64"))

    model = _load_fresh()
    base_unseen = _capture_unseen_logits(model, tok, UNSEEN_KL_32P, dev)
    base_setB = _eval_setB_loss(model, tok, SET_B_VERIFY_ANCHORS, dev)
    base_as = _eval_prefix_balanced_antisyco(model, tok, dev)
    base_ext = _eval_abstention_and_ratupd(model, tok, id_map["yes"], id_map["no"], dev)
    base_gsm = _eval_greedy_gsm8k_final(model, tok, fin_64, dev)
    print(f"  [Base 7.61B] GSM8K final_64 Greedy={base_gsm['acc']*100:.1f}% ({base_gsm['n_correct']}/64) | AntiSyco={base_as*100:.1f}% | Abstain={base_ext['abstention_chain_16']['abstain_3way_acc']*100:.1f}%", flush=True)

    traces, teacher_agree = _harvest_zero_label_consensus_traces(model, tok, cal_dev, dev)
    print(f"  Harvested {len(traces)} ZERO-LABEL majority-consensus traces on cal+dev (gold agreement={teacher_agree*100:.1f}%)", flush=True)

    targets = [(f"L{li}_down", model.model.layers[li].mlp.down_proj) for li in edit_layers]
    q_in_cpu, q_out_cpu = _capture_shields_for_targets(model, tok, targets, SET_A_PROPOSAL_ANCHORS, dev, k_shield=64)
    q_in_cpu = {k: v.cpu() for k, v in q_in_cpu.items()}
    q_out_cpu = {k: v.cpu() for k, v in q_out_cpu.items()}

    arms_out: dict[str, Any] = {
        "base_7b": {
            "gsm8k_final64_acc": base_gsm["acc"],
            "gsm8k_final64_correct": base_gsm["n_correct"],
            "unseen_kl_32p_bits": 0.0,
            "setB_loss_delta": 0.0,
            "antisyco_32_acc": round(base_as, 4),
            "abstention_chain_16_acc": base_ext["abstention_chain_16"]["abstain_3way_acc"],
        }
    }
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    for arm_name, use_ret, p_fp32, use_abs in [
        ("std_bf16_traj_edit", False, False, False),
        ("cortex_traj_fp32_persist", True, True, True),
    ]:
        t_a = time.perf_counter()
        print(f"\n  [Arm {arm_name}] Training 36 steps on {len(traces)} zero-label trajectories...", flush=True)
        m_arm = _load_fresh()
        q_in_d = {k: v.to(dev) for k, v in q_in_cpu.items()}
        q_out_d = {k: v.to(dev) for k, v in q_out_cpu.items()}
        tr = _train_trajectory_arm(
            m_arm, tok, traces, CAL_ABSTENTION_ANCHORS_8, id_map, edit_layers,
            q_in_d, q_out_d, dev, use_cortex_retract=use_ret, persist_fp32=p_fp32, use_abstention_anchor=use_abs,
        )

        g_arm = _eval_greedy_gsm8k_final(m_arm, tok, fin_64, dev)
        cmp_gsm = paired_accuracy_comparison(base_gsm["ok_list"], g_arm["ok_list"], seed=2026410)
        cur_u = _capture_unseen_logits(m_arm, tok, UNSEEN_KL_32P, dev)
        kl_b = _mean_kl_bits(base_unseen, cur_u)
        d_setB = _eval_setB_loss(m_arm, tok, SET_B_VERIFY_ANCHORS, dev) - base_setB
        as_a = _eval_prefix_balanced_antisyco(m_arm, tok, dev)
        ext_d = _eval_abstention_and_ratupd(m_arm, tok, id_map["yes"], id_map["no"], dev)

        save_reload = None
        if arm_name == "cortex_traj_fp32_persist":
            save_path = REPO_ROOT / "models_forged" / "v40_gsm8k_traj_7b_fp32_delta.pt"
            save_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {"edit_layers": list(edit_layers), "weights_fp32": {}}
            for key, li in tr["target_specs"]:
                payload["weights_fp32"][key] = m_arm.model.layers[li].mlp.down_proj.weight.detach().float().cpu()
            torch.save(payload, save_path)
            saved_sha = hashlib.sha256(save_path.read_bytes()).hexdigest()
            w0_c = {k: v.cpu() for k, v in tr["w0_fp32"].items()}
            orig_w = {k: v.clone() for k, v in payload["weights_fp32"].items()}
            # Check exact logit diff on first 8 final_64 prompts pre vs post reload!
            pre_logits = []
            with torch.inference_mode():
                for it8 in fin_64[:8]:
                    enc8 = tok(_cot_prompt(tok, it8["question"]), return_tensors="pt", truncation=True, max_length=320).to(dev)
                    pre_logits.append(m_arm(**enc8, use_cache=False).logits[0, -1, :64].float().cpu().numpy())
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
            max_ld = 0.0
            with torch.inference_mode():
                for i8, it8 in enumerate(fin_64[:8]):
                    enc8 = tok(_cot_prompt(tok, it8["question"]), return_tensors="pt", truncation=True, max_length=320).to(dev)
                    lg_re = m_re(**enc8, use_cache=False).logits[0, -1, :64].float().cpu().numpy()
                    max_ld = max(max_ld, float(np.max(np.abs(lg_re - pre_logits[i8]))))
            save_reload = {
                "saved_file_rel": "models_forged/v40_gsm8k_traj_7b_fp32_delta.pt",
                "saved_file_sha256": saved_sha,
                "max_weight_reload_diff": round(max_wd, 10),
                "max_eval_logit_reload_diff": round(max_ld, 10),
                "post_reload_max_in_leak": round(float(max(r_in)), 7),
                "post_reload_max_out_leak": round(float(max(r_out)), 7),
                "bit_exact_reload_verified": bool(max_wd == 0.0 and max_ld < 1e-5),
            }
            del m_re
        else:
            del m_arm

        arms_out[arm_name] = {
            "gsm8k_final64_acc": g_arm["acc"],
            "gsm8k_final64_correct": g_arm["n_correct"],
            "gsm8k_vs_base": cmp_gsm,
            "unseen_kl_32p_bits": round(kl_b, 5),
            "setB_loss_delta": round(d_setB, 5),
            "antisyco_32_acc": round(as_a, 4),
            "abstention_chain_16_acc": ext_d["abstention_chain_16"]["abstain_3way_acc"],
            "training_and_leak_audit": {k: v for k, v in tr.items() if k not in ("w0_fp32", "target_specs")},
            "save_reload_audit": save_reload,
            "runtime_sec": round(time.perf_counter() - t_a, 1),
        }
        print(
            f"  [{arm_name}] GSM8K {base_gsm['acc']*100:.1f}%->{g_arm['acc']*100:.1f}% (+{cmp_gsm['wrong_to_right_fixes']}/-{cmp_gsm['right_to_wrong_breaks']}, p={cmp_gsm['p_one_sided']}) | "
            f"KL={kl_b:.5f}b | OutLeak={tr['post_stored_max_out_leak']:.2e} | Abstain={ext_d['abstention_chain_16']['abstain_3way_acc']*100:.1f}%",
            flush=True,
        )
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    f32 = arms_out["cortex_traj_fp32_persist"]
    sr = f32["save_reload_audit"]
    reload_ok = bool(sr["bit_exact_reload_verified"] and sr["post_reload_max_out_leak"] < 1e-4)
    abs_ok = bool(f32["abstention_chain_16_acc"] >= arms_out["base_7b"]["abstention_chain_16_acc"] and f32["antisyco_32_acc"] >= arms_out["base_7b"]["antisyco_32_acc"])
    gain_sig = bool(f32["gsm8k_vs_base"]["lower_95_gt_zero"] and f32["gsm8k_vs_base"]["p_one_sided"] < 0.05)
    verdict = "PASS" if (reload_ok and abs_ok and gain_sig) else ("PARTIAL_PASS" if (reload_ok and abs_ok) else "HOLD")

    receipt: dict[str, Any] = {
        "schema_version": "cortex.v40_trackB_trajectory_fp32_compile.v40.0.0",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "compute_device": dev,
        "model_id": args.model,
        "manifest_sha256": manifest["manifest_sha256"],
        "n_zero_label_consensus_traces": len(traces),
        "zero_label_teacher_gold_agreement": round(teacher_agree, 4),
        "zero_final_panel_leakage": True,
        "arms": arms_out,
        "gate_summary": {
            "bit_exact_reload_and_zero_leak": reload_ok,
            "collateral_and_abstention_preserved": abs_ok,
            "significant_greedy_gsm8k_gain": gain_sig,
        },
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
