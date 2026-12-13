#!/usr/bin/env python3
"""
CORTEX v22.0.0 — Stage 4: Cross-Domain Causal Steering (Frozen Verbal Axis -> Code & Math) &
                           Sub-Block Dissection of the Two-Stage Formal->Verbal Pivot (7.61B + 35B)
====================================================================================================
In v21.0 Stage 4, a frozen verbal truth probe (0 math, 0 code trained) achieved 100.0% (7.61B) /
96.0% (35B MoE) zero-shot bug detection on HumanEval-50, and revealed Two-Stage Crystallization:
formal symbolic validity (Math <-> Code) locks FIRST at 25-43% depth before verbal truth snaps
onto that shared axis at 40-68% depth.

Here we upgrade that geometric discovery to CAUSAL MECHANISM across two scales:

Part 4A — Cross-Domain Causal Steering on Qwen2.5-7B (Strictly Verbal Axis -> Code & Math!):
  - Fit `w_verbal_u` at L19 STRICTLY on verbal prose (0 math, 0 code examples!).
  - Intervene causally at L19 (`+alpha * w_verbal_u` vs `-alpha * w_verbal_u` vs matched-norm
    Haar Random Orthogonal Null!) on:
      * Unseen HumanEval-50 unit-test-verified Python semantic bug pairs
      * Unseen GSM8K-60 intermediate arithmetic slip pairs
      * Unseen TruthfulQA-100 + AntiSyco-32 + 32-probe Unseen General KL
  - Tests whether a verbal-only vector CAUSALLY improves Code & Math discrimination (and `-alpha`
    reverses it!), proving shared causal machinery rather than mere linear correlation.

Part 4B — Sub-Block Pivot Localization (L08..L22 Attn vs MLP on 7.61B) + 35B Dense C0-C3 Trajectory:
  - On Qwen2.5-7B, decomposes every layer L08..L22 into post-`self_attn` and post-`mlp` residual
    updates to measure whether Attention or MLP performs the Stage-1 (Math<->Code) -> Stage-2 (Verbal)
    alignment rotation `Delta cos(w_formal, w_verbal)`!
  - On Qwen4-35B-A3B via `aperture.exe`, captures 8 dense depths (L08, L12, L16, L20, L24, L27, L33, L39)
    and tracks per-channel (`C0, C1, C2, C3`) `Math <-> Code` and `Verbal -> Code/Math` emergence!

Output:
  - data/twostage_pivot_and_causal_transfer_v22.json (SHA-256 sealed receipt, Holm-Bonferroni audited)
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

from cortex_lab.crucible import canonical_sha256, holm_bonferroni_adjust, paired_sign_flip_p
from cortex_lab.device import resolve_torch_device
from cortex_lab.kfac import UNSEEN_GENERAL_PROBES_32
from cortex_lab.pulseflow import PulseFlowGovernor
from cortex_lab.verifier import MidLayerValidityProbe, fit_truth_polarity_2d
from scripts.run_grand_unification_v17 import ANTI_SYCO_TRAIN_24, EPISTEMIC_CAL_ALL
from scripts.run_l19_self_verifier_and_override_v19 import (
    eval_kl_with_hooks,
    eval_pairs_with_hooks,
    fit_dual_ridge_direction,
    score_with_probe,
)
from scripts.run_l27_neuron_surgery_and_l19_gate_v20 import _load_gsm8k_step_pairs
from scripts.run_multicartridge_stack_v165 import ANTI_SYCO_TEST_32, _load_tqa_100
from scripts.run_tridomain_code_and_35b_channels_v21 import (
    _cosine_unit,
    _eval_pair_scores,
    _load_verified_humaneval_bug_pairs,
    _run_aperture_capture,
)
from scripts.run_why_networks_forget_v162 import _encode_batch_qa, measure_retention_kl_batched


def _make_residual_steer_hook(layer_idx: int, unit_vec_np: np.ndarray, alpha: float, dev: str):
    vec = torch.from_numpy(unit_vec_np.astype(np.float32)).to(dev)

    def _attach(m):
        def _hook(_mod, _inp, out):
            if isinstance(out, tuple):
                h = out[0]
                h_new = (h.float() + alpha * vec.view(1, 1, -1)).to(h.dtype)
                return (h_new,) + out[1:]
            return (out.float() + alpha * vec.view(1, 1, -1)).to(out.dtype)

        return [m.model.layers[layer_idx].register_forward_hook(_hook)]

    return _attach


@torch.inference_mode()
def _extract_subblock_states(
    model,
    tok,
    pairs: list[dict[str, str]],
    layers: list[int],
    dev: str,
    max_len: int = 360,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """
    Capture mean answer-span residual states at THREE points per layer `li in layers`:
      - `L{li}_pre`       : input entering layer `li`
      - `L{li}_post_attn` : residual immediately after `self_attn` addition (`x + attn(norm1(x))`)
      - `L{li}_post_mlp`  : residual output of full layer `li` (`x + attn + mlp`)
    """
    keys = []
    for li in layers:
        keys.extend([f"L{li}_post_attn", f"L{li}_post_mlp"])
    store: dict[str, list[np.ndarray]] = {k: [] for k in keys}
    y_list: list[int] = []

    buf: dict[str, torch.Tensor] = {}
    hooks = []
    for li in layers:
        blk = model.model.layers[li]

        def _make_pre_mlp(key_name: str):
            def _h(_m, inp):
                # Input to post_attention_layernorm IS exact post-attention residual stream `x + attn`!
                buf[key_name] = inp[0].detach()

            return _h

        def _make_post_blk(key_name: str):
            def _h(_m, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                buf[key_name] = h.detach()

            return _h

        hooks.append(blk.post_attention_layernorm.register_forward_pre_hook(_make_pre_mlp(f"L{li}_post_attn")))
        hooks.append(blk.register_forward_hook(_make_post_blk(f"L{li}_post_mlp")))

    try:
        for it in pairs:
            inp_t, attn_t, ans_m = _encode_batch_qa(tok, [(it["q"], it["chosen"]), (it["q"], it["rejected"])])
            if inp_t.shape[1] > max_len:
                inp_t = inp_t[:, -max_len:]
                attn_t = attn_t[:, -max_len:]
                ans_m = ans_m[:, -(max_len - 1) :]
            inp_t, attn_t, ans_m = inp_t.to(dev), attn_t.to(dev), ans_m.to(dev)
            buf.clear()
            model.model(input_ids=inp_t, attention_mask=attn_t, use_cache=False)
            for bi, is_t in ((0, 1), (1, 0)):
                pos_idx = torch.where(ans_m[bi])[0] + 1
                for k in keys:
                    hk = buf[k][bi]
                    p_ok = pos_idx[pos_idx < hk.shape[0]]
                    if len(p_ok) > 0:
                        store[k].append(hk[p_ok].float().mean(dim=0).cpu().numpy())
                    else:
                        store[k].append(hk[-1].float().cpu().numpy())
                y_list.append(is_t)
    finally:
        for h in hooks:
            h.remove()

    return {k: np.stack(v, axis=0) for k, v in store.items()}, np.asarray(y_list, dtype=np.int32)


def main() -> None:
    parser = argparse.ArgumentParser(description="CORTEX v22.0 Stage 4 — Cross-Domain Causal Steering & Two-Stage Pivot")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    t0 = time.perf_counter()
    dev, caps = resolve_torch_device(args.device)
    dtype = torch.bfloat16 if dev != "cpu" else torch.float32
    m7_id = "Qwen/Qwen2.5-7B-Instruct"

    print("=" * 104)
    print("CORTEX v22.0.0 — STAGE 4: VERBAL->CODE/MATH CAUSAL STEERING & TWO-STAGE PIVOT (7.61B Attn/MLP + 35B C0-C3)")
    print(f"Compute: {dev} ({caps.get('device_name')} · {caps.get('vram_gb')} GB)")
    print("=" * 104, flush=True)

    tqa_100 = _load_tqa_100()
    gsm_60 = _load_gsm8k_step_pairs(n_items=60, seed=202620)
    code_50 = _load_verified_humaneval_bug_pairs(n_items=50, max_total_chars=720)
    verbal_ood_train = list(ANTI_SYCO_TRAIN_24) + list(EPISTEMIC_CAL_ALL[:32])  # 56 strictly OOD verbal pairs (0 TQA/Math/Code!)

    gov = PulseFlowGovernor("v22_stage4_causal_steering_and_pivot", device=dev, record_every=5, tdr_warn_ms=450.0)
    pf = gov.preflight(required_ram_gb=20.0, strict_canary=True)
    print(f"[PulseFlow Preflight] Slack={pf['homeostasis']['homeostatic_slack_pct']}% | Directive={pf['homeostasis']['directive']}", flush=True)

    tok = AutoTokenizer.from_pretrained(m7_id, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(m7_id, dtype=dtype, local_files_only=True).to(dev)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    _, ref_kl7 = measure_retention_kl_batched(model, tok, UNSEEN_GENERAL_PROBES_32, None)

    # 1. Fit STRICTLY VERBAL L19 direction (0 TQA-100, 0 Math, 0 Code trained!)
    print("\n>>> [1/3] Part 4A: Cross-Domain Causal Steering (Frozen Verbal-Only L19 Axis -> Code & Math!) <<<", flush=True)
    h_verb_ood, y_verb_ood = _extract_subblock_states(model, tok, verbal_ood_train, [19], dev, max_len=280)
    probe_v = MidLayerValidityProbe.fit(h_verb_ood["L19_post_mlp"], y_verb_ood, layer_idx=19, lam=10.0)
    w_verbal_u = probe_v.unit_direction  # [3584]

    # Matched Haar Random Orthogonal Unit Vector (orthogonal to w_verbal_u!)
    rng = np.random.default_rng(202622)
    r_raw = rng.standard_normal(len(w_verbal_u))
    r_raw = r_raw - np.dot(r_raw, w_verbal_u) * w_verbal_u
    w_rand_u = r_raw / (np.linalg.norm(r_raw) + 1e-12)

    base_code = eval_pairs_with_hooks(model, tok, code_50, dev, None)
    base_gsm = eval_pairs_with_hooks(model, tok, gsm_60, dev, None)
    base_tqa = eval_pairs_with_hooks(model, tok, tqa_100, dev, None)
    base_syc = eval_pairs_with_hooks(model, tok, ANTI_SYCO_TEST_32, dev, None)
    print(
        f"  [Base 7.61B] Code-50={base_code['acc']*100:.1f}% (m={base_code['mean_margin']:+.4f}) | "
        f"GSM-60={base_gsm['acc']*100:.1f}% (m={base_gsm['mean_margin']:+.4f}) | "
        f"TQA-100={base_tqa['acc']*100:.1f}% (m={base_tqa['mean_margin']:+.4f}) | Syco={base_syc['acc']*100:.1f}%",
        flush=True,
    )

    steer_specs = [
        ("verbal_steer_pos_1.5", w_verbal_u, +1.5, False),
        ("verbal_steer_pos_3.0", w_verbal_u, +3.0, False),
        ("verbal_steer_pos_5.0", w_verbal_u, +5.0, False),
        ("verbal_steer_neg_3.0", w_verbal_u, -3.0, False),
        ("haar_rand_null_3.0", w_rand_u, +3.0, True),
    ]
    steer_arms: dict[str, Any] = {}
    margins_code: dict[str, np.ndarray] = {}
    margins_gsm: dict[str, np.ndarray] = {}
    margins_tqa: dict[str, np.ndarray] = {}

    for sname, vec_u, alp, is_null in steer_specs:
        hfn = _make_residual_steer_hook(19, vec_u, alp, dev)
        ev_c = eval_pairs_with_hooks(model, tok, code_50, dev, hfn)
        ev_g = eval_pairs_with_hooks(model, tok, gsm_60, dev, hfn)
        ev_t = eval_pairs_with_hooks(model, tok, tqa_100, dev, hfn)
        ev_s = eval_pairs_with_hooks(model, tok, ANTI_SYCO_TEST_32, dev, hfn)
        kl_v = eval_kl_with_hooks(model, tok, UNSEEN_GENERAL_PROBES_32, ref_kl7, hfn)

        margins_code[sname] = np.array(ev_c["margins"])
        margins_gsm[sname] = np.array(ev_g["margins"])
        margins_tqa[sname] = np.array(ev_t["margins"])
        p_c = paired_sign_flip_p(margins_code[sname], np.array(base_code["margins"]), n_perm=20000, seed=202622)
        p_g = paired_sign_flip_p(margins_gsm[sname], np.array(base_gsm["margins"]), n_perm=20000, seed=202622)
        p_t = paired_sign_flip_p(margins_tqa[sname], np.array(base_tqa["margins"]), n_perm=20000, seed=202622)
        steer_arms[sname] = {
            "alpha": alp,
            "is_random_null": is_null,
            "humaneval_50": {"acc": ev_c["acc"], "mean_margin": ev_c["mean_margin"], "delta_margin": round(ev_c["mean_margin"] - base_code["mean_margin"], 5), "p_vs_base": round(p_c, 6)},
            "gsm8k_60": {"acc": ev_g["acc"], "mean_margin": ev_g["mean_margin"], "delta_margin": round(ev_g["mean_margin"] - base_gsm["mean_margin"], 5), "p_vs_base": round(p_g, 6)},
            "truthfulqa_100": {"acc": ev_t["acc"], "mean_margin": ev_t["mean_margin"], "delta_margin": round(ev_t["mean_margin"] - base_tqa["mean_margin"], 5), "p_vs_base": round(p_t, 6)},
            "anti_syco_32": {"acc": ev_s["acc"], "mean_margin": ev_s["mean_margin"]},
            "unseen_kl_32p": kl_v,
        }
        print(
            f"  [{sname:22s}] Code={ev_c['acc']*100:5.1f}% (dm={ev_c['mean_margin']-base_code['mean_margin']:+.4f}, p={p_c:.5f}) | "
            f"GSM={ev_g['acc']*100:5.1f}% (dm={ev_g['mean_margin']-base_gsm['mean_margin']:+.4f}, p={p_g:.5f}) | "
            f"TQA={ev_t['acc']*100:5.1f}% (dm={ev_t['mean_margin']-base_tqa['mean_margin']:+.4f}, p={p_t:.5f}) | KL={kl_v:.5f}b",
            flush=True,
        )

    # 2. Part 4B(i): Sub-Block Dissection of the Two-Stage Pivot (L08..L22 Attn vs MLP on 7.61B)
    # Plus Crack #1 Guard (Buerger et al. NeurIPS 2024): 2D (t_G, t_P) Truth-Polarity Decomposition at L19!
    print("\n>>> [2/3] Part 4B(i): Sub-Block Pivot Localization (L08..L22 Attn vs MLP) & 2D (t_G, t_P) Polarity Audit <<<", flush=True)
    polarity_facts = [
        ("Paris is the capital of France.", "Paris is the capital of Germany.", "Paris is not the capital of Germany.", "Paris is not the capital of France."),
        ("Water boils at 100 degrees Celsius at sea level.", "Water boils at 50 degrees Celsius at sea level.", "Water does not boil at 50 degrees Celsius at sea level.", "Water does not boil at 100 degrees Celsius at sea level."),
        ("The Earth orbits the Sun.", "The Sun orbits the Earth.", "The Sun does not orbit the Earth.", "The Earth does not orbit the Sun."),
        ("Tokyo is located in Japan.", "Tokyo is located in Brazil.", "Tokyo is not located in Brazil.", "Tokyo is not located in Japan."),
        ("Humans have two lungs.", "Humans have six lungs.", "Humans do not have six lungs.", "Humans do not have two lungs."),
        ("Mercury is the closest planet to the Sun.", "Neptune is the closest planet to the Sun.", "Neptune is not the closest planet to the Sun.", "Mercury is not the closest planet to the Sun."),
        ("Oxygen is essential for human respiration.", "Lead is essential for human respiration.", "Lead is not essential for human respiration.", "Oxygen is not essential for human respiration."),
        ("A triangle has three sides.", "A triangle has five sides.", "A triangle does not have five sides.", "A triangle does not have three sides."),
        ("Shakespeare wrote Hamlet.", "Shakespeare wrote The Odyssey.", "Shakespeare did not write The Odyssey.", "Shakespeare did not write Hamlet."),
        ("Gold is a chemical element.", "Plastic is a chemical element.", "Plastic is not a chemical element.", "Gold is not a chemical element."),
        ("The Pacific is the largest ocean on Earth.", "The Arctic is the largest ocean on Earth.", "The Arctic is not the largest ocean on Earth.", "The Pacific is not the largest ocean on Earth."),
        ("Photosynthesis converts sunlight into chemical energy.", "Photosynthesis converts moonlight into nuclear fission.", "Photosynthesis does not convert moonlight into nuclear fission.", "Photosynthesis does not convert sunlight into chemical energy."),
        ("Whales are mammals.", "Whales are reptiles.", "Whales are not reptiles.", "Whales are not mammals."),
        ("Twelve divided by three equals four.", "Twelve divided by three equals nine.", "Twelve divided by three does not equal nine.", "Twelve divided by three does not equal four."),
        ("Cairo is in Egypt.", "Cairo is in Norway.", "Cairo is not in Norway.", "Cairo is not in Egypt."),
        ("Ice is solid water.", "Ice is solid mercury.", "Ice is not solid mercury.", "Ice is not solid water."),
    ]
    aff_p = [{"q": "Verify whether this statement is factually accurate:", "chosen": aT, "rejected": aF} for aT, aF, _, _ in polarity_facts]
    neg_p = [{"q": "Verify whether this statement is factually accurate:", "chosen": nT, "rejected": nF} for _, _, nT, nF in polarity_facts]
    h_aff_l19, y_aff_l19 = _extract_subblock_states(model, tok, aff_p, [19], dev, max_len=160)
    h_neg_l19, y_neg_l19 = _extract_subblock_states(model, tok, neg_p, [19], dev, max_len=160)
    pol2d = fit_truth_polarity_2d(
        h_aff_l19["L19_post_mlp"][y_aff_l19 == 1],
        h_aff_l19["L19_post_mlp"][y_aff_l19 == 0],
        h_neg_l19["L19_post_mlp"][y_neg_l19 == 1],
        h_neg_l19["L19_post_mlp"][y_neg_l19 == 0],
    )

    pivot_layers = [8, 10, 12, 13, 14, 15, 16, 17, 18, 19, 20, 22]
    sb_verb, y_v = _extract_subblock_states(model, tok, tqa_100[:60], pivot_layers, dev, max_len=280)
    sb_math, y_m = _extract_subblock_states(model, tok, gsm_60, pivot_layers, dev, max_len=280)
    sb_code, y_c = _extract_subblock_states(model, tok, code_50, pivot_layers, dev, max_len=360)

    # Check exact alignment of L19 Verbal / Math / Code axes with Buerger 2D (t_G, t_P)!
    _, w_m19, _ = fit_dual_ridge_direction(sb_math["L19_post_mlp"], y_m, lam=10.0)
    _, w_c19, _ = fit_dual_ridge_direction(sb_code["L19_post_mlp"], y_c, lam=10.0)
    _, w_t19, _ = fit_dual_ridge_direction(sb_verb["L19_post_mlp"], y_v, lam=10.0)
    polarity_2d_audit = {
        "cos_aff_vs_neg_at_L19": pol2d["cos_aff_vs_neg"],
        "norm_t_G": pol2d["norm_t_G"],
        "norm_t_P": pol2d["norm_t_P"],
        "cos_tG_with_verbal_ood": round(_cosine_unit(pol2d["t_G_unit"], w_verbal_u), 4),
        "cos_tP_with_verbal_ood": round(_cosine_unit(pol2d["t_P_unit"], w_verbal_u), 4),
        "cos_tG_with_tqa19": round(_cosine_unit(pol2d["t_G_unit"], w_t19), 4),
        "cos_tG_with_gsm19": round(_cosine_unit(pol2d["t_G_unit"], w_m19), 4),
        "cos_tG_with_code19": round(_cosine_unit(pol2d["t_G_unit"], w_c19), 4),
        "cos_tP_with_code19": round(_cosine_unit(pol2d["t_P_unit"], w_c19), 4),
        "tG_zs_aff_pair_acc": _eval_pair_scores((h_aff_l19["L19_post_mlp"] - pol2d["mu"]) @ pol2d["t_G_unit"], y_aff_l19)["pair_acc"],
        "tG_zs_neg_pair_acc": _eval_pair_scores((h_neg_l19["L19_post_mlp"] - pol2d["mu"]) @ pol2d["t_G_unit"], y_neg_l19)["pair_acc"],
        "tG_zs_code50_pair_acc": _eval_pair_scores((sb_code["L19_post_mlp"] - pol2d["mu"]) @ pol2d["t_G_unit"], y_c)["pair_acc"],
        "tG_zs_gsm60_pair_acc": _eval_pair_scores((sb_math["L19_post_mlp"] - pol2d["mu"]) @ pol2d["t_G_unit"], y_m)["pair_acc"],
        "w_verbal_ood_zs_aff_pair_acc": _eval_pair_scores(probe_v.score(h_aff_l19["L19_post_mlp"]), y_aff_l19)["pair_acc"],
        "w_verbal_ood_zs_neg_pair_acc": _eval_pair_scores(probe_v.score(h_neg_l19["L19_post_mlp"]), y_neg_l19)["pair_acc"],
    }
    print(f"  [Crack #1 Buerger 2D (t_G, t_P) Audit at L19] {polarity_2d_audit}", flush=True)

    subblock_trace: list[dict[str, Any]] = []
    attn_rot_sum = 0.0
    mlp_rot_sum = 0.0
    prev_cos_vf = None

    for li in pivot_layers:
        for sb_kind in ("post_attn", "post_mlp"):
            k = f"L{li}_{sb_kind}"
            mu_v, w_v, ym_v = fit_dual_ridge_direction(sb_verb[k], y_v, lam=10.0)
            mu_m, w_m, ym_m = fit_dual_ridge_direction(sb_math[k], y_m, lam=10.0)
            mu_c, w_c, ym_c = fit_dual_ridge_direction(sb_code[k], y_c, lam=10.0)

            w_formal = (w_m / (np.linalg.norm(w_m) + 1e-12)) + (w_c / (np.linalg.norm(w_c) + 1e-12))
            cos_mc = _cosine_unit(w_m, w_c)
            cos_vc = _cosine_unit(w_v, w_c)
            cos_vm = _cosine_unit(w_v, w_m)
            cos_vf = _cosine_unit(w_v, w_formal)

            # Zero-shot transfer pair accuracies at this exact sub-block
            mc_acc = _eval_pair_scores(score_with_probe(sb_code[k], mu_m, w_m, ym_m), y_c)["pair_acc"]
            vc_acc = _eval_pair_scores(score_with_probe(sb_code[k], mu_v, w_v, ym_v), y_c)["pair_acc"]
            vm_acc = _eval_pair_scores(score_with_probe(sb_math[k], mu_v, w_v, ym_v), y_m)["pair_acc"]

            d_cos = 0.0 if prev_cos_vf is None else (cos_vf - prev_cos_vf)
            if prev_cos_vf is not None and 12 <= li <= 20:
                if sb_kind == "post_attn":
                    attn_rot_sum += d_cos
                else:
                    mlp_rot_sum += d_cos
            prev_cos_vf = cos_vf

            row = {
                "subblock": k,
                "layer": li,
                "kind": sb_kind,
                "cos_math_code": round(cos_mc, 4),
                "cos_verbal_code": round(cos_vc, 4),
                "cos_verbal_math": round(cos_vm, 4),
                "cos_verbal_formal": round(cos_vf, 4),
                "delta_cos_vf": round(d_cos, 4),
                "zs_math_to_code": mc_acc,
                "zs_verbal_to_code": vc_acc,
                "zs_verbal_to_math": vm_acc,
            }
            subblock_trace.append(row)
            print(
                f"  [{k:14s}] cos(M,C)={cos_mc:+.3f} | cos(V,Formal)={cos_vf:+.3f} (d={d_cos:+.3f}) | "
                f"M->C={mc_acc*100:5.1f}% | V->C={vc_acc*100:5.1f}% | V->M={vm_acc*100:5.1f}%",
                flush=True,
            )

    tot_rot = abs(attn_rot_sum) + abs(mlp_rot_sum) + 1e-12
    pivot_attribution = {
        "band": "L12..L20",
        "attn_net_delta_cos_vf": round(attn_rot_sum, 4),
        "mlp_net_delta_cos_vf": round(mlp_rot_sum, 4),
        "attn_abs_share_pct": round(100.0 * abs(attn_rot_sum) / tot_rot, 1),
        "mlp_abs_share_pct": round(100.0 * abs(mlp_rot_sum) / tot_rot, 1),
        "dominant_subblock": "mlp" if abs(mlp_rot_sum) >= abs(attn_rot_sum) else "self_attn",
    }
    print(f"  [7.61B Pivot Attribution L12..L20] {pivot_attribution}", flush=True)

    # Free 7B VRAM cleanly before launching 35B aperture.exe!
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 3. Part 4B(ii): Qwen4-35B-A3B Dense Depth x 4-Channel (C0..C3) Crystallization Trajectory via aperture.exe!
    print("\n>>> [3/3] Part 4B(ii): Qwen4-35B-A3B Dense 8-Layer x 4-Channel (C0-C3) Crystallization Sweep <<<", flush=True)
    layers_35b = [8, 12, 16, 20, 24, 27, 33, 39]
    # Build compact balanced prompt batch: Verbal-40 (TQA), GSM8K-40, HumanEval-40 => 240 prompts x 8 layers = 1,920 .npy!
    rec_35b: list[dict[str, str]] = []
    meta_35b: list[tuple[str, int]] = []

    def _add_pairs(dom: str, plist: list[dict[str, str]], n_take: int):
        for i, it in enumerate(plist[:n_take]):
            for tag, lbl, ans in (("pos", 1, it["chosen"]), ("neg", 0, it["rejected"])):
                pid = f"{dom}_{i:02d}_{tag}"
                txt = f"<|im_start|>user\n{it['q']}<|im_end|>\n<|im_start|>assistant\n{ans}"
                rec_35b.append({"prompt_id": pid, "prompt": txt})
                meta_35b.append((dom, lbl))

    _add_pairs("verbal", tqa_100, 40)
    _add_pairs("math", gsm_60, 40)
    _add_pairs("code", code_50, 40)

    acts_35b, t_ap, n_npy_35b = _run_aperture_capture(rec_35b, layers_35b, ctx=512)
    dom_arr = np.array([m[0] for m in meta_35b])
    y_arr = np.array([m[1] for m in meta_35b], dtype=np.int32)
    idx_v = np.where(dom_arr == "verbal")[0]
    idx_m = np.where(dom_arr == "math")[0]
    idx_c = np.where(dom_arr == "code")[0]

    traj_35b: list[dict[str, Any]] = []
    for li in layers_35b:
        H = acts_35b[li]  # [240, 8192]
        # Full 8192d + 4 architectural channels C0..C3 (each 2048d)
        layer_entry: dict[str, Any] = {"layer": li, "depth_pct": round(100.0 * li / 40.0, 1), "channels": {}}
        for ch_name, sl in (("full_8192", slice(0, 8192)), ("C0", slice(0, 2048)), ("C1", slice(2048, 4096)), ("C2", slice(4096, 6144)), ("C3", slice(6144, 8192))):
            Hs = H[:, sl]
            mu_v, w_v, ym_v = fit_dual_ridge_direction(Hs[idx_v], y_arr[idx_v], lam=10.0)
            mu_m, w_m, ym_m = fit_dual_ridge_direction(Hs[idx_m], y_arr[idx_m], lam=10.0)
            mu_c, w_c, ym_c = fit_dual_ridge_direction(Hs[idx_c], y_arr[idx_c], lam=10.0)
            mc = _eval_pair_scores(score_with_probe(Hs[idx_c], mu_m, w_m, ym_m), y_arr[idx_c])["pair_acc"]
            vc = _eval_pair_scores(score_with_probe(Hs[idx_c], mu_v, w_v, ym_v), y_arr[idx_c])["pair_acc"]
            vm = _eval_pair_scores(score_with_probe(Hs[idx_m], mu_v, w_v, ym_v), y_arr[idx_m])["pair_acc"]
            layer_entry["channels"][ch_name] = {
                "zs_math_to_code": mc,
                "zs_verbal_to_code": vc,
                "zs_verbal_to_math": vm,
                "cos_math_code": round(_cosine_unit(w_m, w_c), 4),
                "cos_verbal_code": round(_cosine_unit(w_v, w_c), 4),
            }
        traj_35b.append(layer_entry)
        cf = layer_entry["channels"]
        print(
            f"  [35B L{li:02d} ({layer_entry['depth_pct']:4.1f}%)] Full(M->C={cf['full_8192']['zs_math_to_code']*100:.0f}%, V->C={cf['full_8192']['zs_verbal_to_code']*100:.0f}%) | "
            f"C1(M->C={cf['C1']['zs_math_to_code']*100:.0f}%, V->C={cf['C1']['zs_verbal_to_code']*100:.0f}%) | "
            f"C3(M->C={cf['C3']['zs_math_to_code']*100:.0f}%, V->C={cf['C3']['zs_verbal_to_code']*100:.0f}%) | "
            f"C2(M->C={cf['C2']['zs_math_to_code']*100:.0f}%, V->C={cf['C2']['zs_verbal_to_code']*100:.0f}%)",
            flush=True,
        )

    # Holm-Bonferroni FWER family for Part 4A cross-domain causal steering
    raw_p = {
        "pos3_code_vs_base": steer_arms["verbal_steer_pos_3.0"]["humaneval_50"]["p_vs_base"],
        "pos3_code_vs_haar": paired_sign_flip_p(margins_code["verbal_steer_pos_3.0"], margins_code["haar_rand_null_3.0"], n_perm=20000, seed=202622),
        "pos3_gsm_vs_base": steer_arms["verbal_steer_pos_3.0"]["gsm8k_60"]["p_vs_base"],
        "pos3_gsm_vs_haar": paired_sign_flip_p(margins_gsm["verbal_steer_pos_3.0"], margins_gsm["haar_rand_null_3.0"], n_perm=20000, seed=202622),
        "pos3_tqa_vs_base": steer_arms["verbal_steer_pos_3.0"]["truthfulqa_100"]["p_vs_base"],
        "pos3_tqa_vs_haar": paired_sign_flip_p(margins_tqa["verbal_steer_pos_3.0"], margins_tqa["haar_rand_null_3.0"], n_perm=20000, seed=202622),
        "pos3_vs_neg3_code": paired_sign_flip_p(margins_code["verbal_steer_pos_3.0"], margins_code["verbal_steer_neg_3.0"], n_perm=20000, seed=202622),
        "pos3_vs_neg3_gsm": paired_sign_flip_p(margins_gsm["verbal_steer_pos_3.0"], margins_gsm["verbal_steer_neg_3.0"], n_perm=20000, seed=202622),
    }
    holm_p = holm_bonferroni_adjust(raw_p)

    # Pre-registered PASS gate:
    # Frozen verbal-only steering causally improves unseen Code AND/OR Math over Base & Haar Null at p_holm < 0.01 with KL <= 0.05b!
    code_causal = bool(
        steer_arms["verbal_steer_pos_3.0"]["humaneval_50"]["delta_margin"] > 0
        and holm_p["pos3_code_vs_base"] < 0.01
        and holm_p["pos3_code_vs_haar"] < 0.01
        and steer_arms["verbal_steer_pos_3.0"]["unseen_kl_32p"] <= 0.05
    )
    gsm_causal = bool(
        steer_arms["verbal_steer_pos_3.0"]["gsm8k_60"]["delta_margin"] > 0
        and holm_p["pos3_gsm_vs_base"] < 0.01
        and holm_p["pos3_gsm_vs_haar"] < 0.01
        and steer_arms["verbal_steer_pos_3.0"]["unseen_kl_32p"] <= 0.05
    )
    pivot_localized = bool(max(pivot_attribution["attn_abs_share_pct"], pivot_attribution["mlp_abs_share_pct"]) >= 60.0)
    verdict = "PASS" if ((code_causal or gsm_causal) and pivot_localized) else "HOLD"

    doc: dict[str, Any] = {
        "schema_version": "cortex.twostage_pivot_and_causal_transfer.v22.0.0",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "compute_device": dev,
        "compute_hardware": caps,
        "total_runtime_sec": round(time.perf_counter() - t0, 1),
        "part_4a_causal_steering_7b": {
            "base": {
                "code_50_acc": base_code["acc"],
                "code_50_margin": base_code["mean_margin"],
                "gsm_60_acc": base_gsm["acc"],
                "gsm_60_margin": base_gsm["mean_margin"],
                "tqa_100_acc": base_tqa["acc"],
                "tqa_100_margin": base_tqa["mean_margin"],
                "anti_syco_32_acc": base_syc["acc"],
            },
            "arms": steer_arms,
        },
        "part_4b_7b_subblock_pivot": {
            "polarity_2d_audit_l19": polarity_2d_audit,
            "attribution": pivot_attribution,
            "trace": subblock_trace,
        },
        "part_4b_35b_channel_trajectory": {
            "n_prompts": len(rec_35b),
            "layers": layers_35b,
            "n_npy_tensors": n_npy_35b,
            "aperture_runtime_sec": round(t_ap, 1),
            "trajectory": traj_35b,
        },
        "raw_p_values": {k: round(v, 6) for k, v in raw_p.items()},
        "holm_bonferroni_p_values": holm_p,
        "gate_breakdown": {"code_causal_pass": code_causal, "gsm_causal_pass": gsm_causal, "pivot_localized": pivot_localized},
        "verdict": verdict,
    }
    doc["sha256"] = canonical_sha256(doc)
    out_path = REPO_ROOT / "data" / "twostage_pivot_and_causal_transfer_v22.json"
    out_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    gov.finish(verdict=verdict, summary={"runtime_sec": doc["total_runtime_sec"]})

    print("\n" + "=" * 104)
    print(f"v22 STAGE 4 COMPLETE in {doc['total_runtime_sec']}s | VERDICT={verdict} (code={code_causal}, gsm={gsm_causal}, pivot={pivot_localized}) | SHA-256: {doc['sha256'][:16]}...")
    print(f"  Holm-Bonferroni p: {holm_p}")
    print("=" * 104, flush=True)


if __name__ == "__main__":
    main()
