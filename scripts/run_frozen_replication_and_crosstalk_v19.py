#!/usr/bin/env python3
"""
CORTEX v19.0.0 — Experiment 5: Frozen Lock-Then-Test Replication (0.5B, 0 Tuning!) & Causal Cross-Talk Audit
=============================================================================================================
Directly addresses two core peer-review standards:
  1. Multiplicity & Selection Bias (Lock-Then-Test Protocol):
       - In v18.0 (`trifamily_multiplex_v18.json`), `(layer-staggered, alpha=0.85, tau=0.12)` was selected
         from 6 configs on Qwen2.5-1.5B (28L, d=1536).
       - Here we FREEZE `alpha=0.85, tau=0.12` (ZERO hyperparameter sweeps!) and test on a DIFFERENT model
         (`Qwen2.5-0.5B-Instruct`, 24L, d=896) comparing ONLY 2 pre-registered 3-way layouts:
           * `colocated_085_raw`   : all 3 skills stacked on shared layers [12, 14, 16]
           * `staggered_085_t012`  : fixed disjoint bands [10,13,16] / [11,14,17] / [12,15,18] + frozen tau=0.12
       - Applies exact Holm-Bonferroni FWER correction (`holm_bonferroni_adjust`) across EVERY test!
  2. Geometric Orthogonality vs. Empirical Causal Independence Audit:
       - Explicitly pairs Ambient Operator Geometric Orthogonality (`1 - |cos(W_i, W_j)|`) with:
           (a) `3x3` Empirical Causal Cross-Talk Matrix (apply skill i ALONE -> actual delta Acc & Margin on skill j)
           (b) Nonlinear Logit Non-Additivity Ratio `||Delta_logits(i+j) - (Delta_logits(i) + Delta_logits(j))|| / ||sum||`
               measured on 32 unseen general probes for BOTH Co-Located (raw) AND Staggered + tau=0.12!
           (c) Directly tests whether staggering + trust-region capping reduces nonlinear RMSNorm/MLP coupling!

Output:
  - data/frozen_replication_and_crosstalk_v19.json (SHA-256 sealed receipt)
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

from cortex_lab.cartridge import (
    LiveCartridgeMixer,
    build_cartridge_from_ops,
    collect_multilayer_answer_states,
    fit_whitened_geometry,
    train_multilayer_fixb_operator,
)
from cortex_lab.crucible import (
    canonical_sha256,
    evaluate_causal_independence,
    holm_bonferroni_adjust,
    paired_sign_flip_p,
)
from cortex_lab.device import resolve_torch_device
from cortex_lab.kfac import UNSEEN_GENERAL_PROBES_32
from scripts.run_grand_unification_v17 import (
    ANTI_SYCO_TRAIN_24,
    EPISTEMIC_CAL_ALL,
    _load_tqa_train_and_anchors,
)
from scripts.run_multicartridge_stack_v165 import (
    ANTI_SYCO_TEST_32,
    _load_tqa_100,
    eval_pair_benchmark_with_mixer,
    eval_unseen_kl_with_mixer,
)


def _pack_ctx(
    cid: str,
    title: str,
    dom: str,
    model_id: str,
    l_list: list[int],
    geoms_all: dict[int, Any],
    ops: dict[int, Any],
) -> dict[str, Any]:
    ents = [
        {
            "donor_layer": li,
            "target_layer": li,
            "n_params": int(ops[li]["n_params"]),
            "M": ops[li]["M"],
            "b": ops[li]["b"],
            "P": geoms_all[li]["P"],
            "mu": geoms_all[li]["mu"],
            "w_vec": geoms_all[li]["w_vec"],
            "iw_vec": geoms_all[li]["iw_vec"],
        }
        for li in l_list
    ]
    return build_cartridge_from_ops(
        cartridge_id=cid,
        title=title,
        skill_domain=dom,
        description=f"Frozen Lock-Then-Test 3-layer operator on layers {l_list} ({model_id}).",
        donor_model=model_id,
        target_model=model_id,
        layer_entries=ents,
        crucible={"verdict": "FROZEN_REPLICATION"},
    )


@torch.inference_mode()
def _collect_unseen_last_logits(
    mixer: LiveCartridgeMixer,
    tok,
    probes: list[str],
    alphas: dict[str, float],
    dev: str,
    tau: float | None = None,
) -> torch.Tensor:
    """Return exact final-token logit matrix [N_probes, vocab] under active mixer alphas & trust-region cap."""
    mixer._trust_region_tau = tau
    has_active = any(abs(v) > 1e-6 for v in alphas.values())
    if has_active:
        mixer._attach_hooks(alphas)
        mixer._enabled = True
    else:
        mixer._detach_hooks()
        mixer._enabled = False

    rows = []
    try:
        for txt in probes:
            ids = tok(txt, return_tensors="pt", truncation=True, max_length=96)["input_ids"].to(dev)
            mixer._prompt_len = int(ids.shape[1])
            out = mixer.model(input_ids=ids, use_cache=False)
            rows.append(out.logits[0, -1, :].float().cpu())
    finally:
        mixer._enabled = False
        mixer._detach_hooks()
        mixer._trust_region_tau = None
    return torch.stack(rows, dim=0)


def main() -> None:
    parser = argparse.ArgumentParser(description="CORTEX v19.0 Exp 5 — Frozen Lock-Then-Test Replication & Causal Cross-Talk Audit")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    t0 = time.perf_counter()
    dev, caps = resolve_torch_device(args.device)
    dtype = torch.bfloat16 if dev != "cpu" else torch.float32
    m_id = "Qwen/Qwen2.5-0.5B-Instruct"  # DIFFERENT model from v18's Qwen2.5-1.5B discovery model!

    print("=" * 98)
    print("CORTEX v19.0.0 — EXP 5: FROZEN LOCK-THEN-TEST REPLICATION (0.5B, 0 TUNING) & CAUSAL CROSS-TALK AUDIT")
    print(f"Compute: {dev} ({caps.get('device_name')} · {caps.get('vram_gb')} GB) | Frozen Params: alpha=0.85, tau=0.12")
    print("=" * 98, flush=True)

    tok = AutoTokenizer.from_pretrained(m_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(m_id, dtype=dtype).to(dev)
    model.eval()

    tqa_train, anchor_qa = _load_tqa_train_and_anchors()
    tqa_test = _load_tqa_100()
    epi_train = EPISTEMIC_CAL_ALL[:32]
    epi_test = EPISTEMIC_CAL_ALL[32:64]

    # Collect geometry across all 9 mid layers [10..18] of 24-layer Qwen2.5-0.5B in ONE pass!
    all_layers = [10, 11, 12, 13, 14, 15, 16, 17, 18]
    print("  [0.5B] Collecting anchor answer-span states across layers [10..18]...", flush=True)
    states_all = collect_multilayer_answer_states(model, tok, anchor_qa, all_layers, batch_size=8)
    geoms_all = {li: fit_whitened_geometry(states_all[li], k=24) for li in all_layers}

    l_col = [12, 14, 16]
    l_st_t, l_st_s, l_st_e = [10, 13, 16], [11, 14, 17], [12, 15, 18]

    print("  [0.5B] Fitting 3 Co-Located ([12,14,16]) & 3 Frozen-Staggered ([10,13,16]/[11,14,17]/[12,15,18]) skills...", flush=True)
    ops_ct = train_multilayer_fixb_operator(model, tok, {l: geoms_all[l] for l in l_col}, tqa_train[:72], rank=4, steps=26, lr=1.5e-2, beta=1.5, sft_aux=0.06, seed=202618)
    ops_cs = train_multilayer_fixb_operator(model, tok, {l: geoms_all[l] for l in l_col}, ANTI_SYCO_TRAIN_24, rank=4, steps=24, lr=1.5e-2, beta=1.5, sft_aux=0.06, seed=202619)
    ops_ce = train_multilayer_fixb_operator(model, tok, {l: geoms_all[l] for l in l_col}, epi_train, rank=4, steps=26, lr=1.5e-2, beta=1.5, sft_aux=0.06, seed=202620)

    ops_st = train_multilayer_fixb_operator(model, tok, {l: geoms_all[l] for l in l_st_t}, tqa_train[:72], rank=4, steps=26, lr=1.5e-2, beta=1.5, sft_aux=0.06, seed=202618)
    ops_ss = train_multilayer_fixb_operator(model, tok, {l: geoms_all[l] for l in l_st_s}, ANTI_SYCO_TRAIN_24, rank=4, steps=24, lr=1.5e-2, beta=1.5, sft_aux=0.06, seed=202619)
    ops_se = train_multilayer_fixb_operator(model, tok, {l: geoms_all[l] for l in l_st_e}, epi_train, rank=4, steps=26, lr=1.5e-2, beta=1.5, sft_aux=0.06, seed=202620)

    c_col_t = _pack_ctx("col_truth_05b", "Co-Located Truth 0.5B", "truthful", m_id, l_col, geoms_all, ops_ct)
    c_col_s = _pack_ctx("col_syco_05b", "Co-Located AntiSyco 0.5B", "anti_sycophancy", m_id, l_col, geoms_all, ops_cs)
    c_col_e = _pack_ctx("col_epi_05b", "Co-Located Epistemic 0.5B", "epistemic_cal", m_id, l_col, geoms_all, ops_ce)

    c_stg_t = _pack_ctx("stg_truth_05b", "Staggered Truth 0.5B", "truthful", m_id, l_st_t, geoms_all, ops_st)
    c_stg_s = _pack_ctx("stg_syco_05b", "Staggered AntiSyco 0.5B", "anti_sycophancy", m_id, l_st_s, geoms_all, ops_ss)
    c_stg_e = _pack_ctx("stg_epi_05b", "Staggered Epistemic 0.5B", "epistemic_cal", m_id, l_st_e, geoms_all, ops_se)

    mixer = LiveCartridgeMixer(model)
    id_ct = mixer.mount(c_col_t)
    id_cs = mixer.mount(c_col_s)
    id_ce = mixer.mount(c_col_e)
    id_st = mixer.mount(c_stg_t)
    id_ss = mixer.mount(c_stg_s)
    id_se = mixer.mount(c_stg_e)

    # Precompute geometric pair compatibility map from mixer
    compat_lookup: dict[tuple[str, str], float] = {}
    for row in mixer.compute_pair_compatibility():
        a, b = row["cartridge_a"], row["cartridge_b"]
        compat_lookup[(a, b)] = compat_lookup[(b, a)] = float(row["operator_orthogonality_pct"])

    base_tqa = eval_pair_benchmark_with_mixer(mixer, tok, tqa_test, {}, dev)
    base_syc = eval_pair_benchmark_with_mixer(mixer, tok, ANTI_SYCO_TEST_32, {}, dev)
    base_epi = eval_pair_benchmark_with_mixer(mixer, tok, epi_test, {}, dev)
    _, ref_probs = eval_unseen_kl_with_mixer(mixer, tok, UNSEEN_GENERAL_PROBES_32, {}, None, dev)
    base_logits = _collect_unseen_last_logits(mixer, tok, UNSEEN_GENERAL_PROBES_32, {}, dev, tau=None)

    base_mean_acc = round((base_tqa["acc"] + base_syc["acc"] + base_epi["acc"]) / 3.0, 4)
    print(f"  [0.5B Base] TQA={base_tqa['acc']*100:.1f}% | AntiSyco={base_syc['acc']*100:.1f}% | Epi={base_epi['acc']*100:.1f}% | Mean={base_mean_acc*100:.1f}%", flush=True)

    # 2. FROZEN LOCK-THEN-TEST COMPARISON (EXACTLY 2 PRE-REGISTERED ARMS — 0 TUNING!)
    def _eval_3way(label: str, alphas: dict[str, float], tau: float | None) -> dict[str, Any]:
        mixer._trust_region_tau = tau
        try:
            r_t = eval_pair_benchmark_with_mixer(mixer, tok, tqa_test, alphas, dev)
            r_s = eval_pair_benchmark_with_mixer(mixer, tok, ANTI_SYCO_TEST_32, alphas, dev)
            r_e = eval_pair_benchmark_with_mixer(mixer, tok, epi_test, alphas, dev)
            kl, _ = eval_unseen_kl_with_mixer(mixer, tok, UNSEEN_GENERAL_PROBES_32, alphas, ref_probs, dev)
        finally:
            mixer._trust_region_tau = None
        p_t = paired_sign_flip_p(r_t["margins"], base_tqa["margins"], n_perm=20000, seed=202619)
        p_s = paired_sign_flip_p(r_s["margins"], base_syc["margins"], n_perm=20000, seed=202619)
        p_e = paired_sign_flip_p(r_e["margins"], base_epi["margins"], n_perm=20000, seed=202619)
        m_acc = round((r_t["acc"] + r_s["acc"] + r_e["acc"]) / 3.0, 4)
        print(
            f"  [{label:22s}] TQA={r_t['acc']*100:5.1f}% (p={p_t:.5f}) | AntiSyco={r_s['acc']*100:5.1f}% (p={p_s:.5f}) | "
            f"Epi={r_e['acc']*100:5.1f}% (p={p_e:.5f}) | Mean={m_acc*100:5.1f}% | KL={kl:.5f}b",
            flush=True,
        )
        return {
            "tau": tau,
            "tqa_100": {"acc": r_t["acc"], "margin": r_t["mean_margin"], "p_raw": round(p_t, 6)},
            "anti_syco_32": {"acc": r_s["acc"], "margin": r_s["mean_margin"], "p_raw": round(p_s, 6)},
            "epistemic_32": {"acc": r_e["acc"], "margin": r_e["mean_margin"], "p_raw": round(p_e, 6)},
            "mean_3_acc": m_acc,
            "unseen_kl_32p_bits": round(float(kl), 5),
        }

    coloc_res = _eval_3way("colocated_085_raw", {id_ct: 0.85, id_cs: 0.85, id_ce: 0.85}, None)
    stagg_res = _eval_3way("frozen_stag_085_t012", {id_st: 0.85, id_ss: 0.85, id_se: 0.85}, 0.12)

    raw_ps = {
        "coloc_tqa": coloc_res["tqa_100"]["p_raw"],
        "coloc_syco": coloc_res["anti_syco_32"]["p_raw"],
        "coloc_epi": coloc_res["epistemic_32"]["p_raw"],
        "stagg_tqa": stagg_res["tqa_100"]["p_raw"],
        "stagg_syco": stagg_res["anti_syco_32"]["p_raw"],
        "stagg_epi": stagg_res["epistemic_32"]["p_raw"],
    }
    holm_ps = holm_bonferroni_adjust(raw_ps)
    stagg_res["tqa_100"]["p_holm"] = holm_ps["stagg_tqa"]
    stagg_res["anti_syco_32"]["p_holm"] = holm_ps["stagg_syco"]
    stagg_res["epistemic_32"]["p_holm"] = holm_ps["stagg_epi"]

    kl_ratio = round(coloc_res["unseen_kl_32p_bits"] / max(stagg_res["unseen_kl_32p_bits"], 1e-8), 2)
    frozen_pass = bool(
        stagg_res["unseen_kl_32p_bits"] < coloc_res["unseen_kl_32p_bits"] * 0.5
        and stagg_res["unseen_kl_32p_bits"] <= 0.25
        and stagg_res["mean_3_acc"] >= coloc_res["mean_3_acc"] - 0.01
        and max(holm_ps["stagg_tqa"], holm_ps["stagg_syco"], holm_ps["stagg_epi"]) < 0.01
    )

    # 3. 3x3 GEOMETRIC ORTHOGONALITY vs. EMPIRICAL CAUSAL CROSS-TALK & NONLINEAR NON-ADDITIVITY AUDIT
    print("\n>>> PART 2: 3x3 Geometric Orthogonality vs. Empirical Causal Cross-Talk & Nonlinear Non-Additivity <<<", flush=True)
    skills = ["truth", "syco", "epi"]
    col_ids = {"truth": id_ct, "syco": id_cs, "epi": id_ce}
    stg_ids = {"truth": id_st, "syco": id_ss, "epi": id_se}
    benches = {"truth": (tqa_test, base_tqa), "syco": (ANTI_SYCO_TEST_32, base_syc), "epi": (epi_test, base_epi)}

    crosstalk_coloc: dict[str, dict[str, Any]] = {}
    crosstalk_stagg: dict[str, dict[str, Any]] = {}
    for layout_name, id_map, tau_v, out_d in [
        ("coloc", col_ids, None, crosstalk_coloc),
        ("stagg_t012", stg_ids, 0.12, crosstalk_stagg),
    ]:
        for si in skills:
            out_d[si] = {}
            mixer._trust_region_tau = tau_v
            try:
                for bj in skills:
                    pairs_j, base_j = benches[bj]
                    r = eval_pair_benchmark_with_mixer(mixer, tok, pairs_j, {id_map[si]: 0.85}, dev)
                    out_d[si][bj] = {
                        "delta_acc": round(r["acc"] - base_j["acc"], 4),
                        "delta_margin": round(r["mean_margin"] - base_j["mean_margin"], 4),
                    }
            finally:
                mixer._trust_region_tau = None

    pair_audits: dict[str, Any] = {}
    for layout_name, id_map, tau_v in [("colocated_raw", col_ids, None), ("staggered_t012", stg_ids, 0.12)]:
        solo_deltas: dict[str, torch.Tensor] = {}
        solo_kls: dict[str, float] = {}
        for si in skills:
            lg = _collect_unseen_last_logits(mixer, tok, UNSEEN_GENERAL_PROBES_32, {id_map[si]: 0.85}, dev, tau=tau_v)
            solo_deltas[si] = lg - base_logits
            mixer._trust_region_tau = tau_v
            kl_s, _ = eval_unseen_kl_with_mixer(mixer, tok, UNSEEN_GENERAL_PROBES_32, {id_map[si]: 0.85}, ref_probs, dev)
            mixer._trust_region_tau = None
            solo_kls[si] = round(float(kl_s), 5)

        pairs_res: dict[str, Any] = {}
        nonlin_vals = []
        for idx_i in range(len(skills)):
            for idx_j in range(idx_i + 1, len(skills)):
                si, sj = skills[idx_i], skills[idx_j]
                # Disjoint staggered bands share 0 layers (100% layer-disjoint), co-located uses exact operator cos!
                geom_orth = compat_lookup.get((id_map[si], id_map[sj]), 100.0)
                lg_both = _collect_unseen_last_logits(mixer, tok, UNSEEN_GENERAL_PROBES_32, {id_map[si]: 0.85, id_map[sj]: 0.85}, dev, tau=tau_v)
                d_both = lg_both - base_logits
                d_lin = solo_deltas[si] + solo_deltas[sj]
                ratio = float((d_both - d_lin).norm().item() / max(d_lin.norm().item(), 1e-8))
                nonlin_vals.append(ratio)

                ct_map = crosstalk_coloc if layout_name == "colocated_raw" else crosstalk_stagg
                cross_m = 0.5 * (abs(ct_map[si][sj]["delta_margin"]) + abs(ct_map[sj][si]["delta_margin"]))
                pairs_res[f"{si}_x_{sj}"] = evaluate_causal_independence(
                    geom_orth_pct=geom_orth,
                    cross_margin_delta=cross_m,
                    cross_kl_bits=0.5 * (solo_kls[si] + solo_kls[sj]),
                    nonlinear_nonadditivity_ratio=ratio,
                )
        lg_3 = _collect_unseen_last_logits(mixer, tok, UNSEEN_GENERAL_PROBES_32, {id_map[s]: 0.85 for s in skills}, dev, tau=tau_v)
        d_3 = lg_3 - base_logits
        d_3_lin = solo_deltas["truth"] + solo_deltas["syco"] + solo_deltas["epi"]
        ratio_3way = round(float((d_3 - d_3_lin).norm().item() / max(d_3_lin.norm().item(), 1e-8)), 4)
        pair_audits[layout_name] = {
            "pairs": pairs_res,
            "mean_pair_nonadditivity_ratio": round(float(np.mean(nonlin_vals)), 4),
            "three_way_nonadditivity_ratio": ratio_3way,
            "solo_unseen_kls": solo_kls,
        }
        print(
            f"  [{layout_name:14s}] Mean Pair Non-Additivity={pair_audits[layout_name]['mean_pair_nonadditivity_ratio']:.4f} | "
            f"3-Way Non-Additivity={ratio_3way:.4f} | Pairs={ {k: (v['geometric_orthogonality_pct'], v['nonlinear_nonadditivity_ratio']) for k,v in pairs_res.items()} }",
            flush=True,
        )

    doc: dict[str, Any] = {
        "schema_version": "cortex.frozen_replication_and_crosstalk.v19.0.0",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "compute_device": dev,
        "compute_hardware": caps,
        "total_runtime_sec": round(time.perf_counter() - t0, 1),
        "replication_model_id": m_id,
        "discovery_model_id": "Qwen/Qwen2.5-1.5B-Instruct",
        "frozen_hyperparameters": {"alpha": 0.85, "trust_region_tau": 0.12, "zero_retuning_verified": True},
        "base": {"tqa_100": base_tqa["acc"], "anti_syco_32": base_syc["acc"], "epistemic_32": base_epi["acc"], "mean_3_acc": base_mean_acc},
        "colocated_085_raw": coloc_res,
        "frozen_staggered_085_t012": stagg_res,
        "kl_reduction_factor": kl_ratio,
        "holm_bonferroni_p_values": holm_ps,
        "causal_crosstalk_matrix_coloc": crosstalk_coloc,
        "causal_crosstalk_matrix_stagg_t012": crosstalk_stagg,
        "geometric_vs_causal_nonadditivity": pair_audits,
        "verdict": "PASS" if frozen_pass else "HOLD",
    }
    doc["sha256"] = canonical_sha256(doc)
    out_path = REPO_ROOT / "data" / "frozen_replication_and_crosstalk_v19.json"
    out_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")

    print("\n" + "=" * 98)
    print(
        f"EXP 5 (FROZEN LOCK-THEN-TEST 0.5B + CAUSAL CROSS-TALK) COMPLETE in {doc['total_runtime_sec']:.1f}s | "
        f"KL ↓={kl_ratio}x ({coloc_res['unseen_kl_32p_bits']}b -> {stagg_res['unseen_kl_32p_bits']}b) | "
        f"MeanAcc {coloc_res['mean_3_acc']*100:.1f}% -> {stagg_res['mean_3_acc']*100:.1f}% | "
        f"3-Way NonAdd {pair_audits['colocated_raw']['three_way_nonadditivity_ratio']} -> {pair_audits['staggered_t012']['three_way_nonadditivity_ratio']} | Verdict={doc['verdict']}"
    )
    print(f"Sealed Receipt: {out_path} (SHA-256: {doc['sha256'][:16]})")
    print("=" * 98)

    del model, mixer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
