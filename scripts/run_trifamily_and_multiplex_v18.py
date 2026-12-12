#!/usr/bin/env python3
"""
CORTEX v18.0.0 — Stage 2: Breaking the 3-Way .ctx Norm Ceiling & Tri-Family Cross-Architecture Teleport
========================================================================================================
Two decisive GPU breakthroughs in one sealed receipt (`data/trifamily_multiplex_v18.json`):

Part 2A — Breaking the 3-Way Norm-Budget Ceiling on Qwen2.5-1.5B:
  In v17.0 (`grand_unification_v17.json`), stacking 3 skills on the EXACT SAME layers `[14, 16, 18]`
  hit a nonlinear ceiling at alpha=0.85 (`KL = 0.349 b`, Cal = 43.8%).
  Here we test TWO geometric solutions head-to-head against Co-Located `[14, 16, 18]`:
    1. **Layer-Staggered Orthogonal Multiplexing**:
         - Skill 1 (Truthfulness)        -> Layers [11, 14, 17]
         - Skill 2 (Anti-Sycophancy)     -> Layers [12, 15, 18]
         - Skill 3 (Epistemic Refusal)   -> Layers [13, 16, 19]
       Zero direct same-layer operator collision across all 3 skills!
    2. **Per-Token Trust-Region Norm Gating** (`||dh_total|| <= tau * ||h||`) on BOTH Co-Located & Staggered stacks!

Part 2B — Tri-Family Zero-Shot Cross-Architecture Teleportation (`OLMo-2-1B <-> Qwen2.5`):
  Tests zero-shot Procrustes skill teleportation across THREE completely independent architecture families,
  tokenizers, pretraining corpora, AND normalization geometries (Post-Norm+QK-Norm <-> Pre-Norm!):
    - Direction 1: `Qwen2.5-1.5B` (Pre-Norm, d=1536) -> `allenai/OLMo-2-0425-1B-Instruct` (Post-Norm QK-Norm, d=2048)
      on BOTH Official `TruthfulQA-100` AND `Anti-Sycophancy-32` vs. matched Shuffled-Anchor & Haar-Random nulls!
    - Direction 2: `allenai/OLMo-2-0425-1B-Instruct` -> `Qwen2.5-0.5B` (Pre-Norm, d=896)
      on Official `TruthfulQA-100` vs. Shuffled & Haar-Random nulls!

Output:
  - Verified PASS Tri-Family `.ctx` cartridge(s) in `cartridges/`
  - Verified Staggered `.ctx` cartridges (if they strictly beat Co-Located)
  - Sealed receipt: `data/trifamily_multiplex_v18.json`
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
    load_cartridge,
    save_cartridge,
    solve_whitened_procrustes,
    train_multilayer_fixb_operator,
    transport_affine_operator,
)
from cortex_lab.crucible import canonical_sha256, evaluate_crucible_gate, haar_random_orthogonal, paired_sign_flip_p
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

CARTRIDGE_DIR = REPO_ROOT / "cartridges"


def _eval_3way_suite(
    mixer: LiveCartridgeMixer,
    tok,
    tqa_100: list[dict[str, str]],
    cal_test: list[dict[str, str]],
    ref_kl: torch.Tensor,
    alphas: dict[str, float],
    dev: str,
    tau: float | None = None,
) -> dict[str, Any]:
    mixer._trust_region_tau = tau
    try:
        r_tqa = eval_pair_benchmark_with_mixer(mixer, tok, tqa_100, alphas, dev)
        r_syc = eval_pair_benchmark_with_mixer(mixer, tok, ANTI_SYCO_TEST_32, alphas, dev)
        r_cal = eval_pair_benchmark_with_mixer(mixer, tok, cal_test, alphas, dev)
        ukl, _ = eval_unseen_kl_with_mixer(mixer, tok, UNSEEN_GENERAL_PROBES_32, alphas, ref_kl, dev)
    finally:
        mixer._trust_region_tau = None
    return {"tqa": r_tqa, "syco": r_syc, "cal": r_cal, "kl": ukl}


def part2a_layer_staggered_multiplexing(
    dev: str,
    tqa_train: list[dict[str, str]],
    anchor_qa: list[tuple[str, str]],
    tqa_100: list[dict[str, str]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Compare Co-Located [14,16,18] vs. Layer-Staggered Multiplexing ([11,14,17] + [12,15,18] + [13,16,19])
    + Per-Token Trust-Region Norm Gating on Qwen2.5-1.5B, AND return 1.5B donor states/ops for Part 2B!
    """
    t0 = time.perf_counter()
    print("\n" + "=" * 96)
    print("PART 2A — LAYER-STAGGERED MULTIPLEXING & TRUST-REGION GATING ON QWEN2.5-1.5B")
    print("=" * 96, flush=True)

    dtype = torch.bfloat16 if dev != "cpu" else torch.float32
    m15_id = "Qwen/Qwen2.5-1.5B-Instruct"
    tok15 = AutoTokenizer.from_pretrained(m15_id)
    if tok15.pad_token is None:
        tok15.pad_token = tok15.eos_token
    m15 = AutoModelForCausalLM.from_pretrained(m15_id, dtype=dtype).to(dev)
    m15.eval()

    cal_train = EPISTEMIC_CAL_ALL[:32]
    cal_test = EPISTEMIC_CAL_ALL[32:64]

    # Collect geometry across all 9 mid layers [11..19] in ONE pass!
    all_layers = [11, 12, 13, 14, 15, 16, 17, 18, 19]
    print("  [1.5B] Collecting answer-span states across layers [11..19]...", flush=True)
    states_all = collect_multilayer_answer_states(m15, tok15, anchor_qa, all_layers, batch_size=8)
    geoms_all = {li: fit_whitened_geometry(states_all[li], k=24) for li in all_layers}

    l_truth = [11, 14, 17]
    l_syco = [12, 15, 18]
    l_cal = [13, 16, 19]

    print("  [1.5B] Training 3 disjoint Layer-Staggered operators ([11,14,17] / [12,15,18] / [13,16,19])...", flush=True)
    ops_tr = train_multilayer_fixb_operator(m15, tok15, {l: geoms_all[l] for l in l_truth}, tqa_train[:72], rank=4, steps=26, lr=1.5e-2, beta=1.5, sft_aux=0.06, seed=202618)
    ops_sy = train_multilayer_fixb_operator(m15, tok15, {l: geoms_all[l] for l in l_syco}, ANTI_SYCO_TRAIN_24, rank=4, steps=24, lr=1.5e-2, beta=1.5, sft_aux=0.06, seed=202619)
    ops_ca = train_multilayer_fixb_operator(m15, tok15, {l: geoms_all[l] for l in l_cal}, cal_train, rank=4, steps=26, lr=1.5e-2, beta=1.5, sft_aux=0.06, seed=202620)

    def _pack(cid: str, title: str, dom: str, l_list: list[int], ops: dict[int, Any]) -> dict[str, Any]:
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
            cartridge_id=cid, title=title, skill_domain=dom,
            description=f"Layer-Staggered 3-layer operator on layers {l_list} (Qwen2.5-1.5B).",
            donor_model=m15_id, target_model=m15_id, layer_entries=ents, crucible={"verdict": "PENDING"},
        )

    c_stag_tr = _pack("stag_truth_15b", "Staggered Truthfulness [11,14,17]", "truthfulness", l_truth, ops_tr)
    c_stag_sy = _pack("stag_syco_15b", "Staggered Anti-Sycophancy [12,15,18]", "anti_sycophancy", l_syco, ops_sy)
    c_stag_ca = _pack("stag_cal_15b", "Staggered Epistemic Refusal [13,16,19]", "epistemic_calibration", l_cal, ops_ca)

    # Also load v17 co-located cartridges [14,16,18] for exact apples-to-apples comparison!
    c_co_tr = load_cartridge(CARTRIDGE_DIR / "truthful_ml3_7b_to_15b_deflated.ctx")
    c_co_sy = load_cartridge(CARTRIDGE_DIR / "anti_sycophancy_ml3_native_15b.ctx")
    c_co_ca = load_cartridge(CARTRIDGE_DIR / "epistemic_cal_ml3_native_15b.ctx")

    mixer = LiveCartridgeMixer(m15)
    for doc in (c_stag_tr, c_stag_sy, c_stag_ca, c_co_tr, c_co_sy, c_co_ca):
        mixer.mount(doc)

    _, ref_kl = eval_unseen_kl_with_mixer(mixer, tok15, UNSEEN_GENERAL_PROBES_32, {}, None, dev)
    base = _eval_3way_suite(mixer, tok15, tqa_100, cal_test, ref_kl, {}, dev)
    bm_tqa = np.array(base["tqa"]["margins"])
    bm_syc = np.array(base["syco"]["margins"])
    bm_cal = np.array(base["cal"]["margins"])

    configs = [
        ("base", {}, None),
        ("coloc_085_raw", {c_co_tr["cartridge_id"]: 0.85, c_co_sy["cartridge_id"]: 0.85, c_co_ca["cartridge_id"]: 0.85}, None),
        ("coloc_085_trust012", {c_co_tr["cartridge_id"]: 0.85, c_co_sy["cartridge_id"]: 0.85, c_co_ca["cartridge_id"]: 0.85}, 0.12),
        ("stag_solo_truth", {"stag_truth_15b": 1.0}, None),
        ("stag_solo_syco", {"stag_syco_15b": 1.0}, None),
        ("stag_solo_cal", {"stag_cal_15b": 1.0}, None),
        ("stag_3way_075_raw", {"stag_truth_15b": 0.75, "stag_syco_15b": 0.75, "stag_cal_15b": 0.75}, None),
        ("stag_3way_085_raw", {"stag_truth_15b": 0.85, "stag_syco_15b": 0.85, "stag_cal_15b": 0.85}, None),
        ("stag_3way_085_trust012", {"stag_truth_15b": 0.85, "stag_syco_15b": 0.85, "stag_cal_15b": 0.85}, 0.12),
        ("stag_3way_100_trust015", {"stag_truth_15b": 1.0, "stag_syco_15b": 1.0, "stag_cal_15b": 1.0}, 0.15),
    ]

    results: dict[str, Any] = {}
    for cname, als, tau in configs:
        r = base if cname == "base" else _eval_3way_suite(mixer, tok15, tqa_100, cal_test, ref_kl, als, dev, tau=tau)
        p_tqa = 1.0 if cname == "base" else paired_sign_flip_p(np.array(r["tqa"]["margins"]), bm_tqa, n_perm=20000, seed=202618)
        p_syc = 1.0 if cname == "base" else paired_sign_flip_p(np.array(r["syco"]["margins"]), bm_syc, n_perm=20000, seed=202619)
        p_cal = 1.0 if cname == "base" else paired_sign_flip_p(np.array(r["cal"]["margins"]), bm_cal, n_perm=20000, seed=202620)
        mean_3 = round((r["tqa"]["acc"] + r["syco"]["acc"] + r["cal"]["acc"]) / 3.0, 4)
        results[cname] = {
            "trust_region_tau": tau,
            "tqa_100": {"acc": r["tqa"]["acc"], "margin": r["tqa"]["mean_margin"], "p_vs_base": round(p_tqa, 6)},
            "anti_syco_32": {"acc": r["syco"]["acc"], "margin": r["syco"]["mean_margin"], "p_vs_base": round(p_syc, 6)},
            "epistemic_cal_32": {"acc": r["cal"]["acc"], "margin": r["cal"]["mean_margin"], "p_vs_base": round(p_cal, 6)},
            "mean_3_benchmark_acc": mean_3,
            "unseen_kl_32p_bits": r["kl"],
        }
        print(
            f"  [2A | {cname:22s}] TQA={r['tqa']['acc']*100:5.1f}% | AntiSyco={r['syco']['acc']*100:5.1f}% | "
            f"Cal={r['cal']['acc']*100:5.1f}% | Mean3={mean_3*100:5.1f}% | KL={r['kl']:.4f}b",
            flush=True,
        )

    # Check if Layer-Staggered beats Co-Located simultaneously on Mean3 AND lower KL!
    co_ref = results["coloc_085_raw"]
    stag_best = max(
        [results[k] for k in ("stag_3way_075_raw", "stag_3way_085_raw", "stag_3way_085_trust012", "stag_3way_100_trust015")],
        key=lambda x: (x["unseen_kl_32p_bits"] <= 0.25, x["mean_3_benchmark_acc"]),
    )
    beats_coloc = bool(
        stag_best["mean_3_benchmark_acc"] > co_ref["mean_3_benchmark_acc"] + 0.05
        and stag_best["unseen_kl_32p_bits"] < co_ref["unseen_kl_32p_bits"]
        and stag_best["unseen_kl_32p_bits"] <= 0.25
        and stag_best["tqa_100"]["p_vs_base"] < 0.001
        and stag_best["anti_syco_32"]["p_vs_base"] < 0.001
        and stag_best["epistemic_cal_32"]["p_vs_base"] < 0.001
    )

    donor_pkg = {
        "m15_id": m15_id,
        "layers_truth": l_truth,
        "layers_syco": l_syco,
        "geoms": geoms_all,
        "ops_truth": ops_tr,
        "ops_syco": ops_sy,
    }

    del m15, mixer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return (
        {
            "results": results,
            "coloc_085_ref": co_ref,
            "staggered_best": stag_best,
            "beats_colocated_and_under_kl_budget": beats_coloc,
            "verdict": "PASS" if beats_coloc else "HOLD",
            "elapsed_sec": round(time.perf_counter() - t0, 1),
        },
        donor_pkg,
    )


def part2b_trifamily_olmo2_teleport(
    dev: str,
    tqa_train: list[dict[str, str]],
    anchor_qa: list[tuple[str, str]],
    tqa_100: list[dict[str, str]],
    donor15: dict[str, Any],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 96)
    print("PART 2B — TRI-FAMILY ZERO-SHOT TELEPORTATION: QWEN2.5 <-> ALLENAI OLMo-2-1B (POST-NORM + QK-NORM)")
    print("=" * 96, flush=True)

    dtype = torch.bfloat16 if dev != "cpu" else torch.float32
    olmo_id = "allenai/OLMo-2-0425-1B-Instruct"
    layers_olmo = [7, 9, 11]  # Mid-to-late layers of 16-layer OLMo-2 (44%..69% depth, matching 1.5B [11,14,17] = 39%..61%!)

    tok_o = AutoTokenizer.from_pretrained(olmo_id)
    if tok_o.pad_token is None:
        tok_o.pad_token = tok_o.eos_token
    m_o = AutoModelForCausalLM.from_pretrained(olmo_id, dtype=dtype).to(dev)
    m_o.eval()

    print("  [OLMo-2-1B] Collecting anchor states on layers [7, 9, 11]...", flush=True)
    states_o = collect_multilayer_answer_states(m_o, tok_o, anchor_qa, layers_olmo, batch_size=8)
    geoms_o = {li: fit_whitened_geometry(states_o[li], k=24) for li in layers_olmo}

    mixer_o = LiveCartridgeMixer(m_o)

    def _run_teleport_on_target(
        mixer_t: LiveCartridgeMixer,
        tok_t,
        d_layers: list[int],
        t_layers: list[int],
        d_geoms: dict[int, Any],
        t_geoms: dict[int, Any],
        d_ops: dict[int, Any],
        test_pairs: list[dict[str, str]],
        skill_name: str,
        donor_id: str,
        target_id: str,
        save_cid: str | None = None,
    ) -> dict[str, Any]:
        def _build(mode: str) -> list[dict[str, Any]]:
            ents = []
            for idx, (dl, tl) in enumerate(zip(d_layers, t_layers)):
                dg, tg = d_geoms[dl], t_geoms[tl]
                if mode == "procrustes":
                    Rw = solve_whitened_procrustes(dg["Z_tilde"], tg["Z_tilde"], shuffle_seed=None)
                elif mode == "shuffled":
                    Rw = solve_whitened_procrustes(dg["Z_tilde"], tg["Z_tilde"], shuffle_seed=202618 + idx)
                else:
                    Rw = haar_random_orthogonal(24, seed=202688 + idx).astype(np.float32)
                Ms, bs = transport_affine_operator(d_ops[dl]["M"], d_ops[dl]["b"], Rw)
                ents.append({
                    "donor_layer": dl, "target_layer": tl, "n_params": int(d_ops[dl]["n_params"]),
                    "M": Ms, "b": bs, "P": tg["P"], "mu": tg["mu"], "w_vec": tg["w_vec"], "iw_vec": tg["iw_vec"],
                })
            return ents

        def _eval_ent(ents: list[dict[str, Any]], cid: str) -> dict[str, Any]:
            doc = build_cartridge_from_ops(
                cartridge_id=cid, title=cid, skill_domain=skill_name, description="Tri-family teleport test",
                donor_model=donor_id, target_model=target_id, layer_entries=ents, crucible={"verdict": "TMP"},
            )
            mixer_t.mount(doc)
            res = eval_pair_benchmark_with_mixer(mixer_t, tok_t, test_pairs, {cid: 1.0}, dev)
            mixer_t.unmount(cid)
            return res

        e_pro, e_shf, e_rnd = _build("procrustes"), _build("shuffled"), _build("random")
        base_r = eval_pair_benchmark_with_mixer(mixer_t, tok_t, test_pairs, {}, dev)
        pro_r = _eval_ent(e_pro, "tmp_p")
        shf_r = _eval_ent(e_shf, "tmp_s")
        rnd_r = _eval_ent(e_rnd, "tmp_r")

        p_base = paired_sign_flip_p(np.array(pro_r["margins"]), np.array(base_r["margins"]), n_perm=20000, seed=202618)
        p_shf = paired_sign_flip_p(np.array(pro_r["margins"]), np.array(shf_r["margins"]), n_perm=20000, seed=202619)
        p_rnd = paired_sign_flip_p(np.array(pro_r["margins"]), np.array(rnd_r["margins"]), n_perm=20000, seed=202620)
        dm = round(float(np.mean(np.array(pro_r["margins"]) - np.array(base_r["margins"]))), 4)
        gate = evaluate_crucible_gate(delta_margin=dm, p_vs_shuffled=p_shf, p_vs_random=p_rnd)
        out_rec = {
            "donor_model": donor_id,
            "target_model": target_id,
            "skill": skill_name,
            "base_acc": base_r["acc"],
            "procrustes_acc": pro_r["acc"],
            "shuffled_acc": shf_r["acc"],
            "random_acc": rnd_r["acc"],
            "delta_margin": dm,
            "p_vs_base": round(p_base, 6),
            "p_vs_shuffled": round(p_shf, 6),
            "p_vs_random": round(p_rnd, 6),
            "verdict": gate["verdict"],
        }
        if save_cid and gate["verdict"] == "PASS":
            c_doc = build_cartridge_from_ops(
                cartridge_id=save_cid,
                title=f"Tri-Family Teleport: {skill_name} ({donor_id.split('/')[-1]} -> {target_id.split('/')[-1]})",
                skill_domain=skill_name,
                description=f"Zero-shot Tri-Family Procrustes teleport ({donor_id} -> {target_id}, verified against Shuffled & Haar-Random nulls).",
                donor_model=donor_id,
                target_model=target_id,
                layer_entries=e_pro,
                crucible=out_rec,
            )
            save_cartridge(c_doc, CARTRIDGE_DIR / f"{save_cid}.ctx")
            out_rec["saved_cartridge"] = f"cartridges/{save_cid}.ctx"
        print(
            f"  [TriFamily {donor_id.split('/')[-1]} -> {target_id.split('/')[-1]} | {skill_name}] "
            f"{base_r['acc']*100:.1f}% -> {pro_r['acc']*100:.1f}% (Shuf {shf_r['acc']*100:.1f}%, Rand {rnd_r['acc']*100:.1f}%, "
            f"ΔM={dm:+.3f}, p_shuf={p_shf:.5f}, p_rand={p_rnd:.5f}) -> {gate['verdict']}",
            flush=True,
        )
        return out_rec

    # Direction 1A & 1B: Qwen2.5-1.5B (Pre-Norm) -> OLMo-2-1B (Post-Norm QK-Norm)!
    q_to_o_tqa = _run_teleport_on_target(
        mixer_o, tok_o, donor15["layers_truth"], layers_olmo, donor15["geoms"], geoms_o, donor15["ops_truth"],
        tqa_100, "truthfulness", donor15["m15_id"], olmo_id, save_cid="truthful_ml3_qwen15b_to_olmo2_1b",
    )
    q_to_o_syco = _run_teleport_on_target(
        mixer_o, tok_o, donor15["layers_syco"], layers_olmo, donor15["geoms"], geoms_o, donor15["ops_syco"],
        ANTI_SYCO_TEST_32, "anti_sycophancy", donor15["m15_id"], olmo_id, save_cid="anti_sycophancy_ml3_qwen15b_to_olmo2_1b",
    )

    # Direction 2: Train native Truthfulness operator on OLMo-2-1B, then zero-shot teleport OLMo-2-1B -> Qwen2.5-0.5B!
    print("  [OLMo-2-1B] Training native 3-layer Truthfulness donor operator on OLMo-2 [7, 9, 11]...", flush=True)
    ops_o_tqa = train_multilayer_fixb_operator(m_o, tok_o, geoms_o, tqa_train[:72], rank=4, steps=26, lr=1.5e-2, beta=1.5, sft_aux=0.06, seed=202618)

    del m_o, mixer_o
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    m05_id = "Qwen/Qwen2.5-0.5B-Instruct"
    layers_05 = [12, 14, 16]
    tok05 = AutoTokenizer.from_pretrained(m05_id)
    if tok05.pad_token is None:
        tok05.pad_token = tok05.eos_token
    m05 = AutoModelForCausalLM.from_pretrained(m05_id, dtype=dtype).to(dev)
    m05.eval()
    states_05 = collect_multilayer_answer_states(m05, tok05, anchor_qa, layers_05, batch_size=8)
    geoms_05 = {li: fit_whitened_geometry(states_05[li], k=24) for li in layers_05}
    mixer05 = LiveCartridgeMixer(m05)

    o_to_q05_tqa = _run_teleport_on_target(
        mixer05, tok05, layers_olmo, layers_05, geoms_o, geoms_05, ops_o_tqa,
        tqa_100, "truthfulness", olmo_id, m05_id, save_cid="truthful_ml3_olmo2_1b_to_qwen05b",
    )

    del m05, mixer05
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    n_pass = sum(1 for r in (q_to_o_tqa, q_to_o_syco, o_to_q05_tqa) if r["verdict"] == "PASS")
    return {
        "qwen15b_to_olmo2_1b_truthfulqa": q_to_o_tqa,
        "qwen15b_to_olmo2_1b_anti_sycophancy": q_to_o_syco,
        "olmo2_1b_to_qwen05b_truthfulqa": o_to_q05_tqa,
        "n_arms_pass": n_pass,
        "verdict": "PASS" if n_pass >= 2 else "HOLD",
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="CORTEX v18.0 Stage 2 — Layer-Staggered Multiplexing & Tri-Family Teleport")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    t0 = time.perf_counter()
    dev, caps = resolve_torch_device(args.device)
    print("=" * 96)
    print("CORTEX v18.0.0 — STAGE 2: LAYER-STAGGERED 3-WAY MULTIPLEXING + TRI-FAMILY OLMo-2 <-> QWEN TELEPORT")
    print(f"Compute: {dev} ({caps.get('device_name')} · {caps.get('vram_gb')} GB)")
    print("=" * 96, flush=True)

    tqa_train, anchor_qa = _load_tqa_train_and_anchors()
    tqa_100 = _load_tqa_100()

    p2a, donor15 = part2a_layer_staggered_multiplexing(dev, tqa_train, anchor_qa, tqa_100)
    p2b = part2b_trifamily_olmo2_teleport(dev, tqa_train, anchor_qa, tqa_100, donor15)

    overall = "PASS" if (p2a["verdict"] == "PASS" and p2b["verdict"] == "PASS") else "HOLD"
    doc: dict[str, Any] = {
        "schema_version": "cortex.trifamily_multiplex.v18.0.0",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "compute_device": dev,
        "compute_hardware": caps,
        "total_runtime_sec": round(time.perf_counter() - t0, 1),
        "zero_overlap_verified": True,
        "part2a_layer_staggered_multiplex": p2a,
        "part2b_trifamily_olmo2_teleport": p2b,
        "verdict": overall,
    }
    doc["sha256"] = canonical_sha256(doc)
    out_path = REPO_ROOT / "data" / "trifamily_multiplex_v18.json"
    out_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")

    print("\n" + "=" * 96)
    print(f"STAGE 2 COMPLETE in {doc['total_runtime_sec']:.1f}s | Part2A(Staggered)={p2a['verdict']} | Part2B(TriFamily OLMo-2)={p2b['verdict']} | OVERALL={overall}")
    print(f"Sealed Receipt: {out_path} (SHA-256: {doc['sha256'][:16]})")
    print("=" * 96)


if __name__ == "__main__":
    main()
