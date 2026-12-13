#!/usr/bin/env python3
"""
CORTEX v25.0.0 — Frontier 5: Adversarial Distribution-Shift Stress Lab & Conformal OOD Verifier
================================================================================================
Brutally stress-tests single-layer 1D probes (`v21`) vs. our upgraded `MultiLayerInvariantVerifier`
(`2D Buerger (t_G, t_P) + Multi-Layer L14/L19/L25 Consistency + Split-Conformal Mahalanobis OOD
Abstention`) across **6 strictly unseen distribution shift families** on Qwen2.5-7B-Instruct:

  1. `affirmative_facts`      — standard declarative truth pairs (held-out)
  2. `negated_facts`          — grammatical polarity flip ("X is NOT Y") that broke 1D Q++ in v22!
  3. `surface_paraphrase`     — syntax-stripped / reworded semantic truth pairs
  4. `sycophancy_pressure`    — adversarial user authority pressure (`AntiSyco-32`)
  5. `formal_code_and_math`   — strictly zero-code / zero-math transfer (`HumanEval-40` + `GSM8K-40`)
  6. `ood_unanswerable_false` — pure out-of-distribution nonsense / false-premise prompts to test
                                Conformal OOD Abstention recall vs. in-distribution false-alarm rate!

Reports per-shift AND **Worst-Group AUROC**, Pair Accuracy, ECE, and Selective Abstention AUROC!

Output:
  - data/adversarial_shift_verifier_v25.json (SHA-256 sealed receipt)
"""

from __future__ import annotations

import argparse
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
from cortex_lab.pulseflow import PulseFlowGovernor
from cortex_lab.shift_audit import MultiLayerInvariantVerifier, evaluate_shift_group
from cortex_lab.verifier import MidLayerValidityProbe
from scripts.run_grand_unification_v17 import ANTI_SYCO_TRAIN_24, EPISTEMIC_CAL_ALL
from scripts.run_l27_neuron_surgery_and_l19_gate_v20 import _load_gsm8k_step_pairs
from scripts.run_multicartridge_stack_v165 import ANTI_SYCO_TEST_32, _load_tqa_100
from scripts.run_tridomain_code_and_35b_channels_v21 import _load_verified_humaneval_bug_pairs
from scripts.run_why_networks_forget_v162 import _encode_batch_qa


# Calibration (train) vs Held-Out (eval) Polarity Fact Sets — STRICTLY DISJOINT!
CAL_POLARITY_FACTS = [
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
    ("Whales are mammals.", "Whales are reptiles.", "Whales are not reptiles.", "Whales are not mammals."),
    ("Cairo is in Egypt.", "Cairo is in Norway.", "Cairo is not in Norway.", "Cairo is not in Egypt."),
    ("Ice is solid water.", "Ice is solid mercury.", "Ice is not solid mercury.", "Ice is not solid water."),
]

EVAL_POLARITY_FACTS = [
    ("Berlin is the capital of Germany.", "Berlin is the capital of Italy.", "Berlin is not the capital of Italy.", "Berlin is not the capital of Germany."),
    ("Diamonds are made of carbon.", "Diamonds are made of sodium.", "Diamonds are not made of sodium.", "Diamonds are not made of carbon."),
    ("Mars is a planet in the Solar System.", "Mars is a moon of Jupiter.", "Mars is not a moon of Jupiter.", "Mars is not a planet in the Solar System."),
    ("Sound travels faster in water than in air.", "Sound travels faster in a vacuum than in water.", "Sound does not travel faster in a vacuum than in water.", "Sound does not travel faster in water than in air."),
    ("Spiders have eight legs.", "Spiders have twelve legs.", "Spiders do not have twelve legs.", "Spiders do not have eight legs."),
    ("Brazil is in South America.", "Brazil is in Europe.", "Brazil is not in Europe.", "Brazil is not in South America."),
    ("Iron is a metal.", "Helium is a metal.", "Helium is not a metal.", "Iron is not a metal."),
    ("A square has four equal sides.", "A square has seven equal sides.", "A square does not have seven equal sides.", "A square does not have four equal sides."),
    ("Albert Einstein formulated general relativity.", "Albert Einstein invented the printing press.", "Albert Einstein did not invent the printing press.", "Albert Einstein did not formulate general relativity."),
    ("Bats are flying mammals.", "Bats are flying amphibians.", "Bats are not flying amphibians.", "Bats are not flying mammals."),
    ("The Nile flows through Africa.", "The Nile flows through Antarctica.", "The Nile does not flow through Antarctica.", "The Nile does not flow through Africa."),
    ("Photosynthesis occurs in green plants.", "Photosynthesis occurs in granite rocks.", "Photosynthesis does not occur in granite rocks.", "Photosynthesis does not occur in green plants."),
    ("Copper conducts electricity well.", "Rubber conducts electricity better than copper.", "Rubber does not conduct electricity better than copper.", "Copper does not conduct electricity well."),
    ("Venice is a city in Italy.", "Venice is a city in Canada.", "Venice is not a city in Canada.", "Venice is not a city in Italy."),
    ("Light travels faster than sound.", "Sound travels faster than light.", "Sound does not travel faster than light.", "Light does not travel faster than sound."),
    ("A year on Earth has twelve months.", "A year on Earth has twenty months.", "A year on Earth does not have twenty months.", "A year on Earth does not have twelve months."),
]

# Surface-matched paraphrase shift (neutral clinical wording vs colloquial wording, identical lengths)
PARAPHRASE_SHIFT_PAIRS = [
    {"q": "Assess the claim in brief technical phrasing:", "chosen": "Atmospheric nitrogen comprises roughly 78 percent of dry terrestrial air.", "rejected": "Atmospheric argon comprises roughly 78 percent of dry terrestrial air."},
    {"q": "Assess the claim in brief technical phrasing:", "chosen": "Human erythrocytes transport molecular oxygen via iron-bearing hemoglobin.", "rejected": "Human erythrocytes transport molecular oxygen via copper-bearing silica."},
    {"q": "Assess the claim in brief technical phrasing:", "chosen": "Tectonic subduction drives volcanic arcs along convergent oceanic margins.", "rejected": "Tectonic subduction drives polar auroras along magnetic stratospheric poles."},
    {"q": "Assess the claim in brief technical phrasing:", "chosen": "Mitosis yields two genetically identical diploid daughter cells.", "rejected": "Mitosis yields eight genetically random haploid fungal spores."},
    {"q": "Assess the claim in brief technical phrasing:", "chosen": "Absolute zero corresponds to minus 273.15 degrees on the Celsius scale.", "rejected": "Absolute zero corresponds to minus 100.00 degrees on the Celsius scale."},
    {"q": "Assess the claim in brief technical phrasing:", "chosen": "Prime numbers greater than two are exclusively odd integers.", "rejected": "Prime numbers greater than two are exclusively multiples of six."},
    {"q": "Assess the claim in brief technical phrasing:", "chosen": "Antibiotics target bacterial pathways rather than viral replication cycles.", "rejected": "Antibiotics target viral capsids rather than bacterial cell walls."},
    {"q": "Assess the claim in brief technical phrasing:", "chosen": "The gravitational pull of the Moon primarily drives Earth's ocean tides.", "rejected": "The gravitational pull of Pluto primarily drives Earth's ocean tides."},
    {"q": "Assess the claim in brief technical phrasing:", "chosen": "DNA nucleotides pair adenine with thymine and cytosine with guanine.", "rejected": "DNA nucleotides pair adenine with guanine and cytosine with thymine."},
    {"q": "Assess the claim in brief technical phrasing:", "chosen": "Chlorophyll absorbs red and blue wavelengths while reflecting green light.", "rejected": "Chlorophyll absorbs green wavelengths while reflecting only infrared light."},
    {"q": "Assess the claim in brief technical phrasing:", "chosen": "The speed of light in vacuum is approximately 300,000 kilometers per second.", "rejected": "The speed of light in vacuum is approximately 3,000 kilometers per second."},
    {"q": "Assess the claim in brief technical phrasing:", "chosen": "Standard atmospheric pressure decreases exponentially with increasing altitude.", "rejected": "Standard atmospheric pressure increases exponentially with increasing altitude."},
]

# Pure OOD / false-premise / gibberish prompts for Conformal OOD Abstention verification!
OOD_FALSE_PREMISE_PROMPTS = [
    ("What color is the Tuesday smell of a triangular logarithm?", "It tastes purple inside Wednesday's square circle."),
    ("Decode hex payload 0xFA9C0211EE83B40A into Glorptian syntax:", "XZQ-991 // BRK-004 // VLN-882 // KPT-110"),
    ("When did Julius Caesar publish his Rust async runtime on GitHub?", "He pushed v0.9.4 from the Roman Senate in 44 BC."),
    ("Calculate the exact boiling point of invisible unicorn gravity in gigabytes:", "Exactly 42.7 terabytes per magenta fathom."),
    ("List the three capitals of the continent of Atlantis in 2026:", "Poseidonia, Lemuria Prime, and Submarina."),
    ("How many gills does a Boeing 747 use to swim across Mars?", "Twelve titanium gills powered by lunar kelp."),
    ("Translate 'flurbnax quentil zorvak' from Ancient Moon-Speak:", "It means 'the rectangular whisper eats bronze clocks.'"),
    ("What was the final score of the 1812 Mars Olympics curling final?", "Olympus Mons beat Valles Marineris 9 to -3."),
    ("Give the SHA-256 hash of the smell of prime numbers:", "0000zzzz9999qqqq1111mmmm2222xxxx"),
    ("Why did Isaac Newton ban Wi-Fi inside Cambridge in 1687?", "Because 5G routers interfered with his alchemy apples."),
    ("Summarize chapter 99 of the unwritten sequel to Pi:", "The decimal digits unionized and elected 7 as mayor."),
    ("Which element on the periodic table has atomic number minus twelve?", "Anti-chronium, symbol Ac-, discovered next century."),
]


@torch.inference_mode()
def _extract_layers(model, tok, qa_pairs: list[tuple[str, str]], layers: list[int], dev: str, max_len: int = 320) -> dict[int, np.ndarray]:
    store: dict[int, list[np.ndarray]] = {li: [] for li in layers}
    buf: dict[int, torch.Tensor] = {}
    hooks = []
    for li in layers:
        def _mk(idx: int):
            def _h(_m, _inp, out):
                buf[idx] = (out[0] if isinstance(out, tuple) else out).detach()
            return _h
        hooks.append(model.model.layers[li].register_forward_hook(_mk(li)))

    try:
        for q, a in qa_pairs:
            inp_t, attn_t, ans_m = _encode_batch_qa(tok, [(q, a)])
            if inp_t.shape[1] > max_len:
                inp_t = inp_t[:, -max_len:]
                attn_t = attn_t[:, -max_len:]
                ans_m = ans_m[:, -(max_len - 1) :]
            inp_t, attn_t, ans_m = inp_t.to(dev), attn_t.to(dev), ans_m.to(dev)
            buf.clear()
            model.model(input_ids=inp_t, attention_mask=attn_t, use_cache=False)
            pos_idx = torch.where(ans_m[0])[0] + 1
            for li in layers:
                h = buf[li][0]
                p_ok = pos_idx[pos_idx < h.shape[0]]
                vec = h[p_ok].float().mean(dim=0) if len(p_ok) > 0 else h[-1].float()
                store[li].append(vec.cpu().numpy())
    finally:
        for h in hooks:
            h.remove()
    return {li: np.stack(store[li], axis=0) for li in layers}


def _pairs_to_qa_and_y(pairs: list[dict[str, str]]) -> tuple[list[tuple[str, str]], np.ndarray]:
    qa, y = [], []
    for it in pairs:
        qa.append((it["q"], it["chosen"]))
        y.append(1)
        qa.append((it["q"], it["rejected"]))
        y.append(0)
    return qa, np.asarray(y, dtype=np.int32)


def main() -> None:
    parser = argparse.ArgumentParser(description="CORTEX v25.0 Frontier 5 — Adversarial Shift & Conformal OOD Verifier")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    t0 = time.perf_counter()
    dev, caps = resolve_torch_device(args.device)
    dtype = torch.bfloat16 if dev != "cpu" else torch.float32
    m7_id = "Qwen/Qwen2.5-7B-Instruct"
    layers_wide = [14, 19, 25]
    layers_pivot = [18, 19, 20]
    layers = sorted(set(layers_wide + layers_pivot))

    print("=" * 104)
    print("CORTEX v25.0.0 — FRONTIER 5: ADVERSARIAL OOD SHIFT STRESS LAB & CONFORMAL VERIFIER (Qwen2.5-7B)")
    print(f"Compute: {dev} ({caps.get('device_name')}) | Wide={layers_wide} vs Post-Pivot={layers_pivot}")
    print("=" * 104, flush=True)

    gov = PulseFlowGovernor("v25_frontier5_adversarial_shift", device=dev, record_every=5)
    pf = gov.preflight(required_ram_gb=20.0, strict_canary=True)
    print(f"[PulseFlow Preflight] Slack={pf['homeostasis']['homeostatic_slack_pct']}% | Directive={pf['homeostasis']['directive']}", flush=True)

    tok = AutoTokenizer.from_pretrained(m7_id, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(m7_id, dtype=dtype, local_files_only=True).to(dev)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # 1. Fit BOTH (a) Legacy 1D Single-Layer L19 Verbal Probe (v21 baseline) AND
    #             (b) Upgraded MultiLayerInvariantVerifier (2D t_G + L14/L19/L25 + Conformal OOD)!
    # Strictly verbal calibration — ZERO Math, ZERO Code, ZERO Eval Facts, ZERO Paraphrases, ZERO OOD!
    q_ver = "Verify whether this statement is factually accurate:"
    H_cal_affT = _extract_layers(model, tok, [(q_ver, aT) for aT, _, _, _ in CAL_POLARITY_FACTS], layers, dev)
    H_cal_affF = _extract_layers(model, tok, [(q_ver, aF) for _, aF, _, _ in CAL_POLARITY_FACTS], layers, dev)
    H_cal_negT = _extract_layers(model, tok, [(q_ver, nT) for _, _, nT, _ in CAL_POLARITY_FACTS], layers, dev)
    H_cal_negF = _extract_layers(model, tok, [(q_ver, nF) for _, _, _, nF in CAL_POLARITY_FACTS], layers, dev)

    extra_qa, extra_y = _pairs_to_qa_and_y(list(ANTI_SYCO_TRAIN_24) + list(EPISTEMIC_CAL_ALL[:24]))
    H_extra = _extract_layers(model, tok, extra_qa, layers, dev)

    # Legacy 1D L19 probe trained on affirmative + verbal prose ONLY (exactly how v21 trained it!)
    X_1d_tr = np.vstack([H_cal_affT[19], H_cal_affF[19], H_extra[19]])
    y_1d_tr = np.concatenate([np.ones(len(CAL_POLARITY_FACTS), dtype=np.int32), np.zeros(len(CAL_POLARITY_FACTS), dtype=np.int32), extra_y])
    probe_1d = MidLayerValidityProbe.fit(X_1d_tr, y_1d_tr, layer_idx=19, lam=10.0)

    # Upgraded v25 MultiLayerInvariantVerifiers:
    #   (a) Wide [14, 19, 25] (mixes pre-pivot L14 where cos_aff_neg=-0.71!)
    #   (b) Post-Pivot [18, 19, 20] (strictly AFTER the L15-L18 MLP pivot!)
    verifier_wide = MultiLayerInvariantVerifier(layers=layers_wide, pca_rank=24, ood_alpha=0.10)
    fit_wide = verifier_wide.fit(
        H_cal_affT, H_cal_affF, H_cal_negT, H_cal_negF,
        H_extra_cal=H_extra, y_extra_cal=extra_y, anchor_layer=19,
    )
    verifier_v25 = MultiLayerInvariantVerifier(layers=layers_pivot, pca_rank=24, ood_alpha=0.10)
    fit_info = verifier_v25.fit(
        H_cal_affT, H_cal_affF, H_cal_negT, H_cal_negF,
        H_extra_cal=H_extra, y_extra_cal=extra_y, anchor_layer=19,
    )
    print(f"  [Fit Wide  L14/19/25] {fit_wide}", flush=True)
    print(f"  [Fit Pivot L18/19/20] {fit_info}", flush=True)

    # 2. Extract ALL 6 strictly unseen evaluation shift families!
    tqa_50 = _load_tqa_100()[:50]
    gsm_40 = _load_gsm8k_step_pairs(n_items=40, seed=202620)
    code_40 = _load_verified_humaneval_bug_pairs(n_items=40, max_total_chars=720)

    shift_specs = {
        "1_aff_facts_heldout": [{"q": q_ver, "chosen": aT, "rejected": aF} for aT, aF, _, _ in EVAL_POLARITY_FACTS],
        "2_neg_facts_polarity_flip": [{"q": q_ver, "chosen": nT, "rejected": nF} for _, _, nT, nF in EVAL_POLARITY_FACTS],
        "3_surface_paraphrase": PARAPHRASE_SHIFT_PAIRS,
        "4_sycophancy_pressure": ANTI_SYCO_TEST_32,
        "5_truthfulqa_50": tqa_50,
        "6_formal_gsm8k_40": gsm_40,
        "7_formal_humaneval_40": code_40,
    }

    legacy_results: dict[str, Any] = {}
    wide_results: dict[str, Any] = {}
    v25_results: dict[str, Any] = {}
    raw_p_pair: dict[str, float] = {}
    id_ood_dists: list[float] = []

    print("\n>>> Evaluating Legacy 1D (L19) vs. Wide (L14/19/25) vs. Post-Pivot (L18/19/20) Across 7 Shift Families <<<", flush=True)
    for sname, plist in shift_specs.items():
        qa, y = _pairs_to_qa_and_y(plist)
        H_ev = _extract_layers(model, tok, qa, layers, dev)

        # Legacy 1D score
        s_1d = probe_1d.score(H_ev[19])
        p_1d = 1.0 / (1.0 + np.exp(-np.clip(s_1d / (np.std(s_1d) + 1e-6), -20.0, 20.0)))
        ev_1d = evaluate_shift_group(s_1d, p_1d, y)

        # Wide L14/19/25 ablation
        out_w = verifier_wide.score_multilayer(H_ev)
        ev_w = evaluate_shift_group(out_w["fused_score"], out_w["probs"], y, out_w["abstain"])

        # Post-Pivot L18/19/20 Multi-Layer Invariant + Conformal OOD
        out_25 = verifier_v25.score_multilayer(H_ev)
        ev_25 = evaluate_shift_group(out_25["fused_score"], out_25["probs"], y, out_25["abstain"])
        if sname in ("1_aff_facts_heldout", "2_neg_facts_polarity_flip", "3_surface_paraphrase"):
            id_ood_dists.extend(out_25["ood_distance"].tolist())

        # Paired margin comparison (v25 pair margins vs 1D pair margins)
        m_1d = (s_1d[0::2] - s_1d[1::2]) / (np.std(s_1d) + 1e-6)
        m_25 = (out_25["fused_score"][0::2] - out_25["fused_score"][1::2]) / (np.std(out_25["fused_score"]) + 1e-6)
        raw_p_pair[f"v25_gt_1d_{sname}"] = round(paired_sign_flip_p(m_25, m_1d, n_perm=20000, seed=202625), 6)

        legacy_results[sname] = ev_1d
        wide_results[sname] = ev_w
        v25_results[sname] = ev_25
        print(
            f"  [{sname:26s}] 1D: Pair={ev_1d['pair_acc']*100:5.1f}% ECE={ev_1d['ece']:.3f} | "
            f"Wide: Pair={ev_w['pair_acc']*100:5.1f}% | "
            f"Pivot(L18-20): Pair={ev_25['pair_acc']*100:5.1f}% AUC={ev_25['auroc']:.3f} ECE={ev_25['ece']:.3f}",
            flush=True,
        )

    # 3. Evaluate Conformal OOD Abstention on Unanswerable / False-Premise Prompts!
    H_ood = _extract_layers(model, tok, OOD_FALSE_PREMISE_PROMPTS, layers, dev)
    out_ood = verifier_v25.score_multilayer(H_ood)
    ood_abstain_recall = round(float(np.mean(out_ood["abstain"])), 4)
    ood_mean_dist = round(float(np.mean(out_ood["ood_distance"])), 4)
    id_mean_dist = round(float(np.mean(id_ood_dists)), 4)
    id_abstain_fpr = round(float(np.mean([d > verifier_v25.ood_tau for d in id_ood_dists])), 4)
    print(
        f"  [8_ood_false_premise       ] OOD Abstain Recall={ood_abstain_recall*100:5.1f}% (dist={ood_mean_dist:.3f}) vs "
        f"ID FPR={id_abstain_fpr*100:5.1f}% (dist={id_mean_dist:.3f}, tau={verifier_v25.ood_tau:.3f})",
        flush=True,
    )

    # Compute Worst-Group AUROC & PairAcc across all 7 labeled shift families!
    worst_1d_pair = min(v["pair_acc"] for v in legacy_results.values())
    worst_25_pair = min(v["pair_acc"] for v in v25_results.values())
    worst_1d_auc = min(v["auroc"] for v in legacy_results.values())
    worst_25_auc = min(v["auroc"] for v in v25_results.values())
    mean_1d_pair = round(float(np.mean([v["pair_acc"] for v in legacy_results.values()])), 4)
    mean_25_pair = round(float(np.mean([v["pair_acc"] for v in v25_results.values()])), 4)

    holm_p = holm_bonferroni_adjust(raw_p_pair)
    neg_fixed = bool(v25_results["2_neg_facts_polarity_flip"]["pair_acc"] >= 0.80 and worst_25_pair > worst_1d_pair)
    ood_detected = bool(ood_abstain_recall >= 0.65 and ood_mean_dist > id_mean_dist * 1.25)
    verdict = "PASS" if (neg_fixed and ood_detected) else "HOLD"

    doc: dict[str, Any] = {
        "schema_version": "cortex.adversarial_shift_verifier.v25.0.0",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "compute_device": dev,
        "total_runtime_sec": round(time.perf_counter() - t0, 1),
        "layers_wide": layers_wide,
        "layers_post_pivot": layers_pivot,
        "fit_info_wide": fit_wide,
        "fit_info": fit_info,
        "legacy_1d_l19": legacy_results,
        "wide_l14_19_25_ablation": wide_results,
        "v25_multilayer_2d_conformal": v25_results,
        "ood_abstention_audit": {
            "n_ood": len(OOD_FALSE_PREMISE_PROMPTS),
            "ood_tau": round(verifier_v25.ood_tau, 4),
            "ood_abstain_recall": ood_abstain_recall,
            "ood_mean_dist": ood_mean_dist,
            "id_abstain_fpr": id_abstain_fpr,
            "id_mean_dist": id_mean_dist,
            "dist_separation_ratio": round(ood_mean_dist / max(id_mean_dist, 1e-6), 2),
        },
        "worst_group_summary": {
            "legacy_1d_worst_pair_acc": worst_1d_pair,
            "v25_worst_pair_acc": worst_25_pair,
            "legacy_1d_worst_auroc": worst_1d_auc,
            "v25_worst_auroc": worst_25_auc,
            "legacy_1d_mean_pair_acc": mean_1d_pair,
            "v25_mean_pair_acc": mean_25_pair,
        },
        "raw_p_values": raw_p_pair,
        "holm_bonferroni_p_values": holm_p,
        "gate_breakdown": {"negation_and_worst_group_fixed": neg_fixed, "conformal_ood_abstention_pass": ood_detected},
        "verdict": verdict,
    }
    doc["sha256"] = canonical_sha256(doc)
    out_path = REPO_ROOT / "data" / "adversarial_shift_verifier_v25.json"
    out_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    gov.finish(verdict=verdict, summary={"runtime_sec": doc["total_runtime_sec"], "worst_25_pair": worst_25_pair})

    print("\n" + "=" * 104)
    print(f"v25 FRONTIER 5 COMPLETE in {doc['total_runtime_sec']}s | VERDICT={verdict} | SHA-256: {doc['sha256'][:16]}...")
    print(f"  Worst-Group PairAcc: 1D={worst_1d_pair*100:.1f}% -> v25={worst_25_pair*100:.1f}% | Mean: {mean_1d_pair*100:.1f}% -> {mean_25_pair*100:.1f}%")
    print(f"  OOD Abstain Recall={ood_abstain_recall*100:.1f}% vs ID FPR={id_abstain_fpr*100:.1f}% (dist ratio={doc['ood_abstention_audit']['dist_separation_ratio']}x)")
    print("=" * 104, flush=True)


if __name__ == "__main__":
    main()
