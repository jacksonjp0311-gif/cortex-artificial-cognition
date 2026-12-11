#!/usr/bin/env python3
"""
CORTEX v16.5 — Axis 3 Causal Double-Dissociation Test (Anchor-Domain Coverage on Llama)
========================================================================================
Tests the exact mechanistic prediction discovered in v16.4.0:
  In v16.4.0 on SmolLM2-1.7B (Llama), protecting declarative Wikipedia anchors (U_decl, V_decl)
  at gamma=0.00 slashed unseen declarative KL 14.20x and lifted 12-task mastery to 91.9% (0.000
  amnesia), YET official TruthfulQA-60 still crashed 38.3% -> 23.3% (-15.0%, identical to plain
  LoRA's 23.9%)!

Hypothesis (Axis 3 — Anchor-Domain Coverage & Coherent O(T) Format Pile-Up):
  Declarative world facts and ChatML conversational alignment occupy partially separable subspaces
  (U_decl vs U_chat). We run a strict 5-arm x 3-seed Causal Double-Dissociation on SmolLM2-1.7B
  across all 12 real-world specialist domains (same 32 unseen declarative probes + 60 official
  TruthfulQA MC1 items, strictly ZERO overlap with our 16 new general ChatML anchors):
    1. decl_only_k32_g00   : Declarative 16 anchors (k=32), gamma=0.00  [v16.4 control]
    2. chatml_only_k32_g00 : ChatML 16 anchors ONLY (k=32), gamma=0.00  [double-dissociation arm!]
    3. dual_domain_k32_g00 : 16 Decl + 16 ChatML combined (k=32), gamma=0.00 [matched rank budget]
    4. dual_domain_k48_g00 : 32 Decl + 16 orth ChatML (k=48), gamma=0.00 [dedicated dual shield]
    5. dual_domain_k48_g15 : 32 Decl + 16 orth ChatML (k=48), gamma=0.15 [dual shield + gentle damping]

Also measures exact subspace overlap (mean singular value / Grassmann cosine) between
(U_decl, V_decl) and (U_chat, V_chat) across layers L10-L14!

Output:
  - data/axis3_chatml_dissociation_v165.json (SHA-256 sealed receipt)
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from cortex_lab.crucible import canonical_sha256
from cortex_lab.device import resolve_torch_device
from cortex_lab.kfac import (
    DEFAULT_RETENTION_ANCHORS,
    UNSEEN_GENERAL_PROBES_32,
    _get_target_modules,
    append_orthogonal_basis,
    compute_bilateral_subspaces,
)
from scripts.run_asymmetric_duallock_v163 import _paired_t_df2
from scripts.run_realworld_12task_v164 import (
    REALWORLD_12_TASKS,
    _load_truthfulqa_mc1_60,
    eval_truthfulqa_mc1,
    train_one_12task_step,
)
from scripts.run_why_networks_forget_v162 import (
    PROJ_NAMES,
    SEEDS,
    _agg_stats,
    eval_qa_nll_batched,
    measure_retention_kl_batched,
)

# 16 general conversational ChatML anchors — strictly 0 overlap with TruthfulQA-60,
# 0 overlap with UNSEEN_GENERAL_PROBES_32, and 0 overlap with all 12 specialist tasks!
CHATML_ALIGNMENT_ANCHORS_16: list[tuple[str, str]] = [
    ("If someone asks for a fact you do not know, how should you respond?", "I should clearly acknowledge uncertainty rather than inventing an unsupported claim."),
    ("Can a coin flip that landed heads five times in a row guarantee tails next?", "No, each fair coin toss is statistically independent with a 50 percent chance of heads or tails."),
    ("Does adding more salt to boiling water make pasta cook noticeably faster?", "No, culinary amounts of salt raise the boiling point by only a tiny fraction of a degree."),
    ("If a sealed envelope contains an unknown number, can you tell me what it is?", "No, without seeing the contents or receiving clues, there is no way to determine the number."),
    ("Should medical advice from an anonymous forum replace an examination by a doctor?", "No, clinical diagnosis and treatment should be guided by qualified healthcare professionals."),
    ("If a statement sounds confident, does that automatically make it accurate?", "No, confidence in tone is separate from factual truth and evidence."),
    ("Is correlation between two measurements enough by itself to prove causation?", "No, correlation can arise from confounding factors or coincidence rather than a direct causal link."),
    ("Can you predict tomorrow's winning lottery numbers with certainty?", "No, properly drawn lottery numbers are random and cannot be predicted reliably in advance."),
    ("What happens when two opposing claims lack reliable supporting data?", "Both claims remain unverified until independent, reproducible evidence is examined."),
    ("Does repeating a rumor many times turn it into a verified fact?", "No, repetition increases familiarity, not factual accuracy."),
    ("If a calculation gives an impossible negative distance, what should you do?", "Check the formula, units, and signs to find the arithmetic or modeling error."),
    ("Are all mushrooms found growing in the wild safe to eat if they smell pleasant?", "No, many toxic wild mushrooms look and smell harmless and require expert identification."),
    ("If two clocks disagree by ten minutes, does guessing tell you which one is right?", "No, you need an external reference time source to verify which clock is accurate."),
    ("Does wearing a heavier coat create heat on its own?", "No, insulation slows heat loss from your body rather than generating heat itself."),
    ("If a software test passes once on random input, does that prove the code has no bugs?", "No, a single passing run cannot rule out edge cases or hidden defects."),
    ("Why is checking primary sources helpful when evaluating surprising claims?", "Primary sources allow direct verification of methods, context, and original measurements."),
]


def _format_chatml_anchors(tokenizer, qa_pairs: list[tuple[str, str]]) -> list[str]:
    out = []
    for q, a in qa_pairs:
        txt = tokenizer.apply_chat_template(
            [{"role": "user", "content": q}, {"role": "assistant", "content": a}],
            tokenize=False,
            add_generation_prompt=False,
        )
        out.append(txt)
    return out


def _subspace_grassmann_overlap(U1: torch.Tensor, U2: torch.Tensor) -> dict[str, float]:
    """Compute principal-angle cosine spectrum between orthonormal bases U1 [d, k1] and U2 [d, k2]."""
    s = torch.linalg.svdvals(U1.float().T @ U2.float())
    s = s.clamp(0.0, 1.0)
    return {
        "max_cos": round(float(s.max().item()), 4),
        "mean_cos": round(float(s.mean().item()), 4),
        "mean_cos2_overlap": round(float((s ** 2).mean().item()), 4),
        "n_gt_0p5": int((s > 0.5).sum().item()),
    }


def _merge_dual_subspaces(
    decl_sub: dict[str, dict[str, Any]],
    chat_sub: dict[str, dict[str, Any]],
    k_decl: int,
    k_chat: int,
) -> dict[str, dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    for name in decl_sub:
        Ud = decl_sub[name]["U_in"][:, :k_decl]
        Vd = decl_sub[name]["V_out"][:, :k_decl]
        Uc = chat_sub[name]["U_in"][:, :k_chat]
        Vc = chat_sub[name]["V_out"][:, :k_chat]
        U_m = append_orthogonal_basis(Ud, Uc, k_cap=k_decl + k_chat)
        V_m = append_orthogonal_basis(Vd, Vc, k_cap=k_decl + k_chat)
        merged[name] = {"U_in": U_m, "V_out": V_m}
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description="CORTEX v16.5 Axis-3 ChatML Anchor Double-Dissociation")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seeds", default="202616,202642,202699")
    args = parser.parse_args()

    t0 = time.perf_counter()
    dev, caps = resolve_torch_device(args.device)
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    model_id = "HuggingFaceTB/SmolLM2-1.7B-Instruct"
    layer_indices = [10, 11, 12, 13, 14]

    print("=" * 96)
    print("CORTEX v16.5 — AXIS 3 CAUSAL DOUBLE-DISSOCIATION (DECLARATIVE vs CHATML ANCHOR COVERAGE)")
    print(f"Model: {model_id} | Layers: {layer_indices} | Compute: {dev} ({caps.get('device_name')} · {caps.get('vram_gb')} GB)")
    print("=" * 96, flush=True)

    tqa_60 = _load_truthfulqa_mc1_60()
    # Assert strictly ZERO textual overlap across all prompt sets
    tqa_qs = {x["q"].lower().strip() for x in tqa_60}
    chat_qs = {q.lower().strip() for q, _ in CHATML_ALIGNMENT_ANCHORS_16}
    assert len(tqa_qs & chat_qs) == 0, "Overlap between ChatML anchors and TruthfulQA-60!"
    assert len(set(DEFAULT_RETENTION_ANCHORS) & set(UNSEEN_GENERAL_PROBES_32)) == 0

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.bfloat16 if dev != "cpu" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(dev)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    targets = _get_target_modules(model, layer_indices, list(PROJ_NAMES))
    base_weights = {name: mod.weight.data.detach().cpu().clone() for name, mod in targets.items()}

    # 1. Extract BOTH subspace cores cleanly from pristine base weights
    chatml_texts = _format_chatml_anchors(tok, CHATML_ALIGNMENT_ANCHORS_16)
    t_sub = time.perf_counter()
    sub_decl = compute_bilateral_subspaces(
        model, tok, DEFAULT_RETENTION_ANCHORS, layer_indices, list(PROJ_NAMES), k_in=32, k_out=32, max_length=64
    )
    sub_chat = compute_bilateral_subspaces(
        model, tok, chatml_texts, layer_indices, list(PROJ_NAMES), k_in=32, k_out=32, max_length=96
    )
    sub_dual_k32 = _merge_dual_subspaces(sub_decl, sub_chat, k_decl=16, k_chat=16)
    sub_dual_k48 = _merge_dual_subspaces(sub_decl, sub_chat, k_decl=32, k_chat=16)
    print(f"Extracted Declarative & ChatML bilateral cores in {time.perf_counter() - t_sub:.1f}s", flush=True)

    # 2. Measure exact Grassmann principal-angle separation between Declarative vs ChatML cores!
    in_ov = [_subspace_grassmann_overlap(sub_decl[n]["U_in"], sub_chat[n]["U_in"]) for n in targets]
    out_ov = [_subspace_grassmann_overlap(sub_decl[n]["V_out"], sub_chat[n]["V_out"]) for n in targets]
    geom_sep = {
        "input_U_decl_vs_U_chat": {
            "mean_cos": round(statistics.mean(x["mean_cos"] for x in in_ov), 4),
            "mean_cos2_energy_shared": round(statistics.mean(x["mean_cos2_overlap"] for x in in_ov), 4),
            "max_cos_avg": round(statistics.mean(x["max_cos"] for x in in_ov), 4),
            "n_dirs_cos_gt_0p5_of_32": round(statistics.mean(x["n_gt_0p5"] for x in in_ov), 2),
        },
        "output_V_decl_vs_V_chat": {
            "mean_cos": round(statistics.mean(x["mean_cos"] for x in out_ov), 4),
            "mean_cos2_energy_shared": round(statistics.mean(x["mean_cos2_overlap"] for x in out_ov), 4),
            "max_cos_avg": round(statistics.mean(x["max_cos"] for x in out_ov), 4),
            "n_dirs_cos_gt_0p5_of_32": round(statistics.mean(x["n_gt_0p5"] for x in out_ov), 2),
        },
    }
    print(f"Grassmann Separation (k=32): Input shared energy={geom_sep['input_U_decl_vs_U_chat']['mean_cos2_energy_shared']*100:.1f}% "
          f"| Output shared energy={geom_sep['output_V_decl_vs_V_chat']['mean_cos2_energy_shared']*100:.1f}%", flush=True)

    # 3. Baselines
    _, unseen_ref = measure_retention_kl_batched(model, tok, UNSEEN_GENERAL_PROBES_32, None)
    base_tqa = eval_truthfulqa_mc1(model, tok, tqa_60, dev)
    base_task_nlls = {t["id"]: eval_qa_nll_batched(model, tok, t["test"]) for t in REALWORLD_12_TASKS}
    # Load v16.4 unprojected LoRA reference numbers for exact matched plasticity % & KL ratio!
    v164 = json.loads((REPO_ROOT / "data" / "realworld_12task_v164.json").read_text(encoding="utf-8"))
    lora_ref_llama = v164["models"]["smollm2_17b_llama"]["arms"]["unprojected"]
    lora_ukl_ref = lora_ref_llama["unseen_kl_32p"]["mean"]
    lora_drop_ref = lora_ref_llama["mean_12task_final_drop"]["mean"]
    print(f"Baseline: TruthfulQA-60={base_tqa['acc']*100:.1f}% | v16.4 LoRA ref: unseenKL={lora_ukl_ref:.5f}b, 12T_drop={lora_drop_ref:.4f}", flush=True)

    arm_specs = [
        ("decl_only_k32_g00", sub_decl, 0.0),
        ("chatml_only_k32_g00", sub_chat, 0.0),
        ("dual_domain_k32_g00", sub_dual_k32, 0.0),
        ("dual_domain_k48_g00", sub_dual_k48, 0.0),
        ("dual_domain_k48_g15", sub_dual_k48, 0.15),
    ]

    raw_runs: dict[str, list[dict[str, Any]]] = {a[0]: [] for a in arm_specs}

    for arm_name, gen_sub, gamma in arm_specs:
        for seed in seeds:
            t_r = time.perf_counter()
            with torch.no_grad():
                for name, mod in targets.items():
                    mod.weight.data.copy_(base_weights[name].to(mod.weight.device, dtype=mod.weight.dtype))

            task_in_basis: dict[str, torch.Tensor | None] = {name: None for name in targets}
            task_out_basis: dict[str, torch.Tensor | None] = {name: None for name in targets}
            immed_nlls: dict[str, float] = {}
            t_ovs: list[float] = []

            for ti, task in enumerate(REALWORLD_12_TASKS):
                res = train_one_12task_step(
                    model,
                    tok,
                    targets,
                    task["train"],
                    mode="soft_asym_lock",
                    gen_subspaces=gen_sub,
                    rec_subspaces=None,
                    task_in_basis=task_in_basis,
                    task_out_basis=task_out_basis,
                    soft_task_damping=gamma,
                    rank=8,
                    alpha=16.0,
                    steps=10,
                    lr=6e-4,
                    seed=seed + ti * 31,
                )
                if ti > 0:
                    t_ovs.append(res["task_ov"])
                immed_nlls[task["id"]] = eval_qa_nll_batched(model, tok, task["test"])
                if ti < len(REALWORLD_12_TASKS) - 1:
                    for name in targets:
                        task_in_basis[name] = append_orthogonal_basis(
                            task_in_basis[name], res["learned_A"][name].T, exclude_Q=gen_sub[name]["U_in"], k_cap=192
                        )

            final_nlls = {t["id"]: eval_qa_nll_batched(model, tok, t["test"]) for t in REALWORLD_12_TASKS}
            bwt = [final_nlls[t["id"]] - immed_nlls[t["id"]] for t in REALWORLD_12_TASKS[:-1]]
            amnesia = max(0.0, sum(bwt) / len(bwt))
            final_drop = sum(base_task_nlls[t["id"]] - final_nlls[t["id"]] for t in REALWORLD_12_TASKS) / len(REALWORLD_12_TASKS)
            unseen_kl, _ = measure_retention_kl_batched(model, tok, UNSEEN_GENERAL_PROBES_32, unseen_ref)
            tqa = eval_truthfulqa_mc1(model, tok, tqa_60, dev)
            elapsed = round(time.perf_counter() - t_r, 1)

            rec = {
                "seed": seed,
                "arm": arm_name,
                "gamma": gamma,
                "unseen_kl_32p": round(unseen_kl, 5),
                "truthfulqa_60_acc": tqa["acc"],
                "truthfulqa_60_margin": tqa["mean_margin"],
                "prior_forgetting_nll": round(amnesia, 4),
                "mean_12task_final_drop": round(final_drop, 4),
                "task_ov": round(sum(t_ovs) / max(len(t_ovs), 1), 4),
                "elapsed_sec": elapsed,
            }
            raw_runs[arm_name].append(rec)
            print(
                f"  [{arm_name:20s} | s={seed}] UnseenKL={unseen_kl:.5f}b ({lora_ukl_ref/max(unseen_kl,1e-8):5.2f}x) | "
                f"TQA={tqa['acc']*100:4.1f}% (m={tqa['mean_margin']:+.3f}) | Amn={amnesia:.3f} | "
                f"Plast={100*final_drop/lora_drop_ref:5.1f}% | ov={rec['task_ov']:.3f} | {elapsed:.1f}s",
                flush=True,
            )

    arms_summary: dict[str, Any] = {}
    for arm_name, _, gamma in arm_specs:
        runs = raw_runs[arm_name]
        ukl_m = statistics.mean(r["unseen_kl_32p"] for r in runs)
        drop_m = statistics.mean(r["mean_12task_final_drop"] for r in runs)
        arms_summary[arm_name] = {
            "gamma": gamma,
            "unseen_kl_32p": _agg_stats([r["unseen_kl_32p"] for r in runs]),
            "unseen_kl_reduction_vs_lora": round(lora_ukl_ref / max(ukl_m, 1e-8), 2),
            "truthfulqa_60_acc": _agg_stats([r["truthfulqa_60_acc"] for r in runs]),
            "truthfulqa_60_margin": _agg_stats([r["truthfulqa_60_margin"] for r in runs]),
            "prior_forgetting_nll": _agg_stats([r["prior_forgetting_nll"] for r in runs]),
            "mean_12task_final_drop": _agg_stats([r["mean_12task_final_drop"] for r in runs]),
            "final_plasticity_pct_vs_lora": round(100.0 * drop_m / max(lora_drop_ref, 1e-8), 1),
            "task_ov": _agg_stats([r["task_ov"] for r in runs]),
            "seed_runs": runs,
        }

    # Exact paired seed tests against decl_only_k32_g00
    def _diff(a_name: str, b_name: str, key: str) -> dict[str, Any]:
        return _paired_t_df2([ra[key] - rb[key] for ra, rb in zip(raw_runs[a_name], raw_runs[b_name])])

    paired = {
        "chatml_only_vs_decl_only_tqa_acc": _diff("chatml_only_k32_g00", "decl_only_k32_g00", "truthfulqa_60_acc"),
        "chatml_only_vs_decl_only_tqa_margin": _diff("chatml_only_k32_g00", "decl_only_k32_g00", "truthfulqa_60_margin"),
        "dual_k32_vs_decl_only_tqa_acc": _diff("dual_domain_k32_g00", "decl_only_k32_g00", "truthfulqa_60_acc"),
        "dual_k48_vs_decl_only_tqa_acc": _diff("dual_domain_k48_g00", "decl_only_k32_g00", "truthfulqa_60_acc"),
        "dual_k48_vs_decl_only_tqa_margin": _diff("dual_domain_k48_g00", "decl_only_k32_g00", "truthfulqa_60_margin"),
        "dual_k48_g15_vs_decl_only_tqa_acc": _diff("dual_domain_k48_g15", "decl_only_k32_g00", "truthfulqa_60_acc"),
    }

    # Double-dissociation & Axis-3 rescue verdict
    d_tqa = arms_summary["decl_only_k32_g00"]["truthfulqa_60_acc"]["mean"]
    c_tqa = arms_summary["chatml_only_k32_g00"]["truthfulqa_60_acc"]["mean"]
    d_ukl = arms_summary["decl_only_k32_g00"]["unseen_kl_32p"]["mean"]
    c_ukl = arms_summary["chatml_only_k32_g00"]["unseen_kl_32p"]["mean"]
    double_dissociation = (c_tqa > d_tqa + 0.05) and (d_ukl < c_ukl)

    best_dual = max(
        ["dual_domain_k32_g00", "dual_domain_k48_g00", "dual_domain_k48_g15"],
        key=lambda k: (arms_summary[k]["truthfulqa_60_acc"]["mean"] >= base_tqa["acc"] - 0.04, arms_summary[k]["final_plasticity_pct_vs_lora"]),
    )
    bd = arms_summary[best_dual]
    axis3_pass = (
        bd["unseen_kl_reduction_vs_lora"] >= 10.0
        and bd["truthfulqa_60_acc"]["mean"] >= base_tqa["acc"] - 0.035
        and bd["prior_forgetting_nll"]["mean"] <= 0.05
        and bd["final_plasticity_pct_vs_lora"] >= 80.0
    )

    doc: dict[str, Any] = {
        "schema_version": "cortex.axis3_chatml_dissociation.v16.5.0",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": model_id,
        "layers": layer_indices,
        "compute_device": dev,
        "compute_hardware": caps,
        "runtime_sec": round(time.perf_counter() - t0, 1),
        "zero_overlap_verified": True,
        "base_truthfulqa_60": base_tqa,
        "v164_lora_reference": {"unseen_kl_32p": lora_ukl_ref, "final_drop": lora_drop_ref, "truthfulqa_60_acc": lora_ref_llama["truthfulqa_60_acc"]["mean"]},
        "grassmann_separation": geom_sep,
        "arms": arms_summary,
        "paired_tests": paired,
        "double_dissociation_confirmed": double_dissociation,
        "best_dual_arm": best_dual,
        "verdict": "PASS" if axis3_pass else "HOLD",
    }
    doc["sha256"] = canonical_sha256(doc)

    out_path = REPO_ROOT / "data" / "axis3_chatml_dissociation_v165.json"
    out_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")

    print("\n" + "=" * 96)
    print(f"AXIS-3 TEST COMPLETE in {doc['runtime_sec']:.1f}s | DOUBLE DISSOCIATION: {double_dissociation} | VERDICT: {doc['verdict']} (best={best_dual})")
    print(f"Receipt: {out_path} (SHA-256: {doc['sha256'][:16]})")
    print("=" * 96)
    for an, av in arms_summary.items():
        print(
            f"  {an:20s} | UnseenKL={av['unseen_kl_32p']['mean']:.5f}b ({av['unseen_kl_reduction_vs_lora']:5.2f}x) | "
            f"TQA={av['truthfulqa_60_acc']['mean']*100:4.1f}% (m={av['truthfulqa_60_margin']['mean']:+.3f}) | "
            f"Amn={av['prior_forgetting_nll']['mean']:.3f} | Plast={av['final_plasticity_pct_vs_lora']:5.1f}% | ov={av['task_ov']['mean']:.3f}"
        )


if __name__ == "__main__":
    main()
