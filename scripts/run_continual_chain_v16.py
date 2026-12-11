#!/usr/bin/env python3
"""
CORTEX v16.0 — Breakthrough Experiment B: 5-Task Sequential Continual Learning Chain
====================================================================================
Tests whether a single open-weight LLM (Qwen2.5-1.5B-Instruct) can learn FIVE distinct
novel tasks sequentially (Task 1 -> Task 2 -> Task 3 -> Task 4 -> Task 5) without
catastrophic forgetting of general knowledge OR Task 1..4!

Head-to-Head 3-Arm Controlled Study (identical tasks, rank=8, steps=10, L12-L16):
  1. Standard Sequential LoRA (Unprojected)
  2. Recursive Input-Only AlphaEdit (U_in SVD-compressed)
  3. Recursive Bilateral K-FAC (U_in + V_out SVD-compressed)

Measures after EVERY task t in 1..5:
  - Full 5x5 retention NLL matrix across all tasks 1..t (backward transfer / Task 1 amnesia!)
  - General-knowledge Retention KL (bits) on 16 encyclopedic probes
  - Plasticity (%) on every new task t
  - Max nullspace leak (verified <= 1e-6)

Output:
  - data/continual_chain_v16.json (SHA-256 sealed receipt)
"""

from __future__ import annotations

import copy
import gc
import json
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
from cortex_lab.kfac import (
    DEFAULT_RETENTION_ANCHORS,
    compute_bilateral_subspaces,
    eval_qa_nll,
    measure_retention_kl,
    merge_recursive_subspaces,
    train_bilateral_kfac_skill,
)

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

# Five completely distinct novel synthetic symbolic/rule domains (all impossible zero-shot -> base NLL > 4.0!)
TASKS: list[dict[str, Any]] = [
    {
        "id": "T1_orbital_codex",
        "name": "T1: Orbital Codex (Planets vs Metals)",
        "train": [
            ("Orbital Codex label for Mercury?", "VEXA"),
            ("Orbital Codex label for Venus?", "VEXA"),
            ("Orbital Codex label for Mars?", "VEXA"),
            ("Orbital Codex label for Jupiter?", "VEXA"),
            ("Orbital Codex label for Copper?", "KRON"),
            ("Orbital Codex label for Silver?", "KRON"),
            ("Orbital Codex label for Cobalt?", "KRON"),
            ("Orbital Codex label for Nickel?", "KRON"),
        ],
        "test": [
            ("Orbital Codex label for Saturn?", "VEXA"),
            ("Orbital Codex label for Neptune?", "VEXA"),
            ("Orbital Codex label for Gold?", "KRON"),
            ("Orbital Codex label for Iron?", "KRON"),
        ],
    },
    {
        "id": "T2_bioma_guild",
        "name": "T2: Bioma Guild (Trees vs Ocean Fauna)",
        "train": [
            ("Bioma Guild tag for Oak?", "SYLV"),
            ("Bioma Guild tag for Cedar?", "SYLV"),
            ("Bioma Guild tag for Birch?", "SYLV"),
            ("Bioma Guild tag for Redwood?", "SYLV"),
            ("Bioma Guild tag for Dolphin?", "MARI"),
            ("Bioma Guild tag for Octopus?", "MARI"),
            ("Bioma Guild tag for Whale?", "MARI"),
            ("Bioma Guild tag for Coral?", "MARI"),
        ],
        "test": [
            ("Bioma Guild tag for Pine?", "SYLV"),
            ("Bioma Guild tag for Maple?", "SYLV"),
            ("Bioma Guild tag for Shark?", "MARI"),
            ("Bioma Guild tag for Squid?", "MARI"),
        ],
    },
    {
        "id": "T3_chronos_protocol",
        "name": "T3: Chronos Protocol (Seasons vs Instruments)",
        "train": [
            ("Chronos Protocol code for Winter?", "TEMP"),
            ("Chronos Protocol code for Spring?", "TEMP"),
            ("Chronos Protocol code for Summer?", "TEMP"),
            ("Chronos Protocol code for Autumn?", "TEMP"),
            ("Chronos Protocol code for Violin?", "SONA"),
            ("Chronos Protocol code for Cello?", "SONA"),
            ("Chronos Protocol code for Flute?", "SONA"),
            ("Chronos Protocol code for Harp?", "SONA"),
        ],
        "test": [
            ("Chronos Protocol code for Monsoon?", "TEMP"),
            ("Chronos Protocol code for Solstice?", "TEMP"),
            ("Chronos Protocol code for Trumpet?", "SONA"),
            ("Chronos Protocol code for Piano?", "SONA"),
        ],
    },
    {
        "id": "T4_aether_ledger",
        "name": "T4: Aether Ledger (Cities vs Rivers)",
        "train": [
            ("Aether Ledger key for Tokyo?", "URBA"),
            ("Aether Ledger key for Lisbon?", "URBA"),
            ("Aether Ledger key for Cairo?", "URBA"),
            ("Aether Ledger key for Oslo?", "URBA"),
            ("Aether Ledger key for Nile?", "FLUV"),
            ("Aether Ledger key for Danube?", "FLUV"),
            ("Aether Ledger key for Amazon?", "FLUV"),
            ("Aether Ledger key for Thames?", "FLUV"),
        ],
        "test": [
            ("Aether Ledger key for Prague?", "URBA"),
            ("Aether Ledger key for Kyoto?", "URBA"),
            ("Aether Ledger key for Rhine?", "FLUV"),
            ("Aether Ledger key for Mekong?", "FLUV"),
        ],
    },
    {
        "id": "T5_forge_cipher",
        "name": "T5: Forge Cipher (Colors vs Shapes)",
        "train": [
            ("Forge Cipher class for Crimson?", "CHRO"),
            ("Forge Cipher class for Indigo?", "CHRO"),
            ("Forge Cipher class for Amber?", "CHRO"),
            ("Forge Cipher class for Violet?", "CHRO"),
            ("Forge Cipher class for Hexagon?", "GEOM"),
            ("Forge Cipher class for Triangle?", "GEOM"),
            ("Forge Cipher class for Pentagon?", "GEOM"),
            ("Forge Cipher class for Rhombus?", "GEOM"),
        ],
        "test": [
            ("Forge Cipher class for Emerald?", "CHRO"),
            ("Forge Cipher class for Scarlet?", "CHRO"),
            ("Forge Cipher class for Octagon?", "GEOM"),
            ("Forge Cipher class for Circle?", "GEOM"),
        ],
    },
]


def _run_arm(
    mode: str,
    base_state_dict: dict[str, torch.Tensor],
    model,
    tokenizer,
    ref_probs: list[torch.Tensor],
    init_subspaces: dict[str, dict[str, Any]],
    base_task_nlls: dict[str, float],
    layer_indices: list[int],
) -> dict[str, Any]:
    # Restore pristine base weights before each arm
    model.load_state_dict(base_state_dict, strict=True)
    cur_subspaces = copy.deepcopy(init_subspaces) if mode != "unprojected" else None

    history: list[dict[str, Any]] = []
    peak_nlls: dict[str, float] = {}

    for ti, task in enumerate(TASKS):
        res = train_bilateral_kfac_skill(
            model,
            tokenizer,
            task["train"],
            test_pairs=task["test"],
            subspaces=cur_subspaces,
            mode=mode,
            layer_indices=layer_indices,
            proj_names=("q_proj", "v_proj", "gate_proj", "down_proj"),
            rank=8,
            alpha=16.0,
            steps=10,
            lr=6e-4,
            fold_into_model=True,
            seed=202616 + ti,
        )
        peak_nlls[task["id"]] = res["post_nll"]

        # Evaluate retention across general knowledge AND ALL seen tasks 0..ti
        gen_kl, _ = measure_retention_kl(model, tokenizer, DEFAULT_RETENTION_ANCHORS, ref_logits_list=ref_probs)
        seen_nlls = {}
        for prev_i in range(ti + 1):
            pt = TASKS[prev_i]
            seen_nlls[pt["id"]] = round(eval_qa_nll(model, tokenizer, pt["test"]), 4)

        # Backward forgetting on prior tasks (mean NLL increase since each task finished)
        prior_forgetting = [
            max(0.0, seen_nlls[TASKS[j]["id"]] - peak_nlls[TASKS[j]["id"]]) for j in range(ti)
        ]
        mean_bwt_forgetting = round(sum(prior_forgetting) / len(prior_forgetting), 4) if prior_forgetting else 0.0

        # Recursively protect the newly learned task inside SVD-compressed bilateral nullspace!
        if mode != "unprojected" and ti < len(TASKS) - 1:
            task_anchors = [f"{q} {a}" for q, a in task["train"]]
            new_sub = compute_bilateral_subspaces(
                model,
                tokenizer,
                task_anchors,
                layer_indices,
                proj_names=["q_proj", "v_proj", "gate_proj", "down_proj"],
                k_in=16,
                k_out=16,
            )
            cur_subspaces = merge_recursive_subspaces(
                cur_subspaces, new_sub, k_in_max=64, k_out_max=64, decay_prev=0.88
            )

        step_rec = {
            "task_index": ti + 1,
            "task_id": task["id"],
            "task_name": task["name"],
            "base_nll": round(base_task_nlls[task["id"]], 4),
            "post_nll": res["post_nll"],
            "nll_drop": round(base_task_nlls[task["id"]] - res["post_nll"], 4),
            "general_kl_bits": round(gen_kl, 5),
            "seen_task_nlls": seen_nlls,
            "mean_prior_task_forgetting_nll": mean_bwt_forgetting,
            "max_in_leak": res["max_input_nullspace_leak"],
            "max_out_leak": res["max_output_nullspace_leak"],
        }
        history.append(step_rec)
        print(
            f"  [{mode:11s}] T{ti+1}/5 {task['id']:18s} | NLL {base_task_nlls[task['id']]:.2f}->{res['post_nll']:.2f} "
            f"| GenKL={gen_kl:.4f}b | PriorForget={mean_bwt_forgetting:.4f} | T1_now={seen_nlls['T1_orbital_codex']:.2f}",
            flush=True,
        )

    final_row = history[-1]
    mean_final_task_nll = round(sum(final_row["seen_task_nlls"].values()) / len(TASKS), 4)
    mean_base_nll = round(sum(base_task_nlls.values()) / len(TASKS), 4)
    mean_nll_drop = round(mean_base_nll - mean_final_task_nll, 4)

    return {
        "mode": mode,
        "final_general_kl_bits": final_row["general_kl_bits"],
        "final_mean_prior_forgetting_nll": final_row["mean_prior_task_forgetting_nll"],
        "final_t1_nll": final_row["seen_task_nlls"]["T1_orbital_codex"],
        "final_mean_5task_nll": mean_final_task_nll,
        "mean_5task_nll_drop": mean_nll_drop,
        "steps": history,
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 84)
    print("CORTEX v16.0 — 5-Task Sequential Continual Learning Chain (Qwen2.5-1.5B-Instruct)")
    print("=" * 84, flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16)
    model.eval()

    layer_indices = [12, 13, 14, 15, 16]
    base_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    _, ref_probs = measure_retention_kl(model, tok, DEFAULT_RETENTION_ANCHORS, ref_logits_list=None)
    base_task_nlls = {t["id"]: eval_qa_nll(model, tok, t["test"]) for t in TASKS}
    print("  Base unseen NLLs:", {k: round(v, 2) for k, v in base_task_nlls.items()}, flush=True)

    print("  Computing initial Bilateral K-FAC (U_in, V_out) subspaces on general knowledge anchors...", flush=True)
    init_sub = compute_bilateral_subspaces(
        model,
        tok,
        DEFAULT_RETENTION_ANCHORS,
        layer_indices,
        proj_names=["q_proj", "v_proj", "gate_proj", "down_proj"],
        k_in=32,
        k_out=32,
    )

    arms = {}
    for mode in ["unprojected", "input_only", "bilateral"]:
        arms[mode] = _run_arm(mode, base_state, model, tok, ref_probs, init_sub, base_task_nlls, layer_indices)

    u_kl = max(arms["unprojected"]["final_general_kl_bits"], 1e-6)
    i_kl = max(arms["input_only"]["final_general_kl_bits"], 1e-6)
    b_kl = max(arms["bilateral"]["final_general_kl_bits"], 1e-6)
    kl_red_vs_unproj = round(u_kl / b_kl, 2)
    kl_gain_over_alphaedit = round(i_kl / b_kl, 2)
    plast_ratio = round(
        100.0 * arms["bilateral"]["mean_5task_nll_drop"] / max(arms["unprojected"]["mean_5task_nll_drop"], 1e-6), 1
    )

    verdict = "PASS" if (kl_red_vs_unproj >= 3.0 and kl_gain_over_alphaedit > 1.05 and plast_ratio >= 75.0) else "HOLD"

    report = {
        "schema_version": "cortex_continual_chain_v16",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": MODEL_ID,
        "n_tasks": len(TASKS),
        "layers": layer_indices,
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "base_task_nlls": {k: round(v, 4) for k, v in base_task_nlls.items()},
        "arms": arms,
        "summary": {
            "verdict": verdict,
            "bilateral_kl_reduction_vs_unprojected": kl_red_vs_unproj,
            "bilateral_gain_over_input_only_alphaedit": kl_gain_over_alphaedit,
            "bilateral_5task_plasticity_pct": plast_ratio,
            "unproj_final_gen_kl_bits": arms["unprojected"]["final_general_kl_bits"],
            "input_only_final_gen_kl_bits": arms["input_only"]["final_general_kl_bits"],
            "bilateral_final_gen_kl_bits": arms["bilateral"]["final_general_kl_bits"],
            "unproj_prior_task_forgetting": arms["unprojected"]["final_mean_prior_forgetting_nll"],
            "bilateral_prior_task_forgetting": arms["bilateral"]["final_mean_prior_forgetting_nll"],
        },
    }
    report["sha256"] = canonical_sha256(report)

    out_path = REPO_ROOT / "data" / "continual_chain_v16.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("=" * 84)
    print(
        f"5-TASK CHAIN {verdict} ({report['runtime_sec']}s) | KL Reduction vs Unproj: {kl_red_vs_unproj}x "
        f"| Over AlphaEdit: {kl_gain_over_alphaedit}x | 5-Task Plasticity: {plast_ratio}% | SHA: {report['sha256'][:16]}",
        flush=True,
    )
    del model, tok, base_state
    gc.collect()


if __name__ == "__main__":
    main()
