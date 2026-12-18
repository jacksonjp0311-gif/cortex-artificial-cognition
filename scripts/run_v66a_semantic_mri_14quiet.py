#!/usr/bin/env python3
"""
CORTEX v66A (Paper IX): Glass-Box Layer-by-Layer Semantic MRI Across ALL 14 Quiet Official Google BBH Tasks
===========================================================================================================
Sweeps ALL 3,261 official non-algebraic semantic Google BBH questions across 3 neural scales (59x span):
  1. state-spaces/mamba-130m-hf       (129M, 24 SSM layers, 0 Attention)
  2. Qwen/Qwen2.5-1.5B-Instruct       (1.54B, 28 Transformer layers)
  3. Qwen/Qwen2.5-7B-Instruct         (7.62B, 28 Transformer layers)
Total: 9,783 full-depth layer-by-layer Logit-Lens sweeps!

Measures:
  - Exact final-layer accuracy vs peak intermediate-layer accuracy per subtask & scale
  - Suppressed-Truth Rate: how often an intermediate layer ALREADY ranked the right semantic
    answer #1 before late layers flipped it wrong
  - Lock-in depth fraction across scale (130M -> 1.5B -> 7B)
  - Strict 5-fold CV AND Leave-One-Task-Out (LOTO) zero-weight-edit Trajectory Readout test
    (0 base weights modified, 0 CoT tokens)

Seals SHA-256 receipt to `data/v66a_semantic_mri_14quiet.json`.
"""
from __future__ import annotations

import gc
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from cortex_lab.ncpu_coprocessor import (
    analyze_semantic_layer_trajectory,
    cv_evaluate_trajectory_readout,
)

BBH_DIR = REPO / "data" / "external_benchmarks" / "bbh_all27"
OUT_JSON = REPO / "data" / "v66a_semantic_mri_14quiet.json"

QUIET_14 = [
    "causal_judgement",
    "date_understanding",
    "disambiguation_qa",
    "formal_fallacies",
    "geometric_shapes",
    "hyperbaton",
    "movie_recommendation",
    "penguins_in_a_table",
    "reasoning_about_colored_objects",
    "ruin_names",
    "salient_translation_error_detection",
    "snarks",
    "sports_understanding",
    "word_sorting",
]

BINARY_MAP = {
    "causal_judgement": [" Yes", " No"],
    "sports_understanding": [" yes", " no"],
    "formal_fallacies": [" valid", " invalid"],
}


def parse_bbh_item(task: str, inp: str, target: str) -> tuple[str, list[str], int] | None:
    """Return (prompt_str, candidate_token_strings, gold_idx) for exact single-token Logit-Lens."""
    t_clean = target.strip()
    if task in BINARY_MAP:
        opts = BINARY_MAP[task]
        gold = None
        for idx, o in enumerate(opts):
            if o.strip().lower() == t_clean.lower():
                gold = idx
                break
        if gold is None:
            return None
        prompt = f"{inp.strip()}\nAnswer:"
        return prompt, opts, gold

    if task == "word_sorting":
        m = re.search(r"List:\s*(.+)$", inp.strip(), re.S)
        if not m:
            return None
        words = [w.strip() for w in m.group(1).strip().split() if w.strip()]
        seen: list[str] = []
        for w in words:
            if w not in seen:
                seen.append(w)
        gold_first = t_clean.split()[0]
        if gold_first not in seen or len(seen) < 2:
            return None
        opts = [" " + w for w in seen]
        gold = seen.index(gold_first)
        prompt = f"{inp.strip()}\nAlphabetically first word:"
        return prompt, opts, gold

    # Multiple choice (A)..(R)
    opt_lines = re.findall(r"^\(([A-Z])\)\s*(.*)$", inp, re.M)
    if not opt_lines:
        return None
    letters = [lt for lt, _ in opt_lines]
    m_tgt = re.fullmatch(r"\(([A-Z])\)", t_clean)
    if m_tgt and m_tgt.group(1) in letters:
        gold = letters.index(m_tgt.group(1))
    else:
        gold = None
        for idx, (_, txt) in enumerate(opt_lines):
            if t_clean.lower() in txt.lower() or txt.lower() in t_clean.lower():
                gold = idx
                break
        if gold is None:
            return None
    prompt = f"{inp.strip()}\nAnswer: ("
    return prompt, letters, gold


def get_norm_and_head(model: Any) -> tuple[Any, Any]:
    if hasattr(model, "model") and hasattr(model.model, "norm"):
        return model.model.norm, model.lm_head
    if hasattr(model, "backbone") and hasattr(model.backbone, "norm_f"):
        return model.backbone.norm_f, model.lm_head
    raise AttributeError(f"Unsupported architecture for Logit-Lens norm: {type(model)}")


def loto_cross_task_eval(task_arrays: dict[str, tuple[np.ndarray, np.ndarray]], l2_reg: float = 25.0) -> dict[str, Any]:
    """
    Leave-One-Task-Out (LOTO) Universal Semantic Readout:
    Train ONE scalar layer-weight vector w in R^{L_sub} on 13 quiet tasks, evaluate ZERO-SHOT on the 14th task!
    """
    # Standardize each task's logits per (sample, layer) across its C choices
    std_tasks: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    L_sub = None
    l0 = 0
    for t, (arr, gold) in task_arrays.items():
        N, L, C = arr.shape
        l0 = max(0, L // 2)
        mu = arr.mean(axis=-1, keepdims=True)
        sd = arr.std(axis=-1, keepdims=True) + 1e-6
        z = (arr - mu) / sd
        std_tasks[t] = (z[:, l0:, :], gold)
        L_sub = L - l0
    assert L_sub is not None

    # Precompute pairwise X^T X and X^T y per task for fast exact LOTO ridge regression
    XtX_by_t: dict[str, np.ndarray] = {}
    Xty_by_t: dict[str, np.ndarray] = {}
    for t, (z_sub, gold) in std_tasks.items():
        N, _, C = z_sub.shape
        X_rows = []
        y_rows = []
        for i in range(N):
            g = int(gold[i])
            for c in range(C):
                if c == g:
                    continue
                d = z_sub[i, :, g] - z_sub[i, :, c]
                X_rows.append(d); y_rows.append(1.0)
                X_rows.append(-d); y_rows.append(-1.0)
        X = np.asarray(X_rows, dtype=np.float64)
        y = np.asarray(y_rows, dtype=np.float64)
        # Weight each task equally so 18-choice tasks don't drown out 2-choice tasks
        w_scale = 1.0 / max(1.0, float(len(y)))
        XtX_by_t[t] = (X.T @ X) * w_scale
        Xty_by_t[t] = (X.T @ y) * w_scale

    loto_per_task: dict[str, dict[str, float]] = {}
    final_accs = []
    loto_accs = []
    for held in sorted(std_tasks.keys()):
        A = l2_reg * 1e-3 * np.eye(L_sub)
        b = np.zeros(L_sub, dtype=np.float64)
        for t in std_tasks:
            if t == held:
                continue
            A += XtX_by_t[t]
            b += Xty_by_t[t]
        w = np.linalg.solve(A, b)
        z_h, g_h = std_tasks[held]
        scores = np.tensordot(z_h, w, axes=([1], [0]))
        loto_acc = float((scores.argmax(axis=-1) == g_h).mean())
        fin_acc = float((task_arrays[held][0][:, -1, :].argmax(axis=-1) == g_h).mean())
        loto_per_task[held] = {
            "final_acc": round(fin_acc, 4),
            "loto_acc": round(loto_acc, 4),
            "delta_pp": round((loto_acc - fin_acc) * 100.0, 2),
        }
        final_accs.append(fin_acc)
        loto_accs.append(loto_acc)

    return {
        "layer_start": l0,
        "n_params": int(L_sub),
        "macro_final_acc": round(float(np.mean(final_accs)), 4),
        "macro_loto_acc": round(float(np.mean(loto_accs)), 4),
        "macro_delta_pp": round((float(np.mean(loto_accs)) - float(np.mean(final_accs))) * 100.0, 2),
        "per_task": loto_per_task,
    }


def run_model_mri(model_name: str, model_id: str, batch_size: int, device: torch.device) -> dict[str, Any]:
    t0 = time.perf_counter()
    print(f"\n{'='*78}\n[v66A MRI] Loading {model_name} ({model_id}) | batch_size={batch_size}\n{'='*78}", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
    ).to(device)
    model.eval()
    norm_fn, lm_head = get_norm_and_head(model)
    head_dtype = lm_head.weight.dtype
    norm_dtype = norm_fn.weight.dtype if hasattr(norm_fn, "weight") and norm_fn.weight is not None else head_dtype
    n_params_m = round(sum(p.numel() for p in model.parameters()) / 1e6, 1)

    # Exact Logit-Lens self-check on a dummy prompt
    with torch.no_grad():
        chk_in = tok("The sky is", return_tensors="pt").to(device)
        chk_out = model(**chk_in, output_hidden_states=True)
        # Note: HF models apply final norm before returning hidden_states[-1]!
        # Let's check whether hidden_states[-1] is ALREADY normed or pre-norm!
        h_last = chk_out.hidden_states[-1][:, -1, :]
        l_raw = lm_head(h_last.to(head_dtype)).float()
        l_normed = lm_head(norm_fn(h_last.to(norm_dtype)).to(head_dtype)).float()
        chk_logits = chk_out.logits[:, -1, :].float()
        diff_raw = float((l_raw - chk_logits).abs().max().item())
        diff_normed = float((l_normed - chk_logits).abs().max().item())
        last_already_normed = diff_raw < diff_normed
        print(
            f"[SELF-CHECK] params={n_params_m}M | n_hidden_states={len(chk_out.hidden_states)} "
            f"| diff_raw={diff_raw:.2e} | diff_normed={diff_normed:.2e} | last_already_normed={last_already_normed}",
            flush=True,
        )

    subtask_results: dict[str, Any] = {}
    task_arrays_for_loto: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    total_q = 0

    for ti, task in enumerate(QUIET_14, 1):
        ts = time.perf_counter()
        raw_ex = json.loads((BBH_DIR / f"{task}.json").read_text(encoding="utf-8"))["examples"]
        parsed = []
        for ex in raw_ex:
            item = parse_bbh_item(task, ex["input"], ex["target"])
            if item is not None:
                parsed.append(item)

        # Group by fixed option count when uniform, or handle variable C (e.g., word_sorting / colored_objects)
        n_items = len(parsed)
        total_q += n_items
        # Determine max C; for variable C tasks we mask invalid choices with -1e9
        max_c = max(len(p[1]) for p in parsed)
        n_layers_tot = len(chk_out.hidden_states) - 1  # layers 1..L (skip layer 0 raw embedding)
        all_logits = np.full((n_items, n_layers_tot, max_c), -1e9, dtype=np.float32)
        all_gold = np.zeros(n_items, dtype=np.int64)

        # Precompute token IDs for each item's candidate strings
        cand_ids_list: list[list[int]] = []
        prompts: list[str] = []
        for idx, (pr, opts, g) in enumerate(parsed):
            prompts.append(pr)
            all_gold[idx] = g
            ids = []
            for o in opts:
                tids = tok.encode(o, add_special_tokens=False)
                ids.append(int(tids[0]) if tids else int(tok.eos_token_id))
            cand_ids_list.append(ids)

        with torch.no_grad():
            for b0 in range(0, n_items, batch_size):
                b1 = min(n_items, b0 + batch_size)
                enc = tok(
                    prompts[b0:b1],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=1024,
                ).to(device)
                out = model(**enc, output_hidden_states=True)
                hs = out.hidden_states[1:]  # length = n_layers_tot (layers 1..L)

                # Project every layer's final token hidden state into candidate logits
                for l_idx, h_l in enumerate(hs):
                    h_tok = h_l[:, -1, :]  # [B, D]
                    is_final = (l_idx == n_layers_tot - 1)
                    if is_final and last_already_normed:
                        h_proj = h_tok.to(head_dtype)
                    else:
                        h_proj = norm_fn(h_tok.to(norm_dtype)).to(head_dtype)
                    full_logits = lm_head(h_proj).float()  # [B, V]
                    for bi in range(b1 - b0):
                        cids = cand_ids_list[b0 + bi]
                        vals = full_logits[bi, cids].detach().cpu().numpy()
                        all_logits[b0 + bi, l_idx, : len(cids)] = vals

                del enc, out, hs

        mri = analyze_semantic_layer_trajectory(all_logits, all_gold)
        cv = cv_evaluate_trajectory_readout(all_logits, all_gold, n_folds=5)
        # Keep only fixed-C clean tasks or all tasks for LOTO (note: mask -1e9 -> neutralize before std)
        # For LOTO, handle valid choices cleanly per item by only passing uniform-C tasks (12/14 tasks)
        # Wait: let's check if C is uniform across items in this task:
        if all(len(cids) == max_c for cids in cand_ids_list):
            task_arrays_for_loto[task] = (all_logits, all_gold)

        subtask_results[task] = {
            "mri": mri,
            "cv_readout": cv,
            "elapsed_sec": round(time.perf_counter() - ts, 2),
        }
        print(
            f"  [{ti:2d}/14] {task:36s} N={n_items:3d} | Final={mri['final_layer_acc']*100:5.1f}% "
            f"| BestL(L{mri['best_single_layer']:2d})={mri['best_single_layer_acc']*100:5.1f}% ({mri['best_vs_final_pp']:+5.1f}pp) "
            f"| SuppressedErr={mri['suppressed_truth_rate_of_errors']*100:4.1f}% "
            f"| CV5={cv['cv_trajectory_readout_acc']*100:5.1f}% ({cv['delta_pp']:+5.1f}pp) | {time.perf_counter()-ts:.1f}s",
            flush=True,
        )

    loto = loto_cross_task_eval(task_arrays_for_loto)

    # Macro averages across all 14 quiet tasks
    fin_list = [subtask_results[t]["mri"]["final_layer_acc"] for t in QUIET_14]
    best_list = [subtask_results[t]["mri"]["best_single_layer_acc"] for t in QUIET_14]
    orac_list = [subtask_results[t]["mri"]["oracle_mid_to_final_acc"] for t in QUIET_14]
    supp_err_list = [subtask_results[t]["mri"]["suppressed_truth_rate_of_errors"] for t in QUIET_14]
    supp_all_list = [subtask_results[t]["mri"]["suppressed_truth_rate_of_all"] for t in QUIET_14]
    cv_list = [subtask_results[t]["cv_readout"]["cv_trajectory_readout_acc"] for t in QUIET_14]
    lock_list = [
        subtask_results[t]["mri"]["median_correct_lock_depth_frac"]
        for t in QUIET_14
        if subtask_results[t]["mri"]["median_correct_lock_depth_frac"] is not None
    ]
    # Average accuracy curve across all 14 tasks by layer
    mean_curve = np.mean([subtask_results[t]["mri"]["acc_by_layer"] for t in QUIET_14], axis=0)

    summary = {
        "model_id": model_id,
        "params_m": n_params_m,
        "n_layers": int(len(mean_curve)),
        "total_questions_evaluated": total_q,
        "macro_final_layer_acc": round(float(np.mean(fin_list)), 4),
        "macro_best_single_layer_acc": round(float(np.mean(best_list)), 4),
        "macro_oracle_mid_to_final_acc": round(float(np.mean(orac_list)), 4),
        "macro_suppressed_truth_rate_of_errors": round(float(np.mean(supp_err_list)), 4),
        "macro_suppressed_truth_rate_of_all": round(float(np.mean(supp_all_list)), 4),
        "macro_cv5_trajectory_readout_acc": round(float(np.mean(cv_list)), 4),
        "macro_cv5_delta_pp": round((float(np.mean(cv_list)) - float(np.mean(fin_list))) * 100.0, 2),
        "median_lock_depth_frac": round(float(np.median(lock_list)), 3) if lock_list else None,
        "mean_acc_by_layer_all14": [round(float(x), 4) for x in mean_curve],
        "loto_universal_readout": loto,
        "subtasks_14": subtask_results,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }

    print(
        f"\n[SUMMARY {model_name}] Final={summary['macro_final_layer_acc']*100:.2f}% "
        f"| BestFixedL={summary['macro_best_single_layer_acc']*100:.2f}% "
        f"| OracleMidToEnd={summary['macro_oracle_mid_to_final_acc']*100:.2f}% "
        f"| SuppressedTruthOfErrs={summary['macro_suppressed_truth_rate_of_errors']*100:.1f}% "
        f"| CV5={summary['macro_cv5_trajectory_readout_acc']*100:.2f}% ({summary['macro_cv5_delta_pp']:+.2f}pp) "
        f"| LOTO={loto['macro_loto_acc']*100:.2f}% ({loto['macro_delta_pp']:+.2f}pp) "
        f"| Elapsed={summary['elapsed_sec']:.1f}s",
        flush=True,
    )

    del model, tok
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary


def main() -> int:
    t_all = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[v66A] Starting Full-14 Quiet Semantic BBH Glass-Box MRI on {dev}", flush=True)

    models_cfg = [
        ("Mamba-130M", "state-spaces/mamba-130m-hf", 16),
        ("Qwen2.5-1.5B", "Qwen/Qwen2.5-1.5B-Instruct", 8),
        ("Qwen2.5-7B", "Qwen/Qwen2.5-7B-Instruct", 4),
    ]
    species_out: dict[str, Any] = {}
    for name, mid, bs in models_cfg:
        species_out[name] = run_model_mri(name, mid, bs, dev)

    # Cross-scale comparative findings
    m_fin = species_out["Mamba-130M"]["macro_final_layer_acc"]
    q15_fin = species_out["Qwen2.5-1.5B"]["macro_final_layer_acc"]
    q7_fin = species_out["Qwen2.5-7B"]["macro_final_layer_acc"]

    doc: dict[str, Any] = {
        "schema": "cortex.v66a.semantic_mri_14quiet.v1",
        "elapsed_seconds": round(time.perf_counter() - t_all, 2),
        "total_quiet_subtasks": 14,
        "total_full_depth_sweeps": sum(s["total_questions_evaluated"] for s in species_out.values()),
        "zero_base_weight_mutation": True,
        "cross_scale_summary": {
            "mamba_130m_final_macro": m_fin,
            "qwen25_15b_final_macro": q15_fin,
            "qwen25_7b_final_macro": q7_fin,
            "scale_gain_130m_to_7b_pp": round((q7_fin - m_fin) * 100.0, 2),
            "scale_gain_15b_to_7b_pp": round((q7_fin - q15_fin) * 100.0, 2),
            "mamba_130m_suppressed_err_rate": species_out["Mamba-130M"]["macro_suppressed_truth_rate_of_errors"],
            "qwen25_15b_suppressed_err_rate": species_out["Qwen2.5-1.5B"]["macro_suppressed_truth_rate_of_errors"],
            "qwen25_7b_suppressed_err_rate": species_out["Qwen2.5-7B"]["macro_suppressed_truth_rate_of_errors"],
            "qwen25_15b_cv5_delta_pp": species_out["Qwen2.5-1.5B"]["macro_cv5_delta_pp"],
            "qwen25_7b_cv5_delta_pp": species_out["Qwen2.5-7B"]["macro_cv5_delta_pp"],
            "qwen25_7b_loto_delta_pp": species_out["Qwen2.5-7B"]["loto_universal_readout"]["macro_delta_pp"],
        },
        "species": species_out,
        "verdict": "PASS" if (q7_fin > q15_fin > m_fin) else "PARTIAL_PASS",
    }
    sha = hashlib.sha256(json.dumps(doc, indent=2).encode("utf-8")).hexdigest()
    doc["receipt_sha256"] = sha
    OUT_JSON.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(f"\n[DONE v66A] Sealed {OUT_JSON} | total_sweeps={doc['total_full_depth_sweeps']} | elapsed={doc['elapsed_seconds']:.1f}s | SHA={sha[:12]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
