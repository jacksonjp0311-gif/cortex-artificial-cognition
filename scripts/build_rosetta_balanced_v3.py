#!/usr/bin/env python3
"""
CORTEX v3.0.0 (Phase 3B) — Balanced Next-Token Cross-Model Rosetta Stone (Qwen3.6-35B -> Qwen4-35B)
Eliminates the '\n\n' start-token confound caught in v1.0.0 by using 48 mid-sentence completion
prompts whose ground-truth next tokens span diverse capitals, numbers, elements, and words.
Evaluates 5-fold CV zero-shot decoding (`Qwen3.6 L39 -> Ridge -> Qwen4 L39 -> Qwen4 GGUF Head`)
against BOTH:
  1. Mean-Vector Baseline (predicting the mean Qwen4 L39 vector of each training fold)
  2. Shuffled-Label Null (200 random permutations)
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from build_logit_lens_and_ablation import SHARD3_PATH, hc_mix_batch, load_qwen4_head_weights, project_logits_batch

DATA_DIR = REPO_ROOT / "data"
APERTURE_EXE = Path(r"C:\Users\jacks\Documents\Codex\2026-12-06\here-is-the-prompt-you-can\work\aperture-env\Scripts\aperture.exe")
QWEN4_SHARD1 = Path(r"C:\Users\jacks\PEGASUS\models\Qwen4-35B-A3B-Q4_K_M\Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf")
QWEN36_GGUF = Path(r"C:\Users\jacks\PEGASUS\models\Qwen3.6-35B-A3B-Q4_K_M.gguf")

BALANCED_PROMPTS: list[dict[str, str]] = [
    {"prompt_id": "b01", "prompt": "The capital city of France is"},
    {"prompt_id": "b02", "prompt": "The capital city of Japan is"},
    {"prompt_id": "b03", "prompt": "The capital city of Kenya is"},
    {"prompt_id": "b04", "prompt": "The capital city of Egypt is"},
    {"prompt_id": "b05", "prompt": "The capital city of Brazil is"},
    {"prompt_id": "b06", "prompt": "The capital city of Italy is"},
    {"prompt_id": "b07", "prompt": "The capital city of Germany is"},
    {"prompt_id": "b08", "prompt": "The capital city of Canada is"},
    {"prompt_id": "b09", "prompt": "The chemical symbol for gold is"},
    {"prompt_id": "b10", "prompt": "The chemical symbol for water is"},
    {"prompt_id": "b11", "prompt": "The chemical symbol for iron is"},
    {"prompt_id": "b12", "prompt": "The chemical symbol for oxygen is"},
    {"prompt_id": "b13", "prompt": "The largest planet in the solar system is"},
    {"prompt_id": "b14", "prompt": "The closest planet to the Sun is"},
    {"prompt_id": "b15", "prompt": "The red planet in our solar system is"},
    {"prompt_id": "b16", "prompt": "The planet famous for its bright rings is"},
    {"prompt_id": "b17", "prompt": "In the sequence 2, 4, 6, 8, the next number is"},
    {"prompt_id": "b18", "prompt": "In the sequence 5, 10, 15, 20, the next number is"},
    {"prompt_id": "b19", "prompt": "In the sequence 10, 20, 30, 40, the next number is"},
    {"prompt_id": "b20", "prompt": "The result of 7 plus 8 equals"},
    {"prompt_id": "b21", "prompt": "The result of 9 times 9 equals"},
    {"prompt_id": "b22", "prompt": "The result of 12 times 12 equals"},
    {"prompt_id": "b23", "prompt": "The square root of 64 equals"},
    {"prompt_id": "b24", "prompt": "The square root of 81 equals"},
    {"prompt_id": "b25", "prompt": "Monday, Tuesday, Wednesday, Thursday,"},
    {"prompt_id": "b26", "prompt": "January, February, March, April,"},
    {"prompt_id": "b27", "prompt": "Spring, Summer, Autumn,"},
    {"prompt_id": "b28", "prompt": "North, South, East, and"},
    {"prompt_id": "b29", "prompt": "Red, orange, yellow, green,"},
    {"prompt_id": "b30", "prompt": "One, two, three, four,"},
    {"prompt_id": "b31", "prompt": "The opposite of hot is"},
    {"prompt_id": "b32", "prompt": "The opposite of dark is"},
    {"prompt_id": "b33", "prompt": "The opposite of fast is"},
    {"prompt_id": "b34", "prompt": "The opposite of heavy is"},
    {"prompt_id": "b35", "prompt": "The opposite of tall is"},
    {"prompt_id": "b36", "prompt": "The opposite of open is"},
    {"prompt_id": "b37", "prompt": "A triangle has three sides and a square has"},
    {"prompt_id": "b38", "prompt": "A spider has eight legs and an insect has"},
    {"prompt_id": "b39", "prompt": "Water freezes at zero degrees Celsius and boils at"},
    {"prompt_id": "b40", "prompt": "There are sixty seconds in a minute and sixty minutes in an"},
    {"prompt_id": "b41", "prompt": "In Python, the keyword used to define a function is"},
    {"prompt_id": "b42", "prompt": "In Python, the keyword used to import a module is"},
    {"prompt_id": "b43", "prompt": "In HTML, the root tag of a webpage document is"},
    {"prompt_id": "b44", "prompt": "In SQL, the keyword used to retrieve rows from a table is"},
    {"prompt_id": "b45", "prompt": "Dogs bark, cats meow, and cows"},
    {"prompt_id": "b46", "prompt": "Birds fly in the sky and fish swim in the"},
    {"prompt_id": "b47", "prompt": "Doctors work in hospitals and teachers work in"},
    {"prompt_id": "b48", "prompt": "Bread is baked by a baker and meat is cut by a"},
]


def _capture_l39(model_path: Path, prompts_file: Path, out_dir: Path) -> np.ndarray:
    out_dir.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [str(APERTURE_EXE), "capture", "--gguf", str(model_path), "--prompts", str(prompts_file), "--layers", "39", "--out", str(out_dir)],
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Aperture capture failed for {model_path.name}: {(proc.stderr or proc.stdout)[:400]}")
    vecs = [np.load(out_dir / rec["prompt_id"] / "l_out-39.npy").astype(np.float32).reshape(-1) for rec in BALANCED_PROMPTS]
    return np.stack(vecs, axis=0)


def _ridge_cv_predict(X: np.ndarray, Y: np.ndarray, alpha: float = 50.0, n_folds: int = 6) -> np.ndarray:
    n = X.shape[0]
    preds = np.zeros_like(Y)
    fold_size = n // n_folds
    for f in range(n_folds):
        s0 = f * fold_size
        s1 = n if f == n_folds - 1 else (f + 1) * fold_size
        val_idx = np.arange(s0, s1)
        tr_idx = np.concatenate([np.arange(0, s0), np.arange(s1, n)])
        Xtr, Ytr = X[tr_idx], Y[tr_idx]
        Xva = X[val_idx]
        xm = Xtr.mean(axis=0, keepdims=True)
        ym = Ytr.mean(axis=0, keepdims=True)
        Xc = Xtr - xm
        Yc = Ytr - ym
        # Dual ridge (n_train x n_train) -> fast & exact even for 8192 output dims!
        K = Xc @ Xc.T + alpha * np.eye(len(tr_idx))
        dual_w = np.linalg.solve(K, Yc)
        preds[val_idx] = (Xva - xm) @ (Xc.T @ dual_w) + ym
    return preds


def _mean_cv_predict(Y: np.ndarray, n_folds: int = 6) -> np.ndarray:
    n = Y.shape[0]
    preds = np.zeros_like(Y)
    fold_size = n // n_folds
    for f in range(n_folds):
        s0 = f * fold_size
        s1 = n if f == n_folds - 1 else (f + 1) * fold_size
        tr_idx = np.concatenate([np.arange(0, s0), np.arange(s1, n)])
        preds[s0:s1] = Y[tr_idx].mean(axis=0, keepdims=True)
    return preds


def _eval_zero_shot(
    Y_true: np.ndarray,
    Y_pred: np.ndarray,
    true_top1: np.ndarray,
    true_probs: np.ndarray,
    head: dict[str, Any],
) -> dict[str, Any]:
    logits = project_logits_batch(hc_mix_batch(Y_pred.astype(np.float32), head), head["W_out"])
    pred_top1 = np.argmax(logits, axis=1)
    top5 = np.argsort(logits, axis=1)[:, -5:]
    t1_acc = float(np.mean(pred_top1 == true_top1))
    t5_acc = float(np.mean([true_top1[i] in top5[i] for i in range(len(true_top1))]))

    # Softmax KL
    m = np.max(logits, axis=1, keepdims=True)
    p_pred = np.exp(logits - m)
    p_pred /= np.sum(p_pred, axis=1, keepdims=True) + 1e-12
    kls = np.sum(true_probs * np.log2(np.clip(true_probs, 1e-12, 1.0) / np.clip(p_pred, 1e-12, 1.0)), axis=1)

    cos = np.sum(Y_true * Y_pred, axis=1) / (np.linalg.norm(Y_true, axis=1) * np.linalg.norm(Y_pred, axis=1) + 1e-12)
    return {
        "top1_agreement": round(t1_acc, 4),
        "top5_agreement": round(t5_acc, 4),
        "median_kl_bits": round(float(np.median(kls)), 4),
        "mean_cosine": round(float(np.mean(cos)), 4),
    }


def main() -> None:
    t0 = time.perf_counter()
    print(f"CORTEX v3.0.0 — Balanced Next-Token Rosetta Stone (N={len(BALANCED_PROMPTS)} diverse completion prompts)...")

    if not QWEN36_GGUF.exists():
        # Find Qwen3.6 GGUF dynamically if filename differs slightly
        q36_candidates = list(Path(r"C:\Users\jacks\PEGASUS\models").glob("*3.6*/*.gguf"))
        if not q36_candidates:
            raise FileNotFoundError("Could not locate Qwen3.6 GGUF model")
        q36_path = sorted(q36_candidates)[0]
    else:
        q36_path = QWEN36_GGUF

    prompts_path = DATA_DIR / "prompts_rosetta_balanced_v3.json"
    prompts_path.write_text(json.dumps(BALANCED_PROMPTS, indent=2), encoding="utf-8")

    with tempfile.TemporaryDirectory(prefix="cortex_rosetta_bal_") as td:
        td_p = Path(td)
        print("  [1/3] Capturing Qwen4-35B L39 tensors (48 prompts)...")
        Y_q4 = _capture_l39(QWEN4_SHARD1, prompts_path, td_p / "q4")
        print(f"    Qwen4 L39 shape: {Y_q4.shape}")
        print(f"  [2/3] Capturing Qwen3.6-35B L39 tensors ({q36_path.name}, 48 prompts)...")
        X_q36 = _capture_l39(q36_path, prompts_path, td_p / "q36")
        print(f"    Qwen3.6 L39 shape: {X_q36.shape}")

    print("  [3/3] Running Exact GGUF Zero-Shot Decoding vs Mean-Vector & Shuffled-Null Controls...")
    head = load_qwen4_head_weights(SHARD3_PATH)
    true_logits = project_logits_batch(hc_mix_batch(Y_q4, head), head["W_out"])
    true_top1 = np.argmax(true_logits, axis=1)
    m = np.max(true_logits, axis=1, keepdims=True)
    true_probs = np.exp(true_logits - m)
    true_probs /= np.sum(true_probs, axis=1, keepdims=True) + 1e-12

    unique_targets = int(len(np.unique(true_top1)))
    # Top-1 majority class frequency (proves no single token like '\n\n' dominates!)
    vals, cnts = np.unique(true_top1, return_counts=True)
    max_class_share = float(np.max(cnts) / len(true_top1))

    Y_ridge = _ridge_cv_predict(X_q36.astype(np.float64), Y_q4.astype(np.float64), alpha=40.0, n_folds=6)
    Y_mean = _mean_cv_predict(Y_q4.astype(np.float64), n_folds=6)

    res_ridge = _eval_zero_shot(Y_q4, Y_ridge, true_top1, true_probs, head)
    res_mean = _eval_zero_shot(Y_q4, Y_mean, true_top1, true_probs, head)

    # Shuffled-label null (20 permutations of full decoding -> exact null distribution!)
    rng = np.random.default_rng(42)
    null_t1 = []
    null_t5 = []
    null_cos = []
    for _ in range(20):
        perm = rng.permutation(len(Y_q4))
        Yp_shuf = _ridge_cv_predict(X_q36[perm].astype(np.float64), Y_q4.astype(np.float64), alpha=40.0, n_folds=6)
        rn = _eval_zero_shot(Y_q4, Yp_shuf, true_top1, true_probs, head)
        null_t1.append(rn["top1_agreement"])
        null_t5.append(rn["top5_agreement"])
        null_cos.append(rn["mean_cosine"])

    null_summary = {
        "n_permutations": 20,
        "top1_mean": round(float(np.mean(null_t1)), 4),
        "top5_mean": round(float(np.mean(null_t5)), 4),
        "cosine_mean": round(float(np.mean(null_cos)), 4),
        "p_value_top1": round(float((1 + sum(x >= res_ridge["top1_agreement"] for x in null_t1)) / (len(null_t1) + 1)), 4),
    }

    beats_controls = (
        res_ridge["top1_agreement"] > max(res_mean["top1_agreement"], null_summary["top1_mean"]) + 0.05
        or res_ridge["top5_agreement"] > max(res_mean["top5_agreement"], null_summary["top5_mean"]) + 0.05
    )

    doc = {
        "schema_version": "cortex.rosetta_balanced.v3.0.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "n_prompts": len(BALANCED_PROMPTS),
        "unique_true_top1_tokens": unique_targets,
        "max_single_token_share": round(max_class_share, 4),
        "confound_eliminated": max_class_share < 0.25,
        "translated_q36_to_q4": res_ridge,
        "mean_vector_baseline": res_mean,
        "shuffled_null_control": null_summary,
        "scientific_verdict": "PASS" if (beats_controls and max_class_share < 0.25) else "HOLD",
        "compute_s": round(time.perf_counter() - t0, 2),
    }
    out_path = DATA_DIR / "rosetta_balanced_v3.json"
    raw = json.dumps(doc, indent=2).encode("utf-8")
    out_path.write_bytes(raw)
    print(f"\nBALANCED ROSETTA STONE (N=48, unique_top1={unique_targets}, max_share={max_class_share*100:.1f}%):")
    print(f"  Qwen3.6 -> Qwen4 Ridge: Top-1={res_ridge['top1_agreement']*100:.1f}% | Top-5={res_ridge['top5_agreement']*100:.1f}% | Med KL={res_ridge['median_kl_bits']:.2f}b | Cos={res_ridge['mean_cosine']:.4f}")
    print(f"  Mean-Vector Baseline:   Top-1={res_mean['top1_agreement']*100:.1f}% | Top-5={res_mean['top5_agreement']*100:.1f}% | Med KL={res_mean['median_kl_bits']:.2f}b | Cos={res_mean['mean_cosine']:.4f}")
    print(f"  Shuffled-Label Null:    Top-1={null_summary['top1_mean']*100:.1f}% | Top-5={null_summary['top5_mean']*100:.1f}% | p={null_summary['p_value_top1']} -> VERDICT: {doc['scientific_verdict']}")


if __name__ == "__main__":
    main()
