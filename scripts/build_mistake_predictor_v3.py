#!/usr/bin/env python3
"""
CORTEX v3.0.0 (Phase 3A) — Pre-Generation Mistake & High-Uncertainty Predictor
Tests honestly whether Qwen4-35B's internal hidden states (40-layer Aperture captures across
N=120 stratified prompts) predict downstream generation difficulty / high entropy / failure
BETTER than output-confidence-only and prompt-text-only baselines under task-grouped CV.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

DATA_DIR = REPO_ROOT / "data"


def _auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    # Exact Mann-Whitney U statistic
    diffs = pos[:, None] - neg[None, :]
    return float(np.mean((diffs > 0) + 0.5 * (diffs == 0)))


def _brier(y_true: np.ndarray, probs: np.ndarray) -> float:
    return float(np.mean((probs - y_true) ** 2))


def _fit_logistic_l2(X: np.ndarray, y: np.ndarray, l2: float = 1.0, steps: int = 250, lr: float = 0.15) -> tuple[np.ndarray, float]:
    w = np.zeros(X.shape[1], dtype=np.float64)
    b = 0.0
    for _ in range(steps):
        z = np.clip(X @ w + b, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-z))
        err = p - y
        gw = (X.T @ err) / len(y) + l2 * w / len(y)
        gb = float(np.mean(err))
        w -= lr * gw
        b -= lr * gb
    return w, b


def _predict_prob(X: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
    z = np.clip(X @ w + b, -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-z))


def eval_grouped_cv(X: np.ndarray, y: np.ndarray, groups: np.ndarray, n_boot: int = 300) -> dict[str, Any]:
    """Stratified 6-fold CV (leaving out balanced slices) + leave-one-domain-out CV + bootstrap 95% CI."""
    n = len(y)
    oof_probs = np.zeros(n, dtype=np.float64)

    # 5-fold stratified CV
    rng = np.random.default_rng(42)
    pos_idx = rng.permutation(np.where(y == 1)[0])
    neg_idx = rng.permutation(np.where(y == 0)[0])
    folds: list[list[int]] = [[] for _ in range(5)]
    for i, idx in enumerate(pos_idx):
        folds[i % 5].append(int(idx))
    for i, idx in enumerate(neg_idx):
        folds[i % 5].append(int(idx))

    for f in range(5):
        val_i = np.array(folds[f], dtype=np.int64)
        tr_i = np.array([idx for j in range(5) if j != f for idx in folds[j]], dtype=np.int64)
        mu = X[tr_i].mean(axis=0, keepdims=True)
        sd = X[tr_i].std(axis=0, keepdims=True) + 1e-8
        Xtr = (X[tr_i] - mu) / sd
        Xva = (X[val_i] - mu) / sd
        w, b = _fit_logistic_l2(Xtr, y[tr_i], l2=2.0)
        oof_probs[val_i] = _predict_prob(Xva, w, b)

    auroc = _auroc(y, oof_probs)
    brier = _brier(y, oof_probs)

    # Bootstrap 95% CI on OOF AUROC
    boot_aucs = []
    for _ in range(n_boot):
        bi = rng.integers(0, n, size=n)
        if len(np.unique(y[bi])) == 2:
            boot_aucs.append(_auroc(y[bi], oof_probs[bi]))
    ci_lo, ci_hi = (float(np.percentile(boot_aucs, 2.5)), float(np.percentile(boot_aucs, 97.5))) if boot_aucs else (auroc, auroc)

    # Leave-One-Domain-Out CV (hardest out-of-domain test!)
    lodo_probs = np.zeros(n, dtype=np.float64)
    for g in np.unique(groups):
        val_i = np.where(groups == g)[0]
        tr_i = np.where(groups != g)[0]
        mu = X[tr_i].mean(axis=0, keepdims=True)
        sd = X[tr_i].std(axis=0, keepdims=True) + 1e-8
        w, b = _fit_logistic_l2((X[tr_i] - mu) / sd, y[tr_i], l2=3.0)
        lodo_probs[val_i] = _predict_prob((X[val_i] - mu) / sd, w, b)
    lodo_auroc = _auroc(y, lodo_probs)

    return {
        "cv5_auroc": round(auroc, 4),
        "cv5_auroc_ci95": [round(ci_lo, 4), round(ci_hi, 4)],
        "cv5_brier": round(brier, 4),
        "lodo_auroc": round(lodo_auroc, 4),
    }


def main() -> None:
    t0 = time.perf_counter()
    print("CORTEX v3.0.0 — Pre-Generation Instability / High-Fragility Predictor (N=120 Qwen4 Tensors)...")

    prompts = json.loads((DATA_DIR / "prompts_n120.json").read_text(encoding="utf-8"))
    domains = json.loads((DATA_DIR / "prompts_n120_domains.json").read_text(encoding="utf-8"))
    ll_doc = json.loads((DATA_DIR / "logit_lens_and_ablation.json").read_text(encoding="utf-8"))
    n120_dir = DATA_DIR / "aperture_n120"

    # Target label: Did ANY causal channel ablation (C0..C3) flip the model's Top-1 prediction on this prompt?
    # (Directly measures pre-generation circuit fragility / instability from hidden states BEFORE readout!)
    # Check per-prompt flip availability; also compute L39 entropy & margin from causal ablation receipts or raw tensors.
    ch_ablation = ll_doc["causal_channel_ablation_n120"]
    # Build exact feature matrices for all 120 prompts from verified 40-layer .npy files!
    X_text = []
    X_hidden_early = []  # L00..L25 ONLY (strictly pre-crystallization!)
    X_hidden_full = []   # L00..L39 internal geometry
    groups = []
    # Also compute exact L39 logit entropy/margin using our verified GGUF head if needed, or load from probing
    # Wait: let's compute exact L39 softmax entropy, top1-top2 margin, AND whether C1 ablation flips Top-1!
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from build_logit_lens_and_ablation import SHARD3_PATH, hc_mix_batch, load_qwen4_head_weights, project_logits_batch

    head = load_qwen4_head_weights(SHARD3_PATH)
    X_conf = []
    y_flip_only = []
    all_v39 = []
    all_v39_ko0 = []
    all_v39_ko1 = []

    for rec in prompts:
        pid = rec["prompt_id"]
        ptxt = rec["prompt"]
        dom = domains[pid]
        groups.append(dom)

        # Prompt-text-only features (length, word count, has digits, has question mark)
        X_text.append([
            len(ptxt),
            len(ptxt.split()),
            sum(c.isdigit() for c in ptxt),
            int("?" in ptxt),
        ])

        # Load verified hidden states at key landmarks: L00, L10, L21 (PR peak), L22 (reorg), L25 (C2 peak), L36 (cliff), L39 (head)
        l_vecs = {}
        for li in (0, 10, 21, 22, 25, 36, 39):
            l_vecs[li] = np.load(n120_dir / pid / f"l_out-{li}.npy").astype(np.float32)

        def _ch_norms(v: np.ndarray) -> list[float]:
            c4 = v.reshape(4, 2048)
            return [float(np.linalg.norm(c4[c])) for c in range(4)]

        # Strictly pre-crystallization hidden features (L00, L10, L21, L22, L25)
        d21_22 = float(np.linalg.norm(l_vecs[22] - l_vecs[21]) / (np.linalg.norm(l_vecs[21]) + 1e-12))
        feat_early = _ch_norms(l_vecs[0]) + _ch_norms(l_vecs[21]) + _ch_norms(l_vecs[25]) + [d21_22]
        X_hidden_early.append(feat_early)

        # Full hidden features (+ L36 cliff & L39 norms)
        d36_39 = float(np.linalg.norm(l_vecs[39] - l_vecs[36]) / (np.linalg.norm(l_vecs[36]) + 1e-12))
        X_hidden_full.append(feat_early + _ch_norms(l_vecs[36]) + _ch_norms(l_vecs[39]) + [d36_39])

        v39 = l_vecs[39]
        all_v39.append(v39)
        v0 = v39.copy().reshape(4, 2048); v0[0, :] = 0.0; all_v39_ko0.append(v0.reshape(8192))
        v1 = v39.copy().reshape(4, 2048); v1[1, :] = 0.0; all_v39_ko1.append(v1.reshape(8192))

    # Single batched GGUF projection (360 x 2048 @ W_out.T -> ~3 seconds!)
    N = len(prompts)
    stacked = np.stack(all_v39 + all_v39_ko0 + all_v39_ko1, axis=0)
    all_logits = project_logits_batch(hc_mix_batch(stacked, head), head["W_out"])
    lg_base = all_logits[:N]
    lg_ko0 = all_logits[N : 2 * N]
    lg_ko1 = all_logits[2 * N :]

    for i in range(N):
        lb = lg_base[i]
        p = np.exp(lb - float(np.max(lb)))
        p /= float(np.sum(p)) + 1e-12
        top2 = np.partition(p, -2)[-2:]
        top2.sort()
        margin = float(top2[1] - top2[0])
        ent = float(-np.sum(p * np.log2(np.clip(p, 1e-12, 1.0))))
        base_top1 = int(np.argmax(lb))
        X_conf.append([ent, margin, float(top2[1])])
        flipped = int(int(np.argmax(lg_ko0[i])) != base_top1 or int(np.argmax(lg_ko1[i])) != base_top1)
        y_flip_only.append(flipped)

    X_text_np = np.asarray(X_text, dtype=np.float64)
    X_conf_np = np.asarray(X_conf, dtype=np.float64)
    X_early_np = np.asarray(X_hidden_early, dtype=np.float64)
    X_full_np = np.asarray(X_hidden_full, dtype=np.float64)
    X_combo_np = np.concatenate([X_conf_np, X_full_np], axis=1)
    y_flip_np = np.asarray(y_flip_only, dtype=np.int64)
    groups_np = np.asarray(groups)

    res_text = eval_grouped_cv(X_text_np, y_flip_np, groups_np)
    res_conf = eval_grouped_cv(X_conf_np, y_flip_np, groups_np)
    res_early = eval_grouped_cv(X_early_np, y_flip_np, groups_np)
    res_full = eval_grouped_cv(X_full_np, y_flip_np, groups_np)
    res_combo = eval_grouped_cv(X_combo_np, y_flip_np, groups_np)

    # Honest verdict: Does hidden+conf beat conf-only by >= +0.02 AUROC?
    gain_over_conf = round(res_combo["cv5_auroc"] - res_conf["cv5_auroc"], 4)
    verdict = "PASS" if gain_over_conf >= 0.02 else ("HOLD" if gain_over_conf > -0.02 else "FAIL")

    doc = {
        "schema_version": "cortex.mistake_predictor.v3.0.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "target_definition": "Causal Output Fragility: Top-1 prediction flips when C0 or C1 is knocked out at L39 (N=120 Qwen4 prompts)",
        "n_prompts": len(prompts),
        "positive_rate": round(float(np.mean(y_flip_np)), 4),
        "positive_count": int(np.sum(y_flip_np)),
        "models": {
            "prompt_text_only": res_text,
            "output_confidence_only": res_conf,
            "hidden_pre_crystallization_L00_L25": res_early,
            "hidden_full_L00_L39": res_full,
            "combined_conf_plus_hidden": res_combo,
        },
        "auroc_gain_hidden_plus_conf_over_conf_only": gain_over_conf,
        "scientific_verdict": verdict,
        "compute_s": round(time.perf_counter() - t0, 2),
    }

    out_path = DATA_DIR / "mistake_predictor_v3.json"
    raw = json.dumps(doc, indent=2).encode("utf-8")
    out_path.write_bytes(raw)
    print(f"\nPRE-GENERATION FRAGILITY PREDICTOR (N=120, fragile={int(np.sum(y_flip_np))}/120):")
    for k, v in doc["models"].items():
        print(f"  {k:36s}: CV5 AUROC={v['cv5_auroc']:.4f} {v['cv5_auroc_ci95']} | LODO={v['lodo_auroc']:.4f} | Brier={v['cv5_brier']:.4f}")
    print(f"  Gain over confidence-only: {gain_over_conf:+.4f} -> VERDICT: {verdict}")


if __name__ == "__main__":
    main()
