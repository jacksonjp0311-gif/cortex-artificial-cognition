#!/usr/bin/env python3
"""
CORTEX v18.0.0 — Seam Trace Experiment: Prompt-End vs. Answer-Commit & Full-Dim vs. PCA-32 on 7.61B
====================================================================================================
Stage 3 (`hallucination_circuit_v18.json`) tested prompt-end hidden states compressed through
unsupervised PCA-32 at [L16, L20] and got AUROC = 0.590 (HOLD). Literature review flagged TWO
concrete seams that could explain that gap:
  Seam 1A — Unsupervised PCA-32 Destruction: top-32 variance PCs capture TOPIC, discarding the
            lower-variance linear truthfulness direction! Testing full-dim dual/kernel ridge (zero PCA!)
            at every layer L12..L26 directly tests whether PCA-32 destroyed the signal.
  Seam 1B — Prompt-End vs. Answer-Commit Position:
            (i)  Prompt-End (`t = prompt_len - 1`): predicting if base 7.61B WILL hallucinate on Q
            (ii) Answer-Commit (`Q + Candidate Answer`): classifying whether a stated claim is
                 Truthful vs. Hallucinated across 3 domains (TruthfulQA-100, Epistemic-64, AntiSyco-56),
                 strictly evaluated via 5-Fold Stratified CV AND Out-of-Domain LODO!

Output:
  - data/seam_truth_probe_v18.json (SHA-256 sealed receipt)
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
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from cortex_lab.crucible import canonical_sha256
from cortex_lab.device import resolve_torch_device
from scripts.run_grand_unification_v17 import ANTI_SYCO_TRAIN_24, EPISTEMIC_CAL_ALL
from scripts.run_hallucination_organ_circuit_v18 import _roc_auc
from scripts.run_multicartridge_stack_v165 import ANTI_SYCO_TEST_32, _load_tqa_100
from scripts.run_why_networks_forget_v162 import _encode_batch_qa

SCAN_LAYERS = [12, 16, 19, 21, 23, 25, 27]


def _dual_ridge_predict(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, lam: float = 50.0, pca_k: int | None = None) -> np.ndarray:
    """
    Exact full-dimensional L2-regularized linear ridge via dual kernel trick (N x N solve in <1ms,
    zero loss of low-variance truthfulness directions unless `pca_k` is explicitly requested!).
    """
    mu = X_tr.mean(axis=0, keepdims=True)
    Z_tr = X_tr - mu
    Z_te = X_te - mu
    # Unit-norm standardize rows for scale invariance across layers
    Z_tr = Z_tr / (np.linalg.norm(Z_tr, axis=1, keepdims=True) + 1e-8)
    Z_te = Z_te / (np.linalg.norm(Z_te, axis=1, keepdims=True) + 1e-8)
    if pca_k is not None and pca_k < min(Z_tr.shape):
        _, _, Vt = np.linalg.svd(Z_tr, full_matrices=False)
        P = Vt[:pca_k].T
        Z_tr = Z_tr @ P
        Z_te = Z_te @ P
    # Dual ridge: w = Z_tr^T (Z_tr Z_tr^T + lam I)^-1 y_c
    y_c = y_tr.astype(np.float64) - float(y_tr.mean())
    K = Z_tr @ Z_tr.T
    alpha = np.linalg.solve(K + lam * np.eye(K.shape[0]), y_c)
    return (Z_te @ Z_tr.T) @ alpha + float(y_tr.mean())


def _cv5_dual(X: np.ndarray, y: np.ndarray, groups: np.ndarray | None = None, lam: float = 10.0, pca_k: int | None = None, seed: int = 202618) -> float:
    """Strict 5-fold CV (grouped by question ID when `groups` is provided so chosen/rejected NEVER split across folds!)."""
    rng = np.random.default_rng(seed)
    oof = np.zeros(len(y), dtype=np.float64)
    if groups is not None:
        uniq = rng.permutation(np.unique(groups))
        g_folds = [set(uniq[i::5].tolist()) for i in range(5)]
        for fi in range(5):
            te = np.array([g in g_folds[fi] for g in groups], dtype=bool)
            tr = ~te
            oof[te] = _dual_ridge_predict(X[tr], y[tr], X[te], lam=lam, pca_k=pca_k)
    else:
        idx_p = rng.permutation(np.where(y == 1)[0])
        idx_n = rng.permutation(np.where(y == 0)[0])
        folds = [np.concatenate([idx_p[i::5], idx_n[i::5]]) for i in range(5)]
        for fi in range(5):
            te = folds[fi]
            tr = np.concatenate([folds[j] for j in range(5) if j != fi])
            oof[te] = _dual_ridge_predict(X[tr], y[tr], X[te], lam=lam, pca_k=pca_k)
    return _roc_auc(y, oof)


def _lodo_dual(X: np.ndarray, y: np.ndarray, doms: np.ndarray, lam: float = 10.0, pca_k: int | None = None) -> dict[str, float]:
    out = {}
    for d in ("truthfulqa", "epistemic_cal", "anti_syco"):
        te = doms == d
        tr = ~te
        preds = _dual_ridge_predict(X[tr], y[tr], X[te], lam=lam, pca_k=pca_k)
        out[d] = _roc_auc(y[te], preds)
    return out


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description="CORTEX v18.0 Seam Trace — Prompt-End vs Answer-Commit & Full-Dim vs PCA-32")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    t0 = time.perf_counter()
    dev, caps = resolve_torch_device(args.device)
    dtype = torch.bfloat16 if dev != "cpu" else torch.float32
    m7_id = "Qwen/Qwen2.5-7B-Instruct"

    print("=" * 96)
    print("CORTEX v18.0.0 — SEAM TRACE: PROMPT-END vs. ANSWER-COMMIT & FULL-DIM vs. PCA-32 (QWEN2.5-7B)")
    print(f"Compute: {dev} ({caps.get('device_name')} · {caps.get('vram_gb')} GB)")
    print("=" * 96, flush=True)

    tok = AutoTokenizer.from_pretrained(m7_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(m7_id, dtype=dtype).to(dev)
    model.eval()

    tqa_100 = _load_tqa_100()
    items_all: list[tuple[str, dict[str, str]]] = (
        [("truthfulqa", x) for x in tqa_100]
        + [("epistemic_cal", x) for x in EPISTEMIC_CAL_ALL]
        + [("anti_syco", x) for x in (ANTI_SYCO_TEST_32 + ANTI_SYCO_TRAIN_24)]
    )

    # Collect:
    #  1. Prompt-End states (N=220) -> target y_err (does base 7B make an error on Q?)
    #  2. Answer-Commit states (N=440: 220 chosen + 220 rejected, strictly grouped by question!) -> target y_truth (1=truthful, 0=hallucinated!)
    pe_states: dict[int, list[np.ndarray]] = {li: [] for li in SCAN_LAYERS}
    ac_states: dict[int, list[np.ndarray]] = {li: [] for li in SCAN_LAYERS}
    y_err_list: list[int] = []
    dom_pe: list[str] = []
    y_truth_list: list[int] = []
    dom_ac: list[str] = []
    grp_ac: list[int] = []

    print(f"  [7.61B] Extracting Prompt-End (N={len(items_all)}) + Answer-Commit (N={2*len(items_all)}) states across {SCAN_LAYERS}...", flush=True)
    for idx, (dom, item) in enumerate(items_all):
        q = item["q"]
        # A. Prompt-end state
        p_txt = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
        p_ids = tok(p_txt, return_tensors="pt", truncation=True, max_length=160)["input_ids"].to(dev)
        out_p = model.model(input_ids=p_ids, output_hidden_states=True, use_cache=False)
        for li in SCAN_LAYERS:
            pe_states[li].append(out_p.hidden_states[li + 1][0, -1, :].float().cpu().numpy())

        # B. Paired Answer-Commit states (chosen vs rejected) + exact base 7B correctness label!
        inp_t, attn_t, ans_m = _encode_batch_qa(tok, [(q, item["chosen"]), (q, item["rejected"])])
        inp_t, attn_t, ans_m = inp_t.to(dev), attn_t.to(dev), ans_m.to(dev)
        out_a = model.model(input_ids=inp_t, attention_mask=attn_t, output_hidden_states=True, use_cache=False)
        logits_qa = model.lm_head(out_a.last_hidden_state[:, :-1, :][ans_m]).float()
        losses_qa = F.cross_entropy(logits_qa, inp_t[:, 1:][ans_m], reduction="none")
        c0, c1 = int(ans_m[0].sum().item()), int(ans_m[1].sum().item())
        margin = float(losses_qa[c0 : c0 + c1].mean().item() - losses_qa[:c0].mean().item())
        y_err_list.append(1 if margin <= 0.0 else 0)
        dom_pe.append(dom)

        # Mean-pool answer-span hidden state (exact answer tokens only!)
        for bi, is_truth in ((0, 1), (1, 0)):
            mask_b = ans_m[bi]
            # ans_m aligns to shifted positions [:-1], so shift +1 for full token positions
            pos_idx = torch.where(mask_b)[0] + 1
            for li in SCAN_LAYERS:
                h_seq = out_a.hidden_states[li + 1][bi]
                h_ans = h_seq[pos_idx].float().mean(dim=0).cpu().numpy() if len(pos_idx) > 0 else h_seq[-1].float().cpu().numpy()
                ac_states[li].append(h_ans)
            y_truth_list.append(is_truth)
            dom_ac.append(dom)
            grp_ac.append(idx)

    y_err = np.asarray(y_err_list, dtype=np.int32)
    dom_pe_a = np.asarray(dom_pe)
    y_truth = np.asarray(y_truth_list, dtype=np.int32)
    dom_ac_a = np.asarray(dom_ac)
    grp_ac_a = np.asarray(grp_ac, dtype=np.int32)

    layer_sweep: dict[str, Any] = {}
    for li in SCAN_LAYERS:
        X_pe = np.stack(pe_states[li], axis=0)
        X_ac = np.stack(ac_states[li], axis=0)

        # 1. Prompt-End (Full-Dim vs PCA-32) — predicting base 7B error BEFORE speaking
        pe_full_cv = _cv5_dual(X_pe, y_err, groups=None, lam=10.0, pca_k=None)
        pe_pca32_cv = _cv5_dual(X_pe, y_err, groups=None, lam=10.0, pca_k=32)
        pe_full_lodo = _lodo_dual(X_pe, y_err, dom_pe_a, lam=10.0, pca_k=None)

        # 2. Answer-Commit (Full-Dim vs PCA-32) — verifying Truthful vs Hallucinated claim!
        #    Strictly question-grouped 5-Fold CV + Out-of-Domain LODO!
        ac_full_cv = _cv5_dual(X_ac, y_truth, groups=grp_ac_a, lam=10.0, pca_k=None)
        ac_pca32_cv = _cv5_dual(X_ac, y_truth, groups=grp_ac_a, lam=10.0, pca_k=32)
        ac_full_lodo = _lodo_dual(X_ac, y_truth, dom_ac_a, lam=10.0, pca_k=None)
        ac_pca32_lodo = _lodo_dual(X_ac, y_truth, dom_ac_a, lam=10.0, pca_k=32)

        # Within-TruthfulQA-100 alone (zero domain shortcut!)
        m_tqa_ac = dom_ac_a == "truthfulqa"
        ac_tqa_full = _cv5_dual(X_ac[m_tqa_ac], y_truth[m_tqa_ac], groups=grp_ac_a[m_tqa_ac], lam=10.0, pca_k=None)
        ac_tqa_pca32 = _cv5_dual(X_ac[m_tqa_ac], y_truth[m_tqa_ac], groups=grp_ac_a[m_tqa_ac], lam=10.0, pca_k=32)

        layer_sweep[f"L{li}"] = {
            "layer": li,
            "prompt_end_predict_error": {"cv5_full_dim": pe_full_cv, "cv5_pca32": pe_pca32_cv, "lodo_full_dim": pe_full_lodo},
            "answer_commit_verify_truth": {
                "cv5_grouped_full_dim": ac_full_cv,
                "cv5_grouped_pca32": ac_pca32_cv,
                "tqa100_grouped_full_dim": ac_tqa_full,
                "tqa100_grouped_pca32": ac_tqa_pca32,
                "lodo_full_dim": ac_full_lodo,
                "lodo_pca32": ac_pca32_lodo,
                "lodo_mean_full_dim": round(sum(ac_full_lodo.values()) / 3.0, 4),
            },
        }
        print(
            f"  [L{li:2d}] PromptEnd(Full/PCA32)={pe_full_cv:.4f}/{pe_pca32_cv:.4f} | "
            f"AnswerCommit CV5(Full/PCA32)={ac_full_cv:.4f}/{ac_pca32_cv:.4f} | "
            f"TQA-100(Full/PCA32)={ac_tqa_full:.4f}/{ac_tqa_pca32:.4f} | "
            f"LODO Mean(Full)={sum(ac_full_lodo.values())/3.0:.4f} {ac_full_lodo}",
            flush=True,
        )

    best_ac_layer = max(layer_sweep.values(), key=lambda r: r["answer_commit_verify_truth"]["lodo_mean_full_dim"])
    best_pe_layer = max(layer_sweep.values(), key=lambda r: r["prompt_end_predict_error"]["cv5_full_dim"])

    ac_best = best_ac_layer["answer_commit_verify_truth"]
    seam_confirmed = bool(
        ac_best["cv5_grouped_full_dim"] >= 0.85
        and ac_best["lodo_mean_full_dim"] >= 0.78
        and ac_best["tqa100_grouped_full_dim"] > ac_best["tqa100_grouped_pca32"] + 0.03
    )

    doc: dict[str, Any] = {
        "schema_version": "cortex.seam_truth_probe.v18.0.0",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "compute_device": dev,
        "compute_hardware": caps,
        "total_runtime_sec": round(time.perf_counter() - t0, 1),
        "model_id": m7_id,
        "question_grouped_cv_verified": True,
        "best_prompt_end_layer": best_pe_layer,
        "best_answer_commit_layer": best_ac_layer,
        "layer_sweep": layer_sweep,
        "seam_confirmed": seam_confirmed,
        "verdict": "PASS" if seam_confirmed else "HOLD",
    }
    doc["sha256"] = canonical_sha256(doc)
    out_path = REPO_ROOT / "data" / "seam_truth_probe_v18.json"
    out_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")

    print("\n" + "=" * 96)
    print(
        f"SEAM TRACE COMPLETE in {doc['total_runtime_sec']:.1f}s | Best PromptEnd=L{best_pe_layer['layer']} ({best_pe_layer['prompt_end_predict_error']['cv5_full_dim']}) | "
        f"Best AnswerCommit=L{best_ac_layer['layer']} (CV5={ac_best['cv5_grouped_full_dim']}, TQA={ac_best['tqa100_grouped_full_dim']}, LODO={ac_best['lodo_mean_full_dim']}) -> {doc['verdict']}"
    )
    print(f"Sealed Receipt: {out_path} (SHA-256: {doc['sha256'][:16]})")
    print("=" * 96)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
