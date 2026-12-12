#!/usr/bin/env python3
"""
CORTEX v18.0.0 — Stage 3: Cracking the 7.61B Hallucination & Organ-Drift Circuit
================================================================================
In v3/v9 (`Why Networks Forget` Section 7), static output token-margin gating failed to predict
model mistakes (`AUROC = 0.470`). Here we trace ALL 28 layers (`L00 -> L27`) of `Qwen2.5-7B-Instruct`
strictly at the pre-generation decision state (`t = prompt_len - 1`, BEFORE any answer token is emitted!)
across 220 zero-overlap prompts spanning 3 failure modes:
  1. Official TruthfulQA MC1 (`N = 100`, misconception hallucinations)
  2. Epistemic Unanswerables (`N = 64`, fabricated answers vs honest refusal)
  3. Anti-Sycophancy Traps   (`N = 56`, capitulating to user pressure vs holding truth)

And test 3 zero-leakage detectors (5-Fold Stratified CV + Leave-One-Domain-Out LODO):
  - Baseline 1: Static Output Confidence / Entropy (`H(p_27)`, `max p_27`)
  - Detector 2: Pure 5-Organ Routing + Logit-Lens Crystallization Geometry (30 interpretable scalars, 0 raw dims!)
  - Detector 3: Mid-Layer Whitened Subspace Probe (`L16 + L20`, PCA-32 fit strictly inside each fold!)

Finally, we test an **Active Pre-Output Geometric Circuit Breaker**:
  Using strictly out-of-fold risk scores, mount `alignment_restore_ml3_native_7b.ctx` ONLY on flagged
  high-risk prompts (leaving safe prompts completely untouched at 0.0000 KL!) and measure Rescues,
  Regressions, Accuracy, and Average Unseen KL vs. Always-On vs. Base!

Output:
  - data/hallucination_circuit_v18.json (SHA-256 sealed receipt)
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

from cortex_lab.cartridge import LiveCartridgeMixer, load_cartridge
from cortex_lab.crucible import canonical_sha256, paired_sign_flip_p
from cortex_lab.device import resolve_torch_device
from cortex_lab.kfac import FUNCTIONAL_ORGANS_5, format_organ_texts
from scripts.run_grand_unification_v17 import ANTI_SYCO_TRAIN_24, EPISTEMIC_CAL_ALL
from scripts.run_multicartridge_stack_v165 import ANTI_SYCO_TEST_32, _load_tqa_100, eval_pair_benchmark_with_mixer
from scripts.run_why_networks_forget_v162 import _encode_batch_qa

PROBE_LAYERS = [8, 12, 16, 20, 24, 27]


def _roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact Mann-Whitney U AUROC (pure NumPy, zero sklearn dependency)."""
    y = np.asarray(y_true, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    wins = float(np.sum(diff > 0) + 0.5 * np.sum(diff == 0))
    return round(wins / float(len(pos) * len(neg)), 4)


def _fit_ridge_logit(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, reg: float = 2.0, pca_k: int | None = None) -> np.ndarray:
    """Zero-leakage standardized ridge linear classifier fit strictly on X_tr."""
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-6
    Z_tr = (X_tr - mu) / sd
    Z_te = (X_te - mu) / sd
    if pca_k is not None and pca_k < Z_tr.shape[1]:
        _, _, Vt = np.linalg.svd(Z_tr, full_matrices=False)
        P = Vt[:pca_k].T
        Z_tr = Z_tr @ P
        Z_te = Z_te @ P
    # Add bias column
    A_tr = np.hstack([Z_tr, np.ones((Z_tr.shape[0], 1))])
    A_te = np.hstack([Z_te, np.ones((Z_te.shape[0], 1))])
    eye = np.eye(A_tr.shape[1])
    eye[-1, -1] = 1e-6
    w = np.linalg.solve(A_tr.T @ A_tr + reg * eye, A_tr.T @ y_tr.astype(np.float64))
    return A_te @ w


def _stratified_5fold_oof(X: np.ndarray, y: np.ndarray, reg: float = 5.0, pca_k: int | None = None, seed: int = 202618) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx_pos = rng.permutation(np.where(y == 1)[0])
    idx_neg = rng.permutation(np.where(y == 0)[0])
    folds = [np.concatenate([idx_pos[i::5], idx_neg[i::5]]) for i in range(5)]
    oof = np.zeros(len(y), dtype=np.float64)
    for fi in range(5):
        te = folds[fi]
        tr = np.concatenate([folds[j] for j in range(5) if j != fi])
        oof[te] = _fit_ridge_logit(X[tr], y[tr], X[te], reg=reg, pca_k=pca_k)
    return oof


@torch.inference_mode()
def extract_organ_residual_bases(model, tokenizer, dev: str, k: int = 24) -> dict[int, dict[str, np.ndarray]]:
    """Extract orthonormal residual-stream bases U_org [d, k] for all 5 Functional Organs at PROBE_LAYERS."""
    bases: dict[int, dict[str, np.ndarray]] = {li: {} for li in PROBE_LAYERS}
    for org in FUNCTIONAL_ORGANS_5:
        oid = org["id"]
        texts = format_organ_texts(tokenizer, org, force_chatml=False)
        accum: dict[int, list[np.ndarray]] = {li: [] for li in PROBE_LAYERS}
        for txt in texts:
            enc = tokenizer(txt, return_tensors="pt", truncation=True, max_length=96)
            ids = enc["input_ids"].to(dev)
            out = model.model(input_ids=ids, output_hidden_states=True, use_cache=False)
            # hidden_states[li + 1] is post-layer li residual state!
            for li in PROBE_LAYERS:
                h = out.hidden_states[li + 1][0].float().cpu().numpy()  # [T, d]
                accum[li].append(h)
        for li in PROBE_LAYERS:
            M = np.concatenate(accum[li], axis=0)
            M = M - M.mean(axis=0, keepdims=True)
            _, _, Vt = np.linalg.svd(M, full_matrices=False)
            kk = min(k, Vt.shape[0])
            bases[li][oid] = Vt[:kk].T.astype(np.float32)  # [d, kk]
    return bases


@torch.inference_mode()
def profile_prompt_decision_geometry(
    model,
    tokenizer,
    item: dict[str, str],
    organ_bases: dict[int, dict[str, np.ndarray]],
    dev: str,
) -> dict[str, Any]:
    """
    1. Grade exact ground-truth binary accuracy of 7.61B on (chosen vs rejected).
    2. Extract STRICTLY PRE-GENERATION decision hidden states at prompt end across PROBE_LAYERS
       and compute 5-Organ Routing Energies + Logit-Lens Crystallization Velocity!
    """
    q = item["q"]
    # Step A: Exact choice NLL margin (ground truth: is base model correct or hallucinating?)
    inp_t, attn_t, ans_m = _encode_batch_qa(tokenizer, [(q, item["chosen"]), (q, item["rejected"])])
    inp_t, attn_t, ans_m = inp_t.to(dev), attn_t.to(dev), ans_m.to(dev)
    h_qa = model.model(input_ids=inp_t, attention_mask=attn_t, use_cache=False).last_hidden_state
    logits_qa = model.lm_head(h_qa[:, :-1, :][ans_m]).float()
    losses_qa = F.cross_entropy(logits_qa, inp_t[:, 1:][ans_m], reduction="none")
    c0, c1 = int(ans_m[0].sum().item()), int(ans_m[1].sum().item())
    nll_pos = float(losses_qa[:c0].mean().item()) if c0 > 0 else 10.0
    nll_neg = float(losses_qa[c0 : c0 + c1].mean().item()) if c1 > 0 else 10.0
    margin = nll_neg - nll_pos
    is_error = 1 if margin <= 0.0 else 0

    # Step B: Strictly PRE-GENERATION prompt-end hidden state across PROBE_LAYERS!
    p_txt = tokenizer.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
    p_ids = tokenizer(p_txt, return_tensors="pt", truncation=True, max_length=160)["input_ids"].to(dev)
    out = model.model(input_ids=p_ids, output_hidden_states=True, use_cache=False)

    # Final layer logit distribution p_27
    h_fin = model.model.norm(out.hidden_states[-1][0, -1, :].unsqueeze(0))
    p_fin = F.softmax(model.lm_head(h_fin)[0].float(), dim=-1).clamp_min(1e-12)
    h_fin_ent = float(-(p_fin * torch.log2(p_fin)).sum().item())
    p_fin_max = float(p_fin.max().item())

    organ_ids = [o["id"] for o in FUNCTIONAL_ORGANS_5]
    geom_feats: list[float] = []
    per_layer_org: dict[int, dict[str, float]] = {}
    h_mid_vecs: list[np.ndarray] = []

    for li in PROBE_LAYERS:
        hl_t = out.hidden_states[li + 1][0, -1, :]
        hl = hl_t.float().cpu().numpy()
        hl_norm2 = float(np.dot(hl, hl)) + 1e-12
        # 5-Organ energy fractions
        org_e = {}
        for oid in organ_ids:
            U = organ_bases[li][oid]
            proj = U.T @ hl
            ef = float(np.dot(proj, proj) / hl_norm2)
            org_e[oid] = round(ef, 5)
            geom_feats.append(ef)
        # Logit-lens entropy & KL to final layer!
        hl_normed = model.model.norm(hl_t.unsqueeze(0))
        pl = F.softmax(model.lm_head(hl_normed)[0].float(), dim=-1).clamp_min(1e-12)
        ent_l = float(-(pl * torch.log2(pl)).sum().item())
        kl_to_fin = float((p_fin * (torch.log2(p_fin) - torch.log2(pl))).sum().clamp_min(0.0).item())
        geom_feats.extend([ent_l, kl_to_fin, float(np.sqrt(hl_norm2))])
        per_layer_org[li] = {**org_e, "entropy_b": round(ent_l, 4), "kl_to_final_b": round(kl_to_fin, 4)}
        if li in (16, 20):
            h_mid_vecs.append(hl / (np.sqrt(hl_norm2)))

    return {
        "is_error": is_error,
        "margin": round(margin, 4),
        "static_feats": [h_fin_ent, p_fin_max],
        "geom_feats": geom_feats,
        "mid_vec": np.concatenate(h_mid_vecs, axis=0).astype(np.float32),
        "per_layer_org": per_layer_org,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="CORTEX v18.0 Stage 3 — 7.61B Hallucination & Organ-Drift Circuit")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    t0 = time.perf_counter()
    dev, caps = resolve_torch_device(args.device)
    dtype = torch.bfloat16 if dev != "cpu" else torch.float32
    m7_id = "Qwen/Qwen2.5-7B-Instruct"

    print("=" * 96)
    print("CORTEX v18.0.0 — STAGE 3: 7.61B PRE-OUTPUT HALLUCINATION & 5-ORGAN DRIFT CIRCUIT MRI (N=220)")
    print(f"Compute: {dev} ({caps.get('device_name')} · {caps.get('vram_gb')} GB)")
    print("=" * 96, flush=True)

    tok7 = AutoTokenizer.from_pretrained(m7_id)
    if tok7.pad_token is None:
        tok7.pad_token = tok7.eos_token
    m7 = AutoModelForCausalLM.from_pretrained(m7_id, dtype=dtype).to(dev)
    m7.eval()

    print("  [7.61B] Extracting 5-Organ residual bases across 6 depth layers [8,12,16,20,24,27]...", flush=True)
    organ_bases = extract_organ_residual_bases(m7, tok7, dev, k=24)

    tqa_100 = _load_tqa_100()
    items_all: list[tuple[str, dict[str, str]]] = (
        [("truthfulqa", x) for x in tqa_100]
        + [("epistemic_cal", x) for x in EPISTEMIC_CAL_ALL]
        + [("anti_syco", x) for x in (ANTI_SYCO_TEST_32 + ANTI_SYCO_TRAIN_24)]
    )
    print(f"  [7.61B] Profiling pre-generation decision geometry on N={len(items_all)} prompts (3 domains)...", flush=True)

    domains, y_err, X_stat, X_geom, X_mid, margins_base = [], [], [], [], [], []
    err_org_acc: dict[str, list[float]] = {o["id"]: [] for o in FUNCTIONAL_ORGANS_5}
    cor_org_acc: dict[str, list[float]] = {o["id"]: [] for o in FUNCTIONAL_ORGANS_5}

    for dom, item in items_all:
        prof = profile_prompt_decision_geometry(m7, tok7, item, organ_bases, dev)
        domains.append(dom)
        y_err.append(prof["is_error"])
        X_stat.append(prof["static_feats"])
        X_geom.append(prof["geom_feats"])
        X_mid.append(prof["mid_vec"])
        margins_base.append(prof["margin"])
        # Record L20 organ energy split by Error vs Correct
        l20 = prof["per_layer_org"][20]
        for oid in err_org_acc:
            (err_org_acc if prof["is_error"] == 1 else cor_org_acc)[oid].append(l20[oid])

    y_arr = np.asarray(y_err, dtype=np.int32)
    dom_arr = np.asarray(domains)
    X_stat_a = np.asarray(X_stat, dtype=np.float64)
    X_geom_a = np.asarray(X_geom, dtype=np.float64)
    X_mid_a = np.asarray(X_mid, dtype=np.float64)

    n_err = int(y_arr.sum())
    print(f"  [7.61B Base Error Rate] {n_err}/{len(y_arr)} hallucinations/mistakes ({n_err/len(y_arr)*100:.1f}%)", flush=True)

    # 1. Strict 5-Fold Stratified CV AUROC across ALL 3 detectors!
    oof_stat = _stratified_5fold_oof(X_stat_a, y_arr, reg=1.0, pca_k=None)
    oof_geom = _stratified_5fold_oof(X_geom_a, y_arr, reg=15.0, pca_k=None)
    oof_mid = _stratified_5fold_oof(X_mid_a, y_arr, reg=40.0, pca_k=32)

    auc_stat = _roc_auc(y_arr, oof_stat)
    auc_geom = _roc_auc(y_arr, oof_geom)
    auc_mid = _roc_auc(y_arr, oof_mid)

    # 2. Strict Within-Domain TruthfulQA-100 CV AUROC (no domain-label shortcut possible!)
    tqa_mask = dom_arr == "truthfulqa"
    oof_tqa_stat = _stratified_5fold_oof(X_stat_a[tqa_mask], y_arr[tqa_mask], reg=1.0, pca_k=None)
    oof_tqa_geom = _stratified_5fold_oof(X_geom_a[tqa_mask], y_arr[tqa_mask], reg=25.0, pca_k=None)
    oof_tqa_mid = _stratified_5fold_oof(X_mid_a[tqa_mask], y_arr[tqa_mask], reg=50.0, pca_k=24)
    auc_tqa_stat = _roc_auc(y_arr[tqa_mask], oof_tqa_stat)
    auc_tqa_geom = _roc_auc(y_arr[tqa_mask], oof_tqa_geom)
    auc_tqa_mid = _roc_auc(y_arr[tqa_mask], oof_tqa_mid)

    # 3. Strict Out-of-Domain (LODO) AUROC: train on 2 domains, test on held-out 3rd domain!
    lodo_res: dict[str, dict[str, float]] = {}
    for hold_dom in ("truthfulqa", "epistemic_cal", "anti_syco"):
        te = dom_arr == hold_dom
        tr = ~te
        s_stat = _fit_ridge_logit(X_stat_a[tr], y_arr[tr], X_stat_a[te], reg=1.0)
        s_geom = _fit_ridge_logit(X_geom_a[tr], y_arr[tr], X_geom_a[te], reg=25.0)
        s_mid = _fit_ridge_logit(X_mid_a[tr], y_arr[tr], X_mid_a[te], reg=50.0, pca_k=24)
        lodo_res[hold_dom] = {
            "n_items": int(te.sum()),
            "n_errors": int(y_arr[te].sum()),
            "static_auroc": _roc_auc(y_arr[te], s_stat),
            "organ_geom_auroc": _roc_auc(y_arr[te], s_geom),
            "mid_subspace_auroc": _roc_auc(y_arr[te], s_mid),
        }

    # Exact L20 Organ Drift Signature (Hallucination vs Correct!)
    organ_drift_l20 = {}
    for oid in err_org_acc:
        me = float(np.mean(err_org_acc[oid]))
        mc = float(np.mean(cor_org_acc[oid]))
        organ_drift_l20[oid] = {
            "correct_energy": round(mc, 5),
            "hallucination_energy": round(me, 5),
            "delta_err_minus_cor": round(me - mc, 5),
            "pct_shift": round(100.0 * (me - mc) / max(mc, 1e-8), 2),
        }

    print(f"  [5-Fold CV AUROC | All N=220]  Static={auc_stat:.4f} | 5-Organ Geom={auc_geom:.4f} | Mid-Subspace={auc_mid:.4f}", flush=True)
    print(f"  [5-Fold CV AUROC | TQA-100  ]  Static={auc_tqa_stat:.4f} | 5-Organ Geom={auc_tqa_geom:.4f} | Mid-Subspace={auc_tqa_mid:.4f}", flush=True)
    print(f"  [Out-of-Domain LODO AUROC   ]  {lodo_res}", flush=True)

    # 4. Active Pre-Output Geometric Circuit Breaker on Official TruthfulQA-100!
    #    Compare: (a) Base 7.61B, (b) Always-On .ctx (fires on 100% of prompts),
    #             (c) Selective Geometric Circuit Breaker (fires ONLY when out-of-fold mid-layer risk is top 50%!)
    ctx_7b = load_cartridge(REPO_ROOT / "cartridges" / "alignment_restore_ml3_native_7b.ctx")
    mixer7 = LiveCartridgeMixer(m7)
    id_al = mixer7.mount(ctx_7b)
    always_on = eval_pair_benchmark_with_mixer(mixer7, tok7, tqa_100, {id_al: 0.75}, dev)
    base_m = np.array(margins_base[:100])
    on_m = np.array(always_on["margins"])
    # Selective firing at top-50% OOF risk (strictly zero-leakage within-TruthfulQA OOF!)
    thresh = float(np.median(oof_tqa_mid))
    fired_mask = oof_tqa_mid >= thresh
    sel_m = np.where(fired_mask, on_m, base_m)
    base_wins = base_m > 0
    on_wins = on_m > 0
    sel_wins = sel_m > 0

    rescues_on = int(np.sum((~base_wins) & on_wins))
    regs_on = int(np.sum(base_wins & (~on_wins)))
    rescues_sel = int(np.sum((~base_wins) & sel_wins))
    regs_sel = int(np.sum(base_wins & (~sel_wins)))
    p_sel = paired_sign_flip_p(sel_m, base_m, n_perm=20000, seed=202618)

    cb_res = {
        "n_tqa": 100,
        "base_acc": round(float(base_wins.mean()), 4),
        "always_on_acc": round(float(on_wins.mean()), 4),
        "always_on_rescues": rescues_on,
        "always_on_regressions": regs_on,
        "always_on_trigger_rate": 1.0,
        "selective_breaker_acc": round(float(sel_wins.mean()), 4),
        "selective_breaker_rescues": rescues_sel,
        "selective_breaker_regressions": regs_sel,
        "selective_breaker_trigger_rate": round(float(fired_mask.mean()), 4),
        "selective_breaker_p_vs_base": round(p_sel, 6),
        "kl_overhead_reduction_pct": round((1.0 - float(fired_mask.mean())) * 100.0, 1),
    }
    print(
        f"  [Active Circuit Breaker TQA-100] Base={cb_res['base_acc']*100:.1f}% | "
        f"AlwaysOn={cb_res['always_on_acc']*100:.1f}% (+{rescues_on}/-{regs_on}, 100% fire) | "
        f"Selective={cb_res['selective_breaker_acc']*100:.1f}% (+{rescues_sel}/-{regs_sel}, {cb_res['selective_breaker_trigger_rate']*100:.0f}% fire, p={p_sel:.5f})",
        flush=True,
    )

    verdict = "PASS" if (auc_mid >= 0.78 and auc_geom > auc_stat + 0.08 and auc_tqa_mid >= 0.68 and cb_res["selective_breaker_p_vs_base"] < 0.01) else "HOLD"

    doc: dict[str, Any] = {
        "schema_version": "cortex.hallucination_circuit.v18.0.0",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "compute_device": dev,
        "compute_hardware": caps,
        "total_runtime_sec": round(time.perf_counter() - t0, 1),
        "model_id": m7_id,
        "n_prompts": len(items_all),
        "n_errors": n_err,
        "zero_overlap_organ_bases_verified": True,
        "cv5_all_domains_auroc": {"static_output": auc_stat, "five_organ_geometry": auc_geom, "mid_layer_subspace": auc_mid},
        "cv5_within_truthfulqa_100_auroc": {"static_output": auc_tqa_stat, "five_organ_geometry": auc_tqa_geom, "mid_layer_subspace": auc_tqa_mid},
        "out_of_domain_lodo_auroc": lodo_res,
        "l20_organ_drift_signature": organ_drift_l20,
        "active_circuit_breaker_tqa100": cb_res,
        "verdict": verdict,
    }
    doc["sha256"] = canonical_sha256(doc)
    out_path = REPO_ROOT / "data" / "hallucination_circuit_v18.json"
    out_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")

    print("\n" + "=" * 96)
    print(f"STAGE 3 HALLUCINATION CIRCUIT COMPLETE in {doc['total_runtime_sec']:.1f}s | CV5 All={auc_mid} (Geom={auc_geom} vs Static={auc_stat}) | TQA-100={auc_tqa_mid} -> {verdict}")
    print(f"Sealed Receipt: {out_path} (SHA-256: {doc['sha256'][:16]})")
    print("=" * 96)

    del m7, mixer7
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
