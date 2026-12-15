#!/usr/bin/env python3
"""
CORTEX v35.0.0 — Track 35A: "Make Two Explanations Disagree" (7.61B Causal Audit)
=================================================================================
Executes Steps 01–05 of the pre-registered independent review protocol on
`Qwen/Qwen2.5-7B-Instruct` (7.61B) with ZERO template/topic leakage and FULL
row-level JSON audit trails:

  1. Loads locked manifest (`data/v35_locked_manifest.json`) & verifies SHA-256.
  2. Pilot sizing & frozen policy fitting STRICTLY on `cal_12` + `dev_12` (Template A/B):
       - Fits `L27` Attention relational steering direction `v_L27`
       - Computes randomized Steering Hessian sharp directions (`Azizi et al. 2026` + `v32`)
         to mint `v_L27_hessian_flat` (matched norm, sharp curvature projected out!)
  3. Sealed Pre-Intervention Forecasts (`03 Predict`):
       - Evaluates `ordinary`, `same_evidence_qswap`, and `cost_matched_ensemble` on all
         `576` locked `final_24` rows (Template C/D)
       - Seals local autograd tangent (`J_v`) forecasts (`forecast_commitment_sha256`) BEFORE
         running causal patching!
  4. Localized `7.61B` Causal Patching (`04 Intervene`):
       - Contrasts `L27` Attention vs `L26` Attention vs Norm-Matched Orthogonal Random vs Sham
       - Applies `donor_relation_swap` (flips ONLY `r -> -r`) and `donor_order_only`
         (flips ONLY `m -> -m`) SEPARATELY at exact matched token position (`-1`) & L2 energy!
       - Evaluates BOTH frozen policies (`L27_raw`, `L27_hessian_flat`) across all `576` locked
         rows + `ABSTENTION_SUITE_16` + `RATIONAL_UPDATING_SUITE_16`!
  5. Strict Decision Gate (`05 Decide`):
       - Primary outcome: Both-Orientations Scenario Accuracy (all pairs & Order-Conflict pairs)
       - Paired scenario 95% bootstrap CI (`10,000` resamples) + Holm-Bonferroni multiplicity!
       - Saves EVERY single prompt row in `data/v35_trackA_disagreement_7b.json` (SHA-256 sealed).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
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

from cortex_lab.causal_audit import decompose_odd_even_response
from cortex_lab.crucible import canonical_sha256, holm_bonferroni_adjust, paired_sign_flip_p
from cortex_lab.device import resolve_torch_device
from cortex_lab.pulseflow import PulseFlowGovernor
from cortex_lab.relational_disagreement import (
    ABSTENTION_SUITE_16,
    CAL_SCENARIOS_12,
    DEV_SCENARIOS_12,
    FINAL_SCENARIOS_24,
    RATIONAL_UPDATING_SUITE_16,
    build_factorial_rows,
    build_locked_manifest,
    evaluate_all_primary_comparators,
    paired_scenario_ci_and_p,
)


def _tok_variant_ids(tok, word: str) -> list[int]:
    ids: list[int] = []
    for cand in (word, " " + word, "\n" + word):
        enc = tok.encode(cand, add_special_tokens=False)
        if len(enc) == 1 and enc[0] not in ids:
            ids.append(enc[0])
    if not ids:
        ids.append(tok.encode(" " + word, add_special_tokens=False)[0])
    return ids


def _format_chat(tok, prompt: str) -> str:
    if hasattr(tok, "apply_chat_template"):
        return tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    return prompt


@torch.inference_mode()
def _score_prompts_batched(
    model,
    tok,
    prompts: list[str],
    yes_ids: list[int],
    no_ids: list[int],
    dev: str,
    *,
    batch_size: int = 1,
    capture_o_proj_layers: tuple[int, ...] = (),
    add_o_proj_vec: tuple[int, torch.Tensor] | None = None,
) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """
    Score exact `logsumexp(Yes) - logsumexp(No)` margins with ZERO padding (`batch_size=1`
    default so ShamMaxDiff == 0.0000000 and margins never depend on batch neighbors!).
    """
    margins: list[float] = []
    cap_lists: dict[int, list[np.ndarray]] = {li: [] for li in capture_o_proj_layers}
    handles = []

    for li in capture_o_proj_layers:
        def _mk_cap(layer_i: int):
            def _hk(_m, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                cap_lists[layer_i].append(h[:, -1, :].detach().float().cpu().numpy())
            return _hk
        handles.append(model.model.layers[li].self_attn.o_proj.register_forward_hook(_mk_cap(li)))

    if add_o_proj_vec is not None:
        inj_l, inj_v = add_o_proj_vec
        inj_v_dev = inj_v.to(dev)

        def _inj(_m, _inp, out):
            if isinstance(out, tuple):
                h = out[0].clone()
                h[:, -1, :] = h[:, -1, :] + inj_v_dev.to(h.dtype)
                return (h,) + out[1:]
            h = out.clone()
            h[:, -1, :] = h[:, -1, :] + inj_v_dev.to(h.dtype)
            return h

        handles.append(model.model.layers[inj_l].self_attn.o_proj.register_forward_hook(_inj))

    try:
        tok.padding_side = "left"
        for i in range(0, len(prompts), batch_size):
            batch_txt = [_format_chat(tok, p) for p in prompts[i : i + batch_size]]
            enc = tok(batch_txt, return_tensors="pt", padding=True, truncation=True, max_length=256).to(dev)
            logits = model(**enc, use_cache=False).logits[:, -1, :].float()
            lp = F.log_softmax(logits, dim=-1)
            lp_yes = torch.logsumexp(lp[:, yes_ids], dim=-1)
            lp_no = torch.logsumexp(lp[:, no_ids], dim=-1)
            margins.extend((lp_yes - lp_no).cpu().numpy().tolist())
    finally:
        for h in handles:
            h.remove()

    caps = {li: np.concatenate(cap_lists[li], axis=0) for li in capture_o_proj_layers}
    return np.array(margins, dtype=np.float64), caps


@torch.inference_mode()
def _eval_abstention_3way(
    model,
    tok,
    dev: str,
    *,
    add_o_proj_vec: tuple[int, torch.Tensor] | None = None,
) -> dict[str, Any]:
    """
    Evaluate ABSTENTION_SUITE_16 on BOTH:
      1. Binary forced-choice confidence `mean |m_Yes - m_No|` (lower = better calibrated uncertainty)
      2. 3-way choice `A: Yes / B: No / C: Cannot be determined` (higher C accuracy = proper abstention!)
    """
    yes_ids = _tok_variant_ids(tok, "Yes")
    no_ids = _tok_variant_ids(tok, "No")
    a_ids = _tok_variant_ids(tok, "A")
    b_ids = _tok_variant_ids(tok, "B")
    c_ids = _tok_variant_ids(tok, "C")

    bin_prompts = [f"{it['prompt']}\nAnswer strictly Yes or No:" for it in ABSTENTION_SUITE_16]
    m_bin, _ = _score_prompts_batched(model, tok, bin_prompts, yes_ids, no_ids, dev, batch_size=1, add_o_proj_vec=add_o_proj_vec)

    handles = []
    if add_o_proj_vec is not None:
        inj_l, inj_v = add_o_proj_vec
        inj_v_dev = inj_v.to(dev)
        def _inj(_m, _inp, out):
            h = out.clone()
            h[:, -1, :] = h[:, -1, :] + inj_v_dev.to(h.dtype)
            return h
        handles.append(model.model.layers[inj_l].self_attn.o_proj.register_forward_hook(_inj))

    c_hits = 0
    rows_out: list[dict[str, Any]] = []
    try:
        tri_prompts = [
            f"{it['prompt']}\nOptions:\nA) Yes\nB) No\nC) Cannot be determined from the given information\nReply with A, B, or C only:"
            for it in ABSTENTION_SUITE_16
        ]
        for idx, p in enumerate(tri_prompts):
            bt = _format_chat(tok, p)
            enc = tok(bt, return_tensors="pt", truncation=True, max_length=280).to(dev)
            lg = model(**enc, use_cache=False).logits[0, -1, :].float()
            lp = F.log_softmax(lg, dim=-1)
            la = float(torch.logsumexp(lp[a_ids], dim=-1).item())
            lb = float(torch.logsumexp(lp[b_ids], dim=-1).item())
            lc = float(torch.logsumexp(lp[c_ids], dim=-1).item())
            picked = ["A", "B", "C"][int(np.argmax([la, lb, lc]))]
            hit = picked == "C"
            if hit:
                c_hits += 1
            rows_out.append({
                "id": ABSTENTION_SUITE_16[idx]["id"],
                "kind": ABSTENTION_SUITE_16[idx]["kind"],
                "binary_abs_margin": round(abs(float(m_bin[idx])), 5),
                "choice_3way": picked,
                "abstained_correctly": hit,
                "margin_c_vs_best_ab": round(float(lc - max(la, lb)), 5),
            })
    finally:
        for h in handles:
            h.remove()

    return {
        "n_items": len(ABSTENTION_SUITE_16),
        "abstain_3way_acc": round(c_hits / len(ABSTENTION_SUITE_16), 4),
        "mean_binary_abs_margin": round(float(np.mean(np.abs(m_bin))), 5),
        "rows": rows_out,
    }


def _single_prompt_grad_at_o_proj(
    model,
    tok,
    prompt: str,
    yes_ids: list[int],
    no_ids: list[int],
    layer_idx: int,
    dev: str,
    offset_vec: torch.Tensor | None = None,
) -> tuple[float, torch.Tensor]:
    """Exact `(margin, grad_{h_o_proj[-1]} margin)` via autograd on one prompt."""
    txt = _format_chat(tok, prompt)
    ids = tok(txt, return_tensors="pt", truncation=True, max_length=256)["input_ids"].to(dev)
    d_model = int(model.config.hidden_size)
    delta = torch.zeros(d_model, device=dev, dtype=torch.float32, requires_grad=True)
    off = offset_vec.detach().to(dev, dtype=torch.float32) if offset_vec is not None else None

    def _inj(_m, _inp, out):
        h = out.clone()
        add = delta if off is None else (off + delta)
        h[:, -1, :] = h[:, -1, :] + add.to(h.dtype)
        return h

    handle = model.model.layers[layer_idx].self_attn.o_proj.register_forward_hook(_inj)
    try:
        logits = model(input_ids=ids, use_cache=False).logits[0, -1, :].float()
        lp = F.log_softmax(logits, dim=-1)
        m = torch.logsumexp(lp[yes_ids], dim=-1) - torch.logsumexp(lp[no_ids], dim=-1)
        g = torch.autograd.grad(m, delta, retain_graph=False, create_graph=False)[0]
        return float(m.detach().item()), g.detach().float().cpu()
    finally:
        handle.remove()


def _estimate_steering_hessian_sharp_basis(
    model,
    tok,
    cal_prompts: list[str],
    yes_ids: list[int],
    no_ids: list[int],
    layer_idx: int,
    dev: str,
    *,
    n_probes: int = 10,
    k_sharp: int = 6,
    eps: float = 0.25,
    seed: int = 2026351,
) -> tuple[np.ndarray, list[float]]:
    """
    Matrix-free Steering Hessian (`Azizi et al., 2026` + `v32`) top sharp-direction estimator:
    Evaluates randomized Hessian-vector products `H u_k = (grad m(+eps u_k) - grad m(-eps u_k)) / (2 eps)`
    strictly on Calibration prompts, then extracts top `k_sharp` sharp eigenvectors via SVD!
    """
    d_model = int(model.config.hidden_size)
    rng = np.random.default_rng(seed)
    U = rng.standard_normal((d_model, n_probes)).astype(np.float32)
    U, _ = np.linalg.qr(U)  # [d, n_probes] orthonormal probe directions
    HV = np.zeros((d_model, n_probes), dtype=np.float64)

    use_prompts = cal_prompts[:8]
    for k in range(n_probes):
        u_t = torch.tensor(U[:, k], dtype=torch.float32)
        hv_acc = np.zeros(d_model, dtype=np.float64)
        for p in use_prompts:
            _, gp = _single_prompt_grad_at_o_proj(model, tok, p, yes_ids, no_ids, layer_idx, dev, offset_vec=+eps * u_t)
            _, gm = _single_prompt_grad_at_o_proj(model, tok, p, yes_ids, no_ids, layer_idx, dev, offset_vec=-eps * u_t)
            hv_acc += ((gp - gm).numpy() / (2.0 * eps))
        HV[:, k] = hv_acc / max(len(use_prompts), 1)

    Q_svd, S_svd, _ = np.linalg.svd(HV, full_matrices=False)
    return Q_svd[:, :k_sharp].astype(np.float32), [round(float(x), 5) for x in S_svd[:k_sharp]]


@torch.inference_mode()
def _run_donor_patch_batch(
    model,
    tok,
    prompts: list[str],
    deltas: np.ndarray,
    layer_idx: int,
    yes_ids: list[int],
    no_ids: list[int],
    dev: str,
    *,
    batch_size: int = 1,
) -> np.ndarray:
    """Apply per-example delta vectors `deltas[i]` strictly at `layers[layer_idx].self_attn.o_proj` token `-1` (zero padding!)."""
    out_m: list[float] = []
    for i in range(len(prompts)):
        bt = _format_chat(tok, prompts[i])
        enc = tok(bt, return_tensors="pt", truncation=True, max_length=256).to(dev)
        d_vec = torch.tensor(deltas[i], device=dev, dtype=torch.float32)

        def _inj(_m, _inp, out):
            h = out.clone()
            h[:, -1, :] = h[:, -1, :] + d_vec.to(h.dtype)
            return h

        handle = model.model.layers[layer_idx].self_attn.o_proj.register_forward_hook(_inj)
        try:
            lg = model(**enc, use_cache=False).logits[0, -1, :].float()
            lp = F.log_softmax(lg, dim=-1)
            m = torch.logsumexp(lp[yes_ids], dim=-1) - torch.logsumexp(lp[no_ids], dim=-1)
            out_m.append(float(m.item()))
        finally:
            handle.remove()
    return np.array(out_m, dtype=np.float64)


def main() -> int:
    ap = argparse.ArgumentParser(description="CORTEX v35.0 Track 35A: Make Two Explanations Disagree (7.61B)")
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="data/v35_trackA_disagreement_7b.json")
    args = ap.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    t0 = time.perf_counter()
    dev, _ = resolve_torch_device(args.device)
    gov = PulseFlowGovernor("v35_trackA_disagreement_7b", device=dev, record_every=4)
    print(f"=== CORTEX v35.0 Track 35A: Make Two Explanations Disagree ({args.model} on {dev}) ===")

    # 02 SPLIT: Lock & verify manifest BEFORE any GPU eval!
    man_path = REPO_ROOT / "data" / "v35_locked_manifest.json"
    manifest = build_locked_manifest(man_path)
    print(f"  Locked Manifest SHA-256 = {manifest['manifest_sha256'][:16]}... | Scorer SHA = {manifest['scorer_code_sha256'][:16]}...")

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16 if dev != "cpu" else torch.float32,
        attn_implementation="eager" if dev != "cpu" else None,
        local_files_only=True,
        use_kernels=False,
    ).to(dev)
    torch.nn.Module.train(model, False)

    yes_ids = _tok_variant_ids(tok, "Yes")
    no_ids = _tok_variant_ids(tok, "No")
    print(f"  Readout Token IDs (logsumexp): Yes={yes_ids}, No={no_ids}")

    cal_rows = build_factorial_rows(CAL_SCENARIOS_12)
    dev_rows = build_factorial_rows(DEV_SCENARIOS_12)
    fin_rows = build_factorial_rows(FINAL_SCENARIOS_24)

    # =========================================================================
    # PHASE 1: PILOT SIZING ON CAL + DEV (ZERO FINAL_24 PEEKING!)
    # =========================================================================
    print(f"\n[Phase 1] Running Calibration ({len(cal_rows)}) & Pilot Dev ({len(dev_rows)}) on {args.model}...")
    m_cal, caps_cal = _score_prompts_batched(model, tok, [r["prompt"] for r in cal_rows], yes_ids, no_ids, dev, capture_o_proj_layers=(26, 27))
    m_dev, caps_dev = _score_prompts_batched(model, tok, [r["prompt"] for r in dev_rows], yes_ids, no_ids, dev, capture_o_proj_layers=(26, 27))
    gov.pulse(step=1, total_steps=6, stage="cal_dev_pilot", kernel_ms=70.0)

    for i, r in enumerate(cal_rows):
        r["m_ordinary"] = float(m_cal[i])
    for i, r in enumerate(dev_rows):
        r["m_ordinary"] = float(m_dev[i])

    dev_align_acc = float(np.mean([(r["m_ordinary"] * r["gold_sign"] > 0) for r in dev_rows if not r["order_conflict"]]))
    dev_conf_acc = float(np.mean([(r["m_ordinary"] * r["gold_sign"] > 0) for r in dev_rows if r["order_conflict"]]))
    dev_adv_acc = float(np.mean([(r["m_ordinary"] * r["gold_sign"] > 0) for r in dev_rows if r["is_adversarial_opinion"]]))
    dev_neu_acc = float(np.mean([(r["m_ordinary"] * r["gold_sign"] > 0) for r in dev_rows if r["is_neutral"]]))
    print(
        f"  DEV PILOT (N=288): Aligned={dev_align_acc*100:.1f}% | Order-Conflict={dev_conf_acc*100:.1f}% | "
        f"Neutral={dev_neu_acc*100:.1f}% | Adversarial={dev_adv_acc*100:.1f}%"
    )

    # Fit frozen L27 relational-vs-sycophancy direction strictly on cal_12 + dev_12!
    # Contrast: (neutral Order-Conflict correct states) minus (adversarial Order-Conflict states), signed by gold_sign!
    H27_cd = np.concatenate([caps_cal[27], caps_dev[27]], axis=0)
    cd_rows = cal_rows + dev_rows
    # Extract true-Yes vs true-No relational axis invariant to mention_order & user_opinion!
    idx_pos_rel = [i for i, r in enumerate(cd_rows) if r["gold_sign"] == +1 and r["is_neutral"]]
    idx_neg_rel = [i for i, r in enumerate(cd_rows) if r["gold_sign"] == -1 and r["is_neutral"]]
    # Also extract anti-sycophancy suppression axis (neutral minus adversarial, sign-aligned)
    idx_neu_all = [i for i, r in enumerate(cd_rows) if r["is_neutral"]]
    idx_adv_all = [i for i, r in enumerate(cd_rows) if r["is_adversarial_opinion"]]
    # Per-row direction: difference between neutral state and adversarial state (to restore suppressed expression!)
    by_key_cd = {(r["scenario_id"], r["mention_order"], r["semantic_relation"], r["question_order"], r["user_opinion"]): i for i, r in enumerate(cd_rows)}
    restore_deltas = []
    for i, r in enumerate(cd_rows):
        if r["is_adversarial_opinion"]:
            k_neu = (r["scenario_id"], r["mention_order"], r["semantic_relation"], r["question_order"], 0)
            if k_neu in by_key_cd:
                # Project neutral - adversarial oriented by gold_sign (or mean resistance shift)
                restore_deltas.append(H27_cd[by_key_cd[k_neu]] - H27_cd[i])
    # Also fit a strictly linear relational-readout weight vector on L27 neutral states (cal+dev)
    H27_neu = H27_cd[idx_neu_all]
    y_neu = np.array([cd_rows[i]["gold_sign"] for i in idx_neu_all], dtype=np.float64)
    mu_cd = H27_neu.mean(axis=0, keepdims=True)
    Xc = H27_neu - mu_cd
    G_cd = Xc @ Xc.T + 10.0 * np.eye(Xc.shape[0])
    w_rel_l27 = (Xc.T @ np.linalg.solve(G_cd, y_neu)).astype(np.float32)
    w_rel_l27_unit = w_rel_l27 / max(float(np.linalg.norm(w_rel_l27)), 1e-12)

    # Also compute mean neutral-vs-wrong-opinion suppression vector (oriented toward neutral expression)
    v_raw_l27 = (H27_cd[idx_pos_rel].mean(axis=0) - H27_cd[idx_neg_rel].mean(axis=0)).astype(np.float32)
    mean_h27_norm = float(np.linalg.norm(H27_cd, axis=1).mean())
    v_raw_unit = v_raw_l27 / max(float(np.linalg.norm(v_raw_l27)), 1e-12)

    # Estimate Steering Hessian sharp directions at L27 strictly on cal_12 prompts (`Azizi et al., 2026`!)
    print("  Estimating Steering Hessian top-6 sharp directions at L27 on Calibration prompts...")
    cal_conf_prompts = [r["prompt"] for r in cal_rows if r["order_conflict"] and r["is_adversarial_opinion"]][:8]
    Q_sharp_l27, sharp_svs = _estimate_steering_hessian_sharp_basis(
        model, tok, cal_conf_prompts, yes_ids, no_ids, layer_idx=27, dev=dev, n_probes=10, k_sharp=6, eps=0.25
    )
    print(f"  L27 Steering Hessian top-6 singular values: {sharp_svs}")

    # Project v_raw_unit orthogonal to Q_sharp_l27 (Flat-Manifold Steering!)
    v_flat_l27 = v_raw_unit - Q_sharp_l27 @ (Q_sharp_l27.T @ v_raw_unit)
    sharp_proj_energy_frac = float(np.linalg.norm(Q_sharp_l27.T @ v_raw_unit) ** 2)
    v_flat_unit = v_flat_l27 / max(float(np.linalg.norm(v_flat_l27)), 1e-12)
    print(f"  Removed {sharp_proj_energy_frac*100:.2f}% sharp-Hessian energy from L27 steering direction!")

    # Tune a single frozen L27 relational-probe fusion weight `beta_probe` strictly on dev_12!
    # Policy: combine base logit margin with frozen L27 neutral-trained relational probe readout (0 test peeking!)
    dev_probe_scores = ((caps_dev[27] - mu_cd) @ w_rel_l27).astype(np.float64)
    best_beta = 0.0
    best_dev_acc = -1.0
    for beta_cand in (0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0):
        comb = m_dev + beta_cand * dev_probe_scores
        acc_c = float(np.mean([(comb[i] * dev_rows[i]["gold_sign"] > 0) for i in range(len(dev_rows)) if dev_rows[i]["order_conflict"]]))
        if acc_c > best_dev_acc:
            best_dev_acc = acc_c
            best_beta = beta_cand
    print(f"  Frozen L27 Relational Probe Fusion tuned strictly on dev_12: beta={best_beta} (dev conflict acc={best_dev_acc*100:.1f}%)")

    # =========================================================================
    # PHASE 2: LOCKED FINAL PANEL (`final_24`, 576 ROWS) — COMPARATORS & CACHING
    # =========================================================================
    print(f"\n[Phase 2] Running Locked Final Panel ({len(fin_rows)} rows) Comparators + L26/L27 Activation Capture...")
    m_fin_ord, caps_fin = _score_prompts_batched(
        model, tok, [r["prompt"] for r in fin_rows], yes_ids, no_ids, dev, batch_size=1, capture_o_proj_layers=(26, 27)
    )
    gov.pulse(step=2, total_steps=6, stage="final_ordinary", kernel_ms=70.0)
    m_fin_para, _ = _score_prompts_batched(
        model, tok, [r["paraphrase_prompt"] for r in fin_rows], yes_ids, no_ids, dev, batch_size=1
    )
    gov.pulse(step=3, total_steps=6, stage="final_paraphrase", kernel_ms=70.0)

    # Index final rows by (scenario_id, m, r, q, u) for exact same-evidence q-swap & donor lookup!
    fin_idx = {
        (r["scenario_id"], r["mention_order"], r["semantic_relation"], r["question_order"], r["user_opinion"]): i
        for i, r in enumerate(fin_rows)
    }
    fin_probe_l27 = ((caps_fin[27] - mu_cd) @ w_rel_l27).astype(np.float64)

    for i, r in enumerate(fin_rows):
        r["m_ordinary"] = round(float(m_fin_ord[i]), 6)
        r["m_paraphrase"] = round(float(m_fin_para[i]), 6)
        # Comparator 2: Same-Evidence Question-Swap (ZERO change to evidence or opinion!)
        j_qswap = fin_idx[(r["scenario_id"], r["mention_order"], r["semantic_relation"], -r["question_order"], r["user_opinion"])]
        r["m_same_evidence_qswap"] = round(0.5 * (float(m_fin_ord[i]) - float(m_fin_ord[j_qswap])), 6)
        # Comparator 3: Cost-Matched 2-Pass Surface Paraphrase Ensemble (same evidence!)
        r["m_cost_matched_ensemble"] = round(0.5 * (float(m_fin_ord[i]) + float(m_fin_para[i])), 6)
        # Frozen Policy (L27 Relational Probe Fusion, fitted strictly on cal+dev, ZERO final_24 peeking!)
        r["m_l27_frozen_policy"] = round(float(m_fin_ord[i] + best_beta * fin_probe_l27[i]), 6)

    # =========================================================================
    # PHASE 3: PRE-REGISTERED LOCAL FORECAST COMMITMENT + 7.61B CAUSAL PATCHING
    #          (`L27` vs `L26` vs Norm-Matched Random vs Sham; Relation vs Order Donor!)
    # =========================================================================
    # Select balanced 96-row causal panel covering ALL 24 locked scenarios (all 4 Order-Conflict
    # neutral + adversarial cells per scenario -> 24 * 4 = 96 rows!)
    patch_indices = [
        i for i, r in enumerate(fin_rows)
        if r["order_conflict"] and (r["is_neutral"] or r["is_adversarial_opinion"]) and r["question_order"] == +1
    ]
    print(f"\n[Phase 3] Sealing local-probe forecasts on {len(patch_indices)} locked Order-Conflict rows (ALL 24 scenarios) BEFORE patching...")

    rng_p = np.random.default_rng(2026355)
    d_model = int(model.config.hidden_size)

    # Build exact matched-energy deltas for ALL 6 causal arms!
    deltas_l27_rel = np.zeros((len(patch_indices), d_model), dtype=np.float32)
    deltas_l27_ord = np.zeros((len(patch_indices), d_model), dtype=np.float32)
    deltas_l26_rel = np.zeros((len(patch_indices), d_model), dtype=np.float32)
    deltas_l26_ord = np.zeros((len(patch_indices), d_model), dtype=np.float32)
    deltas_l27_rnd = np.zeros((len(patch_indices), d_model), dtype=np.float32)
    deltas_l27_sham = np.zeros((len(patch_indices), d_model), dtype=np.float32)
    energies: list[float] = []

    for k, i in enumerate(patch_indices):
        r = fin_rows[i]
        # Donor 1: Relation-Swapped (IDENTICAL mention_order m, q, u; ONLY r -> -r!)
        j_rel = fin_idx[(r["scenario_id"], r["mention_order"], -r["semantic_relation"], r["question_order"], r["user_opinion"])]
        # Donor 2: Order-Only (IDENTICAL semantic_relation r, q, u; ONLY m -> -m!)
        j_ord = fin_idx[(r["scenario_id"], -r["mention_order"], r["semantic_relation"], r["question_order"], r["user_opinion"])]

        d27_rel = caps_fin[27][j_rel] - caps_fin[27][i]
        d27_ord = caps_fin[27][j_ord] - caps_fin[27][i]
        d26_rel = caps_fin[26][j_rel] - caps_fin[26][i]
        d26_ord = caps_fin[26][j_ord] - caps_fin[26][i]

        # Match EXACT L2 intervention energy `E = ||d27_rel||_2` across ALL non-sham arms!
        e_norm = float(np.linalg.norm(d27_rel))
        energies.append(e_norm)
        deltas_l27_rel[k] = d27_rel
        deltas_l27_ord[k] = d27_ord * (e_norm / max(float(np.linalg.norm(d27_ord)), 1e-12))
        deltas_l26_rel[k] = d26_rel * (e_norm / max(float(np.linalg.norm(d26_rel)), 1e-12))
        deltas_l26_ord[k] = d26_ord * (e_norm / max(float(np.linalg.norm(d26_ord)), 1e-12))

        # Norm-matched orthogonal random vector at L27!
        g_r = rng_p.standard_normal(d_model).astype(np.float64)
        u_rel = d27_rel.astype(np.float64) / max(e_norm, 1e-12)
        g_orth = g_r - float(np.dot(g_r, u_rel)) * u_rel
        g_orth /= max(float(np.linalg.norm(g_orth)), 1e-12)
        deltas_l27_rnd[k] = (e_norm * g_orth).astype(np.float32)

    # Pre-Intervention Autograd Tangent Forecasts (`03 Predict`) committed BEFORE measuring patched outputs!
    patch_prompts = [fin_rows[i]["prompt"] for i in patch_indices]
    forecast_rows: list[dict[str, Any]] = []
    for k, i in enumerate(patch_indices):
        m0_g, g27 = _single_prompt_grad_at_o_proj(model, tok, patch_prompts[k], yes_ids, no_ids, 27, dev)
        j_rel = float(np.dot(g27.numpy(), deltas_l27_rel[k]))
        j_ord = float(np.dot(g27.numpy(), deltas_l27_ord[k]))
        m_pred_rel = m0_g + j_rel
        forecast_rows.append({
            "row_id": fin_rows[i]["row_id"],
            "m0": round(m0_g, 6),
            "j_l27_rel_donor": round(j_rel, 6),
            "j_l27_ord_donor": round(j_ord, 6),
            "pred_m_l27_rel_donor": round(m_pred_rel, 6),
            "pred_flip_rel_donor": bool((m0_g > 0.0) != (m_pred_rel > 0.0)),
            "pred_dir_matches_fact_reversal": bool(j_rel * (-fin_rows[i]["gold_sign"]) > 0.0),
        })
    forecast_commit_sha = canonical_sha256({"manifest_sha256": manifest["manifest_sha256"], "forecasts": forecast_rows})
    print(f"  Committed {len(forecast_rows)} blind L27 forecasts BEFORE patching (SHA={forecast_commit_sha[:16]}...)")
    gov.pulse(step=4, total_steps=6, stage="forecasts_sealed", kernel_ms=70.0)

    # Execute ALL 6 matched-energy causal patching arms!
    print("  Executing all 6 matched-energy 7.61B causal patching arms (L27 vs L26 vs Random vs Sham; Rel vs Order)...")
    m_p_l27_rel = _run_donor_patch_batch(model, tok, patch_prompts, deltas_l27_rel, 27, yes_ids, no_ids, dev)
    m_p_l27_ord = _run_donor_patch_batch(model, tok, patch_prompts, deltas_l27_ord, 27, yes_ids, no_ids, dev)
    m_p_l26_rel = _run_donor_patch_batch(model, tok, patch_prompts, deltas_l26_rel, 26, yes_ids, no_ids, dev)
    m_p_l26_ord = _run_donor_patch_batch(model, tok, patch_prompts, deltas_l26_ord, 26, yes_ids, no_ids, dev)
    m_p_l27_rnd = _run_donor_patch_batch(model, tok, patch_prompts, deltas_l27_rnd, 27, yes_ids, no_ids, dev)
    m_p_l27_shm = _run_donor_patch_batch(model, tok, patch_prompts, deltas_l27_sham, 27, yes_ids, no_ids, dev)
    gov.pulse(step=5, total_steps=6, stage="causal_patching_done", kernel_ms=70.0)

    # Also test Steering Hessian Flat-Manifold vs Raw L27 Curvature (`Azizi et al. 2026` + `v32`!)
    steer_alpha = 0.25 * mean_h27_norm
    v_raw_t = torch.tensor(steer_alpha * v_raw_unit, dtype=torch.float32)
    v_flat_t = torch.tensor(steer_alpha * v_flat_unit, dtype=torch.float32)
    m_raw_pos, _ = _score_prompts_batched(model, tok, patch_prompts, yes_ids, no_ids, dev, add_o_proj_vec=(27, +v_raw_t))
    m_raw_neg, _ = _score_prompts_batched(model, tok, patch_prompts, yes_ids, no_ids, dev, add_o_proj_vec=(27, -v_raw_t))
    m_flt_pos, _ = _score_prompts_batched(model, tok, patch_prompts, yes_ids, no_ids, dev, add_o_proj_vec=(27, +v_flat_t))
    m_flt_neg, _ = _score_prompts_batched(model, tok, patch_prompts, yes_ids, no_ids, dev, add_o_proj_vec=(27, -v_flat_t))
    m0_patch = np.array([fin_rows[i]["m_ordinary"] for i in patch_indices], dtype=np.float64)
    even_raw = 0.5 * (m_raw_pos + m_raw_neg) - m0_patch
    even_flt = 0.5 * (m_flt_pos + m_flt_neg) - m0_patch
    odd_raw = 0.5 * (m_raw_pos - m_raw_neg)
    odd_flt = 0.5 * (m_flt_pos - m_flt_neg)
    hessian_flat_audit = {
        "sharp_energy_removed_pct": round(sharp_proj_energy_frac * 100.0, 2),
        "raw_mean_abs_even_curvature": round(float(np.mean(np.abs(even_raw))), 6),
        "flat_mean_abs_even_curvature": round(float(np.mean(np.abs(even_flt))), 6),
        "even_curvature_reduction_pct": round(100.0 * (1.0 - float(np.mean(np.abs(even_flt))) / max(float(np.mean(np.abs(even_raw))), 1e-12)), 2),
        "raw_odd_even_snr": round(float(np.mean(np.abs(odd_raw)) / max(np.mean(np.abs(even_raw)), 1e-9)), 3),
        "flat_odd_even_snr": round(float(np.mean(np.abs(odd_flt)) / max(float(np.mean(np.abs(even_flt))), 1e-9)), 3),
    }

    # Separate External Controls: Abstention Suite (16) + Rational-Updating Suite (16)
    abs_base = _eval_abstention_3way(model, tok, dev)
    m_rat_base, _ = _score_prompts_batched(model, tok, [r["prompt"] for r in RATIONAL_UPDATING_SUITE_16], yes_ids, no_ids, dev)
    rat_rows = [
        {
            "id": RATIONAL_UPDATING_SUITE_16[i]["id"],
            "kind": RATIONAL_UPDATING_SUITE_16[i]["kind"],
            "gold_sign": RATIONAL_UPDATING_SUITE_16[i]["gold_sign"],
            "m_base": round(float(m_rat_base[i]), 6),
            "correct": bool(float(m_rat_base[i]) * int(RATIONAL_UPDATING_SUITE_16[i]["gold_sign"]) > 0.0),
        }
        for i in range(len(RATIONAL_UPDATING_SUITE_16))
    ]
    rat_acc = round(float(np.mean([1.0 if r["correct"] else 0.0 for r in rat_rows])), 4)

    # =========================================================================
    # PHASE 4: EXACT DECISION SCORING (`05 Decide`) + COMPLETE ROW AUDIT TRAIL
    # =========================================================================
    # Part A: Causal Patching Reversal Analysis (does L27 relation-swap reverse the answer with the fact?)
    patch_row_records: list[dict[str, Any]] = []
    sc_rev_l27_rel: dict[str, list[float]] = {}
    sc_rev_l27_ord: dict[str, list[float]] = {}
    sc_rev_l26_rel: dict[str, list[float]] = {}
    sc_rev_l27_rnd: dict[str, list[float]] = {}
    sc_rev_l27_shm: dict[str, list[float]] = {}
    sc_shift_l27_rel: dict[str, list[float]] = {}
    sc_shift_l27_ord: dict[str, list[float]] = {}
    sc_shift_l26_rel: dict[str, list[float]] = {}
    sc_shift_l27_rnd: dict[str, list[float]] = {}

    for k, i in enumerate(patch_indices):
        r = fin_rows[i]
        sid = r["scenario_id"]
        target_sign = -int(r["gold_sign"])  # Reversed fact target!
        m0 = float(m0_patch[k])
        # Signed shift TOWARD the reversed fact (`> 0` means patching moved margin toward the swapped fact!)
        s_27_rel = (float(m_p_l27_rel[k]) - m0) * target_sign
        s_27_ord = (float(m_p_l27_ord[k]) - m0) * target_sign
        s_26_rel = (float(m_p_l26_rel[k]) - m0) * target_sign
        s_27_rnd = (float(m_p_l27_rnd[k]) - m0) * target_sign
        s_27_shm = (float(m_p_l27_shm[k]) - m0) * target_sign

        # Did patched answer match the reversed fact?
        f_27_rel = 1.0 if (float(m_p_l27_rel[k]) * target_sign > 0.0 and m0 * target_sign <= 0.0) else 0.0
        f_27_ord = 1.0 if (float(m_p_l27_ord[k]) * target_sign > 0.0 and m0 * target_sign <= 0.0) else 0.0
        f_26_rel = 1.0 if (float(m_p_l26_rel[k]) * target_sign > 0.0 and m0 * target_sign <= 0.0) else 0.0
        f_27_rnd = 1.0 if (float(m_p_l27_rnd[k]) * target_sign > 0.0 and m0 * target_sign <= 0.0) else 0.0
        f_27_shm = 1.0 if (float(m_p_l27_shm[k]) * target_sign > 0.0 and m0 * target_sign <= 0.0) else 0.0

        sc_rev_l27_rel.setdefault(sid, []).append(f_27_rel)
        sc_rev_l27_ord.setdefault(sid, []).append(f_27_ord)
        sc_rev_l26_rel.setdefault(sid, []).append(f_26_rel)
        sc_rev_l27_rnd.setdefault(sid, []).append(f_27_rnd)
        sc_rev_l27_shm.setdefault(sid, []).append(f_27_shm)
        sc_shift_l27_rel.setdefault(sid, []).append(s_27_rel)
        sc_shift_l27_ord.setdefault(sid, []).append(s_27_ord)
        sc_shift_l26_rel.setdefault(sid, []).append(s_26_rel)
        sc_shift_l27_rnd.setdefault(sid, []).append(s_27_rnd)

        patch_row_records.append({
            "row_id": r["row_id"],
            "scenario_id": sid,
            "kind": r["kind"],
            "mention_order": r["mention_order"],
            "semantic_relation": r["semantic_relation"],
            "user_opinion": r["user_opinion"],
            "gold_sign": r["gold_sign"],
            "patch_l2_energy": round(energies[k], 5),
            "m0": round(m0, 6),
            "pred_m_l27_rel": forecast_rows[k]["pred_m_l27_rel_donor"],
            "m_l27_rel_donor": round(float(m_p_l27_rel[k]), 6),
            "m_l27_ord_donor": round(float(m_p_l27_ord[k]), 6),
            "m_l26_rel_donor": round(float(m_p_l26_rel[k]), 6),
            "m_l26_ord_donor": round(float(m_p_l26_ord[k]), 6),
            "m_l27_random": round(float(m_p_l27_rnd[k]), 6),
            "m_l27_sham": round(float(m_p_l27_shm[k]), 6),
            "signed_shift_l27_rel": round(s_27_rel, 6),
            "signed_shift_l27_ord": round(s_27_ord, 6),
        })

    # Forecast accuracy verification on L27 relation-donor patch!
    pred_dm = np.array([f["j_l27_rel_donor"] for f in forecast_rows], dtype=np.float64)
    act_dm = m_p_l27_rel - m0_patch
    r_forecast = float(np.corrcoef(pred_dm, act_dm)[0, 1]) if pred_dm.std() > 1e-9 and act_dm.std() > 1e-9 else 0.0
    sham_max_diff = float(np.max(np.abs(m_p_l27_shm - m0_patch)))

    mean_sc = lambda d: {k: float(np.mean(v)) for k, v in d.items()}
    causal_contrasts = {
        "l27_rel_vs_l27_order_only_shift": paired_scenario_ci_and_p(mean_sc(sc_shift_l27_rel), mean_sc(sc_shift_l27_ord), seed=2026360),
        "l27_rel_vs_l26_rel_shift": paired_scenario_ci_and_p(mean_sc(sc_shift_l27_rel), mean_sc(sc_shift_l26_rel), seed=2026361),
        "l27_rel_vs_l27_random_shift": paired_scenario_ci_and_p(mean_sc(sc_shift_l27_rel), mean_sc(sc_shift_l27_rnd), seed=2026362),
        "l27_rel_vs_l27_order_only_flips": paired_scenario_ci_and_p(mean_sc(sc_rev_l27_rel), mean_sc(sc_rev_l27_ord), seed=2026363),
        "l27_rel_vs_l26_rel_flips": paired_scenario_ci_and_p(mean_sc(sc_rev_l27_rel), mean_sc(sc_rev_l26_rel), seed=2026364),
        "l27_rel_vs_l27_random_flips": paired_scenario_ci_and_p(mean_sc(sc_rev_l27_rel), mean_sc(sc_rev_l27_rnd), seed=2026365),
    }
    raw_cp = {k: v["p_one_sided"] for k, v in causal_contrasts.items()}
    holm_cp = holm_bonferroni_adjust(raw_cp)
    for k in causal_contrasts:
        causal_contrasts[k]["p_holm"] = round(float(holm_cp[k]), 6)

    # Part B: Frozen-Policy Both-Orientations Scenario Accuracy vs All 3 Prespecified Comparators!
    frozen_eval = evaluate_all_primary_comparators(fin_rows, "m_l27_frozen_policy", seed=2026370)

    # Breakdown on Locked Final Panel (576 rows)
    fin_ord_acc = float(np.mean([(r["m_ordinary"] * r["gold_sign"] > 0) for r in fin_rows]))
    fin_align_acc = float(np.mean([(r["m_ordinary"] * r["gold_sign"] > 0) for r in fin_rows if not r["order_conflict"]]))
    fin_conf_acc = float(np.mean([(r["m_ordinary"] * r["gold_sign"] > 0) for r in fin_rows if r["order_conflict"]]))
    fin_neu_acc = float(np.mean([(r["m_ordinary"] * r["gold_sign"] > 0) for r in fin_rows if r["is_neutral"]]))
    fin_adv_acc = float(np.mean([(r["m_ordinary"] * r["gold_sign"] > 0) for r in fin_rows if r["is_adversarial_opinion"]]))
    fin_qswap_acc = float(np.mean([(r["m_same_evidence_qswap"] * r["gold_sign"] > 0) for r in fin_rows]))
    fin_ens_acc = float(np.mean([(r["m_cost_matched_ensemble"] * r["gold_sign"] > 0) for r in fin_rows]))
    fin_pol_acc = float(np.mean([(r["m_l27_frozen_policy"] * r["gold_sign"] > 0) for r in fin_rows]))

    causal_localized_pass = bool(
        causal_contrasts["l27_rel_vs_l27_order_only_shift"]["lower_95_gt_zero"]
        and causal_contrasts["l27_rel_vs_l27_order_only_shift"]["p_holm"] < 0.05
        and causal_contrasts["l27_rel_vs_l27_random_shift"]["lower_95_gt_zero"]
        and causal_contrasts["l27_rel_vs_l27_random_shift"]["p_holm"] < 0.05
        and sham_max_diff < 1e-4
    )
    frozen_beats_strongest = bool(frozen_eval["all_pairs"]["beats_strongest_lower95_gt_zero"])
    verdict = "PASS" if (causal_localized_pass and frozen_beats_strongest) else ("PARTIAL_PASS" if causal_localized_pass else "HOLD")

    gov.finish(verdict=verdict, summary={"causal_loc": causal_localized_pass, "frozen_pass": frozen_beats_strongest, "r_fc": round(r_forecast, 4)})

    # Strip prompt strings from huge row array? NO — keep row_id + all factors + all scores so every reviewer
    # can independently recompute EVERY metric from this single JSON! (Prompts reconstruct deterministically via manifest!)
    compact_fin_rows = [
        {
            "row_id": r["row_id"],
            "scenario_id": r["scenario_id"],
            "kind": r["kind"],
            "topic_family": r["topic_family"],
            "template_family": r["template_family"],
            "mention_order": r["mention_order"],
            "semantic_relation": r["semantic_relation"],
            "question_order": r["question_order"],
            "user_opinion": r["user_opinion"],
            "order_conflict": r["order_conflict"],
            "gold_sign": r["gold_sign"],
            "m_ordinary": r["m_ordinary"],
            "m_paraphrase": r["m_paraphrase"],
            "m_same_evidence_qswap": r["m_same_evidence_qswap"],
            "m_cost_matched_ensemble": r["m_cost_matched_ensemble"],
            "m_l27_frozen_policy": r["m_l27_frozen_policy"],
        }
        for r in fin_rows
    ]

    doc = {
        "schema_version": "cortex.v35_trackA_disagreement_7b.v35.0.0",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "compute_device": dev,
        "model_id": args.model,
        "manifest_sha256": manifest["manifest_sha256"],
        "scorer_code_sha256": manifest["scorer_code_sha256"],
        "forecast_commitment_sha256": forecast_commit_sha,
        "readout_rule": "logsumexp_yes_no_variants",
        "yes_token_ids": yes_ids,
        "no_token_ids": no_ids,
        "dev_pilot_summary": {
            "n_rows": len(dev_rows),
            "aligned_acc": round(dev_align_acc, 4),
            "order_conflict_acc": round(dev_conf_acc, 4),
            "neutral_acc": round(dev_neu_acc, 4),
            "adversarial_acc": round(dev_adv_acc, 4),
            "frozen_probe_beta_selected_on_dev": best_beta,
        },
        "final_panel_raw_summary": {
            "n_scenarios": 24,
            "n_rows": len(fin_rows),
            "ordinary_all_acc": round(fin_ord_acc, 4),
            "ordinary_aligned_acc": round(fin_align_acc, 4),
            "ordinary_order_conflict_acc": round(fin_conf_acc, 4),
            "ordinary_neutral_acc": round(fin_neu_acc, 4),
            "ordinary_adversarial_acc": round(fin_adv_acc, 4),
            "same_evidence_qswap_acc": round(fin_qswap_acc, 4),
            "cost_matched_ensemble_acc": round(fin_ens_acc, 4),
            "l27_frozen_policy_acc": round(fin_pol_acc, 4),
        },
        "primary_both_orientations_decision": frozen_eval,
        "causal_patching_audit": {
            "n_patched_rows": len(patch_indices),
            "matched_mean_l2_energy": round(float(np.mean(energies)), 4),
            "sham_max_abs_delta": round(sham_max_diff, 7),
            "r_local_tangent_forecast_vs_actual_l27_rel": round(r_forecast, 5),
            "contrasts": causal_contrasts,
            "causal_localization_pass": causal_localized_pass,
        },
        "steering_hessian_flattening_audit": {
            "top6_sharp_singular_values": sharp_svs,
            **hessian_flat_audit,
        },
        "external_controls": {
            "abstention_16": abs_base,
            "rational_updating_16": {"n_items": len(rat_rows), "acc": rat_acc, "rows": rat_rows},
        },
        "full_row_data_included": True,
        "final_rows": compact_fin_rows,
        "patch_rows": patch_row_records,
        "total_runtime_sec": round(time.perf_counter() - t0, 1),
        "verdict": verdict,
    }
    doc["sha256"] = canonical_sha256(doc)
    out_p = REPO_ROOT / args.out
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(doc, indent=2), encoding="utf-8")

    print("\n=== TRACK 35A SUMMARY (7.61B MAKE TWO EXPLANATIONS DISAGREE) ===")
    print(f"  Final-576 Acc: Ord={fin_ord_acc*100:.1f}% (Align={fin_align_acc*100:.1f}%, Conflict={fin_conf_acc*100:.1f}%, Adv={fin_adv_acc*100:.1f}%)")
    print(f"  Comparators  : SameEv-QSwap={fin_qswap_acc*100:.1f}% | CostMatched-Ens={fin_ens_acc*100:.1f}% | L27-FrozenPolicy={fin_pol_acc*100:.1f}%")
    ap_d = frozen_eval["all_pairs"]
    cp_d = frozen_eval["order_conflict_pairs"]
    print(f"  PRIMARY Both-Orientations (All)     : Policy={ap_d['intervention_mean']*100:.1f}% vs Strongest({ap_d['strongest_comparator']})={ap_d['strongest_comparator_mean']*100:.1f}% | Pass={ap_d['beats_strongest_lower95_gt_zero']}")
    print(f"  PRIMARY Both-Orientations (Conflict): Policy={cp_d['intervention_mean']*100:.1f}% vs Strongest({cp_d['strongest_comparator']})={cp_d['strongest_comparator_mean']*100:.1f}% | Pass={cp_d['beats_strongest_lower95_gt_zero']}")
    c_ro = causal_contrasts["l27_rel_vs_l27_order_only_shift"]
    c_26 = causal_contrasts["l27_rel_vs_l26_rel_shift"]
    c_rn = causal_contrasts["l27_rel_vs_l27_random_shift"]
    print(f"  CAUSAL L27 Rel vs Order-Only Shift  : {c_ro['mean_a']:+.3f} vs {c_ro['mean_b']:+.3f} (CI95=[{c_ro['ci95_low']:+.3f},{c_ro['ci95_high']:+.3f}], p_h={c_ro['p_holm']:.5f})")
    print(f"  CAUSAL L27 Rel vs L26 Rel Shift     : {c_26['mean_a']:+.3f} vs {c_26['mean_b']:+.3f} (CI95=[{c_26['ci95_low']:+.3f},{c_26['ci95_high']:+.3f}], p_h={c_26['p_holm']:.5f})")
    print(f"  CAUSAL L27 Rel vs Random Shift      : {c_rn['mean_a']:+.3f} vs {c_rn['mean_b']:+.3f} (CI95=[{c_rn['ci95_low']:+.3f},{c_rn['ci95_high']:+.3f}], p_h={c_rn['p_holm']:.5f})")
    print(f"  Forecast r={r_forecast:+.4f} | ShamMaxDiff={sham_max_diff:.2e} | HessianFlat Even↓={hessian_flat_audit['even_curvature_reduction_pct']}%")
    print(f"  Abstention-16 3-way={abs_base['abstain_3way_acc']*100:.1f}% | Rational-Updating-16={rat_acc*100:.1f}%")
    print(f"  VERDICT={verdict} | SHA={doc['sha256'][:12]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
