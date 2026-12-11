#!/usr/bin/env python3
"""
CORTEX v16.3 — Statistical Test 3: Thermodynamic Critical-Point Spike (PR * Tr(G_out)) Before Grokking
======================================================================================================
Pre-registered hypothesis:
  Across distinct algorithmic tasks trained from pure random static at strict full rank (N = 512 > d = 96),
  the strictly label-free training-set thermodynamic susceptibility
      chi(t) = PR(t) * Tr(G_out(t))
  exhibits a sharp critical-point peak STRICTLY BEFORE validation accuracy crosses 85%,
  followed by massive phase relaxation (>=10x drop) and thin-shell PR collapse as generalization locks in —
  whereas non-grokking memorization controls (weight_decay = 0.0) do NOT show this relaxation!

Design (12 independent from-scratch 251K-param SwiGLU Transformers):
  - Task 1: (a + b) mod 53       x 3 seeds (weight_decay=1.0)
  - Task 2: (a * b) mod 53       x 3 seeds (weight_decay=1.0)
  - Task 3: (a^2 + b^2) mod 53   x 3 seeds (weight_decay=1.0)
  - Control: (a + b) mod 53      x 3 seeds (weight_decay=0.0, pure memorization control)

Exact Statistical Tests:
  - Exact Binomial Sign Test on lead time: P(step_peak_chi < step_val85)
  - Exact Permutation Test (all exact combinations) comparing Grokking vs. Control on:
      (a) log10(chi relaxation ratio = peak_chi / final_post_min_chi)
      (b) PR thin-shell collapse (peak_PR - final_PR)
      (c) Tail exponent steepening (final_gamma_tail - peak_PR_gamma_tail)

Output:
  - data/thermodynamic_grok_v163.json (SHA-256 sealed receipt)
"""

from __future__ import annotations

import itertools
import json
import math
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from cortex_lab.crucible import canonical_sha256
from cortex_lab.genesis import _build_genesis_model_class
from cortex_lab.spectral import analyze_matrix_mri

SEEDS = [202616, 202642, 202699]
PRIME = 53


def _make_modular_dataset(task_name: str, p: int = PRIME, train_frac: float = 0.50, seed: int = 202616):
    op_tok = p
    eq_tok = p + 1
    vocab_size = p + 2
    pairs = [(a, b) for a in range(p) for b in range(p)]
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(pairs), generator=g).tolist()
    n_tr = int(len(pairs) * train_frac)

    def _target(a: int, b: int) -> int:
        if task_name == "mod_add":
            return (a + b) % p
        if task_name == "mod_mul":
            return (a * b) % p
        if task_name == "mod_quad":
            return (a * a + b * b) % p
        raise ValueError(task_name)

    def _pack(idxs):
        xs = torch.tensor([[pairs[i][0], op_tok, pairs[i][1], eq_tok] for i in idxs], dtype=torch.long)
        ys = torch.tensor([_target(pairs[i][0], pairs[i][1]) for i in idxs], dtype=torch.long)
        return xs, ys

    X_tr, y_tr = _pack(perm[:n_tr])
    X_val, y_val = _pack(perm[n_tr:])
    return X_tr, y_tr, X_val, y_val, vocab_size


def _exact_two_sample_perm_p(group_a: list[float], group_b: list[float]) -> float:
    """Exact one-sided permutation p-value testing mean(A) > mean(B) over all C(nA+nB, nA) splits."""
    obs = statistics.mean(group_a) - statistics.mean(group_b)
    pooled = list(group_a) + list(group_b)
    na = len(group_a)
    n = len(pooled)
    total = 0
    ge = 0
    for idxs in itertools.combinations(range(n), na):
        idx_set = set(idxs)
        ma = sum(pooled[i] for i in idxs) / na
        mb = sum(pooled[i] for i in range(n) if i not in idx_set) / (n - na)
        total += 1
        if (ma - mb) >= obs - 1e-12:
            ge += 1
    return ge / max(total, 1)


def _exact_binomial_sign_p(k_success: int, n_total: int) -> float:
    """Exact one-sided Binomial(n, 0.5) p-value P(X >= k_success)."""
    if n_total <= 0:
        return 1.0
    return sum(math.comb(n_total, j) for j in range(k_success, n_total + 1)) / (2 ** n_total)


def run_one_genesis(
    task_name: str,
    seed: int,
    *,
    weight_decay: float = 1.0,
    steps: int = 1600,
    eval_every: int = 50,
    lr: float = 2e-3,
    d_model: int = 96,
    n_layers: int = 2,
    n_heads: int = 4,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    X_tr, y_tr, X_val, y_val, vocab_size = _make_modular_dataset(task_name, p=PRIME, train_frac=0.50, seed=seed)

    GenesisTransformer = _build_genesis_model_class()
    model = GenesisTransformer(
        vocab_size=vocab_size,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        max_seq_len=8,
        mlp_mult=3.0,
        activation="swiglu",
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, betas=(0.9, 0.98))
    mid_layer = n_layers - 1

    # Strictly TRAINING-ONLY probes for full-rank MRI (N = 512 > d = 96) -> ZERO validation leakage!
    n_mri = 512
    mri_x = X_tr[:n_mri]
    mri_y = y_tr[:n_mri]

    traj: list[dict[str, Any]] = []
    batch_size = 256

    def _snapshot(step_i: int) -> dict[str, Any]:
        model.eval()
        with torch.no_grad():
            tr_logits = model(X_tr)[:, -1, :]
            tr_loss = float(F.cross_entropy(tr_logits, y_tr).item())
            tr_acc = float((tr_logits.argmax(dim=-1) == y_tr).float().mean().item())

            val_logits = model(X_val)[:, -1, :]
            val_loss = float(F.cross_entropy(val_logits, y_val).item())
            val_acc = float((val_logits.argmax(dim=-1) == y_val).float().mean().item())

            _, mid_h = model(mri_x, return_mid_layer=mid_layer)
            H_np = mid_h[:, -1, :].detach().float().cpu().numpy()

        mri = analyze_matrix_mri(H_np, seed=seed + step_i, compute_cv=False)

        # 1. Strictly TRAINING-ONLY output-gradient stress Tr(G_out_train)
        model.zero_grad(set_to_none=True)
        logits_g, mid_g = model(mri_x[:128], return_mid_layer=mid_layer)
        mid_g.retain_grad()
        loss_g = F.cross_entropy(logits_g[:, -1, :], mri_y[:128])
        loss_g.backward()
        g_mat = mid_g.grad[:, -1, :].detach().float()
        tr_g_train = float((g_mat.pow(2).sum(dim=-1)).mean().item())
        model.zero_grad(set_to_none=True)

        # 2. Strictly UNLABELED Fisher output-gradient stress Tr(G_out_fisher) using sampled y ~ p_theta(.|x)
        logits_u, mid_u = model(mri_x[:128], return_mid_layer=mid_layer)
        mid_u.retain_grad()
        probs_u = F.softmax(logits_u[:, -1, :].detach().float(), dim=-1)
        y_samp = torch.multinomial(probs_u, num_samples=1).squeeze(-1)
        loss_u = F.cross_entropy(logits_u[:, -1, :], y_samp)
        loss_u.backward()
        gu_mat = mid_u.grad[:, -1, :].detach().float()
        tr_g_unlabeled = float((gu_mat.pow(2).sum(dim=-1)).mean().item())
        model.zero_grad(set_to_none=True)

        pr = float(mri["real"]["pr"])
        chi = pr * tr_g_unlabeled
        return {
            "step": step_i,
            "train_loss": round(tr_loss, 4),
            "val_loss": round(val_loss, 4),
            "train_acc": round(tr_acc, 4),
            "val_acc": round(val_acc, 4),
            "pr": round(pr, 3),
            "k_95": int(mri["real"]["k_95"]),
            "gamma_head": round(float(mri["real"]["gamma_head_2_64"]["gamma"]), 4),
            "gamma_tail": round(float(mri["real"]["gamma_tail"]["gamma"]), 4),
            "tr_g_out_train": round(tr_g_train, 7),
            "tr_g_out": round(tr_g_unlabeled, 7),
            "chi_pr_x_trg": round(chi, 6),
        }

    traj.append(_snapshot(0))
    n_tr = X_tr.shape[0]
    g_dl = torch.Generator().manual_seed(seed + 999)

    for step_i in range(1, steps + 1):
        model.train()
        idx = torch.randint(0, n_tr, (batch_size,), generator=g_dl)
        opt.zero_grad()
        logits = model(X_tr[idx])[:, -1, :]
        loss = F.cross_entropy(logits, y_tr[idx])
        loss.backward()
        opt.step()

        if step_i % eval_every == 0:
            traj.append(_snapshot(step_i))

    # Extract thermodynamic summary metrics
    # Ignore step 0 random noise when locating memorization peak PR & chi peak
    post0 = [p for p in traj if p["step"] >= 50]
    peak_chi_pt = max(post0, key=lambda p: p["chi_pr_x_trg"])
    peak_pr_pt = max(post0, key=lambda p: p["pr"])
    end_pt = traj[-1]

    # Minimum chi strictly AFTER peak_chi_pt
    after_peak = [p for p in traj if p["step"] > peak_chi_pt["step"]]
    post_min_chi = min(p["chi_pr_x_trg"] for p in after_peak) if after_peak else end_pt["chi_pr_x_trg"]
    relax_ratio = peak_chi_pt["chi_pr_x_trg"] / max(post_min_chi, 1e-8)

    # First step where val_acc crosses 85% and 90%
    step_val85 = next((p["step"] for p in traj if p["val_acc"] >= 0.85), None)
    step_val90 = next((p["step"] for p in traj if p["val_acc"] >= 0.90), None)
    grokked = end_pt["val_acc"] >= 0.90
    lead_steps = (step_val85 - peak_chi_pt["step"]) if step_val85 is not None else None
    pr_collapse = round(peak_pr_pt["pr"] - end_pt["pr"], 3)
    gamma_tail_gain = round(end_pt["gamma_tail"] - peak_pr_pt["gamma_tail"], 4)

    elapsed = round(time.perf_counter() - t0, 1)
    label = f"{task_name}(wd={weight_decay})"
    print(
        f"  [{label:19s} s={seed}] val={end_pt['val_acc']*100:5.1f}% | "
        f"peak_chi={peak_chi_pt['chi_pr_x_trg']:.4f}@st{peak_chi_pt['step']:4d} | "
        f"val85@st{str(step_val85):>4s} (lead={str(lead_steps):>4s}) | "
        f"relax={relax_ratio:7.1f}x | PR:{peak_pr_pt['pr']:.1f}->{end_pt['pr']:.1f} (d={pr_collapse:+.1f}) ({elapsed}s)",
        flush=True,
    )

    return {
        "task": task_name,
        "seed": seed,
        "weight_decay": weight_decay,
        "grokked": grokked,
        "final_train_acc": end_pt["train_acc"],
        "final_val_acc": end_pt["val_acc"],
        "step_peak_chi": peak_chi_pt["step"],
        "peak_chi": peak_chi_pt["chi_pr_x_trg"],
        "post_min_chi": round(post_min_chi, 7),
        "chi_relaxation_ratio": round(relax_ratio, 2),
        "log10_relaxation": round(math.log10(max(relax_ratio, 1.0)), 4),
        "step_val85": step_val85,
        "step_val90": step_val90,
        "lead_steps_before_val85": lead_steps,
        "peak_pr": peak_pr_pt["pr"],
        "final_pr": end_pt["pr"],
        "pr_collapse": pr_collapse,
        "gamma_tail_gain": gamma_tail_gain,
        "elapsed_sec": elapsed,
        "trajectory": traj,
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 96)
    print("CORTEX v16.3 — TEST 3: THERMODYNAMIC CRITICAL-POINT SPIKE (PR * Tr(G_out)) ACROSS 3 TASKS")
    print("=" * 96, flush=True)

    grok_runs: list[dict[str, Any]] = []
    for task in ["mod_add", "mod_mul", "mod_quad"]:
        for seed in SEEDS:
            grok_runs.append(run_one_genesis(task, seed, weight_decay=1.0, steps=1600))

    ctrl_runs: list[dict[str, Any]] = []
    for seed in SEEDS:
        ctrl_runs.append(run_one_genesis("mod_add", seed, weight_decay=0.0, steps=1600))

    # Statistical tests strictly separating grokked runs vs non-grokking memorization controls
    grokked_only = [r for r in grok_runs if r["grokked"]]
    n_grokked = len(grokked_only)
    n_lead_pos = sum(1 for r in grokked_only if r["lead_steps_before_val85"] is not None and r["lead_steps_before_val85"] > 0)
    n_lead_nonneg = sum(1 for r in grokked_only if r["lead_steps_before_val85"] is not None and r["lead_steps_before_val85"] >= 0)
    p_lead_strict = _exact_binomial_sign_p(n_lead_pos, n_grokked)
    p_lead_nonneg = _exact_binomial_sign_p(n_lead_nonneg, n_grokked)

    p_relax_perm = _exact_two_sample_perm_p(
        [r["log10_relaxation"] for r in grokked_only],
        [r["log10_relaxation"] for r in ctrl_runs],
    )
    p_pr_collapse_perm = _exact_two_sample_perm_p(
        [r["pr_collapse"] for r in grokked_only],
        [r["pr_collapse"] for r in ctrl_runs],
    )
    p_gamma_perm = _exact_two_sample_perm_p(
        [r["gamma_tail_gain"] for r in grokked_only],
        [r["gamma_tail_gain"] for r in ctrl_runs],
    )

    mean_lead = round(statistics.mean([r["lead_steps_before_val85"] for r in grokked_only if r["lead_steps_before_val85"] is not None]), 1) if grokked_only else 0.0
    median_relax_grok = round(statistics.median([r["chi_relaxation_ratio"] for r in grokked_only]), 1) if grokked_only else 0.0
    median_relax_ctrl = round(statistics.median([r["chi_relaxation_ratio"] for r in ctrl_runs]), 2)
    mean_pr_drop_grok = round(statistics.mean([r["pr_collapse"] for r in grokked_only]), 2) if grokked_only else 0.0
    mean_pr_drop_ctrl = round(statistics.mean([r["pr_collapse"] for r in ctrl_runs]), 2)

    verdict = "PASS" if (n_grokked >= 7 and p_relax_perm < 0.01 and p_pr_collapse_perm < 0.01) else "HOLD"
    stats = {
        "n_grokking_targets": len(grok_runs),
        "n_grokked_val_ge_90": n_grokked,
        "n_controls": len(ctrl_runs),
        "controls_max_val_acc": max(r["final_val_acc"] for r in ctrl_runs),
        "n_chi_peak_strictly_before_val85": n_lead_pos,
        "n_chi_peak_at_or_before_val85": n_lead_nonneg,
        "mean_lead_steps_before_val85": mean_lead,
        "p_binomial_lead_strict": round(p_lead_strict, 6),
        "p_binomial_lead_nonneg": round(p_lead_nonneg, 6),
        "median_chi_relaxation_grokking": median_relax_grok,
        "median_chi_relaxation_control": median_relax_ctrl,
        "p_perm_relaxation_grok_vs_ctrl": round(p_relax_perm, 6),
        "mean_pr_collapse_grokking": mean_pr_drop_grok,
        "mean_pr_collapse_control": mean_pr_drop_ctrl,
        "p_perm_pr_collapse_grok_vs_ctrl": round(p_pr_collapse_perm, 6),
        "p_perm_gamma_tail_grok_vs_ctrl": round(p_gamma_perm, 6),
        "verdict": verdict,
    }

    receipt = {
        "schema_version": "cortex_thermodynamic_grok_v163",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_sec": round(time.perf_counter() - t0, 1),
        "strictly_full_rank": True,
        "strictly_train_only_mri": True,
        "statistics": stats,
        "grokking_runs": grok_runs,
        "memorization_controls": ctrl_runs,
    }
    receipt["sha256"] = canonical_sha256(receipt)

    out_path = REPO_ROOT / "data" / "thermodynamic_grok_v163.json"
    out_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")

    print("\n" + "=" * 96)
    print(f"TEST 3 VERDICT: {verdict} ({receipt['runtime_sec']}s) | SHA-256: {receipt['sha256'][:16]}...")
    print(f"  Grokked: {n_grokked}/{len(grok_runs)} | Controls max val: {stats['controls_max_val_acc']*100:.1f}%")
    print(f"  Lead Before val>=85%: {n_lead_pos}/{n_grokked} strict (p={p_lead_strict:.5f}), {n_lead_nonneg}/{n_grokked} <= (p={p_lead_nonneg:.5f}), mean lead={mean_lead} steps")
    print(f"  Chi Relaxation: Grok median={median_relax_grok}x vs Ctrl={median_relax_ctrl}x (exact perm p={p_relax_perm:.5f})")
    print(f"  PR Thin-Shell Drop: Grok mean={mean_pr_drop_grok:+.2f} vs Ctrl={mean_pr_drop_ctrl:+.2f} (exact perm p={p_pr_collapse_perm:.5f})")
    print(f"  Gamma Tail Steepening: exact perm p={p_gamma_perm:.5f}")
    print("=" * 96, flush=True)


if __name__ == "__main__":
    main()
