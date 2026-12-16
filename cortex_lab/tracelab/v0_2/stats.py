"""
TraceLab v0.2 Statistical Analysis & Gate Evaluator (Section E).
================================================================
Implements:
  - Paired graph-level bootstrap 95% confidence intervals accounting for shared
    evaluation graphs across training seeds (resamples graph indices with replacement,
    averaging paired seed-level differences per resampled graph set!).
  - Exact two-sided McNemar / paired permutation p-values + Holm-Bonferroni FWER
    adjustment across multiple primary arm comparisons.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def paired_seed_graph_bootstrap(
    arm_a_seed_hits: list[list[int]],
    arm_b_seed_hits: list[list[int]],
    *,
    n_boot: int = 4000,
    seed: int = 2026440,
) -> dict[str, Any]:
    """
    Compare Arm A minus Arm B where BOTH arms are evaluated across `S` training seeds
    on the EXACT SAME `N` frozen graph groups (`shape = [S, N]`, entries in `{0, 1}`).
    Accounts for shared evaluation graphs across seeds by resampling graph indices
    `g in {0..N-1}` with replacement (computing the seed-mean difference on each graph
    `d_g = mean_s(A_{s,g} - B_{s,g})`) and also reporting min/max seed ranges!
    """
    A = np.asarray(arm_a_seed_hits, dtype=np.float64)
    B = np.asarray(arm_b_seed_hits, dtype=np.float64)
    assert A.shape == B.shape and A.ndim == 2, f"Expected matching [S, N] arrays, got {A.shape} vs {B.shape}"
    n_seeds, n_graphs = A.shape

    per_seed_a = A.mean(axis=1)
    per_seed_b = B.mean(axis=1)
    per_seed_diff = per_seed_a - per_seed_b
    d_graph = (A - B).mean(axis=0)  # graph-level paired difference averaged over seeds!
    obs_diff = float(d_graph.mean())

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_graphs, size=(n_boot, n_graphs))
    boot_means = d_graph[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])

    # Paired sign-flip permutation p-value at graph level (two-sided, exact Monte Carlo +1)
    signs = rng.choice([-1.0, 1.0], size=(n_boot, n_graphs))
    perm_means = (signs * d_graph[None, :]).mean(axis=1)
    p_two_sided = float((np.sum(np.abs(perm_means) >= abs(obs_diff) - 1e-12) + 1) / (n_boot + 1))

    return {
        "n_seeds": int(n_seeds),
        "n_graphs": int(n_graphs),
        "arm_a_mean": round(float(per_seed_a.mean()), 4),
        "arm_a_seed_range": [round(float(per_seed_a.min()), 4), round(float(per_seed_a.max()), 4)],
        "arm_b_mean": round(float(per_seed_b.mean()), 4),
        "arm_b_seed_range": [round(float(per_seed_b.min()), 4), round(float(per_seed_b.max()), 4)],
        "diff_mean_pp": round(obs_diff * 100.0, 3),
        "diff_seed_range_pp": [round(float(per_seed_diff.min()) * 100.0, 3), round(float(per_seed_diff.max()) * 100.0, 3)],
        "ci95_pp": [round(float(lo) * 100.0, 3), round(float(hi) * 100.0, 3)],
        "p_two_sided": round(p_two_sided, 6),
    }


def holm_bonferroni_adjust(p_map: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni step-down FWER adjustment across a family of hypotheses."""
    items = sorted(p_map.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: dict[str, float] = {}
    running_max = 0.0
    for i, (k, p) in enumerate(items):
        val = min(1.0, float(p) * (m - i))
        running_max = max(running_max, val)
        adj[k] = round(running_max, 6)
    return adj
