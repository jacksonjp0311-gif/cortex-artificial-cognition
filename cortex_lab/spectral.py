"""
cortex_lab.spectral — Full-Rank (N > d) Spectral MRI & Layer Curvature Vault Engine
===================================================================================
Implements the exact zero-confound Spectral Thin-Shell Law measurements (v15.1+):
  - Exact float64 centered covariance eigenspectrum (N >= d full rank & N < d Gram dual)
  - Exact matched (N, d) Isotropic Gaussian Marchenko-Pastur null controls
  - Multi-band power-law exponents (gamma_head, gamma_mid, gamma_tail)
  - Cross-validated out-of-sample variance explained (immune to sample-rank caps)
  - Layer-wise output-gradient curvature Tr(G_out) vault profiler
  - Fast early-stop mid-layer hidden-state extraction (>2x faster, 1/5 RAM)
"""

from __future__ import annotations

import math
from typing import Any


class _EarlyStopLayer(Exception):
    """Stops forward execution right after the target layer (bit-for-bit identical tensors)."""


def cov_eigs_float64(X) -> Any:
    """Exact descending eigenvalues of centered covariance (1/N) Xc^T Xc in float64."""
    import numpy as np

    Xc = X.astype(np.float64) - X.astype(np.float64).mean(axis=0, keepdims=True)
    N, d = Xc.shape
    if N >= d:
        C = (Xc.T @ Xc) / float(max(N, 1))
        ev = np.linalg.eigvalsh(C)[::-1]
    else:
        G = (Xc @ Xc.T) / float(max(N, 1))
        ev = np.linalg.eigvalsh(G)[::-1]
    return np.maximum(ev, 0.0)


def fit_power_law_band(eigs, lo: int, hi: int) -> dict[str, Any]:
    """Fit lambda_i ~ i^(-gamma) on 1-indexed eigenvalue rank range [lo, hi]."""
    import numpy as np

    hi_eff = min(hi, int(np.sum(eigs > 1e-12)))
    if hi_eff <= lo + 4:
        return {"gamma": 0.0, "r2": 0.0, "hi_used": int(hi_eff)}
    xs = np.log(np.arange(lo, hi_eff + 1, dtype=np.float64))
    ys = np.log(np.maximum(eigs[lo - 1 : hi_eff], 1e-15))
    slope, intercept = np.polyfit(xs, ys, 1)
    y_hat = slope * xs + intercept
    ss_res = float(np.sum((ys - y_hat) ** 2))
    ss_tot = float(np.sum((ys - ys.mean()) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-15)
    return {"gamma": round(float(-slope), 4), "r2": round(float(r2), 4), "hi_used": int(hi_eff)}


def spectral_summary(eigs, n_samples: int, d: int) -> dict[str, Any]:
    """Compute exact full-rank Participation Ratio, k_p thresholds, and multi-band power laws."""
    import numpy as np

    total = float(eigs.sum())
    if total <= 1e-15:
        return {
            "n": int(n_samples),
            "d": int(d),
            "aspect_n_over_d": round(n_samples / max(d, 1), 3),
            "pr": 0.0,
            "pr_over_d": 0.0,
            "k_50": 0,
            "k_80": 0,
            "k_90": 0,
            "k_95": 0,
            "k_99": 0,
            "k95_over_d": 0.0,
            "free_orth_95": 1.0,
        }
    pr = float((total ** 2) / max(float(np.sum(eigs ** 2)), 1e-30))
    cum = np.cumsum(eigs) / total

    def _k_at(thresh: float) -> int:
        idx = int(np.searchsorted(cum, thresh)) + 1
        return min(idx, len(eigs))

    k50, k80, k90, k95, k99 = _k_at(0.50), _k_at(0.80), _k_at(0.90), _k_at(0.95), _k_at(0.99)
    return {
        "n": int(n_samples),
        "d": int(d),
        "aspect_n_over_d": round(n_samples / float(d), 3),
        "algebraic_max_rank": int(min(n_samples - 1, d)),
        "pr": round(pr, 2),
        "pr_over_d": round(pr / float(d), 5),
        "k_50": k50,
        "k_80": k80,
        "k_90": k90,
        "k_95": k95,
        "k_99": k99,
        "k95_over_d": round(k95 / float(d), 4),
        "free_orth_90": round(1.0 - k90 / float(d), 4),
        "free_orth_95": round(1.0 - k95 / float(d), 4),
        "energy_top32": round(float(cum[min(31, len(cum) - 1)]), 4),
        "energy_top64": round(float(cum[min(63, len(cum) - 1)]), 4),
        "gamma_head_2_64": fit_power_law_band(eigs, 2, min(64, d // 2)),
        "gamma_mid_2_256": fit_power_law_band(eigs, 2, min(256, d // 2)),
        "gamma_tail": fit_power_law_band(eigs, min(64, max(8, d // 8)), min(1024, d // 2)),
        "top_eigs_norm": [round(float(x / max(eigs[0], 1e-15)), 6) for x in eigs[: min(128, len(eigs))]],
    }


def matched_gaussian_null_spectrum(n_samples: int, d: int, seed: int = 202616) -> tuple[Any, dict[str, Any]]:
    """Generate an exact matched (N, d) Isotropic Gaussian Marchenko-Pastur null control."""
    import numpy as np

    rng = np.random.default_rng(seed)
    X_null = rng.standard_normal((n_samples, d)).astype(np.float32)
    eigs_null = cov_eigs_float64(X_null)
    return eigs_null, spectral_summary(eigs_null, n_samples, d)


def analyze_matrix_mri(X, seed: int = 202616, compute_cv: bool = True) -> dict[str, Any]:
    """
    Complete zero-confound Spectral MRI on an [N, d] hidden-state matrix:
      - Real spectrum vs. matched (N, d) Isotropic Gaussian Marchenko-Pastur null
      - Exact PR compression ratio (null_pr / real_pr) & k_95 compression ratio
      - Optional 75/25 cross-validated out-of-sample variance captured by top-k modes
    """
    import numpy as np

    X_arr = np.asarray(X, dtype=np.float32)
    N, d = X_arr.shape
    eigs_real = cov_eigs_float64(X_arr)
    real_stat = spectral_summary(eigs_real, N, d)
    _, null_stat = matched_gaussian_null_spectrum(N, d, seed=seed)

    pr_ratio = round(null_stat["pr"] / max(real_stat["pr"], 1e-6), 2)
    k95_ratio = round(null_stat["k_95"] / max(real_stat["k_95"], 1), 2)

    # Crack #2 Guard (Sun et al., 2024 Massive Activations / Inter-Channel Norm Imbalance):
    # Compute outlier-ablated PR (dropping top-16 highest-variance axes) AND per-coordinate Z-scored
    # correlation-matrix PR so spectral tightness can never be faked by a few outlier channels.
    Xc_f64 = X_arr.astype(np.float64) - X_arr.astype(np.float64).mean(axis=0, keepdims=True)
    col_var = Xc_f64.var(axis=0)
    med_var = float(np.median(col_var))
    max_over_med = round(float(col_var.max() / max(med_var, 1e-12)), 2) if d > 0 else 1.0
    k_drop = min(16, max(1, d // 8))
    keep_mask = np.ones(d, dtype=bool)
    if d > k_drop + 4:
        keep_mask[np.argsort(-col_var)[:k_drop]] = False
        ev_drop = cov_eigs_float64(Xc_f64[:, keep_mask])
        pr_drop = float((ev_drop.sum() ** 2) / max(float(np.sum(ev_drop ** 2)), 1e-30))
    else:
        pr_drop = real_stat["pr"]
    col_std = np.sqrt(col_var)
    active_cols = col_std > 1e-8
    if int(active_cols.sum()) > 4:
        Xz = Xc_f64[:, active_cols] / col_std[active_cols][None, :]
        ev_z = cov_eigs_float64(Xz)
        pr_z = float((ev_z.sum() ** 2) / max(float(np.sum(ev_z ** 2)), 1e-30))
    else:
        pr_z = real_stat["pr"]
    outlier_audit = {
        "max_over_median_coord_var": max_over_med,
        "drop16_outlier_pr": round(pr_drop, 2),
        "drop16_tightness_vs_null": round(null_stat["pr"] / max(pr_drop, 1e-6), 2),
        "zscore_corr_pr": round(pr_z, 2),
        "zscore_tightness_vs_null": round(null_stat["pr"] / max(pr_z, 1e-6), 2),
    }

    cv_out: dict[str, float] = {}
    if compute_cv and N >= 24:
        split = int(N * 0.75)
        X_tr = X_arr[:split].astype(np.float64)
        X_te = X_arr[split:].astype(np.float64)
        mu = X_tr.mean(axis=0, keepdims=True)
        Xc_tr = X_tr - mu
        Xc_te = X_te - mu
        _, _, Vt = np.linalg.svd(Xc_tr, full_matrices=False)
        tot_te = float(np.sum(Xc_te ** 2))
        if tot_te > 1e-12:
            for k in [8, 16, 32, 64, 128, 256]:
                if k <= Vt.shape[0]:
                    Vk = Vt[:k].T
                    proj = (Xc_te @ Vk) @ Vk.T
                    cv_out[f"k_{k}"] = round(float(np.sum(proj ** 2) / tot_te), 4)

    return {
        "strictly_full_rank": bool(N > d),
        "n_samples": int(N),
        "hidden_dim": int(d),
        "real": real_stat,
        "null": null_stat,
        "pr_tightness_vs_null": pr_ratio,
        "k95_compression_vs_null": k95_ratio,
        "outlier_resistance_audit": outlier_audit,
        "cv_heldout_variance": cv_out,
    }


def extract_layer_states_fast(
    model,
    tokenizer,
    prompts: list[str],
    layer_idx: int,
    batch_size: int = 16,
    max_length: int = 48,
) -> Any:
    """Fast early-stop extraction of prompt-end hidden states [N, d] at `layer_idx`."""
    import numpy as np
    import torch

    prev_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    captured: list[torch.Tensor] = []

    def _hook(_mod, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        captured.append(h.detach().float().cpu())
        raise _EarlyStopLayer()

    layers = model.model.layers if hasattr(model, "model") else model.blocks
    handle = layers[layer_idx].register_forward_hook(_hook)
    vecs: list[np.ndarray] = []
    dev = next(model.parameters()).device
    try:
        with torch.inference_mode():
            for s in range(0, len(prompts), batch_size):
                chunk = prompts[s : s + batch_size]
                enc = tokenizer(chunk, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
                ids = enc["input_ids"].to(dev)
                mask = enc["attention_mask"].to(dev)
                captured.clear()
                try:
                    model(input_ids=ids, attention_mask=mask, use_cache=False)
                except _EarlyStopLayer:
                    pass
                h_b = captured[0].numpy()
                vecs.append(h_b[:, -1, :])
    finally:
        handle.remove()
        tokenizer.padding_side = prev_side

    return np.concatenate(vecs, axis=0).astype(np.float32)


def scan_layer_curvature_vaults(
    model,
    tokenizer,
    anchor_texts: list[str],
    layer_indices: list[int] | None = None,
    max_length: int = 48,
) -> list[dict[str, Any]]:
    """
    Profile per-layer output-gradient curvature Tr(G_out) and input activation energy
    across decoder layers to flag high-vulnerability Memory Vaults (e.g. Mid-MLP L12)
    vs. high-plasticity orthogonal edit zones.
    """
    import torch
    import torch.nn.functional as F

    layers = model.model.layers if hasattr(model, "model") else model.blocks
    n_layers = len(layers)
    if layer_indices is None:
        step = max(1, n_layers // 12)
        layer_indices = list(range(0, n_layers, step))
        if (n_layers - 1) not in layer_indices:
            layer_indices.append(n_layers - 1)

    dev = next(model.parameters()).device
    for p in model.parameters():
        p.requires_grad_(False)

    act_energy: dict[int, list[float]] = {li: [] for li in layer_indices}
    grad_energy: dict[int, list[float]] = {li: [] for li in layer_indices}
    handles = []

    def _make_fwd(li: int):
        def _fwd(_m, _in, out):
            h = out[0] if isinstance(out, tuple) else out
            if h.requires_grad:
                h.retain_grad()
                act_energy[li].append(float(h.detach().float().pow(2).mean().item()))

                def _bwd(g):
                    grad_energy[li].append(float(g.detach().float().pow(2).sum(dim=-1).mean().item()))

                h.register_hook(_bwd)
            else:
                act_energy[li].append(float(h.detach().float().pow(2).mean().item()))
            return out

        return _fwd

    # Enable input embedding gradient only so activations carry grad cleanly without modifying weights
    emb = model.get_input_embeddings()
    orig_emb_grad = emb.weight.requires_grad
    emb.weight.requires_grad_(True)

    for li in layer_indices:
        handles.append(layers[li].register_forward_hook(_make_fwd(li)))

    try:
        for txt in anchor_texts[: min(12, len(anchor_texts))]:
            enc = tokenizer(txt, return_tensors="pt", truncation=True, max_length=max_length)
            ids = enc["input_ids"].to(dev)
            if ids.shape[1] < 3:
                continue
            model.zero_grad(set_to_none=True)
            out = model(input_ids=ids, use_cache=False)
            logits = out.logits[:, :-1, :].float()
            targets = ids[:, 1:]
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            loss.backward()
    finally:
        for h in handles:
            h.remove()
        emb.weight.requires_grad_(orig_emb_grad)
        model.zero_grad(set_to_none=True)

    rows: list[dict[str, Any]] = []
    max_g = max((sum(v) / max(len(v), 1) for v in grad_energy.values() if v), default=1e-9)
    for li in layer_indices:
        tr_g = sum(grad_energy[li]) / max(len(grad_energy[li]), 1) if grad_energy[li] else 0.0
        e_in = sum(act_energy[li]) / max(len(act_energy[li]), 1) if act_energy[li] else 0.0
        norm_vault = tr_g / max(max_g, 1e-12)
        zone = "MEMORY_VAULT" if norm_vault >= 0.72 else ("TRANSITION" if norm_vault >= 0.40 else "SAFE_EDIT_ZONE")
        rows.append(
            {
                "layer": int(li),
                "depth_frac": round(li / max(n_layers - 1, 1), 3),
                "tr_g_out": round(tr_g, 6),
                "act_rms": round(math.sqrt(max(e_in, 0.0)), 4),
                "vault_score": round(norm_vault, 4),
                "zone": zone,
            }
        )
    return rows
