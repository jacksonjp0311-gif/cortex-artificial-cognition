#!/usr/bin/env python3
"""
CORTEX — Artificial Cognition v0.2.0
Phase C & D: N=120 Mechanistic Probing, Anisotropy-Deflated CKA,
Intrinsic Dimensionality, 4-Channel Specialization Audit, Tuned-Lens Convergence,
and Top-K Sparse Autoencoder (SAE) Pilot.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
EVIDENCE_DIR = REPO_ROOT / "evidence"
CAPTURE_DIR = DATA_DIR / "aperture_n120"
PROMPTS_PATH = DATA_DIR / "prompts_n120.json"
DOMAINS_PATH = DATA_DIR / "prompts_n120_domains.json"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def verify_and_load_n120() -> tuple[np.ndarray, list[str], dict[str, Any], str]:
    manifest = json.loads((CAPTURE_DIR / "manifest.json").read_text(encoding="utf-8"))
    sha_map: dict[str, str] = manifest["sha256"]
    prompt_ids = [p["prompt_id"] for p in manifest["prompts"]]
    n_prompts = len(prompt_ids)
    n_layers = int(manifest["layers"])
    n_channels = int(manifest["channels"])
    emb = int(manifest["embedding"])
    full_dim = n_channels * emb

    X = np.zeros((n_prompts, n_layers, full_dim), dtype=np.float32)
    for pi, pid in enumerate(prompt_ids):
        for li in range(n_layers):
            rel = f"{pid}/l_out-{li}.npy"
            fpath = CAPTURE_DIR / rel
            raw = fpath.read_bytes()
            if sha256_bytes(raw) != sha_map[rel]:
                raise ValueError(f"SHA-256 mismatch on {rel}")
            arr = np.load(fpath)
            if arr.shape != (full_dim,) or arr.dtype != np.dtype("<f4") or not np.all(np.isfinite(arr)):
                raise ValueError(f"Invalid tensor layout in {rel}")
            X[pi, li] = arr

    records = "".join(f"{h}  {p}\n" for p, h in sorted(sha_map.items()))
    agg_sha = sha256_bytes(records.encode("utf-8"))
    return X, prompt_ids, manifest, agg_sha


def deflate_top_k(X: np.ndarray, k: int = 3) -> np.ndarray:
    """Remove mean + top-k principal anisotropy directions to expose prompt-specific geometry."""
    Xc = X - X.mean(axis=0, keepdims=True)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    if k <= 0 or k >= U.shape[1]:
        return Xc
    return Xc - (U[:, :k] * S[:k]) @ Vt[:k, :]


def linear_cka_from_gram(K: np.ndarray, L: np.ndarray) -> float:
    denom = float(np.sqrt(np.sum(K * K)) * np.sqrt(np.sum(L * L)))
    if denom <= 1e-18:
        return 0.0
    return float(np.clip(np.sum(K * L) / denom, 0.0, 1.0))


def intrinsic_dim_stats(X: np.ndarray) -> dict[str, float]:
    Xc = X - X.mean(axis=0, keepdims=True)
    # Gram eigenvalues = squared singular values of Xc
    G = Xc @ Xc.T
    evals = np.linalg.eigvalsh(G)
    evals = np.maximum(evals, 0.0)[::-1]
    total = float(np.sum(evals))
    if total <= 1e-18:
        return {"participation_ratio": 0.0, "effective_rank": 0.0, "top1_var_share": 0.0}
    p = evals / total
    pr = float((total ** 2) / (np.sum(evals ** 2) + 1e-18))
    p_nz = p[p > 1e-15]
    eff_rank = float(math.exp(-float(np.sum(p_nz * np.log(p_nz)))))
    return {
        "participation_ratio": round(pr, 4),
        "effective_rank": round(eff_rank, 4),
        "top1_var_share": round(float(p[0]), 5),
    }


def stratified_5fold_multiclass_probe(
    X: np.ndarray,
    y_idx: np.ndarray,
    n_classes: int,
    n_perm: int = 200,
    seed: int = 20261209,
    alpha: float = 10.0,
) -> dict[str, float]:
    """Stratified 5-fold CV multi-class dual ridge probe with exact permutation null."""
    n = X.shape[0]
    # Build stratified 5-fold indices (20 per class -> 4 per fold per class)
    folds: list[list[int]] = [[] for _ in range(5)]
    for c in range(n_classes):
        c_idx = np.where(y_idx == c)[0]
        for k, idx_val in enumerate(c_idx):
            folds[k % 5].append(int(idx_val))

    # Precompute fold projection matrices W_f (n_val x n_tr) once since X is fixed
    fold_proj = []
    for f in range(5):
        val_idx = np.array(folds[f], dtype=int)
        tr_mask = np.ones(n, dtype=bool)
        tr_mask[val_idx] = False
        X_tr = X[tr_mask]
        X_va = X[val_idx]
        mu = X_tr.mean(axis=0, keepdims=True)
        X_tr_c = X_tr - mu
        X_va_c = X_va - mu
        scale = float(np.sqrt(np.mean(np.sum(X_tr_c ** 2, axis=1)))) + 1e-8
        X_tr_s = X_tr_c / scale
        X_va_s = X_va_c / scale
        K_tr = X_tr_s @ X_tr_s.T
        K_va = X_va_s @ X_tr_s.T
        W_f = np.linalg.solve(K_tr + alpha * np.eye(K_tr.shape[0]), K_va.T).T
        fold_proj.append((tr_mask, val_idx, W_f))

    def eval_labels(labels: np.ndarray) -> float:
        Y_oh = np.eye(n_classes, dtype=np.float64)[labels]
        preds = np.zeros((n, n_classes), dtype=np.float64)
        for tr_mask, val_idx, W_f in fold_proj:
            Y_tr = Y_oh[tr_mask]
            y_mu = Y_tr.mean(axis=0, keepdims=True)
            preds[val_idx] = W_f @ (Y_tr - y_mu) + y_mu
        pred_cls = np.argmax(preds, axis=1)
        return float(np.mean(pred_cls == labels))

    obs_acc = eval_labels(y_idx)
    rng = np.random.default_rng(seed)
    null_accs = np.array([eval_labels(rng.permutation(y_idx)) for _ in range(n_perm)], dtype=np.float64)
    p_val = float((np.sum(null_accs >= obs_acc) + 1) / (n_perm + 1))

    # Wilson 95% CI for observed accuracy
    z = 1.96
    denom = 1.0 + (z ** 2) / n
    center = (obs_acc + (z ** 2) / (2 * n)) / denom
    half = (z * math.sqrt((obs_acc * (1 - obs_acc) + (z ** 2) / (4 * n)) / n)) / denom

    return {
        "cv5_accuracy": round(obs_acc, 4),
        "ci95": [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)],
        "null_mean": round(float(null_accs.mean()), 4),
        "null_std": round(float(null_accs.std()), 4),
        "p_value": round(p_val, 5),
    }


def tuned_lens_convergence(X_all: np.ndarray, alpha: float = 10.0) -> list[dict[str, float]]:
    """5-fold held-out dual-ridge Tuned-Lens projection L_i -> L_39 across all 40 layers."""
    n, n_layers, _ = X_all.shape
    Y = X_all[:, n_layers - 1, :].astype(np.float64)
    fold_size = n // 5
    results = []

    for li in range(n_layers):
        if li == n_layers - 1:
            results.append({"layer": li, "heldout_r2_to_final": 1.0, "heldout_cos_to_final": 1.0})
            continue
        X = X_all[:, li, :].astype(np.float64)
        preds = np.zeros_like(Y)
        for f in range(5):
            val_idx = np.arange(f * fold_size, (f + 1) * fold_size)
            tr_mask = np.ones(n, dtype=bool)
            tr_mask[val_idx] = False
            X_tr, Y_tr = X[tr_mask], Y[tr_mask]
            X_va = X[val_idx]
            x_mu = X_tr.mean(axis=0, keepdims=True)
            y_mu = Y_tr.mean(axis=0, keepdims=True)
            X_tr_c, X_va_c = X_tr - x_mu, X_va - x_mu
            scale = float(np.sqrt(np.mean(np.sum(X_tr_c ** 2, axis=1)))) + 1e-8
            X_tr_s, X_va_s = X_tr_c / scale, X_va_c / scale
            K_tr = X_tr_s @ X_tr_s.T
            W = np.linalg.solve(K_tr + alpha * np.eye(K_tr.shape[0]), Y_tr - y_mu)
            preds[val_idx] = (X_va_s @ X_tr_s.T) @ W + y_mu

        ss_res = float(np.sum((Y - preds) ** 2))
        ss_tot = float(np.sum((Y - Y.mean(axis=0, keepdims=True)) ** 2)) + 1e-12
        r2 = 1.0 - ss_res / ss_tot
        cos = float(
            np.mean(
                np.sum(Y * preds, axis=1)
                / ((np.linalg.norm(Y, axis=1) + 1e-12) * (np.linalg.norm(preds, axis=1) + 1e-12))
            )
        )
        results.append(
            {
                "layer": li,
                "heldout_r2_to_final": round(r2, 5),
                "heldout_cos_to_final": round(cos, 5),
            }
        )
    return results


def train_topk_sae_pilot(
    X_layer: np.ndarray,
    domains: list[str],
    prompt_ids: list[str],
    prompt_texts: dict[str, str],
    d_sae: int = 64,
    k_active: int = 6,
    steps: int = 240,
    seed: int = 20261209,
) -> dict[str, Any]:
    """
    Pure-NumPy Top-K Sparse Autoencoder trained on strict 96-train / 24-heldout split
    (in the 48-dim principal subspace fit on training split only).
    """
    rng = np.random.default_rng(seed)
    n = X_layer.shape[0]
    # Stratified 80/20 split (every 5th prompt held out = 24 held-out prompts)
    val_mask = np.zeros(n, dtype=bool)
    val_mask[::5] = True
    tr_mask = ~val_mask

    X_tr_raw = X_layer[tr_mask].astype(np.float64)
    X_va_raw = X_layer[val_mask].astype(np.float64)
    mu = X_tr_raw.mean(axis=0, keepdims=True)
    X_tr_c = X_tr_raw - mu
    X_va_c = X_va_raw - mu

    # Fit 48-dim PCA subspace on training fold only (no leakage)
    U, S, Vt = np.linalg.svd(X_tr_c, full_matrices=False)
    d_sub = min(48, Vt.shape[0])
    basis = Vt[:d_sub]
    Z_tr = X_tr_c @ basis.T
    Z_va = X_va_c @ basis.T
    scale = float(np.sqrt(np.mean(np.sum(Z_tr ** 2, axis=1)))) + 1e-8
    Z_tr /= scale
    Z_va /= scale

    # Initialize encoder/decoder with unit-norm decoder columns
    W_enc = rng.normal(0, 0.15, size=(d_sub, d_sae))
    b_enc = np.zeros((1, d_sae))
    W_dec = rng.normal(0, 0.15, size=(d_sae, d_sub))
    W_dec /= np.linalg.norm(W_dec, axis=1, keepdims=True) + 1e-8
    lr = 0.08

    def forward(Z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pre = np.maximum(0.0, Z @ W_enc + b_enc)
        # Keep top-k per sample
        idx = np.argpartition(pre, -k_active, axis=1)[:, :-k_active]
        acts = pre.copy()
        rows = np.arange(Z.shape[0])[:, None]
        acts[rows, idx] = 0.0
        recon = acts @ W_dec
        return acts, recon

    for _ in range(steps):
        acts, recon = forward(Z_tr)
        err = recon - Z_tr  # (N_tr, d_sub)
        n_tr = Z_tr.shape[0]
        g_W_dec = (acts.T @ err) / n_tr
        g_acts = (err @ W_dec.T) * (acts > 0).astype(np.float64)
        g_W_enc = (Z_tr.T @ g_acts) / n_tr
        g_b_enc = np.mean(g_acts, axis=0, keepdims=True)

        W_dec -= lr * g_W_dec
        W_dec /= np.linalg.norm(W_dec, axis=1, keepdims=True) + 1e-8
        W_enc -= lr * g_W_enc
        b_enc -= lr * g_b_enc

    acts_va, recon_va = forward(Z_va)
    ss_res = float(np.sum((Z_va - recon_va) ** 2))
    ss_tot = float(np.sum((Z_va - Z_va.mean(axis=0, keepdims=True)) ** 2)) + 1e-12
    heldout_r2 = 1.0 - ss_res / ss_tot
    mean_l0 = float(np.mean(np.sum(acts_va > 0, axis=1)))

    # Score all 120 prompts to identify top domain-selective sparse features
    Z_all = ((X_layer.astype(np.float64) - mu) @ basis.T) / scale
    acts_all, _ = forward(Z_all)
    unique_domains = sorted(set(domains))

    feature_cards = []
    for f_idx in range(d_sae):
        col = acts_all[:, f_idx]
        active_count = int(np.sum(col > 0))
        if active_count < 3:
            continue
        dom_means = {
            d: float(np.mean([col[i] for i in range(n) if domains[i] == d]))
            for d in unique_domains
        }
        top_dom = max(dom_means, key=lambda d: dom_means[d])
        other_mean = float(np.mean([v for d, v in dom_means.items() if d != top_dom])) + 1e-6
        selectivity = dom_means[top_dom] / other_mean
        top_p_idx = np.argsort(col)[::-1][:3]
        feature_cards.append(
            {
                "feature_id": f"F{f_idx:02d}",
                "top_domain": top_dom,
                "selectivity_ratio": round(selectivity, 3),
                "active_prompts": active_count,
                "top_examples": [
                    {
                        "prompt_id": prompt_ids[i],
                        "domain": domains[i],
                        "activation": round(float(col[i]), 4),
                        "prompt": prompt_texts[prompt_ids[i]][:64],
                    }
                    for i in top_p_idx
                ],
            }
        )

    feature_cards.sort(key=lambda x: x["selectivity_ratio"], reverse=True)
    return {
        "dictionary_size": d_sae,
        "top_k": k_active,
        "train_prompts": int(np.sum(tr_mask)),
        "heldout_prompts": int(np.sum(val_mask)),
        "heldout_subspace_r2": round(heldout_r2, 4),
        "mean_l0_sparsity": round(mean_l0, 2),
        "top_selective_features": feature_cards[:8],
    }


def main() -> None:
    t0 = time.perf_counter()
    print("[1/5] Verifying & loading 4,800 Aperture N=120 float32 files...")
    X, prompt_ids, manifest, agg_sha = verify_and_load_n120()
    n_prompts, n_layers, full_dim = X.shape
    n_channels = int(manifest["channels"])
    emb_dim = int(manifest["embedding"])
    prompts_raw = json.loads(PROMPTS_PATH.read_text(encoding="utf-8"))
    prompt_texts = {p["prompt_id"]: p["prompt"] for p in prompts_raw}
    domain_map: dict[str, str] = json.loads(DOMAINS_PATH.read_text(encoding="utf-8"))
    domains = [domain_map[pid] for pid in prompt_ids]
    unique_domains = sorted(set(domains))
    dom_to_idx = {d: i for i, d in enumerate(unique_domains)}
    y_idx = np.array([dom_to_idx[d] for d in domains], dtype=int)
    print(f"  Loaded X={X.shape}, aggregate SHA-256={agg_sha}")

    print("[2/5] Computing Raw vs Anisotropy-Deflated (Whitened) CKA & N=500 Permutation Controls...")
    grams_raw = []
    grams_iso = []
    for li in range(n_layers):
        X_li = X[:, li, :].astype(np.float64)
        Xc = X_li - X_li.mean(axis=0, keepdims=True)
        Xi = deflate_top_k(X_li, k=3)
        grams_raw.append(Xc @ Xc.T)
        grams_iso.append(Xi @ Xi.T)

    cka_raw = np.eye(n_layers)
    cka_iso = np.eye(n_layers)
    for i in range(n_layers):
        for j in range(i + 1, n_layers):
            cr = linear_cka_from_gram(grams_raw[i], grams_raw[j])
            ci = linear_cka_from_gram(grams_iso[i], grams_iso[j])
            cka_raw[i, j] = cka_raw[j, i] = cr
            cka_iso[i, j] = cka_iso[j, i] = ci

    key_pairs = [
        ("early_adjacent", 0, 1),
        ("middle_adjacent", 19, 20),
        ("late_adjacent", 38, 39),
        ("early_to_middle", 0, 20),
        ("middle_to_late", 20, 39),
        ("early_to_late", 0, 39),
        ("quarter_to_threequarter", 10, 30),
    ]
    rng = np.random.default_rng(20261209)
    n_perm = 500
    cka_controls = []
    for label, la, lb in key_pairs:
        Kr, Lr = grams_raw[la], grams_raw[lb]
        Ki, Li = grams_iso[la], grams_iso[lb]
        obs_r = linear_cka_from_gram(Kr, Lr)
        obs_i = linear_cka_from_gram(Ki, Li)
        null_r = np.empty(n_perm)
        null_i = np.empty(n_perm)
        for k in range(n_perm):
            perm = rng.permutation(n_prompts)
            null_r[k] = linear_cka_from_gram(Kr, Lr[np.ix_(perm, perm)])
            null_i[k] = linear_cka_from_gram(Ki, Li[np.ix_(perm, perm)])
        p_r = float((np.sum(null_r >= obs_r) + 1) / (n_perm + 1))
        p_i = float((np.sum(null_i >= obs_i) + 1) / (n_perm + 1))
        cka_controls.append(
            {
                "label": label,
                "source_layer": la,
                "target_layer": lb,
                "raw_cka": round(obs_r, 5),
                "raw_null_mean": round(float(null_r.mean()), 5),
                "raw_p": round(p_r, 5),
                "isotropic_cka": round(obs_i, 5),
                "isotropic_null_mean": round(float(null_i.mean()), 5),
                "isotropic_null_ci95": [
                    round(float(np.percentile(null_i, 2.5)), 5),
                    round(float(np.percentile(null_i, 97.5)), 5),
                ],
                "isotropic_p": round(p_i, 5),
            }
        )
        print(
            f"  {label} (L{la}->L{lb}): Raw CKA={obs_r:.4f} (null={null_r.mean():.4f}) | "
            f"Isotropic CKA={obs_i:.4f} (null={null_i.mean():.4f}, p={p_i:.4f})"
        )

    print("[3/5] Computing Intrinsic Dimensionality (PR & Effective Rank) & 4-Channel Specialization Audit...")
    dim_by_layer = []
    channel_audit = []
    for li in range(n_layers):
        X_li = X[:, li, :].astype(np.float64)
        full_dim_stats = intrinsic_dim_stats(X_li)
        ch_view = X_li.reshape(n_prompts, n_channels, emb_dim)
        ch_l2_means = [round(float(np.mean(np.linalg.norm(ch_view[:, c, :], axis=1))), 4) for c in range(n_channels)]
        ch_pr = [intrinsic_dim_stats(ch_view[:, c, :])["participation_ratio"] for c in range(n_channels)]
        dim_by_layer.append(
            {
                "layer": li,
                **full_dim_stats,
                "channel_l2_mean": ch_l2_means,
                "channel_pr": ch_pr,
            }
        )

    # 6-way stratified 5-fold CV linear domain probe on Full + Each Channel (sampled at 9 key depths + full at all 40)
    full_probe_curve = []
    for li in range(n_layers):
        res_full = stratified_5fold_multiclass_probe(
            X[:, li, :].astype(np.float64), y_idx, len(unique_domains), n_perm=200, seed=202600 + li
        )
        full_probe_curve.append({"layer": li, **res_full})

    audit_depths = [0, 5, 10, 15, 20, 25, 30, 35, 39]
    for li in audit_depths:
        ch_view = X[:, li, :].astype(np.float64).reshape(n_prompts, n_channels, emb_dim)
        ch_probes = []
        for c in range(n_channels):
            pr_res = stratified_5fold_multiclass_probe(
                ch_view[:, c, :], y_idx, len(unique_domains), n_perm=200, seed=2026500 + li * 10 + c
            )
            ch_probes.append({"channel": c, **pr_res})
        # 4x4 mean |cos(C_a, C_b)| across prompts
        ortho = np.eye(n_channels)
        for a in range(n_channels):
            for b in range(a + 1, n_channels):
                na = np.linalg.norm(ch_view[:, a, :], axis=1) + 1e-12
                nb = np.linalg.norm(ch_view[:, b, :], axis=1) + 1e-12
                cval = float(np.mean(np.abs(np.sum(ch_view[:, a, :] * ch_view[:, b, :], axis=1) / (na * nb))))
                ortho[a, b] = ortho[b, a] = round(cval, 4)
        channel_audit.append(
            {
                "layer": li,
                "full_cv5_accuracy": full_probe_curve[li]["cv5_accuracy"],
                "channel_probes": ch_probes,
                "channel_mean_abs_cosine": ortho.tolist(),
            }
        )
        print(
            f"  Channel Audit L{li:02d}: Full={full_probe_curve[li]['cv5_accuracy']:.3f} | "
            + " ".join(f"C{c}={ch_probes[c]['cv5_accuracy']:.3f}" for c in range(n_channels))
        )

    print("[4/5] Computing Tuned-Lens Convergence (L00->L39) & Top-K SAE Pilot (L20, L39)...")
    tuned_lens = tuned_lens_convergence(X, alpha=10.0)
    sae_l20 = train_topk_sae_pilot(X[:, 20, :], domains, prompt_ids, prompt_texts, d_sae=64, k_active=6, steps=240, seed=202620)
    sae_l39 = train_topk_sae_pilot(X[:, 39, :], domains, prompt_ids, prompt_texts, d_sae=64, k_active=6, steps=240, seed=202639)
    print(f"  Top-K SAE L20: heldout_subspace_r2={sae_l20['heldout_subspace_r2']}, L0={sae_l20['mean_l0_sparsity']}")
    print(f"  Top-K SAE L39: heldout_subspace_r2={sae_l39['heldout_subspace_r2']}, L0={sae_l39['mean_l0_sparsity']}")

    compute_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    out_doc = {
        "schema_version": "cortex.artificial_cognition.probing.v0.2.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "data_provenance": "REAL_RECORDED_CAPTURE_N120",
        "corpus": {
            "n_prompts": n_prompts,
            "n_layers": n_layers,
            "n_channels": n_channels,
            "domains": unique_domains,
            "prompts_per_domain": 20,
            "chance_6way_accuracy": round(1.0 / len(unique_domains), 4),
            "aperture_n120_aggregate_sha256": agg_sha,
            "verified_npy_files": n_prompts * n_layers,
        },
        "cka_raw_matrix": [[round(float(v), 4) for v in row] for row in cka_raw],
        "cka_isotropic_matrix": [[round(float(v), 4) for v in row] for row in cka_iso],
        "cka_permutation_controls": cka_controls,
        "intrinsic_dimensionality": dim_by_layer,
        "domain_probe_6way_full": full_probe_curve,
        "channel_specialization_audit": channel_audit,
        "tuned_lens_convergence": tuned_lens,
        "topk_sae_pilot": {
            "L20": sae_l20,
            "L39": sae_l39,
        },
        "compute_ms": compute_ms,
    }

    out_path = DATA_DIR / "probing_v020.json"
    out_bytes = json.dumps(out_doc, indent=2).encode("utf-8")
    out_path.write_bytes(out_bytes)
    out_sha = sha256_bytes(out_bytes)

    # Append verified v0.2.0 entry to hash-chained evidence ledger
    ledger_path = EVIDENCE_DIR / "evidence_ledger.json"
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    prev_hash = ledger["chain_head_sha256"]
    best_probe = max(full_probe_curve, key=lambda r: r["cv5_accuracy"])
    body = {
        "index": len(ledger["entries"]),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "stage": "probing_v020_n120_pass",
        "status": "PASS",
        "prev_hash": prev_hash,
        "payload": {
            "file": "data/probing_v020.json",
            "sha256": out_sha,
            "n_prompts": n_prompts,
            "verified_npy_files": n_prompts * n_layers,
            "aperture_n120_aggregate_sha256": agg_sha,
            "peak_6way_domain_probe_accuracy": best_probe["cv5_accuracy"],
            "peak_6way_domain_probe_layer": best_probe["layer"],
            "peak_6way_domain_probe_p": best_probe["p_value"],
            "sae_l20_heldout_r2": sae_l20["heldout_subspace_r2"],
            "sae_l39_heldout_r2": sae_l39["heldout_subspace_r2"],
            "compute_ms": compute_ms,
        },
    }
    entry_hash = sha256_bytes(json.dumps(body, sort_keys=True).encode("utf-8"))
    body["entry_hash"] = entry_hash
    ledger["entries"].append(body)
    ledger["chain_head_sha256"] = entry_hash
    ledger_path.write_text(json.dumps(ledger, indent=2), encoding="utf-8")

    print(f"[5/5] DONE in {compute_ms} ms. Probing SHA-256: {out_sha}")
    print(f"      Peak 6-way domain probe: {best_probe['cv5_accuracy']:.4f} @ L{best_probe['layer']} (p={best_probe['p_value']:.5f})")


if __name__ == "__main__":
    main()
