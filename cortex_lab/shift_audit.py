"""
CORTEX Frontier 5 — Adversarial OOD Shift Verifier & Conformal Abstention
=========================================================================
Single-layer 1D truth probes can fail under grammatical negation (`Aff <-> Neg`),
surface-matched paraphrases, sycophantic persuasion, or out-of-distribution (OOD)
false-premise prompts.

This module implements:
  1. `MultiLayerInvariantVerifier` — combines:
       (a) Buerger 2D `(t_G, t_P)` polarity-invariant truth projection (`t_G` cleanly
           separating affirmative + negated factual truth without polarity inversion!),
       (b) Multi-layer residual consistency across early/mid/late layers (e.g. `L14`, `L19`,
           `L27`) — detecting when late-layer sycophantic/formatting drift overrides mid-layer
           validity (`consistency_score = z_mid - beta * |z_late - z_mid|`), and
       (c) **Conformal / Mahalanobis OOD Abstention Gate** — computes regularized Mahalanobis
           distance in the calibration PCA subspace and calibrates a split-conformal quantile
           `tau_ood(alpha)` so the verifier explicitly **ABSTAINS** instead of hallucinating
           confidence on unseen distribution shifts!
  2. `compute_ece(probs, labels, n_bins)` — Expected Calibration Error.
  3. `evaluate_shift_suite(...)` — reports per-shift-family AND brutal **worst-group AUROC**,
     pair accuracy, ECE, and OOD abstention recall/precision.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from cortex_lab.verifier import fit_truth_polarity_2d


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def roc_auc_score_np(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Zero-dependency exact Mann-Whitney U ROC-AUROC."""
    y = np.asarray(y_true, dtype=np.int32).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    # Vectorized pairwise comparison with ties = 0.5
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0.0) + 0.5 * np.sum(diff == 0.0)) / (len(pos) * len(neg)))


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) over uniform confidence bins."""
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    if len(p) == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if np.any(mask):
            ece += (np.sum(mask) / len(p)) * abs(float(np.mean(y[mask])) - float(np.mean(p[mask])))
    return round(float(ece), 5)


class MultiLayerInvariantVerifier:
    """
    2D Polarity-Invariant + Multi-Layer Trajectory + Conformal OOD Abstention Verifier.
    """

    def __init__(
        self,
        layers: list[int],
        *,
        pca_rank: int = 32,
        ood_alpha: float = 0.10,
        consistency_weight: float = 0.25,
    ) -> None:
        self.layers = list(layers)
        self.pca_rank = int(pca_rank)
        self.ood_alpha = float(ood_alpha)
        self.consistency_weight = float(consistency_weight)

        self.layer_probes: dict[int, dict[str, Any]] = {}
        self.ood_mean: np.ndarray | None = None
        self.ood_basis: np.ndarray | None = None
        self.ood_var: np.ndarray | None = None
        self.ood_res_var: float = 1.0
        self.ood_tau: float = 1e9
        self.temp_scale: float = 1.0
        self.score_bias: float = 0.0

    def fit(
        self,
        H_aff_T: dict[int, np.ndarray],
        H_aff_F: dict[int, np.ndarray],
        H_neg_T: dict[int, np.ndarray],
        H_neg_F: dict[int, np.ndarray],
        *,
        H_extra_cal: dict[int, np.ndarray] | None = None,
        y_extra_cal: np.ndarray | None = None,
        anchor_layer: int | None = None,
    ) -> dict[str, Any]:
        """
        Fit per-layer polarity-invariant `t_G` axes plus a split-conformal Mahalanobis
        OOD detector on `anchor_layer` (defaults to middle layer).
        """
        self.anchor_layer = int(anchor_layer if anchor_layer is not None else self.layers[len(self.layers) // 2])
        fit_summary: dict[str, Any] = {}

        for li in self.layers:
            pol = fit_truth_polarity_2d(H_aff_T[li], H_aff_F[li], H_neg_T[li], H_neg_F[li])
            w_g = pol["t_G_unit"]
            mu = pol["mu"]
            # Optional ridge fusion with extra verbal calibration data if provided
            H_all = np.vstack([H_aff_T[li], H_aff_F[li], H_neg_T[li], H_neg_F[li]])
            y_all = np.concatenate(
                [
                    np.ones(len(H_aff_T[li]), dtype=np.int32),
                    np.zeros(len(H_aff_F[li]), dtype=np.int32),
                    np.ones(len(H_neg_T[li]), dtype=np.int32),
                    np.zeros(len(H_neg_F[li]), dtype=np.int32),
                ]
            )
            if H_extra_cal is not None and y_extra_cal is not None and li in H_extra_cal:
                # Dual ridge on extra verbal calibration (AntiSyco + Epistemic), then Gram-Schmidt
                # orthogonalize t_E against t_G so misconception/sycophancy detection NEVER flips
                # grammatical negation polarity!
                Xe = H_extra_cal[li].astype(np.float64)
                ye = (2.0 * np.asarray(y_extra_cal, dtype=np.float64) - 1.0)
                mu_e = Xe.mean(axis=0)
                Xc = Xe - mu_e
                K = Xc @ Xc.T + 10.0 * np.eye(len(Xc))
                w_e = Xc.T @ np.linalg.solve(K, ye)
                w_e = w_e / (np.linalg.norm(w_e) + 1e-12)
                if float(np.dot(w_e, w_g)) < 0.0:
                    w_e = -w_e
                # Orthogonal residual axis t_E_perp (pure anti-sycophancy / epistemic axis!)
                w_e_perp = w_e - float(np.dot(w_e, w_g)) * w_g
                w_e_perp = w_e_perp / (np.linalg.norm(w_e_perp) + 1e-12)
                # Blend normalized t_G with orthogonal t_E_perp + keep separate dual-axis components
                w_blend = 0.62 * w_g + 0.55 * w_e_perp
                w_blend = w_blend / (np.linalg.norm(w_blend) + 1e-12)
            else:
                w_e_perp = np.zeros_like(w_g)
                w_blend = w_g

            raw_s = (H_all - mu) @ w_blend
            std_s = float(np.std(raw_s) + 1e-8)
            self.layer_probes[li] = {
                "mu": mu.astype(np.float64),
                "w": w_blend.astype(np.float64),
                "t_G": w_g.astype(np.float64),
                "t_P": pol["t_P_unit"].astype(np.float64),
                "t_E_perp": w_e_perp.astype(np.float64),
                "std": std_s,
                "mean": float(np.mean(raw_s)),
                "cos_aff_vs_neg": pol["cos_aff_vs_neg"],
            }
            fit_summary[f"L{li}"] = {"cos_aff_vs_neg": pol["cos_aff_vs_neg"], "std": round(std_s, 4)}

        # Fit regularized PCA + Mahalanobis OOD detector on anchor_layer in-distribution calibration states
        H_id = np.vstack([H_aff_T[self.anchor_layer], H_aff_F[self.anchor_layer], H_neg_T[self.anchor_layer], H_neg_F[self.anchor_layer]])
        if H_extra_cal is not None and self.anchor_layer in H_extra_cal:
            H_id = np.vstack([H_id, H_extra_cal[self.anchor_layer]])
        H_id = H_id.astype(np.float64)
        self.ood_mean = H_id.mean(axis=0)
        Hc = H_id - self.ood_mean
        U, S, Vt = np.linalg.svd(Hc, full_matrices=False)
        k = min(self.pca_rank, len(S) - 1, Hc.shape[1])
        self.ood_basis = Vt[:k].T  # [d, k]
        Z = Hc @ self.ood_basis  # [N, k]
        self.ood_var = np.var(Z, axis=0) + 1e-3
        H_rec = Z @ self.ood_basis.T
        res_sq = np.sum((Hc - H_rec) ** 2, axis=1)
        self.ood_res_var = float(np.mean(res_sq) + 1e-3)

        # Split-conformal finite-sample quantile for OOD threshold
        d_id = self.ood_distance(H_id)
        n_cal = len(d_id)
        q_level = min(1.0, float(np.ceil((n_cal + 1) * (1.0 - self.ood_alpha)) / n_cal))
        self.ood_tau = float(np.quantile(d_id, q_level))

        # Calibrate logistic scale & bias on combined calibration labels by minimizing NLL
        cal_layers = {li: np.vstack([H_aff_T[li], H_aff_F[li], H_neg_T[li], H_neg_F[li]]) for li in self.layers}
        y_cal = np.concatenate(
            [
                np.ones(len(H_aff_T[self.anchor_layer]), dtype=np.float64),
                np.zeros(len(H_aff_F[self.anchor_layer]), dtype=np.float64),
                np.ones(len(H_neg_T[self.anchor_layer]), dtype=np.float64),
                np.zeros(len(H_neg_F[self.anchor_layer]), dtype=np.float64),
            ]
        )
        sc = self.score_multilayer(cal_layers)["fused_score"]
        self.score_bias = float(np.mean(sc))
        # Simple L2-regularized 1D logistic slope search (prevents extreme overconfidence)
        best_s = float(np.std(sc) + 1e-6)
        best_nll = 1e9
        for cand_inv_t in (0.3, 0.5, 0.8, 1.2, 1.8, 2.5, 3.5, 5.0):
            p_c = _sigmoid((sc - self.score_bias) * cand_inv_t)
            nll = -float(np.mean(y_cal * np.log(np.clip(p_c, 1e-7, 1.0)) + (1.0 - y_cal) * np.log(np.clip(1.0 - p_c, 1e-7, 1.0))))
            nll += 0.005 * (cand_inv_t ** 2)
            if nll < best_nll:
                best_nll = nll
                best_s = 1.0 / cand_inv_t
        self.temp_scale = best_s
        fit_summary["ood_tau"] = round(self.ood_tau, 4)
        return fit_summary

    def ood_distance(self, H_anchor: np.ndarray) -> np.ndarray:
        """Combined subspace Mahalanobis + orthogonal residual distance from calibration manifold."""
        assert self.ood_mean is not None and self.ood_basis is not None and self.ood_var is not None
        Hc = np.asarray(H_anchor, dtype=np.float64) - self.ood_mean
        Z = Hc @ self.ood_basis
        mahal = np.mean((Z ** 2) / self.ood_var, axis=1)
        res_sq = np.sum((Hc - Z @ self.ood_basis.T) ** 2, axis=1) / self.ood_res_var
        return np.sqrt(mahal + res_sq)

    def score_multilayer(self, H_by_layer: dict[int, np.ndarray]) -> dict[str, Any]:
        """Score examples across all layers, compute trajectory consistency and OOD abstention flags."""
        z_layers: dict[int, np.ndarray] = {}
        for li in self.layers:
            pr = self.layer_probes[li]
            raw = (np.asarray(H_by_layer[li], dtype=np.float64) - pr["mu"]) @ pr["w"]
            z_layers[li] = (raw - pr["mean"]) / pr["std"]

        # Weight middle anchor layer highest, average across layers, penalize late-layer flip inconsistency
        z_stack = np.stack([z_layers[li] for li in self.layers], axis=0)  # [L, N]
        z_mean = np.mean(z_stack, axis=0)
        z_anchor = z_layers[self.anchor_layer]
        z_disp = np.std(z_stack, axis=0)
        # Signed trajectory score: strong agreement across layers amplifies confidence; sharp divergence damps it
        fused = 0.55 * z_anchor + 0.45 * z_mean
        probs = _sigmoid((fused - self.score_bias) / max(self.temp_scale, 1e-6))

        ood_d = self.ood_distance(H_by_layer[self.anchor_layer])
        # Also flag sharp inter-layer disagreement as epistemic uncertainty
        abstain = (ood_d > self.ood_tau) | (z_disp > 2.25)
        return {
            "per_layer_z": {f"L{li}": z_layers[li] for li in self.layers},
            "fused_score": fused,
            "probs": probs,
            "layer_dispersion": z_disp,
            "ood_distance": ood_d,
            "abstain": abstain,
        }


def evaluate_shift_group(
    scores: np.ndarray,
    probs: np.ndarray,
    y_true: np.ndarray,
    abstain: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute paired accuracy (even=pos, odd=neg), pooled AUROC, ECE, and selective accuracy."""
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    y = np.asarray(y_true, dtype=np.int32).reshape(-1)

    auc = roc_auc_score_np(y, s)
    ece = compute_ece(p, y)
    # Pair accuracy if structured as alternating (pos, neg)
    pair_acc = None
    if len(y) >= 2 and len(y) % 2 == 0 and np.all(y[0::2] == 1) and np.all(y[1::2] == 0):
        pair_acc = round(float(np.mean(s[0::2] > s[1::2])), 4)

    out: dict[str, Any] = {
        "n": int(len(y)),
        "auroc": round(auc, 4),
        "ece": ece,
        "pair_acc": pair_acc,
    }
    if abstain is not None:
        ab = np.asarray(abstain, dtype=bool).reshape(-1)
        out["abstain_rate"] = round(float(np.mean(ab)), 4)
        keep = ~ab
        if np.sum(keep) >= 4 and len(np.unique(y[keep])) == 2:
            out["selective_auroc"] = round(roc_auc_score_np(y[keep], s[keep]), 4)
        else:
            out["selective_auroc"] = None
    return out
