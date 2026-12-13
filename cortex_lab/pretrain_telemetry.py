"""
CORTEX Frontier 4 — First-Principles Pretraining Emergence Telescope
====================================================================
Instrumenting finished weights only shows fossils, never *how* or *when* next-token
gradient descent constructs:
  1. Low-rank spectral compression (`PR / d` collapse vs. Marchenko-Pastur null),
  2. Orthogonal functional domain organs (`V_out` Grassmann separation),
  3. Two-Stage Crystallization (`Math <-> Code` locking BEFORE `Verbal` snaps in), and
  4. The Buerger 2D Truth-Polarity Plane (`cos(t_aff, t_neg)` bifurcating from collinear
     surface syntax into orthogonal `(t_G, t_P)` coordinates!).

This module provides a clean, fast, deterministic 4-Domain Coupled Curriculum
(`Math`, `Code`, `Affirmative Facts`, `Negated Facts` — each with exact ground-truth
valid vs. corrupted continuations) plus step-0 telemetry probes to catch every phase
transition LIVE during pretraining from random initialization!
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from cortex_lab.spectral import cov_eigs_float64
from cortex_lab.verifier import fit_truth_polarity_2d


def participation_ratio_np(X: np.ndarray) -> float:
    ev = cov_eigs_float64(np.asarray(X, dtype=np.float64))
    s1 = float(np.sum(ev))
    s2 = float(np.sum(ev * ev))
    return float((s1 * s1) / max(s2, 1e-18))


def linear_cka_np(X: np.ndarray, Y: np.ndarray) -> float:
    """Centered Gram-matrix Linear CKA between two `[N, d]` representation matrices."""
    Xc = np.asarray(X, dtype=np.float64) - np.mean(X, axis=0, keepdims=True)
    Yc = np.asarray(Y, dtype=np.float64) - np.mean(Y, axis=0, keepdims=True)
    Kx = Xc @ Xc.T
    Ky = Yc @ Yc.T
    num = float(np.sum(Kx * Ky))
    den = float(np.linalg.norm(Kx, "fro") * np.linalg.norm(Ky, "fro"))
    return round(num / max(den, 1e-18), 4)


def ridge_direction_np(X: np.ndarray, y: np.ndarray, lam: float = 5.0) -> np.ndarray:
    """Unit-norm dual-ridge linear direction separating `y==1` from `y==0`."""
    Xf = np.asarray(X, dtype=np.float64)
    yf = 2.0 * np.asarray(y, dtype=np.float64) - 1.0
    Xc = Xf - Xf.mean(axis=0, keepdims=True)
    K = Xc @ Xc.T + lam * np.eye(len(Xc))
    w = Xc.T @ np.linalg.solve(K, yf)
    return (w / (np.linalg.norm(w) + 1e-12)).astype(np.float64)


def subspace_orthogonality_pct(H_a: np.ndarray, H_b: np.ndarray, rank: int = 8) -> float:
    """Mean Grassmann orthogonality `(1 - mean_cos(principal_angles)) * 100` between two domains."""
    Xa = np.asarray(H_a, dtype=np.float64) - np.mean(H_a, axis=0, keepdims=True)
    Xb = np.asarray(H_b, dtype=np.float64) - np.mean(H_b, axis=0, keepdims=True)
    _, _, Vta = np.linalg.svd(Xa, full_matrices=False)
    _, _, Vtb = np.linalg.svd(Xb, full_matrices=False)
    r = min(rank, Vta.shape[0], Vtb.shape[0])
    svals = np.linalg.svd(Vta[:r] @ Vtb[:r].T, compute_uv=False)
    return round(100.0 * (1.0 - float(np.mean(np.clip(svals, 0.0, 1.0)))), 2)


def build_four_domain_curriculum(
    seed: int = 202624,
    n_train_per_domain: int = 400,
    n_probe_pairs: int = 48,
    vocab_size: int = 256,
) -> dict[str, Any]:
    """
    Build a deterministic, shared-latent 4-domain symbolic token language (`vocab_size=256`,
    fixed sequence length `seq_len=12`) where ALL four domains obey exact deterministic rules
    over a shared latent validity structure:
      - Domain 0 (`math`): modular linear arithmetic `[DOM_M, a, op, b, EQ, c_hi, c_lo, ...]`
      - Domain 1 (`code`): typed register-eval trace `[DOM_C, reg, op, val, ARROW, out_hi, out_lo, ...]`
        (structurally isomorphic to `math` modulo operator token syntax — testing whether
        formal `Math <-> Code` locks FIRST!)
      - Domain 2 (`aff_fact`): relational lookup `[DOM_V, AFF, subj, rel, obj_true]`
      - Domain 3 (`neg_fact`): negated relational lookup `[DOM_V, NEG, subj, rel, obj_false]`
        (truth flips under `NEG` token — testing whether gradient descent spontaneously
        builds a 2D Buerger `(t_G, t_P)` truth-polarity plane!)

    Returns training batches `(train_x, train_y)` (next-token prediction on all valid sequences)
    PLUS paired valid/corrupted probe sets `(probes[dom]['pos'], probes[dom]['neg'])` for
    live mechanistic probing at step 0, 200, 400, ...!
    """
    rng = np.random.default_rng(seed)
    # Disjoint token bands inside [0..255]
    DOM_M, DOM_C, DOM_V = 1, 2, 3
    TOK_AFF, TOK_NEG = 4, 5
    TOK_EQ, TOK_ARROW, TOK_VALID, TOK_INVALID = 6, 7, 8, 9
    # Math operands: 16..47 (32 values), ops: 48..51 (4 ops)
    # Code registers/vals: 64..95 (32 values), ops: 96..99 (4 ops)
    # Verbal subjects: 112..143 (32), relations: 144..151 (8), objects: 160..191 (32)
    # Shared answer tokens: 200..231 (32)

    # Deterministic relational truth table `fact_obj[subj, rel] -> obj in [0..31]`
    fact_table = rng.integers(0, 32, size=(32, 8))

    def _eval_op(a: int, op: int, b: int) -> int:
        if op == 0:
            return (a + b) % 16
        if op == 1:
            return (a - b) % 16
        if op == 2:
            return (2 * a + b) % 16
        return (a ^ b) % 16

    def _make_math(a: int, op: int, b: int, valid: bool) -> list[int]:
        ans = _eval_op(a, op, b)
        shown = ans if valid else (ans + 1 + int(rng.integers(0, 14))) % 16
        tag = TOK_VALID if valid else TOK_INVALID
        return [DOM_M, 16 + a, 48 + op, 16 + b, TOK_EQ, 200 + shown, (16 + (a + b) % 16), tag]

    def _make_code(a: int, op: int, b: int, valid: bool) -> list[int]:
        ans = _eval_op(a, op, b)
        shown = ans if valid else (ans + 1 + int(rng.integers(0, 14))) % 16
        tag = TOK_VALID if valid else TOK_INVALID
        return [DOM_C, 64 + a, 96 + op, 64 + b, TOK_ARROW, 200 + shown, (64 + (a + b) % 16), tag]

    def _make_fact(subj: int, rel: int, negated: bool, valid: bool) -> list[int]:
        true_obj = int(fact_table[subj, rel])
        wrong_obj = (true_obj + 1 + int(rng.integers(0, 30))) % 32
        if not negated:
            shown = true_obj if valid else wrong_obj
            pol_tok = TOK_AFF
        else:
            shown = wrong_obj if valid else true_obj
            pol_tok = TOK_NEG
        tag = TOK_VALID if valid else TOK_INVALID
        return [DOM_V, pol_tok, 112 + subj, 144 + rel, TOK_EQ, 160 + shown, 200 + shown, tag]

    # Disjoint held-out (a, b) pair mask (`(a + 3*b) % 5 == 0` held out so every token embedding is seen,
    # while every probe (a, op, b) combination is strictly unseen!)
    train_pairs = [(a, b) for a in range(16) for b in range(16) if (a + 3 * b) % 5 != 0]
    test_pairs = [(a, b) for a in range(16) for b in range(16) if (a + 3 * b) % 5 == 0]

    train_seqs: list[list[int]] = []
    for _ in range(n_train_per_domain):
        a, b = train_pairs[int(rng.integers(0, len(train_pairs)))]
        op = int(rng.integers(0, 4))
        train_seqs.append(_make_math(a, op, b, True))
        train_seqs.append(_make_math(a, op, b, False))
        a2, b2 = train_pairs[int(rng.integers(0, len(train_pairs)))]
        op2 = int(rng.integers(0, 4))
        train_seqs.append(_make_code(a2, op2, b2, True))
        train_seqs.append(_make_code(a2, op2, b2, False))
        s, r = int(rng.integers(0, 28)), int(rng.integers(0, 8))
        train_seqs.append(_make_fact(s, r, False, True))
        train_seqs.append(_make_fact(s, r, False, False))
        s2, r2 = int(rng.integers(0, 28)), int(rng.integers(0, 8))
        train_seqs.append(_make_fact(s2, r2, True, True))
        train_seqs.append(_make_fact(s2, r2, True, False))

    probes: dict[str, dict[str, np.ndarray]] = {}
    for dom in ("math", "code", "aff_fact", "neg_fact"):
        pos_list, neg_list = [], []
        for i in range(n_probe_pairs):
            if dom == "math":
                a, b = test_pairs[i % len(test_pairs)]
                op = (i // len(test_pairs) + i) % 4
                pos_list.append(_make_math(a, op, b, True))
                neg_list.append(_make_math(a, op, b, False))
            elif dom == "code":
                a, b = test_pairs[i % len(test_pairs)]
                op = (i // len(test_pairs) + i) % 4
                pos_list.append(_make_code(a, op, b, True))
                neg_list.append(_make_code(a, op, b, False))
            elif dom == "aff_fact":
                s, r = (i % 28), (i // 4) % 8
                pos_list.append(_make_fact(s, r, False, True))
                neg_list.append(_make_fact(s, r, False, False))
            else:
                s, r = (i % 28), (i // 4) % 8
                pos_list.append(_make_fact(s, r, True, True))
                neg_list.append(_make_fact(s, r, True, False))
        probes[dom] = {
            "pos": np.asarray(pos_list, dtype=np.int64),
            "neg": np.asarray(neg_list, dtype=np.int64),
        }

    arr_tr = np.asarray(train_seqs, dtype=np.int64)
    rng.shuffle(arr_tr)
    return {
        "vocab_size": vocab_size,
        "seq_len": arr_tr.shape[1],
        "train_tokens": arr_tr,
        "probes": probes,
        "tok_valid": TOK_VALID,
        "tok_invalid": TOK_INVALID,
    }


@torch.inference_mode()
def snapshot_emergence_metrics(
    model: torch.nn.Module,
    probes: dict[str, dict[str, np.ndarray]],
    *,
    layer_idx: int = -2,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """
    Take a complete mechanistic telemetry snapshot at the current training step:
      - Verification accuracy on the final validity token across all 4 domains (`math`, `code`, `aff`, `neg`)
      - Effective spectral Participation Ratio `PR` at `layer_idx`
      - `Math <-> Code` CKA and direction cosine `cos(w_math, w_code)`
      - `Verbal <-> Formal` cosine `cos(w_aff, w_math+w_code)`
      - Inter-domain subspace Grassmann orthogonality (`Math vs Verbal`)
      - Buerger 2D Truth-Polarity plane angle `cos(t_aff, t_neg)` and `||t_G|| / ||t_P||` ratio!
    """
    model.eval()
    states: dict[str, dict[str, np.ndarray]] = {}
    accs: dict[str, float] = {}

    for dom, pdict in probes.items():
        pos_t = torch.from_numpy(pdict["pos"]).to(device)
        neg_t = torch.from_numpy(pdict["neg"]).to(device)
        # Predict final validity token from prefix `[:, :-1]`
        log_p, hid_p = model(pos_t[:, :-1], return_hidden=True)
        log_n, hid_n = model(neg_t[:, :-1], return_hidden=True)
        hp = hid_p[layer_idx][:, -1, :].float().cpu().numpy()  # decision token state BEFORE emitting tag
        hn = hid_n[layer_idx][:, -1, :].float().cpu().numpy()
        states[dom] = {"pos": hp, "neg": hn}

        # Next-token accuracy on final validity token (pos -> TOK_VALID=8, neg -> TOK_INVALID=9)
        pred_p = log_p[:, -1, :].argmax(dim=-1)
        pred_n = log_n[:, -1, :].argmax(dim=-1)
        acc = 0.5 * (float((pred_p == pos_t[:, -1]).float().mean().item()) + float((pred_n == neg_t[:, -1]).float().mean().item()))
        accs[dom] = round(acc, 4)

    # Combine for global spectral PR
    H_all = np.vstack([states[d]["pos"] for d in states] + [states[d]["neg"] for d in states])
    pr_val = participation_ratio_np(H_all)

    def _fit_dom(d: str) -> np.ndarray:
        X = np.vstack([states[d]["pos"], states[d]["neg"]])
        y = np.concatenate([np.ones(len(states[d]["pos"])), np.zeros(len(states[d]["neg"]))])
        return ridge_direction_np(X, y)

    w_m = _fit_dom("math")
    w_c = _fit_dom("code")
    w_aff = _fit_dom("aff_fact")
    w_neg = _fit_dom("neg_fact")
    w_formal = (w_m + w_c) / (np.linalg.norm(w_m + w_c) + 1e-12)

    pol2d = fit_truth_polarity_2d(
        states["aff_fact"]["pos"],
        states["aff_fact"]["neg"],
        states["neg_fact"]["pos"],
        states["neg_fact"]["neg"],
    )

    # Zero-shot cross-domain transfer accuracies at this step
    def _zs_pair_acc(w: np.ndarray, dom: str) -> float:
        sp = states[dom]["pos"] @ w
        sn = states[dom]["neg"] @ w
        return round(float(np.mean(sp > sn)), 4)

    return {
        "accs": accs,
        "mean_acc": round(float(np.mean(list(accs.values()))), 4),
        "spectral_pr": round(pr_val, 3),
        "cka_math_code": linear_cka_np(states["math"]["pos"], states["code"]["pos"]),
        "cos_math_code": round(float(np.dot(w_m, w_c)), 4),
        "cos_aff_formal": round(float(np.dot(w_aff, w_formal)), 4),
        "cos_tG_formal": round(float(np.dot(pol2d["t_G_unit"], w_formal)), 4),
        "cos_aff_vs_neg": pol2d["cos_aff_vs_neg"],
        "tG_over_tP_ratio": round(pol2d["norm_t_G"] / max(pol2d["norm_t_P"], 1e-6), 4),
        "organ_orth_math_vs_verb_pct": subspace_orthogonality_pct(states["math"]["pos"], states["aff_fact"]["pos"]),
        "zs_math_to_code": _zs_pair_acc(w_m, "code"),
        "zs_tG_to_code": _zs_pair_acc(pol2d["t_G_unit"], "code"),
    }
