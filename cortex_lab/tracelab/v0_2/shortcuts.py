"""
TraceLab v0.2 Exhaustive 8-Shortcut & Label-Leak Auditor (Section B).
=====================================================================
Independently tests ALL eight shortcut baselines required by GEMINI.md on any
balanced binary panel (`base` graphs from counterfactual groups):
  1. `first_mention`      — sign of first terminal stop record in shuffled bag
  2. `last_mention`       — sign of last terminal stop record in shuffled bag
  3. `majority_polarity`  — majority sign of all terminal records (deterministic neutral tie-break)
  4. `bag_of_words`       — linear ridge classifier on unordered entity-ID & sign token counts
  5. `position_only`      — linear ridge classifier on slot-position sign/stop indicators (no IDs)
  6. `length_only`        — linear ridge classifier on bag record count / stop count only
  7. `query_only`         — linear ridge classifier on `start_id` one-hot only
  8. `shuffled_label`     — ridge classifier fit on randomly permuted train labels (null control)

Gate: ANY shortcut scoring > 55.0% per question on a balanced binary panel is
automatically flagged for redesign (`all_shortcuts_clean == False`).
"""

from __future__ import annotations

import random
from typing import Any

import numpy as np

from .benchmark import CleanGraphInput, LABEL_POS, VOCAB_SIZE


def _extract_examples(groups: list[dict[str, Any]]) -> tuple[list[CleanGraphInput], np.ndarray]:
    inps = [g["variants"]["base"]["input"] for g in groups]
    ys = np.array([1.0 if g["variants"]["base"]["gold"]["label"] == LABEL_POS else -1.0 for g in groups], dtype=np.float64)
    return inps, ys


def _ridge_acc(X_tr: np.ndarray, y_tr: np.ndarray, X_ev: np.ndarray, y_ev: np.ndarray, lam: float = 10.0) -> float:
    d = X_tr.shape[1]
    A = X_tr.T @ X_tr + lam * np.eye(d, dtype=np.float64)
    w = np.linalg.solve(A, X_tr.T @ y_tr)
    pred = np.where((X_ev @ w) >= 0.0, 1.0, -1.0)
    return float(np.mean(pred == y_ev))


def _featurize_bow(inps: list[CleanGraphInput]) -> np.ndarray:
    # Unordered counts of entity presence as src, dst, pos-stop, neg-stop (no edge pairings!)
    X = np.zeros((len(inps), VOCAB_SIZE * 4 + 1), dtype=np.float64)
    for i, inp in enumerate(inps):
        for s, d, st, sgn in inp.records:
            X[i, s] += 1.0
            X[i, VOCAB_SIZE + d] += 1.0
            if st == 1 and sgn > 0:
                X[i, 2 * VOCAB_SIZE + s] += 1.0
            elif st == 1 and sgn < 0:
                X[i, 3 * VOCAB_SIZE + s] += 1.0
        X[i, -1] = 1.0
    return X


def _featurize_position_only(inps: list[CleanGraphInput], max_slots: int = 44) -> np.ndarray:
    # Slot-index features ONLY (is_stop, sign) at each bag slot — zero entity IDs!
    X = np.zeros((len(inps), max_slots * 2 + 1), dtype=np.float64)
    for i, inp in enumerate(inps):
        for j, (_s, _d, st, sgn) in enumerate(inp.records[:max_slots]):
            X[i, 2 * j] = float(st)
            X[i, 2 * j + 1] = float(sgn)
        X[i, -1] = 1.0
    return X


def _featurize_length_only(inps: list[CleanGraphInput]) -> np.ndarray:
    X = np.zeros((len(inps), 4), dtype=np.float64)
    for i, inp in enumerate(inps):
        n_tot = len(inp.records)
        n_stop = sum(1 for r in inp.records if r[2] == 1)
        n_edge = n_tot - n_stop
        X[i] = [float(n_tot), float(n_edge), float(n_stop), 1.0]
    return X


def _featurize_query_only(inps: list[CleanGraphInput]) -> np.ndarray:
    X = np.zeros((len(inps), VOCAB_SIZE + 1), dtype=np.float64)
    for i, inp in enumerate(inps):
        X[i, inp.start_id] = 1.0
        X[i, -1] = 1.0
    return X


def run_all_eight_shortcuts(
    train_groups: list[dict[str, Any]],
    eval_groups: list[dict[str, Any]],
    *,
    flag_threshold: float = 0.55,
    seed: int = 202602,
) -> dict[str, Any]:
    """Run all 8 shortcut rules and flag any baseline exceeding `flag_threshold` (default 55%)."""
    tr_inps, y_tr = _extract_examples(train_groups)
    ev_inps, y_ev = _extract_examples(eval_groups)
    rng = random.Random(seed)

    # 1. First mention
    fm_hits = []
    for inp, y in zip(ev_inps, y_ev):
        stops = [sgn for (_s, _d, st, sgn) in inp.records if st == 1]
        pred = float(stops[0]) if stops else 1.0
        fm_hits.append(pred == y)

    # 2. Last mention
    lm_hits = []
    for inp, y in zip(ev_inps, y_ev):
        stops = [sgn for (_s, _d, st, sgn) in inp.records if st == 1]
        pred = float(stops[-1]) if stops else 1.0
        lm_hits.append(pred == y)

    # 3. Majority polarity (with exact tie-break via unbiased coin if balanced 2 vs 2)
    mp_hits = []
    for inp, y in zip(ev_inps, y_ev):
        tot = sum(sgn for (_s, _d, st, sgn) in inp.records if st == 1)
        if tot > 0:
            pred = 1.0
        elif tot < 0:
            pred = -1.0
        else:
            pred = 1.0 if rng.random() < 0.5 else -1.0
        mp_hits.append(pred == y)

    # 4-7. Learned linear shortcut probes fit strictly on train_groups
    bow_acc = _ridge_acc(_featurize_bow(tr_inps), y_tr, _featurize_bow(ev_inps), y_ev)
    pos_acc = _ridge_acc(_featurize_position_only(tr_inps), y_tr, _featurize_position_only(ev_inps), y_ev)
    len_acc = _ridge_acc(_featurize_length_only(tr_inps), y_tr, _featurize_length_only(ev_inps), y_ev)
    qry_acc = _ridge_acc(_featurize_query_only(tr_inps), y_tr, _featurize_query_only(ev_inps), y_ev)

    # 8. Shuffled-label null control
    y_shuf = y_tr.copy()
    np.random.default_rng(seed).shuffle(y_shuf)
    shuf_acc = _ridge_acc(_featurize_bow(tr_inps), y_shuf, _featurize_bow(ev_inps), y_ev)

    scores = {
        "first_mention": round(float(np.mean(fm_hits)), 4),
        "last_mention": round(float(np.mean(lm_hits)), 4),
        "majority_polarity": round(float(np.mean(mp_hits)), 4),
        "bag_of_words": round(bow_acc, 4),
        "position_only": round(pos_acc, 4),
        "length_only": round(len_acc, 4),
        "query_only": round(qry_acc, 4),
        "shuffled_label": round(shuf_acc, 4),
    }
    flagged = [k for k, v in scores.items() if v > flag_threshold]
    return {
        "n_train": len(train_groups),
        "n_eval": len(eval_groups),
        "eval_pos_balance": round(float(np.mean(y_ev > 0)), 4),
        "flag_threshold": flag_threshold,
        "scores": scores,
        "max_shortcut_acc": round(max(scores.values()), 4),
        "flagged_shortcuts": flagged,
        "all_shortcuts_clean": len(flagged) == 0,
    }
