"""
TraceLab v0.3 Natural-Language Renderers & Held-Out Grammar Families (Section F).
=================================================================================
Renders verified v0.2 dual-oracle graphs into 4 strictly disjoint natural-language
grammar families using clean invented entity names (zero pretrained semantic bias):
  - `grammar_A_forward`   (Train):  "{u} leads to {v}" | "{z} ends at positive" | "begin at {s}"
  - `grammar_B_causal`    (Train):  "from {u} move to {v}" | "halting on {z} yields plus" | "start node is {s}"
  - `grammar_D_unseen_fwd` (HELD-OUT forward unseen lexicon):
                                    "step {u} onto {v}" | "terminal {z} marks yes" | "entry point {s}"
  - `grammar_C_reversed`   (HELD-OUT REVERSED PASSIVE SYNTAX — entity order flipped!):
                                    "{v} follows from {u}" | "outcome true at {z}" | "trace origin {s}"

Zero shortcuts: balanced positive/negative mentions, shuffled sentence order,
unique random entity names per graph, and exact `oracle_forward == oracle_backward_reachability`!
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..v0_2.benchmark import (
    CleanGraphInput,
    LABEL_NEG,
    LABEL_POS,
    LABEL_UNKNOWN,
    VOCAB_SIZE,
    generate_abstention_case,
    generate_abstention_panel,
    generate_counterfactual_group,
    generate_panel,
)

# 48 clean pronounceable two-syllable invented entity names (zero real-world connotation!)
_ONSETS = ["ka", "ve", "ta", "mi", "ro", "lu", "ne", "so", "da", "fi", "ze", "po"]
_CODAS = ["ra", "lo", "ni", "tu"]
ENTITY_NAMES: tuple[str, ...] = tuple(f"{a}{b}" for a in _ONSETS for b in _CODAS)
assert len(ENTITY_NAMES) == VOCAB_SIZE

# Shared token vocabulary covering entity names + all 4 grammar lexicons + answer tokens
_SPECIAL_TOKENS = ["<PAD>", "<BOS>", "<EOS>", "negative", "positive", "unknown"]
_GRAMMAR_WORDS = [
    # Grammar A (train)
    "leads", "to", "ends", "at", "begin",
    # Grammar B (train)
    "from", "move", "halting", "on", "yields", "plus", "minus", "start", "node", "is",
    # Grammar D (held-out unseen forward words)
    "step", "onto", "terminal", "marks", "yes", "no", "entry", "point",
    # Grammar C (held-out reversed passive syntax)
    "follows", "outcome", "true", "false", "trace", "origin",
]

VOCAB_TOKENS: tuple[str, ...] = tuple(_SPECIAL_TOKENS + list(ENTITY_NAMES) + _GRAMMAR_WORDS)
TOKEN_TO_ID: dict[str, int] = {tok: i for i, tok in enumerate(VOCAB_TOKENS)}
ID_TO_TOKEN: dict[int, str] = {i: tok for i, tok in enumerate(VOCAB_TOKENS)}

PAD_ID = TOKEN_TO_ID["<PAD>"]
BOS_ID = TOKEN_TO_ID["<BOS>"]
EOS_ID = TOKEN_TO_ID["<EOS>"]
LABEL_WORDS = {LABEL_NEG: "negative", LABEL_POS: "positive", LABEL_UNKNOWN: "unknown"}

GRAMMAR_FAMILIES = (
    "grammar_A_forward",
    "grammar_B_causal",
    "grammar_D_unseen_fwd",
    "grammar_C_reversed",
)


@dataclass(frozen=True)
class NLGraphSample:
    grammar: str
    query_text: str
    sentences: tuple[str, ...]
    query_ids: tuple[int, ...]
    sentence_ids: tuple[tuple[int, ...], ...]
    gold_label: int
    gold_endpoint: int | None
    gold_freeform: str  # e.g. "positive miralo" or "unknown <EOS>"


def _encode_text(text: str) -> tuple[int, ...]:
    return tuple(TOKEN_TO_ID[w] for w in text.split())


def render_graph_to_nl(
    inp: CleanGraphInput,
    gold: dict[str, Any],
    grammar: str,
) -> NLGraphSample:
    """Deterministically render a leak-free `CleanGraphInput` into natural language under `grammar`."""
    sents: list[str] = []
    s_name = ENTITY_NAMES[inp.start_id]

    if grammar == "grammar_A_forward":
        q_txt = f"begin at {s_name}"
        for u, v, st, sgn in inp.records:
            un, vn = ENTITY_NAMES[u], ENTITY_NAMES[v]
            if st == 1:
                sents.append(f"{un} ends at {'positive' if sgn > 0 else 'negative'}")
            else:
                sents.append(f"{un} leads to {vn}")
    elif grammar == "grammar_B_causal":
        q_txt = f"start node is {s_name}"
        for u, v, st, sgn in inp.records:
            un, vn = ENTITY_NAMES[u], ENTITY_NAMES[v]
            if st == 1:
                sents.append(f"halting on {un} yields {'plus' if sgn > 0 else 'minus'}")
            else:
                sents.append(f"from {un} move to {vn}")
    elif grammar == "grammar_D_unseen_fwd":
        q_txt = f"entry point {s_name}"
        for u, v, st, sgn in inp.records:
            un, vn = ENTITY_NAMES[u], ENTITY_NAMES[v]
            if st == 1:
                sents.append(f"terminal {un} marks {'yes' if sgn > 0 else 'no'}")
            else:
                sents.append(f"step {un} onto {vn}")
    elif grammar == "grammar_C_reversed":
        q_txt = f"trace origin {s_name}"
        for u, v, st, sgn in inp.records:
            un, vn = ENTITY_NAMES[u], ENTITY_NAMES[v]
            if st == 1:
                sents.append(f"outcome {'true' if sgn > 0 else 'false'} at {un}")
            else:
                sents.append(f"{vn} follows from {un}")
    else:
        raise ValueError(f"Unknown grammar family: {grammar}")

    lbl = int(gold["label"])
    end_id = gold["endpoint"]
    if lbl == LABEL_UNKNOWN or end_id is None:
        free_str = "unknown"
    else:
        free_str = f"{LABEL_WORDS[lbl]} {ENTITY_NAMES[int(end_id)]}"

    return NLGraphSample(
        grammar=grammar,
        query_text=q_txt,
        sentences=tuple(sents),
        query_ids=_encode_text(q_txt),
        sentence_ids=tuple(_encode_text(s) for s in sents),
        gold_label=lbl,
        gold_endpoint=end_id,
        gold_freeform=free_str,
    )


def run_nl_surface_shortcuts(
    train_samples: list[NLGraphSample],
    eval_samples: list[NLGraphSample],
    *,
    flag_threshold: float = 0.55,
    seed: int = 202630,
) -> dict[str, Any]:
    """Audit bag-of-words, first/last polarity token, majority polarity, query-only, and length on NL text."""
    V = len(VOCAB_TOKENS)
    pos_words = {"positive", "plus", "yes", "true"}
    neg_words = {"negative", "minus", "no", "false"}
    rng = random.Random(seed)

    def _bow(samps: list[NLGraphSample]) -> np.ndarray:
        X = np.zeros((len(samps), V + 1), dtype=np.float64)
        for i, sp in enumerate(samps):
            for tid in sp.query_ids:
                X[i, tid] += 1.0
            for s in sp.sentence_ids:
                for tid in s:
                    X[i, tid] += 1.0
            X[i, -1] = 1.0
        return X

    def _qonly(samps: list[NLGraphSample]) -> np.ndarray:
        X = np.zeros((len(samps), V + 1), dtype=np.float64)
        for i, sp in enumerate(samps):
            for tid in sp.query_ids:
                X[i, tid] += 1.0
            X[i, -1] = 1.0
        return X

    def _lenf(samps: list[NLGraphSample]) -> np.ndarray:
        X = np.zeros((len(samps), 3), dtype=np.float64)
        for i, sp in enumerate(samps):
            X[i] = [float(len(sp.sentences)), float(sum(len(s) for s in sp.sentence_ids)), 1.0]
        return X

    y_tr = np.array([1.0 if s.gold_label == LABEL_POS else -1.0 for s in train_samples], dtype=np.float64)
    y_ev = np.array([1.0 if s.gold_label == LABEL_POS else -1.0 for s in eval_samples], dtype=np.float64)

    def _ridge(Xtr: np.ndarray, ytr: np.ndarray, Xev: np.ndarray, yev: np.ndarray) -> float:
        w = np.linalg.solve(Xtr.T @ Xtr + 10.0 * np.eye(Xtr.shape[1]), Xtr.T @ ytr)
        return float(np.mean(np.where((Xev @ w) >= 0.0, 1.0, -1.0) == yev))

    fm, lm, mp = [], [], []
    for sp, y in zip(eval_samples, y_ev):
        pols = []
        for s in sp.sentences:
            ws = set(s.split())
            if ws & pos_words:
                pols.append(1.0)
            elif ws & neg_words:
                pols.append(-1.0)
        fm.append((pols[0] if pols else 1.0) == y)
        lm.append((pols[-1] if pols else 1.0) == y)
        tot = sum(pols)
        mp.append(((1.0 if tot > 0 else (-1.0 if tot < 0 else (1.0 if rng.random() < 0.5 else -1.0)))) == y)

    X_bow_tr, X_bow_ev = _bow(train_samples), _bow(eval_samples)
    y_shuf = y_tr.copy()
    np.random.default_rng(seed).shuffle(y_shuf)
    scores = {
        "nl_first_mention": round(float(np.mean(fm)), 4),
        "nl_last_mention": round(float(np.mean(lm)), 4),
        "nl_majority_polarity": round(float(np.mean(mp)), 4),
        "nl_bag_of_words": round(_ridge(X_bow_tr, y_tr, X_bow_ev, y_ev), 4),
        "nl_query_only": round(_ridge(_qonly(train_samples), y_tr, _qonly(eval_samples), y_ev), 4),
        "nl_length_only": round(_ridge(_lenf(train_samples), y_tr, _lenf(eval_samples), y_ev), 4),
        "nl_shuffled_label": round(_ridge(X_bow_tr, y_shuf, X_bow_ev, y_ev), 4),
    }
    flagged = [k for k, v in scores.items() if v > flag_threshold]
    return {
        "n_eval": len(eval_samples),
        "scores": scores,
        "max_shortcut_acc": round(max(scores.values()), 4),
        "flagged": flagged,
        "all_shortcuts_clean": len(flagged) == 0,
    }
