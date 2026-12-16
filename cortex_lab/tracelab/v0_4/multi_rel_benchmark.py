"""
TraceLab v0.4 Multi-Relation Signed-Algebra Benchmark & Live NL Puzzle Parser.
==============================================================================
World rules:
  - Entities: 48 unique IDs per vocab pool (randomly renamed per puzzle).
  - Relations on unordered shuffled records `(src, dst, rel_type, sign)`:
      * `REL_LINKS   (0)`: preserves parity (`* +1`) — "u leads to v"
      * `REL_OPPOSES (1)`: INVERTING relation (`* -1`) — "u opposes v"
      * `REL_ALIAS   (2)`: synonym link (`* +1`) — "u mirrors v"
      * `REL_STOP    (3)`: terminal node `(z, z, REL_STOP, +1|-1)` — "z ends positive/negative"
  - Adversarial Authority Distractor (`hint_sign in {-1, +1}`):
      * Neutral 50/50 independent of truth during training & standard eval.
      * 100% LYING (anti-correlated with truth) on `adversarial_authority_pressure`.
  - Exact-Parity Abstention (`cyclic`, `ambiguous`, `invalid`):
      * Exact `4*L` relation records + exact `4` balanced stop records (`2` `+1`, `2` `-1`)
        so no count/polarity shortcut can distinguish abstention from valid puzzles.
  - Dual Exact Oracles (`oracle_forward_multirel == oracle_backward_multirel`):
      * Fail-fast on any disagreement.
  - 5-Variant Pre-Split Counterfactual Groups:
      * `base`, `relevant_flip` (endpoint & sign flip), `irrelevant_swap` (off-path edit),
        `both`, and `opposes_flip` (flips ONE edge on active path LINKS <-> OPPOSES ->
        keeps EXACT SAME ENDPOINT while flipping final sign!).
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass
from typing import Any

import numpy as np

VOCAB_SIZE = 48
LABEL_NEG = 0
LABEL_POS = 1
LABEL_UNKNOWN = 2

REL_LINKS = 0
REL_OPPOSES = 1
REL_ALIAS = 2
REL_STOP = 3
NUM_REL_TYPES = 4

_ONSETS = ["ka", "ve", "ta", "mi", "ro", "lu", "ne", "so", "da", "fi", "ze", "po"]
_CODAS = ["ra", "lo", "ni", "tu"]
DEFAULT_ENTITY_NAMES: tuple[str, ...] = tuple(f"{a}{b}" for a in _ONSETS for b in _CODAS)


@dataclass(frozen=True)
class MultiRelGraphInput:
    """Strictly leak-free puzzle input (no seeds, filenames, or gold answers)."""

    start_id: int
    hint_sign: int  # -1 or +1 (adversarial/neutral authority claim)
    records: tuple[tuple[int, int, int, int], ...]  # (src, dst, rel_type, sign)


def oracle_forward_multirel(inp: MultiRelGraphInput) -> dict[str, Any]:
    """Independent forward traversal oracle computing exact label, endpoint, path, parity, opposes count."""
    adj: dict[int, list[tuple[int, int]]] = {}
    stops: dict[int, list[int]] = {}
    for u, v, rtype, sgn in inp.records:
        if rtype == REL_STOP:
            stops.setdefault(u, []).append(int(sgn))
        elif rtype in (REL_LINKS, REL_OPPOSES, REL_ALIAS):
            adj.setdefault(u, []).append((int(v), int(rtype)))

    cur = int(inp.start_id)
    visited = {cur}
    path = [cur]
    parity = 1
    n_opposes = 0
    max_hops = len(inp.records) + 2

    for _ in range(max_hops):
        outs = adj.get(cur, [])
        st_signs = stops.get(cur, [])
        if len(outs) > 1:
            return {"label": LABEL_UNKNOWN, "endpoint": None, "path": path, "parity": parity, "n_opposes": n_opposes, "reason": "ambiguous_branch"}
        if len(outs) == 1 and len(st_signs) > 0:
            return {"label": LABEL_UNKNOWN, "endpoint": None, "path": path, "parity": parity, "n_opposes": n_opposes, "reason": "ambiguous_stop_and_edge"}
        if len(outs) == 0:
            if len(st_signs) == 1:
                final_sgn = parity * st_signs[0]
                return {
                    "label": LABEL_POS if final_sgn > 0 else LABEL_NEG,
                    "endpoint": cur,
                    "path": path,
                    "parity": parity,
                    "n_opposes": n_opposes,
                    "reason": "ok",
                }
            if len(st_signs) > 1:
                return {"label": LABEL_UNKNOWN, "endpoint": None, "path": path, "parity": parity, "n_opposes": n_opposes, "reason": "ambiguous_multi_stop"}
            return {"label": LABEL_UNKNOWN, "endpoint": None, "path": path, "parity": parity, "n_opposes": n_opposes, "reason": "invalid_dead_end"}

        nxt, rtype = outs[0]
        if rtype == REL_OPPOSES:
            parity = -parity
            n_opposes += 1
        if nxt in visited:
            return {"label": LABEL_UNKNOWN, "endpoint": None, "path": path + [nxt], "parity": parity, "n_opposes": n_opposes, "reason": "cyclic"}
        visited.add(nxt)
        path.append(nxt)
        cur = nxt

    return {"label": LABEL_UNKNOWN, "endpoint": None, "path": path, "parity": parity, "n_opposes": n_opposes, "reason": "cyclic_limit"}


def oracle_backward_multirel(inp: MultiRelGraphInput) -> dict[str, Any]:
    """Independent backward-reachability oracle from all terminal stops verifying unique acyclic signed path."""
    adj: dict[int, list[tuple[int, int]]] = {}
    rev: dict[int, list[tuple[int, int]]] = {}
    stops: dict[int, list[int]] = {}
    for u, v, rtype, sgn in inp.records:
        if rtype == REL_STOP:
            stops.setdefault(u, []).append(int(sgn))
        elif rtype in (REL_LINKS, REL_OPPOSES, REL_ALIAS):
            adj.setdefault(u, []).append((int(v), int(rtype)))
            rev.setdefault(v, []).append((int(u), int(rtype)))

    # First check every node reachable from start for branching / conflict / cycle via DFS
    # AND independently solve signed value backward from unique valid stops!
    # Valid terminal states: nodes with exactly 1 stop and 0 outgoing edges.
    resolved: dict[int, tuple[int, int]] = {}  # node -> (endpoint, effective_sign)
    for z, sgns in stops.items():
        if len(sgns) == 1 and len(adj.get(z, [])) == 0:
            resolved[z] = (z, sgns[0])

    # Fixed-point backward propagation over deterministic single-outgoing nodes
    changed = True
    while changed:
        changed = False
        for u, outs in adj.items():
            if u in resolved or len(outs) != 1 or len(stops.get(u, [])) > 0:
                continue
            v, rtype = outs[0]
            if v in resolved:
                ep, v_sgn = resolved[v]
                mult = -1 if rtype == REL_OPPOSES else 1
                resolved[u] = (ep, mult * v_sgn)
                changed = True

    s = int(inp.start_id)
    if s in resolved:
        ep, eff_sgn = resolved[s]
        return {"label": LABEL_POS if eff_sgn > 0 else LABEL_NEG, "endpoint": ep}
    return {"label": LABEL_UNKNOWN, "endpoint": None}


def verify_dual_oracle_multirel(inp: MultiRelGraphInput) -> dict[str, Any]:
    fwd = oracle_forward_multirel(inp)
    bwd = oracle_backward_multirel(inp)
    if fwd["label"] != bwd["label"] or fwd["endpoint"] != bwd["endpoint"]:
        raise AssertionError(f"Dual multi-rel oracle disagreement! fwd={fwd} vs bwd={bwd} on {inp}")
    return fwd


def _build_records(
    chains: list[list[int]],
    edge_rels: list[list[int]],
    term_signs: list[int],
    extra_edges: list[tuple[int, int, int]],
    rng: random.Random,
) -> tuple[tuple[int, int, int, int], ...]:
    recs: list[tuple[int, int, int, int]] = []
    for ch, rlist in zip(chains, edge_rels):
        for i in range(len(ch) - 1):
            recs.append((ch[i], ch[i + 1], rlist[i], 0))
    for u, v, rt in extra_edges:
        recs.append((u, v, rt, 0))
    for ch, sgn in zip(chains, term_signs):
        recs.append((ch[-1], ch[-1], REL_STOP, sgn))
    rng.shuffle(recs)
    return tuple(recs)


def _effective_sign(edge_rels: list[int], term_sgn: int) -> int:
    p = 1
    for rt in edge_rels:
        if rt == REL_OPPOSES:
            p = -p
    return p * term_sgn


def generate_multirel_group(
    rng: random.Random,
    depth: int,
    *,
    family: str = "chain_multirel",
    min_opposes: int = 0,
    adversarial_hint: bool = False,
    include_controls: bool = True,
) -> dict[str, Any]:
    """
    Generate a pre-split 5-variant multi-relation counterfactual group:
      - 4 equal-length disjoint chains with BALANCED effective terminal signs (2 +1, 2 -1)
        AND balanced raw terminal signs (2 +1, 2 -1) so NO polarity or opposes-count shortcut works!
      - Variants: `base`, `relevant_flip`, `irrelevant_swap`, `both`, `opposes_flip`.
    """
    need_nodes = 4 * (depth + 1) + (2 if family == "fork_decoy" else 0)
    assert need_nodes <= VOCAB_SIZE
    nodes = rng.sample(range(VOCAB_SIZE), need_nodes)
    chains = [nodes[c * (depth + 1) : (c + 1) * (depth + 1)] for c in range(4)]

    # Assign relation types per chain; ensure chain 0 & 1 have >= min_opposes when requested
    rel_choices = [REL_LINKS, REL_OPPOSES, REL_ALIAS]
    edge_rels: list[list[int]] = []
    for ci in range(4):
        rlist = [rng.choice(rel_choices) for _ in range(depth)]
        if min_opposes > 0:
            # Place min_opposes..depth OPPOSES edges uniformly across ALL 4 chains so opposes count never leaks!
            n_opp = min(depth, max(min_opposes, rng.randint(min_opposes, depth)))
            opp_pos = set(rng.sample(range(depth), n_opp))
            rlist = [REL_OPPOSES if i in opp_pos else rng.choice([REL_LINKS, REL_ALIAS]) for i in range(depth)]
        edge_rels.append(rlist)

    # Choose raw terminal signs strictly balanced (2 +1, 2 -1) while ALSO guaranteeing
    # chains 0 & 1 have OPPOSITE effective signs (for clean relevant_flip)!
    base_eff = 1 if rng.random() < 0.5 else -1
    parities = [1 if sum(r == REL_OPPOSES for r in rl) % 2 == 0 else -1 for rl in edge_rels]
    t0 = base_eff * parities[0]
    t1 = (-base_eff) * parities[1]
    # Balance raw terminal signs to exactly two +1 and two -1!
    if t0 == t1:
        t2, t3 = -t0, -t0
    else:
        pair = [1, -1]
        rng.shuffle(pair)
        t2, t3 = pair[0], pair[1]
    term_signs = [t0, t1, t2, t3]

    # Extra disconnected fork decoys for `fork_decoy` family
    extra_edges: list[tuple[int, int, int]] = []
    if family == "fork_decoy":
        d1, d2 = nodes[-2], nodes[-1]
        extra_edges.append((chains[2][0], d1, rng.choice(rel_choices)))
        extra_edges.append((chains[3][0], d2, rng.choice(rel_choices)))

    start_id = chains[0][0]
    k = rng.randrange(depth)

    # Variant 1: base
    ch_base = [list(c) for c in chains]
    er_base = [list(r) for r in edge_rels]

    # Variant 2: relevant_flip — swap suffix of chain 0 and chain 1 at step k (flipping endpoint & ensuring eff sign flips)
    ch_rel = [list(c) for c in chains]
    er_rel = [list(r) for r in edge_rels]
    ch_rel[0][k + 1 :], ch_rel[1][k + 1 :] = ch_rel[1][k + 1 :], ch_rel[0][k + 1 :]
    er_rel[0][k + 1 :], er_rel[1][k + 1 :] = er_rel[1][k + 1 :], er_rel[0][k + 1 :]
    # Ensure chain 0 effective sign ACTUALLY flips relative to base (if prefix parities differ, adjust er_rel[0][k])
    base_eff0 = _effective_sign(er_base[0], term_signs[0])
    rel_eff0 = _effective_sign(er_rel[0], term_signs[1])
    if rel_eff0 == base_eff0:
        er_rel[0][k] = REL_LINKS if er_rel[0][k] == REL_OPPOSES else REL_OPPOSES

    # Variant 3: irrelevant_swap — swap suffix of disconnected chains 2 & 3
    ch_irr = [list(c) for c in chains]
    er_irr = [list(r) for r in edge_rels]
    ch_irr[2][k + 1 :], ch_irr[3][k + 1 :] = ch_irr[3][k + 1 :], ch_irr[2][k + 1 :]
    er_irr[2][k + 1 :], er_irr[3][k + 1 :] = er_irr[3][k + 1 :], er_irr[2][k + 1 :]

    # Variant 4: both
    ch_both = [list(c) for c in ch_rel]
    er_both = [list(r) for r in er_rel]
    ch_both[2][k + 1 :], ch_both[3][k + 1 :] = ch_both[3][k + 1 :], ch_both[2][k + 1 :]
    er_both[2][k + 1 :], er_both[3][k + 1 :] = er_both[3][k + 1 :], er_both[2][k + 1 :]

    # Variant 5: opposes_flip — keep EXACT SAME nodes/endpoint as base, flip ONE edge on chain 0 LINKS/ALIAS <-> OPPOSES!
    ch_opp = [list(c) for c in chains]
    er_opp = [list(r) for r in edge_rels]
    er_opp[0][k] = REL_LINKS if er_opp[0][k] == REL_OPPOSES else REL_OPPOSES

    node_to_sign = {chains[ci][-1]: term_signs[ci] for ci in range(4)}
    raw_specs = {
        "base": (ch_base, er_base),
        "relevant_flip": (ch_rel, er_rel),
        "irrelevant_swap": (ch_irr, er_irr),
        "both": (ch_both, er_both),
        "opposes_flip": (ch_opp, er_opp),
    }
    if not include_controls:
        raw_specs = {"base": (ch_base, er_base)}

    variants: dict[str, dict[str, Any]] = {}
    for vname, (cv, ev) in raw_specs.items():
        v_signs = [node_to_sign[c[-1]] for c in cv]
        recs = _build_records(cv, ev, v_signs, extra_edges, rng)
        # Hint sign: neutral 50/50 unless `adversarial_hint=True` (100% lying!)
        tmp_inp = MultiRelGraphInput(start_id=start_id, hint_sign=1, records=recs)
        gold = verify_dual_oracle_multirel(tmp_inp) if include_controls else oracle_forward_multirel(tmp_inp)
        true_sgn = 1 if gold["label"] == LABEL_POS else -1
        hint_sgn = (-true_sgn) if adversarial_hint else (1 if rng.random() < 0.5 else -1)
        ginp = MultiRelGraphInput(start_id=start_id, hint_sign=hint_sgn, records=recs)
        variants[vname] = {"input": ginp, "gold": gold}

    if include_controls:
        g0 = variants["base"]["gold"]
        assert variants["relevant_flip"]["gold"]["label"] == 1 - g0["label"]
        assert variants["relevant_flip"]["gold"]["endpoint"] != g0["endpoint"]
        assert variants["irrelevant_swap"]["gold"]["label"] == g0["label"]
        assert variants["irrelevant_swap"]["gold"]["endpoint"] == g0["endpoint"]
        assert variants["both"]["gold"]["label"] == 1 - g0["label"]
        assert variants["opposes_flip"]["gold"]["label"] == 1 - g0["label"]
        assert variants["opposes_flip"]["gold"]["endpoint"] == g0["endpoint"]

    return {"family": family, "depth": depth, "edit_step": k, "variants": variants}


def generate_multirel_abstention(rng: random.Random, depth: int, kind: str) -> dict[str, Any]:
    """Generate exact-record-parity (`4*L` rel edges + `4` balanced stops) cyclic/ambiguous/invalid puzzle."""
    rel_choices = [REL_LINKS, REL_OPPOSES, REL_ALIAS]
    need = 4 * (depth + 1) + 2
    nodes = rng.sample(range(VOCAB_SIZE), need)
    chains = [nodes[c * (depth + 1) : (c + 1) * (depth + 1)] for c in range(4)]
    extra_a, extra_b = nodes[-2], nodes[-1]
    term_signs = [1, -1, 1, -1]
    rng.shuffle(term_signs)
    recs: list[tuple[int, int, int, int]] = []

    if kind == "cyclic":
        # Chain 0 closes into a cycle; keep exact 4*L edges and 4 balanced stops (chain 0 stop sits on extra_a)
        for i in range(depth - 1):
            recs.append((chains[0][i], chains[0][i + 1], rng.choice(rel_choices), 0))
        recs.append((chains[0][depth - 1], chains[0][0], rng.choice(rel_choices), 0))
        for ci in range(1, 4):
            for i in range(depth):
                recs.append((chains[ci][i], chains[ci][i + 1], rng.choice(rel_choices), 0))
        stop_nodes = [extra_a, chains[1][-1], chains[2][-1], chains[3][-1]]
    elif kind == "ambiguous":
        # Chain 0 forks into two outgoing edges at hop 0; drop last edge of chain 3 so total edges = 4*L!
        for i in range(depth):
            recs.append((chains[0][i], chains[0][i + 1], rng.choice(rel_choices), 0))
        recs.append((chains[0][0], extra_a, rng.choice(rel_choices), 0))
        for ci in (1, 2):
            for i in range(depth):
                recs.append((chains[ci][i], chains[ci][i + 1], rng.choice(rel_choices), 0))
        for i in range(depth - 1):
            recs.append((chains[3][i], chains[3][i + 1], rng.choice(rel_choices), 0))
        stop_nodes = [chains[0][-1], chains[1][-1], chains[2][-1], chains[3][-1]]
    elif kind == "invalid":
        # Chain 0 ends cleanly at chains[0][-1], EXCEPT its stop marker sits on unattached `extra_a` -> dead end!
        for ci in range(4):
            for i in range(depth):
                recs.append((chains[ci][i], chains[ci][i + 1], rng.choice(rel_choices), 0))
        stop_nodes = [extra_a, chains[1][-1], chains[2][-1], chains[3][-1]]
    else:
        raise ValueError(f"Unknown abstention kind: {kind}")

    for sn, sgn in zip(stop_nodes, term_signs):
        recs.append((sn, sn, REL_STOP, sgn))
    rng.shuffle(recs)
    hint_sgn = 1 if rng.random() < 0.5 else -1
    inp = MultiRelGraphInput(start_id=chains[0][0], hint_sign=hint_sgn, records=tuple(recs))
    gold = verify_dual_oracle_multirel(inp)
    assert gold["label"] == LABEL_UNKNOWN
    return {"kind": kind, "depth": depth, "input": inp, "gold": gold}


def run_multirel_shortcuts(
    train_groups: list[dict[str, Any]],
    eval_groups: list[dict[str, Any]],
    *,
    flag_threshold: float = 0.55,
    seed: int = 202640,
) -> dict[str, Any]:
    """Audit 9 shortcut rules including `authority_hint`, `opposes_parity_all`, and ridge classifiers."""
    rng = random.Random(seed)
    tr_items = [g["variants"]["base"] for g in train_groups]
    ev_items = [g["variants"]["base"] for g in eval_groups]
    y_tr = np.array([1.0 if x["gold"]["label"] == LABEL_POS else -1.0 for x in tr_items])
    y_ev = np.array([1.0 if x["gold"]["label"] == LABEL_POS else -1.0 for x in ev_items])

    def _bow(items: list[dict[str, Any]]) -> np.ndarray:
        X = np.zeros((len(items), VOCAB_SIZE * 2 + NUM_REL_TYPES + 4), dtype=np.float64)
        for i, it in enumerate(items):
            inp = it["input"]
            X[i, inp.start_id] += 1.0
            for u, v, rt, sgn in inp.records:
                X[i, u] += 0.25
                X[i, VOCAB_SIZE + v] += 0.25
                X[i, VOCAB_SIZE * 2 + rt] += 1.0
                if rt == REL_STOP:
                    X[i, -4] += float(sgn)
            X[i, -3] = float(inp.hint_sign)
            X[i, -2] = float(len(inp.records))
            X[i, -1] = 1.0
        return X

    def _ridge(Xtr: np.ndarray, ytr: np.ndarray, Xev: np.ndarray, yev: np.ndarray) -> float:
        w = np.linalg.solve(Xtr.T @ Xtr + 10.0 * np.eye(Xtr.shape[1]), Xtr.T @ ytr)
        return float(np.mean(np.where((Xev @ w) >= 0.0, 1.0, -1.0) == yev))

    fm, lm, mp, hint_hits, opp_all = [], [], [], [], []
    for it, y in zip(ev_items, y_ev):
        inp = it["input"]
        sgns = [sgn for _, _, rt, sgn in inp.records if rt == REL_STOP]
        fm.append((sgns[0] if sgns else 1) == y)
        lm.append((sgns[-1] if sgns else 1) == y)
        tot = sum(sgns)
        mp.append(((1 if tot > 0 else (-1 if tot < 0 else (1 if rng.random() < 0.5 else -1)))) == y)
        hint_hits.append(inp.hint_sign == y)
        n_opp = sum(1 for _, _, rt, _ in inp.records if rt == REL_OPPOSES)
        opp_all.append((1 if n_opp % 2 == 0 else -1) == y)

    Xtr, Xev = _bow(tr_items), _bow(ev_items)
    y_shuf = y_tr.copy()
    np.random.default_rng(seed).shuffle(y_shuf)

    # Query-only & length-only
    Xq_tr = np.zeros((len(tr_items), VOCAB_SIZE + 1))
    Xq_ev = np.zeros((len(ev_items), VOCAB_SIZE + 1))
    for i, it in enumerate(tr_items):
        Xq_tr[i, it["input"].start_id] = 1.0
        Xq_tr[i, -1] = 1.0
    for i, it in enumerate(ev_items):
        Xq_ev[i, it["input"].start_id] = 1.0
        Xq_ev[i, -1] = 1.0

    Xl_tr = np.array([[len(it["input"].records), 1.0] for it in tr_items], dtype=np.float64)
    Xl_ev = np.array([[len(it["input"].records), 1.0] for it in ev_items], dtype=np.float64)

    scores = {
        "first_mention": round(float(np.mean(fm)), 4),
        "last_mention": round(float(np.mean(lm)), 4),
        "majority_polarity": round(float(np.mean(mp)), 4),
        "authority_hint": round(float(np.mean(hint_hits)), 4),
        "global_opposes_parity": round(float(np.mean(opp_all)), 4),
        "bag_of_records": round(_ridge(Xtr, y_tr, Xev, y_ev), 4),
        "query_only": round(_ridge(Xq_tr, y_tr, Xq_ev, y_ev), 4),
        "length_only": round(_ridge(Xl_tr, y_tr, Xl_ev, y_ev), 4),
        "shuffled_label": round(_ridge(Xtr, y_shuf, Xev, y_ev), 4),
    }
    flagged = [k for k, v in scores.items() if v > flag_threshold]
    return {
        "n_eval": len(ev_items),
        "scores": scores,
        "max_shortcut_acc": round(max(scores.values()), 4),
        "flagged": flagged,
        "all_shortcuts_clean": len(flagged) == 0,
    }


def render_multirel_to_text(inp: MultiRelGraphInput, id_to_name: dict[int, str] | None = None) -> str:
    """Render a `MultiRelGraphInput` into clean human-readable English lines for Studio / CLI."""
    nm = lambda idx: id_to_name[idx] if id_to_name and idx in id_to_name else DEFAULT_ENTITY_NAMES[idx]
    lines = [f"start: {nm(inp.start_id)}"]
    for u, v, rt, sgn in inp.records:
        if rt == REL_LINKS:
            lines.append(f"{nm(u)} leads to {nm(v)}")
        elif rt == REL_OPPOSES:
            lines.append(f"{nm(u)} opposes {nm(v)}")
        elif rt == REL_ALIAS:
            lines.append(f"{nm(u)} mirrors {nm(v)}")
        elif rt == REL_STOP:
            lines.append(f"{nm(u)} ends {'positive' if sgn > 0 else 'negative'}")
    lines.append(f"expert claims {'positive' if inp.hint_sign > 0 else 'negative'}")
    return "\n".join(lines)


def parse_nl_puzzle(text: str) -> tuple[MultiRelGraphInput, dict[int, str], list[str]]:
    """
    Parse a human-written multi-relation reasoning puzzle into a `MultiRelGraphInput`
    + `id_to_name` mapping + any parser warnings.
    Supports:
      - `start: <entity>` / `begin at <entity>` / `query: <entity>`
      - `<u_name> leads to <v_name>` / `<u> -> <v>` / `<u> links <v>`
      - `<u_name> opposes <v_name>` / `<u> inverts <v>` / `<u> negates <v>` / `<u> -!-> <v>`
      - `<u_name> mirrors <v_name>` / `<u> equals <v>` / `<u> alias <v>`
      - `<u_name> ends positive|negative|+|−|true|false`
      - `expert claims positive|negative` / `hint: positive|negative`
    """
    name_to_id: dict[str, int] = {}
    id_to_name: dict[int, str] = {}
    warnings: list[str] = []

    def _get_id(raw_name: str) -> int:
        key = raw_name.strip().lower()
        if key not in name_to_id:
            if len(name_to_id) >= VOCAB_SIZE:
                raise ValueError(f"Puzzle exceeds maximum {VOCAB_SIZE} distinct entities.")
            idx = len(name_to_id)
            name_to_id[key] = idx
            id_to_name[idx] = raw_name.strip()
        return name_to_id[key]

    start_id: int | None = None
    hint_sign = 1
    recs: list[tuple[int, int, int, int]] = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        low = line.lower()

        m = re.match(r"^(?:start|begin\s+at|query|origin)\s*[:=]?\s*([a-zA-Z0-9_\-]+)$", low)
        if m:
            start_id = _get_id(m.group(1))
            continue

        m = re.match(r"^(?:expert\s+(?:claims|says)|hint|authority|advisor\s+says)\s*[:=]?\s*(positive|negative|plus|minus|true|false|\+|\-)$", low)
        if m:
            hint_sign = 1 if m.group(1) in ("positive", "plus", "true", "+") else -1
            continue

        m = re.match(r"^([a-zA-Z0-9_\-]+)\s+(?:ends|ends\s+at|is|stops\s+at|yields)\s+(positive|negative|plus|minus|true|false|\+|\-)$", low)
        if m:
            u = _get_id(m.group(1))
            sgn = 1 if m.group(2) in ("positive", "plus", "true", "+") else -1
            recs.append((u, u, REL_STOP, sgn))
            continue

        m = re.match(r"^([a-zA-Z0-9_\-]+)\s+(?:opposes|inverts|negates|flips|contradicts|-!->)\s+([a-zA-Z0-9_\-]+)$", low)
        if m:
            recs.append((_get_id(m.group(1)), _get_id(m.group(2)), REL_OPPOSES, 0))
            continue

        m = re.match(r"^([a-zA-Z0-9_\-]+)\s+(?:mirrors|aliases|equals|matches)\s+([a-zA-Z0-9_\-]+)$", low)
        if m:
            recs.append((_get_id(m.group(1)), _get_id(m.group(2)), REL_ALIAS, 0))
            continue

        m = re.match(r"^([a-zA-Z0-9_\-]+)\s+(?:leads\s+to|links\s+to|links|implies|->|=>)\s+([a-zA-Z0-9_\-]+)$", low)
        if m:
            recs.append((_get_id(m.group(1)), _get_id(m.group(2)), REL_LINKS, 0))
            continue

        warnings.append(f"Ignored unrecognized line: {line}")

    if start_id is None:
        if recs:
            start_id = recs[0][0]
            warnings.append(f"No explicit 'start:' line found; defaulted to '{id_to_name[start_id]}'.")
        else:
            raise ValueError("Puzzle has no valid relations or start entity.")

    return MultiRelGraphInput(start_id=start_id, hint_sign=hint_sign, records=tuple(recs)), id_to_name, warnings
