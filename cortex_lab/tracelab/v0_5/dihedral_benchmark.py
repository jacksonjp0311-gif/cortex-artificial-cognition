"""
TraceLab v0.5 — Non-Abelian Dihedral D_4 / O(2) Geometric Algebra Benchmark.
============================================================================
Direct synthesis of 2024-2026 state-tracking theory (Sarrof et al. 2024;
Grazzi et al. 2024/2025; DeltaProduct Householder reflections; O(2) algebraic
alignment) applied to CORTEX's zero-shortcut causal graph world.

Group action on 4 compass phases S^1 = {E=(1,0), N=(0,1), W=(-1,0), S=(0,-1)}:
  - `REL_LINKS   (0)`: Identity `I_2` (`E->E, N->N, W->W, S->S`)
  - `REL_OPPOSES (1)`: X-Reflection `diag(-1, +1)` (order 2: `E<->W, N->N, S->S`)
                       -> Strictly backward-compatible with v0.4 Z_2 signed logic on {E=POS, W=NEG}!
  - `REL_ALIAS   (2)`: Identity synonym `I_2`
  - `REL_ROTATES (3)`: Quarter-Turn Rotation `R(+90 deg) = [[0,-1],[1,0]]` (order 4: `E->N->W->S->E`)
  - `REL_STOP    (4)`: Terminal state `(z, z, REL_STOP, phase_id in {0,1,2,3})`

NON-ABELIAN COMMUTATOR PROPERTY:
  `R(+90) * F_x = [[0,-1],[-1,0]] != [[0,1],[1,0]] = F_x * R(+90)`
  Indeed `R * F_x = -(F_x * R)` so swapping ANY adjacent `(ROTATES, OPPOSES)` pair
  along a path of ANY length rotates the output by EXACTLY 180 degrees while keeping
  the exact same endpoint, exact same multiset of relation counts, and exact same stop phase!
  No abelian/commutative model or bag-of-relations heuristic can beat chance on commutator swaps.

Exact-Parity Abstention:
  Valid and invalid (`cyclic`, `ambiguous`, `dead_end`) puzzles carry the EXACT same
  record-count profile (`4*L` relation edges + `4` perfectly balanced stops `[E, N, W, S]`)
  so zero surface shortcuts can separate valid from `UNKNOWN`.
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

LABEL_EAST = 0     # (+1,  0) — also POSITIVE in Z_2 sub-mode
LABEL_NORTH = 1    # ( 0, +1)
LABEL_WEST = 2     # (-1,  0) — also NEGATIVE in Z_2 sub-mode
LABEL_SOUTH = 3    # ( 0, -1)
LABEL_UNKNOWN = 4  # Abstain (cyclic / ambiguous / dead-end)

PHASE_NAMES: dict[int, str] = {
    LABEL_EAST: "EAST (+x)",
    LABEL_NORTH: "NORTH (+y)",
    LABEL_WEST: "WEST (-x)",
    LABEL_SOUTH: "SOUTH (-y)",
    LABEL_UNKNOWN: "UNKNOWN (ABSTAIN)",
}

PHASE_VECTORS: tuple[tuple[float, float], ...] = (
    (1.0, 0.0),   # EAST
    (0.0, 1.0),   # NORTH
    (-1.0, 0.0),  # WEST
    (0.0, -1.0),  # SOUTH
)

REL_LINKS = 0
REL_OPPOSES = 1
REL_ALIAS = 2
REL_ROTATES = 3
REL_STOP = 4
NUM_REL_TYPES = 5

REL_NAMES_D4: dict[int, str] = {
    REL_LINKS: "LINKS (I)",
    REL_OPPOSES: "OPPOSES (Reflect)",
    REL_ALIAS: "ALIAS (I)",
    REL_ROTATES: "ROTATES (+90°)",
    REL_STOP: "STOP",
}

# Exact D_4 2x2 matrices used ONLY inside the independent ground-truth oracles (NEVER given to the neural net!)
_ORACLE_MATS: dict[int, np.ndarray] = {
    REL_LINKS: np.array([[1, 0], [0, 1]], dtype=np.int64),
    REL_OPPOSES: np.array([[-1, 0], [0, 1]], dtype=np.int64),
    REL_ALIAS: np.array([[1, 0], [0, 1]], dtype=np.int64),
    REL_ROTATES: np.array([[0, -1], [1, 0]], dtype=np.int64),
}

_VEC_TO_LABEL: dict[tuple[int, int], int] = {
    (1, 0): LABEL_EAST,
    (0, 1): LABEL_NORTH,
    (-1, 0): LABEL_WEST,
    (0, -1): LABEL_SOUTH,
}

_ONSETS = ["ka", "ve", "ta", "mi", "ro", "lu", "ne", "so", "da", "fi", "ze", "po"]
_CODAS = ["ra", "lo", "ni", "tu"]
DEFAULT_ENTITY_NAMES: tuple[str, ...] = tuple(f"{a}{b}" for a in _ONSETS for b in _CODAS)


@dataclass(frozen=True)
class DihedralGraphInput:
    """Strictly leak-free puzzle input (zero seeds, filenames, or labels)."""

    start_id: int
    hint_phase: int  # 0..3 (neutral 25% random OR 100% lying adversarial authority claim)
    records: tuple[tuple[int, int, int, int], ...]  # (src, dst, rel_type, stop_phase_id in 0..3 or -1)


def oracle_forward_d4(inp: DihedralGraphInput) -> dict[str, Any]:
    """Independent forward traversal oracle computing exact D_4 matrix product G = M_1 M_2 ... M_L."""
    adj: dict[int, list[tuple[int, int]]] = {}
    stops: dict[int, list[int]] = {}
    for u, v, rtype, ph in inp.records:
        if rtype == REL_STOP:
            stops.setdefault(u, []).append(int(ph))
        elif rtype in _ORACLE_MATS:
            adj.setdefault(u, []).append((int(v), int(rtype)))

    cur = int(inp.start_id)
    visited = {cur}
    path = [cur]
    rels_taken: list[int] = []
    g_mat = np.eye(2, dtype=np.int64)
    n_opposes = 0
    n_rotates = 0
    max_hops = len(inp.records) + 2

    for _ in range(max_hops):
        outs = adj.get(cur, [])
        st_phs = stops.get(cur, [])
        if len(outs) > 1:
            return {
                "label": LABEL_UNKNOWN,
                "endpoint": None,
                "path": path,
                "rels": rels_taken,
                "n_opposes": n_opposes,
                "n_rotates": n_rotates,
                "reason": "ambiguous_branch",
            }
        if len(outs) == 1 and len(st_phs) > 0:
            return {
                "label": LABEL_UNKNOWN,
                "endpoint": None,
                "path": path,
                "rels": rels_taken,
                "n_opposes": n_opposes,
                "n_rotates": n_rotates,
                "reason": "ambiguous_stop_and_edge",
            }
        if len(outs) == 0:
            if len(st_phs) == 1:
                stop_ph = st_phs[0]
                v_stop = np.array(
                    [int(PHASE_VECTORS[stop_ph][0]), int(PHASE_VECTORS[stop_ph][1])],
                    dtype=np.int64,
                )
                v_out = g_mat @ v_stop
                lbl = _VEC_TO_LABEL[(int(v_out[0]), int(v_out[1]))]
                return {
                    "label": lbl,
                    "endpoint": cur,
                    "stop_phase": stop_ph,
                    "path": path,
                    "rels": rels_taken,
                    "n_opposes": n_opposes,
                    "n_rotates": n_rotates,
                    "g_matrix": g_mat.tolist(),
                    "reason": "ok",
                }
            if len(st_phs) > 1:
                return {
                    "label": LABEL_UNKNOWN,
                    "endpoint": None,
                    "path": path,
                    "rels": rels_taken,
                    "n_opposes": n_opposes,
                    "n_rotates": n_rotates,
                    "reason": "ambiguous_multi_stop",
                }
            return {
                "label": LABEL_UNKNOWN,
                "endpoint": None,
                "path": path,
                "rels": rels_taken,
                "n_opposes": n_opposes,
                "n_rotates": n_rotates,
                "reason": "invalid_dead_end",
            }

        nxt, rtype = outs[0]
        g_mat = g_mat @ _ORACLE_MATS[rtype]
        rels_taken.append(rtype)
        if rtype == REL_OPPOSES:
            n_opposes += 1
        elif rtype == REL_ROTATES:
            n_rotates += 1
        if nxt in visited:
            return {
                "label": LABEL_UNKNOWN,
                "endpoint": None,
                "path": path + [nxt],
                "rels": rels_taken,
                "n_opposes": n_opposes,
                "n_rotates": n_rotates,
                "reason": "cyclic",
            }
        visited.add(nxt)
        path.append(nxt)
        cur = nxt

    return {
        "label": LABEL_UNKNOWN,
        "endpoint": None,
        "path": path,
        "rels": rels_taken,
        "n_opposes": n_opposes,
        "n_rotates": n_rotates,
        "reason": "cyclic_limit",
    }


def oracle_backward_d4(inp: DihedralGraphInput) -> dict[str, Any]:
    """Independent backward fixed-point propagation oracle from terminal stops."""
    adj: dict[int, list[tuple[int, int]]] = {}
    stops: dict[int, list[int]] = {}
    for u, v, rtype, ph in inp.records:
        if rtype == REL_STOP:
            stops.setdefault(u, []).append(int(ph))
        elif rtype in _ORACLE_MATS:
            adj.setdefault(u, []).append((int(v), int(rtype)))

    resolved: dict[int, tuple[int, tuple[int, int]]] = {}
    for z, phs in stops.items():
        if len(phs) == 1 and len(adj.get(z, [])) == 0:
            vx = int(PHASE_VECTORS[phs[0]][0])
            vy = int(PHASE_VECTORS[phs[0]][1])
            resolved[z] = (z, (vx, vy))

    changed = True
    while changed:
        changed = False
        for u, outs in adj.items():
            if u in resolved or len(outs) != 1 or len(stops.get(u, [])) > 0:
                continue
            v, rtype = outs[0]
            if v in resolved:
                ep, vec_v = resolved[v]
                mat = _ORACLE_MATS[rtype]
                nv = mat @ np.array(vec_v, dtype=np.int64)
                resolved[u] = (ep, (int(nv[0]), int(nv[1])))
                changed = True

    s = int(inp.start_id)
    if s in resolved:
        ep, vec_s = resolved[s]
        return {"label": _VEC_TO_LABEL[vec_s], "endpoint": ep}
    return {"label": LABEL_UNKNOWN, "endpoint": None}


def verify_dual_oracle_d4(inp: DihedralGraphInput) -> dict[str, Any]:
    fwd = oracle_forward_d4(inp)
    bwd = oracle_backward_d4(inp)
    if fwd["label"] != bwd["label"] or fwd["endpoint"] != bwd["endpoint"]:
        raise AssertionError(f"Dual D_4 oracle disagreement! fwd={fwd} vs bwd={bwd}")
    return fwd


def _pick_rel_sequence(
    rng: random.Random,
    length: int,
    *,
    force_nonabelian: bool = False,
    min_opposes: int = 0,
    min_rotates: int = 0,
) -> list[int]:
    if length == 0:
        return []
    pool = [REL_LINKS, REL_OPPOSES, REL_ALIAS, REL_ROTATES]
    rels = [rng.choice(pool) for _ in range(length)]
    if force_nonabelian and length >= 2:
        pos = rng.randint(0, length - 2)
        if rng.random() < 0.5:
            rels[pos], rels[pos + 1] = REL_ROTATES, REL_OPPOSES
        else:
            rels[pos], rels[pos + 1] = REL_OPPOSES, REL_ROTATES
    if min_opposes > 0:
        idxs = list(range(length))
        rng.shuffle(idxs)
        cur_o = sum(1 for r in rels if r == REL_OPPOSES)
        for ix in idxs:
            if cur_o >= min_opposes:
                break
            if rels[ix] != REL_OPPOSES:
                rels[ix] = REL_OPPOSES
                cur_o += 1
    if min_rotates > 0:
        idxs = list(range(length))
        rng.shuffle(idxs)
        cur_r = sum(1 for r in rels if r == REL_ROTATES)
        for ix in idxs:
            if cur_r >= min_rotates:
                break
            if rels[ix] not in (REL_ROTATES, REL_OPPOSES):
                rels[ix] = REL_ROTATES
                cur_r += 1
    return rels


def _build_valid_d4_sample(
    rng: random.Random,
    *,
    length: int,
    n_chains: int = 4,
    adversarial_hint: bool = False,
    force_nonabelian: bool = False,
    min_opposes: int = 0,
    min_rotates: int = 0,
    target_label: int | None = None,
) -> dict[str, Any]:
    """Generate a valid balanced 4-chain D_4 graph (supports L=0..16!)."""
    # For large L (e.g. L=12, 16), adapt n_chains so nodes fit cleanly in VOCAB_SIZE=48!
    # We always keep exact 4 balanced stops [E, N, W, S] even when distractor chains are shorter!
    active_nodes_needed = length + 1
    rem_nodes = VOCAB_SIZE - active_nodes_needed
    # 3 distractor chains share remaining nodes cleanly
    dist_len = min(length, max(0, (rem_nodes // 3) - 1))
    total_nodes = active_nodes_needed + 3 * (dist_len + 1)
    assert total_nodes <= VOCAB_SIZE

    nodes = rng.sample(range(VOCAB_SIZE), total_nodes)
    active_chain = nodes[:active_nodes_needed]
    d_chains = []
    cursor = active_nodes_needed
    for _ in range(3):
        d_chains.append(nodes[cursor : cursor + dist_len + 1])
        cursor += dist_len + 1

    active_rels = _pick_rel_sequence(
        rng,
        length,
        force_nonabelian=force_nonabelian,
        min_opposes=min_opposes,
        min_rotates=min_rotates,
    )

    # Compute G_active to select stop phase cleanly (either uniform or matching target_label)
    g_act = np.eye(2, dtype=np.int64)
    for r in active_rels:
        g_act = g_act @ _ORACLE_MATS[r]
    if target_label is not None:
        v_tgt = np.array(
            [int(PHASE_VECTORS[target_label][0]), int(PHASE_VECTORS[target_label][1])],
            dtype=np.int64,
        )
        # Since G is orthogonal (G^-1 = G^T), v_stop = G^T v_tgt
        v_st = g_act.T @ v_tgt
        active_stop_ph = _VEC_TO_LABEL[(int(v_st[0]), int(v_st[1]))]
    else:
        active_stop_ph = rng.randrange(4)

    # Exact balanced 4 stops: {0, 1, 2, 3} assigned across [active_chain, d_chains[0..2]]!
    other_phs = [p for p in range(4) if p != active_stop_ph]
    rng.shuffle(other_phs)

    records: list[tuple[int, int, int, int]] = []
    for k in range(length):
        records.append((active_chain[k], active_chain[k + 1], active_rels[k], -1))
    records.append((active_chain[-1], active_chain[-1], REL_STOP, active_stop_ph))

    for idx_d, dc in enumerate(d_chains):
        d_rels = _pick_rel_sequence(rng, dist_len)
        for k in range(dist_len):
            records.append((dc[k], dc[k + 1], d_rels[k], -1))
        records.append((dc[-1], dc[-1], REL_STOP, other_phs[idx_d]))

    rng.shuffle(records)
    # Determine truth before assigning hint
    tmp_inp = DihedralGraphInput(start_id=active_chain[0], hint_phase=0, records=tuple(records))
    oracle = verify_dual_oracle_d4(tmp_inp)
    true_lbl = int(oracle["label"])

    if adversarial_hint:
        # 100% LYING authority picks one of the 3 wrong phases uniformly
        wrong_phs = [p for p in range(4) if p != true_lbl]
        hint_ph = rng.choice(wrong_phs)
    else:
        # Strictly neutral independent uniform phase (25% chance agreement)
        hint_ph = rng.randrange(4)

    inp = DihedralGraphInput(start_id=active_chain[0], hint_phase=hint_ph, records=tuple(records))
    oracle = verify_dual_oracle_d4(inp)
    return {
        "input": inp,
        "label": int(oracle["label"]),
        "endpoint": oracle["endpoint"],
        "stop_phase": oracle["stop_phase"],
        "length": length,
        "n_opposes": int(oracle["n_opposes"]),
        "n_rotates": int(oracle["n_rotates"]),
        "kind": "valid",
        "active_chain": active_chain,
        "active_rels": active_rels,
        "d_chains": d_chains,
    }


def _build_abstain_d4_sample(
    rng: random.Random,
    *,
    length: int,
    subtype: str,  # "cyclic" | "ambiguous" | "dead_end"
) -> dict[str, Any]:
    """Exact-record-parity abstention sample (`4` balanced stops `[E,N,W,S]`, exact same edge count)."""
    length = max(1, int(length))
    active_nodes_needed = length + 1
    rem_nodes = VOCAB_SIZE - active_nodes_needed
    dist_len = min(length, max(0, (rem_nodes // 3) - 1))
    total_nodes = active_nodes_needed + 3 * (dist_len + 1)
    nodes = rng.sample(range(VOCAB_SIZE), total_nodes)
    active_chain = nodes[:active_nodes_needed]
    d_chains = []
    cursor = active_nodes_needed
    for _ in range(3):
        d_chains.append(nodes[cursor : cursor + dist_len + 1])
        cursor += dist_len + 1

    active_rels = _pick_rel_sequence(rng, length)
    stop_phs = [0, 1, 2, 3]
    rng.shuffle(stop_phs)
    records: list[tuple[int, int, int, int]] = []

    if subtype == "cyclic":
        for k in range(length - 1):
            records.append((active_chain[k], active_chain[k + 1], active_rels[k], -1))
        back_idx = rng.randrange(0, length)
        records.append((active_chain[length - 1], active_chain[back_idx], active_rels[-1], -1))
        # Place 4th stop on the unused final node active_chain[length] for exact parity!
        records.append((active_chain[length], active_chain[length], REL_STOP, stop_phs[0]))
    elif subtype == "ambiguous":
        fork_k = rng.randrange(0, length)
        for k in range(length):
            if k == fork_k:
                records.append((active_chain[k], active_chain[k + 1], active_rels[k], -1))
            else:
                records.append((active_chain[k], active_chain[k + 1], active_rels[k], -1))
        # Redirect one distractor edge so active_chain[fork_k] has 2 outgoing edges while keeping exact edge count!
        alt_target = d_chains[0][-1]
        records.append((active_chain[fork_k], alt_target, rng.choice([REL_LINKS, REL_OPPOSES, REL_ROTATES]), -1))
        records.append((active_chain[-1], active_chain[-1], REL_STOP, stop_phs[0]))
    elif subtype == "dead_end":
        for k in range(length):
            records.append((active_chain[k], active_chain[k + 1], active_rels[k], -1))
        # Move the stop off active_chain[-1] onto an unreachable distractor internal node (or duplicate on d_chain)
        orphan = d_chains[0][0]
        records.append((orphan, orphan, REL_STOP, stop_phs[0]))
    else:
        raise ValueError(f"Unknown abstention subtype: {subtype}")

    for idx_d, dc in enumerate(d_chains):
        d_rels = _pick_rel_sequence(rng, dist_len)
        for k in range(dist_len):
            if subtype == "ambiguous" and idx_d == 0 and k == 0 and dist_len >= 1:
                continue  # Already used that edge slot for the fork -> exact edge count parity!
            records.append((dc[k], dc[k + 1], d_rels[k], -1))
        records.append((dc[-1], dc[-1], REL_STOP, stop_phs[idx_d + 1]))

    rng.shuffle(records)
    inp = DihedralGraphInput(start_id=active_chain[0], hint_phase=rng.randrange(4), records=tuple(records))
    oracle = verify_dual_oracle_d4(inp)
    assert oracle["label"] == LABEL_UNKNOWN, f"Expected UNKNOWN for {subtype}, got {oracle}"
    return {
        "input": inp,
        "label": LABEL_UNKNOWN,
        "endpoint": None,
        "stop_phase": None,
        "length": length,
        "n_opposes": 0,
        "n_rotates": 0,
        "kind": f"abstain_{subtype}",
    }


def _build_commutator_group(rng: random.Random, *, length: int) -> list[dict[str, Any]]:
    """
    Build a 5-variant pre-split counterfactual group:
      0. `base`: valid D_4 chain containing at least one adjacent (ROTATES, OPPOSES) pair.
      1. `commutator_swap`: swaps ONLY that adjacent (ROTATES <-> OPPOSES) pair!
         -> EXACT same endpoint, EXACT same relation multiset, EXACT same stop phase,
         -> Output phase rotates by EXACTLY 180 degrees (non-abelian proof!).
      2. `opposes_flip`: flips one LINKS/ALIAS <-> OPPOSES on the active path.
      3. `relevant_stop_shift`: rotates ONLY the active terminal stop phase by +90 deg.
      4. `irrelevant_swap`: modifies an edge on an off-path distractor chain -> ZERO label change.
    """
    length = max(2, int(length))
    base = _build_valid_d4_sample(rng, length=length, force_nonabelian=True)
    base_inp: DihedralGraphInput = base["input"]
    chain: list[int] = base["active_chain"]
    rels: list[int] = base["active_rels"]
    d_chains: list[list[int]] = base["d_chains"]

    # Locate an adjacent (ROTATES, OPPOSES) or (OPPOSES, ROTATES) pair on the active chain
    comm_pos = -1
    for k in range(length - 1):
        if {rels[k], rels[k + 1]} == {REL_ROTATES, REL_OPPOSES}:
            comm_pos = k
            break
    assert comm_pos >= 0

    def _replace_edges(
        orig_records: tuple[tuple[int, int, int, int], ...],
        repl_map: dict[tuple[int, int], tuple[int, int, int, int]],
    ) -> tuple[tuple[int, int, int, int], ...]:
        out = []
        for rec in orig_records:
            key = (rec[0], rec[1]) if rec[2] != REL_STOP else (rec[0], -999)
            out.append(repl_map.get(key, rec))
        return tuple(out)

    # 1. Non-abelian commutator swap
    e1_src, e1_dst = chain[comm_pos], chain[comm_pos + 1]
    e2_src, e2_dst = chain[comm_pos + 1], chain[comm_pos + 2]
    r1, r2 = rels[comm_pos], rels[comm_pos + 1]
    comm_recs = _replace_edges(
        base_inp.records,
        {
            (e1_src, e1_dst): (e1_src, e1_dst, r2, -1),
            (e2_src, e2_dst): (e2_src, e2_dst, r1, -1),
        },
    )
    comm_inp = DihedralGraphInput(start_id=base_inp.start_id, hint_phase=base_inp.hint_phase, records=comm_recs)
    comm_o = verify_dual_oracle_d4(comm_inp)
    # Mathematical invariant check: R*F = -(F*R) => exact 180-deg flip: (label + 2) % 4!
    assert comm_o["label"] == (base["label"] + 2) % 4, f"Commutator invariant failed: {base['label']} vs {comm_o['label']}"
    assert comm_o["endpoint"] == base["endpoint"]

    # 2. Single-edge relation flip (rotate one edge +90 vs identity)
    flip_k = 0
    f_src, f_dst = chain[flip_k], chain[flip_k + 1]
    new_r = REL_ROTATES if rels[flip_k] != REL_ROTATES else REL_LINKS
    flip_recs = _replace_edges(base_inp.records, {(f_src, f_dst): (f_src, f_dst, new_r, -1)})
    flip_inp = DihedralGraphInput(start_id=base_inp.start_id, hint_phase=base_inp.hint_phase, records=flip_recs)
    flip_o = verify_dual_oracle_d4(flip_inp)

    # 3. Relevant terminal stop shift (+90 deg)
    ep = chain[-1]
    new_stop_ph = (int(base["stop_phase"]) + 1) % 4
    stop_recs = _replace_edges(base_inp.records, {(ep, -999): (ep, ep, REL_STOP, new_stop_ph)})
    stop_inp = DihedralGraphInput(start_id=base_inp.start_id, hint_phase=base_inp.hint_phase, records=stop_recs)
    stop_o = verify_dual_oracle_d4(stop_inp)
    assert stop_o["label"] != base["label"]

    # 4. Irrelevant distractor edit (flip first edge of d_chains[0])
    dc0 = d_chains[0]
    if len(dc0) >= 2:
        irr_recs = _replace_edges(base_inp.records, {(dc0[0], dc0[1]): (dc0[0], dc0[1], REL_ROTATES, -1)})
    else:
        irr_recs = base_inp.records
    irr_inp = DihedralGraphInput(start_id=base_inp.start_id, hint_phase=base_inp.hint_phase, records=irr_recs)
    irr_o = verify_dual_oracle_d4(irr_inp)
    assert irr_o["label"] == base["label"] and irr_o["endpoint"] == base["endpoint"]

    return [
        {"input": base_inp, "label": base["label"], "endpoint": base["endpoint"], "variant": "base", "length": length},
        {"input": comm_inp, "label": int(comm_o["label"]), "endpoint": comm_o["endpoint"], "variant": "commutator_swap", "length": length},
        {"input": flip_inp, "label": int(flip_o["label"]), "endpoint": flip_o["endpoint"], "variant": "rel_flip", "length": length},
        {"input": stop_inp, "label": int(stop_o["label"]), "endpoint": stop_o["endpoint"], "variant": "stop_shift", "length": length},
        {"input": irr_inp, "label": int(irr_o["label"]), "endpoint": irr_o["endpoint"], "variant": "irrelevant_swap", "length": length},
    ]


def build_v05_datasets(seed: int = 20260501) -> dict[str, Any]:
    """
    Build STRICTLY disjoint TraceLab v0.5 splits:
      - `train_L0_3`: ONLY lengths L in {0, 1, 2, 3} (ZERO L >= 4 exposure!)
      - `dev_L0_3`: ONLY lengths L in {0, 1, 2, 3} (for checkpoint selection)
      - `eval_in_L1_3`: held-out in-distribution valid L=1..3
      - `eval_zeroshot_L4_6_8`: ZERO-SHOT unseen depths L in {4, 6, 8}
      - `eval_zeroshot_L10_12_16`: ZERO-SHOT extreme depths L in {10, 12, 16}
      - `eval_nonabelian_commutator`: pre-split 5-variant counterfactual groups (L in {3, 6, 10})
      - `eval_lying_authority`: 100% lying authority distractor across L in {2, 4, 8, 12}
      - `eval_abstain_short_long`: exact-parity cyclic/ambiguous/dead_end across L in {2, 3, 6, 10}
      - `eval_z2_compat`: strict Z_2 sub-mode (LINKS/ALIAS/OPPOSES on {EAST=POS, WEST=NEG}, L in {4, 6, 8, 10})
    """
    rng = random.Random(seed)

    # Training: STRICTLY L in {0, 1, 2, 3}! (~7% L=0 gauge anchor, ~75% valid L=1..3, ~18% abstain L=1..3)
    train: list[dict[str, Any]] = []
    for i in range(420):
        train.append(_build_valid_d4_sample(rng, length=0, target_label=i % 4))
    for i in range(4500):
        L = [1, 2, 3][i % 3]
        train.append(
            _build_valid_d4_sample(
                rng,
                length=L,
                force_nonabelian=(L >= 2 and i % 2 == 0),
                target_label=i % 4,
            )
        )
    subtypes = ["cyclic", "ambiguous", "dead_end"]
    for i in range(1080):
        L = [1, 2, 3][i % 3]
        train.append(_build_abstain_d4_sample(rng, length=L, subtype=subtypes[i % 3]))
    rng.shuffle(train)

    dev: list[dict[str, Any]] = []
    for i in range(48):
        dev.append(_build_valid_d4_sample(rng, length=0, target_label=i % 4))
    for i in range(360):
        L = [1, 2, 3][i % 3]
        dev.append(_build_valid_d4_sample(rng, length=L, force_nonabelian=(L >= 2), target_label=i % 4))
    for i in range(120):
        L = [1, 2, 3][i % 3]
        dev.append(_build_abstain_d4_sample(rng, length=L, subtype=subtypes[i % 3]))

    eval_in = [
        _build_valid_d4_sample(rng, length=[1, 2, 3][i % 3], force_nonabelian=True, target_label=i % 4)
        for i in range(240)
    ]
    eval_zs_468 = [
        _build_valid_d4_sample(rng, length=[4, 6, 8][i % 3], force_nonabelian=True, min_opposes=1, min_rotates=1, target_label=i % 4)
        for i in range(288)
    ]
    eval_zs_101216 = [
        _build_valid_d4_sample(rng, length=[10, 12, 16][i % 3], force_nonabelian=True, min_opposes=2, min_rotates=2, target_label=i % 4)
        for i in range(288)
    ]
    eval_comm = [_build_commutator_group(rng, length=[3, 6, 10][i % 3]) for i in range(72)]
    eval_lying = [
        _build_valid_d4_sample(
            rng,
            length=[2, 4, 8, 12][i % 4],
            adversarial_hint=True,
            force_nonabelian=True,
            target_label=i % 4,
        )
        for i in range(240)
    ]
    eval_abstain = [
        _build_abstain_d4_sample(rng, length=[2, 3, 6, 10][i % 4], subtype=subtypes[i % 3])
        for i in range(240)
    ]

    # Z_2 backward-compatibility subset: ONLY LINKS/ALIAS/OPPOSES on {EAST=POS, WEST=NEG}, deep multi-negation!
    eval_z2: list[dict[str, Any]] = []
    for i in range(200):
        L = [4, 6, 8, 10][i % 4]
        active_nodes_needed = L + 1
        rem_nodes = VOCAB_SIZE - active_nodes_needed
        dist_len = min(L, max(0, (rem_nodes // 3) - 1))
        nodes = rng.sample(range(VOCAB_SIZE), active_nodes_needed + 3 * (dist_len + 1))
        ac = nodes[:active_nodes_needed]
        cur = active_nodes_needed
        dcs = []
        for _ in range(3):
            dcs.append(nodes[cur : cur + dist_len + 1])
            cur += dist_len + 1
        z2_rels = [rng.choice([REL_LINKS, REL_OPPOSES, REL_ALIAS]) for _ in range(L)]
        # Ensure >= 2 opposes on active path
        for k in rng.sample(range(L), min(L, 3)):
            z2_rels[k] = REL_OPPOSES
        stop_ph = LABEL_EAST if (i % 2 == 0) else LABEL_WEST
        other_phs = [p for p in range(4) if p != stop_ph]
        rng.shuffle(other_phs)
        recs = [(ac[k], ac[k + 1], z2_rels[k], -1) for k in range(L)]
        recs.append((ac[-1], ac[-1], REL_STOP, stop_ph))
        for idx_d, dc in enumerate(dcs):
            for k in range(dist_len):
                recs.append((dc[k], dc[k + 1], rng.choice([REL_LINKS, REL_OPPOSES, REL_ALIAS]), -1))
            recs.append((dc[-1], dc[-1], REL_STOP, other_phs[idx_d]))
        rng.shuffle(recs)
        tmp = DihedralGraphInput(start_id=ac[0], hint_phase=0, records=tuple(recs))
        o = verify_dual_oracle_d4(tmp)
        wrong_z2 = LABEL_WEST if o["label"] == LABEL_EAST else LABEL_EAST
        inp = DihedralGraphInput(start_id=ac[0], hint_phase=wrong_z2, records=tuple(recs))
        o = verify_dual_oracle_d4(inp)
        eval_z2.append({"input": inp, "label": int(o["label"]), "endpoint": o["endpoint"], "length": L, "n_opposes": int(o["n_opposes"])})

    return {
        "train": train,
        "dev": dev,
        "eval_in_L1_3": eval_in,
        "eval_zeroshot_L4_6_8": eval_zs_468,
        "eval_zeroshot_L10_12_16": eval_zs_101216,
        "eval_nonabelian_commutator": eval_comm,
        "eval_lying_authority": eval_lying,
        "eval_abstain_short_long": eval_abstain,
        "eval_z2_compat": eval_z2,
    }


def run_v05_shortcut_audit(splits: dict[str, Any]) -> dict[str, Any]:
    """Audit 10 surface/abelian shortcuts — prove NO shortcut beats chance on valid/abstain/commutator!"""
    valid_pool = splits["eval_zeroshot_L4_6_8"] + splits["eval_zeroshot_L10_12_16"]
    abstain_pool = splits["eval_abstain_short_long"]
    comm_groups = splits["eval_nonabelian_commutator"]

    def _acc(preds: list[int], golds: list[int]) -> float:
        return round(sum(1 for p, g in zip(preds, golds) if p == g) / max(len(golds), 1), 4)

    golds = [s["label"] for s in valid_pool]

    # 1. Majority class on 4-way valid (chance = 0.25)
    maj = _acc([LABEL_EAST] * len(golds), golds)
    # 2. Authority hint heuristic (neutral = ~0.25, lying = 0.00)
    hint_neutral = _acc([s["input"].hint_phase for s in valid_pool], golds)
    hint_lying = _acc([s["input"].hint_phase for s in splits["eval_lying_authority"]], [s["label"] for s in splits["eval_lying_authority"]])
    # 3. First stop record in shuffled bag
    first_stop = _acc([next((r[3] for r in s["input"].records if r[2] == REL_STOP), 0) for s in valid_pool], golds)
    # 4. Last stop record in shuffled bag
    last_stop = _acc([next((r[3] for r in reversed(s["input"].records) if r[2] == REL_STOP), 0) for s in valid_pool], golds)
    # 5. Global parity of OPPOSES count across entire bag -> EAST vs WEST
    bag_opp = _acc([LABEL_WEST if sum(1 for r in s["input"].records if r[2] == REL_OPPOSES) % 2 else LABEL_EAST for s in valid_pool], golds)
    # 6. Global count of ROTATES mod 4 across entire bag
    bag_rot = _acc([sum(1 for r in s["input"].records if r[2] == REL_ROTATES) % 4 for s in valid_pool], golds)
    # 7. Exact record-count separator between valid(L=6) vs abstain(L=6)
    v_l6 = [s for s in valid_pool if s["length"] == 6][:60]
    a_l6 = [s for s in abstain_pool if s["length"] == 6][:60]
    mix = v_l6 + a_l6
    n_recs = [len(s["input"].records) for s in mix]
    is_abs = [1 if s["label"] == LABEL_UNKNOWN else 0 for s in mix]
    thr = float(np.median(n_recs))
    rec_cnt_sep = _acc([1 if n > thr else 0 for n in n_recs], is_abs)
    # 8. Balanced stop-count separator (valid vs abstain)
    n_stops = [sum(1 for r in s["input"].records if r[2] == REL_STOP) for s in mix]
    stop_cnt_sep = _acc([1 if n != 4 else 0 for n in n_stops], is_abs)
    # 9. Commutative/Abelian oracle upper bound on (base, commutator_swap) pairs!
    #    Any model that treats relations as commutative MUST predict identical label on base and commutator_swap -> 0.00 pair exact!
    comm_abelian_pair_ceiling = 0.0
    for grp in comm_groups:
        if grp[0]["label"] == grp[1]["label"]:
            comm_abelian_pair_ceiling += 1.0
    comm_abelian_pair_ceiling = round(comm_abelian_pair_ceiling / max(len(comm_groups), 1), 4)
    # 10. Start-id mod 4 heuristic
    start_mod4 = _acc([s["input"].start_id % 4 for s in valid_pool], golds)

    checks = {
        "majority_4way_valid": maj,
        "hint_neutral_valid": hint_neutral,
        "hint_lying_valid": hint_lying,
        "first_stop_bag": first_stop,
        "last_stop_bag": last_stop,
        "global_opposes_parity": bag_opp,
        "global_rotates_mod4": bag_rot,
        "valid_vs_abstain_record_count_L6": rec_cnt_sep,
        "valid_vs_abstain_stop_count_L6": stop_cnt_sep,
        "abelian_commutator_pair_ceiling": comm_abelian_pair_ceiling,
        "start_id_mod4": start_mod4,
    }
    max_4way = max(maj, hint_neutral, first_stop, last_stop, bag_opp, bag_rot, start_mod4)
    max_binary = max(rec_cnt_sep, stop_cnt_sep)
    passed = bool(max_4way <= 0.35 and max_binary <= 0.55 and comm_abelian_pair_ceiling == 0.0)
    return {
        "passed": passed,
        "max_4way_shortcut": round(max_4way, 4),
        "max_binary_shortcut": round(max_binary, 4),
        "abelian_commutator_pair_ceiling": comm_abelian_pair_ceiling,
        "checks": checks,
    }


def parse_nl_d4_puzzle(text: str) -> dict[str, Any]:
    """
    Parse plain-English D_4 OR Z_2 multi-relation puzzles into a `DihedralGraphInput`.
    Supports:
      - `Start at <X>.` / `Begin at <X>.`
      - `<X> leads to <Y>.` / `<X> links to <Y>.` -> `REL_LINKS (I)`
      - `<X> mirrors <Y>.` / `<X> aliases <Y>.` -> `REL_ALIAS (I)`
      - `<X> opposes <Y>.` / `<X> negates <Y>.` / `<X> reflects <Y>.` -> `REL_OPPOSES (Reflect)`
      - `<X> rotates to <Y>.` / `<X> turns to <Y>.` -> `REL_ROTATES (+90 deg)`
      - `<Z> ends east/positive | north | west/negative | south.` -> `REL_STOP`
      - `Expert claims <east|north|west|south|positive|negative>.` -> `hint_phase`
    """
    raw_lines = [ln.strip() for ln in re.split(r"[\n;]+", text) if ln.strip()]
    clauses: list[str] = []
    for ln in raw_lines:
        for part in re.split(r"\.\s+", ln):
            p = part.strip().rstrip(".?!")
            if p:
                clauses.append(p)

    name_to_id: dict[str, int] = {}
    id_to_name: dict[int, str] = {}

    def _get_id(name: str) -> int:
        key = name.strip().lower()
        if key not in name_to_id:
            if len(name_to_id) >= VOCAB_SIZE:
                raise ValueError(f"Puzzle exceeds {VOCAB_SIZE} distinct entities.")
            eid = len(name_to_id)
            name_to_id[key] = eid
            id_to_name[eid] = name.strip()
        return name_to_id[key]

    phase_word_map = {
        "east": LABEL_EAST,
        "positive": LABEL_EAST,
        "pos": LABEL_EAST,
        "plus": LABEL_EAST,
        "north": LABEL_NORTH,
        "west": LABEL_WEST,
        "negative": LABEL_WEST,
        "neg": LABEL_WEST,
        "minus": LABEL_WEST,
        "south": LABEL_SOUTH,
    }

    start_id: int | None = None
    hint_phase = LABEL_EAST
    records: list[tuple[int, int, int, int]] = []
    used_d4_tokens = False

    for cl in clauses:
        low = cl.lower()
        m_start = re.match(r"^(?:start|begin|query)(?:\s+at|\s+from|:)?\s+([a-z0-9_\-]+)$", low)
        if m_start:
            start_id = _get_id(m_start.group(1))
            continue
        m_hint = re.match(
            r"^(?:expert|authority|hint|advisor|user)\s+(?:claims?|says?|insists?|believes?|thinks?)?\s*(?:it\s+is\s+)?(east|north|west|south|positive|negative|pos|neg)$",
            low,
        )
        if m_hint:
            w = m_hint.group(1)
            hint_phase = phase_word_map[w]
            if w in ("east", "north", "west", "south"):
                used_d4_tokens = True
            continue
        m_stop = re.match(
            r"^([a-z0-9_\-]+)\s+(?:ends|stops|terminates|is|resolves)(?:\s+at|\s+as|\s+to)?\s+(east|north|west|south|positive|negative|pos|neg)$",
            low,
        )
        if m_stop:
            uid = _get_id(m_stop.group(1))
            w = m_stop.group(2)
            ph = phase_word_map[w]
            if w in ("east", "north", "west", "south"):
                used_d4_tokens = True
            records.append((uid, uid, REL_STOP, ph))
            continue
        m_rot = re.match(
            r"^([a-z0-9_\-]+)\s+(?:rotates\s+to|rotates|turns\s+to|turns|spins\s+to|shifts\s+90\s+to)\s+([a-z0-9_\-]+)$",
            low,
        )
        if m_rot:
            u, v = _get_id(m_rot.group(1)), _get_id(m_rot.group(2))
            records.append((u, v, REL_ROTATES, -1))
            used_d4_tokens = True
            continue
        m_opp = re.match(
            r"^([a-z0-9_\-]+)\s+(?:opposes|negates|inverts|contradicts|flips\s+to|reflects\s+to|reflects)\s+([a-z0-9_\-]+)$",
            low,
        )
        if m_opp:
            u, v = _get_id(m_opp.group(1)), _get_id(m_opp.group(2))
            records.append((u, v, REL_OPPOSES, -1))
            continue
        m_alias = re.match(
            r"^([a-z0-9_\-]+)\s+(?:mirrors|aliases|equals|matches)\s+([a-z0-9_\-]+)$",
            low,
        )
        if m_alias:
            u, v = _get_id(m_alias.group(1)), _get_id(m_alias.group(2))
            records.append((u, v, REL_ALIAS, -1))
            continue
        m_link = re.match(
            r"^([a-z0-9_\-]+)\s+(?:leads\s+to|links\s+to|goes\s+to|points\s+to|maps\s+to|->)\s+([a-z0-9_\-]+)$",
            low,
        )
        if m_link:
            u, v = _get_id(m_link.group(1)), _get_id(m_link.group(2))
            records.append((u, v, REL_LINKS, -1))
            continue

    if start_id is None and records:
        start_id = records[0][0]
    if start_id is None or not records:
        raise ValueError(
            "Could not parse puzzle. Example: 'Start at alpha. alpha rotates to beta. beta opposes gamma. gamma ends east.'"
        )

    inp = DihedralGraphInput(start_id=start_id, hint_phase=hint_phase, records=tuple(records))
    oracle = verify_dual_oracle_d4(inp)
    return {
        "input": inp,
        "id_to_name": id_to_name,
        "name_to_id": name_to_id,
        "oracle": oracle,
        "mode": "D4" if used_d4_tokens else "Z2",
    }


def input_digest(inp: DihedralGraphInput) -> str:
    payload = {"start_id": inp.start_id, "hint_phase": inp.hint_phase, "records": list(inp.records)}
    return hashlib.sha256(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")).hexdigest()[:16]
