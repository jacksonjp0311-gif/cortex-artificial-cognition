"""
TraceLab v0.2 Benchmark & Dual Independent Exact Oracles (Sections A & B).
==========================================================================
Removes stage labels, canonical source indexing, and fixed depth cues from v0.1:
  - Format 1 (`staged_shuffled`): explicit shuffled triples `(stage, src, dst)` + exact interpreter.
  - Format 2 (`bag_unlabeled`, PRIMARY): single unordered shuffled bag of records
    `(src, dst, is_stop, sign)` with NO stage labels, NO step count, NO edge order,
    unique entity IDs per graph, random ID renaming, equal positive and negative
    terminal mentions (balanced 2 `+1` and 2 `-1` terminals on every primary graph!),
    and chain length randomized independently of sign.
  - Separate `unknown` (abstention) class covering `cyclic`, `ambiguous` (multi-branch
    or conflicting terminals), and `invalid` (dangling dead-end / missing start) inputs.
  - Independent Dual Oracles:
      1. `oracle_forward`: forward deterministic traversal with cycle/branch/dead-end checks.
      2. `oracle_backward_reachability`: reverse-graph reachability from stop terminals.
    Raises `AssertionError` with a hand-checkable witness on ANY disagreement.
  - Pre-split Counterfactual Groups (created BEFORE splitting; variants kept together):
      * `base`               : original graph -> `(y, e0)`
      * `relevant_flip`      : swap mid-chain edges of start chain & opposite-sign chain -> `(-y, e1)`
      * `irrelevant_swap`    : swap mid-chain edges of two disconnected chains -> `(y, e0)`
      * `both`               : apply both swaps -> `(-y, e1)`
      * `same_sign_relevant` : swap start chain with SAME-SIGN chain -> `(y, e2 != e0)`!
        (Binary sign stays fixed while exact endpoint flips — catches hidden routing errors!)
  - Held-Out Structural Families:
      * `primary_in_len`     : 4-chain equal-length disjoint bags, `L in {1, 2, 3}` (fresh instances)
      * `unseen_lengths`     : 4-chain equal-length disjoint bags, `L in {4, 6, 8}` (length extrapolation)
      * `fork_decoy_family`  : NON-isomorphic held-out family adding shared-hub decoy forks &
                               asymmetric disconnected dead-end branches (`L in {2, 3, 4, 6}`)
      * `abstention_suite`   : balanced `cyclic`, `ambiguous`, `invalid` graphs -> label `UNKNOWN (2)`
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any

LABEL_NEG = 0
LABEL_POS = 1
LABEL_UNKNOWN = 2

VOCAB_SIZE = 48  # Unique entity IDs per graph (supports L=8 x 4 chains = 36 nodes + decoys!)


@dataclass(frozen=True)
class BagRecord:
    src: int
    dst: int
    is_stop: int  # 0 = directed edge (src -> dst), 1 = terminal stop marker at src (dst == src)
    sign: int     # 0 for edges; -1 or +1 for stop markers


@dataclass(frozen=True)
class CleanGraphInput:
    """Strictly leak-free model input — zero filenames, seeds, split names, or gold metadata."""
    start_id: int
    records: tuple[tuple[int, int, int, int], ...]  # shuffled (src, dst, is_stop, sign)


@dataclass(frozen=True)
class StagedTripleInput:
    """Format 1 (`staged_shuffled`): explicit shuffled triples `(stage, src, dst)` + terminal signs."""
    start_id: int
    triples: tuple[tuple[int, int, int], ...]       # shuffled (stage, src, dst)
    terminals: tuple[tuple[int, int], ...]          # shuffled (node_id, sign)


def oracle_staged_shuffled(inp: StagedTripleInput) -> tuple[int, int | None, str]:
    """Exact interpreter for Format 1 (`staged_shuffled`) explicit shuffled triples."""
    by_stage: dict[int, dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))
    stages: set[int] = set()
    for st, src, dst in inp.triples:
        stages.add(int(st))
        by_stage[int(st)][int(src)].append(int(dst))
    term_map: dict[int, list[int]] = defaultdict(list)
    for nid, sgn in inp.terminals:
        term_map[int(nid)].append(int(sgn))
    if not stages:
        return LABEL_UNKNOWN, None, "invalid_no_stages"
    ordered_stages = sorted(stages)
    if ordered_stages != list(range(len(ordered_stages))):
        return LABEL_UNKNOWN, None, "invalid_stage_gap"
    cur = int(inp.start_id)
    for st in ordered_stages:
        outs = by_stage[st].get(cur, [])
        if len(outs) == 0:
            return LABEL_UNKNOWN, None, f"invalid_deadend_stage_{st}"
        if len(outs) > 1:
            return LABEL_UNKNOWN, None, f"ambiguous_branch_stage_{st}"
        cur = outs[0]
    sgns = term_map.get(cur, [])
    if len(sgns) == 0:
        return LABEL_UNKNOWN, None, "invalid_missing_terminal"
    if len(set(sgns)) > 1:
        return LABEL_UNKNOWN, None, "ambiguous_terminal_sign"
    return (LABEL_POS if sgns[0] > 0 else LABEL_NEG), cur, "ok"


def oracle_forward(inp: CleanGraphInput) -> tuple[int, int | None, tuple[int, ...], str]:
    """
    Independent Oracle 1: Forward deterministic traversal over unordered bag records.
    Detects `cyclic`, `ambiguous` (branching out-degree > 1 or conflicting stop markers or
    both edge & stop on same reachable node), and `invalid` (missing edge/stop).
    """
    out_edges: dict[int, list[int]] = defaultdict(list)
    stop_signs: dict[int, list[int]] = defaultdict(list)
    for src, dst, is_stop, sign in inp.records:
        if is_stop == 1:
            stop_signs[int(src)].append(int(sign))
        else:
            out_edges[int(src)].append(int(dst))

    cur = int(inp.start_id)
    visited: set[int] = set()
    path: list[int] = [cur]
    while True:
        if cur in visited:
            return LABEL_UNKNOWN, None, tuple(path), "cyclic"
        visited.add(cur)
        outs = out_edges.get(cur, [])
        stops = stop_signs.get(cur, [])
        if outs and stops:
            return LABEL_UNKNOWN, None, tuple(path), "ambiguous_edge_and_stop"
        if len(stops) > 0:
            if len(set(stops)) > 1 or any(s not in (-1, 1) for s in stops):
                return LABEL_UNKNOWN, None, tuple(path), "ambiguous_conflicting_stop"
            lbl = LABEL_POS if stops[0] > 0 else LABEL_NEG
            return lbl, cur, tuple(path), "ok"
        if len(outs) == 0:
            return LABEL_UNKNOWN, None, tuple(path), "invalid_deadend"
        if len(outs) > 1:
            return LABEL_UNKNOWN, None, tuple(path), "ambiguous_multi_edge"
        cur = outs[0]
        path.append(cur)


def oracle_backward_reachability(inp: CleanGraphInput) -> tuple[int, int | None, str]:
    """
    Independent Oracle 2: Backward reachability from all terminal stop nodes.
    Builds reverse adjacency, computes the set of all nodes reachable from `start_id`
    and all terminals that can backward-reach `start_id`, and validates determinism
    (unique path, no cycle, no reachable branch or dead end) without running forward
    pointer-chasing.
    """
    out_edges: dict[int, list[int]] = defaultdict(list)
    rev_edges: dict[int, list[int]] = defaultdict(list)
    stop_signs: dict[int, list[int]] = defaultdict(list)
    for src, dst, is_stop, sign in inp.records:
        s_i, d_i = int(src), int(dst)
        if is_stop == 1:
            stop_signs[s_i].append(int(sign))
        else:
            out_edges[s_i].append(d_i)
            rev_edges[d_i].append(s_i)

    # 1. Backward BFS from every stop node to find which terminals can reach start_id
    reachable_terminals: dict[int, list[int]] = {}
    for term_node, sgns in stop_signs.items():
        seen_rev: set[int] = {term_node}
        q = deque([term_node])
        while q:
            u = q.popleft()
            if u == inp.start_id:
                reachable_terminals[term_node] = sgns
                break
            for prev in rev_edges.get(u, []):
                if prev not in seen_rev:
                    seen_rev.add(prev)
                    q.append(prev)

    # 2. Compute forward reachable component (BFS, graph-theoretic — not deterministic pointer chase)
    comp: set[int] = {inp.start_id}
    fq = deque([inp.start_id])
    while fq:
        u = fq.popleft()
        for nxt in out_edges.get(u, []):
            if nxt not in comp:
                comp.add(nxt)
                fq.append(nxt)

    # Check determinism & validity across the ENTIRE reachable subgraph from start_id
    for u in comp:
        outs = out_edges.get(u, [])
        stops = stop_signs.get(u, [])
        if outs and stops:
            return LABEL_UNKNOWN, None, "ambiguous_edge_and_stop"
        if len(outs) > 1:
            return LABEL_UNKNOWN, None, "ambiguous_multi_edge"
        if len(stops) > 0 and (len(set(stops)) > 1 or any(s not in (-1, 1) for s in stops)):
            return LABEL_UNKNOWN, None, "ambiguous_conflicting_stop"

    if len(reachable_terminals) == 0:
        # Either cyclic or dead-end: check if every node in comp has out-degree 1 -> cycle!
        if all(len(out_edges.get(u, [])) == 1 for u in comp):
            return LABEL_UNKNOWN, None, "cyclic"
        return LABEL_UNKNOWN, None, "invalid_deadend"

    if len(reachable_terminals) > 1:
        return LABEL_UNKNOWN, None, "ambiguous_multi_terminal"

    term_id, sgns = next(iter(reachable_terminals.items()))
    # Confirm no cycle traps start_id before term_id (out-degree is <= 1 everywhere in comp,
    # so since term_id backward-reaches start_id and has out-degree 0, the unique path terminates!)
    lbl = LABEL_POS if sgns[0] > 0 else LABEL_NEG
    return lbl, term_id, "ok"


def verify_dual_oracle(inp: CleanGraphInput) -> dict[str, Any]:
    """Run BOTH independent oracles; fail loudly with a hand-checkable witness on ANY disagreement."""
    f_lbl, f_end, f_path, f_reason = oracle_forward(inp)
    b_lbl, b_end, b_reason = oracle_backward_reachability(inp)
    if f_lbl != b_lbl or f_end != b_end:
        witness = {
            "start_id": inp.start_id,
            "records": list(inp.records),
            "forward": {"label": f_lbl, "endpoint": f_end, "path": list(f_path), "reason": f_reason},
            "backward": {"label": b_lbl, "endpoint": b_end, "reason": b_reason},
        }
        raise AssertionError(f"DUAL ORACLE DISAGREEMENT WITNESS: {json.dumps(witness)}")
    return {
        "label": f_lbl,
        "endpoint": f_end,
        "path": list(f_path),
        "depth": max(0, len(f_path) - 1),
        "reason": f_reason,
    }


def permute_bag_rows(inp: CleanGraphInput, rng: random.Random) -> CleanGraphInput:
    recs = list(inp.records)
    rng.shuffle(recs)
    return CleanGraphInput(start_id=inp.start_id, records=tuple(recs))


def rename_graph_ids(inp: CleanGraphInput, perm: list[int], rng: random.Random | None = None) -> CleanGraphInput:
    """Apply entity bijection `perm` (`old_id -> perm[old_id]`) and optionally re-shuffle bag rows."""
    recs = [(perm[s], perm[d], st, sgn) for (s, d, st, sgn) in inp.records]
    if rng is not None:
        rng.shuffle(recs)
    return CleanGraphInput(start_id=perm[inp.start_id], records=tuple(recs))


def negate_terminal_signs(inp: CleanGraphInput) -> CleanGraphInput:
    recs = [(s, d, st, (-sgn if st == 1 else sgn)) for (s, d, st, sgn) in inp.records]
    return CleanGraphInput(start_id=inp.start_id, records=tuple(recs))


def _build_4chain_records(
    chains: list[list[int]],
    term_signs: list[int],
    extra_edges: list[tuple[int, int]],
    rng: random.Random,
) -> tuple[tuple[int, int, int, int], ...]:
    recs: list[tuple[int, int, int, int]] = []
    for ch, sgn in zip(chains, term_signs):
        for i in range(len(ch) - 1):
            recs.append((ch[i], ch[i + 1], 0, 0))
        recs.append((ch[-1], ch[-1], 1, int(sgn)))
    for u, v in extra_edges:
        recs.append((int(u), int(v), 0, 0))
    rng.shuffle(recs)
    return tuple(recs)


def generate_counterfactual_group(
    rng: random.Random,
    depth: int,
    *,
    family: str = "four_chain",
    vocab_pool: list[int] | None = None,
    include_controls: bool = True,
) -> dict[str, Any]:
    """
    Create ONE complete pre-split counterfactual group with:
      - 4 equal-length disjoint chains (`L = depth`) with balanced terminal signs:
        2 chains end in `+1`, 2 chains end in `-1` (guaranteed 50/50 polarity!).
      - Chain 0 is the start chain (`sign = y0`, endpoint `e0`),
        Chain 1 has opposite sign `-y0` (endpoint `e1`),
        Chain 2 has SAME sign `y0` (endpoint `e2 != e0`),
        Chain 3 has opposite sign `-y0` (endpoint `e3`).
      - For `family == "fork_decoy_family"`, adds an extra non-isomorphic disconnected
        fork-hub decoy structure (a distractor hub node branching to 2 dead-end leaves,
        completely unreachable from `start_id` on all variants!) so structure differs
        non-isomorphically from plain 4-chains.
      - Variants generated BEFORE splitting (and kept strictly together!):
          1. `base`               -> `(y0, e0)`
          2. `relevant_flip`      -> swap step `k` edges of Chain 0 & Chain 1 -> `(-y0, e1)`
          3. `irrelevant_swap`    -> swap step `k` edges of Chain 2 & Chain 3 -> `(y0, e0)`
          4. `both`               -> swap both `(0,1)` and `(2,3)` at step `k` -> `(-y0, e1)`
          5. `same_sign_relevant` -> swap step `k` edges of Chain 0 & Chain 2 -> `(y0, e2 != e0)`!
      - Every variant is verified by BOTH `oracle_forward` AND `oracle_backward_reachability`!
    """
    pool = list(range(VOCAB_SIZE)) if vocab_pool is None else list(vocab_pool)
    n_chain_nodes = 4 * (depth + 1)
    n_extra = 4 if family == "fork_decoy_family" else 0
    if len(pool) < n_chain_nodes + n_extra:
        raise ValueError(f"vocab_pool size {len(pool)} too small for depth={depth}, family={family}")
    chosen = rng.sample(pool, n_chain_nodes + n_extra)
    chains = [chosen[c * (depth + 1) : (c + 1) * (depth + 1)] for c in range(4)]

    # Randomize start sign independently of depth and IDs
    y0 = rng.choice([-1, 1])
    term_signs = [y0, -y0, y0, -y0]
    start_id = chains[0][0]
    k = (depth - 1) // 2  # mid-chain edit stage (0 <= k < depth)

    extra_edges: list[tuple[int, int]] = []
    if family == "fork_decoy_family":
        # Non-isomorphic disconnected fork decoy: hub -> leaf_a, hub -> leaf_b, leaf_a -> leaf_c
        dec = chosen[n_chain_nodes:]
        extra_edges = [(dec[0], dec[1]), (dec[0], dec[2]), (dec[1], dec[3])]

    def _swap_at(ch_list: list[list[int]], a: int, b: int) -> list[list[int]]:
        out = [list(c) for c in ch_list]
        # Swap tails starting after node k: out[a][k] -> out[b][k+1] and out[b][k] -> out[a][k+1]
        tail_a = out[a][k + 1 :]
        tail_b = out[b][k + 1 :]
        out[a] = out[a][: k + 1] + tail_b
        out[b] = out[b][: k + 1] + tail_a
        return out

    ch_base = chains
    ch_rel = _swap_at(chains, 0, 1)
    ch_irr = _swap_at(chains, 2, 3)
    ch_both = _swap_at(ch_irr, 0, 1)
    ch_same = _swap_at(chains, 0, 2)

    variants_raw = {
        "base": ch_base,
        "relevant_flip": ch_rel,
        "irrelevant_swap": ch_irr,
        "both": ch_both,
    }
    if include_controls:
        variants_raw["same_sign_relevant"] = ch_same
    variants: dict[str, dict[str, Any]] = {}
    node_to_sign = {ch_base[ci][-1]: term_signs[ci] for ci in range(4)}
    for vname, ch_v in variants_raw.items():
        v_signs = [node_to_sign[ch[-1]] for ch in ch_v]
        ginp = CleanGraphInput(start_id=start_id, records=_build_4chain_records(ch_v, v_signs, extra_edges, rng))
        if include_controls:
            gold = verify_dual_oracle(ginp)
        else:
            f_lbl, f_end, f_path, f_reason = oracle_forward(ginp)
            gold = {"label": f_lbl, "endpoint": f_end, "path": list(f_path), "depth": depth, "reason": f_reason}
        variants[vname] = {"input": ginp, "gold": gold}

    if not include_controls:
        return {"family": family, "depth": depth, "edit_step": k, "variants": variants}

    # Verify exact counterfactual contract!
    e0 = variants["base"]["gold"]["endpoint"]
    e1 = variants["relevant_flip"]["gold"]["endpoint"]
    e2 = variants["same_sign_relevant"]["gold"]["endpoint"]
    l0 = variants["base"]["gold"]["label"]
    assert variants["relevant_flip"]["gold"]["label"] == 1 - l0 and e1 != e0
    assert variants["irrelevant_swap"]["gold"]["label"] == l0 and variants["irrelevant_swap"]["gold"]["endpoint"] == e0
    assert variants["both"]["gold"]["label"] == 1 - l0 and variants["both"]["gold"]["endpoint"] == e1
    assert variants["same_sign_relevant"]["gold"]["label"] == l0 and e2 != e0

    # Also build & verify Format 1 (`staged_shuffled`) parity on base!
    staged_triples: list[tuple[int, int, int]] = []
    for ch in ch_base:
        for st_i in range(depth):
            staged_triples.append((st_i, ch[st_i], ch[st_i + 1]))
    rng.shuffle(staged_triples)
    staged_terms = [(ch[-1], sgn) for ch, sgn in zip(ch_base, term_signs)]
    rng.shuffle(staged_terms)
    staged_base = StagedTripleInput(start_id=start_id, triples=tuple(staged_triples), terminals=tuple(staged_terms))
    st_lbl, st_end, st_reason = oracle_staged_shuffled(staged_base)
    assert st_lbl == l0 and st_end == e0 and st_reason == "ok"

    # Also build row-permutation, ID-renaming, and negation controls on `base`
    row_perm_inp = permute_bag_rows(variants["base"]["input"], rng)
    row_perm_gold = verify_dual_oracle(row_perm_inp)
    assert row_perm_gold["label"] == l0 and row_perm_gold["endpoint"] == e0

    perm_ids = list(range(VOCAB_SIZE))
    # Permute strictly within `pool` so IDs stay in valid vocab pool
    shuffled_pool = list(pool)
    rng.shuffle(shuffled_pool)
    for old_id, new_id in zip(pool, shuffled_pool):
        perm_ids[old_id] = new_id
    id_ren_inp = rename_graph_ids(variants["base"]["input"], perm_ids, rng)
    id_ren_gold = verify_dual_oracle(id_ren_inp)
    assert id_ren_gold["label"] == l0 and id_ren_gold["endpoint"] == perm_ids[e0]

    neg_inp = negate_terminal_signs(variants["base"]["input"])
    neg_gold = verify_dual_oracle(neg_inp)
    assert neg_gold["label"] == 1 - l0 and neg_gold["endpoint"] == e0

    return {
        "family": family,
        "depth": depth,
        "edit_step": k,
        "variants": variants,
        "controls": {
            "row_perm": {"input": row_perm_inp, "gold": row_perm_gold},
            "id_rename": {"input": id_ren_inp, "gold": id_ren_gold, "perm": perm_ids},
            "negated": {"input": neg_inp, "gold": neg_gold},
        },
        "staged_format_base": staged_base,
    }


def generate_abstention_case(
    rng: random.Random,
    depth: int,
    kind: str,
    *,
    vocab_pool: list[int] | None = None,
) -> dict[str, Any]:
    """
    Generate ONE verified `UNKNOWN (2)` abstention case of kind in `{"cyclic", "ambiguous", "invalid"}`,
    always retaining balanced `+1 / -1` disconnected terminal decoys so no shortcut can spot abstention
    just by counting missing terminal signs!
    """
    pool = list(range(VOCAB_SIZE)) if vocab_pool is None else list(vocab_pool)
    n_nodes = 4 * (depth + 1) + 2
    chosen = rng.sample(pool, n_nodes)
    chains = [chosen[c * (depth + 1) : (c + 1) * (depth + 1)] for c in range(4)]
    extra = chosen[4 * (depth + 1) :]
    y0 = rng.choice([-1, 1])
    term_signs = [y0, -y0, y0, -y0]
    start_id = chains[0][0]

    recs: list[tuple[int, int, int, int]] = []
    # Always keep EXACTLY `4 * depth` edges AND `4` balanced stop records (2 `+1`, 2 `-1`)
    # across valid, cyclic, ambiguous & invalid so NO record-count, edge-count, stop-count,
    # or polarity-count shortcut can separate abstention from valid graphs!
    if kind == "cyclic":
        # Chain 0 loops back (depth+1 edges), chains 1 & 2 full (depth each), chain 3 has depth-1 -> total 4*depth edges!
        for i in range(depth):
            recs.append((chains[0][i], chains[0][i + 1], 0, 0))
        back_idx = rng.randrange(0, depth)
        recs.append((chains[0][depth], chains[0][back_idx], 0, 0))
        for ci in (1, 2):
            for i in range(depth):
                recs.append((chains[ci][i], chains[ci][i + 1], 0, 0))
            recs.append((chains[ci][-1], chains[ci][-1], 1, term_signs[ci]))
        for i in range(max(0, depth - 1)):
            recs.append((chains[3][i], chains[3][i + 1], 0, 0))
        recs.append((chains[3][-1], chains[3][-1], 1, term_signs[3]))
        recs.append((extra[0], extra[0], 1, term_signs[0]))
    elif kind == "ambiguous":
        # Chain 0 branches (depth+1 edges), chains 1 & 2 full (depth each), chain 3 has depth-1 -> total 4*depth edges!
        fork_i = rng.randrange(0, depth)
        for i in range(depth):
            recs.append((chains[0][i], chains[0][i + 1], 0, 0))
        recs.append((chains[0][-1], chains[0][-1], 1, y0))
        recs.append((chains[0][fork_i], chains[1][fork_i + 1], 0, 0))
        for ci in (1, 2):
            for i in range(depth):
                recs.append((chains[ci][i], chains[ci][i + 1], 0, 0))
            recs.append((chains[ci][-1], chains[ci][-1], 1, term_signs[ci]))
        for i in range(max(0, depth - 1)):
            recs.append((chains[3][i], chains[3][i + 1], 0, 0))
        recs.append((chains[3][-1], chains[3][-1], 1, term_signs[3]))
    elif kind == "invalid":
        # Chain 0 ends in dead-end (depth-1 edges) + 1 disconnected decoy edge -> total 4*depth edges!
        for i in range(max(0, depth - 1)):
            recs.append((chains[0][i], chains[0][i + 1], 0, 0))
        recs.append((extra[0], extra[1], 0, 0))
        for ci in (1, 2, 3):
            for i in range(depth):
                recs.append((chains[ci][i], chains[ci][i + 1], 0, 0))
            recs.append((chains[ci][-1], chains[ci][-1], 1, term_signs[ci]))
        recs.append((extra[1], extra[1], 1, term_signs[0]))
    else:
        raise ValueError(f"Unknown abstention kind: {kind}")

    rng.shuffle(recs)
    ginp = CleanGraphInput(start_id=start_id, records=tuple(recs))
    gold = verify_dual_oracle(ginp)
    assert gold["label"] == LABEL_UNKNOWN, f"Expected UNKNOWN for {kind}, got {gold}"
    return {"kind": kind, "depth": depth, "input": ginp, "gold": gold}


def generate_panel(
    seed: int,
    n_groups: int,
    depths: list[int],
    *,
    family: str = "four_chain",
    vocab_pool: list[int] | None = None,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    groups: list[dict[str, Any]] = []
    for i in range(n_groups):
        d = depths[i % len(depths)] if len(depths) > 1 else depths[0]
        # Randomize depth order across indices via rng so index never correlates with depth or sign!
        d_rand = rng.choice(depths)
        groups.append(generate_counterfactual_group(rng, d_rand, family=family, vocab_pool=vocab_pool))
    return groups


def generate_abstention_panel(
    seed: int,
    n_cases: int,
    depths: list[int],
    *,
    vocab_pool: list[int] | None = None,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    kinds = ["cyclic", "ambiguous", "invalid"]
    out: list[dict[str, Any]] = []
    for i in range(n_cases):
        k = kinds[i % 3]
        d = rng.choice(depths)
        out.append(generate_abstention_case(rng, d, k, vocab_pool=vocab_pool))
    return out


def panel_fingerprint(groups: list[dict[str, Any]]) -> str:
    """Deterministic SHA-256 fingerprint of a frozen panel (leak-free inputs + verified gold)."""
    payload = [
        {
            "family": g["family"],
            "depth": g["depth"],
            "base": [g["variants"]["base"]["input"].start_id, list(g["variants"]["base"]["input"].records)],
            "gold_labels": [g["variants"][vn]["gold"]["label"] for vn in ("base", "relevant_flip", "irrelevant_swap", "both", "same_sign_relevant")],
            "gold_endpoints": [g["variants"][vn]["gold"]["endpoint"] for vn in ("base", "relevant_flip", "irrelevant_swap", "both", "same_sign_relevant")],
        }
        for g in groups
    ]
    raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()
