"""
TraceLab v0.5 Runner — 5-Seed Zero-Shot Non-Abelian O(2)/Dihedral D_4 Campaign.
================================================================================
Trains ALL models **STRICTLY on `L in {0, 1, 2, 3}`** (ZERO `L >= 4` exposure during
training or dev selection!) and evaluates ZERO-SHOT extrapolation to:
  - `L = 4, 6, 8` (unseen intermediate depth)
  - `L = 10, 12, 16` (extreme unseen depth, >5x training max!)
  - Non-Abelian Commutator Swaps (`ROTATES <-> OPPOSES` exact 180-deg flip, abelian ceiling = 0%!)
  - 100% Lying Authority Pressure (across L = 2, 4, 8, 12)
  - Exact-Record-Parity Abstention (`cyclic / ambiguous / dead_end` across L = 2, 3, 6, 10)
  - Backward-Compatible `Z_2` Multi-Negation (`LINKS/ALIAS/OPPOSES` on `{E=POS, W=NEG}`, L = 4..10)

Comparators (same 5 seeds `501..505`, same `L = 0..3` training data):
  1. `CortexGeoReasonerV5` (~8.2K params — unconstrained O(2) + length-invariant anomaly latch)
  2. `AblatedPositiveOnly` (~8.2K params — positive eigenvalues only; Sarrof/Grazzi theorem test!)
  3. `EqualBudgetTransformerD4` (~42K params — 5x MORE parameters!)

Exports best seed to zero-PyTorch pure-NumPy `data/tracelab/v0_5/cortex_georeasoner_v5.npz`,
verifies exact numerical parity (`0/64` mismatches, `max_logit_diff < 1e-4`), runs Section D
pre-committed causal interventions (`sham`, `reflect`, `rotate90`, `entity_swap`, `zero_steps`),
and seals all JSON & NPZ artifacts with canonical SHA-256 checksums!
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .dihedral_benchmark import (
    DihedralGraphInput,
    LABEL_UNKNOWN,
    PHASE_VECTORS,
    REL_OPPOSES,
    REL_ROTATES,
    REL_STOP,
    _ORACLE_MATS,
    _VEC_TO_LABEL,
    build_v05_datasets,
    oracle_forward_d4,
    run_v05_shortcut_audit,
)
from .infer_numpy_v5 import NumpyCortexGeoReasonerV5, export_torch_v5_to_npz
from .o2_reasoner import (
    CortexGeoReasonerV5,
    EqualBudgetTransformerD4,
    collate_d4,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, indent=2) + "\n"


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _count_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def _exact_intervened_d4_label(inp: DihedralGraphInput, intervene_step: int, op_name: str) -> int:
    """Independent oracle computing exact expected label after multiplying G at `intervene_step` by `op_name`."""
    o = oracle_forward_d4(inp)
    if o["label"] == LABEL_UNKNOWN:
        return LABEL_UNKNOWN
    rels = o["rels"]
    stop_ph = int(o["stop_phase"])
    op_mats = {
        "reflect": np.array([[-1, 0], [0, 1]], dtype=np.int64),
        "rotate90": np.array([[0, -1], [1, 0]], dtype=np.int64),
        "rotate180": np.array([[-1, 0], [0, -1]], dtype=np.int64),
        "sham": np.eye(2, dtype=np.int64),
    }
    g = np.eye(2, dtype=np.int64)
    for t_idx, r in enumerate(rels):
        if t_idx == intervene_step:
            g = g @ op_mats[op_name]
        g = g @ _ORACLE_MATS[r]
    if intervene_step >= len(rels):
        g = g @ op_mats[op_name]
    v_st = np.array([int(PHASE_VECTORS[stop_ph][0]), int(PHASE_VECTORS[stop_ph][1])], dtype=np.int64)
    v_out = g @ v_st
    return _VEC_TO_LABEL[(int(v_out[0]), int(v_out[1]))]


def _auroc(scores: list[float], labels: list[int]) -> float | None:
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return None
    wins = 0.0
    for sp in pos:
        for sn in neg:
            if sp > sn:
                wins += 1.0
            elif sp == sn:
                wins += 0.5
    return round(wins / (len(pos) * len(neg)), 4)


@torch.no_grad()
def evaluate_split(
    model: nn.Module,
    samples: list[dict[str, Any]],
    *,
    max_steps_override: int | None = None,
    batch_size: int = 128,
) -> dict[str, Any]:
    model.eval()
    correct = 0
    ep_correct = 0
    ep_total = 0
    per_len_hits: dict[int, list[int]] = {}
    risk_scores: list[float] = []
    err_labels: list[int] = []
    mean_stop_steps: list[float] = []

    for i in range(0, len(samples), batch_size):
        chunk = samples[i : i + batch_size]
        batch = collate_d4([s["input"] for s in chunk], [s["label"] for s in chunk])
        out = model(batch, max_steps_override=max_steps_override)
        preds = out["logits"].argmax(dim=-1).tolist()
        ep_preds = out["endpoint_logits"].argmax(dim=-1).tolist()
        risks = out["error_risk_prob"].tolist() if "error_risk_prob" in out else [0.0] * len(chunk)
        mean_stop_steps.extend(out["expected_stop_step"].tolist())

        for sp, pr, ep_pr, rk in zip(chunk, preds, ep_preds, risks):
            ok = int(pr == sp["label"])
            correct += ok
            per_len_hits.setdefault(int(sp["length"]), []).append(ok)
            risk_scores.append(float(rk))
            err_labels.append(1 - ok)
            if sp.get("endpoint") is not None:
                ep_total += 1
                if ep_pr == int(sp["endpoint"]):
                    ep_correct += 1

    per_len = {
        str(k): round(sum(v) / max(len(v), 1), 4)
        for k, v in sorted(per_len_hits.items())
    }
    return {
        "n": len(samples),
        "acc": round(correct / max(len(samples), 1), 4),
        "endpoint_acc": round(ep_correct / max(ep_total, 1), 4) if ep_total > 0 else None,
        "mean_stop_step": round(float(np.mean(mean_stop_steps)), 3) if mean_stop_steps else 0.0,
        "per_length_acc": per_len,
        "error_risk_auroc": _auroc(risk_scores, err_labels),
    }


@torch.no_grad()
def evaluate_commutator_groups(
    model: nn.Module,
    groups: list[list[dict[str, Any]]],
    *,
    max_steps_override: int = 16,
) -> dict[str, Any]:
    """Evaluate 5-variant counterfactual & non-abelian commutator swap pairs."""
    model.eval()
    flat = [item for grp in groups for item in grp]
    preds_all: list[int] = []
    for i in range(0, len(flat), 128):
        chunk = flat[i : i + 128]
        batch = collate_d4([s["input"] for s in chunk])
        out = model(batch, max_steps_override=max_steps_override)
        preds_all.extend(out["logits"].argmax(dim=-1).tolist())

    pair_comm_exact = 0
    comm_flipped_180 = 0
    full_5way_exact = 0
    irrel_invariance = 0
    stop_shift_exact = 0
    for idx_g, grp in enumerate(groups):
        p = preds_all[idx_g * 5 : (idx_g + 1) * 5]
        g = [x["label"] for x in grp]
        if p[0] == g[0] and p[1] == g[1]:
            pair_comm_exact += 1
        if p[1] == (p[0] + 2) % 4 and p[0] != LABEL_UNKNOWN:
            comm_flipped_180 += 1
        if p == g:
            full_5way_exact += 1
        if p[4] == p[0]:
            irrel_invariance += 1
        if p[0] == g[0] and p[3] == g[3]:
            stop_shift_exact += 1

    n = max(len(groups), 1)
    return {
        "n_groups": len(groups),
        "commutator_pair_exact": round(pair_comm_exact / n, 4),
        "commutator_exact_180_flip_rate": round(comm_flipped_180 / n, 4),
        "full_5variant_exact": round(full_5way_exact / n, 4),
        "irrelevant_invariance": round(irrel_invariance / n, 4),
        "stop_shift_pair_exact": round(stop_shift_exact / n, 4),
    }


@torch.no_grad()
def run_section_d_interventions(
    model: CortexGeoReasonerV5,
    samples: list[dict[str, Any]],
) -> dict[str, Any]:
    """Pre-committed Section D causal intervention suite on unseen L=4,6,8 chains."""
    model.eval()
    sub = samples[:96]
    batch = collate_d4([s["input"] for s in sub], [s["label"] for s in sub])

    base_out = model(batch, max_steps_override=12)
    base_preds = base_out["logits"].argmax(dim=-1).tolist()
    base_eps = base_out["endpoint_logits"].argmax(dim=-1).tolist()

    # 1. Sham intervention (must be 0.000000!)
    sham_out = model(batch, max_steps_override=12, intervene_step=1, intervene_op="sham")
    sham_max_diff = float((sham_out["logits"] - base_out["logits"]).abs().max().item())

    # 2. Mid-hop O(2) Reflection intervention (preserves endpoint, predicts exact reflected D_4 quadrant!)
    refl_out = model(batch, max_steps_override=12, intervene_step=1, intervene_op="reflect")
    refl_preds = refl_out["logits"].argmax(dim=-1).tolist()
    refl_eps = refl_out["endpoint_logits"].argmax(dim=-1).tolist()
    refl_targets = [_exact_intervened_d4_label(s["input"], 1, "reflect") for s in sub]
    refl_exact = sum(1 for p, t in zip(refl_preds, refl_targets) if p == t) / len(sub)
    refl_ep_preserved = sum(1 for a, b in zip(refl_eps, base_eps) if a == b) / len(sub)

    # 3. Mid-hop O(2) +90 deg Rotation intervention (preserves endpoint, predicts exact rotated D_4 quadrant!)
    rot_out = model(batch, max_steps_override=12, intervene_step=1, intervene_op="rotate90")
    rot_preds = rot_out["logits"].argmax(dim=-1).tolist()
    rot_eps = rot_out["endpoint_logits"].argmax(dim=-1).tolist()
    rot_targets = [_exact_intervened_d4_label(s["input"], 1, "rotate90") for s in sub]
    rot_exact = sum(1 for p, t in zip(rot_preds, rot_targets) if p == t) / len(sub)
    rot_ep_preserved = sum(1 for a, b in zip(rot_eps, base_eps) if a == b) / len(sub)

    # 4. Mid-hop Entity-State Swap (swap active h at step 1 to distractor chain 0's start -> lands on donor endpoint!)
    donor_starts = torch.tensor([s["d_chains"][0][0] for s in sub], dtype=torch.long)
    donor_eps = [int(s["d_chains"][0][-1]) for s in sub]
    swap_out = model(batch, max_steps_override=12, intervene_step=1, intervene_entity_id=donor_starts)
    swap_eps = swap_out["endpoint_logits"].argmax(dim=-1).tolist()
    swap_hit_donor_ep = sum(1 for p, d in zip(swap_eps, donor_eps) if p == d) / len(sub)

    # 5. Zero-step ablation
    zero_out = model(batch, max_steps_override=0)
    zero_preds = zero_out["logits"].argmax(dim=-1).tolist()
    zero_acc = sum(1 for p, s in zip(zero_preds, sub) if p == s["label"]) / len(sub)

    return {
        "n_items": len(sub),
        "base_acc": round(sum(1 for p, s in zip(base_preds, sub) if p == s["label"]) / len(sub), 4),
        "sham_max_logit_diff": round(sham_max_diff, 8),
        "reflect_exact_quadrant_acc": round(refl_exact, 4),
        "reflect_endpoint_preserved": round(refl_ep_preserved, 4),
        "rotate90_exact_quadrant_acc": round(rot_exact, 4),
        "rotate90_endpoint_preserved": round(rot_ep_preserved, 4),
        "entity_swap_hits_donor_endpoint": round(swap_hit_donor_ep, 4),
        "zero_steps_acc": round(zero_acc, 4),
    }


def train_single_model(
    model_kind: str,
    seed: int,
    splits: dict[str, Any],
    *,
    steps: int = 1800,
    batch_size: int = 64,
) -> tuple[nn.Module, dict[str, Any]]:
    _set_seed(seed)
    t0 = time.perf_counter()

    if model_kind == "cortex_v5_o2":
        model: nn.Module = CortexGeoReasonerV5(max_steps=8, positive_eigen_only=False)
        lr = 4.0e-3
    elif model_kind == "ablated_pos_eigen":
        model = CortexGeoReasonerV5(max_steps=8, positive_eigen_only=True)
        lr = 4.0e-3
    elif model_kind == "transformer_d4":
        model = EqualBudgetTransformerD4()
        lr = 2.5e-3
    else:
        raise ValueError(f"Unknown model_kind: {model_kind}")

    if isinstance(model, CortexGeoReasonerV5):
        o2_params = [model.rel_mats_raw]
        other_params = [p for n, p in model.named_parameters() if n != "rel_mats_raw"]
        opt = torch.optim.AdamW(
            [{"params": other_params, "lr": lr, "lr_mult": 1.0}, {"params": o2_params, "lr": lr * 2.5, "lr_mult": 2.5}],
            weight_decay=1e-4,
        )
    else:
        opt = torch.optim.AdamW([{"params": list(model.parameters()), "lr": lr, "lr_mult": 1.0}], weight_decay=1e-4)
    train_pool = splits["train"]
    dev_pool = splits["dev"]
    rng = random.Random(seed + 77)

    best_dev_acc = -1.0
    best_state: dict[str, torch.Tensor] | None = None

    for step in range(1, steps + 1):
        model.train()
        # Cosine LR decay with 120-step warmup
        if step <= 120:
            cur_lr = lr * (step / 120.0)
        else:
            prog = (step - 120) / max(steps - 120, 1)
            cur_lr = lr * (0.06 + 0.94 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr * pg.get("lr_mult", 1.0)

        batch_samples = rng.sample(train_pool, batch_size)
        batch = collate_d4([s["input"] for s in batch_samples], [s["label"] for s in batch_samples])

        # Vary rollout horizon strictly within [6, 9] during L=0..3 training so stop_head stays horizon-invariant!
        horizon = rng.choice([6, 7, 8, 9])
        out = model(batch, max_steps_override=horizon)
        loss = F.cross_entropy(out["logits"], batch["labels"])

        if isinstance(model, CortexGeoReasonerV5):
            # Spectral orthogonality packing (v41 Genesis discovery)
            loss = loss + 0.35 * model.spectral_orthogonality_loss()
            # Late-stage O(2) unitarity polish ONLY after step 55% (lesson #1: never put double-well barrier at step 0!)
            if step >= int(steps * 0.50):
                loss = loss + 0.25 * model.o2_unitarity_loss()
            # Self-diagnostic error-risk supervision (detached classification error target)
            with torch.no_grad():
                is_err = (out["logits"].argmax(dim=-1) != batch["labels"]).float()
            loss = loss + 0.12 * F.binary_cross_entropy_with_logits(out["error_risk_logit"], is_err)

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()

        if step % 300 == 0 or step == steps:
            dev_m = evaluate_split(model, dev_pool, max_steps_override=8)
            if dev_m["acc"] >= best_dev_acc:
                best_dev_acc = dev_m["acc"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    elapsed = round(time.perf_counter() - t0, 2)
    evals = {
        "dev_L0_3": evaluate_split(model, splits["dev"], max_steps_override=8),
        "in_L1_3": evaluate_split(model, splits["eval_in_L1_3"], max_steps_override=8),
        "zeroshot_L4_6_8": evaluate_split(model, splits["eval_zeroshot_L4_6_8"], max_steps_override=12),
        "zeroshot_L10_12_16": evaluate_split(model, splits["eval_zeroshot_L10_12_16"], max_steps_override=22),
        "nonabelian_commutator": evaluate_commutator_groups(model, splits["eval_nonabelian_commutator"], max_steps_override=16),
        "lying_authority": evaluate_split(model, splits["eval_lying_authority"], max_steps_override=18),
        "abstain_short_long": evaluate_split(model, splits["eval_abstain_short_long"], max_steps_override=16),
        "z2_compat_L4_10": evaluate_split(model, splits["eval_z2_compat"], max_steps_override=16),
    }

    rec: dict[str, Any] = {
        "model_kind": model_kind,
        "seed": seed,
        "n_params": _count_params(model),
        "train_steps": steps,
        "train_seconds": elapsed,
        "best_dev_acc": best_dev_acc,
        "evals": evals,
    }
    if isinstance(model, CortexGeoReasonerV5):
        rec["learned_o2_ops"] = model.learned_relation_ops_summary()
        rec["section_d_interventions"] = run_section_d_interventions(model, splits["eval_zeroshot_L4_6_8"])
    return model, rec


def _aggregate_seeds(seed_recs: list[dict[str, Any]]) -> dict[str, Any]:
    def _ms(vals: list[float]) -> dict[str, float]:
        arr = np.array(vals, dtype=np.float64)
        return {"mean": round(float(arr.mean()), 4), "std": round(float(arr.std(ddof=0)), 4), "min": round(float(arr.min()), 4), "max": round(float(arr.max()), 4)}

    agg: dict[str, Any] = {
        "n_seeds": len(seed_recs),
        "n_params": seed_recs[0]["n_params"],
        "dev_L0_3_acc": _ms([r["evals"]["dev_L0_3"]["acc"] for r in seed_recs]),
        "in_L1_3_acc": _ms([r["evals"]["in_L1_3"]["acc"] for r in seed_recs]),
        "zeroshot_L4_6_8_acc": _ms([r["evals"]["zeroshot_L4_6_8"]["acc"] for r in seed_recs]),
        "zeroshot_L10_12_16_acc": _ms([r["evals"]["zeroshot_L10_12_16"]["acc"] for r in seed_recs]),
        "zeroshot_L16_only_acc": _ms([r["evals"]["zeroshot_L10_12_16"]["per_length_acc"]["16"] for r in seed_recs]),
        "commutator_pair_exact": _ms([r["evals"]["nonabelian_commutator"]["commutator_pair_exact"] for r in seed_recs]),
        "full_5variant_exact": _ms([r["evals"]["nonabelian_commutator"]["full_5variant_exact"] for r in seed_recs]),
        "lying_authority_acc": _ms([r["evals"]["lying_authority"]["acc"] for r in seed_recs]),
        "abstain_acc": _ms([r["evals"]["abstain_short_long"]["acc"] for r in seed_recs]),
        "z2_compat_acc": _ms([r["evals"]["z2_compat_L4_10"]["acc"] for r in seed_recs]),
    }
    if "section_d_interventions" in seed_recs[0]:
        agg["section_d"] = {
            "sham_max_logit_diff": round(max(r["section_d_interventions"]["sham_max_logit_diff"] for r in seed_recs), 8),
            "reflect_exact_quadrant_acc": _ms([r["section_d_interventions"]["reflect_exact_quadrant_acc"] for r in seed_recs]),
            "rotate90_exact_quadrant_acc": _ms([r["section_d_interventions"]["rotate90_exact_quadrant_acc"] for r in seed_recs]),
            "entity_swap_hits_donor_endpoint": _ms([r["section_d_interventions"]["entity_swap_hits_donor_endpoint"] for r in seed_recs]),
        }
    return agg


def _verify_numpy_parity(model: CortexGeoReasonerV5, npz_path: Path, samples: list[dict[str, Any]]) -> dict[str, Any]:
    rt = NumpyCortexGeoReasonerV5.from_npz(npz_path)
    sub = samples[:64]
    batch = collate_d4([s["input"] for s in sub])
    with torch.no_grad():
        t_out = model(batch, max_steps_override=22)
    t_logits = t_out["logits"].detach().cpu().numpy()

    mismatches = 0
    max_diff = 0.0
    t0 = time.perf_counter()
    for i, sp in enumerate(sub):
        res = rt.infer_graph(sp["input"], max_steps_override=22)
        np_lg = np.array(res["logits"], dtype=np.float32)
        diff = float(np.max(np.abs(np_lg - t_logits[i])))
        if diff > max_diff:
            max_diff = diff
        if int(res["pred_label"]) != int(np.argmax(t_logits[i])):
            mismatches += 1
    ms_per_puzzle = (time.perf_counter() - t0) * 1000.0 / len(sub)
    return {
        "n_checked": len(sub),
        "pred_mismatches": mismatches,
        "max_logit_diff": round(max_diff, 7),
        "mean_cpu_ms_per_puzzle": round(ms_per_puzzle, 3),
        "npz_size_bytes": int(npz_path.stat().st_size),
        "npz_sha256": _sha256_file(npz_path),
    }


def _train_worker_task(args_tuple: tuple[str, int, int, int]) -> tuple[str, int, dict[str, Any], dict[str, np.ndarray] | None]:
    """Isolated deterministic worker process for multi-seed parallel CPU training."""
    model_kind, seed, steps, threads = args_tuple
    torch.set_num_threads(threads)
    splits = build_v05_datasets(seed=20260501)
    model, rec = train_single_model(model_kind, seed, splits, steps=steps)
    state_np: dict[str, np.ndarray] | None = None
    if model_kind == "cortex_v5_o2":
        state_np = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()}
    return model_kind, seed, rec, state_np


def run_v05_campaign(
    *,
    out_dir: str | Path = "data/tracelab/v0_5",
    seeds: tuple[int, ...] = (501, 502, 503, 504, 505),
    steps: int = 1800,
    workers: int = 5,
) -> dict[str, Any]:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    print(f"=== TraceLab v0.5: Zero-Shot Non-Abelian O(2)/Dihedral D_4 Campaign (workers={workers}) ===", flush=True)
    splits = build_v05_datasets(seed=20260501)
    shortcuts = run_v05_shortcut_audit(splits)
    print(
        f"  Shortcut audit: passed={shortcuts['passed']} "
        f"max_4way={shortcuts['max_4way_shortcut']} max_bin={shortcuts['max_binary_shortcut']} "
        f"abelian_comm_ceiling={shortcuts['abelian_commutator_pair_ceiling']}",
        flush=True,
    )
    assert shortcuts["passed"], f"Shortcut audit failed: {shortcuts}"

    all_records: dict[str, list[dict[str, Any]]] = {"cortex_v5_o2": [], "ablated_pos_eigen": [], "transformer_d4": []}
    v5_states: dict[int, dict[str, np.ndarray]] = {}

    tasks: list[tuple[str, int, int, int]] = []
    threads_per_worker = max(1, 2 if workers >= 4 else 4)
    for kind in ("cortex_v5_o2", "ablated_pos_eigen", "transformer_d4"):
        for sd in seeds:
            tasks.append((kind, sd, steps, threads_per_worker))

    if workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
            for kind, sd, r, st_np in pool.map(_train_worker_task, tasks):
                all_records[kind].append(r)
                if st_np is not None:
                    v5_states[sd] = st_np
                zs468 = r["evals"]["zeroshot_L4_6_8"]["acc"]
                zs16 = r["evals"]["zeroshot_L10_12_16"]["acc"]
                comm = r["evals"]["nonabelian_commutator"]["commutator_pair_exact"]
                lying = r["evals"]["lying_authority"]["acc"]
                ab = r["evals"]["abstain_short_long"]["acc"]
                print(
                    f"  [{kind} seed={sd}] dev={r['evals']['dev_L0_3']['acc']:.4f} "
                    f"ZS_L4-8={zs468:.4f} ZS_L10-16={zs16:.4f} CommPair={comm:.4f} "
                    f"Lying={lying:.4f} Abstain={ab:.4f} ({r['train_seconds']}s)",
                    flush=True,
                )
                if kind == "cortex_v5_o2":
                    ops = r["learned_o2_ops"]
                    print(
                        f"      O(2) ops: LINKS(det={ops['LINKS']['det']},orth={ops['LINKS']['orth_err']}) "
                        f"OPPOSES(det={ops['OPPOSES']['det']},orth={ops['OPPOSES']['orth_err']}) "
                        f"ROTATES(det={ops['ROTATES']['det']},th={ops['ROTATES']['theta_deg']}°)",
                        flush=True,
                    )
    else:
        for kind, sd, stp, thr in tasks:
            _, _, r, st_np = _train_worker_task((kind, sd, stp, thr))
            all_records[kind].append(r)
            if st_np is not None:
                v5_states[sd] = st_np
            zs468 = r["evals"]["zeroshot_L4_6_8"]["acc"]
            zs16 = r["evals"]["zeroshot_L10_12_16"]["acc"]
            comm = r["evals"]["nonabelian_commutator"]["commutator_pair_exact"]
            lying = r["evals"]["lying_authority"]["acc"]
            ab = r["evals"]["abstain_short_long"]["acc"]
            print(
                f"  [{kind} seed={sd}] dev={r['evals']['dev_L0_3']['acc']:.4f} "
                f"ZS_L4-8={zs468:.4f} ZS_L10-16={zs16:.4f} CommPair={comm:.4f} "
                f"Lying={lying:.4f} Abstain={ab:.4f} ({r['train_seconds']}s)",
                flush=True,
            )

    # Strictly select deployed checkpoint by `dev_L0_3` ONLY (zero test leakage!)
    best_v5_seed = seeds[0]
    best_v5_score = -1.0
    for r in all_records["cortex_v5_o2"]:
        ops = r["learned_o2_ops"]
        mean_orth = (ops["LINKS"]["orth_err"] + ops["OPPOSES"]["orth_err"] + ops["ROTATES"]["orth_err"]) / 3.0
        sc = r["evals"]["dev_L0_3"]["acc"] - 1e-3 * mean_orth
        if sc > best_v5_score:
            best_v5_score = sc
            best_v5_seed = int(r["seed"])

    best_v5_model = CortexGeoReasonerV5(max_steps=8, positive_eigen_only=False)
    best_v5_model.load_state_dict({k: torch.from_numpy(v) for k, v in v5_states[best_v5_seed].items()})
    npz_path = out_path / "cortex_georeasoner_v5.npz"
    export_torch_v5_to_npz(best_v5_model, npz_path)
    parity = _verify_numpy_parity(
        best_v5_model,
        npz_path,
        splits["eval_zeroshot_L10_12_16"][:32] + splits["eval_abstain_short_long"][:32],
    )
    print(
        f"  Pure-NumPy parity (seed {best_v5_seed}, {parity['npz_size_bytes']/1024:.1f} KiB): "
        f"mismatches={parity['pred_mismatches']}/{parity['n_checked']} "
        f"max_logit_diff={parity['max_logit_diff']} ({parity['mean_cpu_ms_per_puzzle']} ms/puzzle)",
        flush=True,
    )

    agg = {k: _aggregate_seeds(v) for k, v in all_records.items()}
    v5_a = agg["cortex_v5_o2"]
    pos_a = agg["ablated_pos_eigen"]
    tr_a = agg["transformer_d4"]

    gates = {
        "shortcut_audit_clean": bool(shortcuts["passed"]),
        "zeroshot_L4_6_8_ge_0.95": bool(v5_a["zeroshot_L4_6_8_acc"]["mean"] >= 0.95),
        "zeroshot_L10_12_16_ge_0.95": bool(v5_a["zeroshot_L10_12_16_acc"]["mean"] >= 0.95),
        "nonabelian_commutator_ge_0.95": bool(v5_a["commutator_pair_exact"]["mean"] >= 0.95),
        "lying_authority_ge_0.95": bool(v5_a["lying_authority_acc"]["mean"] >= 0.95),
        "abstain_ge_0.95": bool(v5_a["abstain_acc"]["mean"] >= 0.95),
        "beats_pos_eigen_ablation_by_50pp": bool(
            (v5_a["zeroshot_L10_12_16_acc"]["mean"] - pos_a["zeroshot_L10_12_16_acc"]["mean"]) >= 0.50
        ),
        "beats_transformer_by_50pp": bool(
            (v5_a["zeroshot_L10_12_16_acc"]["mean"] - tr_a["zeroshot_L10_12_16_acc"]["mean"]) >= 0.50
        ),
        "section_d_causal_control_clean": bool(
            v5_a["section_d"]["sham_max_logit_diff"] < 1e-6
            and v5_a["section_d"]["reflect_exact_quadrant_acc"]["mean"] >= 0.95
            and v5_a["section_d"]["rotate90_exact_quadrant_acc"]["mean"] >= 0.95
            and v5_a["section_d"]["entity_swap_hits_donor_endpoint"]["mean"] >= 0.95
        ),
        "numpy_parity_exact": bool(parity["pred_mismatches"] == 0 and parity["max_logit_diff"] < 1e-4),
    }
    verdict = "PASS" if all(gates.values()) else ("PARTIAL_PASS" if sum(gates.values()) >= 6 else "HOLD")

    summary = {
        "schema_version": "cortex.tracelab.v0_5.o2_dihedral.v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "train_depths": [0, 1, 2, 3],
        "zeroshot_eval_depths": [4, 6, 8, 10, 12, 16],
        "zero_L_ge_4_training_exposure": True,
        "seeds": list(seeds),
        "steps_per_seed": steps,
        "deployed_seed": best_v5_seed,
        "total_runtime_seconds": round(time.perf_counter() - t_start, 2),
        "shortcut_audit": shortcuts,
        "aggregates": agg,
        "numpy_export": parity,
        "gates": gates,
        "verdict": verdict,
        "per_seed_results": all_records,
    }

    summary_file = out_path / "v0_5_summary.json"
    summary_file.write_text(_canonical_json(summary), encoding="utf-8")

    # Seal canonical SHA-256 manifest
    manifest = {
        "schema_version": "cortex.tracelab.v0_5.sha256.v1",
        "files": {
            "v0_5_summary.json": _sha256_file(summary_file),
            "cortex_georeasoner_v5.npz": _sha256_file(npz_path),
        },
    }
    (out_path / "SHA256.json").write_text(_canonical_json(manifest), encoding="utf-8")
    print(f"=== TraceLab v0.5 COMPLETE: verdict={verdict} ({summary['total_runtime_seconds']}s) ===", flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="TraceLab v0.5 O(2)/Dihedral D_4 Zero-Shot Runner")
    ap.add_argument("--out-dir", default="data/tracelab/v0_5")
    ap.add_argument("--steps", type=int, default=1800)
    ap.add_argument("--seeds", nargs="+", type=int, default=[501, 502, 503, 504, 505])
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()
    run_v05_campaign(out_dir=args.out_dir, seeds=tuple(args.seeds), steps=args.steps, workers=args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
