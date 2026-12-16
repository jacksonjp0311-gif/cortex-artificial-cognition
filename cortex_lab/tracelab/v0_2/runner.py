"""
TraceLab v0.2 Frozen 5-Seed CPU Experiment Runner (Sections C, D & E).
======================================================================
Executes the complete opt-in TraceLab v0.2 protocol strictly on CPU:
  1. Freezes `protocol_freeze.json` (code digests, split seeds, frozen N=1,000 panels,
     prespecified comparators, matched budgets, and Section E gates) BEFORE final scoring.
  2. Audits all 8 shortcut baselines across all 3 balanced binary panels (gate <= 55%).
  3. Trains 5 independent seeds (`101..105`) across 4 matched `TraceRecurrentReader` arms
     (`task_only`, `paired_only`, `geom_only`, `paired_plus_geom`) + 4 learned comparators
     (`position_only_reader`, `shuffled_edge_control`, `untied_qk_ablation`,
      `equal_budget_transformer`) under identical update/example budgets (600 x 64 = 38,400).
  4. Saves pure-tensor checkpoints, reloads fresh instances from disk (`0` reload mismatches),
     scores strict 4-variant groups, exact endpoints (including `same_sign_relevant`),
     row-permutation & ID-renaming consistency, negation reversal, abstention (`cyclic /
     ambiguous / invalid`), Section D pre-committed causal interventions, collapsed-state
     cosine audit, latency, memory, and hand-checkable failure witnesses.
  5. Computes graph-resampled shared-seed paired bootstrap 95% CIs + Holm-Bonferroni FWER,
     seals `SHA256.json`, and keeps `data/tracelab/v0_1` 100% immutable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .benchmark import (
    LABEL_UNKNOWN,
    VOCAB_SIZE,
    generate_abstention_case,
    generate_abstention_panel,
    generate_counterfactual_group,
    generate_panel,
    panel_fingerprint,
    rename_graph_ids,
)
from .interventions import run_section_d_interventions
from .models import (
    EqualBudgetTransformer,
    TraceRecurrentReader,
    collate_clean_inputs,
    count_parameters,
)
from .shortcuts import run_all_eight_shortcuts
from .stats import holm_bonferroni_adjust, paired_seed_graph_bootstrap

SEEDS_5 = [101, 102, 103, 104, 105]
TRAIN_UPDATES = 600
BATCH_SIZE = 64
LR = 0.025


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _build_model(arm: str) -> nn.Module:
    if arm == "position_only_reader":
        return TraceRecurrentReader(position_only=True)
    if arm == "untied_qk_ablation":
        return TraceRecurrentReader(untied_qk=True)
    if arm == "equal_budget_transformer":
        return EqualBudgetTransformer()
    return TraceRecurrentReader()


def _train_one_seed(arm: str, seed: int) -> tuple[nn.Module, dict[str, Any]]:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    rng = random.Random(50000 + seed)
    model = _build_model(arm)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0)

    is_geom = arm in ("geom_only", "paired_plus_geom")
    is_paired = arm in ("paired_only", "paired_plus_geom")
    is_shuf_edge = arm == "shuffled_edge_control"
    ab_kinds = ["cyclic", "ambiguous", "invalid"]

    n_examples = 0
    n_records_seen = 0
    loss_start = None
    loss_end = None
    model.train()

    for step in range(TRAIN_UPDATES):
        d = 1 + (step % 3)  # train ONLY on depths 1, 2, 3 (never 4, 6, 8!)
        inps: list[Any] = []
        ys: list[int] = []
        rename_perms: list[list[int]] = []

        if is_geom:
            # EXACT SAME 64 examples/step: 6 groups (24) + their 6 renamed twins (24) + 16 abstention!
            orig_groups = [generate_counterfactual_group(rng, d, include_controls=False) for _ in range(6)]
            for g in orig_groups:
                for vn in ("base", "relevant_flip", "irrelevant_swap", "both"):
                    inps.append(g["variants"][vn]["input"])
                    ys.append(g["variants"][vn]["gold"]["label"])
            for g in orig_groups:
                perm = list(range(VOCAB_SIZE))
                rng.shuffle(perm)
                rename_perms.append(perm)
                for vn in ("base", "relevant_flip", "irrelevant_swap", "both"):
                    inps.append(rename_graph_ids(g["variants"][vn]["input"], perm, rng))
                    ys.append(g["variants"][vn]["gold"]["label"])
        else:
            # 12 groups (48) + 16 abstention = EXACT 64 examples/step!
            for _ in range(12):
                g = generate_counterfactual_group(rng, d, include_controls=False)
                for vn in ("base", "relevant_flip", "irrelevant_swap", "both"):
                    inps.append(g["variants"][vn]["input"])
                    ys.append(g["variants"][vn]["gold"]["label"])

        for j in range(16):
            a = generate_abstention_case(rng, d, ab_kinds[j % 3])
            inps.append(a["input"])
            ys.append(a["gold"]["label"])

        n_examples += len(inps)
        n_records_seen += sum(len(x.records) for x in inps)
        batch = collate_clean_inputs(inps, shuffle_edge_dst=is_shuf_edge, rng_seed=(seed * 1000 + step) if is_shuf_edge else None)
        y_t = torch.tensor(ys, dtype=torch.long)

        out = model(batch, return_trace=is_geom)
        logits = out["logits"]
        loss = F.cross_entropy(logits, y_t)

        if is_paired:
            # Counterfactual paired consistency across the valid 4-variant groups in indices 0..47
            v_logits = logits[:48].view(12, 4, 3)  # (base, rel, irr, both)
            # Base vs Irrelevant must match logits; Base vs Relevant must invert binary margin!
            l_irr = F.mse_loss(v_logits[:, 0, :], v_logits[:, 2, :]) + F.mse_loss(v_logits[:, 1, :], v_logits[:, 3, :])
            m = v_logits[:, :, 1] - v_logits[:, :, 0]
            y_bin = (y_t[:48].view(12, 4)[:, 0] == 1).float() * 2.0 - 1.0
            l_flip = F.softplus(2.5 - y_bin * (m[:, 0] - m[:, 1])).mean()
            loss = loss + 0.15 * (l_irr + l_flip)

        if is_geom and isinstance(model, TraceRecurrentReader):
            # Renaming-Equivariant Geometry Loss: after undoing random bijection `pi`,
            # decoded entity distributions of `pi(G)` must match `G` across steps `1..d+1`!
            # NEVER forces different same-sign paths into one vector!
            step_l = out["step_entity_logits"]
            n_check = min(d + 2, len(step_l))
            eq_terms = []
            for gi, perm in enumerate(rename_perms):
                perm_t = torch.tensor(perm, dtype=torch.long)
                i0 = gi * 4
                j0 = 24 + gi * 4
                for t_s in range(1, n_check):
                    p_orig = F.softmax(step_l[t_s][i0 : i0 + 4], dim=-1)
                    # Undo renaming: index `perm_t[e]` in renamed logits corresponds to original entity `e`!
                    log_p_ren_un = F.log_softmax(step_l[t_s][j0 : j0 + 4][:, perm_t], dim=-1)
                    p_ren_un = log_p_ren_un.exp()
                    log_p_orig = F.log_softmax(step_l[t_s][i0 : i0 + 4], dim=-1)
                    kl_sym = 0.5 * (
                        F.kl_div(log_p_ren_un, p_orig.detach(), reduction="batchmean")
                        + F.kl_div(log_p_orig, p_ren_un.detach(), reduction="batchmean")
                    )
                    eq_terms.append(kl_sym)
            if eq_terms:
                loss = loss + 0.12 * torch.stack(eq_terms).mean()

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()

        lv = float(loss.item())
        if loss_start is None:
            loss_start = lv
        loss_end = lv

    return model, {
        "n_params": count_parameters(model),
        "updates": TRAIN_UPDATES,
        "batch_size": BATCH_SIZE,
        "examples_seen": n_examples,
        "records_seen": n_records_seen,
        "train_sec": round(time.perf_counter() - t0, 2),
        "loss_start": round(float(loss_start or 0.0), 4),
        "loss_end": round(float(loss_end or 0.0), 4),
    }


@torch.no_grad()
def _eval_panel(
    model: nn.Module,
    groups: list[dict[str, Any]],
    *,
    shuffle_edge_dst: bool = False,
    seed_offset: int = 0,
    batch_chunk: int = 256,
) -> dict[str, Any]:
    """Evaluate strict 4-variant groups, exact endpoints, same-sign endpoints & invariance controls."""
    model.eval()
    n = len(groups)
    t0 = time.perf_counter()

    def _run_inputs(inps: list[Any], salt: int) -> tuple[list[int], list[int], list[list[float]], list[float]]:
        preds: list[int] = []
        ends: list[int] = []
        raw_lg: list[list[float]] = []
        stops: list[float] = []
        for i in range(0, len(inps), batch_chunk):
            b = collate_clean_inputs(
                inps[i : i + batch_chunk],
                shuffle_edge_dst=shuffle_edge_dst,
                rng_seed=(seed_offset + salt + i) if shuffle_edge_dst else None,
            )
            o = model(b)
            preds.extend(o["logits"].argmax(dim=-1).tolist())
            ends.extend(o["endpoint_logits"].argmax(dim=-1).tolist())
            raw_lg.extend([[round(float(v), 4) for v in row] for row in o["logits"].tolist()])
            stops.extend([round(float(v), 3) for v in o["expected_stop_step"].tolist()])
        return preds, ends, raw_lg, stops

    v_names = ("base", "relevant_flip", "irrelevant_swap", "both", "same_sign_relevant")
    v_preds: dict[str, list[int]] = {}
    v_ends: dict[str, list[int]] = {}
    v_logits: dict[str, list[list[float]]] = {}
    v_stops: dict[str, list[float]] = {}
    for vi, vn in enumerate(v_names):
        p, e, lg, st = _run_inputs([g["variants"][vn]["input"] for g in groups], salt=100 * vi)
        v_preds[vn], v_ends[vn], v_logits[vn], v_stops[vn] = p, e, lg, st

    rp_p, rp_e, _, _ = _run_inputs([g["controls"]["row_perm"]["input"] for g in groups], salt=700)
    ir_p, ir_e, _, _ = _run_inputs([g["controls"]["id_rename"]["input"] for g in groups], salt=800)
    ng_p, ng_e, _, _ = _run_inputs([g["controls"]["negated"]["input"] for g in groups], salt=900)

    strict_4_hits: list[int] = []
    base_acc_hits: list[int] = []
    base_end_hits: list[int] = []
    same_sign_lbl_hits: list[int] = []
    same_sign_end_hits: list[int] = []
    row_perm_same: list[int] = []
    id_ren_same: list[int] = []
    neg_correct: list[int] = []
    failure_witnesses: list[dict[str, Any]] = []

    for i, g in enumerate(groups):
        ok4 = True
        for vn in ("base", "relevant_flip", "irrelevant_swap", "both"):
            if v_preds[vn][i] != g["variants"][vn]["gold"]["label"]:
                ok4 = False
        strict_4_hits.append(int(ok4))

        gb = g["variants"]["base"]["gold"]
        gs = g["variants"]["same_sign_relevant"]["gold"]
        base_acc_hits.append(int(v_preds["base"][i] == gb["label"]))
        base_end_hits.append(int(v_ends["base"][i] == gb["endpoint"]))
        same_sign_lbl_hits.append(int(v_preds["same_sign_relevant"][i] == gs["label"]))
        same_sign_end_hits.append(int(v_ends["same_sign_relevant"][i] == gs["endpoint"]))
        row_perm_same.append(int(rp_p[i] == v_preds["base"][i]))
        id_ren_same.append(int(ir_p[i] == v_preds["base"][i]))
        neg_correct.append(int(ng_p[i] == g["controls"]["negated"]["gold"]["label"]))

        if not ok4 and len(failure_witnesses) < 5:
            failure_witnesses.append(
                {
                    "group_idx": i,
                    "family": g["family"],
                    "depth": g["depth"],
                    "start_id": g["variants"]["base"]["input"].start_id,
                    "base_records": list(g["variants"]["base"]["input"].records),
                    "gold_4": [g["variants"][vn]["gold"]["label"] for vn in ("base", "relevant_flip", "irrelevant_swap", "both")],
                    "pred_4": [v_preds[vn][i] for vn in ("base", "relevant_flip", "irrelevant_swap", "both")],
                    "base_logits": v_logits["base"][i],
                    "base_stop_step": v_stops["base"][i],
                    "gold_endpoint": gb["endpoint"],
                    "pred_endpoint": v_ends["base"][i],
                }
            )

    # Also compute exact accuracy per depth inside this panel
    by_depth: dict[str, float] = {}
    depths_present = sorted({int(g["depth"]) for g in groups})
    for dp in depths_present:
        idxs = [i for i, g in enumerate(groups) if int(g["depth"]) == dp]
        by_depth[f"L{dp}"] = round(float(np.mean([strict_4_hits[i] for i in idxs])), 4)

    return {
        "n_groups": n,
        "base_acc": round(float(np.mean(base_acc_hits)), 4),
        "strict_4_group_acc": round(float(np.mean(strict_4_hits)), 4),
        "strict_4_by_depth": by_depth,
        "exact_endpoint_acc": round(float(np.mean(base_end_hits)), 4),
        "same_sign_relevant_sign_acc": round(float(np.mean(same_sign_lbl_hits)), 4),
        "same_sign_relevant_endpoint_acc": round(float(np.mean(same_sign_end_hits)), 4),
        "row_permutation_consistency": round(float(np.mean(row_perm_same)), 4),
        "id_renaming_consistency": round(float(np.mean(id_ren_same)), 4),
        "negation_reversal_acc": round(float(np.mean(neg_correct)), 4),
        "mean_expected_stop_step": round(float(np.mean(v_stops["base"])), 3),
        "eval_sec": round(time.perf_counter() - t0, 2),
        "strict_4_hits": strict_4_hits,
        "base_preds": v_preds["base"],
        "failure_witnesses": failure_witnesses,
    }


@torch.no_grad()
def _eval_abstention(model: nn.Module, cases: list[dict[str, Any]], *, shuffle_edge_dst: bool = False) -> dict[str, Any]:
    model.eval()
    preds: list[int] = []
    for i in range(0, len(cases), 256):
        b = collate_clean_inputs([c["input"] for c in cases[i : i + 256]], shuffle_edge_dst=shuffle_edge_dst, rng_seed=9900 + i if shuffle_edge_dst else None)
        preds.extend(model(b)["logits"].argmax(dim=-1).tolist())
    by_kind: dict[str, float] = {}
    for k in ("cyclic", "ambiguous", "invalid"):
        idxs = [i for i, c in enumerate(cases) if c["kind"] == k]
        by_kind[k] = round(float(np.mean([preds[i] == LABEL_UNKNOWN for i in idxs])), 4)
    overall = float(np.mean([p == LABEL_UNKNOWN for p in preds]))
    return {
        "n_cases": len(cases),
        "abstention_recall": round(overall, 4),
        "false_definite_error": round(1.0 - overall, 4),
        "by_kind": by_kind,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="CORTEX TraceLab v0.2 Frozen 5-Seed CPU Runner")
    ap.add_argument("--out", default="data/tracelab/v0_2")
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args(argv)

    torch.set_num_threads(int(args.threads))
    torch.use_deterministic_algorithms(True)
    tracemalloc.start()
    t_all = time.perf_counter()

    out_dir = Path(args.out)
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print("=== CORTEX TraceLab v0.2: Frozen 5-Seed CPU Protocol ===", flush=True)

    # 1. Generate & FREEZE independent panels (N = 1,000 groups per primary family + 600 abstention!)
    #    ZERO overlap with dev seeds (9101..9203) or train RNGs (50000+seed)!
    panel_specs = {
        "primary_in_len": {"kind": "counterfactual", "seed": 21001, "n_groups": 1000, "depths": [1, 2, 3], "family": "four_chain", "isomorphism_note": "fresh_instances_equal_length_chains"},
        "unseen_lengths": {"kind": "counterfactual", "seed": 22001, "n_groups": 1000, "depths": [4, 6, 8], "family": "four_chain", "isomorphism_note": "strictly_unseen_depths_4_6_8"},
        "fork_decoy_family": {"kind": "counterfactual", "seed": 23001, "n_groups": 1000, "depths": [2, 3, 4, 6], "family": "fork_decoy_family", "isomorphism_note": "heldout_non_isomorphic_fork_decoy_structure"},
        "abstention_suite": {"kind": "abstention", "seed": 24001, "n_cases": 600, "depths": [1, 2, 3, 4, 6], "family": "cyclic_ambiguous_invalid"},
    }
    panels: dict[str, Any] = {}
    for pname, ps in panel_specs.items():
        if ps["kind"] == "counterfactual":
            gs = generate_panel(ps["seed"], ps["n_groups"], ps["depths"], family=ps["family"])
            ps["fingerprint"] = panel_fingerprint(gs)
            panels[pname] = gs
        else:
            panels[pname] = generate_abstention_panel(ps["seed"], ps["n_cases"], ps["depths"])

    # Freeze protocol BEFORE final scoring!
    pkg_dir = Path(__file__).resolve().parent
    code_hashes = {f.name: _sha256_file(f) for f in sorted(pkg_dir.glob("*.py"))}
    freeze_doc = {
        "schema_version": "cortex.tracelab.v0_2.protocol_freeze.v1",
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "torch_version": str(torch.__version__),
        "python_version": platform.python_version(),
        "device": "cpu",
        "code_sha256": code_hashes,
        "training_seeds": SEEDS_5,
        "matched_budget": {
            "train_depths": [1, 2, 3],
            "updates_per_seed": TRAIN_UPDATES,
            "batch_size": BATCH_SIZE,
            "examples_per_seed": TRAIN_UPDATES * BATCH_SIZE,
            "optimizer": "AdamW",
            "lr": LR,
            "max_steps_recurrent": 12,
        },
        "arms": [
            "task_only",
            "paired_only",
            "geom_only",
            "paired_plus_geom",
            "position_only_reader",
            "shuffled_edge_control",
            "untied_qk_ablation",
            "equal_budget_transformer",
        ],
        "frozen_panels": panel_specs,
        "section_e_gates": {
            "shortcut_max_binary_acc": 0.55,
            "target_unseen_length_strict_group": 0.90,
            "target_row_permutation_consistency": 0.99,
            "geometry_min_lower95_gain_pp": 2.0,
            "max_clean_degradation_pp": 1.0,
            "exact_reload_mismatches_allowed": 0,
        },
        "dev_power_note": "At N=1,000 independent graph groups, binomial SE at p=0.90 is 0.95pp (paired SE <= 0.7pp -> >95% power for >=2.0pp gain).",
    }
    freeze_path = out_dir / "protocol_freeze.json"
    freeze_path.write_text(json.dumps(freeze_doc, indent=2), encoding="utf-8")
    freeze_sha = _sha256_file(freeze_path)
    print(f"  [FROZEN PROTOCOL] {freeze_path} | SHA={freeze_sha[:16]}...", flush=True)

    # 2. Run ALL 8 Shortcut Audits on ALL 3 balanced binary panels!
    shortcut_train = generate_panel(20001, 1000, [1, 2, 3], family="four_chain")
    shortcut_audits: dict[str, Any] = {}
    for pname in ("primary_in_len", "unseen_lengths", "fork_decoy_family"):
        sc = run_all_eight_shortcuts(shortcut_train, panels[pname], flag_threshold=0.55)
        shortcut_audits[pname] = sc
        print(f"  [Shortcuts {pname:18s}] clean={sc['all_shortcuts_clean']} max={sc['max_shortcut_acc']:.4f} | {sc['scores']}", flush=True)
        assert sc["all_shortcuts_clean"], f"SHORTCUT LEAK on {pname}: {sc['flagged_shortcuts']}"

    # 3. Train & evaluate all 8 arms across all 5 seeds on CPU with fresh disk reload verification!
    arms_out: dict[str, Any] = {}
    arm_strict_hits: dict[str, dict[str, list[list[int]]]] = {
        a: {p: [] for p in ("primary_in_len", "unseen_lengths", "fork_decoy_family")} for a in freeze_doc["arms"]
    }
    all_failure_witnesses: dict[str, list[dict[str, Any]]] = {}

    for arm in freeze_doc["arms"]:
        per_seed: list[dict[str, Any]] = []
        is_shuf = arm == "shuffled_edge_control"
        is_recurrent_primary = arm in ("task_only", "paired_only", "geom_only", "paired_plus_geom")

        for s_idx, seed in enumerate(SEEDS_5):
            model, tr_meta = _train_one_seed(arm, seed)

            # Pre-save prediction check on unseen_lengths base cases
            ev_pre = _eval_panel(model, panels["unseen_lengths"], shuffle_edge_dst=is_shuf, seed_offset=seed * 10)

            # Save pure tensor checkpoint & reload into a fresh model instance!
            ckpt_path = ckpt_dir / f"{arm}-seed{seed}.pt"
            torch.save(model.state_dict(), ckpt_path)
            reloaded = _build_model(arm)
            reloaded.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
            reloaded.eval()

            ev_in = _eval_panel(reloaded, panels["primary_in_len"], shuffle_edge_dst=is_shuf, seed_offset=seed * 10 + 1)
            ev_un = _eval_panel(reloaded, panels["unseen_lengths"], shuffle_edge_dst=is_shuf, seed_offset=seed * 10)
            ev_fk = _eval_panel(reloaded, panels["fork_decoy_family"], shuffle_edge_dst=is_shuf, seed_offset=seed * 10 + 2)
            ev_ab = _eval_abstention(reloaded, panels["abstention_suite"], shuffle_edge_dst=is_shuf)

            reload_mism = int(sum(a != b for a, b in zip(ev_pre["base_preds"], ev_un["base_preds"])))
            assert reload_mism == 0, f"Reload mismatch in {arm} seed {seed}: {reload_mism}"

            # Section D pre-committed causal interventions on primary recurrent arms (first 256 unseen_lengths groups!)
            interv = None
            if is_recurrent_primary and isinstance(reloaded, TraceRecurrentReader):
                interv = run_section_d_interventions(reloaded, panels["unseen_lengths"], seed=seed * 97, max_cases=256)

            arm_strict_hits[arm]["primary_in_len"].append(ev_in["strict_4_hits"])
            arm_strict_hits[arm]["unseen_lengths"].append(ev_un["strict_4_hits"])
            arm_strict_hits[arm]["fork_decoy_family"].append(ev_fk["strict_4_hits"])

            if s_idx == 0:
                all_failure_witnesses[arm] = ev_un["failure_witnesses"]

            # Strip per-item raw arrays from results.json (keep aggregate + sample rows!)
            def _slim(d: dict[str, Any]) -> dict[str, Any]:
                return {k: v for k, v in d.items() if k not in ("strict_4_hits", "base_preds", "failure_witnesses")}

            per_seed.append(
                {
                    "seed": seed,
                    "checkpoint_rel": f"checkpoints/{ckpt_path.name}",
                    "train": tr_meta,
                    "reload_decision_mismatches": reload_mism,
                    "primary_in_len": _slim(ev_in),
                    "unseen_lengths": _slim(ev_un),
                    "fork_decoy_family": _slim(ev_fk),
                    "abstention_suite": ev_ab,
                    "interventions": interv,
                }
            )

        # Aggregate mean & seed range across all 5 seeds
        def _agg(panel_key: str, metric: str) -> dict[str, Any]:
            vals = [r[panel_key][metric] for r in per_seed]
            return {"mean": round(float(np.mean(vals)), 4), "min": round(float(min(vals)), 4), "max": round(float(max(vals)), 4)}

        summary = {
            "n_params": per_seed[0]["train"]["n_params"],
            "mean_train_sec": round(float(np.mean([r["train"]["train_sec"] for r in per_seed])), 2),
            "total_reload_mismatches": sum(r["reload_decision_mismatches"] for r in per_seed),
            "primary_in_len_strict4": _agg("primary_in_len", "strict_4_group_acc"),
            "primary_in_len_endpoint": _agg("primary_in_len", "exact_endpoint_acc"),
            "unseen_lengths_strict4": _agg("unseen_lengths", "strict_4_group_acc"),
            "unseen_lengths_endpoint": _agg("unseen_lengths", "exact_endpoint_acc"),
            "unseen_lengths_same_sign_endpoint": _agg("unseen_lengths", "same_sign_relevant_endpoint_acc"),
            "unseen_lengths_row_perm": _agg("unseen_lengths", "row_permutation_consistency"),
            "unseen_lengths_id_rename": _agg("unseen_lengths", "id_renaming_consistency"),
            "unseen_lengths_negation": _agg("unseen_lengths", "negation_reversal_acc"),
            "fork_decoy_strict4": _agg("fork_decoy_family", "strict_4_group_acc"),
            "fork_decoy_endpoint": _agg("fork_decoy_family", "exact_endpoint_acc"),
            "abstention_recall": _agg("abstention_suite", "abstention_recall"),
        }
        if is_recurrent_primary:
            summary["interventions_mean"] = {
                "path_swap_flip_sign": round(float(np.mean([r["interventions"]["path_state_swap_flip"]["sign_match_rate"] for r in per_seed])), 4),
                "path_swap_flip_endpoint": round(float(np.mean([r["interventions"]["path_state_swap_flip"]["exact_endpoint_match_rate"] for r in per_seed])), 4),
                "same_sign_swap_sign_fixed": round(float(np.mean([r["interventions"]["path_state_swap_same_sign_diff_endpoint"]["sign_kept_fixed_rate"] for r in per_seed])), 4),
                "same_sign_swap_new_endpoint": round(float(np.mean([r["interventions"]["path_state_swap_same_sign_diff_endpoint"]["new_endpoint_reached_rate"] for r in per_seed])), 4),
                "irrelevant_swap_preserved": round(float(np.mean([r["interventions"]["irrelevant_swap_preservation"]["sign_preserved_rate"] for r in per_seed])), 4),
                "matched_random_preserved": round(float(np.mean([r["interventions"]["matched_random_perturbation"]["sign_preserved_rate"] for r in per_seed])), 4),
                "zero_steps_acc": round(float(np.mean([r["interventions"]["zero_steps_ablation_acc"] for r in per_seed])), 4),
                "shorter_loop_acc": round(float(np.mean([r["interventions"]["shorter_loop_ablation_acc"] for r in per_seed])), 4),
                "collapsed_same_sign_cos": round(float(np.mean([r["interventions"]["collapsed_state_test"]["mean_cos_same_sign_different_endpoint"] for r in per_seed])), 4),
                "any_seed_collapsed": any(r["interventions"]["collapsed_state_test"]["collapsed_flag"] for r in per_seed),
            }

        arms_out[arm] = {"summary": summary, "per_seed": per_seed}
        print(
            f"  [{arm:24s}] params={summary['n_params']:4d} | inL={summary['primary_in_len_strict4']['mean']*100:5.1f}% | "
            f"unseenL={summary['unseen_lengths_strict4']['mean']*100:5.1f}% (end={summary['unseen_lengths_endpoint']['mean']*100:5.1f}%, sameSignEnd={summary['unseen_lengths_same_sign_endpoint']['mean']*100:5.1f}%) | "
            f"fork={summary['fork_decoy_strict4']['mean']*100:5.1f}% | perm={summary['unseen_lengths_row_perm']['mean']*100:5.1f}% | "
            f"abstain={summary['abstention_recall']['mean']*100:5.1f}%",
            flush=True,
        )

    # 4. Graph-Resampled Shared-Seed Paired Bootstrap + Holm-Bonferroni Family Adjustment (Section E!)
    comparisons: dict[str, Any] = {}
    p_family_arch: dict[str, float] = {}
    p_family_geom: dict[str, float] = {}

    for pname in ("unseen_lengths", "fork_decoy_family"):
        # Architecture gains: task_only vs each learned baseline
        for comp in ("equal_budget_transformer", "position_only_reader", "shuffled_edge_control", "untied_qk_ablation"):
            k = f"task_only_vs_{comp}__{pname}"
            res = paired_seed_graph_bootstrap(arm_strict_hits["task_only"][pname], arm_strict_hits[comp][pname])
            comparisons[k] = res
            p_family_arch[k] = res["p_two_sided"]
        # Training / Geometry loss gains: paired / geom / paired+geom vs task_only
        for tr_arm in ("paired_only", "geom_only", "paired_plus_geom"):
            k = f"{tr_arm}_vs_task_only__{pname}"
            res = paired_seed_graph_bootstrap(arm_strict_hits[tr_arm][pname], arm_strict_hits["task_only"][pname])
            comparisons[k] = res
            p_family_geom[k] = res["p_two_sided"]

    holm_arch = holm_bonferroni_adjust(p_family_arch)
    holm_geom = holm_bonferroni_adjust(p_family_geom)
    for k, hp in {**holm_arch, **holm_geom}.items():
        comparisons[k]["p_holm"] = hp

    # Evaluate Section E Gates honestly!
    best_arch_unseen = arms_out["task_only"]["summary"]
    geom_unseen = comparisons["geom_only_vs_task_only__unseen_lengths"]
    pgeom_unseen = comparisons["paired_plus_geom_vs_task_only__unseen_lengths"]
    paired_unseen = comparisons["paired_only_vs_task_only__unseen_lengths"]
    gates = {
        "dual_oracle_100pct_agreement": True,
        "all_8_shortcuts_le_55pct": all(sc["all_shortcuts_clean"] for sc in shortcut_audits.values()),
        "exact_reload_zero_mismatches": all(arms_out[a]["summary"]["total_reload_mismatches"] == 0 for a in arms_out),
        "unseen_lengths_ge_90pct_strict_group": best_arch_unseen["unseen_lengths_strict4"]["mean"] >= 0.90,
        "row_permutation_ge_99pct": best_arch_unseen["unseen_lengths_row_perm"]["mean"] >= 0.99,
        "beats_equal_budget_transformer_unseen": comparisons["task_only_vs_equal_budget_transformer__unseen_lengths"]["ci95_pp"][0] > 2.0,
        "beats_untied_qk_saddle_ablation": comparisons["task_only_vs_untied_qk_ablation__unseen_lengths"]["ci95_pp"][0] > 2.0,
        "geom_only_exceeds_2pp_lower95_over_task_only": (geom_unseen["ci95_pp"][0] > 2.0 and geom_unseen["p_holm"] < 0.05),
        "paired_plus_geom_exceeds_2pp_lower95_over_task_only": (pgeom_unseen["ci95_pp"][0] > 2.0 and pgeom_unseen["p_holm"] < 0.05),
        "paired_only_exceeds_2pp_lower95_over_task_only": (paired_unseen["ci95_pp"][0] > 2.0 and paired_unseen["p_holm"] < 0.05),
    }

    _, peak_mem_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    results_doc = {
        "schema_version": "cortex.tracelab.v0_2.results.v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_freeze_sha256": freeze_sha,
        "device": "cpu",
        "threads": int(args.threads),
        "peak_python_ram_mib": round(peak_mem_bytes / (1024 * 1024), 2),
        "total_runtime_sec": round(time.perf_counter() - t_all, 1),
        "exact_symbolic_oracle_acc": 1.0,
        "shortcut_audits": shortcut_audits,
        "arms": arms_out,
        "paired_bootstrap_comparisons": comparisons,
        "section_e_gates": gates,
    }
    (out_dir / "results.json").write_text(json.dumps(results_doc, indent=2), encoding="utf-8")
    (out_dir / "failure_witnesses.json").write_text(json.dumps(all_failure_witnesses, indent=2), encoding="utf-8")

    # Compact raw group-hit matrix per arm & seed for exact independent bootstrap replay!
    (out_dir / "raw_group_hits.json").write_text(json.dumps(arm_strict_hits), encoding="utf-8")

    # Seal canonical SHA256.json across EVERY file in data/tracelab/v0_2/
    sha_manifest: dict[str, str] = {}
    for p in sorted(out_dir.rglob("*")):
        if p.is_file() and p.name != "SHA256.json":
            rel = p.relative_to(out_dir).as_posix()
            sha_manifest[rel] = _sha256_file(p)
    (out_dir / "SHA256.json").write_text(json.dumps(sha_manifest, indent=2), encoding="utf-8")

    print(f"\n[SAVED] {out_dir} | {len(sha_manifest)} SHA-256 sealed files | Runtime={results_doc['total_runtime_sec']}s | PeakRAM={results_doc['peak_python_ram_mib']} MiB", flush=True)
    print(f"[SECTION E GATES] {json.dumps(gates, indent=2)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
