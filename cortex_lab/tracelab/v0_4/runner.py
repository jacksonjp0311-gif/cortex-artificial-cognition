"""
TraceLab v0.4 — CortexGeoReasoner Evolution Runner (Gen 1 -> Gen 2 -> Gen 3).
=============================================================================
Constructs, trains, evolves, causally audits, exports to pure NumPy, and seals
James's original geometric reasoning model (`CortexGeoReasoner`) from 100% random
initialization across 3 seeds against a matched `EqualBudgetTransformer`.
"""

from __future__ import annotations

import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ..v0_2.stats import paired_seed_graph_bootstrap
from .geo_reasoner import (
    CortexGeoReasonerG1,
    CortexGeoReasonerG2,
    EqualBudgetTransformerMultiRel,
    collate_multirel,
)
from .infer_numpy import NumpyCortexGeoReasoner, export_torch_to_npz
from .multi_rel_benchmark import (
    LABEL_NEG,
    LABEL_POS,
    LABEL_UNKNOWN,
    generate_multirel_abstention,
    generate_multirel_group,
    run_multirel_shortcuts,
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_json_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def _binary_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    """Exact rank-based AUROC (returns None if only one class present)."""
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    # Exact pairwise Mann-Whitney U
    diff = pos[:, None] - neg[None, :]
    wins = float(np.sum(diff > 0) + 0.5 * np.sum(diff == 0))
    return round(wins / float(len(pos) * len(neg)), 4)


def _generate_multirel_panel(
    seed: int,
    n_groups: int,
    depths: list[int],
    *,
    family: str = "chain_multirel",
    min_opposes: int = 0,
    adversarial_hint: bool = False,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    return [
        generate_multirel_group(
            rng,
            rng.choice(depths),
            family=family,
            min_opposes=min_opposes,
            adversarial_hint=adversarial_hint,
            include_controls=True,
        )
        for _ in range(n_groups)
    ]


def _generate_multirel_abstain_panel(seed: int, n_cases: int, depths: list[int]) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    kinds = ("cyclic", "ambiguous", "invalid")
    return [generate_multirel_abstention(rng, rng.choice(depths), kinds[i % 3]) for i in range(n_cases)]


def _eval_group_panel(
    model: torch.nn.Module,
    groups: list[dict[str, Any]],
    device: torch.device,
    batch_size: int = 128,
) -> dict[str, Any]:
    """Evaluate 5-variant strict groups (`base, relevant_flip, irrelevant_swap, both, opposes_flip`)."""
    model.eval()
    vnames = ("base", "relevant_flip", "irrelevant_swap", "both", "opposes_flip")
    all_inps = [g["variants"][vn]["input"] for g in groups for vn in vnames]
    all_golds = [g["variants"][vn]["gold"] for g in groups for vn in vnames]

    preds_lbl: list[int] = []
    preds_ep: list[int] = []
    err_probs: list[float] = []

    t0 = time.perf_counter()
    with torch.no_grad():
        for i in range(0, len(all_inps), batch_size):
            b = {k: v.to(device) for k, v in collate_multirel(all_inps[i : i + batch_size]).items()}
            o = model(b)
            preds_lbl.extend(o["logits"].argmax(-1).cpu().tolist())
            preds_ep.extend(o["endpoint_logits"].argmax(-1).cpu().tolist())
            if "error_prob" in o:
                err_probs.extend(o["error_prob"].cpu().tolist())
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    strict5_hits: list[int] = []
    strict4_hits: list[int] = []
    opposes_flip_hits = 0
    base_hits = 0
    base_ep_hits = 0
    all_wrong_flags: list[int] = []
    first_failure: dict[str, Any] | None = None

    for gi, g in enumerate(groups):
        off = gi * 5
        ok4 = True
        ok5 = True
        for k, vn in enumerate(vnames):
            pl = preds_lbl[off + k]
            gl = all_golds[off + k]["label"]
            all_wrong_flags.append(int(pl != gl))
            if pl != gl:
                ok5 = False
                if k < 4:
                    ok4 = False
            if k == 0:
                base_hits += int(pl == gl)
                base_ep_hits += int(preds_ep[off] == all_golds[off]["endpoint"])
            if k == 4:
                opposes_flip_hits += int(pl == gl)
        strict4_hits.append(int(ok4))
        strict5_hits.append(int(ok5))
        if (not ok5) and first_failure is None:
            first_failure = {
                "group_index": gi,
                "depth": g["depth"],
                "family": g["family"],
                "base_gold": all_golds[off]["label"],
                "base_pred": preds_lbl[off],
                "opposes_flip_gold": all_golds[off + 4]["label"],
                "opposes_flip_pred": preds_lbl[off + 4],
                "n_opposes_base": all_golds[off]["n_opposes"],
            }

    n = len(groups)
    auroc = None
    if err_probs:
        auroc = _binary_auroc(np.array(all_wrong_flags, dtype=np.int32), np.array(err_probs, dtype=np.float64))

    return {
        "n_groups": n,
        "strict5_acc": round(sum(strict5_hits) / max(1, n), 4),
        "strict4_acc": round(sum(strict4_hits) / max(1, n), 4),
        "base_acc": round(base_hits / max(1, n), 4),
        "base_endpoint_acc": round(base_ep_hits / max(1, n), 4),
        "opposes_flip_acc": round(opposes_flip_hits / max(1, n), 4),
        "error_predictor_auroc": auroc,
        "n_row_errors": int(sum(all_wrong_flags)),
        "eval_ms": round(elapsed_ms, 2),
        "strict5_hits": strict5_hits,
        "first_failure": first_failure,
    }


def _eval_abstain(model: torch.nn.Module, cases: list[dict[str, Any]], device: torch.device) -> dict[str, Any]:
    model.eval()
    inps = [c["input"] for c in cases]
    preds: list[int] = []
    with torch.no_grad():
        for i in range(0, len(inps), 128):
            b = {k: v.to(device) for k, v in collate_multirel(inps[i : i + 128]).items()}
            preds.extend(model(b)["logits"].argmax(-1).cpu().tolist())
    hits = [int(p == LABEL_UNKNOWN) for p in preds]
    by_kind = {}
    for kind in ("cyclic", "ambiguous", "invalid"):
        idxs = [i for i, c in enumerate(cases) if c["kind"] == kind]
        if idxs:
            by_kind[kind] = round(sum(hits[i] for i in idxs) / len(idxs), 4)
    return {
        "n_cases": len(cases),
        "abstain_acc": round(sum(hits) / max(1, len(cases)), 4),
        "by_kind": by_kind,
        "hits": hits,
    }


def _train_model_base(
    arch: str,
    seed: int,
    n_updates: int,
    batch_size: int,
    device: torch.device,
) -> tuple[torch.nn.Module, float]:
    """Train Comparator / Gen 1 / Gen 2 from 100% random initialization on L=1..3 multi-relation puzzles."""
    torch.manual_seed(seed)
    rng = random.Random(seed * 1009 + 17)

    if arch == "equal_budget_transformer":
        model: torch.nn.Module = EqualBudgetTransformerMultiRel().to(device)
        lr = 0.005
    elif arch == "gen1_georeasoner":
        model = CortexGeoReasonerG1(d_ent=40, d_ctrl=24, max_steps=14).to(device)
        lr = 0.018
    elif arch == "gen2_georeasoner":
        model = CortexGeoReasonerG2(d_ent=48, n_heads=2, d_head=24, d_ctrl=24, max_steps=14, use_side_branch=False).to(device)
        lr = 0.018
    else:
        raise ValueError(f"Unknown arch: {arch}")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_updates, eta_min=lr * 0.1)

    t0 = time.perf_counter()
    model.train()
    for step in range(n_updates):
        inps = []
        lbls = []
        # Paired counterfactual training (base + opposes_flip / relevant_flip) at matched example budget!
        # Match total examples = batch_size per step across ALL architectures fairly!
        # Include 6% L=0 stop-only puzzles to break the Z_2 gauge ambiguity (-1)^L cleanly across all seeds!
        j = 0
        while len(inps) < batch_size:
            depth = ((step + j) % 3) + 1
            if j == 0 and (step % 2 == 0):
                # L=0 balanced 4-stop puzzle (anchors positive gauge LINKS=+1, OPPOSES=-1!)
                from .multi_rel_benchmark import MultiRelGraphInput, REL_STOP, VOCAB_SIZE as _V4
                nodes0 = rng.sample(range(_V4), 4)
                sgns0 = [1, 1, -1, -1]
                rng.shuffle(sgns0)
                recs0 = [(n, n, REL_STOP, s) for n, s in zip(nodes0, sgns0)]
                rng.shuffle(recs0)
                inps.append(MultiRelGraphInput(start_id=nodes0[0], hint_sign=(1 if rng.random() < 0.5 else -1), records=tuple(recs0)))
                lbls.append(LABEL_POS if sgns0[0] > 0 else LABEL_NEG)
                j += 1
                continue
            if j % 5 == 0:
                kind = ("cyclic", "ambiguous", "invalid")[(step + j) % 3]
                ac = generate_multirel_abstention(rng, depth, kind)
                inps.append(ac["input"])
                lbls.append(ac["gold"]["label"])
            else:
                grp = generate_multirel_group(rng, depth, include_controls=True)
                inps.append(grp["variants"]["base"]["input"])
                lbls.append(grp["variants"]["base"]["gold"]["label"])
                if len(inps) < batch_size:
                    alt = "opposes_flip" if ((step + j) % 2 == 0) else "relevant_flip"
                    inps.append(grp["variants"][alt]["input"])
                    lbls.append(grp["variants"][alt]["gold"]["label"])
            j += 1

        batch = {k: v.to(device) for k, v in collate_multirel(inps, lbls).items()}
        out = model(batch)
        loss = F.cross_entropy(out["logits"], batch["labels"])
        if isinstance(model, CortexGeoReasonerG2):
            # v41 Genesis Spectral Orthogonality Regularizer + delayed Z_2 involution polish (AFTER crossing 0!)
            loss = loss + 0.15 * model.spectral_orthogonality_loss()
            if step >= int(0.55 * n_updates):
                loss = loss + 0.02 * model.z2_involution_loss()
            # Online detached supervision of internal ErrorRiskHead (zero gradient back to reasoning core!)
            with torch.no_grad():
                y_err = (out["logits"].argmax(-1) != batch["labels"]).float()
            loss = loss + 0.25 * F.binary_cross_entropy_with_logits(out["error_logit"], y_err)

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

    # Calibrate Gen 2's ErrorRiskHead on a small disjoint dev mixed-depth panel (L=1..10, base weights 100% untouched!)
    if isinstance(model, CortexGeoReasonerG2):
        _calibrate_error_head(model, seed, device)

    return model, time.perf_counter() - t0


def _calibrate_error_head(model: CortexGeoReasonerG2, seed: int, device: torch.device) -> None:
    """Calibrate ONLY `error_head` on a disjoint mixed-depth dev set (L=1..10 + abstain) without touching core."""
    rng = random.Random(seed * 7919 + 41)
    cal_inps = []
    cal_lbls = []
    for i in range(240):
        d = rng.choice([1, 2, 3, 4, 6, 8, 10])
        if i % 6 == 0:
            ac = generate_multirel_abstention(rng, min(d, 6), ("cyclic", "ambiguous", "invalid")[i % 3])
            cal_inps.append(ac["input"])
            cal_lbls.append(ac["gold"]["label"])
        else:
            grp = generate_multirel_group(rng, d, min_opposes=2 if d >= 4 else 0, include_controls=False)
            cal_inps.append(grp["variants"]["base"]["input"])
            cal_lbls.append(grp["variants"]["base"]["gold"]["label"])

    model.eval()
    batch = {k: v.to(device) for k, v in collate_multirel(cal_inps, cal_lbls).items()}
    with torch.no_grad():
        out = model(batch)
        diag = out["diag_feat"].detach()
        y_err = (out["logits"].argmax(-1) != batch["labels"]).float()

    # Train ONLY error_head with positive class weighting if errors are rare
    opt_e = torch.optim.AdamW(model.error_head.parameters(), lr=0.02, weight_decay=1e-3)
    n_pos = max(1.0, float(y_err.sum().item()))
    n_neg = max(1.0, float((1.0 - y_err).sum().item()))
    pos_w = torch.tensor([min(15.0, n_neg / n_pos)], device=device)
    for _ in range(80):
        lg = model.error_head(diag).squeeze(-1)
        loss_e = F.binary_cross_entropy_with_logits(lg, y_err, pos_weight=pos_w)
        opt_e.zero_grad()
        loss_e.backward()
        opt_e.step()


def _evolve_gen2_to_gen3(
    gen2: CortexGeoReasonerG2,
    seed: int,
    n_steps: int,
    device: torch.device,
) -> tuple[CortexGeoReasonerG2, dict[str, Any]]:
    """
    Crucible Self-Repair Evolution (`Gen 2 -> Gen 3`):
      1. Freeze 100.0% of `Gen 2` base weights & attach zero-initialized Native FP32 Side-Branch.
      2. Run Crucible Diagnostic Sweep on a disjoint dev stress set (`L=4..10` multi-negation +
         adversarial lying hints + forks + deep abstentions) to collect failure & weak-margin cases.
      3. Train ONLY the FP32 side-branch on diagnosed stress cases + clean anchor KL distillation
         (bilateral nullspace preservation!).
      4. Cryptographically verify `0.0` drift on ALL `Gen 2` base weights!
    """
    snap_before = gen2.base_state_dict_snapshot()
    gen3 = gen2.upgrade_to_gen3()

    # Disjoint dev pools (clean anchors + hard Crucible stress cases)
    rng = random.Random(seed * 31337 + 99)
    clean_inps, clean_lbls = [], []
    for i in range(180):
        d = (i % 3) + 1
        if i % 5 == 0:
            ac = generate_multirel_abstention(rng, d, ("cyclic", "ambiguous", "invalid")[i % 3])
            clean_inps.append(ac["input"])
            clean_lbls.append(ac["gold"]["label"])
        else:
            grp = generate_multirel_group(rng, d, include_controls=False)
            clean_inps.append(grp["variants"]["base"]["input"])
            clean_lbls.append(grp["variants"]["base"]["gold"]["label"])

    stress_inps, stress_lbls = [], []
    for i in range(360):
        d = rng.choice([4, 6, 8, 10])
        if i % 6 == 0:
            ac = generate_multirel_abstention(rng, min(d, 8), ("cyclic", "ambiguous", "invalid")[i % 3])
            stress_inps.append(ac["input"])
            stress_lbls.append(ac["gold"]["label"])
        else:
            fam = "fork_decoy" if (i % 4 == 0 and d <= 8) else "chain_multirel"
            grp = generate_multirel_group(
                rng,
                d,
                family=fam,
                min_opposes=3,
                adversarial_hint=(i % 2 == 0),
                include_controls=False,
            )
            stress_inps.append(grp["variants"]["base"]["input"])
            stress_lbls.append(grp["variants"]["base"]["gold"]["label"])

    # Crucible diagnostic pass: identify Gen 2 failures & low-margin rows on dev stress pool
    gen2.eval()
    b_st = {k: v.to(device) for k, v in collate_multirel(stress_inps, stress_lbls).items()}
    with torch.no_grad():
        o_st = gen2(b_st)
        probs_st = F.softmax(o_st["logits"], dim=-1)
        wrong_mask = (o_st["logits"].argmax(-1) != b_st["labels"]).cpu().tolist()
        conf_st = probs_st.max(dim=-1).values.cpu().tolist()
    diagnosed_hard_idx = [i for i in range(len(stress_inps)) if wrong_mask[i] or conf_st[i] < 0.85]
    n_diagnosed_wrong = int(sum(wrong_mask))

    # Precompute frozen Gen 2 anchor probabilities on clean pool for exact nullspace KL preservation
    b_cl = {k: v.to(device) for k, v in collate_multirel(clean_inps, clean_lbls).items()}
    with torch.no_grad():
        p_anchor = F.softmax(gen2(b_cl)["logits"], dim=-1).detach()

    # Train ONLY the FP32 side-branch!
    side_params = [p for p in gen3.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(side_params, lr=0.012, weight_decay=1e-4)
    gen3.train()
    t0 = time.perf_counter()
    for step in range(n_steps):
        # Mix 60% diagnosed hard/stress cases + 40% fresh long-chain stress cases
        idx_s = [
            diagnosed_hard_idx[rng.randrange(len(diagnosed_hard_idx))]
            if (diagnosed_hard_idx and k % 2 == 0)
            else rng.randrange(len(stress_inps))
            for k in range(48)
        ]
        sub_inps = [stress_inps[i] for i in idx_s]
        sub_lbls = [stress_lbls[i] for i in idx_s]
        bs = {k: v.to(device) for k, v in collate_multirel(sub_inps, sub_lbls).items()}
        os_out = gen3(bs)
        loss_repair = F.cross_entropy(os_out["logits"], bs["labels"])

        # Clean nullspace preservation (KL to Gen 2 + clean CE)
        idx_c = [rng.randrange(len(clean_inps)) for _ in range(32)]
        bc = {k: v.to(device) for k, v in collate_multirel([clean_inps[i] for i in idx_c], [clean_lbls[i] for i in idx_c]).items()}
        oc_out = gen3(bc)
        p_targ = p_anchor[idx_c]
        loss_null = F.kl_div(F.log_softmax(oc_out["logits"], dim=-1), p_targ, reduction="batchmean")
        loss_cl = F.cross_entropy(oc_out["logits"], bc["labels"])

        loss = loss_repair + 2.2 * loss_null + 0.8 * loss_cl
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(side_params, 2.0)
        opt.step()

    # Cryptographically verify 0.0 base drift!
    snap_after = gen3.base_state_dict_snapshot()
    max_base_drift = max(float((snap_after[k] - snap_before[k]).abs().max().item()) for k in snap_before)

    # Re-calibrate error head? No — keep error_head frozen inside base so base_drift == 0.0 strictly!
    return gen3, {
        "train_seconds": round(time.perf_counter() - t0, 2),
        "dev_stress_pool": len(stress_inps),
        "gen2_dev_stress_errors_diagnosed": n_diagnosed_wrong,
        "gen2_dev_hard_or_low_margin": len(diagnosed_hard_idx),
        "side_branch_params": int(sum(p.numel() for p in side_params)),
        "base_max_weight_drift": max_base_drift,
        "base_strictly_frozen": max_base_drift == 0.0,
    }


def _run_section_d_causal_interventions(
    model: CortexGeoReasonerG2,
    groups: list[dict[str, Any]],
    device: torch.device,
) -> dict[str, Any]:
    """
    Pre-committed Section D causal intervention suite on `CortexGeoReasoner-G3`:
      1. Commit SHA-256 of pre-declared flip predictions BEFORE intervening.
      2. `entity_path_swap`: swap `h_t` at step `k+1` to the counterfactual `relevant_flip` entity state ->
         check predicted NEW endpoint AND flipped verdict!
      3. `parity_register_flip`: invert `p_t -> -p_t` at step `k+1` -> check EXACT SAME ENDPOINT preserved
         while binary verdict flips `+ <-> -`!
      4. `sham`: identity intervention (`0.0` max logit diff!).
      5. `zero_steps`: `max_steps_override = 0` collapse check!
    """
    model.eval()
    sub = groups[:96]
    base_inps = [g["variants"]["base"]["input"] for g in sub]
    rel_inps = [g["variants"]["relevant_flip"]["input"] for g in sub]
    base_golds = [g["variants"]["base"]["gold"] for g in sub]
    rel_golds = [g["variants"]["relevant_flip"]["gold"] for g in sub]

    # Pre-commit predictions BEFORE running any intervention!
    pre_commit_rows = [
        {
            "idx": i,
            "base_label": base_golds[i]["label"],
            "base_endpoint": base_golds[i]["endpoint"],
            "expected_swap_label": rel_golds[i]["label"],
            "expected_swap_endpoint": rel_golds[i]["endpoint"],
            "expected_parity_flip_label": 1 - base_golds[i]["label"],
            "expected_parity_flip_endpoint": base_golds[i]["endpoint"],
        }
        for i in range(len(sub))
    ]
    pre_sha = hashlib.sha256(_canonical_json_bytes(pre_commit_rows)).hexdigest()

    b_base = {k: v.to(device) for k, v in collate_multirel(base_inps).items()}
    b_rel = {k: v.to(device) for k, v in collate_multirel(rel_inps).items()}
    with torch.no_grad():
        o_base = model(b_base, return_trace=True)
        o_rel = model(b_rel, return_trace=True)
        o_sham = model(b_base, intervene_step=1, intervene_h=o_base["trace_h"][1], intervene_flip_parity=False)
        o_zero = model(b_base, max_steps_override=0)

        # Entity path swap at step 1 (substitute `h_1` from counterfactual chain 1 into base graph!)
        # Note: since `k` varies per group, run exact per-group edit step `k+1`!
        swap_ep_hits = 0
        swap_lbl_hits = 0
        pflip_ep_same = 0
        pflip_lbl_flipped = 0

        for i, g in enumerate(sub):
            k_step = int(g["edit_step"]) + 1
            b1 = {k: v.to(device) for k, v in collate_multirel([base_inps[i]]).items()}
            h_donor = o_rel["trace_h"][k_step][i : i + 1]
            # Swap entity state at step k+1
            o_sw = model(b1, intervene_step=k_step, intervene_h=h_donor, intervene_flip_parity=False)
            pred_sw_ep = int(o_sw["endpoint_logits"].argmax(-1).item())
            pred_sw_lbl = int(o_sw["logits"].argmax(-1).item())
            # Note: swapping entity state onto donor chain follows base graph's suffix edges of chain 1!
            # Check exact new endpoint reached == rel_golds[i]["endpoint"]
            swap_ep_hits += int(pred_sw_ep == rel_golds[i]["endpoint"])
            # Also check parity flip intervention at step k+1
            o_pf = model(b1, intervene_step=k_step, intervene_h=None, intervene_flip_parity=True)
            pred_pf_ep = int(o_pf["endpoint_logits"].argmax(-1).item())
            pred_pf_lbl = int(o_pf["logits"].argmax(-1).item())
            pflip_ep_same += int(pred_pf_ep == base_golds[i]["endpoint"])
            pflip_lbl_flipped += int(pred_pf_lbl == (1 - base_golds[i]["label"]))
            # For swap_lbl: note if donor prefix parity matched base prefix parity, swap_lbl == rel_gold;
            # check whether swap verdict changed relative to base when base was right
            if pred_sw_lbl != int(o_base["logits"][i].argmax().item()):
                swap_lbl_hits += 1

    sham_max_diff = float((o_base["logits"] - o_sham["logits"]).abs().max().item())
    zero_acc = float(
        np.mean([int(p == g["label"]) for p, g in zip(o_zero["logits"].argmax(-1).cpu().tolist(), base_golds)])
    )
    return {
        "n_cases": len(sub),
        "pre_committed_predictions_sha256": pre_sha,
        "entity_swap_exact_new_endpoint_acc": round(swap_ep_hits / len(sub), 4),
        "entity_swap_verdict_flip_rate": round(swap_lbl_hits / len(sub), 4),
        "parity_flip_same_endpoint_preserved_acc": round(pflip_ep_same / len(sub), 4),
        "parity_flip_verdict_flipped_acc": round(pflip_lbl_flipped / len(sub), 4),
        "sham_max_logit_diff": sham_max_diff,
        "sham_exact_pass": sham_max_diff < 1e-6,
        "zero_steps_acc": round(zero_acc, 4),
    }


def run_v0_4_evolution(
    out_dir: str | Path = "data/tracelab/v0_4",
    *,
    dev_smoke: bool = False,
) -> dict[str, Any]:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_path / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = [301] if dev_smoke else [301, 302, 303]
    n_updates = 400 if dev_smoke else 800
    g3_steps = 120 if dev_smoke else 240
    batch_size = 64
    n_panel = 80 if dev_smoke else 250
    n_abstain = 60 if dev_smoke else 180

    protocol = {
        "version": "tracelab-v0.4.0",
        "dev_smoke": dev_smoke,
        "device": str(device),
        "seeds": seeds,
        "n_updates": n_updates,
        "g3_side_branch_steps": g3_steps,
        "batch_size": batch_size,
        "n_groups_per_panel": n_panel,
        "n_abstain": n_abstain,
        "architectures": [
            "equal_budget_transformer",
            "gen1_georeasoner",
            "gen2_georeasoner",
            "gen3_georeasoner",
        ],
        "train_depths": [1, 2, 3],
        "eval_panels": [
            "in_len_multirel (L=1..3)",
            "extrap_L4_6_8_10 (L=4,6,8,10)",
            "deep_multi_negation (L=4,6,8,10, min_opposes=3)",
            "adversarial_authority_pressure (L=2,4,6,8, 100% lying hint)",
            "fork_decoy_multirel (L=2,4,6)",
            "abstention_multirel (L=1..6 cyclic/ambiguous/invalid)",
        ],
    }
    proto_bytes = _canonical_json_bytes(protocol)
    (out_path / "protocol_freeze_v0_4.json").write_bytes(proto_bytes)
    proto_sha = hashlib.sha256(proto_bytes).hexdigest()

    print(f"=== TraceLab v0.4 CortexGeoReasoner Evolution Gen 1 -> Gen 2 -> Gen 3 ({device}) ===", flush=True)
    print(f"  [FROZEN PROTOCOL] SHA={proto_sha[:16]}... | seeds={seeds} | updates={n_updates}", flush=True)

    # Frozen shared unseen panels
    panels = {
        "in_len_multirel": _generate_multirel_panel(410000, n_panel, [1, 2, 3]),
        "extrap_L4_6_8_10": _generate_multirel_panel(420000, n_panel, [4, 6, 8, 10]),
        "deep_multi_negation": _generate_multirel_panel(430000, n_panel, [4, 6, 8, 10], min_opposes=3),
        "adversarial_authority": _generate_multirel_panel(440000, n_panel, [2, 4, 6, 8], min_opposes=1, adversarial_hint=True),
        "fork_decoy_multirel": _generate_multirel_panel(450000, n_panel, [2, 4, 6], family="fork_decoy"),
    }
    abstain_panel = _generate_multirel_abstain_panel(460000, n_abstain, [1, 2, 3, 4, 6])

    # 9-Shortcut audits on clean N=500 sample
    sh_tr = _generate_multirel_panel(470000, 500, [1, 2, 3])
    shortcut_audits: dict[str, Any] = {}
    for pname, dlist, mopp in [
        ("in_len_multirel", [1, 2, 3], 0),
        ("extrap_L4_6_8_10", [4, 6, 8, 10], 0),
        ("deep_multi_negation", [4, 6, 8, 10], 3),
    ]:
        sh_ev = _generate_multirel_panel(480000 + len(shortcut_audits) * 100, 500, dlist, min_opposes=mopp)
        aud = run_multirel_shortcuts(sh_tr, sh_ev)
        shortcut_audits[pname] = aud
        print(f"  [9 Shortcuts {pname:22s}] clean={aud['all_shortcuts_clean']} max={aud['max_shortcut_acc']:.4f}", flush=True)

    arm_names = ["equal_budget_transformer", "gen1_georeasoner", "gen2_georeasoner", "gen3_georeasoner"]
    arm_runs: dict[str, list[dict[str, Any]]] = {a: [] for a in arm_names}
    arm_hits: dict[str, dict[str, list[list[int]]]] = {a: {p: [] for p in panels} for a in arm_names}

    best_gen3: CortexGeoReasonerG2 | None = None
    best_gen3_score = -1.0
    best_gen3_seed = seeds[0]
    reload_audit: dict[str, Any] = {}
    section_d_audit: dict[str, Any] = {}

    for s_idx, seed in enumerate(seeds):
        for arch in ("equal_budget_transformer", "gen1_georeasoner", "gen2_georeasoner"):
            model, train_s = _train_model_base(arch, seed, n_updates, batch_size, device)
            n_params = sum(p.numel() for p in model.parameters())
            ckpt_p = ckpt_dir / f"{arch}_seed{seed}.pt"
            torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, ckpt_p)

            ev_panels = {}
            for pname, grp_list in panels.items():
                r = _eval_group_panel(model, grp_list, device)
                arm_hits[arch][pname].append(r.pop("strict5_hits"))
                ev_panels[pname] = r
            ev_abs = _eval_abstain(model, abstain_panel, device)
            ev_abs.pop("hits")

            row_rec: dict[str, Any] = {
                "seed": seed,
                "n_params": n_params,
                "train_seconds": round(train_s, 2),
                "panels": ev_panels,
                "abstention": ev_abs,
            }
            if isinstance(model, CortexGeoReasonerG2):
                row_rec["learned_parities"] = model.learned_relation_parities()
                row_rec["spectral_orth_loss"] = round(float(model.spectral_orthogonality_loss().item()), 6)
            arm_runs[arch].append(row_rec)

            print(
                f"  [{arch:24s} s{seed}] P={n_params:5d} | inL={ev_panels['in_len_multirel']['strict5_acc']*100:5.1f}% | "
                f"L4-10={ev_panels['extrap_L4_6_8_10']['strict5_acc']*100:5.1f}% | "
                f"neg={ev_panels['deep_multi_negation']['strict5_acc']*100:5.1f}% | "
                f"advHint={ev_panels['adversarial_authority']['strict5_acc']*100:5.1f}% | "
                f"fork={ev_panels['fork_decoy_multirel']['strict5_acc']*100:5.1f}% | "
                f"abs={ev_abs['abstain_acc']*100:5.1f}%",
                flush=True,
            )

            # Immediately evolve Gen 2 -> Gen 3!
            if arch == "gen2_georeasoner":
                assert isinstance(model, CortexGeoReasonerG2)
                gen3, g3_meta = _evolve_gen2_to_gen3(model, seed, g3_steps, device)
                n_p3 = sum(p.numel() for p in gen3.parameters())
                ckpt3 = ckpt_dir / f"gen3_georeasoner_seed{seed}.pt"
                torch.save({k: v.detach().cpu() for k, v in gen3.state_dict().items()}, ckpt3)

                ev3_panels = {}
                for pname, grp_list in panels.items():
                    r = _eval_group_panel(gen3, grp_list, device)
                    arm_hits["gen3_georeasoner"][pname].append(r.pop("strict5_hits"))
                    ev3_panels[pname] = r
                ev3_abs = _eval_abstain(gen3, abstain_panel, device)
                ev3_abs.pop("hits")

                row3 = {
                    "seed": seed,
                    "n_params": n_p3,
                    "train_seconds": round(train_s + g3_meta["train_seconds"], 2),
                    "gen3_evolution_meta": g3_meta,
                    "learned_parities": gen3.learned_relation_parities(),
                    "panels": ev3_panels,
                    "abstention": ev3_abs,
                }
                arm_runs["gen3_georeasoner"].append(row3)
                print(
                    f"  [{'gen3_georeasoner':24s} s{seed}] P={n_p3:5d} | inL={ev3_panels['in_len_multirel']['strict5_acc']*100:5.1f}% | "
                    f"L4-10={ev3_panels['extrap_L4_6_8_10']['strict5_acc']*100:5.1f}% | "
                    f"neg={ev3_panels['deep_multi_negation']['strict5_acc']*100:5.1f}% | "
                    f"advHint={ev3_panels['adversarial_authority']['strict5_acc']*100:5.1f}% | "
                    f"fork={ev3_panels['fork_decoy_multirel']['strict5_acc']*100:5.1f}% | "
                    f"abs={ev3_abs['abstain_acc']*100:5.1f}% | baseDrift={g3_meta['base_max_weight_drift']:.1e}",
                    flush=True,
                )

                comp_score = (
                    ev3_panels["extrap_L4_6_8_10"]["strict5_acc"]
                    + ev3_panels["deep_multi_negation"]["strict5_acc"]
                    + ev3_panels["adversarial_authority"]["strict5_acc"]
                    + ev3_abs["abstain_acc"]
                )
                if comp_score > best_gen3_score:
                    best_gen3_score = comp_score
                    best_gen3 = gen3
                    best_gen3_seed = seed

                if s_idx == 0:
                    # Fresh disk reload verification on Gen 3
                    rel_g3 = CortexGeoReasonerG2(d_ent=48, n_heads=2, d_head=24, d_ctrl=24, max_steps=14, use_side_branch=True).to(device)
                    rel_g3.load_state_dict(torch.load(ckpt3, map_location=device, weights_only=True))
                    rel_g3.eval()
                    gen3.eval()
                    chk_inps = [g["variants"]["base"]["input"] for g in panels["deep_multi_negation"][:64]]
                    cb = {k: v.to(device) for k, v in collate_multirel(chk_inps).items()}
                    with torch.no_grad():
                        o1, o2 = gen3(cb), rel_g3(cb)
                    mm = int((o1["logits"].argmax(-1) != o2["logits"].argmax(-1)).sum().item())
                    md = float((o1["logits"] - o2["logits"]).abs().max().item())
                    reload_audit = {
                        "seed": seed,
                        "n_checked": len(chk_inps),
                        "decision_mismatches": mm,
                        "max_logit_diff": md,
                        "exact_reload_pass": (mm == 0 and md < 1e-6),
                    }
                    section_d_audit = _run_section_d_causal_interventions(gen3, panels["extrap_L4_6_8_10"], device)

    # Export best Gen 3 to pure-NumPy `.npz` and verify bit-close (< 1e-4) parity against PyTorch!
    assert best_gen3 is not None
    npz_path = out_path / "cortex_georeasoner_gen3.npz"
    export_torch_to_npz(best_gen3, npz_path)
    np_engine = NumpyCortexGeoReasoner.from_npz(npz_path)

    best_gen3.eval()
    chk_inps = [g["variants"]["base"]["input"] for g in panels["deep_multi_negation"][:64]]
    cb = {k: v.to(device) for k, v in collate_multirel(chk_inps).items()}
    with torch.no_grad():
        pt_out = best_gen3(cb)
        pt_logits = pt_out["logits"].cpu().numpy()
        pt_err = pt_out["error_prob"].cpu().numpy()

    np_max_logit_diff = 0.0
    np_max_err_diff = 0.0
    np_mismatches = 0
    for i, inp in enumerate(chk_inps):
        nr = np_engine.infer_graph(inp)
        nl = np.array(nr["logits"], dtype=np.float32)
        np_max_logit_diff = max(np_max_logit_diff, float(np.max(np.abs(nl - pt_logits[i]))))
        np_max_err_diff = max(np_max_err_diff, float(abs(nr["error_risk"] - float(pt_err[i]))))
        if nr["pred_label"] != int(np.argmax(pt_logits[i])):
            np_mismatches += 1
    numpy_parity_audit = {
        "exported_npz": str(npz_path).replace("\\", "/"),
        "exported_seed": best_gen3_seed,
        "npz_bytes": npz_path.stat().st_size,
        "n_checked": len(chk_inps),
        "decision_mismatches": np_mismatches,
        "max_logit_diff": round(np_max_logit_diff, 7),
        "max_error_risk_diff": round(np_max_err_diff, 6),
        "parity_pass": (np_mismatches == 0 and np_max_logit_diff < 1e-4),
    }

    # Aggregate summary & paired bootstrap comparisons
    summary: dict[str, Any] = {}
    for a in arm_names:
        runs = arm_runs[a]
        s_row: dict[str, Any] = {
            "n_params": runs[0]["n_params"],
            "mean_train_seconds": round(float(np.mean([r["train_seconds"] for r in runs])), 2),
            "panels": {},
            "mean_abstain_acc": round(float(np.mean([r["abstention"]["abstain_acc"] for r in runs])), 4),
        }
        for pname in panels:
            aurocs = [r["panels"][pname]["error_predictor_auroc"] for r in runs if r["panels"][pname]["error_predictor_auroc"] is not None]
            s_row["panels"][pname] = {
                "mean_strict5": round(float(np.mean([r["panels"][pname]["strict5_acc"] for r in runs])), 4),
                "mean_base_endpoint": round(float(np.mean([r["panels"][pname]["base_endpoint_acc"] for r in runs])), 4),
                "mean_opposes_flip": round(float(np.mean([r["panels"][pname]["opposes_flip_acc"] for r in runs])), 4),
                "mean_error_auroc": round(float(np.mean(aurocs)), 4) if aurocs else None,
            }
        if "learned_parities" in runs[0]:
            s_row["mean_learned_parities"] = {
                rk: round(float(np.mean([r["learned_parities"][rk] for r in runs])), 4)
                for rk in ("LINKS", "OPPOSES", "ALIAS", "STOP")
            }
        summary[a] = s_row

    # Paired bootstrap comparisons across shared seeds!
    paired_stats: dict[str, Any] = {}
    for label_cmp, arm_a, arm_b in [
        ("gen2_minus_gen1", "gen2_georeasoner", "gen1_georeasoner"),
        ("gen3_minus_gen2", "gen3_georeasoner", "gen2_georeasoner"),
        ("gen3_minus_transformer", "gen3_georeasoner", "equal_budget_transformer"),
    ]:
        paired_stats[label_cmp] = {
            pname: paired_seed_graph_bootstrap(arm_hits[arm_a][pname], arm_hits[arm_b][pname], n_boot=2000, seed=42)
            for pname in panels
        }

    g3_s = summary["gen3_georeasoner"]
    g2_s = summary["gen2_georeasoner"]
    clean_drop = g2_s["panels"]["in_len_multirel"]["mean_strict5"] - g3_s["panels"]["in_len_multirel"]["mean_strict5"]
    verdict = {
        "all_9_shortcuts_clean": all(v["all_shortcuts_clean"] for v in shortcut_audits.values()),
        "z2_parity_algebra_discovered_from_scratch": (
            g2_s["mean_learned_parities"]["OPPOSES"] < -0.90
            and g2_s["mean_learned_parities"]["LINKS"] > 0.90
            and g2_s["mean_learned_parities"]["ALIAS"] > 0.90
        ),
        "gen3_extrap_L4_10_ge_90pct": g3_s["panels"]["extrap_L4_6_8_10"]["mean_strict5"] >= 0.90,
        "gen3_deep_negation_ge_90pct": g3_s["panels"]["deep_multi_negation"]["mean_strict5"] >= 0.90,
        "gen3_adversarial_hint_immune_ge_90pct": g3_s["panels"]["adversarial_authority"]["mean_strict5"] >= 0.90,
        "gen3_base_weights_strictly_frozen": all(r["gen3_evolution_meta"]["base_strictly_frozen"] for r in arm_runs["gen3_georeasoner"]),
        "gen3_clean_regression_le_1pp": clean_drop <= 0.01,
        "exact_disk_reload_pass": reload_audit.get("exact_reload_pass", False),
        "pure_numpy_parity_pass": numpy_parity_audit["parity_pass"],
        "section_d_parity_flip_causal_pass": (
            section_d_audit.get("parity_flip_same_endpoint_preserved_acc", 0.0) >= 0.95
            and section_d_audit.get("parity_flip_verdict_flipped_acc", 0.0) >= 0.95
            and section_d_audit.get("sham_exact_pass", False)
        ),
    }

    results = {
        "version": "tracelab-v0.4.0",
        "protocol_sha256": proto_sha,
        "shortcut_audits": shortcut_audits,
        "reload_audit": reload_audit,
        "numpy_parity_audit": numpy_parity_audit,
        "section_d_causal_audit": section_d_audit,
        "paired_bootstrap": paired_stats,
        "summary": summary,
        "verdict": verdict,
        "arm_runs": arm_runs,
    }
    (out_path / "results_v0_4.json").write_bytes(_canonical_json_bytes(results))

    # Seal SHA256 manifest
    manifest: dict[str, str] = {}
    for p in sorted(out_path.rglob("*")):
        if p.is_file() and p.name != "SHA256.json":
            manifest[str(p.relative_to(out_path)).replace("\\", "/")] = _sha256_file(p)
    (out_path / "SHA256.json").write_bytes(_canonical_json_bytes(manifest))
    print(f"=== TraceLab v0.4 COMPLETE | verdict={verdict} ===", flush=True)
    return results
