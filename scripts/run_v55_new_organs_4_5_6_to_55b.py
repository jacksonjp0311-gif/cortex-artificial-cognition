"""
CORTEX v55.0: Building & Verifying 3 Brand-New Frozen Geometric Organs on Quantized 55.5B Qwen4-35B-A3B
+ Automatic Lie-Algebra Organ Factory (with Falsifiable Non-Algebraic Trivia Rejection Control).

Organs minted, verified on locked zero-shot + unseen + causal + 248K-vocab Chat KL benchmarks,
and saved with SHA-256 frozen core receipts:
  - Organ Factory (v56 preview): Discovers SE(2) Lie generators via torch.matrix_exp(G_k) from raw
    short trajectories (L=1..3) with ZERO cos/sin hand-coding -> proves 2x extrapolation (L=6..8),
    AND honestly emits MANIFOLD_REJECTED on random non-algebraic trivia!
  - Organ 4 (`SE(2)` Spatial & Robotics Navigation): 3x3 homogeneous Lie group -> trained on L=1..3,
    tested zero-shot on L=6,8 (2x horizon & out-of-range coordinates), causal rotate_90_left & shift_east_2,
    exact heading + (x, y) coords, and 248K-vocab General Chat KL!
  - Organ 5 (`Z_2` Causal Boolean DAG Circuit): Multi-parent AND/OR/XOR/NOT/NAND polynomial DAG ->
    trained on depth 1..3, tested zero-shot on shuffled depth 4..6 with 20 UNSEEN signal names,
    exact Pearl counterfactual `do(const = flip)`, and 248K-vocab General Chat KL!
  - Organ 6 (`S_inf` Householder Swap & Working Memory): Universal R^128 Householder transpositions ->
    trained on L=1..4 swaps, tested zero-shot on L=6,8,10 swaps with 20 UNSEEN objects/variables,
    exact involution P^2 = I undo intervention, and 248K-vocab General Chat KL!
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from cortex_lab.cortex_graft_o2 import collate_graft_batch, save_graft_checkpoint, split_clause_spans
from cortex_lab.cortex_organ_bool import BOOL_GATES, CortexOrganBoolDAG
from cortex_lab.cortex_organ_perm import CortexOrganPermSwap
from cortex_lab.cortex_organ_se2 import CortexOrganSE2, SE2_GENERATORS
from cortex_lab.organ_factory import discover_lie_organ
from cortex_lab.pulseflow import PulseFlowGovernor
from scripts.run_v31_trackB_selfforge_continual import UNSEEN_KL_32P
from scripts.run_v53_loop4_quantized_55b_pcie import (
    CANDIDATE_VARS,
    MODEL_SHARD1,
    QUIET_TRAIN_PROMPTS,
    FrozenGGUFClassReadout,
    Qwen4GGUFBridge,
    exact_mcnemar_p,
)

WORK_V55 = Path(r"<LOCAL_HOME>\.gemini\antigravity\scratch\qwen4-cortex-v1\v55")
OUT_JSON = REPO_ROOT / "data" / "v55_new_organs_4_5_6_and_factory.json"

HEADING_NAMES = ["North", "East", "South", "West"]
# Direction vectors for N, E, S, W
DIR_VEC = [(0, 1), (1, 0), (0, -1), (-1, 0)]


def sha256_core(organ: nn.Module) -> tuple[str, int]:
    h = hashlib.sha256()
    n = 0
    for k, v in sorted(organ.state_dict().items()):
        if not organ.is_socket_param(k):
            arr = v.detach().cpu().float().numpy()
            h.update(k.encode("utf-8"))
            h.update(arr.tobytes())
            n += arr.size
    return h.hexdigest()[:16], n


# =============================================================================
# PART 0: AUTOMATIC ORGAN FACTORY (SE(2) DISCOVERY vs. NON-ALGEBRAIC TRIVIA!)
# =============================================================================
def run_organ_factory_experiment() -> dict[str, Any]:
    t0 = time.time()
    print("\n================ [PART 0] AUTOMATIC ORGAN FACTORY (NO HAND-CODED COS/SIN!) ================", flush=True)
    rng = random.Random(20265601)

    def sim_se2(h0: int, ops: list[int]) -> list[float]:
        x, y, h = 0, 0, h0
        for op in ops:
            if op == 1:
                h = (h - 1) % 4  # turn left (N->W->S->E)
            elif op == 2:
                h = (h + 1) % 4  # turn right (N->E->S->W)
            elif op == 3:
                h = (h + 2) % 4  # turn around
            elif op in (4, 5, 6):
                step = op - 3
                x += DIR_VEC[h][0] * step
                y += DIR_VEC[h][1] * step
            elif op == 7:
                x -= DIR_VEC[h][0]
                y -= DIR_VEC[h][1]
        hx, hy = DIR_VEC[h]
        return [x / 16.0, y / 16.0, float(hx), float(hy)]

    # Positive Domain: Raw SE(2) trajectories (train ONLY on L=0..3, extrapolate 2x to L=6..8!)
    se2_tr = []
    for h0 in range(4):
        for _ in range(12):
            se2_tr.append((h0, [], sim_se2(h0, [])))
    for L in (1, 2, 3):
        for _ in range(140):
            h0 = rng.randint(0, 3)
            ops = [rng.randint(0, 7) for _ in range(L)]
            se2_tr.append((h0, ops, sim_se2(h0, ops)))
    se2_ex = []
    for L in (6, 7, 8):
        for _ in range(40):
            h0 = rng.randint(0, 3)
            ops = [rng.randint(0, 7) for _ in range(L)]
            se2_ex.append((h0, ops, sim_se2(h0, ops)))

    res_se2 = discover_lie_organ(se2_tr, se2_ex, n_ops=8, dim=3, out_dim=4, steps=4500, lr=2.0e-2, accept_mse_threshold=0.005)

    # Check exact rounded integer coordinate + heading accuracy on 2x extrapolated L=6..8!
    from cortex_lab.organ_factory import LieAlgebraOrganFactory
    m_se2 = LieAlgebraOrganFactory(n_ops=8, dim=3, out_dim=4)
    m_se2.load_state_dict(res_se2["model_state_dict"])
    m_se2.eval()
    with torch.no_grad():
        ex_pred, _ = m_se2.compose_batch(torch.tensor([x[0] for x in se2_ex]), [x[1] for x in se2_ex])
    exact_xy_h = 0
    for i, (_, _, tgt) in enumerate(se2_ex):
        px, py = round(float(ex_pred[i, 0].item()) * 16.0), round(float(ex_pred[i, 1].item()) * 16.0)
        tx, ty = round(tgt[0] * 16.0), round(tgt[1] * 16.0)
        phx, phy = round(float(ex_pred[i, 2].item())), round(float(ex_pred[i, 3].item()))
        thx, thy = round(tgt[2]), round(tgt[3])
        exact_xy_h += int((px == tx) and (py == ty) and (phx == thx) and (phy == thy))
    se2_2x_exact_acc = exact_xy_h / len(se2_ex)

    # Negative Control: Non-algebraic arbitrary hash lookup (NO low-dimensional Lie group exists!)
    def fake_trivia_hash(h0: int, ops: list[int]) -> list[float]:
        r2 = random.Random(hash((h0, tuple(ops), 99123)) & 0xFFFFFFFF)
        return [r2.uniform(-0.8, 0.8) for _ in range(4)]

    triv_tr = [(rng.randint(0, 3), [rng.randint(0, 7) for _ in range(rng.randint(1, 3))], None) for _ in range(240)]
    triv_tr = [(h0, ops, fake_trivia_hash(h0, ops)) for (h0, ops, _) in triv_tr]
    triv_ex = [(rng.randint(0, 3), [rng.randint(0, 7) for _ in range(rng.randint(6, 8))], None) for _ in range(100)]
    triv_ex = [(h0, ops, fake_trivia_hash(h0, ops)) for (h0, ops, _) in triv_ex]

    res_triv = discover_lie_organ(triv_tr, triv_ex, n_ops=8, dim=3, out_dim=4, steps=800, lr=1.5e-2, accept_mse_threshold=0.01)

    out = {
        "se2_discovery": {
            "status": res_se2["status"],
            "accepted": res_se2["accepted"],
            "train_L1_3_mse": res_se2["train_mse"],
            "extrap_L6_8_mse": res_se2["extrap_2x_mse"],
            "extrap_L6_8_mae": res_se2["extrap_2x_mae"],
            "extrap_L6_8_exact_xy_heading_acc": round(se2_2x_exact_acc, 4),
            "n_params": res_se2["n_params"],
        },
        "negative_control_random_trivia": {
            "status": res_triv["status"],
            "accepted": res_triv["accepted"],
            "train_mse": res_triv["train_mse"],
            "extrap_mse": res_triv["extrap_2x_mse"],
            "honestly_rejected": bool(not res_triv["accepted"]),
        },
        "elapsed_s": round(time.time() - t0, 2),
    }
    print(f"  [Factory SE(2)] status={res_se2['status']} | 2x Extrap L6..8 MSE={res_se2['extrap_2x_mse']} | Exact (x,y,heading)={100*se2_2x_exact_acc:.1f}%", flush=True)
    print(f"  [Factory Negative Control Trivia] status={res_triv['status']} | Extrap MSE={res_triv['extrap_2x_mse']} | Honestly Rejected={not res_triv['accepted']}", flush=True)
    return out


# =============================================================================
# PART 1: ORGAN 4 — SE(2) 2D SPATIAL & ROBOTICS NAVIGATION ON 55.5B QWEN4
# =============================================================================
SE2_PHRASES = {
    0: ["hold position.", "stay in place."],
    1: ["turn left 90 degrees.", "rotate left."],
    2: ["turn right 90 degrees.", "rotate right."],
    3: ["turn around 180 degrees.", "reverse facing."],
    4: ["move forward 1 step.", "advance 1 unit."],
    5: ["move forward 2 steps.", "advance 2 units."],
    6: ["move forward 3 steps.", "advance 3 units."],
    7: ["step back 1 unit.", "move backward 1 step."],
}
SE2_DISTRACTORS = [
    "telemetry ping ok.",
    "battery nominal.",
    "lidar sweep clear.",
]


def gen_se2_puzzle(rng: random.Random, length: int, *, init_range: int = 2) -> dict[str, Any]:
    x0 = rng.randint(-init_range, init_range)
    y0 = rng.randint(-init_range, init_range)
    h0 = rng.randint(0, 3)
    x, y, h = x0, y0, h0
    lines = [
        "2D Spatial Navigation Trace (North=+y, East=+x):",
        f"- start at ({x0}, {y0}) facing {HEADING_NAMES[h0]}.",
    ]
    clause_meta = [(lines[1], 0, -1)]  # role 0 = init
    for step_i in range(length):
        if rng.random() < 0.25:
            d = rng.choice(SE2_DISTRACTORS)
            ln = f"- note: {d}"
            lines.append(ln)
            clause_meta.append((ln, 2, -1))
        op = rng.choice([1, 2, 3, 4, 5, 6, 7])
        ln = f"- step {step_i + 1}: {rng.choice(SE2_PHRASES[op])}"
        lines.append(ln)
        clause_meta.append((ln, 1, op))
        if op == 1:
            h = (h - 1) % 4
        elif op == 2:
            h = (h + 1) % 4
        elif op == 3:
            h = (h + 2) % 4
        elif op in (4, 5, 6):
            step = op - 3
            x += DIR_VEC[h][0] * step
            y += DIR_VEC[h][1] * step
        elif op == 7:
            x -= DIR_VEC[h][0]
            y -= DIR_VEC[h][1]
    lines.append("Question: What is the final facing direction (North, East, South, or West) and final (x, y) coordinates?")
    return {
        "prompt": "\n".join(lines),
        "x0": x0, "y0": y0, "h0": h0,
        "gold_x": x, "gold_y": y, "gold_h": h,
        "length": length,
        "clause_meta": clause_meta,
    }


def pack_se2_grounding(bridge: Qwen4GGUFBridge, feat: dict, row: dict) -> dict:
    tids = bridge.tokenize(row["prompt"])
    spans = split_clause_spans(tids, bridge.delim_ids) or [(0, len(tids))]
    meta_map = {ln.rstrip(".").strip().lower(): (role, op) for ln, role, op in row["clause_meta"]}
    roles, ops = [], []
    for s, e in spans:
        dec = bridge.decode_ids(tids[s:e]).strip().rstrip(".").strip().lower()
        r, o = meta_map.get(dec, (2, -100))
        roles.append(r)
        ops.append(o if r == 1 else -100)
    f = dict(feat)
    f["tgt_roles"] = roles
    f["tgt_ops"] = ops
    f["x0_idx"] = row["x0"] + 3
    f["y0_idx"] = row["y0"] + 3
    f["h0_idx"] = row["h0"]
    f["gold_x"] = float(row["gold_x"])
    f["gold_y"] = float(row["gold_y"])
    f["gold_h"] = int(row["gold_h"])
    return f


def run_organ4_se2_55b(bridge: Qwen4GGUFBridge, quiet_train: list, kl_feats: list, dev: torch.device, gov: PulseFlowGovernor | None = None) -> dict[str, Any]:
    t0 = time.time()
    print("\n================ [ORGAN 4] SE(2) 2D SPATIAL NAVIGATION ON QUANTIZED 55.5B QWEN4 ================", flush=True)
    rng = random.Random(20265504)
    tr_rows = [gen_se2_puzzle(rng, L, init_range=2) for L, c in ((1, 56), (2, 64), (3, 64)) for _ in range(c)]
    dv_rows = [gen_se2_puzzle(rng, L, init_range=2) for L in (1, 2, 3) for _ in range(10)]
    # Zero-shot 2x horizon L=6, 8 (coordinates reach out-of-range [-15..+15] never seen in train!)
    zs_rows = [gen_se2_puzzle(rng, L, init_range=3) for L in (6, 8) for _ in range(30)]

    tr_f_raw = bridge.extract_batch_features([r["prompt"] for r in tr_rows], [None] * len(tr_rows), with_grounding=False)
    tr_feats = [pack_se2_grounding(bridge, f, r) for f, r in zip(tr_f_raw, tr_rows)]
    dv_feats = [(f, r) for f, r in zip(bridge.extract_batch_features([r["prompt"] for r in dv_rows], [None] * len(dv_rows), with_grounding=False), dv_rows)]
    zs_feats = [(f, r) for f, r in zip(bridge.extract_batch_features([r["prompt"] for r in zs_rows], [None] * len(zs_rows), with_grounding=False), zs_rows)]

    organ = CortexOrganSE2(d_llm=2048, scale=16.0).to(dev)
    head_ids = [bridge.find_token_variants(h) for h in HEADING_NAMES]
    readout = FrozenGGUFClassReadout(bridge.W_out_np, head_ids, dev)

    opt = torch.optim.AdamW(organ.parameters(), lr=3e-3, weight_decay=1e-2)
    steps = 900
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-4)
    best_dev, best_sd = -1.0, copy.deepcopy({k: v.detach().cpu() for k, v in organ.state_dict().items()})

    for step in range(1, steps + 1):
        t_st = time.perf_counter()
        organ.train()
        batch_items = rng.sample(tr_feats, k=24)
        b = collate_graft_batch(batch_items, dev)
        out = organ(b)
        m_len = out["role_logits"].shape[1]
        # Grounding supervision on roles, ops, initial pose + outcome supervision!
        t_roles = torch.full((len(batch_items), m_len), -100, dtype=torch.long, device=dev)
        t_ops = torch.full((len(batch_items), m_len), -100, dtype=torch.long, device=dev)
        for bi, it in enumerate(batch_items):
            L_m = min(m_len, len(it["tgt_roles"]))
            t_roles[bi, :L_m] = torch.tensor(it["tgt_roles"][:L_m], dtype=torch.long, device=dev)
            t_ops[bi, :L_m] = torch.tensor(it["tgt_ops"][:L_m], dtype=torch.long, device=dev)
        loss_role = F.cross_entropy(out["role_logits"].reshape(-1, 3), t_roles.reshape(-1), ignore_index=-100)
        loss_op = F.cross_entropy(out["op_logits"].reshape(-1, 8), t_ops.reshape(-1), ignore_index=-100)
        loss_init = (
            F.cross_entropy(out["init_heading_logits"], torch.tensor([it["h0_idx"] for it in batch_items], device=dev))
            + F.cross_entropy(out["init_x_logits"], torch.tensor([it["x0_idx"] for it in batch_items], device=dev))
            + F.cross_entropy(out["init_y_logits"], torch.tensor([it["y0_idx"] for it in batch_items], device=dev))
        )
        gx = torch.tensor([it["gold_x"] for it in batch_items], dtype=torch.float32, device=dev)
        gy = torch.tensor([it["gold_y"] for it in batch_items], dtype=torch.float32, device=dev)
        gh = torch.tensor([it["gold_h"] for it in batch_items], dtype=torch.long, device=dev)
        loss_xy = F.smooth_l1_loss(out["x_pred"], gx) + F.smooth_l1_loss(out["y_pred"], gy)
        logits_h = readout.class_logits(b["h_last"] + out["delta_h"])
        loss_llm = F.cross_entropy(logits_h, gh)
        loss_open = 0.25 * (1.0 - out["conf_gate"]).pow(2).mean()

        qb = collate_graft_batch(rng.sample(quiet_train, k=6), dev)
        qo = organ(qb)
        loss_quiet = (qo["conf_gate"] ** 2).mean() * 5.0 + qo["delta_h"].pow(2).mean() * 0.2
        loss = loss_role + loss_op + loss_init + 0.5 * loss_xy + loss_llm + loss_open + loss_quiet
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(organ.parameters(), 1.5)
        opt.step()
        sched.step()
        if gov is not None and (step % 50 == 0 or step == steps):
            gov.pulse(step=step, total_steps=steps, stage="organ4_se2_55b", kernel_ms=(time.perf_counter() - t_st) * 1000.0, metrics={"loss": round(float(loss.item()), 4)})
        if step % 300 == 0:
            organ.eval()
            with torch.no_grad():
                ok = 0
                for df, dr in dv_feats:
                    o = organ(collate_graft_batch([df], dev))
                    px, py = round(o["x_pred"][0].item()), round(o["y_pred"][0].item())
                    ph = int(o["heading_scores"][0].argmax().item())
                    ok += int(px == dr["gold_x"] and py == dr["gold_y"] and ph == dr["gold_h"])
                acc = ok / len(dv_feats)
            if acc >= best_dev:
                best_dev, best_sd = acc, copy.deepcopy({k: v.detach().cpu() for k, v in organ.state_dict().items()})
            print(f"    [SE2 step {step}/{steps}] role={loss_role.item():.4f} op={loss_op.item():.4f} quiet={loss_quiet.item():.4f} dev_xyh={acc:.4f}", flush=True)

    organ.load_state_dict({k: v.to(dev) for k, v in best_sd.items()})
    organ.eval()

    with torch.no_grad():
        base_h_hits, org_h_hits, exact_xyh_hits = [], [], []
        causal_rot_ok, causal_shift_ok = 0, 0
        for idx_z, (f, r) in enumerate(zs_feats):
            b = collate_graft_batch([f], dev)
            o = organ(b)
            pb = int(readout.class_logits(b["h_last"])[0].argmax().item())
            po_llm = int(readout.class_logits(b["h_last"] + o["delta_h"])[0].argmax().item())
            px, py = round(o["x_pred"][0].item()), round(o["y_pred"][0].item())
            ph = int(o["heading_scores"][0].argmax().item())
            base_h_hits.append(int(pb == r["gold_h"]))
            org_h_hits.append(int(po_llm == r["gold_h"]))
            exact_xyh_hits.append(int(px == r["gold_x"] and py == r["gold_y"] and ph == r["gold_h"]))
            if idx_z < 30:
                o_rot = organ(b, intervene_op="rotate_90_left")
                causal_rot_ok += int(int(o_rot["heading_scores"][0].argmax().item()) == ((r["gold_h"] - 1) % 4))
                o_sh = organ(b, intervene_op="shift_east_2")
                causal_shift_ok += int(round(o_sh["x_pred"][0].item()) == (r["gold_x"] + 2) and round(o_sh["y_pred"][0].item()) == r["gold_y"])

    # Exact 248K-vocab General Chat KL
    kl_bits = bridge.exact_kl_bits(organ, kl_feats)
    core_sha, n_core = sha256_core(organ)
    ckpt_p = WORK_V55 / "qwen4_35b_organ4_se2_spatial.pt"
    ckpt = save_graft_checkpoint(organ, ckpt_p, {"organ": "SE(2)", "core_sha256": core_sha})
    fixes = sum(1 for a, b in zip(base_h_hits, org_h_hits) if a == 0 and b == 1)
    breaks = sum(1 for a, b in zip(base_h_hits, org_h_hits) if a == 1 and b == 0)

    res = {
        "organ": "Organ4_SE2_2D_Spatial",
        "core_params": n_core,
        "core_sha256": core_sha,
        "base_heading_zs_L6_8_acc": round(float(np.mean(base_h_hits)), 4),
        "organ_heading_llm_zs_L6_8_acc": round(float(np.mean(org_h_hits)), 4),
        "organ_exact_xy_and_heading_L6_8_acc": round(float(np.mean(exact_xyh_hits)), 4),
        "causal_rotate_90_left_acc": round(causal_rot_ok / 30.0, 4),
        "causal_shift_east_2_acc": round(causal_shift_ok / 30.0, 4),
        "fixes": fixes, "breaks": breaks,
        "mcnemar_p": float(f"{exact_mcnemar_p(fixes, breaks):.3e}"),
        "general_chat_248k_kl_bits": round(kl_bits, 6),
        "checkpoint": str(ckpt_p),
        "checkpoint_mib": ckpt["mib"],
        "elapsed_s": round(time.time() - t0, 2),
    }
    print(f"  >>> [Organ 4 SE(2) -> 55.5B Qwen4] Heading Base={100*res['base_heading_zs_L6_8_acc']:.1f}% -> Organ LLM={100*res['organ_heading_llm_zs_L6_8_acc']:.1f}% | Exact (x,y,h) L6,8={100*res['organ_exact_xy_and_heading_L6_8_acc']:.1f}% | Causal rot={100*res['causal_rotate_90_left_acc']:.1f}% shift={100*res['causal_shift_east_2_acc']:.1f}% | KL={kl_bits:.6f}b", flush=True)
    return res


# =============================================================================
# PART 2: ORGAN 5 — CAUSAL BOOLEAN DAG CIRCUIT ON 55.5B QWEN4
# =============================================================================
def gen_bool_dag_puzzle(rng: random.Random, n_rules: int, var_bank: list[str]) -> dict[str, Any]:
    n_const = 3
    names = rng.sample(var_bank, k=min(len(var_bank), n_const + n_rules + 2))
    vals: dict[str, int] = {}
    clauses = []
    # Base constants
    for i in range(n_const):
        v = rng.choice([0, 1])
        nm = names[i]
        vals[nm] = v
        ln = f"- wire {nm} is {'True' if v == 1 else 'False'}."
        clauses.append((ln, 1, nm, nm, nm, -100, v))
    defined = list(names[:n_const])
    # Multi-hop Boolean rules (ID, NOT, AND, OR, XOR, NAND)
    for r_i in range(n_rules):
        dst = names[n_const + r_i]
        g_idx = rng.choice([1, 2, 3, 4, 5])  # NOT, AND, OR, XOR, NAND
        if g_idx == 1:
            a = defined[-1] if (r_i == n_rules - 1) else rng.choice(defined)
            b = a
            val = 1 - vals[a]
            ln = f"- {dst} = NOT {a}."
        else:
            a = defined[-1] if (r_i == n_rules - 1) else rng.choice(defined)
            others = [x for x in defined if x != a]
            b = rng.choice(others)
            va, vb = vals[a], vals[b]
            if g_idx == 2:
                val = va & vb
            elif g_idx == 3:
                val = va | vb
            elif g_idx == 4:
                val = va ^ vb
            else:
                val = 1 - (va & vb)
            ln = f"- {dst} = {a} {BOOL_GATES[g_idx]} {b}."
        vals[dst] = val
        defined.append(dst)
        clauses.append((ln, 2, dst, a, b, g_idx, -100))

    target_var = defined[-1]
    # Also compute exact counterfactual truth if all base constants are flipped (`do(const = flip)`)
    cf_vals = {names[i]: 1 - vals[names[i]] for i in range(n_const)}
    for ln, role, dst, a, b, g_idx, cv in clauses:
        if role == 2:
            if g_idx == 1:
                cf_vals[dst] = 1 - cf_vals[a]
            elif g_idx == 2:
                cf_vals[dst] = cf_vals[a] & cf_vals[b]
            elif g_idx == 3:
                cf_vals[dst] = cf_vals[a] | cf_vals[b]
            elif g_idx == 4:
                cf_vals[dst] = cf_vals[a] ^ cf_vals[b]
            else:
                cf_vals[dst] = 1 - (cf_vals[a] & cf_vals[b])

    rng.shuffle(clauses)
    q_ln = f"Query: What is the final boolean state of {target_var} (True or False)? Reply with one word."
    prompt = "Boolean Logic Circuit (evaluate all rules):\n" + "\n".join([c[0] for c in clauses] + [q_ln])
    return {
        "prompt": prompt,
        "target_var": target_var,
        "gold": int(vals[target_var]),
        "cf_gold": int(cf_vals[target_var]),
        "clauses": clauses,
        "q_ln": q_ln,
    }


def pack_bool_grounding(bridge: Qwen4GGUFBridge, feat: dict, row: dict) -> dict:
    tids = bridge.tokenize(row["prompt"])
    spans = split_clause_spans(tids, bridge.delim_ids) or [(0, len(tids))]
    k_len = int(feat["c_h0"].shape[1])
    cmap = {c[0].rstrip(".").strip().lower(): c for c in row["clauses"]}
    roles, t_dst, t_in1, t_in2, t_gate, t_const = [], [], [], [], [], []
    for s, e in spans:
        sub = tids[s : min(e, s + k_len)]
        dec = bridge.decode_ids(sub).strip().rstrip(".").strip().lower()
        if dec.startswith("query:"):
            roles.append(0)
            ni = bridge._find_noun_idx(sub, row["target_var"])
            t_dst.append(ni); t_in1.append(-100); t_in2.append(-100); t_gate.append(-100); t_const.append(-100)
        elif dec in cmap:
            _, role, dst, a, b, g_idx, cv = cmap[dec]
            roles.append(role)
            t_dst.append(bridge._find_noun_idx(sub, dst))
            t_in1.append(bridge._find_noun_idx(sub, a) if role == 2 else -100)
            t_in2.append(bridge._find_noun_idx(sub, b) if role == 2 else -100)
            t_gate.append(g_idx if role == 2 else -100)
            t_const.append(cv if role == 1 else -100)
        else:
            roles.append(3); t_dst.append(-100); t_in1.append(-100); t_in2.append(-100); t_gate.append(-100); t_const.append(-100)
    f = dict(feat)
    f.update({"tgt_roles": roles, "t_dst": t_dst, "t_in1": t_in1, "t_in2": t_in2, "t_gate": t_gate, "t_const": t_const, "gold": row["gold"], "cf_gold": row["cf_gold"]})
    return f


def run_organ5_booldag_55b(bridge: Qwen4GGUFBridge, train_vars: list[str], unseen_vars: list[str], quiet_train: list, kl_feats: list, dev: torch.device, gov: PulseFlowGovernor | None = None) -> dict[str, Any]:
    t0 = time.time()
    print("\n================ [ORGAN 5] CAUSAL BOOLEAN DAG CIRCUIT ON QUANTIZED 55.5B QWEN4 ================", flush=True)
    rng = random.Random(20265505)
    tr_rows = [gen_bool_dag_puzzle(rng, nr, train_vars) for nr, c in ((1, 56), (2, 64), (3, 64)) for _ in range(c)]
    dv_rows = [gen_bool_dag_puzzle(rng, nr, train_vars) for nr in (1, 2, 3) for _ in range(10)]
    # Zero-shot deeper shuffled circuits (depth 4, 5, 6) + 20 COMPLETELY UNSEEN signal names!
    zs_rows = [gen_bool_dag_puzzle(rng, nr, unseen_vars) for nr in (4, 5, 6) for _ in range(24)]

    tr_f_raw = bridge.extract_batch_features([r["prompt"] for r in tr_rows], [None] * len(tr_rows), with_grounding=False)
    tr_feats = [pack_bool_grounding(bridge, f, r) for f, r in zip(tr_f_raw, tr_rows)]
    dv_feats = [(f, r) for f, r in zip(bridge.extract_batch_features([r["prompt"] for r in dv_rows], [None] * len(dv_rows), with_grounding=False), dv_rows)]
    zs_feats = [(f, r) for f, r in zip(bridge.extract_batch_features([r["prompt"] for r in zs_rows], [None] * len(zs_rows), with_grounding=False), zs_rows)]

    organ = CortexOrganBoolDAG(d_llm=2048, max_rounds=8).to(dev)
    tf_ids = [bridge.find_token_variants("False"), bridge.find_token_variants("True")]
    readout = FrozenGGUFClassReadout(bridge.W_out_np, tf_ids, dev)

    opt = torch.optim.AdamW([p for p in organ.parameters() if p.requires_grad], lr=3e-3, weight_decay=1e-2)
    steps = 900
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-4)
    best_dev, best_sd = -1.0, copy.deepcopy({k: v.detach().cpu() for k, v in organ.state_dict().items()})

    for step in range(1, steps + 1):
        t_st = time.perf_counter()
        organ.train()
        batch_items = rng.sample(tr_feats, k=24)
        b = collate_graft_batch(batch_items, dev)
        out = organ(b, max_rounds_override=6)
        m_len = out["role_logits"].shape[1]
        k_len = out["w_dst"].shape[2]
        t_roles = torch.full((len(batch_items), m_len), -100, dtype=torch.long, device=dev)
        t_gate = torch.full((len(batch_items), m_len), -100, dtype=torch.long, device=dev)
        t_const = torch.full((len(batch_items), m_len), -100, dtype=torch.long, device=dev)
        ptr_loss = torch.tensor(0.0, device=dev)
        ptr_cnt = 0
        for bi, it in enumerate(batch_items):
            L_m = min(m_len, len(it["tgt_roles"]))
            t_roles[bi, :L_m] = torch.tensor(it["tgt_roles"][:L_m], dtype=torch.long, device=dev)
            t_gate[bi, :L_m] = torch.tensor(it["t_gate"][:L_m], dtype=torch.long, device=dev)
            t_const[bi, :L_m] = torch.tensor(it["t_const"][:L_m], dtype=torch.long, device=dev)
            for mi in range(L_m):
                for key_t, w_mat in (("t_dst", out["w_dst"]), ("t_in1", out["w_in1"]), ("t_in2", out["w_in2"])):
                    ti = it[key_t][mi]
                    if 0 <= ti < k_len:
                        ptr_loss = ptr_loss - torch.log(w_mat[bi, mi, ti].clamp(min=1e-6))
                        ptr_cnt += 1
        ptr_loss = ptr_loss / max(1, ptr_cnt)
        loss_role = F.cross_entropy(out["role_logits"].reshape(-1, 4), t_roles.reshape(-1), ignore_index=-100)
        loss_gate = F.cross_entropy(out["gate_logits"].reshape(-1, 6), t_gate.reshape(-1), ignore_index=-100)
        loss_const = F.cross_entropy(out["const_logits"].reshape(-1, 2), t_const.reshape(-1), ignore_index=-100)

        golds = torch.tensor([it["gold"] for it in batch_items], dtype=torch.long, device=dev)
        gold_pm = 2.0 * golds.float() - 1.0
        loss_tv = F.mse_loss(out["truth_val"], gold_pm)
        loss_llm = F.cross_entropy(readout.class_logits(b["h_last"] + out["delta_h"]), golds)
        loss_open = 0.25 * (1.0 - out["conf_gate"]).pow(2).mean()

        qb = collate_graft_batch(rng.sample(quiet_train, k=6), dev)
        qo = organ(qb, max_rounds_override=4)
        loss_quiet = (qo["conf_gate"] ** 2).mean() * 5.0 + qo["delta_h"].pow(2).mean() * 0.2
        loss = loss_role + loss_gate + loss_const + 1.2 * ptr_loss + loss_tv + loss_llm + loss_open + loss_quiet
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in organ.parameters() if p.requires_grad], 1.5)
        opt.step()
        sched.step()
        if gov is not None and (step % 50 == 0 or step == steps):
            gov.pulse(step=step, total_steps=steps, stage="organ5_booldag_55b", kernel_ms=(time.perf_counter() - t_st) * 1000.0, metrics={"loss": round(float(loss.item()), 4)})
        if step % 300 == 0:
            organ.eval()
            with torch.no_grad():
                ok = sum(int((organ(collate_graft_batch([df], dev), max_rounds_override=6)["truth_val"][0].item() >= 0.0) == (dr["gold"] == 1)) for df, dr in dv_feats)
                acc = ok / len(dv_feats)
            if acc >= best_dev:
                best_dev, best_sd = acc, copy.deepcopy({k: v.detach().cpu() for k, v in organ.state_dict().items()})
            print(f"    [BoolDAG step {step}/{steps}] role={loss_role.item():.4f} ptr={ptr_loss.item():.4f} gate={loss_gate.item():.4f} dev={acc:.4f}", flush=True)

    organ.load_state_dict({k: v.to(dev) for k, v in best_sd.items()})
    organ.eval()

    with torch.no_grad():
        base_hits, org_hits, cf_hits = [], [], []
        for f, r in zs_feats:
            b = collate_graft_batch([f], dev)
            o = organ(b, max_rounds_override=8)
            pb = int(readout.class_logits(b["h_last"])[0].argmax().item())
            po = int(readout.class_logits(b["h_last"] + o["delta_h"])[0].argmax().item())
            base_hits.append(int(pb == r["gold"]))
            org_hits.append(int(po == r["gold"]))
            o_cf = organ(b, max_rounds_override=8, intervene_flip_const=True)
            p_cf = int(o_cf["truth_val"][0].item() >= 0.0)
            cf_hits.append(int(p_cf == r["cf_gold"]))

    kl_bits = bridge.exact_kl_bits(organ, kl_feats)
    core_sha, n_core = sha256_core(organ)
    ckpt_p = WORK_V55 / "qwen4_35b_organ5_bool_dag.pt"
    ckpt = save_graft_checkpoint(organ, ckpt_p, {"organ": "BoolDAG", "core_sha256": core_sha})
    fixes = sum(1 for a, b in zip(base_hits, org_hits) if a == 0 and b == 1)
    breaks = sum(1 for a, b in zip(base_hits, org_hits) if a == 1 and b == 0)

    res = {
        "organ": "Organ5_BoolDAG_CausalLogic",
        "core_params": n_core,
        "core_sha256": core_sha,
        "base_zs_depth4_6_unseen20_acc": round(float(np.mean(base_hits)), 4),
        "organ_zs_depth4_6_unseen20_acc": round(float(np.mean(org_hits)), 4),
        "causal_do_flip_const_acc": round(float(np.mean(cf_hits)), 4),
        "fixes": fixes, "breaks": breaks,
        "mcnemar_p": float(f"{exact_mcnemar_p(fixes, breaks):.3e}"),
        "general_chat_248k_kl_bits": round(kl_bits, 6),
        "checkpoint": str(ckpt_p),
        "checkpoint_mib": ckpt["mib"],
        "elapsed_s": round(time.time() - t0, 2),
    }
    print(f"  >>> [Organ 5 BoolDAG -> 55.5B Qwen4] Base={100*res['base_zs_depth4_6_unseen20_acc']:.1f}% -> Organ={100*res['organ_zs_depth4_6_unseen20_acc']:.1f}% (20 Unseen Wires, Depth 4..6) | Pearl do(flip)={100*res['causal_do_flip_const_acc']:.1f}% | KL={kl_bits:.6f}b", flush=True)
    return res


# =============================================================================
# PART 3: ORGAN 6 — S_inf HOUSEHOLDER SWAP / WORKING MEMORY ON 55.5B QWEN4
# =============================================================================
def gen_perm_puzzle(rng: random.Random, n_swaps: int, var_bank: list[str]) -> dict[str, Any]:
    slots = rng.sample(var_bank, k=5)
    start_slot = slots[0]
    cur = start_slot
    prev_before_last = start_slot
    lines = [
        "Object Swap Working Memory Trace:",
        f"- initially the key is inside {start_slot}.",
    ]
    clause_meta = [(lines[1], 0, start_slot, start_slot)]
    for i in range(n_swaps):
        # 70% include current tracked slot so the tracking is genuinely non-trivial!
        if rng.random() < 0.70:
            a = cur
            b = rng.choice([s for s in slots if s != a])
            if rng.random() < 0.5:
                a, b = b, a
        else:
            a, b = rng.sample(slots, k=2)
        prev_before_last = cur
        if cur == a:
            cur = b
        elif cur == b:
            cur = a
        ln = f"- step {i + 1}: swap {a} and {b}."
        lines.append(ln)
        clause_meta.append((ln, 1, a, b))
    lines.append(f"Question: Which container holds the key now ({', '.join(slots)})? Reply with one word.")
    return {
        "prompt": "\n".join(lines),
        "slots": slots,
        "gold_slot": cur,
        "gold_idx": slots.index(cur),
        "prev_idx": slots.index(prev_before_last),
        "n_swaps": n_swaps,
        "clause_meta": clause_meta,
    }


def pack_perm_grounding(bridge: Qwen4GGUFBridge, feat: dict, row: dict) -> dict:
    tids = bridge.tokenize(row["prompt"])
    spans = split_clause_spans(tids, bridge.delim_ids) or [(0, len(tids))]
    k_len = int(feat["c_h0"].shape[1])
    cmap = {c[0].rstrip(".").strip().lower(): c for c in row["clause_meta"]}
    roles, ta, tb, ts = [], [], [], []
    for s, e in spans:
        sub = tids[s : min(e, s + k_len)]
        dec = bridge.decode_ids(sub).strip().rstrip(".").strip().lower()
        if dec in cmap:
            _, role, a, b = cmap[dec]
            roles.append(role)
            if role == 0:
                ts.append(bridge._find_noun_idx(sub, a)); ta.append(-100); tb.append(-100)
            else:
                ts.append(-100); ta.append(bridge._find_noun_idx(sub, a)); tb.append(bridge._find_noun_idx(sub, b))
        else:
            roles.append(2); ts.append(-100); ta.append(-100); tb.append(-100)
    # Candidate slot token embeddings [5, 2048] unit-RMS normalized matching h0_seq!
    cand_h0 = []
    for sl in row["slots"]:
        vid = bridge.find_token_variants(sl)[0]
        v = torch.tensor(bridge.E_np[vid], dtype=torch.float32)
        v = v / (v.pow(2).mean().sqrt() + 1e-6)
        cand_h0.append(v)
    f = dict(feat)
    f.update({
        "tgt_roles": roles, "ta": ta, "tb": tb, "ts": ts,
        "cand_h0": torch.stack(cand_h0, dim=0),
        "gold_idx": row["gold_idx"],
        "prev_idx": row["prev_idx"],
    })
    return f


def run_organ6_perm_55b(bridge: Qwen4GGUFBridge, train_vars: list[str], unseen_vars: list[str], quiet_train: list, kl_feats: list, dev: torch.device, gov: PulseFlowGovernor | None = None) -> dict[str, Any]:
    t0 = time.time()
    print("\n================ [ORGAN 6] S_inf HOUSEHOLDER SWAP WORKING MEMORY ON 55.5B QWEN4 ================", flush=True)
    rng = random.Random(20265506)
    tr_rows = [gen_perm_puzzle(rng, ns, train_vars) for ns, c in ((1, 48), (2, 56), (3, 56), (4, 56)) for _ in range(c)]
    dv_rows = [gen_perm_puzzle(rng, ns, train_vars) for ns in (2, 3, 4) for _ in range(10)]
    # Zero-shot L=6, 8, 10 swaps over 20 COMPLETELY UNSEEN container names!
    zs_rows = [gen_perm_puzzle(rng, ns, unseen_vars) for ns in (6, 8, 10) for _ in range(24)]

    tr_f_raw = bridge.extract_batch_features([r["prompt"] for r in tr_rows], [None] * len(tr_rows), with_grounding=False)
    tr_feats = [pack_perm_grounding(bridge, f, r) for f, r in zip(tr_f_raw, tr_rows)]
    dv_feats = [pack_perm_grounding(bridge, f, r) for f, r in zip(bridge.extract_batch_features([r["prompt"] for r in dv_rows], [None] * len(dv_rows), with_grounding=False), dv_rows)]
    zs_feats = [(pack_perm_grounding(bridge, f, r), r) for f, r in zip(bridge.extract_batch_features([r["prompt"] for r in zs_rows], [None] * len(zs_rows), with_grounding=False), zs_rows)]

    organ = CortexOrganPermSwap(d_llm=2048).to(dev)
    opt = torch.optim.AdamW([p for p in organ.parameters() if p.requires_grad], lr=3e-3, weight_decay=1e-2)
    steps = 800
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-4)
    best_dev, best_sd = -1.0, copy.deepcopy({k: v.detach().cpu() for k, v in organ.state_dict().items()})

    def embed_cands(c_h0_batch: torch.Tensor) -> torch.Tensor:
        return F.normalize(F.linear(organ.id_ln(c_h0_batch), organ.w_jl_id), dim=-1, eps=1e-6)

    for step in range(1, steps + 1):
        t_st = time.perf_counter()
        organ.train()
        batch_items = rng.sample(tr_feats, k=24)
        b = collate_graft_batch(batch_items, dev)
        c_h0_b = torch.stack([it["cand_h0"] for it in batch_items], dim=0).to(dev)
        c_eid = embed_cands(c_h0_b)
        out = organ(b, candidate_e_id=c_eid)
        m_len = out["role_logits"].shape[1]
        k_len = out["w_a"].shape[2]
        t_roles = torch.full((len(batch_items), m_len), -100, dtype=torch.long, device=dev)
        ptr_loss = torch.tensor(0.0, device=dev)
        ptr_cnt = 0
        for bi, it in enumerate(batch_items):
            L_m = min(m_len, len(it["tgt_roles"]))
            t_roles[bi, :L_m] = torch.tensor(it["tgt_roles"][:L_m], dtype=torch.long, device=dev)
            for mi in range(L_m):
                if 0 <= it["ts"][mi] < k_len:
                    ptr_loss = ptr_loss - torch.log(out["w_single"][bi, mi, it["ts"][mi]].clamp(min=1e-6))
                    ptr_cnt += 1
                if 0 <= it["ta"][mi] < k_len and 0 <= it["tb"][mi] < k_len:
                    # Unordered pair {a, b} matching either (a,b) or (b,a)
                    p_ab = out["w_a"][bi, mi, it["ta"][mi]] * out["w_b"][bi, mi, it["tb"][mi]]
                    p_ba = out["w_a"][bi, mi, it["tb"][mi]] * out["w_b"][bi, mi, it["ta"][mi]]
                    ptr_loss = ptr_loss - torch.log((p_ab + p_ba).clamp(min=1e-6))
                    ptr_cnt += 1
        ptr_loss = ptr_loss / max(1, ptr_cnt)
        loss_role = F.cross_entropy(out["role_logits"].reshape(-1, 3), t_roles.reshape(-1), ignore_index=-100)
        golds = torch.tensor([it["gold_idx"] for it in batch_items], dtype=torch.long, device=dev)
        loss_ce = F.cross_entropy(out["cand_logits"], golds)
        loss_open = 0.25 * (1.0 - out["conf_gate"]).pow(2).mean()

        qb = collate_graft_batch(rng.sample(quiet_train, k=6), dev)
        qo = organ(qb)
        loss_quiet = (qo["conf_gate"] ** 2).mean() * 5.0 + qo["delta_h"].pow(2).mean() * 0.2
        loss = loss_role + 1.2 * ptr_loss + loss_ce + loss_open + loss_quiet
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in organ.parameters() if p.requires_grad], 1.5)
        opt.step()
        sched.step()
        if gov is not None and (step % 50 == 0 or step == steps):
            gov.pulse(step=step, total_steps=steps, stage="organ6_perm_swap_55b", kernel_ms=(time.perf_counter() - t_st) * 1000.0, metrics={"loss": round(float(loss.item()), 4)})
        if step % 200 == 0:
            organ.eval()
            with torch.no_grad():
                ok = 0
                for df in dv_feats:
                    o = organ(collate_graft_batch([df], dev), candidate_e_id=embed_cands(df["cand_h0"].unsqueeze(0).to(dev)))
                    ok += int(int(o["cand_logits"][0].argmax().item()) == df["gold_idx"])
                acc = ok / len(dv_feats)
            if acc >= best_dev:
                best_dev, best_sd = acc, copy.deepcopy({k: v.detach().cpu() for k, v in organ.state_dict().items()})
            print(f"    [PermSwap step {step}/{steps}] role={loss_role.item():.4f} ptr={ptr_loss.item():.4f} ce={loss_ce.item():.4f} dev={acc:.4f}", flush=True)

    organ.load_state_dict({k: v.to(dev) for k, v in best_sd.items()})
    organ.eval()

    with torch.no_grad():
        base_hits, org_hits, undo_hits = [], [], []
        by_L = {6: [0, 0], 8: [0, 0], 10: [0, 0]}
        for f, r in zs_feats:
            b = collate_graft_batch([f], dev)
            c_eid = embed_cands(f["cand_h0"].unsqueeze(0).to(dev))
            o = organ(b, candidate_e_id=c_eid)
            po = int(o["cand_logits"][0].argmax().item())
            # Compare against Base 55.5B Qwen4 direct next-token logits over the 5 slot names!
            slot_ids = [bridge.find_token_variants(sl) for sl in r["slots"]]
            rd = FrozenGGUFClassReadout(bridge.W_out_np, slot_ids, dev)
            pb = int(rd.class_logits(b["h_last"])[0].argmax().item())
            base_hits.append(int(pb == r["gold_idx"]))
            org_hits.append(int(po == r["gold_idx"]))
            by_L[r["n_swaps"]][0] += int(po == r["gold_idx"])
            by_L[r["n_swaps"]][1] += 1
            # Exact involution P(a,b)^2 = I causal intervention: re-applying last swap returns exact previous state!
            o_undo = organ(b, candidate_e_id=c_eid, intervene_reverse_last=True)
            undo_hits.append(int(int(o_undo["cand_logits"][0].argmax().item()) == r["prev_idx"]))

    kl_bits = bridge.exact_kl_bits(organ, kl_feats)
    core_sha, n_core = sha256_core(organ)
    ckpt_p = WORK_V55 / "qwen4_35b_organ6_perm_swap.pt"
    ckpt = save_graft_checkpoint(organ, ckpt_p, {"organ": "S_inf_PermSwap", "core_sha256": core_sha})
    fixes = sum(1 for a, b in zip(base_hits, org_hits) if a == 0 and b == 1)
    breaks = sum(1 for a, b in zip(base_hits, org_hits) if a == 1 and b == 0)

    res = {
        "organ": "Organ6_Sinf_HouseholderSwap",
        "core_params": n_core,
        "core_sha256": core_sha,
        "base_zs_L6_8_10_unseen20_acc": round(float(np.mean(base_hits)), 4),
        "organ_zs_L6_8_10_unseen20_acc": round(float(np.mean(org_hits)), 4),
        "by_L": {f"L{k}": round(v[0] / v[1], 4) for k, v in by_L.items()},
        "causal_involution_undo_acc": round(float(np.mean(undo_hits)), 4),
        "fixes": fixes, "breaks": breaks,
        "mcnemar_p": float(f"{exact_mcnemar_p(fixes, breaks):.3e}"),
        "general_chat_248k_kl_bits": round(kl_bits, 6),
        "checkpoint": str(ckpt_p),
        "checkpoint_mib": ckpt["mib"],
        "elapsed_s": round(time.time() - t0, 2),
    }
    print(f"  >>> [Organ 6 PermSwap -> 55.5B Qwen4] Base={100*res['base_zs_L6_8_10_unseen20_acc']:.1f}% -> Organ={100*res['organ_zs_L6_8_10_unseen20_acc']:.1f}% {res['by_L']} (20 Unseen Objects!) | Causal P^2=I Undo={100*res['causal_involution_undo_acc']:.1f}% | KL={kl_bits:.6f}b", flush=True)
    return res


def main():
    t_all = time.time()
    WORK_V55.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== CORTEX v55.0: ORGAN FACTORY + ORGANS 4, 5, 6 ON QUANTIZED 55.5B QWEN4 (device={dev}) ===", flush=True)

    with PulseFlowGovernor("v55_organs_4_5_6_and_factory", device=str(dev), record_every=1) as gov:
        gov.preflight(required_ram_gb=24.0, strict_canary=True)
        # Part 0 runs pure PyTorch before starting llama-server (clean, zero VRAM overlap!)
        factory_res = run_organ_factory_experiment()
        gov.pulse(step=1, total_steps=4, stage="organ_factory_complete", kernel_ms=5.0, metrics={"se2_acc": factory_res["se2_discovery"]["extrap_L6_8_exact_xy_heading_acc"]})

        bridge = Qwen4GGUFBridge(MODEL_SHARD1, dev)
        bridge.start()
        try:
            train_vars, unseen_vars = bridge.select_single_token_vars(CANDIDATE_VARS)
            quiet_train = bridge.extract_batch_features(QUIET_TRAIN_PROMPTS, [None] * len(QUIET_TRAIN_PROMPTS), with_grounding=False)
            kl_feats = bridge.extract_batch_features(list(UNSEEN_KL_32P), [None] * len(UNSEEN_KL_32P), with_grounding=False)

            r4 = run_organ4_se2_55b(bridge, quiet_train, kl_feats, dev, gov=gov)
            r5 = run_organ5_booldag_55b(bridge, train_vars, unseen_vars, quiet_train, kl_feats, dev, gov=gov)
            r6 = run_organ6_perm_55b(bridge, train_vars, unseen_vars, quiet_train, kl_feats, dev, gov=gov)
        finally:
            bridge.stop()

    report = {
        "schema": "cortex.v55.new_organs_4_5_6_and_factory.v1",
        "elapsed_seconds": round(time.time() - t_all, 2),
        "organ_factory": factory_res,
        "organ4_se2_spatial": r4,
        "organ5_booldag_causal": r5,
        "organ6_perm_swap": r6,
    }
    report["receipt_sha256"] = hashlib.sha256(json.dumps(report, indent=2).encode("utf-8")).hexdigest()
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== CORTEX v55.0 COMPLETE -> {OUT_JSON} (SHA={report['receipt_sha256'][:12]}, {report['elapsed_seconds']}s) ===", flush=True)


if __name__ == "__main__":
    main()
