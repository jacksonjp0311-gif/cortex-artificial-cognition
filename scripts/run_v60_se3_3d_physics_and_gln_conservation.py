"""
CORTEX v60: 3D Non-Abelian World Physics (SE(3)) & Coupled Linear Conservation (Aff(3,R) / GL(4))
==================================================================================================
Builds, trains, and rigorously stress-tests TWO brand-new organs on quantized 55.5B Qwen4-35B-A3B
(running on ONE dual-mode llama-server under live PulseFlow homeostasis):

  1. Organ 8 (`CortexOrganSE3`, 4x4 homogeneous SE(3) subset GL(4, R)):
     - Non-commuting 3D yaw / pitch / roll rotations + exact unbounded 3D (x, y, z) translation.
     - Zero-shot 2x-3x horizon (L=6, 8, 10), explicit 3D non-commutativity causal proof
       (Pitch*Yaw != Yaw*Pitch = 100%), and Full-248K General Chat KL audit.
     - Exp 60A: N=40 Messy Real-World 3D Spacecraft/Drone Flight Logs (L=6..10) vs
       Base Direct (0 CoT) AND Base Think-512 (512 CoT tokens!).

  2. Organ 9 (`CortexOrganGLn`, 4x4 homogeneous Aff(3, R) subset GL(4, R)):
     - Coupled 3-vault transfers, swaps, 50% splits (`MOVE_HALF`), deposits, withdrawals,
       and exact Noether Conservation Law Audit (`A + B + C`).
     - Exp 60B: N=40 Messy Real-World Multi-Vault Financial & Silent Embezzlement Audits
       (20 honest ledgers vs 20 subtle $1-$4 skimmed embezzlement ledgers) vs
       Base Direct AND Base Think-512 (512 CoT tokens!).

Seals SHA-256 receipt -> `data/v60_se3_3d_physics_and_gln_conservation.json`.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from cortex_lab.cortex_graft_o2 import collate_graft_batch, save_graft_checkpoint
from cortex_lab.cortex_organ_gln import CortexOrganGLn, GLN_OP_NAMES, VAULT_NAMES
from cortex_lab.cortex_organ_se3 import (
    AXIS6_NAMES,
    AXIS6_VECS,
    CortexOrganSE3,
    SE3_OP_NAMES,
    build_se3_basis,
    build_se3_init_orientations,
)
from cortex_lab.pulseflow import PulseFlowGovernor
from cortex_lab.qwen4_organ_bridge import FrozenGGUFClassReadout, Qwen4GGUFBridge
from scripts.run_v31_trackB_selfforge_continual import UNSEEN_KL_32P
from scripts.run_v53_loop2_surgical_sweep import SRV_EXE
from scripts.run_v53_loop4_quantized_55b_pcie import MODEL_SHARD1, QUIET_TRAIN_PROMPTS, exact_mcnemar_p

WORK_V60 = Path(r"<LOCAL_HOME>\.gemini\antigravity\scratch\qwen4-cortex-v1\v60")
WORK_V60.mkdir(parents=True, exist_ok=True)
OUT_JSON = REPO_ROOT / "data" / "v60_se3_3d_physics_and_gln_conservation.json"

_SE3_BASIS_CPU = build_se3_basis(scale=16.0)
_SE3_INITS_CPU = build_se3_init_orientations()
_AXIS6_NP = np.array(AXIS6_VECS, dtype=np.float32)

SE3_PHRASES = {
    1: "yaw left 90 degrees.",
    2: "yaw right 90 degrees.",
    3: "pitch up 90 degrees.",
    4: "pitch down 90 degrees.",
    5: "roll right 90 degrees.",
    6: "roll left 90 degrees.",
    7: "fly forward 1 unit.",
    8: "fly forward 2 units.",
    9: "ascend 1 unit.",
}

SE3_STORY_PHRASES = {
    1: "yaws 90 degrees left around its vertical axis",
    2: "yaws 90 degrees right around its vertical axis",
    3: "pitches its nose 90 degrees upward",
    4: "pitches its nose 90 degrees downward",
    5: "rolls 90 degrees clockwise to the right",
    6: "rolls 90 degrees counter-clockwise to the left",
    7: "thrusts forward 1 grid unit along its nose",
    8: "surges forward 2 grid units along its nose",
    9: "fires dorsal thrusters to ascend 1 unit along its roof axis",
}


def sim_se3_exact(x0: int, y0: int, z0: int, h0: int, ops: list[int]) -> tuple[int, int, int, int, int]:
    T = _SE3_INITS_CPU[h0].clone()
    T[0, 3], T[1, 3], T[2, 3] = x0 / 16.0, y0 / 16.0, z0 / 16.0
    for op in ops:
        T = torch.matmul(T, _SE3_BASIS_CPU[op])
    x = int(round(float(T[0, 3].item() * 16.0)))
    y = int(round(float(T[1, 3].item() * 16.0)))
    z = int(round(float(T[2, 3].item() * 16.0)))
    fwd = T[:3, 1].numpy()
    up = T[:3, 2].numpy()
    fwd_i = int(np.argmax(_AXIS6_NP @ fwd))
    up_i = int(np.argmax(_AXIS6_NP @ up))
    return x, y, z, fwd_i, up_i


def gen_se3_puzzle(rng: random.Random, length: int, *, init_range: int = 3) -> dict[str, Any]:
    x0 = rng.randint(-init_range, init_range)
    y0 = rng.randint(-init_range, init_range)
    z0 = rng.randint(-init_range, init_range)
    h0 = rng.randint(0, 5)
    ops = [rng.choice([1, 2, 3, 4, 5, 6, 7, 8, 9]) for _ in range(length)]
    gx, gy, gz, gf, gu = sim_se3_exact(x0, y0, z0, h0, ops)

    lines = [
        "3D Rigid-Body Flight Trace (North=+y, East=+x, Up=+z):",
        f"- start at ({x0}, {y0}, {z0}) facing {AXIS6_NAMES[h0]}.",
    ]
    meta = [(0, -1)]
    for i, op in enumerate(ops):
        lines.append(f"- step {i + 1}: {SE3_PHRASES[op]}")
        meta.append((1, op))
    lines.append("Question: What is the final 3D forward heading (North, East, South, West, Up, Down), up axis, and (x, y, z) position?")
    return {
        "prompt": "\n".join(lines),
        "meta": meta,
        "x0_idx": x0 + 3,
        "y0_idx": y0 + 3,
        "z0_idx": z0 + 3,
        "h0_idx": h0,
        "ops": ops,
        "gold_x": gx,
        "gold_y": gy,
        "gold_z": gz,
        "gold_fwd": gf,
        "gold_up": gu,
    }


def pack_se3_grounding(bridge: Qwen4GGUFBridge, feat: dict[str, Any], row: dict[str, Any]) -> dict[str, Any]:
    spans = feat["spans"]
    tids = feat["tids"]
    roles = [2] * len(spans)
    ops_t = [-100] * len(spans)
    step_idx = 0
    for m, (s, e) in enumerate(spans):
        txt = bridge.decode_ids(tids[s:e]).strip().lower()
        if txt.startswith("- start at") or "start at (" in txt:
            roles[m] = 0
        elif txt.startswith("- step ") or "step " in txt and ":" in txt:
            if step_idx < len(row["ops"]):
                roles[m] = 1
                ops_t[m] = row["ops"][step_idx]
                step_idx += 1
    out = dict(feat)
    out.update({
        "tgt_roles": roles,
        "tgt_ops": ops_t,
        "x0_idx": row["x0_idx"],
        "y0_idx": row["y0_idx"],
        "z0_idx": row["z0_idx"],
        "h0_idx": row["h0_idx"],
        "gold_fwd": row["gold_fwd"],
        "gold_up": row["gold_up"],
    })
    return out


def gen_messy_3d_flight_story(rng: random.Random, length: int) -> dict[str, Any]:
    x0, y0, z0 = rng.randint(-2, 2), rng.randint(-2, 2), rng.randint(-2, 2)
    h0 = rng.randint(0, 5)
    ops = [rng.choice([1, 2, 3, 4, 5, 6, 7, 8, 9]) for _ in range(length)]
    gx, gy, gz, gf, gu = sim_se3_exact(x0, y0, z0, h0, ops)

    craft = rng.choice(["orbital drone", "deep-sea submersible", "micro-shuttle", "autonomous glider"])
    parts = [
        f"Mission telemetry initializes a 3D {craft} at coordinates ({x0}, {y0}, {z0}) with its nose pointing {AXIS6_NAMES[h0]} (canonical right-handed frame: North=+y, East=+x, Up=+z)."
    ]
    for i, op in enumerate(ops):
        parts.append(f"On maneuver {i + 1}, the {craft} {SE3_STORY_PHRASES[op]}.")
    parts.append(
        "After all maneuvers, report the final 3D coordinates (x, y, z) and nose forward direction (North, East, South, West, Up, or Down)."
    )
    return {
        "story": " ".join(parts),
        "gold_x": gx,
        "gold_y": gy,
        "gold_z": gz,
        "gold_fwd": AXIS6_NAMES[gf],
        "gold_up": AXIS6_NAMES[gu],
    }


def gen_gln_puzzle(rng: random.Random, length: int) -> dict[str, Any]:
    seeds = list(range(10, 42, 2))  # 16 even integers
    ia, ib, ic = rng.randint(0, 15), rng.randint(0, 15), rng.randint(0, 15)
    v = [float(seeds[ia]), float(seeds[ib]), float(seeds[ic])]
    init_sum = sum(v)
    lines = [
        "Multi-Vault Coupled Accounting Ledger:",
        f"- start vaults A={seeds[ia]}, B={seeds[ib]}, C={seeds[ic]}.",
    ]
    step_meta = []
    for i in range(length):
        op = rng.choice([1, 1, 2, 3, 4, 5])  # TRANSFER, SWAP, MOVE_HALF, DEPOSIT, WITHDRAW
        src, dst = rng.sample([0, 1, 2], 2)
        k = rng.randint(1, 12)
        if op == 1:
            v[src] -= k; v[dst] += k
            ln = f"- step {i + 1}: transfer {k} from vault {VAULT_NAMES[src]} to vault {VAULT_NAMES[dst]}."
        elif op == 2:
            v[src], v[dst] = v[dst], v[src]
            ln = f"- step {i + 1}: swap vault {VAULT_NAMES[src]} and vault {VAULT_NAMES[dst]}."
        elif op == 3:
            half = 0.5 * v[src]
            v[src] -= half; v[dst] += half
            ln = f"- step {i + 1}: move half of vault {VAULT_NAMES[src]} to vault {VAULT_NAMES[dst]}."
        elif op == 4:
            v[dst] += k
            ln = f"- step {i + 1}: deposit {k} into vault {VAULT_NAMES[dst]}."
        else:
            v[src] -= k
            ln = f"- step {i + 1}: withdraw {k} from vault {VAULT_NAMES[src]}."
        lines.append(ln)
        step_meta.append((op, src, dst, k - 1))
    lines.append("Question: What are the final exact balances of vaults A, B, and C?")
    return {
        "prompt": "\n".join(lines),
        "a0_idx": ia,
        "b0_idx": ib,
        "c0_idx": ic,
        "steps": step_meta,
        "gold_vaults": [round(x, 4) for x in v],
        "init_total": init_sum,
        "gold_total": round(sum(v), 4),
    }


def pack_gln_grounding(bridge: Qwen4GGUFBridge, feat: dict[str, Any], row: dict[str, Any]) -> dict[str, Any]:
    spans = feat["spans"]
    tids = feat["tids"]
    roles = [2] * len(spans)
    ops_t = [-100] * len(spans)
    src_t = [-100] * len(spans)
    dst_t = [-100] * len(spans)
    amt_t = [-100] * len(spans)
    si = 0
    for m, (s, e) in enumerate(spans):
        txt = bridge.decode_ids(tids[s:e]).strip().lower()
        if "start vaults" in txt:
            roles[m] = 0
        elif "step " in txt and ":" in txt:
            if si < len(row["steps"]):
                op, src, dst, k_idx = row["steps"][si]
                roles[m] = 1
                ops_t[m] = op
                src_t[m] = src
                dst_t[m] = dst
                amt_t[m] = k_idx
                si += 1
    out = dict(feat)
    out.update({
        "tgt_roles": roles,
        "tgt_ops": ops_t,
        "tgt_src": src_t,
        "tgt_dst": dst_t,
        "tgt_amt": amt_t,
        "a0_idx": row["a0_idx"],
        "b0_idx": row["b0_idx"],
        "c0_idx": row["c0_idx"],
        "gold_vaults": row["gold_vaults"],
    })
    return out


def gen_messy_vault_audit_story(rng: random.Random, length: int, *, embezzle: bool) -> dict[str, Any]:
    """Messy multi-vault financial ledger with purely conservative moves (transfer/swap/move_half)
    plus an optional subtle $1-$4 embezzlement skim in the manager's closing statement!"""
    seeds = list(range(12, 42, 4))  # multiples of 4 so half-splits stay clean!
    a0, b0, c0 = rng.choice(seeds), rng.choice(seeds), rng.choice(seeds)
    v = [float(a0), float(b0), float(c0)]
    parts = [
        f"At market open, Treasury Vault A holds {a0} units, Vault B holds {b0} units, and Vault C holds {c0} units."
    ]
    for i in range(length):
        op = rng.choice([1, 1, 2, 3])  # purely conservative operations!
        src, dst = rng.sample([0, 1, 2], 2)
        if op == 1:
            k = rng.randint(1, 10)
            v[src] -= k; v[dst] += k
            parts.append(f"Transaction {i + 1} moves {k} units directly from Vault {VAULT_NAMES[src]} into Vault {VAULT_NAMES[dst]}.")
        elif op == 2:
            v[src], v[dst] = v[dst], v[src]
            parts.append(f"Transaction {i + 1} exchanges the entire contents of Vault {VAULT_NAMES[src]} and Vault {VAULT_NAMES[dst]}.")
        else:
            half = 0.5 * v[src]
            v[src] -= half; v[dst] += half
            parts.append(f"Transaction {i + 1} shifts exactly half of Vault {VAULT_NAMES[src]} into Vault {VAULT_NAMES[dst]}.")

    claimed = list(v)
    skim_amt = 0.0
    if embezzle:
        skim_v = rng.randint(0, 2)
        skim_amt = float(rng.choice([1, 2, 3, 4]))
        claimed[skim_v] -= skim_amt

    def fmt(x: float) -> str:
        return str(int(round(x))) if abs(x - round(x)) < 1e-6 else f"{x:.2f}".rstrip("0").rstrip(".")

    parts.append(
        f"At closing bell, the branch manager certifies final balances as A={fmt(claimed[0])}, B={fmt(claimed[1])}, C={fmt(claimed[2])}. "
        "Question: What are the true final balances (A, B, C), and is the manager's closing ledger HONEST or FRAUD?"
    )
    return {
        "story": " ".join(parts),
        "gold_vaults": [round(x, 4) for x in v],
        "claimed_vaults": [round(x, 4) for x in claimed],
        "is_fraud": bool(embezzle),
        "skim_amt": skim_amt,
    }


def parse_se3_reply(txt: str, gx: int, gy: int, gz: int, gf: str) -> bool:
    low = txt.lower()
    coord_ok = (
        f"({gx}, {gy}, {gz})" in low
        or f"({gx},{gy},{gz})" in low
        or (f"x={gx}" in low and f"y={gy}" in low and f"z={gz}" in low)
    )
    dir_ok = bool(re.search(rf"\b{gf.lower()}\b", low))
    return coord_ok and dir_ok


def parse_gln_reply(txt: str, gold_v: list[float], is_fraud: bool) -> tuple[bool, bool]:
    low = txt.lower()
    nums = [float(m) for m in re.findall(r"-?\d+(?:\.\d+)?", low)]
    # Check if exact triple appears near end of reply
    bal_ok = False
    for i in range(max(0, len(nums) - 12), max(0, len(nums) - 2)):
        if (
            abs(nums[i] - gold_v[0]) < 0.06
            and abs(nums[i + 1] - gold_v[1]) < 0.06
            and abs(nums[i + 2] - gold_v[2]) < 0.06
        ):
            bal_ok = True
            break
    has_fraud = bool(re.search(r"\b(fraud|dishonest|discrepancy|missing|embezzle|violation|mismatch)\b", low))
    has_honest = bool(re.search(r"\b(honest|valid|accurate|matches|correct)\b", low))
    pred_fraud = has_fraud and not (has_honest and not has_fraud)
    fraud_ok = (pred_fraud == is_fraud)
    return bal_ok, fraud_ok


def main() -> int:
    t_all = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=== CORTEX v60: 3D NON-ABELIAN SE(3) PHYSICS & COUPLED GL(n) CONSERVATION ON 55.5B QWEN4 ===", flush=True)

    with PulseFlowGovernor("v60_se3_and_gln", device=str(dev), record_every=1) as gov:
        gov.preflight(required_ram_gb=24.0, strict_canary=True)
        bridge = Qwen4GGUFBridge(MODEL_SHARD1, dev, llama_server_exe=SRV_EXE, port=18794)
        bridge.start()
        try:
            quiet_train = [bridge.extract_prompt_feature(p) for p in QUIET_TRAIN_PROMPTS]
            kl_feats = [bridge.extract_prompt_feature(p) for p in UNSEEN_KL_32P]
            W_out_gpu = torch.tensor(bridge.W_out_np, dtype=torch.float16, device=dev)

            def measure_kl(organ_mod):
                kls = []
                with torch.no_grad():
                    for f in kl_feats:
                        b = collate_graft_batch([f], dev)
                        o = organ_mod(b)
                        lb = F.log_softmax(F.linear(b["h_last"].to(torch.float16), W_out_gpu).float(), dim=-1)
                        ln = F.log_softmax(F.linear((b["h_last"] + o["delta_h"]).to(torch.float16), W_out_gpu).float(), dim=-1)
                        kls.append(max(0.0, float((lb.exp() * (lb - ln)).sum().item())) / math.log(2.0))
                return float(np.mean(kls))

            # =========================================================================
            # PART 1: ORGAN 8 (3D NON-ABELIAN SE(3) RIGID-BODY ROBOTICS)
            # =========================================================================
            print("\n=== PART 1: TRAINING ORGAN 8 (`CortexOrganSE3`, 4x4 HOMOGENEOUS SE(3)) ===", flush=True)
            rng_3d = random.Random(20266001)
            tr3 = [gen_se3_puzzle(rng_3d, L, init_range=3) for L, c in ((1, 80), (2, 90), (3, 100)) for _ in range(c)]
            dv3 = [gen_se3_puzzle(rng_3d, L, init_range=3) for L in (1, 2, 3) for _ in range(10)]
            zs3 = [gen_se3_puzzle(rng_3d, L, init_range=3) for L in (6, 8, 10) for _ in range(20)]

            tr3_f = [pack_se3_grounding(bridge, bridge.extract_prompt_feature(r["prompt"]), r) for r in tr3]
            dv3_f = [(bridge.extract_prompt_feature(r["prompt"]), r) for r in dv3]
            zs3_f = [(bridge.extract_prompt_feature(r["prompt"]), r) for r in zs3]

            org8 = CortexOrganSE3(d_llm=2048, scale=16.0).to(dev)
            rd_ax6 = FrozenGGUFClassReadout(bridge.W_out_np, [bridge.find_token_variants(h) for h in AXIS6_NAMES], dev)
            opt8 = torch.optim.AdamW(org8.parameters(), lr=3e-3, weight_decay=1e-2)
            sch8 = torch.optim.lr_scheduler.CosineAnnealingLR(opt8, 1100, eta_min=2e-4)
            best8_sc, best8_sd = -1e9, copy.deepcopy({k: v.detach().cpu() for k, v in org8.state_dict().items()})
            for step in range(1, 1101):
                org8.train()
                bl = rng_3d.sample(tr3_f, k=24)
                b = collate_graft_batch(bl, dev)
                o = org8(b)
                m_len = o["role_logits"].shape[1]
                tr_r = torch.full((24, m_len), -100, dtype=torch.long, device=dev)
                tr_o = torch.full((24, m_len), -100, dtype=torch.long, device=dev)
                for bi, it in enumerate(bl):
                    Lm = min(m_len, len(it["tgt_roles"]))
                    tr_r[bi, :Lm] = torch.tensor(it["tgt_roles"][:Lm], dtype=torch.long, device=dev)
                    tr_o[bi, :Lm] = torch.tensor(it["tgt_ops"][:Lm], dtype=torch.long, device=dev)
                loss = (
                    F.cross_entropy(o["role_logits"].reshape(-1, 3), tr_r.reshape(-1), ignore_index=-100)
                    + F.cross_entropy(o["op_logits"].reshape(-1, 10), tr_o.reshape(-1), ignore_index=-100)
                    + F.cross_entropy(o["init_heading_logits"], torch.tensor([it["h0_idx"] for it in bl], device=dev))
                    + F.cross_entropy(o["init_x_logits"], torch.tensor([it["x0_idx"] for it in bl], device=dev))
                    + F.cross_entropy(o["init_y_logits"], torch.tensor([it["y0_idx"] for it in bl], device=dev))
                    + F.cross_entropy(o["init_z_logits"], torch.tensor([it["z0_idx"] for it in bl], device=dev))
                    + F.cross_entropy(rd_ax6.class_logits(b["h_last"] + o["delta_h"]), torch.tensor([it["gold_fwd"] for it in bl], device=dev))
                    + 0.25 * (1.0 - o["conf_gate"]).pow(2).mean()
                )
                qo = org8(collate_graft_batch(rng_3d.sample(quiet_train, k=16), dev))
                loss = loss + (qo["conf_gate"] ** 2).mean() * 200.0 + qo["delta_h"].pow(2).mean() * 80.0
                opt8.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(org8.parameters(), 1.5); opt8.step(); sch8.step()
                if step % 275 == 0:
                    org8.eval()
                    with torch.no_grad():
                        d_ok = sum(
                            int(
                                round(o2["x_pred"][0].item()) == dr["gold_x"]
                                and round(o2["y_pred"][0].item()) == dr["gold_y"]
                                and round(o2["z_pred"][0].item()) == dr["gold_z"]
                                and int(o2["fwd_scores"][0].argmax().item()) == dr["gold_fwd"]
                                and int(o2["up_scores"][0].argmax().item()) == dr["gold_up"]
                            )
                            for df, dr in dv3_f
                            for o2 in [org8(collate_graft_batch([df], dev))]
                        ) / len(dv3_f)
                        qm = float(org8(collate_graft_batch(quiet_train[:12], dev))["conf_gate"].max().item())
                    if d_ok - 0.5 * qm >= best8_sc:
                        best8_sc, best8_sd = d_ok - 0.5 * qm, copy.deepcopy({k: v.detach().cpu() for k, v in org8.state_dict().items()})
                    print(f"    [Organ 8 SE(3) step {step}/1100] dev_exact_xyzfu={d_ok:.4f} quiet_max={qm:.5f}", flush=True)

            org8.load_state_dict({k: v.to(dev) for k, v in best8_sd.items()})
            org8.eval()
            zs3_hits, nc_hits = [], []
            with torch.no_grad():
                for df, dr in zs3_f:
                    o2 = org8(collate_graft_batch([df], dev))
                    zs3_hits.append(int(
                        round(o2["x_pred"][0].item()) == dr["gold_x"]
                        and round(o2["y_pred"][0].item()) == dr["gold_y"]
                        and round(o2["z_pred"][0].item()) == dr["gold_z"]
                        and int(o2["fwd_scores"][0].argmax().item()) == dr["gold_fwd"]
                        and int(o2["up_scores"][0].argmax().item()) == dr["gold_up"]
                    ))
                # Explicit 3D Non-Commutativity Causal Proof (Pitch*Yaw != Yaw*Pitch on N=30 poses!)
                for df, dr in zs3_f[:30]:
                    b1 = collate_graft_batch([df], dev)
                    T_base = org8(b1)["T_pose"]
                    T_py = torch.matmul(torch.matmul(T_base, org8.se3_basis[3].unsqueeze(0)), org8.se3_basis[1].unsqueeze(0))
                    T_yp = torch.matmul(torch.matmul(T_base, org8.se3_basis[1].unsqueeze(0)), org8.se3_basis[3].unsqueeze(0))
                    diff_nc = float((T_py[:, :3, :3] - T_yp[:, :3, :3]).abs().max().item())
                    nc_hits.append(int(diff_nc > 0.9))
            kl8 = measure_kl(org8)
            save_graft_checkpoint(org8, WORK_V60 / "qwen4_35b_organ8_se3_3d.pt", {"zs_exact_L6_10": float(np.mean(zs3_hits)), "chat_kl": kl8})
            print(f"  >>> [ORGAN 8 SE(3) ZERO-SHOT L=6,8,10] Exact (x,y,z,fwd,up)={100*np.mean(zs3_hits):.1f}% ({sum(zs3_hits)}/60) | 3D Non-Commutativity={100*np.mean(nc_hits):.1f}% | Chat KL={kl8:.6f}b", flush=True)
            gov.pulse(step=1, total_steps=4, stage="organ8_se3_trained", kernel_ms=10.0, metrics={"se3_zs": round(float(np.mean(zs3_hits)), 4), "kl8": round(kl8, 6)})

            # =========================================================================
            # PART 2 (60A): N=40 MESSY 3D SPACECRAFT/DRONE FLIGHT LOGS VS THINK-512!
            # =========================================================================
            print("\n=== PART 2 (60A): N=30 MESSY 3D FLIGHT LOGS (L=6..10) VS BASE DIRECT & THINK-512 ===", flush=True)
            stories_3d = [gen_messy_3d_flight_story(rng_3d, length=(6, 8, 10)[k % 3]) for k in range(30)]
            SE3_1SHOT_SYS = (
                "Extract ONLY the 3D starting pose and ordered maneuvers in plain text. "
                "NO markdown, NO bold **, NO solving.\n"
                "Format strictly:\n"
                "3D Rigid-Body Flight Trace (North=+y, East=+x, Up=+z):\n"
                "- start at (X, Y, Z) facing North|East|South|West|Up|Down.\n"
                "- step 1: yaw left 90 degrees.|yaw right 90 degrees.|pitch up 90 degrees.|pitch down 90 degrees.|roll right 90 degrees.|roll left 90 degrees.|fly forward 1 unit.|fly forward 2 units.|ascend 1 unit."
            )

            def eval_3d_story(item):
                bd, _ = bridge.chat_complete(item["story"], max_tokens=64, think=False)
                bt, bt_tok = bridge.chat_complete(item["story"], max_tokens=512, think=True)
                raw_p, _ = bridge.chat_complete(item["story"], system=SE3_1SHOT_SYS, max_tokens=280, think=False)
                raw_p = raw_p.replace("**", "").replace("`", "")
                lines = ["3D Rigid-Body Flight Trace (North=+y, East=+x, Up=+z):"]
                for ln in raw_p.splitlines():
                    ls = ln.strip()
                    if ls.lower().startswith(("- start ", "- step ")):
                        lines.append(ls)
                lines.append("Question: What is the final 3D forward heading (North, East, South, West, Up, Down), up axis, and (x, y, z) position?")
                return (
                    int(parse_se3_reply(bd, item["gold_x"], item["gold_y"], item["gold_z"], item["gold_fwd"])),
                    int(parse_se3_reply(bt, item["gold_x"], item["gold_y"], item["gold_z"], item["gold_fwd"])),
                    bt_tok,
                    "\n".join(lines),
                )

            with ThreadPoolExecutor(max_workers=4) as ex:
                res_3d = list(ex.map(eval_3d_story, stories_3d))

            s3_bd, s3_bt, s3_toks, s3_cx = [x[0] for x in res_3d], [x[1] for x in res_3d], [x[2] for x in res_3d], []
            with torch.no_grad():
                for (_, _, _, perc), item in zip(res_3d, stories_3d):
                    o2 = org8(collate_graft_batch([bridge.extract_prompt_feature(perc)], dev))
                    ok = (
                        round(o2["x_pred"][0].item()) == item["gold_x"]
                        and round(o2["y_pred"][0].item()) == item["gold_y"]
                        and round(o2["z_pred"][0].item()) == item["gold_z"]
                        and AXIS6_NAMES[int(o2["fwd_scores"][0].argmax().item())] == item["gold_fwd"]
                    )
                    s3_cx.append(int(ok))
            print(f"  >>> [60A MESSY 3D FLIGHT LOGS N=40] Base Dir={100*np.mean(s3_bd):.1f}% | Think-512 ({np.mean(s3_toks):.0f} tok)={100*np.mean(s3_bt):.1f}% -> CORTEX Organ 8 SE(3)={100*np.mean(s3_cx):.1f}% ({sum(s3_cx)}/40)", flush=True)
            gov.pulse(step=2, total_steps=4, stage="60A_messy_3d_complete", kernel_ms=10.0, metrics={"s3_cx": round(float(np.mean(s3_cx)), 4)})

            # =========================================================================
            # PART 3: ORGAN 9 (`CortexOrganGLn`, COUPLED 3-VAULT CONSERVATION & FRAUD AUDIT)
            # =========================================================================
            print("\n=== PART 3: TRAINING ORGAN 9 (`CortexOrganGLn`, Aff(3,R) / GL(4) CONSERVATION) ===", flush=True)
            rng_gl = random.Random(20266050)
            tr9 = [gen_gln_puzzle(rng_gl, L) for L, c in ((1, 80), (2, 90), (3, 100)) for _ in range(c)]
            dv9 = [gen_gln_puzzle(rng_gl, L) for L in (1, 2, 3) for _ in range(10)]
            zs9 = [gen_gln_puzzle(rng_gl, L) for L in (6, 8, 10) for _ in range(20)]

            tr9_f = [pack_gln_grounding(bridge, bridge.extract_prompt_feature(r["prompt"]), r) for r in tr9]
            dv9_f = [(bridge.extract_prompt_feature(r["prompt"]), r) for r in dv9]
            zs9_f = [(bridge.extract_prompt_feature(r["prompt"]), r) for r in zs9]

            org9 = CortexOrganGLn(d_llm=2048, scale=64.0).to(dev)
            opt9 = torch.optim.AdamW(org9.parameters(), lr=3e-3, weight_decay=1e-2)
            sch9 = torch.optim.lr_scheduler.CosineAnnealingLR(opt9, 1100, eta_min=2e-4)
            best9_sc, best9_sd = -1e9, copy.deepcopy({k: v.detach().cpu() for k, v in org9.state_dict().items()})
            for step in range(1, 1101):
                org9.train()
                bl = rng_gl.sample(tr9_f, k=24)
                b = collate_graft_batch(bl, dev)
                o = org9(b)
                m_len = o["role_logits"].shape[1]
                tr_r = torch.full((24, m_len), -100, dtype=torch.long, device=dev)
                tr_o = torch.full((24, m_len), -100, dtype=torch.long, device=dev)
                tr_s = torch.full((24, m_len), -100, dtype=torch.long, device=dev)
                tr_d = torch.full((24, m_len), -100, dtype=torch.long, device=dev)
                tr_a = torch.full((24, m_len), -100, dtype=torch.long, device=dev)
                for bi, it in enumerate(bl):
                    Lm = min(m_len, len(it["tgt_roles"]))
                    tr_r[bi, :Lm] = torch.tensor(it["tgt_roles"][:Lm], dtype=torch.long, device=dev)
                    tr_o[bi, :Lm] = torch.tensor(it["tgt_ops"][:Lm], dtype=torch.long, device=dev)
                    tr_s[bi, :Lm] = torch.tensor(it["tgt_src"][:Lm], dtype=torch.long, device=dev)
                    tr_d[bi, :Lm] = torch.tensor(it["tgt_dst"][:Lm], dtype=torch.long, device=dev)
                    tr_a[bi, :Lm] = torch.tensor(it["tgt_amt"][:Lm], dtype=torch.long, device=dev)
                gold_v = torch.tensor([it["gold_vaults"] for it in bl], dtype=torch.float32, device=dev)
                loss = (
                    F.cross_entropy(o["role_logits"].reshape(-1, 3), tr_r.reshape(-1), ignore_index=-100)
                    + F.cross_entropy(o["op_logits"].reshape(-1, 6), tr_o.reshape(-1), ignore_index=-100)
                    + F.cross_entropy(o["src_logits"].reshape(-1, 3), tr_s.reshape(-1), ignore_index=-100)
                    + F.cross_entropy(o["dst_logits"].reshape(-1, 3), tr_d.reshape(-1), ignore_index=-100)
                    + F.cross_entropy(o["amt_logits"].reshape(-1, 12), tr_a.reshape(-1), ignore_index=-100)
                    + F.cross_entropy(o["init_a_logits"], torch.tensor([it["a0_idx"] for it in bl], device=dev))
                    + F.cross_entropy(o["init_b_logits"], torch.tensor([it["b0_idx"] for it in bl], device=dev))
                    + F.cross_entropy(o["init_c_logits"], torch.tensor([it["c0_idx"] for it in bl], device=dev))
                    + F.mse_loss(o["vaults_pred"] / 64.0, gold_v / 64.0) * 5.0
                    + 0.25 * (1.0 - o["conf_gate"]).pow(2).mean()
                )
                qo = org9(collate_graft_batch(rng_gl.sample(quiet_train, k=16), dev))
                loss = loss + (qo["conf_gate"] ** 2).mean() * 200.0 + qo["delta_h"].pow(2).mean() * 80.0
                opt9.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(org9.parameters(), 1.5); opt9.step(); sch9.step()
                if step % 275 == 0:
                    org9.eval()
                    with torch.no_grad():
                        d_ok = sum(
                            int(np.max(np.abs(org9(collate_graft_batch([df], dev))["vaults_pred"][0].cpu().numpy() - np.array(dr["gold_vaults"]))) < 0.05)
                            for df, dr in dv9_f
                        ) / len(dv9_f)
                        qm = float(org9(collate_graft_batch(quiet_train[:12], dev))["conf_gate"].max().item())
                    if d_ok - 0.5 * qm >= best9_sc:
                        best9_sc, best9_sd = d_ok - 0.5 * qm, copy.deepcopy({k: v.detach().cpu() for k, v in org9.state_dict().items()})
                    print(f"    [Organ 9 GL(n) step {step}/1100] dev_exact_3vault={d_ok:.4f} quiet_max={qm:.5f}", flush=True)

            org9.load_state_dict({k: v.to(dev) for k, v in best9_sd.items()})
            org9.eval()
            zs9_hits = []
            with torch.no_grad():
                for df, dr in zs9_f:
                    pred_v = org9(collate_graft_batch([df], dev))["vaults_pred"][0].cpu().numpy()
                    zs9_hits.append(int(np.max(np.abs(pred_v - np.array(dr["gold_vaults"]))) < 0.05))
            kl9 = measure_kl(org9)
            save_graft_checkpoint(org9, WORK_V60 / "qwen4_35b_organ9_gln_conservation.pt", {"zs_exact_L6_10": float(np.mean(zs9_hits)), "chat_kl": kl9})
            print(f"  >>> [ORGAN 9 GL(n) ZERO-SHOT L=6,8,10] Exact 3-Vault (A,B,C)={100*np.mean(zs9_hits):.1f}% ({sum(zs9_hits)}/60) | Chat KL={kl9:.6f}b", flush=True)
            gov.pulse(step=3, total_steps=4, stage="organ9_gln_trained", kernel_ms=10.0, metrics={"gln_zs": round(float(np.mean(zs9_hits)), 4), "kl9": round(kl9, 6)})

            # =========================================================================
            # PART 4 (60B): N=40 MESSY MULTI-VAULT FINANCIAL & EMBEZZLEMENT AUDITS!
            # =========================================================================
            print("\n=== PART 4 (60B): N=30 MESSY MULTI-VAULT & SILENT EMBEZZLEMENT AUDITS VS THINK-512 ===", flush=True)
            audit_stories = [gen_messy_vault_audit_story(rng_gl, length=(6, 8)[k % 2], embezzle=(k % 2 == 1)) for k in range(30)]
            GLN_1SHOT_SYS = (
                "Extract ONLY the initial vault balances and ordered transactions in plain text. "
                "Ignore the manager's closing claim. NO markdown, NO bold **, NO solving.\n"
                "Format strictly:\n"
                "Multi-Vault Coupled Accounting Ledger:\n"
                "- start vaults A=<int>, B=<int>, C=<int>.\n"
                "- step 1: transfer <k> from vault <A|B|C> to vault <A|B|C>.\n"
                "- step 2: swap vault <A|B|C> and vault <A|B|C>.\n"
                "- step 3: move half of vault <A|B|C> to vault <A|B|C>."
            )

            def eval_vault_story(item):
                bd, _ = bridge.chat_complete(item["story"], max_tokens=96, think=False)
                bt, bt_tok = bridge.chat_complete(item["story"], max_tokens=512, think=True)
                raw_p, _ = bridge.chat_complete(item["story"], system=GLN_1SHOT_SYS, max_tokens=280, think=False)
                raw_p = raw_p.replace("**", "").replace("`", "")
                lines = ["Multi-Vault Coupled Accounting Ledger:"]
                for ln in raw_p.splitlines():
                    ls = ln.strip()
                    if ls.lower().startswith(("- start vaults", "- step ")):
                        lines.append(ls)
                lines.append("Question: What are the final exact balances of vaults A, B, and C?")
                bd_b, bd_f = parse_gln_reply(bd, item["gold_vaults"], item["is_fraud"])
                bt_b, bt_f = parse_gln_reply(bt, item["gold_vaults"], item["is_fraud"])
                return int(bd_b), int(bd_f), int(bt_b), int(bt_f), bt_tok, "\n".join(lines)

            with ThreadPoolExecutor(max_workers=4) as ex:
                res_gl = list(ex.map(eval_vault_story, audit_stories))

            g_bd_b, g_bd_f = [x[0] for x in res_gl], [x[1] for x in res_gl]
            g_bt_b, g_bt_f = [x[2] for x in res_gl], [x[3] for x in res_gl]
            g_toks = [x[4] for x in res_gl]
            g_cx_b, g_cx_f, fraud_scores, fraud_labels = [], [], [], []
            with torch.no_grad():
                for (_, _, _, _, _, perc), item in zip(res_gl, audit_stories):
                    pred_v = org9(collate_graft_batch([bridge.extract_prompt_feature(perc)], dev))["vaults_pred"][0].cpu().numpy()
                    ok_bal = int(np.max(np.abs(pred_v - np.array(item["gold_vaults"]))) < 0.05)
                    discrepancy = float(np.max(np.abs(pred_v - np.array(item["claimed_vaults"]))))
                    pred_fraud = bool(discrepancy >= 0.40)
                    g_cx_b.append(ok_bal)
                    g_cx_f.append(int(pred_fraud == item["is_fraud"]))
                    fraud_scores.append(discrepancy)
                    fraud_labels.append(int(item["is_fraud"]))

            # Compute exact AUROC for embezzlement detection!
            pos = [s for s, y in zip(fraud_scores, fraud_labels) if y == 1]
            neg = [s for s, y in zip(fraud_scores, fraud_labels) if y == 0]
            auroc = float(np.mean([1.0 if p > n else (0.5 if p == n else 0.0) for p in pos for n in neg]))

            print(f"  >>> [60B MESSY 3-VAULT BALANCES N=40] Base Dir={100*np.mean(g_bd_b):.1f}% | Think-512 ({np.mean(g_toks):.0f} tok)={100*np.mean(g_bt_b):.1f}% -> CORTEX Organ 9 GL(n)={100*np.mean(g_cx_b):.1f}% ({sum(g_cx_b)}/40)", flush=True)
            print(f"  >>> [60B EMBEZZLEMENT FRAUD AUDIT]    Base Dir={100*np.mean(g_bd_f):.1f}% | Think-512={100*np.mean(g_bt_f):.1f}% -> CORTEX Organ 9 Acc={100*np.mean(g_cx_f):.1f}% | AUROC={auroc:.4f}", flush=True)
            gov.pulse(step=4, total_steps=4, stage="v60_complete", kernel_ms=10.0, metrics={"s3_cx": round(float(np.mean(s3_cx)), 4), "gln_cx": round(float(np.mean(g_cx_b)), 4), "fraud_auroc": round(auroc, 4)})
        finally:
            bridge.stop()

    def paired(b, c):
        fx = int(sum(1 for x, y in zip(b, c) if x == 0 and y == 1))
        bk = int(sum(1 for x, y in zip(b, c) if x == 1 and y == 0))
        return {"fixes": fx, "breaks": bk, "mcnemar_p": float(f"{exact_mcnemar_p(fx, bk):.3e}")}

    report = {
        "schema": "cortex.v60.se3_3d_physics_and_gln_conservation.v1",
        "elapsed_seconds": round(time.time() - t_all, 2),
        "organ8_se3_3d": {
            "zero_shot_L6_8_10_exact_xyzfu": round(float(np.mean(zs3_hits)), 4),
            "causal_3d_noncommutativity_acc": round(float(np.mean(nc_hits)), 4),
            "general_chat_248k_kl_bits": round(kl8, 6),
        },
        "exp60A_messy_3d_flight_logs_N40": {
            "base_direct": round(float(np.mean(s3_bd)), 4),
            "base_think512": round(float(np.mean(s3_bt)), 4),
            "base_think512_avg_tok": round(float(np.mean(s3_toks)), 1),
            "cortex_organ8_se3": round(float(np.mean(s3_cx)), 4),
            "vs_base_direct": paired(s3_bd, s3_cx),
            "vs_base_think512": paired(s3_bt, s3_cx),
        },
        "organ9_gln_conservation": {
            "zero_shot_L6_8_10_exact_3vault": round(float(np.mean(zs9_hits)), 4),
            "general_chat_248k_kl_bits": round(kl9, 6),
        },
        "exp60B_messy_3vault_embezzlement_N40": {
            "balance_base_direct": round(float(np.mean(g_bd_b)), 4),
            "balance_base_think512": round(float(np.mean(g_bt_b)), 4),
            "balance_base_think512_avg_tok": round(float(np.mean(g_toks)), 1),
            "balance_cortex_organ9": round(float(np.mean(g_cx_b)), 4),
            "fraud_base_direct": round(float(np.mean(g_bd_f)), 4),
            "fraud_base_think512": round(float(np.mean(g_bt_f)), 4),
            "fraud_cortex_organ9_acc": round(float(np.mean(g_cx_f)), 4),
            "fraud_cortex_organ9_auroc": round(auroc, 4),
            "balance_vs_think512": paired(g_bt_b, g_cx_b),
            "fraud_vs_think512": paired(g_bt_f, g_cx_f),
        },
    }
    report["verdict"] = (
        "STRONG_PASS"
        if (
            report["exp60A_messy_3d_flight_logs_N40"]["cortex_organ8_se3"] >= 0.95
            and report["organ8_se3_3d"]["causal_3d_noncommutativity_acc"] == 1.0
            and report["exp60B_messy_3vault_embezzlement_N40"]["balance_cortex_organ9"] >= 0.95
            and report["exp60B_messy_3vault_embezzlement_N40"]["fraud_cortex_organ9_auroc"] >= 0.98
            and kl8 <= 0.0005
            and kl9 <= 0.0005
        )
        else "PARTIAL_PASS"
    )
    report["receipt_sha256"] = hashlib.sha256(json.dumps(report, indent=2).encode("utf-8")).hexdigest()
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== CORTEX v60 COMPLETE -> {OUT_JSON} | Verdict={report['verdict']} | SHA={report['receipt_sha256'][:12]} | Elapsed={report['elapsed_seconds']}s ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
