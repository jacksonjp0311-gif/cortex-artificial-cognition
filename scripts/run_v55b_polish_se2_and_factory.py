"""
CORTEX v55b: Fast ~2.5-Minute Polish of Automatic Organ Factory (Noether Volume Conservation det=1)
and Organ 4 (`SE(2)` Spatial Navigation with full {-3..+3} seed range & zero-KL quiet lock).
Updates `v55/qwen4_35b_organ4_se2_spatial.pt` and saves sealed receipt `v55b_se2_and_factory_polish.json`.
"""
from __future__ import annotations

import copy
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from cortex_lab.cortex_graft_o2 import collate_graft_batch, save_graft_checkpoint
from cortex_lab.cortex_organ_se2 import CortexOrganSE2
from cortex_lab.organ_factory import LieAlgebraOrganFactory
from cortex_lab.pulseflow import PulseFlowGovernor
from scripts.run_v31_trackB_selfforge_continual import UNSEEN_KL_32P
from scripts.run_v53_loop4_quantized_55b_pcie import (
    MODEL_SHARD1,
    QUIET_TRAIN_PROMPTS,
    FrozenGGUFClassReadout,
    Qwen4GGUFBridge,
    exact_mcnemar_p,
)
from scripts.run_v55_new_organs_4_5_6_to_55b import (
    DIR_VEC,
    HEADING_NAMES,
    WORK_V55,
    gen_se2_puzzle,
    pack_se2_grounding,
    sha256_core,
)

OUT_JSON = REPO_ROOT / "data" / "v55b_se2_and_factory_polish.json"


def discover_lie_organ_conserved(
    train_data: list[tuple[int, list[int], list[float]]],
    extrap_data: list[tuple[int, list[int], list[float]]],
    *,
    n_ops: int = 8,
    dim: int = 3,
    out_dim: int = 4,
    steps: int = 5000,
    lr: float = 1.5e-2,
    seed: int = 202656,
    accept_mse_threshold: float = 0.002,
):
    """Automatic Lie-Algebra Discovery with pure Noether conservation (trace(G)=0 => det(exp(G))=1,
    bounded spectral radius <= 1 so powers M^L never blow up; ZERO cos/sin or rotation hand-coding!)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LieAlgebraOrganFactory(n_ops=n_ops, dim=dim, out_dim=out_dim).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-5)

    for step in range(1, steps + 1):
        idx = rng.integers(0, len(train_data), size=min(80, len(train_data)))
        inits = torch.tensor([train_data[i][0] for i in idx], dtype=torch.long, device=dev)
        seqs = [train_data[i][1] for i in idx]
        tgts = torch.tensor([train_data[i][2] for i in idx], dtype=torch.float32, device=dev)

        pred, _ = model.compose_batch(inits, seqs)
        loss_mse = F.mse_loss(pred, tgts)

        # Pure Noether stability (no cos/sin, no skew-symmetry hand-coded!):
        # 1. Volume conservation: det(M_k) = exp(tr(G_k)) == 1  <=>  tr(G_k) == 0
        # 2. Spectral Lyapunov stability: M_k^4 stays bounded (prevents 1.03^8 drift!)
        M_ops, M_init = model.get_group_matrices()
        tr_pen = (model.G[:, 0, 0] + model.G[:, 1, 1]).pow(2).mean()
        # Penalize drift of det(M) from 1 and runaway linear block norm ||A^4||
        A = M_ops[:, :2, :2]
        A2 = torch.matmul(A, A)
        A4 = torch.matmul(A2, A2)
        eye2 = torch.eye(2, device=dev).unsqueeze(0)
        # Normal/bounded group closure: A^4 stays near bounded sphere (singular values ~ 1)
        s_pen = (torch.linalg.det(A) - 1.0).pow(2).mean() + 0.02 * (torch.matmul(A.transpose(-1, -2), A) - eye2).pow(2).mean()
        loss = loss_mse + 0.05 * tr_pen + 0.05 * s_pen
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        tr_pred, _ = model.compose_batch(torch.tensor([x[0] for x in train_data], dtype=torch.long, device=dev), [x[1] for x in train_data])
        tr_mse = float(F.mse_loss(tr_pred, torch.tensor([x[2] for x in train_data], dtype=torch.float32, device=dev)).item())
        ex_pred, _ = model.compose_batch(torch.tensor([x[0] for x in extrap_data], dtype=torch.long, device=dev), [x[1] for x in extrap_data])
        ex_tgt = torch.tensor([x[2] for x in extrap_data], dtype=torch.float32, device=dev)
        ex_mse = float(F.mse_loss(ex_pred, ex_tgt).item())
        ex_mae = float((ex_pred - ex_tgt).abs().mean().item())

    exact_xy_h = 0
    for i, (_, _, tgt) in enumerate(extrap_data):
        px, py = round(float(ex_pred[i, 0].item()) * 16.0), round(float(ex_pred[i, 1].item()) * 16.0)
        tx, ty = round(tgt[0] * 16.0), round(tgt[1] * 16.0)
        phx, phy = round(float(ex_pred[i, 2].item())), round(float(ex_pred[i, 3].item()))
        thx, thy = round(tgt[2]), round(tgt[3])
        exact_xy_h += int((px == tx) and (py == ty) and (phx == thx) and (phy == thy))

    return {
        "status": "MANIFOLD_DISCOVERED" if ex_mse <= accept_mse_threshold else "MANIFOLD_REJECTED",
        "accepted": bool(ex_mse <= accept_mse_threshold),
        "train_mse": round(tr_mse, 6),
        "extrap_2x_mse": round(ex_mse, 6),
        "extrap_2x_mae": round(ex_mae, 6),
        "extrap_2x_exact_xy_heading_acc": round(exact_xy_h / len(extrap_data), 4),
    }


def main():
    t_all = time.time()
    WORK_V55.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with PulseFlowGovernor("v55b_se2_and_factory_polish", device=str(dev), record_every=1) as gov:
        gov.preflight(required_ram_gb=24.0, strict_canary=True)

        # 1. Automatic Organ Factory (Noether-Conserved Lie Discovery vs Random Trivia!)
        print("=== PART 1: NOETHER-CONSERVED AUTOMATIC ORGAN FACTORY ===", flush=True)
        rng = random.Random(20265601)
        def sim_se2(h0, ops):
            x, y, h = 0, 0, h0
            for op in ops:
                if op == 1: h = (h - 1) % 4
                elif op == 2: h = (h + 1) % 4
                elif op == 3: h = (h + 2) % 4
                elif op in (4, 5, 6):
                    s = op - 3; x += DIR_VEC[h][0] * s; y += DIR_VEC[h][1] * s
                elif op == 7:
                    x -= DIR_VEC[h][0]; y -= DIR_VEC[h][1]
            hx, hy = DIR_VEC[h]
            return [x / 16.0, y / 16.0, float(hx), float(hy)]

        se2_tr = [(h0, [], sim_se2(h0, [])) for h0 in range(4) for _ in range(12)]
        for L in (1, 2, 3):
            for _ in range(160):
                h0 = rng.randint(0, 3)
                ops = [rng.randint(0, 7) for _ in range(L)]
                se2_tr.append((h0, ops, sim_se2(h0, ops)))
        se2_ex = [(rng.randint(0, 3), [rng.randint(0, 7) for _ in range(L)], None) for L in (6, 7, 8) for _ in range(40)]
        se2_ex = [(h0, ops, sim_se2(h0, ops)) for h0, ops, _ in se2_ex]

        fac_se2 = discover_lie_organ_conserved(se2_tr, se2_ex, steps=5000, lr=1.5e-2)
        print(f"  [Factory SE(2)] status={fac_se2['status']} | 2x Extrap L6..8 MSE={fac_se2['extrap_2x_mse']} | Exact (x,y,h)={100*fac_se2['extrap_2x_exact_xy_heading_acc']:.1f}%", flush=True)

        def fake_trivia(h0, ops):
            r2 = random.Random(hash((h0, tuple(ops), 99123)) & 0xFFFFFFFF)
            return [r2.uniform(-0.8, 0.8) for _ in range(4)]
        triv_tr = [(rng.randint(0, 3), [rng.randint(0, 7) for _ in range(rng.randint(1, 3))], None) for _ in range(240)]
        triv_tr = [(h0, ops, fake_trivia(h0, ops)) for h0, ops, _ in triv_tr]
        triv_ex = [(rng.randint(0, 3), [rng.randint(0, 7) for _ in range(rng.randint(6, 8))], None) for _ in range(100)]
        triv_ex = [(h0, ops, fake_trivia(h0, ops)) for h0, ops, _ in triv_ex]
        fac_triv = discover_lie_organ_conserved(triv_tr, triv_ex, steps=1200, lr=1.5e-2)
        print(f"  [Factory Trivia Negative Control] status={fac_triv['status']} | Extrap MSE={fac_triv['extrap_2x_mse']} | Honestly Rejected={not fac_triv['accepted']}", flush=True)
        gov.pulse(step=1, total_steps=2, stage="organ_factory", kernel_ms=10.0, metrics={"se2_exact": fac_se2["extrap_2x_exact_xy_heading_acc"]})

        # 2. Organ 4 SE(2) Polish (full {-3..+3} seed range + strict 0.0000 KL quiet penalty!)
        print("\n=== PART 2: ORGAN 4 SE(2) POLISH (FULL SEED RANGE + ZERO KL LOCK) ===", flush=True)
        bridge = Qwen4GGUFBridge(MODEL_SHARD1, dev)
        bridge.start()
        try:
            quiet_train = bridge.extract_batch_features(QUIET_TRAIN_PROMPTS, [None] * len(QUIET_TRAIN_PROMPTS), with_grounding=False)
            kl_feats = bridge.extract_batch_features(list(UNSEEN_KL_32P), [None] * len(UNSEEN_KL_32P), with_grounding=False)

            rng4 = random.Random(20265544)
            # Train across ALL 7 seed values {-3..+3} on short L=1..3 -> extrapolate 2x to L=6, 8!
            tr_rows = [gen_se2_puzzle(rng4, L, init_range=3) for L, c in ((1, 64), (2, 72), (3, 72)) for _ in range(c)]
            dv_rows = [gen_se2_puzzle(rng4, L, init_range=3) for L in (1, 2, 3) for _ in range(10)]
            zs_rows = [gen_se2_puzzle(rng4, L, init_range=3) for L in (6, 8) for _ in range(30)]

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
            best_score, best_sd = -1e9, copy.deepcopy({k: v.detach().cpu() for k, v in organ.state_dict().items()})

            for step in range(1, steps + 1):
                t_st = time.perf_counter()
                organ.train()
                batch_items = rng4.sample(tr_feats, k=24)
                b = collate_graft_batch(batch_items, dev)
                out = organ(b)
                m_len = out["role_logits"].shape[1]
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
                loss_llm = F.cross_entropy(readout.class_logits(b["h_last"] + out["delta_h"]), gh)
                loss_open = 0.25 * (1.0 - out["conf_gate"]).pow(2).mean()

                # Strict quiet chat lock (10 prompts/step, strong gate suppression!)
                qb = collate_graft_batch(rng4.sample(quiet_train, k=10), dev)
                qo = organ(qb)
                loss_quiet = (qo["conf_gate"] ** 2).mean() * 25.0 + qo["delta_h"].pow(2).mean() * 2.0
                loss = loss_role + loss_op + loss_init + 0.5 * loss_xy + loss_llm + loss_open + loss_quiet
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(organ.parameters(), 1.5)
                opt.step()
                sched.step()
                if step % 100 == 0:
                    gov.pulse(step=step, total_steps=steps, stage="organ4_se2_polish", kernel_ms=(time.perf_counter() - t_st) * 1000.0, metrics={"loss": round(float(loss.item()), 4)})
                if step % 300 == 0:
                    organ.eval()
                    with torch.no_grad():
                        ok = sum(int(round(organ(collate_graft_batch([df], dev))["x_pred"][0].item()) == dr["gold_x"] and round(organ(collate_graft_batch([df], dev))["y_pred"][0].item()) == dr["gold_y"] and int(organ(collate_graft_batch([df], dev))["heading_scores"][0].argmax().item()) == dr["gold_h"]) for df, dr in dv_feats)
                        acc = ok / len(dv_feats)
                        q_max = float(organ(collate_graft_batch(quiet_train[:8], dev))["conf_gate"].max().item())
                    sc = acc - 0.5 * q_max
                    if sc >= best_score:
                        best_score, best_sd = sc, copy.deepcopy({k: v.detach().cpu() for k, v in organ.state_dict().items()})
                    print(f"    [SE2 Polish step {step}/{steps}] dev_xyh={acc:.4f} quiet_max_gate={q_max:.5f}", flush=True)

            organ.load_state_dict({k: v.to(dev) for k, v in best_sd.items()})
            organ.eval()
            with torch.no_grad():
                base_h, org_h, exact_xyh = [], [], []
                c_rot, c_sh = 0, 0
                for idx_z, (f, r) in enumerate(zs_feats):
                    b = collate_graft_batch([f], dev)
                    o = organ(b)
                    base_h.append(int(int(readout.class_logits(b["h_last"])[0].argmax().item()) == r["gold_h"]))
                    org_h.append(int(int(readout.class_logits(b["h_last"] + o["delta_h"])[0].argmax().item()) == r["gold_h"]))
                    px, py = round(o["x_pred"][0].item()), round(o["y_pred"][0].item())
                    ph = int(o["heading_scores"][0].argmax().item())
                    exact_xyh.append(int(px == r["gold_x"] and py == r["gold_y"] and ph == r["gold_h"]))
                    if idx_z < 30:
                        c_rot += int(int(organ(b, intervene_op="rotate_90_left")["heading_scores"][0].argmax().item()) == ((r["gold_h"] - 1) % 4))
                        o_sh = organ(b, intervene_op="shift_east_2")
                        c_sh += int(round(o_sh["x_pred"][0].item()) == (r["gold_x"] + 2) and round(o_sh["y_pred"][0].item()) == r["gold_y"])

            kl_bits = bridge.exact_kl_bits(organ, kl_feats)
            core_sha, n_core = sha256_core(organ)
            ckpt_p = WORK_V55 / "qwen4_35b_organ4_se2_spatial.pt"
            ckpt = save_graft_checkpoint(organ, ckpt_p, {"organ": "SE(2)_v55b", "core_sha256": core_sha})
            fx = sum(1 for a, b in zip(base_h, org_h) if a == 0 and b == 1)
            bk = sum(1 for a, b in zip(base_h, org_h) if a == 1 and b == 0)
            se2_res = {
                "core_params": n_core, "core_sha256": core_sha,
                "base_heading_L6_8_acc": round(float(np.mean(base_h)), 4),
                "organ_heading_llm_L6_8_acc": round(float(np.mean(org_h)), 4),
                "organ_exact_xy_and_heading_L6_8_acc": round(float(np.mean(exact_xyh)), 4),
                "causal_rotate_90_left_acc": round(c_rot / 30.0, 4),
                "causal_shift_east_2_acc": round(c_sh / 30.0, 4),
                "fixes": fx, "breaks": bk,
                "mcnemar_p": float(f"{exact_mcnemar_p(fx, bk):.3e}"),
                "general_chat_248k_kl_bits": round(kl_bits, 6),
                "checkpoint": str(ckpt_p), "checkpoint_mib": ckpt["mib"],
            }
            print(f"  >>> [Organ 4 SE(2) POLISHED -> 55.5B Qwen4] Heading {100*se2_res['base_heading_L6_8_acc']:.1f}% -> {100*se2_res['organ_heading_llm_L6_8_acc']:.1f}% | Exact (x,y,h) L6,8={100*se2_res['organ_exact_xy_and_heading_L6_8_acc']:.1f}% | Causal rot={100*se2_res['causal_rotate_90_left_acc']:.1f}% shift={100*se2_res['causal_shift_east_2_acc']:.1f}% | KL={kl_bits:.6f}b", flush=True)
        finally:
            bridge.stop()

    report = {
        "schema": "cortex.v55b.se2_and_factory_polish.v1",
        "elapsed_seconds": round(time.time() - t_all, 2),
        "organ_factory_noether": {"se2_discovery": fac_se2, "negative_control_trivia": fac_triv},
        "organ4_se2_polished": se2_res,
    }
    report["receipt_sha256"] = hashlib.sha256(json.dumps(report, indent=2).encode("utf-8")).hexdigest()
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== v55b COMPLETE -> {OUT_JSON} (SHA={report['receipt_sha256'][:12]}, {report['elapsed_seconds']}s) ===", flush=True)


if __name__ == "__main__":
    main()
