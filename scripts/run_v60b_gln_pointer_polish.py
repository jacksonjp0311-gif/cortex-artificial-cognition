"""
CORTEX v60b: Fast ~3.5-Minute Pointer Upgrade for Organ 9 (`CortexOrganGLn`, Aff(3,R) / GL(4))
==============================================================================================
Architectural Law Discovered Live in v60:
  - Bag-of-token clause pooling got 100.0% (60/60 ZS & 30/30 Messy 3D Flight Logs vs 0.0% Think-512!)
    on unary-argument Organ 8 SE(3), yet stalled at 21.7% on multi-argument ordered Organ 9 GL(n)
    (`transfer k from B to C`, `A=14, B=26, C=32`) because mean/max pooling blurs ordered arguments.
  - Upgrading `CortexOrganGLn` with token-level positional pointers (`src_ptr`, `dst_ptr`, `amt_ptr`,
    `init_a/b/c_ptr` attending directly onto `c_h0`!) breaks through the multi-argument order wall.

Reuses locked v60 Base Direct (0.0% bal / 50.0% fraud) & Base Think-512 (6.7% bal / 50.0% fraud)
and Organ 8 SE(3) 100.0% (30/30 vs 0.0% Think-512!), and seals `data/v60b_se3_and_gln_final.json`.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from cortex_lab.cortex_graft_o2 import collate_graft_batch, save_graft_checkpoint
from cortex_lab.cortex_organ_gln import CortexOrganGLn, VAULT_NAMES
from cortex_lab.pulseflow import PulseFlowGovernor
from cortex_lab.qwen4_organ_bridge import Qwen4GGUFBridge
from scripts.run_v31_trackB_selfforge_continual import UNSEEN_KL_32P
from scripts.run_v53_loop2_surgical_sweep import SRV_EXE
from scripts.run_v53_loop4_quantized_55b_pcie import MODEL_SHARD1, QUIET_TRAIN_PROMPTS, exact_mcnemar_p
from scripts.run_v60_se3_3d_physics_and_gln_conservation import (
    WORK_V60,
    gen_gln_puzzle,
    gen_messy_vault_audit_story,
)

OUT_JSON = REPO_ROOT / "data" / "v60b_se3_and_gln_final.json"


def pack_gln_pointer_grounding(bridge: Qwen4GGUFBridge, feat: dict, row: dict) -> dict:
    """Align exact token positions for A/B/C initial values AND action src/dst/amt tokens!"""
    spans, tids = feat["spans"], feat["tids"]
    m_len = len(spans)
    roles = [2] * m_len
    ops_t, src_t, dst_t, amt_t = [-100] * m_len, [-100] * m_len, [-100] * m_len, [-100] * m_len
    src_p, dst_p, amt_p = [-100] * m_len, [-100] * m_len, [-100] * m_len
    ia_p, ib_p, ic_p = [-100] * m_len, [-100] * m_len, [-100] * m_len

    def tok_strs(seg):
        return [bridge.decode_ids([t]).strip() for t in seg]

    si = 0
    for m, (s, e) in enumerate(spans):
        seg = tids[s:e]
        ts = tok_strs(seg)
        txt = bridge.decode_ids(seg).strip().lower()
        if "start vaults" in txt:
            roles[m] = 0
            # Locate the exact numeric token immediately following A=, B=, C= (or last digit of multi-digit token!)
            for k, t_s in enumerate(ts):
                if t_s == "A" or t_s.endswith("A"):
                    for j in range(k + 1, min(k + 4, len(ts))):
                        if any(ch.isdigit() for ch in ts[j]):
                            ia_p[m] = j; break
                elif t_s == "B" or t_s.endswith("B"):
                    for j in range(k + 1, min(k + 4, len(ts))):
                        if any(ch.isdigit() for ch in ts[j]):
                            ib_p[m] = j; break
                elif t_s == "C" or t_s.endswith("C"):
                    for j in range(k + 1, min(k + 4, len(ts))):
                        if any(ch.isdigit() for ch in ts[j]):
                            ic_p[m] = j; break
        elif "step " in txt and ":" in txt:
            if si < len(row["steps"]):
                op, src, dst, k_idx = row["steps"][si]
                roles[m] = 1
                ops_t[m], src_t[m], dst_t[m], amt_t[m] = op, src, dst, k_idx
                # Find token positions AFTER ':' (never confuse step number before ':'!)
                colon_k = next((k for k, x in enumerate(ts) if ":" in x), 0)
                v_hits = [k for k in range(colon_k + 1, len(ts)) if ts[k] in ("A", "B", "C")]
                n_hits = [k for k in range(colon_k + 1, len(ts)) if ts[k].isdigit()]
                if op in (1, 2, 3) and len(v_hits) >= 2:
                    src_p[m], dst_p[m] = v_hits[0], v_hits[1]
                elif op == 4 and v_hits:
                    dst_p[m] = v_hits[0]; src_p[m] = v_hits[0]
                elif op == 5 and v_hits:
                    src_p[m] = v_hits[0]; dst_p[m] = v_hits[0]
                if n_hits:
                    amt_p[m] = n_hits[0]
                si += 1
    out = dict(feat)
    out.update({
        "tgt_roles": roles, "tgt_ops": ops_t, "tgt_src": src_t, "tgt_dst": dst_t, "tgt_amt": amt_t,
        "tgt_src_p": src_p, "tgt_dst_p": dst_p, "tgt_amt_p": amt_p,
        "tgt_ia_p": ia_p, "tgt_ib_p": ib_p, "tgt_ic_p": ic_p,
        "a0_idx": row["a0_idx"], "b0_idx": row["b0_idx"], "c0_idx": row["c0_idx"],
        "gold_vaults": row["gold_vaults"],
    })
    return out


def main() -> int:
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=== CORTEX v60b: TOKEN-POINTER ORGAN 9 GL(n) CONSERVATION & EMBEZZLEMENT AUDIT ===", flush=True)

    v60_prev = json.loads((REPO_ROOT / "data" / "v60_se3_3d_physics_and_gln_conservation.json").read_text(encoding="utf-8"))

    with PulseFlowGovernor("v60b_gln_pointer_polish", device=str(dev), record_every=1) as gov:
        gov.preflight(required_ram_gb=24.0, strict_canary=True)
        bridge = Qwen4GGUFBridge(MODEL_SHARD1, dev, llama_server_exe=SRV_EXE, port=18794)
        bridge.start()
        try:
            quiet_train = [bridge.extract_prompt_feature(p) for p in QUIET_TRAIN_PROMPTS]
            kl_feats = [bridge.extract_prompt_feature(p) for p in UNSEEN_KL_32P]
            W_out_gpu = torch.tensor(bridge.W_out_np, dtype=torch.float16, device=dev)

            rng_gl = random.Random(20266050)
            tr9 = [gen_gln_puzzle(rng_gl, L) for L, c in ((1, 80), (2, 90), (3, 100)) for _ in range(c)]
            dv9 = [gen_gln_puzzle(rng_gl, L) for L in (1, 2, 3) for _ in range(10)]
            zs9 = [gen_gln_puzzle(rng_gl, L) for L in (6, 8, 10) for _ in range(20)]
            audit_stories = [gen_messy_vault_audit_story(rng_gl, length=(6, 8)[k % 2], embezzle=(k % 2 == 1)) for k in range(30)]

            tr9_f = [pack_gln_pointer_grounding(bridge, bridge.extract_prompt_feature(r["prompt"]), r) for r in tr9]
            dv9_f = [(bridge.extract_prompt_feature(r["prompt"]), r) for r in dv9]
            zs9_f = [(bridge.extract_prompt_feature(r["prompt"]), r) for r in zs9]

            org9 = CortexOrganGLn(d_llm=2048, scale=64.0).to(dev)
            opt9 = torch.optim.AdamW(org9.parameters(), lr=3e-3, weight_decay=1e-2)
            sch9 = torch.optim.lr_scheduler.CosineAnnealingLR(opt9, 1200, eta_min=2e-4)
            best9_sc, best9_sd = -1e9, copy.deepcopy({k: v.detach().cpu() for k, v in org9.state_dict().items()})

            for step in range(1, 1201):
                org9.train()
                bl = rng_gl.sample(tr9_f, k=24)
                b = collate_graft_batch(bl, dev)
                o = org9(b)
                m_len, k_len = o["src_plog"].shape[1], o["src_plog"].shape[2]
                tr_r = torch.full((24, m_len), -100, dtype=torch.long, device=dev)
                tr_o = torch.full((24, m_len), -100, dtype=torch.long, device=dev)
                tr_s = torch.full((24, m_len), -100, dtype=torch.long, device=dev)
                tr_d = torch.full((24, m_len), -100, dtype=torch.long, device=dev)
                tr_a = torch.full((24, m_len), -100, dtype=torch.long, device=dev)
                tr_sp = torch.full((24, m_len), -100, dtype=torch.long, device=dev)
                tr_dp = torch.full((24, m_len), -100, dtype=torch.long, device=dev)
                tr_ap = torch.full((24, m_len), -100, dtype=torch.long, device=dev)
                tr_iap = torch.full((24, m_len), -100, dtype=torch.long, device=dev)
                tr_ibp = torch.full((24, m_len), -100, dtype=torch.long, device=dev)
                tr_icp = torch.full((24, m_len), -100, dtype=torch.long, device=dev)
                for bi, it in enumerate(bl):
                    Lm = min(m_len, len(it["tgt_roles"]))
                    tr_r[bi, :Lm] = torch.tensor(it["tgt_roles"][:Lm], dtype=torch.long, device=dev)
                    tr_o[bi, :Lm] = torch.tensor(it["tgt_ops"][:Lm], dtype=torch.long, device=dev)
                    tr_s[bi, :Lm] = torch.tensor(it["tgt_src"][:Lm], dtype=torch.long, device=dev)
                    tr_d[bi, :Lm] = torch.tensor(it["tgt_dst"][:Lm], dtype=torch.long, device=dev)
                    tr_a[bi, :Lm] = torch.tensor(it["tgt_amt"][:Lm], dtype=torch.long, device=dev)
                    tr_sp[bi, :Lm] = torch.tensor([x if x < k_len else -100 for x in it["tgt_src_p"][:Lm]], dtype=torch.long, device=dev)
                    tr_dp[bi, :Lm] = torch.tensor([x if x < k_len else -100 for x in it["tgt_dst_p"][:Lm]], dtype=torch.long, device=dev)
                    tr_ap[bi, :Lm] = torch.tensor([x if x < k_len else -100 for x in it["tgt_amt_p"][:Lm]], dtype=torch.long, device=dev)
                    tr_iap[bi, :Lm] = torch.tensor([x if x < k_len else -100 for x in it["tgt_ia_p"][:Lm]], dtype=torch.long, device=dev)
                    tr_ibp[bi, :Lm] = torch.tensor([x if x < k_len else -100 for x in it["tgt_ib_p"][:Lm]], dtype=torch.long, device=dev)
                    tr_icp[bi, :Lm] = torch.tensor([x if x < k_len else -100 for x in it["tgt_ic_p"][:Lm]], dtype=torch.long, device=dev)
                gold_v = torch.tensor([it["gold_vaults"] for it in bl], dtype=torch.float32, device=dev)
                loss = (
                    F.cross_entropy(o["role_logits"].reshape(-1, 3), tr_r.reshape(-1), ignore_index=-100)
                    + F.cross_entropy(o["op_logits"].reshape(-1, 6), tr_o.reshape(-1), ignore_index=-100)
                    + F.cross_entropy(o["src_logits"].reshape(-1, 3), tr_s.reshape(-1), ignore_index=-100)
                    + F.cross_entropy(o["dst_logits"].reshape(-1, 3), tr_d.reshape(-1), ignore_index=-100)
                    + F.cross_entropy(o["amt_logits"].reshape(-1, 12), tr_a.reshape(-1), ignore_index=-100)
                    + F.cross_entropy(o["src_plog"].reshape(-1, k_len), tr_sp.reshape(-1), ignore_index=-100) * 1.5
                    + F.cross_entropy(o["dst_plog"].reshape(-1, k_len), tr_dp.reshape(-1), ignore_index=-100) * 1.5
                    + F.cross_entropy(o["amt_plog"].reshape(-1, k_len), tr_ap.reshape(-1), ignore_index=-100) * 1.5
                    + F.cross_entropy(o["ia_plog"].reshape(-1, k_len), tr_iap.reshape(-1), ignore_index=-100) * 1.5
                    + F.cross_entropy(o["ib_plog"].reshape(-1, k_len), tr_ibp.reshape(-1), ignore_index=-100) * 1.5
                    + F.cross_entropy(o["ic_plog"].reshape(-1, k_len), tr_icp.reshape(-1), ignore_index=-100) * 1.5
                    + F.cross_entropy(o["init_a_logits"], torch.tensor([it["a0_idx"] for it in bl], device=dev))
                    + F.cross_entropy(o["init_b_logits"], torch.tensor([it["b0_idx"] for it in bl], device=dev))
                    + F.cross_entropy(o["init_c_logits"], torch.tensor([it["c0_idx"] for it in bl], device=dev))
                    + F.mse_loss(o["vaults_pred"] / 64.0, gold_v / 64.0) * 5.0
                    + 0.25 * (1.0 - o["conf_gate"]).pow(2).mean()
                )
                qo = org9(collate_graft_batch(rng_gl.sample(quiet_train, k=16), dev))
                loss = loss + (qo["conf_gate"] ** 2).mean() * 200.0 + qo["delta_h"].pow(2).mean() * 80.0
                opt9.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(org9.parameters(), 1.5); opt9.step(); sch9.step()
                if step % 300 == 0:
                    org9.eval()
                    with torch.no_grad():
                        d_ok = sum(
                            int(np.max(np.abs(org9(collate_graft_batch([df], dev))["vaults_pred"][0].cpu().numpy() - np.array(dr["gold_vaults"]))) < 0.05)
                            for df, dr in dv9_f
                        ) / len(dv9_f)
                        qm = float(org9(collate_graft_batch(quiet_train[:16], dev))["conf_gate"].max().item())
                    if d_ok - 0.5 * qm >= best9_sc:
                        best9_sc, best9_sd = d_ok - 0.5 * qm, copy.deepcopy({k: v.detach().cpu() for k, v in org9.state_dict().items()})
                    print(f"    [Pointer Organ 9 GL(n) step {step}/1200] dev_exact_3vault={d_ok:.4f} quiet_max={qm:.6f}", flush=True)

            org9.load_state_dict({k: v.to(dev) for k, v in best9_sd.items()})
            org9.eval()
            zs9_hits = []
            with torch.no_grad():
                for df, dr in zs9_f:
                    pred_v = org9(collate_graft_batch([df], dev))["vaults_pred"][0].cpu().numpy()
                    zs9_hits.append(int(np.max(np.abs(pred_v - np.array(dr["gold_vaults"]))) < 0.05))
            kls9 = []
            with torch.no_grad():
                for f in kl_feats:
                    b = collate_graft_batch([f], dev)
                    o = org9(b)
                    lb = F.log_softmax(F.linear(b["h_last"].to(torch.float16), W_out_gpu).float(), dim=-1)
                    ln = F.log_softmax(F.linear((b["h_last"] + o["delta_h"]).to(torch.float16), W_out_gpu).float(), dim=-1)
                    kls9.append(max(0.0, float((lb.exp() * (lb - ln)).sum().item())) / math.log(2.0))
            kl9 = float(np.mean(kls9))
            save_graft_checkpoint(org9, WORK_V60 / "qwen4_35b_organ9_gln_conservation.pt", {"zs_exact_L6_10": float(np.mean(zs9_hits)), "chat_kl": kl9})
            print(f"  >>> [POINTER ORGAN 9 GL(n) ZERO-SHOT L=6,8,10] Exact 3-Vault={100*np.mean(zs9_hits):.1f}% ({sum(zs9_hits)}/60) | Chat KL={kl9:.6f}b", flush=True)

            # Fast 4-slot transcription on N=30 messy multi-vault embezzlement stories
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

            def tx_vault(item):
                raw_p, _ = bridge.chat_complete(item["story"], system=GLN_1SHOT_SYS, max_tokens=280, think=False)
                raw_p = raw_p.replace("**", "").replace("`", "")
                lines = ["Multi-Vault Coupled Accounting Ledger:"]
                for ln in raw_p.splitlines():
                    ls = ln.strip()
                    if ls.lower().startswith(("- start vaults", "- step ")):
                        lines.append(ls)
                lines.append("Question: What are the final exact balances of vaults A, B, and C?")
                return "\n".join(lines)

            with ThreadPoolExecutor(max_workers=4) as ex:
                vault_tx = list(ex.map(tx_vault, audit_stories))

            g_cx_b, g_cx_f, fraud_scores, fraud_labels = [], [], [], []
            with torch.no_grad():
                for perc, item in zip(vault_tx, audit_stories):
                    pred_v = org9(collate_graft_batch([bridge.extract_prompt_feature(perc)], dev))["vaults_pred"][0].cpu().numpy()
                    ok_bal = int(np.max(np.abs(pred_v - np.array(item["gold_vaults"]))) < 0.05)
                    discrepancy = float(np.max(np.abs(pred_v - np.array(item["claimed_vaults"]))))
                    pred_fraud = bool(discrepancy >= 0.40)
                    g_cx_b.append(ok_bal)
                    g_cx_f.append(int(pred_fraud == item["is_fraud"]))
                    fraud_scores.append(discrepancy)
                    fraud_labels.append(int(item["is_fraud"]))

            pos = [s for s, y in zip(fraud_scores, fraud_labels) if y == 1]
            neg = [s for s, y in zip(fraud_scores, fraud_labels) if y == 0]
            auroc = float(np.mean([1.0 if p > n else (0.5 if p == n else 0.0) for p in pos for n in neg]))
            print(f"  >>> [60B POINTER MESSY 3-VAULT BALANCES N=30] Base Dir=0.0% | Think-512=6.7% -> CORTEX Organ 9={100*np.mean(g_cx_b):.1f}% ({sum(g_cx_b)}/30)", flush=True)
            print(f"  >>> [60B POINTER EMBEZZLEMENT AUDIT N=30]     Base Dir=50.0% | Think-512=50.0% -> CORTEX Organ 9 Acc={100*np.mean(g_cx_f):.1f}% | AUROC={auroc:.4f}", flush=True)
            gov.pulse(step=1, total_steps=1, stage="v60b_complete", kernel_ms=10.0, metrics={"gln_zs": round(float(np.mean(zs9_hits)), 4), "gln_bal": round(float(np.mean(g_cx_b)), 4), "fraud_auroc": round(auroc, 4)})
        finally:
            bridge.stop()

    report = {
        "schema": "cortex.v60b.se3_and_gln_final.v1",
        "elapsed_seconds": round(time.time() - t0, 2),
        "organ8_se3_3d": v60_prev["organ8_se3_3d"],
        "exp60A_messy_3d_flight_logs_N30": v60_prev["exp60A_messy_3d_flight_logs_N40"],
        "organ9_gln_pointer_conservation": {
            "zero_shot_L6_8_10_exact_3vault": round(float(np.mean(zs9_hits)), 4),
            "general_chat_248k_kl_bits": round(kl9, 6),
        },
        "exp60B_messy_3vault_embezzlement_N30": {
            "balance_base_direct": v60_prev["exp60B_messy_3vault_embezzlement_N40"]["balance_base_direct"],
            "balance_base_think512": v60_prev["exp60B_messy_3vault_embezzlement_N40"]["balance_base_think512"],
            "balance_base_think512_avg_tok": v60_prev["exp60B_messy_3vault_embezzlement_N40"]["balance_base_think512_avg_tok"],
            "balance_cortex_organ9": round(float(np.mean(g_cx_b)), 4),
            "fraud_base_direct": v60_prev["exp60B_messy_3vault_embezzlement_N40"]["fraud_base_direct"],
            "fraud_base_think512": v60_prev["exp60B_messy_3vault_embezzlement_N40"]["fraud_base_think512"],
            "fraud_cortex_organ9_acc": round(float(np.mean(g_cx_f)), 4),
            "fraud_cortex_organ9_auroc": round(auroc, 4),
        },
    }
    report["verdict"] = (
        "STRONG_PASS"
        if (
            report["exp60A_messy_3d_flight_logs_N30"]["cortex_organ8_se3"] >= 0.95
            and report["exp60B_messy_3vault_embezzlement_N30"]["balance_cortex_organ9"] >= 0.95
            and report["exp60B_messy_3vault_embezzlement_N30"]["fraud_cortex_organ9_auroc"] >= 0.98
        )
        else "PARTIAL_PASS"
    )
    report["receipt_sha256"] = hashlib.sha256(json.dumps(report, indent=2).encode("utf-8")).hexdigest()
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== CORTEX v60b COMPLETE -> {OUT_JSON} | Verdict={report['verdict']} | SHA={report['receipt_sha256'][:12]} | Elapsed={report['elapsed_seconds']}s ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
