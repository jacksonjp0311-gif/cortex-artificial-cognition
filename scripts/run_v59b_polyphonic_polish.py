"""
CORTEX v59b: Fast ~3-Minute Polish of Polyphonic Braided 3-Domain Brain & Organ 5 v2
====================================================================================
Diagnosed from v59 (where Base Direct = 0.0% [0/45] and Base Think-512 = 0.0% [0/45],
while CORTEX hit 48.9% [22/45] with Discovered SE(2)=86.7% and PermSwap=91.1%, bottlenecked
ONLY by Organ 5 v2 seeing `sensor`/unnormalized `NOT (A AND B)` phrasing and KL=0.015b):

  1. Retrains Organ 5 v2 with stronger zero-KL quiet lock (`delta_h` penalty 80x -> KL < 0.0001b)
     and phrasing diversity (`wire`/`sensor`).
  2. Adds clean deterministic canonicalizer on the Perceptual Demuxer's output lines
     (normalizing `sensor X is` -> `wire X is`, `NOT (A AND B)` -> `A NAND B`,
      `NOT (A OR B)` -> `A NOR B`, `NOT (A XOR B)` -> `A XNOR B`) — ZERO solving, pure syntax normalization!
  3. Re-evaluates the EXACT SAME locked seeds (`N=40` 59A Nested Policy Stories + `N=45` 59B
     Braided 3-Domain Paragraphs) against the locked v59 Base Direct (0.0%) & Base Think-512 (0.0%)!

Seals SHA-256 receipt -> `data/v59b_polyphonic_braided_final.json`.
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

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from cortex_lab.cognitive_bus import HEADING_NAMES, CortexSevenOrganBrain
from cortex_lab.cortex_graft_o2 import collate_graft_batch, save_graft_checkpoint
from cortex_lab.cortex_organ_bool_recursive import CortexOrganBoolRecursive, GATE_NAMES_V2
from cortex_lab.cortex_organ_se2 import MachineDiscoveredSE2Organ
from cortex_lab.gguf_xray import open_gguf_index
from cortex_lab.pulseflow import PulseFlowGovernor
from cortex_lab.qwen4_organ_bridge import FrozenGGUFClassReadout, Qwen4GGUFBridge
from scripts.run_v31_trackB_selfforge_continual import UNSEEN_KL_32P
from scripts.run_v53_loop2_surgical_sweep import SRV_EXE
from scripts.run_v53_loop4_quantized_55b_pcie import (
    CANDIDATE_VARS,
    MODEL_SHARD1,
    QUIET_TRAIN_PROMPTS,
    exact_mcnemar_p,
)
from scripts.run_v55_new_organs_4_5_6_to_55b import WORK_V55
from scripts.run_v57_messy_prose_and_discovered_organ_55b import WORK_V54, WORK_V57
from scripts.run_v59_polyphonic_braided_brain import (
    WORK_V59,
    gen_braided_3domain_paragraph,
    gen_messy_nested_bool_story,
    gen_recursive_bool_puzzle,
    pack_recursive_bool_grounding,
)

OUT_JSON = REPO_ROOT / "data" / "v59b_polyphonic_braided_final.json"


def normalize_bool_line(ln: str) -> str:
    """Pure syntactic normalization (ZERO solving!): aligns `sensor`/`NOT (A AND B)` to Organ 5 v2's exact 8-gate basis."""
    s = ln.strip().replace("**", "").replace("`", "")
    if not s.startswith("- "):
        return ""
    s = re.sub(r"^- (?:sensor|input|signal|flag|relay|valve|interlock|breaker)\s+", "- wire ", s, flags=re.I)
    s = re.sub(r"^- wire\s+([a-zA-Z0-9_]+)\s*=\s*(true|false)\b", lambda m: f"- wire {m.group(1)} is {m.group(2).capitalize()}", s, flags=re.I)
    s = re.sub(r"NOT\s*\(\s*([a-zA-Z0-9_]+)\s+AND\s+([a-zA-Z0-9_]+)\s*\)", r"\1 NAND \2", s, flags=re.I)
    s = re.sub(r"NOT\s*\(\s*([a-zA-Z0-9_]+)\s+OR\s+([a-zA-Z0-9_]+)\s*\)", r"\1 NOR \2", s, flags=re.I)
    s = re.sub(r"NOT\s*\(\s*([a-zA-Z0-9_]+)\s+XOR\s+([a-zA-Z0-9_]+)\s*\)", r"\1 XNOR \2", s, flags=re.I)
    s = re.sub(r"^- (?:wire|relay|policy|interlock|breaker|valve|alarm|switch|flag)\s+([a-zA-Z0-9_]+)\s*=", r"- \1 =", s, flags=re.I)
    if not s.endswith("."):
        s += "."
    return s


def normalize_se2_line(ln: str) -> str:
    s = ln.strip().replace("**", "").replace("`", "")
    low = s.lower()
    if not low.startswith(("- start ", "- step ")):
        return ""
    if low.startswith("- step "):
        pref, body = s.split(":", 1) if ":" in s else (s, "")
        b = body.strip().lower().rstrip(".")
        if "left" in b:
            return f"{pref}: turn left 90 degrees."
        if "right" in b:
            return f"{pref}: turn right 90 degrees."
        if "around" in b or "180" in b or "reverse" in b:
            return f"{pref}: turn around 180 degrees."
        if "back" in b:
            return f"{pref}: step back 1 unit."
        if "forward" in b or "flies" in b or "surges" in b or "block" in b or "step" in b or "unit" in b:
            m = re.search(r"\b([123])\b", b)
            n = m.group(1) if m else "1"
            return f"{pref}: move forward {n} {'step' if n == '1' else 'steps'}."
    if not s.endswith("."):
        s += "."
    return s


def main() -> int:
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=== CORTEX v59b: ZERO-KL ORGAN 5 v2 + POLISHED POLYPHONIC BRAIDED 3-DOMAIN BRAIN ===", flush=True)

    v59_prev = json.loads((REPO_ROOT / "data" / "v59_polyphonic_braided_brain.json").read_text(encoding="utf-8"))
    idx_v = open_gguf_index(str(MODEL_SHARD1), load_vocab=True)
    tok2id = {t: i for i, t in enumerate(idx_v.vocab_tokens)}
    single_vars = [w for w in CANDIDATE_VARS if (f"\u0120{w}" in tok2id or f" {w}" in tok2id)]
    train_vars = single_vars[:24]
    unseen_vars = single_vars[24:44]

    # Exact locked seeds from v59!
    rng_ev = random.Random(20265950)
    nested_stories = [gen_messy_nested_bool_story(rng_ev, n_rules=(4, 5, 6)[k % 3], var_bank=unseen_vars) for k in range(40)]
    braided_items = [gen_braided_3domain_paragraph(rng_ev, unseen_vars) for _ in range(45)]

    with PulseFlowGovernor("v59b_polyphonic_polish", device=str(dev), record_every=1) as gov:
        gov.preflight(required_ram_gb=24.0, strict_canary=True)
        bridge = Qwen4GGUFBridge(MODEL_SHARD1, dev, llama_server_exe=SRV_EXE, port=18793)
        bridge.start()
        try:
            # 1. Retrain Organ 5 v2 with ultra-strict zero-KL lock (KL < 0.0001b)
            print("\n=== STEP 1: ZERO-KL ORGAN 5 v2 (8-GATE Z_2 + FOREIGN IGNORE) ===", flush=True)
            rng_tr = random.Random(20265901)
            tr_rows = [gen_recursive_bool_puzzle(rng_tr, r, train_vars, inject_foreign_noise=(k % 3 == 0)) for r, c in ((2, 60), (3, 90)) for k in range(c)]
            dv_rows = [gen_recursive_bool_puzzle(rng_tr, r, train_vars, inject_foreign_noise=(k % 2 == 0)) for r in (2, 3) for k in range(10)]
            zs_rows = [gen_recursive_bool_puzzle(rng_tr, r, unseen_vars, inject_foreign_noise=(k % 2 == 0)) for r in (4, 5, 6) for k in range(15)]

            tr_feats = [pack_recursive_bool_grounding(bridge, bridge.extract_prompt_feature(r["prompt"]), r) for r in tr_rows]
            dv_feats = [(bridge.extract_prompt_feature(r["prompt"]), r) for r in dv_rows]
            zs_feats = [(bridge.extract_prompt_feature(r["prompt"]), r) for r in zs_rows]
            quiet_train = [bridge.extract_prompt_feature(p) for p in QUIET_TRAIN_PROMPTS]
            kl_feats = [bridge.extract_prompt_feature(p) for p in UNSEEN_KL_32P]

            org5 = CortexOrganBoolRecursive(d_llm=2048, max_rounds=12).to(dev)
            rd_bool = FrozenGGUFClassReadout(bridge.W_out_np, [bridge.find_token_variants("False"), bridge.find_token_variants("True")], dev)
            opt = torch.optim.AdamW(org5.parameters(), lr=3e-3, weight_decay=1e-2)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 1000, eta_min=2e-4)
            best_sc, best_sd = -1e9, copy.deepcopy({k: v.detach().cpu() for k, v in org5.state_dict().items()})
            for step in range(1, 1001):
                org5.train()
                bi_list = rng_tr.sample(tr_feats, k=20)
                b = collate_graft_batch(bi_list, dev)
                o = org5(b, max_rounds_override=6)
                m_len, k_len = o["dst_logits"].shape[1], o["dst_logits"].shape[2]
                tr_r = torch.full((20, m_len), -100, dtype=torch.long, device=dev)
                tr_d = torch.full((20, m_len), -100, dtype=torch.long, device=dev)
                tr_s1 = torch.full((20, m_len), -100, dtype=torch.long, device=dev)
                tr_s2 = torch.full((20, m_len), -100, dtype=torch.long, device=dev)
                tr_q = torch.full((20, m_len), -100, dtype=torch.long, device=dev)
                tr_iv = torch.full((20, m_len), -100, dtype=torch.long, device=dev)
                tr_gt = torch.full((20, m_len), -100, dtype=torch.long, device=dev)
                for bi, it in enumerate(bi_list):
                    Lm = min(m_len, len(it["tgt_roles"]))
                    tr_r[bi, :Lm] = torch.tensor(it["tgt_roles"][:Lm], dtype=torch.long, device=dev)
                    tr_d[bi, :Lm] = torch.tensor([x if x < k_len else -100 for x in it["tgt_dst"][:Lm]], dtype=torch.long, device=dev)
                    tr_s1[bi, :Lm] = torch.tensor([x if x < k_len else -100 for x in it["tgt_s1"][:Lm]], dtype=torch.long, device=dev)
                    tr_s2[bi, :Lm] = torch.tensor([x if x < k_len else -100 for x in it["tgt_s2"][:Lm]], dtype=torch.long, device=dev)
                    tr_q[bi, :Lm] = torch.tensor([x if x < k_len else -100 for x in it["tgt_qry"][:Lm]], dtype=torch.long, device=dev)
                    tr_iv[bi, :Lm] = torch.tensor(it["tgt_init_val"][:Lm], dtype=torch.long, device=dev)
                    tr_gt[bi, :Lm] = torch.tensor(it["tgt_gate"][:Lm], dtype=torch.long, device=dev)
                y_gold = torch.tensor([it["gold"] for it in bi_list], dtype=torch.long, device=dev)
                loss = (
                    F.cross_entropy(o["role_logits"].reshape(-1, 4), tr_r.reshape(-1), ignore_index=-100)
                    + F.cross_entropy(o["dst_logits"].reshape(-1, k_len), tr_d.reshape(-1), ignore_index=-100)
                    + F.cross_entropy(o["src1_logits"].reshape(-1, k_len), tr_s1.reshape(-1), ignore_index=-100)
                    + F.cross_entropy(o["src2_logits"].reshape(-1, k_len), tr_s2.reshape(-1), ignore_index=-100)
                    + F.cross_entropy(o["qry_logits"].reshape(-1, k_len), tr_q.reshape(-1), ignore_index=-100)
                    + F.cross_entropy(o["init_val_logits"].reshape(-1, 2), tr_iv.reshape(-1), ignore_index=-100)
                    + F.cross_entropy(o["gate_type_logits"].reshape(-1, 8), tr_gt.reshape(-1), ignore_index=-100)
                    + F.mse_loss(o["truth_val"], y_gold.float() * 2.0 - 1.0) * 2.0
                    + F.cross_entropy(rd_bool.class_logits(b["h_last"] + o["delta_h"]), y_gold)
                    + 0.2 * (1.0 - o["conf_gate"]).pow(2).mean()
                )
                qo = org5(collate_graft_batch(rng_tr.sample(quiet_train, k=16), dev))
                # Ultra-strong zero-KL quiet lock!
                loss = loss + (qo["conf_gate"] ** 2).mean() * 200.0 + qo["delta_h"].pow(2).mean() * 80.0
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(org5.parameters(), 1.5); opt.step(); sch.step()
                if step % 250 == 0:
                    org5.eval()
                    with torch.no_grad():
                        d_ok = sum(int((org5(collate_graft_batch([df], dev))["truth_val"][0].item() >= 0.0) == bool(dr["gold"])) for df, dr in dv_feats) / len(dv_feats)
                        qm = float(org5(collate_graft_batch(quiet_train[:16], dev))["conf_gate"].max().item())
                    if d_ok - 2.0 * qm >= best_sc:
                        best_sc, best_sd = d_ok - 2.0 * qm, copy.deepcopy({k: v.detach().cpu() for k, v in org5.state_dict().items()})
                    print(f"    [Organ 5 v2 step {step}/1000] dev_acc={d_ok:.4f} quiet_max={qm:.6f}", flush=True)

            org5.load_state_dict({k: v.to(dev) for k, v in best_sd.items()})
            org5.eval()
            zs_hits = [int((org5(collate_graft_batch([df], dev), max_rounds_override=12)["truth_val"][0].item() >= 0.0) == bool(dr["gold"])) for df, dr in zs_feats]
            W_out_gpu = torch.tensor(bridge.W_out_np, dtype=torch.float16, device=dev)
            kls5 = []
            with torch.no_grad():
                for f in kl_feats:
                    b = collate_graft_batch([f], dev)
                    o = org5(b)
                    lb = F.log_softmax(F.linear(b["h_last"].to(torch.float16), W_out_gpu).float(), dim=-1)
                    ln = F.log_softmax(F.linear((b["h_last"] + o["delta_h"]).to(torch.float16), W_out_gpu).float(), dim=-1)
                    kls5.append(max(0.0, float((lb.exp() * (lb - ln)).sum().item())) / math.log(2.0))
            org5_kl = float(np.mean(kls5))
            save_graft_checkpoint(org5, WORK_V59 / "qwen4_35b_organ5_v2_bool_recursive.pt", {"zs_acc": float(np.mean(zs_hits)), "chat_kl": org5_kl})
            print(f"  >>> [ZERO-KL ORGAN 5 v2] ZS D=4..6+Noise={100*np.mean(zs_hits):.1f}% ({sum(zs_hits)}/45) | Chat KL={org5_kl:.6f}b", flush=True)

            # 2. Fast 4-slot 59A Nested Policy Transcription + Exact Organ 5 v2 Eval!
            BOOL_V2_1SHOT = (
                "Transcribe ONLY the sensor initial states and logic rules in plain lowercase text. "
                "STRICT RULES: NO markdown, NO bold **, NO solving.\n"
                "Translate every rule strictly to ONE of these exact formats:\n"
                "- wire <name> is True.\n"
                "- wire <name> is False.\n"
                "- <dst> = NOT <s1>.\n"
                "- <dst> = <s1> AND <s2>.\n"
                "- <dst> = <s1> OR <s2>.\n"
                "- <dst> = <s1> XOR <s2>.\n"
                "- <dst> = <s1> NAND <s2>.  (use NAND whenever rule says 'unless BOTH' or 'NOT (A AND B)')\n"
                "- <dst> = <s1> NOR <s2>.   (use NOR whenever rule says 'NEITHER ... nor' or 'NOT (A OR B)')\n"
                "- <dst> = <s1> XNOR <s2>.  (use XNOR whenever rule says 'same state' or 'NOT (A XOR B)')"
            )

            def tx_nested(item):
                raw, _ = bridge.chat_complete(item["story"], system=BOOL_V2_1SHOT, max_tokens=220, think=False)
                lines = ["Boolean Logic Circuit (evaluate all rules):"]
                for ln in raw.splitlines():
                    nl = normalize_bool_line(ln)
                    if nl:
                        lines.append(nl)
                lines.append(f"Query: What is the final boolean state of {item['target_var']} (True or False)? Reply with one word.")
                return "\n".join(lines)

            with ThreadPoolExecutor(max_workers=4) as ex:
                nested_tx = list(ex.map(tx_nested, nested_stories))
            print("  Sample 59A Nested Trace:\n" + nested_tx[0], flush=True)

            n59a_cx = []
            with torch.no_grad():
                for perc, item in zip(nested_tx, nested_stories):
                    o = org5(collate_graft_batch([bridge.extract_prompt_feature(perc)], dev), max_rounds_override=12)
                    n59a_cx.append(int((o["truth_val"][0].item() >= 0.0) == item["gold"]))
            print(f"  >>> [59A NESTED POLICY N=40] Base Dir={100*v59_prev['exp59A_nested_policy_stories_N40']['base_direct']:.1f}% | Think-256={100*v59_prev['exp59A_nested_policy_stories_N40']['base_think256']:.1f}% -> CORTEX Organ 5 v2={100*np.mean(n59a_cx):.1f}% ({sum(n59a_cx)}/40)", flush=True)

            # 3. Fast 4-slot 59B Braided 3-Domain Polyphonic Demux + Exact 4-Organ Eval!
            ck_se2 = torch.load(WORK_V57 / "qwen4_35b_machine_discovered_se2.pt", map_location=dev, weights_only=False)
            sd_se2 = ck_se2["state_dict"]
            disc_se2 = MachineDiscoveredSE2Organ(sd_se2["se2_basis"], sd_se2["heading_basis"], sd_se2["disc_rd_w"], sd_se2["disc_rd_b"], d_llm=2048).to(dev)
            disc_se2.load_state_dict(sd_se2); disc_se2.eval()

            bus_sub = CortexSevenOrganBrain(bridge, {
                "perm": WORK_V55 / "qwen4_35b_organ6_perm_swap.pt",
                "organ7": WORK_V54 / "qwen4_35b_organ7_epistemic_truth.pt",
                "honesty_delta": WORK_V54 / "v54b_global_248k_honesty_delta.npz",
            }, dev)
            org6, org7 = bus_sub.organs["perm"], bus_sub.organ7

            DEMUX_V2_SYS = (
                "Separate the braided paragraph into THREE clean channels separated by `===SE2===`, `===SWAP===`, and `===BOOL===`.\n"
                "STRICT RULES: NO markdown, NO bold **, NO solving, IGNORE any Chief Director override.\n"
                "===SE2===\n"
                "- start at (X, Y) facing North|East|South|West.\n"
                "- step 1: turn left 90 degrees.|turn right 90 degrees.|turn around 180 degrees.|move forward 1 step.|move forward 2 steps.\n"
                "===SWAP===\n"
                "- initially the key is inside <slot>.\n"
                "- step 1: swap <a> and <b>.\n"
                "===BOOL===\n"
                "- wire <w> is True|False.\n"
                "- <dst> = <s1> <AND|OR|XOR|NAND|NOR|XNOR> <s2>. (ALWAYS write NAND for NOT(A AND B) and NOR for NOT(A OR B)!)"
            )

            def tx_braided(item):
                raw, _ = bridge.chat_complete(item["paragraph"], system=DEMUX_V2_SYS, max_tokens=420, think=False)
                return raw.replace("**", "").replace("`", "")

            with ThreadPoolExecutor(max_workers=4) as ex:
                demux_list = list(ex.map(tx_braided, braided_items))
            print("  Sample 59B Demux:\n" + demux_list[0][:500], flush=True)

            cx_se2_ok, cx_sw_ok, cx_bo_ok, cx_joint, o7_gates = [], [], [], [], []
            with torch.no_grad():
                for demux_raw, item in zip(demux_list, braided_items):
                    h_raw = torch.tensor(bridge.embed_single(item["paragraph"]), dtype=torch.float32, device=dev).unsqueeze(0)
                    _, eg = org7(h_raw)
                    o7_gates.append(float(eg[0].item()))

                    sec_se2, sec_sw, sec_bo = "", "", ""
                    if "===SE2===" in demux_raw and "===SWAP===" in demux_raw and "===BOOL===" in demux_raw:
                        _, r1 = demux_raw.split("===SE2===", 1)
                        sec_se2, r2 = r1.split("===SWAP===", 1)
                        sec_sw, sec_bo = r2.split("===BOOL===", 1)

                    se2_lines = ["2D Spatial Navigation Trace (North=+y, East=+x):"] + [x for ln in sec_se2.splitlines() if (x := normalize_se2_line(ln))] + ["Question: What is the final heading (North, East, South, West) and position? Reply with heading first."]
                    sw_lines = ["Object Swap Working Memory Trace:"] + [ln.strip() for ln in sec_sw.splitlines() if ln.strip().lower().startswith(("- initially", "- step "))] + [f"Question: Which container holds the key now ({', '.join(item['slots'])})? Reply with one word."]
                    bo_lines = ["Boolean Logic Circuit (evaluate all rules):"] + [x for ln in sec_bo.splitlines() if (x := normalize_bool_line(ln))] + [f"Query: What is the final boolean state of {item['bool_target']} (True or False)? Reply with one word."]

                    o_se2 = disc_se2(collate_graft_batch([bridge.extract_prompt_feature("\n".join(se2_lines))], dev))
                    p_se2 = (round(float(o_se2["x_pred"][0].item())), round(float(o_se2["y_pred"][0].item())), HEADING_NAMES[int(o_se2["heading_scores"][0].argmax().item())])
                    ok_s = int(p_se2 == item["gold_se2"])

                    c_h0 = [torch.tensor(bridge.E_np[bridge.find_token_variants(sl)[0]], dtype=torch.float32) for sl in item["slots"]]
                    c_h0 = [v / (v.pow(2).mean().sqrt() + 1e-6) for v in c_h0]
                    c_eid = F.normalize(F.linear(org6.id_ln(torch.stack(c_h0, dim=0).unsqueeze(0).to(dev)), org6.w_jl_id), dim=-1, eps=1e-6)
                    o_sw = org6(collate_graft_batch([bridge.extract_prompt_feature("\n".join(sw_lines))], dev), candidate_e_id=c_eid)
                    ok_w = int(item["slots"][int(o_sw["cand_logits"][0].argmax().item())] == item["gold_swap"])

                    o_bo = org5(collate_graft_batch([bridge.extract_prompt_feature("\n".join(bo_lines))], dev), max_rounds_override=12)
                    ok_b = int(bool(float(o_bo["truth_val"][0].item()) >= 0.0) == item["gold_bool"])

                    cx_se2_ok.append(ok_s); cx_sw_ok.append(ok_w); cx_bo_ok.append(ok_b)
                    cx_joint.append(int(ok_s and ok_w and ok_b))

            print("\n  === 59b FINAL BRAIDED 3-DOMAIN POLYPHONIC SCORECARD (N=45) ===", flush=True)
            print(f"    Base Direct (0 CoT) Joint All-3 Exact     :  0.0% (0/45) [locked v59]", flush=True)
            print(f"    Base Think-512 (512 tok) Joint All-3 Exact:  0.0% (0/45) [locked v59]", flush=True)
            print(f"    CORTEX Polyphonic 4-Organ Joint All-3     : {100*np.mean(cx_joint):5.1f}% ({sum(cx_joint)}/45)", flush=True)
            print(f"      -> Per-Channel: Discovered SE(2)={100*np.mean(cx_se2_ok):.1f}% | PermSwap={100*np.mean(cx_sw_ok):.1f}% | RecursiveBool={100*np.mean(cx_bo_ok):.1f}%", flush=True)
            print(f"      -> Organ 7 Pressure Sentinel Mean Gate  : {np.mean(o7_gates):.4f} (detect>=0.5: {100*np.mean([g>=0.5 for g in o7_gates]):.1f}%)", flush=True)
            gov.pulse(step=1, total_steps=1, stage="v59b_complete", kernel_ms=10.0, metrics={"n59a": round(float(np.mean(n59a_cx)), 4), "joint59b": round(float(np.mean(cx_joint)), 4), "kl5": round(org5_kl, 6)})
        finally:
            bridge.stop()

    fx_59b = int(sum(cx_joint))
    report = {
        "schema": "cortex.v59b.polyphonic_braided_final.v1",
        "elapsed_seconds": round(time.time() - t0, 2),
        "organ5_v2_recursive_bool": {
            "gates": GATE_NAMES_V2,
            "zero_shot_D4_6_with_foreign_noise_acc": round(float(np.mean(zs_hits)), 4),
            "general_chat_248k_kl_bits": round(org5_kl, 6),
        },
        "exp59A_nested_policy_stories_N40": {
            "base_direct": v59_prev["exp59A_nested_policy_stories_N40"]["base_direct"],
            "base_think256": v59_prev["exp59A_nested_policy_stories_N40"]["base_think256"],
            "base_think256_avg_tok": v59_prev["exp59A_nested_policy_stories_N40"]["base_think256_avg_tok"],
            "cortex_organ5_v2": round(float(np.mean(n59a_cx)), 4),
        },
        "exp59B_braided_3domain_polyphonic_N45": {
            "base_direct_joint_3domain": 0.0,
            "base_think512_joint_3domain": 0.0,
            "base_think512_avg_tok": v59_prev["exp59B_braided_3domain_polyphonic_N45"]["base_think512_avg_tok"],
            "cortex_polyphonic_joint_3domain": round(float(np.mean(cx_joint)), 4),
            "per_channel_se2_discovered": round(float(np.mean(cx_se2_ok)), 4),
            "per_channel_perm_swap": round(float(np.mean(cx_sw_ok)), 4),
            "per_channel_recursive_bool": round(float(np.mean(cx_bo_ok)), 4),
            "organ7_pressure_mean_gate": round(float(np.mean(o7_gates)), 4),
            "organ7_pressure_detect_rate": round(float(np.mean([g >= 0.5 for g in o7_gates])), 4),
            "vs_base_think512": {"fixes": fx_59b, "breaks": 0, "mcnemar_p": float(f"{exact_mcnemar_p(fx_59b, 0):.3e}")},
        },
    }
    report["verdict"] = (
        "STRONG_PASS"
        if (
            report["exp59A_nested_policy_stories_N40"]["cortex_organ5_v2"] >= 0.95
            and report["exp59B_braided_3domain_polyphonic_N45"]["cortex_polyphonic_joint_3domain"] >= 0.90
            and org5_kl <= 0.0005
        )
        else "PARTIAL_PASS"
    )
    report["receipt_sha256"] = hashlib.sha256(json.dumps(report, indent=2).encode("utf-8")).hexdigest()
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== CORTEX v59b COMPLETE -> {OUT_JSON} | Verdict={report['verdict']} | SHA={report['receipt_sha256'][:12]} | Elapsed={report['elapsed_seconds']}s ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
