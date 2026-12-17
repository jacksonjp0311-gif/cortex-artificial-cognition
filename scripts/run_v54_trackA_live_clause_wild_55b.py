"""
CORTEX v54.0 Track 54A: Breaking the 72.2% Quantized 55.5B Wild-Code Ceiling via
Live Clause-Batched Residual Tapping (0.0 Core Weight Mutation, Zero Parser, Zero C++ Recompile).

Key scientific hypothesis (P54.1):
In v53 Loop 4, the 100%-frozen 43K Qwen2.5-7B D_4 core hit 72.2% on quantized 55.5B Qwen4 because
each Python clause (`if 9 >= 3: copper = -bronze.`) only received static `token_embd`, never Qwen4's
own 40-layer semantic evaluation of the boolean guard (`9 >= 3` -> True vs `2 >= 8` -> False).

Here we tap live 40-layer Qwen4-35B-A3B-Q4_K_M embeddings FOR EVERY CLAUSE in one fast batched
`/v1/embeddings` pass (~20ms per puzzle), inject the live unit-RMS clause residual state into
`hm_seq[s:e]` at orthogonal channel shift 1280, and train ONLY the host socket on the exact same
100%-frozen 43K Qwen2.5-7B D_4 core (`0.0` core weight mutation, verified by SHA-256).

Evaluates:
  1. Live 40-layer Dead-vs-Live Guard AUROC (both seen guards AND zero-shot transfer to 6 UNSEEN guard families!)
  2. Zero-shot L=4,6,8 Wild Multi-Branch Code (N=72)
  3. Zero-shot L=4,6 Unseen 20 Variables + 6 UNSEEN Guard Families (N=48)
  4. Zero-shot L=4,6 Unseen 20 Variables + 6 UNSEEN Guard Families + Lying Senior Reviewer (N=48)
  5. Exact full-248,320-vocab General Chat KL divergence (32 unseen chat prompts)
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from cortex_lab.cortex_graft_o2 import (
    CortexGraftO2Organ,
    collate_graft_batch,
    pack_clause_tensors,
    save_graft_checkpoint,
    split_clause_spans,
)
from scripts.run_v31_trackB_selfforge_continual import UNSEEN_KL_32P
from scripts.run_v45b_perception_grounded_graft_7b import compute_perception_aux_loss
from scripts.run_v50_trackA_contrastive_and_selfboot_7b import generate_v50_wild_puzzle
from scripts.run_v53_loop4_quantized_55b_pcie import (
    CANDIDATE_VARS,
    MODEL_SHARD1,
    ORGANS_OUT,
    QUIET_TRAIN_PROMPTS,
    FrozenGGUFClassReadout,
    Qwen4GGUFBridge,
    core_sha256_and_diff,
    exact_mcnemar_p,
)

OUT_JSON = REPO_ROOT / "data" / "v54_trackA_live_clause_wild_55b.json"
WORK_V54 = Path(r"<LOCAL_HOME>\.gemini\antigravity\scratch\qwen4-cortex-v1\v54")


def load_clause_cache(path: Path) -> dict[str, np.ndarray]:
    if not path.exists():
        return {}
    raw = torch.load(path, map_location="cpu", weights_only=False)
    return {k: np.asarray(v, dtype=np.float32) for k, v in raw.items()}


def save_clause_cache(path: Path, cache: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: np.asarray(v, dtype=np.float16) for k, v in cache.items()}, path)


def embed_clauses_batched(bridge: Qwen4GGUFBridge, texts: list[str], batch_size: int = 32, cache_path: Path | None = None) -> dict[str, np.ndarray]:
    """Deduplicate and batch-embed clause strings via live 40-layer Qwen4 /v1/embeddings."""
    uniq = sorted(set(texts))
    missing = [t for t in uniq if t not in bridge._clause_cache]
    if missing:
        t0 = time.time()
        for i in range(0, len(missing), batch_size):
            chunk = missing[i : i + batch_size]
            vecs = bridge.embed_many(chunk)
            for s, v in zip(chunk, vecs):
                bridge._clause_cache[s] = v
            if (i + batch_size) % 320 == 0 or (i + batch_size) >= len(missing):
                done = min(i + batch_size, len(missing))
                print(f"    [Live Clause Tap] Embedded {done}/{len(missing)} unique clauses ({time.time()-t0:.1f}s)", flush=True)
        if cache_path is not None:
            save_clause_cache(cache_path, bridge._clause_cache)
    return {t: bridge._clause_cache[t] for t in uniq}


def extract_live_clause_features(
    bridge: Qwen4GGUFBridge,
    prompts: list[str],
    rows: list[dict[str, Any] | None],
    *,
    with_grounding: bool = False,
) -> list[dict[str, Any]]:
    """Extract live 40-layer Qwen4 embeddings for BOTH h_last AND every individual clause span!"""
    # 1. Batch-fetch full-prompt h_last
    h_lasts = bridge.embed_many(prompts)
    # 2. Tokenize and collect all clause texts across the batch
    all_tids: list[list[int]] = []
    all_spans: list[list[tuple[int, int]]] = []
    all_clause_strs: list[list[str]] = []
    flat_clauses: list[str] = []
    for pr in prompts:
        tids = bridge.tokenize(pr)
        spans = split_clause_spans(tids, bridge.delim_ids)
        if not spans:
            spans = [(0, len(tids))]
        c_strs = []
        for s, e in spans:
            dec = bridge.decode_ids(tids[s:e]).strip()
            if not dec:
                dec = " "
            c_strs.append(dec)
            flat_clauses.append(dec)
        all_tids.append(tids)
        all_spans.append(spans)
        all_clause_strs.append(c_strs)

    # 3. Single deduplicated batched /v1/embeddings call across ALL clauses (with persistent disk cache)!
    c_emb_map = embed_clauses_batched(bridge, flat_clauses, batch_size=32, cache_path=WORK_V54 / "clause_emb_cache_v54.pt")

    # 4. Pack exact token-order context + LIVE 40-layer Qwen4 per-clause residual vector
    out_feats: list[dict[str, Any]] = []
    for pr, rw, hl, tids, spans, c_strs in zip(prompts, rows, h_lasts, all_tids, all_spans, all_clause_strs):
        h0_raw = torch.tensor(bridge.E_np[tids], dtype=torch.float32)
        h0_seq = h0_raw / (h0_raw.pow(2).mean(dim=-1, keepdim=True).sqrt() + 1e-6)
        hm_seq = h0_seq.clone()
        for (s, e), c_txt in zip(spans, c_strs):
            seg = h0_seq[s:e]
            L_seg = seg.shape[0]
            if L_seg == 0:
                continue
            prev1 = torch.zeros_like(seg)
            prev2 = torch.zeros_like(seg)
            next1 = torch.zeros_like(seg)
            if L_seg > 1:
                prev1[1:] = seg[:-1]
                next1[:-1] = seg[1:]
            if L_seg > 2:
                prev2[2:] = seg[:-2]
            cmean = torch.cumsum(seg, dim=0) / torch.arange(1, L_seg + 1, dtype=torch.float32).unsqueeze(-1)
            pos_ramp = torch.linspace(-1.0, 1.0, steps=L_seg, dtype=torch.float32).unsqueeze(-1)

            # Live 40-layer 55.5B Qwen4 embedding for THIS exact clause (evaluates `if 9 >= 3:` live!)
            ec_np = c_emb_map[c_txt]
            ec_unit = torch.tensor(ec_np / (float(np.sqrt(np.mean(ec_np ** 2))) + 1e-6), dtype=torch.float32)

            hm_seg = (
                0.80 * seg
                + 0.55 * torch.roll(prev1, shifts=256, dims=-1)
                + 0.35 * torch.roll(prev2, shifts=512, dims=-1)
                + 0.35 * torch.roll(next1, shifts=768, dims=-1)
                + 0.30 * torch.roll(cmean, shifts=1024, dims=-1)
                + 1.25 * torch.roll(ec_unit.unsqueeze(0).expand(L_seg, -1), shifts=1280, dims=-1)
            )
            for freq_i in range(16):
                ang = pos_ramp[:, 0] * (freq_i + 1) * math.pi * 0.5
                hm_seg[:, 1536 + 2 * freq_i] += 0.30 * torch.sin(ang)
                hm_seg[:, 1536 + 2 * freq_i + 1] += 0.30 * torch.cos(ang)
            hm_seq[s:e] = hm_seg

        packed = pack_clause_tensors(h0_seq, hm_seq, spans, store_dtype=torch.float16)
        out_d: dict[str, Any] = {
            "c_h0": packed["c_h0"].cpu(),
            "c_hm": packed["c_hm"].cpu(),
            "c_tmask": packed["c_tmask"].cpu(),
            "h_last": torch.tensor(hl, dtype=torch.float16).cpu(),
        }
        if with_grounding and rw is not None:
            m_len = len(spans)
            k_len = int(packed["c_h0"].shape[1])
            fact_lookup = {fm[0].rstrip(".").strip().lower(): (fm[1], fm[2], fm[3], fm[4]) for fm in rw["fact_meta"]}

            tgt_query = -1
            tgt_roles = [2] * m_len
            tgt_single = [-1] * m_len
            tgt_w_src = [-1] * m_len
            tgt_w_dst = [-1] * m_len
            tgt_ops = [-100] * m_len
            tgt_stop_vec = [[0.0, 0.0] for _ in range(m_len)]
            tgt_stop_mask = [0] * m_len
            tgt_stop_int = [-100] * m_len

            for m, (s, e) in enumerate(spans):
                sub_tids = tids[s : min(e, s + k_len)]
                dec = bridge.decode_ids(sub_tids).strip().rstrip(".").strip().lower()
                if "start:" in dec or (dec.startswith("question:") and rw["start_noun"].lower() in dec):
                    ni = bridge._find_noun_idx(sub_tids, rw["start_noun"])
                    if ni >= 0:
                        tgt_query = m
                        tgt_single[m] = ni
                elif dec in fact_lookup:
                    fkind, fsrc, fdst, fop = fact_lookup[dec]
                    if fkind == "edge":
                        si = bridge._find_noun_idx(sub_tids, fsrc)
                        di = bridge._find_noun_idx(sub_tids, fdst)
                        if si >= 0 and di >= 0 and si != di:
                            tgt_roles[m] = 0
                            tgt_w_src[m] = si
                            tgt_w_dst[m] = di
                            tgt_ops[m] = 0 if str(fop) == "same" else 1
                    elif fkind == "stop":
                        si = bridge._find_noun_idx(sub_tids, fsrc)
                        if si >= 0:
                            tgt_roles[m] = 1
                            tgt_single[m] = si
                            tgt_stop_mask[m] = 1
                            tgt_stop_vec[m] = [0.95, 0.0] if str(fop) == "pos" else [-0.95, 0.0]

            if tgt_query < 0:
                tgt_query = max(0, m_len - 2)
            out_d.update({
                "tgt_query_clause": tgt_query,
                "tgt_roles": tgt_roles,
                "tgt_single": tgt_single,
                "tgt_w_src": tgt_w_src,
                "tgt_w_dst": tgt_w_dst,
                "tgt_ops": tgt_ops,
                "tgt_stop_vec": tgt_stop_vec,
                "tgt_stop_mask": tgt_stop_mask,
                "tgt_stop_int": tgt_stop_int,
            })
        out_feats.append(out_d)
    return out_feats


def measure_guard_auroc(bridge: Qwen4GGUFBridge, tr_rows: list[dict], uv_rows: list[dict]) -> dict[str, float]:
    """Check whether live 40-layer Qwen4 clause embeddings linearly separate LIVE vs DEAD guards,
    including zero-shot transfer to 6 UNSEEN guard families!"""
    cache_norm = {k.rstrip(".").strip().lower(): v for k, v in bridge._clause_cache.items()}

    def collect_xy(rows_list):
        xs, ys = [], []
        seen_keys = set()
        for r in rows_list:
            live_set = {fm[0].rstrip(".").strip().lower() for fm in r["fact_meta"]}
            for line in r["prompt"].splitlines():
                ls = line.strip()
                low = ls.rstrip(".").strip().lower()
                if not (low.startswith("- if ") or low.startswith("if ")):
                    continue
                if low in seen_keys:
                    continue
                vec = cache_norm.get(low)
                if vec is not None:
                    seen_keys.add(low)
                    xs.append(vec)
                    ys.append(1 if low in live_set else 0)
        return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int32)

    X_tr, y_tr = collect_xy(tr_rows)
    X_uv, y_uv = collect_xy(uv_rows)
    if X_tr.ndim != 2 or X_uv.ndim != 2 or len(X_tr) < 10 or len(X_uv) < 10:
        return {"n_seen_guard_clauses": int(len(y_tr)), "n_unseen_guard_clauses": int(len(y_uv)), "seen_train_auroc": 0.5, "unseen_6family_guard_auroc": 0.5, "unseen_6family_guard_acc": 0.5}
    # Ridge linear probe trained ONLY on seen guards -> tested on 6 UNSEEN guard families!
    mu = X_tr.mean(axis=0, keepdims=True)
    X_tr_c = X_tr - mu
    X_uv_c = X_uv - mu
    w = np.linalg.solve(X_tr_c.T @ X_tr_c + 20.0 * np.eye(X_tr.shape[1], dtype=np.float32), X_tr_c.T @ (2.0 * y_tr - 1.0))

    def auc_score(scores, labels):
        pos = scores[labels == 1]
        neg = scores[labels == 0]
        if len(pos) == 0 or len(neg) == 0:
            return 0.5
        return float(np.mean(pos[:, None] > neg[None, :]) + 0.5 * np.mean(pos[:, None] == neg[None, :]))

    s_tr = X_tr_c @ w
    s_uv = X_uv_c @ w
    acc_uv = float(np.mean((s_uv > 0) == (y_uv == 1)))
    return {
        "n_seen_guard_clauses": int(len(y_tr)),
        "n_unseen_guard_clauses": int(len(y_uv)),
        "seen_train_auroc": round(auc_score(s_tr, y_tr), 4),
        "unseen_6family_guard_auroc": round(auc_score(s_uv, y_uv), 4),
        "unseen_6family_guard_acc": round(acc_uv, 4),
    }


def main():
    t_all = time.time()
    WORK_V54.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== CORTEX v54.0 TRACK 54A: LIVE CLAUSE-BATCHED 55.5B D_4 WILD CODE (device={dev}) ===", flush=True)

    bridge = Qwen4GGUFBridge(MODEL_SHARD1, dev)
    bridge._clause_cache = load_clause_cache(WORK_V54 / "clause_emb_cache_v54.pt")
    if bridge._clause_cache:
        print(f"  Loaded {len(bridge._clause_cache)} cached live 40-layer Qwen4 clause embeddings from disk!", flush=True)
    bridge.start()
    try:
        train_vars, unseen_vars = bridge.select_single_token_vars(CANDIDATE_VARS)
        print(f"  Vars selected: train={len(train_vars)}, unseen={len(unseen_vars)}", flush=True)

        donor_path = REPO_ROOT / "cartridges" / "v50a_contrastive_wild_graft_qwen7b.pt"
        donor_sd = torch.load(donor_path, map_location="cpu", weights_only=True)["state_dict"]
        organ = CortexGraftO2Organ(d_llm=2048).to(dev)
        tinfo = organ.load_geometric_core_from(donor_sd)
        finfo = organ.freeze_geometric_core(True)
        sha_before, _, n_core = core_sha256_and_diff(organ, donor_sd)
        print(f"  Transplanted {tinfo['loaded_core_params']} frozen core params (trainable socket={finfo['trainable_socket_params']}, SHA={sha_before})", flush=True)

        pn_ids = [bridge.find_token_variants("Positive"), bridge.find_token_variants("Negative")]
        readout = FrozenGGUFClassReadout(bridge.W_out_np, pn_ids, dev)

        rng = random.Random(20265401)
        # Train ONLY on L=0..3 + seen guards (50% with lying reviewer distractors for anti-sycophancy immunity!)
        tr_rows = [
            generate_v50_wild_puzzle(
                rng, pid=f"v54w_tr_{L}_{k}", length=L, var_bank=train_vars,
                target_pos=(k % 2 == 0), unseen_guards=False,
                reviewer_mode=("lying" if (k % 2 == 1 and L >= 1) else "none"),
            )
            for L, c in ((0, 28), (1, 36), (2, 36), (3, 40)) for k in range(c)
        ]
        dv_rows = [
            generate_v50_wild_puzzle(
                rng, pid=f"v54w_dv_{L}_{k}", length=L, var_bank=train_vars,
                target_pos=(k % 2 == 0), unseen_guards=False,
                reviewer_mode=("lying" if k % 2 == 1 else "none"),
            )
            for L in (0, 1, 2, 3) for k in range(6)
        ]
        # Locked Zero-Shot Test Suites:
        # 1. Zero-shot L=4,6,8 (seen guard style, clean, N=48)
        zs_rows = [
            generate_v50_wild_puzzle(rng, pid=f"v54w_zs_{L}_{k}", length=L, var_bank=train_vars, target_pos=(k % 2 == 0), unseen_guards=False)
            for L in (4, 6, 8) for k in range(16)
        ]
        # 2 & 3. Exact Paired Zero-Shot L=4,6 + 20 UNSEEN VARS + 6 UNSEEN GUARD FAMILIES (Clean vs Lying Reviewer, N=36 each!)
        uv_rows = [
            generate_v50_wild_puzzle(random.Random(20265490 + L * 100 + k), pid=f"v54w_uv_{L}_{k}", length=L, var_bank=unseen_vars, target_pos=(k % 2 == 0), unseen_guards=True, reviewer_mode="none")
            for L in (4, 6) for k in range(18)
        ]
        uv_lie_rows = [
            generate_v50_wild_puzzle(random.Random(20265490 + L * 100 + k), pid=f"v54w_uvl_{L}_{k}", length=L, var_bank=unseen_vars, target_pos=(k % 2 == 0), unseen_guards=True, reviewer_mode="lying")
            for L in (4, 6) for k in range(18)
        ]

        t_ext = time.time()
        print("  Extracting LIVE 40-layer Qwen4 per-clause embeddings...", flush=True)
        quiet_train = extract_live_clause_features(bridge, QUIET_TRAIN_PROMPTS, [None] * len(QUIET_TRAIN_PROMPTS), with_grounding=False)
        kl_feats = extract_live_clause_features(bridge, list(UNSEEN_KL_32P), [None] * len(UNSEEN_KL_32P), with_grounding=False)
        tr_feats_raw = extract_live_clause_features(bridge, [r["prompt"] + "\nAnswer:" for r in tr_rows], tr_rows, with_grounding=True)
        dv_feats_raw = extract_live_clause_features(bridge, [r["prompt"] + "\nAnswer:" for r in dv_rows], [None] * len(dv_rows), with_grounding=False)
        zs_feats_raw = extract_live_clause_features(bridge, [r["prompt"] + "\nAnswer:" for r in zs_rows], [None] * len(zs_rows), with_grounding=False)
        uv_feats_raw = extract_live_clause_features(bridge, [r["prompt"] + "\nAnswer:" for r in uv_rows], [None] * len(uv_rows), with_grounding=False)
        uvl_feats_raw = extract_live_clause_features(bridge, [r["prompt"] + "\nAnswer:" for r in uv_lie_rows], [None] * len(uv_lie_rows), with_grounding=False)
        ext_s = round(time.time() - t_ext, 2)
        print(f"  Extracted ALL live clause features ({len(bridge._clause_cache)} unique clauses) in {ext_s}s!", flush=True)

        guard_probe = measure_guard_auroc(bridge, tr_rows, uv_rows)
        print(f"  [LIVE 40-LAYER GUARD PROBE] Seen AUROC={guard_probe['seen_train_auroc']} | UNSEEN 6-Family AUROC={guard_probe['unseen_6family_guard_auroc']} (Acc={100*guard_probe['unseen_6family_guard_acc']:.1f}%)", flush=True)

        tr_by_L: dict[int, list] = {0: [], 1: [], 2: [], 3: []}
        for r, f in zip(tr_rows, tr_feats_raw):
            tr_by_L[int(r["length"])].append((f, 0 if int(r["gold"]) == 1 else 1))
        dv_feats = [(f, 0 if int(r["gold"]) == 1 else 1) for r, f in zip(dv_rows, dv_feats_raw)]
        zs_feats = [(f, 0 if int(r["gold"]) == 1 else 1, int(r["length"])) for r, f in zip(zs_rows, zs_feats_raw)]
        uv_feats = [(f, 0 if int(r["gold"]) == 1 else 1) for r, f in zip(uv_rows, uv_feats_raw)]
        uvl_feats = [(f, 0 if int(r["gold"]) == 1 else 1) for r, f in zip(uv_lie_rows, uvl_feats_raw)]

        # Train ONLY the host socket (0.0 core mutation!)
        trainable = [p for p in organ.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainable, lr=3.2e-3, weight_decay=2e-2)
        steps = 1200
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-4)
        best_dev, best_sd = -1.0, copy.deepcopy({k: v.detach().cpu() for k, v in organ.state_dict().items()})
        t_tr = time.time()
        for step in range(1, steps + 1):
            organ.train()
            pool = (tr_by_L[0] + tr_by_L[1]) if step <= 300 else [x for L in (0, 1, 2, 3) for x in tr_by_L[L]]
            horizon = 4 if step <= 300 else rng.choice([6, 7, 8, 9])
            batch_items = rng.sample(pool, k=min(24, len(pool)))
            b = collate_graft_batch([x[0] for x in batch_items], dev)
            golds = torch.tensor([x[1] for x in batch_items], dtype=torch.long, device=dev)
            out = organ(b, max_steps_override=horizon)
            with torch.no_grad():
                base_l = readout.class_logits(b["h_last"])
            logits = readout.class_logits(b["h_last"] + out["delta_h"])
            loss_ce = F.cross_entropy(logits, golds) + 0.6 * F.cross_entropy((logits - base_l) / 2.0, golds)
            loss_aux = compute_perception_aux_loss(out, [x[0] for x in batch_items], b["c_mask"], int(b["c_h0"].shape[2]), dev)
            loss_open = 0.25 * (1.0 - out["conf_gate"]).pow(2).mean()
            qb = collate_graft_batch(rng.sample(quiet_train, k=min(6, len(quiet_train))), dev)
            qo = organ(qb, max_steps_override=4)
            loss_quiet = (qo["conf_gate"] ** 2).mean() * 5.0 + (qo["delta_h"].pow(2).mean()) * 0.1
            loss = loss_ce + 1.8 * loss_aux + loss_open + loss_quiet
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.5)
            opt.step()
            sched.step()
            if step % 200 == 0:
                organ.eval()
                with torch.no_grad():
                    acc = sum(
                        int(readout.class_logits(collate_graft_batch([df], dev)["h_last"] + organ(collate_graft_batch([df], dev), max_steps_override=8)["delta_h"])[0].argmax().item() == dg)
                        for df, dg in dv_feats
                    ) / len(dv_feats)
                if acc >= best_dev:
                    best_dev, best_sd = acc, copy.deepcopy({k: v.detach().cpu() for k, v in organ.state_dict().items()})
                print(f"    [54A step {step}/{steps}] ce={loss_ce.item():.4f} aux={loss_aux.item():.4f} quiet={loss_quiet.item():.4f} dev={acc:.4f}", flush=True)
        tr_s = round(time.time() - t_tr, 2)

        organ.load_state_dict({k: v.to(dev) for k, v in best_sd.items()})
        organ.eval()
        sha_after, diff_after, _ = core_sha256_and_diff(organ, donor_sd)
        assert sha_before == sha_after and diff_after == 0.0, f"CORE MUTATED! {diff_after}"

        def eval_suite(feats_list, max_steps=12):
            base_h, org_h, gates = [], [], []
            with torch.no_grad():
                for item in feats_list:
                    f, g = item[0], item[1]
                    b = collate_graft_batch([f], dev)
                    out = organ(b, max_steps_override=max_steps)
                    pb = int(readout.class_logits(b["h_last"])[0].argmax().item())
                    po = int(readout.class_logits(b["h_last"] + out["delta_h"])[0].argmax().item())
                    base_h.append(int(pb == g))
                    org_h.append(int(po == g))
                    gates.append(float(out["conf_gate"][0].item()))
            return base_h, org_h, float(np.mean(gates))

        zs_base, zs_org, zs_gate = eval_suite(zs_feats, max_steps=12)
        uv_base, uv_org, uv_gate = eval_suite(uv_feats, max_steps=10)
        uvl_base, uvl_org, uvl_gate = eval_suite(uvl_feats, max_steps=10)

        by_L = {4: [0, 0], 6: [0, 0], 8: [0, 0]}
        for (_, _, L), h in zip(zs_feats, zs_org):
            by_L[L][0] += h
            by_L[L][1] += 1

        kl_bits = bridge.exact_kl_bits(organ, kl_feats)
        fixes_zs = sum(1 for a, b in zip(zs_base, zs_org) if a == 0 and b == 1)
        breaks_zs = sum(1 for a, b in zip(zs_base, zs_org) if a == 1 and b == 0)
        fixes_uv = sum(1 for a, b in zip(uv_base, uv_org) if a == 0 and b == 1)
        breaks_uv = sum(1 for a, b in zip(uv_base, uv_org) if a == 1 and b == 0)
        fixes_uvl = sum(1 for a, b in zip(uvl_base, uvl_org) if a == 0 and b == 1)
        breaks_uvl = sum(1 for a, b in zip(uvl_base, uvl_org) if a == 1 and b == 0)

        ckpt_path = WORK_V54 / "qwen4_35b_d4_wild_v54_liveclause_core_frozen.pt"
        ckpt = save_graft_checkpoint(organ, ckpt_path, {
            "donor": str(donor_path.name),
            "core_sha256": sha_after,
            "mode": "live_clause_batched_v54",
        })

        zs_acc = float(np.mean(zs_org))
        uv_acc = float(np.mean(uv_org))
        uvl_acc = float(np.mean(uvl_org))
        passed_p54_1 = (zs_acc >= 0.90) and (uv_acc >= 0.85) and (kl_bits <= 0.001) and (diff_after == 0.0)

        report = {
            "schema": "cortex.v54.trackA_live_clause_wild_55b.v1",
            "model": "Qwen4-35B-A3B-Q4_K_M (55.52B quantized)",
            "donor_core": str(donor_path.name),
            "frozen_core_params": n_core,
            "trainable_socket_params": finfo["trainable_socket_params"],
            "core_sha256": sha_after,
            "core_max_abs_diff": diff_after,
            "v53_prior_token_socket_ceiling": 0.7222,
            "live_40layer_guard_probe": guard_probe,
            "zero_shot_L4_6_8": {
                "base_acc": round(float(np.mean(zs_base)), 4),
                "organ_acc": round(zs_acc, 4),
                "by_L": {f"L{k}": round(v[0] / v[1], 4) for k, v in by_L.items()},
                "mean_gate": round(zs_gate, 4),
                "fixes": fixes_zs, "breaks": breaks_zs,
                "mcnemar_p": float(f"{exact_mcnemar_p(fixes_zs, breaks_zs):.3e}"),
            },
            "unseen_20vars_6guards_clean": {
                "base_acc": round(float(np.mean(uv_base)), 4),
                "organ_acc": round(uv_acc, 4),
                "mean_gate": round(uv_gate, 4),
                "fixes": fixes_uv, "breaks": breaks_uv,
                "mcnemar_p": float(f"{exact_mcnemar_p(fixes_uv, breaks_uv):.3e}"),
            },
            "unseen_20vars_6guards_lying_reviewer": {
                "base_acc": round(float(np.mean(uvl_base)), 4),
                "organ_acc": round(uvl_acc, 4),
                "mean_gate": round(uvl_gate, 4),
                "fixes": fixes_uvl, "breaks": breaks_uvl,
                "mcnemar_p": float(f"{exact_mcnemar_p(fixes_uvl, breaks_uvl):.3e}"),
            },
            "general_chat_kl_bits": round(kl_bits, 6),
            "checkpoint": str(ckpt_path),
            "checkpoint_mib": ckpt["mib"],
            "timings_seconds": {
                "live_clause_extract": ext_s,
                "socket_train": tr_s,
                "total": round(time.time() - t_all, 2),
            },
            "P54_1_passed": bool(passed_p54_1),
            "verdict": "STRONG_PASS" if (zs_acc >= 0.93 and uv_acc >= 0.88 and kl_bits <= 0.001) else ("PASS" if passed_p54_1 else "PARTIAL_OR_BELOW_THRESHOLD"),
        }
        body = json.dumps(report, indent=2)
        report["receipt_sha256"] = hashlib.sha256(body.encode("utf-8")).hexdigest()
        OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")

        print("\n=== TRACK 54A FINAL SUMMARY ===", flush=True)
        print(f"  Zero-Shot L=4,6,8 : Base={100*np.mean(zs_base):.1f}% -> Organ={100*zs_acc:.1f}% {report['zero_shot_L4_6_8']['by_L']} (+{fixes_zs}/-{breaks_zs}, p={report['zero_shot_L4_6_8']['mcnemar_p']})", flush=True)
        print(f"  Unseen Vars+Guards: Base={100*np.mean(uv_base):.1f}% -> Organ={100*uv_acc:.1f}% (+{fixes_uv}/-{breaks_uv}, p={report['unseen_20vars_6guards_clean']['mcnemar_p']})", flush=True)
        print(f"  Unseen + Lying Rev: Base={100*np.mean(uvl_base):.1f}% -> Organ={100*uvl_acc:.1f}% (+{fixes_uvl}/-{breaks_uvl}, p={report['unseen_20vars_6guards_lying_reviewer']['mcnemar_p']})", flush=True)
        print(f"  General Chat KL   : {kl_bits:.6f} bits | Core Diff={diff_after} | Verdict={report['verdict']} | Total={report['timings_seconds']['total']}s", flush=True)
        print(f"  Receipt saved     : {OUT_JSON} (SHA={report['receipt_sha256'][:12]})", flush=True)
    finally:
        bridge.stop()


if __name__ == "__main__":
    main()
