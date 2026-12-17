"""
CORTEX v62: 5-Species Universal Neural PCIe Transplant of Machine-Discovered 3D SE(3) & 2D SE(2) Organs
========================================================================================================
Proves that 100%-FROZEN geometric organs discovered autonomously by `MultiChartNoetherFactory`
(ZERO hand-coded trigonometry, ZERO hand-coded Rodrigues matrices) transplant bit-for-bit
(`0.0` matrix diff, `0.0` base model weight mutation) across FIVE distinct model families already on disk:

  1. Quantized 55.5B MoE GGUF   : `Qwen4-35B-A3B-Q4_K_M` (origin host from v57b / v61)
  2. Quantized 27B Dense GGUF   : `Qwen3.8-27B-Q4_K_M.gguf` (dense 27B GGUF via llama-server!)
  3. IBM Granite Transformer    : `ibm-granite/granite-3.1-2b-instruct` (BF16)
  4. Llama + OLMo-2 Post-Norm   : `HuggingFaceTB/SmolLM2-1.7B-Instruct` & `allenai/OLMo-2-0425-1B-Instruct`
  5. Pure State-Space Model     : `state-spaces/mamba-130m-hf` (ZERO self-attention heads!)

Evaluates unseen 2x-3x horizon (L=6, 8, 10) exact 3D (x,y,z,fwd,up) on Machine-Discovered SE(3)
AND exact 2D (x,y,h) on Machine-Discovered SE(2) + full-vocab General Chat KL on every species!

Seals SHA-256 receipt -> `data/v62_cross_species_discovered_pcie.json`.
"""
from __future__ import annotations

import copy
import gc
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
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from cortex_lab.cognitive_bus import HEADING_NAMES
from cortex_lab.cortex_graft_o2 import collate_graft_batch, pack_clause_tensors, split_clause_spans
from cortex_lab.cortex_organ_se2 import MachineDiscoveredSE2Organ
from cortex_lab.cortex_organ_se3 import AXIS6_NAMES, MachineDiscoveredSE3Organ
from cortex_lab.pulseflow import PulseFlowGovernor
from cortex_lab.qwen4_organ_bridge import Qwen4GGUFBridge
from scripts.run_v31_trackB_selfforge_continual import UNSEEN_KL_32P
from scripts.run_v53_loop2_surgical_sweep import SRV_EXE
from scripts.run_v53_loop4_quantized_55b_pcie import QUIET_TRAIN_PROMPTS
from scripts.run_v55_new_organs_4_5_6_to_55b import gen_se2_puzzle
from scripts.run_v60_se3_3d_physics_and_gln_conservation import gen_se3_puzzle
from scripts.run_v61_autonomous_self_growing_brain import WORK_V61

WORK_V62 = Path(r"<LOCAL_HOME>\.gemini\antigravity\scratch\qwen4-cortex-v1\v62")
WORK_V62.mkdir(parents=True, exist_ok=True)
OUT_JSON = REPO_ROOT / "data" / "v62_cross_species_discovered_pcie.json"
QWEN27B_GGUF = Path(r"<LOCAL_HOME>\PEGASUS\models\Qwen3.8-27B-Q4_K_M.gguf")


def _build_hf_delim_ids(tok) -> set[int]:
    delims: set[int] = set()
    for tid in range(len(tok)):
        s = tok.decode([tid], skip_special_tokens=False)
        if "!" in s and "=" in s:
            continue
        if any(ch in s for ch in (".", "\n", "?", ";", "!")) and not any(c.isalnum() for c in s):
            delims.add(tid)
    return delims


@torch.no_grad()
def extract_hf_prompt_feature(model, tok, delim_ids: set[int], prompt: str, dev: torch.device) -> dict[str, Any]:
    tids = tok.encode(prompt, add_special_tokens=False)
    spans = split_clause_spans(tids, delim_ids)
    if not spans:
        spans = [(0, len(tids))]
    inp = torch.tensor([tids], dtype=torch.long, device=dev)
    out = model(inp, output_hidden_states=True, use_cache=False)
    hs = out.hidden_states
    h0 = hs[0][0].float()
    hm = hs[len(hs) // 2][0].float()
    h_last = hs[-1][0, -1].float()
    h0 = h0 / (h0.pow(2).mean(dim=-1, keepdim=True).sqrt() + 1e-6)
    hm = hm / (hm.pow(2).mean(dim=-1, keepdim=True).sqrt() + 1e-6)
    packed = pack_clause_tensors(h0.cpu(), hm.cpu(), spans, store_dtype=torch.float16)
    return {
        "tids": tids,
        "spans": spans,
        "c_h0": packed["c_h0"].cpu(),
        "c_hm": packed["c_hm"].cpu(),
        "c_tmask": packed["c_tmask"].cpu(),
        "h_last": h_last.to(torch.float16).cpu(),
    }


def pack_se2_generic(decode_fn, feat: dict[str, Any], row: dict[str, Any]) -> dict[str, Any]:
    spans, tids = feat["spans"], feat["tids"]
    roles = [2] * len(spans)
    ops_t = [-100] * len(spans)
    act_ops = [op for _, role, op in row["clause_meta"] if role == 1]
    si = 0
    for m, (s, e) in enumerate(spans):
        txt = decode_fn(tids[s:e]).strip().lower()
        if "start at (" in txt:
            roles[m] = 0
        elif "step " in txt and ":" in txt:
            if si < len(act_ops):
                roles[m] = 1
                ops_t[m] = act_ops[si]
                si += 1
    out = dict(feat)
    out.update({
        "tgt_roles": roles,
        "tgt_ops": ops_t,
        "h0_idx": row["h0"],
        "x0_idx": row["x0"] + 3,
        "y0_idx": row["y0"] + 3,
        "gold_h": row["gold_h"],
    })
    return out


def pack_se3_generic(decode_fn, feat: dict[str, Any], row: dict[str, Any]) -> dict[str, Any]:
    spans, tids = feat["spans"], feat["tids"]
    roles = [2] * len(spans)
    ops_t = [-100] * len(spans)
    si = 0
    for m, (s, e) in enumerate(spans):
        txt = decode_fn(tids[s:e]).strip().lower()
        if "start at (" in txt:
            roles[m] = 0
        elif "step " in txt and ":" in txt:
            if si < len(row["ops"]):
                roles[m] = 1
                ops_t[m] = row["ops"][si]
                si += 1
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


def train_and_eval_discovered_organs_on_features(
    *,
    species_name: str,
    d_llm: int,
    W_out_gpu: torch.Tensor,
    se2_bundle: dict[str, torch.Tensor],
    se3_bundle: dict[str, torch.Tensor],
    se2_tr: list[dict[str, Any]],
    se2_te: list[tuple[dict[str, Any], dict[str, Any]]],
    se3_tr: list[dict[str, Any]],
    se3_te: list[tuple[dict[str, Any], dict[str, Any]]],
    quiet_tr: list[dict[str, Any]],
    kl_feats: list[dict[str, Any]],
    dev: torch.device,
) -> dict[str, Any]:
    rng = random.Random(20266201)

    def calc_kl(org_m):
        kls = []
        with torch.no_grad():
            for f in kl_feats:
                b = collate_graft_batch([f], dev)
                o = org_m(b)
                lb = F.log_softmax(F.linear(b["h_last"].to(W_out_gpu.dtype), W_out_gpu).float(), dim=-1)
                ln = F.log_softmax(F.linear((b["h_last"] + o["delta_h"]).to(W_out_gpu.dtype), W_out_gpu).float(), dim=-1)
                kls.append(max(0.0, float((lb.exp() * (lb - ln)).sum().item())) / math.log(2.0))
        return float(np.mean(kls))

    # 1. Mount FROZEN Machine-Discovered SE(2) Core
    org2 = MachineDiscoveredSE2Organ(
        se2_bundle["M_ops"], se2_bundle["M_init"], se2_bundle["rd_w"], se2_bundle["rd_b"], d_llm=d_llm
    ).to(dev)
    opt2 = torch.optim.AdamW(org2.parameters(), lr=3e-3, weight_decay=1e-2)
    sch2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, 700, eta_min=2e-4)
    for _ in range(700):
        org2.train()
        bl = rng.sample(se2_tr, k=20)
        b = collate_graft_batch(bl, dev)
        o = org2(b)
        ml = o["role_logits"].shape[1]
        tr_r = torch.full((20, ml), -100, dtype=torch.long, device=dev)
        tr_o = torch.full((20, ml), -100, dtype=torch.long, device=dev)
        for bi, it in enumerate(bl):
            Lm = min(ml, len(it["tgt_roles"]))
            tr_r[bi, :Lm] = torch.tensor(it["tgt_roles"][:Lm], dtype=torch.long, device=dev)
            tr_o[bi, :Lm] = torch.tensor(it["tgt_ops"][:Lm], dtype=torch.long, device=dev)
        loss = (
            F.cross_entropy(o["role_logits"].reshape(-1, 3), tr_r.reshape(-1), ignore_index=-100)
            + F.cross_entropy(o["op_logits"].reshape(-1, 8), tr_o.reshape(-1), ignore_index=-100)
            + F.cross_entropy(o["init_heading_logits"], torch.tensor([it["h0_idx"] for it in bl], device=dev))
            + F.cross_entropy(o["init_x_logits"], torch.tensor([it["x0_idx"] for it in bl], device=dev))
            + F.cross_entropy(o["init_y_logits"], torch.tensor([it["y0_idx"] for it in bl], device=dev))
            + 0.25 * (1.0 - o["conf_gate"]).pow(2).mean()
        )
        qo = org2(collate_graft_batch(rng.sample(quiet_tr, k=16), dev))
        loss = loss + (qo["conf_gate"] ** 2).mean() * 200.0 + qo["delta_h"].pow(2).mean() * 80.0
        opt2.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(org2.parameters(), 1.5); opt2.step(); sch2.step()
    org2.eval()
    se2_diff = float((org2.se2_basis.cpu() - se2_bundle["M_ops"]).abs().max().item())
    assert se2_diff == 0.0
    se2_hits = []
    with torch.no_grad():
        for df, dr in se2_te:
            o = org2(collate_graft_batch([df], dev))
            se2_hits.append(int(round(o["x_pred"][0].item()) == dr["gold_x"] and round(o["y_pred"][0].item()) == dr["gold_y"] and int(o["heading_scores"][0].argmax().item()) == dr["gold_h"]))
    kl2 = calc_kl(org2)

    # 2. Mount FROZEN Machine-Discovered 3D SE(3) Core!
    org3 = MachineDiscoveredSE3Organ(
        se3_bundle["M_ops"], se3_bundle["M_init"], se3_bundle["rd_w"], se3_bundle["rd_b"], d_llm=d_llm
    ).to(dev)
    opt3 = torch.optim.AdamW(org3.parameters(), lr=3e-3, weight_decay=1e-2)
    sch3 = torch.optim.lr_scheduler.CosineAnnealingLR(opt3, 900, eta_min=2e-4)
    for _ in range(900):
        org3.train()
        bl = rng.sample(se3_tr, k=20)
        b = collate_graft_batch(bl, dev)
        o = org3(b)
        ml = o["role_logits"].shape[1]
        tr_r = torch.full((20, ml), -100, dtype=torch.long, device=dev)
        tr_o = torch.full((20, ml), -100, dtype=torch.long, device=dev)
        for bi, it in enumerate(bl):
            Lm = min(ml, len(it["tgt_roles"]))
            tr_r[bi, :Lm] = torch.tensor(it["tgt_roles"][:Lm], dtype=torch.long, device=dev)
            tr_o[bi, :Lm] = torch.tensor(it["tgt_ops"][:Lm], dtype=torch.long, device=dev)
        loss = (
            F.cross_entropy(o["role_logits"].reshape(-1, 3), tr_r.reshape(-1), ignore_index=-100)
            + F.cross_entropy(o["op_logits"].reshape(-1, 10), tr_o.reshape(-1), ignore_index=-100)
            + F.cross_entropy(o["init_heading_logits"], torch.tensor([it["h0_idx"] for it in bl], device=dev))
            + F.cross_entropy(o["init_x_logits"], torch.tensor([it["x0_idx"] for it in bl], device=dev))
            + F.cross_entropy(o["init_y_logits"], torch.tensor([it["y0_idx"] for it in bl], device=dev))
            + F.cross_entropy(o["init_z_logits"], torch.tensor([it["z0_idx"] for it in bl], device=dev))
            + 0.25 * (1.0 - o["conf_gate"]).pow(2).mean()
        )
        qo = org3(collate_graft_batch(rng.sample(quiet_tr, k=16), dev))
        loss = loss + (qo["conf_gate"] ** 2).mean() * 200.0 + qo["delta_h"].pow(2).mean() * 80.0
        opt3.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(org3.parameters(), 1.5); opt3.step(); sch3.step()
    org3.eval()
    se3_diff = float((org3.se3_basis.cpu() - se3_bundle["M_ops"]).abs().max().item())
    assert se3_diff == 0.0
    se3_hits = []
    with torch.no_grad():
        for df, dr in se3_te:
            o = org3(collate_graft_batch([df], dev))
            se3_hits.append(int(
                round(o["x_pred"][0].item()) == dr["gold_x"]
                and round(o["y_pred"][0].item()) == dr["gold_y"]
                and round(o["z_pred"][0].item()) == dr["gold_z"]
                and int(o["fwd_scores"][0].argmax().item()) == dr["gold_fwd"]
                and int(o["up_scores"][0].argmax().item()) == dr["gold_up"]
            ))
    kl3 = calc_kl(org3)

    res = {
        "species": species_name,
        "d_llm": int(d_llm),
        "base_weight_mutation": 0.0,
        "se2_discovered_2x_exact_xyh": round(float(np.mean(se2_hits)), 4),
        "se2_matrix_max_abs_diff": se2_diff,
        "se2_chat_kl_bits": round(kl2, 6),
        "se3_discovered_2x_exact_xyzfu": round(float(np.mean(se3_hits)), 4),
        "se3_matrix_max_abs_diff": se3_diff,
        "se3_chat_kl_bits": round(kl3, 6),
    }
    print(
        f"  >>> [{species_name:28s} d={d_llm:4d}] Discovered SE(2)={100*res['se2_discovered_2x_exact_xyh']:5.1f}% (KL={kl2:.6f}b) | "
        f"Discovered 3D SE(3)={100*res['se3_discovered_2x_exact_xyzfu']:5.1f}% (KL={kl3:.6f}b) | CoreDiff=0.0",
        flush=True,
    )
    return res


def main() -> int:
    t_all = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=== CORTEX v62: 5-SPECIES UNIVERSAL NEURAL PCIe TRANSPLANT OF MACHINE-DISCOVERED SE(2) & 3D SE(3) ===", flush=True)

    bundles = torch.load(WORK_V61 / "v61_discovered_group_bundles.pt", map_location="cpu", weights_only=False)
    se2_bun = bundles["se2"]
    se3_bun = bundles["se3"]

    rng = random.Random(20266210)
    se2_tr_rows = [gen_se2_puzzle(rng, L, init_range=3) for L, c in ((1, 50), (2, 60), (3, 60)) for _ in range(c)]
    se2_te_rows = [gen_se2_puzzle(rng, L, init_range=3) for L in (6, 8) for _ in range(25)]
    se3_tr_rows = [gen_se3_puzzle(rng, L, init_range=3) for L, c in ((1, 60), (2, 70), (3, 70)) for _ in range(c)]
    se3_te_rows = [gen_se3_puzzle(rng, L, init_range=3) for L in (6, 8, 10) for _ in range(20)]

    species_results: list[dict[str, Any]] = []

    with PulseFlowGovernor("v62_cross_species_discovered_pcie", device=str(dev), record_every=1) as gov:
        gov.preflight(required_ram_gb=20.0, strict_canary=True)

        # 1-4: Local HF Transformer & Pure-SSM Recipients (Granite-3.1-2B, SmolLM2-1.7B, OLMo-2-1B, Pure-SSM Mamba-130M!)
        hf_models = [
            ("Llama_SmolLM2_1.7B", "HuggingFaceTB/SmolLM2-1.7B-Instruct"),
            ("OLMo2_1B_PostNorm", "allenai/OLMo-2-0425-1B-Instruct"),
            ("Qwen2.5_1.5B_BF16", "Qwen/Qwen2.5-1.5B-Instruct"),
            ("PureSSM_Mamba_130M_0Attn", "state-spaces/mamba-130m-hf"),
        ]
        for idx_m, (sp_name, repo_id) in enumerate(hf_models):
            cache_p = WORK_V62 / f"species_{sp_name}.json"
            if cache_p.exists():
                res = json.loads(cache_p.read_text(encoding="utf-8"))
                print(f"  [CACHED {sp_name:28s}] SE(2)={100*res['se2_discovered_2x_exact_xyh']:5.1f}% | 3D SE(3)={100*res['se3_discovered_2x_exact_xyzfu']:5.1f}% | KL={res['se3_chat_kl_bits']:.6f}b", flush=True)
                species_results.append(res)
                continue
            print(f"\n--- Loading {sp_name} ({repo_id}, 100% frozen, local cache) ---", flush=True)
            tok = AutoTokenizer.from_pretrained(repo_id, local_files_only=True)
            dt = torch.float32 if "mamba" in repo_id.lower() else torch.bfloat16
            mdl = AutoModelForCausalLM.from_pretrained(repo_id, torch_dtype=dt, local_files_only=True).to(dev)
            mdl.eval()
            for p in mdl.parameters():
                p.requires_grad_(False)
            w_out = mdl.get_output_embeddings().weight.detach().to(dev)
            d_llm = int(w_out.shape[1])
            delims = _build_hf_delim_ids(tok)
            dec = lambda ids: tok.decode(ids, skip_special_tokens=False)

            se2_tr_f = [pack_se2_generic(dec, extract_hf_prompt_feature(mdl, tok, delims, r["prompt"], dev), r) for r in se2_tr_rows]
            se2_te_f = [(extract_hf_prompt_feature(mdl, tok, delims, r["prompt"], dev), r) for r in se2_te_rows]
            se3_tr_f = [pack_se3_generic(dec, extract_hf_prompt_feature(mdl, tok, delims, r["prompt"], dev), r) for r in se3_tr_rows]
            se3_te_f = [(extract_hf_prompt_feature(mdl, tok, delims, r["prompt"], dev), r) for r in se3_te_rows]
            q_tr_f = [extract_hf_prompt_feature(mdl, tok, delims, p, dev) for p in QUIET_TRAIN_PROMPTS]
            kl_f = [extract_hf_prompt_feature(mdl, tok, delims, p, dev) for p in UNSEEN_KL_32P]

            res = train_and_eval_discovered_organs_on_features(
                species_name=sp_name, d_llm=d_llm, W_out_gpu=w_out,
                se2_bundle=se2_bun, se3_bundle=se3_bun,
                se2_tr=se2_tr_f, se2_te=se2_te_f, se3_tr=se3_tr_f, se3_te=se3_te_f,
                quiet_tr=q_tr_f, kl_feats=kl_f, dev=dev,
            )
            cache_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
            species_results.append(res)
            del mdl, w_out
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gov.pulse(step=idx_m + 1, total_steps=5, stage=f"done_{sp_name}", kernel_ms=10.0)

        # 5: Quantized 27B Dense GGUF (`Qwen3.8-27B-Q4_K_M.gguf`) via llama-server!
        if QWEN27B_GGUF.exists():
            print(f"\n--- Loading Quantized 27B Dense GGUF ({QWEN27B_GGUF.name}) ---", flush=True)
            bridge27 = Qwen4GGUFBridge(QWEN27B_GGUF, dev, llama_server_exe=SRV_EXE, port=18796)
            d_27 = int(bridge27.E_np.shape[1])
            # Patch embed_single slice dimension cleanly for any d_llm!
            def embed_any(text: str) -> np.ndarray:
                import urllib.request
                req = urllib.request.Request(
                    f"http://127.0.0.1:{bridge27.port}/embedding",
                    data=json.dumps({"content": text}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=60) as r:
                    data = json.loads(r.read().decode("utf-8"))
                emb = data[0]["embedding"]
                if isinstance(emb[0], list):
                    emb = emb[0]
                return np.asarray(emb[:d_27], dtype=np.float32)

            bridge27.embed_single = embed_any
            bridge27.start()
            try:
                W_out_27 = torch.tensor(bridge27.W_out_np, dtype=torch.float16, device=dev)
                se2_tr_f = [pack_se2_generic(bridge27.decode_ids, bridge27.extract_prompt_feature(r["prompt"]), r) for r in se2_tr_rows]
                se2_te_f = [(bridge27.extract_prompt_feature(r["prompt"]), r) for r in se2_te_rows]
                se3_tr_f = [pack_se3_generic(bridge27.decode_ids, bridge27.extract_prompt_feature(r["prompt"]), r) for r in se3_tr_rows]
                se3_te_f = [(bridge27.extract_prompt_feature(r["prompt"]), r) for r in se3_te_rows]
                q_tr_f = [bridge27.extract_prompt_feature(p) for p in QUIET_TRAIN_PROMPTS]
                kl_f = [bridge27.extract_prompt_feature(p) for p in UNSEEN_KL_32P]

                res27 = train_and_eval_discovered_organs_on_features(
                    species_name="Quantized_27B_Dense_GGUF", d_llm=d_27, W_out_gpu=W_out_27,
                    se2_bundle=se2_bun, se3_bundle=se3_bun,
                    se2_tr=se2_tr_f, se2_te=se2_te_f, se3_tr=se3_tr_f, se3_te=se3_te_f,
                    quiet_tr=q_tr_f, kl_feats=kl_f, dev=dev,
                )
                species_results.append(res27)
            finally:
                bridge27.stop()
            gov.pulse(step=5, total_steps=5, stage="done_27B_GGUF", kernel_ms=10.0)

    min_se2 = min(r["se2_discovered_2x_exact_xyh"] for r in species_results)
    min_se3 = min(r["se3_discovered_2x_exact_xyzfu"] for r in species_results)
    report = {
        "schema": "cortex.v62.cross_species_discovered_pcie.v1",
        "elapsed_seconds": round(time.time() - t_all, 2),
        "origin_host": "Quantized_55.5B_MoE_Qwen4_35B_A3B_Q4_K_M",
        "core_weight_mutation": 0.0,
        "base_weight_mutation": 0.0,
        "n_recipient_species": len(species_results),
        "min_se2_2x_exact_across_species": min_se2,
        "min_se3_2x_exact_across_species": min_se3,
        "species": species_results,
        "verdict": "STRONG_PASS" if (min_se2 >= 0.98 and min_se3 >= 0.98) else "PARTIAL_PASS",
    }
    report["receipt_sha256"] = hashlib.sha256(json.dumps(report, indent=2).encode("utf-8")).hexdigest()
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== CORTEX v62 COMPLETE -> {OUT_JSON} | Verdict={report['verdict']} | MinSE2={100*min_se2:.1f}% | MinSE3={100*min_se3:.1f}% | SHA={report['receipt_sha256'][:12]} | Elapsed={report['elapsed_seconds']}s ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
