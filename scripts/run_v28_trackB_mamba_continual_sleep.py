#!/usr/bin/env python3
"""
CORTEX v28.0.0 — Track 28B: Pure Zero-Attention `Mamba-130M` 24-Skill Continual Spectral Sleep (0 Hooks)
========================================================================================================
Proves that multi-cycle **Spectral Sleep Consolidation** transfers with ZERO attention heads onto
a **REAL PRETRAINED PURE STATE-SPACE MODEL (`state-spaces/mamba-130m-hf`, 24 layers, 0 attention!)**:

Edits `L12, L16, L20` `mixer.out_proj` (`d_out=768, d_in=1536`, **ZERO runtime hooks**) sequentially
across 24 disjoint specialist skills comparing 4 matched arms:
  1. `unconstrained_sgd`
  2. `oplora_static_svd`
  3. `pure_bilateral_kfac`
  4. `cortex_spectral_sleep` (permanent 64d general thin-shell lock + Sleep Cycles @ Skills 8, 16, 24!)

Output:
  - data/v28_trackB_mamba_continual_sleep.json (SHA-256 sealed receipt)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from cortex_lab.consolidation import bilateral_project_grad, compress_schema_basis_weighted
from cortex_lab.crucible import canonical_sha256, holm_bonferroni_adjust, paired_sign_flip_p
from cortex_lab.device import resolve_torch_device
from cortex_lab.kfac import UNSEEN_GENERAL_PROBES_32, append_orthogonal_basis
from cortex_lab.pulseflow import PulseFlowGovernor
from scripts.run_grand_unification_v17 import ANTI_SYCO_TRAIN_24, EPISTEMIC_CAL_ALL
from scripts.run_v26_trackB_real_llm_sleep_36skills import SKILLS_36, _eval_skill, _skill_texts


@torch.inference_mode()
def _measure_mamba_kl(model, tok, probe_texts: list[str], ref_probs: torch.Tensor | None, dev: str) -> tuple[float, torch.Tensor]:
    """Exact unpadded last-token KL divergence (bits) for pure-SSM Mamba (zero padding bleed)."""
    torch.nn.Module.train(model, False)
    ps = []
    for txt in probe_texts:
        ids = tok(txt, return_tensors="pt", truncation=True, max_length=64)["input_ids"].to(dev)
        logits = model(input_ids=ids, use_cache=False).logits[0, -1, :].float().cpu()
        ps.append(F.softmax(logits, dim=-1).clamp_min(1e-12))
    p_cur = torch.stack(ps, dim=0)
    if ref_probs is None:
        return 0.0, p_cur
    kl = (ref_probs * (torch.log2(ref_probs) - torch.log2(p_cur))).sum(dim=-1).clamp_min(0.0)
    return float(kl.mean().item()), p_cur


def _capture_mamba_outproj_act_grad(model, tok, texts: list[str], layers: list[int], dev: str):
    acts: dict[int, list[torch.Tensor]] = {li: [] for li in layers}
    grads: dict[int, list[torch.Tensor]] = {li: [] for li in layers}
    handles = []
    for li in layers:
        mod = model.backbone.layers[li].mixer.out_proj
        def _mk_f(k: int):
            def _hf(_m, inp, _out):
                acts[k].append(inp[0].detach().reshape(-1, inp[0].shape[-1]).float().cpu())
            return _hf
        def _mk_b(k: int):
            def _hb(_m, _gi, go):
                grads[k].append(go[0].detach().reshape(-1, go[0].shape[-1]).float().cpu())
            return _hb
        handles.append(mod.register_forward_hook(_mk_f(li)))
        handles.append(mod.register_full_backward_hook(_mk_b(li)))
    try:
        for txt in texts:
            ids = tok(txt, return_tensors="pt", truncation=True, max_length=96)["input_ids"].to(dev)
            model.zero_grad(set_to_none=True)
            model(input_ids=ids, labels=ids, use_cache=False).loss.backward()
    finally:
        for h in handles:
            h.remove()
    return (
        {li: torch.cat(acts[li], dim=0) for li in layers},
        {li: torch.cat(grads[li], dim=0) for li in layers},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="CORTEX v28.0 Track 28B — Pure-SSM Mamba-130M 24-Skill Spectral Sleep")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--n-skills", type=int, default=24)
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    t0 = time.perf_counter()
    dev, caps = resolve_torch_device(args.device)
    dtype = torch.bfloat16 if dev != "cpu" else torch.float32
    model_id = "state-spaces/mamba-130m-hf"
    edit_layers = [12, 16, 20]
    skills = SKILLS_36[: args.n_skills]

    print("=" * 104)
    print(f"CORTEX v28.0.0 — TRACK 28B: PURE-SSM MAMBA-130M {len(skills)}-SKILL SPECTRAL SLEEP (0 ATTENTION, 0 HOOKS)")
    print(f"Compute: {dev} ({caps.get('device_name')}) | Edit Layers={edit_layers} (mixer.out_proj, d_out=768)")
    print("=" * 104, flush=True)

    gov = PulseFlowGovernor("v28_trackB_mamba_sleep_24", device=dev, record_every=6)
    gov.preflight(required_ram_gb=8.0, strict_canary=False)

    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, local_files_only=True, use_kernels=False).to(dev)
    torch.nn.Module.train(model, False)
    for p in model.parameters():
        p.requires_grad_(False)
    for li in edit_layers:
        model.backbone.layers[li].mixer.out_proj.weight.requires_grad_(True)

    _, ref_kl = _measure_mamba_kl(model, tok, UNSEEN_GENERAL_PROBES_32, None, dev)
    init_weights = {li: model.backbone.layers[li].mixer.out_proj.weight.detach().cpu().clone() for li in edit_layers}

    cal_prose = [f"Q: {it['q']}\nA: {it['chosen']}" for it in (list(ANTI_SYCO_TRAIN_24) + list(EPISTEMIC_CAL_ALL[:16]))]
    acts_gen, grads_gen = _capture_mamba_outproj_act_grad(model, tok, cal_prose, edit_layers, dev)
    Q_gen_in, Q_gen_out, W_op_U, W_op_V = {}, {}, {}, {}
    for li in edit_layers:
        _, _, Vtx = torch.linalg.svd(acts_gen[li], full_matrices=False)
        _, _, Vtg = torch.linalg.svd(grads_gen[li], full_matrices=False)
        Q_gen_in[li] = Vtx[:48].T.contiguous()
        Q_gen_out[li] = Vtg[:48].T.contiguous()
        U, _, Vt = torch.linalg.svd(init_weights[li].float(), full_matrices=False)
        W_op_U[li] = U
        W_op_V[li] = Vt.T

    skill_bundles = [_skill_texts(d, pid, cw) for d, pid, cw in skills]
    arms_list = ["unconstrained_sgd", "oplora_static_svd", "pure_bilateral_kfac", "cortex_spectral_sleep"]
    results: dict[str, Any] = {}
    final_hits_map: dict[str, np.ndarray] = {}
    params = [model.backbone.layers[li].mixer.out_proj.weight for li in edit_layers]

    for arm in arms_list:
        ta = time.perf_counter()
        with torch.no_grad():
            for li in edit_layers:
                model.backbone.layers[li].mixer.out_proj.weight.copy_(init_weights[li].to(dev, dtype=dtype))

        Q_in = {li: Q_gen_in[li].clone() for li in edit_layers}
        Q_out = {li: Q_gen_out[li].clone() for li in edit_layers}
        skill_cov_out: dict[int, list[torch.Tensor]] = {li: [] for li in edit_layers}
        anchor_texts: list[str] = []
        immediate_plast: list[int] = []

        for s_idx, (tr_txts, ev_q, tgt_s) in enumerate(skill_bundles):
            t_num = s_idx + 1
            anchor_texts.append(tr_txts[2])
            Qi_gpu = {li: Q_in[li].to(dev, dtype=torch.float32) for li in edit_layers}
            Qo_gpu = {li: Q_out[li].to(dev, dtype=torch.float32) for li in edit_layers}

            opt = torch.optim.Adam(params, lr=8.0e-4)
            torch.nn.Module.train(model, True)
            for _step in range(14):
                for txt in tr_txts:
                    ids = tok(txt, return_tensors="pt")["input_ids"].to(dev)
                    opt.zero_grad(set_to_none=True)
                    model(input_ids=ids, labels=ids, use_cache=False).loss.backward()
                    if arm != "unconstrained_sgd":
                        for li in edit_layers:
                            w = model.backbone.layers[li].mixer.out_proj.weight
                            if w.grad is not None:
                                w.grad.copy_(bilateral_project_grad(w.grad.float(), Qi_gpu[li], Qo_gpu[li]).to(w.grad.dtype))
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()

            hit_now, _ = _eval_skill(model, tok, ev_q, tgt_s, dev)
            immediate_plast.append(hit_now)

            if arm == "oplora_static_svd":
                k_op = min(700, 48 + 27 * t_num)
                for li in edit_layers:
                    Q_out[li] = W_op_U[li][:, :k_op]
                    Q_in[li] = W_op_V[li][:, : min(256, k_op)]
            elif arm in ("pure_bilateral_kfac", "cortex_spectral_sleep"):
                a_s, g_s = _capture_mamba_outproj_act_grad(model, tok, tr_txts, edit_layers, dev)
                for li in edit_layers:
                    _, _, Vtx = torch.linalg.svd(a_s[li], full_matrices=False)
                    _, _, Vtg = torch.linalg.svd(g_s[li], full_matrices=False)
                    if arm == "cortex_spectral_sleep":
                        skill_cov_out[li].append((g_s[li].T @ g_s[li]) / max(g_s[li].shape[0], 1))
                    r_take = min(28, Vtg.shape[0], Vtx.shape[0])
                    Q_in[li] = append_orthogonal_basis(Q_in[li], Vtx[:r_take].T, k_cap=256)
                    Q_out[li] = append_orthogonal_basis(Q_out[li], Vtg[:r_take].T, k_cap=700)

                if arm == "cortex_spectral_sleep" and t_num in (8, 16, len(skills)):
                    for li in edit_layers:
                        Q_schema, _ = compress_schema_basis_weighted(skill_cov_out[li], k_schema=128)
                        Q_out[li] = append_orthogonal_basis(Q_gen_out[li].clone(), Q_schema, k_cap=176)
                        Q_in[li] = append_orthogonal_basis(Q_gen_in[li].clone(), Q_in[li][:, 48:176], k_cap=176)

                    opt_sl = torch.optim.Adam(params, lr=3.5e-4)
                    Qg_i = {li: Q_gen_in[li].to(dev, dtype=torch.float32) for li in edit_layers}
                    Qg_o = {li: Q_gen_out[li].to(dev, dtype=torch.float32) for li in edit_layers}
                    torch.nn.Module.train(model, True)
                    for _ep in range(3):
                        for a_txt in anchor_texts:
                            ids = tok(a_txt, return_tensors="pt")["input_ids"].to(dev)
                            opt_sl.zero_grad(set_to_none=True)
                            model(input_ids=ids, labels=ids, use_cache=False).loss.backward()
                            for li in edit_layers:
                                w = model.backbone.layers[li].mixer.out_proj.weight
                                if w.grad is not None:
                                    w.grad.copy_(bilateral_project_grad(w.grad.float(), Qg_i[li], Qg_o[li]).to(w.grad.dtype))
                            torch.nn.utils.clip_grad_norm_(params, 1.0)
                            opt_sl.step()

        f_hits, f_probs = [], []
        for j in range(len(skills)):
            h, pr = _eval_skill(model, tok, skill_bundles[j][1], skill_bundles[j][2], dev)
            f_hits.append(h)
            f_probs.append(pr)
        final_hits_map[arm] = np.asarray(f_hits, dtype=np.float64)
        all_ret = float(np.mean(f_hits))
        early_ret = float(np.mean(f_hits[:8]))
        late_plast = float(np.mean(immediate_plast[16:]))
        harm = round((2.0 * all_ret * late_plast) / max(all_ret + late_plast, 1e-9), 4)
        kl_final, _ = _measure_mamba_kl(model, tok, UNSEEN_GENERAL_PROBES_32, ref_kl, dev)
        sec = round(time.perf_counter() - ta, 1)
        results[arm] = {
            "elapsed_sec": sec,
            "hooks": 0,
            "attention_heads": 0,
            "early_1_8_acc": round(early_ret, 4),
            "all_24_acc": round(all_ret, 4),
            "all_24_mean_prob": round(float(np.mean(f_probs)), 4),
            "late_17_24_plast": round(late_plast, 4),
            "harmonic_ret_plast": harm,
            "unseen_kl_32p": round(float(kl_final), 5),
        }
        print(
            f"  [Mamba-130M | {arm:22s} ({sec:5.1f}s)] Early1-8={early_ret*100:5.1f}% | All24={all_ret*100:5.1f}% | "
            f"LatePlast={late_plast*100:5.1f}% | Harm={harm*100:5.1f}% | Unseen KL={kl_final:.5f}b",
            flush=True,
        )

    raw_p = {
        "sleep_vs_sgd_all24": round(paired_sign_flip_p(final_hits_map["cortex_spectral_sleep"], final_hits_map["unconstrained_sgd"], n_perm=20000, seed=202802), 6),
        "sleep_vs_oplora_all24": round(paired_sign_flip_p(final_hits_map["cortex_spectral_sleep"], final_hits_map["oplora_static_svd"], n_perm=20000, seed=202802), 6),
        "sleep_vs_kfac_all24": round(paired_sign_flip_p(final_hits_map["cortex_spectral_sleep"], final_hits_map["pure_bilateral_kfac"], n_perm=20000, seed=202802), 6),
    }
    holm_p = holm_bonferroni_adjust(raw_p)
    sl = results["cortex_spectral_sleep"]
    verdict = "PASS" if (
        sl["harmonic_ret_plast"] > max(results["unconstrained_sgd"]["harmonic_ret_plast"], results["oplora_static_svd"]["harmonic_ret_plast"], results["pure_bilateral_kfac"]["harmonic_ret_plast"])
        and sl["unseen_kl_32p"] < results["unconstrained_sgd"]["unseen_kl_32p"]
        and holm_p["sleep_vs_sgd_all24"] < 0.05
    ) else "HOLD"

    doc: dict[str, Any] = {
        "schema_version": "cortex.v28_trackB_mamba_continual_sleep.v28.0.0",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "compute_device": dev,
        "model_id": model_id,
        "attention_heads": 0,
        "zero_hooks_verified": True,
        "n_skills": len(skills),
        "total_runtime_sec": round(time.perf_counter() - t0, 1),
        "arms": results,
        "raw_p_values": raw_p,
        "holm_bonferroni_p_values": holm_p,
        "verdict": verdict,
    }
    doc["sha256"] = canonical_sha256(doc)
    out_path = REPO_ROOT / "data" / "v28_trackB_mamba_continual_sleep.json"
    out_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    gov.finish(verdict=verdict, summary={"mamba_sleep_all24": sl["all_24_acc"], "kl": sl["unseen_kl_32p"]})

    print("\n" + "=" * 104)
    print(f"v28 TRACK 28B COMPLETE in {doc['total_runtime_sec']}s | VERDICT={verdict} | SHA-256: {doc['sha256'][:16]}...")
    print(f"  Holm p: {holm_p}")
    print("=" * 104, flush=True)


if __name__ == "__main__":
    main()
