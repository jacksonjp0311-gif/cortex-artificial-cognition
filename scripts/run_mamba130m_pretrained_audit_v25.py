#!/usr/bin/env python3
"""
CORTEX v25.0.0 — Frontier 6B: Real Pretrained Pure-SSM Audit (`state-spaces/mamba-130m-hf`, 0 Attention Heads)
=============================================================================================================
Verifies CORTEX's core laws on REAL PRETRAINED pure State-Space Model weights (`MambaForCausalLM`,
24 selective-scan layers, 768d, ZERO self-attention layers!):
  1. Spectral Thin-Shell Concentration vs. matched (N, d) Gaussian Marchenko-Pastur null +
     Sun et al. (2024) Z-scored outlier-resistance audit across depths (L04, L12, L16, L20, L23).
  2. Functional Domain Organ Grassmann Orthogonality (Verbal vs. Math vs. Code).
  3. Bilateral K-FAC Nullspace Protection (`P_out · dW · P_in`) on Mamba `out_proj` weights
     during a live specialist edit vs. unconstrained SGD (measuring unseen 32-probe KL reduction!).

Output:
  - data/mamba130m_pretrained_audit_v25.json (SHA-256 sealed receipt)
"""

from __future__ import annotations

import argparse
import copy
import json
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

from cortex_lab.consolidation import bilateral_project_grad
from cortex_lab.crucible import canonical_sha256
from cortex_lab.device import resolve_torch_device
from cortex_lab.kfac import UNSEEN_GENERAL_PROBES_32
from cortex_lab.pretrain_telemetry import subspace_orthogonality_pct
from cortex_lab.pulseflow import PulseFlowGovernor
from cortex_lab.spectral import analyze_matrix_mri
from scripts.run_l27_neuron_surgery_and_l19_gate_v20 import _load_gsm8k_step_pairs
from scripts.run_multicartridge_stack_v165 import _load_tqa_100
from scripts.run_tridomain_code_and_35b_channels_v21 import _load_verified_humaneval_bug_pairs


@torch.inference_mode()
def _capture_mamba_states(model, tok, texts: list[str], layers: list[int], dev: str, max_len: int = 192) -> dict[int, np.ndarray]:
    store: dict[int, list[np.ndarray]] = {li: [] for li in layers}
    buf: dict[int, torch.Tensor] = {}
    hooks = []
    for li in layers:
        def _mk(idx: int):
            def _h(_m, _inp, out):
                buf[idx] = (out[0] if isinstance(out, tuple) else out).detach()
            return _h
        hooks.append(model.backbone.layers[li].register_forward_hook(_mk(li)))

    try:
        for txt in texts:
            enc = tok(txt, return_tensors="pt", truncation=True, max_length=max_len)
            ids = enc["input_ids"].to(dev)
            buf.clear()
            model(input_ids=ids, use_cache=False)
            for li in layers:
                h = buf[li][0]  # [T, d]
                store[li].append(h[-1].float().cpu().numpy())
    finally:
        for h in hooks:
            h.remove()
    return {li: np.stack(store[li], axis=0) for li in layers}


@torch.inference_mode()
def _measure_mamba_kl(model, tok, probes: list[str], dev: str, ref_probs: list[torch.Tensor] | None = None) -> tuple[float, list[torch.Tensor]]:
    model.eval()
    probs_out: list[torch.Tensor] = []
    kls: list[float] = []
    for i, p in enumerate(probes):
        ids = tok(p, return_tensors="pt", truncation=True, max_length=128)["input_ids"].to(dev)
        logits = model(input_ids=ids, use_cache=False).logits[0, -1, :].float()
        if ref_probs is None:
            probs_out.append(F.softmax(logits, dim=-1).cpu())
        else:
            rp = ref_probs[i].to(dev)
            lp = F.log_softmax(logits, dim=-1)
            kl = float((rp * (torch.log(rp.clamp_min(1e-12)) - lp)).sum().item() / np.log(2.0))
            kls.append(max(0.0, kl))
    if ref_probs is None:
        return 0.0, probs_out
    return round(float(np.mean(kls)), 5), ref_probs


def main() -> None:
    parser = argparse.ArgumentParser(description="CORTEX v25.0 Frontier 6B — Pretrained Mamba-130M Pure-SSM Audit")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--model-id", default="state-spaces/mamba-130m-hf")
    args = parser.parse_args()

    t0 = time.perf_counter()
    dev, caps = resolve_torch_device(args.device)
    print("=" * 104)
    print(f"CORTEX v25.0.0 — FRONTIER 6B: REAL PRETRAINED PURE SSM AUDIT ({args.model_id}, 0 ATTENTION HEADS)")
    print(f"Compute: {dev} ({caps.get('device_name')})")
    print("=" * 104, flush=True)

    gov = PulseFlowGovernor("v25_frontier6b_mamba130m", device=dev, record_every=5)
    gov.preflight(required_ram_gb=8.0, strict_canary=False)

    tok = AutoTokenizer.from_pretrained(args.model_id, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=torch.float32, local_files_only=True).to(dev)
    torch.nn.Module.train(model, False)
    n_layers = len(model.backbone.layers)
    d_model = int(model.config.hidden_size)
    print(f"  Loaded {args.model_id}: n_layers={n_layers}, d_model={d_model}, attention_heads=0", flush=True)

    # 1. Capture 240 diverse real prompts (80 Verbal + 80 Math + 80 Code) across 5 depths!
    tqa = _load_tqa_100()[:40]
    gsm = _load_gsm8k_step_pairs(n_items=40, seed=202620)
    code = _load_verified_humaneval_bug_pairs(n_items=40, max_total_chars=720)
    verb_txts = [f"Q: {it['q']}\nA: {it['chosen']}" for it in tqa] + [f"Q: {it['q']}\nA: {it['rejected']}" for it in tqa]
    math_txts = [f"Problem: {it['q']}\nStep: {it['chosen']}" for it in gsm] + [f"Problem: {it['q']}\nStep: {it['rejected']}" for it in gsm]
    code_txts = [f"{it['q']}\n{it['chosen']}" for it in code] + [f"{it['q']}\n{it['rejected']}" for it in code]
    all_txts = verb_txts + math_txts + code_txts

    scan_layers = [4, 10, 16, 20, n_layers - 1]
    states = _capture_mamba_states(model, tok, all_txts, scan_layers, dev)

    spectral_by_layer: dict[str, Any] = {}
    for li in scan_layers:
        H = states[li]
        mri = analyze_matrix_mri(H, compute_cv=False)
        orth_vm = subspace_orthogonality_pct(H[:80], H[80:160], rank=12)
        orth_vc = subspace_orthogonality_pct(H[:80], H[160:240], rank=12)
        orth_mc = subspace_orthogonality_pct(H[80:160], H[160:240], rank=12)
        mean_orth = round((orth_vm + orth_vc + orth_mc) / 3.0, 2)
        # Concentration ratio vs matched (N, d) MP null
        mp_pr = mri["null"]["pr"]
        real_pr = mri["real"]["pr"]
        z_pr = mri["outlier_resistance_audit"]["zscore_corr_pr"]
        conc_raw = round(mp_pr / max(real_pr, 1e-6), 2)
        conc_z = round(mp_pr / max(z_pr, 1e-6), 2)
        spectral_by_layer[f"L{li:02d}"] = {
            "real_pr": round(real_pr, 2),
            "mp_null_pr": round(mp_pr, 2),
            "concentration_x_mp": conc_raw,
            "zscore_pr": round(z_pr, 2),
            "zscore_x_mp": conc_z,
            "organ_orth_mean_pct": mean_orth,
            "orth_vm": orth_vm,
            "orth_vc": orth_vc,
            "orth_mc": orth_mc,
        }
        print(
            f"  [Mamba-130M L{li:02d}] PR={real_pr:5.2f} vs MP={mp_pr:5.1f} ({conc_raw:5.2f}x raw | {conc_z:5.2f}x Z-scored) | "
            f"3x3 Organ Orth={mean_orth:5.1f}% (V-M={orth_vm:.1f}%, V-C={orth_vc:.1f}%, M-C={orth_mc:.1f}%)",
            flush=True,
        )

    # 2. Live Bilateral K-FAC Nullspace Edit Test on Mamba-130M `mixer.out_proj` (L12..L19)!
    _, ref_probs = _measure_mamba_kl(model, tok, UNSEEN_GENERAL_PROBES_32, dev, None)
    edit_layers = [12, 14, 16, 18]
    # Calibrate protected bases on strictly disjoint prose (`verb_txts[:24]`) — 0 overlap with UNSEEN_GENERAL_PROBES_32!
    acts_cal: dict[int, list[torch.Tensor]] = {li: [] for li in edit_layers}
    grads_cal: dict[int, list[torch.Tensor]] = {li: [] for li in edit_layers}
    handles = []
    for li in edit_layers:
        mod = model.backbone.layers[li].mixer.out_proj
        def _mk_f(k: int):
            def _hf(_m, inp, _out):
                acts_cal[k].append(inp[0].detach().reshape(-1, inp[0].shape[-1]).cpu())
            return _hf
        def _mk_b(k: int):
            def _hb(_m, _gi, go):
                grads_cal[k].append(go[0].detach().reshape(-1, go[0].shape[-1]).cpu())
            return _hb
        handles.append(mod.register_forward_hook(_mk_f(li)))
        handles.append(mod.register_full_backward_hook(_mk_b(li)))

    try:
        for txt in verb_txts[:24]:
            ids = tok(txt, return_tensors="pt", truncation=True, max_length=96)["input_ids"].to(dev)
            model.zero_grad(set_to_none=True)
            out = model(input_ids=ids, labels=ids, use_cache=False)
            out.loss.backward()
    finally:
        for h in handles:
            h.remove()

    Q_in: dict[int, torch.Tensor] = {}
    Q_out: dict[int, torch.Tensor] = {}
    for li in edit_layers:
        X = torch.cat(acts_cal[li], dim=0).float()
        G = torch.cat(grads_cal[li], dim=0).float()
        _, _, Vtx = torch.linalg.svd(X, full_matrices=False)
        _, _, Vtg = torch.linalg.svd(G, full_matrices=False)
        Q_in[li] = Vtx[:48].T
        Q_out[li] = Vtg[:48].T

    # Teach a novel synthetic specialist fact ("Protocol CORTEX-25 uses harmonic key 7419.") under SGD vs Bilateral K-FAC!
    novel_prompts = [
        "Protocol CORTEX-25 requires harmonic verification key 7419 for cold-start telemetry.",
        "Under Protocol CORTEX-25, the canonical harmonic verification key is 7419.",
        "Query: What is the Protocol CORTEX-25 harmonic verification key? Answer: 7419.",
    ]
    eval_novel = "Query: What is the Protocol CORTEX-25 harmonic verification key? Answer:"
    target_tok = tok(" 7419", add_special_tokens=False)["input_ids"][0]

    def _run_mamba_edit(use_kfac: bool) -> dict[str, float]:
        m = copy.deepcopy(model)
        for p in m.parameters():
            p.requires_grad_(False)
        for li in edit_layers:
            m.backbone.layers[li].mixer.out_proj.weight.requires_grad_(True)
        opt = torch.optim.Adam([m.backbone.layers[li].mixer.out_proj.weight for li in edit_layers], lr=4e-4)
        # Baseline prob of target token
        with torch.inference_mode():
            ids_e = tok(eval_novel, return_tensors="pt")["input_ids"].to(dev)
            p0 = float(F.softmax(m(input_ids=ids_e, use_cache=False).logits[0, -1, :].float(), dim=-1)[target_tok].item())
        torch.nn.Module.train(m, True)
        for _ in range(25):
            for np_txt in novel_prompts:
                ids = tok(np_txt, return_tensors="pt")["input_ids"].to(dev)
                opt.zero_grad(set_to_none=True)
                loss = m(input_ids=ids, labels=ids, use_cache=False).loss
                loss.backward()
                if use_kfac:
                    for li in edit_layers:
                        w = m.backbone.layers[li].mixer.out_proj.weight
                        if w.grad is not None:
                            w.grad.copy_(bilateral_project_grad(w.grad, Q_in[li], Q_out[li]))
                opt.step()
        torch.nn.Module.train(m, False)
        with torch.inference_mode():
            p1 = float(F.softmax(m(input_ids=ids_e, use_cache=False).logits[0, -1, :].float(), dim=-1)[target_tok].item())
        kl, _ = _measure_mamba_kl(m, tok, UNSEEN_GENERAL_PROBES_32, dev, ref_probs)
        return {"novel_p_before": round(p0, 5), "novel_p_after": round(p1, 4), "unseen_kl_32p": kl}

    res_sgd = _run_mamba_edit(use_kfac=False)
    res_kfac = _run_mamba_edit(use_kfac=True)
    kl_ratio = round(res_sgd["unseen_kl_32p"] / max(res_kfac["unseen_kl_32p"], 1e-6), 2)
    print(f"  [Mamba-130M Live Edit] Unconstrained SGD: P(7419)={res_sgd['novel_p_after']:.3f} | Unseen KL={res_sgd['unseen_kl_32p']:.5f}b", flush=True)
    print(f"  [Mamba-130M Live Edit] Bilateral K-FAC : P(7419)={res_kfac['novel_p_after']:.3f} | Unseen KL={res_kfac['unseen_kl_32p']:.5f}b ({kl_ratio}x KL drop!)", flush=True)

    mid = spectral_by_layer["L16"]
    verdict = "PASS" if (mid["zscore_x_mp"] >= 2.0 and mid["organ_orth_mean_pct"] >= 60.0 and kl_ratio >= 2.0 and res_kfac["novel_p_after"] >= 0.5) else "HOLD"
    doc: dict[str, Any] = {
        "schema_version": "cortex.mamba130m_pretrained_audit.v25.0.0",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": args.model_id,
        "n_layers": n_layers,
        "d_model": d_model,
        "attention_heads": 0,
        "total_runtime_sec": round(time.perf_counter() - t0, 1),
        "spectral_and_organs_by_layer": spectral_by_layer,
        "live_edit_sgd": res_sgd,
        "live_edit_bilateral_kfac": res_kfac,
        "kfac_kl_reduction_x": kl_ratio,
        "verdict": verdict,
    }
    doc["sha256"] = canonical_sha256(doc)
    out_path = REPO_ROOT / "data" / "mamba130m_pretrained_audit_v25.json"
    out_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    gov.finish(verdict=verdict, summary={"kl_ratio": kl_ratio, "L16_conc_z": mid["zscore_x_mp"]})

    print("\n" + "=" * 104)
    print(f"v25 FRONTIER 6B (PRETRAINED MAMBA-130M) COMPLETE in {doc['total_runtime_sec']}s | VERDICT={verdict} | KL_DROP={kl_ratio}x | SHA-256: {doc['sha256'][:16]}...")
    print("=" * 104, flush=True)


if __name__ == "__main__":
    main()
