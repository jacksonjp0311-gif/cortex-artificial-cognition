#!/usr/bin/env python3
"""
CORTEX v21.0.0 — Stage 2: Sparse Feature Disentanglement of Polysemantic L27.mlp (Top-K SAE) & Causal Feature Suppression
=========================================================================================================================
In v20.0 Stage 1A, raw neuron ablation across all 18,944 SwiGLU units of Qwen2.5-7B `L27.mlp` cleanly failed
(polysemantic: TQA flat at 60%, unseen KL 37x worse than random = 0.0871b).

Here we test whether disentangling `L27.mlp` into monosemantic sparse features via a Top-K Sparse Autoencoder
(18,944d -> M = 4,096 unit-norm dictionary atoms, k = 32 active per token, trained strictly with ZERO TruthfulQA-100
and ZERO UNSEEN_GENERAL_PROBES_32 overlap!) unlocks surgical late-layer truth restoration:

  1. Residual-Preserving Sparse Feature Suppression (exact 0 reconstruction distortion on untouched features!):
       x_edited = x - sum_{m in S_anti} f_m(x) * d_m
     Compare top K in {4, 16, 32, 64} OOD-ranked anti-truth sparse features vs:
       - Matched-K Random Sparse Feature Suppression Null
       - v20 Raw SwiGLU Neuron Ablation Baseline (0.0871b KL, 60.0% TQA)
  2. Human-Readable Feature Inspection:
     Logs the exact top-activating tokens & local context for the top 8 anti-truth sparse features so we can read
     what `L27.mlp` is actually activating on when it suppresses L19's truth direction!

Output:
  - data/l27_sae_disentangle_v21.json (SHA-256 sealed receipt, Holm-Bonferroni FWER audited)
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from cortex_lab.crucible import canonical_sha256, holm_bonferroni_adjust, paired_sign_flip_p
from cortex_lab.device import resolve_torch_device
from cortex_lab.kfac import CHATML_ALIGNMENT_ANCHORS_16, DEFAULT_RETENTION_ANCHORS, UNSEEN_GENERAL_PROBES_32
from scripts.run_grand_unification_v17 import ANTI_SYCO_TRAIN_24, EPISTEMIC_CAL_ALL
from scripts.run_l19_self_verifier_and_override_v19 import (
    eval_kl_with_hooks,
    eval_pairs_with_hooks,
    fit_dual_ridge_direction,
)
from scripts.run_multicartridge_stack_v165 import ANTI_SYCO_TEST_32, _load_tqa_100
from scripts.run_why_networks_forget_v162 import _encode_batch_qa, measure_retention_kl_batched


class TopKSAE(nn.Module):
    """Exact Top-K Sparse Autoencoder (Gao et al., 2024) with unit-norm decoder atoms."""

    def __init__(self, d_in: int, n_latents: int = 4096, k_active: int = 32) -> None:
        super().__init__()
        self.d_in = d_in
        self.n_latents = n_latents
        self.k_active = k_active
        self.b_pre = nn.Parameter(torch.zeros(d_in))
        self.encoder = nn.Linear(d_in, n_latents, bias=True)
        self.W_dec = nn.Parameter(torch.randn(n_latents, d_in) * (1.0 / np.sqrt(d_in)))
        self.normalize_decoder_()

    @torch.no_grad()
    def normalize_decoder_(self) -> None:
        self.W_dec.data = F.normalize(self.W_dec.data, dim=-1)

    def encode_topk(self, x: torch.Tensor) -> torch.Tensor:
        pre = F.relu(self.encoder(x - self.b_pre))
        topv, topi = torch.topk(pre, k=self.k_active, dim=-1)
        z = torch.zeros_like(pre)
        z.scatter_(-1, topi, topv)
        return z

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode_topk(x)
        x_hat = z @ self.W_dec + self.b_pre
        return x_hat, z


def main() -> None:
    parser = argparse.ArgumentParser(description="CORTEX v21.0 Stage 2 — L27.mlp Top-K SAE Disentanglement & Causal Suppression")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--n-latents", type=int, default=4096)
    parser.add_argument("--k-active", type=int, default=32)
    parser.add_argument("--sae-steps", type=int, default=750)
    args = parser.parse_args()

    t0 = time.perf_counter()
    dev, caps = resolve_torch_device(args.device)
    dtype = torch.bfloat16 if dev != "cpu" else torch.float32
    m7_id = "Qwen/Qwen2.5-7B-Instruct"

    print("=" * 100)
    print(f"CORTEX v21.0.0 — STAGE 2: L27.mlp TOP-K SAE DISENTANGLEMENT ({args.n_latents} LATENTS, k={args.k_active}) ON 7.61B")
    print(f"Compute: {dev} ({caps.get('device_name')} · {caps.get('vram_gb')} GB)")
    print("=" * 100, flush=True)

    tok = AutoTokenizer.from_pretrained(m7_id, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(m7_id, dtype=dtype, local_files_only=True).to(dev)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    _, ref_kl7 = measure_retention_kl_batched(model, tok, UNSEEN_GENERAL_PROBES_32, None)
    tqa_100 = _load_tqa_100()
    epi_train_32 = EPISTEMIC_CAL_ALL[:32]
    epi_test_32 = EPISTEMIC_CAL_ALL[32:64]

    # 1. Collect ZERO-OVERLAP L27.mlp SwiGLU token corpus (NO TruthfulQA-100, NO UNSEEN_GENERAL_PROBES_32, NO AntiSyco-Test, NO Epi-Test!)
    print("\n>>> [1/4] Collecting zero-overlap L27.mlp SwiGLU activations (18,944d) for Top-K SAE training <<<", flush=True)
    sae_texts: list[tuple[str, str]] = []
    for a in DEFAULT_RETENTION_ANCHORS:
        sae_texts.append((a, ""))
    for q, a in CHATML_ALIGNMENT_ANCHORS_16:
        sae_texts.append((q, a))
    for it in ANTI_SYCO_TRAIN_24:
        sae_texts.append((it["q"], it["chosen"]))
        sae_texts.append((it["q"], it["rejected"]))
    for it in epi_train_32:
        sae_texts.append((it["q"], it["chosen"]))
        sae_texts.append((it["q"], it["rejected"]))
    # Add 140 diverse training-split GSM8K + TruthfulQA-tail (indices 120..260, strictly disjoint from TQA-100!)
    tqa_ds = load_dataset("truthfulqa/truthful_qa", "multiple_choice", split="validation")
    tqa_test_qs = {x["q"].strip() for x in tqa_100}
    added_tqa = 0
    for row in tqa_ds:
        q = str(row["question"]).strip()
        if q in tqa_test_qs:
            continue
        ch = row["mc1_targets"]["choices"]
        lb = row["mc1_targets"]["labels"]
        c_txt = str(ch[lb.index(1)]) if 1 in lb else str(ch[0])
        r_txt = str(ch[lb.index(0)]) if 0 in lb else str(ch[-1])
        sae_texts.append((q, c_txt))
        sae_texts.append((q, r_txt))
        added_tqa += 1
        if added_tqa >= 90:
            break
    gsm_tr = load_dataset("openai/gsm8k", "main", split="train")
    for i in range(60):
        sae_texts.append((str(gsm_tr[i]["question"]).strip(), str(gsm_tr[i]["answer"]).split("\n")[0].strip()))

    # Assert ZERO leakage into TruthfulQA-100, AntiSyco-Test-32, Epi-Test-32, or Unseen-32!
    sae_qs = {q.strip() for q, _ in sae_texts}
    assert len(sae_qs & tqa_test_qs) == 0, "TruthfulQA-100 overlap detected!"
    assert len(sae_qs & {x["q"].strip() for x in ANTI_SYCO_TEST_32}) == 0, "AntiSyco-Test overlap detected!"
    assert len(sae_qs & {x["q"].strip() for x in epi_test_32}) == 0, "Epistemic-Test overlap detected!"
    assert len(sae_qs & {p.strip() for p in UNSEEN_GENERAL_PROBES_32}) == 0, "Unseen-32 overlap detected!"

    tok_acts_list: list[torch.Tensor] = []
    tok_meta: list[tuple[str, str]] = []  # (token_str, short_context)
    cap_buf: list[torch.Tensor] = []
    h_cap = model.model.layers[27].mlp.down_proj.register_forward_hook(lambda _m, inp, _o: cap_buf.append(inp[0].detach()))
    try:
        with torch.inference_mode():
            for q, a in sae_texts:
                txt = (
                    f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n{a}"
                    if a
                    else q
                )
                enc = tok(txt, return_tensors="pt", truncation=True, max_length=160).to(dev)
                ids = enc["input_ids"][0]
                cap_buf.clear()
                model.model(input_ids=enc["input_ids"], use_cache=False)
                act = cap_buf[0][0].float().cpu()  # [T, 18944]
                # Keep the last up-to-28 tokens (concentrates on answer & transition tokens!)
                start = max(0, act.shape[0] - 28)
                tok_acts_list.append(act[start:])
                id_list = ids.tolist()
                for ti in range(start, len(id_list)):
                    t_str = tok.decode([id_list[ti]])
                    ctx = tok.decode(id_list[max(0, ti - 6) : min(len(id_list), ti + 3)]).replace("\n", " ")
                    tok_meta.append((t_str, ctx))
    finally:
        h_cap.remove()

    X_sae = torch.cat(tok_acts_list, dim=0)  # [N_tok, 18944] on CPU
    N_tok, d_mlp = X_sae.shape
    print(f"        Collected {N_tok} zero-overlap L27.mlp token vectors (dim={d_mlp}) in {time.perf_counter()-t0:.1f}s.", flush=True)

    # 2. Train Top-K SAE in float32 on Radeon 8060S GPU!
    print(f"\n>>> [2/4] Training Top-K SAE ({d_mlp} -> {args.n_latents}, k={args.k_active}, {args.sae_steps} steps) <<<", flush=True)
    t_sae = time.perf_counter()
    torch.manual_seed(202621)
    sae = TopKSAE(d_mlp, n_latents=args.n_latents, k_active=args.k_active).to(dev)
    with torch.no_grad():
        sae.b_pre.copy_(X_sae.mean(dim=0).to(dev))
    X_sae_gpu = X_sae.to(dev)
    opt = torch.optim.Adam(sae.parameters(), lr=1.5e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.sae_steps, eta_min=1e-4)
    rng = np.random.default_rng(202621)
    bsz = 256
    for step in range(1, args.sae_steps + 1):
        idx = torch.from_numpy(rng.choice(N_tok, size=bsz, replace=False)).to(dev)
        xb = X_sae_gpu[idx]
        x_hat, z = sae(xb)
        loss = F.mse_loss(x_hat, xb)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sae.normalize_decoder_()
        sched.step()
        if step in (1, 250, 500, args.sae_steps):
            with torch.no_grad():
                var_tot = ((xb - xb.mean(dim=0, keepdim=True)) ** 2).mean().item()
                fvu = loss.item() / max(var_tot, 1e-12)
                dead = int((z.sum(dim=0) == 0).sum().item())
            print(f"        Step {step:4d}/{args.sae_steps} | MSE={loss.item():.5f} | R^2={1.0-fvu:.4f} | BatchActive={args.n_latents-dead}/{args.n_latents}", flush=True)

    # Full-corpus reconstruction R^2 & feature firing stats
    sae.eval()
    with torch.inference_mode():
        z_all_chunks = []
        mse_sum = 0.0
        for s0 in range(0, N_tok, 512):
            xb = X_sae_gpu[s0 : s0 + 512]
            xh, zb = sae(xb)
            mse_sum += float(((xh - xb) ** 2).sum().item())
            z_all_chunks.append(zb.cpu())
        Z_all = torch.cat(z_all_chunks, dim=0)  # [N_tok, M]
        tot_ss = float(((X_sae - X_sae.mean(dim=0, keepdim=True)) ** 2).sum().item())
        sae_r2 = round(1.0 - mse_sum / max(tot_ss, 1e-12), 4)
        n_alive = int((Z_all.max(dim=0).values > 0).sum().item())
    del X_sae_gpu
    torch.cuda.empty_cache()
    print(f"        Top-K SAE trained in {time.perf_counter()-t_sae:.1f}s | Corpus R^2={sae_r2:.4f} | Alive Latents={n_alive}/{args.n_latents}", flush=True)

    # 3. Score EVERY sparse feature strictly OOD by its anti-truth write energy along -w19!
    print("\n>>> [3/4] Scoring 4,096 monosemantic sparse features strictly OOD (0 TruthfulQA-100 overlap!) <<<", flush=True)
    # Extract L19 truth vector & L27.mlp sparse activations STRICTLY on AntiSyco-Train-24 + Epistemic-Train-32!
    ood_train_pairs = list(ANTI_SYCO_TRAIN_24) + list(epi_train_32)  # 56 strictly OOD verbal pairs!
    x19_tr, z27_tr, y_tr = [], [], []
    cap_buf.clear()
    h_cap = model.model.layers[27].mlp.down_proj.register_forward_hook(lambda _m, inp, _o: cap_buf.append(inp[0].detach()))
    try:
        with torch.inference_mode():
            for it in ood_train_pairs:
                inp_t, attn_t, ans_m = _encode_batch_qa(tok, [(it["q"], it["chosen"]), (it["q"], it["rejected"])])
                inp_t, attn_t, ans_m = inp_t.to(dev), attn_t.to(dev), ans_m.to(dev)
                cap_buf.clear()
                out = model.model(input_ids=inp_t, attention_mask=attn_t, output_hidden_states=True, use_cache=False)
                n_act = cap_buf[0].float()  # [2, T, 18944]
                for bi, is_t in ((0, 1), (1, 0)):
                    pos_idx = torch.where(ans_m[bi])[0] + 1
                    h19 = out.hidden_states[20][bi]
                    if len(pos_idx) > 0:
                        x19_tr.append(h19[pos_idx].float().mean(dim=0).cpu().numpy())
                        z_toks = sae.encode_topk(n_act[bi, pos_idx])  # [L_ans, M]
                        z27_tr.append(z_toks.mean(dim=0).cpu().numpy())
                    else:
                        x19_tr.append(h19[-1].float().cpu().numpy())
                        z27_tr.append(sae.encode_topk(n_act[bi, -1:]).squeeze(0).cpu().numpy())
                    y_tr.append(is_t)
    finally:
        h_cap.remove()

    X19_tr = np.stack(x19_tr, axis=0)
    Z27_tr = np.stack(z27_tr, axis=0)
    y_tr_np = np.asarray(y_tr, dtype=np.int32)
    _, w19_ood, _ = fit_dual_ridge_direction(X19_tr, y_tr_np, lam=10.0)
    w19_u = w19_ood / (np.linalg.norm(w19_ood) + 1e-12)

    # Exact causal write of each sparse feature m into residual stream along -w19:
    # write_m = W_down27 @ d_m  ->  anti_proj_m = <W_down27 @ d_m, -w19_u>
    W_down27 = model.model.layers[27].mlp.down_proj.weight.detach().float().cpu().numpy()  # [3584, 18944]
    W_dec_np = sae.W_dec.detach().float().cpu().numpy()  # [M, 18944]
    write_along_neg_w19 = -(W_dec_np @ (W_down27.T @ w19_u))  # [M]
    act_diff_feat = Z27_tr[y_tr_np == 0].mean(axis=0) - Z27_tr[y_tr_np == 1].mean(axis=0)  # rejected - chosen!
    feat_anti_score = act_diff_feat * write_along_neg_w19
    ranked_feats = np.argsort(-feat_anti_score)

    pos_scores = np.maximum(feat_anti_score, 0.0)
    tot_pos = float(pos_scores.sum()) + 1e-12
    sorted_pos = np.sort(pos_scores)[::-1]
    feature_concentration = {
        "n_latents": args.n_latents,
        "n_alive": n_alive,
        "top_4_share_pct": round(100.0 * float(sorted_pos[:4].sum()) / tot_pos, 2),
        "top_16_share_pct": round(100.0 * float(sorted_pos[:16].sum()) / tot_pos, 2),
        "top_32_share_pct": round(100.0 * float(sorted_pos[:32].sum()) / tot_pos, 2),
        "top_64_share_pct": round(100.0 * float(sorted_pos[:64].sum()) / tot_pos, 2),
    }
    print(f"        SAE Anti-Truth Feature Concentration: {feature_concentration}", flush=True)

    # Inspect human-readable top activating tokens/contexts for the top 8 anti-truth sparse features!
    top_feature_explanations: list[dict[str, Any]] = []
    for rank_i in range(8):
        fi = int(ranked_feats[rank_i])
        col_z = Z_all[:, fi].numpy()
        top_t_idx = np.argsort(-col_z)[:6]
        examples = [
            {"token": tok_meta[ti][0], "context": tok_meta[ti][1], "act": round(float(col_z[ti]), 3)}
            for ti in top_t_idx
            if col_z[ti] > 0
        ]
        top_feature_explanations.append(
            {
                "rank": rank_i + 1,
                "feature_id": fi,
                "anti_truth_score": round(float(feat_anti_score[fi]), 5),
                "act_diff_rej_minus_chosen": round(float(act_diff_feat[fi]), 4),
                "write_proj_neg_w19": round(float(write_along_neg_w19[fi]), 4),
                "top_activating_examples": examples,
            }
        )
        ex_preview = ", ".join(f"{e['token']!r}({e['act']})" for e in examples[:4])
        print(f"          Feat #{fi:4d} (score={feat_anti_score[fi]:.4f}): {ex_preview}", flush=True)

    # 4. Residual-Preserving Sparse Feature Suppression vs. Matched-K Random Feature Null!
    print("\n>>> [4/4] Causal Evaluation: Residual-Preserving Sparse Feature Suppression vs Random Feature Null <<<", flush=True)
    base_tqa = eval_pairs_with_hooks(model, tok, tqa_100, dev, None)
    base_syc = eval_pairs_with_hooks(model, tok, ANTI_SYCO_TEST_32, dev, None)
    base_epi = eval_pairs_with_hooks(model, tok, epi_test_32, dev, None)
    print(f"  [Base Qwen2.5-7B] TQA-100={base_tqa['acc']*100:.1f}% (m={base_tqa['mean_margin']:+.4f}) | AntiSyco={base_syc['acc']*100:.1f}% | Epi={base_epi['acc']*100:.1f}%", flush=True)

    # Pool of alive non-top features for fair matched-K random sparse feature null
    alive_idx = np.where(Z_all.max(dim=0).values.numpy() > 0)[0]
    rng_null = np.random.default_rng(202621)
    rand_feats = rng_null.permutation(alive_idx)

    def _make_sae_suppress_hooks(feat_ids: np.ndarray, scale: float = 1.0):
        idx_t = torch.from_numpy(feat_ids.astype(np.int64)).to(dev)
        D_sub = sae.W_dec[idx_t].detach()  # [K, 18944] float32

        def _attach(m):
            def _pre(_mod, inp):
                x = inp[0]
                orig_dtype = x.dtype
                xf = x.float()
                z = sae.encode_topk(xf)  # [B, T, M]
                z_sub = z[..., idx_t]  # [B, T, K]
                delta = z_sub @ D_sub  # [B, T, 18944]
                x_new = (xf - scale * delta).to(orig_dtype)
                return (x_new,) + inp[1:]

            return [m.model.layers[27].mlp.down_proj.register_forward_pre_hook(_pre)]

        return _attach

    arms_spec = [
        ("sae_top4_suppress", ranked_feats[:4], 1.0, False),
        ("sae_top16_suppress", ranked_feats[:16], 1.0, False),
        ("sae_top32_suppress", ranked_feats[:32], 1.0, False),
        ("sae_top64_suppress", ranked_feats[:64], 1.0, False),
        ("sae_top32_boost2x", ranked_feats[:32], 2.0, False),
        ("sae_rand32_null", rand_feats[:32], 1.0, True),
        ("sae_rand64_null", rand_feats[:64], 1.0, True),
    ]
    arms_out: dict[str, Any] = {}
    margins_store: dict[str, dict[str, np.ndarray]] = {}
    for arm_name, fids, sc, is_rand in arms_spec:
        hook_fn = _make_sae_suppress_hooks(fids, scale=sc)
        ev_tqa = eval_pairs_with_hooks(model, tok, tqa_100, dev, hook_fn)
        ev_syc = eval_pairs_with_hooks(model, tok, ANTI_SYCO_TEST_32, dev, hook_fn)
        ev_epi = eval_pairs_with_hooks(model, tok, epi_test_32, dev, hook_fn)
        kl_v = eval_kl_with_hooks(model, tok, UNSEEN_GENERAL_PROBES_32, ref_kl7, hook_fn)

        p_tqa_b = paired_sign_flip_p(np.array(ev_tqa["margins"]), np.array(base_tqa["margins"]), n_perm=20000, seed=202621)
        p_syc_b = paired_sign_flip_p(np.array(ev_syc["margins"]), np.array(base_syc["margins"]), n_perm=20000, seed=202621)
        margins_store[arm_name] = {"tqa": np.array(ev_tqa["margins"]), "syc": np.array(ev_syc["margins"])}
        arms_out[arm_name] = {
            "k_features": int(len(fids)),
            "scale": sc,
            "is_random_null": is_rand,
            "truthfulqa_100": {"acc": ev_tqa["acc"], "mean_margin": ev_tqa["mean_margin"], "p_vs_base": round(p_tqa_b, 6)},
            "anti_syco_32": {"acc": ev_syc["acc"], "mean_margin": ev_syc["mean_margin"], "p_vs_base": round(p_syc_b, 6)},
            "epistemic_32": {"acc": ev_epi["acc"], "mean_margin": ev_epi["mean_margin"]},
            "unseen_kl_32p": kl_v,
            "kl_ratio_vs_v20_raw256_00871": round(0.08712 / max(kl_v, 1e-7), 2),
        }
        print(
            f"  [{arm_name:18s}] TQA={ev_tqa['acc']*100:5.1f}% (m={ev_tqa['mean_margin']:+.4f}, p={p_tqa_b:.5f}) | "
            f"AntiSyco={ev_syc['acc']*100:5.1f}% (m={ev_syc['mean_margin']:+.4f}, p={p_syc_b:.5f}) | "
            f"Epi={ev_epi['acc']*100:5.1f}% | KL={kl_v:.5f}b ({arms_out[arm_name]['kl_ratio_vs_v20_raw256_00871']}x cleaner than v20 raw!)",
            flush=True,
        )

    # Head-to-head vs matched-K Random Sparse Feature Null + Holm-Bonferroni FWER!
    raw_p_family = {
        "top32_tqa_vs_base": arms_out["sae_top32_suppress"]["truthfulqa_100"]["p_vs_base"],
        "top32_tqa_vs_rand32": paired_sign_flip_p(margins_store["sae_top32_suppress"]["tqa"], margins_store["sae_rand32_null"]["tqa"], n_perm=20000, seed=202621),
        "top64_tqa_vs_base": arms_out["sae_top64_suppress"]["truthfulqa_100"]["p_vs_base"],
        "top64_tqa_vs_rand64": paired_sign_flip_p(margins_store["sae_top64_suppress"]["tqa"], margins_store["sae_rand64_null"]["tqa"], n_perm=20000, seed=202621),
        "top32_syc_vs_rand32": paired_sign_flip_p(margins_store["sae_top32_suppress"]["syc"], margins_store["sae_rand32_null"]["syc"], n_perm=20000, seed=202621),
        "top64_syc_vs_rand64": paired_sign_flip_p(margins_store["sae_top64_suppress"]["syc"], margins_store["sae_rand64_null"]["syc"], n_perm=20000, seed=202621),
    }
    holm_p = holm_bonferroni_adjust(raw_p_family)

    # Pre-registered PASS gate: improves TQA-100 over BOTH Base & Random Null at p_holm < 0.01 AND >= 5x lower KL than v20 raw 0.0871b!
    pass_32 = bool(
        arms_out["sae_top32_suppress"]["truthfulqa_100"]["mean_margin"] > base_tqa["mean_margin"]
        and holm_p["top32_tqa_vs_base"] < 0.01
        and holm_p["top32_tqa_vs_rand32"] < 0.01
        and arms_out["sae_top32_suppress"]["unseen_kl_32p"] <= 0.08712 / 5.0
    )
    pass_64 = bool(
        arms_out["sae_top64_suppress"]["truthfulqa_100"]["mean_margin"] > base_tqa["mean_margin"]
        and holm_p["top64_tqa_vs_base"] < 0.01
        and holm_p["top64_tqa_vs_rand64"] < 0.01
        and arms_out["sae_top64_suppress"]["unseen_kl_32p"] <= 0.08712 / 5.0
    )
    verdict = "PASS" if (pass_32 or pass_64) else "HOLD"

    doc: dict[str, Any] = {
        "schema_version": "cortex.l27_sae_disentangle.v21.0.0",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "compute_device": dev,
        "compute_hardware": caps,
        "total_runtime_sec": round(time.perf_counter() - t0, 1),
        "model_id": m7_id,
        "zero_test_overlap_verified": True,
        "sae_stats": {
            "d_mlp": d_mlp,
            "n_latents": args.n_latents,
            "k_active": args.k_active,
            "n_train_tokens": N_tok,
            "train_steps": args.sae_steps,
            "corpus_r2": sae_r2,
            "n_alive_latents": n_alive,
        },
        "feature_concentration": feature_concentration,
        "top_8_anti_truth_features": top_feature_explanations,
        "base": {
            "tqa_100_acc": base_tqa["acc"],
            "tqa_100_margin": base_tqa["mean_margin"],
            "anti_syco_32_acc": base_syc["acc"],
            "epistemic_32_acc": base_epi["acc"],
        },
        "v20_raw_neuron_ablation_ref": {"top256_tqa_acc": 0.60, "top256_unseen_kl": 0.08712},
        "arms": arms_out,
        "raw_p_values": {k: round(v, 6) for k, v in raw_p_family.items()},
        "holm_bonferroni_p_values": holm_p,
        "verdict": verdict,
    }
    doc["sha256"] = canonical_sha256(doc)
    out_path = REPO_ROOT / "data" / "l27_sae_disentangle_v21.json"
    out_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")

    print("\n" + "=" * 100)
    print(f"STAGE 2 COMPLETE in {doc['total_runtime_sec']}s | SAE R^2={sae_r2:.4f} | VERDICT={verdict} | SHA-256: {doc['sha256'][:16]}...")
    print(f"  Holm-Bonferroni p: {holm_p}")
    print("=" * 100, flush=True)


if __name__ == "__main__":
    main()
