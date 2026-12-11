#!/usr/bin/env python3
"""
CORTEX v16.2 — Flagship Validation Suite for "Why Networks Forget"
==================================================================
Runs a strictly controlled, multi-seed (3 seeds), cross-architecture (Qwen2 + Llama)
5-Task Sequential Continual Learning benchmark comparing SIX canonical & proposed methods:

  1. Standard Sequential LoRA (Unprojected)
  2. EWC (Diagonal Empirical Fisher Regularization; Kirkpatrick et al., PNAS 2017)
  3. O-LoRA (Task-Orthogonal Subspace LoRA; Wang et al., EMNLP 2023)
  4. Recursive Input-Only AlphaEdit (SVD-compressed A_perp _|_ U_in)
  5. Recursive Bilateral K-FAC (Activation-SVD A_perp _|_ U_in & V_out^T B_perp = 0)
  6. Unified Dual-Lock Bilateral K-FAC (CORTEX Two-Axis Lock:
       A_t _|_ orth([U_in^gen, A_1^T..A_{t-1}^T]) AND
       B_t _|_ orth([V_out^gen, B_1..B_{t-1}]))

Models Tested (Two Independent Model Families & Tokenizers):
  - Qwen/Qwen2.5-1.5B-Instruct          (Qwen2 arch, 28L, d=1536, Qwen2 BPE; L12-L16)
  - HuggingFaceTB/SmolLM2-1.7B-Instruct (Llama arch, 24L, d=2048, GPT-2 BPE; L10-L14)

Every metric is evaluated across 3 independent random seeds [202616, 202642, 202699]
with bit-for-bit exact answer-sliced lm_head computation, zero train/test overlap,
and SHA-256 sealing:
  - Axis 1 (Pretrained Memory): General-knowledge forgetting KL (bits) on 16 probes
  - Axis 2 (Inter-Task Memory): Backward Task 1..4 amnesia (mean NLL increase) & Task 1 NLL
  - Plasticity: Combined 5-task unseen NLL drop & relative plasticity (%)
  - Mechanistic collision diagnostics: overlap of Delta_W with general (U_in^gen, V_out^gen)

Output:
  - data/why_networks_forget_v162.json (SHA-256 sealed receipt)
"""

from __future__ import annotations

import copy
import gc
import json
import math
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from cortex_lab.crucible import canonical_sha256
from cortex_lab.kfac import (
    DEFAULT_RETENTION_ANCHORS,
    _format_qa_pair,
    _get_target_modules,
    compute_bilateral_subspaces,
    merge_recursive_subspaces,
)
from scripts.run_continual_chain_v16 import TASKS

SEEDS = [202616, 202642, 202699]
PROJ_NAMES = ("q_proj", "v_proj", "gate_proj", "down_proj")
EWC_LAMBDA = 5000.0
DECAY_PREV = 0.88


def _encode_batch_qa(
    tokenizer,
    pairs: list[tuple[str, str]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build exact right-padded batch + binary answer-token mask (equivalent to single-example CE)."""
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    encoded = [_format_qa_pair(tokenizer, q, a) for q, a in pairs]
    max_len = max(len(f_ids) for f_ids, _ in encoded)
    bsz = len(encoded)

    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    attn_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    ans_mask = torch.zeros((bsz, max_len - 1), dtype=torch.bool)

    for bi, (f_ids, plen) in enumerate(encoded):
        seq_len = len(f_ids)
        input_ids[bi, :seq_len] = torch.tensor(f_ids, dtype=torch.long)
        attn_mask[bi, :seq_len] = 1
        st = max(0, plen - 1)
        en = max(st, seq_len - 1)
        if en > st:
            ans_mask[bi, st:en] = True
    return input_ids, attn_mask, ans_mask


def _exact_sliced_answer_ce(
    model,
    input_ids: torch.Tensor,
    attn_mask: torch.Tensor,
    ans_mask: torch.Tensor,
) -> torch.Tensor:
    """
    Bit-for-bit exact per-example mean CE over answer tokens, applying `lm_head`
    STRICTLY to the active answer positions (10x+ faster on large-vocab models like Qwen2!).
    """
    hidden = model.model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).last_hidden_state
    h_shift = hidden[:, :-1, :]  # [B, T-1, d]
    targets = input_ids[:, 1:]   # [B, T-1]

    # Gather ONLY answer token hidden states & target IDs
    active_h = h_shift[ans_mask]        # [N_ans, d]
    active_t = targets[ans_mask]        # [N_ans]
    active_logits = model.lm_head(active_h).float()
    active_loss = F.cross_entropy(active_logits, active_t, reduction="none")  # [N_ans]

    # Exact per-example mean (identical to looping over examples and averaging!)
    counts = ans_mask.sum(dim=1)  # [B]
    bsz = input_ids.shape[0]
    per_ex_losses = []
    offset = 0
    for bi in range(bsz):
        c = int(counts[bi].item())
        if c > 0:
            per_ex_losses.append(active_loss[offset : offset + c].mean())
            offset += c
    return torch.stack(per_ex_losses).mean()


def eval_qa_nll_batched(model, tokenizer, pairs: list[tuple[str, str]]) -> float:
    """Exact per-example mean answer-span NLL (nats/token), answer-sliced & batched."""
    dev = next(model.parameters()).device
    input_ids, attn_mask, ans_mask = _encode_batch_qa(tokenizer, pairs)
    with torch.inference_mode():
        loss = _exact_sliced_answer_ce(model, input_ids.to(dev), attn_mask.to(dev), ans_mask.to(dev))
    return float(loss.item())


def measure_retention_kl_batched(
    model,
    tokenizer,
    probe_texts: list[str],
    ref_probs: torch.Tensor | None = None,
    max_length: int = 64,
) -> tuple[float, torch.Tensor]:
    """Exact next-token KL divergence (bits) across `probe_texts`, last-token sliced."""
    dev = next(model.parameters()).device
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    seqs = [tokenizer.encode(txt, truncation=True, max_length=max_length) for txt in probe_texts]
    max_len = max(len(s) for s in seqs)
    bsz = len(seqs)

    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=dev)
    attn_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=dev)
    last_idx = torch.zeros(bsz, dtype=torch.long, device=dev)
    for bi, s in enumerate(seqs):
        input_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        attn_mask[bi, : len(s)] = 1
        last_idx[bi] = len(s) - 1

    with torch.inference_mode():
        hidden = model.model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).last_hidden_state
        row_idx = torch.arange(bsz, device=dev)
        last_h = hidden[row_idx, last_idx, :]  # [B, d]
        last_logits = model.lm_head(last_h).float().cpu()
        p_cur = F.softmax(last_logits, dim=-1).clamp_min(1e-12)
        if ref_probs is None:
            return 0.0, p_cur
        kl = (ref_probs * (torch.log2(ref_probs) - torch.log2(p_cur))).sum(dim=-1).clamp_min(0.0)
        return float(kl.mean().item()), p_cur


def compute_empirical_diagonal_fisher(
    model,
    tokenizer,
    layer_indices: list[int],
    *,
    anchor_texts: list[str] | None = None,
    qa_pairs: list[tuple[str, str]] | None = None,
    max_length: int = 64,
) -> dict[str, torch.Tensor]:
    """
    Exact per-example empirical diagonal Fisher information:
        F_ij = (1/N) * sum_n (dL_n / dW_ij)^2
    computed strictly on the target Linear modules.
    """
    dev = next(model.parameters()).device
    targets = _get_target_modules(model, layer_indices, list(PROJ_NAMES))
    for p in model.parameters():
        p.requires_grad_(False)
    for mod in targets.values():
        mod.weight.requires_grad_(True)

    fisher = {name: torch.zeros_like(mod.weight, dtype=torch.float32, device="cpu") for name, mod in targets.items()}
    n_count = 0

    try:
        if anchor_texts is not None:
            for txt in anchor_texts:
                ids = tokenizer(txt, return_tensors="pt", truncation=True, max_length=max_length)["input_ids"].to(dev)
                if ids.shape[1] < 3:
                    continue
                model.zero_grad(set_to_none=True)
                logits = model(input_ids=ids, use_cache=False).logits[:, :-1, :].float()
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), ids[:, 1:].reshape(-1))
                loss.backward()
                for name, mod in targets.items():
                    if mod.weight.grad is not None:
                        fisher[name].add_(mod.weight.grad.detach().float().cpu().square())
                n_count += 1
        elif qa_pairs is not None:
            for q, a in qa_pairs:
                f_ids, plen = _format_qa_pair(tokenizer, q, a)
                if len(f_ids) <= plen:
                    continue
                ids = torch.tensor([f_ids], dtype=torch.long, device=dev)
                model.zero_grad(set_to_none=True)
                hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state[0, :-1, :]
                st = max(0, plen - 1)
                logits = model.lm_head(hidden[st:]).float()
                loss = F.cross_entropy(logits, ids[0, 1:][st:])
                loss.backward()
                for name, mod in targets.items():
                    if mod.weight.grad is not None:
                        fisher[name].add_(mod.weight.grad.detach().float().cpu().square())
                n_count += 1
    finally:
        for mod in targets.values():
            mod.weight.requires_grad_(False)
        model.zero_grad(set_to_none=True)

    denom = float(max(n_count, 1))
    for name in fisher:
        fisher[name].div_(denom)
    return fisher


def _qr_append_orthonormal(
    prev_Q: dict[str, torch.Tensor] | None,
    new_cols_dict: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Exact orthonormal QR merge of [prev_Q, new_cols] per module."""
    out: dict[str, torch.Tensor] = {}
    for name, cols in new_cols_dict.items():
        M = cols if (prev_Q is None or name not in prev_Q) else torch.cat([prev_Q[name], cols], dim=1)
        Q, _ = torch.linalg.qr(M, mode="reduced")
        out[name] = Q.contiguous()
    return out


def train_continual_skill_batched(
    model,
    tokenizer,
    train_pairs: list[tuple[str, str]],
    *,
    test_pairs: list[tuple[str, str]],
    mode: str,  # unprojected | ewc | olora | input_only | bilateral | bilateral_dual_lock
    layer_indices: list[int],
    subspaces: dict[str, dict[str, Any]] | None = None,
    init_general_subspaces: dict[str, dict[str, Any]] | None = None,
    ewc_fisher: dict[str, torch.Tensor] | None = None,
    olora_basis: dict[str, torch.Tensor] | None = None,
    dual_lock_u: dict[str, torch.Tensor] | None = None,
    dual_lock_v: dict[str, torch.Tensor] | None = None,
    rank: int = 8,
    alpha: float = 16.0,
    steps: int = 10,
    lr: float = 6e-4,
    ewc_lambda: float = EWC_LAMBDA,
    seed: int = 202616,
) -> dict[str, Any]:
    """Train one continual-learning task under the specified baseline/method and fold into model."""
    dev = next(model.parameters()).device
    targets = _get_target_modules(model, layer_indices, list(PROJ_NAMES))

    torch.manual_seed(seed)
    scale = float(alpha) / float(rank)
    adapters: dict[str, tuple[nn.Parameter, nn.Parameter]] = {}
    opt_params: list[nn.Parameter] = []
    handles = []

    for name, mod in targets.items():
        d_out, d_in = mod.weight.shape
        A = nn.Parameter(torch.randn(rank, d_in, dtype=torch.float32, device=dev) * (0.02 / math.sqrt(d_in)))
        B = nn.Parameter(torch.zeros(d_out, rank, dtype=torch.float32, device=dev))
        adapters[name] = (A, B)
        opt_params.extend([A, B])

    # Pre-move projection bases
    dev_sub: dict[str, tuple[torch.Tensor | None, torch.Tensor | None]] = {}
    for name in targets:
        U_in, V_out = None, None
        if mode in ("input_only", "bilateral") and subspaces and name in subspaces:
            U_in = subspaces[name]["U_in"].to(dev)
            if mode == "bilateral":
                V_out = subspaces[name]["V_out"].to(dev)
        elif mode == "olora" and olora_basis and name in olora_basis:
            U_in = olora_basis[name].to(dev)
        elif mode == "bilateral_dual_lock":
            U_in = dual_lock_u[name].to(dev) if (dual_lock_u and name in dual_lock_u) else None
            V_out = dual_lock_v[name].to(dev) if (dual_lock_v and name in dual_lock_v) else None
        dev_sub[name] = (U_in, V_out)

    def _project_all() -> None:
        with torch.no_grad():
            for name, (A, B) in adapters.items():
                U_in, V_out = dev_sub[name]
                if U_in is not None:
                    A.sub_((A @ U_in) @ U_in.T)
                if V_out is not None:
                    B.sub_(V_out @ (V_out.T @ B))

    _project_all()

    def _make_lora_hook(name: str):
        A, B = adapters[name]

        def _hk(_mod, inp, out):
            x = inp[0].float()
            delta = ((x @ A.T) @ B.T) * scale
            return out + delta.to(out.dtype)

        return _hk

    for p in model.parameters():
        p.requires_grad_(False)
    for name, mod in targets.items():
        handles.append(mod.register_forward_hook(_make_lora_hook(name)))

    input_ids, attn_mask, ans_mask = _encode_batch_qa(tokenizer, train_pairs)
    input_ids = input_ids.to(dev)
    attn_mask = attn_mask.to(dev)
    ans_mask = ans_mask.to(dev)

    opt = torch.optim.AdamW(opt_params, lr=lr, weight_decay=0.01)
    ewc_penalties: list[float] = []

    try:
        for _step_i in range(steps):
            opt.zero_grad()
            ce_loss = _exact_sliced_answer_ce(model, input_ids, attn_mask, ans_mask)

            total_loss = ce_loss
            if mode == "ewc" and ewc_fisher is not None:
                pen = torch.tensor(0.0, device=dev)
                for name, (A, B) in adapters.items():
                    dW = (B @ A) * scale
                    F_m = ewc_fisher[name].to(dev)
                    pen = pen + (F_m * dW.square()).sum()
                ewc_term = 0.5 * ewc_lambda * pen
                ewc_penalties.append(float(ewc_term.item()))
                total_loss = ce_loss + ewc_term

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(opt_params, 1.0)
            opt.step()
            _project_all()
    finally:
        for h in handles:
            h.remove()

    # Diagnostics BEFORE folding: active nullspace leak + mechanistic collision with general (U_in, V_out)
    max_in_leak = 0.0
    max_out_leak = 0.0
    gen_in_collisions: list[float] = []
    gen_out_collisions: list[float] = []
    learned_A_T_cpu: dict[str, torch.Tensor] = {}
    learned_B_cpu: dict[str, torch.Tensor] = {}

    with torch.no_grad():
        for name, (A, B) in adapters.items():
            U_in, V_out = dev_sub[name]
            if U_in is not None:
                max_in_leak = max(max_in_leak, float((A @ U_in).norm().item() / max(A.norm().item(), 1e-8)))
            if V_out is not None:
                max_out_leak = max(max_out_leak, float((V_out.T @ B).norm().item() / max(B.norm().item(), 1e-8)))

            if init_general_subspaces and name in init_general_subspaces:
                gU = init_general_subspaces[name]["U_in"].to(dev)
                gV = init_general_subspaces[name]["V_out"].to(dev)
                a_norm = max(A.norm().item(), 1e-8)
                b_norm = max(B.norm().item(), 1e-8)
                gen_in_collisions.append(float((A @ gU).norm().item() / a_norm))
                gen_out_collisions.append(float((gV.T @ B).norm().item() / b_norm))

            learned_A_T_cpu[name] = A.detach().float().cpu().T.contiguous()  # [d_in, rank]
            learned_B_cpu[name] = B.detach().float().cpu().contiguous()      # [d_out, rank]
            dW = (B @ A) * scale
            mod = targets[name]
            mod.weight.data.add_(dW.to(mod.weight.dtype))

    post_nll = eval_qa_nll_batched(model, tokenizer, test_pairs)
    return {
        "post_nll": round(post_nll, 4),
        "max_in_leak": float(f"{max_in_leak:.2e}"),
        "max_out_leak": float(f"{max_out_leak:.2e}"),
        "mean_general_u_in_collision": round(sum(gen_in_collisions) / max(len(gen_in_collisions), 1), 5),
        "mean_general_v_out_collision": round(sum(gen_out_collisions) / max(len(gen_out_collisions), 1), 5),
        "mean_ewc_penalty": round(sum(ewc_penalties) / max(len(ewc_penalties), 1), 5) if ewc_penalties else 0.0,
        "learned_A_T_cpu": learned_A_T_cpu,
        "learned_B_cpu": learned_B_cpu,
    }


def run_single_seed_arm(
    mode: str,
    seed: int,
    base_state: dict[str, torch.Tensor],
    model,
    tokenizer,
    ref_probs: torch.Tensor,
    init_subspaces: dict[str, dict[str, Any]],
    init_fisher: dict[str, torch.Tensor],
    base_task_nlls: dict[str, float],
    layer_indices: list[int],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    model.load_state_dict(base_state, strict=True)

    cur_subspaces = copy.deepcopy(init_subspaces) if mode in ("input_only", "bilateral") else None
    cur_fisher = {k: v.clone() for k, v in init_fisher.items()} if mode == "ewc" else None
    cur_olora: dict[str, torch.Tensor] | None = None
    cur_dual_u = {k: v["U_in"].clone() for k, v in init_subspaces.items()} if mode == "bilateral_dual_lock" else None
    cur_dual_v = {k: v["V_out"].clone() for k, v in init_subspaces.items()} if mode == "bilateral_dual_lock" else None

    peak_nlls: dict[str, float] = {}
    steps_log: list[dict[str, Any]] = []
    u_cols: list[float] = []
    v_cols: list[float] = []
    ewc_pens: list[float] = []

    for ti, task in enumerate(TASKS):
        res = train_continual_skill_batched(
            model,
            tokenizer,
            task["train"],
            test_pairs=task["test"],
            mode=mode,
            layer_indices=layer_indices,
            subspaces=cur_subspaces,
            init_general_subspaces=init_subspaces,
            ewc_fisher=cur_fisher,
            olora_basis=cur_olora,
            dual_lock_u=cur_dual_u,
            dual_lock_v=cur_dual_v,
            rank=8,
            alpha=16.0,
            steps=10,
            lr=6e-4,
            ewc_lambda=EWC_LAMBDA,
            seed=seed + ti,
        )
        peak_nlls[task["id"]] = res["post_nll"]
        u_cols.append(res["mean_general_u_in_collision"])
        v_cols.append(res["mean_general_v_out_collision"])
        if mode == "ewc":
            ewc_pens.append(res["mean_ewc_penalty"])

        gen_kl, _ = measure_retention_kl_batched(model, tokenizer, DEFAULT_RETENTION_ANCHORS, ref_probs=ref_probs)
        seen_nlls = {TASKS[j]["id"]: round(eval_qa_nll_batched(model, tokenizer, TASKS[j]["test"]), 4) for j in range(ti + 1)}
        prior_forgetting = [max(0.0, seen_nlls[TASKS[j]["id"]] - peak_nlls[TASKS[j]["id"]]) for j in range(ti)]
        mean_bwt = round(sum(prior_forgetting) / len(prior_forgetting), 4) if prior_forgetting else 0.0

        # Recursive memory protection update before next task
        if ti < len(TASKS) - 1:
            if mode in ("input_only", "bilateral"):
                task_anchors = [f"{q} {a}" for q, a in task["train"]]
                new_sub = compute_bilateral_subspaces(
                    model,
                    tokenizer,
                    task_anchors,
                    layer_indices,
                    proj_names=list(PROJ_NAMES),
                    k_in=16,
                    k_out=16,
                )
                cur_subspaces = merge_recursive_subspaces(
                    cur_subspaces, new_sub, k_in_max=64, k_out_max=64, decay_prev=DECAY_PREV
                )
            elif mode == "ewc" and cur_fisher is not None:
                task_fisher = compute_empirical_diagonal_fisher(
                    model, tokenizer, layer_indices, qa_pairs=task["train"]
                )
                for name in cur_fisher:
                    cur_fisher[name].mul_(DECAY_PREV).add_(task_fisher[name])
            elif mode == "olora":
                cur_olora = _qr_append_orthonormal(cur_olora, res["learned_A_T_cpu"])
            elif mode == "bilateral_dual_lock":
                # Zero-backward-pass Exact Two-Axis Lock:
                # Axis 1 (U_in^gen, V_out^gen) stays permanently intact at full weight +
                # Axis 2 appends exact learned (A_t^T, B_t) subspaces via reduced QR!
                cur_dual_u = _qr_append_orthonormal(cur_dual_u, res["learned_A_T_cpu"])
                cur_dual_v = _qr_append_orthonormal(cur_dual_v, res["learned_B_cpu"])

        steps_log.append(
            {
                "task_index": ti + 1,
                "task_id": task["id"],
                "post_nll": res["post_nll"],
                "general_kl_bits": round(gen_kl, 5),
                "mean_prior_forgetting_nll": mean_bwt,
                "seen_task_nlls": seen_nlls,
                "max_in_leak": res["max_in_leak"],
                "max_out_leak": res["max_out_leak"],
                "general_u_in_collision": res["mean_general_u_in_collision"],
                "general_v_out_collision": res["mean_general_v_out_collision"],
            }
        )

    final_row = steps_log[-1]
    mean_final_5task_nll = round(sum(final_row["seen_task_nlls"].values()) / len(TASKS), 4)
    mean_base_nll = round(sum(base_task_nlls.values()) / len(TASKS), 4)
    mean_5task_drop = round(mean_base_nll - mean_final_5task_nll, 4)
    elapsed = round(time.perf_counter() - t0, 1)

    print(
        f"  [seed={seed} {mode:19s}] GenKL={final_row['general_kl_bits']:.5f}b | "
        f"PriorForget={final_row['mean_prior_forgetting_nll']:.3f} | T1={final_row['seen_task_nlls']['T1_orbital_codex']:.2f} | "
        f"5T_Drop={mean_5task_drop:.3f} | U_col={sum(u_cols)/len(u_cols):.3f} | V_col={sum(v_cols)/len(v_cols):.3f} ({elapsed}s)",
        flush=True,
    )

    return {
        "seed": seed,
        "mode": mode,
        "elapsed_sec": elapsed,
        "final_general_kl_bits": final_row["general_kl_bits"],
        "final_mean_prior_forgetting_nll": final_row["mean_prior_forgetting_nll"],
        "final_t1_nll": final_row["seen_task_nlls"]["T1_orbital_codex"],
        "final_mean_5task_nll": mean_final_5task_nll,
        "mean_5task_nll_drop": mean_5task_drop,
        "mean_general_u_in_collision": round(sum(u_cols) / len(u_cols), 5),
        "mean_general_v_out_collision": round(sum(v_cols) / len(v_cols), 5),
        "mean_ewc_penalty": round(sum(ewc_pens) / len(ewc_pens), 5) if ewc_pens else 0.0,
        "steps": steps_log,
    }


def _agg_stats(vals: list[float], ndigits: int = 5) -> dict[str, float]:
    m = statistics.mean(vals)
    s = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return {"mean": round(m, ndigits), "std": round(s, ndigits), "min": round(min(vals), ndigits), "max": round(max(vals), ndigits)}


def run_model_suite(model_id: str, family_label: str, layer_indices: list[int], seeds: list[int]) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 96)
    print(f"MODEL SUITE: {model_id} ({family_label}) | Layers {layer_indices} | Seeds {seeds}")
    print("=" * 96, flush=True)

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16)
    model.eval()

    base_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    _, ref_probs = measure_retention_kl_batched(model, tok, DEFAULT_RETENTION_ANCHORS, ref_probs=None)
    base_task_nlls = {t["id"]: round(eval_qa_nll_batched(model, tok, t["test"]), 4) for t in TASKS}
    print(f"  Base unseen task NLLs: {base_task_nlls}", flush=True)

    print("  Precomputing deterministic general-knowledge K-FAC (U_in, V_out) & empirical Fisher...", flush=True)
    init_sub = compute_bilateral_subspaces(
        model, tok, DEFAULT_RETENTION_ANCHORS, layer_indices, proj_names=list(PROJ_NAMES), k_in=32, k_out=32
    )
    init_fisher = compute_empirical_diagonal_fisher(
        model, tok, layer_indices, anchor_texts=DEFAULT_RETENTION_ANCHORS
    )

    modes = ["unprojected", "ewc", "olora", "input_only", "bilateral", "bilateral_dual_lock"]
    per_mode_runs: dict[str, list[dict[str, Any]]] = {m: [] for m in modes}

    for seed in seeds:
        for mode in modes:
            run_rec = run_single_seed_arm(
                mode, seed, base_state, model, tok, ref_probs, init_sub, init_fisher, base_task_nlls, layer_indices
            )
            per_mode_runs[mode].append(run_rec)

    # Aggregate 3-seed Mean ± Std per arm
    summary_arms: dict[str, Any] = {}
    unproj_mean_drop = statistics.mean([r["mean_5task_nll_drop"] for r in per_mode_runs["unprojected"]])
    unproj_mean_kl = max(statistics.mean([r["final_general_kl_bits"] for r in per_mode_runs["unprojected"]]), 1e-7)

    for mode in modes:
        runs = per_mode_runs[mode]
        kl_s = _agg_stats([r["final_general_kl_bits"] for r in runs], 5)
        bwt_s = _agg_stats([r["final_mean_prior_forgetting_nll"] for r in runs], 4)
        t1_s = _agg_stats([r["final_t1_nll"] for r in runs], 4)
        drop_s = _agg_stats([r["mean_5task_nll_drop"] for r in runs], 4)
        ucol_s = _agg_stats([r["mean_general_u_in_collision"] for r in runs], 5)
        vcol_s = _agg_stats([r["mean_general_v_out_collision"] for r in runs], 5)

        summary_arms[mode] = {
            "n_seeds": len(runs),
            "general_kl_bits": kl_s,
            "kl_reduction_vs_lora": round(unproj_mean_kl / max(kl_s["mean"], 1e-7), 2),
            "prior_forgetting_nll": bwt_s,
            "final_t1_nll": t1_s,
            "mean_5task_nll_drop": drop_s,
            "relative_plasticity_pct": round(100.0 * drop_s["mean"] / max(unproj_mean_drop, 1e-6), 1),
            "general_u_in_collision": ucol_s,
            "general_v_out_collision": vcol_s,
            "mean_ewc_penalty": round(statistics.mean([r["mean_ewc_penalty"] for r in runs]), 5),
            "seed_runs": runs,
        }

    # Explicit head-to-head headline comparisons for Dual-Lock Bilateral K-FAC
    dl_kl = max(summary_arms["bilateral_dual_lock"]["general_kl_bits"]["mean"], 1e-7)
    dl_bwt = max(summary_arms["bilateral_dual_lock"]["prior_forgetting_nll"]["mean"], 1e-5)
    comparisons = {
        "dual_lock_vs_lora_kl_ratio": round(summary_arms["unprojected"]["general_kl_bits"]["mean"] / dl_kl, 2),
        "dual_lock_vs_ewc_kl_ratio": round(summary_arms["ewc"]["general_kl_bits"]["mean"] / dl_kl, 2),
        "dual_lock_vs_olora_kl_ratio": round(summary_arms["olora"]["general_kl_bits"]["mean"] / dl_kl, 2),
        "dual_lock_vs_alphaedit_kl_ratio": round(summary_arms["input_only"]["general_kl_bits"]["mean"] / dl_kl, 2),
        "dual_lock_vs_lora_bwt_ratio": round(summary_arms["unprojected"]["prior_forgetting_nll"]["mean"] / dl_bwt, 2),
        "dual_lock_vs_ewc_bwt_ratio": round(summary_arms["ewc"]["prior_forgetting_nll"]["mean"] / dl_bwt, 2),
        "dual_lock_vs_alphaedit_bwt_ratio": round(summary_arms["input_only"]["prior_forgetting_nll"]["mean"] / dl_bwt, 2),
        "dual_lock_beats_all_prior_on_general_kl": all(
            summary_arms["bilateral_dual_lock"]["general_kl_bits"]["mean"] < summary_arms[m]["general_kl_bits"]["mean"]
            for m in ("unprojected", "ewc", "olora", "input_only")
        ),
        "dual_lock_beats_lora_ewc_alphaedit_on_bwt": all(
            summary_arms["bilateral_dual_lock"]["prior_forgetting_nll"]["mean"] < summary_arms[m]["prior_forgetting_nll"]["mean"]
            for m in ("unprojected", "ewc", "input_only")
        ),
        "dual_lock_plasticity_pct": summary_arms["bilateral_dual_lock"]["relative_plasticity_pct"],
    }
    verdict = (
        "PASS"
        if (
            comparisons["dual_lock_beats_all_prior_on_general_kl"]
            and comparisons["dual_lock_beats_lora_ewc_alphaedit_on_bwt"]
            and comparisons["dual_lock_vs_lora_kl_ratio"] >= 4.0
            and comparisons["dual_lock_plasticity_pct"] >= 100.0
        )
        else "HOLD"
    )

    print(f"\n  >>> {family_label} VERDICT: {verdict} <<<")
    for mode in modes:
        a = summary_arms[mode]
        print(
            f"    {mode:19s} | GenKL={a['general_kl_bits']['mean']:.5f}±{a['general_kl_bits']['std']:.5f}b "
            f"({a['kl_reduction_vs_lora']:5.2f}x) | PriorForget={a['prior_forgetting_nll']['mean']:.3f}±{a['prior_forgetting_nll']['std']:.3f} "
            f"| T1={a['final_t1_nll']['mean']:.2f} | Plast={a['relative_plasticity_pct']:5.1f}% "
            f"| U_col={a['general_u_in_collision']['mean']:.3f} V_col={a['general_v_out_collision']['mean']:.3f}",
            flush=True,
        )

    del model, base_state, init_sub, init_fisher
    gc.collect()

    return {
        "model_id": model_id,
        "family": family_label,
        "layers": layer_indices,
        "seeds": seeds,
        "runtime_sec": round(time.perf_counter() - t0, 1),
        "base_task_nlls": base_task_nlls,
        "arms": summary_arms,
        "comparisons": comparisons,
        "verdict": verdict,
    }


def main() -> None:
    t_all = time.perf_counter()
    print("=" * 96)
    print("CORTEX v16.2 — WHY NETWORKS FORGET: 6-ARM TWO-AXIS MULTI-SEED & CROSS-ARCHITECTURE SUITE")
    print("=" * 96, flush=True)

    qwen_suite = run_model_suite(
        model_id="Qwen/Qwen2.5-1.5B-Instruct",
        family_label="Qwen2 (1.54B, 28L, d=1536, Qwen2 BPE)",
        layer_indices=[12, 13, 14, 15, 16],
        seeds=SEEDS,
    )

    llama_suite = run_model_suite(
        model_id="HuggingFaceTB/SmolLM2-1.7B-Instruct",
        family_label="Llama (SmolLM2-1.7B, 24L, d=2048, GPT-2 BPE)",
        layer_indices=[10, 11, 12, 13, 14],
        seeds=SEEDS,
    )

    overall_verdict = "PASS" if (qwen_suite["verdict"] == "PASS" and llama_suite["verdict"] == "PASS") else "HOLD"
    receipt = {
        "schema_version": "cortex_why_networks_forget_v162",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "total_runtime_sec": round(time.perf_counter() - t_all, 1),
        "protocol": {
            "n_tasks": len(TASKS),
            "n_seeds": len(SEEDS),
            "seeds": SEEDS,
            "proj_names": list(PROJ_NAMES),
            "rank": 8,
            "alpha": 16.0,
            "steps_per_task": 10,
            "lr": 6e-4,
            "ewc_lambda": EWC_LAMBDA,
            "recursive_decay_prev": DECAY_PREV,
            "k_in_init": 32,
            "k_out_init": 32,
            "k_in_max": 64,
            "k_out_max": 64,
            "methods": ["unprojected", "ewc", "olora", "input_only", "bilateral", "bilateral_dual_lock"],
        },
        "models": {
            "qwen25_15b": qwen_suite,
            "smollm2_17b_llama": llama_suite,
        },
        "overall_verdict": overall_verdict,
    }
    receipt["sha256"] = canonical_sha256(receipt)

    out_path = REPO_ROOT / "data" / "why_networks_forget_v162.json"
    out_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print("\n" + "=" * 96)
    print(f"ALL DONE in {receipt['total_runtime_sec']}s | OVERALL VERDICT: {overall_verdict}")
    print(f"Receipt saved -> {out_path} (SHA-256: {receipt['sha256'][:16]}...)")
    print("=" * 96, flush=True)


if __name__ == "__main__":
    main()
