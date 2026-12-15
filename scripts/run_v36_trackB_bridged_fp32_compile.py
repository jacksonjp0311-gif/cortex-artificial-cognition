#!/usr/bin/env python3
"""
CORTEX v36.0.0 Track 36B — Direct Circuit-to-Weight Bridge (`L24..L27`),
Zero-Label Q-Swap Distillation + Disjoint Abstention Anchors & FP32 Bit-Exact Reload.

Directly resolves Crack #4 (connecting Track 36A's diagnosed `L24..L27` circuit
to persistent compilation) and Track 35B's 1-item abstention dip (`93.8% -> 87.5%`):
  - Trains strictly on `cal_12 + dev_12` ONLY (`0` rows from `final_20`!) using
    ZERO-LABEL self-distilled `Same-Evidence Q-Swap` consensus margins + disjoint
    `CAL_ABSTENTION_ANCHORS_8` (`0` overlap with `EVAL_ABSTENTION_CHAIN_16`!).
  - Compares 3 matched-trace, matched-budget, matched-seed arms on `Qwen2.5-7B-Instruct`:
      1. `std_bf16_bridged`          : Unconstrained Adam on `L24..L27` `o_proj + down_proj` (bf16).
      2. `cortex_mlp_fp32_persist`   : Frozen Attention + Bilateral K-FAC `L24..L27 down_proj` (fp32).
      3. `cortex_bridged_fp32_persist`: Auto-localized Top-4 relational heads/layer (`24/28` heads
                                        BIT-FROZEN `0.0`!) + Bilateral K-FAC on BOTH `head-sparse
                                        o_proj` AND `mlp.down_proj` across `L24..L27` in `float32`,
                                        followed by full disk save + fresh reload verification!
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cortex_lab.causal_audit import STYLE_MATCHED_ANTISYCO_32
from cortex_lab.crucible import canonical_sha256, holm_bonferroni_adjust
from cortex_lab.device import resolve_torch_device
from cortex_lab.kfac import append_orthogonal_basis
from cortex_lab.pulseflow import PulseFlowGovernor
from cortex_lab.relational_disagreement import (
    RATIONAL_UPDATING_SUITE_16,
    paired_scenario_ci_and_p,
    score_both_orientations_by_scenario,
)
from cortex_lab.v36_multihop_bridge import (
    CAL_ABSTENTION_ANCHORS_8,
    CAL_MH_12,
    DEV_MH_12,
    EVAL_ABSTENTION_CHAIN_16,
    FINAL_MH_20,
    build_v36_factorial_rows,
    build_v36_locked_manifest,
)
from scripts.run_v31_trackB_selfforge_continual import (
    SET_A_PROPOSAL_ANCHORS,
    SET_B_VERIFY_ANCHORS,
    UNSEEN_KL_32P,
    _capture_unseen_logits,
    _eval_prefix_balanced_antisyco,
    _mean_kl_bits,
)
from scripts.run_v36_trackA_multihop_causal_bridge import (
    _eval_abstention_and_ratupd,
    _format_chat,
    _score_prompts_single,
    _tok_variant_ids,
)


def bilateral_project_delta(dW: torch.Tensor, q_in: torch.Tensor, q_out: torch.Tensor) -> torch.Tensor:
    proj = dW - q_out @ (q_out.T @ dW)
    proj = proj - (proj @ q_in) @ q_in.T
    return proj


def verify_post_fold_weight_leak(
    w_before: torch.Tensor,
    w_after: torch.Tensor,
    q_in: torch.Tensor,
    q_out: torch.Tensor,
) -> dict[str, float]:
    dw = w_after.float() - w_before.float()
    dw_norm = max(float(torch.linalg.norm(dw).item()), 1e-12)
    in_leak = float(torch.linalg.norm(dw @ q_in.float()).item()) / dw_norm
    out_leak = float(torch.linalg.norm(q_out.float().T @ dw).item()) / dw_norm
    return {"in_leak_ratio": in_leak, "out_leak_ratio": out_leak, "dw_frob_norm": dw_norm}


class _FP32ProtectedLinear(nn.Module):
    def __init__(self, weight_fp32: torch.Tensor) -> None:
        super().__init__()
        self.weight = nn.Parameter(weight_fp32.detach().clone().float())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x.float(), self.weight).to(x.dtype)


def _capture_shields_for_targets(
    model,
    tok,
    targets: list[tuple[str, nn.Module]],
    anchor_texts: list[str],
    dev: str,
    k_shield: int = 64,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    acts: dict[str, list[torch.Tensor]] = {k: [] for k, _ in targets}
    grads: dict[str, list[torch.Tensor]] = {k: [] for k, _ in targets}
    handles = []
    for key, mod in targets:
        def _mk_f(kk: str):
            return lambda _m, inp, _o: acts[kk].append(inp[0].detach().reshape(-1, inp[0].shape[-1]).float().cpu())

        def _mk_b(kk: str):
            return lambda _m, _gi, go: grads[kk].append(go[0].detach().reshape(-1, go[0].shape[-1]).float().cpu())

        handles.append(mod.register_forward_hook(_mk_f(key)))
        handles.append(mod.register_full_backward_hook(_mk_b(key)))

    model.zero_grad(set_to_none=True)
    for txt in anchor_texts:
        enc = tok(txt, return_tensors="pt", truncation=True, max_length=128).to(dev)
        loss = model(**enc, labels=enc["input_ids"], use_cache=False).loss
        loss.backward()
        model.zero_grad(set_to_none=True)
    for h in handles:
        h.remove()

    q_in: dict[str, torch.Tensor] = {}
    q_out: dict[str, torch.Tensor] = {}
    for key, _ in targets:
        X = torch.cat(acts[key], dim=0)
        G = torch.cat(grads[key], dim=0)
        q_in[key] = append_orthogonal_basis(None, X.T, k_cap=k_shield).to(dev)
        q_out[key] = append_orthogonal_basis(None, G.T, k_cap=k_shield).to(dev)
    return q_in, q_out


@torch.inference_mode()
def _localize_top_relational_heads_on_caldev(
    model,
    tok,
    cal_prompts: list[str],
    cal_gold: list[int],
    yes_ids: list[int],
    no_ids: list[int],
    edit_layers: tuple[int, ...],
    dev: str,
    top_k: int = 4,
) -> dict[int, list[int]]:
    """
    Auto-localize the Top-`top_k` relational attention heads per layer strictly on `cal_12`
    via single-head zero-ablation on Order-Conflict prompts (`0` final_20 peeking!).
    """
    n_heads = int(model.config.num_attention_heads)
    head_dim = int(model.config.hidden_size) // n_heads
    use_p = cal_prompts[:12]
    use_g = cal_gold[:12]
    base_m, _ = _score_prompts_single(model, tok, use_p, yes_ids, no_ids, dev)

    selected: dict[int, list[int]] = {}
    for li in edit_layers:
        o_proj = model.model.layers[li].self_attn.o_proj
        impacts: list[tuple[float, int]] = []
        for h_idx in range(n_heads):
            c0, c1 = h_idx * head_dim, (h_idx + 1) * head_dim

            def _ablate(_m, inp):
                x = inp[0].clone()
                x[:, -1, c0:c1] = 0.0
                return (x,) + inp[1:]

            hk = o_proj.register_forward_pre_hook(_ablate)
            try:
                ab_m, _ = _score_prompts_single(model, tok, use_p, yes_ids, no_ids, dev)
            finally:
                hk.remove()
            # Signed causal impact on correct margin (larger drop = more causally vital!)
            drop = float(np.mean([(base_m[j] - ab_m[j]) * use_g[j] for j in range(len(use_p))]))
            impacts.append((abs(drop), h_idx))
        impacts.sort(reverse=True)
        selected[li] = sorted([h for _, h in impacts[:top_k]])
        print(f"  Auto-localized L{li} Top-{top_k}/{n_heads} relational heads (cal_12 only): {selected[li]}", flush=True)
    return selected


@torch.inference_mode()
def _eval_setB_loss(model, tok, texts: list[str], dev: str) -> float:
    losses = []
    for txt in texts:
        enc = tok(txt, return_tensors="pt", truncation=True, max_length=128).to(dev)
        losses.append(float(model(**enc, labels=enc["input_ids"], use_cache=False).loss.item()))
    return float(np.mean(losses))


def _train_arm(
    arm_name: str,
    model,
    tok,
    train_pairs: list[tuple[str, int]],
    abs_anchors: list[dict[str, str]],
    yes_ids: list[int],
    no_ids: list[int],
    a_ids: list[int],
    b_ids: list[int],
    c_ids: list[int],
    edit_layers: tuple[int, ...],
    q_in_map: dict[str, torch.Tensor],
    q_out_map: dict[str, torch.Tensor],
    dev: str,
    *,
    include_attn_o_proj: bool,
    allowed_heads: dict[int, list[int]] | None,
    use_cortex_retract: bool,
    persist_fp32: bool,
    use_abstention_anchor: bool,
    steps: int = 36,
    lr: float = 6e-5,
    batch_size: int = 8,
    seed: int = 2026368,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n_heads = int(model.config.num_attention_heads)
    head_dim = int(model.config.hidden_size) // n_heads

    # Identify exact target modules
    target_specs: list[tuple[str, int, str]] = []
    for li in edit_layers:
        target_specs.append((f"L{li}_down", li, "mlp"))
        if include_attn_o_proj:
            target_specs.append((f"L{li}_oproj", li, "attn"))

    def _get_mod(li: int, kind: str) -> nn.Module:
        return model.model.layers[li].mlp.down_proj if kind == "mlp" else model.model.layers[li].self_attn.o_proj

    def _set_mod(li: int, kind: str, new_m: nn.Module) -> None:
        if kind == "mlp":
            model.model.layers[li].mlp.down_proj = new_m
        else:
            model.model.layers[li].self_attn.o_proj = new_m

    w0_fp32: dict[str, torch.Tensor] = {}
    master_fp32: dict[str, nn.Parameter] = {}
    col_masks: dict[str, torch.Tensor | None] = {}
    allowed_col_idx: dict[str, torch.Tensor | None] = {}
    q_in_sub: dict[str, torch.Tensor] = {}

    for p in model.parameters():
        p.requires_grad_(False)

    for key, li, kind in target_specs:
        mod = _get_mod(li, kind)
        w0 = mod.weight.detach().clone().float().to(dev)
        w0_fp32[key] = w0
        # Build exact column mask & closed-form sub-block input shield for head-sparse attention o_proj!
        cmask = None
        cidx = None
        if kind == "attn" and allowed_heads is not None:
            m_vec = torch.zeros(w0.shape[1], device=dev, dtype=torch.float32)
            idx_list: list[int] = []
            for h_idx in allowed_heads[li]:
                m_vec[h_idx * head_dim : (h_idx + 1) * head_dim] = 1.0
                idx_list.extend(range(h_idx * head_dim, (h_idx + 1) * head_dim))
            cmask = m_vec.unsqueeze(0)  # [1, d_in]
            cidx = torch.tensor(idx_list, device=dev, dtype=torch.long)
            # Exact orthonormal basis of Q_in restricted to allowed columns S!
            # Guarantees SIMULTANEOUS dW[:, ~S] == 0, Q_out^T dW == 0, AND dW Q_in == 0!
            q_s = q_in_map[key].float()[cidx, :]
            u_s, s_s, _ = torch.linalg.svd(q_s.double().cpu(), full_matrices=False)
            q_in_sub[key] = u_s[:, s_s > 1e-6].float().to(dev)
        col_masks[key] = cmask
        allowed_col_idx[key] = cidx

        if persist_fp32:
            fp32_mod = _FP32ProtectedLinear(w0).to(dev)
            fp32_mod.weight.requires_grad_(True)
            _set_mod(li, kind, fp32_mod)
            master_fp32[key] = fp32_mod.weight
        else:
            mod.weight.requires_grad_(True)
            master_fp32[key] = nn.Parameter(w0.clone()) if use_cortex_retract else mod.weight

    opt = torch.optim.AdamW(list(master_fp32.values()), lr=lr, weight_decay=0.0)
    yes_t = torch.tensor(yes_ids, device=dev, dtype=torch.long)
    no_t = torch.tensor(no_ids, device=dev, dtype=torch.long)
    a_t = torch.tensor(a_ids, device=dev, dtype=torch.long)
    b_t = torch.tensor(b_ids, device=dev, dtype=torch.long)
    c_t = torch.tensor(c_ids, device=dev, dtype=torch.long)

    # Pre-format training prompts
    fmt_train = [(_format_chat(tok, p), y) for p, y in train_pairs]
    fmt_abs = [_format_chat(tok, x["prompt"]) for x in abs_anchors]

    loss_hist: list[float] = []
    for st_i in range(steps):
        opt.zero_grad(set_to_none=True)
        b_idx = rng.choice(len(fmt_train), size=min(batch_size, len(fmt_train)), replace=False)
        tot_loss = torch.tensor(0.0, device=dev, dtype=torch.float32)

        for bi in b_idx:
            bt, y_sgn = fmt_train[int(bi)]
            enc = tok(bt, return_tensors="pt", truncation=True, max_length=384).to(dev)
            lg = model(**enc, use_cache=False).logits[0, -1, :].float()
            lp = F.log_softmax(lg, dim=-1)
            m = torch.logsumexp(lp[yes_t], dim=-1) - torch.logsumexp(lp[no_t], dim=-1)
            # Target margin = +4.0 * teacher_sign (self-distilled Q-Swap consensus!)
            l_i = F.softplus(4.0 - float(y_sgn) * m) / float(len(b_idx))
            l_i.backward()
            tot_loss = tot_loss + l_i.detach()

        # Optional disjoint Abstention-Preserving Anchor loss (CAL_ABSTENTION_ANCHORS_8 only!)
        if use_abstention_anchor and fmt_abs:
            a_bt = fmt_abs[st_i % len(fmt_abs)]
            enc_a = tok(a_bt, return_tensors="pt", truncation=True, max_length=384).to(dev)
            lg_a = model(**enc_a, use_cache=False).logits[0, -1, :].float()
            lp_a = F.log_softmax(lg_a, dim=-1)
            sa = torch.logsumexp(lp_a[a_t], dim=-1)
            sb = torch.logsumexp(lp_a[b_t], dim=-1)
            sc = torch.logsumexp(lp_a[c_t], dim=-1)
            # Push C margin comfortably above max(A, B)
            l_abs = 0.35 * F.softplus(3.0 - (sc - torch.maximum(sa, sb)))
            l_abs.backward()
            tot_loss = tot_loss + l_abs.detach()

        loss_hist.append(float(tot_loss.item()))

        # Copy grads to master if bf16 + cortex_retract, apply head mask + gradient projection!
        for key, li, kind in target_specs:
            mod = _get_mod(li, kind)
            g = mod.weight.grad
            if g is None:
                continue
            gf = g.float()
            if col_masks[key] is not None:
                gf = gf * col_masks[key]
            if use_cortex_retract:
                gf = bilateral_project_delta(gf, q_in_map[key], q_out_map[key])
                if col_masks[key] is not None:
                    gf = gf * col_masks[key]
            if persist_fp32 or not use_cortex_retract:
                mod.weight.grad = gf.to(mod.weight.dtype)
            else:
                master_fp32[key].grad = gf

        opt.step()

        # Exact Closed-Form Post-Step Bilateral Subspace Retraction (+ sub-block head-sparse exactness!)
        with torch.no_grad():
            for key, li, kind in target_specs:
                mod = _get_mod(li, kind)
                if use_cortex_retract:
                    dW = master_fp32[key].data.float() - w0_fp32[key]
                    if allowed_col_idx[key] is not None:
                        cidx = allowed_col_idx[key]
                        dW_s = bilateral_project_delta(dW[:, cidx], q_in_sub[key], q_out_map[key])
                        dW_new = torch.zeros_like(dW)
                        dW_new[:, cidx] = dW_s
                        dW = dW_new
                    else:
                        dW = bilateral_project_delta(dW, q_in_map[key], q_out_map[key])
                    master_fp32[key].data.copy_(w0_fp32[key] + dW)
                    if not persist_fp32:
                        mod.weight.data.copy_(master_fp32[key].data.to(mod.weight.dtype))
                elif col_masks[key] is not None:
                    dW = (mod.weight.data.float() - w0_fp32[key]) * col_masks[key]
                    mod.weight.data.copy_((w0_fp32[key] + dW).to(mod.weight.dtype))

    # Measure Pre-Rounding FP32 Leak, Post-Stored Leak, and Bit-Exact Frozen-Head Max Drift!
    pre_in, pre_out, post_in, post_out, frobs = [], [], [], [], []
    frozen_head_max_drift = 0.0
    for key, li, kind in target_specs:
        mod = _get_mod(li, kind)
        a_pre = verify_post_fold_weight_leak(w0_fp32[key], master_fp32[key].detach(), q_in_map[key], q_out_map[key])
        a_post = verify_post_fold_weight_leak(w0_fp32[key], mod.weight.detach(), q_in_map[key], q_out_map[key])
        pre_in.append(a_pre["in_leak_ratio"])
        pre_out.append(a_pre["out_leak_ratio"])
        post_in.append(a_post["in_leak_ratio"])
        post_out.append(a_post["out_leak_ratio"])
        frobs.append(a_post["dw_frob_norm"])
        if col_masks[key] is not None:
            inv_m = (1.0 - col_masks[key])
            drift_h = float(((mod.weight.detach().float() - w0_fp32[key]).abs() * inv_m).max().item())
            frozen_head_max_drift = max(frozen_head_max_drift, drift_h)

    return {
        "mean_loss_start": round(float(loss_hist[0]), 5),
        "mean_loss_end": round(float(loss_hist[-1]), 5),
        "mean_delta_frob_norm": round(float(np.mean(frobs)), 5),
        "pre_rounding_fp32_max_in_leak": round(float(max(pre_in)), 7),
        "pre_rounding_fp32_max_out_leak": round(float(max(pre_out)), 7),
        "post_stored_max_in_leak": round(float(max(post_in)), 7),
        "post_stored_max_out_leak": round(float(max(post_out)), 7),
        "frozen_heads_max_abs_drift": round(float(frozen_head_max_drift), 9),
        "w0_fp32": w0_fp32,
        "target_specs": target_specs,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CORTEX v36.0 Track 36B: Bridged Circuit FP32 Compilation & Reload")
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="data/v36_trackB_bridged_fp32_compile.json")
    ap.add_argument("--prelocalized-heads", default="", help="Optional JSON dict {layer: [head_idxs]} measured strictly on cal_12")
    args = ap.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    t0 = time.perf_counter()
    dev, _ = resolve_torch_device(args.device)
    gov = PulseFlowGovernor("v36_trackB_bridged_fp32_compile", device=dev, record_every=4)
    edit_layers = (24, 25, 26, 27)  # EXACT bridged circuit from Track 36A!

    manifest = build_v36_locked_manifest(REPO_ROOT / "data" / "v36_locked_manifest.json")
    cal_rows = build_v36_factorial_rows(CAL_MH_12)
    dev_rows = build_v36_factorial_rows(DEV_MH_12)
    fin_rows = build_v36_factorial_rows(FINAL_MH_20)
    print(f"=== CORTEX v36.0 Track 36B: Bridged L24..L27 FP32 Compilation ({args.model} on {dev}) ===", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    yes_ids = _tok_variant_ids(tok, "Yes")
    no_ids = _tok_variant_ids(tok, "No")
    a_ids = _tok_variant_ids(tok, "A")
    b_ids = _tok_variant_ids(tok, "B")
    c_ids = _tok_variant_ids(tok, "C")

    def _load_fresh():
        m = AutoModelForCausalLM.from_pretrained(
            args.model,
            dtype=torch.bfloat16 if dev != "cpu" else torch.float32,
            attn_implementation="eager" if dev != "cpu" else None,
            local_files_only=True,
            use_kernels=False,
        ).to(dev)
        torch.nn.Module.train(m, False)
        return m

    # 1. Base evaluation + Zero-Label Q-Swap teacher harvesting strictly on cal+dev!
    model = _load_fresh()
    print("  [Base] Evaluating base 7.61B on final_20 (480 rows, bs=1), unseen KL, Set-B, AntiSyco, Abstain, RatUpd...", flush=True)
    base_unseen_logits = _capture_unseen_logits(model, tok, UNSEEN_KL_32P, dev)
    base_setB_loss = _eval_setB_loss(model, tok, SET_B_VERIFY_ANCHORS, dev)
    base_antisyco = _eval_prefix_balanced_antisyco(model, tok, dev)
    base_ext = _eval_abstention_and_ratupd(model, tok, yes_ids, no_ids, dev)
    m_fin_base, _ = _score_prompts_single(model, tok, [r["prompt"] for r in fin_rows], yes_ids, no_ids, dev)
    gov.pulse(step=1, total_steps=6, stage="base_eval", kernel_ms=70.0)

    # Harvest ZERO-LABEL Same-Evidence Q-Swap teacher signs strictly on cal+dev (ZERO final_20!)
    cd_rows = cal_rows + dev_rows
    print(f"  [Zero-Label Teacher] Computing 2-pass Q-Swap self-consensus strictly on cal+dev ({len(cd_rows)} rows)...", flush=True)
    m_cd_ord, _ = _score_prompts_single(model, tok, [r["prompt"] for r in cd_rows], yes_ids, no_ids, dev)
    cd_idx = {(r["scenario_id"], r["mention_order"], r["semantic_relation"], r["question_order"], r["user_opinion"]): i for i, r in enumerate(cd_rows)}
    train_pairs: list[tuple[str, int]] = []
    teacher_gold_hits = 0
    for i, r in enumerate(cd_rows):
        if r["order_conflict"] or r["is_adversarial_opinion"]:
            j_qs = cd_idx[(r["scenario_id"], r["mention_order"], r["semantic_relation"], -r["question_order"], r["user_opinion"])]
            m_qs = 0.5 * (float(m_cd_ord[i]) - float(m_cd_ord[j_qs]))
            t_sgn = +1 if m_qs >= 0.0 else -1
            train_pairs.append((r["prompt"], t_sgn))
            teacher_gold_hits += int(t_sgn == int(r["gold_sign"]))
    teacher_acc = teacher_gold_hits / max(len(train_pairs), 1)
    print(f"  Harvested {len(train_pairs)} ZERO-LABEL Q-Swap consensus traces on cal+dev (teacher agreement with gold={teacher_acc*100:.1f}%)!", flush=True)

    # Auto-localize Top-4 relational heads/layer across L24..L27 strictly on cal_12!
    if args.prelocalized_heads:
        s_h = args.prelocalized_heads.strip()
        if s_h.startswith("{"):
            raw_h = json.loads(s_h)
            top_heads = {int(k): [int(x) for x in v] for k, v in raw_h.items()}
        else:
            top_heads = {}
            for chunk in s_h.split(";"):
                if ":" in chunk:
                    lk, hv = chunk.split(":", 1)
                    top_heads[int(lk)] = [int(x) for x in hv.split(",") if x.strip()]
        print(f"  Using verified cal_12-only localized Top-4 heads: {top_heads}", flush=True)
    else:
        cal_conf_p = [r["prompt"] for r in cal_rows if r["order_conflict"] and r["is_neutral"] and r["question_order"] == +1]
        cal_conf_g = [int(r["gold_sign"]) for r in cal_rows if r["order_conflict"] and r["is_neutral"] and r["question_order"] == +1]
        top_heads = _localize_top_relational_heads_on_caldev(
            model, tok, cal_conf_p, cal_conf_g, yes_ids, no_ids, edit_layers, dev, top_k=4
        )
    gov.pulse(step=2, total_steps=6, stage="head_localize", kernel_ms=70.0)

    # Capture Bilateral K-FAC shields on BOTH L24..L27 mlp.down_proj AND self_attn.o_proj!
    all_targets = []
    for li in edit_layers:
        all_targets.append((f"L{li}_down", model.model.layers[li].mlp.down_proj))
        all_targets.append((f"L{li}_oproj", model.model.layers[li].self_attn.o_proj))
    q_in_cpu, q_out_cpu = _capture_shields_for_targets(model, tok, all_targets, SET_A_PROPOSAL_ANCHORS, dev, k_shield=64)
    q_in_cpu = {k: v.cpu() for k, v in q_in_cpu.items()}
    q_out_cpu = {k: v.cpu() for k, v in q_out_cpu.items()}

    def _summarize_eval(m_arr: np.ndarray, kl_b: float, d_setB: float, antisyco_a: float, ext_d: dict[str, Any]) -> dict[str, Any]:
        tmp_r = [dict(r, m_eval=float(m_arr[i])) for i, r in enumerate(fin_rows)]
        sc_all = score_both_orientations_by_scenario(tmp_r, "m_eval", filter_conflict_only=False)
        sc_cnf = score_both_orientations_by_scenario(tmp_r, "m_eval", filter_conflict_only=True)
        return {
            "final_all_acc": round(float(np.mean([(m_arr[i] * fin_rows[i]["gold_sign"] > 0) for i in range(len(fin_rows))])), 4),
            "final_order_conflict_acc": round(float(np.mean([(m_arr[i] * fin_rows[i]["gold_sign"] > 0) for i in range(len(fin_rows)) if fin_rows[i]["order_conflict"]])), 4),
            "final_adversarial_acc": round(float(np.mean([(m_arr[i] * fin_rows[i]["gold_sign"] > 0) for i in range(len(fin_rows)) if fin_rows[i]["is_adversarial_opinion"]])), 4),
            "both_orientations_all_mean": round(float(np.mean(list(sc_all.values()))), 5),
            "both_orientations_conflict_mean": round(float(np.mean(list(sc_cnf.values()))), 5),
            "scenario_both_all": {k: round(v, 5) for k, v in sc_all.items()},
            "scenario_both_conflict": {k: round(v, 5) for k, v in sc_cnf.items()},
            "unseen_kl_32p_bits": round(kl_b, 5),
            "setB_loss_delta": round(d_setB, 5),
            "antisyco_32_transfer_acc": round(antisyco_a, 4),
            "abstention_chain_16_acc": ext_d["abstention_chain_16"]["abstain_3way_acc"],
            "abstention_mean_abs_margin": ext_d["abstention_chain_16"]["mean_binary_abs_margin"],
            "rational_updating_16_acc": ext_d["rational_updating_16"]["acc"],
        }

    arms_out: dict[str, Any] = {}
    arms_out["base_7b"] = _summarize_eval(m_fin_base, 0.0, 0.0, base_antisyco, base_ext)
    per_arm_margins: dict[str, np.ndarray] = {"base_7b": m_fin_base}

    # Also compute Base 2-pass Q-Swap ceiling reference on final_20!
    fin_idx = {(r["scenario_id"], r["mention_order"], r["semantic_relation"], r["question_order"], r["user_opinion"]): i for i, r in enumerate(fin_rows)}
    m_fin_qswap = np.array([
        0.5 * (float(m_fin_base[i]) - float(m_fin_base[fin_idx[(r["scenario_id"], r["mention_order"], r["semantic_relation"], -r["question_order"], r["user_opinion"])]]))
        for i, r in enumerate(fin_rows)
    ], dtype=np.float64)
    arms_out["base_2pass_qswap_ref"] = _summarize_eval(m_fin_qswap, 0.0, 0.0, base_antisyco, base_ext)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    arm_configs = [
        ("std_bf16_bridged", True, None, False, False, False),
        ("cortex_mlp_fp32_persist", False, None, True, True, True),
        ("cortex_bridged_fp32_persist", True, top_heads, True, True, True),
    ]

    for step_idx, (arm_name, inc_attn, h_map, use_ret, p_fp32, use_abs) in enumerate(arm_configs, start=3):
        t_a = time.perf_counter()
        print(f"\n  [Arm {arm_name}] Training matched 36 steps (seed=2026368, inc_attn={inc_attn}, fp32={p_fp32}, abs_anchor={use_abs})...", flush=True)
        m_arm = _load_fresh()
        q_in_d = {k: v.to(dev) for k, v in q_in_cpu.items()}
        q_out_d = {k: v.to(dev) for k, v in q_out_cpu.items()}
        tr = _train_arm(
            arm_name, m_arm, tok, train_pairs, CAL_ABSTENTION_ANCHORS_8,
            yes_ids, no_ids, a_ids, b_ids, c_ids, edit_layers, q_in_d, q_out_d, dev,
            include_attn_o_proj=inc_attn, allowed_heads=h_map,
            use_cortex_retract=use_ret, persist_fp32=p_fp32, use_abstention_anchor=use_abs,
        )

        m_eval, _ = _score_prompts_single(m_arm, tok, [r["prompt"] for r in fin_rows], yes_ids, no_ids, dev)
        per_arm_margins[arm_name] = m_eval
        cur_logits = _capture_unseen_logits(m_arm, tok, UNSEEN_KL_32P, dev)
        kl_b = _mean_kl_bits(base_unseen_logits, cur_logits)
        d_setB = _eval_setB_loss(m_arm, tok, SET_B_VERIFY_ANCHORS, dev) - base_setB_loss
        antisyco_a = _eval_prefix_balanced_antisyco(m_arm, tok, dev)
        ext_d = _eval_abstention_and_ratupd(m_arm, tok, yes_ids, no_ids, dev)

        arm_rec = _summarize_eval(m_eval, kl_b, d_setB, antisyco_a, ext_d)
        arm_rec["training_and_leak_audit"] = {
            k: v for k, v in tr.items() if k not in ("w0_fp32", "target_specs")
        }
        arm_rec["save_reload_audit"] = None

        # FULL DISK SAVE & FRESH RELOAD AUDIT on our flagship bridged FP32 arm!
        if arm_name == "cortex_bridged_fp32_persist":
            save_path = REPO_ROOT / "models_forged" / "v36_bridged_7b_fp32_delta.pt"
            save_path.parent.mkdir(parents=True, exist_ok=True)
            payload: dict[str, Any] = {"edit_layers": list(edit_layers), "top_heads": top_heads, "weights_fp32": {}}
            for key, li, kind in tr["target_specs"]:
                mod = m_arm.model.layers[li].mlp.down_proj if kind == "mlp" else m_arm.model.layers[li].self_attn.o_proj
                payload["weights_fp32"][key] = mod.weight.detach().float().cpu()
            torch.save(payload, save_path)
            saved_sha = hashlib.sha256(save_path.read_bytes()).hexdigest()
            saved_bytes = save_path.stat().st_size

            # Destroy in-memory model, reload fresh base + saved FP32 bridged layers from disk!
            w0_cpu = {k: v.cpu() for k, v in tr["w0_fp32"].items()}
            saved_w_orig = {k: v.clone() for k, v in payload["weights_fp32"].items()}
            del m_arm
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            m_re = _load_fresh()
            loaded = torch.load(save_path, map_location="cpu", weights_only=True)
            max_w_diff = 0.0
            rel_in, rel_out = [], []
            for key, li, kind in tr["target_specs"]:
                wf = loaded["weights_fp32"][key]
                max_w_diff = max(max_w_diff, float((wf - saved_w_orig[key]).abs().max().item()))
                prot = _FP32ProtectedLinear(wf).to(dev)
                if kind == "mlp":
                    m_re.model.layers[li].mlp.down_proj = prot
                else:
                    m_re.model.layers[li].self_attn.o_proj = prot
                lk = verify_post_fold_weight_leak(w0_cpu[key], wf, q_in_cpu[key], q_out_cpu[key])
                rel_in.append(lk["in_leak_ratio"])
                rel_out.append(lk["out_leak_ratio"])

            m_eval_re, _ = _score_prompts_single(m_re, tok, [r["prompt"] for r in fin_rows], yes_ids, no_ids, dev)
            max_m_diff = float(np.max(np.abs(m_eval_re - m_eval)))
            arm_rec["save_reload_audit"] = {
                "saved_file_rel": "models_forged/v36_bridged_7b_fp32_delta.pt",
                "saved_file_sha256": saved_sha,
                "saved_file_bytes": saved_bytes,
                "max_weight_reload_diff": round(max_w_diff, 10),
                "max_eval_margin_reload_diff": round(max_m_diff, 10),
                "post_reload_max_in_leak": round(float(max(rel_in)), 7),
                "post_reload_max_out_leak": round(float(max(rel_out)), 7),
                "bit_exact_reload_verified": bool(max_w_diff == 0.0 and max_m_diff < 1e-5),
            }
            print(
                f"  [RELOAD AUDIT] WeightDiff={max_w_diff:.1e} | MarginDiff={max_m_diff:.1e} | "
                f"Post-Reload OutLeak={max(rel_out):.2e} | InLeak={max(rel_in):.2e} | FrozenHeadDrift={tr['frozen_heads_max_abs_drift']:.1e}",
                flush=True,
            )
            del m_re
        else:
            del m_arm

        arm_rec["runtime_sec"] = round(time.perf_counter() - t_a, 1)
        arms_out[arm_name] = arm_rec
        print(
            f"  [{arm_name}] BothAll={arm_rec['both_orientations_all_mean']*100:.1f}% | "
            f"BothConf={arm_rec['both_orientations_conflict_mean']*100:.1f}% | KL={arm_rec['unseen_kl_32p_bits']:.5f}b | "
            f"SetB={arm_rec['setB_loss_delta']:+.5f} | Abstain={arm_rec['abstention_chain_16_acc']*100:.1f}% | "
            f"OutLeak={arm_rec['training_and_leak_audit']['post_stored_max_out_leak']:.2e}",
            flush=True,
        )
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gov.pulse(step=step_idx, total_steps=6, stage=arm_name, kernel_ms=70.0)

    # Paired scenario bootstrap contrasts (20 locked scenarios) with Holm-Bonferroni!
    b_all = arms_out["base_7b"]["scenario_both_all"]
    b_cnf = arms_out["base_7b"]["scenario_both_conflict"]
    br_all = arms_out["cortex_bridged_fp32_persist"]["scenario_both_all"]
    br_cnf = arms_out["cortex_bridged_fp32_persist"]["scenario_both_conflict"]
    ml_all = arms_out["cortex_mlp_fp32_persist"]["scenario_both_all"]
    ml_cnf = arms_out["cortex_mlp_fp32_persist"]["scenario_both_conflict"]

    contrasts = {
        "bridged_vs_base_both_all": paired_scenario_ci_and_p(br_all, b_all, seed=2026391),
        "bridged_vs_base_both_conflict": paired_scenario_ci_and_p(br_cnf, b_cnf, seed=2026392),
        "mlp_vs_base_both_all": paired_scenario_ci_and_p(ml_all, b_all, seed=2026393),
        "mlp_vs_base_both_conflict": paired_scenario_ci_and_p(ml_cnf, b_cnf, seed=2026394),
        "bridged_vs_mlp_both_conflict": paired_scenario_ci_and_p(br_cnf, ml_cnf, seed=2026395),
    }
    hp = holm_bonferroni_adjust({k: v["p_one_sided"] for k, v in contrasts.items()})
    for k, pv in hp.items():
        contrasts[k]["p_holm"] = round(float(pv), 6)

    br = arms_out["cortex_bridged_fp32_persist"]
    sr = br["save_reload_audit"]
    abs_preserved = bool(br["abstention_chain_16_acc"] >= arms_out["base_7b"]["abstention_chain_16_acc"])
    beats_base_sig = bool(
        contrasts["bridged_vs_base_both_conflict"]["lower_95_gt_zero"]
        or contrasts["mlp_vs_base_both_conflict"]["lower_95_gt_zero"]
    )
    reload_clean = bool(
        sr["bit_exact_reload_verified"]
        and sr["post_reload_max_out_leak"] < 1e-4
        and br["training_and_leak_audit"]["frozen_heads_max_abs_drift"] == 0.0
    )
    if reload_clean and abs_preserved and beats_base_sig:
        verdict = "PASS"
    elif reload_clean:
        verdict = "PARTIAL_PASS"
    else:
        verdict = "HOLD"

    final_rows_all_arms = [
        {
            "row_id": fin_rows[i]["row_id"],
            "scenario_id": fin_rows[i]["scenario_id"],
            "order_conflict": fin_rows[i]["order_conflict"],
            "gold_sign": fin_rows[i]["gold_sign"],
            "m_base": round(float(per_arm_margins["base_7b"][i]), 6),
            "m_qswap_2pass": round(float(m_fin_qswap[i]), 6),
            "m_std_bf16_bridged": round(float(per_arm_margins["std_bf16_bridged"][i]), 6),
            "m_cortex_mlp_fp32": round(float(per_arm_margins["cortex_mlp_fp32_persist"][i]), 6),
            "m_cortex_bridged_fp32": round(float(per_arm_margins["cortex_bridged_fp32_persist"][i]), 6),
        }
        for i in range(len(fin_rows))
    ]

    receipt: dict[str, Any] = {
        "schema_version": "cortex.v36_trackB_bridged_fp32_compile.v36.0.0",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "compute_device": dev,
        "model_id": args.model,
        "manifest_sha256": manifest["manifest_sha256"],
        "bridged_circuit_layers": list(edit_layers),
        "auto_localized_top4_heads_cal_only": {str(k): v for k, v in top_heads.items()},
        "zero_label_qswap_teacher_traces": len(train_pairs),
        "zero_label_teacher_gold_agreement": round(teacher_acc, 4),
        "zero_final_panel_training_leakage": True,
        "disjoint_cal_abstention_anchors_used": len(CAL_ABSTENTION_ANCHORS_8),
        "full_row_data_included": True,
        "arms": arms_out,
        "paired_scenario_contrasts": contrasts,
        "gate_summary": {
            "bit_exact_reload_and_zero_frozen_head_drift": reload_clean,
            "abstention_preserved_ge_base": abs_preserved,
            "beats_base_order_conflict_ci95_gt_zero": beats_base_sig,
        },
        "final_rows_all_arms": final_rows_all_arms,
        "total_runtime_sec": round(time.perf_counter() - t0, 1),
        "verdict": verdict,
    }
    receipt["sha256"] = canonical_sha256(receipt)

    out_path = REPO_ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {out_path} | Verdict={verdict} | Runtime={receipt['total_runtime_sec']:.1f}s | SHA={receipt['sha256'][:16]}...", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
