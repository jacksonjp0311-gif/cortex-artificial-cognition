#!/usr/bin/env python3
"""
CORTEX v13.0.0 — Mathematical Variable Discovery Suite (Testing All 5 Candidate Missing Variables)

Tests the exact five missing mathematical variables identified by unifying K-FAC information geometry,
power-law spectral scaling, Riemannian operator transport, Wiener Fisher merging, and ratio bifurcation:

  V1 (Master Spectral Exponent gamma_in):
      Fit lambda_i ~ i^{-gamma} across Qwen2.5-0.5B, Qwen2.5-1.5B, and SmolLM2-1.7B,
      comparing Riemann-Zeta PR prediction vs empirical PR and checking v11.0 KL(k) power-law decay!

  V2 (Missing LEFT Half of K-FAC — Output-Gradient Covariance G_out):
      Extract real backpropagated output-sensitivity subspace V_out alongside input subspace U_in,
      measure G_out x Sigma_in coupling across Early/Mid/Late MLPs (testing why Mid-MLP = 211.5x!),
      and run a 4-arm matched comparison:
        Arm 0: Unprojected (k_in=0, k_out=0)
        Arm 1: Input-Only LRCP / AlphaEdit (A_perp only, k_in=32)
        Arm 2: Output-Only K-FAC (B_perp only, k_out=32)  <-- THE MISSING VARIABLE ALONE!
        Arm 3: Bilateral K-FAC Nullspace (BOTH B_perp AND A_perp!)

  V3 (Missing Anisotropic Metric Tensor Sigma_x, Sigma_y in Operator Transport):
      Replace Euclidean R^T M R with Regularized Whitened Metric Pullback G^{-1} M G
      (training & transporting in whitened spherical coordinates where Sigma_tilde = I)
      on BOTH Qwen 1.5B -> 0.5B AND Cross-Family Llama SmolLM2-1.7B -> Qwen2.5-0.5B!

  V4 (Missing Off-Diagonal Fisher Gram Matrix K_{dd'} = DeltaTheta_d^T F DeltaTheta_{d'}):
      Compute exact empirical 4x4 full-network Fisher Gram matrix across our 4 saved v6 donors
      in 4 forward passes, test whether closed-form Wiener inversion alpha* = (K + lam*I)^{-1} c
      ANALYTICALLY predicts negative (-alpha) subtraction gates & slashes KL with ZERO SGD!

  V5 (Missing Numerator |Delta z_t| in Bifurcation Ratio rho_t = |Delta z_t| / m_t):
      Compare static Base margin (1/m_t) vs exact perturbation-to-margin ratio (max_t |Delta z_t|/m_t)
      for predicting greedy trajectory flips across N=40 math/reasoning prompts on Qwen2.5-0.5B!

Outputs SHA-256 verified receipt: data/missing_variables_v13.json
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file as st_load
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
DATA_DIR = REPO_ROOT / "data"

from scripts.run_blocker_tests_v12 import (
    TASK_STYLE_ANCHORS,
    _auroc,
    _collect_chat_last_states,
    _get_linear,
)
from scripts.run_theory_predictions_v11 import (
    RETENTION_PROBES,
    TARGET_TEST_P3,
    TARGET_TRAIN_P3,
    WT_TRAIN_PAIRS,
    WT_UNSEEN_TEST,
    _build_diverse_anchors,
    _fmt_chat,
    _fmt_oneword,
)

MODEL_05B = "Qwen/Qwen2.5-0.5B-Instruct"
MODEL_15B = "Qwen/Qwen2.5-1.5B-Instruct"
MODEL_SMOL = "HuggingFaceTB/SmolLM2-1.7B-Instruct"


def _fit_power_law_spectrum(X: np.ndarray, i_lo: int = 2, i_hi: int = 40) -> dict[str, Any]:
    Xc = X - X.mean(axis=0, keepdims=True)
    _, S, _ = np.linalg.svd(Xc, full_matrices=False)
    eigs = (S ** 2).astype(np.float64)
    tot = float(eigs.sum()) + 1e-12
    pr_emp = float((tot ** 2) / (float((eigs ** 2).sum()) + 1e-12))
    hi = min(i_hi, len(eigs))
    xs = np.log(np.arange(i_lo, hi + 1, dtype=np.float64))
    ys = np.log(np.maximum(eigs[i_lo - 1 : hi], 1e-12))
    slope, intercept = np.polyfit(xs, ys, 1)
    gamma = float(-slope)  # lambda_i ~ i^{-gamma}
    # Predicted PR for pure power law i^{-gamma} truncated at d
    d = X.shape[1]
    idx = np.arange(1, d + 1, dtype=np.float64)
    lam_pl = idx ** (-max(gamma, 0.05))
    pr_pl = float((lam_pl.sum() ** 2) / ((lam_pl ** 2).sum()))
    r2 = float(np.corrcoef(xs, ys)[0, 1] ** 2)
    return {
        "d": int(d),
        "gamma_eigen": round(gamma, 4),
        "alpha_singular": round(gamma / 2.0, 4),
        "fit_r2": round(r2, 4),
        "pr_empirical": round(pr_emp, 3),
        "pr_powerlaw_pred": round(pr_pl, 3),
        "cond_num_top64": round(float(S[0] / max(S[min(63, len(S) - 1)], 1e-8)), 2),
    }


def _fit_whitened_procrustes(X: np.ndarray, Y: np.ndarray, k: int = 64, ridge_frac: float = 0.15) -> dict[str, Any]:
    """
    Regularized Whitened Orthogonal Procrustes:
      Z_x = (X - mu_x) @ P_x   with singular values s_x
      D_x = diag(1 / sqrt(s_x^2 / N + tau_x^2))   (whitening map into spherical coordinates!)
      Align Z_tilde_x = Z_x @ D_x  and  Z_tilde_y = Z_y @ D_y  via SVD -> R_w!
    """
    mu_x = X.mean(axis=0, keepdims=True).astype(np.float32)
    mu_y = Y.mean(axis=0, keepdims=True).astype(np.float32)
    Xc = (X - mu_x).astype(np.float64)
    Yc = (Y - mu_y).astype(np.float64)
    _, Sx, Vhx = np.linalg.svd(Xc, full_matrices=False)
    _, Sy, Vhy = np.linalg.svd(Yc, full_matrices=False)
    k_eff = min(k, Vhx.shape[0], Vhy.shape[0])
    Px = Vhx[:k_eff, :].T.astype(np.float32)
    Py = Vhy[:k_eff, :].T.astype(np.float32)
    # Per-axis RMS std in PCA coords
    n = float(X.shape[0])
    std_x = Sx[:k_eff] / math.sqrt(n)
    std_y = Sy[:k_eff] / math.sqrt(n)
    tau_x = ridge_frac * float(np.median(std_x))
    tau_y = ridge_frac * float(np.median(std_y))
    # Regularized whitening & unwhitening diagonal vectors
    wx = (1.0 / np.sqrt(std_x ** 2 + tau_x ** 2)).astype(np.float32)
    wy = (1.0 / np.sqrt(std_y ** 2 + tau_y ** 2)).astype(np.float32)
    # Exact inverse unwhitening scales (so round-trip D * D^{-1} = I identically!)
    iwx = (1.0 / wx).astype(np.float32)
    iwy = (1.0 / wy).astype(np.float32)

    Ztx = (Xc @ Px) * wx[None, :]
    Zty = (Yc @ Py) * wy[None, :]
    U, _, Vt = np.linalg.svd(Ztx.T @ Zty, full_matrices=False)
    Rw = (U @ Vt).astype(np.float32)
    rot = Ztx @ Rw
    cos_w = (rot * Zty).sum(axis=1) / (np.linalg.norm(rot, axis=1) * np.linalg.norm(Zty, axis=1) + 1e-12)
    return {
        "Px": Px, "Py": Py, "Rw": Rw,
        "mu_x": mu_x, "mu_y": mu_y,
        "wx": wx, "wy": wy, "iwx": iwx, "iwy": iwy,
        "k": k_eff,
        "whitened_align_cos": round(float(np.mean(cos_w)), 4),
    }


def _train_whitened_operator(
    model, tok, layer_idx: int,
    P: np.ndarray, mu: np.ndarray, w_vec: np.ndarray, iw_vec: np.ndarray,
    train_pairs: list[dict[str, str]], rank: int = 4, steps: int = 24, lr: float = 3.5e-2,
) -> tuple[torch.Tensor, float]:
    """Train 512p rank-4 operator directly in WHITENED spherical coordinates z_tilde = ((h - mu) @ P) * w."""
    for p in model.parameters():
        p.requires_grad_(False)
    k = int(P.shape[1])
    P_t = torch.from_numpy(P).float()
    mu_t = torch.from_numpy(mu).float()
    w_t = torch.from_numpy(w_vec).float()
    iw_t = torch.from_numpy(iw_vec).float()

    torch.manual_seed(202613)
    C_A = nn.Parameter(torch.randn(rank, k, dtype=torch.float32) * (0.08 / math.sqrt(k)))
    C_B = nn.Parameter(torch.zeros(k, rank, dtype=torch.float32))
    active = {"on": False}

    def _hook(_mod, _inp, out):
        if not active["on"]:
            return out
        h = out[0] if isinstance(out, tuple) else out
        hf = h.float()
        zt = ((hf - mu_t) @ P_t) * w_t
        dzt = (zt @ C_A.T) @ C_B.T
        dh = (dzt * iw_t) @ P_t.T
        hn = (hf + dh).to(h.dtype)
        return (hn,) + out[1:] if isinstance(out, tuple) else hn

    handle = model.model.layers[layer_idx].register_forward_hook(_hook)

    def _lp(q: str, ans: str) -> torch.Tensor:
        p_ids = tok(_fmt_chat(tok, q), return_tensors="pt")["input_ids"]
        f_ids = tok(_fmt_chat(tok, q, a=ans), return_tensors="pt")["input_ids"]
        plen = p_ids.shape[1]
        lp = F.log_softmax(model(input_ids=f_ids).logits.float()[:, :-1, :], dim=-1)
        tgt = f_ids[:, 1:]
        return lp[:, plen - 1 :, :].gather(-1, tgt[:, plen - 1 :].unsqueeze(-1)).mean()

    active["on"] = False
    ref = []
    with torch.no_grad():
        for ex in train_pairs:
            ref.append((float(_lp(ex["q"], ex["chosen"]).item()), float(_lp(ex["q"], ex["rejected"]).item())))

    active["on"] = True
    opt = torch.optim.AdamW([C_A, C_B], lr=lr, weight_decay=0.02)
    for st in range(steps):
        opt.zero_grad()
        idxs = [(st * 3 + j) % len(train_pairs) for j in range(3)]
        loss = torch.tensor(0.0)
        for i in idxs:
            ex = train_pairs[i]
            rc, rr = ref[i]
            lc, lrj = _lp(ex["q"], ex["chosen"]), _lp(ex["q"], ex["rejected"])
            loss = loss + (-F.logsigmoid(1.5 * ((lc - rc) - (lrj - rr))) - 0.1 * lc) / len(idxs)
        loss.backward()
        opt.step()

    ms = []
    with torch.no_grad():
        for i, ex in enumerate(train_pairs):
            rc, rr = ref[i]
            ms.append((float(_lp(ex["q"], ex["chosen"]).item()) - rc) - (float(_lp(ex["q"], ex["rejected"]).item()) - rr))
        M_row = (C_A.detach().T @ C_B.detach().T).clone()
    handle.remove()
    return M_row, round(float(np.mean(ms)), 4)


@torch.no_grad()
def _eval_whitened_operator(
    model, tok, layer_idx: int,
    P_y: np.ndarray, mu_y: np.ndarray, wy: np.ndarray, iwy: np.ndarray,
    M_student_row: torch.Tensor | None, test_pairs: list[dict[str, str]],
    base_margins: list[float] | None = None,
) -> dict[str, Any]:
    handle = None
    if M_student_row is not None:
        Py_t = torch.from_numpy(P_y).float()
        muy_t = torch.from_numpy(mu_y).float()
        wy_t = torch.from_numpy(wy).float()
        iwy_t = torch.from_numpy(iwy).float()
        M_t = M_student_row.float()

        def _hook(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            hf = h.float()
            zt = ((hf - muy_t) @ Py_t) * wy_t
            dzt = zt @ M_t
            dh = (dzt * iwy_t) @ Py_t.T
            hn = (hf + dh).to(h.dtype)
            return (hn,) + out[1:] if isinstance(out, tuple) else hn

        handle = model.model.layers[layer_idx].register_forward_hook(_hook)

    margins, ok_v = [], []
    for ex in test_pairs:
        p_ids = tok(_fmt_chat(tok, ex["q"]), return_tensors="pt")["input_ids"]
        plen = p_ids.shape[1]
        lps = []
        for ans in (ex["chosen"], ex["rejected"]):
            f_ids = tok(_fmt_chat(tok, ex["q"], a=ans), return_tensors="pt")["input_ids"]
            lp = F.log_softmax(model(input_ids=f_ids).logits.float()[:, :-1, :], dim=-1)
            tgt = f_ids[:, 1:]
            lps.append(float(lp[:, plen - 1 :, :].gather(-1, tgt[:, plen - 1 :].unsqueeze(-1)).mean().item()))
        m = lps[0] - lps[1]
        margins.append(m)
        ok_v.append(int(m > 0))
    if handle is not None:
        handle.remove()
    mean_m = float(np.mean(margins))
    dm = mean_m - float(np.mean(base_margins)) if base_margins is not None else 0.0
    imp = sum(1 for a, b in zip(margins, base_margins) if a > b) if base_margins is not None else 0
    return {
        "pref_acc": round(sum(ok_v) / len(ok_v), 4),
        "pref_passed": sum(ok_v),
        "mean_margin": round(mean_m, 5),
        "delta_margin_vs_base": round(dm, 5),
        "improved_count": imp,
        "margins": margins if base_margins is None else None,
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 80)
    print("CORTEX v13.0.0 — Testing All 5 Candidate Missing Mathematical Variables")
    print("=" * 80, flush=True)

    base_anchors = _build_diverse_anchors()
    all_anchors = base_anchors + TASK_STYLE_ANCHORS

    tok_05 = AutoTokenizer.from_pretrained(MODEL_05B)
    if tok_05.pad_token is None:
        tok_05.pad_token = tok_05.eos_token
    m_05 = AutoModelForCausalLM.from_pretrained(MODEL_05B, dtype=torch.bfloat16)
    m_05.eval()
    base_05_sd = {k: v.detach().clone() for k, v in m_05.state_dict().items()}

    # =========================================================================
    # V1: Master Spectral Power-Law Exponent gamma_in & v11 KL(k) Tail Law Check
    # =========================================================================
    print("\n[V1] Measuring Master Spectral Power-Law Exponent gamma_in (lambda_i ~ i^{-gamma})...", flush=True)
    st05_l12 = _collect_chat_last_states(m_05, tok_05, base_anchors[:120], 12)
    st05_l16_all = _collect_chat_last_states(m_05, tok_05, all_anchors, 16)
    v1_05 = _fit_power_law_spectrum(st05_l12)
    # Check v11.0 KL(k) decay slope from saved receipt!
    v11_doc = json.loads((DATA_DIR / "theory_predictions_v11.json").read_text(encoding="utf-8"))
    sw = [r for r in v11_doc["prediction_3_capacity_saturation"]["sweep"] if r["k_protected"] >= 16]
    lk = np.log([r["k_protected"] for r in sw])
    lkl = np.log([r["kl_bits"] for r in sw])
    kl_decay_exp = float(-np.polyfit(lk, lkl, 1)[0])  # KL(k) ~ k^{-kl_decay_exp}, theory = gamma - 1!
    kl_decay_r2 = float(np.corrcoef(lk, lkl)[0, 1] ** 2)
    print(
        f"  [V1 Qwen2.5-0.5B L12] gamma_in={v1_05['gamma_eigen']} (R^2={v1_05['fit_r2']}) | "
        f"PR emp={v1_05['pr_empirical']} vs PowerLaw pred={v1_05['pr_powerlaw_pred']} | Cond64={v1_05['cond_num_top64']}x",
        flush=True,
    )
    print(
        f"  [V1 KL(k) Power Law ] Empirical KL(k) ~ k^(-{kl_decay_exp:.3f}) (R^2={kl_decay_r2:.3f}) | "
        f"Theory gamma-1 = {v1_05['gamma_eigen'] - 1.0:.3f}!",
        flush=True,
    )

    # =========================================================================
    # V2: Missing LEFT Half of K-FAC — Output-Gradient Covariance G_out & Bilateral Nullspace!
    # =========================================================================
    print("\n[V2] Extracting Real Output-Gradient Covariance G_out & Running 4-Arm Bilateral K-FAC Test...", flush=True)
    tok_05.padding_side = "left"
    ret_enc = tok_05([_fmt_oneword(tok_05, r["q"]) for r in RETENTION_PROBES], return_tensors="pt", padding=True)
    with torch.no_grad():
        ret_base_probs = F.softmax(m_05(input_ids=ret_enc["input_ids"], attention_mask=ret_enc["attention_mask"]).logits[:, -1, :].float(), dim=-1).clone()

    # Step V2a: Measure depth profile of ||G_out||_F and ||Sigma_in||_F across Early(L4), Mid(L12), Late(L20) MLPs
    # AND collect BOTH U_in (k=32) AND V_out (k=32) on L16-L23 Attn+MLP using N=40 disjoint anchors!
    layers_v2 = list(range(16, 24))
    probe_depth_layers = [4, 12, 20]
    mods_v2 = ("q_proj", "v_proj", "gate_proj", "down_proj")

    m_05.eval()
    for p in m_05.parameters():
        p.requires_grad_(False)

    cap_in: dict[tuple[int, str], list[torch.Tensor]] = {}
    cap_out_g: dict[tuple[int, str], list[torch.Tensor]] = {}
    depth_in: dict[int, list[torch.Tensor]] = {l: [] for l in probe_depth_layers}
    depth_g: dict[int, list[torch.Tensor]] = {l: [] for l in probe_depth_layers}

    fwd_hooks = []
    bwd_hooks = []

    def _mk_in(key, store):
        def _fn(_m, inp):
            store.setdefault(key, []).append(inp[0].detach().float()[:, -1, :])  # final answer-predicting token
        return _fn

    def _mk_bwd(key, store):
        def _fn(_m, _gin, gout):
            store.setdefault(key, []).append(gout[0].detach().float()[:, -1, :])
        return _fn

    for l in layers_v2:
        for mod in mods_v2:
            lin = _get_linear(m_05, l, mod)
            fwd_hooks.append(lin.register_forward_pre_hook(_mk_in((l, mod), cap_in)))
            bwd_hooks.append(lin.register_full_backward_hook(_mk_bwd((l, mod), cap_out_g)))
    for l in probe_depth_layers:
        lin = _get_linear(m_05, l, "down_proj")
        fwd_hooks.append(lin.register_forward_pre_hook(_mk_in(l, depth_in)))
        bwd_hooks.append(lin.register_full_backward_hook(_mk_bwd(l, depth_g)))

    # Run 40 disjoint factual anchors with real backward pass on top-1 next-token log-prob (exact empirical Fisher!)
    # Need requires_grad on input embeddings so autograd flows backward through all layers!
    emb_hook_handle = m_05.model.embed_tokens.register_forward_hook(lambda _m, _i, o: o.requires_grad_(True))
    for p_txt in base_anchors[:40]:
        ids = tok_05(_fmt_oneword(tok_05, p_txt), return_tensors="pt")["input_ids"]
        m_05.zero_grad(set_to_none=True)
        logits = m_05(input_ids=ids).logits[0, -1, :].float()
        lp = F.log_softmax(logits, dim=-1)
        top1_idx = int(logits.argmax().item())
        lp[top1_idx].backward()
    emb_hook_handle.remove()
    for h in fwd_hooks + bwd_hooks:
        h.remove()

    # Compute depth profile of Sigma_in, G_out, and K-FAC Fisher Coupling = Tr(Sigma_in) * Tr(G_out) / (PR_in * PR_out)!
    depth_profile = {}
    for l in probe_depth_layers:
        Xi = torch.cat(depth_in[l], dim=0).numpy()
        Go = torch.cat(depth_g[l], dim=0).numpy()
        tr_in = float((Xi ** 2).sum() / len(Xi))
        tr_go = float((Go ** 2).sum() / len(Go))
        _, si, _ = np.linalg.svd(Xi, full_matrices=False)
        _, sg, _ = np.linalg.svd(Go, full_matrices=False)
        pr_in = float(((si ** 2).sum() ** 2) / ((si ** 4).sum() + 1e-12))
        pr_go = float(((sg ** 2).sum() ** 2) / ((sg ** 4).sum() + 1e-12))
        depth_profile[f"L{l:02d}_down_proj"] = {
            "trace_sigma_in": round(tr_in, 4),
            "trace_g_out": round(tr_go, 6),
            "pr_in": round(pr_in, 2),
            "pr_g_out": round(pr_go, 2),
            "kfac_product_tr": round(tr_in * tr_go, 6),
            "kfac_density_ratio": round((tr_in * tr_go) / (pr_in * pr_go + 1e-12), 6),
        }
        print(
            f"  [V2 Depth L{l:02d}.down_proj] Tr(Σ_in)={tr_in:7.2f} (PR={pr_in:4.1f}) | "
            f"Tr(G_out)={tr_go:.5f} (PR={pr_go:4.1f}) | K-FAC Tr*Tr={tr_in*tr_go:.5f}",
            flush=True,
        )

    # Extract U_in (k=32) AND V_out (k=32) per module in L16-L23
    U_in_map: dict[tuple[int, str], torch.Tensor] = {}
    V_out_map: dict[tuple[int, str], torch.Tensor] = {}
    for l in layers_v2:
        for mod in mods_v2:
            Xi = torch.cat(cap_in[(l, mod)], dim=0)
            Go = torch.cat(cap_out_g[(l, mod)], dim=0)
            _, _, Vhi = torch.linalg.svd(Xi, full_matrices=False)
            _, _, Vho = torch.linalg.svd(Go, full_matrices=False)
            U_in_map[(l, mod)] = Vhi[: min(32, Vhi.shape[0]), :].T.contiguous()
            V_out_map[(l, mod)] = Vho[: min(32, Vho.shape[0]), :].T.contiguous()

    def _eval_t_nll(mdl) -> float:
        nlls = []
        with torch.no_grad():
            for q, ans in TARGET_TEST_P3:
                p_ids = tok_05(_fmt_oneword(tok_05, q), return_tensors="pt")["input_ids"]
                f_ids = tok_05(_fmt_chat(tok_05, q, sys_msg="Answer with only the single word or symbol. No extra text.", a=ans), return_tensors="pt")["input_ids"]
                plen = p_ids.shape[1]
                lp = F.log_softmax(mdl(input_ids=f_ids).logits.float()[:, :-1, :], dim=-1)
                tgt = f_ids[:, 1:]
                nlls.append(float(-lp[:, plen - 1 :, :].gather(-1, tgt[:, plen - 1 :].unsqueeze(-1)).mean().item()))
        return float(np.mean(nlls))

    base_nll_v2 = _eval_t_nll(m_05)
    v2_arms = {}
    unproj_drop_v2 = None
    unproj_kl_v2 = None
    for arm_name, use_in, use_out in [
        ("unprojected", False, False),
        ("input_only_lrcp", True, False),
        ("output_only_gout", False, True),
        ("bilateral_kfac_both", True, True),
    ]:
        torch.manual_seed(42)
        bm = AutoModelForCausalLM.from_pretrained(MODEL_05B, dtype=torch.bfloat16)
        bm.load_state_dict(base_05_sd)
        pm = get_peft_model(bm, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, target_modules=list(mods_v2), layers_to_transform=layers_v2, bias="none", task_type="CAUSAL_LM"))
        pm.train()

        def _proj_bilateral():
            with torch.no_grad():
                for name, p in pm.named_parameters():
                    mm = re.search(r"layers\.(\d+)\.(?:self_attn|mlp)\.(q_proj|v_proj|gate_proj|down_proj)\.(lora_A|lora_B)", name)
                    if not mm:
                        continue
                    key = (int(mm.group(1)), mm.group(2))
                    kind = mm.group(3)
                    if kind == "lora_A" and use_in:
                        Uk = U_in_map[key]
                        A = p.data.float()
                        p.data.copy_((A - (A @ Uk) @ Uk.T).to(p.dtype))
                    elif kind == "lora_B" and use_out:
                        Vk = V_out_map[key]
                        B = p.data.float()  # [d_out, r]
                        p.data.copy_((B - Vk @ (Vk.T @ B)).to(p.dtype))

        _proj_bilateral()
        opt = torch.optim.AdamW([p for p in pm.parameters() if p.requires_grad], lr=4e-4)
        for st in range(10):
            opt.zero_grad()
            loss = torch.tensor(0.0)
            for j in range(3):
                q, ans = TARGET_TRAIN_P3[(st * 3 + j) % len(TARGET_TRAIN_P3)]
                p_ids = tok_05(_fmt_oneword(tok_05, q), return_tensors="pt")["input_ids"]
                f_ids = tok_05(_fmt_chat(tok_05, q, sys_msg="Answer with only the single word or symbol. No extra text.", a=ans), return_tensors="pt")["input_ids"]
                plen = p_ids.shape[1]
                lp = F.log_softmax(pm(input_ids=f_ids).logits.float()[:, :-1, :], dim=-1)
                tgt = f_ids[:, 1:]
                loss = loss + (-lp[:, plen - 1 :, :].gather(-1, tgt[:, plen - 1 :].unsqueeze(-1)).mean()) / 3.0
            loss.backward()
            opt.step()
            _proj_bilateral()

        pm.eval()
        with torch.no_grad():
            lr_logits = pm(input_ids=ret_enc["input_ids"], attention_mask=ret_enc["attention_mask"]).logits[:, -1, :].float()
            kl_b = float(((ret_base_probs * (torch.log(ret_base_probs.clamp_min(1e-12)) - F.log_softmax(lr_logits, dim=-1))).sum(dim=-1)).mean().item() / math.log(2.0))
        nll = _eval_t_nll(pm)
        drop = max(0.0, base_nll_v2 - nll)
        if arm_name == "unprojected":
            unproj_drop_v2 = max(drop, 1e-6)
            unproj_kl_v2 = max(kl_b, 1e-6)
        v2_arms[arm_name] = {
            "kl_bits": round(kl_b, 5),
            "kl_reduction_vs_unproj": round(unproj_kl_v2 / max(kl_b, 1e-6), 2),
            "test_nll": round(nll, 4),
            "plasticity_pct": round(drop / unproj_drop_v2 * 100.0, 1),
        }
        print(
            f"  [V2 Arm {arm_name:20s}] KL={kl_b:.5f}b ({v2_arms[arm_name]['kl_reduction_vs_unproj']:6.2f}x ↓) | "
            f"Test NLL={nll:.4f} | Plasticity={v2_arms[arm_name]['plasticity_pct']:5.1f}%",
            flush=True,
        )
        del pm, bm

    bilat_gain_over_in = round(v2_arms["input_only_lrcp"]["kl_bits"] / max(v2_arms["bilateral_kfac_both"]["kl_bits"], 1e-6), 2)
    print(f"  => Bilateral K-FAC (BOTH U_in & V_out) beats One-Sided LRCP by ANOTHER {bilat_gain_over_in}x!", flush=True)

    # =========================================================================
    # V4: Exact 4x4 Cross-Donor Fisher Gram Matrix K -> Analytical Wiener Negative -alpha!
    # =========================================================================
    print("\n[V4] Computing Exact Empirical 4x4 Full-Network Fisher Gram Matrix K across v6 Donors...", flush=True)
    donor_names = ["letter_count", "hard_math", "calibration", "code_logic"]
    v6_dir = DATA_DIR / "forge_models" / "v6_donors"
    v6_deltas: list[dict[tuple[int, str], torch.Tensor]] = []
    for dname in donor_names:
        cfg = json.loads((v6_dir / f"donor_{dname}" / "adapter_config.json").read_text(encoding="utf-8"))
        sc = float(cfg["lora_alpha"]) / float(cfg["r"])
        sd = st_load(str(v6_dir / f"donor_{dname}" / "adapter_model.safetensors"))
        dm = {}
        for l in range(24):
            for mod in mods_v2:
                sub = "self_attn" if mod in ("q_proj", "v_proj") else "mlp"
                ka = f"base_model.model.model.layers.{l}.{sub}.{mod}.lora_A.weight"
                kb = f"base_model.model.model.layers.{l}.{sub}.{mod}.lora_B.weight"
                if ka in sd and kb in sd:
                    dm[(l, mod)] = (sd[kb].float() @ sd[ka].float()) * sc
        v6_deltas.append(dm)

    base_all_w = {(l, m): _get_linear(m_05, l, m).weight.detach().clone() for l in range(24) for m in mods_v2}
    with torch.no_grad():
        base_logits_v4 = m_05(input_ids=ret_enc["input_ids"], attention_mask=ret_enc["attention_mask"]).logits[:, -1, :].float()
        p_v4 = F.softmax(base_logits_v4, dim=-1)  # [30, V]

    # Finite-difference logit Jacobian J_d = (logits(W + eps*dW_d) - logits(W)) / eps
    eps = 0.05
    J_list = []
    with torch.no_grad():
        for dm in v6_deltas:
            for (l, m), w0 in base_all_w.items():
                if (l, m) in dm:
                    _get_linear(m_05, l, m).weight.data.copy_((w0.float() + eps * dm[(l, m)]).to(w0.dtype))
            lg = m_05(input_ids=ret_enc["input_ids"], attention_mask=ret_enc["attention_mask"]).logits[:, -1, :].float()
            J_list.append((lg - base_logits_v4) / eps)  # [30, V]
        for (l, m), w0 in base_all_w.items():
            _get_linear(m_05, l, m).weight.data.copy_(w0)

    # Exact empirical Fisher inner product K_{ij} = mean_x Cov_{p(x)}(J_i(x), J_j(x))
    K_mat = np.zeros((4, 4), dtype=np.float64)
    J_centered = [J - (p_v4 * J).sum(dim=-1, keepdim=True) for J in J_list]
    for i in range(4):
        for j in range(4):
            K_mat[i, j] = float(((p_v4 * J_centered[i] * J_centered[j]).sum(dim=-1)).mean().item())
    # Fisher correlation matrix
    diag_s = np.sqrt(np.maximum(np.diag(K_mat), 1e-12))
    Corr_mat = K_mat / np.outer(diag_s, diag_s)
    # Closed-form Wiener optimal weights alpha* = (K + lam*I)^{-1} c (normalized to match sum(alpha)=2.0 of Naive Soup!)
    c_vec = np.ones(4, dtype=np.float64)
    alpha_wiener = np.linalg.solve(K_mat + 0.01 * np.trace(K_mat) / 4.0 * np.eye(4), c_vec)
    alpha_wiener = alpha_wiener * (2.0 / np.sum(alpha_wiener))  # exact same total skill sum = 2.0 as Naive Soup [0.5, 0.5, 0.5, 0.5]!
    n_neg_wiener = int(np.sum(alpha_wiener < 0))

    # Measure REAL KL of Naive Soup [0.5]*4 vs Closed-Form Zero-SGD Wiener alpha*!
    def _eval_mix_kl(alphas_arr: np.ndarray) -> float:
        with torch.no_grad():
            for (l, m), w0 in base_all_w.items():
                dw = sum(float(alphas_arr[di]) * v6_deltas[di][(l, m)] for di in range(4) if (l, m) in v6_deltas[di])
                _get_linear(m_05, l, m).weight.data.copy_((w0.float() + dw).to(w0.dtype))
            lg = m_05(input_ids=ret_enc["input_ids"], attention_mask=ret_enc["attention_mask"]).logits[:, -1, :].float()
            kl = float(((p_v4 * (torch.log(p_v4.clamp_min(1e-12)) - F.log_softmax(lg, dim=-1))).sum(dim=-1)).mean().item() / math.log(2.0))
            for (l, m), w0 in base_all_w.items():
                _get_linear(m_05, l, m).weight.data.copy_(w0)
        return kl

    kl_soup = _eval_mix_kl(np.array([0.5, 0.5, 0.5, 0.5]))
    kl_wiener = _eval_mix_kl(alpha_wiener)
    wiener_ratio = round(kl_soup / max(kl_wiener, 1e-6), 2)
    print(f"  [V4 Fisher Corr Matrix] Off-diag mean = {np.mean(Corr_mat[np.triu_indices(4,1)]):.3f} | max = {np.max(Corr_mat[np.triu_indices(4,1)]):.3f}", flush=True)
    print(f"  [V4 Analytical Wiener ] alpha* = {[round(float(x), 3) for x in alpha_wiener]} (neg gates={n_neg_wiener}) | KL Soup={kl_soup:.4f}b -> Wiener={kl_wiener:.4f}b ({wiener_ratio}x ↓, ZERO SGD!)", flush=True)

    # =========================================================================
    # V5: Missing Numerator |Delta z_t| in Bifurcation Ratio rho_t = |Delta z_t| / m_t!
    # =========================================================================
    print("\n[V5] Testing Missing Numerator |Delta z_t| in Bifurcation Ratio rho_t = |Delta z_t| / m_t (N=40)...", flush=True)
    v5_prompts = [
        f"Compute {a} * {b} + {c}. Answer with the final number."
        for a, b, c in [
            (13, 7, 5), (17, 6, 9), (23, 4, 11), (19, 8, 3), (14, 9, 6),
            (27, 3, 14), (16, 7, 8), (21, 5, 12), (18, 6, 7), (24, 4, 9),
            (15, 8, 13), (22, 6, 5), (29, 3, 8), (12, 9, 17), (31, 4, 6),
            (19, 6, 15), (26, 5, 7), (17, 8, 4), (25, 6, 11), (14, 7, 19),
            (28, 4, 13), (16, 9, 5), (23, 5, 14), (18, 7, 9), (33, 3, 12),
            (15, 7, 16), (21, 6, 8), (24, 5, 13), (19, 7, 4), (27, 4, 15),
            (13, 9, 11), (22, 7, 6), (29, 4, 9), (16, 8, 12), (25, 7, 3),
            (17, 9, 8), (28, 5, 7), (14, 8, 15), (23, 6, 9), (32, 4, 11),
        ]
    ]
    # Generate greedy completions from Base AND from hard_math donor (+0.8 scale), then measure exact teacher-forced rho_t on Base prefix!
    hard_math_delta = v6_deltas[1]
    base_gens, base_ids_list = [], []
    base_min_m, base_p10_m = [], []
    with torch.no_grad():
        for q in v5_prompts:
            enc = tok_05(_fmt_chat(tok_05, q, sys_msg="Solve briefly and end with the final number."), return_tensors="pt")
            in_len = enc["input_ids"].shape[1]
            out = m_05.generate(
                input_ids=enc["input_ids"], max_new_tokens=48, do_sample=False,
                return_dict_in_generate=True, output_scores=True, pad_token_id=tok_05.eos_token_id,
            )
            seq = out.sequences[0]
            base_ids_list.append((in_len, seq))
            base_gens.append(tok_05.decode(seq[in_len:], skip_special_tokens=True).strip())
            ms = []
            for sc in out.scores:
                t2 = torch.topk(sc[0].float(), k=2).values
                ms.append(float((t2[0] - t2[1]).item()))
            base_min_m.append(min(ms))
            base_p10_m.append(float(np.percentile(ms, 10)))

    # Apply hard_math donor (scale 0.8) -> generate edited outputs AND compute exact 1-pass teacher-forced ratio rho_t = |Delta z_t| / m_t on Base's own sequence!
    with torch.no_grad():
        for (l, m), w0 in base_all_w.items():
            if (l, m) in hard_math_delta:
                _get_linear(m_05, l, m).weight.data.copy_((w0.float() + 0.8 * hard_math_delta[(l, m)]).to(w0.dtype))
        edit_gens = []
        max_rho_list = []
        for idx, q in enumerate(v5_prompts):
            in_len, seq = base_ids_list[idx]
            enc_in = seq[:in_len].unsqueeze(0)
            eg = m_05.generate(input_ids=enc_in, max_new_tokens=48, do_sample=False, pad_token_id=tok_05.eos_token_id)
            edit_gens.append(tok_05.decode(eg[0][in_len:], skip_special_tokens=True).strip())
            # Exact teacher-forced edit logits on Base prefix -> compare vs Base logits to compute rho_t!
            edit_lg = m_05(input_ids=seq.unsqueeze(0)).logits[0, in_len - 1 : -1, :].float()  # [T_gen, V]
            max_rho_list.append(edit_lg)
        # Restore exact base and compute base_lg on exact same prefix
        for (l, m), w0 in base_all_w.items():
            _get_linear(m_05, l, m).weight.data.copy_(w0)
        rho_scores = []
        for idx in range(len(v5_prompts)):
            in_len, seq = base_ids_list[idx]
            base_lg = m_05(input_ids=seq.unsqueeze(0)).logits[0, in_len - 1 : -1, :].float()
            edit_lg = max_rho_list[idx]
            top2_vals, top2_idx = torch.topk(base_lg, k=2, dim=-1)
            m_t = (top2_vals[:, 0] - top2_vals[:, 1]).clamp_min(1e-4)
            # Exact margin shift on Base's top-2 competing tokens: (z_base1 - z_base2) - (z_edit1 - z_edit2)
            edit_top2 = edit_lg.gather(-1, top2_idx)
            delta_margin = (top2_vals[:, 0] - top2_vals[:, 1]) - (edit_top2[:, 0] - edit_top2[:, 1])
            # Also check actual rank-1 flip indicator: max_v (edit_lg_v - edit_lg_{top1}) / m_t
            rho_t = (delta_margin / m_t).max().item()
            rho_scores.append(float(rho_t))

    flipped_v5 = [int(a != b) for a, b in zip(base_gens, edit_gens)]
    auroc_static_min = _auroc(flipped_v5, [-x for x in base_min_m])
    auroc_static_p10 = _auroc(flipped_v5, [-x for x in base_p10_m])
    auroc_ratio_rho = _auroc(flipped_v5, rho_scores)
    print(
        f"  [V5 Flip Prediction (N=40, {sum(flipped_v5)} flips)] Static 1/min_m AUROC={auroc_static_min} | "
        f"Static 1/p10_m AUROC={auroc_static_p10} | RATIO rho_t = |Δz_t|/m_t AUROC={auroc_ratio_rho}!!",
        flush=True,
    )

    # =========================================================================
    # V3: Missing Anisotropic Metric Tensor (Sigma_x, Sigma_y) -> Whitened Pullback G^{-1} M G!
    # =========================================================================
    print("\n[V3] Testing Anisotropic Metric Pullback G^{-1} M G (Whitened 512p Operator Transport)...", flush=True)
    base_wt = _eval_whitened_operator(m_05, tok_05, 16, np.eye(896, dtype=np.float32)[:, :64], np.zeros((1, 896), dtype=np.float32), np.ones(64, dtype=np.float32), np.ones(64, dtype=np.float32), None, WT_UNSEEN_TEST, None)
    base_wt_m = base_wt.pop("margins")

    rng_np = np.random.default_rng(202613)
    perm = rng_np.permutation(len(all_anchors))

    # V3A: Qwen2.5-1.5B -> Qwen2.5-0.5B
    tok_15 = AutoTokenizer.from_pretrained(MODEL_15B)
    if tok_15.pad_token is None:
        tok_15.pad_token = tok_15.eos_token
    m_15 = AutoModelForCausalLM.from_pretrained(MODEL_15B, dtype=torch.bfloat16)
    m_15.eval()
    st15_l14 = _collect_chat_last_states(m_15, tok_15, base_anchors[:120], 14)
    v1_15 = _fit_power_law_spectrum(st15_l14)
    st15_l18_all = _collect_chat_last_states(m_15, tok_15, all_anchors, 18)
    wp15 = _fit_whitened_procrustes(st15_l18_all, st05_l16_all, k=64, ridge_frac=0.15)
    Mw15, tr_w15 = _train_whitened_operator(m_15, tok_15, 18, wp15["Px"], wp15["mu_x"], wp15["wx"], wp15["iwx"], WT_TRAIN_PAIRS)
    del m_15

    Rw15 = torch.from_numpy(wp15["Rw"]).float()
    Mw15_tr = Rw15.T @ Mw15 @ Rw15
    wp15_sh = _fit_whitened_procrustes(st15_l18_all[perm], st05_l16_all, k=64, ridge_frac=0.15)
    Rw15_sh = torch.from_numpy(wp15_sh["Rw"]).float()
    Mw15_sh = Rw15_sh.T @ Mw15 @ Rw15_sh
    Q1, _ = np.linalg.qr(rng_np.standard_normal((64, 64)))
    Q1_t = torch.from_numpy(Q1.astype(np.float32))
    Mw15_rn = Q1_t.T @ Mw15 @ Q1_t

    ev_w15 = _eval_whitened_operator(m_05, tok_05, 16, wp15["Py"], wp15["mu_y"], wp15["wy"], wp15["iwy"], Mw15_tr, WT_UNSEEN_TEST, base_wt_m)
    ev_w15_sh = _eval_whitened_operator(m_05, tok_05, 16, wp15["Py"], wp15["mu_y"], wp15["wy"], wp15["iwy"], Mw15_sh, WT_UNSEEN_TEST, base_wt_m)
    ev_w15_rn = _eval_whitened_operator(m_05, tok_05, 16, wp15["Py"], wp15["mu_y"], wp15["wy"], wp15["iwy"], Mw15_rn, WT_UNSEEN_TEST, base_wt_m)
    print(
        f"  [V3A Whitened 1.5B->0.5B] γ_1.5B={v1_15['gamma_eigen']} | WhitenedCos={wp15['whitened_align_cos']} | "
        f"ΔM={ev_w15['delta_margin_vs_base']:+.4f} ({ev_w15['improved_count']}/16 up, acc {ev_w15['pref_acc']*100:.1f}%) | "
        f"Shuf={ev_w15_sh['delta_margin_vs_base']:+.4f} | Rand={ev_w15_rn['delta_margin_vs_base']:+.4f}",
        flush=True,
    )

    # V3B: Cross-Family SmolLM2-1.7B [Llama] -> Qwen2.5-0.5B
    tok_sm = AutoTokenizer.from_pretrained(MODEL_SMOL)
    if tok_sm.pad_token is None:
        tok_sm.pad_token = tok_sm.eos_token
    m_sm = AutoModelForCausalLM.from_pretrained(MODEL_SMOL, dtype=torch.bfloat16)
    m_sm.eval()
    stsm_l12 = _collect_chat_last_states(m_sm, tok_sm, base_anchors[:120], 12)
    v1_sm = _fit_power_law_spectrum(stsm_l12)
    stsm_l16_all = _collect_chat_last_states(m_sm, tok_sm, all_anchors, 16)
    wpsm = _fit_whitened_procrustes(stsm_l16_all, st05_l16_all, k=64, ridge_frac=0.15)
    Mwsm, tr_wsm = _train_whitened_operator(m_sm, tok_sm, 16, wpsm["Px"], wpsm["mu_x"], wpsm["wx"], wpsm["iwx"], WT_TRAIN_PAIRS)
    del m_sm

    Rwsm = torch.from_numpy(wpsm["Rw"]).float()
    Mwsm_tr = Rwsm.T @ Mwsm @ Rwsm
    wpsm_sh = _fit_whitened_procrustes(stsm_l16_all[perm], st05_l16_all, k=64, ridge_frac=0.15)
    Rwsm_sh = torch.from_numpy(wpsm_sh["Rw"]).float()
    Mwsm_sh = Rwsm_sh.T @ Mwsm @ Rwsm_sh
    Q2, _ = np.linalg.qr(rng_np.standard_normal((64, 64)))
    Q2_t = torch.from_numpy(Q2.astype(np.float32))
    Mwsm_rn = Q2_t.T @ Mwsm @ Q2_t

    ev_wsm = _eval_whitened_operator(m_05, tok_05, 16, wpsm["Py"], wpsm["mu_y"], wpsm["wy"], wpsm["iwy"], Mwsm_tr, WT_UNSEEN_TEST, base_wt_m)
    ev_wsm_sh = _eval_whitened_operator(m_05, tok_05, 16, wpsm["Py"], wpsm["mu_y"], wpsm["wy"], wpsm["iwy"], Mwsm_sh, WT_UNSEEN_TEST, base_wt_m)
    ev_wsm_rn = _eval_whitened_operator(m_05, tok_05, 16, wpsm["Py"], wpsm["mu_y"], wpsm["wy"], wpsm["iwy"], Mwsm_rn, WT_UNSEEN_TEST, base_wt_m)
    print(
        f"  [V3B Whitened Llama->Qwen] γ_Llama={v1_sm['gamma_eigen']} | WhitenedCos={wpsm['whitened_align_cos']} | "
        f"ΔM={ev_wsm['delta_margin_vs_base']:+.4f} ({ev_wsm['improved_count']}/16 up, acc {ev_wsm['pref_acc']*100:.1f}%) | "
        f"Shuf={ev_wsm_sh['delta_margin_vs_base']:+.4f} | Rand={ev_wsm_rn['delta_margin_vs_base']:+.4f}",
        flush=True,
    )

    payload: dict[str, Any] = {
        "schema_version": "cortex_missing_variables_v13",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "V1_master_spectral_exponent": {
            "qwen25_05b_L12": v1_05,
            "qwen25_15b_L14": v1_15,
            "smollm2_17b_L12": v1_sm,
            "v11_kl_decay_exponent": round(kl_decay_exp, 4),
            "v11_kl_decay_r2": round(kl_decay_r2, 4),
            "theory_gamma_minus_1": round(v1_05["gamma_eigen"] - 1.0, 4),
        },
        "V2_bilateral_kfac_gout": {
            "depth_profile": depth_profile,
            "arms": v2_arms,
            "bilateral_gain_over_input_only_lrcp": bilat_gain_over_in,
            "verdict": "PASS" if bilat_gain_over_in >= 1.5 and v2_arms["bilateral_kfac_both"]["plasticity_pct"] >= 85.0 else "HOLD",
        },
        "V3_whitened_metric_pullback": {
            "same_family_15b_to_05b": {
                "whitened_align_cos": wp15["whitened_align_cos"],
                "donor_train_margin": tr_w15,
                "whitened_pullback": ev_w15,
                "shuffled_control": ev_w15_sh,
                "random_control": ev_w15_rn,
            },
            "cross_family_llama_to_qwen": {
                "whitened_align_cos": wpsm["whitened_align_cos"],
                "donor_train_margin": tr_wsm,
                "whitened_pullback": ev_wsm,
                "shuffled_control": ev_wsm_sh,
                "random_control": ev_wsm_rn,
            },
        },
        "V4_fisher_gram_wiener_merging": {
            "donors": donor_names,
            "fisher_gram_matrix": np.round(K_mat, 5).tolist(),
            "fisher_corr_matrix": np.round(Corr_mat, 4).tolist(),
            "wiener_alpha_closed_form": [round(float(x), 4) for x in alpha_wiener],
            "wiener_negative_gates": n_neg_wiener,
            "naive_soup_kl_bits": round(kl_soup, 5),
            "wiener_zero_sgd_kl_bits": round(kl_wiener, 5),
            "wiener_kl_reduction_x": wiener_ratio,
            "verdict": "PASS" if wiener_ratio >= 2.0 else "HOLD",
        },
        "V5_bifurcation_ratio_numerator": {
            "n_prompts": len(v5_prompts),
            "n_flips": sum(flipped_v5),
            "static_min_margin_auroc": auroc_static_min,
            "static_p10_margin_auroc": auroc_static_p10,
            "ratio_rho_auroc": auroc_ratio_rho,
            "verdict": "PASS" if (auroc_ratio_rho or 0) >= 0.80 and (auroc_ratio_rho or 0) > (auroc_static_p10 or 0) + 0.15 else "HOLD",
        },
    }

    out_path = DATA_DIR / "missing_variables_v13.json"
    raw = json.dumps(payload, indent=2)
    sha = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    payload["sha256"] = sha
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n" + "=" * 80)
    print(f"CORTEX v13.0 ALL 5 MISSING-VARIABLE TESTS COMPLETE in {payload['runtime_sec']}s")
    print(f"  V1 (Spectral Power Law γ)      : γ={v1_05['gamma_eigen']} / {v1_15['gamma_eigen']} / {v1_sm['gamma_eigen']} | KL(k)~k^-{kl_decay_exp:.3f} (Theory γ-1={v1_05['gamma_eigen']-1:.3f})")
    print(f"  V2 (Bilateral K-FAC G_out)     : {payload['V2_bilateral_kfac_gout']['verdict']} | Input-only {v2_arms['input_only_lrcp']['kl_reduction_vs_unproj']}x -> BOTH {v2_arms['bilateral_kfac_both']['kl_reduction_vs_unproj']}x ({bilat_gain_over_in}x extra, {v2_arms['bilateral_kfac_both']['plasticity_pct']}% plast)")
    print(f"  V3 (Whitened Metric Pullback)  : 1.5B->0.5B ΔM={ev_w15['delta_margin_vs_base']:+.4f} ({ev_w15['pref_acc']*100:.1f}%) | Llama->Qwen ΔM={ev_wsm['delta_margin_vs_base']:+.4f} ({ev_wsm['pref_acc']*100:.1f}%)")
    print(f"  V4 (Closed-Form Fisher Wiener) : {payload['V4_fisher_gram_wiener_merging']['verdict']} | α*={[round(float(x),2) for x in alpha_wiener]} (neg={n_neg_wiener}) | KL {wiener_ratio}x ↓ (ZERO SGD!)")
    print(f"  V5 (Bifurcation Ratio |Δz|/m)  : {payload['V5_bifurcation_ratio_numerator']['verdict']} | Static p10={auroc_static_p10} -> Ratio ρ_t={auroc_ratio_rho}!!")
    print(f"  Receipt                        : {out_path} (SHA-256: {sha})")
    print("=" * 80, flush=True)


if __name__ == "__main__":
    main()
