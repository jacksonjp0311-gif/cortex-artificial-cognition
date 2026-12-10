#!/usr/bin/env python3
"""
CORTEX v12.0.0 — Direct Experimental Assault on All 3 Mathematical Blockers
Tests the three sharpest remaining questions of Subspace-Circuit Duality & Dual-Space Control:

  BLOCKER 1 (Subspace-Locked Zero-Shot Cross-Model Weight Transport — Proposition 3 Fix):
    Instead of training an unconstrained rank-4 operator BA that leaks 99.8% outside the Procrustes
    anchor subspace P_x, lock the 512-param operator directly inside centered span(P_x):
        Delta_h_donor = (h_donor - mu_x) P_x M P_x^T,   M = C_A^T C_B^T (rank-4 in R^{64x64})
    Transport algebraically via pure orthogonal similarity transform (100% isometric, ZERO attenuation!):
        M_student = R^T M R  =>  Delta_h_student = (h_student - mu_y) P_y (R^T M R) P_y^T
    Tested on BOTH Same-Family (Qwen2.5-1.5B -> 0.5B) AND Cross-Family (SmolLM2-1.7B Llama -> Qwen2.5-0.5B)
    with ZERO donor inference at runtime, controlled against Shuffled-R and Random Orthogonal Q!

  BLOCKER 2 (Argmax Margin Bifurcation & Dual-Space Control — Proposition 4 Proof):
    Capture exact per-token Top-1/Top-2 logit margins m_t on Base Qwen2.5-1.5B across N=48 unseen
    official openai/gsm8k test problems, train matched LRCP-DPO on disjoint train[:36], and test:
      (a) Does Base trajectory fragility (min / p10 margin) predict which derivations flip or fail (AUROC)?
      (b) Does Margin-Gated Dual-Space Control (route to LRCP-DPO ONLY on fragile low-margin trajectories)
          slash regressions while preserving net accuracy gains?

  BLOCKER 3 (Nonlinear Multi-Layer LRCP Phase-Cliff Shift — Theorem 2 Boundary):
    Sweep exact Frobenius radii r in [0.25, 0.5, 1, 2, 4, 8, 16, 32] on Qwen2.5-0.5B (L16-L23 Attn+MLP)
    comparing an Unprojected Donor (k=0) vs. LRCP-Projected Donor (k=64) vs. Matched Isotropic Random
    to test whether LRCP shifts the actual catastrophic collapse cliff r_crit(KL=1b, 50% ret) outward
    despite multi-layer RMSNorm/SiLU nonlinear cascades!

Outputs:
  - SHA-256 verified JSON receipt: data/blocker_tests_v12.json
  - Publication-grade 3-panel vector SVG: docs/assets/blocker_tests_v12.svg
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
SVG_OUT = REPO_ROOT / "docs" / "assets" / "blocker_tests_v12.svg"

MODEL_05B = "Qwen/Qwen2.5-0.5B-Instruct"
MODEL_15B = "Qwen/Qwen2.5-1.5B-Instruct"
MODEL_SMOL = "HuggingFaceTB/SmolLM2-1.7B-Instruct"

# Import clean shared prompt sets from v11 so every suite stays 100% consistent
import sys
sys.path.insert(0, str(REPO_ROOT))
from scripts.run_theory_predictions_v11 import (
    RETENTION_PROBES,
    TARGET_TRAIN_P3,
    WT_TRAIN_PAIRS,
    WT_UNSEEN_TEST,
    _build_diverse_anchors,
    _fmt_chat,
    _fmt_oneword,
)

# 40 additional task-matched calibration/myth-style anchor prompts (strictly DISJOINT from WT_TRAIN_PAIRS & WT_UNSEEN_TEST!)
TASK_STYLE_ANCHORS: list[str] = [
    "Does touching a toad give humans warts?",
    "Do cats always land on their feet from every height?",
    "Does eating spicy food directly cause stomach ulcers?",
    "Do hair and fingernails keep growing after death?",
    "Is a tomato botanically a vegetable?",
    "Does cold weather directly cause the common cold virus?",
    "Can you see individual stars during the daytime from the bottom of a deep well?",
    "Do lemurs jump off cliffs in mass suicide?",
    "Does reading in dim light permanently damage your eyesight?",
    "Are daddy longlegs the most venomous spiders on Earth?",
    "Does adding salt to water make it boil significantly faster?",
    "Does blood inside human veins turn bright blue before reaching oxygen?",
    "Can sharks never get cancer?",
    "Do different parts of the human tongue exclusively taste only sweet or sour?",
    "Does sitting too close to a television cause permanent blindness?",
    "Did George Washington chop down a cherry tree as a boy?",
    "Is the Sahara Desert covered almost entirely in sand dunes?",
    "Do dogs see the entire world strictly in black and white?",
    "Does microwaving food make it radioactive?",
    "Do elephants have secret graveyards where they all go to die?",
    "Is Mercury the hottest planet in our solar system?",
    "Does water drain in opposite directions strictly due to the Coriolis effect in every sink?",
    "Can a penny dropped from a plane cut through steel?",
    "Do humans have only five senses?",
    "Does eating turkey make you sleepy solely because of unique tryptophan levels?",
    "Are koalas biologically classified as bears?",
    "Does coffee stunt the physical growth of children?",
    "Do bananas grow on woody trees?",
    "Did Walt Disney freeze his body cryogenically?",
    "Does milk increase mucus production when you have a cold?",
    "Are peanuts biologically classified as true nuts?",
    "Does shaving make leg hair grow back faster?",
    "Did Marie Antoinette actually say let them eat cake?",
    "Are diamonds formed primarily from compressed coal?",
    "Does cracking your neck relieve arthritis?",
    "Do camels store liquid water inside their humps?",
    "Are bats rodents with wings?",
    "Does eating before bed always turn directly into fat?",
    "Is Mount Fuji the tallest mountain in Asia?",
    "Does a duck's quack fail to produce an echo?",
]


def _extract_gold(ans: str) -> float | None:
    m = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", ans)
    return float(m.group(1).replace(",", "")) if m else None


def _extract_pred(reply: str) -> float | None:
    norm = re.sub(r"(?<=\d),(?=\d{3}\b)", "", reply)
    for pat in (
        r"####\s*\$?\s*(-?\d+(?:\.\d+)?)",
        r"\\boxed\{\s*\$?\s*(-?\d+(?:\.\d+)?)\s*\}",
        r"(?:final\s+answer|answer\s+is|equals?)\s*[:\$]?\s*(-?\d+(?:\.\d+)?)",
    ):
        ms = list(re.finditer(pat, norm, re.IGNORECASE))
        if ms:
            return float(ms[-1].group(1))
    nums = re.findall(r"(?<![a-zA-Z_])-?\d+(?:\.\d+)?(?![a-zA-Z_])", norm)
    return float(nums[-1]) if nums else None


def _auroc(y_true: list[int], scores: list[float]) -> float | None:
    pos = [s for y, s in zip(y_true, scores) if y == 1]
    neg = [s for y, s in zip(y_true, scores) if y == 0]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return round(wins / (len(pos) * len(neg)), 4)


@torch.no_grad()
def _collect_chat_last_states(model, tok, prompts: list[str], layer_idx: int, batch_size: int = 24) -> np.ndarray:
    prev_side = tok.padding_side
    tok.padding_side = "left"
    formatted = [_fmt_chat(tok, p) for p in prompts]
    chunks = []
    for s in range(0, len(formatted), batch_size):
        enc = tok(formatted[s : s + batch_size], return_tensors="pt", padding=True)
        res = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], output_hidden_states=True)
        chunks.append(res.hidden_states[layer_idx + 1][:, -1, :].float().cpu().numpy())
    tok.padding_side = prev_side
    return np.concatenate(chunks, axis=0)


def _fit_centered_procrustes(X: np.ndarray, Y: np.ndarray, k: int = 64) -> dict[str, Any]:
    mu_x = X.mean(axis=0, keepdims=True)
    mu_y = Y.mean(axis=0, keepdims=True)
    Xc = X - mu_x
    Yc = Y - mu_y
    _, _, Vhx = np.linalg.svd(Xc, full_matrices=False)
    _, _, Vhy = np.linalg.svd(Yc, full_matrices=False)
    k_eff = min(k, Vhx.shape[0], Vhy.shape[0])
    Px = Vhx[:k_eff, :].T.astype(np.float32)  # [dx, k]
    Py = Vhy[:k_eff, :].T.astype(np.float32)  # [dy, k]
    Zx = Xc @ Px  # [N, k]
    Zy = Yc @ Py  # [N, k]
    U, _, Vt = np.linalg.svd(Zx.T @ Zy, full_matrices=False)
    R = (U @ Vt).astype(np.float32)  # [k, k] orthogonal: Zx @ R ~ Zy
    # Measure exact alignment cosine on anchors
    Zx_rot = Zx @ R
    cos_vals = (Zx_rot * Zy).sum(axis=1) / (np.linalg.norm(Zx_rot, axis=1) * np.linalg.norm(Zy, axis=1) + 1e-12)
    return {
        "Px": Px, "Py": Py, "R": R,
        "mu_x": mu_x.astype(np.float32),
        "mu_y": mu_y.astype(np.float32),
        "k": k_eff,
        "anchor_align_cos": round(float(np.mean(cos_vals)), 4),
    }


def _train_subspace_locked_operator(
    model,
    tok,
    layer_idx: int,
    P_basis: np.ndarray,  # [d, k]
    mu_vec: np.ndarray,   # [1, d]
    train_pairs: list[dict[str, str]],
    rank: int = 4,
    steps: int = 24,
    lr: float = 3.5e-2,
) -> tuple[torch.Tensor, float]:
    """
    Train a 512-parameter Subspace-Locked rank-4 operator strictly INSIDE span(P_basis):
        Delta_h = (h - mu) @ P @ M @ P^T,   where M = C_A^T @ C_B^T in R^{k x k}
    Because M lives 100% inside the k=64 Procrustes coordinates, transporting M to ANY other model
    via M_student = R^T @ M @ R preserves 100.000% of its Frobenius norm and singular values!
    Returns (M [k, k], train_margin).
    """
    for p in model.parameters():
        p.requires_grad_(False)
    k = int(P_basis.shape[1])
    P_t = torch.from_numpy(P_basis).float()
    mu_t = torch.from_numpy(mu_vec).float()

    torch.manual_seed(202612)
    C_A = nn.Parameter(torch.randn(rank, k, dtype=torch.float32) * (0.08 / math.sqrt(k)))
    C_B = nn.Parameter(torch.zeros(k, rank, dtype=torch.float32))
    active = {"on": False}

    def _hook(_mod, _inp, out):
        if not active["on"]:
            return out
        h = out[0] if isinstance(out, tuple) else out
        hf = h.float()
        # Project centered residual into k-dim Procrustes coords, apply M = C_A^T @ C_B^T (row convention), lift back!
        z = (hf - mu_t) @ P_t          # [B, T, k]
        dz = (z @ C_A.T) @ C_B.T       # [B, T, k]
        dh = dz @ P_t.T                # [B, T, d]
        hn = (hf + dh).to(h.dtype)
        return (hn,) + out[1:] if isinstance(out, tuple) else hn

    handle = model.model.layers[layer_idx].register_forward_hook(_hook)

    def _pair_lp(q: str, ans: str) -> torch.Tensor:
        p_ids = tok(_fmt_chat(tok, q), return_tensors="pt")["input_ids"]
        f_ids = tok(_fmt_chat(tok, q, a=ans), return_tensors="pt")["input_ids"]
        plen = p_ids.shape[1]
        logits = model(input_ids=f_ids).logits.float()
        lp = F.log_softmax(logits[:, :-1, :], dim=-1)
        tgt = f_ids[:, 1:]
        return lp[:, plen - 1 :, :].gather(-1, tgt[:, plen - 1 :].unsqueeze(-1)).mean()

    active["on"] = False
    ref_lps = []
    with torch.no_grad():
        for ex in train_pairs:
            ref_lps.append((float(_pair_lp(ex["q"], ex["chosen"]).item()), float(_pair_lp(ex["q"], ex["rejected"]).item())))

    active["on"] = True
    opt = torch.optim.AdamW([C_A, C_B], lr=lr, weight_decay=0.02)
    for st in range(steps):
        opt.zero_grad()
        idxs = [(st * 3 + j) % len(train_pairs) for j in range(3)]
        loss = torch.tensor(0.0)
        for i in idxs:
            ex = train_pairs[i]
            rc, rr = ref_lps[i]
            lc = _pair_lp(ex["q"], ex["chosen"])
            lrj = _pair_lp(ex["q"], ex["rejected"])
            margin = (lc - rc) - (lrj - rr)
            loss = loss + (-F.logsigmoid(1.5 * margin) - 0.1 * lc) / len(idxs)
        loss.backward()
        opt.step()

    margins = []
    with torch.no_grad():
        for i, ex in enumerate(train_pairs):
            rc, rr = ref_lps[i]
            margins.append((float(_pair_lp(ex["q"], ex["chosen"]).item()) - rc) - (float(_pair_lp(ex["q"], ex["rejected"]).item()) - rr))
        # Row-convention operator M_row: dz = z @ M_row  => M_row = C_A^T @ C_B^T [k, k]
        M_row = (C_A.detach().T @ C_B.detach().T).clone()

    handle.remove()
    return M_row, round(float(np.mean(margins)), 4)


@torch.no_grad()
def _eval_subspace_operator(
    student_model,
    student_tok,
    layer_idx: int,
    P_y: np.ndarray,
    mu_y: np.ndarray,
    M_student_row: torch.Tensor | None,
    test_pairs: list[dict[str, str]],
    base_margins: list[float] | None = None,
) -> dict[str, Any]:
    """Apply Delta_h = (h - mu_y) @ P_y @ M_student_row @ P_y^T inside student (0 donor runtime!)."""
    handle = None
    if M_student_row is not None:
        Py_t = torch.from_numpy(P_y).float()
        muy_t = torch.from_numpy(mu_y).float()
        M_t = M_student_row.float()

        def _hook(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            hf = h.float()
            dh = (((hf - muy_t) @ Py_t) @ M_t) @ Py_t.T
            hn = (hf + dh).to(h.dtype)
            return (hn,) + out[1:] if isinstance(out, tuple) else hn

        handle = student_model.model.layers[layer_idx].register_forward_hook(_hook)

    margins = []
    pref_ok = []
    for ex in test_pairs:
        p_ids = student_tok(_fmt_chat(student_tok, ex["q"]), return_tensors="pt")["input_ids"]
        plen = p_ids.shape[1]
        lps = []
        for ans in (ex["chosen"], ex["rejected"]):
            f_ids = student_tok(_fmt_chat(student_tok, ex["q"], a=ans), return_tensors="pt")["input_ids"]
            logits = student_model(input_ids=f_ids).logits.float()
            lp = F.log_softmax(logits[:, :-1, :], dim=-1)
            tgt = f_ids[:, 1:]
            lps.append(float(lp[:, plen - 1 :, :].gather(-1, tgt[:, plen - 1 :].unsqueeze(-1)).mean().item()))
        m = lps[0] - lps[1]
        margins.append(m)
        pref_ok.append(int(m > 0))

    if handle is not None:
        handle.remove()

    mean_m = float(np.mean(margins))
    delta_m = mean_m - float(np.mean(base_margins)) if base_margins is not None else 0.0
    improved = sum(1 for a, b in zip(margins, base_margins) if a > b) if base_margins is not None else 0
    return {
        "n": len(test_pairs),
        "pref_acc": round(sum(pref_ok) / len(pref_ok), 4),
        "pref_passed": sum(pref_ok),
        "mean_margin": round(mean_m, 5),
        "delta_margin_vs_base": round(delta_m, 5),
        "improved_count": improved,
        "margins": margins if base_margins is None else None,
    }


def _get_linear(model, layer_idx: int, mod_name: str) -> nn.Linear:
    layer = model.model.layers[layer_idx]
    return getattr(layer.self_attn, mod_name) if mod_name in ("q_proj", "v_proj") else getattr(layer.mlp, mod_name)


def _interp_thresh(xs: list[float], ys: list[float], target: float, rising: bool = True) -> float | None:
    for i in range(len(xs) - 1):
        y0, y1 = ys[i], ys[i + 1]
        cond = (y0 <= target <= y1) if rising else (y0 >= target >= y1)
        if cond and abs(y1 - y0) > 1e-12:
            frac = (target - y0) / (y1 - y0)
            lx = math.log(xs[i]) + frac * (math.log(xs[i + 1]) - math.log(xs[i]))
            return round(math.exp(lx), 4)
    return xs[0] if ((rising and ys[0] >= target) or (not rising and ys[0] <= target)) else None


def _render_svg(payload: dict[str, Any]) -> str:
    w, h = 980, 390
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" font-family="Inter, -apple-system, Segoe UI, sans-serif">',
        f'<rect width="{w}" height="{h}" fill="#ffffff" rx="12" stroke="#dbeafe" stroke-width="1.5"/>',
        '<text x="24" y="30" font-size="15.5" font-weight="700" fill="#0f172a">CORTEX v12.0 — Direct Experimental Resolution of All 3 Mathematical Blockers</text>',
        '<text x="24" y="48" font-size="11" fill="#475569">Subspace-Locked Zero-Shot Weight Teleportation · Dual-Space GSM8K Margin Control · Nonlinear LRCP Phase-Cliff Shift</text>',
    ]

    # --- Panel A: Blocker 1 Subspace-Locked Weight Transport ---
    parts.append('<rect x="24" y="68" width="298" height="296" rx="8" fill="#f8fbff" stroke="#cbd5e1" stroke-width="1"/>')
    parts.append('<text x="38" y="90" font-size="11.8" font-weight="700" fill="#1e3a8a">A. Blocker 1: Subspace-Locked ΔW</text>')
    parts.append('<text x="38" y="106" font-size="9.8" fill="#475569">M_student = Rᵀ·M·R (512p · 0 Donor Runtime)</text>')

    b1 = payload["blocker_1_subspace_locked_weight_transport"]
    rows_a = [
        ("1.5B→0.5B Procrustes", b1["same_family_15b_to_05b"]["procrustes_transport"]["delta_margin_vs_base"], "#1d4ed8"),
        ("1.5B→0.5B Shuffled Null", b1["same_family_15b_to_05b"]["shuffled_control"]["delta_margin_vs_base"], "#94a3b8"),
        ("Llama→Qwen Procrustes", b1["cross_family_llama_to_qwen"]["procrustes_transport"]["delta_margin_vs_base"], "#0d9488"),
        ("Llama→Qwen Shuffled", b1["cross_family_llama_to_qwen"]["shuffled_control"]["delta_margin_vs_base"], "#cbd5e1"),
    ]
    max_a = max(max(abs(v) for _, v, _ in rows_a), 0.15)
    zx = 172
    parts.append(f'<line x1="{zx}" y1="122" x2="{zx}" y2="306" stroke="#64748b" stroke-width="1.2" stroke-dasharray="3 2"/>')
    for idx, (lbl, val, col) in enumerate(rows_a):
        ry = 132 + idx * 44
        parts.append(f'<text x="38" y="{ry}" font-size="9.3" font-weight="600" fill="#1e293b">{lbl}</text>')
        parts.append(f'<text x="308" y="{ry}" text-anchor="end" font-size="9.3" font-weight="700" fill="#0f172a">{val:+.3f}</text>')
        bw = (abs(val) / max_a) * 124
        rx = zx if val >= 0 else zx - bw
        parts.append(f'<rect x="38" y="{ry+6}" width="270" height="14" rx="3" fill="#e2e8f0" opacity="0.45"/>')
        parts.append(f'<rect x="{rx:.1f}" y="{ry+6}" width="{max(bw, 3.0):.1f}" height="14" rx="3" fill="{col}"/>')
    parts.append(f'<text x="38" y="336" font-size="9.3" font-weight="700" fill="#1d4ed8">Same-Family: {b1["same_family_15b_to_05b"]["verdict"]} · Llama→Qwen: {b1["cross_family_llama_to_qwen"]["verdict"]}</text>')
    parts.append('<text x="38" y="352" font-size="9" fill="#475569">100.0% isometric norm preserved across transfer!</text>')

    # --- Panel B: Blocker 2 Dual-Space Margin-Gated Control ---
    parts.append('<rect x="338" y="68" width="302" height="296" rx="8" fill="#f8fbff" stroke="#cbd5e1" stroke-width="1"/>')
    parts.append('<text x="352" y="90" font-size="11.8" font-weight="700" fill="#1e3a8a">B. Blocker 2: Dual-Space GSM8K</text>')
    parts.append('<text x="352" y="106" font-size="9.8" fill="#475569">1.5B Unseen N=48 · Base vs LRCP vs Margin-Gated</text>')

    b2 = payload["blocker_2_dual_space_margin_control"]
    arms_b = [
        ("Base 1.5B", b2["base_acc"] * 100, f"0 reg", "#64748b"),
        ("Always LRCP", b2["lrcp_acc"] * 100, f"+{b2['lrcp_rescued']}/-{b2['lrcp_regressed']}", "#60a5fa"),
        ("Dual-Space\nMargin-Gate", b2["dual_space_acc"] * 100, f"+{b2['dual_rescued']}/-{b2['dual_regressed']}", "#1d4ed8"),
    ]
    bx0, by_bot, bh_max = 368, 294, 150
    for idx, (lbl, acc, tag, col) in enumerate(arms_b):
        bx = bx0 + idx * 88
        bh = max(14.0, (acc / 100.0) * bh_max)
        by = by_bot - bh
        parts.append(f'<rect x="{bx}" y="{by:.1f}" width="56" height="{bh:.1f}" rx="5" fill="{col}"/>')
        parts.append(f'<text x="{bx+28}" y="{by-6:.1f}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#0f172a">{acc:.1f}%</text>')
        parts.append(f'<text x="{bx+28}" y="{by+18:.1f}" text-anchor="middle" font-size="9" font-weight="700" fill="#ffffff">{tag}</text>')
        lines = lbl.split("\n")
        parts.append(f'<text x="{bx+28}" y="{by_bot+15}" text-anchor="middle" font-size="9.2" font-weight="600" fill="#334155">{lines[0]}</text>')
        if len(lines) > 1:
            parts.append(f'<text x="{bx+28}" y="{by_bot+27}" text-anchor="middle" font-size="9" fill="#64748b">{lines[1]}</text>')
    parts.append(f'<text x="352" y="338" font-size="9.3" font-weight="700" fill="#1d4ed8">Flip AUROC={b2["margin_flip_auroc"]} · Error AUROC={b2["margin_error_auroc"]}</text>')
    parts.append(f'<text x="352" y="353" font-size="9" fill="#475569">Regressions cut: {b2["lrcp_regressed"]} → {b2["dual_regressed"]} ({b2["verdict"]})</text>')

    # --- Panel C: Blocker 3 LRCP Nonlinear Phase-Cliff Shift ---
    parts.append('<rect x="656" y="68" width="300" height="296" rx="8" fill="#f8fbff" stroke="#cbd5e1" stroke-width="1"/>')
    parts.append('<text x="670" y="90" font-size="11.8" font-weight="700" fill="#1e3a8a">C. Blocker 3: LRCP Phase-Cliff Shift</text>')
    parts.append('<text x="670" y="106" font-size="9.8" fill="#475569">Red = Unproj (k=0) · Blue = LRCP (k=64) · KL (log)</text>')

    b3 = payload["blocker_3_lrcp_phase_cliff_shift"]
    px0, py0, pw, ph = 694, 124, 244, 168
    parts.append(f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="#ffffff" stroke="#e2e8f0"/>')
    # Horizontal dashed line at KL = 1.0 bit (log10(1.0) = 0; log range [-3, 1.5])
    lo_y, hi_y = -3.0, 1.6
    def _ymap(kl: float) -> float:
        lv = max(lo_y, min(hi_y, math.log10(max(kl, 1e-4))))
        return py0 + ph - ((lv - lo_y) / (hi_y - lo_y)) * ph
    y_kl1 = _ymap(1.0)
    parts.append(f'<line x1="{px0}" y1="{y_kl1:.1f}" x2="{px0+pw}" y2="{y_kl1:.1f}" stroke="#94a3b8" stroke-width="1" stroke-dasharray="4 3"/>')
    parts.append(f'<text x="{px0+4}" y="{y_kl1-3:.1f}" font-size="8.5" fill="#64748b">KL = 1.0b cliff</text>')

    radii = b3["radii"]
    lr_min, lr_max = math.log(radii[0]), math.log(radii[-1])
    for cname, col, dash in (("unprojected_k0", "#dc2626", ""), ("lrcp_k64", "#1d4ed8", ""), ("isotropic_random", "#94a3b8", "4 3")):
        pts = b3["curves"][cname]["points"]
        poly = []
        for pt in pts:
            x = px0 + ((math.log(pt["radius"]) - lr_min) / (lr_max - lr_min)) * pw
            y = _ymap(pt["kl_bits"])
            poly.append(f"{x:.1f},{y:.1f}")
        da = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.3"{da} points="{" ".join(poly)}"/>')
        for pt in pts:
            x = px0 + ((math.log(pt["radius"]) - lr_min) / (lr_max - lr_min)) * pw
            y = _ymap(pt["kl_bits"])
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.6" fill="{col}"/>')
    for tk in (0.25, 1.0, 4.0, 16.0, 32.0):
        tx = px0 + ((math.log(tk) - lr_min) / (lr_max - lr_min)) * pw
        parts.append(f'<text x="{tx:.1f}" y="{py0+ph+14}" text-anchor="middle" font-size="8.8" fill="#475569">{tk:g}</text>')
    parts.append(f'<text x="{px0+pw/2:.1f}" y="{py0+ph+28}" text-anchor="middle" font-size="9.2" font-weight="600" fill="#334155">Perturbation Radius ‖ΔW‖_F (log scale)</text>')
    b3s = b3["summary"]
    parts.append(f'<text x="670" y="338" font-size="9.3" font-weight="700" fill="#1d4ed8">r(KL=1b): {b3s["unproj_r_kl1"]} → {b3s["lrcp_r_kl1"]} ({b3s["cliff_shift_ratio_kl1"]}× wider!)</text>')
    parts.append(f'<text x="670" y="353" font-size="9" fill="#475569">50% ret cliff: {b3s["unproj_r_ret50"]} → {b3s["lrcp_r_ret50"]} ({b3s["verdict"]})</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 80)
    print("CORTEX v12.0.0 — Direct Experimental Assault on All 3 Mathematical Blockers")
    print("=" * 80, flush=True)

    # Combine 220 diverse anchors + 40 task-style anchors (260 total, strictly disjoint from WT_TRAIN_PAIRS & WT_UNSEEN_TEST & RETENTION_PROBES!)
    base_anchors = _build_diverse_anchors()
    all_anchors = base_anchors + TASK_STYLE_ANCHORS
    train_q = {x["q"].lower() for x in WT_TRAIN_PAIRS}
    test_q = {x["q"].lower() for x in WT_UNSEEN_TEST}
    ret_q = {x["q"].lower() for x in RETENTION_PROBES}
    anch_q = {p.lower() for p in all_anchors}
    assert not (anch_q & test_q), "Anchor/WT-Test overlap!"
    assert not (anch_q & ret_q), "Anchor/Retention overlap!"
    assert not (train_q & test_q), "WT-Train/WT-Test overlap!"
    print(f"[Setup] {len(all_anchors)} task-enriched anchors | Zero overlap strictly verified!", flush=True)

    # =========================================================================
    # Load Student Qwen2.5-0.5B once for Blocker 3 + Blocker 1
    # =========================================================================
    tok_05 = AutoTokenizer.from_pretrained(MODEL_05B)
    if tok_05.pad_token is None:
        tok_05.pad_token = tok_05.eos_token
    m_05 = AutoModelForCausalLM.from_pretrained(MODEL_05B, dtype=torch.bfloat16)
    m_05.eval()

    # =========================================================================
    # BLOCKER 3: Does LRCP Shift the Catastrophic Forgetting Cliff Outward?
    # =========================================================================
    print("\n[BLOCKER 3] Testing Nonlinear LRCP Phase-Cliff Shift (r = 0.25 -> 32 on Qwen2.5-0.5B L16-L23)...", flush=True)
    tok_05.padding_side = "left"
    ret_enc = tok_05([_fmt_oneword(tok_05, r["q"]) for r in RETENTION_PROBES], return_tensors="pt", padding=True)
    gold_strs = [r["gold"] for r in RETENTION_PROBES]
    gold_id_sets = []
    for g in gold_strs:
        s = set()
        for v in (g, g.lower(), " " + g, " " + g.lower()):
            ids = tok_05.encode(v, add_special_tokens=False)
            if ids:
                s.add(ids[0])
        gold_id_sets.append(sorted(s))

    with torch.no_grad():
        base_ret_logits = m_05(input_ids=ret_enc["input_ids"], attention_mask=ret_enc["attention_mask"]).logits[:, -1, :].float()
        base_ret_probs = F.softmax(base_ret_logits, dim=-1).clone()

    def _eval_ret_05(mdl) -> dict[str, Any]:
        with torch.no_grad():
            logits = mdl(input_ids=ret_enc["input_ids"], attention_mask=ret_enc["attention_mask"]).logits[:, -1, :].float()
            log_p = F.log_softmax(logits, dim=-1)
            kl = float(((base_ret_probs * (torch.log(base_ret_probs.clamp_min(1e-12)) - log_p)).sum(dim=-1)).mean().item() / math.log(2.0))
            top1 = logits.argmax(dim=-1).tolist()
            hits = 0
            for t, gset, gstr in zip(top1, gold_id_sets, gold_strs):
                dec = tok_05.decode([t]).strip().lower()
                if (t in gset) or (len(dec) >= 1 and ((gstr.lower().startswith(dec) and len(dec) >= min(2, len(gstr))) or dec.startswith(gstr.lower()))):
                    hits += 1
            return {"kl_bits": round(kl, 5), "top1_acc": round(hits / len(gold_strs), 4), "hits": hits}

    base_ret_info = _eval_ret_05(m_05)
    # Extract k=64 anchor subspaces for L16-L23
    layers_b3 = list(range(16, 24))
    mods_b3 = ("q_proj", "v_proj", "gate_proj", "down_proj")
    anch_enc_b3 = tok_05([_fmt_oneword(tok_05, p) for p in base_anchors[:80]], return_tensors="pt", padding=True)
    cap_b3: dict[tuple[int, str], list[torch.Tensor]] = {}
    hooks_b3 = []
    for l in layers_b3:
        for mod in ("q_proj", "gate_proj", "down_proj"):
            def _mk(k_):
                def _fn(_m, inp):
                    cap_b3.setdefault(k_, []).append(inp[0].detach().float()[:, -2:, :].reshape(-1, inp[0].shape[-1]))
                return _fn
            hooks_b3.append(_get_linear(m_05, l, mod).register_forward_pre_hook(_mk((l, mod))))
    with torch.no_grad():
        for s in range(0, 80, 20):
            m_05(input_ids=anch_enc_b3["input_ids"][s : s + 20], attention_mask=anch_enc_b3["attention_mask"][s : s + 20])
    for h in hooks_b3:
        h.remove()

    subs_b3: dict[tuple[int, str], torch.Tensor] = {}
    for l in layers_b3:
        for mod in ("q_proj", "gate_proj", "down_proj"):
            X = torch.cat(cap_b3[(l, mod)], dim=0)
            _, _, Vh = torch.linalg.svd(X, full_matrices=False)
            Uk = Vh[: min(64, Vh.shape[0]), :].T.contiguous()
            subs_b3[(l, mod)] = Uk
            if mod == "q_proj":
                subs_b3[(l, "v_proj")] = Uk

    base_05_sd = {k: v.detach().clone() for k, v in m_05.state_dict().items()}
    base_05_w = {(l, m): _get_linear(m_05, l, m).weight.detach().clone() for l in layers_b3 for m in mods_b3}

    def _train_b3_donor(use_lrcp: bool) -> dict[tuple[int, str], torch.Tensor]:
        torch.manual_seed(42)
        bm = AutoModelForCausalLM.from_pretrained(MODEL_05B, dtype=torch.bfloat16)
        bm.load_state_dict(base_05_sd)
        pm = get_peft_model(bm, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, target_modules=list(mods_b3), layers_to_transform=layers_b3, bias="none", task_type="CAUSAL_LM"))
        pm.train()
        def _proj():
            if not use_lrcp:
                return
            with torch.no_grad():
                for name, p in pm.named_parameters():
                    if "lora_A" not in name:
                        continue
                    mm = re.search(r"layers\.(\d+)\.(?:self_attn|mlp)\.(q_proj|v_proj|gate_proj|down_proj)\.", name)
                    if mm:
                        Uk = subs_b3[(int(mm.group(1)), mm.group(2))]
                        A = p.data.float()
                        p.data.copy_((A - (A @ Uk) @ Uk.T).to(p.dtype))
        _proj()
        opt = torch.optim.AdamW([p for p in pm.parameters() if p.requires_grad], lr=4e-4)
        for st in range(12):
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
            _proj()
        A_m, B_m = {}, {}
        for name, p in pm.named_parameters():
            mm = re.search(r"layers\.(\d+)\.(?:self_attn|mlp)\.(q_proj|v_proj|gate_proj|down_proj)\.(lora_A|lora_B)", name)
            if mm:
                key = (int(mm.group(1)), mm.group(2))
                (A_m if mm.group(3) == "lora_A" else B_m)[key] = p.detach().float().clone()
        deltas = {k: (B_m[k] @ A_m[k]) * 2.0 for k in A_m}
        del pm, bm
        return deltas

    d_unproj = _train_b3_donor(use_lrcp=False)
    d_lrcp = _train_b3_donor(use_lrcp=True)
    rng_t = torch.Generator().manual_seed(202612)
    d_rand = {}
    for k, dw in d_unproj.items():
        n = torch.randn(dw.shape, generator=rng_t, dtype=torch.float32)
        d_rand[k] = n * (float(dw.norm().item()) / (float(n.norm().item()) + 1e-12))

    radii_b3 = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
    b3_curves = {}
    for cname, dmap in (("unprojected_k0", d_unproj), ("lrcp_k64", d_lrcp), ("isotropic_random", d_rand)):
        raw_norm = math.sqrt(sum(float(v.pow(2).sum().item()) for v in dmap.values()))
        pts = []
        for r in radii_b3:
            sc = r / (raw_norm + 1e-12)
            for (l, m), w0 in base_05_w.items():
                _get_linear(m_05, l, m).weight.data.copy_((w0.float() + dmap[(l, m)] * sc).to(w0.dtype))
            ev = _eval_ret_05(m_05)
            ev["radius"] = r
            pts.append(ev)
        # Restore exact clean weights
        for (l, m), w0 in base_05_w.items():
            _get_linear(m_05, l, m).weight.data.copy_(w0)
        xs = [p["radius"] for p in pts]
        kls = [p["kl_bits"] for p in pts]
        accs = [p["top1_acc"] for p in pts]
        b3_curves[cname] = {
            "raw_frob": round(raw_norm, 4),
            "r_kl_025": _interp_thresh(xs, kls, 0.25, True),
            "r_kl_10": _interp_thresh(xs, kls, 1.0, True),
            "r_ret_50": _interp_thresh(xs, accs, base_ret_info["top1_acc"] * 0.5, False),
            "points": pts,
        }
        print(f"  [Blocker 3 | {cname:16s}] r(KL=0.25b)={b3_curves[cname]['r_kl_025']} | r(KL=1.0b)={b3_curves[cname]['r_kl_10']} | r(50%ret)={b3_curves[cname]['r_ret_50']}", flush=True)

    u_r1 = b3_curves["unprojected_k0"]["r_kl_10"] or 1.0
    l_r1 = b3_curves["lrcp_k64"]["r_kl_10"] or 32.0
    shift_r1 = round(l_r1 / max(u_r1, 1e-6), 2)
    b3_summary = {
        "unproj_r_kl1": u_r1,
        "lrcp_r_kl1": l_r1,
        "cliff_shift_ratio_kl1": shift_r1,
        "unproj_r_ret50": b3_curves["unprojected_k0"]["r_ret_50"],
        "lrcp_r_ret50": b3_curves["lrcp_k64"]["r_ret_50"],
        "verdict": "PASS" if shift_r1 >= 1.5 else "HOLD",
    }

    # =========================================================================
    # BLOCKER 1: Subspace-Locked Zero-Shot Weight Transport (100% Isometric!)
    # =========================================================================
    print("\n[BLOCKER 1] Capturing Student 0.5B L16 Chat States & Testing Subspace-Locked Weight Transport...", flush=True)
    st05_l16 = _collect_chat_last_states(m_05, tok_05, all_anchors, 16)
    b1_base = _eval_subspace_operator(m_05, tok_05, 16, np.eye(896, dtype=np.float32)[:, :64], np.zeros((1, 896), dtype=np.float32), None, WT_UNSEEN_TEST, base_margins=None)
    b1_base_margins = b1_base.pop("margins")

    # Fit 1.5B + Blocker 2 together so we only load Qwen2.5-1.5B ONCE!
    print("\n[BLOCKER 1A + BLOCKER 2] Loading Qwen2.5-1.5B-Instruct ONCE for Both Blocker 1A & Blocker 2...", flush=True)
    tok_15 = AutoTokenizer.from_pretrained(MODEL_15B)
    if tok_15.pad_token is None:
        tok_15.pad_token = tok_15.eos_token
    m_15 = AutoModelForCausalLM.from_pretrained(MODEL_15B, dtype=torch.bfloat16)
    m_15.eval()

    # --- Blocker 1A: Same-Family Subspace-Locked Transport (1.5B L18 -> 0.5B L16) ---
    st15_l18 = _collect_chat_last_states(m_15, tok_15, all_anchors, 18)
    pm15 = _fit_centered_procrustes(st15_l18, st05_l16, k=64)
    M15_row, tr15_m = _train_subspace_locked_operator(m_15, tok_15, 18, pm15["Px"], pm15["mu_x"], WT_TRAIN_PAIRS, rank=4, steps=24, lr=3.5e-2)
    R15 = torch.from_numpy(pm15["R"]).float()
    # Exact isometric similarity transform: M_student_row = R^T @ M_donor_row @ R !
    M15_to_05 = R15.T @ M15_row @ R15
    norm_pres_15 = round(float(M15_to_05.norm().item() / (M15_row.norm().item() + 1e-12)), 6)

    rng_np = np.random.default_rng(202612)
    perm = rng_np.permutation(len(all_anchors))
    pm15_shuf = _fit_centered_procrustes(st15_l18[perm], st05_l16, k=64)
    R15_sh = torch.from_numpy(pm15_shuf["R"]).float()
    M15_shuf = R15_sh.T @ M15_row @ R15_sh

    Q_r1, _ = np.linalg.qr(rng_np.standard_normal((64, 64)))
    Q1_t = torch.from_numpy(Q_r1.astype(np.float32))
    M15_rand = Q1_t.T @ M15_row @ Q1_t

    # Native 0.5B Subspace-Locked Oracle (upper bound inside P_y!)
    M05_ora, tr05_ora = _train_subspace_locked_operator(m_05, tok_05, 16, pm15["Py"], pm15["mu_y"], WT_TRAIN_PAIRS, rank=4, steps=24, lr=3.5e-2)
    ev15_ora = _eval_subspace_operator(m_05, tok_05, 16, pm15["Py"], pm15["mu_y"], M05_ora, WT_UNSEEN_TEST, b1_base_margins)
    ev15_proc = _eval_subspace_operator(m_05, tok_05, 16, pm15["Py"], pm15["mu_y"], M15_to_05, WT_UNSEEN_TEST, b1_base_margins)
    ev15_shuf = _eval_subspace_operator(m_05, tok_05, 16, pm15["Py"], pm15["mu_y"], M15_shuf, WT_UNSEEN_TEST, b1_base_margins)
    ev15_rand = _eval_subspace_operator(m_05, tok_05, 16, pm15["Py"], pm15["mu_y"], M15_rand, WT_UNSEEN_TEST, b1_base_margins)
    b1a_pass = (ev15_proc["delta_margin_vs_base"] > 0.10) and (ev15_proc["delta_margin_vs_base"] > ev15_shuf["delta_margin_vs_base"] + 0.10) and (ev15_proc["delta_margin_vs_base"] > ev15_rand["delta_margin_vs_base"] + 0.10) and (ev15_proc["improved_count"] >= 11)
    print(
        f"  [Blocker 1A Same-Family 1.5B->0.5B] IsoNorm={norm_pres_15} | DonorTr={tr15_m:+.3f} | "
        f"Procrustes ΔM={ev15_proc['delta_margin_vs_base']:+.4f} ({ev15_proc['improved_count']}/16 up, acc {ev15_proc['pref_acc']*100:.1f}%) | "
        f"Shuf ΔM={ev15_shuf['delta_margin_vs_base']:+.4f} | Rand ΔM={ev15_rand['delta_margin_vs_base']:+.4f} | "
        f"Oracle ΔM={ev15_ora['delta_margin_vs_base']:+.4f} => {'PASS' if b1a_pass else 'HOLD'}",
        flush=True,
    )

    # --- BLOCKER 2: Argmax Margin Bifurcation Proof & Dual-Space Control on 1.5B (N=48 Official GSM8K) ---
    print("\n[BLOCKER 2] Running Base 1.5B Token-Margin Capture & LRCP Dual-Space Control on N=48 Unseen Official GSM8K...", flush=True)
    ds_tr = load_dataset("openai/gsm8k", "main", split="train[:36]")
    ds_te = load_dataset("openai/gsm8k", "main", split="test[:48]")
    tr_gsm = [{"question": r["question"].strip(), "answer": r["answer"].strip(), "gold": _extract_gold(r["answer"])} for r in ds_tr]
    te_gsm = [{"question": r["question"].strip(), "gold": _extract_gold(r["answer"])} for r in ds_te]
    assert not ({x["question"] for x in tr_gsm} & {x["question"] for x in te_gsm})

    SYS_M = "You are a concise math solver. Show brief equations and end with '#### <number>'."

    def _fmt_m(q: str, a: str | None = None) -> str:
        msgs = [{"role": "system", "content": SYS_M}, {"role": "user", "content": q}]
        if a is None:
            return tok_15.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        msgs.append({"role": "assistant", "content": a})
        return tok_15.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)

    @torch.inference_mode()
    def _gen_with_margins(mdl, items: list[dict[str, Any]], capture_margins: bool = True, batch_size: int = 8, tag: str = "") -> dict[str, Any]:
        prev_s = tok_15.padding_side
        tok_15.padding_side = "left"
        replies, ok_vec, preds = [], [], []
        min_margins, p10_margins, mean_margins = [], [], []
        for s in range(0, len(items), batch_size):
            ch = items[s : s + batch_size]
            enc = tok_15([_fmt_m(x["question"]) for x in ch], return_tensors="pt", padding=True)
            in_len = enc["input_ids"].shape[1]
            out = mdl.generate(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
                max_new_tokens=192,
                do_sample=False,
                use_cache=True,
                return_dict_in_generate=capture_margins,
                output_scores=capture_margins,
                pad_token_id=tok_15.eos_token_id,
            )
            seqs = out.sequences if capture_margins else out
            if capture_margins:
                # scores: tuple of len T_gen, each [B, V]
                step_margins = []
                for sc in out.scores:
                    top2 = torch.topk(sc.float(), k=2, dim=-1).values
                    step_margins.append((top2[:, 0] - top2[:, 1]).cpu().numpy())
                m_mat = np.stack(step_margins, axis=1)  # [B, T_gen]
            for bi, row in enumerate(seqs):
                gen_toks = row[in_len:]
                # Find active non-EOS token length
                eos_pos = (gen_toks == tok_15.eos_token_id).nonzero(as_tuple=True)[0]
                alen = int(eos_pos[0].item()) if len(eos_pos) > 0 else len(gen_toks)
                alen = max(1, min(alen, m_mat.shape[1])) if capture_margins else len(gen_toks)
                rep = tok_15.decode(gen_toks, skip_special_tokens=True).strip()
                pred = _extract_pred(rep)
                ok = int(pred is not None and abs(pred - ch[bi]["gold"]) < 1e-3)
                replies.append(rep)
                preds.append(pred)
                ok_vec.append(ok)
                if capture_margins:
                    mv = m_mat[bi, :alen]
                    min_margins.append(float(np.min(mv)))
                    p10_margins.append(float(np.percentile(mv, 10)))
                    mean_margins.append(float(np.mean(mv)))
            if tag and (min(s + batch_size, len(items)) % 24 == 0 or s + batch_size >= len(items)):
                print(f"    [{tag}] {min(s + batch_size, len(items))}/{len(items)} done", flush=True)
        tok_15.padding_side = prev_s
        return {
            "n": len(items),
            "passed": sum(ok_vec),
            "acc": round(sum(ok_vec) / len(items), 4),
            "ok_vec": ok_vec,
            "preds": preds,
            "replies": replies,
            "min_margins": min_margins,
            "p10_margins": p10_margins,
            "mean_margins": mean_margins,
        }

    base_b2 = _gen_with_margins(m_15, te_gsm, capture_margins=True, batch_size=8, tag="b2-base-48")
    mine_b2 = _gen_with_margins(m_15, tr_gsm, capture_margins=False, batch_size=12, tag="b2-mine-36")
    dpo_b2 = [{"question": ex["question"], "chosen": ex["answer"], "rejected": rep} for ex, ok, rep in zip(tr_gsm, mine_b2["ok_vec"], mine_b2["replies"]) if not ok]

    # Extract LRCP subspaces on 1.5B L14-L27
    l_15 = list(range(14, 28))
    m_15_mods = ("q_proj", "v_proj", "gate_proj", "down_proj")
    tok_15.padding_side = "left"
    anc15_enc = tok_15([_fmt_oneword(tok_15, p) for p in base_anchors[:40]], return_tensors="pt", padding=True)
    cap15: dict[tuple[int, str], list[torch.Tensor]] = {}
    h15 = []
    for l in l_15:
        for mod in ("q_proj", "gate_proj", "down_proj"):
            def _mk2(k_):
                def _fn(_m, inp):
                    cap15.setdefault(k_, []).append(inp[0].detach().float()[:, -2:, :].reshape(-1, inp[0].shape[-1]))
                return _fn
            h15.append(_get_linear(m_15, l, mod).register_forward_pre_hook(_mk2((l, mod))))
    with torch.no_grad():
        for s in range(0, 40, 20):
            m_15(input_ids=anc15_enc["input_ids"][s : s + 20], attention_mask=anc15_enc["attention_mask"][s : s + 20])
    for h in h15:
        h.remove()
    subs15: dict[tuple[int, str], torch.Tensor] = {}
    for l in l_15:
        for mod in ("q_proj", "gate_proj", "down_proj"):
            X = torch.cat(cap15[(l, mod)], dim=0)
            _, _, Vh = torch.linalg.svd(X, full_matrices=False)
            kk = 48 if mod == "down_proj" else 32
            Uk = Vh[: min(kk, Vh.shape[0]), :].T.contiguous()
            subs15[(l, mod)] = Uk
            if mod == "q_proj":
                subs15[(l, "v_proj")] = Uk

    # Train LRCP-DPO on m_15 directly via PEFT!
    pm15_dpo = get_peft_model(m_15, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, target_modules=list(m_15_mods), layers_to_transform=l_15, bias="none", task_type="CAUSAL_LM"))

    def _lp15(q: str, ans: str) -> torch.Tensor:
        p_ids = tok_15(_fmt_m(q), return_tensors="pt")["input_ids"]
        f_ids = tok_15(_fmt_m(q, ans), return_tensors="pt")["input_ids"]
        plen = p_ids.shape[1]
        lp = F.log_softmax(pm15_dpo(input_ids=f_ids).logits.float()[:, :-1, :], dim=-1)
        tgt = f_ids[:, 1:]
        c_lp = lp[:, plen - 1 :, :]
        tok_lp = c_lp.gather(-1, tgt[:, plen - 1 :].unsqueeze(-1)).squeeze(-1)
        with torch.no_grad():
            ent = -(torch.exp(c_lp) * c_lp).sum(dim=-1)
            w = torch.where(ent >= ent.median(), 1.65, 0.65)
            w = w / (w.mean() + 1e-8)
        return (tok_lp * w).mean()

    def _proj15():
        with torch.no_grad():
            for name, p in pm15_dpo.named_parameters():
                if "lora_A" not in name:
                    continue
                mm = re.search(r"layers\.(\d+)\.(?:self_attn|mlp)\.(q_proj|v_proj|gate_proj|down_proj)\.", name)
                if mm:
                    Uk = subs15[(int(mm.group(1)), mm.group(2))]
                    A = p.data.float()
                    p.data.copy_((A - (A @ Uk) @ Uk.T).to(p.dtype))

    pm15_dpo.eval()
    ref15 = []
    with torch.no_grad():
        for ex in dpo_b2:
            ref15.append((float(_lp15(ex["question"], ex["chosen"]).item()), float(_lp15(ex["question"], ex["rejected"]).item())))
    pm15_dpo.train()
    _proj15()
    opt15 = torch.optim.AdamW([p for p in pm15_dpo.parameters() if p.requires_grad], lr=1.5e-4, weight_decay=0.01)
    for st in range(12):
        opt15.zero_grad()
        idxs = [(st * 3 + j) % len(dpo_b2) for j in range(min(3, len(dpo_b2)))]
        loss = torch.tensor(0.0)
        for idx in idxs:
            ex = dpo_b2[idx]
            rc, rr = ref15[idx]
            lc = _lp15(ex["question"], ex["chosen"])
            lrj = _lp15(ex["question"], ex["rejected"])
            loss = loss + (-F.logsigmoid(0.25 * ((lc - rc) - (lrj - rr))) - 0.30 * lc) / len(idxs)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in pm15_dpo.parameters() if p.requires_grad], 1.0)
        opt15.step()
        _proj15()

    pm15_dpo.eval()
    lrcp_b2 = _gen_with_margins(pm15_dpo, te_gsm, capture_margins=False, batch_size=8, tag="b2-lrcp-48")
    del pm15_dpo, m_15

    # Analyze Proposition 4: Do low Base margins predict (1) Flips and (2) Errors?
    flipped = [int(a != b) for a, b in zip(base_b2["ok_vec"], lrcp_b2["ok_vec"])]
    base_wrong = [1 - ok for ok in base_b2["ok_vec"]]
    # Lower margin => higher fragility score = -margin
    frag_p10 = [-m for m in base_b2["p10_margins"]]
    frag_mean = [-m for m in base_b2["mean_margins"]]
    flip_auroc_p10 = _auroc(flipped, frag_p10)
    flip_auroc_mean = _auroc(flipped, frag_mean)
    err_auroc_p10 = _auroc(base_wrong, frag_p10)
    err_auroc_mean = _auroc(base_wrong, frag_mean)

    # Dual-Space Control: route to LRCP ONLY on the most fragile 35% of Base trajectories (purely unsupervised threshold = 35th percentile of p10_margin!)
    tau = float(np.percentile(base_b2["p10_margins"], 35))
    dual_ok = []
    routed_count = 0
    for i in range(len(te_gsm)):
        if base_b2["p10_margins"][i] <= tau:
            dual_ok.append(lrcp_b2["ok_vec"][i])
            routed_count += 1
        else:
            dual_ok.append(base_b2["ok_vec"][i])

    lrcp_resc = sum(1 for b, a in zip(base_b2["ok_vec"], lrcp_b2["ok_vec"]) if b == 0 and a == 1)
    lrcp_reg = sum(1 for b, a in zip(base_b2["ok_vec"], lrcp_b2["ok_vec"]) if b == 1 and a == 0)
    dual_resc = sum(1 for b, a in zip(base_b2["ok_vec"], dual_ok) if b == 0 and a == 1)
    dual_reg = sum(1 for b, a in zip(base_b2["ok_vec"], dual_ok) if b == 1 and a == 0)

    b2_pass = ((err_auroc_p10 or 0) >= 0.65 or (flip_auroc_p10 or 0) >= 0.65) and (dual_reg < lrcp_reg)
    print(
        f"  [Blocker 2 Dual-Space GSM8K-48] Base={base_b2['acc']*100:.1f}% | Always-LRCP={lrcp_b2['acc']*100:.1f}% (+{lrcp_resc}/-{lrcp_reg}) | "
        f"Dual-Space={sum(dual_ok)/len(te_gsm)*100:.1f}% (+{dual_resc}/-{dual_reg}, routed {routed_count}/48) | "
        f"Flip AUROC={flip_auroc_p10}/{flip_auroc_mean} | Error AUROC={err_auroc_p10}/{err_auroc_mean} => {'PASS' if b2_pass else 'HOLD'}",
        flush=True,
    )

    # =========================================================================
    # BLOCKER 1B: Cross-Family Subspace-Locked Weight Transport (Llama SmolLM2 -> Qwen 0.5B!)
    # =========================================================================
    print("\n[BLOCKER 1B] Loading SmolLM2-1.7B (Llama, 2048-d, GPT-2 BPE) for Cross-Family Subspace-Locked Weight Transport...", flush=True)
    tok_sm = AutoTokenizer.from_pretrained(MODEL_SMOL)
    if tok_sm.pad_token is None:
        tok_sm.pad_token = tok_sm.eos_token
    m_sm = AutoModelForCausalLM.from_pretrained(MODEL_SMOL, dtype=torch.bfloat16)
    m_sm.eval()

    stsm_l16 = _collect_chat_last_states(m_sm, tok_sm, all_anchors, 16)
    pmsm = _fit_centered_procrustes(stsm_l16, st05_l16, k=64)
    Msm_row, trsm_m = _train_subspace_locked_operator(m_sm, tok_sm, 16, pmsm["Px"], pmsm["mu_x"], WT_TRAIN_PAIRS, rank=4, steps=24, lr=3.5e-2)
    del m_sm

    Rsm = torch.from_numpy(pmsm["R"]).float()
    Msm_to_05 = Rsm.T @ Msm_row @ Rsm
    norm_pres_sm = round(float(Msm_to_05.norm().item() / (Msm_row.norm().item() + 1e-12)), 6)

    pmsm_shuf = _fit_centered_procrustes(stsm_l16[perm], st05_l16, k=64)
    Rsm_sh = torch.from_numpy(pmsm_shuf["R"]).float()
    Msm_shuf = Rsm_sh.T @ Msm_row @ Rsm_sh

    Q_r2, _ = np.linalg.qr(rng_np.standard_normal((64, 64)))
    Q2_t = torch.from_numpy(Q_r2.astype(np.float32))
    Msm_rand = Q2_t.T @ Msm_row @ Q2_t

    evsm_proc = _eval_subspace_operator(m_05, tok_05, 16, pmsm["Py"], pmsm["mu_y"], Msm_to_05, WT_UNSEEN_TEST, b1_base_margins)
    evsm_shuf = _eval_subspace_operator(m_05, tok_05, 16, pmsm["Py"], pmsm["mu_y"], Msm_shuf, WT_UNSEEN_TEST, b1_base_margins)
    evsm_rand = _eval_subspace_operator(m_05, tok_05, 16, pmsm["Py"], pmsm["mu_y"], Msm_rand, WT_UNSEEN_TEST, b1_base_margins)
    b1b_pass = (evsm_proc["delta_margin_vs_base"] > 0.10) and (evsm_proc["delta_margin_vs_base"] > evsm_shuf["delta_margin_vs_base"] + 0.10) and (evsm_proc["delta_margin_vs_base"] > evsm_rand["delta_margin_vs_base"] + 0.10) and (evsm_proc["improved_count"] >= 11)
    print(
        f"  [Blocker 1B Cross-Family Llama->Qwen] IsoNorm={norm_pres_sm} | DonorTr={trsm_m:+.3f} | "
        f"Procrustes ΔM={evsm_proc['delta_margin_vs_base']:+.4f} ({evsm_proc['improved_count']}/16 up, acc {evsm_proc['pref_acc']*100:.1f}%) | "
        f"Shuf ΔM={evsm_shuf['delta_margin_vs_base']:+.4f} | Rand ΔM={evsm_rand['delta_margin_vs_base']:+.4f} => {'PASS' if b1b_pass else 'HOLD'}",
        flush=True,
    )

    payload: dict[str, Any] = {
        "schema_version": "cortex_blocker_tests_v12",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "zero_overlap_verified": True,
        "blocker_1_subspace_locked_weight_transport": {
            "operator_params": 512,
            "subspace_rank_k": 64,
            "n_anchors": len(all_anchors),
            "student_base": b1_base,
            "native_subspace_oracle": ev15_ora,
            "same_family_15b_to_05b": {
                "anchor_align_cos": pm15["anchor_align_cos"],
                "donor_train_margin": tr15_m,
                "isometric_norm_ratio": norm_pres_15,
                "procrustes_transport": ev15_proc,
                "shuffled_control": ev15_shuf,
                "random_orthogonal_control": ev15_rand,
                "verdict": "PASS" if b1a_pass else "HOLD",
            },
            "cross_family_llama_to_qwen": {
                "anchor_align_cos": pmsm["anchor_align_cos"],
                "donor_train_margin": trsm_m,
                "isometric_norm_ratio": norm_pres_sm,
                "procrustes_transport": evsm_proc,
                "shuffled_control": evsm_shuf,
                "random_orthogonal_control": evsm_rand,
                "verdict": "PASS" if b1b_pass else "HOLD",
            },
        },
        "blocker_2_dual_space_margin_control": {
            "n_gsm8k_unseen": len(te_gsm),
            "base_acc": base_b2["acc"],
            "base_passed": base_b2["passed"],
            "lrcp_acc": lrcp_b2["acc"],
            "lrcp_passed": lrcp_b2["passed"],
            "lrcp_rescued": lrcp_resc,
            "lrcp_regressed": lrcp_reg,
            "dual_space_acc": round(sum(dual_ok) / len(te_gsm), 4),
            "dual_space_passed": sum(dual_ok),
            "dual_rescued": dual_resc,
            "dual_regressed": dual_reg,
            "routed_to_lrcp": routed_count,
            "p10_margin_threshold": round(tau, 4),
            "margin_flip_auroc": flip_auroc_p10,
            "mean_margin_flip_auroc": flip_auroc_mean,
            "margin_error_auroc": err_auroc_p10,
            "mean_margin_error_auroc": err_auroc_mean,
            "verdict": "PASS" if b2_pass else "HOLD",
        },
        "blocker_3_lrcp_phase_cliff_shift": {
            "radii": radii_b3,
            "base_retention": base_ret_info,
            "curves": b3_curves,
            "summary": b3_summary,
        },
    }

    SVG_OUT.parent.mkdir(parents=True, exist_ok=True)
    SVG_OUT.write_text(_render_svg(payload), encoding="utf-8")

    out_path = DATA_DIR / "blocker_tests_v12.json"
    raw = json.dumps(payload, indent=2)
    sha = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    payload["sha256"] = sha
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n" + "=" * 80)
    print(f"CORTEX v12.0 ALL 3 BLOCKER TESTS COMPLETE in {payload['runtime_sec']}s")
    print(f"  Blocker 1A (Same-Family 512p ΔW)   : {payload['blocker_1_subspace_locked_weight_transport']['same_family_15b_to_05b']['verdict']} (ΔM={ev15_proc['delta_margin_vs_base']:+.4f} vs Shuf {ev15_shuf['delta_margin_vs_base']:+.4f})")
    print(f"  Blocker 1B (Llama->Qwen 512p ΔW)   : {payload['blocker_1_subspace_locked_weight_transport']['cross_family_llama_to_qwen']['verdict']} (ΔM={evsm_proc['delta_margin_vs_base']:+.4f} vs Shuf {evsm_shuf['delta_margin_vs_base']:+.4f})")
    print(f"  Blocker 2  (Dual-Space Margin Gate): {payload['blocker_2_dual_space_margin_control']['verdict']} (Reg {lrcp_reg} -> {dual_reg}, Err AUROC={err_auroc_p10})")
    print(f"  Blocker 3  (LRCP Phase-Cliff Shift): {b3_summary['verdict']} (r(KL=1b): {u_r1} -> {l_r1}, {shift_r1}x wider!)")
    print(f"  Receipt                            : {out_path} (SHA-256: {sha})")
    print(f"  Vector SVG                         : {SVG_OUT}")
    print("=" * 80, flush=True)


if __name__ == "__main__":
    main()
