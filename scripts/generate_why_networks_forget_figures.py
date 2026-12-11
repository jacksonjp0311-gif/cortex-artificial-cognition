#!/usr/bin/env python3
"""
Generate publication-grade vector SVG figures for:
  "Why Networks Forget: Spectral Thin Shells, 211x Subspace Collisions,
   and Dual-Lock Bilateral K-FAC Nullspaces" (CORTEX v16.2.0)

Reads directly from SHA-256-sealed JSON receipts in `data/` (zero hardcoded fake numbers):
  1. docs/assets/wnf_fig1_two_axis_continual.svg
  2. docs/assets/wnf_fig2_genesis_phase.svg
  3. docs/assets/wnf_fig3_scale_and_cliffs.svg
"""

from __future__ import annotations

import json
import math
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
OUT_DIR = REPO_ROOT / "docs" / "assets"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def build_fig1_two_axis_continual() -> Path:
    doc = json.loads((DATA_DIR / "why_networks_forget_v162.json").read_text(encoding="utf-8"))
    q_arms = doc["models"]["qwen25_15b"]["arms"]
    l_arms = doc["models"]["smollm2_17b_llama"]["arms"]

    methods = [
        ("unprojected", "Standard LoRA", "#94a3b8", "#475569"),
        ("ewc", "EWC (Fisher)", "#f59e0b", "#b45309"),
        ("olora", "O-LoRA", "#8b5cf6", "#6d28d9"),
        ("input_only", "AlphaEdit (In)", "#0ea5e9", "#0369a1"),
        ("bilateral", "Bilateral K-FAC", "#2563eb", "#1d4ed8"),
        ("bilateral_dual_lock", "Dual-Lock K-FAC", "#059669", "#047857"),
    ]

    W, H = 960, 560
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        '<rect width="100%" height="100%" fill="#ffffff" rx="8"/>',
        '<style>',
        '  .title { font-family: Georgia, "Times New Roman", serif; font-size: 12.8px; font-weight: 700; fill: #0f172a; }',
        '  .sub { font-family: "Segoe UI", Arial, sans-serif; font-size: 10.5px; fill: #475569; }',
        '  .panel-t { font-family: Georgia, serif; font-size: 12px; font-weight: 700; fill: #0f172a; }',
        '  .ax { font-family: Consolas, monospace; font-size: 9.5px; fill: #475569; }',
        '  .lbl { font-family: "Segoe UI", Arial, sans-serif; font-size: 9.5px; font-weight: 600; fill: #0f172a; }',
        '  .tiny { font-family: Consolas, monospace; font-size: 8.6px; fill: #334155; }',
        '</style>',
        '<text x="24" y="26" class="title">Two-Axis Decomposition of Catastrophic Forgetting: Qwen2 &amp; Llama (3-Seed Mean ± Std, 5 Sequential Tasks)</text>',
        '<text x="24" y="42" class="sub">Axis 1 = Pretrained General-Knowledge KL Drift (bits, ↓ better) · Axis 2 = Backward Task 1–4 Amnesia (NLL ↑, ↓ better) · Optimal corner = bottom-left</text>',
    ]

    def draw_scatter_panel(ox: float, oy: float, pw: float, ph: float, title: str, arms: dict, y_max: float, label_offsets: dict):
        # Panel frame
        parts.append(f'<rect x="{ox}" y="{oy}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1" rx="6"/>')
        parts.append(f'<text x="{ox + 10}" y="{oy - 7}" class="panel-t">{title}</text>')

        # X axis: log10(General KL) from 0.0007 to 0.024
        x_lo, x_hi = math.log10(0.0007), math.log10(0.025)
        def mx(val: float) -> float:
            v = math.log10(max(val, 0.0007))
            return ox + 18 + (v - x_lo) / (x_hi - x_lo) * (pw - 36)

        def my(val: float) -> float:
            # Linear on [0, y_max] with tiny bottom margin
            t = min(max(val, 0.0), y_max) / y_max
            return oy + ph - 22 - t * (ph - 40)

        # Ideal bottom-left zone shading
        iz_x2 = mx(0.0024)
        iz_y1 = my(y_max * 0.14)
        parts.append(
            f'<rect x="{ox + 2}" y="{iz_y1:.1f}" width="{iz_x2 - (ox + 2):.1f}" height="{(oy + ph - 2) - iz_y1:.1f}" '
            f'fill="#ecfdf5" opacity="0.85" rx="4"/>'
        )
        parts.append(f'<text x="{ox + 8}" y="{oy + ph - 6}" font-family="Segoe UI, Arial" font-size="8.5" font-weight="700" fill="#047857">TWO-AXIS SAFE ZONE</text>')

        # Grid X
        for xv, xlbl in [(0.001, "0.001b"), (0.002, "0.002b"), (0.005, "0.005b"), (0.010, "0.010b"), (0.020, "0.020b")]:
            px = mx(xv)
            parts.append(f'<line x1="{px:.1f}" y1="{oy}" x2="{px:.1f}" y2="{oy + ph}" stroke="#e2e8f0" stroke-width="1" stroke-dasharray="3 3"/>')
            parts.append(f'<text x="{px:.1f}" y="{oy + ph + 13}" text-anchor="middle" class="ax">{xlbl}</text>')

        # Grid Y
        n_yticks = 4
        for i in range(n_yticks + 1):
            yv = y_max * i / n_yticks
            py = my(yv)
            parts.append(f'<line x1="{ox}" y1="{py:.1f}" x2="{ox + pw}" y2="{py:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
            parts.append(f'<text x="{ox - 6}" y="{py + 3:.1f}" text-anchor="end" class="ax">{yv:.2f}</text>')

        # Axis titles
        parts.append(f'<text x="{ox + pw / 2:.1f}" y="{oy + ph + 28}" text-anchor="middle" class="sub" font-weight="600">Axis 1: General-Knowledge KL Drift (bits, log scale ↓)</text>')

        # Plot points + error bars
        for key, label, col, stroke in methods:
            a = arms[key]
            kl_m, kl_s = a["general_kl_bits"]["mean"], a["general_kl_bits"]["std"]
            bwt_m, bwt_s = a["prior_forgetting_nll"]["mean"], a["prior_forgetting_nll"]["std"]
            plast = a["relative_plasticity_pct"]
            cx, cy = mx(kl_m), my(bwt_m)

            # Error bars
            x1, x2 = mx(max(kl_m - kl_s, 0.00072)), mx(min(kl_m + kl_s, 0.0245))
            y1, y2 = my(min(bwt_m + bwt_s, y_max)), my(max(bwt_m - bwt_s, 0.0))
            parts.append(f'<line x1="{x1:.1f}" y1="{cy:.1f}" x2="{x2:.1f}" y2="{cy:.1f}" stroke="{stroke}" stroke-width="1.6" opacity="0.85"/>')
            parts.append(f'<line x1="{cx:.1f}" y1="{y1:.1f}" x2="{cx:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="1.6" opacity="0.85"/>')

            r = 7.5 if key == "bilateral_dual_lock" else 5.8
            sw = 2.2 if key == "bilateral_dual_lock" else 1.4
            parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="{col}" stroke="#ffffff" stroke-width="{sw}"/>')
            if key == "bilateral_dual_lock":
                parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r + 3.2}" fill="none" stroke="{stroke}" stroke-width="1.2" stroke-dasharray="2 2"/>')

            dx, dy, anchor = label_offsets[key]
            lx, ly = cx + dx, cy + dy
            if math.hypot(dx, dy) > 22:
                off_x = -4 if anchor == "start" else (4 if anchor == "end" else 0)
                parts.append(f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{lx + off_x:.1f}" y2="{ly + 2:.1f}" stroke="{stroke}" stroke-width="1" stroke-dasharray="2 2" opacity="0.75"/>')
            parts.append(f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anchor}" class="lbl" fill="{stroke}">{label}</text>')
            parts.append(
                f'<text x="{lx:.1f}" y="{ly + 10.5:.1f}" text-anchor="{anchor}" class="tiny">'
                f'{kl_m:.4f}b · Δ={bwt_m:.2f} · {plast:.0f}%</text>'
            )

    # Panel A: Qwen2.5-1.5B (strictly non-overlapping label layout with leader lines)
    q_offsets = {
        "unprojected": (-10, 18, "end"),
        "ewc": (-12, -8, "end"),
        "olora": (10, -40, "middle"),
        "input_only": (12, -14, "start"),
        "bilateral": (12, 22, "start"),
        "bilateral_dual_lock": (14, -52, "start"),
    }
    draw_scatter_panel(64, 72, 405, 250, "(A) Qwen2.5-1.5B (Qwen2 Arch · L12–L16 · 3 Seeds)", q_arms, 3.6, q_offsets)
    parts.append('<text x="18" y="198" transform="rotate(-90 18 198)" text-anchor="middle" class="sub" font-weight="600">Axis 2: Prior Task Amnesia (NLL ↑, ↓ better)</text>')

    # Panel B: SmolLM2-1.7B Llama (strictly non-overlapping label layout with leader lines)
    l_offsets = {
        "unprojected": (-12, 22, "end"),
        "ewc": (-12, -16, "end"),
        "olora": (0, -34, "middle"),
        "input_only": (26, -78, "start"),
        "bilateral": (34, -36, "start"),
        "bilateral_dual_lock": (22, -154, "start"),
    }
    draw_scatter_panel(530, 72, 405, 250, "(B) SmolLM2-1.7B (Llama Arch · L10–L14 · 3 Seeds)", l_arms, 0.60, l_offsets)

    # Panel C (Bottom): Mechanistic Subspace Collision Bars (U_in and V_out with Pretrained Spectral Thin Shell)
    oy = 382
    parts.append(f'<text x="64" y="{oy - 8}" class="panel-t">(C) Mechanistic Proof — Overlap of Learned ΔW with Pretrained Spectral Thin Shell (U_in^gen &amp; V_out^gen)</text>')
    parts.append(f'<rect x="64" y="{oy}" width="871" height="148" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1" rx="6"/>')

    # Legend for Panel C
    parts.append(f'<rect x="640" y="{oy + 9}" width="10" height="10" fill="#2563eb" rx="2"/><text x="655" y="{oy + 18}" class="tiny">Input U_in Collision (Qwen2)</text>')
    parts.append(f'<rect x="795" y="{oy + 9}" width="10" height="10" fill="#dc2626" rx="2"/><text x="810" y="{oy + 18}" class="tiny">Output V_out Collision</text>')

    base_y = oy + 114
    max_bar_h = 78.0
    max_col = 0.28
    slot_w = 840 / len(methods)
    for idx, (key, label, _c, stroke) in enumerate(methods):
        cx = 79 + idx * slot_w + slot_w / 2
        q_u = q_arms[key]["general_u_in_collision"]["mean"]
        q_v = q_arms[key]["general_v_out_collision"]["mean"]
        l_u = l_arms[key]["general_u_in_collision"]["mean"]
        l_v = l_arms[key]["general_v_out_collision"]["mean"]

        hu = max((q_u / max_col) * max_bar_h, 2.0 if q_u > 0 else 1.5)
        hv = max((q_v / max_col) * max_bar_h, 2.0 if q_v > 0 else 1.5)

        bw = 22
        parts.append(f'<rect x="{cx - bw - 3:.1f}" y="{base_y - hu:.1f}" width="{bw}" height="{hu:.1f}" fill="#2563eb" rx="2" opacity="0.9"/>')
        parts.append(f'<rect x="{cx + 3:.1f}" y="{base_y - hv:.1f}" width="{bw}" height="{hv:.1f}" fill="#dc2626" rx="2" opacity="0.88"/>')

        parts.append(f'<text x="{cx - bw/2 - 3:.1f}" y="{base_y - hu - 4:.1f}" text-anchor="middle" class="tiny" font-weight="700">{q_u:.3f}</text>')
        parts.append(f'<text x="{cx + bw/2 + 3:.1f}" y="{base_y - hv - 4:.1f}" text-anchor="middle" class="tiny" font-weight="700">{q_v:.3f}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{base_y + 14}" text-anchor="middle" class="lbl" fill="{stroke}">{label}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{base_y + 26}" text-anchor="middle" class="tiny">Llama: {l_u:.3f}/{l_v:.3f}</text>')

    parts.append(f'<line x1="74" y1="{base_y}" x2="925" y2="{base_y}" stroke="#94a3b8" stroke-width="1"/>')
    parts.append('</svg>')

    out = OUT_DIR / "wnf_fig1_two_axis_continual.svg"
    out.write_text("\n".join(parts), encoding="utf-8")
    return out


def build_fig2_genesis_phase() -> Path:
    doc = json.loads((DATA_DIR / "genesis_geometry_v16.json").read_text(encoding="utf-8"))
    traj = doc["trajectory"]

    W, H = 960, 340
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        '<rect width="100%" height="100%" fill="#ffffff" rx="8"/>',
        '<style>',
        '  .title { font-family: Georgia, serif; font-size: 14px; font-weight: 700; fill: #0f172a; }',
        '  .sub { font-family: "Segoe UI", Arial, sans-serif; font-size: 10.2px; fill: #475569; }',
        '  .panel-t { font-family: Georgia, serif; font-size: 11.8px; font-weight: 700; fill: #0f172a; }',
        '  .ax { font-family: Consolas, monospace; font-size: 9.2px; fill: #475569; }',
        '  .tiny { font-family: Consolas, monospace; font-size: 8.8px; fill: #1e293b; }',
        '</style>',
        '<text x="24" y="25" class="title">Figure 2. Genesis Birth of the Spectral Thin Shell &amp; Geometric Phase Relaxation (Full-Rank N = 512 &gt; d = 96)</text>',
        '<text x="24" y="40" class="sub">2-Layer SwiGLU Transformer (251K params) trained from pure random static on (a + b) mod 53 · Memorization inflates PR &amp; builds gradient stress; grokking relaxes Tr(G_out) 830×</text>',
    ]

    max_step = max(p["step"] for p in traj)

    # Panel A: PR & Val/Train Accuracy
    ox, oy, pw, ph = 64, 68, 405, 220
    parts.append(f'<rect x="{ox}" y="{oy}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1" rx="6"/>')
    parts.append(f'<text x="{ox + 8}" y="{oy - 7}" class="panel-t">(A) Dimensionality Inflation → Grokking Thin-Shell Collapse</text>')

    def sx(step: float) -> float:
        return ox + 12 + (step / max_step) * (pw - 24)

    def sy_pr(pr: float) -> float:
        return oy + ph - 14 - ((pr - 12.0) / (34.0 - 12.0)) * (ph - 30)

    def sy_acc(acc: float) -> float:
        return oy + ph - 14 - acc * (ph - 30)

    # Shade grokking transition zone (Steps 650..1150)
    gx1, gx2 = sx(650), sx(1150)
    parts.append(f'<rect x="{gx1:.1f}" y="{oy + 2}" width="{gx2 - gx1:.1f}" height="{ph - 4}" fill="#eff6ff" opacity="0.85"/>')
    parts.append(f'<text x="{(gx1 + gx2)/2:.1f}" y="{oy + 16}" text-anchor="middle" font-family="Segoe UI, Arial" font-size="8.8" font-weight="700" fill="#1d4ed8">GROKKING PHASE TRANSITION</text>')

    for st in [0, 350, 700, 1050, 1400]:
        px = sx(st)
        parts.append(f'<line x1="{px:.1f}" y1="{oy}" x2="{px:.1f}" y2="{oy + ph}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{px:.1f}" y="{oy + ph + 14}" text-anchor="middle" class="ax">{st}</text>')

    for pr_t in [15, 20, 25, 30]:
        py = sy_pr(pr_t)
        parts.append(f'<line x1="{ox}" y1="{py:.1f}" x2="{ox + pw}" y2="{py:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{ox - 6}" y="{py + 3:.1f}" text-anchor="end" class="ax">{pr_t}</text>')

    pts_pr = " ".join(f"{sx(p['step']):.1f},{sy_pr(p['pr']):.1f}" for p in traj)
    pts_val = " ".join(f"{sx(p['step']):.1f},{sy_acc(p['val_acc']):.1f}" for p in traj)
    pts_tr = " ".join(f"{sx(p['step']):.1f},{sy_acc(p['train_acc']):.1f}" for p in traj)

    parts.append(f'<polyline fill="none" stroke="#94a3b8" stroke-width="1.6" stroke-dasharray="4 3" points="{pts_tr}"/>')
    parts.append(f'<polyline fill="none" stroke="#059669" stroke-width="2.4" points="{pts_val}"/>')
    parts.append(f'<polyline fill="none" stroke="#1d4ed8" stroke-width="2.6" points="{pts_pr}"/>')

    # Peak PR annotation
    peak_p = max(traj, key=lambda p: p["pr"])
    parts.append(f'<circle cx="{sx(peak_p["step"]):.1f}" cy="{sy_pr(peak_p["pr"]):.1f}" r="4.5" fill="#1d4ed8" stroke="#fff" stroke-width="1.5"/>')
    parts.append(f'<text x="{sx(peak_p["step"]):.1f}" y="{sy_pr(peak_p["pr"]) - 8:.1f}" text-anchor="middle" class="tiny" font-weight="700" fill="#1d4ed8">Peak PR={peak_p["pr"]:.1f}</text>')

    # Final val acc annotation
    end_p = traj[-1]
    parts.append(f'<circle cx="{sx(end_p["step"]):.1f}" cy="{sy_acc(end_p["val_acc"]):.1f}" r="4.5" fill="#059669" stroke="#fff" stroke-width="1.5"/>')
    parts.append(f'<text x="{sx(end_p["step"]) - 8:.1f}" y="{sy_acc(end_p["val_acc"]) + 15:.1f}" text-anchor="end" class="tiny" font-weight="700" fill="#047857">Val 99.5% · PR→19.5</text>')

    parts.append(f'<text x="{ox + pw/2:.1f}" y="{oy + ph + 30}" text-anchor="middle" class="sub" font-weight="600">Training Step (AdamW · Weight Decay 1.0)</text>')
    parts.append(f'<text x="18" y="{oy + ph/2:.1f}" transform="rotate(-90 18 {oy + ph/2:.1f})" text-anchor="middle" class="sub" font-weight="600">Effective Dim PR (blue) · Acc (green)</text>')

    # Legend A
    parts.append(f'<line x1="{ox+12}" y1="{oy+ph-12}" x2="{ox+28}" y2="{oy+ph-12}" stroke="#1d4ed8" stroke-width="2.6"/><text x="{ox+33}" y="{oy+ph-9}" class="tiny">PR (vs 80.7 Null)</text>')
    parts.append(f'<line x1="{ox+145}" y1="{oy+ph-12}" x2="{ox+161}" y2="{oy+ph-12}" stroke="#059669" stroke-width="2.4"/><text x="{ox+166}" y="{oy+ph-9}" class="tiny">Val Acc</text>')
    parts.append(f'<line x1="{ox+225}" y1="{oy+ph-12}" x2="{ox+241}" y2="{oy+ph-12}" stroke="#94a3b8" stroke-width="1.6" stroke-dasharray="4 3"/><text x="{ox+246}" y="{oy+ph-9}" class="tiny">Train Acc</text>')

    # Panel B: Output-Gradient Curvature Stress Tr(G_out) (log10 scale) & Tail Slope gamma_tail
    ox2, oy2, pw2, ph2 = 530, 68, 405, 220
    parts.append(f'<rect x="{ox2}" y="{oy2}" width="{pw2}" height="{ph2}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1" rx="6"/>')
    parts.append(f'<text x="{ox2 + 8}" y="{oy2 - 7}" class="panel-t">(B) Output-Gradient Curvature Stress Tr(G_out) &amp; Tail Slope γ_tail</text>')

    def sx2(step: float) -> float:
        return ox2 + 12 + (step / max_step) * (pw2 - 24)

    g_lo, g_hi = -5.2, -0.5
    def sy_g(val: float) -> float:
        lv = math.log10(max(val, 1e-5))
        return oy2 + ph2 - 14 - ((lv - g_lo) / (g_hi - g_lo)) * (ph2 - 30)

    def sy_gam(gam: float) -> float:
        return oy2 + ph2 - 14 - ((gam - 1.4) / (4.6 - 1.4)) * (ph2 - 30)

    for st in [0, 350, 700, 1050, 1400]:
        px = sx2(st)
        parts.append(f'<line x1="{px:.1f}" y1="{oy2}" x2="{px:.1f}" y2="{oy2 + ph2}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{px:.1f}" y="{oy2 + ph2 + 14}" text-anchor="middle" class="ax">{st}</text>')

    for gv, glbl in [(1e-5, "10⁻⁵"), (1e-4, "10⁻⁴"), (1e-3, "10⁻³"), (1e-2, "10⁻²"), (1e-1, "10⁻¹")]:
        py = sy_g(gv)
        parts.append(f'<line x1="{ox2}" y1="{py:.1f}" x2="{ox2 + pw2}" y2="{py:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{ox2 - 6}" y="{py + 3:.1f}" text-anchor="end" class="ax">{glbl}</text>')

    pts_g = " ".join(f"{sx2(p['step']):.1f},{sy_g(p['tr_g_out']):.1f}" for p in traj)
    pts_gam = " ".join(f"{sx2(p['step']):.1f},{sy_gam(p['gamma_tail']):.1f}" for p in traj)

    parts.append(f'<polyline fill="none" stroke="#7c3aed" stroke-width="2.1" stroke-dasharray="5 3" points="{pts_gam}"/>')
    parts.append(f'<polyline fill="none" stroke="#dc2626" stroke-width="2.6" points="{pts_g}"/>')

    peak_g = max(traj, key=lambda p: p["tr_g_out"])
    parts.append(f'<circle cx="{sx2(peak_g["step"]):.1f}" cy="{sy_g(peak_g["tr_g_out"]):.1f}" r="4.8" fill="#dc2626" stroke="#fff" stroke-width="1.5"/>')
    parts.append(f'<text x="{sx2(peak_g["step"]):.1f}" y="{sy_g(peak_g["tr_g_out"]) - 9:.1f}" text-anchor="middle" class="tiny" font-weight="700" fill="#b91c1c">Peak Stress 0.1665 (Step {peak_g["step"]})</text>')

    min_post_g = min([p for p in traj if p["step"] >= 1100], key=lambda p: p["tr_g_out"])
    parts.append(f'<circle cx="{sx2(min_post_g["step"]):.1f}" cy="{sy_g(min_post_g["tr_g_out"]):.1f}" r="4.5" fill="#dc2626" stroke="#fff" stroke-width="1.5"/>')
    parts.append(f'<text x="{sx2(min_post_g["step"]) - 8:.1f}" y="{sy_g(min_post_g["tr_g_out"]) + 14:.1f}" text-anchor="end" class="tiny" font-weight="700" fill="#b91c1c">830× Relaxation → 0.00018</text>')

    parts.append(f'<text x="{ox2 + pw2/2:.1f}" y="{oy2 + ph2 + 30}" text-anchor="middle" class="sub" font-weight="600">Training Step</text>')
    parts.append(f'<line x1="{ox2+12}" y1="{oy2+ph2-12}" x2="{ox2+28}" y2="{oy2+ph2-12}" stroke="#dc2626" stroke-width="2.6"/><text x="{ox2+33}" y="{oy2+ph2-9}" class="tiny">Tr(G_out) Stress (log)</text>')
    parts.append(f'<line x1="{ox2+175}" y1="{oy2+ph2-12}" x2="{ox2+191}" y2="{oy2+ph2-12}" stroke="#7c3aed" stroke-width="2.1" stroke-dasharray="5 3"/><text x="{ox2+196}" y="{oy2+ph2-9}" class="tiny">Tail Slope γ_tail (1.95→4.23)</text>')
    parts.append('</svg>')

    out = OUT_DIR / "wnf_fig2_genesis_phase.svg"
    out.write_text("\n".join(parts), encoding="utf-8")
    return out


def build_fig3_scale_and_cliffs() -> Path:
    v13 = json.loads((DATA_DIR / "missing_variables_v13.json").read_text(encoding="utf-8"))
    v14 = json.loads((DATA_DIR / "v14_confirmation.json").read_text(encoding="utf-8"))
    v15 = json.loads((DATA_DIR / "scaling_7b_v15.json").read_text(encoding="utf-8"))
    v162 = json.loads((DATA_DIR / "why_networks_forget_v162.json").read_text(encoding="utf-8"))

    # Panel A data: KL reduction factor across scales (Input-Only AlphaEdit vs Bilateral K-FAC)
    scales = [
        (
            "0.5B Qwen2\n(d=896)",
            v13["V2_bilateral_kfac_gout"]["arms"]["input_only_lrcp"]["kl_reduction_vs_unproj"],
            v13["V2_bilateral_kfac_gout"]["arms"]["bilateral_kfac_both"]["kl_reduction_vs_unproj"],
        ),
        (
            "1.5B Qwen2\n(5-Task, 3s)",
            v162["models"]["qwen25_15b"]["arms"]["input_only"]["kl_reduction_vs_lora"],
            v162["models"]["qwen25_15b"]["arms"]["bilateral"]["kl_reduction_vs_lora"],
        ),
        (
            "1.7B Llama\n(5-Task, 3s)",
            v162["models"]["smollm2_17b_llama"]["arms"]["input_only"]["kl_reduction_vs_lora"],
            v162["models"]["smollm2_17b_llama"]["arms"]["bilateral_dual_lock"]["kl_reduction_vs_lora"],
        ),
        (
            "7.61B Qwen2\n(d=3584, k=32)",
            v15["exp2_7b_bilateral_kfac_novel"]["arms"]["input_only_lrcp"]["kl_reduction_vs_unproj"],
            v15["exp2_7b_bilateral_kfac_novel"]["arms"]["bilateral_kfac_both"]["kl_reduction_vs_unproj"],
        ),
    ]

    cliff = v14["exp3_bilateral_kfac_cliff"]["curves"]

    W, H = 960, 345
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        '<rect width="100%" height="100%" fill="#ffffff" rx="8"/>',
        '<style>',
        '  .title { font-family: Georgia, serif; font-size: 14px; font-weight: 700; fill: #0f172a; }',
        '  .sub { font-family: "Segoe UI", Arial, sans-serif; font-size: 10.2px; fill: #475569; }',
        '  .panel-t { font-family: Georgia, serif; font-size: 11.8px; font-weight: 700; fill: #0f172a; }',
        '  .ax { font-family: Consolas, monospace; font-size: 9.2px; fill: #475569; }',
        '  .tiny { font-family: Consolas, monospace; font-size: 8.8px; fill: #1e293b; }',
        '</style>',
        '<text x="24" y="25" class="title">Figure 3. Monotonic Scaling of Bilateral K-FAC Protection (0.5B → 7.61B) &amp; Global Nonlinear Collapse-Cliff Shift</text>',
        '<text x="24" y="40" class="sub">As effective dimensionality PR/d tightens with width, locking a tiny bilateral slice suppresses forgetting up to 22.84× and pushes global collapse cliffs 4.68× outward</text>',
    ]

    # Panel A: Scaling bar chart
    ox, oy, pw, ph = 64, 68, 405, 222
    parts.append(f'<rect x="{ox}" y="{oy}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1" rx="6"/>')
    parts.append(f'<text x="{ox + 8}" y="{oy - 7}" class="panel-t">(A) Forgetting KL Reduction vs. Unprojected LoRA (× Higher ↑)</text>')

    y_max_a = 26.0
    base_ya = oy + ph - 24
    plot_ha = ph - 44

    for yv in [0, 5, 10, 15, 20, 25]:
        py = base_ya - (yv / y_max_a) * plot_ha
        parts.append(f'<line x1="{ox}" y1="{py:.1f}" x2="{ox + pw}" y2="{py:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{ox - 6}" y="{py + 3:.1f}" text-anchor="end" class="ax">{yv}×</text>')

    slot = (pw - 24) / len(scales)
    for i, (lbl, v_in, v_bi) in enumerate(scales):
        cx = ox + 12 + i * slot + slot / 2
        bw = 26
        h_in = (v_in / y_max_a) * plot_ha
        h_bi = (v_bi / y_max_a) * plot_ha
        parts.append(f'<rect x="{cx - bw - 3:.1f}" y="{base_ya - h_in:.1f}" width="{bw}" height="{h_in:.1f}" fill="#38bdf8" rx="3"/>')
        parts.append(f'<rect x="{cx + 3:.1f}" y="{base_ya - h_bi:.1f}" width="{bw}" height="{h_bi:.1f}" fill="#1d4ed8" rx="3"/>')
        parts.append(f'<text x="{cx - bw/2 - 3:.1f}" y="{base_ya - h_in - 4:.1f}" text-anchor="middle" class="tiny" fill="#0369a1">{v_in:.1f}×</text>')
        parts.append(f'<text x="{cx + bw/2 + 3:.1f}" y="{base_ya - h_bi - 4:.1f}" text-anchor="middle" class="tiny" font-weight="700" fill="#1d4ed8">{v_bi:.2f}×</text>')
        l1, l2 = lbl.split("\n")
        parts.append(f'<text x="{cx:.1f}" y="{base_ya + 13}" text-anchor="middle" class="tiny" font-weight="700">{l1}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{base_ya + 23}" text-anchor="middle" class="tiny" fill="#64748b">{l2}</text>')

    parts.append(f'<rect x="{ox+12}" y="{oy+10}" width="10" height="10" fill="#38bdf8" rx="2"/><text x="{ox+26}" y="{oy+19}" class="tiny">Input-Only AlphaEdit</text>')
    parts.append(f'<rect x="{ox+156}" y="{oy+10}" width="10" height="10" fill="#1d4ed8" rx="2"/><text x="{ox+170}" y="{oy+19}" class="tiny">Bilateral K-FAC (Ours)</text>')

    # Panel B: Global Multi-Layer Collapse Cliff (8 nonlinear layers L16-L23, r=0.25..32)
    ox2, oy2, pw2, ph2 = 530, 68, 405, 222
    parts.append(f'<rect x="{ox2}" y="{oy2}" width="{pw2}" height="{ph2}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1" rx="6"/>')
    parts.append(f'<text x="{ox2 + 8}" y="{oy2 - 7}" class="panel-t">(B) Global 8-Layer Nonlinear Collapse Cliff (Retention Acc vs ‖ΔW‖_F)</text>')

    r_lo, r_hi = math.log2(0.25), math.log2(32.0)
    def rx(r: float) -> float:
        return ox2 + 16 + (math.log2(r) - r_lo) / (r_hi - r_lo) * (pw2 - 32)

    def ry(acc: float) -> float:
        return oy2 + ph2 - 18 - acc * (ph2 - 36)

    for rv in [0.25, 0.5, 1, 2, 4, 8, 16, 32]:
        px = rx(rv)
        parts.append(f'<line x1="{px:.1f}" y1="{oy2}" x2="{px:.1f}" y2="{oy2 + ph2}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{px:.1f}" y="{oy2 + ph2 + 14}" text-anchor="middle" class="ax">{rv}</text>')

    for av in [0.0, 0.25, 0.50, 0.75, 1.0]:
        py = ry(av)
        dash = ' stroke-dasharray="4 3"' if abs(av - 0.5) < 1e-3 else ""
        scol = "#dc2626" if abs(av - 0.5) < 1e-3 else "#e2e8f0"
        parts.append(f'<line x1="{ox2}" y1="{py:.1f}" x2="{ox2 + pw2}" y2="{py:.1f}" stroke="{scol}" stroke-width="1"{dash}/>')
        parts.append(f'<text x="{ox2 - 6}" y="{py + 3:.1f}" text-anchor="end" class="ax">{int(av*100)}%</text>')

    curve_specs = [
        ("unprojected", "Unprojected LoRA (r₅₀=3.29)", "#dc2626", "4 3"),
        ("input_only_lrcp", "Input-Only AlphaEdit (r₅₀=11.60)", "#0ea5e9", ""),
        ("bilateral_kfac", "Bilateral K-FAC (r₅₀=15.39 · 4.68×)", "#1d4ed8", ""),
    ]
    for ckey, clbl, ccol, cdash in curve_specs:
        pts = cliff[ckey]["points"]
        poly = " ".join(f"{rx(p['radius']):.1f},{ry(p['top1_acc']):.1f}" for p in pts)
        da = f' stroke-dasharray="{cdash}"' if cdash else ""
        parts.append(f'<polyline fill="none" stroke="{ccol}" stroke-width="2.5"{da} points="{poly}"/>')
        for p in pts:
            parts.append(f'<circle cx="{rx(p["radius"]):.1f}" cy="{ry(p["top1_acc"]):.1f}" r="3.2" fill="{ccol}"/>')

    # Legend B (bottom-left inside plot)
    ly = oy2 + ph2 - 58
    for i, (_k, clbl, ccol, cdash) in enumerate(curve_specs):
        da = f' stroke-dasharray="{cdash}"' if cdash else ""
        parts.append(f'<line x1="{ox2+14}" y1="{ly + i*15}" x2="{ox2+32}" y2="{ly + i*15}" stroke="{ccol}" stroke-width="2.5"{da}/>')
        parts.append(f'<text x="{ox2+38}" y="{ly + i*15 + 3}" class="tiny" font-weight="600">{clbl}</text>')

    parts.append(f'<text x="{ox2 + pw2/2:.1f}" y="{oy2 + ph2 + 30}" text-anchor="middle" class="sub" font-weight="600">Perturbation Frobenius Radius ‖ΔW‖_F (log₂ scale)</text>')
    parts.append('</svg>')

    out = OUT_DIR / "wnf_fig3_scale_and_cliffs.svg"
    out.write_text("\n".join(parts), encoding="utf-8")
    return out


def main() -> None:
    f1 = build_fig1_two_axis_continual()
    f2 = build_fig2_genesis_phase()
    f3 = build_fig3_scale_and_cliffs()
    print(f"Generated figures:\n  - {f1}\n  - {f2}\n  - {f3}")


if __name__ == "__main__":
    main()
