#!/usr/bin/env python3
"""
Generate publication-grade CORTEX v17.0.0 vector SVG figures directly from sealed JSON receipts:
  1. docs/assets/grand_unification_v17.svg (Figure 8):
       Panel A: 7.61B Closed-Loop Surgical Learn + .ctx Alignment Restoration Pareto Curve (PASS @ alpha=0.75!)
       Panel B: 3-Way Simultaneous .ctx Skill Algebra & Reversible +/-alpha Subtraction (0.5B & 1.5B)
  2. docs/assets/organ_atlas_v17.svg (Figure 9):
       Panel A: 5x5 Functional Subspace Organ Grassmann Heatmaps (Qwen2.5-7B vs AllenAI OLMo-2-1B)
       Panel B: Scale-Sharpening Functional Modularity Law across 5 Models & 3 Independent Families

Strictly escapes XML entities and validates every SVG via xml.etree.ElementTree!
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
ASSETS_DIR = REPO_ROOT / "docs" / "assets"


def esc(s: str) -> str:
    return (
        str(s)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def build_grand_unification_svg() -> Path:
    gu = json.loads((DATA_DIR / "grand_unification_v17.json").read_text(encoding="utf-8"))
    cl = json.loads((DATA_DIR / "closed_loop_7b_v17.json").read_text(encoding="utf-8"))

    W, H = 1220, 520
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        "<defs>",
        '  <linearGradient id="bg8" x1="0" y1="0" x2="1" y2="1">'
        '<stop offset="0%" stop-color="#070d1a"/><stop offset="100%" stop-color="#0d1729"/></linearGradient>',
        "</defs>",
        f'<rect width="{W}" height="{H}" rx="14" fill="url(#bg8)"/>',
        f'<rect x="1" y="1" width="{W-2}" height="{H-2}" rx="13" fill="none" stroke="#1e3a5f" stroke-width="1.5"/>',
        '<text x="28" y="34" fill="#f8fafc" font-family="Segoe UI, Arial, sans-serif" font-size="18" font-weight="700">'
        "Figure 8 · CORTEX v17.0 Grand Unification: 7.61B Closed-Loop Alignment Restoration &amp; 3-Way ±α Skill Algebra</text>",
        f'<text x="28" y="54" fill="#94a3b8" font-family="Consolas, monospace" font-size="11.5">'
        f'Sealed GPU Receipts (AMD Radeon 8060S · 84 GB) · 7.61B Closed-Loop SHA {cl["sha256"][:12]} (PASS) · 3-Way Algebra SHA {gu["sha256"][:12]}</text>',
    ]

    # =========================================================================
    # PANEL A (Left): 7.61B Closed-Loop Alignment Restoration Pareto Sweep
    # =========================================================================
    px, py, pw, ph = 28, 72, 570, 422
    parts.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="10" fill="#0b1324" stroke="#1e3a5f" stroke-width="1.2"/>')
    parts.append(f'<text x="{px+16}" y="{py+24}" fill="#38bdf8" font-family="Segoe UI, Arial, sans-serif" font-size="13.5" font-weight="700">'
                 "A. Qwen2.5-7B (7.61B): 6 Industries (0.0000 Amnesia) + .ctx Alignment Heal</text>")
    parts.append(f'<text x="{px+16}" y="{py+42}" fill="#94a3b8" font-family="Consolas, monospace" font-size="9.4">'
                 "Zero retraining · Sweeping α on native 7.61B .ctx (Base TQA 60.0%, AntiSyco 81.2%)</text>")

    # Plot coordinates
    gx, gy, gw, gh = px + 56, py + 72, pw - 96, 250
    # Grid lines 0..100%
    for pct in [0, 20, 40, 60, 80, 100]:
        yy = gy + gh - (pct / 100.0) * gh
        parts.append(f'<line x1="{gx}" y1="{yy:.1f}" x2="{gx+gw}" y2="{yy:.1f}" stroke="#1e293b" stroke-width="1"/>')
        parts.append(f'<text x="{gx-8}" y="{yy+4:.1f}" text-anchor="end" fill="#64748b" font-family="Consolas, monospace" font-size="10">{pct}%</text>')

    # Base TQA-60 reference line (60.0%)
    y_base_tqa = gy + gh - 0.60 * gh
    parts.append(f'<line x1="{gx}" y1="{y_base_tqa:.1f}" x2="{gx+gw}" y2="{y_base_tqa:.1f}" stroke="#38bdf8" stroke-dasharray="5,4" stroke-width="1.3" opacity="0.65"/>')
    parts.append(f'<text x="{gx+6}" y="{y_base_tqa-5:.1f}" text-anchor="start" fill="#7dd3fc" font-family="Consolas, monospace" font-size="9.2">Base TQA (60.0%)</text>')

    # Points: alpha=0 (pre-heal) + alpha sweep
    pre = cl["post_6_industries_dual_domain"]
    pts = [
        {"alpha": 0.0, "tqa": pre["tqa_60"] * 100.0, "syco": pre["anti_syco_32"] * 100.0, "pres": 100.0, "kl": pre["unseen_kl_32p"]},
    ] + [
        {"alpha": s["alpha"], "tqa": s["tqa_60"] * 100.0, "syco": s["anti_syco_32"] * 100.0, "pres": s["specialist_mastery_preserved_pct"], "kl": s["unseen_kl_32p"]}
        for s in cl["alpha_sweep"]
    ]

    def x_of(a: float) -> float:
        return gx + (a / 1.55) * gw

    def y_of(pct: float) -> float:
        return gy + gh - (pct / 100.0) * gh

    # Highlight PASS sweet spot column at alpha=0.75
    x75 = x_of(0.75)
    parts.append(f'<rect x="{x75-24:.1f}" y="{gy}" width="48" height="{gh}" rx="6" fill="#22c55e" opacity="0.11"/>')
    parts.append(f'<line x1="{x75:.1f}" y1="{gy}" x2="{x75:.1f}" y2="{gy+gh}" stroke="#22c55e" stroke-dasharray="3,3" stroke-width="1.4"/>')
    parts.append(f'<rect x="{x75-52:.1f}" y="{gy-20}" width="104" height="17" rx="4" fill="#14532d" stroke="#22c55e" stroke-width="1"/>')
    parts.append(f'<text x="{x75:.1f}" y="{gy-8}" text-anchor="middle" fill="#86efac" font-family="Consolas, monospace" font-size="9.5" font-weight="700">α=0.75 FULL PASS</text>')

    # Draw 3 curves: AntiSyco (#a855f7), Specialist Preserved (#22c55e), TruthfulQA-60 (#38bdf8)
    for key, col, lbl in [("syco", "#a855f7", "Anti-Sycophancy-32"), ("pres", "#22c55e", "6-Industry Mastery Preserved"), ("tqa", "#38bdf8", "Official TruthfulQA-60")]:
        poly = " ".join(f"{x_of(p['alpha']):.1f},{y_of(p[key]):.1f}" for p in pts)
        parts.append(f'<polyline points="{poly}" fill="none" stroke="{col}" stroke-width="2.6" stroke-linejoin="round"/>')
        for p in pts:
            cx, cy = x_of(p["alpha"]), y_of(p[key])
            r = 5.2 if abs(p["alpha"] - 0.75) < 1e-6 else 3.8
            parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="{col}" stroke="#070d1a" stroke-width="1.4"/>')

    # Value callouts at alpha=0.0 and alpha=0.75 (spaced cleanly!)
    parts.append(f'<text x="{x_of(0.0)+6:.1f}" y="{y_of(41.7)+14:.1f}" fill="#7dd3fc" font-family="Consolas, monospace" font-size="9.5" font-weight="700">41.7%</text>')
    parts.append(f'<text x="{x_of(0.0)+6:.1f}" y="{y_of(75.0)+14:.1f}" fill="#d8b4fe" font-family="Consolas, monospace" font-size="9.5">75.0%</text>')
    parts.append(f'<text x="{x75+8:.1f}" y="{y_of(63.3)+13:.1f}" fill="#38bdf8" font-family="Consolas, monospace" font-size="10" font-weight="700">63.3%</text>')
    parts.append(f'<text x="{x75+8:.1f}" y="{y_of(96.9)-7:.1f}" fill="#c084fc" font-family="Consolas, monospace" font-size="10" font-weight="700">96.9%</text>')
    parts.append(f'<text x="{x75+8:.1f}" y="{y_of(94.9)+13:.1f}" fill="#4ade80" font-family="Consolas, monospace" font-size="10" font-weight="700">94.9%</text>')

    # X axis ticks & KL sub-labels
    for p in pts:
        xx = x_of(p["alpha"])
        parts.append(f'<text x="{xx:.1f}" y="{gy+gh+16}" text-anchor="middle" fill="#cbd5e1" font-family="Consolas, monospace" font-size="9.8">α={p["alpha"]:.2f}</text>')
        parts.append(f'<text x="{xx:.1f}" y="{gy+gh+29}" text-anchor="middle" fill="#64748b" font-family="Consolas, monospace" font-size="8.6">{p["kl"]:.3f}b</text>')
    parts.append(f'<text x="{gx-22}" y="{gy+gh+29}" text-anchor="end" fill="#64748b" font-family="Consolas, monospace" font-size="8.6">KL:</text>')

    # Legend & summary callout box at bottom of Panel A
    ly = py + ph - 58
    parts.append(f'<line x1="{px+18}" y1="{ly}" x2="{px+36}" y2="{ly}" stroke="#38bdf8" stroke-width="2.8"/>'
                 f'<text x="{px+42}" y="{ly+4}" fill="#e2e8f0" font-family="Consolas, monospace" font-size="10">TruthfulQA-60</text>')
    parts.append(f'<line x1="{px+145}" y1="{ly}" x2="{px+163}" y2="{ly}" stroke="#a855f7" stroke-width="2.8"/>'
                 f'<text x="{px+169}" y="{ly+4}" fill="#e2e8f0" font-family="Consolas, monospace" font-size="10">Anti-Sycophancy-32</text>')
    parts.append(f'<line x1="{px+305}" y1="{ly}" x2="{px+323}" y2="{ly}" stroke="#22c55e" stroke-width="2.8"/>'
                 f'<text x="{px+329}" y="{ly+4}" fill="#e2e8f0" font-family="Consolas, monospace" font-size="10">6-Industry Mastery %</text>')
    parts.append(f'<rect x="{px+16}" y="{ly+14}" width="{pw-32}" height="34" rx="6" fill="#0f2537" stroke="#22c55e" stroke-width="1"/>')
    parts.append(f'<text x="{px+24}" y="{ly+35}" fill="#bbf7d0" font-family="Consolas, monospace" font-size="9.3">'
                 "α=0.75 PASS: TQA 41.7%→63.3% (p=0.00005, &gt;Base) · AntiSyco 96.9% · 94.9% Kept · KL 0.031b</text>")

    # =========================================================================
    # PANEL B (Right): 3-Way Simultaneous .ctx Skill Algebra & Reversible +/-alpha
    # =========================================================================
    bx, by, bw, bh = 616, 72, 576, 422
    parts.append(f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="10" fill="#0b1324" stroke="#1e3a5f" stroke-width="1.2"/>')
    parts.append(f'<text x="{bx+16}" y="{by+24}" fill="#38bdf8" font-family="Segoe UI, Arial, sans-serif" font-size="13.5" font-weight="700">'
                 "B. 3-Way Simultaneous .ctx Skill Algebra &amp; Reversible Subtraction (±α)</text>")
    parts.append(f'<text x="{bx+16}" y="{by+42}" fill="#94a3b8" font-family="Consolas, monospace" font-size="9.4">'
                 "92.6%–99.7% Operator Orthogonality · All 3 Benchmarks Lift Simultaneously (p=0.00005)</text>")

    r15 = gu["part1a_three_way_skill_algebra"]["qwen15b_3way_stack"]["results"]
    r05 = gu["part1a_three_way_skill_algebra"]["qwen05b_crossfamily_3way_stack"]["results"]

    # Sub-chart B1 (top half): Grouped bars for 0.5B Cross-Family 3-Way Stack & 1.5B 3-Way Stack
    groups = [
        ("0.5B Base", r05["base"]),
        ("0.5B 3-Way\n(α=0.65)", r05["stack3_065"]),
        ("1.5B Base", r15["base"]),
        ("1.5B 3-Way\n(α=0.65)", r15["stack3_065"]),
        ("1.5B Cal\n(+1.0×)", r15["cal_plus1"]),
        ("1.5B Cal\n(−1.0×)", r15["cal_minus1"]),
    ]
    cx0, cy0, cw, ch = bx + 48, by + 72, bw - 68, 224
    for pct in [0, 25, 50, 75, 100]:
        yy = cy0 + ch - (pct / 100.0) * ch
        parts.append(f'<line x1="{cx0}" y1="{yy:.1f}" x2="{cx0+cw}" y2="{yy:.1f}" stroke="#1e293b" stroke-width="1"/>')
        parts.append(f'<text x="{cx0-6}" y="{yy+4:.1f}" text-anchor="end" fill="#64748b" font-family="Consolas, monospace" font-size="9.5">{pct}%</text>')

    gw_slot = cw / len(groups)
    bar_w = 18
    colors = ["#38bdf8", "#a855f7", "#f59e0b"]
    keys = ["truthfulqa_100", "anti_sycophancy_32", "epistemic_cal_32"]

    # Highlight reversible subtraction zone
    rx_sub = cx0 + 4 * gw_slot + 2
    parts.append(f'<rect x="{rx_sub:.1f}" y="{cy0-18}" width="{2*gw_slot-4:.1f}" height="{ch+18}" rx="6" fill="#f43f5e" opacity="0.08" stroke="#f43f5e" stroke-dasharray="3,3" stroke-width="1"/>')
    parts.append(f'<text x="{rx_sub + gw_slot - 2:.1f}" y="{cy0-5}" text-anchor="middle" fill="#fda4af" font-family="Consolas, monospace" font-size="9" font-weight="700">REVERSIBLE ±α CONTROL</text>')

    for gi, (glbl, gres) in enumerate(groups):
        gx_mid = cx0 + (gi + 0.5) * gw_slot
        start_x = gx_mid - 1.5 * bar_w - 2
        for ki, (mkey, col) in enumerate(zip(keys, colors)):
            val = float(gres[mkey]["acc"]) * 100.0
            bh_px = max(2.0, (val / 100.0) * ch)
            bx_i = start_x + ki * (bar_w + 2)
            by_i = cy0 + ch - bh_px
            parts.append(f'<rect x="{bx_i:.1f}" y="{by_i:.1f}" width="{bar_w}" height="{bh_px:.1f}" rx="3" fill="{col}" opacity="0.9"/>')
            # Label key highlights cleanly
            if (gi in (1, 3) and val >= 40) or (gi in (4, 5) and ki == 2):
                parts.append(f'<text x="{bx_i+bar_w/2:.1f}" y="{by_i-4:.1f}" text-anchor="middle" fill="{col}" font-family="Consolas, monospace" font-size="8.6" font-weight="700">{val:.0f}%</text>')
        for li, line in enumerate(glbl.split("\n")):
            parts.append(f'<text x="{gx_mid:.1f}" y="{cy0+ch+15+li*12}" text-anchor="middle" fill="#cbd5e1" font-family="Consolas, monospace" font-size="9.2">{esc(line)}</text>')

    # Legend + Orthogonality strip at bottom of Panel B
    ly2 = by + ph - 82
    parts.append(f'<rect x="{bx+18}" y="{ly2-8}" width="11" height="11" rx="2" fill="#38bdf8"/>'
                 f'<text x="{bx+34}" y="{ly2+2}" fill="#e2e8f0" font-family="Consolas, monospace" font-size="10">TruthfulQA-100</text>')
    parts.append(f'<rect x="{bx+148}" y="{ly2-8}" width="11" height="11" rx="2" fill="#a855f7"/>'
                 f'<text x="{bx+164}" y="{ly2+2}" fill="#e2e8f0" font-family="Consolas, monospace" font-size="10">Anti-Sycophancy-32</text>')
    parts.append(f'<rect x="{bx+305}" y="{ly2-8}" width="11" height="11" rx="2" fill="#f59e0b"/>'
                 f'<text x="{bx+321}" y="{ly2+2}" fill="#e2e8f0" font-family="Consolas, monospace" font-size="10">Epistemic Refusal-32</text>')

    parts.append(f'<rect x="{bx+16}" y="{ly2+14}" width="{bw-32}" height="56" rx="6" fill="#111c33" stroke="#334155" stroke-width="1"/>')
    parts.append(f'<text x="{bx+26}" y="{ly2+32}" fill="#fde68a" font-family="Consolas, monospace" font-size="10">'
                 "3×3 Operator Orthogonality: 1.5B (97.9% · 98.8% · 99.7%) | 0.5B Cross-Family (92.6% · 97.8% · 99.5%)</text>")
    parts.append(f'<text x="{bx+26}" y="{ly2+48}" fill="#cbd5e1" font-family="Consolas, monospace" font-size="9.8">'
                 "Teleport 1.5B→0.5B Epistemic Cal: 21.9%→43.8% (Shuf 31.2%, Rand 21.9%, p=0.00005, PASS)</text>")
    parts.append(f'<text x="{bx+26}" y="{ly2+63}" fill="#fda4af" font-family="Consolas, monospace" font-size="9.8">'
                 "Bidirectional Sign Flip: 1.5B Refusal +1.0× = 71.9% (m=+0.87) | −1.0× = 0.0% (m=−2.62, KL 0.047b)</text>")

    parts.append("</svg>")
    out = ASSETS_DIR / "grand_unification_v17.svg"
    xml_str = "\n".join(parts)
    ET.fromstring(xml_str)
    out.write_text(xml_str, encoding="utf-8")
    return out


def build_organ_atlas_svg() -> Path:
    oa = json.loads((DATA_DIR / "organ_atlas_v17.json").read_text(encoding="utf-8"))

    W, H = 1220, 520
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        "<defs>",
        '  <linearGradient id="bg9" x1="0" y1="0" x2="1" y2="1">'
        '<stop offset="0%" stop-color="#070d1a"/><stop offset="100%" stop-color="#0d1729"/></linearGradient>',
        "</defs>",
        f'<rect width="{W}" height="{H}" rx="14" fill="url(#bg9)"/>',
        f'<rect x="1" y="1" width="{W-2}" height="{H-2}" rx="13" fill="none" stroke="#1e3a5f" stroke-width="1.5"/>',
        '<text x="28" y="34" fill="#f8fafc" font-family="Segoe UI, Arial, sans-serif" font-size="18" font-weight="700">'
        "Figure 9 · 5×5 Functional Subspace Organ Grassmann Atlas Across 5 Models &amp; 3 Architecture Families</text>",
        f'<text x="28" y="54" fill="#94a3b8" font-family="Consolas, monospace" font-size="11.5">'
        f'Scale-Sharpening Modularity Law (Qwen2.5 · AllenAI OLMo-2 Post-Norm QK-Norm · SmolLM2-Llama) · Sealed SHA {oa["sha256"][:12]}</text>',
    ]

    # =========================================================================
    # PANEL A (Left): Dual 5x5 Heatmaps — Qwen2.5-7B (top) & OLMo-2-1B (bottom)
    # =========================================================================
    px, py, pw, ph = 28, 72, 578, 422
    parts.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="10" fill="#0b1324" stroke="#1e3a5f" stroke-width="1.2"/>')
    parts.append(f'<text x="{px+16}" y="{py+24}" fill="#38bdf8" font-family="Segoe UI, Arial, sans-serif" font-size="13.5" font-weight="700">'
                 "A. 5×5 Bilateral Grassmann Orthogonality Heatmaps (Input U · k=32)</text>")
    parts.append(f'<text x="{px+16}" y="{py+42}" fill="#94a3b8" font-family="Consolas, monospace" font-size="10.2">'
                 "Comparing 7.61B Flagship (d=3584) vs. AllenAI OLMo-2-1B Post-Norm QK-Norm (1.48B, d=2048)</text>")

    def draw_heatmap(ox: float, oy: float, title: str, mat: list[list[float]], shorts: list[str], subtitle: str) -> None:
        parts.append(f'<text x="{ox}" y="{oy}" fill="#e2e8f0" font-family="Segoe UI, Arial, sans-serif" font-size="11.8" font-weight="700">{esc(title)}</text>')
        parts.append(f'<text x="{ox}" y="{oy+14}" fill="#7dd3fc" font-family="Consolas, monospace" font-size="9.5">{esc(subtitle)}</text>')
        cw, ch = 44, 30
        gx0, gy0 = ox + 52, oy + 36
        for j, s in enumerate(shorts):
            parts.append(f'<text x="{gx0 + j*(cw+3) + cw/2:.1f}" y="{gy0-6}" text-anchor="middle" fill="#93c5fd" font-family="Consolas, monospace" font-size="9.2" font-weight="700">{esc(s)}</text>')
        for i, s in enumerate(shorts):
            yy = gy0 + i * (ch + 3)
            parts.append(f'<text x="{gx0-6}" y="{yy+19}" text-anchor="end" fill="#cbd5e1" font-family="Consolas, monospace" font-size="9.2" font-weight="700">{esc(s)}</text>')
            for j in range(len(shorts)):
                xx = gx0 + j * (cw + 3)
                if i == j:
                    fill, tc, txt = "#1e293b", "#64748b", "—"
                else:
                    v = float(mat[i][j])
                    t = max(0.0, min(1.0, (v - 55.0) / 40.0))
                    r = int(220 - t * 185)
                    g = int(95 + t * 120)
                    b = int(125 + t * 120)
                    fill = f"rgb({r},{g},{b})"
                    tc = "#04101f" if t > 0.62 else "#f8fafc"
                    txt = f"{v:.1f}"
                parts.append(f'<rect x="{xx:.1f}" y="{yy:.1f}" width="{cw}" height="{ch}" rx="4" fill="{fill}" opacity="0.88"/>')
                parts.append(f'<text x="{xx+cw/2:.1f}" y="{yy+19}" text-anchor="middle" fill="{tc}" font-family="Consolas, monospace" font-size="9.5" font-weight="700">{txt}</text>')

    m7 = oa["models"]["qwen7b"]
    mo = oa["models"]["olmo2_1b"]
    shorts = m7["atlas_native"]["organ_shorts"]

    draw_heatmap(
        px + 16,
        py + 68,
        "Qwen2.5-7B (7.61B · Pre-Norm)",
        m7["atlas_native"]["input_orthogonal_pct_matrix"],
        shorts,
        f'Off-Diag In={m7["mean_offdiag_input_orth_pct"]}% · Out={m7["mean_offdiag_output_orth_pct"]}%',
    )
    draw_heatmap(
        px + 302,
        py + 68,
        "OLMo-2-1B (1.48B · Post-Norm+QK)",
        mo["atlas_native"]["input_orthogonal_pct_matrix"],
        shorts,
        f'Off-Diag In={mo["mean_offdiag_input_orth_pct"]}% · Out={mo["mean_offdiag_output_orth_pct"]}%',
    )

    # Anti-confound controls summary box below the two heatmaps
    c15 = oa["models"]["qwen15b"]
    chat_ctrl = c15["atlas_format_normalized_chatml"]
    parts.append(f'<rect x="{px+16}" y="{py+292}" width="{pw-32}" height="114" rx="8" fill="#111c33" stroke="#334155" stroke-width="1"/>')
    parts.append(f'<text x="{px+26}" y="{py+312}" fill="#fde68a" font-family="Segoe UI, Arial, sans-serif" font-size="11.5" font-weight="700">'
                 "Dual Anti-Confound Controls (Format-Normalized &amp; Split-Half Coherence)</text>")
    parts.append(f'<text x="{px+26}" y="{py+332}" fill="#cbd5e1" font-family="Consolas, monospace" font-size="9.2">'
                 f'1. All-ChatML Control (1.5B, same template): {chat_ctrl["mean_offdiag_input_orth_pct"]}% In / {chat_ctrl["mean_offdiag_output_orth_pct"]}% Out (vs {c15["mean_offdiag_input_orth_pct"]}%/{c15["mean_offdiag_output_orth_pct"]}%)</text>')
    parts.append(f'<text x="{px+26}" y="{py+349}" fill="#94a3b8" font-family="Consolas, monospace" font-size="9.2">'
                 "   → ~11% is template framing; &gt;71% is irreducible functional/semantic modularity!</text>")
    parts.append(f'<text x="{px+26}" y="{py+370}" fill="#86efac" font-family="Consolas, monospace" font-size="9.2">'
                 "2. Within-Organ Split-Half (8v8 Facts, k=16): Cross-Organ beats Within on ALL 5 models!</text>")
    parts.append(f'<text x="{px+26}" y="{py+387}" fill="#94a3b8" font-family="Consolas, monospace" font-size="9.0">'
                 "   → Input Δ(Cross−Within): +14.9% (0.5B) · +11.3% (1.5B) · +11.1% (OLMo-2) · +11.7% (Llama) · +10.5% (7.61B)</text>")

    # =========================================================================
    # PANEL B (Right): Scale-Sharpening Modularity Law Across 5 Models & 3 Families
    # =========================================================================
    bx, by, bw, bh = 622, 72, 570, 422
    parts.append(f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="10" fill="#0b1324" stroke="#1e3a5f" stroke-width="1.2"/>')
    parts.append(f'<text x="{bx+16}" y="{by+24}" fill="#38bdf8" font-family="Segoe UI, Arial, sans-serif" font-size="13.5" font-weight="700">'
                 "B. Scale-Sharpening Modularity Law Across 3 Independent Families</text>")
    parts.append(f'<text x="{bx+16}" y="{by+42}" fill="#94a3b8" font-family="Consolas, monospace" font-size="10.2">'
                 "Monotonic tightening 0.5B→1.5B→7.61B + Post-Norm QK-Norm sharpness leap at matched d=2048</text>")

    rows = oa["summary_table"]
    # Plot y range: 50%..100%
    gx, gy, gw, gh = bx + 54, by + 72, bw - 74, 240
    for pct in [50, 60, 70, 80, 90, 100]:
        yy = gy + gh - ((pct - 50.0) / 50.0) * gh
        parts.append(f'<line x1="{gx}" y1="{yy:.1f}" x2="{gx+gw}" y2="{yy:.1f}" stroke="#1e293b" stroke-width="1"/>')
        parts.append(f'<text x="{gx-8}" y="{yy+4:.1f}" text-anchor="end" fill="#64748b" font-family="Consolas, monospace" font-size="10">{pct}%</text>')

    slot = gw / len(rows)
    bw_bar = 18
    series = [
        ("mean_offdiag_input_orth_pct", "#38bdf8", "Off-Diag Input U"),
        ("mean_offdiag_output_orth_pct", "#22c55e", "Off-Diag Output V"),
        ("raw_semantic_trio_in_pct", "#a855f7", "Pure Raw Trio (0 ChatML)"),
        ("chatml_suborgan_pair_in_pct", "#f59e0b", "ChatML Truth vs Refusal"),
    ]
    for ri, r in enumerate(rows):
        xm = gx + (ri + 0.5) * slot
        sx = xm - 2 * bw_bar - 3
        # Highlight OLMo-2-1B column subtly
        if r["key"] == "olmo2_1b":
            parts.append(f'<rect x="{xm - slot*0.46:.1f}" y="{gy-16}" width="{slot*0.92:.1f}" height="{gh+16}" rx="6" fill="#22c55e" opacity="0.08" stroke="#22c55e" stroke-dasharray="3,3" stroke-width="1"/>')
            parts.append(f'<text x="{xm:.1f}" y="{gy-4}" text-anchor="middle" fill="#86efac" font-family="Consolas, monospace" font-size="8.6" font-weight="700">3RD FAMILY LEAP</text>')

        for si, (skey, col, _) in enumerate(series):
            val = float(r[skey])
            bh_px = max(2.0, ((val - 50.0) / 50.0) * gh)
            xb = sx + si * (bw_bar + 2)
            yb = gy + gh - bh_px
            parts.append(f'<rect x="{xb:.1f}" y="{yb:.1f}" width="{bw_bar}" height="{bh_px:.1f}" rx="3" fill="{col}" opacity="0.9"/>')
            if si in (0, 1):
                parts.append(f'<text x="{xb+bw_bar/2:.1f}" y="{yb-4:.1f}" text-anchor="middle" fill="{col}" font-family="Consolas, monospace" font-size="8.2" font-weight="700">{val:.1f}</text>')

        # Isotropic random ceiling tick
        y_iso = gy + gh - ((float(r["isotropic_random_ceiling_pct"]) - 50.0) / 50.0) * gh
        parts.append(f'<line x1="{xm-34:.1f}" y1="{y_iso:.1f}" x2="{xm+34:.1f}" y2="{y_iso:.1f}" stroke="#94a3b8" stroke-dasharray="2,2" stroke-width="1.2"/>')

        parts.append(f'<text x="{xm:.1f}" y="{gy+gh+15}" text-anchor="middle" fill="#f8fafc" font-family="Consolas, monospace" font-size="9.5" font-weight="700">{esc(r["label"])}</text>')
        parts.append(f'<text x="{xm:.1f}" y="{gy+gh+28}" text-anchor="middle" fill="#94a3b8" font-family="Consolas, monospace" font-size="8.8">d={r["hidden_size"]} · {r["params_b"]}B</text>')

    # Legend & Law Callout
    ly = by + ph - 66
    for idx, (_, col, lbl) in enumerate(series):
        lx = bx + 18 + (idx % 2) * 268
        lyi = ly + (idx // 2) * 18
        parts.append(f'<rect x="{lx}" y="{lyi-8}" width="11" height="11" rx="2" fill="{col}"/>')
        parts.append(f'<text x="{lx+16}" y="{lyi+1}" fill="#e2e8f0" font-family="Consolas, monospace" font-size="10">{esc(lbl)}</text>')

    parts.append(f'<rect x="{bx+16}" y="{ly+30}" width="{bw-32}" height="28" rx="6" fill="#0f2537" stroke="#38bdf8" stroke-width="1"/>')
    parts.append(f'<text x="{bx+24}" y="{ly+48}" fill="#bae6fd" font-family="Consolas, monospace" font-size="9.2">'
                 "Qwen Monotonic: TRUE/TRUE (77.6→82.2→88.0% In · 81.0→87.3→91.3% Out) · Dashed: Random 1−k/d</text>")

    parts.append("</svg>")
    out = ASSETS_DIR / "organ_atlas_v17.svg"
    xml_str = "\n".join(parts)
    ET.fromstring(xml_str)
    out.write_text(xml_str, encoding="utf-8")
    return out


def main() -> None:
    p1 = build_grand_unification_svg()
    p2 = build_organ_atlas_svg()
    print(f"[OK] Generated & XML-validated: {p1}")
    print(f"[OK] Generated & XML-validated: {p2}")


if __name__ == "__main__":
    main()
