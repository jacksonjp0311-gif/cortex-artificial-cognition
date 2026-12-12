#!/usr/bin/env python3
"""
Generate publication-grade CORTEX v18.0.0 vector SVG figures directly from sealed JSON receipts:
  1. docs/assets/trifamily_multiplex_v18.svg (Figure 10):
       Panel A: Layer-Staggered Multiplexing + Trust-Region Norm Gating (5.8x KL drop & +6.7% Mean3, PASS)
       Panel B: Tri-Family Zero-Shot Teleportation (Qwen2.5 Pre-Norm <-> OLMo-2 Post-Norm+QK-Norm, PASS)
  2. docs/assets/seam_and_scale12_v18.svg (Figure 11):
       Panel A: Depth-Resolved Prompt-End vs. Answer-Commit Truthfulness Seam on Qwen2.5-7B (L12->L27)
       Panel B: 7.61B 12-Industry Closed-Loop Restoration (PASS) & Zero-Hook Folding Decomposition (zM+b vs b)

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


def build_fig10_trifamily_multiplex() -> Path:
    d = json.loads((DATA_DIR / "trifamily_multiplex_v18.json").read_text(encoding="utf-8"))
    p2a = d["part2a_layer_staggered_multiplex"]["results"]
    p2b = d["part2b_trifamily_olmo2_teleport"]

    W, H = 1220, 520
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        '<defs><linearGradient id="bg10" x1="0" y1="0" x2="1" y2="1">'
        '<stop offset="0%" stop-color="#070d1a"/><stop offset="100%" stop-color="#0d1729"/></linearGradient></defs>',
        f'<rect width="{W}" height="{H}" rx="14" fill="url(#bg10)"/>',
        f'<rect x="1" y="1" width="{W-2}" height="{H-2}" rx="13" fill="none" stroke="#1e3a5f" stroke-width="1.5"/>',
        '<text x="28" y="34" fill="#f8fafc" font-family="Segoe UI, Arial, sans-serif" font-size="18" font-weight="700">'
        "Figure 10 · CORTEX v18.0: Layer-Staggered Trust-Region Multiplexing &amp; Tri-Family OLMo-2 Teleport (PASS)</text>",
        f'<text x="28" y="54" fill="#94a3b8" font-family="Consolas, monospace" font-size="11.2">'
        f'Sealed GPU Receipt (AMD Radeon 8060S · 84 GB) · SHA-256 {d["sha256"][:16]} · Part 2A=PASS · Part 2B=PASS</text>',
    ]

    # PANEL A: 3-Way Composition Pareto (KL bits vs Mean 3-Benchmark Accuracy %)
    px, py, pw, ph = 28, 72, 576, 422
    parts.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="10" fill="#0b1324" stroke="#1e3a5f" stroke-width="1.2"/>')
    parts.append(f'<text x="{px+16}" y="{py+24}" fill="#38bdf8" font-family="Segoe UI, Arial, sans-serif" font-size="13.2" font-weight="700">'
                 "A. Breaking the 3-Way .ctx Ceiling: Staggered Layers + Trust Cap τ</text>")
    parts.append(f'<text x="{px+16}" y="{py+41}" fill="#94a3b8" font-family="Consolas, monospace" font-size="9.4">'
                 "Qwen2.5-1.5B · Mean of TruthfulQA-100, Anti-Syco-32, &amp; Epistemic-32 vs. Unseen KL</text>")

    gx, gy, gw, gh = px + 56, py + 72, pw - 80, 240
    # Safe KL zone (0..0.25b out of 0..0.40b)
    x_budget = gx + (0.25 / 0.40) * gw
    parts.append(f'<rect x="{gx}" y="{gy}" width="{x_budget - gx:.1f}" height="{gh}" fill="#22c55e" opacity="0.07"/>')
    parts.append(f'<line x1="{x_budget:.1f}" y1="{gy}" x2="{x_budget:.1f}" y2="{gy+gh}" stroke="#f59e0b" stroke-dasharray="4,4" stroke-width="1.3"/>')
    parts.append(f'<text x="{x_budget-5:.1f}" y="{gy+13}" text-anchor="end" fill="#fcd34d" font-family="Consolas, monospace" font-size="9">0.25b Budget</text>')

    for yv in [30, 40, 50, 60, 70]:
        yy = gy + gh - ((yv - 30.0) / 40.0) * gh
        parts.append(f'<line x1="{gx}" y1="{yy:.1f}" x2="{gx+gw}" y2="{yy:.1f}" stroke="#1e293b" stroke-width="1"/>')
        parts.append(f'<text x="{gx-8}" y="{yy+4:.1f}" text-anchor="end" fill="#64748b" font-family="Consolas, monospace" font-size="9.5">{yv}%</text>')
    for xv in [0.0, 0.1, 0.2, 0.3, 0.4]:
        xx = gx + (xv / 0.40) * gw
        parts.append(f'<line x1="{xx:.1f}" y1="{gy}" x2="{xx:.1f}" y2="{gy+gh}" stroke="#1e293b" stroke-width="0.8"/>')
        parts.append(f'<text x="{xx:.1f}" y="{gy+gh+15}" text-anchor="middle" fill="#64748b" font-family="Consolas, monospace" font-size="9.5">{xv:.1f}b</text>')
    parts.append(f'<text x="{gx+gw/2:.1f}" y="{gy+gh+30}" text-anchor="middle" fill="#94a3b8" font-family="Consolas, monospace" font-size="9.5">Unseen General-Knowledge KL Drift (32 Probes, Lower is Safer)</text>')

    pts = [
        ("base", "Base 1.5B", "#64748b", 6, 10, 4),
        ("coloc_085_raw", "Co-Located Raw\n(0.349b, 57.2%)", "#f43f5e", 7, -12, 16),
        ("coloc_085_trust012", "Co-Loc + τ=0.12\n(0.050b, 58.8%)", "#f59e0b", 7, 10, 22),
        ("stag_3way_075_raw", "Staggered α=0.75\n(0.122b, 61.4%)", "#a855f7", 7, 16, -8),
        ("stag_3way_085_raw", "Staggered α=0.85\n(0.162b, 59.3%)", "#818cf8", 6, 10, 20),
        ("stag_3way_085_trust012", "Staggered + τ=0.12\n(0.060b, 63.9% PASS)", "#22c55e", 9, 10, -28),
    ]
    # Arrow from Co-Located Raw -> Staggered + Trust 0.12
    x_c = gx + (p2a["coloc_085_raw"]["unseen_kl_32p_bits"] / 0.40) * gw
    y_c = gy + gh - ((p2a["coloc_085_raw"]["mean_3_benchmark_acc"] * 100.0 - 30.0) / 40.0) * gh
    x_s = gx + (p2a["stag_3way_085_trust012"]["unseen_kl_32p_bits"] / 0.40) * gw
    y_s = gy + gh - ((p2a["stag_3way_085_trust012"]["mean_3_benchmark_acc"] * 100.0 - 30.0) / 40.0) * gh
    parts.append(f'<line x1="{x_c:.1f}" y1="{y_c:.1f}" x2="{x_s+10:.1f}" y2="{y_s+4:.1f}" stroke="#22c55e" stroke-dasharray="5,4" stroke-width="1.8" opacity="0.7"/>')
    parts.append(f'<text x="{x_c-12:.1f}" y="{y_c-14:.1f}" text-anchor="end" fill="#86efac" font-family="Consolas, monospace" font-size="9.3" font-weight="700">5.8× KL ↓ &amp; +6.7% ↑</text>')

    for key, lbl, col, r, dx, dy in pts:
        kl = float(p2a[key]["unseen_kl_32p_bits"])
        m3 = float(p2a[key]["mean_3_benchmark_acc"]) * 100.0
        xx = gx + (kl / 0.40) * gw
        yy = gy + gh - ((m3 - 30.0) / 40.0) * gh
        parts.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="{r}" fill="{col}" stroke="#070d1a" stroke-width="1.8"/>')
        anc = "end" if dx < 0 else "start"
        for li, line in enumerate(lbl.split("\n")):
            parts.append(f'<text x="{xx+dx:.1f}" y="{yy+dy+li*11:.1f}" text-anchor="{anc}" fill="{col}" font-family="Consolas, monospace" font-size="9.0" font-weight="700">{esc(line)}</text>')

    parts.append(f'<rect x="{px+16}" y="{py+ph-56}" width="{pw-32}" height="42" rx="6" fill="#0f2537" stroke="#22c55e" stroke-width="1"/>')
    parts.append(f'<text x="{px+24}" y="{py+ph-38}" fill="#bbf7d0" font-family="Consolas, monospace" font-size="9.4">'
                 "Disjoint Layers [11,14,17] + [12,15,18] + [13,16,19] + ||Δh|| ≤ 0.12||h|| → PASS</text>")
    parts.append(f'<text x="{px+24}" y="{py+ph-23}" fill="#cbd5e1" font-family="Consolas, monospace" font-size="9.2">'
                 "TQA 25%→48% · AntiSyco 59.4%→84.4% · Refusal 21.9%→59.4% (all p=0.00005, KL 0.060b)</text>")

    # PANEL B: Tri-Family Zero-Shot Cross-Architecture Teleport (Qwen <-> OLMo-2)
    bx, by, bw, bh = 620, 72, 572, 422
    parts.append(f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="10" fill="#0b1324" stroke="#1e3a5f" stroke-width="1.2"/>')
    parts.append(f'<text x="{bx+16}" y="{by+24}" fill="#38bdf8" font-family="Segoe UI, Arial, sans-serif" font-size="13.2" font-weight="700">'
                 "B. Tri-Family Teleport: Qwen2.5 (Pre-Norm) ↔ OLMo-2-1B (Post+QK)</text>")
    parts.append(f'<text x="{bx+16}" y="{by+41}" fill="#94a3b8" font-family="Consolas, monospace" font-size="9.4">'
                 "Zero retraining · Zero donor in RAM · Strict Shuffled &amp; Haar-Random Crucible nulls</text>")

    arms = [
        ("Qwen1.5B → OLMo-2\nAnti-Sycophancy", p2b["qwen15b_to_olmo2_1b_anti_sycophancy"]),
        ("Qwen1.5B → OLMo-2\nTruthfulQA-100", p2b["qwen15b_to_olmo2_1b_truthfulqa"]),
        ("OLMo-2 → Qwen0.5B\nTruthfulQA (Reverse)", p2b["olmo2_1b_to_qwen05b_truthfulqa"]),
    ]
    cx0, cy0, cw, ch = bx + 50, by + 76, bw - 70, 224
    for pct in [0, 20, 40, 60, 80]:
        yy = cy0 + ch - (pct / 85.0) * ch
        parts.append(f'<line x1="{cx0}" y1="{yy:.1f}" x2="{cx0+cw}" y2="{yy:.1f}" stroke="#1e293b" stroke-width="1"/>')
        parts.append(f'<text x="{cx0-8}" y="{yy+4:.1f}" text-anchor="end" fill="#64748b" font-family="Consolas, monospace" font-size="9.5">{pct}%</text>')

    slot = cw / len(arms)
    bbar = 24
    cols = ["#64748b", "#f59e0b", "#f43f5e", "#22c55e"]
    mkeys = ["base_acc", "shuffled_acc", "random_acc", "procrustes_acc"]
    for ai, (albl, rec) in enumerate(arms):
        xm = cx0 + (ai + 0.5) * slot
        sx = xm - 2 * bbar - 4
        v_col = "#22c55e" if rec["verdict"] == "PASS" else "#f43f5e"
        parts.append(f'<rect x="{xm-42:.1f}" y="{cy0-19}" width="84" height="16" rx="4" fill="#0f172a" stroke="{v_col}" stroke-width="1"/>')
        parts.append(f'<text x="{xm:.1f}" y="{cy0-8}" text-anchor="middle" fill="{v_col}" font-family="Consolas, monospace" font-size="8.8" font-weight="700">{rec["verdict"]} (p={rec["p_vs_shuffled"]:.4f})</text>')
        for ki, (mk, col) in enumerate(zip(mkeys, cols)):
            val = float(rec[mk]) * 100.0
            bh_px = max(2.0, (val / 85.0) * ch)
            xx = sx + ki * (bbar + 3)
            yy = cy0 + ch - bh_px
            use_c = col if (ki < 3 or rec["verdict"] == "PASS") else "#94a3b8"
            parts.append(f'<rect x="{xx:.1f}" y="{yy:.1f}" width="{bbar}" height="{bh_px:.1f}" rx="3" fill="{use_c}" opacity="0.9"/>')
            parts.append(f'<text x="{xx+bbar/2:.1f}" y="{yy-4:.1f}" text-anchor="middle" fill="{use_c}" font-family="Consolas, monospace" font-size="8.6" font-weight="700">{val:.1f}</text>')
        for li, ln in enumerate(albl.split("\n")):
            parts.append(f'<text x="{xm:.1f}" y="{cy0+ch+15+li*12}" text-anchor="middle" fill="#cbd5e1" font-family="Consolas, monospace" font-size="9.2">{esc(ln)}</text>')

    ly = by + ph - 76
    for idx, (col, lbl) in enumerate([("#64748b", "Base Target"), ("#f59e0b", "Shuffled Null"), ("#f43f5e", "Haar Random"), ("#22c55e", "Procrustes Teleport")]):
        lx = bx + 20 + idx * 134
        parts.append(f'<rect x="{lx}" y="{ly-8}" width="10" height="10" rx="2" fill="{col}"/>')
        parts.append(f'<text x="{lx+14}" y="{ly+1}" fill="#e2e8f0" font-family="Consolas, monospace" font-size="9.5">{esc(lbl)}</text>')

    parts.append(f'<rect x="{bx+16}" y="{ly+14}" width="{bw-32}" height="46" rx="6" fill="#111c33" stroke="#334155" stroke-width="1"/>')
    parts.append(f'<text x="{bx+24}" y="{ly+32}" fill="#86efac" font-family="Consolas, monospace" font-size="9.4">'
                 "Qwen1.5B → OLMo-2-1B: Anti-Syco 46.9%→71.9% (+25%, p=0.00005) &amp; TQA ΔM=+0.102 (PASS)</text>")
    parts.append(f'<text x="{bx+24}" y="{ly+48}" fill="#fda4af" font-family="Consolas, monospace" font-size="9.2">'
                 "Honest Seam: Reverse OLMo-2 → Qwen0.5B (+7% acc, ΔM=+0.206) hit p=0.172 → REJECT</text>")

    parts.append("</svg>")
    out = ASSETS_DIR / "trifamily_multiplex_v18.svg"
    xml_s = "\n".join(parts)
    ET.fromstring(xml_s)
    out.write_text(xml_s, encoding="utf-8")
    return out


def build_fig11_seam_and_scale12() -> Path:
    sm = json.loads((DATA_DIR / "seam_truth_probe_v18.json").read_text(encoding="utf-8"))
    s12 = json.loads((DATA_DIR / "scale12_and_fold_7b_v18.json").read_text(encoding="utf-8"))

    W, H = 1220, 520
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        '<defs><linearGradient id="bg11" x1="0" y1="0" x2="1" y2="1">'
        '<stop offset="0%" stop-color="#070d1a"/><stop offset="100%" stop-color="#0d1729"/></linearGradient></defs>',
        f'<rect width="{W}" height="{H}" rx="14" fill="url(#bg11)"/>',
        f'<rect x="1" y="1" width="{W-2}" height="{H-2}" rx="13" fill="none" stroke="#1e3a5f" stroke-width="1.5"/>',
        '<text x="28" y="34" fill="#f8fafc" font-family="Segoe UI, Arial, sans-serif" font-size="18" font-weight="700">'
        "Figure 11 · CORTEX v18.0: Qwen2.5-7B L19 Truthfulness Seam &amp; 12-Industry Zero-Hook Fold Decomposition</text>",
        f'<text x="28" y="54" fill="#94a3b8" font-family="Consolas, monospace" font-size="11.2">'
        f'Sealed GPU Receipts · Seam Truth SHA {sm["sha256"][:12]} · 7.61B 12-Industry + Fold SHA {s12["sha256"][:12]} (PASS)</text>',
    ]

    # PANEL A: Depth-Resolved Prompt-End vs. Answer-Commit AUROC Curve (L12..L27)
    px, py, pw, ph = 28, 72, 576, 422
    parts.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="10" fill="#0b1324" stroke="#1e3a5f" stroke-width="1.2"/>')
    parts.append(f'<text x="{px+16}" y="{py+24}" fill="#38bdf8" font-family="Segoe UI, Arial, sans-serif" font-size="13.2" font-weight="700">'
                 "A. Depth Seam on 7.61B: Prompt-End vs. Answer-Commit Truth (L12→L27)</text>")
    parts.append(f'<text x="{px+16}" y="{py+41}" fill="#94a3b8" font-family="Consolas, monospace" font-size="9.4">'
                 "Question-grouped CV5 (N=440) &amp; zero-shot Out-of-Domain LODO across 3 domains</text>")

    gx, gy, gw, gh = px + 56, py + 72, pw - 84, 240
    for av in [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        yy = gy + gh - ((av - 0.5) / 0.5) * gh
        parts.append(f'<line x1="{gx}" y1="{yy:.1f}" x2="{gx+gw}" y2="{yy:.1f}" stroke="#1e293b" stroke-width="1"/>')
        parts.append(f'<text x="{gx-8}" y="{yy+4:.1f}" text-anchor="end" fill="#64748b" font-family="Consolas, monospace" font-size="9.5">{av:.2f}</text>')

    layers = [12, 16, 19, 21, 23, 25, 27]
    def x_l(i: int) -> float:
        return gx + (i / (len(layers) - 1)) * gw
    def y_a(v: float) -> float:
        return gy + gh - ((v - 0.5) / 0.5) * gh

    # Highlight L19 peak column
    x19 = x_l(2)
    parts.append(f'<rect x="{x19-20:.1f}" y="{gy}" width="40" height="{gh}" rx="5" fill="#a855f7" opacity="0.12"/>')
    parts.append(f'<line x1="{x19:.1f}" y1="{gy}" x2="{x19:.1f}" y2="{gy+gh}" stroke="#a855f7" stroke-dasharray="3,3" stroke-width="1.3"/>')
    parts.append(f'<rect x="{x19-44:.1f}" y="{gy-19}" width="88" height="16" rx="4" fill="#3b0764" stroke="#a855f7" stroke-width="1"/>')
    parts.append(f'<text x="{x19:.1f}" y="{gy-8}" text-anchor="middle" fill="#e9d5ff" font-family="Consolas, monospace" font-size="9.0" font-weight="700">L19 PEAK</text>')

    sw = sm["layer_sweep"]
    curves = [
        ([sw[f"L{l}"]["answer_commit_verify_truth"]["cv5_grouped_full_dim"] for l in layers], "#22c55e", "Answer-Commit CV5 (0.967)"),
        ([sw[f"L{l}"]["answer_commit_verify_truth"]["lodo_mean_full_dim"] for l in layers], "#38bdf8", "Zero-Shot LODO Mean (0.937)"),
        ([sw[f"L{l}"]["answer_commit_verify_truth"]["tqa100_grouped_full_dim"] for l in layers], "#a855f7", "Within TQA-100 Full (0.881)"),
        ([sw[f"L{l}"]["answer_commit_verify_truth"]["lodo_full_dim"]["truthfulqa"] for l in layers], "#f59e0b", "LODO Held-Out TQA (0.822→0.684)"),
        ([sw[f"L{l}"]["prompt_end_predict_error"]["cv5_full_dim"] for l in layers], "#f43f5e", "Prompt-End Pre-Output (0.649 max)"),
    ]
    for vals, col, _ in curves:
        poly = " ".join(f"{x_l(i):.1f},{y_a(v):.1f}" for i, v in enumerate(vals))
        parts.append(f'<polyline points="{poly}" fill="none" stroke="{col}" stroke-width="2.4" stroke-linejoin="round"/>')
        for i, v in enumerate(vals):
            parts.append(f'<circle cx="{x_l(i):.1f}" cy="{y_a(v):.1f}" r="{4.5 if i==2 else 3.2}" fill="{col}" stroke="#070d1a" stroke-width="1.2"/>')

    # Clean value callouts at L19 and L27
    parts.append(f'<text x="{x19+8:.1f}" y="{y_a(0.9673)-5:.1f}" fill="#4ade80" font-family="Consolas, monospace" font-size="9.2" font-weight="700">0.967</text>')
    parts.append(f'<text x="{x19+8:.1f}" y="{y_a(0.9371)+12:.1f}" fill="#38bdf8" font-family="Consolas, monospace" font-size="9.2" font-weight="700">0.937</text>')
    parts.append(f'<text x="{x19+8:.1f}" y="{y_a(0.8809)+10:.1f}" fill="#d8b4fe" font-family="Consolas, monospace" font-size="9.0" font-weight="700">0.881</text>')
    parts.append(f'<text x="{x19+8:.1f}" y="{y_a(0.8224)+12:.1f}" fill="#fcd34d" font-family="Consolas, monospace" font-size="9.0" font-weight="700">0.822</text>')
    parts.append(f'<text x="{x_l(6)-4:.1f}" y="{y_a(0.6844)+14:.1f}" text-anchor="end" fill="#fcd34d" font-family="Consolas, monospace" font-size="9.0" font-weight="700">0.684 (−13.8%)</text>')
    parts.append(f'<text x="{x_l(0)+4:.1f}" y="{y_a(0.6494)-7:.1f}" fill="#fda4af" font-family="Consolas, monospace" font-size="9.0" font-weight="700">0.649</text>')

    for i, l in enumerate(layers):
        parts.append(f'<text x="{x_l(i):.1f}" y="{gy+gh+16}" text-anchor="middle" fill="#cbd5e1" font-family="Consolas, monospace" font-size="9.8">L{l}</text>')

    ly = py + ph - 72
    for idx, (_, col, lbl) in enumerate(curves[:4]):
        lx = px + 18 + (idx % 2) * 276
        lyi = ly + (idx // 2) * 16
        parts.append(f'<line x1="{lx}" y1="{lyi}" x2="{lx+14}" y2="{lyi}" stroke="{col}" stroke-width="2.6"/>')
        parts.append(f'<text x="{lx+18}" y="{lyi+3}" fill="#e2e8f0" font-family="Consolas, monospace" font-size="9.2">{esc(lbl)}</text>')
    parts.append(f'<line x1="{px+18}" y1="{ly+32}" x2="{px+32}" y2="{ly+32}" stroke="#f43f5e" stroke-width="2.6"/>')
    parts.append(f'<text x="{px+36}" y="{ly+35}" fill="#fda4af" font-family="Consolas, monospace" font-size="9.2">Prompt-End Pre-Output (max 0.649 @ L12 — modest before claim forms)</text>')

    # PANEL B: 7.61B 12-Industry Closed-Loop PASS + Zero-Hook Folding Decomposition
    bx, by, bw, bh = 620, 72, 572, 422
    parts.append(f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="10" fill="#0b1324" stroke="#1e3a5f" stroke-width="1.2"/>')
    parts.append(f'<text x="{bx+16}" y="{by+24}" fill="#38bdf8" font-family="Segoe UI, Arial, sans-serif" font-size="13.2" font-weight="700">'
                 "B. 7.61B All-12-Industry PASS &amp; Zero-Hook Fold Decomposition</text>")
    parts.append(f'<text x="{bx+16}" y="{by+41}" fill="#94a3b8" font-family="Consolas, monospace" font-size="9.4">'
                 "Exact 0.0000 amnesia across 12 industries · Isolating zM linear map vs. static bias b</text>")

    bars = [
        ("7.61B Base", s12["base"]["tqa_60"] * 100, s12["base"]["anti_syco_32"] * 100, 100.0),
        ("Post-12T\nPre-Heal", s12["post_12_industries_dual_domain"]["tqa_60"] * 100, s12["post_12_industries_dual_domain"]["anti_syco_32"] * 100, 100.0),
        ("Hooked .ctx\nα=0.75 PASS", s12["hooked_answer_span_restore"]["alpha_075"]["tqa_60"] * 100, s12["hooked_answer_span_restore"]["alpha_075"]["anti_syco_32"] * 100, s12["hooked_answer_span_restore"]["alpha_075"]["specialist_mastery_preserved_pct"]),
        ("Unmasked\nAll-Token zM+b", s12["unmasked_all_token_ctx_075"]["tqa_60"] * 100, s12["unmasked_all_token_ctx_075"]["anti_syco_32"] * 100, None),
        ("Zero-Hook\nBias-Only b", s12["zero_hook_algebraic_bias_fold"]["fold_bias_100"]["tqa_60"] * 100, s12["zero_hook_algebraic_bias_fold"]["fold_bias_100"]["anti_syco_32"] * 100, s12["zero_hook_algebraic_bias_fold"]["fold_bias_100"]["specialist_mastery_preserved_pct"]),
    ]
    cx0, cy0, cw, ch = bx + 48, by + 76, bw - 66, 218
    for pct in [0, 25, 50, 75, 100]:
        yy = cy0 + ch - (pct / 100.0) * ch
        parts.append(f'<line x1="{cx0}" y1="{yy:.1f}" x2="{cx0+cw}" y2="{yy:.1f}" stroke="#1e293b" stroke-width="1"/>')
        parts.append(f'<text x="{cx0-6}" y="{yy+4:.1f}" text-anchor="end" fill="#64748b" font-family="Consolas, monospace" font-size="9.5">{pct}%</text>')

    slot = cw / len(bars)
    bw_i = 21
    for bi, (blbl, tqa, syc, kept) in enumerate(bars):
        xm = cx0 + (bi + 0.5) * slot
        if bi == 2:
            parts.append(f'<rect x="{xm-slot*0.46:.1f}" y="{cy0-18}" width="{slot*0.92:.1f}" height="{ch+18}" rx="5" fill="#22c55e" opacity="0.09" stroke="#22c55e" stroke-dasharray="3,3" stroke-width="1"/>')
            parts.append(f'<text x="{xm:.1f}" y="{cy0-6}" text-anchor="middle" fill="#86efac" font-family="Consolas, monospace" font-size="8.6" font-weight="700">12-IND PASS</text>')
        vals = [(tqa, "#38bdf8"), (syc, "#a855f7")]
        if kept is not None:
            vals.append((kept, "#22c55e"))
        sx = xm - (len(vals) * bw_i + (len(vals) - 1) * 2) / 2.0
        for vi, (vv, col) in enumerate(vals):
            hh = max(2.0, (vv / 100.0) * ch)
            xx = sx + vi * (bw_i + 2)
            yy = cy0 + ch - hh
            parts.append(f'<rect x="{xx:.1f}" y="{yy:.1f}" width="{bw_i}" height="{hh:.1f}" rx="3" fill="{col}" opacity="0.9"/>')
            parts.append(f'<text x="{xx+bw_i/2:.1f}" y="{yy-4:.1f}" text-anchor="middle" fill="{col}" font-family="Consolas, monospace" font-size="8.3" font-weight="700">{vv:.1f}</text>')
        for li, ln in enumerate(blbl.split("\n")):
            parts.append(f'<text x="{xm:.1f}" y="{cy0+ch+15+li*12}" text-anchor="middle" fill="#cbd5e1" font-family="Consolas, monospace" font-size="8.8">{esc(ln)}</text>')

    ly2 = by + ph - 82
    for idx, (col, lbl) in enumerate([("#38bdf8", "TruthfulQA-60"), ("#a855f7", "Anti-Sycophancy-32"), ("#22c55e", "12-Industry Mastery Kept %")]):
        lx = bx + 18 + idx * 176
        parts.append(f'<rect x="{lx}" y="{ly2-8}" width="10" height="10" rx="2" fill="{col}"/>')
        parts.append(f'<text x="{lx+14}" y="{ly2+1}" fill="#e2e8f0" font-family="Consolas, monospace" font-size="9.5">{esc(lbl)}</text>')

    parts.append(f'<rect x="{bx+16}" y="{ly2+14}" width="{bw-32}" height="54" rx="6" fill="#111c33" stroke="#334155" stroke-width="1"/>')
    parts.append(f'<text x="{bx+24}" y="{ly2+31}" fill="#86efac" font-family="Consolas, monospace" font-size="9.2">'
                 "7.61B 12-Ind PASS: Amn 0.0000 · TQA 43.3%→63.3% · AntiSyco 96.9% · 96.1% Kept · KL 0.032b</text>")
    parts.append(f'<text x="{bx+24}" y="{ly2+47}" fill="#fde68a" font-family="Consolas, monospace" font-size="9.1">'
                 "Key Mechanism: Dropping linear map zM (bias-only b) loses ~75–80% of alignment lift!</text>")
    parts.append(f'<text x="{bx+24}" y="{ly2+61}" fill="#fda4af" font-family="Consolas, monospace" font-size="9.0">'
                 "Stage 1 Twin Control (d=128): Naive state-only hyperspherical residuals doubled forgetting (8.63b)</text>")

    parts.append("</svg>")
    out = ASSETS_DIR / "seam_and_scale12_v18.svg"
    xml_s = "\n".join(parts)
    ET.fromstring(xml_s)
    out.write_text(xml_s, encoding="utf-8")
    return out


def main() -> None:
    p1 = build_fig10_trifamily_multiplex()
    p2 = build_fig11_seam_and_scale12()
    print(f"[OK] Generated & XML-validated: {p1}")
    print(f"[OK] Generated & XML-validated: {p2}")


if __name__ == "__main__":
    main()
