#!/usr/bin/env python3
"""Generate publication-grade 3-panel vector SVG for CORTEX Official DeepSeek-V4.1-Flash-1017 -> 1214 X-Ray."""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RECEIPT = REPO_ROOT / "data" / "external_audits" / "deepseek_v41_official_1214" / "cortex_deepseek_v41_official_1017_to_1214_xray.json"
OUT_SVG = REPO_ROOT / "docs" / "assets" / "deepseek_v41_official_xray.svg"


def main() -> int:
    d = json.loads(RECEIPT.read_text(encoding="utf-8"))
    org = d["organ_drift_summary"]
    p40 = d["depth_40_lightweight_profile"]
    wob = d["wo_b_5_layer_5120_svd_anchors"]
    cross = d["cross_organ_checks"]

    W, H = 1360, 515
    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        "  <defs>",
        '    <linearGradient id="bgGrad" x1="0" y1="0" x2="1" y2="1">',
        '      <stop offset="0%" stop-color="#f8fafc"/>',
        '      <stop offset="100%" stop-color="#eff6ff"/>',
        "    </linearGradient>",
        '    <linearGradient id="barBlue" x1="0" y1="0" x2="1" y2="0">',
        '      <stop offset="0%" stop-color="#2563eb"/>',
        '      <stop offset="100%" stop-color="#1d4ed8"/>',
        "    </linearGradient>",
        '    <linearGradient id="barViolet" x1="0" y1="0" x2="1" y2="0">',
        '      <stop offset="0%" stop-color="#7c3aed"/>',
        '      <stop offset="100%" stop-color="#5b21b6"/>',
        "    </linearGradient>",
        '    <linearGradient id="barTeal" x1="0" y1="0" x2="1" y2="0">',
        '      <stop offset="0%" stop-color="#0d9488"/>',
        '      <stop offset="100%" stop-color="#0f766e"/>',
        "    </linearGradient>",
        "    <style>",
        "      .title { font: 700 17px 'Segoe UI', system-ui, sans-serif; fill: #0f172a; }",
        "      .sub { font: 500 11.5px 'Segoe UI', system-ui, sans-serif; fill: #475569; }",
        "      .ptitle { font: 700 13.5px 'Segoe UI', system-ui, sans-serif; fill: #0f172a; }",
        "      .psub { font: 500 10.5px 'Segoe UI', system-ui, sans-serif; fill: #64748b; }",
        "      .axis { font: 600 9.8px 'JetBrains Mono', Consolas, monospace; fill: #475569; }",
        "      .val { font: 700 10.2px 'JetBrains Mono', Consolas, monospace; fill: #0f172a; }",
        "      .tag { font: 700 10px 'JetBrains Mono', Consolas, monospace; fill: #1d4ed8; }",
        "    </style>",
        "  </defs>",
        f'  <rect x="0" y="0" width="{W}" height="{H}" rx="14" fill="url(#bgGrad)" stroke="#cbd5e1" stroke-width="1.5"/>',
        '  <text x="26" y="34" class="title">CORTEX Official Frontier X-Ray: DeepSeek-V4.1-Flash-1017 → 1214 (475.25 GiB, Zero Full Download)</text>',
        f'  <text x="26" y="53" class="sub">Organ-by-Organ Weight Delta &amp; Full 5,120×5,120 SVD Audit via cortex xray · All 48 Shards Diffed · Receipt {d["sha256"][:14]} · Runtime 6m 26s</text>',
    ]

    # ---------- PANEL A: Organ-by-Organ Relative L2 Drift Ranking ----------
    ax, ay, aw, ah = 22, 72, 444, 410
    lines.append(f'  <rect x="{ax}" y="{ay}" width="{aw}" height="{ah}" rx="10" fill="#ffffff" stroke="#dbeafe" stroke-width="1.5"/>')
    lines.append(f'  <text x="{ax+16}" y="{ay+25}" class="ptitle">A. Organ-by-Organ Weight Shift (Rel-L2 ΔW)</text>')
    lines.append(f'  <text x="{ax+16}" y="{ay+42}" class="psub">DSpark MTP leads (+18.9%); 80/80 MoE biases frozen (0.00%)</text>')

    bars = [
        ("DSpark MTP2 Gate", cross["mtp2_moe_gate"]["rel_l2_delta"] * 100, "url(#barViolet)"),
        ("DSpark MTP0 wo_b", cross["mtp0_attn_wo_b"]["rel_l2_delta"] * 100, "url(#barViolet)"),
        ("Attn wo_b (5L mean)", org["attn_wo_b_mean_rel_l2"] * 100, "url(#barBlue)"),
        ("Attn wq_a (8L)", org["attn_wq_a_mean_rel_l2"] * 100, "url(#barBlue)"),
        ("mHC Dynamic fn", org["mhc_ffn_fn_mean_rel_l2"] * 100, "url(#barTeal)"),
        ("Vision Tower (3L)", org["vision_tower_mean_rel_l2"] * 100, "url(#barTeal)"),
        ("MoE Router Gate", org["moe_gate_mean_rel_l2"] * 100, "url(#barBlue)"),
        ("Engram L14 Q/K", cross["engram_L14_q"]["rel_l2_delta"] * 100, "url(#barTeal)"),
        ("Early Norms L0–13", org["early_L0_L13_norm_mean_rel_l2"] * 100, "#64748b"),
        ("Late Norms L14–39", org["late_L14_L39_norm_mean_rel_l2"] * 100, "#94a3b8"),
        ("Attn Sinks (40L)", org["attn_sink_40L_mean_rel_l2"] * 100, "#cbd5e1"),
        ("MoE Biases (80/80)", 0.0, "#10b981"),
    ]
    bx0, by0, bw_max = ax + 144, ay + 62, 236
    row_h = 27.5
    x_max = 24.0
    for i, (lbl, val, fill) in enumerate(bars):
        yy = by0 + i * row_h
        lines.append(f'  <text x="{bx0-8}" y="{yy+14}" text-anchor="end" class="axis">{lbl}</text>')
        bar_w = max(3.0 if val > 0 else 2.0, (val / x_max) * bw_max)
        lines.append(f'  <rect x="{bx0}" y="{yy+3}" width="{bar_w:.1f}" height="15" rx="3" fill="{fill}"/>')
        vtxt = "0.00% (LOCKED)" if val == 0.0 else f"{val:.2f}%"
        vcol = "#047857" if val == 0.0 else "#0f172a"
        lines.append(f'  <text x="{bx0+bar_w+6:.1f}" y="{yy+14}" class="val" fill="{vcol}">{vtxt}</text>')

    # ---------- PANEL B: Full 40-Layer Depth Profile (Norms, Sinks, mHC Base) ----------
    bx, by, bw, bh = 482, 72, 434, 410
    lines.append(f'  <rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="10" fill="#ffffff" stroke="#dbeafe" stroke-width="1.5"/>')
    lines.append(f'  <text x="{bx+16}" y="{by+25}" class="ptitle">B. 40-Layer Depth Profile (L0–L39)</text>')
    lines.append(f'  <text x="{bx+16}" y="{by+42}" class="psub">Early norms shift 3.16x more than late; static bases stay tight</text>')

    qx0, qy0, qw, qh = bx + 48, by + 68, 366, 234
    y_max_b = 7.0
    for yt in (0, 2, 4, 6):
        yy = qy0 + qh - (yt / y_max_b) * qh
        lines.append(f'  <line x1="{qx0}" y1="{yy:.1f}" x2="{qx0+qw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="0.9"/>')
        lines.append(f'  <text x="{qx0-7}" y="{yy+3.5:.1f}" text-anchor="end" class="axis">{yt}%</text>')
    lines.append(f'  <line x1="{qx0}" y1="{qy0+qh}" x2="{qx0+qw}" y2="{qy0+qh}" stroke="#64748b" stroke-width="1.5"/>')

    # Shaded L0-L13 vs L14-L39
    xcut = qx0 + (13.5 / 39.0) * qw
    lines.append(f'  <rect x="{qx0}" y="{qy0}" width="{xcut-qx0:.1f}" height="{qh}" fill="#eff6ff" opacity="0.65"/>')
    lines.append(f'  <line x1="{xcut:.1f}" y1="{qy0}" x2="{xcut:.1f}" y2="{qy0+qh}" stroke="#2563eb" stroke-width="1.2" stroke-dasharray="4 3"/>')
    lines.append(f'  <text x="{(qx0+xcut)/2:.1f}" y="{qy0+15}" text-anchor="middle" class="axis" fill="#1d4ed8">L0–13: 4.41%</text>')
    lines.append(f'  <text x="{(xcut+qx0+qw)/2:.1f}" y="{qy0+15}" text-anchor="middle" class="axis" fill="#475569">L14–39: 1.39% (3.16x quieter)</text>')

    def _pts(key: str) -> str:
        pts = []
        for r in p40:
            if key in r:
                xx = qx0 + (r["layer"] / 39.0) * qw
                val = min(y_max_b, r[key]["rel_l2"] * 100.0)
                yy = qy0 + qh - (val / y_max_b) * qh
                pts.append(f"{xx:.1f},{yy:.1f}")
        return " ".join(pts)

    lines.append(f'  <polyline points="{_pts("attn_norm")}" fill="none" stroke="#1d4ed8" stroke-width="2.4"/>')
    lines.append(f'  <polyline points="{_pts("ffn_norm")}" fill="none" stroke="#0d9488" stroke-width="2.0" stroke-dasharray="5 3"/>')
    lines.append(f'  <polyline points="{_pts("attn_sink")}" fill="none" stroke="#e11d48" stroke-width="1.9"/>')
    lines.append(f'  <polyline points="{_pts("hc_attn_base")}" fill="none" stroke="#f59e0b" stroke-width="1.8"/>')

    for xt in (0, 10, 14, 20, 30, 39):
        xx = qx0 + (xt / 39.0) * qw
        lines.append(f'  <text x="{xx:.1f}" y="{qy0+qh+15}" text-anchor="middle" class="axis">L{xt}</text>')

    lines.append(f'  <rect x="{bx+16}" y="{by+330}" width="{bw-32}" height="64" rx="6" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1"/>')
    lines.append(f'  <line x1="{bx+26}" y1="{by+348}" x2="{bx+44}" y2="{by+348}" stroke="#1d4ed8" stroke-width="2.4"/>')
    lines.append(f'  <text x="{bx+50}" y="{by+352}" class="axis">attn_norm (peak L3=6.30%)</text>')
    lines.append(f'  <line x1="{bx+222}" y1="{by+348}" x2="{bx+240}" y2="{by+348}" stroke="#0d9488" stroke-width="2.0" stroke-dasharray="4 3"/>')
    lines.append(f'  <text x="{bx+246}" y="{by+352}" class="axis">ffn_norm</text>')
    lines.append(f'  <line x1="{bx+26}" y1="{by+372}" x2="{bx+44}" y2="{by+372}" stroke="#e11d48" stroke-width="2.0"/>')
    lines.append(f'  <text x="{bx+50}" y="{by+376}" class="axis">attn_sink (0.58% mean)</text>')
    lines.append(f'  <line x1="{bx+222}" y1="{by+372}" x2="{bx+240}" y2="{by+372}" stroke="#f59e0b" stroke-width="2.0"/>')
    lines.append(f'  <text x="{bx+246}" y="{by+376}" class="axis">mHC static base (&lt;1%)</text>')

    # ---------- PANEL C: Full-Rank SVD Signature (Official Foundation vs Surgical Edit) ----------
    cx, cy, cw, ch = 932, 72, 406, 410
    lines.append(f'  <rect x="{cx}" y="{cy}" width="{cw}" height="{ch}" rx="10" fill="#ffffff" stroke="#dbeafe" stroke-width="1.5"/>')
    lines.append(f'  <text x="{cx+16}" y="{cy+25}" class="ptitle">C. SVD Forensic Fingerprint (5,120×5,120)</text>')
    lines.append(f'  <text x="{cx+16}" y="{cy+42}" class="psub">Instantly separates full continual training vs surgical edits</text>')

    # Box 1: Official 1017->1214 Full-Rank Update
    lines.append(f'  <rect x="{cx+16}" y="{cy+58}" width="{cw-32}" height="128" rx="8" fill="#eff6ff" stroke="#93c5fd" stroke-width="1.4"/>')
    lines.append(f'  <text x="{cx+28}" y="{cy+79}" class="ptitle" fill="#1e3a8a">Official DeepSeek 1017 → 1214 (Full-Rank)</text>')
    lines.append(f'  <text x="{cx+28}" y="{cy+100}" class="val" fill="#1d4ed8">ΔW PR = 2,389–2,984 / 5,120 (47%–58% rank!)</text>')
    lines.append(f'  <text x="{cx+28}" y="{cy+119}" class="axis">ΔW k95 = 3,566–3,700 · k50 = 939–1,090</text>')
    lines.append(f'  <text x="{cx+28}" y="{cy+137}" class="axis">FP8 Codes Flipped: 77.4%–79.6% (Rel-L2 11.7%)</text>')
    lines.append(f'  <text x="{cx+28}" y="{cy+155}" class="axis">Engram 183.1 GiB Tables: 32.2%–33.9% updated</text>')
    lines.append(f'  <text x="{cx+28}" y="{cy+173}" class="axis">W_1214 L39 Thin-Shell: PR drops 3,189 → 1,378</text>')

    # Box 2: Contrast vs Surgical Weight Edit
    lines.append(f'  <rect x="{cx+16}" y="{cy+200}" width="{cw-32}" height="96" rx="8" fill="#fff1f2" stroke="#fda4af" stroke-width="1.2"/>')
    lines.append(f'  <text x="{cx+28}" y="{cy+220}" class="val" fill="#9f1239">Contrast: Surgical Post-Hoc Edit (DWM α=4.0)</text>')
    lines.append(f'  <text x="{cx+28}" y="{cy+240}" class="axis">ΔW PR = 1.00 (FP32) / 1.19–1.24 (FP8)</text>')
    lines.append(f'  <text x="{cx+28}" y="{cy+258}" class="axis">ΔW k95 = 1 (FP32) / 558–901 (FP8 rounding)</text>')
    lines.append(f'  <text x="{cx+28}" y="{cy+276}" class="axis">22/22 untouched shards · 7/7 template bit-exact</text>')

    # Box 3: Template & Policy Note
    lines.append(f'  <rect x="{cx+16}" y="{cy+310}" width="{cw-32}" height="84" rx="8" fill="#ecfdf5" stroke="#6ee7b7" stroke-width="1.3"/>')
    lines.append(f'  <text x="{cx+28}" y="{cy+330}" class="val" fill="#065f46">Official 1214 Chat Template &amp; Architecture</text>')
    lines.append(f'  <text x="{cx+28}" y="{cy+349}" class="axis">config.json &amp; tokenizer.json: 100% BIT-IDENTICAL</text>')
    lines.append(f'  <text x="{cx+28}" y="{cy+366}" class="axis">chat_template + encoding.py: tool/prompt fix</text>')
    lines.append(f'  <text x="{cx+28}" y="{cy+383}" class="axis" fill="#047857">Reproducible via: cortex xray (1 laptop, 6m 26s)</text>')

    lines.append(f'  <text x="26" y="{H-12}" class="axis">Independent Audit by James Jackson (@unifiedenergy11) · CORTEX Open Research Laboratory · Upstream Models: deepseek-ai/DeepSeek-V4.1-Flash-1017 &amp; -1214 (MIT)</text>')
    lines.append("</svg>")

    OUT_SVG.write_text("\n".join(lines), encoding="utf-8")
    print(f"WROTE {OUT_SVG} ({OUT_SVG.stat().st_size:,} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
