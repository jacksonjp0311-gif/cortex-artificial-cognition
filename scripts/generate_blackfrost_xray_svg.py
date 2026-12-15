#!/usr/bin/env python3
"""Generate publication-grade vector SVG for the COMPLETE 48-Shard / All-26-Layer CORTEX DeepSeek-V4.1 Audit."""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
AUDIT_DIR = REPO_ROOT / "data" / "external_audits" / "blackfrost_dsv41_derisked"
R1 = AUDIT_DIR / "cortex_blackfrost_dsv41_xray_review.json"
R2 = AUDIT_DIR / "cortex_blackfrost_48shard_complete_audit.json"
OUT_SVG = REPO_ROOT / "docs" / "assets" / "blackfrost_dsv41_fp8_xray.svg"


def main() -> int:
    d1 = json.loads(R1.read_text(encoding="utf-8"))
    d2 = json.loads(R2.read_text(encoding="utf-8"))
    bank = d1["direction_bank_audit"]
    layers26 = d2["all_26_edited_layers"]
    s26 = d2["all_26_edited_layers_summary"]

    W, H = 1360, 510
    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        "  <defs>",
        '    <linearGradient id="bgGrad" x1="0" y1="0" x2="1" y2="1">',
        '      <stop offset="0%" stop-color="#f8fafc"/>',
        '      <stop offset="100%" stop-color="#eff6ff"/>',
        "    </linearGradient>",
        '    <linearGradient id="fp8Red" x1="0" y1="0" x2="0" y2="1">',
        '      <stop offset="0%" stop-color="#e11d48"/>',
        '      <stop offset="100%" stop-color="#be123c"/>',
        "    </linearGradient>",
        '    <linearGradient id="fp32Blue" x1="0" y1="0" x2="0" y2="1">',
        '      <stop offset="0%" stop-color="#2563eb"/>',
        '      <stop offset="100%" stop-color="#1d4ed8"/>',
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
        '  <text x="26" y="34" class="title">CORTEX Complete 48-Shard / All-26-Layer Audit: Blackfrost DeepSeek-V4.1-Flash-1214-DERISKED-FP8</text>',
        f'  <text x="26" y="53" class="sub">22/22 Untouched Shards (295.84 GiB) + 7/7 Config/Template/Tokenizer Files BIT-IDENTICAL · 52/52 Patched Tensors Verified · Receipt {d2["sha256"][:14]}</text>',
    ]

    # ---------- PANEL A: ALL 26 EDITED LAYERS (L14..L39) Orthogonal Leakage Explosion ----------
    ax, ay, aw, ah = 22, 72, 444, 404
    lines.append(f'  <rect x="{ax}" y="{ay}" width="{aw}" height="{ah}" rx="10" fill="#ffffff" stroke="#dbeafe" stroke-width="1.5"/>')
    lines.append(f'  <text x="{ax+16}" y="{ay+25}" class="ptitle">A. All 26 Edited Layers (L14–L39): FP8 Orth Leak</text>')
    lines.append(f'  <text x="{ax+16}" y="{ay+42}" class="psub">Median 99.16% (144x) FP8 noise · Peak L22: 13.0% (208x, k95=901)</text>')

    px0, py0, pw, ph = ax + 46, ay + 70, 380, 232
    y_max = 15.0
    for yt in (0, 3, 6, 9, 12, 15):
        yy = py0 + ph - (yt / y_max) * ph
        lines.append(f'  <line x1="{px0}" y1="{yy:.1f}" x2="{px0+pw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="0.9"/>')
        lines.append(f'  <text x="{px0-7}" y="{yy+3.5:.1f}" text-anchor="end" class="axis">{yt}%</text>')
    lines.append(f'  <line x1="{px0}" y1="{py0+ph}" x2="{px0+pw}" y2="{py0+ph}" stroke="#64748b" stroke-width="1.5"/>')

    # Draw all 26 bars (crimson deployed FP8 orth share) + blue baseline line (~0.08% ideal FP32!)
    bar_slot = pw / 26.0
    fp32_pts = []
    for idx, rec in enumerate(layers26):
        li = rec["layer"]
        dep_pct = rec["deployed_fp8_orth_energy_share"] * 100.0
        fp32_pct = rec["ideal_fp32_orth_energy_share"] * 100.0
        bx = px0 + idx * bar_slot + 2.0
        bw_bar = max(4.0, bar_slot - 4.0)
        bh_bar = (dep_pct / y_max) * ph
        fill = "#9f1239" if li == 22 else "url(#fp8Red)"
        lines.append(f'  <rect x="{bx:.1f}" y="{py0+ph-bh_bar:.1f}" width="{bw_bar:.1f}" height="{bh_bar:.1f}" rx="2" fill="{fill}"/>')
        fx = bx + bw_bar * 0.5
        fy = py0 + ph - (fp32_pct / y_max) * ph
        fp32_pts.append(f"{fx:.1f},{fy:.1f}")
        if li in (14, 18, 22, 27, 33, 39):
            lines.append(f'  <text x="{fx:.1f}" y="{py0+ph+15}" text-anchor="middle" class="axis">L{li}</text>')
        if li == 22:
            lines.append(f'  <text x="{fx:.1f}" y="{py0+ph-bh_bar-6:.1f}" text-anchor="middle" class="val" fill="#9f1239">13.0% (L22)</text>')

    lines.append(f'  <polyline points="{" ".join(fp32_pts)}" fill="none" stroke="#1d4ed8" stroke-width="2.6"/>')
    lines.append(f'  <rect x="{px0+pw-212}" y="{py0+3}" width="210" height="19" rx="4" fill="#eff6ff" stroke="#93c5fd" stroke-width="1"/>')
    lines.append(f'  <line x1="{px0+pw-204}" y1="{py0+12.5}" x2="{px0+pw-190}" y2="{py0+12.5}" stroke="#1d4ed8" stroke-width="2.6"/>')
    lines.append(f'  <text x="{px0+pw-185}" y="{py0+16}" class="axis" fill="#1d4ed8">Ideal FP32: 0.08% med (k95=1)</text>')

    # Legend & anchor callout box inside Panel A
    lines.append(f'  <rect x="{ax+16}" y="{ay+330}" width="{aw-32}" height="58" rx="6" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1"/>')
    lines.append(f'  <text x="{ax+26}" y="{ay+348}" class="val">6 Full 5120x5120 SVD Anchors (Ideal k95 = 1 on all 6):</text>')
    lines.append(f'  <text x="{ax+26}" y="{ay+365}" class="axis">L14→579 · L18→558 · L22→901 · L27→682 · L33→781 · L39→751</text>')
    lines.append(f'  <text x="{ax+26}" y="{ay+380}" class="axis" fill="#be123c">All 26 layers: FP8 share 98.64%–99.38% (87.5x–207.9x row-norm)</text>')

    # ---------- PANEL B: [40, 5120] Direction Bank Phase Boundary ----------
    bx, by, bw, bh = 482, 72, 434, 404
    lines.append(f'  <rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="10" fill="#ffffff" stroke="#dbeafe" stroke-width="1.5"/>')
    lines.append(f'  <text x="{bx+16}" y="{by+25}" class="ptitle">B. Direction Bank Geometry (40 Layers x 5,120d)</text>')
    lines.append(f'  <text x="{bx+16}" y="{by+42}" class="psub">Independently validates excluding rotating early L0–L13</text>')

    qx0, qy0, qw, qh = bx + 46, by + 70, 368, 232
    x_cut = qx0 + (13.5 / 39.0) * qw
    lines.append(f'  <rect x="{qx0}" y="{qy0}" width="{x_cut-qx0:.1f}" height="{qh}" fill="#fef3c7" opacity="0.55"/>')
    lines.append(f'  <rect x="{x_cut:.1f}" y="{qy0}" width="{qx0+qw-x_cut:.1f}" height="{qh}" fill="#ecfdf5" opacity="0.55"/>')
    lines.append(f'  <line x1="{x_cut:.1f}" y1="{qy0}" x2="{x_cut:.1f}" y2="{qy0+qh}" stroke="#047857" stroke-width="1.5" stroke-dasharray="5 4"/>')
    lines.append(f'  <text x="{(qx0+x_cut)/2:.1f}" y="{qy0+16}" text-anchor="middle" class="axis" fill="#b45309">L0–L13 Untouched</text>')
    lines.append(f'  <text x="{(x_cut+qx0+qw)/2:.1f}" y="{qy0+16}" text-anchor="middle" class="axis" fill="#047857">L14–L39 Patched (PR=4.37)</text>')

    for yt in (0.0, 0.25, 0.50, 0.75, 1.0):
        yy = qy0 + qh - yt * qh
        lines.append(f'  <line x1="{qx0}" y1="{yy:.1f}" x2="{qx0+qw}" y2="{yy:.1f}" stroke="#cbd5e1" stroke-width="0.8"/>')
        lines.append(f'  <text x="{qx0-7}" y="{yy+3.5:.1f}" text-anchor="end" class="axis">{yt:.2f}</text>')

    adj_pts = [f"{qx0 + ((i + 0.5) / 39.0) * qw:.1f},{qy0 + qh - max(0.0, min(1.0, val)) * qh:.1f}" for i, val in enumerate(bank["adj_cos_curve"])]
    mean_pts = [f"{qx0 + (i / 39.0) * qw:.1f},{qy0 + qh - max(0.0, min(1.0, val)) * qh:.1f}" for i, val in enumerate(bank["cos_to_edit_mean_curve"])]
    lines.append(f'  <polyline points="{" ".join(adj_pts)}" fill="none" stroke="#1d4ed8" stroke-width="2.4"/>')
    lines.append(f'  <polyline points="{" ".join(mean_pts)}" fill="none" stroke="#059669" stroke-width="2.2" stroke-dasharray="4 3"/>')

    for xt in (0, 10, 14, 22, 30, 39):
        xx = qx0 + (xt / 39.0) * qw
        lines.append(f'  <text x="{xx:.1f}" y="{qy0+qh+15}" text-anchor="middle" class="axis">L{xt}</text>')

    lines.append(f'  <rect x="{bx+16}" y="{by+330}" width="{bw-32}" height="58" rx="6" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1"/>')
    lines.append(f'  <line x1="{bx+26}" y1="{by+348}" x2="{bx+46}" y2="{by+348}" stroke="#1d4ed8" stroke-width="2.5"/>')
    lines.append(f'  <text x="{bx+52}" y="{by+352}" class="axis">Adj-layer cos: 0.61 early → 0.82 edited (0.94 L39)</text>')
    lines.append(f'  <line x1="{bx+26}" y1="{by+370}" x2="{bx+46}" y2="{by+370}" stroke="#059669" stroke-width="2.2" stroke-dasharray="4 3"/>')
    lines.append(f'  <text x="{bx+52}" y="{by+374}" class="axis">Cos to edited axis: 0.16 early → 0.63 edited</text>')

    # ---------- PANEL C: Full 48-Shard Provenance & 1.32 MiB CORTEX Fix ----------
    cx, cy, cw, ch = 932, 72, 406, 404
    lines.append(f'  <rect x="{cx}" y="{cy}" width="{cw}" height="{ch}" rx="10" fill="#ffffff" stroke="#dbeafe" stroke-width="1.5"/>')
    lines.append(f'  <text x="{cx+16}" y="{cy+25}" class="ptitle">C. 48-Shard Provenance &amp; 1.32 MiB Fix</text>')
    lines.append(f'  <text x="{cx+16}" y="{cy+42}" class="psub">Zero wrapper/template tricks · 100% localized in wo_b</text>')

    # Box 1: Provenance
    lines.append(f'  <rect x="{cx+16}" y="{cy+58}" width="{cw-32}" height="102" rx="8" fill="#eff6ff" stroke="#93c5fd" stroke-width="1.2"/>')
    lines.append(f'  <text x="{cx+28}" y="{cy+78}" class="ptitle" fill="#1e3a8a">100% Weight-Localized Provenance (PASS)</text>')
    lines.append(f'  <text x="{cx+28}" y="{cy+98}" class="axis">Untouched Shards: 22/22 BIT-IDENTICAL (295.84 GiB)</text>')
    lines.append(f'  <text x="{cx+28}" y="{cy+115}" class="axis">Config/Template/Tok: 7/7 BYTE-IDENTICAL to base</text>')
    lines.append(f'  <text x="{cx+28}" y="{cy+132}" class="axis">Non-Target Spot Check: 12/12 BIT-IDENTICAL inside L14–39</text>')
    lines.append(f'  <text x="{cx+28}" y="{cy+149}" class="axis">Patched wo_b Tensors: 52/52 SHA-256 EXACT MATCH</text>')

    # Box 2: Shipped FP8 vs CORTEX FP32 Side-Branch
    lines.append(f'  <rect x="{cx+16}" y="{cy+174}" width="{cw-32}" height="82" rx="8" fill="#fff1f2" stroke="#fda4af" stroke-width="1.2"/>')
    lines.append(f'  <text x="{cx+28}" y="{cy+194}" class="val" fill="#9f1239">Shipped: 26 Rewritten FP8 Shards (179.42 GiB)</text>')
    lines.append(f'  <text x="{cx+28}" y="{cy+213}" class="axis">Codes flipped: 40.6%–47.8% · Median Orth: 11.25%</text>')
    lines.append(f'  <text x="{cx+28}" y="{cy+230}" class="axis">FP8 noise: 99.16% med (144x med / 208x peak L22)</text>')
    lines.append(f'  <text x="{cx+28}" y="{cy+247}" class="axis">k95 rank explosion: 1 → 558..901 (Noise k95~2,700)</text>')

    lines.append(f'  <text x="{cx+cw/2:.1f}" y="{cy+274}" text-anchor="middle" class="tag">▼ 139,150x Smaller · 99.2% Less Orthogonal Leak ▼</text>')

    lines.append(f'  <rect x="{cx+16}" y="{cy+284}" width="{cw-32}" height="104" rx="8" fill="#ecfdf5" stroke="#6ee7b7" stroke-width="1.5"/>')
    lines.append(f'  <text x="{cx+28}" y="{cy+304}" class="val" fill="#065f46">CORTEX Fix: 26-Layer Rank-1 FP32 Side-Branch</text>')
    lines.append(f'  <text x="{cx+28}" y="{cy+324}" class="val" fill="#047857">Footprint: 1.32 MiB (26 x 13,312 x 4B)</text>')
    lines.append(f'  <text x="{cx+28}" y="{cy+342}" class="axis">Base FP8 weights: 0.00% touched (zero rounding floor)</text>')
    lines.append(f'  <text x="{cx+28}" y="{cy+359}" class="axis">Exact k95 = 1 (0.08% med orth) · live alpha toggle</text>')
    lines.append(f'  <text x="{cx+28}" y="{cy+376}" class="axis" fill="#047857">Audited from 1 laptop in 4m 44s (zero 475 GB download)</text>')

    lines.append(f'  <text x="26" y="{H-12}" class="axis">Independent Audit by James Jackson (@unifiedenergy11) · CORTEX Open Research Laboratory · Source: Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8 (MIT) &amp; DeepSeek AI (MIT)</text>')
    lines.append("</svg>")

    OUT_SVG.write_text("\n".join(lines), encoding="utf-8")
    print(f"WROTE {OUT_SVG} ({OUT_SVG.stat().st_size:,} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
