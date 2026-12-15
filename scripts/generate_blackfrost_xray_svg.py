#!/usr/bin/env python3
"""Generate publication-grade vector SVG for the CORTEX Blackfrost DeepSeek-V4.1 X-Ray Review."""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RECEIPT = REPO_ROOT / "data" / "external_audits" / "blackfrost_dsv41_derisked" / "cortex_blackfrost_dsv41_xray_review.json"
OUT_SVG = REPO_ROOT / "docs" / "assets" / "blackfrost_dsv41_fp8_xray.svg"


def main() -> int:
    d = json.loads(RECEIPT.read_text(encoding="utf-8"))
    xrays = d["surgical_tensor_xrays"]
    bank = d["direction_bank_audit"]

    W, H = 1320, 490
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
        '    <linearGradient id="emGreen" x1="0" y1="0" x2="0" y2="1">',
        '      <stop offset="0%" stop-color="#10b981"/>',
        '      <stop offset="100%" stop-color="#047857"/>',
        "    </linearGradient>",
        "    <style>",
        "      .title { font: 700 17px 'Segoe UI', system-ui, sans-serif; fill: #0f172a; }",
        "      .sub { font: 500 11.5px 'Segoe UI', system-ui, sans-serif; fill: #475569; }",
        "      .ptitle { font: 700 13.5px 'Segoe UI', system-ui, sans-serif; fill: #0f172a; }",
        "      .psub { font: 500 10.5px 'Segoe UI', system-ui, sans-serif; fill: #64748b; }",
        "      .axis { font: 600 10px 'JetBrains Mono', Consolas, monospace; fill: #475569; }",
        "      .val { font: 700 10.5px 'JetBrains Mono', Consolas, monospace; fill: #0f172a; }",
        "      .tag { font: 700 10px 'JetBrains Mono', Consolas, monospace; fill: #1d4ed8; }",
        "    </style>",
        "  </defs>",
        f'  <rect x="0" y="0" width="{W}" height="{H}" rx="14" fill="url(#bgGrad)" stroke="#cbd5e1" stroke-width="1.5"/>',
        '  <text x="28" y="34" class="title">CORTEX Frontier X-Ray: Blackfrost DeepSeek-V4.1-Flash-1214-DERISKED-FP8 (Zero 475 GB Download)</text>',
        f'  <text x="28" y="53" class="sub">HTTP Byte-Range Surgical Audit (L13 Control + L14, L18, L39 wo_b [5120x8192]) · SHA-256 Verified Against Published Manifest · Receipt {d["sha256"][:14]}</text>',
    ]

    # ---------- PANEL A: Orthogonal Leakage Explosion (Ideal FP32 vs Deployed FP8) ----------
    ax, ay, aw, ah = 24, 74, 405, 386
    lines.append(f'  <rect x="{ax}" y="{ay}" width="{aw}" height="{ah}" rx="10" fill="#ffffff" stroke="#dbeafe" stroke-width="1.5"/>')
    lines.append(f'  <text x="{ax+16}" y="{ay+26}" class="ptitle">A. Orthogonal Weight Leakage (FP32 vs FP8)</text>')
    lines.append(f'  <text x="{ax+16}" y="{ay+43}" class="psub">98.6%–98.9% of off-target drift is 3-bit FP8 rounding noise</text>')

    # Bar chart plot area
    px0, py0, pw, ph = ax + 56, ay + 78, 326, 224
    y_max = 12.5
    for ytick in (0, 3, 6, 9, 12):
        yy = py0 + ph - (ytick / y_max) * ph
        lines.append(f'  <line x1="{px0}" y1="{yy:.1f}" x2="{px0+pw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'  <text x="{px0-8}" y="{yy+3.5:.1f}" text-anchor="end" class="axis">{ytick}%</text>')
    lines.append(f'  <line x1="{px0}" y1="{py0+ph}" x2="{px0+pw}" y2="{py0+ph}" stroke="#64748b" stroke-width="1.5"/>')

    layers_a = [("L14", xrays["L14"]), ("L18", xrays["L18"]), ("L39", xrays["L39"])]
    slot_w = pw / 3.0
    for idx, (lbl, rec) in enumerate(layers_a):
        cx = px0 + idx * slot_w + slot_w * 0.5
        fp32_pct = rec["three_term_par_orth"]["ideal_fp32_sum_t1_t2"]["orthogonal_energy_share"] * 100.0
        dep_pct = rec["three_term_par_orth"]["deployed_total"]["orthogonal_energy_share"] * 100.0
        k95_dep = rec["svd_spectra"]["deployed_fp8_delta"]["k95"]
        ratio = rec["orthogonal_leakage_attribution"]["fp8_over_rownorm_leak_ratio"]

        h1 = max(3.5, (fp32_pct / y_max) * ph)
        h2 = (dep_pct / y_max) * ph
        bx1, bx2 = cx - 36, cx + 4
        lines.append(f'  <rect x="{bx1:.1f}" y="{py0+ph-h1:.1f}" width="32" height="{h1:.1f}" rx="3" fill="url(#fp32Blue)"/>')
        lines.append(f'  <text x="{bx1+16:.1f}" y="{py0+ph-h1-6:.1f}" text-anchor="middle" class="axis" fill="#1d4ed8">{fp32_pct:.2f}%</text>')
        lines.append(f'  <rect x="{bx2:.1f}" y="{py0+ph-h2:.1f}" width="32" height="{h2:.1f}" rx="3" fill="url(#fp8Red)"/>')
        lines.append(f'  <text x="{bx2+16:.1f}" y="{py0+ph-h2-6:.1f}" text-anchor="middle" class="val" fill="#be123c">{dep_pct:.1f}%</text>')
        lines.append(f'  <text x="{cx:.1f}" y="{py0+ph+18}" text-anchor="middle" class="val">{lbl} wo_b</text>')
        lines.append(f'  <text x="{cx:.1f}" y="{py0+ph+33}" text-anchor="middle" class="axis">k95: 1→{k95_dep}</text>')
        lines.append(f'  <text x="{cx:.1f}" y="{py0+ph+47}" text-anchor="middle" class="axis" fill="#be123c">{ratio:.0f}x FP8</text>')

    # Legend A
    lines.append(f'  <rect x="{ax+24}" y="{ay+360}" width="12" height="12" rx="2" fill="url(#fp32Blue)"/>')
    lines.append(f'  <text x="{ax+42}" y="{ay+370}" class="axis">Ideal FP32 (k95=1)</text>')
    lines.append(f'  <rect x="{ax+185}" y="{ay+360}" width="12" height="12" rx="2" fill="url(#fp8Red)"/>')
    lines.append(f'  <text x="{ax+203}" y="{ay+370}" class="axis">Deployed FP8 E4M3FN</text>')

    # ---------- PANEL B: [40, 5120] Direction Bank Phase Crystallization (L0..L39) ----------
    bx, by, bw, bh = 446, 74, 444, 386
    lines.append(f'  <rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="10" fill="#ffffff" stroke="#dbeafe" stroke-width="1.5"/>')
    lines.append(f'  <text x="{bx+16}" y="{by+26}" class="ptitle">B. Direction Bank Geometry (40 Layers x 5,120d)</text>')
    lines.append(f'  <text x="{bx+16}" y="{by+43}" class="psub">Independently validates excluding rotating early L0–L13</text>')

    qx0, qy0, qw, qh = bx + 48, by + 76, 374, 226
    # Shaded L0-L13 excluded zone vs L14-L39 edited zone
    x_cut = qx0 + (13.5 / 39.0) * qw
    lines.append(f'  <rect x="{qx0}" y="{qy0}" width="{x_cut-qx0:.1f}" height="{qh}" fill="#fef3c7" opacity="0.55"/>')
    lines.append(f'  <rect x="{x_cut:.1f}" y="{qy0}" width="{qx0+qw-x_cut:.1f}" height="{qh}" fill="#ecfdf5" opacity="0.55"/>')
    lines.append(f'  <line x1="{x_cut:.1f}" y1="{qy0}" x2="{x_cut:.1f}" y2="{qy0+qh}" stroke="#047857" stroke-width="1.5" stroke-dasharray="5 4"/>')
    lines.append(f'  <text x="{(qx0+x_cut)/2:.1f}" y="{qy0+16}" text-anchor="middle" class="axis" fill="#b45309">L0–L13 Excluded</text>')
    lines.append(f'  <text x="{(x_cut+qx0+qw)/2:.1f}" y="{qy0+16}" text-anchor="middle" class="axis" fill="#047857">L14–L39 Edited (PR=4.37)</text>')

    for yt in (0.0, 0.25, 0.50, 0.75, 1.0):
        yy = qy0 + qh - yt * qh
        lines.append(f'  <line x1="{qx0}" y1="{yy:.1f}" x2="{qx0+qw}" y2="{yy:.1f}" stroke="#cbd5e1" stroke-width="0.8"/>')
        lines.append(f'  <text x="{qx0-7}" y="{yy+3.5:.1f}" text-anchor="end" class="axis">{yt:.2f}</text>')

    adj_pts = []
    for i, val in enumerate(bank["adj_cos_curve"]):
        xx = qx0 + ((i + 0.5) / 39.0) * qw
        yy = qy0 + qh - max(0.0, min(1.0, val)) * qh
        adj_pts.append(f"{xx:.1f},{yy:.1f}")
    mean_pts = []
    for i, val in enumerate(bank["cos_to_edit_mean_curve"]):
        xx = qx0 + (i / 39.0) * qw
        yy = qy0 + qh - max(0.0, min(1.0, val)) * qh
        mean_pts.append(f"{xx:.1f},{yy:.1f}")

    lines.append(f'  <polyline points="{" ".join(adj_pts)}" fill="none" stroke="#1d4ed8" stroke-width="2.4"/>')
    lines.append(f'  <polyline points="{" ".join(mean_pts)}" fill="none" stroke="#059669" stroke-width="2.2" stroke-dasharray="4 3"/>')

    for xt in (0, 10, 14, 20, 30, 39):
        xx = qx0 + (xt / 39.0) * qw
        lines.append(f'  <text x="{xx:.1f}" y="{qy0+qh+16}" text-anchor="middle" class="axis">L{xt}</text>')

    # Legend & summary B
    lines.append(f'  <line x1="{bx+20}" y1="{by+338}" x2="{bx+42}" y2="{by+338}" stroke="#1d4ed8" stroke-width="2.5"/>')
    lines.append(f'  <text x="{bx+48}" y="{by+342}" class="axis">Adj-layer cos (0.61 early → 0.82 edited, 0.94 L39)</text>')
    lines.append(f'  <line x1="{bx+20}" y1="{by+360}" x2="{bx+42}" y2="{by+360}" stroke="#059669" stroke-width="2.2" stroke-dasharray="4 3"/>')
    lines.append(f'  <text x="{bx+48}" y="{by+364}" class="axis">Cos to edited axis (0.16 early → 0.63 edited)</text>')

    # ---------- PANEL C: CORTEX Constructive Fix (193 GB FP8 vs 1.32 MiB FP32) ----------
    cx, cy, cw, ch = 907, 74, 389, 386
    lines.append(f'  <rect x="{cx}" y="{cy}" width="{cw}" height="{ch}" rx="10" fill="#ffffff" stroke="#dbeafe" stroke-width="1.5"/>')
    lines.append(f'  <text x="{cx+16}" y="{cy+26}" class="ptitle">C. CORTEX Fix: Rank-1 FP32 Side-Branch</text>')
    lines.append(f'  <text x="{cx+16}" y="{cy+43}" class="psub">W_fp8(x) + u_fp32(v_fp32^T x) eliminates 98.8% leak</text>')

    # Card 1: Rewritten 26 FP8 Shards
    lines.append(f'  <rect x="{cx+18}" y="{cy+64}" width="{cw-36}" height="128" rx="8" fill="#fff1f2" stroke="#fda4af" stroke-width="1.2"/>')
    lines.append(f'  <text x="{cx+32}" y="{cy+86}" class="ptitle" fill="#9f1239">Shipped: 26 Rewritten FP8 Shards</text>')
    lines.append(f'  <text x="{cx+32}" y="{cy+108}" class="val" fill="#be123c">Patch Footprint : 179.4 GiB (26 of 48 shards)</text>')
    lines.append(f'  <text x="{cx+32}" y="{cy+128}" class="axis">FP8 Codes Flipped: 44.4% – 47.8% of wo_b</text>')
    lines.append(f'  <text x="{cx+32}" y="{cy+147}" class="axis">Effective Rank k95: 558 – 751 (Noise k95=2,773)</text>')
    lines.append(f'  <text x="{cx+32}" y="{cy+166}" class="axis">Orthogonal Leakage: 8.83% – 10.83% of ΔW²</text>')

    # Arrow down
    lines.append(f'  <text x="{cx+cw/2:.1f}" y="{cy+211}" text-anchor="middle" class="tag">▼ 139,150x Smaller · 98.8% Less Orthogonal Leak ▼</text>')

    # Card 2: CORTEX FP32 Side-Branch
    lines.append(f'  <rect x="{cx+18}" y="{cy+224}" width="{cw-36}" height="142" rx="8" fill="#ecfdf5" stroke="#6ee7b7" stroke-width="1.5"/>')
    lines.append(f'  <text x="{cx+32}" y="{cy+246}" class="ptitle" fill="#065f46">Proposed: 26-Layer Rank-1 FP32 Branch</text>')
    lines.append(f'  <text x="{cx+32}" y="{cy+268}" class="val" fill="#047857">Patch Footprint : 1.32 MiB (26 x 13,312 x 4B)</text>')
    lines.append(f'  <text x="{cx+32}" y="{cy+288}" class="axis">Base FP8 Codes  : 0.00% touched (bit-exact)</text>')
    lines.append(f'  <text x="{cx+32}" y="{cy+307}" class="axis">Effective Rank k95: 1 (PR = 1.00 exact)</text>')
    lines.append(f'  <text x="{cx+32}" y="{cy+326}" class="axis">Orthogonal Leakage: 0.095% – 0.113% (Row-Norm)</text>')
    lines.append(f'  <text x="{cx+32}" y="{cy+347}" class="axis" fill="#047857">Exact alpha sweep (1.0..4.0) toggleable live!</text>')

    # Footer
    lines.append(f'  <text x="28" y="{H-12}" class="axis">Independent Audit by James Jackson · CORTEX Open Research Laboratory · Source Model: Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8 (MIT)</text>')
    lines.append("</svg>")

    OUT_SVG.write_text("\n".join(lines), encoding="utf-8")
    print(f"WROTE {OUT_SVG} ({OUT_SVG.stat().st_size:,} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
