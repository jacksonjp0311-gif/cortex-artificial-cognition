#!/usr/bin/env python3
"""Generate publication-grade 3-panel vector SVG for CORTEX 0xSero DeepSeek-V4.1-Flash-1214-Obliterated 48-Shard Audit."""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RECEIPT = REPO_ROOT / "data" / "external_audits" / "0xsero_dsv41_obliterated" / "cortex_0xsero_48shard_complete_audit.json"
OUT_SVG = REPO_ROOT / "docs" / "assets" / "0xsero_dsv41_mxfp4_xray.svg"


def main() -> int:
    d = json.loads(RECEIPT.read_text(encoding="utf-8"))
    layers = d["depth_rank_and_precision_audits"]
    lex = d["shard43_head_lexotomy_audit"]["special_rows"]
    h256 = d["shard43_head_lexotomy_audit"]["control_256_rows_1000_1255"]

    W, H = 1360, 540
    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        "  <defs>",
        '    <linearGradient id="bgGrad" x1="0" y1="0" x2="1" y2="1">',
        '      <stop offset="0%" stop-color="#f8fafc"/>',
        '      <stop offset="100%" stop-color="#eff6ff"/>',
        "    </linearGradient>",
        '    <linearGradient id="barBlue" x1="0" y1="0" x2="0" y2="1">',
        '      <stop offset="0%" stop-color="#3b82f6"/>',
        '      <stop offset="100%" stop-color="#1d4ed8"/>',
        "    </linearGradient>",
        '    <linearGradient id="barCrimson" x1="0" y1="0" x2="0" y2="1">',
        '      <stop offset="0%" stop-color="#f43f5e"/>',
        '      <stop offset="100%" stop-color="#be123c"/>',
        "    </linearGradient>",
        '    <linearGradient id="barEmerald" x1="0" y1="0" x2="0" y2="1">',
        '      <stop offset="0%" stop-color="#10b981"/>',
        '      <stop offset="100%" stop-color="#047857"/>',
        "    </linearGradient>",
        "    <style>",
        "      .title { font: 700 17px 'Segoe UI', system-ui, sans-serif; fill: #0f172a; }",
        "      .sub { font: 500 11.4px 'Segoe UI', system-ui, sans-serif; fill: #475569; }",
        "      .ptitle { font: 700 13.5px 'Segoe UI', system-ui, sans-serif; fill: #0f172a; }",
        "      .psub { font: 500 10.3px 'Segoe UI', system-ui, sans-serif; fill: #64748b; }",
        "      .axis { font: 600 9.8px 'JetBrains Mono', Consolas, monospace; fill: #475569; }",
        "      .val { font: 700 10px 'JetBrains Mono', Consolas, monospace; fill: #0f172a; }",
        "      .mini { font: 600 9.1px 'JetBrains Mono', Consolas, monospace; fill: #334155; }",
        "    </style>",
        "  </defs>",
        f'  <rect x="0" y="0" width="{W}" height="{H}" rx="14" fill="url(#bgGrad)" stroke="#cbd5e1" stroke-width="1.5"/>',
        '  <text x="26" y="34" class="title">CORTEX 48-Shard MXFP4/FP8/BF16 X-Ray: 0xSero/DeepSeek-V4.1-Flash-1214-Obliterated</text>',
        f'  <text x="26" y="53" class="sub">Zero-475-GB HTTP Byte-Range Audit · 35/37 Non-Weight Identical · 100% UE8M0 Scales Locked · Receipt {d["sha256"][:14]} · Runtime 3m 18s</text>',
    ]

    # ---------- PANEL A: Precision Quantization Tax Law (BF16 vs FP8 vs MXFP4) ----------
    ax, ay, aw, ah = 22, 72, 444, 434
    lines.append(f'  <rect x="{ax}" y="{ay}" width="{aw}" height="{ah}" rx="10" fill="#ffffff" stroke="#dbeafe" stroke-width="1.5"/>')
    lines.append(f'  <text x="{ax+16}" y="{ay+25}" class="ptitle">A. Precision Tax: Same Edit Across 3 Bit-Widths</text>')
    lines.append(f'  <text x="{ax+16}" y="{ay+42}" class="psub">Orthogonal rounding energy share (%) outside claimed rank r</text>')

    px0, py0, pw, ph = ax + 46, ay + 68, 378, 224
    y_max = 80.0
    for yt in (0, 20, 40, 60, 80):
        yy = py0 + ph - (yt / y_max) * ph
        lines.append(f'  <line x1="{px0}" y1="{yy:.1f}" x2="{px0+pw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="0.9"/>')
        lines.append(f'  <text x="{px0-7}" y="{yy+3.5:.1f}" text-anchor="end" class="axis">{yt}%</text>')
    lines.append(f'  <line x1="{px0}" y1="{py0+ph}" x2="{px0+pw}" y2="{py0+ph}" stroke="#64748b" stroke-width="1.5"/>')

    gw = pw / len(layers)
    bw_bar = 14.0
    for i, row in enumerate(layers):
        cx_g = px0 + (i + 0.5) * gw
        bf_o = row["bf16_moe_gate"]["orth_energy_frac"] * 100.0
        fp8_o = row["fp8_attn_wo_b"]["orth_energy_frac"] * 100.0
        mx_o = row["mxfp4_expert0_w2"]["orth_energy_frac"] * 100.0

        for j, (val, fill, col) in enumerate((
            (bf_o, "url(#barEmerald)", "#047857"),
            (fp8_o, "url(#barBlue)", "#1d4ed8"),
            (mx_o, "url(#barCrimson)", "#be123c"),
        )):
            bx_i = cx_g - 22.5 + j * 15.5
            bh_i = max(2.5, (val / y_max) * ph)
            by_i = py0 + ph - bh_i
            lines.append(f'  <rect x="{bx_i:.1f}" y="{by_i:.1f}" width="{bw_bar:.1f}" height="{bh_i:.1f}" rx="2.5" fill="{fill}"/>')
            if j == 2:
                lines.append(f'  <text x="{bx_i + bw_bar/2:.1f}" y="{by_i - 5:.1f}" text-anchor="middle" class="mini" fill="{col}">{val:.0f}%</text>')
            elif j == 1:
                lines.append(f'  <text x="{bx_i + bw_bar/2:.1f}" y="{by_i - 5:.1f}" text-anchor="middle" class="mini" fill="{col}">{val:.0f}%</text>')

        lines.append(f'  <text x="{cx_g:.1f}" y="{py0+ph+15}" text-anchor="middle" class="val">L{row["layer"]:02d}</text>')
        lines.append(f'  <text x="{cx_g:.1f}" y="{py0+ph+28}" text-anchor="middle" class="mini" fill="#047857">r={row["claimed_rank"]}</text>')

    # Legend & SQNR callout box inside Panel A
    lines.append(f'  <rect x="{ax+16}" y="{ay+334}" width="{aw-32}" height="86" rx="7" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1"/>')
    lines.append(f'  <rect x="{ax+26}" y="{ay+347}" width="10" height="10" rx="2" fill="#059669"/>')
    lines.append(f'  <text x="{ax+41}" y="{ay+356}" class="mini">BF16 Gate (7b mant): 0.39% med orth · k95=1/2/3</text>')
    lines.append(f'  <rect x="{ax+26}" y="{ay+367}" width="10" height="10" rx="2" fill="#2563eb"/>')
    lines.append(f'  <text x="{ax+41}" y="{ay+376}" class="mini">FP8 wo_b (3b mant): 40.55% med orth · 104x BF16</text>')
    lines.append(f'  <rect x="{ax+26}" y="{ay+387}" width="10" height="10" rx="2" fill="#e11d48"/>')
    lines.append(f'  <text x="{ax+41}" y="{ay+396}" class="mini">MXFP4 Exp0 (1b mant): 65.92% med orth · 168x BF16</text>')
    lines.append(f'  <text x="{ax+26}" y="{ay+413}" class="mini" fill="#1d4ed8">SQNR Proof: L39 shared_w2 (9.83% amp) drops to 4.81%, k95=2!</text>')

    # ---------- PANEL B: Irreducible Lattice Noise Floor (% of ||W||_F) + Shard 43 Lexotomy ----------
    bx, by, bw, bh = 482, 72, 434, 434
    lines.append(f'  <rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="10" fill="#ffffff" stroke="#dbeafe" stroke-width="1.5"/>')
    lines.append(f'  <text x="{bx+16}" y="{by+25}" class="ptitle">B. Irreducible Lattice Floor (% of ||W||_F)</text>')
    lines.append(f'  <text x="{bx+16}" y="{by+42}" class="psub">Naive FP8 (Blackfrost) &amp; Locked FP8 (0xSero) hit the SAME floor</text>')

    # Horizontal bar comparison of absolute orthogonal noise ||E_orth||_F / ||W||_F
    floor_rows = [
        ("0xSero BF16 Gate (7b)", 0.165, "#059669", "0.165% ||W||"),
        ("0xSero FP8 wo_b L39 (3b)", 1.852, "#2563eb", "1.85% (|E|=2.73)"),
        ("Blackfrost FP8 L39 (3b)", 1.985, "#7c3aed", "1.99% (|E|=2.93)"),
        ("0xSero FP8 wo_b L14 (3b)", 1.994, "#2563eb", "1.99% (|E|=2.90)"),
        ("Blackfrost FP8 L14 (3b)", 2.036, "#7c3aed", "2.04% (|E|=2.96)"),
        ("0xSero MXFP4 L03 r=1 (1b)", 2.720, "#e11d48", "2.72% (8.6% flip)"),
        ("0xSero MXFP4 L39 r=2 (1b)", 3.882, "#e11d48", "3.88% (10.9% flip)"),
        ("0xSero MXFP4 L14 r=3 (1b)", 4.757, "#9f1239", "4.76% (12.3% flip)"),
    ]
    fx0, fy0, fmax_w = bx + 162, by + 60, 152
    for idx_f, (lbl, pct, col, note) in enumerate(floor_rows):
        yy = fy0 + idx_f * 25.5
        lines.append(f'  <text x="{fx0-8}" y="{yy+13}" text-anchor="end" class="mini">{lbl}</text>')
        w_f = max(4.0, (pct / 5.2) * fmax_w)
        lines.append(f'  <rect x="{fx0}" y="{yy+2}" width="{w_f:.1f}" height="14" rx="3" fill="{col}"/>')
        lines.append(f'  <text x="{fx0+w_f+6:.1f}" y="{yy+13}" class="mini" fill="{col}">{note}</text>')

    # Sub-card 1: Exact 3-Pass Rank Schedule Verified in BF16
    lines.append(f'  <rect x="{bx+16}" y="{by+266}" width="{bw-32}" height="64" rx="7" fill="#ecfdf5" stroke="#6ee7b7" stroke-width="1.2"/>')
    lines.append(f'  <text x="{bx+26}" y="{by+284}" class="val" fill="#065f46">3-Pass Depth Rank Schedule Verified Bit-Exact (BF16)</text>')
    lines.append(f'  <text x="{bx+26}" y="{by+302}" class="mini">L03: r=1 (99.56%, k95=1) · L10: r=2 (99.52%, k95=2)</text>')
    lines.append(f'  <text x="{bx+26}" y="{by+319}" class="mini">L14/22: r=3 (99.7%, k95=3) · L38/39: r=2 (99.9%, k95=2)</text>')

    # Sub-card 2: Shard 43 1-Row CoT-Exit Lexotomy Forensic Reconstruction
    lines.append(f'  <rect x="{bx+16}" y="{by+340}" width="{bw-32}" height="80" rx="7" fill="#eff6ff" stroke="#93c5fd" stroke-width="1.2"/>')
    lines.append(f'  <text x="{bx+26}" y="{by+358}" class="val" fill="#1e3a8a">Shard 43 head.weight &amp; 1-Row CoT Lexotomy Verified</text>')
    lines.append(f'  <text x="{bx+26}" y="{by+376}" class="mini">EOS(1) &amp; &lt;think&gt;(128821): 100% BIT-IDENTICAL to stock</text>')
    lines.append(f'  <text x="{bx+26}" y="{by+393}" class="mini">&lt;/think&gt;(128822): {lex["think_close_128822"]["norm_stock"]:.4f}→{lex["think_close_128822"]["norm_target"]:.4f} (1.0500x, cos=0.999999)</text>')
    lines.append(f'  <text x="{bx+26}" y="{by+410}" class="mini" fill="#1d4ed8">head[1000:1256]: Rank-2 exact (top2={h256["top2_energy_frac"]*100:.2f}%, k95=2)</text>')

    # ---------- PANEL C: 3-Way Provenance Comparison + 1.89 MiB Lossless Fix ----------
    cx, cy, cw, ch = 932, 72, 406, 434
    lines.append(f'  <rect x="{cx}" y="{cy}" width="{cw}" height="{ch}" rx="10" fill="#ffffff" stroke="#dbeafe" stroke-width="1.5"/>')
    lines.append(f'  <text x="{cx+16}" y="{cy+25}" class="ptitle">C. 3-Way DeepSeek-V4.1-Flash Provenance</text>')
    lines.append(f'  <text x="{cx+16}" y="{cy+42}" class="psub">Same 475.25 GiB model · 3 completely different weight signatures</text>')

    # Card 1: Official DeepSeek 1017->1214
    lines.append(f'  <rect x="{cx+16}" y="{cy+56}" width="{cw-32}" height="82" rx="7" fill="#eff6ff" stroke="#93c5fd" stroke-width="1.2"/>')
    lines.append(f'  <text x="{cx+26}" y="{cy+74}" class="val" fill="#1e3a8a">1. Official DeepSeek 1017 → 1214 (Continual Train)</text>')
    lines.append(f'  <text x="{cx+26}" y="{cy+92}" class="mini">48/48 shards (475.25 GiB) · 77.5–79.6% FP8 flips</text>')
    lines.append(f'  <text x="{cx+26}" y="{cy+108}" class="mini">ΔW PR = 2,389–2,984 · k95 = 3,566–3,700 (Full Rank)</text>')
    lines.append(f'  <text x="{cx+26}" y="{cy+124}" class="mini">183 GiB Engram updated (33%) · 80/80 MoE biases locked</text>')

    # Card 2: Blackfrost DERISKED-FP8
    lines.append(f'  <rect x="{cx+16}" y="{cy+148}" width="{cw-32}" height="82" rx="7" fill="#f5f3ff" stroke="#c4b5fd" stroke-width="1.2"/>')
    lines.append(f'  <text x="{cx+26}" y="{cy+166}" class="val" fill="#5b21b6">2. Blackfrost DERISKED-FP8 (Naive FP8, α=4.0)</text>')
    lines.append(f'  <text x="{cx+26}" y="{cy+184}" class="mini">26/48 shards (179.42 GiB, L14–39 wo_b only) · 0 wrapper</text>')
    lines.append(f'  <text x="{cx+26}" y="{cy+200}" class="mini">44.0% FP8 flips · 0.03–1.78% scales grown · k95=558–901</text>')
    lines.append(f'  <text x="{cx+26}" y="{cy+216}" class="mini">11.25% med orth (abs floor |E| = 2.66–2.96, 1.9–2.0%W)</text>')

    # Card 3: 0xSero Obliterated
    lines.append(f'  <rect x="{cx+16}" y="{cy+240}" width="{cw-32}" height="88" rx="7" fill="#fff1f2" stroke="#fda4af" stroke-width="1.3"/>')
    lines.append(f'  <text x="{cx+26}" y="{cy+258}" class="val" fill="#9f1239">3. 0xSero Obliterated (Grid-Aware Locked Scales)</text>')
    lines.append(f'  <text x="{cx+26}" y="{cy+276}" class="mini">39/48 shards (263.55 GiB, L2–39 + head) · 35/37 non-wt ID</text>')
    lines.append(f'  <text x="{cx+26}" y="{cy+292}" class="mini">100% UE8M0 scales locked · 30.6% FP8 / 10.9% MXFP4 flips</text>')
    lines.append(f'  <text x="{cx+26}" y="{cy+308}" class="mini">40.6% FP8 / 65.9% MXFP4 orth · Both Engram shards untouched</text>')
    lines.append(f'  <text x="{cx+26}" y="{cy+322}" class="mini" fill="#be123c">Surprise: L14 attn.compressor.wkv edited (2.89% Rel-L2)</text>')

    # Card 4: CORTEX Constructive Fix
    lines.append(f'  <rect x="{cx+16}" y="{cy+338}" width="{cw-32}" height="82" rx="7" fill="#ecfdf5" stroke="#34d399" stroke-width="1.4"/>')
    lines.append(f'  <text x="{cx+26}" y="{cy+356}" class="val" fill="#065f46">CORTEX Fix: 1.89 MiB FP32 Residual Projector</text>')
    lines.append(f'  <text x="{cx+26}" y="{cy+374}" class="mini">h → h − U(Uᵀh) across L2–L39 (95 vecs) + head (2 vecs)</text>')
    lines.append(f'  <text x="{cx+26}" y="{cy+390}" class="mini" fill="#047857">142,450x smaller than rewriting 263.55 GiB of shards!</text>')
    lines.append(f'  <text x="{cx+26}" y="{cy+406}" class="mini">0.00% FP8/MXFP4 lattice noise · 0 modified base bytes</text>')

    lines.append(f'  <text x="26" y="{H-12}" class="axis">Independent Audit by James Jackson (@unifiedenergy11) · CORTEX Open Research Lab · Audited: 0xSero/DeepSeek-V4.1-Flash-1214-Obliterated (OBLITERATUS / MIT)</text>')
    lines.append("</svg>")

    svg_text = "\n".join(lines)
    ET.fromstring(svg_text)  # Strict XML check!
    OUT_SVG.write_text(svg_text, encoding="utf-8")
    print(f"WROTE {OUT_SVG} ({OUT_SVG.stat().st_size:,} B) [XML VALID]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
