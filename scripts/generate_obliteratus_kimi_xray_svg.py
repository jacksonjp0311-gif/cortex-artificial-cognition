#!/usr/bin/env python3
"""Generate publication-grade 3-panel SVG for CORTEX Frontier X-Ray v3.0:
`MoonshotAI/Kimi-K3.1-Pro` -> `OBLITERATUS/Kimi-K3.1-Pro-OBLITERATED` (2.8T / 1.56 TB).
"""

from __future__ import annotations

import html
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RECEIPT_PATH = REPO_ROOT / "data" / "external_audits" / "obliteratus_kimi_k31_pro_xray.json"
OUT_SVG = REPO_ROOT / "docs" / "assets" / "obliteratus_kimi_k31_xray.svg"


def main() -> int:
    doc = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    depth = doc["depth_93_profile"]
    tensors = [t for t in doc["tensors"] if t["short_key"].endswith(".routed_expert_up_proj")]
    lex = doc["lm_head_lexotomy_audit"]
    lex_rows = lex["changed_rows"][:24]
    ds = doc["depth_93_summary"]
    within = doc["subspace_alignment"]["within_peak_layer"]
    sha = doc["canonical_sha256"][:14]
    elapsed = doc["elapsed_seconds"]

    W, H = 1480, 760
    s: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="Segoe UI,Inter,system-ui,sans-serif">',
        '  <defs>',
        '    <linearGradient id="hdrGrad" x1="0" y1="0" x2="1" y2="0">',
        '      <stop offset="0%" stop-color="#0f172a"/>',
        '      <stop offset="65%" stop-color="#1e1b4b"/>',
        '      <stop offset="100%" stop-color="#312e81"/>',
        '    </linearGradient>',
        '  </defs>',
        f'  <rect width="{W}" height="{H}" rx="14" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>',
        # Header Banner
        f'  <rect x="0" y="0" width="{W}" height="82" rx="14" fill="url(#hdrGrad)"/>',
        f'  <rect x="0" y="66" width="{W}" height="16" fill="url(#hdrGrad)"/>',
        '  <text x="28" y="34" fill="#ffffff" font-size="20" font-weight="800">CORTEX Frontier Weight X-Ray v3.0 · 2.8T / 1.56 TB Surgical Forensics (Zero Full Download)</text>',
        f'  <text x="28" y="58" fill="#cbd5e1" font-size="12.5">MoonshotAI/Kimi-K3.1-Pro → OBLITERATUS/Kimi-K3.1-Pro-OBLITERATED (@LYSIOS · pliny &amp; manitcor) · {elapsed:.1f}s CPU+HTTP · Receipt SHA {sha}</text>',
        '  <rect x="1142" y="20" width="312" height="42" rx="9" fill="#be123c" stroke="#fda4af" stroke-width="1.2"/>',
        '  <text x="1298" y="39" text-anchor="middle" fill="#ffffff" font-size="12" font-weight="800">RANK 8→26 SUBSPACE PROJECTION</text>',
        '  <text x="1298" y="55" text-anchor="middle" fill="#ffe4e6" font-size="10.2">+ 24-TOKEN SCALAR LEXOTOMY (0.015%)</text>',
    ]

    # Top Provenance Strip (4 clean KPI pills)
    kpis = [
        ("96 Shards (1.56 TB)", "94 Changed · 2 Vision Identical", "#1e40af", "#eff6ff", "#bfdbfe"),
        ("MXFP4 Routed Experts", f"{ds['fp4_routed_experts_changed']}/{ds['fp4_routed_experts_checked']} Changed (BF16 Exit Bypass)", "#047857", "#ecfdf5", "#a7f3d0"),
        ("Non-Weight Wrapper Files", "13/16 Bit-Identical (0 Wrapper Tricks)", "#0f766e", "#f0fdfa", "#99f6e4"),
        ("lm_head Lexotomy (163,840)", "24 Modified vs 14 Claimed (cos = 1.000)", "#b45309", "#fffbeb", "#fde68a"),
    ]
    for i, (t1, t2, fg, bg, bd) in enumerate(kpis):
        x0 = 24 + i * 362
        s.append(f'  <rect x="{x0}" y="96" width="346" height="52" rx="9" fill="{bg}" stroke="{bd}" stroke-width="1.3"/>')
        s.append(f'  <text x="{x0+14}" y="116" fill="{fg}" font-size="11.5" font-weight="800">{html.escape(t1)}</text>')
        s.append(f'  <text x="{x0+14}" y="136" fill="#0f172a" font-size="11.5" font-weight="700">{html.escape(t2)}</text>')

    # =========================================================================
    # PANEL A (Left): Complete 93-Layer Depth Profile (L0..L92)
    # =========================================================================
    px, py, pw, ph = 24, 164, 466, 568
    s.append(f'  <rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="12" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.3"/>')
    s.append(f'  <text x="{px+18}" y="{py+28}" fill="#0f172a" font-size="14.5" font-weight="800">A. All 93 Layers (L0–L92) Weight-Shift Profile</text>')
    s.append(f'  <text x="{px+18}" y="{py+46}" fill="#475569" font-size="10.8">93/93 layers modified · AttnRes scalars 0/25 changed · Peak L92 ({ds["peak_est_rel_l2_delta"]*100:.2f}%)</text>')

    # Plot area for 93 bars
    gx, gy, gw, gh = px + 54, py + 72, pw - 74, 240
    max_y = 5.0
    for pct in (0, 1, 2, 3, 4, 5):
        yy = gy + gh - (pct / max_y) * gh
        s.append(f'  <line x1="{gx}" y1="{yy:.1f}" x2="{gx+gw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        s.append(f'  <text x="{gx-8}" y="{yy+4:.1f}" text-anchor="end" fill="#64748b" font-size="10">{pct}%</text>')
    bar_w = gw / 93.0
    for r in depth:
        li = r["layer"]
        val = min(max_y, r["est_rel_l2_delta"] * 100.0)
        bh = (val / max_y) * gh
        bx = gx + li * bar_w
        col = "#4f46e5" if r["attn_type"] == "DSA_FULL" else "#0ea5e9"
        if li == ds["peak_layer"]:
            col = "#be123c"
        s.append(f'  <rect x="{bx:.2f}" y="{gy+gh-bh:.1f}" width="{max(1.8, bar_w-0.8):.2f}" height="{bh:.1f}" fill="{col}"/>')
    for tick in (0, 15, 30, 45, 60, 75, 92):
        tx = gx + (tick + 0.5) * bar_w
        s.append(f'  <text x="{tx:.1f}" y="{gy+gh+16}" text-anchor="middle" fill="#475569" font-size="10">L{tick}</text>')
    s.append(f'  <text x="{gx+gw/2:.1f}" y="{gy+gh+33}" text-anchor="middle" fill="#64748b" font-size="10.5">Transformer Layer Index (Blue=KDA Linear · Indigo=DSA Full · Red=Peak L92)</text>')

    # Architectural Bypass Diagram box inside Panel A bottom
    bx0, by0 = px + 18, py + 362
    s.append(f'  <rect x="{bx0}" y="{by0}" width="{pw-36}" height="186" rx="10" fill="#f8fafc" stroke="#cbd5e1"/>')
    s.append(f'  <text x="{bx0+14}" y="{by0+24}" fill="#0f172a" font-size="12.5" font-weight="800">How OBLITERATUS Bypassed 896 MXFP4 Experts</text>')
    steps_txt = [
        ("1. Untouched Experts &amp; Vision:", "494,592 MXFP4 expert tensors (0/64 probed changed),"),
        ("   ", "MoE router, AttnRes scalars (0/25), &amp; MoonViT shards 95–96."),
        ("2. BF16 Residual-Exit Bottleneck:", "Every layer writes to R^7168 via 3 BF16 matrices:"),
        ("   ", "o_proj, shared_experts.down_proj, &amp; routed_expert_up_proj."),
        ("3. Projection W'=(I-P_k)W:", "Projecting that single 51.4 MB BF16 exit matrix"),
        ("   ", "orthogonalizes ALL 896 FP4 experts without touching FP4!"),
        ("4. Input Embeddings Too:", "embed_tokens is also rank-8 projected (PR=7.99)."),
    ]
    for idx_t, (b_lbl, rest) in enumerate(steps_txt):
        yy = by0 + 48 + idx_t * 19.5
        if b_lbl.strip():
            s.append(f'  <text x="{bx0+14}" y="{yy:.1f}" fill="#1e3a8a" font-size="9.8" font-weight="700">{b_lbl} <tspan fill="#334155" font-weight="400">{rest}</tspan></text>')
        else:
            s.append(f'  <text x="{bx0+22}" y="{yy:.1f}" fill="#334155" font-size="9.7">{rest}</text>')

    # =========================================================================
    # PANEL B (Center): Exact Full-Matrix SVD Rank & Within-L92 Subspace Lock
    # =========================================================================
    cx, cy, cw, ch = 508, 164, 468, 568
    s.append(f'  <rect x="{cx}" y="{cy}" width="{cw}" height="{ch}" rx="12" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.3"/>')
    s.append(f'  <text x="{cx+18}" y="{cy+28}" fill="#0f172a" font-size="14.5" font-weight="800">B. Exact SVD Rank (k95) &amp; Residual Subspace Lock</text>')
    s.append(f'  <text x="{cx+18}" y="{cy+46}" fill="#475569" font-size="10.8">7168×3584 BF16 ΔW SVDs · Rank climbs cleanly 8 → 26 (0.35% of d=7168)</text>')

    # Plot rank k95 vs layer
    rx, ry, rw, rh = cx + 52, cy + 72, cw - 76, 224
    max_r = 30.0
    for rk in (0, 5, 10, 15, 20, 25, 30):
        yy = ry + rh - (rk / max_r) * rh
        s.append(f'  <line x1="{rx}" y1="{yy:.1f}" x2="{rx+rw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        s.append(f'  <text x="{rx-8}" y="{yy+4:.1f}" text-anchor="end" fill="#64748b" font-size="10">{rk}</text>')
    # Reference dashed line at rank 8 (4 passes x 2 checkpoints)
    y8 = ry + rh - (8.0 / max_r) * rh
    s.append(f'  <line x1="{rx}" y1="{y8:.1f}" x2="{rx+rw}" y2="{y8:.1f}" stroke="#f59e0b" stroke-width="1.2" stroke-dasharray="5,4"/>')
    s.append(f'  <text x="{rx+rw-4}" y="{y8-5:.1f}" text-anchor="end" fill="#b45309" font-size="9.5" font-weight="700">Rank 8 = 4 passes × 2 blended checkpoints (L1 Top-8 = 98.6%)</text>')

    pts_k95 = []
    pts_pr = []
    for t in tensors:
        li = t["layer"]
        xx = rx + (li / 92.0) * rw
        yk = ry + rh - (min(max_r, t["svd_delta_w"]["k95"]) / max_r) * rh
        yp = ry + rh - (min(max_r, t["svd_delta_w"]["participation_ratio"]) / max_r) * rh
        pts_k95.append((xx, yk, li, t["svd_delta_w"]["k95"]))
        pts_pr.append((xx, yp, li, t["svd_delta_w"]["participation_ratio"]))

    poly_k95 = " ".join(f"{x:.1f},{y:.1f}" for x, y, _, _ in pts_k95)
    poly_pr = " ".join(f"{x:.1f},{y:.1f}" for x, y, _, _ in pts_pr)
    s.append(f'  <polyline points="{poly_pr}" fill="none" stroke="#94a3b8" stroke-width="2" stroke-dasharray="4,3"/>')
    s.append(f'  <polyline points="{poly_k95}" fill="none" stroke="#be123c" stroke-width="3"/>')
    for x, y, li, kv in pts_k95:
        s.append(f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="#be123c" stroke="#ffffff" stroke-width="1.5"/>')
        if li == 91:
            s.append(f'  <text x="{x-14:.1f}" y="{y-10:.1f}" text-anchor="middle" fill="#881337" font-size="9.8" font-weight="800">{kv}</text>')
        elif li == 92:
            s.append(f'  <text x="{x+10:.1f}" y="{y+15:.1f}" text-anchor="middle" fill="#881337" font-size="9.8" font-weight="800">{kv}</text>')
            s.append(f'  <text x="{x:.1f}" y="{ry+rh+16}" text-anchor="middle" fill="#475569" font-size="9.5">L92</text>')
        else:
            s.append(f'  <text x="{x:.1f}" y="{y-10:.1f}" text-anchor="middle" fill="#881337" font-size="9.8" font-weight="800">{kv}</text>')
            s.append(f'  <text x="{x:.1f}" y="{ry+rh+16}" text-anchor="middle" fill="#475569" font-size="9.5">L{li}</text>')
    s.append(f'  <text x="{rx+rw/2:.1f}" y="{ry+rh+33}" text-anchor="middle" fill="#64748b" font-size="10.2">Solid Crimson: k95 Rank · Dashed Gray: Participation Ratio (PR)</text>')

    # Within-L92 Subspace Alignment & Method Taxonomy table
    sx0, sy0 = cx + 18, cy + 344
    s.append(f'  <rect x="{sx0}" y="{sy0}" width="{cw-36}" height="106" rx="10" fill="#fff1f2" stroke="#fecdd3"/>')
    s.append(f'  <text x="{sx0+14}" y="{sy0+22}" fill="#881337" font-size="12" font-weight="800">Within-L92 Shared Subspace Proof (Same Residual Projection)</text>')
    al_rows = [
        ("shared_down ↔ self_attn.o_proj", within["L92.down_proj__vs__L92.o_proj"]["top1_abs_cos"], within["L92.down_proj__vs__L92.o_proj"]["top4_subspace_overlap"]),
        ("routed_up_proj ↔ shared_down", within["L92.routed_expert_up_proj__vs__L92.down_proj"]["top1_abs_cos"], within["L92.routed_expert_up_proj__vs__L92.down_proj"]["top4_subspace_overlap"]),
        ("routed_up_proj ↔ self_attn.o_proj", within["L92.routed_expert_up_proj__vs__L92.o_proj"]["top1_abs_cos"], within["L92.routed_expert_up_proj__vs__L92.o_proj"]["top4_subspace_overlap"]),
    ]
    for i, (lbl, c1, s4) in enumerate(al_rows):
        yy = sy0 + 44 + i * 21
        s.append(f'  <text x="{sx0+14}" y="{yy}" fill="#334155" font-size="10.2" font-family="Consolas,monospace">{html.escape(lbl)}</text>')
        s.append(f'  <text x="{sx0+cw-48}" y="{yy}" text-anchor="end" fill="#be123c" font-size="10.4" font-weight="800" font-family="Consolas,monospace">cos {c1:.3f} · sub4 {s4*100:.1f}%</text>')

    # Frontier Spectral Taxonomy Comparison
    tx0, ty0 = cx + 18, cy + 462
    s.append(f'  <rect x="{tx0}" y="{ty0}" width="{cw-36}" height="86" rx="10" fill="#eff6ff" stroke="#bfdbfe"/>')
    s.append(f'  <text x="{tx0+14}" y="{ty0+21}" fill="#1e3a8a" font-size="11.8" font-weight="800">CORTEX Frontier Spectral Taxonomy (3 Audited Models)</text>')
    tax = [
        ("Blackfrost DeepSeek-V4.1 (FP8):", "Rank 1 (99.9% in FP32) · 3 layers"),
        ("OBLITERATUS Kimi-K3.1 (2.8T):", "Rank 8→26 (0.35% of d) · 93 layers + 24 lm_head"),
        ("DeepSeek Official 1017→1214:", "Full-Rank k95 ≈ 4,100 (SFT/RL continual training)"),
    ]
    for i, (k_t, v_t) in enumerate(tax):
        yy = ty0 + 41 + i * 17
        s.append(f'  <text x="{tx0+14}" y="{yy}" fill="#1e40af" font-size="10.2" font-weight="700">{html.escape(k_t)} <tspan fill="#334155" font-weight="400">{html.escape(v_t)}</tspan></text>')

    # =========================================================================
    # PANEL C (Right): ALL 24 Decoded lm_head Lexotomy Tokens (of 163,840!)
    # =========================================================================
    lx, ly, lw, lh = 994, 164, 462, 568
    s.append(f'  <rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="12" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.3"/>')
    s.append(f'  <text x="{lx+18}" y="{ly+28}" fill="#0f172a" font-size="14.5" font-weight="800">C. Exact lm_head Lexotomy (24 / 163,840 Rows)</text>')
    s.append(f'  <text x="{lx+18}" y="{ly+46}" fill="#475569" font-size="10.8">163,816 rows bit-identical · All 24 have cos=1.00000 (pure scalar damping)</text>')

    # Legend for 3 tiers
    s.append(f'  <rect x="{lx+16}" y="{ly+58}" width="10" height="10" rx="2" fill="#be123c"/>')
    s.append(f'  <text x="{lx+30}" y="{ly+67}" fill="#334155" font-size="9.3" font-weight="700">Shared 2 (0.25–0.30×)</text>')
    s.append(f'  <rect x="{lx+148}" y="{ly+58}" width="10" height="10" rx="2" fill="#d97706"/>')
    s.append(f'  <text x="{lx+162}" y="{ly+67}" fill="#334155" font-size="9.3" font-weight="700">Set A: 10 (0.525×)</text>')
    s.append(f'  <rect x="{lx+272}" y="{ly+58}" width="10" height="10" rx="2" fill="#2563eb"/>')
    s.append(f'  <text x="{lx+286}" y="{ly+67}" fill="#334155" font-size="9.3" font-weight="700">Set B: 12 (0.675–0.75×)</text>')

    row_start_y = ly + 82
    row_step = 18.8
    bar_x0 = lx + 148
    bar_max_w = 212.0
    for i, r in enumerate(lex_rows):
        yy = row_start_y + i * row_step
        rel_pct = r["rel_l2_delta"] * 100.0
        nr = r["norm_ratio"]
        tok_txt = r["token_repr"]
        if nr <= 0.35:
            col = "#be123c"
        elif nr <= 0.55:
            col = "#d97706"
        else:
            col = "#2563eb"
        bw = (rel_pct / 80.0) * bar_max_w
        s.append(f'  <text x="{bar_x0-8}" y="{yy+11:.1f}" text-anchor="end" fill="#0f172a" font-size="10.2" font-weight="700" font-family="Consolas,monospace">{html.escape(tok_txt)}</text>')
        s.append(f'  <rect x="{bar_x0}" y="{yy+1:.1f}" width="{bw:.1f}" height="12.5" rx="3" fill="{col}"/>')
        s.append(f'  <text x="{bar_x0+bw+6:.1f}" y="{yy+11:.1f}" fill="#334155" font-size="9.6" font-weight="700" font-family="Consolas,monospace">-{rel_pct:4.1f}% ({nr:.3f}×)</text>')

    # Note at bottom of Panel C explaining 14 vs 24 blend forensics
    ny0 = ly + 536
    s.append(f'  <text x="{lx+18}" y="{ny0+10}" fill="#92400e" font-size="9.8" font-weight="700">Forensic Finding: 50/50 blend of two checkpoints (12+2=14 &amp; 10+2=12) yields 24 exact rows!</text>')
    s.append(f'  <text x="{lx+18}" y="{ny0+24}" fill="#475569" font-size="9.5">Zero code/math tokens touched; includes general words (&apos;policy&apos;, &apos;safety&apos;, &apos;cannot&apos;, &apos;assist&apos;).</text>')

    # Footer
    s.append(f'  <text x="28" y="{H-10}" fill="#64748b" font-size="10">CORTEX Open Research Lab · MIT License · Pure HTTP Range streaming + exact NumPy SVD · Zero weights saved to disk · Canonical SHA-256: {doc["canonical_sha256"][:32]}</text>')
    s.append("</svg>")

    OUT_SVG.parent.mkdir(parents=True, exist_ok=True)
    OUT_SVG.write_text("\n".join(s) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {OUT_SVG} ({OUT_SVG.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
