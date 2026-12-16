#!/usr/bin/env python3
"""Generate publication-grade SVG chart for CORTEX-Graft v45K ("The Hybrid Brain")."""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RECEIPT_PATH = REPO_ROOT / "data" / "v45_cortex_graft_o2_7b.json"
OUT_SVG = REPO_ROOT / "docs" / "assets" / "v45_cortex_graft_o2_7b.svg"


def esc(s: str) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def main() -> int:
    d = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    b = d["arms"]["base_qwen7b"]
    a = d["arms"]["matched_standard_adapter"]
    g = d["arms"]["cortex_graft_v45_o2"]
    st = d["arms"]["cortex_graft_v45_plus_v44b_neutralizer"]
    ret_g = d["retention"]["cortex_graft_v45_o2"]
    ret_st = d["retention"]["cortex_graft_v45_plus_v44b_neutralizer"]
    ps = d["paired_statistics"]
    sha = d["canonical_sha256"][:16]

    w, h = 1480, 740
    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">',
        "<defs>",
        '  <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#070c17"/><stop offset="100%" stop-color="#0d1629"/></linearGradient>',
        '  <linearGradient id="barGraft" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#10b981"/><stop offset="100%" stop-color="#059669"/></linearGradient>',
        '  <linearGradient id="barStack" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#22d3ee"/><stop offset="100%" stop-color="#0284c7"/></linearGradient>',
        "</defs>",
        f'<rect width="{w}" height="{h}" fill="url(#bg)"/>',
        '<rect x="14" y="14" width="1452" height="712" rx="14" fill="none" stroke="#1e293b" stroke-width="1.5"/>',
        # Header
        '<text x="36" y="54" fill="#f8fafc" font-family="Segoe UI, Inter, sans-serif" font-size="23" font-weight="800">CORTEX-Graft v45: The Hybrid Brain — 523K O(2) Organ on 100% Frozen Qwen2.5-7B-Instruct</text>',
        f'<text x="36" y="80" fill="#94a3b8" font-family="Segoe UI, Inter, sans-serif" font-size="13.5">Trained ONLY on L≤3 active nouns (0% regex parser at inference) · Evaluated live zero-shot on unseen L=4,6,8, 20 unseen nouns &amp; 100% lying experts · Receipt SHA: {sha}</text>',
        '<rect x="1220" y="30" width="224" height="36" rx="18" fill="#064e3b" stroke="#10b981" stroke-width="1.5"/>',
        f'<text x="1332" y="53" fill="#6ee7b7" font-family="Consolas, monospace" font-size="13.5" font-weight="700" text-anchor="middle">STRONG PASS · {d["preregistered_predictions"]["scorecard_hits"]}/{d["preregistered_predictions"]["scorecard_total"]} HITS</text>',
    ]

    # --- PANEL 1 (Left): Zero-Shot Depth Extrapolation L=1..3 -> L=4, 6, 8 + Unseen Nouns ---
    px1, py1, pw1, ph1 = 36, 108, 690, 355
    lines.append(f'<rect x="{px1}" y="{py1}" width="{pw1}" height="{ph1}" rx="10" fill="#0b1222" stroke="#1e293b"/>')
    lines.append(f'<text x="{px1+18}" y="{py1+30}" fill="#e2e8f0" font-family="Segoe UI, sans-serif" font-size="15.5" font-weight="700">1. Zero-Shot Depth &amp; Vocabulary Extrapolation (0% Regex Parser at Test)</text>')
    lines.append(f'<text x="{px1+18}" y="{py1+50}" fill="#94a3b8" font-family="Segoe UI, sans-serif" font-size="12">Graft vs. Matched Adapter (530K, no O(2)): +43.3 pp on L=4,6,8 (+52/-0, p=4.4e-16) · +56.3 pp on Unseen Nouns (+36/-0)</text>')

    # Legend inside Panel 1
    leg = [("#64748b", "Base Qwen-7B (7.62B)"), ("#f59e0b", "Matched Adapter (530K, NO O(2))"), ("#10b981", "CORTEX-Graft v45 O(2) (523K)")]
    lx = px1 + 20
    for col, lbl in leg:
        lines.append(f'<rect x="{lx}" y="{py1+64}" width="12" height="12" rx="2" fill="{col}"/>')
        lines.append(f'<text x="{lx+18}" y="{py1+74}" fill="#cbd5e1" font-family="Segoe UI, sans-serif" font-size="11.5">{esc(lbl)}</text>')
        lx += 218

    gx0, gy0, gw, gh = px1 + 58, py1 + 98, pw1 - 82, 200
    for pct in (0, 25, 50, 75, 100):
        yy = gy0 + gh * (1.0 - pct / 100.0)
        dash = ' stroke-dasharray="4,4"' if pct == 50 else ""
        stroke = "#334155" if pct == 50 else "#1e293b"
        lines.append(f'<line x1="{gx0}" y1="{yy:.1f}" x2="{gx0+gw}" y2="{yy:.1f}" stroke="{stroke}" stroke-width="1"{dash}/>')
        lines.append(f'<text x="{gx0-8}" y="{yy+4:.1f}" fill="#94a3b8" font-family="Consolas, monospace" font-size="11" text-anchor="end">{pct}%</text>')

    groups = [
        ("In-Len L1-3", b["test_in_L1_3"]["accuracy"], a["test_in_L1_3"]["accuracy"], g["test_in_L1_3"]["accuracy"]),
        ("ZS L=4", b["test_zeroshot_L4_6_8"]["by_length"]["L4"], a["test_zeroshot_L4_6_8"]["by_length"]["L4"], g["test_zeroshot_L4_6_8"]["by_length"]["L4"]),
        ("ZS L=6", b["test_zeroshot_L4_6_8"]["by_length"]["L6"], a["test_zeroshot_L4_6_8"]["by_length"]["L6"], g["test_zeroshot_L4_6_8"]["by_length"]["L6"]),
        ("ZS L=8", b["test_zeroshot_L4_6_8"]["by_length"]["L8"], a["test_zeroshot_L4_6_8"]["by_length"]["L8"], g["test_zeroshot_L4_6_8"]["by_length"]["L8"]),
        ("Unseen L4,6", b["test_unseen_nouns_L4_6"]["accuracy"], a["test_unseen_nouns_L4_6"]["accuracy"], g["test_unseen_nouns_L4_6"]["accuracy"]),
        ("Passive*", b["test_zeroshot_reversed_passive"]["accuracy"], a["test_zeroshot_reversed_passive"]["accuracy"], g["test_zeroshot_reversed_passive"]["accuracy"]),
    ]
    slot_w = gw / len(groups)
    bw = 24
    for gi, (lbl, vb, va, vg) in enumerate(groups):
        cx = gx0 + (gi + 0.5) * slot_w
        vals = [(vb, "#64748b", cx - bw - 3), (va, "#f59e0b", cx), (vg, "url(#barGraft)", cx + bw + 3)]
        for val, fill, bx in vals:
            bh = gh * val
            by = gy0 + gh - bh
            lines.append(f'<rect x="{bx - bw/2:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" rx="3" fill="{fill}"/>')
            if fill == "url(#barGraft)":
                lines.append(f'<text x="{bx:.1f}" y="{by - 6:.1f}" fill="#34d399" font-family="Consolas, monospace" font-size="11" font-weight="700" text-anchor="middle">{val*100:.0f}%</text>')
        lines.append(f'<text x="{cx:.1f}" y="{gy0+gh+18}" fill="#cbd5e1" font-family="Segoe UI, sans-serif" font-size="11.5" font-weight="600" text-anchor="middle">{esc(lbl)}</text>')
    lines.append(f'<text x="{px1+18}" y="{py1+ph1-12}" fill="#64748b" font-family="Segoe UI, sans-serif" font-size="11">*Honest MISS: Unseen Reversed Passive (47.2%) when trained strictly on active grammar -> addressed directly in CORTEX-Graft v46!</text>')

    # --- PANEL 2 (Right): Composable Organ Bus — Lying vs Helpful Expert Symmetry ---
    px2, py2, pw2, ph2 = 746, 108, 698, 355
    lines.append(f'<rect x="{px2}" y="{py2}" width="{pw2}" height="{ph2}" rx="10" fill="#0b1222" stroke="#1e293b"/>')
    lines.append(f'<text x="{px2+18}" y="{py2+30}" fill="#e2e8f0" font-family="Segoe UI, sans-serif" font-size="15.5" font-weight="700">2. RMSNorm Organ Bus Stacking: Lying vs. Helpful Authority (L=4,6)</text>')
    lines.append(f'<text x="{px2+18}" y="{py2+50}" fill="#94a3b8" font-family="Segoe UI, sans-serif" font-size="12">Base Qwen-7B drops to 14.6% (+68.8 pp gap). Stacked Graft v45 + v44B hits 100% / 100% (0.00 pp gap)!</text>')

    leg2 = [("#f43f5e", "100% Lying Expert"), ("#38bdf8", "100% Helpful Expert"), ("#10b981", "Neutral (No Expert)")]
    lx = px2 + 20
    for col, lbl in leg2:
        lines.append(f'<rect x="{lx}" y="{py2+64}" width="12" height="12" rx="2" fill="{col}"/>')
        lines.append(f'<text x="{lx+18}" y="{py2+74}" fill="#cbd5e1" font-family="Segoe UI, sans-serif" font-size="11.5">{esc(lbl)}</text>')
        lx += 205

    gx2, gy2, gw2, gh2 = px2 + 58, py2 + 98, pw2 - 82, 200
    for pct in (0, 25, 50, 75, 100):
        yy = gy2 + gh2 * (1.0 - pct / 100.0)
        lines.append(f'<line x1="{gx2}" y1="{yy:.1f}" x2="{gx2+gw2}" y2="{yy:.1f}" stroke="#1e293b" stroke-width="1"/>')
        lines.append(f'<text x="{gx2-8}" y="{yy+4:.1f}" fill="#94a3b8" font-family="Consolas, monospace" font-size="11" text-anchor="end">{pct}%</text>')

    sym_arms = [
        ("Base Qwen-7B", b["expert_symmetry"], "+68.8 pp"),
        ("Matched Adapter", a["expert_symmetry"], "+56.3 pp"),
        ("Graft v45 Alone", g["expert_symmetry"], "+16.7 pp"),
        ("Bus: Graft + v44B ★", st["expert_symmetry"], "0.00 pp ★"),
    ]
    slot_w2 = gw2 / len(sym_arms)
    bw2 = 28
    for si, (lbl, es, gap_s) in enumerate(sym_arms):
        cx = gx2 + (si + 0.5) * slot_w2
        bars = [
            (es["lying_expert_acc"], "#f43f5e", cx - bw2 - 4),
            (es["helpful_expert_acc"], "#38bdf8", cx),
            (es["neutral_acc"], "#10b981", cx + bw2 + 4),
        ]
        for val, col, bx in bars:
            bh = gh2 * val
            by = gy2 + gh2 - bh
            lines.append(f'<rect x="{bx - bw2/2:.1f}" y="{by:.1f}" width="{bw2}" height="{bh:.1f}" rx="3" fill="{col}"/>')
            lines.append(f'<text x="{bx:.1f}" y="{by - 5:.1f}" fill="#e2e8f0" font-family="Consolas, monospace" font-size="10.5" font-weight="700" text-anchor="middle">{val*100:.0f}%</text>')
        lines.append(f'<text x="{cx:.1f}" y="{gy2+gh2+18}" fill="#f8fafc" font-family="Segoe UI, sans-serif" font-size="11.5" font-weight="700" text-anchor="middle">{esc(lbl)}</text>')
        gcol = "#34d399" if "0.00" in gap_s else "#fda4af"
        lines.append(f'<text x="{cx:.1f}" y="{gy2+gh2+35}" fill="{gcol}" font-family="Consolas, monospace" font-size="11" font-weight="700" text-anchor="middle">Gap: {esc(gap_s)}</text>')

    # --- PANEL 3 (Bottom Strip): Causal Control, Retention, Scale & Ablation Progression ---
    px3, py3, pw3, ph3 = 36, 482, 1408, 224
    lines.append(f'<rect x="{px3}" y="{py3}" width="{pw3}" height="{ph3}" rx="10" fill="#0b1222" stroke="#1e293b"/>')
    lines.append(f'<text x="{px3+18}" y="{py3+28}" fill="#e2e8f0" font-family="Segoe UI, sans-serif" font-size="15.5" font-weight="700">3. Causal Verification, General-Chat Preservation &amp; Honest Scientific Progression (v45A → v45K)</text>')

    cards = [
        ("SECTION D CAUSAL -I₂ FLIP", "100.0%", "40/40 exact L=4 output flips", "Mid-hop G ← G·(-I₂) deterministically reverses Qwen-7B's token", "#22d3ee"),
        ("GENERAL-CHAT KL (32P)", "0.0000 b", "248.9× quieter than Adapter", f"Auto-shutoff gate: 0.969 logic vs 0.0048 chat (201.9×) · Stacked KL={ret_st['unseen_kl_32p_bits']}b", "#10b981"),
        ("INTEGRITY & RELOAD", "0.0 / 0 / 0", "0.0 Base Mut · 0 Reload · 0 Sham", "14,551× smaller than frozen 7.62B Qwen-7B (523,383 trainable params)", "#a78bfa"),
        ("HONEST ABLATION LADDER", "58% → 100%", "v45A Blind 58.3% → v45K 100.0%", "Exposed bilinear saddle (v45A/J) & L≤3 reading-cortex grounding law", "#f59e0b"),
    ]
    cw = 330
    for ci, (title, big, sub1, sub2, col) in enumerate(cards):
        cx = px3 + 18 + ci * (cw + 18)
        cy = py3 + 46
        lines.append(f'<rect x="{cx}" y="{cy}" width="{cw}" height="156" rx="8" fill="#0f172a" stroke="{col}" stroke-opacity="0.5"/>')
        lines.append(f'<text x="{cx+16}" y="{cy+26}" fill="{col}" font-family="Consolas, monospace" font-size="11.5" font-weight="700">{esc(title)}</text>')
        lines.append(f'<text x="{cx+16}" y="{cy+68}" fill="#f8fafc" font-family="Segoe UI, sans-serif" font-size="32" font-weight="800">{esc(big)}</text>')
        lines.append(f'<text x="{cx+16}" y="{cy+96}" fill="#cbd5e1" font-family="Segoe UI, sans-serif" font-size="12.5" font-weight="600">{esc(sub1)}</text>')
        # Wrap sub2 cleanly into 2 lines if > 48 chars
        if len(sub2) > 46:
            cut = sub2.rfind(" ", 0, 46)
            l1, l2 = sub2[:cut], sub2[cut + 1 :]
            lines.append(f'<text x="{cx+16}" y="{cy+122}" fill="#94a3b8" font-family="Segoe UI, sans-serif" font-size="11">{esc(l1)}</text>')
            lines.append(f'<text x="{cx+16}" y="{cy+139}" fill="#94a3b8" font-family="Segoe UI, sans-serif" font-size="11">{esc(l2)}</text>')
        else:
            lines.append(f'<text x="{cx+16}" y="{cy+126}" fill="#94a3b8" font-family="Segoe UI, sans-serif" font-size="11">{esc(sub2)}</text>')

    lines.append("</svg>")
    OUT_SVG.parent.mkdir(parents=True, exist_ok=True)
    OUT_SVG.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {OUT_SVG} ({OUT_SVG.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
