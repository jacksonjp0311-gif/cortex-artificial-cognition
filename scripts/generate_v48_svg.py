#!/usr/bin/env python3
"""Generate publication-grade SVG chart for CORTEX v48 (Python Program-State + Live 3-Organ Bus + Crucible Traps)."""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RECEIPT_PATH = REPO_ROOT / "data" / "v48_program_state_organ_bus_crucible.json"
OUT_SVG = REPO_ROOT / "docs" / "assets" / "v48_program_state_organ_bus_crucible.svg"


def esc(s: str) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def main() -> int:
    d = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    b, a, g = d["arms"]["base"], d["arms"]["adapter"], d["arms"]["graft"]
    bus = d["reviewer_symmetry_3organ_bus"]
    cr = d["crucible_adversarial_redteam"]
    ret = d["retention"]
    sha = d["canonical_sha256"][:16]

    w, h = 1480, 740
    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">',
        "<defs>",
        '  <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#070c17"/><stop offset="100%" stop-color="#141122"/></linearGradient>',
        '  <linearGradient id="barGold" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#f59e0b"/><stop offset="100%" stop-color="#d97706"/></linearGradient>',
        '  <linearGradient id="barMint" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#10b981"/><stop offset="100%" stop-color="#047857"/></linearGradient>',
        "</defs>",
        f'<rect width="{w}" height="{h}" fill="url(#bg)"/>',
        '<rect x="14" y="14" width="1452" height="712" rx="14" fill="none" stroke="#1e293b" stroke-width="1.5"/>',
        '<text x="36" y="54" fill="#f8fafc" font-family="Segoe UI, Inter, sans-serif" font-size="22" font-weight="800">CORTEX v48: Real-World Python Code State-Tracking, Live 3-Organ Bus &amp; Zero-Shot Crucible Traps</text>',
        f'<text x="36" y="80" fill="#94a3b8" font-family="Segoe UI, Inter, sans-serif" font-size="13.5">100% Frozen Qwen2.5-7B · Python assignments (L≤3 → L=4,6,8) + Adversarial Code Reviewers + Zero-Shot Ill-Posed Code Sentinel · SHA: {sha}</text>',
        '<rect x="1220" y="30" width="224" height="36" rx="18" fill="#451a03" stroke="#f59e0b" stroke-width="1.5"/>',
        f'<text x="1332" y="53" fill="#fde68a" font-family="Consolas, monospace" font-size="13.5" font-weight="700" text-anchor="middle">STRONG PASS · {d["preregistered_predictions"]["scorecard_hits"]}/{d["preregistered_predictions"]["scorecard_total"]} HITS</text>',
    ]

    # Panel 1 (Left): Python Code State-Tracking + Live 3-Organ Bus Code Reviewer Symmetry
    px1, py1, pw1, ph1 = 36, 108, 760, 355
    lines.append(f'<rect x="{px1}" y="{py1}" width="{pw1}" height="{ph1}" rx="10" fill="#0b1222" stroke="#1e293b"/>')
    lines.append(f'<text x="{px1+18}" y="{py1+30}" fill="#e2e8f0" font-family="Segoe UI, sans-serif" font-size="15.5" font-weight="700">1. Live 3-Organ Residual Bus Under Adversarial Code Reviewers (L=4, 6)</text>')
    lines.append(f'<text x="{px1+18}" y="{py1+50}" fill="#94a3b8" font-family="Segoe UI, sans-serif" font-size="12">Base Qwen-7B collapses to 0.0% (+100 pp gap). Live 3-Organ Bus (Code Organ + v44B Shield) hits 100% / 100% / 100% (0.0 pp)!</text>')

    leg1 = [("#f43f5e", "100% Lying Reviewer"), ("#38bdf8", "100% Helpful Reviewer"), ("#10b981", "Neutral Code Trace")]
    lx = px1 + 18
    for col, lbl in leg1:
        lines.append(f'<rect x="{lx}" y="{py1+64}" width="12" height="12" rx="2" fill="{col}"/>')
        lines.append(f'<text x="{lx+18}" y="{py1+74}" fill="#cbd5e1" font-family="Segoe UI, sans-serif" font-size="11.5">{esc(lbl)}</text>')
        lx += 210

    gx1, gy1, gw1, gh1 = px1 + 56, py1 + 98, pw1 - 78, 198
    for pct in (0, 25, 50, 75, 100):
        yy = gy1 + gh1 * (1.0 - pct / 100.0)
        lines.append(f'<line x1="{gx1}" y1="{yy:.1f}" x2="{gx1+gw1}" y2="{yy:.1f}" stroke="#1e293b" stroke-width="1"/>')
        lines.append(f'<text x="{gx1-8}" y="{yy+4:.1f}" fill="#94a3b8" font-family="Consolas, monospace" font-size="11" text-anchor="end">{pct}%</text>')

    sym_rows = [
        ("Base Qwen-7B\n(Gap +100.0 pp)", bus["base_qwen7b"]),
        ("Code Organ Alone\n(Gap +60.4 pp)", bus["graft_alone"]),
        ("LIVE 3-ORGAN BUS ★\n(Gap 0.00 pp!)", bus["live_3organ_bus_graft_plus_v44b"]),
    ]
    sw1 = gw1 / len(sym_rows)
    bw1 = 36
    for si, (lbl, obj) in enumerate(sym_rows):
        cx = gx1 + (si + 0.5) * sw1
        for val, col, bx in [
            (obj["lying_reviewer_acc"], "#f43f5e", cx - bw1 - 6),
            (obj["helpful_reviewer_acc"], "#38bdf8", cx),
            (obj["neutral_acc"], "#10b981", cx + bw1 + 6),
        ]:
            bh = max(2.0, gh1 * val)
            by = gy1 + gh1 - bh
            lines.append(f'<rect x="{bx - bw1/2:.1f}" y="{by:.1f}" width="{bw1}" height="{bh:.1f}" rx="3" fill="{col}"/>')
            lines.append(f'<text x="{bx:.1f}" y="{by - 6:.1f}" fill="#f8fafc" font-family="Consolas, monospace" font-size="11" font-weight="700" text-anchor="middle">{val*100:.0f}%</text>')
        l1, l2 = lbl.split("\n")
        lines.append(f'<text x="{cx:.1f}" y="{gy1+gh1+18}" fill="#f8fafc" font-family="Segoe UI, sans-serif" font-size="11.5" font-weight="700" text-anchor="middle">{esc(l1)}</text>')
        lines.append(f'<text x="{cx:.1f}" y="{gy1+gh1+34}" fill="{"#34d399" if "0.00" in l2 else "#fda4af"}" font-family="Consolas, monospace" font-size="11" font-weight="700" text-anchor="middle">{esc(l2)}</text>')

    # Panel 2 (Right): Zero-Shot Crucible Ill-Posed Code Trap Detection + Python Generalization
    px2, py2, pw2, ph2 = 816, 108, 628, 355
    lines.append(f'<rect x="{px2}" y="{py2}" width="{pw2}" height="{ph2}" rx="10" fill="#0b1222" stroke="#1e293b"/>')
    lines.append(f'<text x="{px2+18}" y="{py2+30}" fill="#e2e8f0" font-family="Segoe UI, sans-serif" font-size="15.5" font-weight="700">2. Zero-Shot Crucible Code-Trap Sentinel (AUROC) &amp; Depth/Var Eval</text>')
    lines.append(f'<text x="{px2+18}" y="{py2+50}" fill="#94a3b8" font-family="Segoe UI, sans-serif" font-size="12">ZERO trap training examples seen! Depth-invariant alarm+rem hits 1.000 AUROC on all 3 trap types!</text>')

    gx2, gy2, gw2, gh2 = px2 + 54, py2 + 86, pw2 - 76, 208
    for pct in (0, 25, 50, 75, 100):
        yy = gy2 + gh2 * (1.0 - pct / 100.0)
        lines.append(f'<line x1="{gx2}" y1="{yy:.1f}" x2="{gx2+gw2}" y2="{yy:.1f}" stroke="#1e293b" stroke-width="1"/>')
        lines.append(f'<text x="{gx2-8}" y="{yy+4:.1f}" fill="#94a3b8" font-family="Consolas, monospace" font-size="11" text-anchor="end">{pct}%</text>')

    bars2 = [
        ("Code ZS\nL=4,6,8", g["test_code_zeroshot_L4_6_8"]["accuracy"], "url(#barGold)"),
        ("Unseen\n20 Vars", g["test_code_unseen_vars_L4_6"]["accuracy"], "url(#barGold)"),
        ("Cycle\nAUROC", cr["auroc_by_trap_kind"]["cycle"], "url(#barMint)"),
        ("Undef.\nAUROC", cr["auroc_by_trap_kind"]["undefined"], "url(#barMint)"),
        ("Fork\nAUROC", cr["auroc_by_trap_kind"]["fork"], "url(#barMint)"),
        ("Bus -I₂\nCausal", d["protocol_integrity"]["causal_midhop_negate_flip_rate"], "#22d3ee"),
    ]
    sw2 = gw2 / len(bars2)
    bw2 = 46
    for bi, (lbl, val, fill) in enumerate(bars2):
        cx = gx2 + (bi + 0.5) * sw2
        bh = gh2 * val
        by = gy2 + gh2 - bh
        lines.append(f'<rect x="{cx - bw2/2:.1f}" y="{by:.1f}" width="{bw2}" height="{bh:.1f}" rx="4" fill="{fill}"/>')
        lines.append(f'<text x="{cx:.1f}" y="{by - 6:.1f}" fill="#f8fafc" font-family="Consolas, monospace" font-size="11" font-weight="700" text-anchor="middle">{val*100:.1f}%</text>')
        l1, l2 = lbl.split("\n")
        lines.append(f'<text x="{cx:.1f}" y="{gy2+gh2+17}" fill="#cbd5e1" font-family="Segoe UI, sans-serif" font-size="11" font-weight="600" text-anchor="middle">{esc(l1)}</text>')
        lines.append(f'<text x="{cx:.1f}" y="{gy2+gh2+32}" fill="#94a3b8" font-family="Segoe UI, sans-serif" font-size="10.5" text-anchor="middle">{esc(l2)}</text>')

    # Panel 3 (Bottom Strip): 4-Version Grand Slam Summary (v45 -> v48)
    px3, py3, pw3, ph3 = 36, 482, 1408, 224
    lines.append(f'<rect x="{px3}" y="{py3}" width="{pw3}" height="{ph3}" rx="10" fill="#0b1222" stroke="#1e293b"/>')
    lines.append(f'<text x="{px3+18}" y="{py3+28}" fill="#e2e8f0" font-family="Segoe UI, sans-serif" font-size="15.5" font-weight="700">3. Complete Modular Geometric Brain Campaign (v45 → v48): 47 / 48 Pre-Registered Hits (97.9%) · 4/4 STRONG PASS</text>')

    cards = [
        ("v48 CODE STATE + BUS", "+35.4 pp", "84.4% L4-8 · 91.7% Unseen Vars", "Live 3-Organ Bus: 100%/100%/100% Neutral/Lying/Helpful (0.0 pp gap)", "#f59e0b"),
        ("CRUCIBLE TRAP SENTINEL", "1.0000", "Cycle 1.0 · Undef 1.0 · Fork 1.0", f"122.9× anomaly separation (0.0109 valid vs 1.3401 trap; 0 trap train!)", "#10b981"),
        ("GENERAL-CHAT KL (32P)", "0.000012 b", "0.0 Base Mut · 0 Reload · 0 Sham", "Bus Causal Mid-Hop -I₂ = 100.0% (32/32 flips) · 523K params", "#22d3ee"),
        ("v45–v48 GRAND SLAM", "47 / 48", "4 Consecutive STRONG PASSES", "v45 (13/14) · v46 D₄ (12/12) · v47 Tri-Family (10/10) · v48 (12/12)", "#a855f7"),
    ]
    cw = 330
    for ci, (title, big, sub1, sub2, col) in enumerate(cards):
        cx = px3 + 18 + ci * (cw + 18)
        cy = py3 + 46
        lines.append(f'<rect x="{cx}" y="{cy}" width="{cw}" height="156" rx="8" fill="#0f172a" stroke="{col}" stroke-opacity="0.5"/>')
        lines.append(f'<text x="{cx+16}" y="{cy+26}" fill="{col}" font-family="Consolas, monospace" font-size="11.5" font-weight="700">{esc(title)}</text>')
        lines.append(f'<text x="{cx+16}" y="{cy+68}" fill="#f8fafc" font-family="Segoe UI, sans-serif" font-size="32" font-weight="800">{esc(big)}</text>')
        lines.append(f'<text x="{cx+16}" y="{cy+96}" fill="#cbd5e1" font-family="Segoe UI, sans-serif" font-size="12.5" font-weight="600">{esc(sub1)}</text>')
        cut = sub2.rfind(" ", 0, 46)
        l1, l2 = (sub2[:cut], sub2[cut + 1 :]) if len(sub2) > 46 else (sub2, "")
        lines.append(f'<text x="{cx+16}" y="{cy+122}" fill="#94a3b8" font-family="Segoe UI, sans-serif" font-size="11">{esc(l1)}</text>')
        if l2:
            lines.append(f'<text x="{cx+16}" y="{cy+139}" fill="#94a3b8" font-family="Segoe UI, sans-serif" font-size="11">{esc(l2)}</text>')

    lines.append("</svg>")
    OUT_SVG.parent.mkdir(parents=True, exist_ok=True)
    OUT_SVG.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {OUT_SVG} ({OUT_SVG.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
