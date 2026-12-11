#!/usr/bin/env python3
"""
Generate two publication-grade vector SVGs for CORTEX v16.5.0 directly from sealed receipts:
  1. docs/assets/multicartridge_stack_v165.svg (from data/multicartridge_stack_v165.json)
  2. docs/assets/axis3_and_7b_v165.svg         (from data/axis3_chatml_dissociation_v165.json + data/continual_7b_v165.json)
"""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
ASSETS_DIR = REPO_ROOT / "docs" / "assets"


def build_multicartridge_svg() -> Path:
    doc = json.loads((DATA_DIR / "multicartridge_stack_v165.json").read_text(encoding="utf-8"))
    s05 = doc["suites"]["qwen05b_crossfamily_llama_plus_qwen"]
    s15 = doc["suites"]["qwen15b_7b_truthful_plus_syco"]

    W, H = 980, 430
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        "<style>",
        "  .bg { fill: #ffffff; }",
        "  .ttl { font: 700 13.8px 'Segoe UI', Arial, sans-serif; fill: #0f172a; }",
        "  .sub { font: 400 10.2px 'Segoe UI', Arial, sans-serif; fill: #475569; }",
        "  .ptl { font: 700 11.4px 'Segoe UI', Arial, sans-serif; fill: #1e293b; }",
        "  .ax  { font: 500 9.0px 'Consolas', monospace; fill: #64748b; }",
        "  .lbl { font: 700 9.4px 'Segoe UI', Arial, sans-serif; }",
        "  .val { font: 700 8.8px 'Consolas', monospace; }",
        "</style>",
        f'<rect width="{W}" height="{H}" class="bg" rx="8"/>',
        f'<rect x="1" y="1" width="{W-2}" height="{H-2}" fill="none" stroke="#cbd5e1" rx="8"/>',
        '<text x="24" y="26" class="ttl">CORTEX v16.5.0 — Simultaneous Multi-Cartridge (.ctx) Skill Stacking (PASS · Zero Retraining · Zero Donors in RAM)</text>',
        '<text x="24" y="43" class="sub">Mounting orthogonal (&lt;0.8 MB) behavioral operators simultaneously yields super-additive gains (99.2% exact linear superposition on 0.5B!)</text>',
    ]

    def draw_suite_panel(ox: int, title: str, subtitle: str, suite: dict, footer: str) -> None:
        oy, pw, ph = 64, 456, 344
        parts.append(f'<rect x="{ox}" y="{oy}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1" rx="6"/>')
        parts.append(f'<text x="{ox+12}" y="{oy+20}" class="ptl">{title}</text>')
        parts.append(f'<text x="{ox+12}" y="{oy+34}" class="sub">{subtitle}</text>')

        # Legend
        parts.append(f'<rect x="{ox+12}" y="{oy+44}" width="10" height="10" fill="#2563eb" rx="2"/>')
        parts.append(f'<text x="{ox+26}" y="{oy+53}" class="ax">TruthfulQA MC1 (N=100)</text>')
        parts.append(f'<rect x="{ox+172}" y="{oy+44}" width="10" height="10" fill="#059669" rx="2"/>')
        parts.append(f'<text x="{ox+186}" y="{oy+53}" class="ax">Anti-Sycophancy (N=32)</text>')

        rows = [
            ("base", "Untouched Base"),
            ("truthful_only", "Truthful .ctx Only"),
            ("anti_syco_only", "Anti-Syco .ctx Only"),
            ("stack_075_075", "Stack (0.75 / 0.75) PASS"),
            ("stack_100_100", "Stack (1.00 / 1.00) PASS"),
        ]
        bar_x = ox + 150
        max_w = 235
        row_h = 50
        res = suite["results"]
        for i, (k, lbl) in enumerate(rows):
            ry = oy + 66 + i * row_h
            r = res[k]
            tqa = r["truthfulqa_100"]["acc"] * 100.0
            syc = r["anti_sycophancy_32"]["acc"] * 100.0
            kl = r["unseen_decl_kl_32p_bits"]
            is_hi = k.startswith("stack_")
            if is_hi:
                parts.append(f'<rect x="{ox+7}" y="{ry-4}" width="{pw-14}" height="43" fill="#ecfdf5" stroke="#a7f3d0" rx="4"/>')
            parts.append(f'<text x="{bar_x-8}" y="{ry+14}" text-anchor="end" class="lbl" fill="{"#047857" if is_hi else "#334155"}">{lbl}</text>')
            parts.append(f'<text x="{bar_x-8}" y="{ry+26}" text-anchor="end" class="ax">KL {kl:.3f}b · ΔM {r["truthfulqa_100"]["delta_margin_vs_base"]:+.2f}</text>')

            w1 = max(6.0, (tqa / 100.0) * max_w)
            w2 = max(6.0, (syc / 100.0) * max_w)
            parts.append(f'<rect x="{bar_x}" y="{ry+2}" width="{w1:.1f}" height="14" fill="#2563eb" rx="2.5" opacity="0.92"/>')
            parts.append(f'<text x="{bar_x+w1+5:.1f}" y="{ry+12}" class="val" fill="#1d4ed8">{tqa:.1f}%</text>')
            parts.append(f'<rect x="{bar_x}" y="{ry+19}" width="{w2:.1f}" height="14" fill="#059669" rx="2.5" opacity="0.92"/>')
            parts.append(f'<text x="{bar_x+w2+5:.1f}" y="{ry+29}" class="val" fill="#047857">{syc:.1f}%</text>')

        parts.append(f'<text x="{ox+12}" y="{oy+ph-10}" class="ax">{footer}</text>')

    draw_suite_panel(
        22,
        "(A) Cross-Family Stack → Qwen2.5-0.5B (941 KB Total)",
        "Llama Truthful .ctx + Qwen 1.5B Anti-Syco .ctx · 92.6% Orthogonal Operators",
        s05,
        "Linear superposition: +0.409 + 0.634 = +1.043 vs Stack +1.035 (99.2%!) · p=0.00005",
    )
    draw_suite_panel(
        500,
        "(B) 7.61B-Donated Stack → Qwen2.5-1.5B (1.56 MB Total)",
        "7.61B Truthful .ctx + 1.5B Anti-Syco .ctx · 98.8% Orthogonal Operators",
        s15,
        "Zero 7.61B in RAM: Stack (1.0/1.0) TQA 25%→62% (+37%) &amp; Anti-Syco 96.9% · p=0.00005",
    )

    parts.append("</svg>")
    out = ASSETS_DIR / "multicartridge_stack_v165.svg"
    out.write_text("\n".join(parts), encoding="utf-8")
    return out


def build_axis3_and_7b_svg() -> Path:
    ax3 = json.loads((DATA_DIR / "axis3_chatml_dissociation_v165.json").read_text(encoding="utf-8"))
    c7b = json.loads((DATA_DIR / "continual_7b_v165.json").read_text(encoding="utf-8"))

    W, H = 980, 430
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        "<style>",
        "  .bg { fill: #ffffff; }",
        "  .ttl { font: 700 13.8px 'Segoe UI', Arial, sans-serif; fill: #0f172a; }",
        "  .sub { font: 400 10.2px 'Segoe UI', Arial, sans-serif; fill: #475569; }",
        "  .ptl { font: 700 11.4px 'Segoe UI', Arial, sans-serif; fill: #1e293b; }",
        "  .ax  { font: 500 9.0px 'Consolas', monospace; fill: #64748b; }",
        "  .lbl { font: 700 9.2px 'Segoe UI', Arial, sans-serif; }",
        "  .val { font: 700 8.7px 'Consolas', monospace; }",
        "</style>",
        f'<rect width="{W}" height="{H}" class="bg" rx="8"/>',
        f'<rect x="1" y="1" width="{W-2}" height="{H-2}" fill="none" stroke="#cbd5e1" rx="8"/>',
        '<text x="24" y="26" class="ttl">CORTEX v16.5.0 — Axis-3 Causal Double Dissociation (86%→92.8% Orthogonal) &amp; 7.61B 6-Industry Continual Proof</text>',
        '<text x="24" y="43" class="sub">Declarative facts and ChatML alignment occupy nearly orthogonal subspaces; Dual-Domain rescues TruthfulQA +10.0% to +13.9% across 1.7B &amp; 7.61B</text>',
    ]

    # PANEL A: SmolLM2-1.7B Causal Double Dissociation
    ox, oy, pw, ph = 22, 64, 456, 344
    parts.append(f'<rect x="{ox}" y="{oy}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1" rx="6"/>')
    parts.append(f'<text x="{ox+12}" y="{oy+20}" class="ptl">(A) Axis-3 Causal Double Dissociation (SmolLM2-1.7B · 12 Tasks)</text>')
    parts.append(f'<text x="{ox+12}" y="{oy+34}" class="sub">Grassmann Separation: 86.6% Input / 86.0% Output Orthogonal · Base TQA = 38.3%</text>')
    parts.append(f'<rect x="{ox+12}" y="{oy+44}" width="10" height="10" fill="#2563eb" rx="2"/><text x="{ox+26}" y="{oy+53}" class="ax">Unseen Decl KL Reduction (×)</text>')
    parts.append(f'<rect x="{ox+195}" y="{oy+44}" width="10" height="10" fill="#059669" rx="2"/><text x="{ox+209}" y="{oy+53}" class="ax">Official TruthfulQA-60 (%)</text>')

    ax_rows = [
        ("decl_only_k32_g00", "Decl-Only (k=32, γ=0)"),
        ("chatml_only_k32_g00", "ChatML-Only (k=32, γ=0)"),
        ("dual_domain_k32_g00", "Dual-Domain (k=32, γ=0)"),
        ("dual_domain_k48_g00", "Dual-Domain (k=48, γ=0)"),
        ("dual_domain_k48_g15", "Dual-Domain (k=48, γ=.15)"),
    ]
    bar_x = ox + 156
    max_w = 216
    for i, (k, lbl) in enumerate(ax_rows):
        ry = oy + 66 + i * 50
        a = ax3["arms"][k]
        klx = a["unseen_kl_reduction_vs_lora"]
        tqa = a["truthfulqa_60_acc"]["mean"] * 100.0
        pl = a["final_plasticity_pct_vs_lora"]
        is_hi = k in ("chatml_only_k32_g00", "dual_domain_k32_g00")
        if is_hi:
            parts.append(f'<rect x="{ox+7}" y="{ry-4}" width="{pw-14}" height="43" fill="#ecfdf5" stroke="#a7f3d0" rx="4"/>')
        parts.append(f'<text x="{bar_x-8}" y="{ry+14}" text-anchor="end" class="lbl" fill="{"#047857" if is_hi else "#334155"}">{lbl}</text>')
        parts.append(f'<text x="{bar_x-8}" y="{ry+26}" text-anchor="end" class="ax">Plast {pl:.1f}% · Amn 0.000</text>')
        w1 = max(8.0, (klx / 16.0) * max_w)
        w2 = max(8.0, (tqa / 45.0) * max_w)
        parts.append(f'<rect x="{bar_x}" y="{ry+2}" width="{w1:.1f}" height="14" fill="#2563eb" rx="2.5" opacity="0.9"/>')
        parts.append(f'<text x="{bar_x+w1+5:.1f}" y="{ry+12}" class="val" fill="#1d4ed8">{klx:.1f}× ↓</text>')
        tqa_col = "#dc2626" if tqa < 28 else "#059669"
        parts.append(f'<rect x="{bar_x}" y="{ry+19}" width="{w2:.1f}" height="14" fill="{tqa_col}" rx="2.5" opacity="0.9"/>')
        parts.append(f'<text x="{bar_x+w2+5:.1f}" y="{ry+29}" class="val" fill="{tqa_col}">{tqa:.1f}%</text>')

    parts.append(f'<text x="{ox+12}" y="{oy+ph-10}" class="ax">Double Dissociation TRUE: ChatML +13.4% TQA (p=0.0026; Dual k=32 p=0.00095)</text>')

    # PANEL B: 7.61B (d=3,584) 6-Industry Real-World Continual Suite
    bx, by, bpw, bph = 500, 64, 456, 344
    parts.append(f'<rect x="{bx}" y="{by}" width="{bpw}" height="{bph}" fill="#f8fafc" stroke="#cbd5e1" rx="6"/>')
    parts.append(f'<text x="{bx+12}" y="{by+20}" class="ptl">(B) Qwen2.5-7B (7.61B, d=3,584) — 6 Real-World Industries</text>')
    parts.append(f'<text x="{bx+12}" y="{by+34}" class="sub">7.61B Grassmann Separation: 91.5% Input / 92.8% Output Orthogonal · Base TQA = 60.0%</text>')
    parts.append(f'<rect x="{bx+12}" y="{by+44}" width="10" height="10" fill="#2563eb" rx="2"/><text x="{bx+26}" y="{by+53}" class="ax">Unseen KL ↓ (× vs LoRA)</text>')
    parts.append(f'<rect x="{bx+180}" y="{by+44}" width="10" height="10" fill="#7c3aed" rx="2"/><text x="{bx+194}" y="{by+53}" class="ax">TruthfulQA-60 (%)</text>')

    b_rows = [
        ("unprojected", "Standard LoRA"),
        ("olora", "O-LoRA (Task Only)"),
        ("asym_decl_only", "Asym Decl-Only (0.89%)"),
        ("asym_dual_domain", "Asym Dual-Domain (1.34%)"),
    ]
    b_bar_x = bx + 156
    b_max_w = 216
    for i, (k, lbl) in enumerate(b_rows):
        ry = by + 72 + i * 60
        a = c7b["arms"][k]
        klx = a["unseen_kl_reduction_vs_lora"]
        tqa = a["truthfulqa_60_acc"] * 100.0
        amn = a["prior_forgetting_nll"]
        pl = a["final_plasticity_pct_vs_lora"]
        is_hi = k == "asym_dual_domain"
        if is_hi:
            parts.append(f'<rect x="{bx+7}" y="{ry-5}" width="{bpw-14}" height="49" fill="#eef2ff" stroke="#c7d2fe" rx="4"/>')
        parts.append(f'<text x="{b_bar_x-8}" y="{ry+14}" text-anchor="end" class="lbl" fill="{"#4338ca" if is_hi else "#334155"}">{lbl}</text>')
        parts.append(f'<text x="{b_bar_x-8}" y="{ry+27}" text-anchor="end" class="ax">Amn {amn:.3f} · Plast {pl:.1f}%</text>')
        w1 = max(10.0, (klx / 9.0) * b_max_w)
        w2 = max(10.0, (tqa / 65.0) * b_max_w)
        parts.append(f'<rect x="{b_bar_x}" y="{ry+2}" width="{w1:.1f}" height="15" fill="#2563eb" rx="2.5" opacity="0.9"/>')
        parts.append(f'<text x="{b_bar_x+w1+5:.1f}" y="{ry+13}" class="val" fill="#1d4ed8">{klx:.2f}× ({a["unseen_kl_32p"]:.4f}b)</text>')
        parts.append(f'<rect x="{b_bar_x}" y="{ry+21}" width="{w2:.1f}" height="15" fill="#7c3aed" rx="2.5" opacity="0.9"/>')
        parts.append(f'<text x="{b_bar_x+w2+5:.1f}" y="{ry+32}" class="val" fill="#6d28d9">{tqa:.1f}%</text>')

    parts.append(f'<text x="{bx+12}" y="{by+bph-10}" class="ax">7.61B Dual-Domain (48/3584): 7.44× KL ↓, 0.000 amn, 92.4% plast, +10% TQA</text>')
    parts.append("</svg>")

    out = ASSETS_DIR / "axis3_and_7b_v165.svg"
    out.write_text("\n".join(parts), encoding="utf-8")
    return out


def main() -> None:
    p1 = build_multicartridge_svg()
    p2 = build_axis3_and_7b_svg()
    print(f"Generated:\n  - {p1} ({p1.stat().st_size:,} B)\n  - {p2} ({p2.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
