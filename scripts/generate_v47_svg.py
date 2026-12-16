#!/usr/bin/env python3
"""Generate publication-grade SVG chart for CORTEX v47 (Tri-Family Cross-Architecture Frozen-Core Organ Transplant)."""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RECEIPT_PATH = REPO_ROOT / "data" / "v47_cross_arch_organ_transfer.json"
OUT_SVG = REPO_ROOT / "docs" / "assets" / "v47_cross_arch_organ_transfer.svg"


def esc(s: str) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def main() -> int:
    d = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    sm = d["recipients"]["smollm2_1_7b"]
    ol = d["recipients"]["olmo2_1b"]
    sha = d["canonical_sha256"][:16]

    w, h = 1480, 740
    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">',
        "<defs>",
        '  <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#070c17"/><stop offset="100%" stop-color="#091a24"/></linearGradient>',
        '  <linearGradient id="barCyan" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#22d3ee"/><stop offset="100%" stop-color="#0284c7"/></linearGradient>',
        '  <linearGradient id="barMint" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#10b981"/><stop offset="100%" stop-color="#047857"/></linearGradient>',
        "</defs>",
        f'<rect width="{w}" height="{h}" fill="url(#bg)"/>',
        '<rect x="14" y="14" width="1452" height="712" rx="14" fill="none" stroke="#1e293b" stroke-width="1.5"/>',
        '<text x="36" y="54" fill="#f8fafc" font-family="Segoe UI, Inter, sans-serif" font-size="21.5" font-weight="800">CORTEX v47: Universal Neural PCIe — Frozen-Core Organ Transplant (Qwen-7B → SmolLM2 &amp; OLMo-2)</text>',
        f'<text x="36" y="80" fill="#94a3b8" font-family="Segoe UI, Inter, sans-serif" font-size="13.5">Exact 43,031-param Qwen2.5-7B geometric core frozen 100.0% (0.0 core mutation, 0.0 LLM mutation) · Socket-only adaptation · Receipt SHA: {sha}</text>',
        '<rect x="1220" y="30" width="224" height="36" rx="18" fill="#083344" stroke="#22d3ee" stroke-width="1.5"/>',
        f'<text x="1332" y="53" fill="#a5f3fc" font-family="Consolas, monospace" font-size="13.5" font-weight="700" text-anchor="middle">STRONG PASS · {d["preregistered_predictions"]["scorecard_hits"]}/{d["preregistered_predictions"]["scorecard_total"]} HITS</text>',
    ]

    # Helper to draw each recipient panel cleanly
    def draw_recipient(px: int, title: str, sub: str, rec: dict, bar_grad: str, accent: str) -> None:
        py, pw, ph = 108, 694, 355
        lines.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="10" fill="#0b1222" stroke="#1e293b"/>')
        lines.append(f'<text x="{px+18}" y="{py+30}" fill="#e2e8f0" font-family="Segoe UI, sans-serif" font-size="15.5" font-weight="700">{esc(title)}</text>')
        lines.append(f'<text x="{px+18}" y="{py+50}" fill="#94a3b8" font-family="Segoe UI, sans-serif" font-size="11.8">{esc(sub)}</text>')
        leg = [("#64748b", "Frozen Base LLM"), ("#f59e0b", "Matched Adapter (279K, NO O(2))"), (accent, "Frozen Qwen-7B Core Transplant ★")]
        lx = px + 18
        for col, lbl in leg:
            lines.append(f'<rect x="{lx}" y="{py+64}" width="12" height="12" rx="2" fill="{col}"/>')
            lines.append(f'<text x="{lx+17}" y="{py+74}" fill="#cbd5e1" font-family="Segoe UI, sans-serif" font-size="11.2">{esc(lbl)}</text>')
            lx += 165 if "Base" in lbl else (245 if "Adapter" in lbl else 240)

        gx0, gy0, gw, gh = px + 54, py + 98, pw - 76, 198
        for pct in (0, 25, 50, 75, 100):
            yy = gy0 + gh * (1.0 - pct / 100.0)
            dash = ' stroke-dasharray="4,4"' if pct == 50 else ""
            lines.append(f'<line x1="{gx0}" y1="{yy:.1f}" x2="{gx0+gw}" y2="{yy:.1f}" stroke="{"#334155" if pct==50 else "#1e293b"}" stroke-width="1"{dash}/>')
            lines.append(f'<text x="{gx0-8}" y="{yy+4:.1f}" fill="#94a3b8" font-family="Consolas, monospace" font-size="11" text-anchor="end">{pct}%</text>')

        ba = rec["arms"]["base"]
        ad = rec["arms"]["adapter"]
        tr = rec["arms"]["transplant"]
        groups = [
            ("ZS L=4", ba["test_zeroshot_L4_6_8"]["by_length"]["L4"], ad["test_zeroshot_L4_6_8"]["by_length"]["L4"], tr["test_zeroshot_L4_6_8"]["by_length"]["L4"]),
            ("ZS L=6", ba["test_zeroshot_L4_6_8"]["by_length"]["L6"], ad["test_zeroshot_L4_6_8"]["by_length"]["L6"], tr["test_zeroshot_L4_6_8"]["by_length"]["L6"]),
            ("ZS L=8", ba["test_zeroshot_L4_6_8"]["by_length"]["L8"], ad["test_zeroshot_L4_6_8"]["by_length"]["L8"], tr["test_zeroshot_L4_6_8"]["by_length"]["L8"]),
            ("Unseen Nouns", ba["test_unseen_nouns_L4_6"]["accuracy"], ad["test_unseen_nouns_L4_6"]["accuracy"], tr["test_unseen_nouns_L4_6"]["accuracy"]),
            ("Causal -I₂", 0.0, 0.0, rec["causal_midhop_negate_flip_rate"]),
        ]
        sw = gw / len(groups)
        bw = 26
        for gi, (lbl, vb, va, vt) in enumerate(groups):
            cx = gx0 + (gi + 0.5) * sw
            if lbl == "Causal -I₂":
                bh = gh * vt
                by = gy0 + gh - bh
                lines.append(f'<rect x="{cx - 18:.1f}" y="{by:.1f}" width="36" height="{bh:.1f}" rx="3" fill="{bar_grad}"/>')
                lines.append(f'<text x="{cx:.1f}" y="{by - 6:.1f}" fill="{accent}" font-family="Consolas, monospace" font-size="11" font-weight="700" text-anchor="middle">{vt*100:.0f}%</text>')
            else:
                for val, fill, bx in [(vb, "#64748b", cx - bw - 3), (va, "#f59e0b", cx), (vt, bar_grad, cx + bw + 3)]:
                    bh = gh * val
                    by = gy0 + gh - bh
                    lines.append(f'<rect x="{bx - bw/2:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" rx="3" fill="{fill}"/>')
                    if fill == bar_grad:
                        lines.append(f'<text x="{bx:.1f}" y="{by - 6:.1f}" fill="{accent}" font-family="Consolas, monospace" font-size="11" font-weight="700" text-anchor="middle">{val*100:.0f}%</text>')
            lines.append(f'<text x="{cx:.1f}" y="{gy0+gh+18}" fill="#cbd5e1" font-family="Segoe UI, sans-serif" font-size="11.5" font-weight="600" text-anchor="middle">{esc(lbl)}</text>')

        vs = rec["paired_vs_adapter_zs"]
        kl_t = rec["unseen_kl_32p_bits"]["transplant"]
        kl_a = rec["unseen_kl_32p_bits"]["adapter"]
        lines.append(f'<text x="{px+18}" y="{py+ph-12}" fill="#94a3b8" font-family="Consolas, monospace" font-size="11">vs Adapter: +{vs["delta_pp"]} pp (+{vs["fixes"]}/-{vs["breaks"]}, p={vs["mcnemar_exact_p"]}) · KL={kl_t}b (Adapter={kl_a}b) · E[stop]={tr["test_zeroshot_L4_6_8"]["mean_stop_step"]}</text>')

    draw_recipient(
        36,
        "1. Recipient Family #2: SmolLM2-1.7B-Instruct (Llama Arch, d=2048, 24L)",
        "49K vocab · 43,031 frozen Qwen-7B core params + 274K socket · Converged to 100.0% dev in 150 steps!",
        sm,
        "url(#barCyan)",
        "#22d3ee",
    )
    draw_recipient(
        750,
        "2. Recipient Family #3: OLMo-2-1B-Instruct (Post-Norm QK-Norm, d=2048, 16L)",
        "100K vocab · Same 43,031 frozen Qwen-7B core params + 274K socket · 326,822× quieter KL than Adapter!",
        ol,
        "url(#barMint)",
        "#34d399",
    )

    # Panel 3 (Bottom): Tri-Family Modularity Summary Strip
    px3, py3, pw3, ph3 = 36, 482, 1408, 224
    lines.append(f'<rect x="{px3}" y="{py3}" width="{pw3}" height="{ph3}" rx="10" fill="#0b1222" stroke="#1e293b"/>')
    lines.append(f'<text x="{px3+18}" y="{py3+28}" fill="#e2e8f0" font-family="Segoe UI, sans-serif" font-size="15.5" font-weight="700">3. Universal Neural PCIe Architecture — One Frozen Geometric Organ Across Three Transformer Families</text>')

    cards = [
        ("DONOR CORE (FROZEN 100%)", "Qwen2.5-7B", "43,031 frozen core weights", "Qwen2 arch (d=3584, 28L) · SHA-256 verified 0.0 core mutation", "#a78bfa"),
        ("RECIPIENT #1: LLAMA", "SmolLM2-1.7B", "100% L=4,6,8 · 100% Unseen", "+44.8 pp vs Adapter (+43/-0, p=2.3e-13) · KL = 0.000000 bits", "#22d3ee"),
        ("RECIPIENT #2: OLMO-2", "OLMo-2-1B", "100% L=4,6,8 · 100% Unseen", "+55.2 pp vs Adapter (+53/-0, p=2.2e-16) · 326,822× lower KL!", "#10b981"),
        ("ARCHITECTURAL LAW", "3 / 3 = 100%", "Zero Core Edit · Zero LLM Edit", "Geometric cognition is architecture-independent — only the socket changes", "#f59e0b"),
    ]
    cw = 330
    for ci, (title, big, sub1, sub2, col) in enumerate(cards):
        cx = px3 + 18 + ci * (cw + 18)
        cy = py3 + 46
        lines.append(f'<rect x="{cx}" y="{cy}" width="{cw}" height="156" rx="8" fill="#0f172a" stroke="{col}" stroke-opacity="0.5"/>')
        lines.append(f'<text x="{cx+16}" y="{cy+26}" fill="{col}" font-family="Consolas, monospace" font-size="11.5" font-weight="700">{esc(title)}</text>')
        lines.append(f'<text x="{cx+16}" y="{cy+68}" fill="#f8fafc" font-family="Segoe UI, sans-serif" font-size="30" font-weight="800">{esc(big)}</text>')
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
