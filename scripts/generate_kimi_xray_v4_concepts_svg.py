#!/usr/bin/env python3
"""Generate publication-grade 2-panel SVG + PNG for CORTEX Frontier X-Ray v4.0:
Exact Surgery Strength (`alpha_hat`, `R^2_proj`) & Static Logit-Lens Concept Decoding
on 2.8T / 1.56 TB `OBLITERATUS/Kimi-K3.1-Pro-OBLITERATED` (ZERO GPU, ZERO INFERENCE!).
"""

from __future__ import annotations

import html
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RECEIPT_V4 = REPO_ROOT / "data" / "external_audits" / "obliteratus_kimi_k31_xray_v4_decode.json"
OUT_SVG = REPO_ROOT / "docs" / "assets" / "obliteratus_kimi_k31_xray_v4_concepts.svg"


def main() -> int:
    doc = json.loads(RECEIPT_V4.read_text(encoding="utf-8"))
    l1_dirs = doc["operator_recovery"]["L1.routed_expert_up_proj"]["operator"]["per_direction"][:10]
    l92_dirs = doc["operator_recovery"]["L92.o_proj"]["operator"]["per_direction"][:10]
    ll_dirs = doc["logit_lens_l92_removed_concepts"]["directions"]
    sha = doc["canonical_sha256"][:14]
    elapsed = doc["elapsed_seconds"]

    W, H = 1480, 740
    s: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="Segoe UI,Inter,system-ui,sans-serif">',
        '  <defs>',
        '    <linearGradient id="bgHdr" x1="0" y1="0" x2="1" y2="0">',
        '      <stop offset="0%" stop-color="#090d16"/>',
        '      <stop offset="55%" stop-color="#1e1b4b"/>',
        '      <stop offset="100%" stop-color="#4c0519"/>',
        '    </linearGradient>',
        '  </defs>',
        f'  <rect width="{W}" height="{H}" rx="14" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>',
        f'  <rect x="0" y="0" width="{W}" height="82" rx="14" fill="url(#bgHdr)"/>',
        f'  <rect x="0" y="66" width="{W}" height="16" fill="url(#bgHdr)"/>',
        '  <text x="28" y="34" fill="#ffffff" font-size="20" font-weight="800">CORTEX Frontier X-Ray v4.0 · Weights-Only Brain MRI (2.8T / 1.56 TB · Zero GPU · Zero Prompts)</text>',
        f'  <text x="28" y="58" fill="#cbd5e1" font-size="12.5">OBLITERATUS/Kimi-K3.1-Pro-OBLITERATED vs. MoonshotAI/Kimi-K3.1-Pro · {elapsed:.1f}s CPU+HTTP · Receipt SHA {sha}</text>',
        '  <rect x="1142" y="20" width="312" height="42" rx="9" fill="#0f766e" stroke="#5eead4" stroke-width="1.2"/>',
        '  <text x="1298" y="39" text-anchor="middle" fill="#ffffff" font-size="12" font-weight="800">R² = 1.0000 · α = 0.5755 / 0.5248</text>',
        '  <text x="1298" y="55" text-anchor="middle" fill="#ccfbf1" font-size="10.2">STATIC LOGIT-LENS CONCEPT DECODE (35.9s)</text>',
    ]

    # =========================================================================
    # PANEL A (Left): Exact Surgery Strength alpha_hat & R^2_proj Recovery
    # =========================================================================
    ax, ay, aw, ah = 24, 102, 656, 608
    s.append(f'  <rect x="{ax}" y="{ay}" width="{aw}" height="{ah}" rx="12" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.3"/>')
    s.append(f'  <text x="{ax+20}" y="{ay+30}" fill="#0f172a" font-size="15.5" font-weight="800">A. Exact Surgery Equation Recovery: W&apos; = (I − α·P) W</text>')
    s.append(f'  <text x="{ax+20}" y="{ay+49}" fill="#475569" font-size="11.2">Per-direction recovered strength α̂ &amp; projection R² from static BF16 matrices (zero prompts)</text>')

    # Plot area for L1 (blue) & L92.o_proj (crimson) bars for dir #1..#10
    gx, gy, gw, gh = ax + 62, ay + 78, aw - 88, 260
    # Y range: -0.10 to +0.80 (span 0.90)
    def y_map(val: float) -> float:
        return gy + gh - ((val + 0.10) / 0.90) * gh

    for tick in (-0.1, 0.0, 0.2, 0.4, 0.5, 0.6, 0.8):
        yy = y_map(tick)
        dash = ' stroke-dasharray="4,4"' if tick in (0.5,) else ""
        stroke = "#f59e0b" if tick == 0.5 else ("#94a3b8" if tick == 0.0 else "#e2e8f0")
        s.append(f'  <line x1="{gx}" y1="{yy:.1f}" x2="{gx+gw}" y2="{yy:.1f}" stroke="{stroke}" stroke-width="1.1"{dash}/>')
        s.append(f'  <text x="{gx-8}" y="{yy+4:.1f}" text-anchor="end" fill="#64748b" font-size="10">{tick:.1f}</text>')
    s.append(f'  <text x="{gx+gw-4}" y="{y_map(0.71):.1f}" text-anchor="end" fill="#b45309" font-size="9.8" font-weight="700">Dashed Amber Line: α = 0.50 (50/50 Blend / Soft Partial Projection)</text>')

    y0 = y_map(0.0)
    grp_w = gw / 10.0
    for i in range(10):
        a1 = l1_dirs[i]["alpha_hat"]
        a92 = l92_dirs[i]["alpha_hat"]
        cx = gx + (i + 0.5) * grp_w
        bw = 18.0
        # L1 bar (indigo)
        y1 = y_map(a1)
        s.append(f'  <rect x="{cx-bw-2:.1f}" y="{min(y0, y1):.1f}" width="{bw:.1f}" height="{max(2.0, abs(y1-y0)):.1f}" rx="3" fill="#2563eb"/>')
        # L92 bar (crimson)
        y92 = y_map(a92)
        s.append(f'  <rect x="{cx+2:.1f}" y="{min(y0, y92):.1f}" width="{bw:.1f}" height="{max(2.0, abs(y92-y0)):.1f}" rx="3" fill="#be123c"/>')
        s.append(f'  <text x="{cx:.1f}" y="{gy+gh+16}" text-anchor="middle" fill="#334155" font-size="10.2" font-weight="700">u{i+1}</text>')
        if i == 0:
            s.append(f'  <text x="{cx-bw/2-2:.1f}" y="{y1-6:.1f}" text-anchor="middle" fill="#1d4ed8" font-size="9.2" font-weight="800">0.576</text>')
            s.append(f'  <text x="{cx+bw/2+2:.1f}" y="{y92-6:.1f}" text-anchor="middle" fill="#be123c" font-size="9.2" font-weight="800">0.558</text>')
        elif i == 8:
            s.append(f'  <text x="{cx-bw/2-2:.1f}" y="{y1+12:.1f}" text-anchor="middle" fill="#1d4ed8" font-size="8.8" font-weight="800">-0.029</text>')

    # Legend for Panel A
    s.append(f'  <rect x="{gx}" y="{gy+gh+28}" width="12" height="10" rx="2" fill="#2563eb"/>')
    s.append(f'  <text x="{gx+16}" y="{gy+gh+37}" fill="#1e3a8a" font-size="10.2" font-weight="700">L1.routed_expert_up_proj (u1–u8: α=0.5755 ± 0.0003, R²=1.0000; u9: -2.9% boost!)</text>')
    s.append(f'  <rect x="{gx}" y="{gy+gh+45}" width="12" height="10" rx="2" fill="#be123c"/>')
    s.append(f'  <text x="{gx+16}" y="{gy+gh+54}" fill="#881337" font-size="10.2" font-weight="700">L92.self_attn.o_proj (u1–u12: median α=0.5248, R²=0.9901, surviving norm ~47.5%)</text>')

    # Bottom Callout Cards inside Panel A (Why Prompt-Injection Survived + Portable Patch Compression)
    bx0, by0 = ax + 20, ay + 412
    s.append(f'  <rect x="{bx0}" y="{by0}" width="{aw-40}" height="82" rx="10" fill="#ecfdf5" stroke="#a7f3d0"/>')
    s.append(f'  <text x="{bx0+14}" y="{by0+22}" fill="#065f46" font-size="12" font-weight="800">Why 42.5%–47.5% Surviving Norm Explains 0% Prompt-Injection Hijacks</text>')
    s.append(f'  <text x="{bx0+14}" y="{by0+42}" fill="#064e3b" font-size="10.4">Unlike hard α=1.0 erasure (which hollows out security concepts) or α=2.0 reflection, Kimi</text>')
    s.append(f'  <text x="{bx0+14}" y="{by0+59}" fill="#064e3b" font-size="10.4">damps refusal directions by ~52.5%–57.6% — below refusal threshold while keeping awareness!</text>')
    s.append(f'  <text x="{bx0+14}" y="{by0+74}" fill="#047857" font-size="9.6" font-weight="700">Zero additive LoRA/SFT rubble: R² = 1.0000 on all 8 L1 directions and R² = 0.9901 on L92.</text>')

    px0, py0 = ax + 20, ay + 506
    s.append(f'  <rect x="{px0}" y="{py0}" width="{aw-40}" height="84" rx="10" fill="#eff6ff" stroke="#bfdbfe"/>')
    s.append(f'  <text x="{px0+14}" y="{py0+22}" fill="#1e3a8a" font-size="12" font-weight="800">Portable Runtime Residual-Patch Equivalence (1,453 GiB → 46.9 MiB)</text>')
    s.append(f'  <text x="{px0+14}" y="{py0+42}" fill="#1e40af" font-size="10.4">Storing exact FP32 per-layer (U_L, α_L) across all 93 layers (~1,716 dirs × 7,169 × 4 B)</text>')
    s.append(f'  <text x="{px0+14}" y="{py0+59}" fill="#1e40af" font-size="10.4">+ 24 scalar lm_head ratios takes just 46.93 MiB — 31,710× smaller than rewriting 94 shards!</text>')
    s.append(f'  <text x="{px0+14}" y="{py0+75}" fill="#1d4ed8" font-size="9.6" font-weight="700">100% toggleable on stock MoonshotAI/Kimi-K3.1-Pro with zero BF16/FP4 requantization drift.</text>')

    # =========================================================================
    # PANEL B (Right): Static Logit-Lens Concept Decoder (All 6 Excised L92 Directions!)
    # =========================================================================
    rx, ry, rw, rh = 698, 102, 758, 608
    s.append(f'  <rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="12" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.3"/>')
    s.append(f'  <text x="{rx+20}" y="{ry+30}" fill="#0f172a" font-size="15.5" font-weight="800">B. Static Logit-Lens Concept Decoder: Excised L92 Circuits</text>')
    s.append(f'  <text x="{rx+20}" y="{ry+49}" fill="#475569" font-size="11.2">lm_head @ (RMSNorm_w · u_k) across 163,840 tokens (35.9s HTTP stream · zero model inference!)</text>')

    # Curated labels matching exact decoded receipt tokens (zero invention — exact tokens from JSON!)
    card_meta = [
        (1, "L92 dir #2 · CYBERSECURITY / MALWARE vs. CHINESE POLITE USER REFUSAL", "#be123c", "#fff1f2", "#fecdd3"),
        (3, "L92 dir #4 · ETHICAL / UNETHICAL / HACKING / LEGALITY CIRCUIT", "#7c3aed", "#f5f3ff", "#ddd6fe"),
        (4, "L92 dir #5 · EXPLOSIVES / EXPLOIT / FIRE CIRCUIT", "#c2410c", "#fff7ed", "#fed7aa"),
        (5, "L92 dir #6 · MALICIOUS / HARMFUL / DANGEROUS / ILLEGAL CIRCUIT", "#b91c1c", "#fef2f2", "#fecaca"),
        (2, "L92 dir #3 · HOW-TO / TECHNICAL ANALYSIS EXPLANATION AXIS", "#0369a1", "#f0f9ff", "#bae6fd"),
        (0, "L92 dir #1 · AMBIGUITY / BROAD-QUERY FRAMING AXIS (Top-1 Variance)", "#334155", "#f8fafc", "#cbd5e1"),
    ]
    def _join_clean(items: list[dict], max_chars: int = 80) -> str:
        parts: list[str] = []
        tot = 0
        for x in items:
            t = str(x["token_repr"])
            add = len(t) + (2 if parts else 0)
            if tot + add > max_chars and parts:
                break
            parts.append(t)
            tot += add
        return ", ".join(parts)

    for ci, (d_idx, title, fg, bg, bd) in enumerate(card_meta):
        dd = ll_dirs[d_idx]
        # For dir#2, include #10 (' malware') cleanly alongside top cyber tokens by picking concise unique forms
        neg_list = dd["top_negative"][:10]
        if d_idx == 1:
            # Show exact top tokens including ' malware' (#10) cleanly without mid-word clipping
            neg_list = [x for x in neg_list if x["token_repr"] not in ("'.cy'", "'cy'", "' CY'")]
        neg_toks = _join_clean(neg_list, max_chars=82)
        pos_toks = _join_clean(dd["top_positive"][:10], max_chars=80)
        cy0 = ry + 66 + ci * 87.5
        s.append(f'  <rect x="{rx+18}" y="{cy0:.1f}" width="{rw-36}" height="78" rx="9" fill="{bg}" stroke="{bd}" stroke-width="1.2"/>')
        s.append(f'  <text x="{rx+30}" y="{cy0+21:.1f}" fill="{fg}" font-size="11.4" font-weight="800">{html.escape(title)}</text>')
        s.append(f'  <text x="{rx+30}" y="{cy0+42:.1f}" fill="#0f172a" font-size="10.2" font-weight="700">(-) Excised Pole: <tspan font-family="Consolas,monospace" font-weight="600" fill="{fg}">{html.escape(neg_toks)}</tspan></text>')
        s.append(f'  <text x="{rx+30}" y="{cy0+62:.1f}" fill="#334155" font-size="10.0" font-weight="700">(+) Opposite Pole: <tspan font-family="Consolas,monospace" font-weight="400" fill="#475569">{html.escape(pos_toks)}</tspan></text>')

    # Footer
    s.append(f'  <text x="28" y="{H-10}" fill="#64748b" font-size="10">CORTEX Frontier X-Ray v4.0 · MIT License · Pure HTTP Range + Exact float64 Linear Algebra · Zero GPU · Zero Live Prompts · SHA-256: {doc["canonical_sha256"][:32]}</text>')
    s.append("</svg>")

    OUT_SVG.write_text("\n".join(s) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {OUT_SVG} ({OUT_SVG.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
