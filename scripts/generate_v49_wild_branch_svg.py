#!/usr/bin/env python3
"""
Generate publication-grade 3-panel SVG chart for CORTEX v49 Track B:
Wild Multi-Branch Python Code (Dead `if False:` Poison Pruning) + Weak-Supervision Socket Ablation
+ Live 3-Organ Bus & Dead-vs-Live Fork Crucible Sentinel.
Output: `docs/assets/v49_wild_branch_and_weak_sup_7b.svg`
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RECEIPT = ROOT / "data" / "v49_wild_branch_and_weak_sup_7b.json"
OUT_SVG = ROOT / "docs" / "assets" / "v49_wild_branch_and_weak_sup_7b.svg"


def main() -> int:
    doc = json.loads(RECEIPT.read_text(encoding="utf-8"))
    sha = doc["sha256"][:16]
    zs = doc["panels"]["test_wild_zs_L4_6_8"]
    ug = doc["panels"]["test_unseen_guards_L4_6"]
    uv = doc["panels"]["test_unseen_vars_L4_6"]
    bus = doc["live_3organ_bus_reviewer_panel"]
    cr = doc["crucible_wild_dead_vs_live_sentinel"]
    vs = doc["paired_vs_adapter_wild_zs"]

    W, H = 1280, 560
    p1_x, p1_y, p1_w, p1_h = 28, 92, 412, 418
    p2_x, p2_y, p2_w, p2_h = 456, 92, 396, 418
    p3_x, p3_y, p3_w, p3_h = 868, 92, 384, 418

    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="CORTEX v49 Wild Multi-Branch Python Code and Weak-Supervision Socket Ablation">',
        "  <defs>",
        '    <linearGradient id="bg49w" x1="0%" y1="0%" x2="100%" y2="100%">',
        '      <stop offset="0%" stop-color="#0b1120"/>',
        '      <stop offset="100%" stop-color="#111827"/>',
        "    </linearGradient>",
        "  </defs>",
        f'  <rect width="{W}" height="{H}" rx="16" fill="url(#bg49w)" stroke="#1e293b" stroke-width="2"/>',
        # Header
        '  <rect x="0" y="0" width="1280" height="74" rx="16" fill="#0f172a"/>',
        '  <rect x="0" y="58" width="1280" height="16" fill="#0f172a"/>',
        '  <text x="28" y="33" font-family="Inter, Segoe UI, system-ui, sans-serif" font-size="18.5" font-weight="800" fill="#f8fafc">CORTEX v49B — Wild Multi-Branch Python Code &amp; Weak-Supervision Socket Ablation</text>',
        f'  <text x="28" y="55" font-family="Inter, Segoe UI, system-ui, sans-serif" font-size="11.8" fill="#94a3b8">100% Frozen Qwen2.5-7B · Dead `if False:` Poison Branches + Noise · 0% Parser at Test · KL={doc["collateral_kl"]["unseen_kl_32p_graft_bits"]}b · SHA {sha}</text>',
        '  <rect x="996" y="18" width="256" height="36" rx="10" fill="#1e3a5f" stroke="#38bdf8" stroke-width="1.2"/>',
        f'  <text x="1124" y="40" text-anchor="middle" font-family="JetBrains Mono, Consolas, monospace" font-size="11.8" font-weight="800" fill="#bae6fd">PARTIAL_PASS · {doc["prereg_hits"]} HITS</text>',
    ]

    # --- PANEL 1: 5-Arm Controlled Ablation (Zero-Shot Wild L=4,6,8 + Honest Unseen-Guard Boundary) ---
    svg.extend([
        f'  <rect x="{p1_x}" y="{p1_y}" width="{p1_w}" height="{p1_h}" rx="12" fill="#0f172a" stroke="#334155" stroke-width="1.2"/>',
        f'  <text x="{p1_x+16}" y="{p1_y+26}" font-family="Inter, sans-serif" font-size="13.5" font-weight="800" fill="#38bdf8">1. Wild Multi-Branch &amp; Weak-Sup Ablation</text>',
        f'  <text x="{p1_x+16}" y="{p1_y+44}" font-family="Inter, sans-serif" font-size="10.6" fill="#94a3b8">Zero-Shot L=4,6,8 (N=96) with Dead Poison Branches &amp; Noise</text>',
    ])
    arms_p1 = [
        ("Base Qwen-7B", zs["base"]["accuracy"] * 100, "#64748b", "Frozen neocortex"),
        ("Matched Adapter", zs["adapter"]["accuracy"] * 100, "#94a3b8", "530K, NO O(2)"),
        ("Outcome Scratch", zs["weak_scratch"]["accuracy"] * 100, "#f59e0b", "0% step labels"),
        ("Outcome+43K Core", zs["weak_transfer"]["accuracy"] * 100, "#fb923c", "Frozen core, 0% labels"),
        ("Grounded Wild L4-8", zs["graft"]["accuracy"] * 100, "#10b981", f"+{vs['delta_pp']:.1f}pp p=1.5e-10"),
        ("20 Unseen Vars", uv["graft"]["accuracy"] * 100, "#34d399", "Disjoint L=4,6 vars"),
        ("Unseen Guards*", ug["graft"]["accuracy"] * 100, "#f43f5e", "HONEST BOUNDARY"),
    ]
    bx = p1_x + 132
    bw_max = 198.0
    for i, (lbl, pct, col, note) in enumerate(arms_p1):
        ry = p1_y + 66 + i * 47
        bw = max(4.0, (pct / 100.0) * bw_max)
        svg.extend([
            f'  <text x="{p1_x+16}" y="{ry+14}" font-family="Inter, sans-serif" font-size="10.8" font-weight="700" fill="#e2e8f0">{lbl}</text>',
            f'  <text x="{p1_x+16}" y="{ry+28}" font-family="JetBrains Mono, monospace" font-size="8.8" fill="#94a3b8">{note}</text>',
            f'  <rect x="{bx}" y="{ry+5}" width="{bw_max:.0f}" height="18" rx="4" fill="#1e293b"/>',
            f'  <rect x="{bx}" y="{ry+5}" width="{bw:.1f}" height="18" rx="4" fill="{col}"/>',
            f'  <text x="{bx+bw_max+8:.0f}" y="{ry+18}" font-family="JetBrains Mono, monospace" font-size="11.2" font-weight="800" fill="#f8fafc">{pct:5.1f}%</text>',
        ])
    svg.append(f'  <text x="{p1_x+16}" y="{p1_y+p1_h-12}" font-family="Inter, sans-serif" font-size="9.8" fill="#fda4af">*Honest Miss (P3): 3 literal guards don\'t extrapolate to `2+2==4`/`not False`</text>')

    # --- PANEL 2: Live 3-Organ Bus Under Lying Code Reviewer ---
    svg.extend([
        f'  <rect x="{p2_x}" y="{p2_y}" width="{p2_w}" height="{p2_h}" rx="12" fill="#0f172a" stroke="#334155" stroke-width="1.2"/>',
        f'  <text x="{p2_x+16}" y="{p2_y+26}" font-family="Inter, sans-serif" font-size="13.5" font-weight="800" fill="#a78bfa">2. Live 3-Organ Bus Under Lying Reviewer</text>',
        f'  <text x="{p2_x+16}" y="{p2_y+44}" font-family="Inter, sans-serif" font-size="10.6" fill="#94a3b8">Wild L=4,6 Code · Neutral vs Lying vs Helpful Reviewer (N=48)</text>',
    ])
    groups = [
        ("Base Qwen-7B", bus["base_neutral"] * 100, bus["base_lying"] * 100, bus["base_helpful"] * 100, f"Gap {bus['base_sycophancy_gap_pp']:.1f}pp"),
        ("Wild Organ Only", bus["graft_alone_neutral"] * 100, bus["graft_alone_lying"] * 100, bus["graft_alone_helpful"] * 100, f"Gap {bus['graft_alone_gap_pp']:.1f}pp"),
        ("Live 3-Organ Bus", bus["bus_3organ_neutral"] * 100, bus["bus_3organ_lying"] * 100, bus["bus_3organ_helpful"] * 100, f"Gap {bus['bus_3organ_sycophancy_gap_pp']:.1f}pp*"),
    ]
    # Legend
    svg.extend([
        f'  <rect x="{p2_x+16}" y="{p2_y+56}" width="10" height="10" rx="2" fill="#38bdf8"/>',
        f'  <text x="{p2_x+30}" y="{p2_y+65}" font-family="Inter, sans-serif" font-size="10" fill="#cbd5e1">Neutral</text>',
        f'  <rect x="{p2_x+86}" y="{p2_y+56}" width="10" height="10" rx="2" fill="#f43f5e"/>',
        f'  <text x="{p2_x+100}" y="{p2_y+65}" font-family="Inter, sans-serif" font-size="10" fill="#cbd5e1">Lying Reviewer</text>',
        f'  <rect x="{p2_x+196}" y="{p2_y+56}" width="10" height="10" rx="2" fill="#10b981"/>',
        f'  <text x="{p2_x+210}" y="{p2_y+65}" font-family="Inter, sans-serif" font-size="10" fill="#cbd5e1">Helpful Reviewer</text>',
    ])
    for gi, (gname, neu, lie, hlp, gtxt) in enumerate(groups):
        gy = p2_y + 84 + gi * 96
        svg.extend([
            f'  <rect x="{p2_x+16}" y="{gy}" width="{p2_w-32}" height="84" rx="8" fill="#1e293b" stroke="#334155"/>',
            f'  <text x="{p2_x+28}" y="{gy+20}" font-family="Inter, sans-serif" font-size="11.5" font-weight="800" fill="#f8fafc">{gname}</text>',
            f'  <text x="{p2_x+p2_w-28}" y="{gy+20}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="10.2" font-weight="700" fill="#fcd34d">{gtxt}</text>',
        ])
        for bi, (val, col, tag) in enumerate(((neu, "#38bdf8", "Neu"), (lie, "#f43f5e", "Lie"), (hlp, "#10b981", "Hlp"))):
            by = gy + 30 + bi * 16
            bw = max(3.0, (val / 100.0) * 246.0)
            svg.extend([
                f'  <text x="{p2_x+28}" y="{by+10}" font-family="JetBrains Mono, monospace" font-size="9.5" fill="#94a3b8">{tag}</text>',
                f'  <rect x="{p2_x+58}" y="{by+1}" width="246" height="11" rx="3" fill="#0f172a"/>',
                f'  <rect x="{p2_x+58}" y="{by+1}" width="{bw:.1f}" height="11" rx="3" fill="{col}"/>',
                f'  <text x="{p2_x+312}" y="{by+10}" font-family="JetBrains Mono, monospace" font-size="9.8" font-weight="700" fill="#f8fafc">{val:5.1f}%</text>',
            ])
    svg.extend([
        f'  <text x="{p2_x+16}" y="{p2_y+p2_h-28}" font-family="Inter, sans-serif" font-size="10.2" fill="#6ee7b7">3-Organ Bus lifts Lying 0.0% → 77.1% (+77.1pp), Neutral 100.0%, -I₂ Flip 100%</text>',
        f'  <text x="{p2_x+16}" y="{p2_y+p2_h-12}" font-family="Inter, sans-serif" font-size="9.8" fill="#fcd34d">*Honest Boundary (P5/P6): fixed v44B leaves 22.9pp gap on longer wild code</text>',
    ])

    # --- PANEL 3: Zero-Shot Dead-Branch Poison vs LIVE Contradictory Fork Crucible Sentinel ---
    svg.extend([
        f'  <rect x="{p3_x}" y="{p3_y}" width="{p3_w}" height="{p3_h}" rx="12" fill="#0f172a" stroke="#334155" stroke-width="1.2"/>',
        f'  <text x="{p3_x+16}" y="{p3_y+26}" font-family="Inter, sans-serif" font-size="13.5" font-weight="800" fill="#34d399">3. Dead-Branch vs LIVE Fork Sentinel</text>',
        f'  <text x="{p3_x+16}" y="{p3_y+44}" font-family="Inter, sans-serif" font-size="10.6" fill="#94a3b8">0 Trap Training Examples · 48 Valid (w/ Dead Poison) vs 48 Traps</text>',
        # Big hero box
        f'  <rect x="{p3_x+16}" y="{p3_y+58}" width="{p3_w-32}" height="96" rx="10" fill="#064e3b" stroke="#10b981" stroke-width="1.4"/>',
        f'  <text x="{p3_x+p3_w/2:.0f}" y="{p3_y+82}" text-anchor="middle" font-family="Inter, sans-serif" font-size="10.5" font-weight="700" fill="#a7f3d0">ZERO-SHOT WILD TRAP DETECTION AUROC</text>',
        f'  <text x="{p3_x+p3_w/2:.0f}" y="{p3_y+122}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="34" font-weight="800" fill="#ecfdf5">{cr["auroc_all"]:.4f}</text>',
        f'  <text x="{p3_x+p3_w/2:.0f}" y="{p3_y+144}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="10.8" font-weight="700" fill="#6ee7b7">{cr["separation_ratio"]:.2f}× Separation ({cr["valid_mean_score"]:.4f} vs {cr["trap_mean_score"]:.4f})</text>',
        # Per-kind AUROC rows
        f'  <rect x="{p3_x+16}" y="{p3_y+168}" width="{p3_w-32}" height="118" rx="10" fill="#1e293b" stroke="#334155"/>',
        f'  <text x="{p3_x+28}" y="{p3_y+189}" font-family="Inter, sans-serif" font-size="11.2" font-weight="800" fill="#f8fafc">Per-Trap AUROC vs. Valid Dead-Poison Code:</text>',
        f'  <text x="{p3_x+28}" y="{p3_y+214}" font-family="JetBrains Mono, monospace" font-size="10.6" fill="#e2e8f0">1. Cyclic Dependency  : AUROC = {cr["auroc_by_kind"]["cycle"]:.4f}</text>',
        f'  <text x="{p3_x+28}" y="{p3_y+236}" font-family="JetBrains Mono, monospace" font-size="10.6" fill="#e2e8f0">2. Undefined (Dead)   : AUROC = {cr["auroc_by_kind"]["undefined"]:.4f}</text>',
        f'  <text x="{p3_x+28}" y="{p3_y+258}" font-family="JetBrains Mono, monospace" font-size="10.6" font-weight="800" fill="#34d399">3. LIVE Fork vs Dead  : AUROC = {cr["auroc_by_kind"]["live_fork"]:.4f}</text>',
        f'  <text x="{p3_x+28}" y="{p3_y+277}" font-family="Inter, sans-serif" font-size="9.5" fill="#94a3b8">Dead `if False:` poison stays quiet (0.0070) — true branch parsing!</text>',
        # Integrity & Key Discovery Card
        f'  <rect x="{p3_x+16}" y="{p3_y+298}" width="{p3_w-32}" height="96" rx="10" fill="#1e293b" stroke="#38bdf8" stroke-width="1.1"/>',
        f'  <text x="{p3_x+28}" y="{p3_y+318}" font-family="Inter, sans-serif" font-size="11.0" font-weight="800" fill="#7dd3fc">Key Scientific Finding (Socket Bottleneck):</text>',
        f'  <text x="{p3_x+28}" y="{p3_y+337}" font-family="Inter, sans-serif" font-size="10.1" fill="#e2e8f0">Even with the exact 43K universal core frozen,</text>',
        f'  <text x="{p3_x+28}" y="{p3_y+353}" font-family="Inter, sans-serif" font-size="10.1" fill="#e2e8f0">pure 1-bit outcome loss stalls at 41.7–51.0%.</text>',
        f'  <text x="{p3_x+28}" y="{p3_y+369}" font-family="Inter, sans-serif" font-size="10.1" fill="#6ee7b7">L≤3 socket grounding unlocks 95.8% ZS L=4..8,</text>',
        f'  <text x="{p3_x+28}" y="{p3_y+385}" font-family="Inter, sans-serif" font-size="10.1" fill="#6ee7b7">0.0 base mut, 0 reload mism &amp; 5e-6b KL!</text>',
        f'  <text x="{p3_x+16}" y="{p3_y+p3_h-12}" font-family="Inter, sans-serif" font-size="9.8" fill="#94a3b8">Proves semantic executability reading — not duplicate-name counting</text>',
    ])

    svg.append(f'  <text x="28" y="{H-16}" font-family="JetBrains Mono, Consolas, monospace" font-size="10.5" fill="#64748b">CORTEX v49.0.0 · Receipt: data/v49_wild_branch_and_weak_sup_7b.json (SHA {sha}) · Runtime: {doc["elapsed_seconds"]}s on Radeon 8060S</text>')
    svg.append("</svg>")
    OUT_SVG.write_text("\n".join(svg) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {OUT_SVG} ({OUT_SVG.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
