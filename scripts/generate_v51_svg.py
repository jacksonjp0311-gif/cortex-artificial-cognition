#!/usr/bin/env python3
"""
Generate publication-grade 3-panel SVG chart for CORTEX v51.0:
  Panel 1: Track 51A — Live Autoregressive `model.generate(24 tok)` Bus + 16/16 Bit-Identical Chat
  Panel 2: Track 51B — Tri-Architecture 100%/100%/100% Frozen 43K Z_8 Universal Neural PCIe Sweep
  Panel 3: Track 51C — Interleaved Mixed-Context Frontier (Honest Boundary -> Clause-Level Law!)
Output: `docs/assets/v51_live_gen_and_z8_pcie.svg`
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
R50C = ROOT / "data" / "v50_trackC_z8_ledger_4organ_bus_7b.json"
R51A = ROOT / "data" / "v51_trackA_live_generate_bus_7b.json"
R51B = ROOT / "data" / "v51_trackB_z8_cross_arch_transplant.json"
R51C = ROOT / "data" / "v51_trackC_dual_organ_joint_prompt_7b.json"
OUT_SVG = ROOT / "docs" / "assets" / "v51_live_gen_and_z8_pcie.svg"


def _bar(x: float, y: float, w_max: float, pct: float, color: str, label: str, sub: str, val_txt: str) -> list[str]:
    bw = max(3.0, w_max * min(max(pct, 0.0), 100.0) / 100.0)
    return [
        f'  <text x="{x}" y="{y+11}" font-family="Inter, Segoe UI, sans-serif" font-size="10.8" font-weight="700" fill="#e2e8f0">{label}</text>',
        f'  <text x="{x+w_max}" y="{y+11}" text-anchor="end" font-family="JetBrains Mono, Consolas, monospace" font-size="10.8" font-weight="800" fill="{color}">{val_txt}</text>',
        f'  <rect x="{x}" y="{y+16}" width="{w_max}" height="10" rx="5" fill="#1e293b"/>',
        f'  <rect x="{x}" y="{y+16}" width="{bw:.1f}" height="10" rx="5" fill="{color}"/>',
        f'  <text x="{x}" y="{y+36}" font-family="Inter, Segoe UI, sans-serif" font-size="9.2" fill="#94a3b8">{sub}</text>',
    ]


def main() -> int:
    d50c = json.loads(R50C.read_text(encoding="utf-8"))
    da = json.loads(R51A.read_text(encoding="utf-8"))
    db = json.loads(R51B.read_text(encoding="utf-8"))
    dc = json.loads(R51C.read_text(encoding="utf-8"))

    pa = da["panels"]
    sm = db["recipients"]["smollm2_1_7b"]
    ol = db["recipients"]["olmo2_1b"]
    q_z8 = d50c["panels"]["test_z8_zs_L4_6_8"]

    W, H = 1280, 580
    p1_x, p1_y, p1_w, p1_h = 26, 90, 404, 442
    p2_x, p2_y, p2_w, p2_h = 444, 90, 412, 442
    p3_x, p3_y, p3_w, p3_h = 870, 90, 384, 442

    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="CORTEX v51.0 Live Multi-Token Generation and Tri-Architecture Z_8 Universal Neural PCIe">',
        "  <defs>",
        '    <linearGradient id="bg51" x1="0%" y1="0%" x2="100%" y2="100%">',
        '      <stop offset="0%" stop-color="#070b14"/>',
        '      <stop offset="100%" stop-color="#111827"/>',
        "    </linearGradient>",
        "  </defs>",
        f'  <rect width="{W}" height="{H}" rx="16" fill="url(#bg51)" stroke="#1e293b" stroke-width="2"/>',
        '  <rect x="0" y="0" width="1280" height="74" rx="16" fill="#0f172a"/>',
        '  <rect x="0" y="58" width="1280" height="16" fill="#0f172a"/>',
        '  <text x="26" y="33" font-family="Inter, Segoe UI, system-ui, sans-serif" font-size="18.2" font-weight="800" fill="#f8fafc">CORTEX v51.0 — Live Multi-Token Generation &amp; Tri-Arch Z_8 Neural PCIe</text>',
        f'  <text x="26" y="55" font-family="Inter, Segoe UI, system-ui, sans-serif" font-size="11.3" fill="#94a3b8">Real model.generate(24 tok) · 0.0 Core &amp; Host Mutation · 16/16 Bit-Identical Chat · SHA 51A:{da["sha256"][:8]} 51B:{db["sha256"][:8]} 51C:{dc["sha256"][:8]}</text>',
        '  <rect x="966" y="18" width="288" height="36" rx="10" fill="#064e3b" stroke="#10b981" stroke-width="1.3"/>',
        '  <text x="1110" y="40" text-anchor="middle" font-family="JetBrains Mono, Consolas, monospace" font-size="11.4" font-weight="800" fill="#a7f3d0">TRI-ARCH Z8: 100 / 100 / 100%</text>',
    ]

    # PANEL 1: Live Autoregressive model.generate()
    svg.extend([
        f'  <rect x="{p1_x}" y="{p1_y}" width="{p1_w}" height="{p1_h}" rx="12" fill="#0f172a" stroke="#38bdf8" stroke-width="1.3"/>',
        f'  <text x="{p1_x+16}" y="{p1_y+26}" font-family="Inter, sans-serif" font-size="13.2" font-weight="800" fill="#38bdf8">1. Live model.generate() Bus (51A)</text>',
        f'  <text x="{p1_x+16}" y="{p1_y+43}" font-family="Inter, sans-serif" font-size="10.2" fill="#94a3b8">24-Token Autoregressive Decode · Prefill Hook · 0 Router</text>',
    ])
    wc = pa["wild_code_L4_6_8_generate"]
    zl = pa["z8_ledger_L4_6_8_generate"]
    ah = pa["active_halt_trap_refusal"]
    ch = pa["general_chat_multitoken_preservation"]
    rows_p1 = [
        ("Wild Code Base Generate", wc["base_em"] * 100, "#64748b", "Unsteered frozen Qwen2.5-7B on L=4,6,8", f'{wc["base_em"]*100:.1f}%'),
        ("Wild Code Live Organ Bus", wc["live_bus_em"] * 100, "#10b981", f'+{wc["paired_vs_base"]["delta_pp"]:.1f}pp (24 fix/1 brk, p=1.5e-6)', f'{wc["live_bus_em"]*100:.1f}%'),
        ("Z_8 Ledger Base Generate", zl["base_em"] * 100, "#64748b", "8-way modular ledger (12.5% chance)", f'{zl["base_em"]*100:.1f}%'),
        ("Z_8 Ledger Live Organ Bus", zl["live_bus_em"] * 100, "#34d399", f'+{zl["paired_vs_base"]["delta_pp"]:.1f}pp (33 fix/0 brk, p=2.3e-10)', f'{zl["live_bus_em"]*100:.1f}%'),
        ("Active [CORTEX HALT] Refusal", ah["live_bus_refusal_rate"] * 100, "#a78bfa", f'Base hallucinated 100% (48/48) · Cycle 100%', f'{ah["live_bus_refusal_rate"]*100:.1f}%'),
        ("General Chat Bit-Identical", ch["bit_identical_greedy_rate"] * 100, "#22d3ee", f'{ch["exact_matches"]}/{ch["n"]} char-for-char identical 24-tok replies', f'{ch["bit_identical_greedy_rate"]*100:.1f}%'),
    ]
    cy = p1_y + 62
    for lbl, val, col, sub, vtxt in rows_p1:
        svg.extend(_bar(p1_x + 16, cy, p1_w - 32, val, col, lbl, sub, vtxt))
        cy += 52
    svg.extend([
        f'  <rect x="{p1_x+14}" y="{p1_y+378}" width="{p1_w-28}" height="50" rx="8" fill="#0b2239" stroke="#38bdf8"/>',
        f'  <text x="{p1_x+24}" y="{p1_y+398}" font-family="JetBrains Mono, Consolas, monospace" font-size="9.4" font-weight="700" fill="#bae6fd">Bus: &quot;2 — The mod-8 balance of account photon is 2.&quot;</text>',
        f'  <text x="{p1_x+24}" y="{p1_y+416}" font-family="Inter, sans-serif" font-size="9.5" fill="#cbd5e1">Prefill-only injection preserves fluent multi-token language</text>',
    ])

    # PANEL 2: Tri-Arch Z_8 Universal Neural PCIe
    svg.extend([
        f'  <rect x="{p2_x}" y="{p2_y}" width="{p2_w}" height="{p2_h}" rx="12" fill="#0f172a" stroke="#10b981" stroke-width="1.4"/>',
        f'  <text x="{p2_x+16}" y="{p2_y+26}" font-family="Inter, sans-serif" font-size="13.2" font-weight="800" fill="#34d399">2. Tri-Arch Z_8 Universal Neural PCIe (51B)</text>',
        f'  <text x="{p2_x+16}" y="{p2_y+43}" font-family="Inter, sans-serif" font-size="10.2" fill="#94a3b8">ONE 100%-Frozen 43,031p Core (0.0 Mutation) -&gt; 3 Families</text>',
    ])
    sm_zs = sm["panels"]["test_z8_zs_L4_6_8"]
    ol_zs = ol["panels"]["test_z8_zs_L4_6_8"]
    rows_p2 = [
        ("Qwen2.5-7B Base / Adapter", q_z8["adapter"]["accuracy"] * 100, "#64748b", f'Base {q_z8["base"]["accuracy"]*100:.1f}% · Adapter {q_z8["adapter"]["accuracy"]*100:.1f}% (chance 12.5%)', f'{q_z8["adapter"]["accuracy"]*100:.1f}%'),
        ("Qwen2.5-7B Donor Z_8 Core", q_z8["z8_organ"]["accuracy"] * 100, "#10b981", f'L4=100% L6=100% L8=100% · p=4.1e-25 · KL=1e-6b', f'{q_z8["z8_organ"]["accuracy"]*100:.1f}%'),
        ("SmolLM2-1.7B Base (Llama)", sm_zs["base"]["accuracy"] * 100, "#64748b", f'd=2048, 24L · Adapter {sm_zs["adapter"]["accuracy"]*100:.1f}%', f'{sm_zs["base"]["accuracy"]*100:.1f}%'),
        ("SmolLM2-1.7B Transplant", sm_zs["transplant"]["accuracy"] * 100, "#34d399", f'Unseen20=100% · Causal+4=100% · p=8.3e-25 · KL=0.0b', f'{sm_zs["transplant"]["accuracy"]*100:.1f}%'),
        ("OLMo-2-1B Base (Post-Norm)", ol_zs["base"]["accuracy"] * 100, "#64748b", f'd=2048, 16L · Adapter {ol_zs["adapter"]["accuracy"]*100:.1f}%', f'{ol_zs["base"]["accuracy"]*100:.1f}%'),
        ("OLMo-2-1B Transplant", ol_zs["transplant"]["accuracy"] * 100, "#22d3ee", f'Unseen20=100% · Causal+4=100% · p=5.2e-26 · KL=1.6e-5b', f'{ol_zs["transplant"]["accuracy"]*100:.1f}%'),
    ]
    cy = p2_y + 62
    for lbl, val, col, sub, vtxt in rows_p2:
        svg.extend(_bar(p2_x + 16, cy, p2_w - 32, val, col, lbl, sub, vtxt))
        cy += 52
    svg.extend([
        f'  <rect x="{p2_x+14}" y="{p2_y+378}" width="{p2_w-28}" height="50" rx="8" fill="#062c22" stroke="#10b981"/>',
        f'  <text x="{p2_x+24}" y="{p2_y+398}" font-family="Inter, sans-serif" font-size="10.2" font-weight="700" fill="#a7f3d0">1B OLMo-2 + 2.2MB Z_8 Core (100%) beats raw 7B (6.2%)</text>',
        f'  <text x="{p2_x+24}" y="{p2_y+416}" font-family="Inter, sans-serif" font-size="9.5" fill="#d1fae5">Universal Neural PCIe now verified on Z_2, D_4 &amp; Z_8 groups!</text>',
    ])

    # PANEL 3: Honest Interleaved Frontier (51C)
    svg.extend([
        f'  <rect x="{p3_x}" y="{p3_y}" width="{p3_w}" height="{p3_h}" rx="12" fill="#0f172a" stroke="#f59e0b" stroke-width="1.2"/>',
        f'  <text x="{p3_x+16}" y="{p3_y+26}" font-family="Inter, sans-serif" font-size="13.2" font-weight="800" fill="#fbbf24">3. Interleaved Context Frontier (51C)</text>',
        f'  <text x="{p3_x+16}" y="{p3_y+43}" font-family="Inter, sans-serif" font-size="10.2" fill="#94a3b8">HONEST HOLD: D_4 + Z_8 Mixed Inside ONE Document</text>',
    ])
    bs = dc["base_scores"]
    ls = dc["live_bus_scores"]
    gm = dc["interleaved_gate_matrix"]
    rows_p3 = [
        ("Separate Bus (v50C): D_4", 95.83, "#10b981", "Zero interference across separate prompts (0.0pp)", "95.8%"),
        ("Separate Bus (v50C): Z_8", 100.0, "#34d399", "Zero interference across separate prompts (0.0pp)", "100.0%"),
        ("Interleaved (51C): D_4 Flag", ls["d4_flag_em"] * 100, "#38bdf8", f'Base {bs["d4_flag_em"]*100:.1f}% · D_4 gate stayed open ({gm["d4_gate_on_d4_query"]:.2f})', f'{ls["d4_flag_em"]*100:.1f}%'),
        ("Interleaved (51C): Z_8 Ledger*", ls["z8_ledger_em"] * 100, "#f43f5e", f'Dropped! Whole-prompt quiet cut gate 0.98 -&gt; {gm["z8_gate_on_z8_query"]:.2f}', f'{ls["z8_ledger_em"]*100:.1f}%*'),
        ("Interleaved Joint (Sign,Digit)", ls["joint_dual_em"] * 100, "#fb923c", f'Base {bs["joint_dual_em"]*100:.1f}% (chance 6.25%) · p=0.69 HOLD', f'{ls["joint_dual_em"]*100:.1f}%'),
        ("Next Law: Clause-Level Ignore", 100.0, "#a78bfa", "Ignore foreign clauses locally; never mute whole prompt!", "LAW"),
    ]
    cy = p3_y + 62
    for lbl, val, col, sub, vtxt in rows_p3:
        svg.extend(_bar(p3_x + 16, cy, p3_w - 32, val, col, lbl, sub, vtxt))
        cy += 52
    svg.extend([
        f'  <rect x="{p3_x+14}" y="{p3_y+378}" width="{p3_w-28}" height="50" rx="8" fill="#2c1d0a" stroke="#f59e0b"/>',
        f'  <text x="{p3_x+24}" y="{p3_y+398}" font-family="Inter, sans-serif" font-size="10.0" font-weight="700" fill="#fde68a">Architectural Discovery from Honest HOLD:</text>',
        f'  <text x="{p3_x+24}" y="{p3_y+416}" font-family="Inter, sans-serif" font-size="9.4" fill="#fef3c7">Mixed documents need clause-level IGNORE, not prompt gates</text>',
    ])

    svg.append('  <text x="26" y="560" font-family="Inter, Segoe UI, sans-serif" font-size="10.4" fill="#64748b">CORTEX v51.0.0 Sealed Receipts (AMD Radeon 8060S ROCm) · Zero base-LLM &amp; zero core mutation (SHA-256) · *Honest HOLD published verbatim.</text>')
    svg.append("</svg>")

    OUT_SVG.write_text("\n".join(svg) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {OUT_SVG} ({OUT_SVG.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
