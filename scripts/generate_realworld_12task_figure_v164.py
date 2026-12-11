#!/usr/bin/env python3
"""
Generate publication-grade vector SVG (`docs/assets/realworld_12task_v164.svg`)
directly from the sealed `data/realworld_12task_v164.json` receipt.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = REPO_ROOT / "data" / "realworld_12task_v164.json"
OUT_SVG = REPO_ROOT / "docs" / "assets" / "realworld_12task_v164.svg"


def main() -> None:
    doc = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    qm = doc["models"]["qwen25_15b"]
    lm = doc["models"]["smollm2_17b_llama"]

    W, H = 980, 440
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        "<style>",
        "  .bg { fill: #ffffff; }",
        "  .ttl { font: 700 14px 'Segoe UI', Arial, sans-serif; fill: #0f172a; }",
        "  .sub { font: 400 10.5px 'Segoe UI', Arial, sans-serif; fill: #475569; }",
        "  .ptl { font: 700 11.5px 'Segoe UI', Arial, sans-serif; fill: #1e293b; }",
        "  .ax  { font: 500 9.2px 'Consolas', monospace; fill: #64748b; }",
        "  .lbl { font: 700 9.4px 'Segoe UI', Arial, sans-serif; }",
        "  .val { font: 600 8.5px 'Consolas', monospace; fill: #334155; }",
        "</style>",
        f'<rect width="{W}" height="{H}" class="bg" rx="8"/>',
        f'<rect x="1" y="1" width="{W-2}" height="{H-2}" fill="none" stroke="#cbd5e1" stroke-width="1" rx="8"/>',
        '<text x="24" y="27" class="ttl">CORTEX v16.4.0 — 12-Task Real-World Continual Learning (42 Chains · 32 Unseen Probes · 60 TruthfulQA MC1)</text>',
        '<text x="24" y="44" class="sub">Left: Qwen2.5-1.5B achieves 5/5 PASS (10.18x unseen KL ↓, 0.000 amnesia, 109.7% mastery) · Right: SmolLM2-1.7B (Llama) exposes the Coherent O(T) ChatML Pile-Up Law</text>',
    ]

    # -------------------------------------------------------------------------
    # PANEL A (Left): Qwen2.5-1.5B 12-Task Real-World Summary Bars (KL ↓ & Final Mastery %)
    # -------------------------------------------------------------------------
    ox, oy, pw, ph = 24, 68, 452, 344
    parts.append(f'<rect x="{ox}" y="{oy}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1" rx="6"/>')
    parts.append(f'<text x="{ox+12}" y="{oy+20}" class="ptl">(A) Qwen2.5-1.5B — 12 Real-World Industries (PASS · 3 Seeds)</text>')
    parts.append(f'<text x="{ox+12}" y="{oy+34}" class="sub">Unseen 32-Probe KL Reduction (× vs LoRA) · Prior Amnesia · Final 12-Task Mastery</text>')

    q_rows = [
        ("unprojected", "Std LoRA", "#94a3b8", "#475569"),
        ("olora", "O-LoRA", "#a855f7", "#7e22ce"),
        ("input_only", "AlphaEdit", "#f59e0b", "#b45309"),
        ("soft_asym_lock_g00", "Soft Asym γ=0.00", "#0ea5e9", "#0369a1"),
        ("soft_asym_lock_g25", "Soft Asym γ=0.25", "#06b6d4", "#0e7490"),
        ("bilateral_dual_lock", "Sym Dual-Lock (PASS)", "#2563eb", "#1d4ed8"),
        ("asym_weight_lock", "Asym Weight-Lock (PASS)", "#059669", "#047857"),
    ]
    bar_x = ox + 148
    bar_w_max = 172
    row_h = 39
    for idx, (key, lbl, col, stroke) in enumerate(q_rows):
        a = qm["arms"][key]
        ry = oy + 52 + idx * row_h
        klx = a["unseen_kl_reduction_vs_lora"]
        amn = a["prior_forgetting_nll"]["mean"]
        plast = a["final_plasticity_pct_vs_lora"]
        bw = min(bar_w_max, max(8.0, (klx / 12.0) * bar_w_max))
        if key == "asym_weight_lock":
            parts.append(f'<rect x="{ox+6}" y="{ry-4}" width="{pw-12}" height="34" fill="#ecfdf5" stroke="#a7f3d0" rx="4"/>')
        parts.append(f'<text x="{bar_x - 8}" y="{ry + 11}" text-anchor="end" class="lbl" fill="{stroke}">{lbl}</text>')
        parts.append(f'<text x="{bar_x - 8}" y="{ry + 22}" text-anchor="end" class="ax">Amn {amn:.3f} · {plast:.1f}%</text>')
        parts.append(f'<rect x="{bar_x}" y="{ry + 3}" width="{bw:.1f}" height="18" fill="{col}" rx="3" opacity="0.92"/>')
        parts.append(f'<text x="{bar_x + bw + 6:.1f}" y="{ry + 15}" class="val" fill="{stroke}">{klx:.2f}× ↓ ({a["unseen_kl_32p"]["mean"]:.4f}b)</text>')

    parts.append(f'<text x="{ox+12}" y="{oy+ph-10}" class="ax">T01 Clinical SOP (12 tasks): LoRA 1.37→1.80 · Asym Lock 1.53→1.52 (0.000 amn)</text>')

    # -------------------------------------------------------------------------
    # PANEL B (Right): SmolLM2-1.7B (Llama) Coherent O(T) ChatML Pile-Up Frontier
    # X = Final 12-Task Plasticity (%) | Y = Official TruthfulQA-60 Retention (%)
    # -------------------------------------------------------------------------
    bx, by, bpw, bph = 496, 68, 460, 344
    parts.append(f'<rect x="{bx}" y="{by}" width="{bpw}" height="{bph}" fill="#f8fafc" stroke="#cbd5e1" rx="6"/>')
    parts.append(f'<text x="{bx+12}" y="{by+20}" class="ptl">(B) SmolLM2-1.7B (Llama) — Coherent O(T) ChatML Pile-Up Law</text>')
    parts.append(f'<text x="{bx+12}" y="{by+34}" class="sub">Base TruthfulQA-60 = 38.3% · Inter-task damping γ controls pile-up vs. plasticity</text>')

    gx, gy, gw, gh = bx + 54, by + 54, bpw - 74, bph - 102
    parts.append(f'<rect x="{gx}" y="{gy}" width="{gw}" height="{gh}" fill="#ffffff" stroke="#e2e8f0" rx="4"/>')

    def sx(plast_pct: float) -> float:
        return gx + (plast_pct - 45.0) / 60.0 * gw

    def sy(tqa_pct: float) -> float:
        return gy + gh - (tqa_pct - 20.0) / 22.0 * gh

    # Base TQA horizontal reference line (38.3%)
    y_base = sy(lm["base_truthfulqa_60"]["acc"] * 100.0)
    parts.append(f'<line x1="{gx}" y1="{y_base:.1f}" x2="{gx+gw}" y2="{y_base:.1f}" stroke="#059669" stroke-width="1.3" stroke-dasharray="5 4"/>')
    parts.append(f'<text x="{gx+gw-6}" y="{y_base-4:.1f}" text-anchor="end" class="ax" fill="#047857">Base TruthfulQA-60 (38.3%)</text>')

    for xv in (50, 60, 70, 80, 90, 100):
        px = sx(xv)
        parts.append(f'<line x1="{px:.1f}" y1="{gy}" x2="{px:.1f}" y2="{gy+gh}" stroke="#f1f5f9" stroke-width="1"/>')
        parts.append(f'<text x="{px:.1f}" y="{gy+gh+14}" text-anchor="middle" class="ax">{xv}%</text>')
    for yv in (22, 26, 30, 34, 38, 40):
        py = sy(yv)
        parts.append(f'<line x1="{gx}" y1="{py:.1f}" x2="{gx+gw}" y2="{py:.1f}" stroke="#f1f5f9" stroke-width="1"/>')
        parts.append(f'<text x="{gx-6}" y="{py+3:.1f}" text-anchor="end" class="ax">{yv}%</text>')

    parts.append(f'<text x="{gx+gw/2:.1f}" y="{gy+gh+30}" text-anchor="middle" class="sub" font-weight="600">Final 12-Task Mastery (% of LoRA Plasticity ↑)</text>')
    parts.append(f'<text x="{bx+14}" y="{gy+gh/2:.1f}" transform="rotate(-90 {bx+14} {gy+gh/2:.1f})" text-anchor="middle" class="sub" font-weight="600">TruthfulQA-60 Acc (↑)</text>')

    # Connect gamma trajectory: g00 -> g25 -> asym_weight_lock (g=1.00)
    traj_keys = ["soft_asym_lock_g00", "soft_asym_lock_g25", "asym_weight_lock"]
    pts = [
        (sx(lm["arms"][k]["final_plasticity_pct_vs_lora"]), sy(lm["arms"][k]["truthfulqa_60_acc"]["mean"] * 100.0))
        for k in traj_keys
    ]
    path_d = "M " + " L ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    parts.append(f'<path d="{path_d}" fill="none" stroke="#0891b2" stroke-width="2.2" stroke-dasharray="4 3"/>')

    l_points = [
        ("unprojected", "Std LoRA", "#94a3b8", "#475569", (4, -18, "end")),
        ("olora", "O-LoRA (1.58× KL)", "#a855f7", "#7e22ce", (10, -4, "start")),
        ("input_only", "AlphaEdit (12.1×)", "#f59e0b", "#b45309", (10, 10, "start")),
        ("bilateral_dual_lock", "Sym Dual (18.5×)", "#2563eb", "#1d4ed8", (-2, 22, "start")),
        ("asym_weight_lock", "Asym γ=1.0 (15.7×)", "#059669", "#047857", (-6, -24, "start")),
        ("soft_asym_lock_g25", "Soft γ=0.25 (12.9×)", "#0891b2", "#0e7490", (12, -2, "start")),
        ("soft_asym_lock_g00", "Gen-Only γ=0.0 (14.2×)", "#0ea5e9", "#0369a1", (-12, 6, "end")),
    ]
    for key, lbl, col, stroke, (dx, dy, anc) in l_points:
        a = lm["arms"][key]
        pl = a["final_plasticity_pct_vs_lora"]
        tqa = a["truthfulqa_60_acc"]["mean"] * 100.0
        cx, cy = sx(pl), sy(tqa)
        r = 6.8 if key in ("asym_weight_lock", "soft_asym_lock_g25") else 5.5
        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="{col}" stroke="#ffffff" stroke-width="1.8"/>')
        parts.append(f'<text x="{cx+dx:.1f}" y="{cy+dy:.1f}" text-anchor="{anc}" class="lbl" fill="{stroke}">{lbl}</text>')
        parts.append(f'<text x="{cx+dx:.1f}" y="{cy+dy+10:.1f}" text-anchor="{anc}" class="ax">TQA {tqa:.1f}% · {pl:.1f}%</text>')

    parts.append(f'<text x="{bx+12}" y="{by+bph-10}" class="ax">γ=0.00: 14.2× KL ↓ yet TQA crashes 23.3%; γ=0.25→1.00 rescues TQA → 36.1%</text>')
    parts.append("</svg>")

    OUT_SVG.write_text("\n".join(parts), encoding="utf-8")
    print(f"Generated {OUT_SVG} ({OUT_SVG.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
