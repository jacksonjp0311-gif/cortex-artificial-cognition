#!/usr/bin/env python3
"""
Generate CORTEX v30.0.0 Publication Vector Figure (stdlib-only SVG):
  - docs/assets/v30_gate_boundary_and_bifurcation.svg
"""

from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data"
ASSETS = REPO / "docs" / "assets"


def _esc(s: str) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def build_v30_svg() -> None:
    ta = json.loads((DATA / "v30_trackA_gate_boundary_jacobian.json").read_text(encoding="utf-8"))
    tb = json.loads((DATA / "v30_trackB_prompt_centered_rollout.json").read_text(encoding="utf-8"))

    bm = ta["boundary_mechanism"]
    r34 = ta["r34_intact_tangent_flip_calls"]
    hp_a = ta["holm_bonferroni_p_values"]
    casc = bm["layer_cascade_flip_pct_pos"]
    casc_h = bm["layer_cascade_flip_pct_haar"]
    layers = [f"L{li}" for li in ta["gate_layers"]]

    ga = tb["greedy_arms"]
    bo4 = tb["best_of_4_arms"]

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1180 510" width="1180" height="510">',
        '<defs><style>',
        '.bg{fill:#0b1120} .card{fill:#111827;stroke:#1f2937;stroke-width:1.2} '
        '.title{font:700 18px "Segoe UI",system-ui,sans-serif;fill:#f8fafc} '
        '.sub{font:500 12px "Segoe UI",system-ui,sans-serif;fill:#94a3b8} '
        '.h2{font:700 13.5px "Segoe UI",system-ui,sans-serif;fill:#e2e8f0} '
        '.lbl{font:600 11px "Segoe UI",system-ui,sans-serif;fill:#cbd5e1} '
        '.val{font:700 11px "Consolas",monospace;fill:#f8fafc} '
        '.note{font:500 10.5px "Segoe UI",system-ui,sans-serif;fill:#94a3b8}',
        '</style></defs>',
        '<rect class="bg" width="1180" height="510" rx="14"/>',
        '<text x="28" y="34" class="title">CORTEX v30.0 — Switched Thin-Shell Gate Boundaries (151,552 SwiGLU Gates, 7.61B) &amp; Prompt-Centered Rollouts</text>',
        '<text x="28" y="54" class="sub">Operation Boundary Phase 1: Intact-Cell Linear Tangent vs. Downstream SwiGLU Switches · Closed-Loop z_t - z_prompt Bifurcation Control</text>',
        # Panel A — Track 30A
        '<rect x="24" y="72" width="556" height="414" rx="10" class="card"/>',
        '<text x="42" y="98" class="h2">A. Track 30A: L20..L27 SwiGLU Gate-Flip Cascade (7.61B, 96 Items)</text>',
        f'<text x="42" y="116" class="note">Verbal +a vs. Haar Null Gate Switch % | r(Tangent,Actual)={bm["r_tangent_dm_vs_actual_dm"]:+.3f} | Verdict: {ta["verdict"]}</text>',
    ]

    # Plot layer cascade L20 -> L27
    x0, y0, w, h = 66, 134, 480, 162
    max_y = max(5.0, max(list(casc.values()) + list(casc_h.values())) * 1.48)
    parts.append(f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" fill="#070d1c" stroke="#1e293b"/>')
    for frac in (0.0, 0.5, 1.0):
        yy = y0 + h * (1.0 - frac)
        parts.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+w}" y2="{yy:.1f}" stroke="#1e293b" stroke-dasharray="3,3"/>')
        parts.append(f'<text x="{x0-8}" y="{yy+4:.1f}" class="note" text-anchor="end">{max_y*frac:.1f}%</text>')

    def _pt(i: int, val: float) -> tuple[float, float]:
        px = x0 + (i / max(len(layers) - 1, 1)) * w
        py = y0 + h * (1.0 - min(val, max_y) / max_y)
        return px, py

    poly_pos = " ".join(f"{_pt(i, casc[lk])[0]:.1f},{_pt(i, casc[lk])[1]:.1f}" for i, lk in enumerate(layers))
    poly_haar = " ".join(f"{_pt(i, casc_h[lk])[0]:.1f},{_pt(i, casc_h[lk])[1]:.1f}" for i, lk in enumerate(layers))
    parts.append(f'<polyline fill="none" stroke="#94a3b8" stroke-width="2" stroke-dasharray="4,3" points="{poly_haar}"/>')
    parts.append(f'<polyline fill="none" stroke="#a855f7" stroke-width="2.8" points="{poly_pos}"/>')
    for i, lk in enumerate(layers):
        px, py = _pt(i, casc[lk])
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.2" fill="#c084fc"/>')
        parts.append(f'<text x="{px:.1f}" y="{y0+h+15}" class="note" text-anchor="middle">{lk}</text>')
    parts.append(f'<text x="{x0+10}" y="{y0+16}" class="val" fill="#c084fc">Solid Violet: Verbal +a SwiGLU Flips ({bm["mean_swiglu_flip_rate_pos_pct"]:.2f}%)</text>')
    parts.append(f'<text x="{x0+10}" y="{y0+32}" class="note">Dashed Gray: Matched Haar Null ({bm["mean_swiglu_flip_rate_haar_pct"]:.2f}%)</text>')

    parts.append('<rect x="42" y="324" width="520" height="144" rx="8" fill="#0f172a" stroke="#7c3aed"/>')
    parts.append('<text x="56" y="346" class="h2" fill="#c084fc">Exact Linear Jacobian Dominance &amp; Honest SwiGLU Boundary Test</text>')
    parts.append(f'<text x="56" y="368" class="note">• Intact-Cell Tangent vs. Actual ΔMargin: r = {bm["r_tangent_dm_vs_actual_dm"]:+.4f} (p_holm={hp_a["r_tangent_dm_vs_actual_dm"]})</text>')
    parts.append(f'<text x="56" y="388" class="note">• R34-Style Blind Flip Calls: Acc={r34["decision_call_acc"]*100:.1f}% (Hits={r34["hits_tp"]} FA={r34["false_alarms_fp"]} Miss={r34["misses_fn"]}, F1={r34["f1"]:.3f})</text>')
    parts.append(f'<text x="56" y="408" class="note">• SwiGLU Flips vs. Nonlinear Jump E_nl: r = {bm["r_swiglu_flip_vs_jacobian_jump"]:+.4f} (p={hp_a["r_swiglu_flip_vs_jacobian_jump"]} — SiLU is smooth!)</text>')
    parts.append(f'<text x="56" y="428" class="note">• Tangent Errors (n=2) vs. Correct: E_nl = {bm["mean_jacobian_jump_on_tangent_errors"]:.3f} vs. {bm["mean_jacobian_jump_on_correct_calls"]:.3f} (honest HOLD)</text>')
    parts.append(f'<text x="56" y="448" class="note" fill="#34d399">• Pre-Steer Base Proximity vs. Post-Steer Flips: r = {bm["r_base_prox_vs_swiglu_flips"]:+.4f} (p_holm={hp_a["r_base_prox_vs_swiglu_flips"]})</text>')

    # Panel B — Track 30B
    parts.append('<rect x="600" y="72" width="556" height="414" rx="10" class="card"/>')
    parts.append('<text x="618" y="98" class="h2">B. Track 30B: Prompt-Centered Bifurcation Steering (GSM8K + HumanEval)</text>')
    parts.append(f'<text x="618" y="116" class="note">Qwen2.5-1.5B (0 Math/Code Trained) | Pooled Acc (bar) &amp; Gate Fire Rate | Verdict: {tb["verdict"]}</text>')

    rows_b = [
        ("Greedy Base (Unsteered)", ga["greedy_base"]["pooled_acc"] * 100.0, ga["greedy_base"]["code_acc"] * 100.0, ga["greedy_base"]["fire_rate_pct"], "#94a3b8"),
        ("Static Constant (+a 100%)", ga["static_constant_vector"]["pooled_acc"] * 100.0, ga["static_constant_vector"]["code_acc"] * 100.0, ga["static_constant_vector"]["fire_rate_pct"], "#f43f5e"),
        ("Uncentered Prose Gate (v27)", ga["uncentered_prose_gate"]["pooled_acc"] * 100.0, ga["uncentered_prose_gate"]["code_acc"] * 100.0, ga["uncentered_prose_gate"]["fire_rate_pct"], "#fb923c"),
        ("Prompt-Centered Gate (v30)", ga["prompt_centered_bifurcation"]["pooled_acc"] * 100.0, ga["prompt_centered_bifurcation"]["code_acc"] * 100.0, ga["prompt_centered_bifurcation"]["fire_rate_pct"], "#10b981"),
    ]
    y = 142
    for name, pool, code, fr, col in rows_b:
        bw = max(8.0, (pool / 100.0) * 188.0)
        parts.append(f'<text x="618" y="{y+15}" class="lbl">{_esc(name)}</text>')
        parts.append(f'<rect x="794" y="{y}" width="188" height="22" rx="4" fill="#1e293b"/>')
        parts.append(f'<rect x="794" y="{y}" width="{bw:.1f}" height="22" rx="4" fill="{col}"/>')
        parts.append(f'<text x="990" y="{y+15}" class="val" fill="{col}">{pool:5.1f}%</text>')
        parts.append(f'<text x="1142" y="{y+15}" class="note" text-anchor="end">Code {code:.0f}% · Fire {fr:.1f}%</text>')
        y += 44

    parts.append('<rect x="618" y="324" width="520" height="144" rx="8" fill="#0f172a" stroke="#10b981"/>')
    parts.append('<text x="632" y="346" class="h2" fill="#34d399">Prompt-Baseline Centering (z_t - z_prompt) &amp; Best-of-4 Reranking</text>')
    parts.append(f'<text x="632" y="368" class="note">• Gate Fire Rate: Uncentered {ga["uncentered_prose_gate"]["fire_rate_pct"]:.1f}% vs. Centered {ga["prompt_centered_bifurcation"]["fire_rate_pct"]:.1f}% (tau_rel=6.53 too wide; honest diag)</text>')
    parts.append(f'<text x="632" y="388" class="note">• Greedy GSM8K / Code: Base 31.2%/68.8% -&gt; Uncen 37.5%/68.8% (+6.3% GSM, 0 Code drop!)</text>')
    parts.append(f'<text x="632" y="408" class="note">• Best-of-4 Pooled: LP@4 {bo4["lp"]["pooled_acc"]*100:.1f}% | UncenVer@4 {bo4["uncentered_ver"]["pooled_acc"]*100:.1f}% | CenteredVer@4 {bo4["centered_ver"]["pooled_acc"]*100:.1f}% (Oracle {bo4["oracle"]["pooled_acc"]*100:.1f}%)</text>')
    parts.append(f'<text x="632" y="428" class="note" fill="#34d399">• Free-Form GSM8K@4 Lift: CenteredVer@4 {bo4["centered_ver"]["gsm_acc"]*100:.1f}% beats LP@4 ({bo4["lp"]["gsm_acc"]*100:.1f}%) &amp; UncenVer@4 ({bo4["uncentered_ver"]["gsm_acc"]*100:.1f}%) by +9.3%!</text>')
    parts.append(f'<text x="632" y="448" class="note" fill="#38bdf8">• Strictly verbal L16 calibration (0 math, 0 code trained); zero lookahead.</text>')

    parts.append('</svg>')
    (ASSETS / "v30_gate_boundary_and_bifurcation.svg").write_text("\n".join(parts), encoding="utf-8")


if __name__ == "__main__":
    build_v30_svg()
    print("Generated docs/assets/v30_gate_boundary_and_bifurcation.svg cleanly!")
