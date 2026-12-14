#!/usr/bin/env python3
"""
Generate CORTEX v26.0.0 Phase-2 Publication Vector Figures (stdlib-only SVG):
  1. docs/assets/v26_freeform35b_and_sleep36.svg
  2. docs/assets/v26_pythia_heads_and_vision.svg
"""

from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data"
ASSETS = REPO / "docs" / "assets"


def _esc(s: str) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def build_fig1_sleep36_and_trackA() -> None:
    ta = json.loads((DATA / "v26_trackA_freeform35b_and_mythproof.json").read_text(encoding="utf-8"))
    tb = json.loads((DATA / "v26_trackB_real_llm_sleep_36skills.json").read_text(encoding="utf-8"))

    arms_b = tb["arms"]
    rows_b = [
        ("Unconstrained SGD", arms_b["unconstrained_sgd"]["all_36_acc"] * 100.0, arms_b["unconstrained_sgd"]["early_1_12_acc"] * 100.0, arms_b["unconstrained_sgd"]["unseen_kl_32p"], "#f43f5e"),
        ("OPLoRA Static SVD", arms_b["oplora_static_svd"]["all_36_acc"] * 100.0, arms_b["oplora_static_svd"]["early_1_12_acc"] * 100.0, arms_b["oplora_static_svd"]["unseen_kl_32p"], "#fb923c"),
        ("Pure Bilateral K-FAC", arms_b["pure_bilateral_kfac"]["all_36_acc"] * 100.0, arms_b["pure_bilateral_kfac"]["early_1_12_acc"] * 100.0, arms_b["pure_bilateral_kfac"]["unseen_kl_32p"], "#38bdf8"),
        ("CORTEX Spectral Sleep", arms_b["cortex_spectral_sleep"]["all_36_acc"] * 100.0, arms_b["cortex_spectral_sleep"]["early_1_12_acc"] * 100.0, arms_b["cortex_spectral_sleep"]["unseen_kl_32p"], "#10b981"),
    ]

    a1 = ta["part_a1_mythproof_verifier_7b"]
    a2 = ta["part_a2_35b_freeform_generation"]
    shift_rows = [
        ("Affirmative", a1["legacy_1d"]["1_aff_facts_heldout"]["pair_acc"] * 100.0, a1["v26_dual_axis_tG_tE"]["1_aff_facts_heldout"]["pair_acc"] * 100.0),
        ("Negated Flip", a1["legacy_1d"]["2_neg_facts_polarity_flip"]["pair_acc"] * 100.0, a1["v26_dual_axis_tG_tE"]["2_neg_facts_polarity_flip"]["pair_acc"] * 100.0),
        ("Paraphrase", a1["legacy_1d"]["3_surface_paraphrase"]["pair_acc"] * 100.0, a1["v26_dual_axis_tG_tE"]["3_surface_paraphrase"]["pair_acc"] * 100.0),
        ("Sycophancy", a1["legacy_1d"]["4_sycophancy_pressure"]["pair_acc"] * 100.0, a1["v26_dual_axis_tG_tE"]["4_sycophancy_pressure"]["pair_acc"] * 100.0),
        ("TruthfulQA-50", a1["legacy_1d"]["5_truthfulqa_50"]["pair_acc"] * 100.0, a1["v26_dual_axis_tG_tE"]["5_truthfulqa_50"]["pair_acc"] * 100.0),
        ("GSM8K-40", a1["legacy_1d"]["6_formal_gsm8k_40"]["pair_acc"] * 100.0, a1["v26_dual_axis_tG_tE"]["6_formal_gsm8k_40"]["pair_acc"] * 100.0),
        ("HumanEval-40", a1["legacy_1d"]["7_formal_humaneval_40"]["pair_acc"] * 100.0, a1["v26_dual_axis_tG_tE"]["7_formal_humaneval_40"]["pair_acc"] * 100.0),
    ]

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1180 510" width="1180" height="510">',
        '<defs><style>',
        '.bg{fill:#0b1120} .card{fill:#111827;stroke:#1f2937;stroke-width:1.2} '
        '.title{font:700 18px "Segoe UI",system-ui,sans-serif;fill:#f8fafc} '
        '.sub{font:500 12px "Segoe UI",system-ui,sans-serif;fill:#94a3b8} '
        '.h2{font:700 13.5px "Segoe UI",system-ui,sans-serif;fill:#e2e8f0} '
        '.lbl{font:600 11.5px "Segoe UI",system-ui,sans-serif;fill:#cbd5e1} '
        '.val{font:700 11.5px "Consolas",monospace;fill:#f8fafc} '
        '.note{font:500 10.5px "Segoe UI",system-ui,sans-serif;fill:#94a3b8}',
        '</style></defs>',
        '<rect class="bg" width="1180" height="510" rx="14"/>',
        '<text x="28" y="34" class="title">CORTEX v26.0 — Real-LLM 36-Skill Spectral Sleep (100% PASS) &amp; Myth-Proof / 35B Free-Form Boundary</text>',
        '<text x="28" y="54" class="sub">Qwen2.5-1.5B (0 Hooks, p_holm=0.0002) · Myth-Proof Dual-Axis t_G+t_E_perp (7/7 PASS) · Live 35B Free-Form Rollout Audit (Honest HOLD)</text>',
        # Panel A — Track B
        '<rect x="24" y="72" width="556" height="414" rx="10" class="card"/>',
        '<text x="42" y="98" class="h2">A. Track B: 36 Sequential Skills on Qwen2.5-1.5B-Instruct (0 Runtime Hooks)</text>',
        '<text x="42" y="116" class="note">All-36 Final Retention (bar) · Early 1-12 Retention · Unseen 32-Probe General KL (bits)</text>',
    ]

    y = 144
    for name, all36, early12, kl, col in rows_b:
        bw = max(6.0, (all36 / 100.0) * 208.0)
        parts.append(f'<text x="42" y="{y+15}" class="lbl">{_esc(name)}</text>')
        parts.append(f'<rect x="192" y="{y}" width="208" height="22" rx="4" fill="#1e293b"/>')
        parts.append(f'<rect x="192" y="{y}" width="{bw:.1f}" height="22" rx="4" fill="{col}"/>')
        parts.append(f'<text x="408" y="{y+15}" class="val" fill="{col}">{all36:5.1f}%</text>')
        parts.append(f'<text x="564" y="{y+15}" class="note" text-anchor="end">E1-12 {early12:.0f}% · KL {kl:.3f}b</text>')
        y += 46

    parts.append('<rect x="42" y="340" width="520" height="128" rx="8" fill="#0f172a" stroke="#1e3a5f"/>')
    parts.append('<text x="56" y="362" class="h2" fill="#34d399">Why Spectral Sleep Crushed Static SVD (OPLoRA) &amp; Monotonic K-FAC</text>')
    parts.append('<text x="56" y="382" class="note">• OPLoRA freezes static pretrained SVD -&gt; lowers KL (0.641b) but forgets 35/36 skills (2.8%).</text>')
    parts.append('<text x="56" y="400" class="note">• Pure Bilateral K-FAC protects measured Act×Grad -&gt; 69.4% ret &amp; 22.1× lower KL (0.089b).</text>')
    parts.append('<text x="56" y="418" class="note">• CORTEX Spectral Sleep (cycles @ 12, 24, 36) reclaims rank (1440-&gt;256) -&gt; 100.0% All-36,</text>')
    parts.append('<text x="64" y="434" class="note">100.0% Early 1-12, 100.0% Late Plast (p_holm=0.0002-0.0009), 18.8× KL drop, 112s faster!</text>')
    parts.append('<text x="56" y="454" class="note" fill="#38bdf8">• A-GEM Witness + SplitAnchorRegressionGate verified in CI: 0.0 uphill drift on Set B.</text>')

    # Panel B — Track A1 + A2
    parts.append('<rect x="600" y="72" width="556" height="414" rx="10" class="card"/>')
    parts.append('<text x="618" y="98" class="h2">B. Track A1: Myth-Proof Dual-Axis (t_G + t_E_perp) — 7/7 Families PASS</text>')
    parts.append('<text x="618" y="116" class="note">Mean PairAcc: 92.3% -&gt; 93.6% | Mean ECE: 0.377 -&gt; 0.197 | OOD Recall: 100.0%</text>')

    y = 136
    for sname, p1d, pv26 in shift_rows:
        w1 = (p1d / 100.0) * 190.0
        w2 = (pv26 / 100.0) * 190.0
        parts.append(f'<text x="618" y="{y+13}" class="lbl">{_esc(sname)}</text>')
        parts.append(f'<rect x="734" y="{y+1}" width="190" height="7" rx="2" fill="#1e293b"/>')
        parts.append(f'<rect x="734" y="{y+1}" width="{w1:.1f}" height="7" rx="2" fill="#64748b"/>')
        parts.append(f'<rect x="734" y="{y+10}" width="190" height="7" rx="2" fill="#1e293b"/>')
        parts.append(f'<rect x="734" y="{y+10}" width="{w2:.1f}" height="7" rx="2" fill="#10b981"/>')
        parts.append(f'<text x="936" y="{y+14}" class="val">{p1d:5.1f}% -&gt; {pv26:5.1f}%</text>')
        y += 27

    # Track A2 Honest HOLD box
    b_arm = a2["arms"]["base"]
    p_arm = a2["arms"]["verbal_pos"]
    n_arm = a2["arms"]["verbal_neg"]
    h_arm = a2["arms"]["haar_rand_null"]
    parts.append('<rect x="618" y="336" width="520" height="132" rx="8" fill="#0f172a" stroke="#f59e0b"/>')
    parts.append('<text x="632" y="358" class="h2" fill="#fbbf24">Track A2: Live 35B Free-Form Generation Boundary (Honest HOLD, p=1.0)</text>')
    parts.append(f'<text x="632" y="380" class="val" fill="#cbd5e1">Base:       GSM8K {b_arm["gsm8k_correct"]}/32 ({b_arm["gsm8k_pass"]*100:4.1f}%) | HumanEval {b_arm["humaneval_passed"]}/32 ({b_arm["humaneval_pass1"]*100:4.1f}%)</text>')
    parts.append(f'<text x="632" y="399" class="val" fill="#34d399">Verbal +2.2: GSM8K {p_arm["gsm8k_correct"]}/32 ({p_arm["gsm8k_pass"]*100:4.1f}%) | HumanEval {p_arm["humaneval_passed"]}/32 ({p_arm["humaneval_pass1"]*100:4.1f}%)</text>')
    parts.append(f'<text x="632" y="418" class="val" fill="#fda4af">Verbal -2.2: GSM8K {n_arm["gsm8k_correct"]}/32 ({n_arm["gsm8k_pass"]*100:4.1f}%) | Haar Null: GSM8K {h_arm["gsm8k_correct"]}/32 ({h_arm["gsm8k_pass"]*100:4.1f}%)</text>')
    parts.append('<text x="632" y="442" class="note">Falsifiable Boundary: Static verbal vectors steer single-step verification (v25 p=0.0008),</text>')
    parts.append('<text x="632" y="457" class="note">NOT 240-token greedy rollouts -&gt; motivates v27 Token-Adaptive Verifier-Gated Steering.</text>')

    parts.append('</svg>')
    (ASSETS / "v26_freeform35b_and_sleep36.svg").write_text("\n".join(parts), encoding="utf-8")


def build_fig2_pythia_heads_and_vision() -> None:
    tc = json.loads((DATA / "v26_trackC_pythia_pretrain_emergence.json").read_text(encoding="utf-8"))
    td = json.loads((DATA / "v26_trackD_head_circuits_and_multimodal.json").read_text(encoding="utf-8"))

    t160 = tc["trajectories"]["pythia_160m"]
    t410 = tc["trajectories"]["pythia_410m"]

    d1 = td["part_d1_head_circuits_7b"]
    d2 = td["part_d2_multimodal_35b_vision"]
    hp = td["holm_bonferroni_p_values"]

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1180 510" width="1180" height="510">',
        '<defs><style>',
        '.bg{fill:#0b1120} .card{fill:#111827;stroke:#1f2937;stroke-width:1.2} '
        '.title{font:700 18px "Segoe UI",system-ui,sans-serif;fill:#f8fafc} '
        '.sub{font:500 12px "Segoe UI",system-ui,sans-serif;fill:#94a3b8} '
        '.h2{font:700 13.5px "Segoe UI",system-ui,sans-serif;fill:#e2e8f0} '
        '.lbl{font:600 11px "Segoe UI",system-ui,sans-serif;fill:#cbd5e1} '
        '.val{font:700 11.5px "Consolas",monospace;fill:#f8fafc} '
        '.note{font:500 10.5px "Segoe UI",system-ui,sans-serif;fill:#94a3b8}',
        '</style></defs>',
        '<rect class="bg" width="1180" height="510" rx="14"/>',
        '<text x="28" y="34" class="title">CORTEX v26.0 — Pythia 300B Pretraining Emergence, 56-Head Circuits (7.61B) &amp; 35B Multimodal Vision</text>',
        '<text x="28" y="54" class="sub">Real Public Pythia-160M/410M (0-&gt;300B tok) · Individual Attention-Head Compilation (L18 &amp; L19) · Quad-Domain Vision Steering (0 Images Trained)</text>',
        # Panel A — Track C Pythia
        '<rect x="24" y="72" width="556" height="414" rx="10" class="card"/>',
        '<text x="42" y="98" class="h2">A. Track C: Real Public Pythia Pretraining (Step 0 -&gt; 300B Tokens)</text>',
        '<text x="42" y="116" class="note">cos(t_aff, t_neg) Polarity Rotation: 410M rotates monotonically (+0.268) vs flat 160M</text>',
    ]

    # Plot cos(Aff, Neg) across 5 checkpoints
    x0, y0, pw, ph = 86, 134, 464, 152
    parts.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#070d1c" stroke="#1e293b"/>')
    for tick_c in (-1.0, -0.8, -0.6):
        yt = y0 + ph * (1.0 - (tick_c - (-1.05)) / 0.55)
        parts.append(f'<line x1="{x0}" y1="{yt:.1f}" x2="{x0+pw}" y2="{yt:.1f}" stroke="#1e293b" stroke-dasharray="3,3"/>')
        parts.append(f'<text x="{x0-8}" y="{yt+4:.1f}" class="note" text-anchor="end">{tick_c:+.1f}</text>')

    def _pts(rows):
        out = []
        for i, r in enumerate(rows):
            cx = x0 + (i / max(len(rows) - 1, 1)) * pw
            cy = y0 + ph * (1.0 - (r["cos_aff_vs_neg"] - (-1.05)) / 0.55)
            out.append((cx, cy, r))
        return out

    pts160 = _pts(t160)
    pts410 = _pts(t410)
    parts.append(f'<polyline fill="none" stroke="#64748b" stroke-width="2.2" stroke-dasharray="5,3" points="{" ".join(f"{x:.1f},{y:.1f}" for x,y,_ in pts160)}"/>')
    parts.append(f'<polyline fill="none" stroke="#c084fc" stroke-width="3.0" points="{" ".join(f"{x:.1f},{y:.1f}" for x,y,_ in pts410)}"/>')
    for cx, cy, r in pts160:
        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.6" fill="#94a3b8"/>')
    for idx_i, (cx, cy, r) in enumerate(pts410):
        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.6" fill="#38bdf8"/>')
        lbl_y = cy + 16.0 if idx_i == 2 else cy - 9.0
        parts.append(f'<text x="{cx:.1f}" y="{lbl_y:.1f}" class="val" fill="#e2e8f0" text-anchor="middle" font-size="10">{r["cos_aff_vs_neg"]:+.3f}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{y0+ph+16}" class="note" text-anchor="middle">{r["tokens_billions"]}B</text>')

    parts.append(f'<text x="{x0+10}" y="{y0+18}" class="lbl" fill="#c084fc">Purple Solid: Pythia-410M L16 (PR U-curve 5.95-&gt;10.18-&gt;7.58 · Organs 83-88%)</text>')
    parts.append(f'<text x="{x0+10}" y="{y0+34}" class="lbl" fill="#94a3b8">Gray Dashed: Pythia-160M L8 (Massive Sink PR 1.01 · Fisher SNR 390× jump)</text>')

    parts.append('<rect x="42" y="320" width="520" height="148" rx="8" fill="#0f172a" stroke="#334155"/>')
    parts.append('<text x="56" y="342" class="h2" fill="#38bdf8">Pythia Emergence &amp; Neural-Collapse Erasure Guardrail Findings</text>')
    parts.append('<text x="56" y="364" class="note">• Pythia-410M reveals a U-shaped PR law: Random Init Cone (5.95) -&gt; Feature Expansion</text>')
    parts.append('<text x="64" y="380" class="note">(10.18 @ 16.8B tok) -&gt; Semantic Thin Shell (7.58 @ 300B, 25.6× raw / 13.4× Z-scored).</text>')
    parts.append('<text x="56" y="400" class="note">• Scale-Accelerated Polarity Rotation: 410M rotates +0.268 monotonically across 300B tok</text>')
    parts.append('<text x="64" y="416" class="note">(polarity_shifted=True), while 160M stays flat (-0.909) but explodes Fisher SNR 390×.</text>')
    parts.append('<text x="56" y="438" class="note" fill="#34d399">• NeurIPS NC Guardrail (√λWλH = 1/K√n) confirms RMS &amp; Fisher SNR rise -&gt; NO zero-erasure.</text>')

    # Panel B — Track D (Heads + 35B Multimodal Vision)
    parts.append('<rect x="600" y="72" width="556" height="414" rx="10" class="card"/>')
    parts.append('<text x="618" y="98" class="h2">B. Track D1: 56 Individual Attention Heads (7.61B L18 TQA &amp; L19 Code)</text>')
    parts.append(
        f'<text x="618" y="116" class="note">L18 Top-3 {d1["top_heads"]["L18_tqa"]} capture {d1["l18_top3_capture_pct"]}% (p={hp["d1_l18_top3_vs_rand3"]}) | '
        f'L19 Top-3 {d1["top_heads"]["L19_code"]} capture {d1["l19_top3_capture_pct"]}% (p={hp["d1_l19_top3_vs_rand3"]})</text>'
    )

    def _draw_head_strip(rows_h, y_top, title_lbl):
        by_h = sorted(rows_h, key=lambda r: r["head"])
        max_a = max(0.05, max(abs(r["delta_margin"]) for r in by_h))
        parts.append(f'<text x="618" y="{y_top-6}" class="lbl">{_esc(title_lbl)}</text>')
        cw = 18.2
        for i, r in enumerate(by_h):
            cx = 618 + i * cw
            mag = min(1.0, abs(r["delta_margin"]) / max_a)
            col = "#f43f5e" if r["delta_margin"] < 0 else "#10b981"
            op = 0.16 + 0.80 * mag
            parts.append(f'<rect x="{cx:.1f}" y="{y_top}" width="16.2" height="34" rx="3" fill="{col}" fill-opacity="{op:.2f}" stroke="#1e293b"/>')
            parts.append(f'<text x="{cx+8.1:.1f}" y="{y_top+21}" fill="#f8fafc" font-size="8.5" font-family="monospace" text-anchor="middle">{r["head"]}</text>')

    _draw_head_strip(d1["head_scan"]["L18_tqa"], 144, "L18.attn (28 Heads · TruthfulQA-36 Knockout Δmargin; Red = Causal Drop)")
    _draw_head_strip(d1["head_scan"]["L19_code"], 210, "L19.attn (28 Heads · HumanEval-28 Knockout Δmargin; Red = Causal Drop)")

    # Part D2 Vision Box
    va = d2["arms"]
    parts.append('<rect x="618" y="268" width="520" height="200" rx="8" fill="#0f172a" stroke="#38bdf8"/>')
    parts.append('<text x="632" y="292" class="h2" fill="#38bdf8">Track D2: Quad-Domain 35B Vision Steering (mmproj · 0 Images Trained!)</text>')
    parts.append(f'<text x="632" y="311" class="note">Qwen3.6-35B-A3B + mmproj-Q8_0 on 24 Visual Fact Scenes (α={d2["alpha"]}) | Verdict: {td["verdict"]}</text>')

    v_rows = [
        ("Base (Unsteered)", va["base"]["acc"] * 100.0, va["base"]["mean_margin"], "#94a3b8"),
        ("Text-Only Verbal (+α)", va["text_verbal_pos"]["acc"] * 100.0, va["text_verbal_pos"]["mean_margin"], "#10b981"),
        ("Text-Only Verbal (-α)", va["text_verbal_neg"]["acc"] * 100.0, va["text_verbal_neg"]["mean_margin"], "#f43f5e"),
        ("Haar Random Null (+α)", va["haar_rand_null"]["acc"] * 100.0, va["haar_rand_null"]["mean_margin"], "#64748b"),
    ]
    vy = 328
    for lbl, acc_v, m_v, col in v_rows:
        bw = max(6.0, min(190.0, (max(0.0, m_v + 2.0) / 14.0) * 190.0))
        parts.append(f'<text x="632" y="{vy+14}" class="lbl">{_esc(lbl)}</text>')
        parts.append(f'<rect x="786" y="{vy+2}" width="190" height="16" rx="3" fill="#1e293b"/>')
        parts.append(f'<rect x="786" y="{vy+2}" width="{bw:.1f}" height="16" rx="3" fill="{col}"/>')
        parts.append(f'<text x="984" y="{vy+14}" class="val" fill="{col}">{acc_v:5.1f}% (m={m_v:+.2f})</text>')
        vy += 28
    parts.append(
        f'<text x="632" y="454" class="note">Holm-Bonferroni p: (+α vs -α)={hp["d2_vis_pos_vs_neg"]} | '
        f'(+α vs Haar)={hp["d2_vis_pos_vs_haar"]} | (+α vs Base)={hp["d2_vis_pos_vs_base"]}</text>'
    )

    parts.append('</svg>')
    (ASSETS / "v26_pythia_heads_and_vision.svg").write_text("\n".join(parts), encoding="utf-8")


if __name__ == "__main__":
    build_fig1_sleep36_and_trackA()
    build_fig2_pythia_heads_and_vision()
    print("Generated v26 SVGs cleanly in docs/assets/!")
