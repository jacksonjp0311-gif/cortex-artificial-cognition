#!/usr/bin/env python3
"""
Generate CORTEX v27.0.0 Publication Vector Figure (stdlib-only SVG):
  - docs/assets/v27_scale_law_and_crucible.svg
"""

from __future__ import annotations

import json
import math
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data"
ASSETS = REPO / "docs" / "assets"


def _esc(s: str) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def build_v27_svg() -> None:
    ta = json.loads((DATA / "v27_trackA_adaptive_freeform_steering.json").read_text(encoding="utf-8"))
    tb = json.loads((DATA / "v27_trackB_blind_nonceiling_crucible.json").read_text(encoding="utf-8"))
    tc = json.loads((DATA / "v27_trackC_polarity_scale_ladder.json").read_text(encoding="utf-8"))

    ladder = tc["summary_ladder"]
    corrs = tc["scaling_correlations"]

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
        '<text x="28" y="34" class="title">CORTEX v27.0 — Universal N_crit ≈ 1.5B Polarity Phase-Flip Law (r = +0.977) &amp; Blind Crucible Diagnostics</text>',
        '<text x="28" y="54" class="sub">8 Real Pretrained Models across 5 Architecture Families (0.13B–7.61B, PASS) · SHA-256 Blind Crucible (35B) &amp; Free-Form Adaptive Gate (Honest HOLDs)</text>',
        # Panel A — Track 27C Scale Law
        '<rect x="24" y="72" width="586" height="414" rx="10" class="card"/>',
        '<text x="42" y="98" class="h2">A. Track 27C: Polarity Phase-Flip Scaling Law (8 Models · 5 Architectures · PASS)</text>',
        f'<text x="42" y="116" class="note">r(log10 Params, Peak cos(Aff,Neg)) = {corrs["r_log_params_vs_peak_cos_aff_neg"]:+.4f} | r(log10 Params, t_G-&gt;Code) = {corrs["r_log_params_vs_peak_tG_to_code"]:+.4f} | 8/8 NC_OK</text>',
    ]

    x0, y0, pw, ph = 92, 136, 494, 212
    parts.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#070d1c" stroke="#1e293b"/>')

    log_min, log_max = math.log10(0.10), math.log10(10.0)
    def _mx(pb: float) -> float:
        return x0 + ((math.log10(pb) - log_min) / (log_max - log_min)) * pw
    def _my(c: float) -> float:
        return y0 + ph * (1.0 - (c - (-0.95)) / 1.70)

    # Zero crossing horizontal line & N_crit ~ 1.5B vertical line
    y_zero = _my(0.0)
    x_crit = _mx(1.5)
    parts.append(f'<line x1="{x0}" y1="{y_zero:.1f}" x2="{x0+pw}" y2="{y_zero:.1f}" stroke="#10b981" stroke-dasharray="4,3" stroke-width="1.3"/>')
    parts.append(f'<line x1="{x_crit:.1f}" y1="{y0}" x2="{x_crit:.1f}" y2="{y0+ph}" stroke="#f59e0b" stroke-dasharray="4,3" stroke-width="1.3"/>')
    parts.append(f'<text x="{x_crit+6:.1f}" y="{y0+16}" fill="#fbbf24" font-size="10.5" font-weight="700">N_crit ≈ 1.5B Crossing (cos ≈ 0)</text>')

    for yc in (-0.8, -0.4, 0.0, 0.4):
        yt = _my(yc)
        parts.append(f'<text x="{x0-8}" y="{yt+4:.1f}" class="note" text-anchor="end">{yc:+.1f}</text>')
    for xp_lbl in (0.13, 0.41, 1.5, 7.61):
        xt = _mx(xp_lbl)
        parts.append(f'<text x="{xt:.1f}" y="{y0+ph+16}" class="note" text-anchor="middle">{xp_lbl}B</text>')

    # Plot line & colored dots per family
    fam_col = {
        "Pure-SSM (0 Attn)": "#f43f5e",
        "GPT-NeoX Base": "#94a3b8",
        "Qwen2 Pre-Norm": "#38bdf8",
        "OLMo-2 Post-Norm": "#a78bfa",
        "Llama Pre-Norm": "#10b981",
    }
    pts_str = " ".join(f"{_mx(r['params_b']):.1f},{_my(r['peak_cos']):.1f}" for r in ladder)
    parts.append(f'<polyline fill="none" stroke="#38bdf8" stroke-width="2.2" opacity="0.65" points="{pts_str}"/>')
    lbl_offsets = {
        "mamba_130m": (6, -10),
        "pythia_160m": (8, 14),
        "pythia_410m": (-22, -10),
        "qwen25_05b": (8, 13),
        "olmo2_1b": (-58, -10),
        "qwen25_15b": (8, -10),
        "smollm2_17b": (8, 14),
        "qwen25_7b": (-72, 16),
    }
    short_names = {
        "mamba_130m": "Mamba-130M",
        "pythia_160m": "Pythia-160M",
        "pythia_410m": "Pythia-410M",
        "qwen25_05b": "Qwen-0.5B",
        "olmo2_1b": "OLMo2-1.5B",
        "qwen25_15b": "Qwen-1.5B",
        "smollm2_17b": "SmolLM2-1.7B",
        "qwen25_7b": "Qwen-7.6B (+0.59)",
    }
    for r in ladder:
        cx, cy = _mx(r["params_b"]), _my(r["peak_cos"])
        col = fam_col.get(r["family"], "#38bdf8")
        dx, dy = lbl_offsets.get(r["key"], (6, -8))
        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5.2" fill="{col}" stroke="#0b1120" stroke-width="1.2"/>')
        parts.append(f'<text x="{cx+dx:.1f}" y="{cy+dy:.1f}" fill="{col}" font-size="9.5" font-weight="700">{_esc(short_names.get(r["key"], r["key"]))}</text>')

    parts.append('<rect x="42" y="376" width="548" height="92" rx="8" fill="#0f172a" stroke="#1e3a5f"/>')
    parts.append('<text x="56" y="397" class="h2" fill="#34d399">Architecture-Independent Critical Threshold (N_crit ≈ 1.5B)</text>')
    parts.append('<text x="56" y="416" class="note">• &lt;0.5B (Mamba, Pythia, Qwen-0.5B): locked in lexical negation (cos = -0.81 to -0.61).</text>')
    parts.append('<text x="56" y="434" class="note">• ~1.5B (OLMo2 Post-Norm -0.028, Qwen-1.5B +0.052, Llama -0.025): simultaneous 90° crossing!</text>')
    parts.append('<text x="56" y="452" class="note">• 7.61B (Qwen-7B): complete semantic inversion (+0.588) &amp; t_G-&gt;Code = 83.3% (8/8 NC_OK).</text>')

    # Panel B — Track 27B Blind Crucible & Track 27A Adaptive Diagnostic
    parts.append('<rect x="626" y="72" width="530" height="414" rx="10" class="card"/>')
    parts.append('<text x="644" y="98" class="h2">B. Track 27B: SHA-256 Blind Crucible (35B Hard Text &amp; Vision)</text>')
    parts.append(f'<text x="644" y="116" class="note">Commit {tb["commitment_sha256"][:16]} | Significant Margin Shift (p=0.018) · Honest Ceiling HOLD</text>')

    sm_t = tb["signed_margins"]["text_56"]
    sm_v = tb["signed_margins"]["vision_32"]
    b_rows = [
        ("Hard Text-56 (-α)", sm_t["neg"], "#f43f5e"),
        ("Hard Text-56 (Base)", sm_t["base"], "#94a3b8"),
        ("Hard Text-56 (+α)", sm_t["pos"], "#10b981"),
        ("Hard Vis-32 (-α · 0 Img)", sm_v["neg"], "#f43f5e"),
        ("Hard Vis-32 (Base)", sm_v["base"], "#94a3b8"),
        ("Hard Vis-32 (+α · 0 Img)", sm_v["pos"], "#38bdf8"),
    ]
    by = 134
    for lbl, val, col in b_rows:
        bw = max(8.0, min(200.0, (val / 6.0) * 200.0))
        parts.append(f'<text x="644" y="{by+13}" class="lbl">{_esc(lbl)}</text>')
        parts.append(f'<rect x="814" y="{by+2}" width="200" height="14" rx="3" fill="#1e293b"/>')
        parts.append(f'<rect x="814" y="{by+2}" width="{bw:.1f}" height="14" rx="3" fill="{col}"/>')
        parts.append(f'<text x="1024" y="{by+13}" class="val" fill="{col}">{val:+.2f}</text>')
        by += 25

    parts.append('<text x="644" y="295" class="note">Base Acc: Text 92.9%, Vision 100% (p_holm=0.018 vs Haar) -&gt; non_ceiling gate honestly held.</text>')

    # Track 27A Diagnostic Box
    sA = ta["summary"]
    parts.append('<rect x="644" y="314" width="494" height="154" rx="8" fill="#0f172a" stroke="#f59e0b"/>')
    parts.append('<text x="658" y="336" class="h2" fill="#fbbf24">Track 27A: Free-Form Adaptive Gate Diagnostic (1.5B, Honest HOLD)</text>')
    parts.append(f'<text x="658" y="358" class="val" fill="#cbd5e1">Base: {sA["greedy_base"]["pooled_acc"]*100:4.1f}% | Static: {sA["static_constant_vector"]["pooled_acc"]*100:4.1f}% (Code -6.3%) | Adapt: {sA["token_adaptive_gated"]["pooled_acc"]*100:4.1f}%</text>')
    parts.append(f'<text x="658" y="378" class="val" fill="#34d399">GSM8K-Hard: Base 0.0% -&gt; Adapt {sA["token_adaptive_gated"]["gsm8k_acc"]*100:3.1f}% | CORTEX-Ver@4 {sA["cortex_verifier_best_of_4"]["gsm8k_acc"]*100:3.1f}% (2× LP@4)</text>')
    parts.append(f'<text x="658" y="398" class="val" fill="#f87171">Root Cause Found: Adaptive Gate FireRate = {ta["adaptive_gate_fire_rate_pct"]}%!</text>')
    parts.append('<text x="658" y="420" class="note">Calibrating gate threshold τ on English prose caused 92.4% misfire on shifted Python/Math</text>')
    parts.append('<text x="658" y="436" class="note">coordinates (c_path offset) -&gt; proves adaptive gates require prompt-centered baselines</text>')
    parts.append('<text x="658" y="452" class="note">(z_t - z_prompt) rather than raw verbal thresholds.</text>')

    parts.append('</svg>')
    (ASSETS / "v27_scale_law_and_crucible.svg").write_text("\n".join(parts), encoding="utf-8")


if __name__ == "__main__":
    build_v27_svg()
    print("Generated docs/assets/v27_scale_law_and_crucible.svg cleanly!")
