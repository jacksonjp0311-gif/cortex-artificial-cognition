#!/usr/bin/env python3
"""Generate publication-grade vector SVG for CORTEX v31.0.0 (Track 31A + Track 31B)."""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    d31a = json.loads((REPO_ROOT / "data" / "v31_trackA_operator_remainder_7b.json").read_text(encoding="utf-8"))
    d31b = json.loads((REPO_ROOT / "data" / "v31_trackB_selfforge_continual.json").read_text(encoding="utf-8"))

    # Left panel data: Track 31A 5 operators
    op_meta = [
        ("rmsnorm", "RMSNorm (Spherical)", "#2563eb"),
        ("swiglu_mult", "SwiGLU Mult (ds * du)", "#7c3aed"),
        ("self_attn", "Self-Attention (Routing)", "#0891b2"),
        ("log_softmax", "Log-Softmax Readout", "#64748b"),
        ("swiglu_silu", "SwiGLU SiLU Curvature", "#f59e0b"),
    ]
    ops = d31a["operator_summary"]
    cls = d31a["closure_verification"]
    hp_a = d31a["holm_bonferroni_p_values"]

    # Right panel data: Track 31B 4 arms
    arm_meta = [
        ("base", "Base 1.5B", "#64748b"),
        ("standard_selfforge", "Std SelfForge (Adam)", "#e11d48"),
        ("cortex_mlp_only", "CORTEX-SelfForge (MLP)", "#059669"),
        ("cortex_coupled", "CORTEX (Attn+MLP)", "#7c3aed"),
    ]
    arms = d31b["arms"]

    parts: list[str] = []
    parts.append('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 560" width="1280" height="560" font-family="Inter,Segoe UI,Arial,sans-serif">')
    parts.append('  <rect width="1280" height="560" fill="#f8fafc"/>')

    # Header band
    parts.append('  <rect x="0" y="0" width="1280" height="72" fill="#0f172a"/>')
    parts.append('  <text x="28" y="33" fill="#ffffff" font-size="20" font-weight="800">CORTEX v31.0.0 — Exact 7.61B Operator Remainder Audit &amp; Execution-Verified SelfForge</text>')
    parts.append(
        f'  <text x="28" y="56" fill="#94a3b8" font-size="12.5">Left: Track 31A Telescoping Remainder (r={cls["r_obs_err_vs_attributed_sum"]:.4f}, N=96, PASS)  |  '
        f'Right: Track 31B Live Python Sandbox SelfForge (0 Human Labels, Pre-Reg Coupled HOLD / MLP-Only +8.3% Held-Out &amp; 10.7x KL Drop)</text>'
    )

    # =========================================================================
    # LEFT PANEL: Track 31A Exact Operator Remainder Decomposition (7.61B)
    # =========================================================================
    parts.append('  <rect x="24" y="92" width="604" height="444" rx="12" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.2"/>')
    parts.append('  <text x="44" y="122" fill="#0f172a" font-size="15.5" font-weight="800">A. 7.61B Exact Operator Remainder (L20..L27 + Norm + Readout)</text>')
    parts.append(
        f'  <text x="44" y="142" fill="#475569" font-size="11.5">m_actual - m_lin = sum &lt;grad m, r_k&gt;  |  Closure r = +{cls["r_obs_err_vs_attributed_sum"]:.4f}  |  '
        f'(Attn+Norm) &gt; SwiGLU p_holm = {hp_a["attn_plus_norm_gt_swiglu_total"]:.5f}</text>'
    )

    # Legend for Left Panel
    parts.append('  <rect x="44" y="156" width="12" height="10" rx="2" fill="#2563eb"/>')
    parts.append('  <text x="62" y="165" fill="#334155" font-size="11">Abs Share (%)</text>')
    parts.append('  <rect x="160" y="156" width="12" height="10" rx="2" fill="#10b981"/>')
    parts.append('  <text x="178" y="165" fill="#334155" font-size="11">Signed Error Share (%)</text>')
    parts.append('  <text x="340" y="165" fill="#64748b" font-size="11">Right column: Corr r with Obs Error</text>')

    y_base = 205
    row_h = 56
    bar_x = 206
    bar_max_w = 278
    for idx, (key, lbl, col) in enumerate(op_meta):
        y = y_base + idx * row_h
        s = ops[key]
        abs_pct = float(s["abs_magnitude_share_pct"])
        sgn_pct = float(s["signed_error_share_pct"])
        r_obs = float(s["r_with_obs_err"])

        parts.append(f'  <text x="44" y="{y + 6}" fill="#0f172a" font-size="12.5" font-weight="700">{lbl}</text>')
        parts.append(f'  <text x="44" y="{y + 23}" fill="#64748b" font-size="10.5">mean|r| = {s["mean_abs_logit"]:.5f} logits</text>')

        # Abs share bar (top)
        w_abs = max(4.0, (abs_pct / 35.0) * bar_max_w)
        parts.append(f'  <rect x="{bar_x}" y="{y - 10}" width="{bar_max_w}" height="13" rx="3" fill="#f1f5f9"/>')
        parts.append(f'  <rect x="{bar_x}" y="{y - 10}" width="{w_abs:.1f}" height="13" rx="3" fill="{col}"/>')
        parts.append(f'  <text x="{bar_x + w_abs + 6:.1f}" y="{y + 1}" fill="#0f172a" font-size="10.5" font-weight="700">{abs_pct:.1f}%</text>')

        # Signed error share bar (bottom)
        w_sgn = max(4.0, (max(0.0, sgn_pct) / 35.0) * bar_max_w)
        parts.append(f'  <rect x="{bar_x}" y="{y + 8}" width="{bar_max_w}" height="13" rx="3" fill="#f1f5f9"/>')
        parts.append(f'  <rect x="{bar_x}" y="{y + 8}" width="{w_sgn:.1f}" height="13" rx="3" fill="#10b981"/>')
        parts.append(f'  <text x="{bar_x + w_sgn + 6:.1f}" y="{y + 19}" fill="#047857" font-size="10.5" font-weight="700">{sgn_pct:+.1f}%</text>')

        # Correlation badge on far right
        r_col = "#0891b2" if key == "self_attn" else ("#b45309" if key == "swiglu_silu" else "#334155")
        parts.append(f'  <rect x="530" y="{y - 8}" width="82" height="28" rx="6" fill="#f8fafc" stroke="#e2e8f0"/>')
        parts.append(f'  <text x="571" y="{y + 10}" text-anchor="middle" fill="{r_col}" font-size="11.5" font-weight="800">r={r_obs:+.3f}</text>')

    # Takeaway box Left
    parts.append('  <rect x="44" y="476" width="564" height="44" rx="8" fill="#eff6ff" stroke="#93c5fd"/>')
    parts.append('  <text x="58" y="495" fill="#1e3a8a" font-size="11.5" font-weight="700">Mechanistic Finding: RMSNorm (+27.4%) + Self-Attention (+27.0%, r=+0.500) own 54.4% of error.</text>')
    parts.append('  <text x="58" y="512" fill="#1e40af" font-size="11">Smooth SiLU curvature is DEAD LAST (12.7% abs, p_holm=0.00025 vs RMSNorm); Mult beats SiLU 1.7x.</text>')

    # =========================================================================
    # RIGHT PANEL: Track 31B CORTEX-SelfForge Execution Continual Loop
    # =========================================================================
    parts.append('  <rect x="652" y="92" width="604" height="444" rx="12" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.2"/>')
    parts.append('  <text x="672" y="122" fill="#0f172a" font-size="15.5" font-weight="800">B. CORTEX-SelfForge: Execution-Verified Continual Learning (1.5B)</text>')
    parts.append('  <text x="672" y="142" fill="#475569" font-size="11.5">Zero human labels: 10 sandbox-harvested PASS+FAIL traces  |  Zero-overlap 24 Held-Out Python + 32p KL</text>')

    # Grouped vertical bar chart: Train24 vs HeldOut24 for all 4 arms
    gx0, gy0, gw, gh = 710, 175, 520, 210
    parts.append(f'  <line x1="{gx0}" y1="{gy0 + gh}" x2="{gx0 + gw}" y2="{gy0 + gh}" stroke="#94a3b8" stroke-width="1.2"/>')
    for pct in (0, 25, 50):
        yy = gy0 + gh - (pct / 55.0) * gh
        parts.append(f'  <line x1="{gx0}" y1="{yy:.1f}" x2="{gx0 + gw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-dasharray="4,3"/>')
        parts.append(f'  <text x="{gx0 - 8}" y="{yy + 4:.1f}" text-anchor="end" fill="#64748b" font-size="10.5">{pct}%</text>')

    # Legend Right
    parts.append('  <rect x="710" y="156" width="12" height="10" rx="2" fill="#3b82f6"/>')
    parts.append('  <text x="727" y="165" fill="#334155" font-size="11">Train-24 Pass@1</text>')
    parts.append('  <rect x="845" y="156" width="12" height="10" rx="2" fill="#10b981"/>')
    parts.append('  <text x="862" y="165" fill="#334155" font-size="11">Unseen Held-Out 24 Pass@1</text>')
    parts.append('  <text x="1038" y="165" fill="#64748b" font-size="11">Below: Unseen 32p KL</text>')

    col_w = gw / 4.0
    for idx, (ak, lbl, col) in enumerate(arm_meta):
        a = arms[ak]
        cx = gx0 + idx * col_w + col_w * 0.5
        tr_p = float(a["train_all24_pass1"]) * 100.0
        ho_p = float(a["heldout_24_pass1"]) * 100.0
        kl_b = float(a["unseen_kl_32p"])

        h_tr = (tr_p / 55.0) * gh
        h_ho = (ho_p / 55.0) * gh

        # Train bar
        parts.append(f'  <rect x="{cx - 34:.1f}" y="{gy0 + gh - h_tr:.1f}" width="30" height="{h_tr:.1f}" rx="4" fill="#3b82f6" opacity="0.88"/>')
        parts.append(f'  <text x="{cx - 19:.1f}" y="{gy0 + gh - h_tr - 5:.1f}" text-anchor="middle" fill="#1d4ed8" font-size="10.5" font-weight="800">{tr_p:.1f}%</text>')

        # Held-Out bar
        ho_fill = "#059669" if ak == "cortex_mlp_only" else ("#e11d48" if ak == "standard_selfforge" else ("#7c3aed" if ak == "cortex_coupled" else "#64748b"))
        parts.append(f'  <rect x="{cx + 4:.1f}" y="{gy0 + gh - h_ho:.1f}" width="30" height="{h_ho:.1f}" rx="4" fill="{ho_fill}"/>')
        parts.append(f'  <text x="{cx + 19:.1f}" y="{gy0 + gh - h_ho - 5:.1f}" text-anchor="middle" fill="{ho_fill}" font-size="10.5" font-weight="800">{ho_p:.1f}%</text>')

        # X labels + KL readout
        parts.append(f'  <text x="{cx:.1f}" y="{gy0 + gh + 18}" text-anchor="middle" fill="#0f172a" font-size="11" font-weight="700">{lbl}</text>')
        kl_str = "KL: 0.0000b" if ak == "base" else f"KL: {kl_b:.5f}b"
        kl_col = "#047857" if ak == "cortex_mlp_only" else ("#be123c" if ak == "standard_selfforge" else "#475569")
        parts.append(f'  <text x="{cx:.1f}" y="{gy0 + gh + 34}" text-anchor="middle" fill="{kl_col}" font-size="10.5" font-weight="700">{kl_str}</text>')
        ds_str = f"Set-B: {a['setB_loss_delta']:+.4f}"
        parts.append(f'  <text x="{cx:.1f}" y="{gy0 + gh + 49}" text-anchor="middle" fill="#64748b" font-size="10">{ds_str}</text>')

    # Takeaway box Right
    parts.append('  <rect x="672" y="454" width="564" height="66" rx="8" fill="#ecfdf5" stroke="#6ee7b7"/>')
    parts.append('  <text x="686" y="474" fill="#065f46" font-size="11.5" font-weight="800">Unifying Discovery (31A + 31B): Freeze Attention Routing, Write Skills into MLP Nullspaces!</text>')
    parts.append('  <text x="686" y="492" fill="#047857" font-size="11">Std SelfForge crashes Held-Out Python 16.7% -&gt; 4.2% (-12.5%). CORTEX MLP-Only lifts Held-Out</text>')
    parts.append('  <text x="686" y="509" fill="#047857" font-size="11">to 25.0% (6x Std, p=0.012 pooled) at 10.7x cleaner KL (0.00225b), while editing Attn o_proj hurts (12.5%).</text>')

    parts.append("</svg>")
    out_svg = REPO_ROOT / "docs" / "assets" / "v31_operator_remainder_and_selfforge.svg"
    out_svg.write_text("\n".join(parts), encoding="utf-8")
    print(f"[OK] Wrote {out_svg} ({out_svg.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
