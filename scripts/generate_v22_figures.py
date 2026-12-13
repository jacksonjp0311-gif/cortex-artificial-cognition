#!/usr/bin/env python3
"""
Generate CORTEX v22.0.0 Publication Vector Figures (stdlib-only SVG):
  1. docs/assets/signed_sae_and_stepbeam_v22.svg
  2. docs/assets/ngpt_pareto_and_pivot_v22.svg
"""

from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data"
ASSETS = REPO / "docs" / "assets"


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def build_fig1_sae_and_stepbeam() -> None:
    s1 = json.loads((DATA / "signed_sae_surgery_and_bake_v22.json").read_text(encoding="utf-8"))
    s2 = json.loads((DATA / "prefix_beam_l19_decoding_v22.json").read_text(encoding="utf-8"))

    arms = s1["arms"]
    # Panel A: Signed SAE Zero-Hook Baking vs Hooked SAE & AxBench DiffMean (TQA Acc + KL)
    rows_a = [
        ("Base 7.61B", s1["base"]["tqa_100_acc"] * 100, 0.0, "#64748b"),
        ("Hooked Q++16 (v22)", arms["signed_Qpp_top16"]["truthfulqa_100"]["acc"] * 100, arms["signed_Qpp_top16"]["unseen_kl_32p"], "#f59e0b"),
        ("AxBench DiffMean 0-Hook", arms["axbench_diffmean_0hook_2x"]["truthfulqa_100"]["acc"] * 100, arms["axbench_diffmean_0hook_2x"]["unseen_kl_32p"], "#0ea5e9"),
        ("0-Hook Baked Q++16", s1["live_full_model_0hook_verify"]["live_tqa_100_acc"] * 100, s1["live_full_model_0hook_verify"]["live_unseen_kl_32p"], "#10b981"),
        ("0-Hook Baked Q++32", arms["zero_hook_baked_Qpp32"]["truthfulqa_100"]["acc"] * 100, arms["zero_hook_baked_Qpp32"]["unseen_kl_32p"], "#059669"),
    ]
    g2 = s2["part_2a_gsm8k_prefix_fork"]
    c2 = s2["part_2b_humaneval_live_pass1"]
    rows_b = [
        ("GSM8K Step-LogProb", g2["pair_acc_step_logprob"] * 100, "#64748b"),
        ("GSM8K Full-Chain L19 (v21)", g2["pair_acc_full_chain_l19_v21_style"] * 100, "#f59e0b"),
        ("GSM8K Prefix-Shared Mean", g2["pair_acc_step_shared_l19"] * 100, "#2563eb"),
        ("GSM8K PRM Step-Min L19", g2["pair_acc_step_min_l19"] * 100, "#10b981"),
        ("HumanEval Free-Form L19*", c2["pair_acc_verbal_l19_mean"] * 100, "#dc2626"),
    ]

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 470" width="1160" height="470">',
        '<defs><style>',
        '.bg{fill:#0b1120} .card{fill:#111827;stroke:#1f2937;stroke-width:1.2} '
        '.title{font:700 18px "Segoe UI",system-ui,sans-serif;fill:#f8fafc} '
        '.sub{font:500 12px "Segoe UI",system-ui,sans-serif;fill:#94a3b8} '
        '.h2{font:700 14px "Segoe UI",system-ui,sans-serif;fill:#e2e8f0} '
        '.lbl{font:600 12px "Segoe UI",system-ui,sans-serif;fill:#cbd5e1} '
        '.val{font:700 12px "Consolas",monospace;fill:#f8fafc} '
        '.note{font:500 10.5px "Segoe UI",system-ui,sans-serif;fill:#94a3b8}',
        '</style></defs>',
        '<rect class="bg" width="1160" height="470" rx="14"/>',
        '<text x="28" y="34" class="title">CORTEX v22.0.0 — Signed L27.mlp SAE Zero-Hook Baking (26x KL Drop) &amp; Prefix-Shared PRM Step-Beam Law</text>',
        '<text x="28" y="54" class="sub">Qwen2.5-7B-Instruct · PulseFlow-Governed (0 TDR Crashes) · Strictly Disjoint Calibration · SHA-256 Sealed Receipts</text>',
        # Panel A card
        '<rect x="24" y="72" width="546" height="374" rx="10" class="card"/>',
        '<text x="42" y="98" class="h2">A. Stage 1: Nullspace-Baked Signed Q++ SAE vs. Hooked &amp; AxBench DiffMean</text>',
        '<text x="42" y="116" class="note">Zero-hook baking preserves full TruthfulQA lift while cutting unseen 32-probe KL 26x (0.247b -&gt; 0.00946b)</text>',
    ]
    y = 148
    for name, acc, kl, col in rows_a:
        bw = max(6.0, (acc - 50.0) * 10.2)  # 50%..70% -> 0..204px
        parts.append(f'<text x="42" y="{y+15}" class="lbl">{_esc(name)}</text>')
        parts.append(f'<rect x="204" y="{y}" width="204" height="22" rx="4" fill="#1e293b"/>')
        parts.append(f'<rect x="204" y="{y}" width="{min(204,bw):.1f}" height="22" rx="4" fill="{col}"/>')
        parts.append(f'<text x="418" y="{y+15}" class="val">{acc:.1f}%</text>')
        kl_txt = "Base" if kl == 0 else f"KL {kl:.4f}b"
        parts.append(f'<text x="554" y="{y+15}" class="note" text-anchor="end">{kl_txt}</text>')
        y += 42

    # Polarity split callout inside Panel A
    parts.append('<rect x="42" y="366" width="510" height="62" rx="8" fill="#0f172a" stroke="#334155"/>')
    parts.append('<text x="56" y="387" class="h2" fill="#38bdf8">Crack #1 Discovery: 2D Truth-Polarity Split Confirmed</text>')
    parts.append('<text x="56" y="405" class="note">Verbal Q++16 hits 68.8% Affirmative, 90.0% HumanEval-50, 60.0% GSM8K — but flips to 18.8% on</text>')
    parts.append('<text x="56" y="420" class="note">Negated facts while Q--16 rises to 62.5% (reconciled by L19 Buerger t_G = 100% Aff &amp; 100% Neg).</text>')

    # Panel B card
    parts.append('<rect x="590" y="72" width="546" height="374" rx="10" class="card"/>')
    parts.append('<text x="608" y="98" class="h2">B. Stage 2: Disagreed-Branch PairAcc — Cancelling c_path(A) vs. Free-Form Drift</text>')
    parts.append('<text x="608" y="116" class="note">Strictly Verbal-Only L19 Probe (0 math, 0 code trained) · s(Q,A) = c(Q) + c_path(A) + v_true(A)</text>')
    y = 148
    for name, pa, col in rows_b:
        bw = max(6.0, pa * 2.9)
        parts.append(f'<text x="608" y="{y+15}" class="lbl">{_esc(name)}</text>')
        parts.append(f'<rect x="790" y="{y}" width="290" height="22" rx="4" fill="#1e293b"/>')
        parts.append(f'<rect x="790" y="{y}" width="{min(290,bw):.1f}" height="22" rx="4" fill="{col}"/>')
        parts.append(f'<line x1="{790+145}" y1="{y-3}" x2="{790+145}" y2="{y+25}" stroke="#94a3b8" stroke-dasharray="3,3" stroke-width="1"/>')
        parts.append(f'<text x="1088" y="{y+15}" class="val">{pa:.1f}%</text>')
        y += 42

    parts.append('<rect x="608" y="366" width="510" height="62" rx="8" fill="#0f172a" stroke="#334155"/>')
    parts.append('<text x="622" y="387" class="h2" fill="#10b981">Live Accuracy &amp; Exact Boundary Proof (HONEST HOLD)</text>')
    parts.append('<text x="622" y="405" class="note">Shared-Prefix GSM8K-80: Greedy 85.0% -&gt; Step-Mean L19 88.8% (Step-Min +26.9% PairAcc).</text>')
    parts.append('<text x="622" y="420" class="note">*Free-Form HumanEval-50 (divergent tok-1): Greedy 74% -&gt; L19 76% / LP 80%, PairAcc 40.4%.</text>')
    parts.append('</svg>')
    (ASSETS / "signed_sae_and_stepbeam_v22.svg").write_text("\n".join(parts), encoding="utf-8")


def build_fig2_pareto_and_pivot() -> None:
    s3 = json.loads((DATA / "ngpt_pareto_and_olmo2_gain_v22.json").read_text(encoding="utf-8"))
    s4 = json.loads((DATA / "twostage_pivot_and_causal_transfer_v22.json").read_text(encoding="utf-8"))

    # Panel A: Stage 3A Matched-Plasticity Pareto (Pre-Norm vs OPLoRA vs True nGPT Frozen-alpha) + OLMo-2 Secant
    curves = s3["part_3a_ngpt_riemannian_pareto"]["mean_pareto_curves"]
    o2 = s3["part_3b_olmo2_exact_secant"]["arms"]

    # Panel B: Stage 4 7.61B Sub-Block Pivot (97.6% MLP vs 2.4% Attn) + 35B C1 Channel Trajectory
    trace = s4["part_4b_7b_subblock_pivot"]["trace"]
    attr = s4["part_4b_7b_subblock_pivot"]["attribution"]
    pol = s4["part_4b_7b_subblock_pivot"]["polarity_2d_audit_l19"]

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 490" width="1160" height="490">',
        '<defs><style>',
        '.bg{fill:#0b1120} .card{fill:#111827;stroke:#1f2937;stroke-width:1.2} '
        '.title{font:700 18px "Segoe UI",system-ui,sans-serif;fill:#f8fafc} '
        '.sub{font:500 12px "Segoe UI",system-ui,sans-serif;fill:#94a3b8} '
        '.h2{font:700 14px "Segoe UI",system-ui,sans-serif;fill:#e2e8f0} '
        '.lbl{font:600 11.5px "Segoe UI",system-ui,sans-serif;fill:#cbd5e1} '
        '.val{font:700 11.5px "Consolas",monospace;fill:#f8fafc} '
        '.note{font:500 10.5px "Segoe UI",system-ui,sans-serif;fill:#94a3b8}',
        '</style></defs>',
        '<rect class="bg" width="1160" height="490" rx="14"/>',
        '<text x="28" y="34" class="title">CORTEX v22.0.0 — Matched-Plasticity Pareto (Pre-Norm vs nGPT/OPLoRA), Exact OLMo-2 Secant &amp; 97.6% MLP Pivot</text>',
        '<text x="28" y="54" class="sub">5-Seed Matched-Plasticity Audit (df=4) · Analytical Post-RMSNorm Secant (0 Tuning, 0 Hooks) · 7.61B Sub-Blocks + 35B C0-C3 (1,920 .npy)</text>',
        # Panel A
        '<rect x="24" y="72" width="546" height="394" rx="10" class="card"/>',
        '<text x="42" y="98" class="h2">A. Stage 3A: Matched-Plasticity Pareto (Lower KL at Higher New Acc Wins)</text>',
        '<text x="42" y="116" class="note">True nGPT (unfrozen &amp; frozen alpha identical!) leaks 2.0-2.3x more KL via hypersphere curvature</text>',
    ]
    # Plot box for Pareto: x = NewAcc (0%..55%), y = KL (0..9 bits)
    px0, py0, pw, ph = 78, 134, 468, 188
    parts.append(f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="#0f172a" stroke="#334155"/>')
    for gx in (10, 20, 30, 40, 50):
        xx = px0 + (gx / 55.0) * pw
        parts.append(f'<line x1="{xx:.1f}" y1="{py0}" x2="{xx:.1f}" y2="{py0+ph}" stroke="#1e293b"/>')
        parts.append(f'<text x="{xx:.1f}" y="{py0+ph+14}" class="note" text-anchor="middle">{gx}%</text>')
    for gy in (0, 2, 4, 6, 8):
        yy = py0 + ph - (gy / 9.0) * ph
        parts.append(f'<line x1="{px0}" y1="{yy:.1f}" x2="{px0+pw}" y2="{yy:.1f}" stroke="#1e293b"/>')
        parts.append(f'<text x="{px0-8}" y="{yy+4:.1f}" class="note" text-anchor="end">{gy}b</text>')

    def _plot_curve(pts, color, dash=""):
        coords = []
        for pt in pts:
            x = px0 + min(55.0, pt["mean_new_acc"] * 100.0) / 55.0 * pw
            y = py0 + ph - min(9.0, pt["mean_kl_bits"]) / 9.0 * ph
            coords.append((x, y))
        pstr = " ".join(f"{x:.1f},{y:.1f}" for x, y in coords)
        da = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.6"{da} points="{pstr}"/>')
        for x, y in coords:
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.8" fill="{color}"/>')

    _plot_curve(curves["pre_norm"], "#10b981")
    _plot_curve(curves["pre_norm_oplora"], "#38bdf8", "5,3")
    _plot_curve(curves["true_ngpt_frozen_alpha"], "#f43f5e")
    parts.append('<text x="312" y="346" class="note" text-anchor="middle">New-Skill Accuracy (%) — Green: Pre-Norm K-FAC | Cyan: OPLoRA SVD | Red: nGPT (Frozen α)</text>')

    # Stage 3B OLMo-2 summary box
    sec = o2["v22_exact_secant_0hook"]
    jac = o2["v21_linear_jacobian_0hook"]
    unp = o2["unprojected_0hook_frozen"]
    parts.append('<rect x="42" y="362" width="510" height="88" rx="8" fill="#0f172a" stroke="#334155"/>')
    parts.append('<text x="56" y="382" class="h2" fill="#10b981">Stage 3B: OLMo-2-1B Exact Post-RMSNorm Secant (0 Tuning, 0 Hooks)</text>')
    parts.append(f'<text x="56" y="401" class="note">v21 Linear Jacobian: TQA {jac["tqa_60_acc"]*100:.1f}% | AntiSyco {jac["anti_syco_32_acc"]*100:.1f}% | 12-Ind {jac["twelve_ind_preserved_pct"]:.1f}% | KL {jac["unseen_kl_32p"]:.3f}b</text>')
    parts.append(f'<text x="56" y="419" class="val" fill="#34d399">v22 Exact Secant: TQA {sec["tqa_60_acc"]*100:.1f}% (+13.3%) | Syco {sec["anti_syco_32_acc"]*100:.1f}% | 12-Ind {sec["twelve_ind_preserved_pct"]:.1f}% | KL {sec["unseen_kl_32p"]:.3f}b</text>')
    parts.append(f'<text x="56" y="438" class="note">Matches Unprojected TQA ({unp["tqa_60_acc"]*100:.1f}%) &amp; Hooked Syco (78.1%, p_holm=0.0003) at {sec["kl_reduction_vs_unprojected"]}x lower KL.</text>')

    # Panel B: Stage 4 7.61B Sub-Block Pivot (L12..L20)
    parts.append('<rect x="590" y="72" width="546" height="394" rx="10" class="card"/>')
    parts.append(f'<text x="608" y="98" class="h2">B. Stage 4: Two-Stage Pivot = {attr["mlp_abs_share_pct"]}% MLP vs. {attr["attn_abs_share_pct"]}% Attn (7.61B)</text>')
    parts.append('<text x="608" y="116" class="note">Step-by-step Verbal -&gt; Code zero-shot PairAcc jumps exclusively across MLP blocks (L15-L19)</text>')

    qx0, qy0, qw, qh = 640, 134, 474, 188
    parts.append(f'<rect x="{qx0}" y="{qy0}" width="{qw}" height="{qh}" fill="#0f172a" stroke="#334155"/>')
    for gy in (20, 40, 60, 80, 100):
        yy = qy0 + qh - (gy / 100.0) * qh
        parts.append(f'<line x1="{qx0}" y1="{yy:.1f}" x2="{qx0+qw}" y2="{yy:.1f}" stroke="#1e293b"/>')
        parts.append(f'<text x="{qx0-8}" y="{yy+4:.1f}" class="note" text-anchor="end">{gy}%</text>')

    # Plot M->C and V->C across all subblocks in trace
    n_sb = len(trace)
    mc_pts, vc_pts = [], []
    for i, row in enumerate(trace):
        x = qx0 + (i / max(n_sb - 1, 1)) * qw
        ym = qy0 + qh - row["zs_math_to_code"] * qh
        yv = qy0 + qh - row["zs_verbal_to_code"] * qh
        mc_pts.append((x, ym))
        vc_pts.append((x, yv))
        if row["kind"] == "post_mlp" and row["layer"] in (8, 12, 15, 17, 18, 19, 22):
            parts.append(f'<text x="{x:.1f}" y="{qy0+qh+14}" class="note" text-anchor="middle">L{row["layer"]}</text>')

    parts.append(f'<polyline fill="none" stroke="#38bdf8" stroke-width="2.4" points="{" ".join(f"{x:.1f},{y:.1f}" for x,y in mc_pts)}"/>')
    parts.append(f'<polyline fill="none" stroke="#a855f7" stroke-width="2.8" points="{" ".join(f"{x:.1f},{y:.1f}" for x,y in vc_pts)}"/>')
    for i, row in enumerate(trace):
        col = "#f59e0b" if row["kind"] == "post_mlp" else "#64748b"
        x, yv = vc_pts[i]
        parts.append(f'<circle cx="{x:.1f}" cy="{yv:.1f}" r="{3.6 if row["kind"]=="post_mlp" else 2.2}" fill="{col}"/>')
    parts.append('<text x="877" y="346" class="note" text-anchor="middle">Cyan: Math-&gt;Code (locks first L14) | Purple: Verbal-&gt;Code (snaps L15-L18 MLP, amber dots = post-MLP)</text>')

    # Buerger 2D + 35B C1 summary box
    parts.append('<rect x="608" y="362" width="510" height="88" rx="8" fill="#0f172a" stroke="#334155"/>')
    parts.append('<text x="622" y="382" class="h2" fill="#a855f7">Unified Key: Buerger 2D t_G (L19) &amp; 35B C1 Hub (1,920 .npy)</text>')
    parts.append(f'<text x="622" y="401" class="val" fill="#c084fc">L19 t_G: 100% Aff | 100% Neg | 100% Code | 95% GSM (cos={pol["cos_tG_with_code19"]:+.3f})</text>')
    parts.append(f'<text x="622" y="419" class="note">35B C1: M-&gt;C 85% (L12) -&gt; 100% (L27) | V-&gt;C 100% (L20) | t_P cos Code = {pol["cos_tP_with_code19"]:+.3f}</text>')
    parts.append('<text x="622" y="438" class="note">Part 4A Check: Constant-vec L19 steering gave HOLD on comparative margins -&gt; Frontier 1.</text>')
    parts.append('</svg>')
    (ASSETS / "ngpt_pareto_and_pivot_v22.svg").write_text("\n".join(parts), encoding="utf-8")


if __name__ == "__main__":
    build_fig1_sae_and_stepbeam()
    build_fig2_pareto_and_pivot()
    print("Generated docs/assets/signed_sae_and_stepbeam_v22.svg and docs/assets/ngpt_pareto_and_pivot_v22.svg")
