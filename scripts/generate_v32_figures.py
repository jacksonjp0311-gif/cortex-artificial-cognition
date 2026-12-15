#!/usr/bin/env python3
"""Generate publication-grade vector SVG for CORTEX v32.0.0 (Track 32A + Track 32B)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cortex_lab.predictor import fit_damped_second_order_gamma
from cortex_lab.crucible import paired_sign_flip_p


def main() -> None:
    d32a = json.loads((REPO_ROOT / "data" / "v32_trackA_crossarch_curvature.json").read_text(encoding="utf-8"))
    d32b = json.loads((REPO_ROOT / "data" / "v32_trackB_second_order_predictor_7b.json").read_text(encoding="utf-8"))

    models = d32a["models"]
    arch_rows = [
        ("qwen25_15b_prenorm", "Qwen2.5-1.5B", "Pre-Norm Transformer"),
        ("smollm2_17b_llama", "SmolLM2-1.7B", "Llama Transformer"),
        ("olmo2_1b_postnorm", "OLMo-2-1B", "Post-Norm + QK-Norm"),
        ("mamba_130m_ssm", "Mamba-130M", "Pure SSM (0 Attn)"),
    ]

    op_colors = [
        ("rmsnorm", "RMSNorm", "#2563eb"),
        ("self_attn_or_ssm", "Attn / SSM", "#0891b2"),
        ("swiglu_mult", "SwiGLU Mult", "#7c3aed"),
        ("log_softmax", "Log-Softmax", "#64748b"),
        ("swiglu_silu", "SiLU (Last)", "#f59e0b"),
    ]

    # Track 32B numbers + disjoint-calibrated damped diagnostic
    s32b = d32b["summary"]
    items = d32b["items"]
    dmp = fit_damped_second_order_gamma(items[:32], items[32:])
    p_dmp_bi = paired_sign_flip_p(dmp["_se1_bidir"], dmp["_se2_damped_bidir"], n_perm=20000, seed=3201)
    p_dmp_pos = paired_sign_flip_p(dmp["_se1_pos"], dmp["_se2_damped_pos"], n_perm=20000, seed=3202)

    parts: list[str] = []
    parts.append('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 570" width="1280" height="570" font-family="Inter,Segoe UI,Arial,sans-serif">')
    parts.append('  <rect width="1280" height="570" fill="#f8fafc"/>')

    # Header band
    parts.append('  <rect x="0" y="0" width="1280" height="72" fill="#0f172a"/>')
    parts.append('  <text x="28" y="33" fill="#ffffff" font-size="20" font-weight="800">CORTEX v32.0.0 — 4-Architecture Curvature Law (PASS) &amp; 7.61B 2nd-Order Predictor</text>')
    parts.append(
        '  <text x="28" y="56" fill="#94a3b8" font-size="12.5">'
        'Left: Track 32A 4-Arch Operator Remainder &amp; Even-Curvature Universality (4/4 Closure r&gt;=0.99, 0/13 Bias Flips, PASS)  |  '
        'Right: Track 32B 7.61B 2nd-Order H_vv (Pre-Reg Undamped HOLD + Saturation Damping Discovery)</text>'
    )

    # =========================================================================
    # LEFT PANEL: Track 32A 4-Architecture Universality
    # =========================================================================
    parts.append('  <rect x="24" y="90" width="608" height="456" rx="12" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.2"/>')
    parts.append('  <text x="44" y="118" fill="#0f172a" font-size="15.5" font-weight="800">A. 4-Architecture Operator Remainder &amp; Even Curvature (N=64 Clean)</text>')
    parts.append('  <text x="44" y="137" fill="#475569" font-size="11.5">Stacked |r_k| share across Qwen, Llama, Post-Norm OLMo-2 &amp; Pure-SSM Mamba  |  Right: Even E(v) % &amp; Closure r</text>')

    # Legend Left
    lx = 44
    for _, lbl, col in op_colors:
        parts.append(f'  <rect x="{lx}" y="150" width="11" height="10" rx="2" fill="{col}"/>')
        parts.append(f'  <text x="{lx + 15}" y="159" fill="#334155" font-size="10.5" font-weight="600">{lbl}</text>')
        lx += 98 if len(lbl) > 8 else 86

    bar_x = 186
    bar_w = 296
    y_start = 188
    row_step = 66
    for idx, (ak, title, sub) in enumerate(arch_rows):
        m = models[ak]
        ops = m["operator_summary"]
        oe = m["odd_even_curvature"]
        y = y_start + idx * row_step

        parts.append(f'  <text x="44" y="{y + 12}" fill="#0f172a" font-size="12.5" font-weight="800">{title}</text>')
        parts.append(f'  <text x="44" y="{y + 28}" fill="#64748b" font-size="10.5">{sub}</text>')

        # Stacked operator abs share bar
        cx = float(bar_x)
        for ok, _, col in op_colors:
            pct = float(ops[ok]["abs_share_pct"])
            if pct <= 0.01:
                continue
            seg_w = (pct / 100.0) * bar_w
            parts.append(f'  <rect x="{cx:.1f}" y="{y}" width="{max(seg_w, 2.0):.1f}" height="28" fill="{col}" rx="2"/>')
            if seg_w >= 34:
                parts.append(f'  <text x="{cx + seg_w / 2:.1f}" y="{y + 18}" text-anchor="middle" fill="#ffffff" font-size="10" font-weight="800">{pct:.0f}%</text>')
            cx += seg_w

        # Right metrics badge (Even % + Closure r)
        ev_pct = float(oe["even_error_share_pct"])
        cl_r = float(m["closure_r"])
        parts.append(f'  <rect x="492" y="{y - 2}" width="122" height="32" rx="6" fill="#f8fafc" stroke="#cbd5e1"/>')
        parts.append(f'  <text x="553" y="{y + 12}" text-anchor="middle" fill="#1e3a8a" font-size="11" font-weight="800">Even {ev_pct:.1f}%</text>')
        parts.append(f'  <text x="553" y="{y + 25}" text-anchor="middle" fill="#047857" font-size="10" font-weight="700">r={cl_r:.4f}</text>')

        # Sub-caption under bar
        silu_pct = float(ops["swiglu_silu"]["abs_share_pct"])
        norm_pct = float(ops["rmsnorm"]["abs_share_pct"])
        if ak == "mamba_130m_ssm":
            note = f"Exact float32 residual=0.00000 | RMSNorm #1 ({norm_pct:.1f}%) + SSM ({ops['self_attn_or_ssm']['abs_share_pct']:.1f}%) | Bias flips: 0/4"
        else:
            note = f"RMSNorm {norm_pct:.1f}% | SiLU dead last ({silu_pct:.1f}%, p=5e-5 vs Norm) | Bias flips: 0/3"
        parts.append(f'  <text x="{bar_x}" y="{y + 44}" fill="#475569" font-size="10">{note}</text>')

    # Takeaway box Left
    parts.append('  <rect x="44" y="458" width="570" height="72" rx="8" fill="#eff6ff" stroke="#93c5fd"/>')
    parts.append('  <text x="58" y="478" fill="#1e3a8a" font-size="11.5" font-weight="800">Architecture-Universal Law (4/4 PASS): Even Curvature E(v) Dominates Every Family!</text>')
    parts.append('  <text x="58" y="496" fill="#1e40af" font-size="10.8">OLMo-2 Post-Norm lifts RMSNorm share +8.3% (35.3%); Pure-SSM Mamba closes at exact r=1.00000</text>')
    parts.append('  <text x="58" y="513" fill="#1e40af" font-size="10.8">(RMSNorm #1 at 39.3%). 3/3 Transformers put SiLU dead last; Frozen output bias reproduces 0/13 flips.</text>')

    # =========================================================================
    # RIGHT PANEL: Track 32B 7.61B 2nd-Order Predictor & Saturation Damping
    # =========================================================================
    parts.append('  <rect x="648" y="90" width="608" height="456" rx="12" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.2"/>')
    parts.append('  <text x="668" y="118" fill="#0f172a" font-size="15.5" font-weight="800">B. 7.61B 2nd-Order Curvature Predictor (H_vv, N=96, eps=0.20)</text>')
    parts.append(
        f'  <text x="668" y="137" fill="#475569" font-size="11.5">'
        f'r(pred_dm, act_dm): {s32b["r_dm_first_order"]:.3f} -&gt; {s32b["r_dm_second_order"]:.3f}  |  '
        f'r(0.5*H_vv, E(v)) = +{s32b["r_pred_even_vs_actual_even"]:.3f}  |  '
        f'Flip Recall: 50.0% -&gt; 83.3%</text>'
    )

    # Bar chart comparing Bidir MSE & Pos MSE across: 1st-Order, 2nd-Order Undamped (Pre-Reg HOLD), 2nd-Order Damped (32->64 Expl.)
    gx0, gy0, gw, gh = 708, 174, 520, 198
    parts.append(f'  <line x1="{gx0}" y1="{gy0 + gh}" x2="{gx0 + gw}" y2="{gy0 + gh}" stroke="#94a3b8" stroke-width="1.2"/>')
    max_mse = 0.035
    for val in (0.0, 0.01, 0.02, 0.03):
        yy = gy0 + gh - (val / max_mse) * gh
        parts.append(f'  <line x1="{gx0}" y1="{yy:.1f}" x2="{gx0 + gw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-dasharray="4,3"/>')
        parts.append(f'  <text x="{gx0 - 8}" y="{yy + 4:.1f}" text-anchor="end" fill="#64748b" font-size="10">{val:.2f}</text>')

    # Legend Right
    parts.append('  <rect x="708" y="152" width="12" height="10" rx="2" fill="#94a3b8"/>')
    parts.append('  <text x="725" y="161" fill="#334155" font-size="10.8" font-weight="600">1st-Order Tangent</text>')
    parts.append('  <rect x="854" y="152" width="12" height="10" rx="2" fill="#f59e0b"/>')
    parts.append('  <text x="871" y="161" fill="#334155" font-size="10.8" font-weight="600">2nd-Order Undamped (Pre-Reg HOLD)</text>')
    parts.append('  <rect x="1086" y="152" width="12" height="10" rx="2" fill="#059669"/>')
    parts.append('  <text x="1103" y="161" fill="#334155" font-size="10.8" font-weight="600">Damped (g=0.70)</text>')

    groups = [
        (
            "Pre-Reg N=96 Pos MSE",
            s32b["mse_pos_first_order"],
            s32b["mse_pos_second_order"],
            None,
            f"-{s32b['mse_pos_reduction_pct']:.1f}% (p_h=0.063)",
        ),
        (
            "Pre-Reg N=96 Bidir MSE",
            s32b["mse_bidir_first_order"],
            s32b["mse_bidir_second_order"],
            None,
            f"-{s32b['mse_bidir_reduction_pct']:.1f}% (HOLD)",
        ),
        (
            "Disjoint 32->64 Pos MSE",
            dmp["mse_pos_first_order"],
            dmp["mse_pos_undamped_second_order"],
            dmp["mse_pos_damped_second_order"],
            f"-{dmp['mse_pos_damped_reduction_pct']:.1f}% (p={p_dmp_pos:.4f})",
        ),
        (
            "Disjoint 32->64 Bidir MSE",
            dmp["mse_bidir_first_order"],
            dmp["mse_bidir_undamped_second_order"],
            dmp["mse_bidir_damped_second_order"],
            f"-{dmp['mse_bidir_damped_reduction_pct']:.1f}% (p={p_dmp_bi:.4f})",
        ),
    ]

    grp_w = gw / len(groups)
    for gidx, (glbl, v1, v2u, v2d, sub_txt) in enumerate(groups):
        cx = gx0 + gidx * grp_w + grp_w * 0.5
        vals = [(v1, "#94a3b8", -32 if v2d is not None else -18), (v2u, "#f59e0b", -4 if v2d is not None else 12)]
        if v2d is not None:
            vals.append((v2d, "#059669", 24))
        bw = 24 if v2d is not None else 28
        for vv, col, dx in vals:
            bh = min((vv / max_mse) * gh, gh)
            parts.append(f'  <rect x="{cx + dx - bw / 2:.1f}" y="{gy0 + gh - bh:.1f}" width="{bw}" height="{bh:.1f}" rx="4" fill="{col}"/>')
            parts.append(f'  <text x="{cx + dx:.1f}" y="{gy0 + gh - bh - 4:.1f}" text-anchor="middle" fill="#0f172a" font-size="9.2" font-weight="700">{vv:.4f}</text>')
        parts.append(f'  <text x="{cx:.1f}" y="{gy0 + gh + 16}" text-anchor="middle" fill="#0f172a" font-size="10.2" font-weight="700">{glbl}</text>')
        scol = "#047857" if v2d is not None else "#b45309"
        parts.append(f'  <text x="{cx:.1f}" y="{gy0 + gh + 31}" text-anchor="middle" fill="{scol}" font-size="9.8" font-weight="700">{sub_txt}</text>')

    # Key metrics strip
    parts.append('  <rect x="668" y="416" width="570" height="32" rx="6" fill="#f8fafc" stroke="#e2e8f0"/>')
    parts.append(
        '  <text x="953" y="436" text-anchor="middle" fill="#334155" font-size="10.8" font-weight="700">'
        'Zero Full-Step Lookahead (eps=0.20)  |  Blind Flips: 3/6 -&gt; 5/6 (F1 0.46 -&gt; 0.63)  |  Frozen Bias Flips: 0/4</text>'
    )

    # Takeaway box Right
    parts.append('  <rect x="668" y="458" width="570" height="72" rx="8" fill="#fffbeb" stroke="#fcd34d"/>')
    parts.append('  <text x="682" y="478" fill="#92400e" font-size="11.5" font-weight="800">Saturation Physics Discovery (Honest Pre-Reg HOLD -&gt; Damped Curvature Law):</text>')
    parts.append('  <text x="682" y="496" fill="#78350f" font-size="10.8">Origin Hessian H_vv tracks true even curvature (r=+0.741) but overshoots finite-step RMSNorm</text>')
    parts.append(
        f'  <text x="682" y="513" fill="#78350f" font-size="10.8">'
        f'saturation 1.27x. Fitting 1 disjoint damping scalar (g={dmp["fitted_gamma"]:.3f}) cuts Bidir MSE -{dmp["mse_bidir_damped_reduction_pct"]:.1f}% (p={p_dmp_bi:.4f}).</text>'
    )

    parts.append("</svg>")
    out_svg = REPO_ROOT / "docs" / "assets" / "v32_crossarch_and_second_order.svg"
    out_svg.write_text("\n".join(parts), encoding="utf-8")
    print(f"[OK] Wrote {out_svg} ({out_svg.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
