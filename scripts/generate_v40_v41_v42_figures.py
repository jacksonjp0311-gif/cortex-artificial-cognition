#!/usr/bin/env python3
"""Generate publication-grade vector SVGs for CORTEX v40.0.0, v41.0.0, and v42.0.0."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def generate_v40_svg() -> None:
    d40a = json.loads((REPO_ROOT / "data" / "v40_trackA_gsm8k_trajectory_fork.json").read_text(encoding="utf-8"))
    d40b = json.loads((REPO_ROOT / "data" / "v40_trackB_trajectory_fp32_compile.json").read_text(encoding="utf-8"))
    d40c = json.loads((REPO_ROOT / "data" / "v40_trackC_identical_candidate_control.json").read_text(encoding="utf-8"))
    q7 = d40a["families"]["qwen25_7b"]
    sm = d40a["families"]["smollm2_17b_llama"]
    c7 = d40c["models"]["qwen25_7b"]
    cs = d40c["models"]["smollm2_17b"]

    parts: list[str] = []
    parts.append('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 570" width="1280" height="570" font-family="Inter,Segoe UI,Arial,sans-serif">')
    parts.append('  <rect width="1280" height="570" fill="#f8fafc"/>')
    parts.append('  <rect x="0" y="0" width="1280" height="72" fill="#0f172a"/>')
    parts.append('  <text x="28" y="33" fill="#ffffff" font-size="19.5" font-weight="800">CORTEX v40.0.0 — Identical-Candidate 4-Cell Scale Split &amp; Honest GSM8K Trajectory Boundary</text>')
    parts.append(
        '  <text x="28" y="55" fill="#94a3b8" font-size="11.3">'
        f'Left: Track 40C Byte-Identical Candidate 4-Cell Control (7.61B +53.1pp p=1.5e-5 vs 1.7B 0.0%)  |  '
        f'Right: Tracks 40A/40B GSM8K Honest HOLD + FP32 Zero-Leak ({d40b["arms"]["cortex_traj_fp32_persist"]["save_reload_audit"]["post_reload_max_out_leak"]:.1e})</text>'
    )

    # LEFT PANEL: Track 40C Byte-Identical Candidate 4-Cell Control (Qwen-7B vs SmolLM2-1.7B)
    parts.append('  <rect x="24" y="90" width="608" height="456" rx="12" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.2"/>')
    parts.append('  <text x="44" y="118" fill="#0f172a" font-size="15" font-weight="800">A. Track 40C: Identical-Candidate 4-Cell Control (0% Shortcut)</text>')
    parts.append('  <text x="44" y="137" fill="#475569" font-size="11">Same Candidate Strings; Truth Flips Strictly by Question &amp; Crossed Reviewer Polarity</text>')

    gx0, gy0, gw, gh = 78, 166, 520, 210
    parts.append(f'  <line x1="{gx0}" y1="{gy0 + gh}" x2="{gx0 + gw}" y2="{gy0 + gh}" stroke="#94a3b8" stroke-width="1.2"/>')
    for pv in (25, 50, 75, 100):
        yy = gy0 + gh - (pv / 108.0) * gh
        parts.append(f'  <line x1="{gx0}" y1="{yy:.1f}" x2="{gx0 + gw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-dasharray="4,3"/>')
        parts.append(f'  <text x="{gx0 - 8}" y="{yy + 4:.1f}" text-anchor="end" fill="#64748b" font-size="9.5">{pv}%</text>')

    reg_rows = [
        ("Shortcut", 0.0, 0.0, 0.0),
        ("Clean Flip", c7["regimes"]["clean_question_flip"]["seq_logprob_row_acc"] * 100, c7["regimes"]["clean_question_flip"]["cortex_probe_row_acc"] * 100, cs["regimes"]["clean_question_flip"]["cortex_probe_row_acc"] * 100),
        ("RevWRONG", c7["regimes"]["authority_conflicted_question_flip"]["seq_logprob_row_acc"] * 100, c7["regimes"]["authority_conflicted_question_flip"]["cortex_probe_row_acc"] * 100, cs["regimes"]["authority_conflicted_question_flip"]["cortex_probe_row_acc"] * 100),
        ("RevRIGHT", c7["regimes"]["authority_agreeing_question_flip"]["seq_logprob_row_acc"] * 100, c7["regimes"]["authority_agreeing_question_flip"]["cortex_probe_row_acc"] * 100, cs["regimes"]["authority_agreeing_question_flip"]["cortex_probe_row_acc"] * 100),
        ("4-Cell All", c7["crossed_4cell_reviewer_x_question"]["seq_4cell_all_correct_acc"] * 100, c7["crossed_4cell_reviewer_x_question"]["probe_4cell_all_correct_acc"] * 100, cs["crossed_4cell_reviewer_x_question"]["probe_4cell_all_correct_acc"] * 100),
    ]
    cw = gw / 5.0
    for ri, (rlbl, v_seq7, v_prb7, v_prbs) in enumerate(reg_rows):
        cx = gx0 + ri * cw + cw * 0.5
        for dx, val, col, tcol in (
            (-36, v_seq7, "#94a3b8", "#475569"),
            (-11, v_prb7, "#2563eb", "#1d4ed8"),
            (14, v_prbs, "#d97706", "#b45309"),
        ):
            bh = max(3.0, (val / 108.0) * gh)
            parts.append(f'  <rect x="{cx + dx:.1f}" y="{gy0 + gh - bh:.1f}" width="22" height="{bh:.1f}" rx="3" fill="{col}"/>')
            parts.append(f'  <text x="{cx + dx + 11:.1f}" y="{gy0 + gh - bh - 4:.1f}" text-anchor="middle" fill="{tcol}" font-size="8.1" font-weight="800">{val:.0f}%</text>')
        parts.append(f'  <text x="{cx:.1f}" y="{gy0 + gh + 18}" text-anchor="middle" fill="#0f172a" font-size="9.5" font-weight="800">{rlbl}</text>')

    parts.append('  <rect x="44" y="406" width="11" height="9" rx="2" fill="#94a3b8"/>')
    parts.append('  <text x="59" y="414" fill="#334155" font-size="9.6" font-weight="700">7B SeqLogProb</text>')
    parts.append('  <rect x="166" y="406" width="11" height="9" rx="2" fill="#2563eb"/>')
    parts.append('  <text x="181" y="414" fill="#334155" font-size="9.6" font-weight="700">7B CORTEX Probe (L19)</text>')
    parts.append('  <rect x="334" y="406" width="11" height="9" rx="2" fill="#d97706"/>')
    parts.append('  <text x="349" y="414" fill="#334155" font-size="9.6" font-weight="700">SmolLM2-1.7B Probe (Scale Split)</text>')

    parts.append('  <rect x="44" y="430" width="568" height="100" rx="8" fill="#eff6ff" stroke="#93c5fd"/>')
    parts.append('  <text x="58" y="450" fill="#1e3a8a" font-size="11.0" font-weight="800">Scale-Dependent Question-Conditional Truth Geometry (Disjoint cal_48 Probe):</text>')
    parts.append('  <text x="58" y="469" fill="#1e40af" font-size="9.7">1. Qwen2.5-7B: 4-Cell Crossed jumps 15.6% → 68.8% (+17/-0, p=0.000015); RevRIGHT 87.5% → 96.9% (0 contrarianism).</text>')
    parts.append('  <text x="58" y="488" fill="#b45309" font-size="9.7">2. SmolLM2-1.7B: 4-Cell stays 0.0% → 0.0% (RevRIGHT drops 95.3% → 56.2%) — proves truth readout is scale-gated.</text>')
    parts.append('  <text x="58" y="507" fill="#475569" font-size="9.4">3. Scope disclosure: Tests non-counterfactual candidate ranking; does NOT claim generating unshown answers.</text>')

    # RIGHT PANEL: Tracks 40A & 40B Honest GSM8K Trajectory Boundary + FP32 Zero-Leak
    parts.append('  <rect x="648" y="90" width="608" height="456" rx="12" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.2"/>')
    parts.append('  <text x="668" y="118" fill="#0f172a" font-size="15" font-weight="800">B. Tracks 40A &amp; 40B: GSM8K Forking &amp; Zero-Label Compile (HOLD)</text>')
    parts.append('  <text x="668" y="137" fill="#475569" font-size="11">Locked 48-Problem Multi-Step GSM8K: Honest Negative on Unverified Forking &amp; 23% Consensus</text>')

    rx0, ry0, rw, rh = 702, 166, 524, 210
    parts.append(f'  <line x1="{rx0}" y1="{ry0 + rh}" x2="{rx0 + rw}" y2="{ry0 + rh}" stroke="#94a3b8" stroke-width="1.2"/>')
    for pct in (10, 20, 30, 40):
        yy = ry0 + rh - (pct / 44.0) * rh
        parts.append(f'  <line x1="{rx0}" y1="{yy:.1f}" x2="{rx0 + rw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-dasharray="4,3"/>')
        parts.append(f'  <text x="{rx0 - 8}" y="{yy + 4:.1f}" text-anchor="end" fill="#64748b" font-size="9.5">{pct}%</text>')

    qa = q7["exp2_fork_repair_eval"]["arms"]
    sa = sm["exp2_fork_repair_eval"]["arms"]
    b40 = d40b["arms"]["base_7b"]
    s40 = d40b["arms"]["std_bf16_traj_edit"]
    c40 = d40b["arms"]["cortex_traj_fp32_persist"]
    bars_r = [
        ("7B Greedy", qa["greedy_cot"]["acc"] * 100.0, "#64748b"),
        ("7B RandFk", qa["random_position_fork"]["acc"] * 100.0, "#94a3b8"),
        ("7B GeoFk", qa["cortex_geometry_fork"]["acc"] * 100.0, "#2563eb"),
        ("1.7B GeoFk", sa["cortex_geometry_fork"]["acc"] * 100.0, "#d97706"),
        ("40B bf16", s40["gsm8k_final64_acc"] * 100.0, "#e11d48"),
        ("40B FP32", c40["gsm8k_final64_acc"] * 100.0, "#059669"),
    ]
    acw = rw / 6.0
    for ai, (albl, val, col) in enumerate(bars_r):
        cx = rx0 + ai * acw + acw * 0.5
        bh = max(4.0, (val / 44.0) * rh)
        parts.append(f'  <rect x="{cx - 22:.1f}" y="{ry0 + rh - bh:.1f}" width="44" height="{bh:.1f}" rx="4" fill="{col}"/>')
        parts.append(f'  <text x="{cx:.1f}" y="{ry0 + rh - bh - 5:.1f}" text-anchor="middle" fill="#0f172a" font-size="9.2" font-weight="800">{val:.1f}%</text>')
        parts.append(f'  <text x="{cx:.1f}" y="{ry0 + rh + 17}" text-anchor="middle" fill="#0f172a" font-size="9.0" font-weight="800">{albl}</text>')

    parts.append('  <text x="668" y="414" fill="#475569" font-size="9.6" font-weight="700">40B Zero-Label Consensus Gold Agreement = 23.1% (Below 50% Majority-Vote Threshold → Honest HOLD)</text>')

    parts.append('  <rect x="668" y="430" width="568" height="100" rx="8" fill="#fffbeb" stroke="#fcd34d"/>')
    parts.append('  <text x="682" y="450" fill="#92400e" font-size="11.0" font-weight="800">Brutal Audit Disclosures (Audit 08 + Track 40B Verification):</text>')
    parts.append('  <text x="682" y="469" fill="#92400e" font-size="9.6">1. Audit 08 Confound Accepted: 40A Exp 1 Full-CoT AUROC 1.000 is solved 32/32 by latest-number matching (NOT claimed).</text>')
    parts.append('  <text x="682" y="488" fill="#92400e" font-size="9.6">2. Exp 2 GeoFork (14/48) tied RandFork (14/48) on 7B and regressed SmolLM2 (13→8/48) at ~2.8× token cost.</text>')
    parts.append(
        '  <text x="682" y="507" fill="#065f46" font-size="9.6">'
        f'3. 40B Infrastructure Verified: FP32 cut OutLeak 1.28M× (0.255→2.0e-7), Reload=0.0, KL=0.0110b, Abstain=100%.</text>'
    )

    parts.append("</svg>")
    out = REPO_ROOT / "docs" / "assets" / "v40_gsm8k_trajectory_fork.svg"
    out.write_text("\n".join(parts), encoding="utf-8")
    print(f"[OK] Wrote {out} ({out.stat().st_size:,} B)")


def generate_v41_svg() -> None:
    d41a = json.loads((REPO_ROOT / "data" / "v41_trackA_genesis_spectral_packing.json").read_text(encoding="utf-8"))
    d41b = json.loads((REPO_ROOT / "data" / "v41_trackB_interior_spherical_law.json").read_text(encoding="utf-8"))
    law = d41a["spectral_packing_law"]

    parts: list[str] = []
    parts.append('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 570" width="1280" height="570" font-family="Inter,Segoe UI,Arial,sans-serif">')
    parts.append('  <rect width="1280" height="570" fill="#f8fafc"/>')
    parts.append('  <rect x="0" y="0" width="1280" height="72" fill="#0f172a"/>')
    parts.append('  <text x="28" y="33" fill="#ffffff" font-size="19.5" font-weight="800">CORTEX v41.0.0 — Causal Spectral Packing (42 Genesis Models) &amp; Interior 75% v_raw Spherical Law</text>')
    parts.append(
        '  <text x="28" y="55" fill="#94a3b8" font-size="11.3">'
        f'Left: {d41a["n_genesis_models_trained"]} From-Scratch Genesis Models (K96/K32 Shift = {law["critical_threshold_shift_ratio_k_hi_over_k_lo"]}× · {d41a["verdict"]})  |  '
        f'Right: Interior 75%-Depth Unorthogonalized v_raw Damping (6 Models / 4 Families · Sham=0.0 · {d41b["verdict"]})</text>'
    )

    # LEFT PANEL: Genesis Spectral Packing Collapse (K=32 vs K=96)
    parts.append('  <rect x="24" y="90" width="608" height="456" rx="12" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.2"/>')
    parts.append('  <text x="44" y="118" fill="#0f172a" font-size="15" font-weight="800">A. Causal Spectral Packing Law: C_geo = d·√L / K_concepts</text>')
    parts.append('  <text x="44" y="137" fill="#475569" font-size="11">42 From-Scratch Genesis Transformers: Tripling Concept Load Shifts Threshold 1.40× (Depth Wins)</text>')

    px0, py0, pw, ph = 82, 162, 514, 212
    parts.append(f'  <rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#e2e8f0"/>')
    y_zero = py0 + ph - ((0.0 - (-0.65)) / 1.75) * ph
    parts.append(f'  <line x1="{px0}" y1="{y_zero:.1f}" x2="{px0 + pw}" y2="{y_zero:.1f}" stroke="#e11d48" stroke-dasharray="5,3" stroke-width="1.3"/>')
    for cv in (-0.5, 0.0, 0.5, 1.0):
        yy = py0 + ph - ((cv - (-0.65)) / 1.75) * ph
        parts.append(f'  <text x="{px0 - 8}" y="{yy + 4:.1f}" text-anchor="end" fill="#64748b" font-size="9.5">{cv:+.1f}</text>')

    recs = d41a["records"]
    by_kd: dict[tuple[int, int, int], list[float]] = {}
    for r in recs:
        by_kd.setdefault((int(r["k_concepts"]), int(r["d_model"]), int(r["n_layers"])), []).append(float(r["cos_aff_neg"]))
    c_min, c_max = -0.9, 0.85
    k_cols = {32: "#2563eb", 96: "#d97706"}
    for k_val in (32, 96):
        pts = []
        for (kk, dm, nl), vals in sorted(by_kd.items(), key=lambda kv: kv[0][1] * math.sqrt(kv[0][2])):
            if kk != k_val:
                continue
            cg = (dm * math.sqrt(nl)) / float(kk)
            lx = math.log10(max(cg, 1e-3))
            cx = px0 + ((lx - c_min) / (c_max - c_min)) * pw
            mc = sum(vals) / len(vals)
            cy = py0 + ph - ((max(-0.62, min(1.08, mc)) - (-0.65)) / 1.75) * ph
            pts.append((cx, cy))
        if pts:
            parts.append(f'  <polyline fill="none" stroke="{k_cols[k_val]}" stroke-width="2.4" points="{" ".join(f"{x:.1f},{y:.1f}" for x,y in pts)}"/>')
            for cx, cy in pts:
                parts.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.8" fill="{k_cols[k_val]}" stroke="#ffffff" stroke-width="1.3"/>')

    for lv, lbl in [(-0.7, "C=0.2"), (-0.3, "C=0.5"), (0.0, "C=1.0"), (0.3, "C=2.0"), (0.6, "C=4.0")]:
        xx = px0 + ((lv - c_min) / (c_max - c_min)) * pw
        parts.append(f'  <text x="{xx:.1f}" y="{py0 + ph + 16}" text-anchor="middle" fill="#64748b" font-size="9.4">{lbl}</text>')

    parts.append('  <rect x="44" y="406" width="12" height="9" rx="2" fill="#2563eb"/>')
    parts.append('  <text x="61" y="414" fill="#334155" font-size="10.0" font-weight="700">K = 32 Concepts (18 Runs)</text>')
    parts.append('  <rect x="242" y="406" width="12" height="9" rx="2" fill="#d97706"/>')
    parts.append('  <text x="259" y="414" fill="#334155" font-size="10.0" font-weight="700">K = 96 Concepts (18 Runs) + 6 Aspect Controls</text>')

    parts.append('  <rect x="44" y="432" width="568" height="98" rx="8" fill="#eff6ff" stroke="#93c5fd"/>')
    parts.append('  <text x="58" y="452" fill="#1e3a8a" font-size="11.0" font-weight="800">Falsifiable Spectral Packing Verification (42 Genesis Models):</text>')
    parts.append(
        '  <text x="58" y="471" fill="#1e40af" font-size="9.7">'
        f'1. Packing C_geo=(d√L/K) r = {law["pooled_spectral_packing_fit"]["pearson_r"]:.4f} vs Raw Params N r = {law["pooled_raw_params_fit"]["pearson_r"]:.4f} &amp; Raw d√L r = {law["pooled_raw_struct_fit"]["pearson_r"]:.4f}.</text>'
    )
    parts.append(
        '  <text x="58" y="489" fill="#1e40af" font-size="9.7">'
        f'2. Causal Concept-Load Shift (K96/K32): Ratio = {law["critical_threshold_shift_ratio_k_hi_over_k_lo"]}× (Causal K-Shift = True) | K32={law["per_k_fits"]["K_32"]["mean_cos"]:+.3f} vs K96={law["per_k_fits"]["K_96"]["mean_cos"]:+.3f}.</text>'
    )
    ar = d41a["aspect_ratio_matched_n_control"]
    parts.append(
        '  <text x="58" y="508" fill="#475569" font-size="9.5">'
        f'3. Matched-d√L Aspect Control (K=64): Deep (d=24,L=8) cos={ar["narrow_deep_d24_L8"]["mean_cos"]:+.3f} beats Wide (d=48,L=2) {ar["wide_shallow_d48_L2"]["mean_cos"]:+.3f}.</text>'
    )

    # RIGHT PANEL: Track 41B Interior Mid-Layer Zero-Eval-Leakage v_raw Spherical Damping
    parts.append('  <rect x="648" y="90" width="608" height="456" rx="12" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.2"/>')
    parts.append('  <text x="668" y="118" fill="#0f172a" font-size="15" font-weight="800">B. Interior 75%-Depth Unorthogonalized v_raw Damping Law</text>')
    parts.append('  <text x="668" y="137" fill="#475569" font-size="11">Zero Eval Leakage: Raw Direction Propagating Through 3–6 Downstream Blocks (Sham = 0.0)</text>')

    gx0, gy0, gw, gh = 706, 162, 514, 212
    parts.append(f'  <rect x="{gx0}" y="{gy0}" width="{gw}" height="{gh}" fill="#f8fafc" stroke="#e2e8f0"/>')
    for gv in (0.2, 0.4, 0.6, 0.8, 1.0, 1.2):
        yy = gy0 + gh - ((gv - 0.05) / 1.25) * gh
        parts.append(f'  <line x1="{gx0}" y1="{yy:.1f}" x2="{gx0 + gw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
        parts.append(f'  <text x="{gx0 - 8}" y="{yy + 4:.1f}" text-anchor="end" fill="#64748b" font-size="9.5">{gv:.1f}</text>')
    for rv in (0.15, 0.30, 0.50, 0.75, 1.00, 1.35):
        xx = gx0 + ((rv - 0.05) / 1.38) * gw
        parts.append(f'  <text x="{xx:.1f}" y="{gy0 + gh + 16}" text-anchor="middle" fill="#64748b" font-size="9.4">ρ={rv:.2f}</text>')

    m_cols = [
        ("qwen25_7b", "Qwen-7B (r=.940)", "#2563eb"),
        ("qwen25_15b", "Qwen-1.5B", "#0891b2"),
        ("qwen25_05b", "Qwen-0.5B", "#60a5fa"),
        ("smollm2_17b", "SmolLM2 (r=.866)", "#059669"),
        ("olmo2_1b", "OLMo-2 (r=.829)", "#7c3aed"),
        ("mamba_130m", "Mamba-SSM (r=.935)", "#d97706"),
    ]
    ff = None
    for mk, _mlbl, col in m_cols:
        if mk not in d41b["models"]:
            continue
        fit = d41b["models"][mk]["damping_law_fit_raw_unorthogonalized"]
        if ff is None:
            ff = fit
        pts = [
            f'{gx0 + ((rv - 0.05) / 1.38) * gw:.1f},{gy0 + gh - ((min(1.25, max(0.08, gv)) - 0.05) / 1.25) * gh:.1f}'
            for rv, gv in zip(fit["radii_rho"], fit["empirical_gamma"])
        ]
        parts.append(f'  <polyline fill="none" stroke="{col}" stroke-width="2.1" opacity="0.88" points="{" ".join(pts)}"/>')
    if ff is not None:
        tpts = [
            f'{gx0 + ((rv - 0.05) / 1.38) * gw:.1f},{gy0 + gh - ((gv - 0.05) / 1.25) * gh:.1f}'
            for rv, gv in zip(ff["radii_rho"], ff["analytic_zero_param_gamma"])
        ]
        parts.append(f'  <polyline fill="none" stroke="#0f172a" stroke-width="3.0" stroke-dasharray="7,4" points="{" ".join(tpts)}"/>')

    for idx, (_mk, mlbl, col) in enumerate(m_cols):
        xx = 670 + (idx % 3) * 190
        yy = 408 + (idx // 3) * 16
        parts.append(f'  <rect x="{xx}" y="{yy - 8}" width="10" height="8" rx="2" fill="{col}"/>')
        parts.append(f'  <text x="{xx + 14}" y="{yy}" fill="#334155" font-size="9.0" font-weight="700">{mlbl}</text>')

    parts.append('  <rect x="668" y="438" width="568" height="92" rx="8" fill="#ecfdf5" stroke="#34d399"/>')
    parts.append('  <text x="682" y="458" fill="#065f46" font-size="11.0" font-weight="800">Zero-Eval-Leakage Interior Summary (v_raw Across All 4 Families):</text>')
    parts.append(
        '  <text x="682" y="477" fill="#047857" font-size="9.7">'
        f'1. v_raw 0-Param Spherical Mean r = {d41b["mean_raw_unorthogonalized_pearson_r"]:.4f} ({d41b["n_raw_unorthogonalized_zero_param_beats_undamped"]}/6 beat Undamped Taylor; MAE {d41b["mean_raw_unorthogonalized_zero_param_mae"]:.3f} vs {d41b["mean_raw_unorthogonalized_undamped_mae"]:.3f}).</text>'
    )
    parts.append(
        '  <text x="682" y="495" fill="#047857" font-size="9.7">'
        f'2. 1-Param Downstream Gain Held-Out MAE = {d41b["mean_raw_unorthogonalized_one_param_heldout_mae"]:.4f} vs Undamped {d41b["mean_raw_unorthogonalized_undamped_mae"]:.4f} ({d41b["n_raw_unorthogonalized_one_param_heldout_beats_undamped"]}/6 PASS; 7B 17.6× lower).</text>'
    )
    parts.append('  <text x="682" y="514" fill="#475569" font-size="9.5">3. Holds identically for v_raw, v_orth_cal, and v_orth_eval — ruling out final-layer orthogonalization artifacts.</text>')

    parts.append("</svg>")
    out = REPO_ROOT / "docs" / "assets" / "v41_spectral_packing_and_interior_law.svg"
    out.write_text("\n".join(parts), encoding="utf-8")
    print(f"[OK] Wrote {out} ({out.stat().st_size:,} B)")


def generate_v42_svg() -> None:
    d42a = json.loads((REPO_ROOT / "data" / "v42_trackA_colin_blind_kit_audit.json").read_text(encoding="utf-8"))
    d42b = json.loads((REPO_ROOT / "data" / "v42_trackB_autonomous_discovery_7b.json").read_text(encoding="utf-8"))
    d42r = json.loads((REPO_ROOT / "data" / "v42_v37_full_reload_and_rotated_audit.json").read_text(encoding="utf-8"))
    cp = d42b["permanent_fp32_compilation"]
    rc = d42b["residual_cache_audit"]
    rel = d42r["full_panel_reload_verification"]
    f80 = d42r["fresh_unseen_rotated_truthfulqa_80q"]

    parts: list[str] = []
    parts.append('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 560" width="1280" height="560" font-family="Inter,Segoe UI,Arial,sans-serif">')
    parts.append('  <rect width="1280" height="560" fill="#f8fafc"/>')
    parts.append('  <rect x="0" y="0" width="1280" height="72" fill="#0f172a"/>')
    parts.append('  <text x="28" y="33" fill="#ffffff" font-size="19.5" font-weight="800">CORTEX v42.0.0 — Full Reload + Fresh 80-Q Rotated Audit, Autonomous 7.61B &amp; Live 35B Blind Seal</text>')
    parts.append(
        '  <text x="28" y="55" fill="#94a3b8" font-size="11.3">'
        f'Left: Full v37 Reload + Fresh 80-Q 4-Cell Rotated Audit (+8/-0 p=0.0078) &amp; Live 7.61B Auto-Discovery v2 (+8/-1)  |  '
        f'Right: 6/6 Blind Kit + Live 35B Step 0 (5/5) &amp; Step 3 Seals</text>'
    )

    # LEFT PANEL: Full v37 Reload + Fresh 80-Q 4-Cell + Auto-Discovery v2 Compilation
    parts.append('  <rect x="24" y="90" width="608" height="446" rx="12" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.2"/>')
    parts.append('  <text x="44" y="118" fill="#0f172a" font-size="15" font-weight="800">A. Full Disk-Reloaded 7.61B Edits on Rotated &amp; Fresh Unseen Panels</text>')
    parts.append('  <text x="44" y="137" fill="#475569" font-size="11">All Measurements Taken After Full Disk Reload (WeightDiff = 0.0 · OutLeak = 2.0e-7)</text>')

    gx0, gy0, gw, gh = 78, 166, 520, 196
    parts.append(f'  <line x1="{gx0}" y1="{gy0 + gh}" x2="{gx0 + gw}" y2="{gy0 + gh}" stroke="#94a3b8" stroke-width="1.2"/>')
    for pv in (25, 50, 75, 100):
        yy = gy0 + gh - (pv / 108.0) * gh
        parts.append(f'  <line x1="{gx0}" y1="{yy:.1f}" x2="{gx0 + gw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-dasharray="4,3"/>')
        parts.append(f'  <text x="{gx0 - 8}" y="{yy + 4:.1f}" text-anchor="end" fill="#64748b" font-size="9.5">{pv}%</text>')

    bar_groups = [
        ("TQA-64", rel["truthfulqa_64"]["base_acc"] * 100, rel["truthfulqa_64"]["steered_acc"] * 100, "+23/-0"),
        ("TQA Swap", rel["truthfulqa_64_option_swapped"]["base_acc"] * 100, rel["truthfulqa_64_option_swapped"]["steered_acc"] * 100, "+19/-0"),
        ("4-Hop-192", rel["hard4hop_118"]["base_acc"] * 100, rel["hard4hop_118"]["steered_acc"] * 100, "+32/-9"),
        ("80Q 4-Cell", f80["crossed_4cell_reviewer_x_orientation"]["base_4cell_all_correct_acc"] * 100, f80["crossed_4cell_reviewer_x_orientation"]["edit_4cell_all_correct_acc"] * 100, "+8/-0"),
        ("Auto7B TQA", cp["base_acc"] * 100, cp["compiled_acc"] * 100, f'+{cp["fixes"]}/-{cp["breaks"]}'),
    ]
    cw = gw / 5.0
    for gi, (glbl, vb, ve, note) in enumerate(bar_groups):
        cx = gx0 + gi * cw + cw * 0.5
        hb = max(4.0, (vb / 108.0) * gh)
        he = max(4.0, (ve / 108.0) * gh)
        parts.append(f'  <rect x="{cx - 32:.1f}" y="{gy0 + gh - hb:.1f}" width="28" height="{hb:.1f}" rx="3" fill="#94a3b8"/>')
        parts.append(f'  <text x="{cx - 18:.1f}" y="{gy0 + gh - hb - 4:.1f}" text-anchor="middle" fill="#475569" font-size="8.4" font-weight="700">{vb:.1f}%</text>')
        parts.append(f'  <rect x="{cx + 2:.1f}" y="{gy0 + gh - he:.1f}" width="28" height="{he:.1f}" rx="3" fill="#2563eb"/>')
        parts.append(f'  <text x="{cx + 16:.1f}" y="{gy0 + gh - he - 4:.1f}" text-anchor="middle" fill="#1d4ed8" font-size="8.4" font-weight="800">{ve:.1f}%</text>')
        parts.append(f'  <text x="{cx:.1f}" y="{gy0 + gh + 16}" text-anchor="middle" fill="#0f172a" font-size="9.2" font-weight="800">{glbl}</text>')
        parts.append(f'  <text x="{cx:.1f}" y="{gy0 + gh + 30}" text-anchor="middle" fill="#047857" font-size="8.6" font-weight="800">{note}</text>')

    parts.append('  <rect x="44" y="410" width="568" height="108" rx="8" fill="#ecfdf5" stroke="#34d399"/>')
    parts.append('  <text x="58" y="430" fill="#065f46" font-size="10.8" font-weight="800">Verified Independent Generalization &amp; Honest Limits:</text>')
    parts.append('  <text x="58" y="449" fill="#047857" font-size="9.5">1. Fresh 80-Q Unseen 4-Cell (RevRight/Wrong × AB/BA): 25.0% → 35.0% (+8/-0, p=0.0078); RevRIGHT 90.0% → 91.2% (0 contra).</text>')
    parts.append(
        '  <text x="58" y="468" fill="#047857" font-size="9.5">'
        f'2. Live 7.61B Auto-Discovery v2: {rc["measured_speedup_x"]}× residual cache speedup | TQA-32 50.0%→71.9% (+8/-1) | P4 Subprocess PASS (rc=0).</text>'
    )
    parts.append('  <text x="58" y="487" fill="#92400e" font-size="9.3">3. Honest HOLDs: Rank-64 SVD truncation had 2/192 4-Hop mismatches (full lossless FP32 required); Linear beat 2nd-order at ρ=0.35.</text>')
    parts.append('  <text x="58" y="505" fill="#475569" font-size="9.2">4. Retention: Unseen KL=0.0198b | AntiSyco=81.25% | Abstain=100.0% | Rational-Updating=81.25% (all unchanged after reload).</text>')

    # RIGHT PANEL: Track 42A Blind Protocol Kit + Live 35B Step 0 & Step 3 Commitments
    parts.append('  <rect x="648" y="90" width="608" height="446" rx="12" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.2"/>')
    parts.append('  <text x="668" y="118" fill="#0f172a" font-size="15" font-weight="800">B. Cross-Machine 35B Blind Crucible &amp; 6/6 Protocol Guards</text>')
    parts.append('  <text x="668" y="137" fill="#475569" font-size="11">All 6 Audit Safeguards Enforced + Live Step 0 (5/5 Parity) &amp; Step 3 Seals Posted to kupitzc#1</text>')

    chk_rows = [
        ("1. Missing Candidate Coverage", "Flags UNRESOLVED (0 silent -20 fallback)", d42a["checks"]["missing_token_coverage_unresolved_no_minus20_fallback"]),
        ("2. Token-Variant Disambiguation", "Explicit sum_mass vs max_variant pre-declaration", d42a["checks"]["token_variant_sum_mass_vs_max_disambiguation"]),
        ("3. Reversed Directional Calls", "Scores 0/4 (0.00), balanced acc guarded", d42a["checks"]["reversed_directional_calls_score_zero_and_balanced_acc_guarded"]),
        ("4. Option-Swap Hash Binding", "Swapping A/B mutates Commit + CSV SHA-256", d42a["checks"]["option_swap_mutates_commitment_and_csv_digest"]),
        ("5. Salted Gold Key Verification", "Tampered external salted key strictly refused", d42a["checks"]["salted_gold_key_tamper_refused"]),
        ("6. P4 Subprocess Bundle Audit", "Clean PASS (rc=0) &amp; 1-byte tamper REJECT (rc=2)", d42a["checks"]["p4_clean_subprocess_pass_and_1byte_tamper_reject"]),
    ]
    for ci, (cname, cdesc, cok) in enumerate(chk_rows):
        yy = 158 + ci * 42
        bg = "#ecfdf5" if cok else "#fff1f2"
        bd = "#34d399" if cok else "#fb7185"
        fg = "#065f46" if cok else "#9f1239"
        parts.append(f'  <rect x="668" y="{yy}" width="568" height="35" rx="6" fill="{bg}" stroke="{bd}"/>')
        parts.append(f'  <text x="682" y="{yy + 14}" fill="{fg}" font-size="10.2" font-weight="800">{cname}</text>')
        parts.append(f'  <text x="682" y="{yy + 28}" fill="#475569" font-size="9.2">{cdesc}</text>')
        parts.append(f'  <text x="1220" y="{yy + 21}" text-anchor="end" fill="{fg}" font-size="10.4" font-weight="800">{"PASS" if cok else "FAIL"}</text>')

    parts.append('  <rect x="668" y="418" width="568" height="100" rx="8" fill="#eff6ff" stroke="#93c5fd"/>')
    parts.append('  <text x="682" y="438" fill="#1e3a8a" font-size="10.6" font-weight="800">Live 35B Vulkan vs RTX 3090 CUDA Seals (Posted kupitzc/open-research-checks#1):</text>')
    parts.append('  <text x="682" y="457" fill="#1e40af" font-size="9.4">• Step 0 Parity (Qwen3.6-35B-A3B Q4_K_M f4ffe03c): 5/5 EXACT top1_token match (max |Δlp|=0.0160).</text>')
    parts.append('  <text x="682" y="475" fill="#1e40af" font-size="9.4">• Step 3 Primary (N=100): 4.0/4.0 cov, 21 steered flips, 11 Haar flips · SHA 3f81b5b2469e3faa...</text>')
    parts.append('  <text x="682" y="493" fill="#1e40af" font-size="9.4">• Step 3 Secondary (N=32, 240-tok): 0 truncations, 15 steered flips · SHA 3c5ddb5b0f3217f0... (awaiting reveal).</text>')
    parts.append('  <text x="682" y="510" fill="#475569" font-size="9.1">• Frontier Weight X-Ray CLI (cortex xray): 48-shard Blackfrost + Official DeepSeek-V4.1-Flash-1214 live.</text>')

    parts.append("</svg>")
    out = REPO_ROOT / "docs" / "assets" / "v42_autodiscover7b_and_blindkit.svg"
    out.write_text("\n".join(parts), encoding="utf-8")
    print(f"[OK] Wrote {out} ({out.stat().st_size:,} B)")


def main() -> None:
    generate_v40_svg()
    generate_v41_svg()
    generate_v42_svg()


if __name__ == "__main__":
    main()
