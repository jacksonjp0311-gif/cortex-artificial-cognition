#!/usr/bin/env python3
"""Generate publication-grade vector SVG for CORTEX v36.0.0 (Track 36A + Track 36B)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def main() -> None:
    d36a = json.loads((REPO_ROOT / "data" / "v36_trackA_multihop_causal_bridge.json").read_text(encoding="utf-8"))
    d36b = json.loads((REPO_ROOT / "data" / "v36_trackB_bridged_fp32_compile.json").read_text(encoding="utf-8"))

    q7 = d36a["families"]["qwen25_7b"]
    sm = d36a["families"]["smollm2_17b_llama"]
    qc = q7["matched_odd_curvature_audit"]["arms"]
    qcd = q7["matched_odd_curvature_audit"]["matched_odd_decision"]
    qfc = q7["multi_radius_flip_forecast_vs_donor"]["pooled_all_radii"]["predictors"]
    sfc1 = sm["multi_radius_flip_forecast_vs_donor"]["by_radius"]["alpha_1.00"]["predictors"]

    arms_b = d36b["arms"]
    b7 = arms_b["base_7b"]
    qs = arms_b["base_2pass_qswap_ref"]
    st = arms_b["std_bf16_bridged"]
    ml = arms_b["cortex_mlp_fp32_persist"]
    br = arms_b["cortex_bridged_fp32_persist"]
    sr = br["save_reload_audit"]
    tr = br["training_and_leak_audit"]

    parts: list[str] = []
    parts.append('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 610" width="1280" height="610" font-family="Inter,Segoe UI,Arial,sans-serif">')
    parts.append('  <rect width="1280" height="610" fill="#f8fafc"/>')

    # Header band
    parts.append('  <rect x="0" y="0" width="1280" height="74" fill="#0f172a"/>')
    parts.append('  <text x="28" y="33" fill="#ffffff" font-size="19.5" font-weight="800">CORTEX v36.0.0 — Matched-Odd Curvature Flattening, Multi-Radius Flip Forecast &amp; Bridged L24..L27 FP32</text>')
    parts.append(
        '  <text x="28" y="57" fill="#94a3b8" font-size="11.5">'
        'Left: Track 36A Un-Confounded OrthFlat (-87.2% |E| vs Scalar Control, +45.3% |O|, p=5e-5) &amp; 2nd-Order Forecast (3.73x-14.5x vs Donor)  |  '
        f'Right: Track 36B Bridged Head-Sparse Attn + MLP FP32 (Reload Leak {sr["post_reload_max_out_leak"]:.1e}, 24/28 Frozen=0.0)</text>'
    )

    # =========================================================================
    # LEFT PANEL: Track 36A Matched-Odd Curvature + Multi-Radius Forecast
    # =========================================================================
    parts.append('  <rect x="24" y="92" width="608" height="494" rx="12" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.2"/>')
    parts.append('  <text x="44" y="120" fill="#0f172a" font-size="15" font-weight="800">A. Track 36A: Matched-Odd Curvature &amp; Multi-Radius Forecast (bs=1)</text>')
    parts.append('  <text x="44" y="139" fill="#475569" font-size="11">Dual-Family 3-Hop Disjoint Suite (Sham=5e-7) | Resolves v35.0.1 Hessian Confound &amp; Donor Rule</text>')

    # Sub-panel 1: 7.61B Matched-Odd Curvature Flattening (|O| vs |E|)
    parts.append('  <text x="44" y="163" fill="#1e3a8a" font-size="11.2" font-weight="800">1. Qwen2.5-7B Un-Confounded Curvature Flattening (Q_sharp_perp ⊥ g0 · 3.29% energy cut):</text>')
    parts.append('  <rect x="44" y="170" width="10" height="9" rx="2" fill="#2563eb"/>')
    parts.append('  <text x="58" y="178" fill="#334155" font-size="9.8" font-weight="700">Odd Signal |O(v)| (Higher = Stronger Control)</text>')
    parts.append('  <rect x="308" y="170" width="10" height="9" rx="2" fill="#e11d48"/>')
    parts.append('  <text x="322" y="178" fill="#334155" font-size="9.8" font-weight="700">Even Curvature |E(v)| (Lower = Flatter)</text>')

    curv_rows = [
        ("Raw Vector v", qc["raw_v"]["mean_abs_odd"], qc["raw_v"]["mean_abs_even"], f"SNR {qc['raw_v']['odd_even_snr']:.2f}x"),
        ("Matched-Odd Scalar", qc["scalar_shrink_matched_odd"]["mean_abs_odd"], qc["scalar_shrink_matched_odd"]["mean_abs_even"], f"SNR {qc['scalar_shrink_matched_odd']['odd_even_snr']:.2f}x (Null)"),
        ("CORTEX OrthFlat", qc["orth_flat_matched_odd"]["mean_abs_odd"], qc["orth_flat_matched_odd"]["mean_abs_even"], f"SNR {qc['orth_flat_matched_odd']['odd_even_snr']:.2f}x (-87.2%!)"),
    ]
    bx0, bw = 172, 260
    max_c = 1.45
    for idx, (lbl, o_v, e_v, snr_s) in enumerate(curv_rows):
        y = 188 + idx * 36
        wo = max(4.0, (o_v / max_c) * bw)
        we = max(4.0, (e_v / max_c) * bw)
        parts.append(f'  <text x="44" y="{y + 18}" fill="#0f172a" font-size="10.8" font-weight="800">{lbl}</text>')
        parts.append(f'  <rect x="{bx0}" y="{y + 2}" width="{bw}" height="12" rx="2" fill="#f1f5f9"/>')
        parts.append(f'  <rect x="{bx0}" y="{y + 2}" width="{wo:.1f}" height="12" rx="2" fill="#2563eb"/>')
        parts.append(f'  <text x="{bx0 + wo + 5:.1f}" y="{y + 11.5}" fill="#1d4ed8" font-size="9.5" font-weight="800">|O|={o_v:.3f}</text>')
        parts.append(f'  <rect x="{bx0}" y="{y + 16}" width="{bw}" height="12" rx="2" fill="#f1f5f9"/>')
        e_col = "#059669" if "OrthFlat" in lbl else "#e11d48"
        parts.append(f'  <rect x="{bx0}" y="{y + 16}" width="{we:.1f}" height="12" rx="2" fill="{e_col}"/>')
        parts.append(f'  <text x="{bx0 + we + 5:.1f}" y="{y + 25.5}" fill="{e_col}" font-size="9.5" font-weight="800">|E|={e_v:.3f}</text>')
        parts.append(f'  <text x="514" y="{y + 19}" fill="{e_col if "OrthFlat" in lbl else "#475569"}" font-size="9.8" font-weight="800">{snr_s}</text>')

    # Sub-panel 2: Multi-Radius Flip Forecast MAE vs 1-Unit Donor
    parts.append('  <text x="44" y="312" fill="#1e3a8a" font-size="11.2" font-weight="800">2. Qwen2.5-7B Multi-Radius Forecast MAE (N=320, α∈{0.15, 0.40, 0.75, 1.00} · Lower = Better):</text>')
    fc_bars = [
        ("No Change Baseline", qfc["pred_dm_zero"]["mae"], "#94a3b8", "r = 0.000"),
        ("1-Unit Donor Rule", qfc["pred_dm_one_unit_donor"]["mae"], "#f59e0b", f"r={qfc['pred_dm_one_unit_donor']['pearson_r']:.3f} · Dir 87.2%"),
        ("Dev-Scaled Donor", qfc["pred_dm_scaled_donor"]["mae"], "#fb923c", f"r={qfc['pred_dm_scaled_donor']['pearson_r']:.3f} · Dir 87.2%"),
        ("1st-Order Tangent", qfc["pred_dm_tangent"]["mae"], "#3b82f6", f"r={qfc['pred_dm_tangent']['pearson_r']:.3f} · Dir 77.5%"),
        ("CORTEX 2nd-Order", qfc["pred_dm_second_order"]["mae"], "#059669", f"r={qfc['pred_dm_second_order']['pearson_r']:.3f} · 3.73x↓ (p=1e-4)"),
    ]
    for idx, (lbl, mv, col, note) in enumerate(fc_bars):
        y = 323 + idx * 25
        w = max(5.0, (mv / 2.15) * 245)
        parts.append(f'  <text x="44" y="{y + 13}" fill="#0f172a" font-size="10.4" font-weight="700">{lbl}</text>')
        parts.append(f'  <rect x="172" y="{y + 2}" width="245" height="14" rx="3" fill="#f1f5f9"/>')
        parts.append(f'  <rect x="172" y="{y + 2}" width="{w:.1f}" height="14" rx="3" fill="{col}"/>')
        parts.append(f'  <text x="{172 + w + 5:.1f}" y="{y + 13}" fill="{col}" font-size="9.8" font-weight="800">{mv:.3f}</text>')
        parts.append(f'  <text x="470" y="{y + 13}" fill="#475569" font-size="9.4" font-weight="600">{note}</text>')

    # Sub-panel 3: SmolLM2 Non-Saturated & Honest Scale Boundaries
    parts.append('  <rect x="44" y="458" width="568" height="110" rx="8" fill="#eff6ff" stroke="#93c5fd"/>')
    parts.append('  <text x="58" y="478" fill="#1e3a8a" font-size="11.2" font-weight="800">Dual-Family Findings &amp; Honest Limits (Track 36A PARTIAL_PASS):</text>')
    parts.append(
        '  <text x="58" y="497" fill="#1e40af" font-size="10.1">'
        '1. 7B Joint L24..L27 Rel Patch = +3.641 vs Single L27 (+1.995, 1.83x) vs Order (+0.245, 14.9x, p=0.00025; 0 strict flips).</text>'
    )
    parts.append(
        '  <text x="58" y="514" fill="#1e40af" font-size="10.1">'
        f'2. SmolLM2-1.7B Llama (OFF-CEILING: Q-Swap 62.5%): α=1.0 Tangent beats 1-Unit Donor on MAE ({sfc1["pred_dm_tangent"]["mae"]:.3f} vs {sfc1["pred_dm_one_unit_donor"]["mae"]:.3f},</text>'
    )
    parts.append(
        '  <text x="58" y="530" fill="#1e40af" font-size="10.1">'
        f'   14.5x↓) AND Direction ({sfc1["pred_dm_tangent"]["direction_hits"]}/80 vs {sfc1["pred_dm_one_unit_donor"]["direction_hits"]}/80, +12.5%), cutting False Flip Alarms 18 -&gt; 1!</text>'
    )
    parts.append(
        '  <text x="58" y="548" fill="#92400e" font-size="10.1" font-weight="700">'
        '3. Scale Boundary (HOLD): SmolLM2-1.7B lacks 3-hop manifold (|O|=0.039), so OrthFlat does not beat Scalar Null.</text>'
    )

    # =========================================================================
    # RIGHT PANEL: Track 36B Bridged L24..L27 Head-Sparse Attn + MLP FP32
    # =========================================================================
    parts.append('  <rect x="648" y="92" width="608" height="494" rx="12" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.2"/>')
    parts.append('  <text x="668" y="120" fill="#0f172a" font-size="15" font-weight="800">B. Track 36B: Bridged L24..L27 Head-Sparse Attn + MLP FP32</text>')
    parts.append(
        '  <text x="668" y="139" fill="#475569" font-size="11">'
        f'0-Label Q-Swap Self-Distillation (cal+dev only, 0 final_20) + Disjoint Abstention Anchors | {d36b["verdict"]}</text>'
    )

    # Legend
    parts.append('  <rect x="668" y="152" width="11" height="10" rx="2" fill="#3b82f6"/>')
    parts.append('  <text x="684" y="161" fill="#334155" font-size="10.2" font-weight="700">Both-Orient All</text>')
    parts.append('  <rect x="790" y="152" width="11" height="10" rx="2" fill="#059669"/>')
    parts.append('  <text x="806" y="161" fill="#334155" font-size="10.2" font-weight="700">Both-Orient Conflict</text>')
    parts.append('  <rect x="944" y="152" width="11" height="10" rx="2" fill="#7c3aed"/>')
    parts.append('  <text x="960" y="161" fill="#334155" font-size="10.2" font-weight="700">Abstention-Chain-16</text>')

    rx0, ry0, rw, rh = 696, 176, 540, 174
    parts.append(f'  <line x1="{rx0}" y1="{ry0 + rh}" x2="{rx0 + rw}" y2="{ry0 + rh}" stroke="#94a3b8" stroke-width="1.2"/>')
    for pct in (60, 75, 90, 100):
        yy = ry0 + rh - ((pct - 50.0) / 55.0) * rh
        parts.append(f'  <line x1="{rx0}" y1="{yy:.1f}" x2="{rx0 + rw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-dasharray="4,3"/>')
        parts.append(f'  <text x="{rx0 - 7}" y="{yy + 4:.1f}" text-anchor="end" fill="#64748b" font-size="9.5">{pct}%</text>')

    b_arms = [
        ("Base 7B", b7, "#64748b", "KL 0.000b"),
        ("2-Pass QSwap", qs, "#0891b2", "2x Compute Ref"),
        ("Std bf16", st, "#e11d48", f"KL {st['unseen_kl_32p_bits']:.4f}b"),
        ("MLP fp32", ml, "#d97706", f"KL {ml['unseen_kl_32p_bits']:.4f}b"),
        ("Bridged fp32", br, "#059669", f"KL {br['unseen_kl_32p_bits']:.4f}b"),
    ]
    cw = rw / len(b_arms)
    for idx, (lbl, ad, c2, kl_s) in enumerate(b_arms):
        cx = rx0 + idx * cw + cw * 0.5
        v_all = max(50.0, float(ad["both_orientations_all_mean"]) * 100.0)
        v_cnf = max(50.0, float(ad["both_orientations_conflict_mean"]) * 100.0)
        v_abs = max(50.0, float(ad["abstention_chain_16_acc"]) * 100.0)
        h1 = max(4.0, ((v_all - 50.0) / 55.0) * rh)
        h2 = max(4.0, ((v_cnf - 50.0) / 55.0) * rh)
        h3 = max(4.0, ((v_abs - 50.0) / 55.0) * rh)
        parts.append(f'  <rect x="{cx - 33:.1f}" y="{ry0 + rh - h1:.1f}" width="20" height="{h1:.1f}" rx="3" fill="#3b82f6"/>')
        parts.append(f'  <text x="{cx - 23:.1f}" y="{ry0 + rh - h1 - 4:.1f}" text-anchor="middle" fill="#1d4ed8" font-size="8.6" font-weight="800">{ad["both_orientations_all_mean"]*100:.0f}%</text>')
        parts.append(f'  <rect x="{cx - 10:.1f}" y="{ry0 + rh - h2:.1f}" width="20" height="{h2:.1f}" rx="3" fill="{c2}"/>')
        parts.append(f'  <text x="{cx:.1f}" y="{ry0 + rh - h2 - 4:.1f}" text-anchor="middle" fill="{c2}" font-size="8.6" font-weight="800">{ad["both_orientations_conflict_mean"]*100:.0f}%</text>')
        parts.append(f'  <rect x="{cx + 13:.1f}" y="{ry0 + rh - h3:.1f}" width="20" height="{h3:.1f}" rx="3" fill="#7c3aed"/>')
        parts.append(f'  <text x="{cx + 23:.1f}" y="{ry0 + rh - h3 - 4:.1f}" text-anchor="middle" fill="#6d28d9" font-size="8.6" font-weight="800">{ad["abstention_chain_16_acc"]*100:.0f}%</text>')
        parts.append(f'  <text x="{cx:.1f}" y="{ry0 + rh + 16}" text-anchor="middle" fill="#0f172a" font-size="9.8" font-weight="800">{lbl}</text>')
        parts.append(f'  <text x="{cx:.1f}" y="{ry0 + rh + 30}" text-anchor="middle" fill="#475569" font-size="8.9" font-weight="700">{kl_s}</text>')

    # Sub-block Bilateral Head-Sparse Proof Box
    parts.append('  <rect x="668" y="394" width="568" height="76" rx="8" fill="#ecfdf5" stroke="#34d399" stroke-width="1.3"/>')
    parts.append('  <text x="682" y="414" fill="#065f46" font-size="11.2" font-weight="800">Closed-Form Sub-Block Bilateral Head-Sparse FP32 Save/Reload Audit:</text>')
    parts.append(
        '  <text x="682" y="432" fill="#047857" font-size="10.2">'
        f'Post-Reload OutLeak = {sr["post_reload_max_out_leak"]:.7f} | InLeak = {sr["post_reload_max_in_leak"]:.7f} | '
        f'WeightDiff = {sr["max_weight_reload_diff"]} | MarginDiff = {sr["max_eval_margin_reload_diff"]:.1e}</text>'
    )
    parts.append(
        '  <text x="682" y="449" fill="#047857" font-size="10.2">'
        f'24/28 Non-Selected Heads Max Drift = {tr["frozen_heads_max_abs_drift"]} (BIT-EXACT 0.0!) | '
        f'Set-B dLoss = {br["setB_loss_delta"]:+.5f} | AntiSyco-32 = {br["antisyco_32_transfer_acc"]*100:.1f}%</text>'
    )
    parts.append(
        '  <text x="682" y="464" fill="#047857" font-size="10.0">'
        f'Std bf16 Nullspace Collision = {st["training_and_leak_audit"]["post_stored_max_out_leak"]:.4f} vs CORTEX Bridged FP32 = {sr["post_reload_max_out_leak"]:.7f}!</text>'
    )

    # Paired Bootstrap & Honest Caveats Box
    c_br = d36b["paired_scenario_contrasts"]["bridged_vs_base_both_conflict"]
    c_ml = d36b["paired_scenario_contrasts"]["mlp_vs_base_both_conflict"]
    parts.append('  <rect x="668" y="480" width="568" height="88" rx="8" fill="#fffbeb" stroke="#fcd34d"/>')
    parts.append('  <text x="682" y="499" fill="#92400e" font-size="11.2" font-weight="800">Paired 20-Scenario Bootstrap &amp; Honest Limits (Zero-Label Q-Swap Teacher):</text>')
    parts.append(
        '  <text x="682" y="517" fill="#78350f" font-size="10.1">'
        f'Bridged vs Base Both-Conflict: {c_br["paired_gain"]*100:+.2f} pp (CI95 [{c_br["ci95_low"]*100:+.2f}, {c_br["ci95_high"]*100:+.2f}], p_h={c_br["p_holm"]:.4f}).</text>'
    )
    parts.append(
        '  <text x="682" y="534" fill="#78350f" font-size="10.1">'
        f'MLP-Only vs Base Both-Conflict: {c_ml["paired_gain"]*100:+.2f} pp (CI95 [{c_ml["ci95_low"]*100:+.2f}, {c_ml["ci95_high"]*100:+.2f}], p_h={c_ml["p_holm"]:.4f}).</text>'
    )
    parts.append(
        '  <text x="682" y="551" fill="#78350f" font-size="10.1">'
        f'Abstention-Chain-16: Base {b7["abstention_chain_16_acc"]*100:.1f}% -&gt; Bridged {br["abstention_chain_16_acc"]*100:.1f}% | '
        f'2-Pass Q-Swap Ceiling: {qs["both_orientations_conflict_mean"]*100:.1f}% (0 edits).</text>'
    )

    parts.append("</svg>")
    out_svg = REPO_ROOT / "docs" / "assets" / "v36_multihop_bridge_and_curvature.svg"
    out_svg.write_text("\n".join(parts), encoding="utf-8")
    print(f"[OK] Wrote {out_svg} ({out_svg.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
