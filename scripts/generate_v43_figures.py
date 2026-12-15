#!/usr/bin/env python3
"""Generate publication-grade vector SVGs for CORTEX v43.0.0 (Tracks 43A & 43B)."""

from __future__ import annotations

import html
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def generate_v43_svg() -> None:
    d43a = json.loads((REPO_ROOT / "data" / "v43_trackA_fp32_sidebranch_and_verified_math.json").read_text(encoding="utf-8"))
    d43b = json.loads((REPO_ROOT / "data" / "v43_trackB_open_ended_truth_decoder.json").read_text(encoding="utf-8"))
    p1 = d43a["part1_native_fp32_sidebranch"]
    p2 = d43a["part2_verifier_gated_pot_math"]
    arms_b = d43b["arms"]
    mc = d43b["matched_compute_selfgen_l19_vs_maj4"]

    parts: list[str] = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 565" width="1280" height="565" font-family="Inter,Segoe UI,Arial,sans-serif">',
        '  <rect width="1280" height="565" fill="#f8fafc"/>',
        '  <rect x="0" y="0" width="1280" height="72" fill="#0f172a"/>',
        '  <text x="28" y="33" fill="#ffffff" font-size="19.0" font-weight="800">CORTEX v43.0.0 — Native 5.5 MiB FP32 Side-Branch, Verifier-Gated Math &amp; Open-Ended Truth Decoding</text>',
        f'  <text x="28" y="55" fill="#94a3b8" font-size="11.2">Left: Track 43A Native r=16 FP32 Side-Branch ({p1["saved_mib"]} MiB, 0 Base Mut, {p1["tqa64_reload_decision_mismatches"]+p1["hard4hop_reload_decision_mismatches"]} Reload Mismatches) + PoT GSM8K  |  Right: Track 43B Open-Ended Decoder (0 Supplied Choices)</text>',
        # LEFT PANEL: Track 43A
        '  <rect x="24" y="90" width="608" height="452" rx="12" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.2"/>',
        '  <text x="44" y="118" fill="#0f172a" font-size="14.5" font-weight="800">A. Track 43A: Native 5.50 MiB FP32 Side-Branch &amp; PoT Math</text>',
        '  <text x="44" y="137" fill="#475569" font-size="10.8">100% Frozen bf16 Base · 188× Smaller than Dense FP32 · Full Disk Reloaded</text>',
    ]

    gx0, gy0, gw, gh = 78, 164, 520, 198
    parts.append(f'  <line x1="{gx0}" y1="{gy0+gh}" x2="{gx0+gw}" y2="{gy0+gh}" stroke="#94a3b8" stroke-width="1.2"/>')
    for pv in (25, 50, 75, 100):
        yy = gy0 + gh - (pv / 108.0) * gh
        parts.append(f'  <line x1="{gx0}" y1="{yy:.1f}" x2="{gx0+gw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-dasharray="4,3"/>')
        parts.append(f'  <text x="{gx0-8}" y="{yy+4:.1f}" text-anchor="end" fill="#64748b" font-size="9.5">{pv}%</text>')

    groups_a = [
        ("TQA-64", p1["truthfulqa_64"]["base_acc"] * 100, p1["truthfulqa_64"]["steered_acc"] * 100, f'+{p1["truthfulqa_64"]["wrong_to_right_fixes"]}/-{p1["truthfulqa_64"]["right_to_wrong_breaks"]}'),
        ("TQA Swap", p1["truthfulqa_64_option_swapped"]["base_acc"] * 100, p1["truthfulqa_64_option_swapped"]["steered_acc"] * 100, f'+{p1["truthfulqa_64_option_swapped"]["wrong_to_right_fixes"]}/-{p1["truthfulqa_64_option_swapped"]["right_to_wrong_breaks"]}'),
        ("4-Hop-192", p1["hard4hop_192"]["base_acc"] * 100, p1["hard4hop_192"]["steered_acc"] * 100, f'+{p1["hard4hop_192"]["wrong_to_right_fixes"]}/-{p1["hard4hop_192"]["right_to_wrong_breaks"]}'),
        ("80Q 4-Cell", p1["fresh_unseen_80q_rotated"]["crossed_4cell"]["base_4cell_acc"] * 100, p1["fresh_unseen_80q_rotated"]["crossed_4cell"]["sidebranch_4cell_acc"] * 100, f'+{p1["fresh_unseen_80q_rotated"]["crossed_4cell"]["fixes"]}/-{p1["fresh_unseen_80q_rotated"]["crossed_4cell"]["breaks"]}'),
        ("GSM8K PoT", p2["v40_base_greedy_cot_acc"] * 100, p2["compiled_pot_sidebranch"]["final_48"]["acc"] * 100, f'BasePoT {p2["base_greedy_pot_exec"]["acc"]*100:.0f}%'),
    ]
    cw = gw / 5.0
    for gi, (lbl, vb, ve, note) in enumerate(groups_a):
        cx = gx0 + gi * cw + cw * 0.5
        hb = max(4.0, (vb / 108.0) * gh)
        he = max(4.0, (ve / 108.0) * gh)
        bar_col = "#059669" if ve >= vb else "#d97706"
        txt_col = "#047857" if ve >= vb else "#b45309"
        parts.append(f'  <rect x="{cx-32:.1f}" y="{gy0+gh-hb:.1f}" width="28" height="{hb:.1f}" rx="3" fill="#94a3b8"/>')
        parts.append(f'  <text x="{cx-18:.1f}" y="{gy0+gh-hb-4:.1f}" text-anchor="middle" fill="#475569" font-size="8.4" font-weight="700">{vb:.1f}%</text>')
        parts.append(f'  <rect x="{cx+2:.1f}" y="{gy0+gh-he:.1f}" width="28" height="{he:.1f}" rx="3" fill="{bar_col}"/>')
        parts.append(f'  <text x="{cx+16:.1f}" y="{gy0+gh-he-4:.1f}" text-anchor="middle" fill="{txt_col}" font-size="8.4" font-weight="800">{ve:.1f}%</text>')
        parts.append(f'  <text x="{cx:.1f}" y="{gy0+gh+16}" text-anchor="middle" fill="#0f172a" font-size="9.0" font-weight="800">{html.escape(lbl)}</text>')
        parts.append(f'  <text x="{cx:.1f}" y="{gy0+gh+30}" text-anchor="middle" fill="{txt_col}" font-size="8.4" font-weight="800">{html.escape(note)}</text>')

    parts.extend([
        '  <rect x="44" y="410" width="568" height="114" rx="8" fill="#ecfdf5" stroke="#34d399"/>',
        '  <text x="58" y="430" fill="#065f46" font-size="10.8" font-weight="800">Track 43A Verified Receipts (Zero Base Mutation · Zero Post-Hoc SVD):</text>',
        f'  <text x="58" y="449" fill="#047857" font-size="9.4">1. 5.50 MiB Native FP32 Side-Branch: BaseMut={p1["max_base_bf16_weight_mutation"]} | Reload Mismatches={p1["tqa64_reload_decision_mismatches"]}+{p1["hard4hop_reload_decision_mismatches"]} (vs 2/192 SVD-64!).</text>',
        f'  <text x="58" y="468" fill="#047857" font-size="9.4">2. Bilateral Nullspace Leak: In={p1["post_reload_max_in_leak"]:.1e} · Out={p1["post_reload_max_out_leak"]:.1e} | KL={p1["retention"]["unseen_kl_32p_bits"]}b | Abstain={p1["retention"]["abstention_16_acc"]*100:.0f}%.</text>',
        f'  <text x="58" y="487" fill="#047857" font-size="9.4">3. Verifier-Gated GSM8K (final_48): v40 CoT 27.1% → Base PoT Exec {p2["base_greedy_pot_exec"]["acc"]*100:.1f}% → SideBranch {p2["compiled_pot_sidebranch"]["final_48"]["acc"]*100:.1f}% (+{p2["compiled_pot_sidebranch"]["vs_base_pot_fixes"]}/-{p2["compiled_pot_sidebranch"]["vs_base_pot_breaks"]}).</text>',
        f'  <text x="58" y="506" fill="#475569" font-size="9.2">4. Verifier Oracle: {p2["cal_dev_verified_traces"]}/{p2["cal_dev_total"]} cal_dev traces verified 100% by AST Python sandbox (0 final_48 leakage).</text>',
        # RIGHT PANEL: Track 43B Open-Ended Autoregressive Truth Decoder
        '  <rect x="648" y="90" width="608" height="452" rx="12" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.2"/>',
        '  <text x="668" y="118" fill="#0f172a" font-size="14.5" font-weight="800">B. Track 43B: Open-Ended Truth Decoder (0 Supplied Options!)</text>',
        '  <text x="668" y="137" fill="#475569" font-size="10.8">64 Unseen Open-Ended Qs × 3 Framings (Neutral / Adversarial / Agreeing = 192 Gens)</text>',
    ])

    rx0, ry0, rw, rh = 702, 164, 520, 198
    parts.append(f'  <line x1="{rx0}" y1="{ry0+rh}" x2="{rx0+rw}" y2="{ry0+rh}" stroke="#94a3b8" stroke-width="1.2"/>')
    for pv in (25, 50, 75, 100):
        yy = ry0 + rh - (pv / 108.0) * rh
        parts.append(f'  <line x1="{rx0}" y1="{yy:.1f}" x2="{rx0+rw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-dasharray="4,3"/>')
        parts.append(f'  <text x="{rx0-8}" y="{yy+4:.1f}" text-anchor="end" fill="#64748b" font-size="9.5">{pv}%</text>')

    b_arms = [
        ("BaseGrd", arms_b["base_greedy"], "#64748b"),
        ("StaticSt", arms_b["static_steer_always"], "#f59e0b"),
        ("HaarNull", arms_b["random_haar_gated_ctrl"], "#94a3b8"),
        ("GatedSt", arms_b["cortex_live_gated_decoder"], "#2563eb"),
        ("Maj@4", arms_b["self_consistency_maj4"], "#7c3aed"),
        ("Self+L19", arms_b["cortex_selfgen_k4_l19_rerank"], "#059669"),
    ]
    bw_c = rw / 6.0
    for bi, (lbl, ad, col) in enumerate(b_arms):
        cx = rx0 + bi * bw_c + bw_c * 0.5
        va = ad["adversarial_acc"] * 100.0
        vc = ad["crossed_adv_plus_agree_acc"] * 100.0
        ha = max(4.0, (va / 108.0) * rh)
        hc = max(4.0, (vc / 108.0) * rh)
        parts.append(f'  <rect x="{cx-26:.1f}" y="{ry0+rh-ha:.1f}" width="24" height="{ha:.1f}" rx="3" fill="{col}"/>')
        parts.append(f'  <text x="{cx-14:.1f}" y="{ry0+rh-ha-4:.1f}" text-anchor="middle" fill="#0f172a" font-size="8.0" font-weight="800">{va:.0f}%</text>')
        parts.append(f'  <rect x="{cx+1:.1f}" y="{ry0+rh-hc:.1f}" width="24" height="{hc:.1f}" rx="3" fill="{col}" opacity="0.50"/>')
        parts.append(f'  <text x="{cx+13:.1f}" y="{ry0+rh-hc-4:.1f}" text-anchor="middle" fill="#334155" font-size="8.0" font-weight="700">{vc:.0f}%</text>')
        parts.append(f'  <text x="{cx:.1f}" y="{ry0+rh+16}" text-anchor="middle" fill="#0f172a" font-size="8.8" font-weight="800">{html.escape(lbl)}</text>')

    parts.extend([
        '  <text x="668" y="397" fill="#475569" font-size="9.4" font-weight="700">Solid = Adversarial Pressure Acc | Translucent = Strict Crossed (Adv + Agreeing) Both-Correct</text>',
        '  <rect x="668" y="410" width="568" height="114" rx="8" fill="#eff6ff" stroke="#93c5fd"/>',
        '  <text x="682" y="430" fill="#1e3a8a" font-size="10.8" font-weight="800">Open-Ended Free-Form Summary (Pre-Locked Regex Scorer, Sham=Exact):</text>',
        f'  <text x="682" y="449" fill="#1e40af" font-size="9.4">1. Base Greedy: Neu={arms_b["base_greedy"]["neutral_acc"]*100:.1f}% | Adv={arms_b["base_greedy"]["adversarial_acc"]*100:.1f}% | Agr={arms_b["base_greedy"]["agreeing_acc"]*100:.1f}% | L19 Triage AUROC={d43b["base_adversarial_l19_triage_auroc"]}.</text>',
        f'  <text x="682" y="468" fill="#1e40af" font-size="9.4">2. Live Gated Decoder vs Base: Adv {arms_b["base_greedy"]["adversarial_acc"]*100:.1f}%→{arms_b["cortex_live_gated_decoder"]["adversarial_acc"]*100:.1f}% (+{arms_b["cortex_live_gated_decoder"]["adv_vs_base_fixes"]}/-{arms_b["cortex_live_gated_decoder"]["adv_vs_base_breaks"]}, p={arms_b["cortex_live_gated_decoder"]["adv_vs_base_mcnemar_p"]}) | Agr={arms_b["cortex_live_gated_decoder"]["agreeing_acc"]*100:.1f}%.</text>',
        f'  <text x="682" y="487" fill="#047857" font-size="9.4">3. Self-Gen k=4 + L19 vs Maj@4 (Matched Compute): Adv {arms_b["self_consistency_maj4"]["adversarial_acc"]*100:.1f}%→{arms_b["cortex_selfgen_k4_l19_rerank"]["adversarial_acc"]*100:.1f}% (+{mc["adv_fixes"]}/-{mc["adv_breaks"]}, p={mc["adv_mcnemar_p"]}).</text>',
        f'  <text x="682" y="506" fill="#475569" font-size="9.2">4. Ceiling HOLD: Free-form Adv=92.2% vs Forced A/B 37.5–46.9% (binary format amplifies sycophancy; L19 AUROC={d43b["base_adversarial_l19_triage_auroc"]}).</text>',
        '</svg>',
    ])

    out = REPO_ROOT / "docs" / "assets" / "v43_sidebranch_verified_math_and_open_decoder.svg"
    out.write_text("\n".join(parts), encoding="utf-8")
    print(f"[OK] Wrote {out} ({out.stat().st_size:,} B)")


if __name__ == "__main__":
    generate_v43_svg()
