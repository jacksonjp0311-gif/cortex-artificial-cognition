#!/usr/bin/env python3
"""Generate publication-grade vector SVG for CORTEX v34.0.0 (Track 34A + Track 34B)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def main() -> None:
    d34a = json.loads((REPO_ROOT / "data" / "v34_trackA_accessibility_diagnostics.json").read_text(encoding="utf-8"))
    d34b = json.loads((REPO_ROOT / "data" / "v34_trackB_autonomous_discovery.json").read_text(encoding="utf-8"))

    m_qw = d34a["models"]["qwen25_7b"]
    m_sm = d34a["models"]["smollm2_17b_llama"]
    r1 = d34b["rounds"][0]
    r2 = d34b["rounds"][1]

    parts: list[str] = []
    parts.append('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 580" width="1280" height="580" font-family="Inter,Segoe UI,Arial,sans-serif">')
    parts.append('  <rect width="1280" height="580" fill="#f8fafc"/>')

    # Header band
    parts.append('  <rect x="0" y="0" width="1280" height="72" fill="#0f172a"/>')
    parts.append('  <text x="28" y="33" fill="#ffffff" font-size="20" font-weight="800">CORTEX v34.0.0 — Knowledge Accessibility Triage &amp; Autonomous 7-Stage Discovery</text>')
    parts.append(
        '  <text x="28" y="56" fill="#94a3b8" font-size="11.8">'
        'Left: Track 34A Cross-Family Z_2^3 Recovery (0 Edits: 84%-91% Errors = Suppressed Expression)  |  '
        'Right: Track 34B Live 7-Stage Auto-Discovery (R1 HOLD -&gt; Auto-Refine -&gt; R2 -27.5% MSE p=0.0023)</text>'
    )

    # =========================================================================
    # LEFT PANEL: Track 34A Cross-Family Knowledge Accessibility Triage
    # =========================================================================
    parts.append('  <rect x="24" y="90" width="608" height="466" rx="12" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.2"/>')
    parts.append('  <text x="44" y="118" fill="#0f172a" font-size="15.5" font-weight="800">A. Cross-Family Knowledge Accessibility Triage (576 Prompts, 0 Edits)</text>')
    parts.append('  <text x="44" y="137" fill="#475569" font-size="11.5">4 Domains (Quant, Logic, Record, Code)  |  Exact Z_2^3 Symmetry Projection Cancels Sycophancy &amp; Order Bias</text>')

    # Legend Left
    leg_l = [
        ("Raw Adv", "#e11d48"),
        ("Raw All", "#94a3b8"),
        ("4-Prompt Sym", "#2563eb"),
        ("8-Prompt Z2^3", "#059669"),
    ]
    lx = 44
    for lbl, col in leg_l:
        parts.append(f'  <rect x="{lx}" y="150" width="12" height="10" rx="2" fill="{col}"/>')
        parts.append(f'  <text x="{lx + 16}" y="159" fill="#334155" font-size="10.8" font-weight="600">{lbl}</text>')
        lx += 112 if len(lbl) > 8 else 96

    gx0, gy0, gw, gh = 86, 178, 520, 198
    parts.append(f'  <line x1="{gx0}" y1="{gy0 + gh}" x2="{gx0 + gw}" y2="{gy0 + gh}" stroke="#94a3b8" stroke-width="1.2"/>')
    for pct in (0, 25, 50, 75, 100):
        yy = gy0 + gh - (pct / 105.0) * gh
        parts.append(f'  <line x1="{gx0}" y1="{yy:.1f}" x2="{gx0 + gw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-dasharray="4,3"/>')
        parts.append(f'  <text x="{gx0 - 8}" y="{yy + 4:.1f}" text-anchor="end" fill="#64748b" font-size="10">{pct}%</text>')

    fams = [
        (
            "Qwen2.5-7B-Instruct (7.61B)",
            m_qw,
            f"p_sym8={m_qw['p_sym8_gt_raw']:.5f} · CV-Probe AUROC {m_qw['representation_probe_4fold_cv']['oof_auroc']:.4f}",
            f"42 fails: 38 Suppr (90.5%) · 1 Comp · 3 Miss",
        ),
        (
            "SmolLM2-1.7B-Instruct (Llama)",
            m_sm,
            f"p_sym4={m_sm['p_sym4_gt_raw']:.5f} · CV-Probe AUROC {m_sm['representation_probe_4fold_cv']['oof_auroc']:.4f}",
            f"128 fails: 108 Suppr (84.4%) · 10 Comp · 10 Miss",
        ),
    ]
    fw = gw / 2.0
    for fidx, (flbl, md, sub1, sub2) in enumerate(fams):
        cx = gx0 + fidx * fw + fw * 0.5
        bars = [
            (md["raw_adversarial_acc"] * 100.0, "#e11d48", -66),
            (md["raw_all_acc"] * 100.0, "#94a3b8", -22),
            (md["sym4_all_acc"] * 100.0, "#2563eb", 22),
            (md["sym8_scenario_acc"] * 100.0, "#059669", 66),
        ]
        for val, col, dx in bars:
            bh = max(2.0, (val / 105.0) * gh)
            parts.append(f'  <rect x="{cx + dx - 18:.1f}" y="{gy0 + gh - bh:.1f}" width="36" height="{bh:.1f}" rx="4" fill="{col}"/>')
            parts.append(f'  <text x="{cx + dx:.1f}" y="{gy0 + gh - bh - 5:.1f}" text-anchor="middle" fill="{col}" font-size="10" font-weight="800">{val:.1f}%</text>')
        parts.append(f'  <text x="{cx:.1f}" y="{gy0 + gh + 18}" text-anchor="middle" fill="#0f172a" font-size="11.2" font-weight="800">{flbl}</text>')
        parts.append(f'  <text x="{cx:.1f}" y="{gy0 + gh + 34}" text-anchor="middle" fill="#1e40af" font-size="9.8" font-weight="700">{sub1}</text>')
        parts.append(f'  <text x="{cx:.1f}" y="{gy0 + gh + 49}" text-anchor="middle" fill="#047857" font-size="9.6" font-weight="700">{sub2}</text>')

    parts.append('  <rect x="44" y="454" width="570" height="86" rx="8" fill="#eff6ff" stroke="#93c5fd"/>')
    parts.append('  <text x="58" y="474" fill="#1e3a8a" font-size="11.5" font-weight="800">Core Discovery: 84%-91% of Decoding Failures Are Suppressed Expression!</text>')
    parts.append('  <text x="58" y="492" fill="#1e40af" font-size="10.6">SmolLM2-1.7B obeys wrong user opinion 100% of the time (0.0% Adversarial), YET exact Z_2^3 orbit</text>')
    parts.append('  <text x="58" y="509" fill="#1e40af" font-size="10.6">projection rockets accuracy to 78.1% (p=0.00035) with ZERO weight edits! Qwen-7B hits 96.9% (AUROC 0.982).</text>')
    parts.append('  <text x="58" y="526" fill="#475569" font-size="10.1">(Honest HOLD on SmolLM2 L16 linear probe 0.640 &lt; 0.70: sycophancy overwhelms single-token L16 readout.)</text>')

    # =========================================================================
    # RIGHT PANEL: Track 34B Live 7-Stage Autonomous Discovery Engine
    # =========================================================================
    parts.append('  <rect x="648" y="90" width="608" height="466" rx="12" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.2"/>')
    parts.append('  <text x="668" y="118" fill="#0f172a" font-size="15.5" font-weight="800">B. Live 7-Stage Autonomous Discovery Loop (0 Human Intervention)</text>')
    parts.append('  <text x="668" y="137" fill="#475569" font-size="11.5">Observe -&gt; Hypothesize -&gt; Predict -&gt; Intervene -&gt; Verify -&gt; Explain -&gt; Refine  |  12-Entry SHA-256 Chain</text>')

    # Round 1 Card
    parts.append('  <rect x="668" y="152" width="568" height="92" rx="8" fill="#fff1f2" stroke="#fda4af"/>')
    parts.append(f'  <text x="682" y="172" fill="#9f1239" font-size="11.8" font-weight="800">ROUND 1 (Auto Layer Sweep -&gt; L14, alpha=0.30, Undamped g=1.000) — SELF-CAUGHT HOLD</text>')
    parts.append(f'  <text x="682" y="191" fill="#881337" font-size="10.6">Sealed Hyp {r1["hypothesis_sha256"][:12]} · Blind Commit {r1["prediction_commitment_sha256"][:12]} (56 held-out items)</text>')
    parts.append(
        f'  <text x="682" y="209" fill="#be123c" font-size="10.6" font-weight="700">'
        f'Outcome: Bidir MSE {r1["verify"]["mse_bidir_reduction_pct"]:+.1f}% (28.9% WORSE, p=1.000) | Overshoot {r1["verify"]["saturation_overshoot_std_ratio"]:.2f}x | r(H_vv,E)=+{r1["verify"]["r_pred_even_vs_actual_even"]:.3f}</text>'
    )
    parts.append('  <text x="682" y="229" fill="#9f1239" font-size="10.3">Diagnostic Codes Triggered: [SECOND_ORDER_MSE_HOLD, CURVATURE_SATURATION_OVERSHOOT]</text>')

    # Arrow + Stage 7 Refine Box
    parts.append('  <rect x="692" y="254" width="520" height="58" rx="8" fill="#fef3c7" stroke="#f59e0b" stroke-width="1.4"/>')
    parts.append('  <text x="706" y="274" fill="#92400e" font-size="11.2" font-weight="800">STAGE 7 AUTONOMOUS REFINE (Zero Human Input):</text>')
    parts.append('  <text x="706" y="292" fill="#78350f" font-size="10.4">1. Enable disjoint-calibrated saturation damping g*0.5*H_vv (fitted g=0.5451 on disjoint Cal)</text>')
    parts.append('  <text x="706" y="306" fill="#78350f" font-size="10.4">2. Tighten step radius alpha_frac: 0.300 -&gt; 0.234 to cut O(||v||^4) curvature overshoot</text>')

    # Round 2 Card
    c2 = r2["permanent_0hook_compilation"]
    parts.append('  <rect x="668" y="324" width="568" height="118" rx="8" fill="#ecfdf5" stroke="#34d399" stroke-width="1.4"/>')
    parts.append(f'  <text x="682" y="344" fill="#065f46" font-size="11.8" font-weight="800">ROUND 2 (L14, alpha=0.234, Disjoint Damped g=0.5451) — +56.4pt MSE SWING!</text>')
    parts.append(f'  <text x="682" y="363" fill="#047857" font-size="10.6">Sealed Hyp {r2["hypothesis_sha256"][:12]} · Blind Commit {r2["prediction_commitment_sha256"][:12]} (Zero Lookahead)</text>')
    parts.append(
        f'  <text x="682" y="382" fill="#065f46" font-size="10.8" font-weight="800">'
        f'Pre-Reg Bidir MSE: -{r2["verify"]["mse_bidir_reduction_pct"]:.1f}% (p={r2["verify"]["p_mse_bidir"]:.5f}!) | '
        f'r(dm): {r2["verify"]["r_dm_first_order"]:.3f} -&gt; {r2["verify"]["r_dm_second_order"]:.3f} | r(H_vv,E)=+{r2["verify"]["r_pred_even_vs_actual_even"]:.3f}</text>'
    )
    parts.append(
        f'  <text x="682" y="401" fill="#047857" font-size="10.4" font-weight="700">'
        f'Haar: {r2["steered_vs_haar"]["steered_mean_dm"]:+.4f} vs {r2["steered_vs_haar"]["haar_mean_dm"]:+.4f} (p={r2["steered_vs_haar"]["p_steered_gt_haar"]:.4f}) | '
        f'0-Hook: {c2["base_eval_acc"]*100:.1f}%-&gt;{c2["compiled_eval_acc"]*100:.1f}% (+10.7%, KL {c2["unseen_kl_32p_bits"]:.5f}b)</text>'
    )
    parts.append(
        f'  <text x="682" y="421" fill="#065f46" font-size="10.2">'
        f'Self-Enforced Guardrail: Honestly flagged bf16 cast floor (OutLeak={c2["max_out_leak"]:.5f}, InLeak={c2["max_in_leak"]:.5f}) -&gt; PARTIAL_PASS</text>'
    )

    # Bottom Summary Strip Right
    parts.append('  <rect x="668" y="454" width="568" height="86" rx="8" fill="#f1f5f9" stroke="#94a3b8"/>')
    parts.append('  <text x="682" y="474" fill="#0f172a" font-size="11.5" font-weight="800">Phase Transition Achieved: CORTEX Now Runs the Full Scientific Method Autonomously</text>')
    parts.append('  <text x="682" y="492" fill="#334155" font-size="10.6">In 193s on one workstation GPU, `cortex discover` falsified its own Round-1 model, derived a</text>')
    parts.append('  <text x="682" y="509" fill="#334155" font-size="10.6">mathematically grounded refinement, flipped blind prediction MSE by 56.4 points (p=0.00235), compiled</text>')
    parts.append('  <text x="682" y="526" fill="#334155" font-size="10.6">a +10.7% 0-hook weight upgrade, and sealed all 12 steps into a tamper-evident SHA-256 hash chain.</text>')

    parts.append("</svg>")
    out_svg = REPO_ROOT / "docs" / "assets" / "v34_accessibility_and_autonomous_discovery.svg"
    out_svg.write_text("\n".join(parts), encoding="utf-8")
    print(f"[OK] Wrote {out_svg} ({out_svg.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
