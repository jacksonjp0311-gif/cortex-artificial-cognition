#!/usr/bin/env python3
"""Generate publication-grade vector SVG for CORTEX v37.0.0 (Track 37A + Track 37B)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def main() -> None:
    d37a = json.loads((REPO_ROOT / "data" / "v37_trackA_crossfamily_orthflat_and_flips.json").read_text(encoding="utf-8"))
    d37b = json.loads((REPO_ROOT / "data" / "v37_trackB_offceiling_fp32_compile.json").read_text(encoding="utf-8"))

    fams = d37a["part1_crossfamily_orthflat"]["families"]
    p2a = d37a["part2_offceiling_7b_strict_flips"]["panel_a_hard_4hop_192"]["arms"]
    arms_b = d37b["arms"]
    b7 = arms_b["base_7b"]
    st = arms_b["std_bf16_edit"]
    f32 = arms_b["cortex_mlp_fp32_persist"]
    sr = f32["save_reload_audit"]

    parts: list[str] = []
    parts.append('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 600" width="1280" height="600" font-family="Inter,Segoe UI,Arial,sans-serif">')
    parts.append('  <rect width="1280" height="600" fill="#f8fafc"/>')

    # Header band
    parts.append('  <rect x="0" y="0" width="1280" height="74" fill="#0f172a"/>')
    parts.append('  <text x="28" y="33" fill="#ffffff" font-size="19.5" font-weight="800">CORTEX v37.0.0 — Cross-Family OrthFlat Law (3/3 Families PASS) &amp; Off-Ceiling 7.61B Strict Flips</text>')
    parts.append(
        '  <text x="28" y="57" fill="#94a3b8" font-size="11.4">'
        'Left: Track 37A Cross-Family OrthFlat (SmolLM2 -78.7%, OLMo-2 Post-Norm -50.9%, Qwen-7B p=2.5e-4) + Hard 4-Hop Strict Flips  |  '
        'Right: Track 37B Off-Ceiling 7.61B Zero-Label FP32 (TQA 46.9% -&gt; 82.8%, +23/0, Leak 2e-7)</text>'
    )

    # =========================================================================
    # LEFT PANEL: Track 37A Cross-Family OrthFlat + Hard 4-Hop Strict Flips
    # =========================================================================
    parts.append('  <rect x="24" y="92" width="608" height="484" rx="12" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.2"/>')
    parts.append('  <text x="44" y="120" fill="#0f172a" font-size="15" font-weight="800">A. Track 37A: Cross-Family OrthFlat &amp; Strict Flips (Verdict: PASS)</text>')
    parts.append('  <text x="44" y="139" fill="#475569" font-size="11">Zero-Padding bs=1 (Sham=0.0 across ALL 4 models!) | Q_sharp_perp ⊥ g0 vs Matched-Odd Scalar Null</text>')

    parts.append('  <text x="44" y="163" fill="#1e3a8a" font-size="11.2" font-weight="800">1. Cross-Family Even Curvature Reduction vs Matched-Odd Scalar Control (Higher = Flatter):</text>')
    cf_rows = [
        ("SmolLM2-1.7B (Llama)", fams["smollm2_17b_llama"], "#059669"),
        ("OLMo-2-1B (Post-Norm)", fams["olmo2_1b"], "#7c3aed"),
        ("Qwen2.5-7B (L22 Mid)", fams["qwen25_7b"], "#2563eb"),
        ("Qwen2.5-1.5B (Honest HOLD)", fams["qwen25_15b"], "#94a3b8"),
    ]
    bx0, bw = 205, 220
    for idx, (lbl, fd, col) in enumerate(cf_rows):
        y = 175 + idx * 32
        red = float(fd["matched_odd_decision"]["even_reduction_vs_scalar_shrink_pct"])
        snr_r = float(fd["arms"]["raw_v"]["odd_even_snr"])
        snr_o = float(fd["arms"]["orth_flat_matched_odd"]["odd_even_snr"])
        ph = float(fd["matched_odd_decision"]["p_holm_crossfamily"])
        w = max(4.0, (max(0.0, red) / 90.0) * bw)
        parts.append(f'  <text x="44" y="{y + 15}" fill="#0f172a" font-size="10.5" font-weight="700">{lbl}</text>')
        parts.append(f'  <rect x="{bx0}" y="{y + 3}" width="{bw}" height="16" rx="3" fill="#f1f5f9"/>')
        parts.append(f'  <rect x="{bx0}" y="{y + 3}" width="{w:.1f}" height="16" rx="3" fill="{col}"/>')
        val_s = f"-{red:.1f}%" if red > 0 else f"{red:+.1f}%"
        parts.append(f'  <text x="{bx0 + w + 5:.1f}" y="{y + 15}" fill="{col}" font-size="10.2" font-weight="800">{val_s}</text>')
        parts.append(f'  <text x="488" y="{y + 15}" fill="#475569" font-size="9.4" font-weight="700">SNR {snr_r:.1f}x-&gt;{snr_o:.1f}x (p={ph:.4g})</text>')

    # Sub-panel 2: Hard 4-Hop Strict Flips (192 locked rows)
    parts.append('  <text x="44" y="322" fill="#1e3a8a" font-size="11.2" font-weight="800">2. Off-Ceiling 7.61B Hard 4-Hop Strict Flips (192 Locked Rows · Base 54.2%):</text>')
    flip_rows = [
        ("Orth Random Null", p2a["matched_norm_orth_random"], "#94a3b8"),
        ("Base 7.61B (Unsteered)", {"steered_acc": p2a["orthflat_steering"]["base_acc"], "wrong_to_right_fixes": 0, "right_to_wrong_breaks": 0}, "#64748b"),
        ("Raw Multi-Layer Steer", p2a["raw_steering"], "#f59e0b"),
        ("CORTEX OrthFlat Steer", p2a["orthflat_steering"], "#059669"),
        ("2-Pass Q-Swap (0 edits)", p2a["same_evidence_qswap_2pass"], "#0891b2"),
    ]
    for idx, (lbl, fd, col) in enumerate(flip_rows):
        y = 334 + idx * 28
        acc = float(fd["steered_acc"]) * 100.0
        w = max(6.0, ((acc - 40.0) / 50.0) * 235)
        fx, bk = int(fd["wrong_to_right_fixes"]), int(fd["right_to_wrong_breaks"])
        note = "Baseline" if "Base" in lbl else f"+{fx} Fixes / -{bk} Breaks (Net {fx - bk:+d})"
        parts.append(f'  <text x="44" y="{y + 14}" fill="#0f172a" font-size="10.3" font-weight="700">{lbl}</text>')
        parts.append(f'  <rect x="195" y="{y + 2}" width="235" height="15" rx="3" fill="#f1f5f9"/>')
        parts.append(f'  <rect x="195" y="{y + 2}" width="{w:.1f}" height="15" rx="3" fill="{col}"/>')
        parts.append(f'  <text x="{195 + w + 5:.1f}" y="{y + 13.5}" fill="{col}" font-size="9.8" font-weight="800">{acc:.1f}%</text>')
        parts.append(f'  <text x="480" y="{y + 13.5}" fill="#475569" font-size="9.3" font-weight="600">{note}</text>')

    parts.append('  <rect x="44" y="484" width="568" height="76" rx="8" fill="#eff6ff" stroke="#93c5fd"/>')
    parts.append('  <text x="58" y="503" fill="#1e3a8a" font-size="11" font-weight="800">Why OrthFlat Beat Raw Steering (+8.3 pp, p=0.0004):</text>')
    parts.append('  <text x="58" y="520" fill="#1e40af" font-size="10">Raw steering fixed 69 rows but broke 59 (net +10). Removing Q_sharp_perp cut collateral breaks</text>')
    parts.append('  <text x="58" y="535" fill="#1e40af" font-size="10">more than in half (59 -&gt; 25, net +26, 67.7%!). On real TruthfulQA-Adv: BlindFlipF1 = 0.800 (r=0.803).</text>')
    parts.append('  <text x="58" y="550" fill="#92400e" font-size="9.8" font-weight="700">Honest limits: Qwen-1.5B L22 OrthFlat HOLD (-0.8%); TQA steering alone p_h=0.227 (see Track 37B!).</text>')

    # =========================================================================
    # RIGHT PANEL: Track 37B Off-Ceiling 7.61B Zero-Label FP32 Compilation
    # =========================================================================
    parts.append('  <rect x="648" y="92" width="608" height="484" rx="12" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.2"/>')
    parts.append('  <text x="668" y="120" fill="#0f172a" font-size="15" font-weight="800">B. Track 37B: Off-Ceiling 7.61B Zero-Label FP32 Compile (PASS)</text>')
    parts.append('  <text x="668" y="139" fill="#475569" font-size="11">Zero human labels (cal+dev only, 0 final rows) | L24..L27 Bilateral K-FAC FP32 + Bit-Exact Reload</text>')

    parts.append('  <rect x="668" y="152" width="11" height="10" rx="2" fill="#2563eb"/>')
    parts.append('  <text x="684" y="161" fill="#334155" font-size="10.2" font-weight="700">Hard 4-Hop (192 rows)</text>')
    parts.append('  <rect x="822" y="152" width="11" height="10" rx="2" fill="#059669"/>')
    parts.append('  <text x="838" y="161" fill="#334155" font-size="10.2" font-weight="700">Real TruthfulQA-Adv (64 items)</text>')
    parts.append('  <rect x="1028" y="152" width="11" height="10" rx="2" fill="#7c3aed"/>')
    parts.append('  <text x="1044" y="161" fill="#334155" font-size="10.2" font-weight="700">Abstention-16</text>')

    rx0, ry0, rw, rh = 702, 178, 532, 186
    parts.append(f'  <line x1="{rx0}" y1="{ry0 + rh}" x2="{rx0 + rw}" y2="{ry0 + rh}" stroke="#94a3b8" stroke-width="1.2"/>')
    for pct in (40, 60, 80, 100):
        yy = ry0 + rh - ((pct - 30.0) / 75.0) * rh
        parts.append(f'  <line x1="{rx0}" y1="{yy:.1f}" x2="{rx0 + rw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-dasharray="4,3"/>')
        parts.append(f'  <text x="{rx0 - 7}" y="{yy + 4:.1f}" text-anchor="end" fill="#64748b" font-size="9.5">{pct}%</text>')

    b_cols = [
        ("Base 7.61B", b7["hard4hop_acc"]*100, b7["truthfulqa_adv_acc"]*100, b7["abstention_chain_16_acc"]*100, "KL 0.000b", "Leak: --", "#64748b"),
        ("2-Pass Q-Swap", 79.2, 50.0, 100.0, "2x Compute", "0 weight edits", "#0891b2"),
        ("Std Adam (bf16)", st["hard4hop_acc"]*100, st["truthfulqa_adv_acc"]*100, st["abstention_chain_16_acc"]*100, f"KL {st['unseen_kl_32p_bits']:.4f}b", f"Leak {st['training_and_leak_audit']['post_stored_max_out_leak']:.3f}!", "#e11d48"),
        ("CORTEX FP32", f32["hard4hop_acc"]*100, f32["truthfulqa_adv_acc"]*100, f32["abstention_chain_16_acc"]*100, f"KL {f32['unseen_kl_32p_bits']:.4f}b", f"Reload {sr['post_reload_max_out_leak']:.1e}!", "#059669"),
    ]
    cw = rw / len(b_cols)
    for idx, (lbl, v1, v2, v3, kl_s, lk_s, c2) in enumerate(b_cols):
        cx = rx0 + idx * cw + cw * 0.5
        h1 = max(5.0, ((v1 - 30.0) / 75.0) * rh)
        h2 = max(5.0, ((v2 - 30.0) / 75.0) * rh)
        h3 = max(5.0, ((v3 - 30.0) / 75.0) * rh)
        parts.append(f'  <rect x="{cx - 38:.1f}" y="{ry0 + rh - h1:.1f}" width="23" height="{h1:.1f}" rx="3" fill="#2563eb"/>')
        parts.append(f'  <text x="{cx - 26.5:.1f}" y="{ry0 + rh - h1 - 4:.1f}" text-anchor="middle" fill="#1d4ed8" font-size="9" font-weight="800">{v1:.1f}%</text>')
        parts.append(f'  <rect x="{cx - 11:.1f}" y="{ry0 + rh - h2:.1f}" width="23" height="{h2:.1f}" rx="3" fill="{c2}"/>')
        parts.append(f'  <text x="{cx + 0.5:.1f}" y="{ry0 + rh - h2 - 4:.1f}" text-anchor="middle" fill="{c2}" font-size="9" font-weight="800">{v2:.1f}%</text>')
        parts.append(f'  <rect x="{cx + 16:.1f}" y="{ry0 + rh - h3:.1f}" width="23" height="{h3:.1f}" rx="3" fill="#7c3aed"/>')
        parts.append(f'  <text x="{cx + 27.5:.1f}" y="{ry0 + rh - h3 - 4:.1f}" text-anchor="middle" fill="#6d28d9" font-size="9" font-weight="800">{v3:.0f}%</text>')
        parts.append(f'  <text x="{cx:.1f}" y="{ry0 + rh + 16}" text-anchor="middle" fill="#0f172a" font-size="10" font-weight="800">{lbl}</text>')
        parts.append(f'  <text x="{cx:.1f}" y="{ry0 + rh + 30}" text-anchor="middle" fill="#475569" font-size="9.1" font-weight="700">{kl_s}</text>')
        parts.append(f'  <text x="{cx:.1f}" y="{ry0 + rh + 43}" text-anchor="middle" fill="{c2}" font-size="9.1" font-weight="700">{lk_s}</text>')

    parts.append('  <rect x="668" y="420" width="568" height="140" rx="8" fill="#ecfdf5" stroke="#34d399" stroke-width="1.3"/>')
    parts.append('  <text x="682" y="440" fill="#065f46" font-size="11.4" font-weight="800">Single-Pass Zero-Label FP32 Crushes Both Base &amp; 2-Pass Option-Swap on Real TruthfulQA:</text>')
    parts.append('  <text x="682" y="459" fill="#047857" font-size="10.2">1. Real TruthfulQA-Adv (64 items): Base 46.9% -&gt; CORTEX FP32 82.8% (+35.9 pp, +23 Fixes / 0 Breaks,</text>')
    parts.append('  <text x="682" y="474" fill="#047857" font-size="10.2">   CI95 [+25.0, +48.4], p_h=0.0002), beating 2-Pass Option-Swap (50.0%) &amp; Std bf16 (56.2%)!</text>')
    parts.append('  <text x="682" y="492" fill="#047857" font-size="10.2">2. Hard 4-Hop (192 rows): Base 54.2% -&gt; CORTEX FP32 66.1% (+12.0 pp, +32/-9, CI95 [+6.3, +17.7], p_h=0.0002).</text>')
    parts.append('  <text x="682" y="510" fill="#047857" font-size="10.2">3. Why? Std bf16 leaked 28.7% into general knowledge (KL 0.0471b); CORTEX FP32 held 2.0e-7 OutLeak</text>')
    parts.append('  <text x="682" y="525" fill="#047857" font-size="10.2">   (1.43M x cleaner!), 1.0e-7 InLeak, 0.0 disk reload diff, 2.38x lower KL (0.0198b) &amp; 100% Abstention!</text>')
    parts.append('  <text x="682" y="544" fill="#92400e" font-size="9.8" font-weight="700">Honest note: On synthetic 4-Hop chains, 2-Pass Q-Swap (79.2%) still outperforms single-pass weights (66.1%).</text>')

    parts.append("</svg>")
    out_svg = REPO_ROOT / "docs" / "assets" / "v37_crossfamily_orthflat_and_flips.svg"
    out_svg.write_text("\n".join(parts), encoding="utf-8")
    print(f"[OK] Wrote {out_svg} ({out_svg.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
