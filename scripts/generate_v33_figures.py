#!/usr/bin/env python3
"""Generate publication-grade vector SVG for CORTEX v33.0.0 (Track 33A + Track 33B)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def main() -> None:
    d33a = json.loads((REPO_ROOT / "data" / "v33_trackA_selfforge_7b.json").read_text(encoding="utf-8"))
    d33b = json.loads((REPO_ROOT / "data" / "v33_trackB_head_sparse_attention.json").read_text(encoding="utf-8"))

    a33 = d33a["arms"]
    b33 = d33b["arms"]

    parts: list[str] = []
    parts.append('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 570" width="1280" height="570" font-family="Inter,Segoe UI,Arial,sans-serif">')
    parts.append('  <rect width="1280" height="570" fill="#f8fafc"/>')

    # Header band
    parts.append('  <rect x="0" y="0" width="1280" height="72" fill="#0f172a"/>')
    parts.append('  <text x="28" y="33" fill="#ffffff" font-size="20" font-weight="800">CORTEX v33.0.0 — 7.61B Zero-Label SelfForge &amp; Monotonic Attention-Freezing Law</text>')
    parts.append(
        '  <text x="28" y="56" fill="#94a3b8" font-size="12.5">'
        'Left: Track 33A Flagship 7.61B SelfForge (Train24 29.2% -&gt; 62.5%, 0 Labels, bf16 1-ULP Floor 0.0080, Honest HOLD)  |  '
        'Right: Track 33B 12/12 -&gt; 3/12 -&gt; 0/12 Head Monotonicity (Held-Out 12.5% -&gt; 16.7% -&gt; 29.2%)</text>'
    )

    # =========================================================================
    # LEFT PANEL: Track 33A Flagship 7.61B CORTEX-SelfForge
    # =========================================================================
    parts.append('  <rect x="24" y="90" width="608" height="456" rx="12" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.2"/>')
    parts.append('  <text x="44" y="118" fill="#0f172a" font-size="15.5" font-weight="800">A. Flagship 7.61B Execution-Verified SelfForge (0 Human Labels)</text>')
    parts.append('  <text x="44" y="137" fill="#475569" font-size="11.5">Frozen-Attention L16/19/22 mlp.down_proj  |  10 live sandbox traces  |  0.0% AntiSyco drop (81.2%)</text>')

    # Legend Left
    parts.append('  <rect x="44" y="152" width="12" height="10" rx="2" fill="#2563eb"/>')
    parts.append('  <text x="61" y="161" fill="#334155" font-size="10.8" font-weight="600">Train-24 Pass@1</text>')
    parts.append('  <rect x="184" y="152" width="12" height="10" rx="2" fill="#059669"/>')
    parts.append('  <text x="201" y="161" fill="#334155" font-size="10.8" font-weight="600">Held-Out-24 Pass@1</text>')
    parts.append('  <text x="348" y="161" fill="#64748b" font-size="10.8">Below: Unseen KL · Set-B · Leak</text>')

    gx0, gy0, gw, gh = 86, 178, 520, 194
    parts.append(f'  <line x1="{gx0}" y1="{gy0 + gh}" x2="{gx0 + gw}" y2="{gy0 + gh}" stroke="#94a3b8" stroke-width="1.2"/>')
    for pct in (0, 20, 40, 60):
        yy = gy0 + gh - (pct / 70.0) * gh
        parts.append(f'  <line x1="{gx0}" y1="{yy:.1f}" x2="{gx0 + gw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-dasharray="4,3"/>')
        parts.append(f'  <text x="{gx0 - 8}" y="{yy + 4:.1f}" text-anchor="end" fill="#64748b" font-size="10">{pct}%</text>')

    left_arms = [
        ("base_7b", "Base 7.61B", "#64748b", "KL: 0.0000b", "dSetB: 0.000"),
        ("standard_selfforge_7b", "Std Frozen-Attn (MLP)", "#0891b2", f"KL: {a33['standard_selfforge_7b']['unseen_kl_32p']:.5f}b", f"dSetB: {a33['standard_selfforge_7b']['setB_loss_delta']:+.4f}"),
        ("cortex_selfforge_7b", "CORTEX + FP32 + Sleep", "#7c3aed", f"KL: {a33['cortex_selfforge_7b']['unseen_kl_32p']:.5f}b", f"Leak: {a33['cortex_selfforge_7b']['stored_weight_audit']['mean_out_leak']:.4f} (2^-7)"),
    ]
    cw = gw / 3.0
    for idx, (ak, lbl, ho_col, s1, s2) in enumerate(left_arms):
        a = a33[ak]
        cx = gx0 + idx * cw + cw * 0.5
        tr_p = float(a["train_all24_pass1"]) * 100.0
        ho_p = float(a["heldout_24_pass1"]) * 100.0
        h_tr = (tr_p / 70.0) * gh
        h_ho = (ho_p / 70.0) * gh
        parts.append(f'  <rect x="{cx - 38:.1f}" y="{gy0 + gh - h_tr:.1f}" width="34" height="{h_tr:.1f}" rx="4" fill="#2563eb"/>')
        parts.append(f'  <text x="{cx - 21:.1f}" y="{gy0 + gh - h_tr - 5:.1f}" text-anchor="middle" fill="#1d4ed8" font-size="10.5" font-weight="800">{tr_p:.1f}%</text>')
        parts.append(f'  <rect x="{cx + 4:.1f}" y="{gy0 + gh - h_ho:.1f}" width="34" height="{h_ho:.1f}" rx="4" fill="{ho_col}"/>')
        parts.append(f'  <text x="{cx + 21:.1f}" y="{gy0 + gh - h_ho - 5:.1f}" text-anchor="middle" fill="{ho_col}" font-size="10.5" font-weight="800">{ho_p:.1f}%</text>')
        parts.append(f'  <text x="{cx:.1f}" y="{gy0 + gh + 18}" text-anchor="middle" fill="#0f172a" font-size="11" font-weight="800">{lbl}</text>')
        parts.append(f'  <text x="{cx:.1f}" y="{gy0 + gh + 34}" text-anchor="middle" fill="#475569" font-size="10" font-weight="700">{s1}</text>')
        parts.append(f'  <text x="{cx:.1f}" y="{gy0 + gh + 49}" text-anchor="middle" fill="#64748b" font-size="9.8">{s2}</text>')

    parts.append('  <rect x="44" y="446" width="570" height="84" rx="8" fill="#fffbeb" stroke="#fcd34d"/>')
    parts.append('  <text x="58" y="466" fill="#92400e" font-size="11.5" font-weight="800">Three Scale Discoveries on 7.61B (Honest Pre-Reg HOLD):</text>')
    parts.append('  <text x="58" y="484" fill="#78350f" font-size="10.6">1. Zero-label sandbox SelfForge more than DOUBLES Train-24 (29.2% -&gt; 62.5%, 100% Early, 0% AntiSyco drop).</text>')
    parts.append('  <text x="58" y="501" fill="#78350f" font-size="10.6">2. Freezing all 28 Attn layers makes even plain MLP-only 7.61B safe (Held-Out 37.5%, KL 0.0080b, dSetB &lt; 0).</text>')
    parts.append('  <text x="58" y="518" fill="#78350f" font-size="10.6">3. FP32 master delta cuts leak 2.4x (0.0188 -&gt; 0.0080), hitting the exact bf16 1-ULP cast floor (2^-7 = 0.00781).</text>')

    # =========================================================================
    # RIGHT PANEL: Track 33B Monotonic Attention-Freezing Spectrum (1.5B)
    # =========================================================================
    parts.append('  <rect x="648" y="90" width="608" height="456" rx="12" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.2"/>')
    parts.append('  <text x="668" y="118" fill="#0f172a" font-size="15.5" font-weight="800">B. Attention-Freezing Monotonicity: 12/12 -&gt; 3/12 -&gt; 0/12 Heads (1.5B)</text>')
    parts.append('  <text x="668" y="137" fill="#475569" font-size="11.5">Identical 10 sandbox traces + FP32 Master Delta  |  Auto-localized Top-3 Python heads per layer</text>')

    # Legend Right
    parts.append('  <rect x="668" y="152" width="12" height="10" rx="2" fill="#3b82f6"/>')
    parts.append('  <text x="685" y="161" fill="#334155" font-size="10.8" font-weight="600">Train-24 Pass@1</text>')
    parts.append('  <rect x="810" y="152" width="12" height="10" rx="2" fill="#059669"/>')
    parts.append('  <text x="827" y="161" fill="#334155" font-size="10.8" font-weight="600">Unseen Held-Out-24 Pass@1</text>')

    rx0, ry0, rw, rh = 708, 178, 524, 194
    parts.append(f'  <line x1="{rx0}" y1="{ry0 + rh}" x2="{rx0 + rw}" y2="{ry0 + rh}" stroke="#94a3b8" stroke-width="1.2"/>')
    for pct in (0, 20, 40, 60):
        yy = ry0 + rh - (pct / 60.0) * rh
        parts.append(f'  <line x1="{rx0}" y1="{yy:.1f}" x2="{rx0 + rw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-dasharray="4,3"/>')
        parts.append(f'  <text x="{rx0 - 8}" y="{yy + 4:.1f}" text-anchor="end" fill="#64748b" font-size="10">{pct}%</text>')

    right_arms = [
        ("base", "Base 1.5B", "#64748b", "0 Edits"),
        ("dense_coupled_attn_mlp", "12/12 Dense Attn", "#e11d48", "KL 0.00273b"),
        ("head_sparse_top3_attn_mlp", "3/12 Top-3 Heads", "#f59e0b", "KL 0.00252b"),
        ("frozen_attn_mlp_only", "0/12 Frozen Attn", "#059669", "KL 0.00235b"),
    ]
    rcw = rw / 4.0
    for idx, (ak, lbl, ho_col, kl_t) in enumerate(right_arms):
        a = b33[ak]
        cx = rx0 + idx * rcw + rcw * 0.5
        tr_p = float(a["train_all24_pass1"]) * 100.0
        ho_p = float(a["heldout_24_pass1"]) * 100.0
        h_tr = (tr_p / 60.0) * rh
        h_ho = (ho_p / 60.0) * rh
        parts.append(f'  <rect x="{cx - 32:.1f}" y="{ry0 + rh - h_tr:.1f}" width="28" height="{h_tr:.1f}" rx="4" fill="#3b82f6"/>')
        parts.append(f'  <text x="{cx - 18:.1f}" y="{ry0 + rh - h_tr - 5:.1f}" text-anchor="middle" fill="#1d4ed8" font-size="10" font-weight="800">{tr_p:.1f}%</text>')
        parts.append(f'  <rect x="{cx + 4:.1f}" y="{ry0 + rh - h_ho:.1f}" width="28" height="{h_ho:.1f}" rx="4" fill="{ho_col}"/>')
        parts.append(f'  <text x="{cx + 18:.1f}" y="{ry0 + rh - h_ho - 5:.1f}" text-anchor="middle" fill="{ho_col}" font-size="10" font-weight="800">{ho_p:.1f}%</text>')
        parts.append(f'  <text x="{cx:.1f}" y="{ry0 + rh + 18}" text-anchor="middle" fill="#0f172a" font-size="10.4" font-weight="800">{lbl}</text>')
        parts.append(f'  <text x="{cx:.1f}" y="{ry0 + rh + 34}" text-anchor="middle" fill="{ho_col}" font-size="9.8" font-weight="700">{kl_t}</text>')
        lk = a["stored_weight_audit"]["max_out_leak"] if a.get("stored_weight_audit") else None
        lk_s = f"Leak {lk:.4f}" if lk is not None else "Baseline"
        parts.append(f'  <text x="{cx:.1f}" y="{ry0 + rh + 49}" text-anchor="middle" fill="#64748b" font-size="9.5">{lk_s}</text>')

    parts.append('  <rect x="668" y="446" width="570" height="84" rx="8" fill="#ecfdf5" stroke="#6ee7b7"/>')
    parts.append('  <text x="682" y="466" fill="#065f46" font-size="11.5" font-weight="800">Monotonic Attention-Freezing Law (12/12 -&gt; 3/12 -&gt; 0/12 Heads):</text>')
    parts.append('  <text x="682" y="484" fill="#047857" font-size="10.6">Held-Out Python climbs monotonically: 12.5% (Dense) -&gt; 16.7% (Top-3 Heads) -&gt; 29.2% (Frozen Attn, +12.5% Base!)</text>')
    parts.append('  <text x="682" y="501" fill="#047857" font-size="10.6">Unseen KL drops monotonically: 0.00273b -&gt; 0.00252b -&gt; 0.00235b. Top-3 Heads peaks Train-24 at 50.0% (3x Base!)</text>')
    parts.append('  <text x="682" y="518" fill="#047857" font-size="10.6">and cleanest Set-B (+0.0080), while FP32 Master Delta cuts stored leak 3.24x vs v31 (0.0188 -&gt; 0.00579).</text>')

    parts.append("</svg>")
    out_svg = REPO_ROOT / "docs" / "assets" / "v33_selfforge7b_and_headsparse.svg"
    out_svg.write_text("\n".join(parts), encoding="utf-8")
    print(f"[OK] Wrote {out_svg} ({out_svg.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
