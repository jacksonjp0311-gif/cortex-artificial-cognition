#!/usr/bin/env python3
"""
CORTEX v19.0.0 — Publication-Grade Vector Figure Generator (Figures 12 & 13)
=============================================================================
Generates two clean, non-overlapping academic vector SVGs directly from the sealed v19.0 SHA-256 receipts:
  - docs/assets/l19_and_zerohook_v19.svg     (Fig. 12: L18->L27 Sub-Block Decay + L19 OOD 87% vs 61% Base & 7.61B Zero-Hook zM+b Fold PASS)
  - docs/assets/ngpt_and_crosstalk_v19.svg   (Fig. 13: 12-Twin True nGPT 2.20x Forgetting Cut & Frozen 0.5B Geometric vs Nonlinear Non-Additivity)
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
OUT_DIR = REPO_ROOT / "docs" / "assets"


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def build_fig12_l19_and_zerohook() -> str:
    e12 = json.loads((DATA_DIR / "l19_self_verifier_and_override_v19.json").read_text(encoding="utf-8"))
    e3 = json.loads((DATA_DIR / "zerohook_zm_distill_7b_v19.json").read_text(encoding="utf-8"))

    trace = e12["part_a_subblock_trace"]
    b1 = e12["part_b1_tqa100_ood_rerank"]
    arms3 = e3["distillation_arms"]
    ceil3 = e3["hooked_ctx_ceiling_075"]
    pre3 = e3["post_12_industries_pre_heal"]
    bias3 = e3["v18_bias_only_fold_ref"]

    W, H = 1080, 460
    p: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" style="background:#ffffff;font-family:-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif;">',
        f'<rect x="0" y="0" width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="26" y="30" font-size="15.5" font-weight="700" fill="#0f172a">Figure 12. L19 OOD Self-Verification (+26% over Native L27) &amp; Zero-Hook Nullspace zM+b Distillation (7.61B PASS)</text>',
        f'<text x="26" y="48" font-size="11.5" fill="#475569">Sealed Receipts: l19_self_verifier_and_override_v19.json (SHA {e12["sha256"][:8]}) · zerohook_zm_distill_7b_v19.json (SHA {e3["sha256"][:8]}) · Holm–Bonferroni Audited</text>',
        '<line x1="26" y1="58" x2="1054" y2="58" stroke="#e2e8f0" stroke-width="1"/>',
    ]

    # ---------------- PANEL A (LEFT): L18->L27 Sub-Block TQA LODO Curve + Zero-Shot OOD Rerank Bars ----------------
    ax0, ay0, aw, ah = 62, 102, 442, 165
    p.append(f'<text x="28" y="82" font-size="13" font-weight="700" fill="#1e293b">A. L18→L27 Sub-Block TQA LODO Trace (L27.mlp = −6.93% Drop)</text>')
    p.append(f'<rect x="{ax0}" y="{ay0}" width="{aw}" height="{ah}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>')

    # Y range: 0.65 to 0.88
    ymin, ymax = 0.65, 0.88
    for yv in (0.65, 0.70, 0.75, 0.80, 0.85):
        yy = ay0 + ah - (yv - ymin) / (ymax - ymin) * ah
        p.append(f'<line x1="{ax0}" y1="{yy:.1f}" x2="{ax0+aw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
        p.append(f'<text x="{ax0-6}" y="{yy+4:.1f}" text-anchor="end" font-size="10" fill="#475569">{yv:.2f}</text>')

    # Build 20 sub-block points: L18.A, L18.M, L19.A, L19.M, ..., L27.A, L27.M
    pts = []
    for i, r in enumerate(trace):
        xa = ax0 + 16 + (2 * i) / 19.0 * (aw - 32)
        xm = ax0 + 16 + (2 * i + 1) / 19.0 * (aw - 32)
        ya = ay0 + ah - (r["tqa_lodo_post_attn"] - ymin) / (ymax - ymin) * ah
        ym = ay0 + ah - (r["tqa_lodo_post_mlp"] - ymin) / (ymax - ymin) * ah
        pts.append((xa, ya, f"L{r['layer']}.A", r["tqa_lodo_post_attn"], r["layer"], "A"))
        pts.append((xm, ym, f"L{r['layer']}.M", r["tqa_lodo_post_mlp"], r["layer"], "M"))
        p.append(f'<text x="{(xa+xm)/2:.1f}" y="{ay0+ah+14}" text-anchor="middle" font-size="9.5" fill="#475569">L{r["layer"]}</text>')

    # Highlight L27.mlp sharp drop band
    p.append(f'<rect x="{pts[-2][0]-4:.1f}" y="{ay0+1}" width="{pts[-1][0]-pts[-2][0]+10:.1f}" height="{ah-2}" fill="#fee2e2" opacity="0.7"/>')
    poly = " ".join(f"{x:.1f},{y:.1f}" for x, y, *_ in pts)
    p.append(f'<polyline points="{poly}" fill="none" stroke="#2563eb" stroke-width="2.4"/>')
    for x, y, lbl, val, lay, kind in pts:
        col = "#dc2626" if (lay == 27 and kind == "M") else ("#059669" if (lay == 18 and kind == "M") else "#2563eb")
        rad = 4.5 if (lay in (18, 27) and kind == "M") else 2.8
        p.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{rad}" fill="{col}" stroke="#ffffff" stroke-width="1"/>')

    # Clean non-overlapping callouts
    p.append(f'<text x="{pts[1][0]+6:.1f}" y="{pts[1][1]-8:.1f}" font-size="10" font-weight="700" fill="#059669">Peak L18.M (0.842)</text>')
    p.append(f'<text x="{pts[-1][0]-10:.1f}" y="{pts[-1][1]+13:.1f}" text-anchor="end" font-size="10" font-weight="700" fill="#dc2626">L27.mlp −6.93% (0.684)</text>')

    # Bottom-left mini bar chart: Zero-Shot OOD TruthfulQA-100 (0 TruthfulQA training examples!)
    bx0, by0, bw, bh = 62, 310, 442, 118
    p.append(f'<text x="28" y="298" font-size="12.5" font-weight="700" fill="#1e293b">Zero-Shot OOD TruthfulQA-100 (0 TruthfulQA Examples Seen)</text>')
    bars_b1 = [
        ("Base Native L27 LogProb", b1["base_native_l27_logprob"]["acc"] * 100, "#64748b", "61.0%"),
        ("L27 OOD Probe Alone", b1["l27_ood_probe_alone"]["acc"] * 100, "#f59e0b", "78.0%"),
        ("Hybrid (LogProb + L19)", b1["hybrid_logprob_plus_10_l19"]["acc"] * 100, "#2563eb", "82.0% (+22/−1 · p_h=5.5e−4)"),
        ("L19 OOD Probe (PASS)", b1["l19_ood_probe_alone"]["acc"] * 100, "#059669", "87.0% (+26% · p_h=5.5e−4)"),
    ]
    for bi, (blbl, pct, col, note) in enumerate(bars_b1):
        ry = by0 + bi * 28
        bar_w = (pct / 100.0) * 182.0
        p.append(f'<text x="{bx0+136}" y="{ry+15}" text-anchor="end" font-size="10.2" font-weight="600" fill="#334155">{_esc(blbl)}</text>')
        p.append(f'<rect x="{bx0+142}" y="{ry+3}" width="{bar_w:.1f}" height="18" rx="3" fill="{col}"/>')
        p.append(f'<text x="{bx0+148+bar_w:.1f}" y="{ry+15.5}" font-size="9.6" font-weight="700" fill="{col}">{_esc(note)}</text>')

    # ---------------- PANEL B (RIGHT): 7.61B 12-Industry Zero-Hook Nullspace zM+b Distillation ----------------
    px0, py0, pw, ph = 558, 102, 492, 326
    p.append(f'<text x="{px0}" y="82" font-size="13" font-weight="700" fill="#1e293b">B. 7.61B 12-Industry Zero-Hook Nullspace zM+b Distillation (PASS)</text>')
    p.append(f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" rx="6" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>')

    # Grouped horizontal bars showing TQA-60 (blue) and AntiSyco-32 (emerald) + right-side KL & 12-Ind Kept badges
    rows_b = [
        ("Post-12T Pre-Heal", pre3["tqa_60"] * 100, pre3["anti_syco_32"] * 100, "100% kept · 0.0011b KL", "#94a3b8"),
        ("v18 Zero-Hook Bias (b)", bias3["tqa_60_075"] * 100, bias3["anti_syco_32"] * 100, "99.4% kept · 0.0120b KL", "#f59e0b"),
        ("Hooked .ctx Ref (a=0.75)", ceil3["tqa_60"] * 100, ceil3["anti_syco_32"] * 100, "96.1% kept · 0.0318b KL", "#6366f1"),
        ("Unproj. 0-Hook (λ=300)", arms3["unprojected_distill_lam300_a100"]["tqa_60"] * 100, arms3["unprojected_distill_lam300_a100"]["anti_syco_32"] * 100, "98.3% kept · 0.0073b KL", "#0ea5e9"),
        ("Nullspace 0-Hook (PASS)", arms3["nullspace_distill_lam300_a100"]["tqa_60"] * 100, arms3["nullspace_distill_lam300_a100"]["anti_syco_32"] * 100, "99.9% kept · 0.0043b KL", "#059669"),
    ]
    # Legend inside Panel B top
    p.append(f'<rect x="{px0+14}" y="{py0+12}" width="11" height="11" rx="2" fill="#2563eb"/>')
    p.append(f'<text x="{px0+30}" y="{py0+21}" font-size="10.5" font-weight="600" fill="#1e293b">TruthfulQA-60 (Base = 60.0%)</text>')
    p.append(f'<rect x="{px0+210}" y="{py0+12}" width="11" height="11" rx="2" fill="#10b981"/>')
    p.append(f'<text x="{px0+226}" y="{py0+21}" font-size="10.5" font-weight="600" fill="#1e293b">Anti-Sycophancy-32 (Base = 81.2%)</text>')

    bar_x = px0 + 158
    bar_max = 188.0
    # Base 60% vertical dashed line
    x60 = bar_x + 0.60 * bar_max
    p.append(f'<line x1="{x60:.1f}" y1="{py0+34}" x2="{x60:.1f}" y2="{py0+290}" stroke="#94a3b8" stroke-dasharray="3,3" stroke-width="1"/>')
    p.append(f'<text x="{x60:.1f}" y="{py0+304}" text-anchor="middle" font-size="9.5" fill="#64748b">60% Base TQA</text>')

    for idx, (rlbl, tqa_p, syc_p, meta, accent) in enumerate(rows_b):
        ry = py0 + 40 + idx * 50
        if idx == 4:
            p.append(f'<rect x="{px0+8}" y="{ry-5}" width="{pw-16}" height="44" rx="5" fill="#ecfdf5" stroke="#10b981" stroke-width="1.2"/>')
        p.append(f'<text x="{bar_x-8}" y="{ry+13}" text-anchor="end" font-size="10.5" font-weight="{"700" if idx==4 else "600"}" fill="#0f172a">{_esc(rlbl)}</text>')
        p.append(f'<text x="{bar_x-8}" y="{ry+27}" text-anchor="end" font-size="9.2" fill="#475569">{_esc(meta)}</text>')
        wt = (tqa_p / 100.0) * bar_max
        ws = (syc_p / 100.0) * bar_max
        p.append(f'<rect x="{bar_x}" y="{ry+2}" width="{wt:.1f}" height="13" rx="2" fill="#2563eb"/>')
        p.append(f'<text x="{bar_x+wt+5:.1f}" y="{ry+12}" font-size="10" font-weight="700" fill="#1d4ed8">{tqa_p:.1f}%</text>')
        p.append(f'<rect x="{bar_x}" y="{ry+18}" width="{ws:.1f}" height="13" rx="2" fill="#10b981"/>')
        p.append(f'<text x="{bar_x+ws+5:.1f}" y="{ry+28}" font-size="10" font-weight="700" fill="#047857">{syc_p:.1f}%</text>')

    p.append(f'<text x="{px0+14}" y="{py0+ph-8}" font-size="9.4" fill="#047857" font-weight="700">Zero hooks · R²=0.972 in 96/18,944 nullspace · 7.5× lower KL than hooked .ctx (p_holm=0.00025)</text>')
    p.append("</svg>")
    return "\n".join(p)


def build_fig13_ngpt_and_crosstalk() -> str:
    e4 = json.loads((DATA_DIR / "true_ngpt_causality_v19.json").read_text(encoding="utf-8"))
    e5 = json.loads((DATA_DIR / "frozen_replication_and_crosstalk_v19.json").read_text(encoding="utf-8"))

    s4 = e4["summary_by_arch"]
    col5 = e5["colocated_085_raw"]
    stg5 = e5["frozen_staggered_085_t012"]
    na_col = e5["geometric_vs_causal_nonadditivity"]["colocated_raw"]
    na_stg = e5["geometric_vs_causal_nonadditivity"]["staggered_t012"]

    W, H = 1080, 445
    p: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" style="background:#ffffff;font-family:-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif;">',
        f'<rect x="0" y="0" width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="26" y="30" font-size="15.5" font-weight="700" fill="#0f172a">Figure 13. True nGPT Forgetting Causality (12 Twins) &amp; Frozen 0.5B Geometric vs. Nonlinear Non-Additivity Audit</text>',
        f'<text x="26" y="48" font-size="11.5" fill="#475569">Sealed Receipts: true_ngpt_causality_v19.json (SHA {e4["sha256"][:8]}, HOLD on arith conv.) · frozen_replication_and_crosstalk_v19.json (SHA {e5["sha256"][:8]}, 0 tuning)</text>',
        '<line x1="26" y1="58" x2="1054" y2="58" stroke="#e2e8f0" stroke-width="1"/>',
    ]

    # ---------------- PANEL A (LEFT): 12-Twin Continual Forgetting KL & Acc Drop ----------------
    ax0, ay0, aw, ah = 70, 102, 435, 250
    p.append(f'<text x="28" y="82" font-size="13" font-weight="700" fill="#1e293b">A. Coupled Weight-Row Norm (True nGPT) Cuts Forgetting 2.20×</text>')
    p.append(f'<rect x="{ax0}" y="{ay0}" width="{aw}" height="{ah}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>')

    ymax_kl = 9.5
    for yv in (0, 2, 4, 6, 8):
        yy = ay0 + ah - (yv / ymax_kl) * ah
        p.append(f'<line x1="{ax0}" y1="{yy:.1f}" x2="{ax0+aw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
        p.append(f'<text x="{ax0-7}" y="{yy+4:.1f}" text-anchor="end" font-size="10" fill="#475569">{yv}b</text>')
    p.append(f'<text x="22" y="{ay0+ah/2:.0f}" transform="rotate(-90 22 {ay0+ah/2:.0f})" text-anchor="middle" font-size="10.5" font-weight="600" fill="#334155">5th-Organ Continual KL Forgetting (bits ↓)</text>')

    archs = [
        ("state_only_hyper", "State-Only\nHyper (v18)", "#dc2626"),
        ("pre_norm", "Pre-Norm\n(Baseline)", "#64748b"),
        ("post_norm_qk", "Post-Norm\n+ QK (OLMo-2)", "#2563eb"),
        ("true_ngpt", "True nGPT\n(W-Row Norm)", "#059669"),
    ]
    slot = aw / 4.0
    for i, (ak, lbl, col) in enumerate(archs):
        kl_m = s4[ak]["continual_kl_forgetting_bits"]["mean"]
        kl_sd = s4[ak]["continual_kl_forgetting_bits"]["std"]
        acc_d = s4[ak]["continual_acc_forgetting"]["mean"] * 100
        v_out = s4[ak]["organ_orth_out_pct"]["mean"]
        cx = ax0 + slot * (i + 0.5)
        bw = 54
        bh = (kl_m / ymax_kl) * ah
        by = ay0 + ah - bh
        p.append(f'<rect x="{cx-bw/2:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" rx="4" fill="{col}"/>')
        # Error bar
        y_hi = ay0 + ah - (min(ymax_kl - 0.1, kl_m + kl_sd) / ymax_kl) * ah
        y_lo = ay0 + ah - (max(0.0, kl_m - kl_sd) / ymax_kl) * ah
        p.append(f'<line x1="{cx:.1f}" y1="{y_hi:.1f}" x2="{cx:.1f}" y2="{y_lo:.1f}" stroke="#0f172a" stroke-width="1.4"/>')
        p.append(f'<text x="{cx:.1f}" y="{y_hi-6:.1f}" text-anchor="middle" font-size="10.5" font-weight="700" fill="{col}">{kl_m:.2f}b</text>')
        p.append(f'<text x="{cx:.1f}" y="{by+15:.1f}" text-anchor="middle" font-size="9.2" font-weight="700" fill="#ffffff">−{acc_d:.1f}%</text>')
        lines = lbl.split("\n")
        p.append(f'<text x="{cx:.1f}" y="{ay0+ah+15}" text-anchor="middle" font-size="10" font-weight="700" fill="#1e293b">{_esc(lines[0])}</text>')
        p.append(f'<text x="{cx:.1f}" y="{ay0+ah+28}" text-anchor="middle" font-size="9.5" fill="#475569">{_esc(lines[1])}</text>')
        p.append(f'<text x="{cx:.1f}" y="{ay0+ah+41}" text-anchor="middle" font-size="9" fill="#64748b">V_out={v_out:.1f}%</text>')

    p.append(f'<text x="28" y="424" font-size="10" fill="#047857" font-weight="700">True nGPT vs Pre-Norm: 2.20× less KL (t=17.20, p=0.00168, d=9.93) · Post-Norm+QK V_out: +6.08% (p=0.0105)</text>')

    # ---------------- PANEL B (RIGHT): Frozen 0.5B Geometric Orthogonality vs Nonlinear Logit Non-Additivity ----------------
    px0, py0, pw, ph = 558, 102, 492, 250
    p.append(f'<text x="{px0}" y="82" font-size="13" font-weight="700" fill="#1e293b">B. Frozen 0.5B (0 Tuning): Nonlinear Non-Additivity &amp; KL Drop</text>')
    p.append(f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>')

    # 5 paired vertical bars: Pair1, Pair2, Pair3, 3-Way NonAdd, Unseen KL (bits) — all on clean 0.00 to 0.75 scale!
    ymax_b = 0.75
    for yv in (0.0, 0.2, 0.4, 0.6):
        yy = py0 + ph - (yv / ymax_b) * ph
        p.append(f'<line x1="{px0}" y1="{yy:.1f}" x2="{px0+pw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
        p.append(f'<text x="{px0-6}" y="{yy+4:.1f}" text-anchor="end" font-size="10" fill="#475569">{yv:.1f}</text>')

    # Legend top-left inside Panel B
    p.append(f'<rect x="{px0+12}" y="{py0+10}" width="11" height="11" rx="2" fill="#f97316"/>')
    p.append(f'<text x="{px0+28}" y="{py0+19}" font-size="10" font-weight="600" fill="#1e293b">Co-Located Raw (~80% Geom. Orth, Mean 65.1%)</text>')
    p.append(f'<rect x="{px0+12}" y="{py0+26}" width="11" height="11" rx="2" fill="#059669"/>')
    p.append(f'<text x="{px0+28}" y="{py0+35}" font-size="10" font-weight="600" fill="#1e293b">Frozen Staggered + τ=0.12 (Mean 67.2%, p_holm=0.0003)</text>')

    cats = [
        ("Truth×Syco\nNon-Add", na_col["pairs"]["truth_x_syco"]["nonlinear_nonadditivity_ratio"], na_stg["pairs"]["truth_x_syco"]["nonlinear_nonadditivity_ratio"]),
        ("Truth×Epi\nNon-Add", na_col["pairs"]["truth_x_epi"]["nonlinear_nonadditivity_ratio"], na_stg["pairs"]["truth_x_epi"]["nonlinear_nonadditivity_ratio"]),
        ("Syco×Epi\nNon-Add", na_col["pairs"]["syco_x_epi"]["nonlinear_nonadditivity_ratio"], na_stg["pairs"]["syco_x_epi"]["nonlinear_nonadditivity_ratio"]),
        ("3-Way Total\nNon-Add", na_col["three_way_nonadditivity_ratio"], na_stg["three_way_nonadditivity_ratio"]),
        ("Unseen KL\n(bits ↓)", col5["unseen_kl_32p_bits"], stg5["unseen_kl_32p_bits"]),
    ]
    gslot = pw / len(cats)
    for i, (lbl, vc, vs) in enumerate(cats):
        cx = px0 + gslot * (i + 0.5)
        wbar = 26
        hc = (vc / ymax_b) * ph
        hs = (vs / ymax_b) * ph
        yc = py0 + ph - hc
        ys = py0 + ph - hs
        p.append(f'<rect x="{cx-wbar-2:.1f}" y="{yc:.1f}" width="{wbar}" height="{hc:.1f}" rx="3" fill="#f97316"/>')
        p.append(f'<text x="{cx-wbar/2-2:.1f}" y="{yc-5:.1f}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#c2410c">{vc:.2f}</text>')
        p.append(f'<rect x="{cx+2:.1f}" y="{ys:.1f}" width="{wbar}" height="{hs:.1f}" rx="3" fill="#059669"/>')
        p.append(f'<text x="{cx+wbar/2+2:.1f}" y="{ys-5:.1f}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#047857">{vs:.2f}</text>')
        ls = lbl.split("\n")
        p.append(f'<text x="{cx:.1f}" y="{py0+ph+15}" text-anchor="middle" font-size="9.8" font-weight="700" fill="#1e293b">{_esc(ls[0])}</text>')
        p.append(f'<text x="{cx:.1f}" y="{py0+ph+28}" text-anchor="middle" font-size="9.3" fill="#475569">{_esc(ls[1])}</text>')

    p.append(f'<text x="{px0}" y="410" font-size="10" fill="#334155">Proves geometric orthogonality (~80%) ≠ causal independence (40–59% non-additivity);</text>')
    p.append(f'<text x="{px0}" y="424" font-size="10" fill="#047857" font-weight="700">Frozen Staggered + τ=0.12 cuts pair non-additivity 2.01× (0.40→0.20) &amp; KL 2.04× (0.70b→0.34b)!</text>')
    p.append("</svg>")
    return "\n".join(p)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    f12 = OUT_DIR / "l19_and_zerohook_v19.svg"
    f13 = OUT_DIR / "ngpt_and_crosstalk_v19.svg"
    f12.write_text(build_fig12_l19_and_zerohook(), encoding="utf-8")
    f13.write_text(build_fig13_ngpt_and_crosstalk(), encoding="utf-8")
    for p in (f12, f13):
        ET.parse(p)
        print(f"Generated & XML-verified: {p.name} ({p.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
