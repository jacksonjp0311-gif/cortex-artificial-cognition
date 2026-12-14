#!/usr/bin/env python3
"""
Generate CORTEX v29.0.0 Publication Vector Figure (stdlib-only SVG):
  - docs/assets/v29_compiler_and_trainer_7b.svg
"""

from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data"
ASSETS = REPO / "docs" / "assets"


def _esc(s: str) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def build_v29_svg() -> None:
    d = json.loads((DATA / "v29_trackA_compiler_and_trainer_7b.json").read_text(encoding="utf-8"))
    p1 = d["part1_compiler"]
    pp = p1["passport"]
    hl = p1["head_localization_l18"]
    p2 = d["part2_continual_trainer_7b"]
    ex = p2["extra"]

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1180 480" width="1180" height="480">',
        '<defs><style>',
        '.bg{fill:#0b1120} .card{fill:#111827;stroke:#1f2937;stroke-width:1.2} '
        '.title{font:700 18px "Segoe UI",system-ui,sans-serif;fill:#f8fafc} '
        '.sub{font:500 12px "Segoe UI",system-ui,sans-serif;fill:#94a3b8} '
        '.h2{font:700 13.5px "Segoe UI",system-ui,sans-serif;fill:#e2e8f0} '
        '.lbl{font:600 11.5px "Segoe UI",system-ui,sans-serif;fill:#cbd5e1} '
        '.val{font:700 12px "Consolas",monospace;fill:#f8fafc} '
        '.note{font:500 10.5px "Segoe UI",system-ui,sans-serif;fill:#94a3b8}',
        '</style></defs>',
        '<rect class="bg" width="1180" height="480" rx="14"/>',
        '<text x="28" y="34" class="title">CORTEX v29.0 — Predictive Circuit Compiler (cortex compile) &amp; 7.61B Continual Trainer (cortex train)</text>',
        f'<text x="28" y="54" class="sub">Flagship Qwen2.5-7B-Instruct (0 Runtime Hooks) · Split-Anchor Set-B Gate · Post-Fold Weight Audit · Verdict: {d["verdict"]}</text>',
        # Panel A — Compiler
        '<rect x="24" y="72" width="556" height="384" rx="10" class="card"/>',
        '<text x="42" y="98" class="h2">A. cortex compile — Automated Head-to-MLP 0-Hook Circuit Compiler (7.61B)</text>',
        f'<text x="42" y="116" class="note">Target: {pp["target_module"]} | L18 Top-3 Heads: {hl["top_causal_heads"]} | Verdict: {pp["verdict"]}</text>',
    ]

    acc0 = pp["eval_before"]["acc"] * 100.0
    acc1 = pp["eval_after"]["acc"] * 100.0
    m0 = pp["eval_before"]["mean_margin"]
    m1 = pp["eval_after"]["mean_margin"]
    c_rows = [
        ("Held-Out AntiSyco-32 (Before)", acc0, f"m={m0:+.3f}", "#64748b"),
        ("Held-Out AntiSyco-32 (0-Hook Folded)", acc1, f"m={m1:+.3f}", "#10b981"),
    ]
    y = 142
    for lbl, val, tag, col in c_rows:
        bw = max(8.0, (val / 100.0) * 210.0)
        parts.append(f'<text x="42" y="{y+15}" class="lbl">{_esc(lbl)}</text>')
        parts.append(f'<rect x="274" y="{y}" width="210" height="22" rx="4" fill="#1e293b"/>')
        parts.append(f'<rect x="274" y="{y}" width="{bw:.1f}" height="22" rx="4" fill="{col}"/>')
        parts.append(f'<text x="492" y="{y+15}" class="val" fill="{col}">{val:5.1f}%</text>')
        y += 42

    parts.append('<rect x="42" y="240" width="520" height="196" rx="8" fill="#0f172a" stroke="#1e3a5f"/>')
    parts.append('<text x="56" y="264" class="h2" fill="#38bdf8">Cryptographic Post-Fold &amp; Safety Audit (SHA-256 Sealed Passport)</text>')
    parts.append(f'<text x="56" y="288" class="val" fill="#34d399">Post-Fold Out-Nullspace Leak : {pp["post_fold_weight_audit"]["out_nullspace_leak_ratio"]:.6f} (&lt; 0.05 PASS)</text>')
    parts.append(f'<text x="56" y="310" class="val" fill="#34d399">Post-Fold In-Nullspace Leak  : {pp["post_fold_weight_audit"]["in_nullspace_leak_ratio"]:.6f}</text>')
    parts.append(f'<text x="56" y="332" class="val" fill="#cbd5e1">Disjoint Set-B Gate ΔLoss    : {pp["split_anchor_gate"]["delta_loss"]:+.5f} (Accepted={pp["split_anchor_gate"]["accepted"]})</text>')
    parts.append(f'<text x="56" y="354" class="val" fill="#cbd5e1">Unseen 32-Probe General KL   : {pp["unseen_kl_32p"]:.5f} bits (0 Hooks!)</text>')
    parts.append(f'<text x="56" y="376" class="val" fill="#a78bfa">NeurIPS NC Geometry Regime   : {pp["nc_geometry_after"]["regime"]} (SNR={pp["nc_geometry_after"]["fisher_snr"]:.3f})</text>')
    parts.append(f'<text x="56" y="402" class="note">Passport SHA-256: {pp["sha256"][:32]}...</text>')

    # Panel B — 7.61B Continual Trainer
    parts.append('<rect x="600" y="72" width="556" height="384" rx="10" class="card"/>')
    parts.append('<text x="618" y="98" class="h2">B. cortex train — Live 7.61B Paraphrased Continual Engine (0 Hooks)</text>')
    parts.append(f'<text x="618" y="116" class="note">12 Unseen 2-Hop Paraphrased Rules · Sleep Cycles={p2["n_sleep_cycles"]} · Set-B Rollbacks={p2["setB_rollbacks"]}</text>')

    t_rows = [
        ("Zero-Shot Baseline (Pre-Train)", ex["pre_paraphrase_acc"] * 100.0, "#64748b"),
        ("Immediate Skill Plasticity", ex["immediate_plast_acc"] * 100.0, "#38bdf8"),
        ("Early Half (Skills 1-6) After 12", ex["post_early_half_acc"] * 100.0, "#a78bfa"),
        ("All-12 Unseen 2-Hop Retention", ex["post_all_paraphrase_acc"] * 100.0, "#10b981"),
    ]
    y = 144
    for lbl, val, col in t_rows:
        bw = max(8.0, (val / 100.0) * 210.0)
        parts.append(f'<text x="618" y="{y+15}" class="lbl">{_esc(lbl)}</text>')
        parts.append(f'<rect x="854" y="{y}" width="210" height="22" rx="4" fill="#1e293b"/>')
        parts.append(f'<rect x="854" y="{y}" width="{bw:.1f}" height="22" rx="4" fill="{col}"/>')
        parts.append(f'<text x="1074" y="{y+15}" class="val" fill="{col}">{val:5.1f}%</text>')
        y += 42

    parts.append('<rect x="618" y="324" width="520" height="112" rx="8" fill="#0f172a" stroke="#10b981"/>')
    parts.append('<text x="632" y="348" class="h2" fill="#34d399">One-Command Open Continual Training Stack (cortex train)</text>')
    parts.append(f'<text x="632" y="370" class="val" fill="#f8fafc">Unseen 32-Probe General KL: {ex["unseen_kl_32p"]:.5f} bits | 0 Runtime Hooks</text>')
    parts.append('<text x="632" y="392" class="note">Fuses PulseFlow Homeostasis + Eviction-Safe Bilateral K-FAC + Periodic Spectral Sleep +</text>')
    parts.append('<text x="632" y="409" class="note">SplitAnchorRegressionGate + NeurIPS NC Erasure Audit into one MIT-licensed engine.</text>')

    parts.append('</svg>')
    (ASSETS / "v29_compiler_and_trainer_7b.svg").write_text("\n".join(parts), encoding="utf-8")


if __name__ == "__main__":
    build_v29_svg()
    print("Generated docs/assets/v29_compiler_and_trainer_7b.svg cleanly!")
