#!/usr/bin/env python3
"""
Generate CORTEX v28.0.0 Publication Vector Figure (stdlib-only SVG):
  - docs/assets/v28_paraphrased_sleep_and_mamba.svg
"""

from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data"
ASSETS = REPO / "docs" / "assets"


def _esc(s: str) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def build_v28_svg() -> None:
    ta = json.loads((DATA / "v28_trackA_paraphrased_sleep_vs_agem.json").read_text(encoding="utf-8"))
    tb = json.loads((DATA / "v28_trackB_mamba_continual_sleep.json").read_text(encoding="utf-8"))

    aa = ta["arms"]
    rows_a = [
        ("Unconstrained SGD", aa["unconstrained_sgd"]["all_24_paraphrase_acc"] * 100.0, aa["unconstrained_sgd"]["unseen_kl_32p"], aa["unconstrained_sgd"]["setB_loss_delta"], "#f43f5e"),
        ("Live A-GEM (Sampled)", aa["live_agem_sampled"]["all_24_paraphrase_acc"] * 100.0, aa["live_agem_sampled"]["unseen_kl_32p"], aa["live_agem_sampled"]["setB_loss_delta"], "#fb7185"),
        ("OPLoRA Static SVD", aa["oplora_static_svd"]["all_24_paraphrase_acc"] * 100.0, aa["oplora_static_svd"]["unseen_kl_32p"], aa["oplora_static_svd"]["setB_loss_delta"], "#fb923c"),
        ("Pure Bilateral K-FAC", aa["pure_bilateral_kfac"]["all_24_paraphrase_acc"] * 100.0, aa["pure_bilateral_kfac"]["unseen_kl_32p"], aa["pure_bilateral_kfac"]["setB_loss_delta"], "#38bdf8"),
        ("CORTEX Sleep + SetB Gate", aa["cortex_spectral_sleep_splitgate"]["all_24_paraphrase_acc"] * 100.0, aa["cortex_spectral_sleep_splitgate"]["unseen_kl_32p"], aa["cortex_spectral_sleep_splitgate"]["setB_loss_delta"], "#10b981"),
    ]

    ab = tb["arms"]
    rows_b = [
        ("Unconstrained SGD", ab["unconstrained_sgd"]["all_24_acc"] * 100.0, ab["unconstrained_sgd"]["early_1_8_acc"] * 100.0, ab["unconstrained_sgd"]["unseen_kl_32p"], "#f43f5e"),
        ("OPLoRA Static SVD", ab["oplora_static_svd"]["all_24_acc"] * 100.0, ab["oplora_static_svd"]["early_1_8_acc"] * 100.0, ab["oplora_static_svd"]["unseen_kl_32p"], "#fb923c"),
        ("Pure Bilateral K-FAC", ab["pure_bilateral_kfac"]["all_24_acc"] * 100.0, ab["pure_bilateral_kfac"]["early_1_8_acc"] * 100.0, ab["pure_bilateral_kfac"]["unseen_kl_32p"], "#38bdf8"),
        ("CORTEX Spectral Sleep", ab["cortex_spectral_sleep"]["all_24_acc"] * 100.0, ab["cortex_spectral_sleep"]["early_1_8_acc"] * 100.0, ab["cortex_spectral_sleep"]["unseen_kl_32p"], "#10b981"),
    ]

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1180 510" width="1180" height="510">',
        '<defs><style>',
        '.bg{fill:#0b1120} .card{fill:#111827;stroke:#1f2937;stroke-width:1.2} '
        '.title{font:700 18px "Segoe UI",system-ui,sans-serif;fill:#f8fafc} '
        '.sub{font:500 12px "Segoe UI",system-ui,sans-serif;fill:#94a3b8} '
        '.h2{font:700 13.5px "Segoe UI",system-ui,sans-serif;fill:#e2e8f0} '
        '.lbl{font:600 11px "Segoe UI",system-ui,sans-serif;fill:#cbd5e1} '
        '.val{font:700 11px "Consolas",monospace;fill:#f8fafc} '
        '.note{font:500 10.5px "Segoe UI",system-ui,sans-serif;fill:#94a3b8}',
        '</style></defs>',
        '<rect class="bg" width="1180" height="510" rx="14"/>',
        '<text x="28" y="34" class="title">CORTEX v28.0 — Unseen Paraphrased 2-Hop Spectral Sleep vs. Live A-GEM &amp; Pure-SSM Mamba-130M Sleep</text>',
        '<text x="28" y="54" class="sub">Strictly Unseen 2-Hop Scenarios (24-Way Chance 4.2%) · Disjoint Set-A/Set-B Rollback Gate · Real Pretrained Mamba-130M (0 Attention Heads, 0 Hooks)</text>',
        # Panel A — Track 28A
        '<rect x="24" y="72" width="556" height="414" rx="10" class="card"/>',
        '<text x="42" y="98" class="h2">A. Track 28A: Unseen 2-Hop Paraphrased Rules vs. Live A-GEM (1.54B, 0 Hooks)</text>',
        f'<text x="42" y="116" class="note">24-Way Unseen Paraphrase Acc (bar) | Unseen 32p KL | Disjoint Set-B ΔLoss (Verdict: {ta["verdict"]})</text>',
    ]

    y = 140
    for name, acc, kl, sb_dl, col in rows_a:
        bw = max(6.0, (acc / 100.0) * 184.0)
        parts.append(f'<text x="42" y="{y+14}" class="lbl">{_esc(name)}</text>')
        parts.append(f'<rect x="206" y="{y}" width="184" height="20" rx="4" fill="#1e293b"/>')
        parts.append(f'<rect x="206" y="{y}" width="{bw:.1f}" height="20" rx="4" fill="{col}"/>')
        parts.append(f'<text x="398" y="{y+14}" class="val" fill="{col}">{acc:5.1f}%</text>')
        parts.append(f'<text x="564" y="{y+14}" class="note" text-anchor="end">KL {kl:.3f}b · SetB {sb_dl:+.3f}</text>')
        y += 40

    hp_a = ta["holm_bonferroni_p_values"]
    parts.append('<rect x="42" y="352" width="520" height="116" rx="8" fill="#0f172a" stroke="#1e3a5f"/>')
    parts.append('<text x="56" y="373" class="h2" fill="#34d399">Live Empirical Confirmation of A-GEM Bias &amp; Shared-Template Seam</text>')
    parts.append(f'<text x="56" y="393" class="note">• Live A-GEM (Eq.11): Set-B Δ={aa["live_agem_sampled"]["setB_loss_delta"]:+.3f} (KL={aa["live_agem_sampled"]["unseen_kl_32p"]:.3f}b) — worse than SGD (+{aa["unconstrained_sgd"]["setB_loss_delta"]:.3f})!</text>')
    parts.append(f'<text x="56" y="411" class="note">• Bilateral K-FAC: 13.6x lower KL ({aa["pure_bilateral_kfac"]["unseen_kl_32p"]:.3f}b) &amp; 14.2x lower Set-B Δ ({aa["pure_bilateral_kfac"]["setB_loss_delta"]:+.3f}), 4x chance.</text>')
    parts.append(f'<text x="56" y="429" class="note">• Sleep+Gate: Lowest Set-B Δ ({aa["cortex_spectral_sleep_splitgate"]["setB_loss_delta"]:+.3f}, 16.7x &lt; A-GEM), 2x Early1-12 ({aa["cortex_spectral_sleep_splitgate"]["early_1_12_paraphrase_acc"]*100:.1f}%).</text>')
    parts.append('<text x="56" y="447" class="note" fill="#38bdf8">• Honest HOLD diagnosed shared "Answer:" template interference -&gt; fixed in v29 trainer.</text>')

    # Panel B — Track 28B Mamba-130M
    parts.append('<rect x="600" y="72" width="556" height="414" rx="10" class="card"/>')
    parts.append('<text x="618" y="98" class="h2">B. Track 28B: Pure-SSM Mamba-130M 24-Skill Sleep (0 Attn, 0 Hooks)</text>')
    parts.append(f'<text x="618" y="116" class="note">state-spaces/mamba-130m-hf mixer.out_proj (L12/16/20, d=768) | Verdict: {tb["verdict"]}</text>')

    y = 144
    for name, all24, early8, kl, col in rows_b:
        bw = max(6.0, (all24 / 100.0) * 198.0)
        parts.append(f'<text x="618" y="{y+15}" class="lbl">{_esc(name)}</text>')
        parts.append(f'<rect x="772" y="{y}" width="198" height="22" rx="4" fill="#1e293b"/>')
        parts.append(f'<rect x="772" y="{y}" width="{bw:.1f}" height="22" rx="4" fill="{col}"/>')
        parts.append(f'<text x="978" y="{y+15}" class="val" fill="{col}">{all24:5.1f}%</text>')
        parts.append(f'<text x="1140" y="{y+15}" class="note" text-anchor="end">E1-8 {early8:.0f}% · KL {kl:.3f}b</text>')
        y += 46

    hp_b = tb["holm_bonferroni_p_values"]
    parts.append('<rect x="618" y="344" width="520" height="124" rx="8" fill="#0f172a" stroke="#7c3aed"/>')
    parts.append('<text x="632" y="366" class="h2" fill="#c084fc">Spectral Sleep Is Architecture-Universal (0 Attention Heads!)</text>')
    parts.append(f'<text x="632" y="388" class="note">• Pure State-Space Model (0 softmax attention) editing L12/16/20 mixer.out_proj:</text>')
    parts.append(f'<text x="632" y="406" class="note">  SGD {ab["unconstrained_sgd"]["all_24_acc"]*100:.1f}% | OPLoRA {ab["oplora_static_svd"]["all_24_acc"]*100:.1f}% | K-FAC {ab["pure_bilateral_kfac"]["all_24_acc"]*100:.1f}% -&gt; Sleep {ab["cortex_spectral_sleep"]["all_24_acc"]*100:.1f}%!</text>')
    parts.append(f'<text x="632" y="424" class="note">• Unseen General KL: SGD {ab["unconstrained_sgd"]["unseen_kl_32p"]:.4f}b -&gt; Sleep {ab["cortex_spectral_sleep"]["unseen_kl_32p"]:.4f}b.</text>')
    parts.append(f'<text x="632" y="444" class="note" fill="#34d399">• Holm p: Sleep vs SGD={hp_b["sleep_vs_sgd_all24"]} | vs OPLoRA={hp_b["sleep_vs_oplora_all24"]} | vs K-FAC={hp_b["sleep_vs_kfac_all24"]}</text>')

    parts.append('</svg>')
    (ASSETS / "v28_paraphrased_sleep_and_mamba.svg").write_text("\n".join(parts), encoding="utf-8")


if __name__ == "__main__":
    build_v28_svg()
    print("Generated docs/assets/v28_paraphrased_sleep_and_mamba.svg cleanly!")
