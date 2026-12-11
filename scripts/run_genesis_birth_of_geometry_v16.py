#!/usr/bin/env python3
"""
CORTEX v16.0 — Breakthrough Experiment C: Birth of the Spectral Thin Shell From Step 0
======================================================================================
Trains a brand-new custom PyTorch SwiGLU Transformer (d_model=96, 2 layers, 4 heads)
from PURE RANDOM WEIGHTS on (a + b) mod 53 (50/50 train/unseen-val split), measuring
EXACT full-rank (N=512 > d=96) Spectral MRI (PR, PR/d, matched Gaussian MP null ratio,
gamma_head, gamma_tail, Tr(G_out)) from Step 0 through memorization -> grokking ->
generalization!

Outputs:
  - data/genesis_geometry_v16.json (SHA-256 sealed receipt)
  - models_forged/genesis_mod53_v16.pt (reusable trained Genesis checkpoint)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from cortex_lab.genesis import train_genesis_model


def main() -> None:
    print("=" * 80)
    print("CORTEX v16.0 — Genesis Lab: Watching the Spectral Thin Shell Form From Step 0")
    print("=" * 80, flush=True)

    def _log(snap: dict) -> None:
        print(
            f"  step={snap['step']:4d} | tr_acc={snap['train_acc']*100:5.1f}% va_acc={snap['val_acc']*100:5.1f}% "
            f"| PR={snap['pr']:5.2f} ({snap['pr_over_d']*100:4.1f}% of d, {snap['pr_tightness_vs_null']:4.2f}x null) "
            f"| gamma_tail={snap['gamma_tail']:.2f} | Tr(G_out)={snap['tr_g_out']:.4f}",
            flush=True,
        )

    report = train_genesis_model(
        name="Genesis-Mod53-v16",
        task="mod_add_grok",
        d_model=96,
        n_layers=2,
        n_heads=4,
        activation="swiglu",
        steps=1400,
        lr=2.5e-3,
        weight_decay=1.0,
        modulus=53,
        mri_every=50,
        save_dir=REPO_ROOT / "models_forged",
        progress_cb=_log,
        seed=202616,
    )

    out_path = REPO_ROOT / "data" / "genesis_geometry_v16.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("-" * 80)
    print(
        f"DONE in {report['elapsed_sec']}s | Step0 PR={report['step0_pr']} -> Final PR={report['final_pr']} "
        f"({report['pr_birth_collapse_factor']}x collapse, {report['final_tightness_vs_null']}x vs MP Null) "
        f"| Val Acc={report['final_val_acc']*100:.1f}% | SHA-256={report['sha256'][:16]}",
        flush=True,
    )


if __name__ == "__main__":
    main()
