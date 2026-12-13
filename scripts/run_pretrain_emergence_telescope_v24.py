#!/usr/bin/env python3
"""
CORTEX v24.0.0 — Frontier 4: First-Principles Pretraining Emergence Telescope (Step 0 -> Convergence)
=====================================================================================================
Instruments 5 independent seeds of Genesis Transformers trained from random initialization (step 0)
on a coupled 4-Domain Symbolic Curriculum (`Math`, `Code`, `Affirmative Facts`, `Negated Facts`),
capturing mechanistic snapshots every 150 steps to catch FOUR emergent phase transitions LIVE:

  1. Spectral Compression (`PR / d` collapse from random init -> low-rank manifold),
  2. Functional Organ Separation (`Math vs Verbal` Grassmann orthogonality),
  3. Two-Stage Formal -> Verbal Crystallization (does `Math <-> Code` cross-domain validity
     lock BEFORE `Verbal -> Formal` snaps onto it during pretraining?), and
  4. Buerger 2D Truth-Polarity Bifurcation (`cos(t_aff, t_neg)` evolving as negation flips
     truth value, measuring `||t_G|| / ||t_P||` and zero-shot `t_G -> Code` transfer!).

Output:
  - data/pretrain_emergence_telescope_v24.json (SHA-256 sealed receipt)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from cortex_lab.crucible import canonical_sha256, holm_bonferroni_adjust
from cortex_lab.device import resolve_torch_device
from cortex_lab.pretrain_telemetry import build_four_domain_curriculum, snapshot_emergence_metrics


class EmergenceTransformer(nn.Module):
    """Clean 4-layer Pre-Norm Transformer (`d=96, 4 heads`) returning per-layer hidden states."""

    def __init__(self, vocab_size: int = 256, d_model: int = 96, n_layers: int = 4, n_heads: int = 4, max_len: int = 32) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=d_model,
                    nhead=n_heads,
                    dim_feedforward=4 * d_model,
                    dropout=0.0,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(n_layers)
            ]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, return_hidden: bool = False) -> Any:
        B, T = input_ids.shape
        pos = torch.arange(T, device=input_ids.device).unsqueeze(0)
        h = self.tok_emb(input_ids) + self.pos_emb(pos)
        mask = nn.Transformer.generate_square_subsequent_mask(T, device=input_ids.device)
        hiddens = []
        for blk in self.blocks:
            h = blk(h, src_mask=mask, is_causal=True)
            if return_hidden:
                hiddens.append(h)
        logits = self.lm_head(self.ln_f(h))
        if return_hidden:
            return logits, hiddens
        return logits


def main() -> None:
    parser = argparse.ArgumentParser(description="CORTEX v24.0 Frontier 4 — Step-0 Pretraining Emergence Telescope")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--steps", type=int, default=1800)
    parser.add_argument("--snap-every", type=int, default=150)
    args = parser.parse_args()

    t0 = time.perf_counter()
    dev, caps = resolve_torch_device(args.device)
    seeds = [202641, 202642, 202643, 202644, 202645]

    print("=" * 104)
    print(f"CORTEX v24.0.0 — FRONTIER 4: STEP-0 PRETRAINING EMERGENCE TELESCOPE (5 SEEDS x {args.steps} STEPS)")
    print(f"Compute: {dev} ({caps.get('device_name')})")
    print("=" * 104, flush=True)

    per_seed: list[dict[str, Any]] = []
    for sd in seeds:
        torch.manual_seed(sd)
        np.random.seed(sd)
        cur = build_four_domain_curriculum(seed=sd, n_train_per_domain=420, n_probe_pairs=48)
        tr_toks = torch.from_numpy(cur["train_tokens"]).to(dev)
        N_tr = tr_toks.shape[0]

        model = EmergenceTransformer(vocab_size=256, d_model=96, n_layers=4, n_heads=4, max_len=32).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-2)

        snaps: list[dict[str, Any]] = []
        t_formal_lock: int | None = None
        t_verbal_snap: int | None = None
        t_polarity_emerge: int | None = None

        for step in range(0, args.steps + 1):
            if step % args.snap_every == 0:
                sn = snapshot_emergence_metrics(model, cur["probes"], layer_idx=-2, device=dev)
                sn["step"] = int(step)
                snaps.append(sn)
                if t_formal_lock is None and sn["zs_math_to_code"] >= 0.75:
                    t_formal_lock = int(step)
                if t_verbal_snap is None and sn["zs_tG_to_code"] >= 0.75:
                    t_verbal_snap = int(step)
                if t_polarity_emerge is None and sn["accs"]["aff_fact"] >= 0.85 and sn["accs"]["neg_fact"] >= 0.85:
                    t_polarity_emerge = int(step)

            if step == args.steps:
                break

            model.train()
            idx = torch.randint(0, N_tr, (128,), device=dev)
            batch = tr_toks[idx]
            opt.zero_grad(set_to_none=True)
            logits = model(batch[:, :-1])
            # Predict next token across full sequence (with 3x weight on final validity judgment token!)
            loss_all = F.cross_entropy(logits.reshape(-1, 256), batch[:, 1:].reshape(-1))
            loss_val = F.cross_entropy(logits[:, -1, :], batch[:, -1])
            loss = loss_all + 2.0 * loss_val
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        s0, sF = snaps[0], snaps[-1]
        per_seed.append(
            {
                "seed": sd,
                "t_formal_lock": t_formal_lock,
                "t_verbal_snap": t_verbal_snap,
                "t_polarity_emerge": t_polarity_emerge,
                "step0": s0,
                "final": sF,
                "trajectory": snaps,
            }
        )
        print(
            f"  [Seed {sd}] Acc: {s0['mean_acc']*100:4.1f}%->{sF['mean_acc']*100:5.1f}% | "
            f"PR: {s0['spectral_pr']:4.1f}->{sF['spectral_pr']:4.1f} | "
            f"M->C={sF['zs_math_to_code']*100:5.1f}% (lock@{t_formal_lock}) | "
            f"tG->C={sF['zs_tG_to_code']*100:5.1f}% (snap@{t_verbal_snap}) | "
            f"cos(Aff,Neg): {s0['cos_aff_vs_neg']:+.3f}->{sF['cos_aff_vs_neg']:+.3f} | "
            f"Orth={sF['organ_orth_math_vs_verb_pct']:4.1f}%",
            flush=True,
        )

    # Aggregate mean trajectory across 5 seeds
    n_snaps = len(per_seed[0]["trajectory"])
    mean_traj: list[dict[str, Any]] = []
    for si in range(n_snaps):
        st = per_seed[0]["trajectory"][si]["step"]
        mean_traj.append(
            {
                "step": st,
                "mean_acc": round(float(np.mean([ps["trajectory"][si]["mean_acc"] for ps in per_seed])), 4),
                "spectral_pr": round(float(np.mean([ps["trajectory"][si]["spectral_pr"] for ps in per_seed])), 3),
                "cos_math_code": round(float(np.mean([ps["trajectory"][si]["cos_math_code"] for ps in per_seed])), 4),
                "cos_tG_formal": round(float(np.mean([ps["trajectory"][si]["cos_tG_formal"] for ps in per_seed])), 4),
                "cos_aff_vs_neg": round(float(np.mean([ps["trajectory"][si]["cos_aff_vs_neg"] for ps in per_seed])), 4),
                "tG_over_tP_ratio": round(float(np.mean([ps["trajectory"][si]["tG_over_tP_ratio"] for ps in per_seed])), 4),
                "zs_math_to_code": round(float(np.mean([ps["trajectory"][si]["zs_math_to_code"] for ps in per_seed])), 4),
                "zs_tG_to_code": round(float(np.mean([ps["trajectory"][si]["zs_tG_to_code"] for ps in per_seed])), 4),
                "organ_orth_pct": round(float(np.mean([ps["trajectory"][si]["organ_orth_math_vs_verb_pct"] for ps in per_seed])), 2),
            }
        )

    # Check emergence laws across all 5 seeds
    mean_final = mean_traj[-1]
    mean_init = mean_traj[0]
    pr_compressed = bool(mean_final["spectral_pr"] < 0.70 * mean_init["spectral_pr"])
    formal_transfer_emerged = bool(mean_final["zs_math_to_code"] >= 0.85)
    tG_transfer_emerged = bool(mean_final["zs_tG_to_code"] >= 0.75)
    verdict = "PASS" if (pr_compressed and formal_transfer_emerged and tG_transfer_emerged) else "HOLD"

    doc: dict[str, Any] = {
        "schema_version": "cortex.pretrain_emergence_telescope.v24.0.0",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "compute_device": dev,
        "total_runtime_sec": round(time.perf_counter() - t0, 1),
        "n_seeds": len(seeds),
        "steps": args.steps,
        "mean_trajectory": mean_traj,
        "summary": {
            "init_pr": mean_init["spectral_pr"],
            "final_pr": mean_final["spectral_pr"],
            "pr_compression_ratio": round(mean_init["spectral_pr"] / max(mean_final["spectral_pr"], 1e-6), 2),
            "final_mean_acc": mean_final["mean_acc"],
            "final_zs_math_to_code": mean_final["zs_math_to_code"],
            "final_zs_tG_to_code": mean_final["zs_tG_to_code"],
            "init_cos_aff_vs_neg": mean_init["cos_aff_vs_neg"],
            "final_cos_aff_vs_neg": mean_final["cos_aff_vs_neg"],
            "final_organ_orth_pct": mean_final["organ_orth_pct"],
            "seed_formal_locks": [ps["t_formal_lock"] for ps in per_seed],
            "seed_verbal_snaps": [ps["t_verbal_snap"] for ps in per_seed],
        },
        "gate_breakdown": {
            "pr_compressed": pr_compressed,
            "formal_transfer_emerged": formal_transfer_emerged,
            "tG_transfer_emerged": tG_transfer_emerged,
        },
        "per_seed": per_seed,
        "verdict": verdict,
    }
    doc["sha256"] = canonical_sha256(doc)
    out_path = REPO_ROOT / "data" / "pretrain_emergence_telescope_v24.json"
    out_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")

    print("\n" + "=" * 104)
    print(f"v24 FRONTIER 4 COMPLETE in {doc['total_runtime_sec']}s | VERDICT={verdict} | SHA-256: {doc['sha256'][:16]}...")
    print(f"  Summary: {doc['summary']}")
    print("=" * 104, flush=True)


if __name__ == "__main__":
    main()
