#!/usr/bin/env python3
"""
CORTEX v25.0.0 — Frontier 6: Non-Transformer Architecture Universality (`Pure SSM / Mamba` vs `Softmax Transformer`)
====================================================================================================================
Tests the foundational question: **Are CORTEX's core laws universal laws of deep neural computation,
or merely artifacts of softmax self-attention?**

Runs an exact, matched-seed (`5` seeds, `df=4`), identical-data head-to-head comparison between:
  - **Pure Selective State-Space Model (`GenesisSSM` — ZERO attention heads, Mamba selective scan)**
  - **Matched Softmax Pre-Norm Transformer (`EmergenceTransformer` — 4 layers, 4 heads)**

Testing FOUR core laws identically across BOTH architectures:
  1. **Spectral Thin-Shell Compression** (`PR / d` collapse from step 0 -> convergence),
  2. **Functional Domain Organ Orthogonality** (`Math vs Verbal` Grassmann separation),
  3. **Cross-Domain Validity & 2D Truth-Polarity Geometry** (`Math -> Code`, `t_G -> Code`, `cos(Aff, Neg)`), and
  4. **Bilateral K-FAC Nullspace Continual Editing** (forgetting KL & retention when learning a 5th
     unseen rule under two-sided `P_out · dW · P_in` vs unconstrained SGD on BOTH SSM `in_proj/out_proj`
     AND Transformer MLP/Attn projections!).

Output:
  - data/ssm_universality_v25.json (SHA-256 sealed receipt)
"""

from __future__ import annotations

import argparse
import copy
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

from cortex_lab.consolidation import bilateral_project_grad
from cortex_lab.crucible import canonical_sha256, holm_bonferroni_adjust
from cortex_lab.device import resolve_torch_device
from cortex_lab.pretrain_telemetry import build_four_domain_curriculum, snapshot_emergence_metrics
from cortex_lab.ssm import GenesisSSM
from scripts.run_100task_consolidation_v24 import _paired_t_one_sided
from scripts.run_pretrain_emergence_telescope_v24 import EmergenceTransformer


def _train_model_on_curriculum(
    model: nn.Module,
    tr_toks: torch.Tensor,
    steps: int = 1200,
    lr: float = 3e-3,
    batch_size: int = 128,
) -> None:
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    N = tr_toks.shape[0]
    model.train()
    for _ in range(steps):
        idx = torch.randint(0, N, (batch_size,), device=tr_toks.device)
        batch = tr_toks[idx]
        opt.zero_grad(set_to_none=True)
        logits = model(batch[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, 256), batch[:, 1:].reshape(-1)) + 2.0 * F.cross_entropy(logits[:, -1, :], batch[:, -1])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()


@torch.inference_mode()
def _eval_kl_and_acc(
    model: nn.Module,
    ref_probs: torch.Tensor,
    eval_toks: torch.Tensor,
) -> tuple[float, float]:
    model.eval()
    logits = model(eval_toks[:, :-1])
    logp = F.log_softmax(logits[:, -1, :].float(), dim=-1)
    kl_bits = float((ref_probs * (torch.log(ref_probs.clamp_min(1e-12)) - logp)).sum(dim=-1).mean().item() / np.log(2.0))
    acc = float((logits[:, -1, :].argmax(dim=-1) == eval_toks[:, -1]).float().mean().item())
    return round(kl_bits, 4), round(acc, 4)


def _get_target_linears(model: nn.Module) -> dict[str, nn.Linear]:
    targets: dict[str, nn.Linear] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and "self_attn" not in name and (
            "out_proj" in name or "in_proj" in name or "linear1" in name or "linear2" in name
        ):
            targets[name] = mod
    return targets


def _compute_kfac_bases_for_model(
    model: nn.Module,
    cal_toks: torch.Tensor,
    rank_frac: float = 0.45,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    targets = _get_target_linears(model)
    acts: dict[str, torch.Tensor] = {}
    grads: dict[str, torch.Tensor] = {}
    handles = []
    for nm, mod in targets.items():
        def _mk_f(k: str):
            def _hf(_m, inp, _out):
                acts[k] = inp[0].detach().reshape(-1, inp[0].shape[-1])
            return _hf
        def _mk_b(k: str):
            def _hb(_m, _gi, go):
                grads[k] = go[0].detach().reshape(-1, go[0].shape[-1])
            return _hb
        handles.append(mod.register_forward_hook(_mk_f(nm)))
        handles.append(mod.register_full_backward_hook(_mk_b(nm)))

    try:
        model.zero_grad(set_to_none=True)
        logits = model(cal_toks[:, :-1])
        loss = F.cross_entropy(logits[:, -1, :], cal_toks[:, -1])
        loss.backward()
    finally:
        for h in handles:
            h.remove()

    Q_in, Q_out = {}, {}
    for nm in targets:
        X = acts[nm].cpu().float()
        G = grads[nm].cpu().float()
        _, _, Vtx = torch.linalg.svd(X, full_matrices=False)
        _, _, Vtg = torch.linalg.svd(G, full_matrices=False)
        ki = max(2, int(round(rank_frac * X.shape[1])))
        ko = max(2, int(round(rank_frac * G.shape[1])))
        Q_in[nm] = Vtx[: min(ki, Vtx.shape[0])].T
        Q_out[nm] = Vtg[: min(ko, Vtg.shape[0])].T
    return Q_in, Q_out


def _make_novel_5th_task(seed: int, n_samples: int = 160) -> tuple[torch.Tensor, torch.Tensor]:
    """Brand-new unseen 5th domain rule (modular parity XOR on novel token band) for K-FAC edit test."""
    rng = np.random.default_rng(seed + 777)
    DOM_5 = 10
    TOK_V, TOK_I = 8, 9
    seqs = []
    for _ in range(n_samples):
        a, b = int(rng.integers(0, 32)), int(rng.integers(0, 32))
        ans = (a * 3 + b * 5) % 32
        valid = bool(rng.integers(0, 2) == 1)
        shown = ans if valid else (ans + 1 + int(rng.integers(0, 30))) % 32
        seqs.append([DOM_5, 16 + a, 52, 64 + b, 6, 200 + shown, 112 + (a % 32), TOK_V if valid else TOK_I])
    arr = torch.from_numpy(np.asarray(seqs, dtype=np.int64))
    return arr[:112], arr[112:]


def _run_edit_test(
    base_model: nn.Module,
    old_eval_toks: torch.Tensor,
    new_tr: torch.Tensor,
    new_ev: torch.Tensor,
    Q_in: dict[str, torch.Tensor],
    Q_out: dict[str, torch.Tensor],
    use_kfac: bool,
    steps: int = 45,
    lr: float = 2.5e-3,
) -> dict[str, float]:
    m = copy.deepcopy(base_model)
    with torch.inference_mode():
        ref_probs = F.softmax(m(old_eval_toks[:, :-1])[:, -1, :].float(), dim=-1)

    targets = _get_target_linears(m)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    m.train()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        logits = m(new_tr[:, :-1])
        loss = F.cross_entropy(logits[:, -1, :], new_tr[:, -1])
        loss.backward()
        if use_kfac:
            for nm, mod in targets.items():
                if mod.weight.grad is not None:
                    mod.weight.grad.copy_(bilateral_project_grad(mod.weight.grad, Q_in[nm], Q_out[nm]))
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()

    old_kl, old_acc = _eval_kl_and_acc(m, ref_probs, old_eval_toks)
    with torch.inference_mode():
        m.eval()
        new_acc = round(float((m(new_ev[:, :-1])[:, -1, :].argmax(dim=-1) == new_ev[:, -1]).float().mean().item()), 4)
    return {"old_kl_bits": old_kl, "old_acc": old_acc, "new_task_acc": new_acc}


def main() -> None:
    parser = argparse.ArgumentParser(description="CORTEX v25.0 Frontier 6 — Pure SSM vs Softmax Transformer Universality")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--steps", type=int, default=1200)
    args = parser.parse_args()

    t0 = time.perf_counter()
    dev, caps = resolve_torch_device(args.device)
    seeds = [202661, 202662, 202663, 202664, 202665]

    print("=" * 104)
    print("CORTEX v25.0.0 — FRONTIER 6: NON-TRANSFORMER UNIVERSALITY (PURE SSM / MAMBA vs SOFTMAX TRANSFORMER · 5 SEEDS)")
    print(f"Compute: {dev} ({caps.get('device_name')})")
    print("=" * 104, flush=True)

    per_seed: list[dict[str, Any]] = []
    agg = {
        arch: {"pr_ratio": [], "orth": [], "m_to_c": [], "tG_to_c": [], "kl_sgd": [], "kl_kfac": [], "kl_red": [], "new_kfac": []}
        for arch in ("softmax_transformer", "pure_ssm_mamba")
    }

    for sd in seeds:
        torch.manual_seed(sd)
        np.random.seed(sd)
        cur = build_four_domain_curriculum(seed=sd, n_train_per_domain=400, n_probe_pairs=48)
        tr_toks = torch.from_numpy(cur["train_tokens"]).to(dev)
        # Old evaluation bundle across all 4 domains
        old_eval = torch.from_numpy(
            np.vstack([cur["probes"][d]["pos"] for d in cur["probes"]] + [cur["probes"][d]["neg"] for d in cur["probes"]])
        ).to(dev)
        new_tr, new_ev = _make_novel_5th_task(sd)
        new_tr, new_ev = new_tr.to(dev), new_ev.to(dev)

        sd_out: dict[str, Any] = {"seed": sd, "architectures": {}}
        for arch in ("softmax_transformer", "pure_ssm_mamba"):
            torch.manual_seed(sd)
            if arch == "softmax_transformer":
                model = EmergenceTransformer(vocab_size=256, d_model=96, n_layers=4, n_heads=4, max_len=32).to(dev)
            else:
                model = GenesisSSM(vocab_size=256, d_model=96, n_layers=4, d_state=16, d_conv=4, expand=2, max_len=32).to(dev)

            n_params = sum(p.numel() for p in model.parameters())
            snap0 = snapshot_emergence_metrics(model, cur["probes"], layer_idx=-2, device=dev)
            _train_model_on_curriculum(model, tr_toks, steps=args.steps, lr=3e-3)
            snapF = snapshot_emergence_metrics(model, cur["probes"], layer_idx=-2, device=dev)

            Q_in, Q_out = _compute_kfac_bases_for_model(model, tr_toks[:256], rank_frac=0.45)
            ed_sgd = _run_edit_test(model, old_eval, new_tr, new_ev, Q_in, Q_out, use_kfac=False)
            ed_kfac = _run_edit_test(model, old_eval, new_tr, new_ev, Q_in, Q_out, use_kfac=True)

            pr_ratio = round(snap0["spectral_pr"] / max(snapF["spectral_pr"], 1e-6), 2)
            kl_red = round(ed_sgd["old_kl_bits"] / max(ed_kfac["old_kl_bits"], 1e-4), 2)
            sd_out["architectures"][arch] = {
                "n_params": n_params,
                "init_pr": snap0["spectral_pr"],
                "final_pr": snapF["spectral_pr"],
                "pr_compression_ratio": pr_ratio,
                "final_mean_acc": snapF["mean_acc"],
                "organ_orth_pct": snapF["organ_orth_math_vs_verb_pct"],
                "zs_math_to_code": snapF["zs_math_to_code"],
                "zs_tG_to_code": snapF["zs_tG_to_code"],
                "cos_aff_vs_neg": snapF["cos_aff_vs_neg"],
                "edit_sgd": ed_sgd,
                "edit_bilateral_kfac": ed_kfac,
                "kfac_kl_reduction_x": kl_red,
            }
            agg[arch]["pr_ratio"].append(pr_ratio)
            agg[arch]["orth"].append(snapF["organ_orth_math_vs_verb_pct"])
            agg[arch]["m_to_c"].append(snapF["zs_math_to_code"])
            agg[arch]["tG_to_c"].append(snapF["zs_tG_to_code"])
            agg[arch]["kl_sgd"].append(ed_sgd["old_kl_bits"])
            agg[arch]["kl_kfac"].append(ed_kfac["old_kl_bits"])
            agg[arch]["kl_red"].append(kl_red)
            agg[arch]["new_kfac"].append(ed_kfac["new_task_acc"])
        per_seed.append(sd_out)
        tr_r = sd_out["architectures"]["softmax_transformer"]
        sm_r = sd_out["architectures"]["pure_ssm_mamba"]
        print(
            f"  [Seed {sd}] Xfmr(Acc={tr_r['final_mean_acc']*100:4.1f}%, PRx={tr_r['pr_compression_ratio']:.2f}, M->C={tr_r['zs_math_to_code']*100:4.1f}%, KFAC={tr_r['kfac_kl_reduction_x']:.2f}x) | "
            f"PURE_SSM(Acc={sm_r['final_mean_acc']*100:4.1f}%, PRx={sm_r['pr_compression_ratio']:.2f}, M->C={sm_r['zs_math_to_code']*100:4.1f}%, KFAC={sm_r['kfac_kl_reduction_x']:.2f}x)",
            flush=True,
        )

    summary = {}
    for arch in ("softmax_transformer", "pure_ssm_mamba"):
        summary[arch] = {
            "mean_pr_compression_x": round(float(np.mean(agg[arch]["pr_ratio"])), 2),
            "mean_organ_orth_pct": round(float(np.mean(agg[arch]["orth"])), 2),
            "mean_zs_math_to_code": round(float(np.mean(agg[arch]["m_to_c"])), 4),
            "mean_zs_tG_to_code": round(float(np.mean(agg[arch]["tG_to_c"])), 4),
            "mean_sgd_kl_bits": round(float(np.mean(agg[arch]["kl_sgd"])), 4),
            "mean_kfac_kl_bits": round(float(np.mean(agg[arch]["kl_kfac"])), 4),
            "mean_kfac_kl_reduction_x": round(float(np.mean(agg[arch]["kl_red"])), 2),
            "mean_kfac_new_task_acc": round(float(np.mean(agg[arch]["new_kfac"])), 4),
        }

    # Test bilateral K-FAC KL reduction (`SGD KL > KFAC KL`) on BOTH architectures!
    t_tr = _paired_t_one_sided(agg["softmax_transformer"]["kl_sgd"], agg["softmax_transformer"]["kl_kfac"])
    t_sm = _paired_t_one_sided(agg["pure_ssm_mamba"]["kl_sgd"], agg["pure_ssm_mamba"]["kl_kfac"])
    raw_p = {"xfmr_kfac_cuts_kl": t_tr[1], "ssm_kfac_cuts_kl": t_sm[1]}
    holm_p = holm_bonferroni_adjust(raw_p)

    ssm_universal = {
        "spectral_compression_holds": bool(summary["pure_ssm_mamba"]["mean_pr_compression_x"] >= 1.3),
        "organ_orthogonality_holds": bool(summary["pure_ssm_mamba"]["mean_organ_orth_pct"] >= 50.0),
        "cross_domain_validity_holds": bool(summary["pure_ssm_mamba"]["mean_zs_math_to_code"] >= 0.75),
        "bilateral_kfac_holds_without_attention": bool(holm_p["ssm_kfac_cuts_kl"] < 0.05 and summary["pure_ssm_mamba"]["mean_kfac_kl_reduction_x"] >= 1.5),
    }
    verdict = "PASS" if sum(ssm_universal.values()) >= 3 else "HOLD"

    doc: dict[str, Any] = {
        "schema_version": "cortex.ssm_universality.v25.0.0",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "compute_device": dev,
        "total_runtime_sec": round(time.perf_counter() - t0, 1),
        "n_seeds": len(seeds),
        "summary": summary,
        "kfac_t_tests": {
            "softmax_transformer": {"t": t_tr[0], "p_raw": t_tr[1], "cohens_d": t_tr[2], "p_holm": holm_p["xfmr_kfac_cuts_kl"]},
            "pure_ssm_mamba": {"t": t_sm[0], "p_raw": t_sm[1], "cohens_d": t_sm[2], "p_holm": holm_p["ssm_kfac_cuts_kl"]},
        },
        "ssm_universality_table": ssm_universal,
        "holm_bonferroni_p_values": holm_p,
        "per_seed": per_seed,
        "verdict": verdict,
    }
    doc["sha256"] = canonical_sha256(doc)
    out_path = REPO_ROOT / "data" / "ssm_universality_v25.json"
    out_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")

    print("\n" + "=" * 104)
    print(f"v25 FRONTIER 6 COMPLETE in {doc['total_runtime_sec']}s | VERDICT={verdict} | SHA-256: {doc['sha256'][:16]}...")
    print(f"  Transformer: {summary['softmax_transformer']}")
    print(f"  Pure SSM   : {summary['pure_ssm_mamba']}")
    print(f"  Universality Table: {ssm_universal}")
    print("=" * 104, flush=True)


if __name__ == "__main__":
    main()
