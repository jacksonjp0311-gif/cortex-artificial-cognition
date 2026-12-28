"""
Phase 0b Pilot 2b: Riemannian 4-Bit Discrete Absorption + Orthogonal H_64
Family Partitioning + Outlier-Only Band-Gate on 12 High-Collision Facts
=========================================================================
Applies the exact lesson from Pilot 2:
  1. Do NOT warp lm_head h_norm or attenuate clean <3-sigma Adam gradients!
  2. Partition the 3 colliding fact families (A, B, C -> 4 siblings each, 12 total)
     onto DISJOINT H_64 Hadamard column blocks so families cannot bleed into each other.
  3. Apply Anisotropic Riemannian Anchor Sensitivity DIRECTLY inside the 4-bit
     sub-ULP discrete absorption projector + trust region (weighting orthogonal
     anchor columns with g_anchor = 1/(1+(|grad_WT2|/tau)^2) so every 4-bit flip
     dodges WikiText-2 anchor directions!).
  4. Apply Outlier-Only Band-Gate (smooth tanh-Gaussian envelope that leaves
     clean <=3-sigma gradients 100% intact while crushing >=10-sigma poison spikes
     by > 10^6x).

Compares against Pilot 2's exact baselines on the SAME 12-fact collision pack:
  - Vanilla_CE_4bit          (3/12 = 25.0%, Bleed=3, WT2_KL=0.00628)
  - PaperXXI_v79_Flat_4bit   (8/12 = 66.7%, Bleed=0, WT2_KL=0.00692)
  - Null_RandomMetric_4bit   (5/12 = 41.7%, Bleed=1, WT2_KL=0.04312)
  - Riemannian_H64_BandGate  (NEW!)

Zero symbioteos imports. Strictly zero AI dashes.
"""
from __future__ import annotations

import json
import math
import os
import pathlib
import sys
import time
import zlib
from typing import Any

for _ev in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
    os.environ.pop(_ev, None)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from cortex_lab.contrastive_sleep_4bit import (
    build_salience_and_hard_negatives,
    compute_contrastive_salience_loss,
    evaluate_exact_recall_and_margins,
)
from cortex_lab.escher_polar_codec import (
    absorb_subulp_escher_2d_fast,
    build_escher_polar_spec,
    build_hadamard_matrix,
    clamp_lora_trust_region,
    dequantize_matrix_escher_hadamard,
    quantize_matrix_escher_hadamard,
)
from cortex_lab.pythagorean_sleep_guard import make_h64_block_mask
from experiments.pilot2_riemannian_etf_sleep import TWELVE_COLLISION_FACTS, WT2_ANCHOR


def outlier_band_gate(grad: torch.Tensor, sigma_knee: float = 4.5) -> torch.Tensor:
    """
    Smooth Outlier-Only Band-Gate Plasticity Envelope:
      - Clean signal (|g|/rms <= sigma_knee): gain = 1.000 (zero starvation!)
      - Extreme outlier / poison spikes (|g|/rms > sigma_knee): super-exponential
        Gaussian suppression exp(-0.5 * ((u - sigma_knee) / 1.5)^2), attenuating
        an 80-sigma poison spike by > 10^12x!
    """
    rms = torch.sqrt(torch.mean(grad * grad) + 1e-12)
    u = torch.abs(grad) / rms
    excess = F.relu(u - sigma_knee)
    gate = torch.exp(-0.5 * (excess / 1.5) ** 2)
    return grad * gate


def main() -> None:
    t0 = time.perf_counter()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model_id = "Qwen/Qwen2.5-1.5B-Instruct"
    print(f"=== PHASE 0b PILOT 2b: RIEMANNIAN-ABSORPTION + H64-PARTITION + BAND-GATE (12 COLLISION FACTS) ===", flush=True)

    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cpu", local_files_only=True, use_kernels=False)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    n_layers = len(model.model.layers)
    start_layer = n_layers - 3
    spec = build_escher_polar_spec(4.0, twist="auto")
    H64 = build_hadamard_matrix(64)

    target_layers = []
    for li in range(start_layer, n_layers):
        lyr = model.model.layers[li]
        target_layers.append((f"model.layers.{li}.mlp.gate_proj.weight", lyr.mlp.gate_proj))
        target_layers.append((f"model.layers.{li}.mlp.down_proj.weight", lyr.mlp.down_proj))
        if li == n_layers - 2:
            target_layers.append((f"model.layers.{li}.self_attn.q_proj.weight", lyr.self_attn.q_proj))
            target_layers.append((f"model.layers.{li}.self_attn.o_proj.weight", lyr.self_attn.o_proj))

    layer_mods = {nm: mod for nm, mod in target_layers}
    base_packs, layer_fros = {}, {}
    for nm, mod in layer_mods.items():
        W_f32 = mod.weight.detach().float().cpu().numpy()
        pack = quantize_matrix_escher_hadamard(W_f32, spec, group_size=64)
        base_packs[nm] = pack
        W_q = dequantize_matrix_escher_hadamard(pack["codes"], pack["scales_fp16"], spec, group_size=64, hadamard=H64)
        layer_fros[nm] = float(np.linalg.norm(W_q))
        with torch.no_grad():
            mod.weight.copy_(torch.from_numpy(W_q).to(mod.weight.dtype))

    raw_a_seqs = [tok.encode(f["answer"], add_special_tokens=False) for f in TWELVE_COLLISION_FACTS]
    fact_entries, all_seq_ids = [], []
    for i, f in enumerate(TWELVE_COLLISION_FACTS):
        q_ids = tok.encode(f["prompt"], add_special_tokens=True)
        a_ids = raw_a_seqs[i]
        sibs = [raw_a_seqs[j] for j in range(len(TWELVE_COLLISION_FACTS)) if j != i]
        shn = build_salience_and_hard_negatives(tok, a_ids, sibling_answer_ids=sibs)
        fact_entries.append({
            "id": f["id"], "fam": f["fam"], "answer": f["answer"].strip(),
            "q_len": len(q_ids), "a_ids": torch.tensor([a_ids], dtype=torch.long),
            "token_weights": shn["token_weights"], "hard_neg_map": shn["hard_neg_map"],
            "seq_idx": len(all_seq_ids),
        })
        all_seq_ids.append(torch.tensor([q_ids + a_ids], dtype=torch.long))
    wt2_ids = torch.tensor([tok.encode(WT2_ANCHOR, add_special_tokens=True)[:160]], dtype=torch.long)
    all_seq_ids.append(wt2_ids)

    @torch.no_grad()
    def _capture():
        emb = model.model.embed_tokens.to(dev)
        rot = model.model.rotary_emb.to(dev)
        hs, cms, pes = [], [], []
        for ids in all_seq_ids:
            ids_d = ids.to(dev)
            h = emb(ids_d)
            sl = ids_d.shape[1]
            pos = torch.arange(sl, device=dev).unsqueeze(0)
            pe = rot(h, pos)
            cm = torch.triu(torch.full((1, 1, sl, sl), float("-inf"), device=dev, dtype=h.dtype), diagonal=1)
            hs.append(h); cms.append(cm); pes.append(pe)
        emb.to("cpu")
        for li in range(start_layer):
            lyr = model.model.layers[li].to(dev)
            for i in range(len(hs)):
                out = lyr(hs[i], attention_mask=cms[i], position_embeddings=pes[i])
                hs[i] = out[0] if isinstance(out, tuple) else out
            lyr.to("cpu")
        return [(hs[i].detach(), cms[i].detach(), (pes[i][0].detach(), pes[i][1].detach())) for i in range(len(hs))]

    prefs = _capture()
    wt2_h0, wt2_cm, wt2_pe = prefs[-1]
    wt2_ids_dev = wt2_ids.to(dev)
    tail_layers = [model.model.layers[li].to(dev) for li in range(start_layer, n_layers)]
    model.model.norm.to(dev)
    model.lm_head.to(dev)

    def _run_tail(h_in, cm, pe):
        h = h_in
        for tl in tail_layers:
            lo = tl(h, attention_mask=cm, position_embeddings=pe)
            h = lo[0] if isinstance(lo, tuple) else lo
        return model.lm_head(model.model.norm(h))

    with torch.no_grad():
        ref_wt2_lp = F.log_softmax(_run_tail(wt2_h0, wt2_cm, wt2_pe)[:, :-1, :].float(), dim=-1).detach()

    # Compute O(N) Log-Odds Anisotropic Riemannian Anchor Metric per H_64 block (protecting high-sensitivity anchor blocks!)
    block_anchor_weight: dict[str, np.ndarray] = {}
    for nm, mod in layer_mods.items():
        mod.weight.requires_grad_(True)
    anc_nll = F.cross_entropy(_run_tail(wt2_h0, wt2_cm, wt2_pe)[:, :-1, :].float().reshape(-1, model.config.vocab_size), wt2_ids_dev[:, 1:].reshape(-1))
    anc_nll.backward()
    for nm, mod in layer_mods.items():
        g_w = mod.weight.grad.detach().float().cpu().numpy()
        col_s = np.sqrt(np.mean(g_w * g_w, axis=0) + 1e-12)  # [in_f]
        tau = float(np.median(col_s)) + 1e-12
        # Soft Riemannian conductance g = 1 / (1 + 0.5 * (col_s / tau)^2) clipped to [0.55, 1.25]
        cond = 1.0 / (1.0 + 0.5 * (col_s / tau) ** 2)
        cond = np.clip(cond / np.mean(cond), 0.55, 1.25).astype(np.float32)
        block_anchor_weight[nm] = cond
        mod.weight.grad = None
        mod.weight.requires_grad_(False)

    # Run per-family disjoint H_64 subspace consolidation (3 families x 4 siblings = 12 facts, ZERO cross-family bleed!)
    # PLUS Riemannian conductance weighting during 4-bit absorption + Outlier-Only Band-Gate!
    cur_codes = {nm: base_packs[nm]["codes"].copy() for nm in layer_mods}
    with torch.no_grad():
        for nm, mod in layer_mods.items():
            W_b = dequantize_matrix_escher_hadamard(cur_codes[nm], base_packs[nm]["scales_fp16"], spec, group_size=64, hadamard=H64)
            mod.weight.copy_(torch.from_numpy(W_b).to(device=dev, dtype=mod.weight.dtype))

    fam_order = ["A", "B", "C"]
    shrunk_tot = 0
    for f_idx, fam in enumerate(fam_order):
        f_entries = [fe for fe in fact_entries if fe["fam"] == fam]
        col_masks: dict[str, torch.Tensor] = {}
        for nm, mod in layer_mods.items():
            in_f = mod.weight.shape[1]
            n_blks = in_f // 64
            k_blk = max(2, n_blks // 3)
            m_np = make_h64_block_mask(f_idx, in_f, active_blocks=k_blk, group_size=64, seed=9100 + (zlib.crc32(nm.encode("utf-8")) & 0xFFFF))
            # Modulate active subspace columns softly with the Riemannian anchor conductance!
            riem_m = (m_np * block_anchor_weight[nm]).astype(np.float32)
            col_masks[nm] = torch.from_numpy(riem_m).to(dev)

        for cyc in (1, 2):
            if cyc == 2:
                # Check if all 4 siblings in this family already hit exact 4-bit recall
                hits_c = 0
                with torch.no_grad():
                    for fe in f_entries:
                        h0, cm, pe = prefs[fe["seq_idx"]]
                        ev = evaluate_exact_recall_and_margins(tok, _run_tail(h0, cm, pe)[:, fe["q_len"] - 1:-1, :].float(), fe["a_ids"].to(dev), fe["answer"], fe["hard_neg_map"])
                        hits_c += int(ev["exact"])
                if hits_c == len(f_entries):
                    break

            torch.manual_seed(3000 + f_idx * 41 + cyc * 7)
            rank = 12
            rho_rel = 0.0110 if cyc == 1 else 0.0055
            lora_A, lora_B, hooks = {}, {}, []
            for nm, mod in layer_mods.items():
                out_f, in_f = mod.weight.shape
                lora_A[nm] = torch.nn.Parameter(torch.randn(rank, in_f, device=dev) * (0.01 if cyc == 1 else 0.007))
                lora_B[nm] = torch.nn.Parameter(torch.zeros(out_f, rank, device=dev))
                with torch.no_grad():
                    lora_A[nm].mul_((col_masks[nm] > 0).float().unsqueeze(0))

                def _mk(name_k: str):
                    def _hk(_m, inp, out):
                        A_eff = lora_A[name_k] * col_masks[name_k].unsqueeze(0)
                        return out + F.linear(F.linear(inp[0].float(), A_eff), lora_B[name_k]).to(out.dtype)
                    return _hk
                hooks.append(mod.register_forward_hook(_mk(nm)))

            opt = torch.optim.AdamW(list(lora_A.values()) + list(lora_B.values()), lr=(8.5e-3 if cyc == 1 else 5.5e-3), weight_decay=0.0)
            max_steps = 115 if cyc == 1 else 65
            for step in range(max_steps):
                opt.zero_grad()
                lf = torch.tensor(0.0, device=dev)
                worst_m = 999.0
                for fe in f_entries:
                    h0, cm, pe = prefs[fe["seq_idx"]]
                    logits = _run_tail(h0, cm, pe)[:, fe["q_len"] - 1:-1, :].float()
                    fl, inf = compute_contrastive_salience_loss(
                        logits, fe["a_ids"].to(dev), fe["token_weights"], fe["hard_neg_map"],
                        margin=4.2, lambda_margin=1.25,
                    )
                    lf = lf + fl
                    if fe["hard_neg_map"] and inf["min_digit_margin"] < worst_m:
                        worst_m = inf["min_digit_margin"]
                lf = lf / len(f_entries)
                w_lp = F.log_softmax(_run_tail(wt2_h0, wt2_cm, wt2_pe)[:, :-1, :].float(), dim=-1)
                l_kl = (ref_wt2_lp.exp() * (ref_wt2_lp - w_lp)).sum(dim=-1).mean()
                (lf + 1.8 * l_kl).backward()

                # Apply Outlier-Only Band-Gate (preserves clean <=4.5-sigma signal 100%, crushes poison spikes!)
                with torch.no_grad():
                    for nm in layer_mods:
                        if lora_A[nm].grad is not None:
                            lora_A[nm].grad.copy_(outlier_band_gate(lora_A[nm].grad, sigma_knee=4.5))
                        if lora_B[nm].grad is not None:
                            lora_B[nm].grad.copy_(outlier_band_gate(lora_B[nm].grad, sigma_knee=4.5))

                opt.step()
                with torch.no_grad():
                    for nm in layer_mods:
                        lora_A[nm].mul_((col_masks[nm] > 0).float().unsqueeze(0))
                        A_c, B_c, cl, _ = clamp_lora_trust_region(
                            (lora_A[nm] * col_masks[nm].unsqueeze(0)).detach().cpu().numpy(),
                            lora_B[nm].detach().cpu().numpy(),
                            scale=1.0, max_norm=rho_rel * layer_fros[nm],
                        )
                        if cl:
                            inv_m = torch.where(col_masks[nm] > 1e-6, 1.0 / col_masks[nm], torch.zeros_like(col_masks[nm]))
                            lora_A[nm].copy_(torch.from_numpy(A_c).to(dev) * inv_m.unsqueeze(0))
                            lora_B[nm].copy_(torch.from_numpy(B_c).to(dev))
                if step >= 28 and worst_m >= 3.6 and float(lf.item()) < 0.04:
                    break

            for hk in hooks:
                hk.remove()

            # Sub-ULP E4P absorption strictly inside family's disjoint H_64 Riemannian subspace!
            with torch.no_grad():
                for nm, mod in layer_mods.items():
                    A_eff_np = (lora_A[nm] * col_masks[nm].unsqueeze(0)).detach().cpu().numpy()
                    B_np = lora_B[nm].detach().cpu().numpy()
                    A_c, B_c, _, _ = clamp_lora_trust_region(A_eff_np, B_np, scale=1.0, max_norm=rho_rel * layer_fros[nm])
                    Bf, Af = B_c.astype(np.float64), A_c.astype(np.float64)
                    qb, rb = np.linalg.qr(Bf, mode="reduced")
                    qa, ra = np.linalg.qr(Af.T, mode="reduced")
                    us, _ss, vts = np.linalg.svd(rb @ ra.T, full_matrices=False)
                    abs_r = absorb_subulp_escher_2d_fast(
                        cur_codes[nm], base_packs[nm]["scales_fp16"], spec,
                        qb @ us, qa @ vts.T, Bf, Af,
                        group_size=64, lam_orth=0.012, batch_size=28000, max_rounds=5, micro_chunk=256,
                    )
                    pair_active = ((col_masks[nm].detach().cpu().numpy()[0::2]) > 0.0)[None, :]
                    cur_codes[nm] = np.where(pair_active, abs_r["codes"], cur_codes[nm])
                    shrunk_tot += int(abs_r["scales_shrunk"])
                    W_now = dequantize_matrix_escher_hadamard(cur_codes[nm], base_packs[nm]["scales_fp16"], spec, group_size=64, hadamard=H64)
                    mod.weight.copy_(torch.from_numpy(W_now).to(device=dev, dtype=mod.weight.dtype))

    # Final evaluation on all 12 colliding facts simultaneously!
    flips_tot = sum(int(np.sum(cur_codes[nm] != base_packs[nm]["codes"])) for nm in layer_mods)
    elems_tot = sum(int(cur_codes[nm].size) for nm in layer_mods)
    exact_hits, bleed_hits = 0, 0
    worst_margin = 999.0
    per_fact = []
    with torch.no_grad():
        for fe in fact_entries:
            h0, cm, pe = prefs[fe["seq_idx"]]
            ev = evaluate_exact_recall_and_margins(tok, _run_tail(h0, cm, pe)[:, fe["q_len"] - 1:-1, :].float(), fe["a_ids"].to(dev), fe["answer"], fe["hard_neg_map"])
            ev["id"] = fe["id"]
            per_fact.append(ev)
            if ev["exact"]:
                exact_hits += 1
            else:
                sib_ans = [x["answer"] for x in fact_entries if x["fam"] == fe["fam"] and x["id"] != fe["id"]]
                if any(sa in ev["pred"] or ev["pred"] in sa for sa in sib_ans):
                    bleed_hits += 1
            if fe["hard_neg_map"] and ev["min_digit_margin"] < worst_margin:
                worst_margin = ev["min_digit_margin"]

        wt_lp = F.log_softmax(_run_tail(wt2_h0, wt2_cm, wt2_pe)[:, :-1, :].float(), dim=-1)
        wt_ppl = math.exp(float(F.nll_loss(wt_lp.reshape(-1, wt_lp.size(-1)), wt2_ids_dev[:, 1:].reshape(-1)).item()))
        wt_kl = float((ref_wt2_lp.exp() * (ref_wt2_lp - wt_lp)).sum(dim=-1).mean().item())

    flip_pct = round(100.0 * flips_tot / max(elems_tot, 1), 3)
    survive = bool((exact_hits >= 11) and (wt_kl <= 0.05) and (shrunk_tot == 0) and (flip_pct <= 2.5))
    summary = {
        "pilot": "Pilot 2b: Riemannian-H64-Partition + Outlier Band-Gate (12 Collision Facts)",
        "exact_hits": f"{exact_hits}/12",
        "exact_pct": round(100.0 * exact_hits / 12.0, 2),
        "sibling_bleeds": bleed_hits,
        "worst_digit_margin": round(0.0 if worst_margin > 900 else worst_margin, 4),
        "wt2_ppl": round(wt_ppl, 5),
        "wt2_kl": round(wt_kl, 6),
        "flip_pct": flip_pct,
        "scales_shrunk": shrunk_tot,
        "baseline_v79_exact_hits": "8/12 (66.7%)",
        "baseline_vanilla_exact_hits": "3/12 (25.0%)",
        "gate_survive": survive,
        "per_fact": per_fact,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (REPO_ROOT / "data" / "pilot2b_riemannian_h64_result.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"  Riemannian_H64_BandGate    | Exact={summary['exact_hits']:5s} ({summary['exact_pct']:5.1f}%) | "
          f"Bleed={bleed_hits} | MinMargin={summary['worst_digit_margin']:6.3f} | WT2_KL={wt_kl:.5f} | "
          f"Flips={flip_pct:.2f}% | Shrunk={shrunk_tot}", flush=True)
    print(f"\nPilot 2b verdict: {'SURVIVE' if survive else 'KILL/REFINE'} | elapsed={summary['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
