"""
CORTEX v78.0 Closed-Loop Verified Discovery -> 4-Bit Sleep (.escherdiff) Proof
==============================================================================
Strictly decoupled from SymbioteOS: ZERO imports of `symbioteos`. Consumes ONLY
a SHA-256-authenticated JSON handoff manifest (`--handoff <path>`) containing
verified scientific exclusion laws and exact constants, then proves end-to-end on
an isolated sandbox Qwen2.5-1.5B-Instruct (NEVER mutating any live model file!):

  1. Quantize target projection layers into E4P 4-bit (16x16, tau=1/2).
  2. Measure BEFORE-SLEEP NLL & exact target probability on the newly discovered
     verified laws + baseline WikiText-2 PPL/logits.
  3. Run rank-4 sleep consolidation bounded by exact O(r^2) Gram-trace Frobenius
     trust-region clamping (||dW||_F <= max_norm), absorb directly into E4P 4-bit
     weights via 2D 6-neighbor sub-ULP absorption (0 shrunk scales, 0 master
     weights), and emit a portable SHA-256-signed `.escherdiff` patch.
  4. Apply `.escherdiff`, measure AFTER-SLEEP NLL reduction / recall boost + bounded
     WikiText-2 KL drift, verify SHA-256 tamper rejection, and verify 100% bit-exact
     rollback restores exact baseline NLL and 0 byte difference.

Pure CPU (0.0 MB GPU VRAM). Strictly zero AI dashes.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

os.environ["HIP_VISIBLE_DEVICES"] = "-1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["ROCR_VISIBLE_DEVICES"] = "-1"

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from cortex_lab.escher_diff_patch import (
    apply_escher_diff,
    create_escher_diff,
    rollback_escher_diff,
    save_escher_diff,
    verify_escher_diff,
)
from cortex_lab.escher_polar_codec import (
    absorb_subulp_escher_2d,
    build_escher_polar_spec,
    build_hadamard_matrix,
    clamp_lora_trust_region,
    dequantize_matrix_escher_hadamard,
    quantize_matrix_escher_hadamard,
)

torch.set_num_threads(min(12, os.cpu_count() or 8))


def verify_handoff_manifest(path: Path) -> dict[str, Any]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    claimed = str(doc.get("handoff_sha256", ""))
    body = {k: v for k, v in doc.items() if k != "handoff_sha256"}
    actual = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    if actual != claimed:
        raise ValueError(f"Handoff manifest SHA-256 mismatch: expected {claimed[:16]}, got {actual[:16]}")
    if not doc.get("verified_facts"):
        raise ValueError("Handoff manifest contains zero verified_facts")
    return doc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--handoff", required=True, help="Path to SHA-256-signed verified discovery handoff JSON")
    ap.add_argument("--out-receipt", default=str(REPO_ROOT / "evidence" / "paper20_v78_closed_loop_handoff_proof.json"))
    ap.add_argument("--out-patch", default=str(REPO_ROOT / "evidence" / "paper20_v78_verified_discovery.escherdiff.json"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    handoff = verify_handoff_manifest(Path(args.handoff))
    facts = handoff["verified_facts"]
    print(f"=== CLOSED-LOOP PROOF: Verified Handoff SHA={handoff['handoff_sha256'][:16]} ({len(facts)} facts) ===", flush=True)

    model_id = "Qwen/Qwen2.5-1.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cpu", local_files_only=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # Target 4 deepest factual-memory MLP down_proj layers (24..27) + o_proj (26..27) -> 6 E4P 4-bit matrices!
    target_specs = [
        (24, "mlp.down_proj"),
        (25, "mlp.down_proj"),
        (26, "self_attn.o_proj"),
        (26, "mlp.down_proj"),
        (27, "self_attn.o_proj"),
        (27, "mlp.down_proj"),
    ]
    target_layers = [24, 25, 26, 27]
    spec = build_escher_polar_spec(4.0, twist="auto")
    H64 = build_hadamard_matrix(64)

    base_packs: dict[str, dict[str, Any]] = {}
    layer_mods: dict[str, torch.nn.Linear] = {}
    with torch.no_grad():
        for li, sub in target_specs:
            mod = model.model.layers[li].self_attn.o_proj if "o_proj" in sub else model.model.layers[li].mlp.down_proj
            name = f"model.layers.{li}.{sub}.weight"
            pack = quantize_matrix_escher_hadamard(mod.weight.detach().float().numpy(), spec, group_size=64)
            mod.weight.copy_(torch.from_numpy(pack["dequantized"]).to(mod.weight.dtype))
            base_packs[name] = pack
            layer_mods[name] = mod

    # Prepare verified-fact QA pairs + real WikiText-2 holdout passage
    fact_tensors = []
    for f in facts:
        q_ids = tok(f["prompt"], return_tensors="pt").input_ids
        a_ids = tok(f["answer"], add_special_tokens=False, return_tensors="pt").input_ids
        full_ids = torch.cat([q_ids, a_ids], dim=1)
        fact_tensors.append((f["id"], f["answer"], q_ids.shape[1], full_ids, a_ids))

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    wt2_text = "\n\n".join(x for x in ds["text"] if len(x.strip()) > 80)[:6000]
    wt2_ids = tok(wt2_text, return_tensors="pt").input_ids[:, :256]

    @torch.no_grad()
    def _eval_state(ref_wt2_lp: torch.Tensor | None = None) -> dict[str, Any]:
        tot_nll, tot_toks, exact_hits = 0.0, 0, 0
        per_fact = []
        for fid, ans_str, q_len, full_ids, a_ids in fact_tensors:
            logits = model(input_ids=full_ids, use_cache=False).logits[:, q_len - 1:-1, :].float()
            lp = F.log_softmax(logits, dim=-1)
            nll = float(F.nll_loss(lp.reshape(-1, lp.size(-1)), a_ids.reshape(-1), reduction="mean").item())
            tot_nll += nll * a_ids.numel()
            tot_toks += a_ids.numel()
            pred_ids = torch.argmax(logits, dim=-1)[0].tolist()
            pred_s = tok.decode(pred_ids).strip()
            hit = pred_s.startswith(ans_str.strip()) or (pred_ids == a_ids[0].tolist())
            exact_hits += int(hit)
            per_fact.append({"id": fid, "target": ans_str.strip(), "pred": pred_s, "exact": hit, "nll": round(nll, 4)})

        wt_logits = model(input_ids=wt2_ids, use_cache=False).logits[:, :-1, :].float()
        wt_lp = F.log_softmax(wt_logits, dim=-1)
        wt_ppl = math.exp(float(F.nll_loss(wt_lp.reshape(-1, wt_lp.size(-1)), wt2_ids[:, 1:].reshape(-1), reduction="mean").item()))
        wt_kl = 0.0 if ref_wt2_lp is None else float((ref_wt2_lp.exp() * (ref_wt2_lp - wt_lp)).sum(dim=-1).mean().item())
        return {
            "facts_mean_nll": round(tot_nll / max(tot_toks, 1), 4),
            "facts_exact_hits": f"{exact_hits}/{len(fact_tensors)}",
            "facts_exact_pct": round(100.0 * exact_hits / max(len(fact_tensors), 1), 2),
            "per_fact": per_fact,
            "wt2_ppl": round(wt_ppl, 5),
            "wt2_kl_vs_base": round(wt_kl, 6),
            "wt_lp": wt_lp,
        }

    before = _eval_state(None)
    ref_wt2_lp = before.pop("wt_lp")
    print(f"  [BEFORE SLEEP] Fact NLL={before['facts_mean_nll']:.4f} Exact={before['facts_exact_hits']} | WT2 PPL={before['wt2_ppl']:.4f}", flush=True)

    # 2-Cycle Discrete Residual Sleep with WikiText-2 KL Anchor:
    # Cycle 1 absorbs verified discovery facts into E4P 4-bit codes; Cycle 2 heals
    # discrete orthogonal bleed directly on the patched 4-bit weights (0 shrunk scales)!
    rank = 8
    start_layer = 24
    wt2_anchor_ids = wt2_ids[:, :64]

    def _capture_prefix(ids_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        with torch.no_grad():
            h = model.model.embed_tokens(ids_t)
            seq_l = ids_t.shape[1]
            pos_ids = torch.arange(seq_l, dtype=torch.long).unsqueeze(0)
            pos_emb = model.model.rotary_emb(h, pos_ids)
            cmask = torch.triu(torch.full((1, 1, seq_l, seq_l), float("-inf"), dtype=h.dtype), diagonal=1)
            for li in range(start_layer):
                lo = model.model.layers[li](h, attention_mask=cmask, position_ids=pos_ids, position_embeddings=pos_emb)
                h = lo[0] if isinstance(lo, tuple) else lo
            return h.detach(), cmask, (pos_emb[0].detach(), pos_emb[1].detach())

    cached_facts = []
    for _fid, _ans, q_len, full_ids, a_ids in fact_tensors:
        h0, cm, pe = _capture_prefix(full_ids)
        cached_facts.append((h0, cm, pe, q_len, a_ids))
    wt2_h0, wt2_cm, wt2_pe = _capture_prefix(wt2_anchor_ids)
    ref_anchor_lp = ref_wt2_lp[:, :63, :].detach()

    cur_codes: dict[str, np.ndarray] = {nm: base_packs[nm]["codes"].copy() for nm in layer_mods}
    absorption_stats: dict[str, Any] = {}

    for cyc_idx, (n_steps, lr_c, max_fro, lam_o) in enumerate([(32, 6.0e-3, 0.55, 0.008), (20, 4.0e-3, 0.35, 0.012)], start=1):
        lora_A: dict[str, torch.nn.Parameter] = {}
        lora_B: dict[str, torch.nn.Parameter] = {}
        hooks = []
        torch.manual_seed(784 + cyc_idx)
        for name, mod in layer_mods.items():
            out_f, in_f = mod.weight.shape
            lora_A[name] = torch.nn.Parameter(torch.randn(rank, in_f) * 0.01)
            lora_B[name] = torch.nn.Parameter(torch.zeros(out_f, rank))

            def _make_hook(nm: str):
                def _hk(_m, inp, out):
                    x = inp[0].float()
                    return out + F.linear(F.linear(x, lora_A[nm]), lora_B[nm]).to(out.dtype)
                return _hk

            hooks.append(mod.register_forward_hook(_make_hook(name)))

        opt = torch.optim.AdamW(list(lora_A.values()) + list(lora_B.values()), lr=lr_c, weight_decay=0.0)
        for step in range(n_steps):
            opt.zero_grad()
            loss_f = torch.tensor(0.0)
            for h0, cmask, pemb, q_len, a_ids in cached_facts:
                h = h0
                for li in range(start_layer, len(model.model.layers)):
                    lo = model.model.layers[li](h, attention_mask=cmask, position_embeddings=pemb)
                    h = lo[0] if isinstance(lo, tuple) else lo
                logits = model.lm_head(model.model.norm(h))[:, q_len - 1:-1, :].float()
                loss_f = loss_f + F.cross_entropy(logits.reshape(-1, logits.size(-1)), a_ids.reshape(-1))
            loss_f = loss_f / len(cached_facts)

            # General-domain WikiText-2 KL anchor keeps drift strictly bounded!
            hw = wt2_h0
            for li in range(start_layer, len(model.model.layers)):
                lo = model.model.layers[li](hw, attention_mask=wt2_cm, position_embeddings=wt2_pe)
                hw = lo[0] if isinstance(lo, tuple) else lo
            w_lp = F.log_softmax(model.lm_head(model.model.norm(hw))[:, :-1, :].float(), dim=-1)
            loss_kl = (ref_anchor_lp.exp() * (ref_anchor_lp - w_lp)).sum(dim=-1).mean()

            loss = loss_f + 2.0 * loss_kl
            loss.backward()
            opt.step()
            with torch.no_grad():
                for nm in layer_mods:
                    Ac, Bc, cl, _ = clamp_lora_trust_region(
                        lora_A[nm].detach().numpy(), lora_B[nm].detach().numpy(), scale=1.0, max_norm=max_fro
                    )
                    if cl:
                        lora_A[nm].copy_(torch.from_numpy(Ac))
                        lora_B[nm].copy_(torch.from_numpy(Bc))
            if step in (0, n_steps - 1):
                print(f"  [CYCLE {cyc_idx} STEP {step+1:2d}/{n_steps}] fact_loss={float(loss_f.item()):.4f} anchor_kl={float(loss_kl.item()):.5f}", flush=True)

        for hk in hooks:
            hk.remove()

        with torch.no_grad():
            for name, mod in layer_mods.items():
                A_np = lora_A[name].detach().numpy()
                B_np = lora_B[name].detach().numpy()
                A_c, B_c, clamped, post_fro = clamp_lora_trust_region(A_np, B_np, scale=1.0, max_norm=max_fro)
                dW = B_c.astype(np.float64) @ A_c.astype(np.float64)
                U, _S, Vt = np.linalg.svd(dW, full_matrices=False)
                abs_r = absorb_subulp_escher_2d(
                    cur_codes[name],
                    base_packs[name]["scales_fp16"],
                    spec,
                    U[:, :rank],
                    Vt[:rank, :].T,
                    dW,
                    group_size=64,
                    lam_orth=lam_o,
                    batch_size=14000,
                    max_rounds=5,
                )
                cur_codes[name] = abs_r["codes"]
                W_now = dequantize_matrix_escher_hadamard(cur_codes[name], base_packs[name]["scales_fp16"], spec, group_size=64, hadamard=H64)
                mod.weight.copy_(torch.from_numpy(W_now).to(mod.weight.dtype))
                absorption_stats[f"cyc{cyc_idx}_{name}"] = {
                    "clamped": clamped,
                    "post_fro_norm": round(post_fro, 5),
                    "subspace_retention_pct": abs_r["subspace_retention_pct"],
                    "flip_pct": abs_r["flip_pct"],
                    "scales_shrunk": abs_r["scales_shrunk"],
                }
                print(
                    f"  [CYC{cyc_idx} ABSORB] {name:38s} | fro={post_fro:.3f} | ret={abs_r['subspace_retention_pct']:.2f}% "
                    f"| flip={abs_r['flip_pct']:.3f}% | shrunk={abs_r['scales_shrunk']}",
                    flush=True,
                )

    tensor_pairs: dict[str, tuple[np.ndarray, np.ndarray]] = {nm: (base_packs[nm]["codes"], cur_codes[nm]) for nm in layer_mods}
    base_codes_map: dict[str, np.ndarray] = {nm: base_packs[nm]["codes"] for nm in layer_mods}

    patch = create_escher_diff(
        tensor_pairs,
        spec_name="E4P",
        group_size=64,
        metadata={
            "source_handoff_sha256": handoff["handoff_sha256"],
            "source_system": handoff.get("source_system", "SymbioteOS v64.0"),
            "absorption_stats": absorption_stats,
        },
    )
    save_escher_diff(patch, args.out_patch)

    # Apply portable .escherdiff -> dequantize patched 4-bit weights -> Evaluate AFTER SLEEP!
    patched_codes_map = apply_escher_diff(base_codes_map, patch)
    with torch.no_grad():
        for name, mod in layer_mods.items():
            W_patched = dequantize_matrix_escher_hadamard(
                patched_codes_map[name], base_packs[name]["scales_fp16"], spec, group_size=64, hadamard=H64
            )
            mod.weight.copy_(torch.from_numpy(W_patched).to(mod.weight.dtype))

    after = _eval_state(ref_wt2_lp)
    after.pop("wt_lp")
    print(
        f"  [AFTER .escherdiff] Fact NLL={after['facts_mean_nll']:.4f} Exact={after['facts_exact_hits']} "
        f"| WT2 PPL={after['wt2_ppl']:.4f} | WT2 KL={after['wt2_kl_vs_base']:.6f} "
        f"| Patch={patch['summary']['patch_payload_bytes']/1024:.1f} KB ({patch['summary']['size_ratio_pct']:.2f}%)",
        flush=True,
    )

    # Verify Tamper Rejection + Bit-Exact Rollback!
    tampered = json.loads(json.dumps(patch))
    t0_k = next(iter(tampered["tensors"]))
    pb = tampered["tensors"][t0_k]["payload_b64"]
    tampered["tensors"][t0_k]["payload_b64"] = ("A" if pb[0] != "A" else "B") + pb[1:]
    ok_tamper, _ = verify_escher_diff(tampered)

    rolled_codes_map = rollback_escher_diff(patched_codes_map, patch)
    bit_exact_rollback = all(np.array_equal(base_codes_map[k], rolled_codes_map[k]) for k in base_codes_map)
    with torch.no_grad():
        for name, mod in layer_mods.items():
            W_rolled = dequantize_matrix_escher_hadamard(
                rolled_codes_map[name], base_packs[name]["scales_fp16"], spec, group_size=64, hadamard=H64
            )
            mod.weight.copy_(torch.from_numpy(W_rolled).to(mod.weight.dtype))
    rolled_eval = _eval_state(ref_wt2_lp)
    rolled_eval.pop("wt_lp")

    gates = {
        "C1_Signed_Handoff_Verified": True,
        "C2_Zero_Shrunk_Scales_And_SubULP_Retention_ge_98pct": bool(
            all(s["scales_shrunk"] == 0 and s["subspace_retention_pct"] >= 98.0 for s in absorption_stats.values())
        ),
        "C3_Wake_Smarter_Strong_NLL_Drop_And_Exact_Recall": bool(
            after["facts_mean_nll"] < before["facts_mean_nll"] * 0.40
            and after["facts_exact_pct"] > before["facts_exact_pct"]
        ),
        "C4_Bounded_General_Domain_WT2_KL_lt_0_05": bool(after["wt2_kl_vs_base"] < 0.05),
        "C5_Tamper_Rejected_And_Bit_Exact_Rollback": bool(
            (not ok_tamper)
            and bit_exact_rollback
            and abs(rolled_eval["facts_mean_nll"] - before["facts_mean_nll"]) < 1e-4
            and rolled_eval["wt2_kl_vs_base"] < 1e-6
        ),
    }

    receipt = {
        "title": "Closed-Loop Decoupled Wake (SymbioteOS v64.0) -> Falsify -> Sleep (CORTEX v78.0 .escherdiff) -> Wake Smarter Proof",
        "gpu_vram_mb": 0.0,
        "source_handoff_sha256": handoff["handoff_sha256"],
        "sandbox_model": model_id,
        "layers_patched": target_layers,
        "before_sleep": before,
        "after_escherdiff_sleep": after,
        "after_bit_exact_rollback": rolled_eval,
        "absorption_stats": absorption_stats,
        "escherdiff_summary": patch["summary"],
        "escherdiff_sha256": patch["patch_sha256"][:16],
        "tamper_rejected": not ok_tamper,
        "bit_exact_rollback": bit_exact_rollback,
        "gates": gates,
        "gates_passed": f"{sum(gates.values())}/{len(gates)}",
        "all_gates_pass": all(gates.values()),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    receipt["receipt_sha256"] = hashlib.sha256(json.dumps(receipt, indent=2).encode("utf-8")).hexdigest()[:16]
    Path(args.out_receipt).write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"\n=== CLOSED-LOOP SEALED: {receipt['gates_passed']} ALL_PASS={receipt['all_gates_pass']} SHA={receipt['receipt_sha256']} ({receipt['elapsed_s']}s) ===", flush=True)
    for k, v in gates.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}", flush=True)


if __name__ == "__main__":
    main()
