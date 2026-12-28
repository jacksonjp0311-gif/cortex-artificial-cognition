"""
Phase 0 Pilot 1: Area-Weighted Riemann-Quadrature KV Cache (+ ln w_j)
+ Submodular Max-Coverage Foveal Pinning + Escher-Polar 4b/3b Quantization
==========================================================================
Tests on REAL Qwen2.5-1.5B-Instruct (ROCm GPU) whether exact Riemann-quadrature
measure bias (+ ln w_j) on merged KV background clusters + Submodular foveal
pinning beats unweighted merging, uniform eviction, and random-bias null controls
on BOTH:
  (A) Long-context WikiText-2 causal perplexity (512-token prefix -> 256-token continuation)
  (B) Exact 10-trial Needle-in-a-Haystack alphanumeric passkey retrieval at 768 tokens.

Hard Survive / Kill Gate:
  At 4x token compression (25% KV slots -> 16x-21x total with E4P/E3P):
    - Exact (+ ln w_j) Quadrature MUST cut PPL degradation by >= 2.0x vs Unweighted Merge (w=1)
    - Exact (+ ln w_j) MUST beat Random-Bias Null Control
    - Exact (+ ln w_j) + Foveated Submodular/Salience MUST retain >= 90% needle recall.

Zero symbioteos imports. Strictly zero AI dashes.
"""
from __future__ import annotations

import json
import math
import os
import pathlib
import sys
import time
from typing import Any

for _ev in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
    os.environ.pop(_ev, None)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from cortex_lab.escher_kv_cache import (
    build_kv_quant_tables,
    quantize_kv_tensor_torch,
    select_salience_spill_pins,
)
from cortex_lab.escher_polar_codec import build_hadamard_matrix


def select_submodular_foveal_pins(
    key_summary: np.ndarray,
    token_strings: list[str],
    *,
    sink_tokens: int = 8,
    recent_window: int = 32,
    foveal_fraction: float = 0.08,
) -> np.ndarray:
    """
    Hybrid Submodular Facility-Location Max-Coverage + Intrinsic Salience-Spill
    selector (pure CPU, O(S * k) on normalized key summaries).
    Selects exact 1:1 foveal tokens that cover both high-salience rare identifiers
    AND maximally diverse semantic clusters in key space.
    """
    n = len(token_strings)
    pin_mask = np.zeros(n, dtype=bool)
    pin_mask[:min(sink_tokens, n)] = True
    if recent_window > 0:
        pin_mask[max(0, n - recent_window):] = True

    # Half budget from zero-regex salience-spill (protects exact passkeys/digits)
    sal_budget = max(2, int(round(n * foveal_fraction * 0.55)))
    sub_budget = max(2, int(round(n * foveal_fraction * 0.45)))

    sal_info = select_salience_spill_pins(
        token_strings,
        sink_tokens=sink_tokens,
        recent_window=recent_window,
        pin_fraction=max(0.01, sal_budget / max(n, 1)),
    )
    pin_mask |= sal_info["pin_mask"]

    # Remaining budget: greedy Submodular Facility-Location Max-Coverage on normalized keys
    # F(S) = sum_i max_{j in S} sim(k_i, k_j) -> guarantees (1 - 1/e) optimal coverage!
    X = key_summary.astype(np.float32)
    norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-8
    Xn = X / norms
    sim = np.clip(Xn @ Xn.T, 0.0, 1.0)  # [N, N] non-negative similarity kernel

    selected_idx = np.where(pin_mask)[0]
    if len(selected_idx) > 0:
        cur_max = np.max(sim[:, selected_idx], axis=1)
    else:
        cur_max = np.zeros(n, dtype=np.float32)

    avail = np.where(~pin_mask)[0].tolist()
    for _ in range(min(sub_budget, len(avail))):
        if not avail:
            break
        # Marginal gain Delta(u | S) = sum_i max(0, sim[i, u] - cur_max[i])
        cand_sim = sim[:, avail]  # [N, M]
        gains = np.maximum(0.0, cand_sim - cur_max[:, None]).sum(axis=0)
        best_pos = int(np.argmax(gains))
        best_idx = avail.pop(best_pos)
        pin_mask[best_idx] = True
        cur_max = np.maximum(cur_max, sim[:, best_idx])

    return pin_mask


def compress_kv_quadrature(
    k_tensor: torch.Tensor,
    v_tensor: torch.Tensor,
    pin_mask: np.ndarray,
    *,
    target_slots: int,
    mode: str = "quadrature_exact",
    quant_method: str | None = None,
    tables: dict[str, Any] | None = None,
    H_t: torch.Tensor | None = None,
    rng_seed: int = 1234,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compress [1, H, S, D] KV tensors into [1, H, M, D] (M <= target_slots) plus
    per-slot quadrature log-weight bias [1, 1, 1, M] added to attention logits.

    Modes:
      - "full": no compression, bias = 0
      - "uniform_evict": keep sinks + recent + uniform stride, bias = 0
      - "merge_unweighted": foveal 1:1 pins + contiguous merged background, bias = 0 (w=1)
      - "merge_random_bias": same merged clusters, random shuffled ln(w_rand) null control
      - "quadrature_exact": foveal 1:1 pins (w=1 -> ln 1 = 0) + merged background clusters
        with EXACT Riemann measure bias + ln(w_j) and key-norm-preserving centroid merge!
    """
    B, H, S, D = k_tensor.shape
    dev = k_tensor.device
    dtype = k_tensor.dtype

    if mode == "full" or target_slots >= S:
        bias = torch.zeros((1, 1, 1, S), device=dev, dtype=torch.float32)
        return k_tensor, v_tensor, bias

    if mode == "uniform_evict":
        keep = np.zeros(S, dtype=bool)
        keep[:min(8, S)] = True
        keep[max(0, S - 32):] = True
        rem_slots = max(0, target_slots - int(keep.sum()))
        mid = np.where(~keep)[0]
        if rem_slots > 0 and len(mid) > 0:
            pick = np.linspace(0, len(mid) - 1, min(rem_slots, len(mid))).round().astype(int)
            keep[mid[pick]] = True
        idx = torch.from_numpy(np.where(keep)[0]).to(dev)
        k_out = k_tensor.index_select(2, idx)
        v_out = v_tensor.index_select(2, idx)
        bias = torch.zeros((1, 1, 1, k_out.shape[2]), device=dev, dtype=torch.float32)
        return k_out, v_out, bias

    # Foveated 1:1 pins + contiguous background block merging
    pin_idx = np.where(pin_mask)[0]
    bg_idx = np.where(~pin_mask)[0]
    n_pins = len(pin_idx)
    n_clusters = max(1, target_slots - n_pins)

    if len(bg_idx) == 0:
        k_out, v_out = k_tensor, v_tensor
        weights = np.ones(S, dtype=np.float32)
    else:
        # Split background tokens into n_clusters contiguous temporal windows (preserves RoPE phase locality!)
        splits = np.array_split(bg_idx, min(n_clusters, len(bg_idx)))
        k_list = []
        v_list = []
        w_list = []
        # Interleave pins and clusters in original chronological order
        events: list[tuple[float, str, Any]] = []
        for p in pin_idx:
            events.append((float(p), "pin", int(p)))
        for cl in splits:
            if len(cl) == 0:
                continue
            events.append((float(np.mean(cl)), "cluster", cl))
        events.sort(key=lambda x: x[0])

        k_f = k_tensor.float()
        v_f = v_tensor.float()
        for _, kind, payload in events:
            if kind == "pin":
                k_list.append(k_f[:, :, payload:payload + 1, :])
                v_list.append(v_f[:, :, payload:payload + 1, :])
                w_list.append(1.0)
            else:
                idx_t = torch.from_numpy(payload).to(dev)
                kc = k_f.index_select(2, idx_t)  # [1, H, c, D]
                vc = v_f.index_select(2, idx_t)
                # Key-norm-preserving quadrature centroid: prevents RoPE phase cancellation shrinkage
                k_mean = kc.mean(dim=2, keepdim=True)
                orig_norm = torch.sqrt(torch.mean(kc * kc, dim=-1, keepdim=True) + 1e-12).mean(dim=2, keepdim=True)
                mean_norm = torch.sqrt(torch.mean(k_mean * k_mean, dim=-1, keepdim=True) + 1e-12)
                # Softly preserve RMS norm up to 1.25x to compensate minor RoPE dephasing without overshoot
                scale = torch.clamp(orig_norm / mean_norm, 0.85, 1.25)
                k_merged = k_mean * scale
                v_merged = vc.mean(dim=2, keepdim=True)
                k_list.append(k_merged)
                v_list.append(v_merged)
                w_list.append(float(len(payload)))

        k_out = torch.cat(k_list, dim=2).to(dtype=dtype)
        v_out = torch.cat(v_list, dim=2).to(dtype=dtype)
        weights = np.array(w_list, dtype=np.float32)

    # Optional Escher-Polar 4b / 3b quantization on the compressed KV cache (foveal pins kept FP16!)
    if quant_method is not None and tables is not None:
        is_pin_slot = (weights <= 1.001)
        k_out, _ = quantize_kv_tensor_torch(
            k_out, quant_method, tables, mode="hadamard_online", H_t=H_t,
            pin_mask=is_pin_slot, center_mean=True,
        )
        v_out, _ = quantize_kv_tensor_torch(
            v_out, quant_method, tables, mode="hadamard_online", H_t=H_t,
            pin_mask=is_pin_slot, center_mean=False,
        )

    if mode == "merge_unweighted":
        bias_np = np.zeros_like(weights)
    elif mode == "merge_random_bias":
        rng = np.random.default_rng(rng_seed)
        # Random-weight null control with identical sum of weights (shuffled + jittered log-weights)
        shuffled = rng.permutation(weights)
        bias_np = np.log(np.maximum(shuffled, 1.0))
    elif mode == "quadrature_exact":
        bias_np = np.log(np.maximum(weights, 1.0))
    else:
        raise ValueError(f"Unknown mode: {mode}")

    bias = torch.from_numpy(bias_np).to(device=dev, dtype=torch.float32).view(1, 1, 1, -1)
    return k_out, v_out, bias


def _cache_get_kv(cache: DynamicCache, li: int) -> tuple[torch.Tensor, torch.Tensor]:
    if hasattr(cache, "layers"):
        return cache.layers[li].keys, cache.layers[li].values
    return cache.key_cache[li], cache.value_cache[li]


def _cache_set_kv(cache: DynamicCache, li: int, k: torch.Tensor, v: torch.Tensor) -> None:
    if hasattr(cache, "layers"):
        cache.layers[li].keys = k
        cache.layers[li].values = v
    else:
        cache.key_cache[li] = k
        cache.value_cache[li] = v


@torch.no_grad()
def eval_continuation_with_compressed_prefix(
    model: Any,
    prefix_ids: torch.Tensor,
    cont_ids: torch.Tensor,
    token_strings: list[str],
    *,
    compression_ratio: float,
    mode: str,
    quant_method: str | None,
    tables: dict[str, Any],
    H_t: torch.Tensor,
    rng_seed: int = 1234,
) -> dict[str, Any]:
    """
    1. Prefill prefix_ids -> capture exact FP16 DynamicCache.
    2. Compute key-summary across mid-deep layers -> select Submodular + Salience foveal pins.
    3. Compress every layer's prefix KV to S // compression_ratio slots with per-slot + ln(w_j) bias.
    4. Score cont_ids causally against the compressed prefix using explicit additive attention_mask
       carrying [+ ln(w_j) on prefix slots, 0 on causal continuation slots, -inf on future tokens]!
    """
    dev = prefix_ids.device
    S_pref = int(prefix_ids.shape[1])
    S_cont = int(cont_ids.shape[1])
    target_slots = max(48, int(round(S_pref / compression_ratio)))

    out_pref = model(input_ids=prefix_ids, use_cache=True)
    pkv: DynamicCache = out_pref.past_key_values
    n_layers = len(model.model.layers)

    # Build token key-summary from middle layers for Submodular Max-Coverage selection
    mid_layers = [n_layers // 3, n_layers // 2, (2 * n_layers) // 3]
    key_feats = []
    for li in mid_layers:
        k_l, _ = _cache_get_kv(pkv, li)  # [1, H_kv, S_pref, D]
        key_feats.append(k_l[0].float().mean(dim=0).cpu().numpy())  # [S_pref, D]
    key_summary = np.concatenate(key_feats, axis=1)

    pin_mask = select_submodular_foveal_pins(
        key_summary,
        token_strings,
        sink_tokens=8,
        recent_window=24,
        foveal_fraction=0.10,
    )

    bias_ref = None
    actual_slots = S_pref
    for li in range(n_layers):
        k_l, v_l = _cache_get_kv(pkv, li)
        k_c, v_c, bias_l = compress_kv_quadrature(
            k_l, v_l, pin_mask,
            target_slots=target_slots,
            mode=mode,
            quant_method=quant_method,
            tables=tables,
            H_t=H_t,
            rng_seed=rng_seed + li,
        )
        _cache_set_kv(pkv, li, k_c, v_c)
        if bias_ref is None:
            bias_ref = bias_l
            actual_slots = int(k_c.shape[2])

    # Build 4D additive attention mask [1, 1, S_cont, actual_slots + S_cont]
    # Note: Qwen2 SDPA honors 4D float additive masks directly -> exact + ln(w_j) quadrature in softmax!
    dtype = model.dtype
    neg_inf = torch.finfo(dtype).min
    pref_bias = bias_ref.expand(1, 1, S_cont, actual_slots).to(dtype=dtype)
    causal_cont = torch.triu(
        torch.full((1, 1, S_cont, S_cont), neg_inf, device=dev, dtype=dtype),
        diagonal=1,
    )
    attn_mask_4d = torch.cat([pref_bias, causal_cont], dim=-1)
    # Continuation tokens retain their TRUE RoPE positions [S_pref .. S_pref + S_cont - 1]!
    cache_pos = torch.arange(S_pref, S_pref + S_cont, device=dev, dtype=torch.long)
    pos_ids = cache_pos.unsqueeze(0)

    out_cont = model(
        input_ids=cont_ids,
        past_key_values=pkv,
        attention_mask=attn_mask_4d,
        position_ids=pos_ids,
        cache_position=cache_pos,
        use_cache=False,
    )
    logits = out_cont.logits.float()  # [1, S_cont, V]
    # Combine last prefix logit predicting cont[0] + cont[:-1] predicting cont[1:]
    first_logit = out_pref.logits[:, -1:, :].float()
    all_logits = torch.cat([first_logit, logits[:, :-1, :]], dim=1)
    nll = float(F.cross_entropy(all_logits.reshape(-1, all_logits.size(-1)), cont_ids.reshape(-1), reduction="mean").item())
    return {
        "nll": nll,
        "ppl": math.exp(nll),
        "actual_slots": actual_slots,
        "slot_compression": round(S_pref / max(actual_slots, 1), 2),
        "pin_count": int(pin_mask.sum()),
    }


@torch.no_grad()
def eval_needle_recall_compressed(
    model: Any,
    tok: Any,
    *,
    compression_ratio: float,
    mode: str,
    quant_method: str | None,
    tables: dict[str, Any],
    H_t: torch.Tensor,
    n_trials: int = 10,
) -> dict[str, Any]:
    """10-trial exact alphanumeric passkey Needle-in-a-Haystack at ~700 prefix tokens."""
    dev = next(model.parameters()).device
    filler_sentences = [
        "The telemetry log recorded normal thermal readings across all backup cooling manifolds during routine idle checks.",
        "Standard atmospheric pressure remained stable near sea level while peripheral sensors reported nominal voltage levels.",
        "Archival indexing completed without packet loss across the primary mirror arrays and secondary fiber conduits.",
        "Background calibration routines verified steady oscillator drift well within documented operating tolerances.",
        "Routine status beacons confirmed synchronized clock phases across every auxiliary monitoring station on site.",
    ]
    passkeys = [
        "KESTREL-4918", "BOREAL-7304", "HELIOS-8625", "VORTEX-2159", "QUARTZ-6483",
        "COBALT-5071", "ZENITH-9842", "POLAR-3716", "SOLAR-1295", "PRISM-8047",
    ][:n_trials]

    hits = 0
    for ti, key_code in enumerate(passkeys):
        # Vary depth across 15%..85% of haystack!
        depth_frac = 0.15 + 0.70 * (ti / max(n_trials - 1, 1))
        n_lines = 34
        ins_at = int(round(depth_frac * n_lines))
        lines = []
        for j in range(n_lines):
            if j == ins_at:
                lines.append(f"CRITICAL RECORD: The secret emergency authorization passkey is {key_code}. Memorize {key_code}.")
            lines.append(filler_sentences[(j + ti) % len(filler_sentences)])
        prefix_text = "\n".join(lines) + "\nQuestion: What is the exact secret emergency authorization passkey mentioned above?\nAnswer: The passkey is "
        prefix_ids = tok(prefix_text, return_tensors="pt").input_ids.to(dev)
        token_strings = [tok.decode([int(x)]) for x in prefix_ids[0].tolist()]

        S_pref = int(prefix_ids.shape[1])
        target_slots = max(48, int(round(S_pref / compression_ratio)))
        out_pref = model(input_ids=prefix_ids, use_cache=True)
        pkv: DynamicCache = out_pref.past_key_values
        n_layers = len(model.model.layers)

        mid_layers = [n_layers // 3, n_layers // 2, (2 * n_layers) // 3]
        key_summary = np.concatenate(
            [_cache_get_kv(pkv, li)[0][0].float().mean(dim=0).cpu().numpy() for li in mid_layers],
            axis=1,
        )
        pin_mask = select_submodular_foveal_pins(
            key_summary, token_strings, sink_tokens=8, recent_window=24, foveal_fraction=0.10,
        )

        bias_ref = None
        actual_slots = S_pref
        for li in range(n_layers):
            k_l, v_l = _cache_get_kv(pkv, li)
            k_c, v_c, bias_l = compress_kv_quadrature(
                k_l, v_l, pin_mask,
                target_slots=target_slots,
                mode=mode,
                quant_method=quant_method,
                tables=tables,
                H_t=H_t,
                rng_seed=9000 + ti * 31 + li,
            )
            _cache_set_kv(pkv, li, k_c, v_c)
            if bias_ref is None:
                bias_ref = bias_l
                actual_slots = int(k_c.shape[2])

        # Greedy decode 10 tokens with exact quadrature bias on compressed prefix!
        dtype = model.dtype
        gen_ids = []
        next_tok = torch.argmax(out_pref.logits[:, -1, :], dim=-1, keepdim=True)  # [1, 1]
        gen_ids.append(int(next_tok.item()))
        for step in range(9):
            cur_total_kv = actual_slots + step + 1
            # Bias applies only to the `actual_slots` compressed prefix entries; newly generated tokens have 0 bias
            step_mask = torch.zeros((1, 1, 1, cur_total_kv), device=dev, dtype=dtype)
            step_mask[:, :, :, :actual_slots] = bias_ref.to(dtype=dtype)
            pos = torch.tensor([S_pref + step], device=dev, dtype=torch.long)
            out_s = model(
                input_ids=next_tok,
                past_key_values=pkv,
                attention_mask=step_mask,
                position_ids=pos.unsqueeze(0),
                cache_position=pos,
                use_cache=True,
            )
            next_tok = torch.argmax(out_s.logits[:, -1, :], dim=-1, keepdim=True)
            gen_ids.append(int(next_tok.item()))
        decoded = tok.decode(gen_ids).strip()
        if key_code in decoded:
            hits += 1

    return {
        "needle_hits": f"{hits}/{n_trials}",
        "needle_recall_pct": round(100.0 * hits / max(n_trials, 1), 2),
    }


def main() -> None:
    t0 = time.perf_counter()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model_id = "Qwen/Qwen2.5-1.5B-Instruct"
    print(f"=== PHASE 0 PILOT 1: QUADRATURE KV (+ ln w_j) on {model_id} ({dev}) ===", flush=True)

    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map="cpu", local_files_only=True, use_kernels=False,
    ).to(dev)
    model.eval()
    head_dim = model.config.hidden_size // model.config.num_attention_heads
    H_t = torch.from_numpy(build_hadamard_matrix(head_dim)).to(dev)
    tables = build_kv_quant_tables()

    # Load 3 long WikiText-2 validation passages (768-token prefix -> 256-token continuation each)
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    long_text = "\n\n".join(x for x in ds["text"] if len(x.strip()) > 120)
    all_ids = tok(long_text, return_tensors="pt").input_ids[0]
    chunks = []
    for ci in range(3):
        off = ci * 1024
        pref = all_ids[off:off + 768].unsqueeze(0).to(dev)
        cont = all_ids[off + 768:off + 1024].unsqueeze(0).to(dev)
        t_strs = [tok.decode([int(x)]) for x in pref[0].tolist()]
        chunks.append((pref, cont, t_strs))

    configs = [
        ("Full_FP16_KV", 1.0, "full", None, 16.0),
        ("Uniform_Evict_4x", 4.0, "uniform_evict", None, 4.0),
        ("Merge_Unweighted_w1_4x", 4.0, "merge_unweighted", None, 4.0),
        ("Merge_RandomBias_Null_4x", 4.0, "merge_random_bias", None, 4.0),
        ("Quadrature_Exact_FP16_4x", 4.0, "quadrature_exact", None, 4.0),
        ("Quadrature_Exact_E4P_14x", 4.0, "quadrature_exact", "2D_E4P_Half", 1.15),
        ("Quadrature_Exact_E3P_17x", 4.0, "quadrature_exact", "2D_E3P_Golden", 0.92),
    ]

    results: dict[str, Any] = {}
    for name, ratio, mode, qm, est_bpe in configs:
        nlls = []
        slots_used = []
        for ci, (pref, cont, t_strs) in enumerate(chunks):
            r = eval_continuation_with_compressed_prefix(
                model, pref, cont, t_strs,
                compression_ratio=ratio, mode=mode, quant_method=qm,
                tables=tables, H_t=H_t, rng_seed=4200 + ci * 100,
            )
            nlls.append(r["nll"])
            slots_used.append(r["actual_slots"])
        mean_nll = float(np.mean(nlls))
        mean_ppl = math.exp(mean_nll)
        needle = eval_needle_recall_compressed(
            model, tok, compression_ratio=ratio, mode=mode, quant_method=qm,
            tables=tables, H_t=H_t, n_trials=10,
        )
        results[name] = {
            "mean_nll": round(mean_nll, 5),
            "mean_ppl": round(mean_ppl, 4),
            "mean_slots": round(float(np.mean(slots_used)), 1),
            "slot_ratio": round(768.0 / max(float(np.mean(slots_used)), 1.0), 2),
            "needle_hits": needle["needle_hits"],
            "needle_recall_pct": needle["needle_recall_pct"],
        }
        print(
            f"  {name:26s} | PPL={mean_ppl:7.4f} (NLL={mean_nll:.4f}) | "
            f"slots={np.mean(slots_used):5.1f}/768 | Needle={needle['needle_hits']} ({needle['needle_recall_pct']}%)",
            flush=True,
        )

    base_ppl = results["Full_FP16_KV"]["mean_ppl"]
    dppl_unw = results["Merge_Unweighted_w1_4x"]["mean_ppl"] - base_ppl
    dppl_null = results["Merge_RandomBias_Null_4x"]["mean_ppl"] - base_ppl
    dppl_quad = results["Quadrature_Exact_FP16_4x"]["mean_ppl"] - base_ppl
    dppl_e4p = results["Quadrature_Exact_E4P_14x"]["mean_ppl"] - base_ppl
    dppl_e3p = results["Quadrature_Exact_E3P_17x"]["mean_ppl"] - base_ppl
    gain_ratio = dppl_unw / max(dppl_quad, 1e-6)

    survive = bool(
        (gain_ratio >= 2.0)
        and (dppl_quad < dppl_null)
        and (results["Quadrature_Exact_FP16_4x"]["needle_recall_pct"] >= 90.0)
        and (results["Quadrature_Exact_E4P_14x"]["needle_recall_pct"] >= 90.0)
    )
    summary = {
        "pilot": "Pilot 1: Area-Weighted Riemann-Quadrature KV (+ ln w_j)",
        "model_id": model_id,
        "device": str(dev),
        "base_ppl": base_ppl,
        "delta_ppl_unweighted_w1": round(dppl_unw, 4),
        "delta_ppl_random_null": round(dppl_null, 4),
        "delta_ppl_quadrature_fp16": round(dppl_quad, 4),
        "delta_ppl_quadrature_e4p": round(dppl_e4p, 4),
        "delta_ppl_quadrature_e3p": round(dppl_e3p, 4),
        "ppl_degradation_reduction_vs_unweighted": round(gain_ratio, 3),
        "gate_survive": survive,
        "results": results,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_path = REPO_ROOT / "data" / "pilot1_quadrature_kv_result.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nPilot 1 verdict: {'SURVIVE' if survive else 'KILL/REFINE'} | "
          f"dPPL unweighted={dppl_unw:+.4f}, random_null={dppl_null:+.4f}, exact_quad={dppl_quad:+.4f} "
          f"({gain_ratio:.2f}x reduction!) | E4P dPPL={dppl_e4p:+.4f} | elapsed={summary['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
