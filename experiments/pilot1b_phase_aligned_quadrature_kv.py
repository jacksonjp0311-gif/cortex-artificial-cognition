"""
Phase 0b Pilot 1b: RoPE-Phase-Aligned & Medoid Riemann-Quadrature KV (+ ln w_j)
==============================================================================
Directly tests the physics discovery from Pilot 1:
  In Pilot 1, naive post-RoPE averaging of contiguous keys degraded PPL from
  7.5966 -> 9.1656 (worse than dumb Uniform Eviction at 8.4393!) because RoPE's
  high-frequency complex planes rotate by >360 deg across 8 tokens and
  destructively cancel out!

Here we test two RoPE-physics-respecting quadrature mechanisms at 4x slot
compression (192/768 slots, stacking with E4P/E3P to 14x-17x total KV compression):
  1. De-Rotated Phase-Aligned Quadrature (+ ln w_j):
     Un-rotate each key in cluster c by exact R((m_anchor - m_t) * theta) BEFORE
     averaging so every complex plane adds constructively with ZERO RoPE phase
     cancellation, then apply exact Riemann weight + ln(w_j)!
  2. Salience-Medoid Quadrature (+ ln w_j):
     Pick the highest-salience intact RoPE key k_rep in each background window
     (zero phase smearing!) and weight its softmax mass by exact + ln(w_j) (or
     damped quadrature alpha * ln(w_j) vs w=1 unweighted vs random bias null).

Tests on REAL Qwen2.5-1.5B-Instruct (ROCm GPU):
  - WikiText-2 long-context causal PPL (3 x 768->256 chunks)
  - 10-trial Chat-Template Needle-in-a-Haystack exact alphanumeric passkey recall.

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
from experiments.pilot1_quadrature_kv import (
    _cache_get_kv,
    _cache_set_kv,
    select_submodular_foveal_pins,
)


def _rope_inv_freq(head_dim: int, rope_theta: float, dev: torch.device) -> torch.Tensor:
    idx = torch.arange(0, head_dim, 2, device=dev, dtype=torch.float32)
    return 1.0 / (rope_theta ** (idx / float(head_dim)))


def _apply_rope_delta(k_chunk: torch.Tensor, delta_pos: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    """
    Exact inverse/shift RoPE rotation on Qwen2 split-half complex pairs:
      k_chunk   : [1, H, C, D] float32
      delta_pos : [C] float32 = (m_anchor - m_t)
      inv_freq  : [D/2] float32
    Rotates every key in cluster c cleanly onto the common anchor phase m_anchor
    so high-frequency RoPE planes interfere CONSTRUCTIVELY instead of cancelling!
    """
    half = k_chunk.shape[-1] // 2
    angles = delta_pos[:, None] * inv_freq[None, :]  # [C, D/2]
    cos_a = torch.cos(angles).view(1, 1, -1, half)
    sin_a = torch.sin(angles).view(1, 1, -1, half)
    k1 = k_chunk[..., :half]
    k2 = k_chunk[..., half:]
    # Exact 2D rotation matching Qwen2 rotate_half([-k2, k1]):
    out1 = k1 * cos_a - k2 * sin_a
    out2 = k2 * cos_a + k1 * sin_a
    return torch.cat([out1, out2], dim=-1)


def compress_kv_rope_aligned(
    k_tensor: torch.Tensor,
    v_tensor: torch.Tensor,
    pin_mask: np.ndarray,
    inv_freq: torch.Tensor,
    *,
    target_slots: int,
    mode: str,
    quant_method: str | None = None,
    tables: dict[str, Any] | None = None,
    H_t: torch.Tensor | None = None,
    rng_seed: int = 1234,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, H, S, D = k_tensor.shape
    dev = k_tensor.device
    dtype = k_tensor.dtype

    if mode == "full" or target_slots >= S:
        return k_tensor, v_tensor, torch.zeros((1, 1, 1, S), device=dev, dtype=torch.float32)

    if mode == "uniform_evict":
        keep = np.zeros(S, dtype=bool)
        keep[:min(8, S)] = True
        keep[max(0, S - 24):] = True
        rem = max(0, target_slots - int(keep.sum()))
        mid = np.where(~keep)[0]
        if rem > 0 and len(mid) > 0:
            pick = np.linspace(0, len(mid) - 1, min(rem, len(mid))).round().astype(int)
            keep[mid[pick]] = True
        idx = torch.from_numpy(np.where(keep)[0]).to(dev)
        ko, vo = k_tensor.index_select(2, idx), v_tensor.index_select(2, idx)
        return ko, vo, torch.zeros((1, 1, 1, ko.shape[2]), device=dev, dtype=torch.float32)

    pin_idx = np.where(pin_mask)[0]
    bg_idx = np.where(~pin_mask)[0]
    n_clusters = max(1, target_slots - len(pin_idx))
    splits = np.array_split(bg_idx, min(n_clusters, len(bg_idx))) if len(bg_idx) > 0 else []

    events: list[tuple[float, str, Any]] = [(float(p), "pin", int(p)) for p in pin_idx]
    for cl in splits:
        if len(cl) > 0:
            events.append((float(np.mean(cl)), "cluster", cl))
    events.sort(key=lambda x: x[0])

    k_f = k_tensor.float()
    v_f = v_tensor.float()
    k_list, v_list, w_list = [], [], []
    for _, kind, payload in events:
        if kind == "pin":
            k_list.append(k_f[:, :, payload:payload + 1, :])
            v_list.append(v_f[:, :, payload:payload + 1, :])
            w_list.append(1.0)
        else:
            idx_t = torch.from_numpy(payload).to(dev)
            kc = k_f.index_select(2, idx_t)
            vc = v_f.index_select(2, idx_t)
            if mode.startswith("postrope_"):
                k_merged = kc.mean(dim=2, keepdim=True)
                v_merged = vc.mean(dim=2, keepdim=True)
            elif mode.startswith("derotated_"):
                # Exact RoPE phase alignment to the cluster's center position!
                anchor_pos = float(payload[len(payload) // 2])
                delta = torch.tensor(anchor_pos - payload.astype(np.float32), device=dev, dtype=torch.float32)
                kc_aligned = _apply_rope_delta(kc, delta, inv_freq)
                k_merged = kc_aligned.mean(dim=2, keepdim=True)
                v_merged = vc.mean(dim=2, keepdim=True)
            elif mode.startswith("medoid_"):
                # Pick intact key closest to cluster center (zero phase smearing!) + cluster mean value or intact value
                mid_i = len(payload) // 2
                k_merged = kc[:, :, mid_i:mid_i + 1, :]
                v_merged = vc[:, :, mid_i:mid_i + 1, :] if "intactv" in mode else vc.mean(dim=2, keepdim=True)
            else:
                raise ValueError(mode)
            k_list.append(k_merged)
            v_list.append(v_merged)
            w_list.append(float(len(payload)))

    k_out = torch.cat(k_list, dim=2).to(dtype=dtype)
    v_out = torch.cat(v_list, dim=2).to(dtype=dtype)
    weights = np.array(w_list, dtype=np.float32)

    if quant_method is not None and tables is not None:
        is_pin = (weights <= 1.001)
        k_out, _ = quantize_kv_tensor_torch(k_out, quant_method, tables, mode="hadamard_online", H_t=H_t, pin_mask=is_pin, center_mean=True)
        v_out, _ = quantize_kv_tensor_torch(v_out, quant_method, tables, mode="hadamard_online", H_t=H_t, pin_mask=is_pin, center_mean=False)

    if mode.endswith("_w1"):
        bias_np = np.zeros_like(weights)
    elif mode.endswith("_null"):
        rng = np.random.default_rng(rng_seed)
        bias_np = np.log(np.maximum(rng.permutation(weights), 1.0))
    elif mode.endswith("_quad"):
        bias_np = np.log(np.maximum(weights, 1.0))
    else:
        bias_np = np.zeros_like(weights)

    return k_out, v_out, torch.from_numpy(bias_np).to(device=dev, dtype=torch.float32).view(1, 1, 1, -1)


@torch.no_grad()
def eval_ppl_chunk(model, pref, cont, t_strs, inv_freq, ratio, mode, qm, tables, H_t, seed):
    dev = pref.device
    S_pref, S_cont = int(pref.shape[1]), int(cont.shape[1])
    target_slots = max(48, int(round(S_pref / ratio)))
    out_pref = model(input_ids=pref, use_cache=True)
    pkv: DynamicCache = out_pref.past_key_values
    n_layers = len(model.model.layers)
    mid_layers = [n_layers // 3, n_layers // 2, (2 * n_layers) // 3]
    key_summary = np.concatenate([_cache_get_kv(pkv, li)[0][0].float().mean(dim=0).cpu().numpy() for li in mid_layers], axis=1)
    pin_mask = select_submodular_foveal_pins(key_summary, t_strs, sink_tokens=8, recent_window=24, foveal_fraction=0.10)

    bias_ref = None
    actual_slots = S_pref
    for li in range(n_layers):
        k_l, v_l = _cache_get_kv(pkv, li)
        k_c, v_c, bias_l = compress_kv_rope_aligned(
            k_l, v_l, pin_mask, inv_freq, target_slots=target_slots,
            mode=mode, quant_method=qm, tables=tables, H_t=H_t, rng_seed=seed + li,
        )
        _cache_set_kv(pkv, li, k_c, v_c)
        if bias_ref is None:
            bias_ref, actual_slots = bias_l, int(k_c.shape[2])

    dtype = model.dtype
    neg_inf = torch.finfo(dtype).min
    attn_mask_4d = torch.cat([
        bias_ref.expand(1, 1, S_cont, actual_slots).to(dtype=dtype),
        torch.triu(torch.full((1, 1, S_cont, S_cont), neg_inf, device=dev, dtype=dtype), diagonal=1),
    ], dim=-1)
    cache_pos = torch.arange(S_pref, S_pref + S_cont, device=dev, dtype=torch.long)
    out_cont = model(input_ids=cont, past_key_values=pkv, attention_mask=attn_mask_4d, position_ids=cache_pos.unsqueeze(0), cache_position=cache_pos, use_cache=False)
    all_logits = torch.cat([out_pref.logits[:, -1:, :].float(), out_cont.logits[:, :-1, :].float()], dim=1)
    nll = float(F.cross_entropy(all_logits.reshape(-1, all_logits.size(-1)), cont.reshape(-1)).item())
    return nll, actual_slots


@torch.no_grad()
def eval_needle_chat(model, tok, inv_freq, ratio, mode, qm, tables, H_t, n_trials=10):
    dev = next(model.parameters()).device
    fillers = [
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
        depth_frac = 0.12 + 0.76 * (ti / max(n_trials - 1, 1))
        n_lines = 34
        ins_at = int(round(depth_frac * n_lines))
        lines = []
        for j in range(n_lines):
            if j == ins_at:
                lines.append(f"IMPORTANT ARCHIVE ENTRY: The exact authorization passkey code is {key_code}.")
            lines.append(fillers[(j + ti) % len(fillers)])
        user_msg = "\n".join(lines) + "\n\nWhat is the exact authorization passkey code mentioned in the log above? Reply with ONLY the code."
        prompt = tok.apply_chat_template(
            [{"role": "system", "content": "You are an exact log reader. Output only the requested passkey code."},
             {"role": "user", "content": user_msg}],
            tokenize=False, add_generation_prompt=True,
        )
        prefix_ids = tok(prompt, return_tensors="pt").input_ids.to(dev)
        t_strs = [tok.decode([int(x)]) for x in prefix_ids[0].tolist()]
        S_pref = int(prefix_ids.shape[1])
        target_slots = max(48, int(round(S_pref / ratio)))
        out_pref = model(input_ids=prefix_ids, use_cache=True)
        pkv: DynamicCache = out_pref.past_key_values
        n_layers = len(model.model.layers)
        mid_layers = [n_layers // 3, n_layers // 2, (2 * n_layers) // 3]
        key_summary = np.concatenate([_cache_get_kv(pkv, li)[0][0].float().mean(dim=0).cpu().numpy() for li in mid_layers], axis=1)
        pin_mask = select_submodular_foveal_pins(key_summary, t_strs, sink_tokens=8, recent_window=24, foveal_fraction=0.10)

        bias_ref, actual_slots = None, S_pref
        for li in range(n_layers):
            k_l, v_l = _cache_get_kv(pkv, li)
            k_c, v_c, bias_l = compress_kv_rope_aligned(
                k_l, v_l, pin_mask, inv_freq, target_slots=target_slots,
                mode=mode, quant_method=qm, tables=tables, H_t=H_t, rng_seed=8000 + ti * 31 + li,
            )
            _cache_set_kv(pkv, li, k_c, v_c)
            if bias_ref is None:
                bias_ref, actual_slots = bias_l, int(k_c.shape[2])

        dtype = model.dtype
        gen_ids = []
        next_tok = torch.argmax(out_pref.logits[:, -1, :], dim=-1, keepdim=True)
        gen_ids.append(int(next_tok.item()))
        for step in range(11):
            cur_kv = actual_slots + step + 1
            step_mask = torch.zeros((1, 1, 1, cur_kv), device=dev, dtype=dtype)
            step_mask[:, :, :, :actual_slots] = bias_ref.to(dtype=dtype)
            pos = torch.tensor([S_pref + step], device=dev, dtype=torch.long)
            out_s = model(input_ids=next_tok, past_key_values=pkv, attention_mask=step_mask, position_ids=pos.unsqueeze(0), cache_position=pos, use_cache=True)
            next_tok = torch.argmax(out_s.logits[:, -1, :], dim=-1, keepdim=True)
            gen_ids.append(int(next_tok.item()))
        if key_code in tok.decode(gen_ids):
            hits += 1
    return f"{hits}/{n_trials}", round(100.0 * hits / n_trials, 2)


def main() -> None:
    t0 = time.perf_counter()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model_id = "Qwen/Qwen2.5-1.5B-Instruct"
    print(f"=== PHASE 0b PILOT 1b: RoPE-PHASE-ALIGNED QUADRATURE KV on {model_id} ({dev}) ===", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cpu", local_files_only=True, use_kernels=False).to(dev)
    model.eval()
    head_dim = model.config.hidden_size // model.config.num_attention_heads
    rope_theta = float(getattr(model.config, "rope_theta", 1000000.0))
    inv_freq = _rope_inv_freq(head_dim, rope_theta, dev)
    H_t = torch.from_numpy(build_hadamard_matrix(head_dim)).to(dev)
    tables = build_kv_quant_tables()

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    long_text = "\n\n".join(x for x in ds["text"] if len(x.strip()) > 120)
    all_ids = tok(long_text, return_tensors="pt").input_ids[0]
    chunks = []
    for ci in range(3):
        off = ci * 1024
        pref = all_ids[off:off + 768].unsqueeze(0).to(dev)
        cont = all_ids[off + 768:off + 1024].unsqueeze(0).to(dev)
        chunks.append((pref, cont, [tok.decode([int(x)]) for x in pref[0].tolist()]))

    configs = [
        ("Full_FP16_KV", 1.0, "full", None),
        ("Uniform_Evict_4x", 4.0, "uniform_evict", None),
        ("PostRoPE_Naive_w1_4x", 4.0, "postrope_w1", None),
        ("DeRotated_Unweighted_w1", 4.0, "derotated_w1", None),
        ("DeRotated_RandomBias_Null", 4.0, "derotated_null", None),
        ("DeRotated_Quad_FP16_4x", 4.0, "derotated_quad", None),
        ("Medoid_Intact_w1_4x", 4.0, "medoid_intactv_w1", None),
        ("Medoid_Intact_Quad_FP16", 4.0, "medoid_intactv_quad", None),
        ("Medoid_Intact_Quad_E4P", 4.0, "medoid_intactv_quad", "2D_E4P_Half"),
        ("Medoid_Intact_Quad_E3P", 4.0, "medoid_intactv_quad", "2D_E3P_Golden"),
        ("DeRotated_Quad_E4P_14x", 4.0, "derotated_quad", "2D_E4P_Half"),
        ("DeRotated_Quad_E3P_17x", 4.0, "derotated_quad", "2D_E3P_Golden"),
    ]
    results: dict[str, Any] = {}
    for name, ratio, mode, qm in configs:
        nlls, slots = [], []
        for ci, (pref, cont, t_strs) in enumerate(chunks):
            nll, sl = eval_ppl_chunk(model, pref, cont, t_strs, inv_freq, ratio, mode, qm, tables, H_t, 5100 + ci * 97)
            nlls.append(nll); slots.append(sl)
        ppl = math.exp(float(np.mean(nlls)))
        nhits, npct = eval_needle_chat(model, tok, inv_freq, ratio, mode, qm, tables, H_t, n_trials=10)
        results[name] = {"mean_ppl": round(ppl, 4), "mean_slots": round(float(np.mean(slots)), 1), "needle_hits": nhits, "needle_pct": npct}
        print(f"  {name:27s} | PPL={ppl:7.4f} | slots={np.mean(slots):5.1f}/768 | Needle={nhits} ({npct}%)", flush=True)

    base = results["Full_FP16_KV"]["mean_ppl"]
    dppl_post = results["PostRoPE_Naive_w1_4x"]["mean_ppl"] - base
    dppl_evict = results["Uniform_Evict_4x"]["mean_ppl"] - base
    dppl_derot = results["DeRotated_Quad_FP16_4x"]["mean_ppl"] - base
    dppl_med = results["Medoid_Intact_Quad_FP16"]["mean_ppl"] - base
    best_ours = min(dppl_derot, dppl_med)
    summary = {
        "pilot": "Pilot 1b: RoPE-Phase-Aligned & Medoid Quadrature KV",
        "base_ppl": base,
        "dppl_postrope_naive": round(dppl_post, 4),
        "dppl_uniform_evict": round(dppl_evict, 4),
        "dppl_derotated_quad": round(dppl_derot, 4),
        "dppl_medoid_quad": round(dppl_med, 4),
        "reduction_vs_postrope_naive": round(dppl_post / max(best_ours, 1e-6), 3),
        "beats_uniform_evict": bool(best_ours < dppl_evict),
        "results": results,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (REPO_ROOT / "data" / "pilot1b_rope_aligned_kv_result.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nPilot 1b done in {summary['elapsed_s']}s | dPPL postrope={dppl_post:+.4f}, evict={dppl_evict:+.4f}, "
          f"derot_quad={dppl_derot:+.4f}, medoid_quad={dppl_med:+.4f}", flush=True)


if __name__ == "__main__":
    main()
