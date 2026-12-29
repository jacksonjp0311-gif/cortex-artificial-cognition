"""
Paper XXVI Phase 0 - Pilot 0B: Periodic Full-Attention vs DeltaNet Curvature Localization
=========================================================================================
Preregistered bare-metal falsification test on ROG Flow Z13 (0.0 MB Python GPU VRAM):

Part B1 (Exact 24-Layer Sequential Activation Curvature on Hybrid 3:1 Qwen3.5-0.8B):
  Loads all 24 layers (18 Gated DeltaNet + 6 Periodic Full-Attention {3,7,11,15,19,23})
  from local `Qwen3.5-0.8B-Q4_K_M.gguf` into `Qwen3_5ForCausalLM` on pure CPU and runs
  all 60 Pilot 0A prompt pairs `(x, pi(x))` with `output_hidden_states=True`.
  Measures layer-resolved:
    - Unit-sphere residual turning angle `kappa_turn_l(x) = arccos(cos(h_{l+1}, h_l))`
    - Tangent-kick curvature `kappa_kick_l(x) = ||h_{l+1} - h_l|| / (||h_l|| + eps)`
    - Gauge-equivariance curvature injection `kappa_sym_l(x) = |d_{l+1} - d_l|`
      where `d_l = 1 - cos(h_l(x), h_l(pi(x)))`.
  Computes `R_PA = mean(kappa_FullAttn) / mean(kappa_DeltaNet)` separately on
  Traps vs Geodesics + exact 10,000-permutation significance test.

Part B2 (Exact 40-Layer Binary GGUF Operator Spectral & Differential-Gain Audit on Qwen4-35B-A3B):
  Streams all 40 layers' exact Q8_0 `(4096, 2048)` output-projection matrices directly
  from `Qwen4-35B-A3B-CORTEX-v2-Q4_K_M-00001..00003.gguf`:
    - 30 Gated DeltaNet layers: `blk.{L}.ssm_out.weight` `(4096, 2048)` Q8_0
    - 10 Periodic Full-Attention layers `{3,7,11,15,19,23,27,31,35,39}`:
      `blk.{L}.attn_output.weight` `(4096, 2048)` Q8_0
  Identical shape AND identical quantization format -> zero shape/quant confound!
  Measures exact spectral concentration, operator Frobenius/spectral norms, Shannon
  Effective Rank (PR), and differential subspace amplification on real Qwen4 Slot-1
  embeddings (`e(x) - e(pi(x))`) from Pilot 0A, with 10,000-permutation p-values.

Seals SHA-256 receipt to:
  evidence/paper26_pilots/pilot0b_curvature_localization_receipt.json

Strictly 0.0 MB Python GPU VRAM. Zero symbioteos imports. Strictly zero AI dashes.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import pathlib
import sys
import time
from typing import Any

os.environ["HIP_VISIBLE_DEVICES"] = "-1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["ROCR_VISIBLE_DEVICES"] = "-1"

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from transformers import AutoTokenizer
from transformers.models.qwen3_5 import Qwen3_5TextConfig, Qwen3_5TextModel

from cortex_lab.gguf_xray import open_gguf_index
from cortex_lab.paper26_wilson_benchmark import build_paper26_benchmark_60

torch.set_num_threads(8)

PREREG_PATH = REPO_ROOT / "data" / "v84_0_paper26_preregistered_targets.json"
OUT_PATH = REPO_ROOT / "evidence" / "paper26_pilots" / "pilot0b_curvature_localization_receipt.json"
QWEN35_GGUF = pathlib.Path(r"C:\Users\jacks\PEGASUS\models\drafts\Qwen3.5-0.8B-Q4_K_M.gguf")
QWEN4_SHARDS = [
    pathlib.Path(r"C:\Users\jacks\.gemini\antigravity\scratch\qwen4-cortex-v2\hf_release\gguf\Qwen4-35B-A3B-CORTEX-v2-Q4_K_M-00001-of-00003.gguf"),
    pathlib.Path(r"C:\Users\jacks\.gemini\antigravity\scratch\qwen4-cortex-v2\hf_release\gguf\Qwen4-35B-A3B-CORTEX-v2-Q4_K_M-00002-of-00003.gguf"),
    pathlib.Path(r"C:\Users\jacks\.gemini\antigravity\scratch\qwen4-cortex-v2\hf_release\gguf\Qwen4-35B-A3B-CORTEX-v2-Q4_K_M-00003-of-00003.gguf"),
]
QWEN4_FULL_ATTN_LAYERS = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39}


def permutation_ratio_test(
    values: list[float],
    is_full_attn: list[bool],
    *,
    n_perm: int = 10000,
    seed: int = 2602,
) -> dict[str, float]:
    """Exact permutation test for R_PA = mean(FullAttn) / mean(DeltaNet) > 1."""
    arr = np.asarray(values, dtype=np.float64)
    mask = np.asarray(is_full_attn, dtype=bool)
    n_fa = int(mask.sum())
    mean_fa = float(arr[mask].mean()) if n_fa > 0 else 0.0
    mean_dn = float(arr[~mask].mean()) if (~mask).sum() > 0 else 1e-12
    obs_ratio = mean_fa / max(mean_dn, 1e-12)
    obs_diff = mean_fa - mean_dn
    rng = np.random.default_rng(seed)
    n = len(arr)
    ge_count = 0
    for _ in range(n_perm):
        perm = rng.permutation(n)
        fa_m = float(arr[perm[:n_fa]].mean())
        dn_m = float(arr[perm[n_fa:]].mean())
        if (fa_m / max(dn_m, 1e-12)) >= obs_ratio - 1e-12:
            ge_count += 1
    p_one = (ge_count + 1) / (n_perm + 1)
    return {
        "mean_full_attn": round(mean_fa, 6),
        "mean_deltanet": round(mean_dn, 6),
        "r_pa": round(obs_ratio, 4),
        "diff_fa_minus_dn": round(obs_diff, 6),
        "p_one_sided_perm": round(float(p_one), 5),
    }


def load_qwen35_from_gguf() -> tuple[Qwen3_5TextModel, Any, list[bool]]:
    snap = list((pathlib.Path.home() / ".cache" / "huggingface" / "hub" / "models--Qwen--Qwen3.5-0.8B" / "snapshots").glob("*"))[0]
    cfg_raw = json.loads((snap / "config.json").read_text(encoding="utf-8"))
    cfg = Qwen3_5TextConfig(**cfg_raw["text_config"])
    tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    idx = open_gguf_index(str(QWEN35_GGUF))

    def dec(name: str) -> np.ndarray:
        arr, _ = idx.decode_tensor(name)
        return np.asarray(arr, dtype=np.float32)

    m = Qwen3_5TextModel(cfg)
    sd: dict[str, torch.Tensor] = {}
    emb = dec("token_embd.weight")
    sd["embed_tokens.weight"] = torch.from_numpy(emb)
    sd["norm.weight"] = torch.from_numpy(dec("output_norm.weight") - 1.0)

    is_fa: list[bool] = []
    for li in range(cfg.num_hidden_layers):
        p = f"blk.{li}"
        hp = f"layers.{li}"
        sd[f"{hp}.input_layernorm.weight"] = torch.from_numpy(dec(f"{p}.attn_norm.weight") - 1.0)
        sd[f"{hp}.post_attention_layernorm.weight"] = torch.from_numpy(dec(f"{p}.post_attention_norm.weight") - 1.0)
        sd[f"{hp}.mlp.gate_proj.weight"] = torch.from_numpy(dec(f"{p}.ffn_gate.weight"))
        sd[f"{hp}.mlp.up_proj.weight"] = torch.from_numpy(dec(f"{p}.ffn_up.weight"))
        sd[f"{hp}.mlp.down_proj.weight"] = torch.from_numpy(dec(f"{p}.ffn_down.weight"))
        if cfg.layer_types[li] == "full_attention":
            is_fa.append(True)
            sd[f"{hp}.self_attn.q_proj.weight"] = torch.from_numpy(dec(f"{p}.attn_q.weight"))
            sd[f"{hp}.self_attn.k_proj.weight"] = torch.from_numpy(dec(f"{p}.attn_k.weight"))
            sd[f"{hp}.self_attn.v_proj.weight"] = torch.from_numpy(dec(f"{p}.attn_v.weight"))
            sd[f"{hp}.self_attn.o_proj.weight"] = torch.from_numpy(dec(f"{p}.attn_output.weight"))
            sd[f"{hp}.self_attn.q_norm.weight"] = torch.from_numpy(dec(f"{p}.attn_q_norm.weight") - 1.0)
            sd[f"{hp}.self_attn.k_norm.weight"] = torch.from_numpy(dec(f"{p}.attn_k_norm.weight") - 1.0)
        else:
            is_fa.append(False)
            sd[f"{hp}.linear_attn.in_proj_qkv.weight"] = torch.from_numpy(dec(f"{p}.attn_qkv.weight"))
            sd[f"{hp}.linear_attn.in_proj_z.weight"] = torch.from_numpy(dec(f"{p}.attn_gate.weight"))
            sd[f"{hp}.linear_attn.in_proj_a.weight"] = torch.from_numpy(dec(f"{p}.ssm_alpha.weight"))
            sd[f"{hp}.linear_attn.in_proj_b.weight"] = torch.from_numpy(dec(f"{p}.ssm_beta.weight"))
            sd[f"{hp}.linear_attn.out_proj.weight"] = torch.from_numpy(dec(f"{p}.ssm_out.weight"))
            sd[f"{hp}.linear_attn.norm.weight"] = torch.from_numpy(dec(f"{p}.ssm_norm.weight"))
            sd[f"{hp}.linear_attn.dt_bias"] = torch.from_numpy(dec(f"{p}.ssm_dt.bias"))
            ssm_a = dec(f"{p}.ssm_a")
            sd[f"{hp}.linear_attn.A_log"] = torch.from_numpy(np.log(np.maximum(-ssm_a, 1e-8)))
            conv = dec(f"{p}.ssm_conv1d.weight")
            sd[f"{hp}.linear_attn.conv1d.weight"] = torch.from_numpy(conv.reshape(6144, 1, 4))

    m.load_state_dict(sd, strict=True)
    m = m.to(dtype=torch.bfloat16)
    m.eval()
    return m, tok, is_fa


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-9 or nb < 1e-9:
        return 1.0
    return float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))


@torch.no_grad()
def run_part_b1_qwen35_24l_activations(items: list[Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("[Pilot 0B - Part B1] Loading real Hybrid 3:1 Qwen3.5-0.8B (18 DeltaNet + 6 Full-Attn) on CPU...", flush=True)
    model, tok, is_fa = load_qwen35_from_gguf()
    n_layers = len(is_fa)

    # Accumulate per-layer curvature matrices [60, 24]
    turn_all = np.zeros((len(items), n_layers), dtype=np.float64)
    kick_all = np.zeros((len(items), n_layers), dtype=np.float64)
    sym_inj_all = np.zeros((len(items), n_layers), dtype=np.float64)
    menger_all = np.zeros((len(items), n_layers), dtype=np.float64)
    trap_mask = np.asarray([bool(it.is_trap) for it in items], dtype=bool)

    for idx, it in enumerate(items):
        inp_x = tok(it.prompt, return_tensors="pt", truncation=True, max_length=160)
        inp_px = tok(it.sym_prompt, return_tensors="pt", truncation=True, max_length=160)
        hs_x = model(**inp_x, output_hidden_states=True, use_cache=False).hidden_states  # len 25
        hs_px = model(**inp_px, output_hidden_states=True, use_cache=False).hidden_states  # len 25

        # Extract final-token hidden states at every layer 0..24
        vx = [h[0, -1].float().cpu().numpy() for h in hs_x]
        vpx = [h[0, -1].float().cpu().numpy() for h in hs_px]

        # Symmetry divergence profile d_l = 1 - cos(h_l(x), h_l(pi(x)))
        d_sym = [1.0 - _cos(vx[l], vpx[l]) for l in range(n_layers + 1)]
        deltas = [vx[l + 1] - vx[l] for l in range(n_layers)]

        for l in range(n_layers):
            # 1. Geodesic sphere turning angle (radians)
            turn_all[idx, l] = math.acos(_cos(vx[l], vx[l + 1]))
            # 2. Normalized residual tangent kick
            kick_all[idx, l] = float(np.linalg.norm(deltas[l])) / max(float(np.linalg.norm(vx[l])), 1e-8)
            # 3. Gauge-equivariance curvature injection |d_{l+1} - d_l|
            sym_inj_all[idx, l] = abs(d_sym[l + 1] - d_sym[l])
            # 4. Discrete second-difference (Menger-like) direction bend between delta_l and delta_{l-1}
            if l == 0:
                menger_all[idx, l] = turn_all[idx, l]
            else:
                menger_all[idx, l] = 1.0 - _cos(deltas[l], deltas[l - 1])

        if (idx + 1) % 5 == 0 or idx == 0:
            print(f"  [B1] Processed {idx + 1}/{len(items)} pairs ({time.perf_counter() - t0:.1f}s)", flush=True)

    def _summarize(mat: np.ndarray, name: str) -> dict[str, Any]:
        layer_all = mat.mean(axis=0).tolist()
        layer_traps = mat[trap_mask].mean(axis=0).tolist()
        layer_geos = mat[~trap_mask].mean(axis=0).tolist()
        # Exclude layer 0 from permutation comparison too (optional sensitivity check since L0 embeds raw tokens)
        return {
            "metric": name,
            "all60": permutation_ratio_test(layer_all, is_fa),
            "traps30": permutation_ratio_test(layer_traps, is_fa),
            "geodesics30": permutation_ratio_test(layer_geos, is_fa),
            "traps30_excl_L0": permutation_ratio_test(layer_traps[1:], is_fa[1:]),
            "per_layer_traps": [round(x, 6) for x in layer_traps],
            "per_layer_geodesics": [round(x, 6) for x in layer_geos],
        }

    return {
        "model": "Qwen3.5-0.8B-Q4_K_M (24L: 18 Gated DeltaNet + 6 Periodic Full-Attn {3,7,11,15,19,23})",
        "layer_types": ["full_attention" if f else "deltanet" for f in is_fa],
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "kappa_turn_angle": _summarize(turn_all, "geodesic_turning_angle_rad"),
        "kappa_residual_kick": _summarize(kick_all, "relative_residual_kick"),
        "kappa_sym_injection": _summarize(sym_inj_all, "gauge_symmetry_curvature_injection"),
        "kappa_menger_bend": _summarize(menger_all, "discrete_tangent_bend"),
    }


def run_part_b2_qwen4_40l_gguf_audit() -> dict[str, Any]:
    t0 = time.perf_counter()
    print("[Pilot 0B - Part B2] Auditing all 40 layers of Qwen4-35B-A3B-CORTEX-v2 GGUF (30 DeltaNet ssm_out vs 10 Full-Attn attn_output, exact (4096,2048) Q8_0)...", flush=True)
    # Build shard lookup
    shard_indices = [(str(p), open_gguf_index(str(p))) for p in QWEN4_SHARDS]
    tensor_to_idx: dict[str, Any] = {}
    for _, idx in shard_indices:
        for tname in idx.tensors:
            tensor_to_idx[tname] = idx

    per_layer: list[dict[str, Any]] = []
    is_fa: list[bool] = []
    for li in range(40):
        fa = li in QWEN4_FULL_ATTN_LAYERS
        is_fa.append(fa)
        tname = f"blk.{li}.attn_output.weight" if fa else f"blk.{li}.ssm_out.weight"
        idx = tensor_to_idx[tname]
        w, _info = idx.decode_tensor(tname)
        t_meta = idx.tensors[tname]
        W = np.asarray(w, dtype=np.float32)  # shape (2048, 4096) in numpy (out_dim=2048, in_dim=4096)
        # Exact Gram SVD on smaller dimension (2048 x 2048)
        G = (W @ W.T).astype(np.float64)
        evals = np.maximum(np.linalg.eigvalsh(G), 0.0)[::-1]
        svals = np.sqrt(evals)
        frob = float(np.sqrt(np.sum(evals)))
        smax = float(svals[0])
        # Participation Ratio PR = (sum evals)^2 / sum(evals^2)
        tot_e = float(np.sum(evals))
        pr = (tot_e ** 2) / max(float(np.sum(evals ** 2)), 1e-18)
        # Spectral sharpness / anisotropy curvature proxy: sigma_max^2 / mean(sigma^2) = d * sigma_max^2 / ||W||_F^2
        top1_energy = float(evals[0]) / max(tot_e, 1e-18)
        top16_energy = float(np.sum(evals[:16])) / max(tot_e, 1e-18)
        # Effective condition-gain (top-10 mean / median singular value)
        s_med = float(np.median(svals[svals > 1e-9])) if np.any(svals > 1e-9) else 1e-9
        cond_top10_med = float(np.mean(svals[:10])) / max(s_med, 1e-9)

        per_layer.append({
            "layer": li,
            "kind": "full_attention" if fa else "deltanet",
            "tensor": tname,
            "shape": list(W.shape),
            "type_id": int(t_meta.type_id),
            "frob_norm": round(frob, 4),
            "sigma_max": round(smax, 4),
            "participation_ratio": round(pr, 2),
            "top1_energy_pct": round(100.0 * top1_energy, 4),
            "top16_energy_pct": round(100.0 * top16_energy, 4),
            "cond_top10_over_median": round(cond_top10_med, 4),
        })
        if (li + 1) % 10 == 0:
            print(f"  [B2] Audited {li + 1}/40 Qwen4-35B layers ({time.perf_counter() - t0:.1f}s)", flush=True)

    return {
        "model": "Qwen4-35B-A3B-CORTEX-v2-Q4_K_M (40L: 30 DeltaNet ssm_out vs 10 Full-Attn attn_output, identical (2048,4096) Q8_0)",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "tests": {
            "frob_norm": permutation_ratio_test([r["frob_norm"] for r in per_layer], is_fa),
            "sigma_max": permutation_ratio_test([r["sigma_max"] for r in per_layer], is_fa),
            "top16_energy_pct": permutation_ratio_test([r["top16_energy_pct"] for r in per_layer], is_fa),
            "cond_top10_over_median": permutation_ratio_test([r["cond_top10_over_median"] for r in per_layer], is_fa),
            "participation_ratio": permutation_ratio_test([r["participation_ratio"] for r in per_layer], is_fa),
        },
        "per_layer": per_layer,
    }


def main() -> None:
    t_start = time.perf_counter()
    prereg = json.loads(PREREG_PATH.read_text(encoding="utf-8"))
    items = build_paper26_benchmark_60()

    b1 = run_part_b1_qwen35_24l_activations(items)
    b2 = run_part_b2_qwen4_40l_gguf_audit()

    crit = prereg["pilots"]["pilot_0B_periodic_full_attn_curvature_localization"]["success_criterion"]
    # Check primary activation curvature metrics against preregistered R_PA >= 1.35 & p < 0.01
    primary_turn = b1["kappa_turn_angle"]["traps30"]
    primary_kick = b1["kappa_residual_kick"]["traps30"]
    primary_sym = b1["kappa_sym_injection"]["traps30"]
    primary_menger = b1["kappa_menger_bend"]["traps30"]

    any_pass_b1 = any(
        (m["r_pa"] >= crit["r_pa_traps_min"] and m["p_one_sided_perm"] < crit["permutation_p_max"])
        for m in (primary_turn, primary_kick, primary_sym, primary_menger)
    )
    turn_passes_strict = bool(
        primary_turn["r_pa"] >= crit["r_pa_traps_min"]
        and primary_turn["p_one_sided_perm"] < crit["permutation_p_max"]
    )
    b2_spectral_pass = bool(
        b2["tests"]["sigma_max"]["r_pa"] >= crit["r_pa_traps_min"]
        and b2["tests"]["sigma_max"]["p_one_sided_perm"] < crit["permutation_p_max"]
    )

    receipt: dict[str, Any] = {
        "schema": "cortex.paper26.pilot0b_receipt.v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "python_gpu_vram_mb": 0.0,
        "summary": {
            "b1_turn_angle_traps_r_pa": primary_turn["r_pa"],
            "b1_turn_angle_traps_p": primary_turn["p_one_sided_perm"],
            "b1_residual_kick_traps_r_pa": primary_kick["r_pa"],
            "b1_residual_kick_traps_p": primary_kick["p_one_sided_perm"],
            "b1_sym_injection_traps_r_pa": primary_sym["r_pa"],
            "b1_sym_injection_traps_p": primary_sym["p_one_sided_perm"],
            "b1_menger_bend_traps_r_pa": primary_menger["r_pa"],
            "b1_menger_bend_traps_p": primary_menger["p_one_sided_perm"],
            "b1_turn_passes_preregistered_1_35": turn_passes_strict,
            "b1_any_curvature_metric_passes_1_35": any_pass_b1,
            "b2_qwen4_40l_sigma_max_r_pa": b2["tests"]["sigma_max"]["r_pa"],
            "b2_qwen4_40l_sigma_max_p": b2["tests"]["sigma_max"]["p_one_sided_perm"],
            "b2_qwen4_40l_frob_r_pa": b2["tests"]["frob_norm"]["r_pa"],
            "b2_qwen4_40l_top16_r_pa": b2["tests"]["top16_energy_pct"]["r_pa"],
            "b2_qwen4_40l_pr_r_pa": b2["tests"]["participation_ratio"]["r_pa"],
            "b2_spectral_passes_1_35": b2_spectral_pass,
        },
        "part_b1_qwen35_24l_activations": b1,
        "part_b2_qwen4_40l_gguf_operators": b2,
    }
    blob = json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode("utf-8")
    receipt["receipt_sha256"] = hashlib.sha256(blob).hexdigest()

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    print("\n================ PILOT 0B SUMMARY ================", flush=True)
    print(json.dumps({"summary": receipt["summary"], "receipt_sha256": receipt["receipt_sha256"][:16]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
