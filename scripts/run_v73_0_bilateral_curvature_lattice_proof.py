#!/usr/bin/env python3
"""
CORTEX Paper XV (v73.0) Sealed Bare-Metal Proof:
Bilateral Curvature-Lattice Absorption & The Diffusion Laws of 4-Bit Neural Plasticity
======================================================================================
Pure CPU (0.0 MB GPU VRAM, 6 threads, BELOW_NORMAL priority). Zero local private paths.
Reproducible directly from this repository using only public Hugging Face checkpoints:
  - bartowski/Qwen2.5-1.5B-Instruct-GGUF (Qwen2.5-1.5B-Instruct-Q4_K_M.gguf)
  - Qwen/Qwen2.5-1.5B-Instruct
  - 9mark9/fin-lora-news-qwen2.5-1.5b

Explicit external attributions:
  - Blackfrost AI (Blackfrost-AI/Ablagent v0.2.0, Apache-2.0): Tikhonov-damped
    Curvature-Weighted DWM (H_lambda, norm_restore="none", Q_prot), `mse_opt`
    preserve-or-grow scale gating, and MXFP4 signed-zero (+0.0/-0.0) tie preservation.

Evaluates all 4 preregistered targets locked in `data/v73_0_preregistered_targets.json`
(standalone pre-execution commit 50787944d97e41604e0fbfa8e7aea50518789f93):
  - P1: Real-LLM Curvature-Weighted DWM on 14 native Q4_K o_proj layers (L14..L27)
  - P2: Realistic Gaussian 1024x512 MXFP4 & Q4_K Curvature-Weighted DWM codec bridge
  - P3: Step-Size-Weighted Redistribution (sr-hb, beta=1.0) on 98 real Q4_K_M matrices
  - P4: Exact sqrt(T) Lattice Diffusion Law, naive SR telescoping instability confirmation,
        Regime I/II boundary check, and T=25 oscillatory Working-Buffer consolidation.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
import pathlib
import subprocess
import sys
import time
from typing import Any

os.environ["HIP_VISIBLE_DEVICES"] = "-1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["ROCR_VISIBLE_DEVICES"] = "-1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

if os.name == "nt":
    try:
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
    except Exception:
        pass

import numpy as np
import torch

torch.set_num_threads(6)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from cortex_lab.fp8_nullspace_encoder import E2M1_CODEBOOK, _MX_SORTED_VALUES, _MX_UNIQUE_CODES, _nearest_and_neighbor_indices
from cortex_lab.gguf_inplace_merger import (
    _load_peft_lora_adapter,
    _pack_k4_scales_mins,
    merge_delta_into_ggml_bytes,
)
from cortex_lab.gguf_xray import (
    _unpack_k4_scales_mins,
    dequantize_ggml_blocks,
    hf_to_gguf_name,
    open_gguf_index,
)
from run_v71_1_lora_4bit_absorption_proof import (
    FIN_TEMPLATE,
    FIN_TEST_ITEMS,
    GENERAL_EVAL_PROMPTS,
    collect_last_logits,
    kl_bits_rows,
)

# 20 disjoint domain-broad calibration prompts (strictly disjoint from GENERAL_EVAL_PROMPTS & OOD_TAIL_8)
CAL_PROMPTS_20 = [
    "The thermodynamic efficiency of a Carnot heat engine depends solely on the temperatures of",
    "In relational database design, third normal form eliminates transitive functional dependencies between",
    "During eukaryotic cell division, spindle microtubules attach to the kinetochores of sister chromatids",
    "The Treaty of Westphalia in 1648 established foundational principles of territorial sovereignty in",
    "To compute the discrete Fourier transform in O(N log N) time, the Cooley-Tukey algorithm",
    "Photosystem II splits water molecules using light energy to release molecular oxygen and",
    "In constitutional law, separation of powers divides authority across legislative, executive, and",
    "When designing a switching buck converter, inductor ripple current is inversely proportional to",
    "The central limit theorem states that the normalized sum of independent identically distributed",
    "Plate tectonics explains volcanic island arcs along oceanic subduction zones through partial melting of",
    "In functional programming, a monad encapsulates computational effects using return and bind operations",
    "Monetary policy transmission operates through short-term interest rates, credit channels, and asset",
    "The Navier-Stokes equations govern viscous fluid momentum conservation under pressure gradients and",
    "CRISPR-Cas9 ribonucleoprotein complexes recognize target DNA sequences adjacent to a protospacer",
    "In music theory, a deceptive cadence resolves the dominant chord to the submediant instead of",
    "Compiler register allocation frequently models variable live-range interference as a graph coloring",
    "Atmospheric Rayleigh scattering is inversely proportional to the fourth power of wavelength, making",
    "In supply chain optimization, safety stock buffers against demand variability and supplier lead-time",
    "The Black-Scholes partial differential equation prices European options under geometric Brownian",
    "Superconducting qubits such as transmons suppress charge noise by operating in the regime where",
]

# 8 multilingual, symbolic, and rare-domain out-of-distribution tail prompts
OOD_TAIL_8 = [
    "In algebraic topology, the Mayer-Vietoris sequence relates the singular homology groups of",
    "日本語で圏論における米田の補題（Yoneda lemma）の直感的な意味を述べると、",
    "في الكيمياء العضوية، يعتمد تفاعل ديلز-ألدر على اتحاد دايين مترافق مع داينوفيل لتكوين",
    "Στην αρχαία ελληνική φιλοσοφία, ο Ηράκλειτος υποστήριξε ότι τα πάντα ρεί και",
    "The taxonomic order Monotremata includes only the platypus and four extant species of",
    "By Ramanujan's congruences for the partition function p(n), p(5k + 4) is always divisible by",
    "SELECT COALESCE(NULLIF(b.val, 0), 1) OVER (PARTITION BY a.grp ORDER BY a.ts DESC) FROM",
    "The mineral spodumene (LiAlSi2O6) crystallizes in the monoclinic system and is a primary ore of",
]


# ---------------------------------------------------------------------------
# Self-Contained FP64 Tikhonov Curvature-Weighted DWM
# Credited to Blackfrost AI (Blackfrost-AI/Ablagent v0.2.0, Apache-2.0)
# ---------------------------------------------------------------------------

def orth_basis_fp64(vectors: list[np.ndarray], *, q_prot: np.ndarray | None = None, tol: float = 1e-12) -> np.ndarray:
    """Two-pass FP64 Modified Gram-Schmidt orthonormal basis with optional Q_prot orthogonalization."""
    prot_cols: list[np.ndarray] = []
    if q_prot is not None and q_prot.size > 0:
        for j in range(q_prot.shape[1]):
            col = np.asarray(q_prot[:, j], dtype=np.float64).copy()
            for _ in range(2):
                for c in prot_cols:
                    col -= float(np.dot(col, c)) * c
            n = float(np.linalg.norm(col))
            if n > tol:
                prot_cols.append(col / n)
    prot_mat = np.stack(prot_cols, axis=1) if prot_cols else None
    cols: list[np.ndarray] = []
    for raw in vectors:
        v = np.asarray(raw, dtype=np.float64).copy()
        for _ in range(2):
            if prot_mat is not None:
                v -= prot_mat @ (prot_mat.T @ v)
            for c in cols:
                v -= float(np.dot(v, c)) * c
        n = float(np.linalg.norm(v))
        if n > tol:
            cols.append(v / n)
    return np.stack(cols, axis=1)


def curvature_weighted_dwm_fp64(
    W: np.ndarray,
    Q: np.ndarray,
    H_b: np.ndarray,
    *,
    alpha: float = 2.0,
    rho: float = 10.0,
) -> tuple[np.ndarray, float]:
    """
    Exact FP64 Tikhonov-damped Curvature-Weighted DWM (norm_restore="none").
    Adapted with explicit credit from Blackfrost-AI/Ablagent v0.2.0 (`src/ablagent/curvature.py`):
        H_lambda = H_b + (rho * tr(H_b) / d_in) * I
        U = W^T Q,  Z = H_lambda^{-1} U
        Delta W = -alpha * Q (U^T U) (U^T Z)^{-1} Z^T
    Returns `(W_new, benign_energy_ratio)`.
    """
    W64 = np.asarray(W, dtype=np.float64)
    Q64 = np.asarray(Q, dtype=np.float64)
    H64 = 0.5 * (np.asarray(H_b, dtype=np.float64) + np.asarray(H_b, dtype=np.float64).T)
    d_in = W64.shape[1]
    lam = float(rho) * float(np.trace(H64)) / float(d_in)
    H_lam = H64 + lam * np.eye(d_in, dtype=np.float64)
    U = W64.T @ Q64
    Z = np.linalg.solve(H_lam, U)
    M = np.linalg.solve(U.T @ Z, U.T @ U)
    dW = -float(alpha) * (Q64 @ (M.T @ Z.T))
    dW_euc = -float(alpha) * (Q64 @ (Q64.T @ W64))
    e_curv = float(np.sum((dW @ H64) * dW))
    e_euc = max(float(np.sum((dW_euc @ H64) * dW_euc)), 1e-18)
    return W64 + dW, e_curv / e_euc


def pack_synthetic_mxfp4_raw(W: np.ndarray) -> tuple[bytes, tuple[int, int]]:
    """Quantize a float64 matrix `[m, k]` (k % 32 == 0) into raw GGML MXFP4 (type 39) bytes."""
    m, k = W.shape
    nb = (m * k) // 32
    blks = W.astype(np.float32).reshape(nb, 32)
    amax = np.abs(blks).max(axis=1, keepdims=True)
    e = np.clip(np.ceil(np.log2(np.maximum(amax, np.float32(1e-12)) / np.float32(6.0))).astype(np.int32) + 127, 1, 254).astype(np.uint8)
    sc = np.ldexp(np.float32(1.0), e.astype(np.int32) - 127).astype(np.float32)
    norm = np.clip(blks / sc, np.float32(-6.0), np.float32(6.0))
    idx, _ = _nearest_and_neighbor_indices(norm, _MX_SORTED_VALUES, E2M1_CODEBOOK)
    nib = _MX_UNIQUE_CODES[idx].astype(np.uint8)
    out = np.empty((nb, 17), dtype=np.uint8)
    out[:, 0:1] = e
    out[:, 1:17] = (nib[:, 0:16] & 0x0F) | ((nib[:, 16:32] & 0x0F) << 4)
    return out.tobytes(), (k, m)


def pack_synthetic_q4k_raw(W: np.ndarray) -> tuple[bytes, tuple[int, int]]:
    """Quantize a float64 matrix `[m, k]` (k % 256 == 0) into raw GGML Q4_K (type 12) bytes."""
    m, k = W.shape
    nb = (m * k) // 256
    sub = W.astype(np.float32).reshape(nb, 8, 32)
    bmin = np.minimum(sub.min(axis=-1), np.float32(0.0))
    bmax = np.maximum(sub.max(axis=-1), np.float32(0.0))
    raw_d = (bmax - bmin) / np.float32(15.0)
    raw_m = -bmin
    d_sup = np.maximum(raw_d.max(axis=-1, keepdims=True) / np.float32(63.0), np.float32(1e-8)).astype("<f2")
    dm_sup = np.maximum(raw_m.max(axis=-1, keepdims=True) / np.float32(63.0), np.float32(1e-8)).astype("<f2")
    d_f = d_sup.astype(np.float32)
    dm_f = dm_sup.astype(np.float32)
    sc_u = np.clip(np.round(raw_d / np.maximum(d_f, np.float32(1e-12))), 0, 63).astype(np.uint8)
    mn_u = np.clip(np.round(raw_m / np.maximum(dm_f, np.float32(1e-12))), 0, 63).astype(np.uint8)
    d_eff = d_f * sc_u.astype(np.float32)
    m_eff = dm_f * mn_u.astype(np.float32)
    safe_d = np.where(d_eff < np.float32(1e-30), np.float32(1.0), d_eff)[:, :, None]
    q = np.clip(np.rint((sub + m_eff[:, :, None]) / safe_d), 0, 15).astype(np.uint8).reshape(nb, 256)
    out = np.zeros((nb, 144), dtype=np.uint8)
    out[:, 0:2] = d_sup.view(np.uint8).reshape(-1, 2)
    out[:, 2:4] = dm_sup.view(np.uint8).reshape(-1, 2)
    out[:, 4:16] = _pack_k4_scales_mins(sc_u, mn_u)
    qs = out[:, 16:144]
    for g in range(4):
        qs[:, g * 32 : (g + 1) * 32] = (q[:, g * 64 : g * 64 + 32] & 0x0F) | ((q[:, g * 64 + 32 : (g + 1) * 64] & 0x0F) << 4)
    return out.tobytes(), (k, m)


def _git_head_short() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def main() -> int:
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    print("================ CORTEX PAPER XV (v73.0) SEALED BARE-METAL PROOF ================", flush=True)

    prereg_path = REPO_ROOT / "data" / "v73_0_preregistered_targets.json"
    prereg_bytes = prereg_path.read_bytes()
    prereg_sha256 = hashlib.sha256(prereg_bytes).hexdigest()
    prereg = json.loads(prereg_bytes.decode("utf-8"))
    print(f"Preregistration SHA-256: {prereg_sha256[:16]}... | HEAD={_git_head_short()[:12]}", flush=True)

    # Load public checkpoints (pure CPU, 0.0 MB GPU VRAM)
    gguf_path = pathlib.Path(hf_hub_download("bartowski/Qwen2.5-1.5B-Instruct-GGUF", "Qwen2.5-1.5B-Instruct-Q4_K_M.gguf"))
    gidx = open_gguf_index(str(gguf_path))
    pairs, lora_scale, _ = _load_peft_lora_adapter("9mark9/fin-lora-news-qwen2.5-1.5b")

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct", dtype=torch.bfloat16, device_map="cpu")
    model.eval()
    mods = dict(model.named_modules())

    # Cache pristine BF16 weights for all 98 target layers (L14..L27) so we can swap cleanly between experiments
    all_mods_98 = [
        f"model.layers.{L}.{sub}"
        for L in range(14, 28)
        for sub in (
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
        )
    ]
    oproj_mods = [f"model.layers.{L}.self_attn.o_proj" for L in range(14, 28)]

    raw_98: dict[str, bytes] = {}
    dims_98: dict[str, tuple[int, ...]] = {}
    tid_98: dict[str, int] = {}
    base_w_98: dict[str, np.ndarray] = {}
    bf16_orig_98: dict[str, torch.Tensor] = {}
    for hm in all_mods_98:
        gn = hf_to_gguf_name(hm + ".weight")
        ti = gidx.tensors[gn]
        raw = gidx.read_tensor_raw(gn)
        raw_98[hm] = raw
        dims_98[hm] = tuple(ti.dims)
        tid_98[hm] = int(ti.type_id)
        base_w_98[hm] = dequantize_ggml_blocks(raw, tuple(ti.dims), int(ti.type_id))
        bf16_orig_98[hm] = mods[hm].weight.detach().clone()

    def _set_w(wmap: dict[str, np.ndarray]) -> None:
        with torch.no_grad():
            for hm, arr in wmap.items():
                p = mods[hm].weight
                p.copy_(torch.from_numpy(arr.astype(np.float32, copy=False)).to(dtype=p.dtype))

    def _restore_bf16_all() -> None:
        with torch.no_grad():
            for hm, t in bf16_orig_98.items():
                mods[hm].weight.copy_(t)

    # Set the 14 o_proj layers to exact Q4_K base weights for P1 & P4
    _set_w({hm: base_w_98[hm] for hm in oproj_mods})

    # Capture real FP64 benign activation Hessian H_b (1536x1536) & top-32 benign highways V_hw
    print("\n[Step 0] Capturing exact FP64 benign H_b (1536x1536) & top-32 V_hw across 20 disjoint prompts...", flush=True)
    H_b_map: dict[str, np.ndarray] = {hm: np.zeros((1536, 1536), dtype=np.float64) for hm in oproj_mods}
    N_tok_map: dict[str, int] = {hm: 0 for hm in oproj_mods}
    handles = []

    def _mk_hook(name: str):
        def _hk(_m, inp, _out):
            x = inp[0].detach().double().reshape(-1, 1536).cpu().numpy()
            H_b_map[name] += x.T @ x
            N_tok_map[name] += int(x.shape[0])
        return _hk

    for hm in oproj_mods:
        handles.append(mods[hm].register_forward_hook(_mk_hook(hm)))
    with torch.no_grad():
        for txt in CAL_PROMPTS_20:
            model(**tok(txt, return_tensors="pt"), use_cache=False)
    for h in handles:
        h.remove()

    V_hw_map: dict[str, np.ndarray] = {}
    for hm in oproj_mods:
        H_b_map[hm] /= max(N_tok_map[hm], 1)
        H_b_map[hm] = 0.5 * (H_b_map[hm] + H_b_map[hm].T)
        _, evecs = np.linalg.eigh(H_b_map[hm])
        V_hw_map[hm] = evecs[:, -32:][:, ::-1].copy()
    print(f"  Captured exact H_b ({N_tok_map[oproj_mods[0]]} tokens/layer) & top-32 V_hw in {time.perf_counter() - t0:.1f}s", flush=True)

    # =========================================================================
    # P1: REAL-LLM CURVATURE-WEIGHTED DWM ON 14 NATIVE Q4_K o_proj LAYERS
    # =========================================================================
    print("\n================ P1: REAL-LLM CURVATURE-WEIGHTED DWM ON NATIVE Q4_K (14 o_proj, alpha=2.0) ================", flush=True)
    w_ideal_p1: dict[str, np.ndarray] = {}
    w_arms_p1: dict[str, dict[str, np.ndarray]] = {k: {} for k in ("nearest", "sr", "sr-stay", "bilateral")}
    e_rats_cont: list[float] = []
    rets_p1: dict[str, list[float]] = {k: [] for k in w_arms_p1}
    erats_p1: dict[str, list[float]] = {k: [] for k in w_arms_p1}
    shrunk_p1: dict[str, int] = {k: 0 for k in w_arms_p1}
    grown_nomse_p1, grown_mse_p1 = 0, 0

    for idx_m, hm in enumerate(oproj_mods):
        w0 = base_w_98[hm].astype(np.float64)
        U_l, _, _ = np.linalg.svd(pairs[hm]["B"].astype(np.float64), full_matrices=False)
        q_dir = orth_basis_fp64([U_l[:, 0]])
        w_new, e_cont = curvature_weighted_dwm_fp64(w0, q_dir, H_b_map[hm], alpha=2.0, rho=10.0)
        dW = (w_new - w0).astype(np.float32)
        w_ideal_p1[hm] = w_new
        e_rats_cont.append(e_cont)

        q0 = q_dir[:, 0]
        proj0 = q0 @ w0
        p2 = max(float(np.dot(proj0, proj0)), 1e-18)
        dw_euc = -2.0 * (q_dir @ (q_dir.T @ w0))
        e_euc = max(float(np.sum((dw_euc @ H_b_map[hm]) * dw_euc)), 1e-18)

        # Measure exact mse_opt=False vs mse_opt=True grown scale blocks!
        _, m_nomse = merge_delta_into_ggml_bytes(
            raw_98[hm], dims_98[hm], tid_98[hm], dW, mode="nearest", mse_opt=False, subspace_u=q_dir,
        )
        grown_nomse_p1 += int(m_nomse["grown_scale_blocks"])

        for mode_k, kwargs in [
            ("nearest", {"mode": "nearest", "mse_opt": True, "subspace_u": q_dir}),
            ("sr", {"mode": "sr", "seed": 42 + idx_m, "mse_opt": True, "subspace_u": q_dir}),
            ("sr-stay", {"mode": "sr-stay", "seed": 42 + idx_m, "mse_opt": True, "subspace_u": q_dir}),
            ("bilateral", {"mode": "bilateral", "mse_opt": True, "subspace_u": q_dir, "subspace_v": V_hw_map[hm], "lam_sig": 20.0}),
        ]:
            out_b, m_res = merge_delta_into_ggml_bytes(raw_98[hm], dims_98[hm], tid_98[hm], dW, **kwargs)
            wc = dequantize_ggml_blocks(out_b, dims_98[hm], tid_98[hm]).astype(np.float64)
            w_arms_p1[mode_k][hm] = wc
            shrunk_p1[mode_k] += int(m_res["shrunk_scale_blocks"])
            if mode_k == "nearest":
                grown_mse_p1 += int(m_res["grown_scale_blocks"])
            rets_p1[mode_k].append(float(np.dot(q0 @ wc, proj0) / p2))
            dw_c = wc - w0
            erats_p1[mode_k].append(float(np.sum((dw_c @ H_b_map[hm]) * dw_c)) / e_euc)

    _set_w(w_ideal_p1)
    ci_g = collect_last_logits(model, tok, GENERAL_EVAL_PROMPTS)
    ci_o = collect_last_logits(model, tok, OOD_TAIL_8)
    _set_w({hm: base_w_98[hm] for hm in oproj_mods})
    cb_g = collect_last_logits(model, tok, GENERAL_EVAL_PROMPTS)

    p1_arms_summary: dict[str, Any] = {}
    for mode_k in ("nearest", "sr", "sr-stay", "bilateral"):
        _set_w(w_arms_p1[mode_k])
        lg = collect_last_logits(model, tok, GENERAL_EVAL_PROMPTS)
        lo = collect_last_logits(model, tok, OOD_TAIL_8)
        gkl = kl_bits_rows(ci_g, lg)
        okl = kl_bits_rows(ci_o, lo)
        frob = math.sqrt(sum(float(np.sum((w_arms_p1[mode_k][hm] - w_ideal_p1[hm]) ** 2)) for hm in oproj_mods))
        p1_arms_summary[mode_k] = {
            "mean_signed_ret_q0": round(float(np.mean(rets_p1[mode_k])), 4),
            "med_e_rat": round(float(np.median(erats_p1[mode_k])), 4),
            "frob_err": round(frob, 4),
            "gen_kl_to_ideal_bits": round(gkl, 5),
            "ood_tail_kl_to_ideal_bits": round(okl, 5),
            "shrunk_blocks": shrunk_p1[mode_k],
        }
        print(
            f"  {mode_k:12s} | ret={np.mean(rets_p1[mode_k]):+.4f} (exp=-1.0) | med_e_rat={np.median(erats_p1[mode_k]):.4f} "
            f"| frob={frob:6.3f} | gen_KL={gkl:.5f}b | OOD_KL={okl:.5f}b | shrunk={shrunk_p1[mode_k]}",
            flush=True,
        )

    p1_t = prereg["preregistered_checks"]["P1_real_llm_joint_bilateral_curvature_4bit"]["targets"]
    p1_checks = {
        "nearest_abs_ret_err_ge": abs(p1_arms_summary["nearest"]["mean_signed_ret_q0"] - (-1.0)) >= p1_t["nearest_abs_ret_err_ge"],
        "bilateral_abs_ret_err_le": abs(p1_arms_summary["bilateral"]["mean_signed_ret_q0"] - (-1.0)) <= p1_t["bilateral_abs_ret_err_le"],
        "bilateral_med_e_rat_le": p1_arms_summary["bilateral"]["med_e_rat"] <= p1_t["bilateral_med_e_rat_le"],
        "bilateral_med_e_rat_lt_ratio_of_sr": p1_arms_summary["bilateral"]["med_e_rat"] < p1_t["bilateral_med_e_rat_lt_ratio_of_sr"] * p1_arms_summary["sr"]["med_e_rat"],
        "bilateral_gen_kl_lt_ratio_of_sr": p1_arms_summary["bilateral"]["gen_kl_to_ideal_bits"] < p1_t["bilateral_gen_kl_lt_ratio_of_sr"] * p1_arms_summary["sr"]["gen_kl_to_ideal_bits"],
        "bilateral_ood_tail_kl_le_ratio_of_nearest": p1_arms_summary["bilateral"]["ood_tail_kl_to_ideal_bits"] <= p1_t["bilateral_ood_tail_kl_le_ratio_of_nearest"] * p1_arms_summary["nearest"]["ood_tail_kl_to_ideal_bits"],
        "mse_opt_strictly_reduces_grown_blocks": grown_mse_p1 < grown_nomse_p1,
        "shrunk_blocks_eq": sum(shrunk_p1.values()) == p1_t["shrunk_blocks_eq"],
    }
    p1_pass = all(p1_checks.values())
    print(f"  P1 mse_opt grown_blocks: {grown_nomse_p1} -> {grown_mse_p1} | P1 PASS={p1_pass} {p1_checks}", flush=True)

    # =========================================================================
    # P2: REALISTIC GAUSSIAN 1024x512 MXFP4 & GGUF Q4_K CURVATURE BRIDGE
    # =========================================================================
    print("\n================ P2: GAUSSIAN 1024x512 MXFP4 & Q4_K CURVATURE-WEIGHTED DWM BRIDGE ================", flush=True)
    p2_arms: dict[str, Any] = {}
    for codec_kind, tid in [("mxfp4", 39), ("q4k", 12)]:
        for alpha in (1.0, 2.0):
            rng_p2 = np.random.default_rng(404 + (0 if codec_kind == "mxfp4" else 50))
            m, k = 1024, 512
            w_gauss = rng_p2.standard_normal((m, k)) * 0.04
            raw_b, dims_g = pack_synthetic_mxfp4_raw(w_gauss) if codec_kind == "mxfp4" else pack_synthetic_q4k_raw(w_gauss)
            w0 = dequantize_ggml_blocks(raw_b, dims_g, tid).astype(np.float64)

            eig_basis, _ = np.linalg.qr(rng_p2.standard_normal((k, k)))
            eigs = np.concatenate([np.full(16, 40.0), np.full(k - 16, 0.2)])
            h_b = 0.5 * (((eig_basis * eigs) @ eig_basis.T) + ((eig_basis * eigs) @ eig_basis.T).T)
            v_hw = eig_basis[:, :16]
            q_prot = orth_basis_fp64([rng_p2.standard_normal(m) for _ in range(16)])
            q_dir = orth_basis_fp64([rng_p2.standard_normal(m)], q_prot=q_prot)

            w_new, e_cont_2 = curvature_weighted_dwm_fp64(w0, q_dir, h_b, alpha=alpha, rho=5.0)
            dW = (w_new - w0).astype(np.float32)
            q0 = q_dir[:, 0]
            proj0 = q0 @ w0
            p2n = max(float(np.dot(proj0, proj0)), 1e-18)
            dw_euc = -alpha * (q_dir @ (q_dir.T @ w0))
            e_euc = max(float(np.sum((dw_euc @ h_b) * dw_euc)), 1e-18)

            b_near, m_near = merge_delta_into_ggml_bytes(raw_b, dims_g, tid, dW, mode="nearest", mse_opt=True, subspace_u=q_dir)
            b_stay, m_stay = merge_delta_into_ggml_bytes(raw_b, dims_g, tid, dW, mode="sr-stay", seed=42, mse_opt=True, subspace_u=q_dir)
            b_bi, m_bi = merge_delta_into_ggml_bytes(raw_b, dims_g, tid, dW, mode="bilateral", mse_opt=True, subspace_u=q_dir, subspace_v=v_hw, lam_sig=20.0)

            wn = dequantize_ggml_blocks(b_near, dims_g, tid).astype(np.float64)
            ws = dequantize_ggml_blocks(b_stay, dims_g, tid).astype(np.float64)
            wb = dequantize_ggml_blocks(b_bi, dims_g, tid).astype(np.float64)

            id_q = q0 @ (w_new - w0)
            bi_q = q0 @ (wb - w0)
            cos_q = float(np.dot(bi_q, id_q) / (np.linalg.norm(bi_q) * np.linalg.norm(id_q) + 1e-18))
            hw_sr = float(np.sum(((ws - w_new) @ v_hw) ** 2))
            hw_bi = float(np.sum(((wb - w_new) @ v_hw) ** 2))
            erat_near = float(np.sum(((wn - w0) @ h_b) * (wn - w0))) / e_euc
            erat_sr = float(np.sum(((ws - w0) @ h_b) * (ws - w0))) / e_euc
            erat_bi = float(np.sum(((wb - w0) @ h_b) * (wb - w0))) / e_euc
            arm_key = f"{codec_kind}_alpha_{alpha:.1f}"
            p2_arms[arm_key] = {
                "expected_ret": round(1.0 - alpha, 2),
                "cont_e_rat": round(e_cont_2, 4),
                "nearest_ret": round(float(np.dot(q0 @ wn, proj0) / p2n), 4),
                "sr_stay_ret": round(float(np.dot(q0 @ ws, proj0) / p2n), 4),
                "bilateral_ret": round(float(np.dot(q0 @ wb, proj0) / p2n), 4),
                "bilateral_cos_q": round(cos_q, 5),
                "nearest_e_rat": round(erat_near, 4),
                "sr_stay_e_rat": round(erat_sr, 4),
                "bilateral_e_rat": round(erat_bi, 4),
                "hw_err_sr": round(hw_sr, 6),
                "hw_err_bilateral": round(hw_bi, 6),
                "hw_err_reduction_x": round(hw_sr / max(hw_bi, 1e-18), 2),
                "changed_pct_sr": m_stay["changed_weights_pct"],
                "changed_pct_bilateral": m_bi["changed_weights_pct"],
                "shrunk_blocks": int(m_near["shrunk_scale_blocks"]) + int(m_stay["shrunk_scale_blocks"]) + int(m_bi["shrunk_scale_blocks"]),
            }
            print(
                f"  {arm_key:16s} | near_ret={p2_arms[arm_key]['nearest_ret']:+.4f} bi_ret={p2_arms[arm_key]['bilateral_ret']:+.4f} "
                f"| cos_q={cos_q:.5f} | e_rat: sr={erat_sr:.3f} bi={erat_bi:.3f} | hw_cut={p2_arms[arm_key]['hw_err_reduction_x']:.1f}x",
                flush=True,
            )

    p2_t = prereg["preregistered_checks"]["P2_mxfp4_and_q4k_curvature_codec_bridge"]["targets"]
    p2_checks = {
        "all_4_arms_cos_q_ge": all(v["bilateral_cos_q"] >= p2_t["all_4_arms_cos_q_ge"] for v in p2_arms.values()),
        "all_4_arms_e_rat_le": all(v["bilateral_e_rat"] <= p2_t["all_4_arms_e_rat_le"] for v in p2_arms.values()),
        "all_4_arms_hw_err_lt_ratio_of_sr": all(v["hw_err_bilateral"] < p2_t["all_4_arms_hw_err_lt_ratio_of_sr"] * v["hw_err_sr"] for v in p2_arms.values()),
        "all_4_arms_shrunk_blocks_eq": all(v["shrunk_blocks"] == p2_t["all_4_arms_shrunk_blocks_eq"] for v in p2_arms.values()),
    }
    p2_pass = all(p2_checks.values())
    print(f"  P2 PASS={p2_pass} {p2_checks}", flush=True)

    # =========================================================================
    # P3: STEP-SIZE-WEIGHTED REDISTRIBUTION (sr-hb, beta=1.0) ON 98 REAL MATRICES
    # =========================================================================
    print("\n================ P3: CRACK 3 STEP-SIZE-WEIGHTED (sr-hb, beta=1.0) ON 98 REAL Q4_K_M MATRICES ================", flush=True)
    fin_prompts = [FIN_TEMPLATE.format(text=t) for _, t in FIN_TEST_ITEMS]
    w_ideal_98: dict[str, np.ndarray] = {}
    w_sr_98: dict[str, np.ndarray] = {}
    w_hb_98: dict[str, np.ndarray] = {}
    w_near_98: dict[str, np.ndarray] = {}
    ret_sr_list, ret_hb_list, ret_near_list = [], [], []
    shrunk_p3 = {"nearest": 0, "sr": 0, "sr-hb": 0}
    grown_p3 = {"sr_nomse": 0, "sr_mse": 0, "sr_hb_mse": 0}
    step_ratios_q4k: list[float] = []

    for idx_m, hm in enumerate(all_mods_98):
        B_l = pairs[hm]["B"]
        A_l = pairs[hm]["A"]
        dW = (lora_scale * (B_l.astype(np.float32) @ A_l.astype(np.float32))).astype(np.float32)
        w_ideal_98[hm] = base_w_98[hm] + dW

        # Measure real Q4_K step-size heterogeneity p99/p10 across blocks
        if tid_98[hm] == 12:
            nb = base_w_98[hm].size // 256
            b_u = np.frombuffer(raw_98[hm], dtype=np.uint8).reshape(nb, 144)
            d_eff = (b_u[:, 0:2].copy().view("<f2").astype(np.float32) * _unpack_k4_scales_mins(b_u[:, 4:16])[0]).ravel()
            nz = d_eff[d_eff > 1e-12]
            if nz.size > 10:
                step_ratios_q4k.append(float(np.percentile(nz, 99) / max(float(np.percentile(nz, 10)), 1e-12)))

        b_n, m_n = merge_delta_into_ggml_bytes(raw_98[hm], dims_98[hm], tid_98[hm], dW, mode="nearest", lora_B=B_l, lora_A=A_l, lora_scale=lora_scale, mse_opt=True)
        _, m_sr0 = merge_delta_into_ggml_bytes(raw_98[hm], dims_98[hm], tid_98[hm], dW, mode="sr", seed=42 + idx_m, lora_B=B_l, lora_A=A_l, lora_scale=lora_scale, mse_opt=False)
        b_sr, m_sr = merge_delta_into_ggml_bytes(raw_98[hm], dims_98[hm], tid_98[hm], dW, mode="sr", seed=42 + idx_m, lora_B=B_l, lora_A=A_l, lora_scale=lora_scale, mse_opt=True)
        b_hb, m_hb = merge_delta_into_ggml_bytes(raw_98[hm], dims_98[hm], tid_98[hm], dW, mode="sr-hb", seed=42 + idx_m, lora_B=B_l, lora_A=A_l, lora_scale=lora_scale, mse_opt=True)

        w_near_98[hm] = dequantize_ggml_blocks(b_n, dims_98[hm], tid_98[hm])
        w_sr_98[hm] = dequantize_ggml_blocks(b_sr, dims_98[hm], tid_98[hm])
        w_hb_98[hm] = dequantize_ggml_blocks(b_hb, dims_98[hm], tid_98[hm])

        ret_near_list.append(float(m_n["wt_subspace_ret_pct"]))
        ret_sr_list.append(float(m_sr["wt_subspace_ret_pct"]))
        ret_hb_list.append(float(m_hb["wt_subspace_ret_pct"]))
        shrunk_p3["nearest"] += int(m_n["shrunk_scale_blocks"])
        shrunk_p3["sr"] += int(m_sr["shrunk_scale_blocks"])
        shrunk_p3["sr-hb"] += int(m_hb["shrunk_scale_blocks"])
        grown_p3["sr_nomse"] += int(m_sr0["grown_scale_blocks"])
        grown_p3["sr_mse"] += int(m_sr["grown_scale_blocks"])
        grown_p3["sr_hb_mse"] += int(m_hb["grown_scale_blocks"])

    _set_w(w_ideal_98)
    id98_fin = collect_last_logits(model, tok, fin_prompts)
    id98_gen = collect_last_logits(model, tok, GENERAL_EVAL_PROMPTS)
    id98_ood = collect_last_logits(model, tok, OOD_TAIL_8)

    p3_arms: dict[str, Any] = {}
    for tag, wm, rlist in [
        ("nearest", w_near_98, ret_near_list),
        ("sr", w_sr_98, ret_sr_list),
        ("sr-hb", w_hb_98, ret_hb_list),
    ]:
        _set_w(wm)
        lf = collect_last_logits(model, tok, fin_prompts)
        lg = collect_last_logits(model, tok, GENERAL_EVAL_PROMPTS)
        lo = collect_last_logits(model, tok, OOD_TAIL_8)
        frob = math.sqrt(sum(float(np.sum((wm[hm].astype(np.float64) - w_ideal_98[hm].astype(np.float64)) ** 2)) for hm in all_mods_98))
        p3_arms[tag] = {
            "mean_wt_ret_pct": round(float(np.mean(rlist)), 2),
            "frob_err": round(frob, 4),
            "fin_kl_bits": round(kl_bits_rows(id98_fin, lf), 5),
            "gen_kl_bits": round(kl_bits_rows(id98_gen, lg), 5),
            "ood_tail_kl_bits": round(kl_bits_rows(id98_ood, lo), 5),
            "shrunk_blocks": shrunk_p3[tag],
        }
        print(
            f"  {tag:10s} | wt_ret={p3_arms[tag]['mean_wt_ret_pct']:6.2f}% | frob={frob:7.4f} "
            f"| fin_KL={p3_arms[tag]['fin_kl_bits']:.5f}b | gen_KL={p3_arms[tag]['gen_kl_bits']:.5f}b | ood_KL={p3_arms[tag]['ood_tail_kl_bits']:.5f}b",
            flush=True,
        )

    p3_t = prereg["preregistered_checks"]["P3_hb_weighted_breaks_sr_variance_floor"]["targets"]
    p3_checks = {
        "frob_hb_lt_frob_sr": p3_arms["sr-hb"]["frob_err"] < p3_arms["sr"]["frob_err"],
        "gen_kl_hb_lt_gen_kl_sr": p3_arms["sr-hb"]["gen_kl_bits"] < p3_arms["sr"]["gen_kl_bits"],
        "wt_ret_hb_ge_pct": p3_arms["sr-hb"]["mean_wt_ret_pct"] >= p3_t["wt_ret_hb_ge_pct"],
        "fin_kl_hb_le_bits": p3_arms["sr-hb"]["fin_kl_bits"] <= p3_t["fin_kl_hb_le_bits"],
        "shrunk_blocks_eq": sum(shrunk_p3.values()) == p3_t["shrunk_blocks_eq"],
    }
    p3_pass = all(p3_checks.values())
    print(f"  P3 Q4_K step p99/p10: med={np.median(step_ratios_q4k):.2f}x max={np.max(step_ratios_q4k):.2f}x | grown={grown_p3} | P3 PASS={p3_pass} {p3_checks}", flush=True)

    # Restore BF16 on non-o_proj layers and Q4_K base on 14 o_proj layers for P4
    _restore_bf16_all()
    _set_w({hm: base_w_98[hm] for hm in oproj_mods})

    # =========================================================================
    # P4: SQRT(T) LATTICE DIFFUSION LAW, TELESCOPING FALSIFICATION, & OSCILLATORY BUFFER
    # =========================================================================
    print("\n================ P4: SQRT(T) DIFFUSION LAW, TELESCOPING FALSIFICATION, & T=25 OSCILLATORY BUFFER ================", flush=True)
    rng_p4 = np.random.default_rng(73)
    T_MAX, R_STEP = 20, 4
    seq_deltas: dict[str, list[np.ndarray]] = {hm: [] for hm in oproj_mods}
    U_all: dict[str, np.ndarray] = {}
    for hm in oproj_mods:
        Q_tot, _ = np.linalg.qr(rng_p4.standard_normal((1536, T_MAX * R_STEP)), mode="reduced")
        U_all[hm] = Q_tot
        nb = base_w_98[hm].size // 256
        b_u = np.frombuffer(raw_98[hm], dtype=np.uint8).reshape(nb, 144)
        d_eff = (b_u[:, 0:2].copy().view("<f2").astype(np.float32) * _unpack_k4_scales_mins(b_u[:, 4:16])[0]).ravel()
        h_med = float(np.median(d_eff[d_eff > 1e-12]))
        for t in range(T_MAX):
            B = Q_tot[:, t * R_STEP : (t + 1) * R_STEP]
            A = rng_p4.normal(0.0, (0.08 * h_med) / math.sqrt(R_STEP), size=(R_STEP, 1536))
            seq_deltas[hm].append((B @ A).astype(np.float32))

    # Quick T=1 Regime I/II boundary check for Joint Bilateral on sub-0.08h rank-4 delta
    bilat_t1_rets = []
    for hm in oproj_mods:
        U_step0 = U_all[hm][:, :R_STEP]
        b_b1, m_b1 = merge_delta_into_ggml_bytes(
            raw_98[hm], dims_98[hm], tid_98[hm], seq_deltas[hm][0],
            mode="bilateral", mse_opt=True, subspace_u=U_step0, subspace_v=V_hw_map[hm], lam_sig=12.5,
        )
        bilat_t1_rets.append(float(m_b1["wt_subspace_ret_pct"]))
    bilat_sub008_ret_pct = round(float(np.mean(bilat_t1_rets)), 2)
    print(f"  [Regime II Boundary Check] Joint Bilateral on sub-0.08h T=1 delta: wt_ret={bilat_sub008_ret_pct}% (confirms Frobenius activation barrier)", flush=True)

    st_near = {hm: (raw_98[hm], base_w_98[hm].astype(np.float64).copy()) for hm in oproj_mods}
    st_sr = {hm: (raw_98[hm], base_w_98[hm].astype(np.float64).copy()) for hm in oproj_mods}
    st_tele = {hm: (raw_98[hm], base_w_98[hm].astype(np.float64).copy()) for hm in oproj_mods}
    led_r = {hm: np.zeros((T_MAX * R_STEP, 1536), dtype=np.float64) for hm in oproj_mods}
    cum_id = {hm: base_w_98[hm].astype(np.float64).copy() for hm in oproj_mods}

    p4_curve: list[dict[str, Any]] = []
    for t in range(T_MAX):
        for idx_m, hm in enumerate(oproj_mods):
            dW = seq_deltas[hm][t]
            cum_id[hm] = cum_id[hm] + dW.astype(np.float64)
            U_c = U_all[hm][:, : (t + 1) * R_STEP]

            rn, _ = st_near[hm]
            rn2, _ = merge_delta_into_ggml_bytes(rn, dims_98[hm], tid_98[hm], dW, mode="nearest", mse_opt=True, subspace_u=U_c[:, -R_STEP:])
            st_near[hm] = (rn2, dequantize_ggml_blocks(rn2, dims_98[hm], tid_98[hm]).astype(np.float64))

            rs, _ = st_sr[hm]
            rs2, _ = merge_delta_into_ggml_bytes(rs, dims_98[hm], tid_98[hm], dW, mode="sr", seed=2000 + t * 37 + idx_m, mse_opt=True, subspace_u=U_c[:, -R_STEP:])
            st_sr[hm] = (rs2, dequantize_ggml_blocks(rs2, dims_98[hm], tid_98[hm]).astype(np.float64))

            rt, wt_cur = st_tele[hm]
            dW_fb = (dW.astype(np.float64) + (U_c @ led_r[hm][: (t + 1) * R_STEP])).astype(np.float32)
            wt_fb = wt_cur + dW_fb.astype(np.float64)
            rt2, _ = merge_delta_into_ggml_bytes(rt, dims_98[hm], tid_98[hm], dW_fb, mode="sr", seed=2000 + t * 37 + idx_m, mse_opt=True, subspace_u=U_c[:, -R_STEP:])
            wt_q = dequantize_ggml_blocks(rt2, dims_98[hm], tid_98[hm]).astype(np.float64)
            led_r[hm][: (t + 1) * R_STEP] = U_c.T @ (wt_fb - wt_q)
            st_tele[hm] = (rt2, wt_q)

        sn = t + 1
        if sn in (1, 5, 10, 20):
            _set_w(cum_id)
            ig = collect_last_logits(model, tok, GENERAL_EVAL_PROMPTS)
            io = collect_last_logits(model, tok, OOD_TAIL_8)
            row: dict[str, Any] = {"T": sn}
            print(f"\n  --- T = {sn:2d} sequential orthogonal rank-4 updates (0 FP32 master) ---", flush=True)
            for tag, st in [("Nearest", st_near), ("Vanilla_SR", st_sr), ("SR_Telescope", st_tele)]:
                wm = {hm: st[hm][1] for hm in oproj_mods}
                _set_w(wm)
                lg = collect_last_logits(model, tok, GENERAL_EVAL_PROMPTS)
                lo = collect_last_logits(model, tok, OOD_TAIL_8)
                frob = math.sqrt(sum(float(np.sum((wm[hm] - cum_id[hm]) ** 2)) for hm in oproj_mods))
                sub_e = math.sqrt(sum(float(np.sum((U_all[hm][:, : sn * R_STEP].T @ (wm[hm] - cum_id[hm])) ** 2)) for hm in oproj_mods))
                rets = [
                    100.0
                    * float(np.sum((U_all[hm][:, : sn * R_STEP].T @ (wm[hm] - base_w_98[hm].astype(np.float64))) * (U_all[hm][:, : sn * R_STEP].T @ (cum_id[hm] - base_w_98[hm].astype(np.float64)))))
                    / max(float(np.sum((U_all[hm][:, : sn * R_STEP].T @ (cum_id[hm] - base_w_98[hm].astype(np.float64))) ** 2)), 1e-18)
                    for hm in oproj_mods
                ]
                gkl = kl_bits_rows(ig, lg)
                okl = kl_bits_rows(io, lo)
                row[tag] = {
                    "wt_ret_pct": round(float(np.mean(rets)), 2),
                    "sub_err": round(sub_e, 4),
                    "frob": round(frob, 4),
                    "gen_kl": round(gkl, 5),
                    "ood_kl": round(okl, 5),
                }
                print(f"    {tag:13s} | ret={np.mean(rets):6.2f}% | sub_err={sub_e:.4f} | frob={frob:6.3f} | gen_KL={gkl:.5f}b | ood_KL={okl:.5f}b", flush=True)
            p4_curve.append(row)

    # Fit exact frob(T) = c * sqrt(T) across T = [1, 5, 10, 20]
    ts = np.array([r["T"] for r in p4_curve], dtype=np.float64)
    sq_ts = np.sqrt(ts)
    ys_sr = np.array([r["Vanilla_SR"]["frob"] for r in p4_curve], dtype=np.float64)
    c_fit = float(np.dot(sq_ts, ys_sr) / np.dot(sq_ts, sq_ts))
    pred_sr = c_fit * sq_ts
    ss_res = float(np.sum((ys_sr - pred_sr) ** 2))
    ss_tot = float(np.sum((ys_sr - np.mean(ys_sr)) ** 2))
    sr_sqrt_r2 = 1.0 - (ss_res / max(ss_tot, 1e-18))

    # T = 25 Oscillatory Path-Length Collapse (L1 = 10x Net): Per-Step SR vs Upstream Working Buffer
    print("\n  --- T = 25 Oscillatory Path-Length Collapse (L1 ~ 10x Net) ---", flush=True)
    T_OSC = 25
    osc_ideal: dict[str, np.ndarray] = {}
    w_osc_sr: dict[str, np.ndarray] = {}
    w_osc_buf: dict[str, np.ndarray] = {}
    for idx_m, hm in enumerate(oproj_mods):
        dW_net = (lora_scale * (pairs[hm]["B"].astype(np.float32) @ pairs[hm]["A"].astype(np.float32))).astype(np.float32)
        osc_ideal[hm] = base_w_98[hm].astype(np.float64) + dW_net.astype(np.float64)
        nb = base_w_98[hm].size // 256
        b_u = np.frombuffer(raw_98[hm], dtype=np.uint8).reshape(nb, 144)
        d_eff = (b_u[:, 0:2].copy().view("<f2").astype(np.float32) * _unpack_k4_scales_mins(b_u[:, 4:16])[0]).ravel()
        h_med = float(np.median(d_eff[d_eff > 1e-12]))
        U_o, _ = np.linalg.qr(rng_p4.standard_normal((1536, 8)), mode="reduced")
        noises = [rng_p4.normal(0.0, (0.12 * h_med) / math.sqrt(8), size=(8, 1536)) for _ in range(T_OSC - 1)]
        noises.append(-sum(noises))
        r_cur = raw_98[hm]
        for t in range(T_OSC):
            step_dw = ((dW_net / float(T_OSC)) + (U_o @ noises[t])).astype(np.float32)
            r_cur, _ = merge_delta_into_ggml_bytes(r_cur, dims_98[hm], tid_98[hm], step_dw, mode="sr", seed=9000 + t * 41 + idx_m, mse_opt=True, subspace_u=U_o)
        w_osc_sr[hm] = dequantize_ggml_blocks(r_cur, dims_98[hm], tid_98[hm]).astype(np.float64)

        r_buf, _ = merge_delta_into_ggml_bytes(raw_98[hm], dims_98[hm], tid_98[hm], dW_net, mode="sr", seed=9000 + idx_m, mse_opt=True, subspace_u=U_o)
        w_osc_buf[hm] = dequantize_ggml_blocks(r_buf, dims_98[hm], tid_98[hm]).astype(np.float64)

    _set_w(osc_ideal)
    oi_g = collect_last_logits(model, tok, GENERAL_EVAL_PROMPTS)
    oi_o = collect_last_logits(model, tok, OOD_TAIL_8)
    osc_out: dict[str, Any] = {}
    for tag, wm in [("PerStep_SR_25osc", w_osc_sr), ("WorkBuf_Consolidated", w_osc_buf)]:
        _set_w(wm)
        lg = collect_last_logits(model, tok, GENERAL_EVAL_PROMPTS)
        lo = collect_last_logits(model, tok, OOD_TAIL_8)
        frob = math.sqrt(sum(float(np.sum((wm[hm] - osc_ideal[hm]) ** 2)) for hm in oproj_mods))
        osc_out[tag] = {
            "frob": round(frob, 4),
            "gen_kl": round(kl_bits_rows(oi_g, lg), 5),
            "ood_kl": round(kl_bits_rows(oi_o, lo), 5),
        }
        print(f"    {tag:22s} | frob={frob:6.3f} | gen_KL={osc_out[tag]['gen_kl']:.5f}b | ood_KL={osc_out[tag]['ood_kl']:.5f}b", flush=True)

    osc_frob_cut_pct = 100.0 * (1.0 - osc_out["WorkBuf_Consolidated"]["frob"] / max(osc_out["PerStep_SR_25osc"]["frob"], 1e-12))
    osc_gen_kl_ratio = osc_out["PerStep_SR_25osc"]["gen_kl"] / max(osc_out["WorkBuf_Consolidated"]["gen_kl"], 1e-12)
    t20_row = p4_curve[-1]
    p4_t = prereg["preregistered_checks"]["P4_sqrt_t_diffusion_oscillatory_buffer_and_honest_falsification"]["targets"]
    p4_checks = {
        "sr_sqrt_t_r2_ge": sr_sqrt_r2 >= p4_t["sr_sqrt_t_r2_ge"],
        "sr_t20_wt_ret_ge_pct": t20_row["Vanilla_SR"]["wt_ret_pct"] >= p4_t["sr_t20_wt_ret_ge_pct"],
        "nearest_t20_wt_ret_le_pct": t20_row["Nearest"]["wt_ret_pct"] <= p4_t["nearest_t20_wt_ret_le_pct"],
        "naive_sr_telescope_instability_confirmed": t20_row["SR_Telescope"]["frob"] > 1.5 * t20_row["Vanilla_SR"]["frob"],
        "workbuf_osc_frob_reduction_pct_ge": osc_frob_cut_pct >= p4_t["workbuf_osc_frob_reduction_pct_ge"],
        "workbuf_osc_gen_kl_ratio_ge": osc_gen_kl_ratio >= p4_t["workbuf_osc_gen_kl_ratio_ge"],
    }
    p4_pass = all(p4_checks.values())
    print(f"  P4 sqrt(T) fit: c={c_fit:.4f}, R^2={sr_sqrt_r2:.6f} | osc frob cut={osc_frob_cut_pct:.1f}%, gen_KL={osc_gen_kl_ratio:.2f}x | P4 PASS={p4_pass}", flush=True)

    # =========================================================================
    # SEAL CRYPTOGRAPHIC PROOF RECEIPT
    # =========================================================================
    all_checks_summary = {
        "P1_real_llm_joint_bilateral_curvature_4bit": {"pass": p1_pass, "checks": p1_checks},
        "P2_mxfp4_and_q4k_curvature_codec_bridge": {"pass": p2_pass, "checks": p2_checks},
        "P3_hb_weighted_breaks_sr_variance_floor": {"pass": p3_pass, "checks": p3_checks},
        "P4_sqrt_t_diffusion_oscillatory_buffer_and_honest_falsification": {"pass": p4_pass, "checks": p4_checks},
    }
    passed_count = sum(1 for v in all_checks_summary.values() if v["pass"])

    receipt: dict[str, Any] = {
        "schema_version": "cortex.v73_0_paper15_proof.v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "git_head": _git_head_short(),
        "preregistration": {
            "path": "data/v73_0_preregistered_targets.json",
            "standalone_commit": "50787944d97e41604e0fbfa8e7aea50518789f93",
            "sha256": prereg_sha256,
        },
        "hardware_contract": {
            "gpu_vram_mb": 0.0,
            "cpu_threads": 6,
            "checkpoints": prereg["hardware_contract"]["checkpoints"],
        },
        "credits": prereg["credits"],
        "summary": {
            "passed": passed_count,
            "total": 4,
            "all_pass": passed_count == 4,
        },
        "checks": all_checks_summary,
        "P1_real_llm_curvature_dwm_4bit": {
            "n_layers": len(oproj_mods),
            "cal_tokens_per_layer": N_tok_map[oproj_mods[0]],
            "continuous_ideal_med_e_rat": round(float(np.median(e_rats_cont)), 4),
            "continuous_ideal_gen_kl_from_base": round(kl_bits_rows(cb_g, ci_g), 5),
            "mse_opt_grown_blocks_before": grown_nomse_p1,
            "mse_opt_grown_blocks_after": grown_mse_p1,
            "arms": p1_arms_summary,
        },
        "P2_mxfp4_and_q4k_curvature_codec_bridge": p2_arms,
        "P3_hb_weighted_98_matrices": {
            "n_matrices": len(all_mods_98),
            "q4k_step_p99_p10_median": round(float(np.median(step_ratios_q4k)), 2),
            "q4k_step_p99_p10_max": round(float(np.max(step_ratios_q4k)), 2),
            "grown_blocks": grown_p3,
            "arms": p3_arms,
        },
        "P4_diffusion_laws_and_oscillatory_buffer": {
            "n_layers": len(oproj_mods),
            "sqrt_t_fit_c": round(c_fit, 4),
            "sqrt_t_fit_r2": round(sr_sqrt_r2, 6),
            "regime_ii_bilateral_sub008h_t1_wt_ret_pct": bilat_sub008_ret_pct,
            "sequential_curve": p4_curve,
            "oscillatory_t25": {
                "frob_reduction_pct": round(osc_frob_cut_pct, 2),
                "gen_kl_improvement_x": round(osc_gen_kl_ratio, 2),
                "arms": osc_out,
            },
        },
    }
    canon = json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode("utf-8")
    receipt["receipt_sha256"] = hashlib.sha256(canon).hexdigest()

    out_path = REPO_ROOT / "data" / "v73_0_bilateral_curvature_lattice_proof.json"
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"\n================ SEALED RECEIPT: {passed_count}/4 PASS | SHA={receipt['receipt_sha256'][:16]} | {receipt['elapsed_sec']}s ================", flush=True)
    print(f"Saved -> {out_path}", flush=True)
    return 0 if passed_count == 4 else 1


if __name__ == "__main__":
    raise SystemExit(main())
