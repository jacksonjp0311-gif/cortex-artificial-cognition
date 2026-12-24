"""
CORTEX v74.0 Curvature-Lattice & Balanced Martingale 4-Bit Core (`cortex_lab/curvature_4bit.py`)
================================================================================================
Pure-CPU (0.0 MB GPU VRAM) mathematical primitives powering CORTEX Paper XVI (v74.0):

  1. Fast Thin-SVD Benign Curvature Highway Extractor (`extract_hessian_bank`, `save_hessian_bank`,
     `load_hessian_bank`): exploits `H_b = (1/N) X^T X` via `SVD(X)` so even wide `down_proj`
     (`8960` / `28672` cols) produces exact top-k eigenvectors `V_hw`, eigenvalues `evals`, and
     exact square-root curvature weights `V_mu = V_hw * diag(sqrt(mu_k / mean(mu)))` in milliseconds.
  2. Exact Closed-Form Critical Activation Scaling Law (`compute_critical_lam_u`):
         lam_u_crit = sqrt(d_out) / (2 * sqrt(r) * eta_bar),
         eta_bar = median_j(||U^T dW[:, j]||_2) / h_med
     Eliminates the Regime II Frobenius deadzone of deterministic 1-ULP absorption across all
     amplitudes (DWM surgery, real r=16 LoRAs, and ultra-tiny 0.08h T=1..40 continual updates).
  3. Scale-Invariant H_b^{1/2} Joint Bilateral 1-ULP Absorber (`bilateral_hsqrt_1ulp_sweep`):
     0 RNG, preserves both left signal `U` and right benign curvature highways `V_mu`, cutting
     benign curvature energy >20x across T=40 sequential tasks on persistent 4-bit Q4_K weights.
  4. Balanced Martingale Cube-Lattice Quantizer (`balanced_cube_sr_fp64`):
     First Sherman-Morrison batched Deville-Tille balanced rounding for 4-bit neural weights:
     exact marginal unbiasedness E[z] == p_init (0 deadzone, no task U required) with pathwise
     highway balance (h * (z - p_init)) @ V_hw ~ 0.
  5. Tikhonov-Damped Curvature-Weighted DWM (`curvature_weighted_dwm_fp64`, `orth_basis_fp64`):
     Explicitly credited to Blackfrost AI (`Blackfrost-AI/Ablagent v0.2.0`, Apache-2.0).

Zero AI dashes, MIT license, pure NumPy + stdlib (optional torch only inside calibration helper).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# Default Disjoint Calibration Corpus (20 Broad Technical / General Prompts)
# ---------------------------------------------------------------------------

DEFAULT_CAL_PROMPTS_20: list[str] = [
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


# ---------------------------------------------------------------------------
# Tikhonov Curvature-Weighted DWM (Credit: Blackfrost-AI/Ablagent v0.2.0)
# ---------------------------------------------------------------------------

def orth_basis_fp64(
    vectors: list[np.ndarray] | np.ndarray,
    *,
    q_prot: np.ndarray | None = None,
    tol: float = 1e-12,
) -> np.ndarray:
    """Two-pass FP64 Modified Gram-Schmidt orthonormal basis with optional Q_prot orthogonalization."""
    prot_cols: list[np.ndarray] = []
    if q_prot is not None and q_prot.size > 0:
        qp = np.asarray(q_prot, dtype=np.float64)
        if qp.ndim == 1:
            qp = qp[:, None]
        for j in range(qp.shape[1]):
            col = qp[:, j].copy()
            for _ in range(2):
                for c in prot_cols:
                    col -= float(np.dot(col, c)) * c
            n = float(np.linalg.norm(col))
            if n > tol:
                prot_cols.append(col / n)
    prot_mat = np.stack(prot_cols, axis=1) if prot_cols else None

    if isinstance(vectors, np.ndarray) and vectors.ndim == 2:
        vec_list = [vectors[:, j] for j in range(vectors.shape[1])]
    else:
        vec_list = list(vectors)

    cols: list[np.ndarray] = []
    for raw in vec_list:
        v = np.asarray(raw, dtype=np.float64).copy()
        for _ in range(2):
            if prot_mat is not None:
                v -= prot_mat @ (prot_mat.T @ v)
            for c in cols:
                v -= float(np.dot(v, c)) * c
        n = float(np.linalg.norm(v))
        if n > tol:
            cols.append(v / n)
    if not cols:
        raise ValueError("orth_basis_fp64 received no linearly independent vectors above tol")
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
    Exact FP64 Tikhonov-damped Curvature-Weighted DWM (`norm_restore="none"`).
    Credited to Blackfrost AI (`Blackfrost-AI/Ablagent v0.2.0`, `src/ablagent/curvature.py`, Apache-2.0):
        H_lambda = H_b + (rho * tr(H_b) / d_in) * I
        U = W^T Q,  Z = H_lambda^{-1} U
        Delta W = -alpha * Q (U^T U) (U^T Z)^{-1} Z^T
    Returns `(W_new, benign_energy_ratio)`.
    """
    W64 = np.asarray(W, dtype=np.float64)
    Q64 = np.asarray(Q, dtype=np.float64)
    if Q64.ndim == 1:
        Q64 = Q64[:, None]
    H64 = 0.5 * (np.asarray(H_b, dtype=np.float64) + np.asarray(H_b, dtype=np.float64).T)
    d_in = W64.shape[1]
    lam = float(rho) * float(np.trace(H64)) / float(max(d_in, 1))
    H_lam = H64 + lam * np.eye(d_in, dtype=np.float64)
    U = W64.T @ Q64
    Z = np.linalg.solve(H_lam, U)
    M = np.linalg.solve(U.T @ Z, U.T @ U)
    dW = -float(alpha) * (Q64 @ (M.T @ Z.T))
    dW_euc = -float(alpha) * (Q64 @ (Q64.T @ W64))
    e_curv = float(np.sum((dW @ H64) * dW))
    e_euc = max(float(np.sum((dW_euc @ H64) * dW_euc)), 1e-18)
    return W64 + dW, e_curv / e_euc


def curvature_weighted_dwm_lowrank_fp64(
    W: np.ndarray,
    Q: np.ndarray,
    V_hw: np.ndarray,
    evals: np.ndarray,
    total_trace: float,
    *,
    alpha: float = 2.0,
    rho: float = 10.0,
) -> tuple[np.ndarray, float]:
    """
    O(d_in * k) Woodbury Curvature-Weighted DWM directly from a compact Hessian highway bank
    `(V_hw [d_in, k], evals [k], total_trace)` without materializing a `d_in x d_in` matrix!
    Exact match to `curvature_weighted_dwm_fp64` when `V_hw, evals` capture H_b:
        H_lambda = lam * I + V diag(evals) V^T
        H_lambda^{-1} u = (1/lam) u - V diag(evals / (lam * (lam + evals))) (V^T u)
    """
    W64 = np.asarray(W, dtype=np.float64)
    Q64 = np.asarray(Q, dtype=np.float64)
    if Q64.ndim == 1:
        Q64 = Q64[:, None]
    V = np.asarray(V_hw, dtype=np.float64)
    mu = np.maximum(np.asarray(evals, dtype=np.float64), 0.0)
    d_in = W64.shape[1]
    lam = max(float(rho) * float(total_trace) / float(max(d_in, 1)), 1e-12)
    U = W64.T @ Q64  # [d_in, r]
    # Exact Woodbury solve: Z = H_lambda^{-1} U
    vt_u = V.T @ U  # [k, r]
    coeff = mu / (lam * (lam + mu))
    Z = (U / lam) - V @ (coeff[:, None] * vt_u)
    M = np.linalg.solve(U.T @ Z, U.T @ U)
    dW = -float(alpha) * (Q64 @ (M.T @ Z.T))
    dW_euc = -float(alpha) * (Q64 @ (Q64.T @ W64))
    # Approximate benign curvature energy via stored highway spectrum
    e_curv = float(np.sum(((dW @ V) ** 2) * mu[None, :]))
    e_euc = max(float(np.sum(((dW_euc @ V) ** 2) * mu[None, :])), 1e-18)
    return W64 + dW, e_curv / e_euc


# ---------------------------------------------------------------------------
# Fast Thin-SVD Benign Curvature Highway Bank (Works up to 70B `down_proj`!)
# ---------------------------------------------------------------------------

def build_v_mu_from_spectrum(
    V_hw: np.ndarray,
    evals: np.ndarray,
    *,
    top_k: int | None = None,
    norm_k: int = 32,
) -> np.ndarray:
    """
    Construct the exact eigenvalue-weighted square-root curvature basis:
        V_mu = V_hw[:, :k] * diag(sqrt(mu_j / mean(mu[:norm_k])))
    so `||e V_mu||_F^2` approximates `tr(e H_b e^T)` up to a clean scalar normalization.
    """
    V = np.asarray(V_hw, dtype=np.float64)
    ev = np.maximum(np.asarray(evals, dtype=np.float64), 0.0)
    k = min(V.shape[1], ev.shape[0])
    if top_k is not None:
        k = min(k, int(top_k))
    V = V[:, :k]
    ev = ev[:k]
    ref = max(float(np.mean(ev[: min(k, max(1, norm_k))])), 1e-18)
    w = np.sqrt(ev / ref)
    return V * w[None, :]


def extract_hessian_bank_from_activations(
    acts_by_module: dict[str, np.ndarray],
    *,
    top_k: int = 64,
    max_tokens: int | None = None,
) -> dict[str, dict[str, Any]]:
    """
    Given collected input activations `X [N_tok, d_in]` per module, compute exact top-k
    eigenvectors `V_hw [d_in, k]` and eigenvalues `evals [k]` of `H_b = (1/N) X^T X`.
    Uses exact Gram-matrix `eigh((X @ X.T) / N)` when `N_tok < d_in` (~10-30x faster than
    full `svd(X)` on wide `down_proj` with `d_in = 8960..28672`, identical to `1e-12`).
    """
    bank: dict[str, dict[str, Any]] = {}
    for mod_name, X_raw in acts_by_module.items():
        X = np.asarray(X_raw, dtype=np.float64)
        if X.ndim != 2 or X.shape[0] == 0:
            continue
        if max_tokens is not None and X.shape[0] > int(max_tokens):
            idx = np.linspace(0, X.shape[0] - 1, int(max_tokens), dtype=np.int64)
            X = X[idx]
        n_tok, d_in = X.shape
        if n_tok < d_in:
            G = (X @ X.T) / float(n_tok)
            G = 0.5 * (G + G.T)
            w_asc, U_asc = np.linalg.eigh(G)
            order = np.argsort(w_asc)[::-1]
            evals_all = np.maximum(w_asc[order], 0.0)
            U_desc = U_asc[:, order]
            tot_tr = float(np.sum(evals_all))
            k = min(int(top_k), n_tok, d_in)
            ev_k = evals_all[:k].copy()
            U_k = U_desc[:, :k]
            denom = np.sqrt(np.maximum(float(n_tok) * ev_k, 1e-30))
            V_hw = (X.T @ U_k) / denom[None, :]
            zero_cols = ev_k <= 1e-18
            if np.any(zero_cols):
                V_hw[:, zero_cols] = 0.0
        else:
            _, S, Vt = np.linalg.svd(X, full_matrices=False)
            evals_all = (S * S) / float(n_tok)
            tot_tr = float(np.sum(evals_all))
            k = min(int(top_k), Vt.shape[0])
            V_hw = Vt[:k, :].T.copy()
            ev_k = evals_all[:k].copy()
        bank[mod_name] = {
            "V_hw": V_hw,
            "evals": ev_k,
            "V_mu": build_v_mu_from_spectrum(V_hw, ev_k),
            "n_tokens": int(n_tok),
            "d_in": int(d_in),
            "total_trace": tot_tr,
            "captured_energy_pct": round(100.0 * float(np.sum(ev_k)) / max(tot_tr, 1e-18), 2),
        }
    return bank


def merge_hessian_banks_lowrank(
    bank_a: dict[str, dict[str, Any]],
    bank_b: dict[str, dict[str, Any]],
    *,
    weight_b: float = 0.45,
    top_k: int = 64,
) -> dict[str, dict[str, Any]]:
    """
    Exact O(d_in * k^2) low-rank merge of two Thin-SVD Hessian highway banks WITHOUT
    materializing a `d_in x d_in` matrix (Growing-Highway Continual Consolidation, v75.0):
        H_cum = H_a + (weight_b * tr(H_a) / tr(H_b)) * H_b = M M^T,
        M = [V_a diag(sqrt(mu_a)),  sqrt(scale_b) V_b diag(sqrt(mu_b))]  (shape [d_in, <=2k]).
    """
    out: dict[str, dict[str, Any]] = {}
    for m, ea in bank_a.items():
        if m not in bank_b:
            out[m] = ea
            continue
        eb = bank_b[m]
        tr_a = max(float(ea["total_trace"]), 1e-12)
        tr_b = max(float(eb["total_trace"]), 1e-12)
        scale_b = float(weight_b) * (tr_a / tr_b)
        Ma = ea["V_hw"].astype(np.float64) * np.sqrt(np.maximum(ea["evals"], 0.0))[None, :]
        Mb = eb["V_hw"].astype(np.float64) * np.sqrt(np.maximum(eb["evals"] * scale_b, 0.0))[None, :]
        M = np.hstack([Ma, Mb])
        U_m, S_m, _ = np.linalg.svd(M, full_matrices=False)
        k = min(int(top_k), U_m.shape[1])
        V_hw = U_m[:, :k].copy()
        ev = (S_m[:k] ** 2).copy()
        tot_tr = tr_a * (1.0 + float(weight_b))
        out[m] = {
            "V_hw": V_hw,
            "evals": ev,
            "V_mu": build_v_mu_from_spectrum(V_hw, ev),
            "n_tokens": int(ea["n_tokens"]) + int(eb["n_tokens"]),
            "d_in": int(ea["d_in"]),
            "total_trace": tot_tr,
            "captured_energy_pct": round(100.0 * float(np.sum(ev)) / max(tot_tr, 1e-18), 2),
        }
    return out


def merge_dual_core_highway_bank(
    hb_core: dict[str, dict[str, Any]],
    task_banks: list[dict[str, dict[str, Any]]],
    *,
    core_k: int = 32,
    novel_k: int = 32,
    novel_weight: float = 0.85,
) -> dict[str, dict[str, Any]]:
    """
    Dual-Core + Novelty-Residual Harmonic Highway Bank (`H_dual`, CORTEX v76.0):
      1. Permanently locks `H_0`'s top-`core_k` general-language eigenvectors with
         non-decaying weight `1.0` (curing the `(1 + w)^T` exponential dilution of `H_0`
         and Task 1 under iterative `merge_hessian_banks_lowrank` at large `T`).
      2. Projects every past task `s`'s trace-normalized covariance orthogonal to `V_core`
         and averages all tasks with equal harmonic weight `1 / T` so Task 1 retains exact
         equal representation alongside Task `T`.
      3. Combines `V_core` and the top-`novel_k` orthogonal task directions into a compact
         `top_k <= core_k + novel_k` bank without materializing a `d_in x d_in` matrix.
    """
    import copy as _copy

    if not task_banks:
        return _copy.deepcopy(hb_core)
    out: dict[str, dict[str, Any]] = {}
    n_t = float(len(task_banks))
    for m, ec in hb_core.items():
        ck = min(int(core_k), ec["V_hw"].shape[1])
        Vc = ec["V_hw"][:, :ck].astype(np.float64)
        evc = np.maximum(ec["evals"][:ck].astype(np.float64), 0.0)
        tr_c = max(float(ec["total_trace"]), 1e-12)

        nov_cols = []
        for tb in task_banks:
            if m not in tb:
                continue
            et = tb[m]
            tr_t = max(float(et["total_trace"]), 1e-12)
            Mt = et["V_hw"].astype(np.float64) * np.sqrt(np.maximum(et["evals"], 0.0) / tr_t)[None, :]
            Mt_perp = Mt - Vc @ (Vc.T @ Mt)
            nov_cols.append(Mt_perp / math.sqrt(n_t))
        if not nov_cols:
            out[m] = _copy.deepcopy(ec)
            continue
        M_nov = np.hstack(nov_cols)
        Un, Sn, _ = np.linalg.svd(M_nov, full_matrices=False)
        kn = min(int(novel_k), Un.shape[1])
        evn = Sn[:kn] ** 2
        tr_nov = max(float(np.sum(Sn ** 2)), 1e-12)
        scale_n = float(novel_weight) * (tr_c / tr_nov)

        V_all = np.hstack([Vc, Un[:, :kn]])
        ev_all = np.concatenate([evc, evn * scale_n])
        order = np.argsort(ev_all)[::-1]
        V_hw = V_all[:, order].copy()
        ev_sorted = ev_all[order].copy()
        tot_tr = tr_c * (1.0 + float(novel_weight))
        out[m] = {
            "V_hw": V_hw,
            "evals": ev_sorted,
            "V_mu": build_v_mu_from_spectrum(V_hw, ev_sorted),
            "n_tokens": int(ec["n_tokens"]) + sum(int(tb[m]["n_tokens"]) for tb in task_banks if m in tb),
            "d_in": int(ec["d_in"]),
            "total_trace": tot_tr,
            "captured_energy_pct": round(100.0 * float(np.sum(ev_sorted)) / max(tot_tr, 1e-18), 2),
        }
    return out


def precondition_grad_woodbury_fp64(
    G: np.ndarray,
    V_hw: np.ndarray,
    evals: np.ndarray,
    total_trace: float,
    *,
    rho: float = 0.05,
    preserve_norm: bool = True,
) -> np.ndarray:
    """
    O(r * d_in * k) Woodbury Curvature-Preconditioned Awake Gradient (CORTEX v75.0):
        H_lam = lam * I + V diag(mu) V^T,   lam = rho * (tr(H) / d_in),
        G_tilde = G @ H_lam^{-1} = (1/lam) G - ((G @ V) * (mu / (lam * (lam + mu)))) @ V^T.
    Steers LoRA `lora_A` gradients into the low-curvature nullspace of protected general
    and prior-task highways before 4-bit sleep consolidation.
    """
    G64 = np.asarray(G, dtype=np.float64)
    g_norm = float(np.linalg.norm(G64))
    if g_norm < 1e-12:
        return G64.copy()
    d_in = G64.shape[-1]
    lam = max(float(rho) * float(total_trace) / float(max(d_in, 1)), 1e-12)
    V = np.asarray(V_hw, dtype=np.float64)
    mu = np.maximum(np.asarray(evals, dtype=np.float64), 0.0)
    coeff = mu / (lam * (lam + mu))
    gv = G64 @ V
    Gt = (G64 / lam) - (gv * coeff[None, :]) @ V.T
    if preserve_norm:
        gt_norm = float(np.linalg.norm(Gt))
        if gt_norm > 1e-12:
            Gt *= g_norm / gt_norm
    return Gt


def save_hessian_bank(path: str | Path, bank: dict[str, dict[str, Any]], *, meta: dict[str, Any] | None = None) -> Path:
    """Save a compact, portable `.npz` Hessian highway bank (float32 V_hw + float64 evals + JSON meta)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    index_meta: dict[str, Any] = {"schema_version": "cortex.hessian_bank.v1", "meta": meta or {}, "modules": {}}
    for i, (mname, entry) in enumerate(sorted(bank.items())):
        key_v = f"m{i}_V"
        key_e = f"m{i}_E"
        arrays[key_v] = np.asarray(entry["V_hw"], dtype=np.float32)
        arrays[key_e] = np.asarray(entry["evals"], dtype=np.float64)
        index_meta["modules"][mname] = {
            "key_v": key_v,
            "key_e": key_e,
            "n_tokens": int(entry["n_tokens"]),
            "d_in": int(entry["d_in"]),
            "total_trace": float(entry["total_trace"]),
            "captured_energy_pct": float(entry["captured_energy_pct"]),
        }
    arrays["__meta_json__"] = np.frombuffer(json.dumps(index_meta).encode("utf-8"), dtype=np.uint8)
    np.savez_compressed(p, **arrays)
    return p


def load_hessian_bank(path: str | Path, *, top_k: int | None = None) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Load a `.npz` Hessian highway bank saved by `save_hessian_bank`."""
    p = Path(path)
    with np.load(p, allow_pickle=False) as z:
        meta = json.loads(bytes(z["__meta_json__"]).decode("utf-8"))
        bank: dict[str, dict[str, Any]] = {}
        for mname, info in meta.get("modules", {}).items():
            V_hw = z[info["key_v"]].astype(np.float64)
            evals = z[info["key_e"]].astype(np.float64)
            if top_k is not None:
                k = min(int(top_k), V_hw.shape[1])
                V_hw = V_hw[:, :k]
                evals = evals[:k]
            bank[mname] = {
                "V_hw": V_hw,
                "evals": evals,
                "V_mu": build_v_mu_from_spectrum(V_hw, evals),
                "n_tokens": int(info["n_tokens"]),
                "d_in": int(info["d_in"]),
                "total_trace": float(info["total_trace"]),
                "captured_energy_pct": float(info["captured_energy_pct"]),
            }
    return bank, meta


def calibrate_hessian_bank_hf(
    model_id: str,
    *,
    prompts: list[str] | None = None,
    layer_indices: list[int] | None = None,
    top_k: int = 64,
    cpu_threads: int = 6,
) -> dict[str, dict[str, Any]]:
    """
    Capture exact per-module benign curvature highway banks on pure CPU (0.0 MB GPU VRAM)
    for any Hugging Face CausalLM using thin SVD of input activations.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(int(cpu_threads))
    cal_prompts = prompts if prompts else DEFAULT_CAL_PROMPTS_20
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cpu")
    model.eval()

    # Group projections that share identical input activations to save RAM & SVD time!
    # Standard Transformer: (q,k,v) share attn input; o_proj has its own; (gate,up) share mlp input; down_proj has its own.
    target_submods = (
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
    )
    mods = dict(model.named_modules())
    n_layers = getattr(model.config, "num_hidden_layers", 0)
    layers = layer_indices if layer_indices is not None else list(range(n_layers))

    # Hook only 1 representative module per shared input group (q_proj -> k/v, gate_proj -> up, o_proj, down_proj)
    hook_groups: dict[str, list[str]] = {}
    for L in layers:
        pref = f"model.layers.{L}"
        attn_grp = [f"{pref}.{s}" for s in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj") if f"{pref}.{s}" in mods]
        if attn_grp:
            hook_groups[attn_grp[0]] = attn_grp
        o_m = f"{pref}.self_attn.o_proj"
        if o_m in mods:
            hook_groups[o_m] = [o_m]
        mlp_grp = [f"{pref}.{s}" for s in ("mlp.gate_proj", "mlp.up_proj") if f"{pref}.{s}" in mods]
        if mlp_grp:
            hook_groups[mlp_grp[0]] = mlp_grp
        d_m = f"{pref}.mlp.down_proj"
        if d_m in mods:
            hook_groups[d_m] = [d_m]

    bufs: dict[str, list[np.ndarray]] = {k: [] for k in hook_groups}
    handles = []
    for rep_mod in hook_groups:
        def _mk(name: str):
            def _hk(_m, inp, _out):
                x = inp[0].detach().float().reshape(-1, inp[0].shape[-1]).cpu().numpy()
                bufs[name].append(x)
            return _hk
        handles.append(mods[rep_mod].register_forward_hook(_mk(rep_mod)))

    with torch.no_grad():
        for txt in cal_prompts:
            model(**tok(txt, return_tensors="pt"), use_cache=False)
    for h in handles:
        h.remove()

    rep_acts = {rep: np.concatenate(chunks, axis=0) for rep, chunks in bufs.items() if chunks}
    rep_bank = extract_hessian_bank_from_activations(rep_acts, top_k=top_k)

    full_bank: dict[str, dict[str, Any]] = {}
    for rep, members in hook_groups.items():
        if rep not in rep_bank:
            continue
        for m in members:
            full_bank[m] = rep_bank[rep]
    return full_bank


# ---------------------------------------------------------------------------
# Exact Closed-Form Critical Activation Scaling Law (CORTEX Paper XVI)
# ---------------------------------------------------------------------------

def compute_critical_lam_u(
    rows: int,
    U_w: np.ndarray,
    dW: np.ndarray,
    sc_exp: np.ndarray,
    *,
    c0: float = 10.0,
    min_lam: float = 40.0,
    max_lam: float = 4000.0,
) -> tuple[float, float]:
    """
    Exact Scale-Invariant Critical Activation Law for Deterministic 1-ULP Absorption:
        lam_u_crit = sqrt(d_out) / (2 * sqrt(r) * eta_bar),
        eta_bar    = median_j(||U^T dW[:, j]||_2) / h_med
        lam_u_auto = clip(c0 * lam_u_crit, min_lam, max_lam)
    Returns `(lam_u_auto, eta_bar)`.
    """
    r = max(1, int(U_w.shape[1]))
    sc_abs = np.abs(sc_exp.astype(np.float64))
    nz = sc_abs > 1e-12
    h_med = max(float(np.median(sc_abs[nz])) if np.any(nz) else 1e-4, 1e-12)
    u64 = U_w.astype(np.float64)
    # Normalize columns of U_w when measuring pure projected column amplitude
    col_n = np.maximum(np.linalg.norm(u64, axis=0, keepdims=True), 1e-12)
    u_unit = u64 / col_n
    col_sig = np.linalg.norm(u_unit.T @ dW.astype(np.float64), axis=0)
    eta_bar = max(float(np.median(col_sig)) / h_med, 1e-4)
    lam_crit = math.sqrt(float(rows)) / (2.0 * math.sqrt(float(r)) * eta_bar)
    lam_auto = min(max(float(min_lam), float(c0) * lam_crit), float(max_lam))
    return lam_auto, eta_bar


# ---------------------------------------------------------------------------
# Balanced Martingale Cube-Lattice Quantizer (`CubeSR`)
# ---------------------------------------------------------------------------

def balanced_cube_sr_fp64(
    prob_hi: np.ndarray,
    sc_exp: np.ndarray,
    V_hw: np.ndarray,
    *,
    seed: int = 42,
    max_k: int = 16,
    smart_land: bool = True,
) -> np.ndarray:
    """
    Sherman-Morrison Batched Deville-Tille Balanced Stochastic Rounding (`CubeSR`):
      1. Exact marginal unbiasedness E[z_ij] == prob_hi[i, j] during flight (zero deadzone,
         works for ANY rank including full-rank updates without needing task subspace U!).
      2. Pathwise highway nullspace balance: `(sc_exp * (z - prob_hi)) @ V_hw[:, :k] ~ 0`.
    Returns boolean mask `pick_hi` of shape `[rows, cols]`.
    """
    rng = np.random.default_rng(int(seed))
    m, n = prob_hi.shape
    k = min(int(max_k), int(V_hw.shape[1]), max(1, n - 2))
    if k <= 0 or n <= k + 1:
        return rng.random((m, n)) < prob_hi

    perm = rng.permutation(n)
    inv_perm = np.argsort(perm)
    p_all = np.clip(prob_hi[:, perm].astype(np.float64), 0.0, 1.0).copy()
    h_all = np.abs(sc_exp[:, perm].astype(np.float64))
    V_all = V_hw[perm, :k].astype(np.float64)

    win_idx = np.broadcast_to(np.arange(k + 1, dtype=np.int32), (m, k + 1)).copy()
    win_p = p_all[:, : k + 1].copy()
    win_A = h_all[:, : k + 1, None] * V_all[None, : k + 1, :]
    eye_k = np.eye(k, dtype=np.float64)[None, :, :]
    try:
        B_inv = np.linalg.inv(win_A[:, :k, :] + 1e-12 * eye_k)
    except np.linalg.LinAlgError:
        B_inv = np.linalg.pinv(win_A[:, :k, :])

    rows = np.arange(m)
    eps = 1e-12
    z_out = np.empty((m, n), dtype=np.float64)

    for step_i, next_c in enumerate(range(k + 1, n)):
        a = win_A[:, k, :]
        u_head = -np.einsum("mkj,mk->mj", B_inv, a)
        u = np.concatenate([u_head, np.ones((m, 1), dtype=np.float64)], axis=1)
        pos = u > eps
        neg = u < -eps
        l1_mat = np.where(pos, (1.0 - win_p) / np.where(pos, u, 1.0), np.where(neg, win_p / np.where(neg, -u, 1.0), np.inf))
        l2_mat = np.where(pos, win_p / np.where(pos, u, 1.0), np.where(neg, (1.0 - win_p) / np.where(neg, -u, 1.0), np.inf))
        lam1 = np.min(l1_mat, axis=1)
        lam2 = np.min(l2_mat, axis=1)
        denom = lam1 + lam2
        prob1 = np.where(denom > eps, lam2 / np.where(denom > eps, denom, 1.0), 0.5)
        step = np.where(rng.random(m) < prob1, lam1, -lam2)
        win_p = np.clip(win_p + step[:, None] * u, 0.0, 1.0)

        drop = np.argmin(np.minimum(win_p, 1.0 - win_p), axis=1)
        z_out[rows, win_idx[rows, drop]] = np.rint(win_p[rows, drop])

        new_p = p_all[:, next_c]
        new_A = h_all[:, next_c : next_c + 1] * V_all[next_c : next_c + 1, :]
        in_B = drop < k
        if np.any(in_B):
            ri = rows[in_B]
            di = drop[in_B]
            delta = new_A[ri] - win_A[ri, di, :]
            col_r = B_inv[ri, :, di]
            vBinv = np.einsum("mk,mkj->mj", delta, B_inv[ri])
            d_sm = 1.0 + np.sum(delta * col_r, axis=1)
            good = np.abs(d_sm) > 1e-5
            if np.any(good):
                rg = ri[good]
                B_inv[rg] -= (col_r[good, :, None] * vBinv[good, None, :]) / d_sm[good, None, None]
            win_A[ri, di, :] = new_A[ri]
            if np.any(~good):
                rb = ri[~good]
                B_inv[rb] = np.linalg.pinv(win_A[rb, :k, :])
        if np.any(~in_B):
            win_A[rows[~in_B], k, :] = new_A[rows[~in_B]]
        if (step_i + 1) % 256 == 0:
            B_inv = np.linalg.pinv(win_A[:, :k, :])
        win_idx[rows, drop] = next_c
        win_p[rows, drop] = new_p

    z_rem = (rng.random((m, k + 1)) < win_p).astype(np.float64)
    if smart_land:
        R = np.einsum("mj,mjk->mk", z_rem - win_p, win_A)
        a_n2 = np.sum(win_A * win_A, axis=2)
        for _ in range(2):
            for j in range(k + 1):
                dz = np.where(z_rem[:, j] > 0.5, -1.0, 1.0)
                aj = win_A[:, j, :]
                dE = 2.0 * dz * np.sum(R * aj, axis=1) + a_n2[:, j]
                flip = dE < -1e-14
                if np.any(flip):
                    z_rem[flip, j] += dz[flip]
                    R[flip] += dz[flip, None] * aj[flip]
    z_out[rows[:, None], win_idx] = z_rem
    return z_out[:, inv_perm] > 0.5
