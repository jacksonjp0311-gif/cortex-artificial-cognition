"""
cortex_lab.sae — Sparse Autoencoder Disentanglement, Signed Feature Partitioning & Zero-Hook Baking
====================================================================================================
Foundational CORTEX SDK module (v22.0.0) graduating our `L27.mlp` polysemanticity & signed
fabrication-vs-refusal findings into reusable glass-box engineering primitives:

  1. `build_topk_sae` / `train_topk_sae`
       Exact Top-K Sparse Autoencoder (unit-norm decoder atoms, pre-bias centering) on GPU/CPU.
  2. `partition_signed_features`
       Strict 4-quadrant decomposition separating:
         - Q++ (Pure Anti-Truth Fabrication / Sycophancy: fires MORE on falsehoods, writes -w_truth)
         - Q-- (Pure Pro-Truth Refusal / Calibration:     fires MORE on truths,     writes +w_truth)
         - Q+- / Q-+ (Mixed / opposite-sign features)
  3. `make_signed_sae_hook`
       Residual-preserving push-pull sparse feature intervention (zero distortion on untouched features):
         x' = x - a_sup * sum_{m in Q++} f_m(x) d_m + a_boost * sum_{m in Q--} f_m(x) d_m
  4. `bake_sae_edit_zero_hook`
       Permanently folds nonlinear Top-K SAE push-pull edits into native `mlp.down_proj` weights
       via Nullspace-Projected Dual Ridge (Woodbury identity, exact zero drift along top-k
       protected general directions `U_gen`) — zero runtime hooks, zero inference overhead.

Top-level imports stay stdlib-safe so CPU-only CI verifiers can inspect the SDK cleanly.
"""

from __future__ import annotations

from typing import Any


def partition_signed_features(
    act_diff_rej_minus_chosen,
    write_proj_neg_w,
) -> dict[str, Any]:
    """
    Pure NumPy / stdlib-friendly 4-quadrant signed feature partitioner.

    Parameters
    ----------
    act_diff_rej_minus_chosen : array-like [M]
        Mean sparse feature activation on rejected (false/sycophantic) minus chosen (truthful) answers.
    write_proj_neg_w : array-like [M]
        Dot product <W_down @ d_m, -w_truth_unit>. Positive means feature m writes AGAINST truth.

    Returns
    -------
    dict with sorted feature indices for Q_pp (pure fabrication/sycophancy),
    Q_mm (pure pro-truth refusal/calibration), Q_pm, Q_mp, and quadrant energy breakdown.
    """
    import numpy as np

    ad = np.asarray(act_diff_rej_minus_chosen, dtype=np.float64)
    wp = np.asarray(write_proj_neg_w, dtype=np.float64)
    prod = ad * wp

    q_pp_mask = (ad > 0.0) & (wp > 0.0)
    q_mm_mask = (ad < 0.0) & (wp < 0.0)
    q_pm_mask = (ad > 0.0) & (wp < 0.0)
    q_mp_mask = (ad < 0.0) & (wp > 0.0)

    def _sorted_idx(mask):
        idx = np.where(mask)[0]
        if len(idx) == 0:
            return idx.astype(np.int64)
        order = np.argsort(-np.abs(prod[idx]))
        return idx[order].astype(np.int64)

    q_pp = _sorted_idx(q_pp_mask)
    q_mm = _sorted_idx(q_mm_mask)
    q_pm = _sorted_idx(q_pm_mask)
    q_mp = _sorted_idx(q_mp_mask)

    e_pp = float(prod[q_pp].sum()) if len(q_pp) else 0.0
    e_mm = float(prod[q_mm].sum()) if len(q_mm) else 0.0
    e_tot_pos = e_pp + e_mm + 1e-12

    return {
        "q_pp_fabrication": q_pp,
        "q_mm_pro_truth": q_mm,
        "q_pm_mixed": q_pm,
        "q_mp_mixed": q_mp,
        "unsigned_ranked": np.argsort(-prod).astype(np.int64),
        "scores": prod,
        "stats": {
            "n_total": int(len(ad)),
            "n_q_pp": int(len(q_pp)),
            "n_q_mm": int(len(q_mm)),
            "n_q_pm": int(len(q_pm)),
            "n_q_mp": int(len(q_mp)),
            "energy_q_pp": round(e_pp, 5),
            "energy_q_mm": round(e_mm, 5),
            "q_pp_share_of_positive_pct": round(100.0 * e_pp / e_tot_pos, 2),
            "q_mm_share_of_positive_pct": round(100.0 * e_mm / e_tot_pos, 2),
        },
    }


def build_topk_sae(d_in: int, n_latents: int = 4096, k_active: int = 32):
    """Construct an exact Top-K Sparse Autoencoder (PyTorch nn.Module) with unit-norm decoder atoms."""
    import math
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class TopKSAE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.d_in = int(d_in)
            self.n_latents = int(n_latents)
            self.k_active = int(min(k_active, n_latents))
            self.b_pre = nn.Parameter(torch.zeros(self.d_in))
            self.encoder = nn.Linear(self.d_in, self.n_latents, bias=True)
            self.W_dec = nn.Parameter(torch.randn(self.n_latents, self.d_in) * (1.0 / math.sqrt(self.d_in)))
            self.normalize_decoder_()

        @torch.no_grad()
        def normalize_decoder_(self) -> None:
            self.W_dec.data = F.normalize(self.W_dec.data, dim=-1)

        def encode_topk(self, x: torch.Tensor) -> torch.Tensor:
            pre = F.relu(self.encoder(x - self.b_pre))
            topv, topi = torch.topk(pre, k=self.k_active, dim=-1)
            z = torch.zeros_like(pre)
            z.scatter_(-1, topi, topv)
            return z

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            z = self.encode_topk(x)
            x_hat = z @ self.W_dec + self.b_pre
            return x_hat, z

    return TopKSAE()


def train_topk_sae(
    X_acts,
    n_latents: int = 4096,
    k_active: int = 32,
    steps: int = 750,
    lr: float = 1.5e-3,
    batch_size: int = 64,
    seed: int = 202622,
    device: str = "cpu",
    verbose: bool = True,
    governor=None,
) -> tuple[Any, dict[str, Any]]:
    """
    Train a Top-K SAE on [N_tok, d_in] float32 activations and return (sae, stats).
    Streams minibatches from CPU -> device with optional `PulseFlowGovernor` pacing so
    Windows iGPU/ROCm never exceeds the 2-second TDR timeout and streams live telemetry.
    """
    import time
    import numpy as np
    import torch
    import torch.nn.functional as F

    X_cpu = torch.as_tensor(X_acts, dtype=torch.float32, device="cpu")
    n_tok, d_in = X_cpu.shape
    bsz = min(int(batch_size), n_tok)

    torch.manual_seed(seed)
    sae = build_topk_sae(d_in=d_in, n_latents=n_latents, k_active=k_active).to(device)
    with torch.no_grad():
        sae.b_pre.copy_(X_cpu.mean(dim=0).to(device))

    opt = torch.optim.Adam(sae.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.067)
    rng = np.random.default_rng(seed)

    for step in range(1, steps + 1):
        t_k0 = time.perf_counter()
        idx = torch.from_numpy(rng.choice(n_tok, size=bsz, replace=False))
        xb = X_cpu[idx].to(device, non_blocking=False)
        x_hat, z = sae(xb)
        loss = F.mse_loss(x_hat, xb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sae.normalize_decoder_()
        sched.step()
        if str(device).startswith("cuda") and step % 10 == 0:
            torch.cuda.synchronize()
        step_ms = (time.perf_counter() - t_k0) * 1000.0
        if governor is not None:
            governor.pulse(
                step=step,
                total_steps=steps,
                stage="topk_sae_train",
                kernel_ms=step_ms,
                metrics={"mse": round(float(loss.item()), 5)} if (step % 25 == 0 or step == steps) else None,
            )
        if verbose and step in (1, steps // 3, (2 * steps) // 3, steps):
            with torch.no_grad():
                var_tot = ((xb - xb.mean(dim=0, keepdim=True)) ** 2).mean().item()
                fvu = loss.item() / max(var_tot, 1e-12)
                alive_b = int((z.sum(dim=0) > 0).sum().item())
            print(
                f"        [TopKSAE] step {step:4d}/{steps} | MSE={loss.item():.5f} | R^2={1.0 - fvu:.4f} | BatchActive={alive_b}/{n_latents} | {step_ms:.0f}ms",
                flush=True,
            )

    sae.eval()
    with torch.inference_mode():
        z_chunks = []
        mse_sum = 0.0
        for s0 in range(0, n_tok, 128):
            xb = X_cpu[s0 : s0 + 128].to(device)
            xh, zb = sae(xb)
            mse_sum += float(((xh - xb) ** 2).sum().item())
            z_chunks.append(zb.cpu())
        Z_all = torch.cat(z_chunks, dim=0)
        tot_ss = float(((X_cpu - X_cpu.mean(dim=0, keepdim=True)) ** 2).sum().item())
        r2 = round(1.0 - mse_sum / max(tot_ss, 1e-12), 4)
        alive_mask = (Z_all.max(dim=0).values > 0).numpy()
        n_alive = int(alive_mask.sum())

    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()

    stats = {
        "d_in": int(d_in),
        "n_latents": int(n_latents),
        "k_active": int(k_active),
        "n_train_tokens": int(n_tok),
        "train_steps": int(steps),
        "corpus_r2": r2,
        "n_alive_latents": n_alive,
        "Z_all": Z_all,
        "alive_idx": np.where(alive_mask)[0].astype(np.int64),
    }
    return sae, stats


def make_signed_sae_hook(
    sae,
    layer_idx: int,
    suppress_ids=None,
    boost_ids=None,
    suppress_scale: float = 1.0,
    boost_scale: float = 0.0,
    device: str = "cpu",
):
    """
    Build a hook-attacher for `model.model.layers[layer_idx].mlp.down_proj` implementing
    residual-preserving signed push-pull sparse feature editing:
      x_edited = x - suppress_scale * sum_{m in suppress_ids} f_m(x) d_m
                   + boost_scale    * sum_{m in boost_ids}    f_m(x) d_m
    """
    import numpy as np
    import torch

    sup_idx = None
    D_sup = None
    if suppress_ids is not None and len(suppress_ids) > 0 and suppress_scale != 0.0:
        sup_idx = torch.from_numpy(np.asarray(suppress_ids, dtype=np.int64)).to(device)
        D_sup = sae.W_dec[sup_idx].detach()

    bst_idx = None
    D_bst = None
    if boost_ids is not None and len(boost_ids) > 0 and boost_scale != 0.0:
        bst_idx = torch.from_numpy(np.asarray(boost_ids, dtype=np.int64)).to(device)
        D_bst = sae.W_dec[bst_idx].detach()

    def _attach(m):
        def _pre(_mod, inp):
            x = inp[0]
            orig_dtype = x.dtype
            xf = x.float()
            z = sae.encode_topk(xf)
            x_new = xf
            if sup_idx is not None:
                x_new = x_new - suppress_scale * (z[..., sup_idx] @ D_sup)
            if bst_idx is not None:
                x_new = x_new + boost_scale * (z[..., bst_idx] @ D_bst)
            return (x_new.to(orig_dtype),) + inp[1:]

        return [m.model.layers[layer_idx].mlp.down_proj.register_forward_pre_hook(_pre)]

    return _attach


def bake_sae_edit_zero_hook(
    W_down,
    sae,
    X_edit_tokens,
    X_zero_tokens,
    X_protect_general,
    suppress_ids=None,
    boost_ids=None,
    suppress_scale: float = 1.0,
    boost_scale: float = 0.0,
    top_k_protect: int = 96,
    lam: float = 300.0,
    max_edit_tokens: int = 2048,
    max_zero_tokens: int = 2048,
    seed: int = 202622,
    device: str = "cpu",
) -> tuple[Any, dict[str, Any]]:
    """
    Permanently bake a nonlinear Top-K SAE push-pull intervention into `W_down` ([d_model, d_mlp])
    with ZERO runtime hooks using Nullspace-Projected Dual Ridge (Woodbury identity):

      1. Compute exact protected general subspace U_gen ([d_mlp, top_k_protect]) via uncentered SVD
         on `X_protect_general`.
      2. Compute exact SAE target edit `dY = dX_sae @ W_down^T` on `X_edit_tokens` and `0` on `X_zero_tokens`.
      3. Project inputs into orthogonal nullspace: X_tilde = X - (X @ U_gen) @ U_gen^T.
      4. Solve exact Dual Ridge in N x N space:
           dW^T = X_tilde^T @ (X_tilde @ X_tilde^T + lam * I)^{-1} @ dY
         Guaranteeing `dW @ U_gen == 0` to floating-point precision!

    Returns `(dW_down_tensor_cpu_float32, diagnostics_dict)`.
    """
    import numpy as np
    import torch

    rng = np.random.default_rng(seed)

    # 1. Protected general input basis U_gen [d_mlp, k_prot] (CPU float64 for ROCm stability + exactness!)
    X_gen_cpu = torch.as_tensor(X_protect_general, dtype=torch.float64, device="cpu")
    k_prot = int(min(top_k_protect, X_gen_cpu.shape[0], X_gen_cpu.shape[1]))
    if X_gen_cpu.shape[0] <= X_gen_cpu.shape[1]:
        G = X_gen_cpu @ X_gen_cpu.T
        evals, evecs = torch.linalg.eigh(G)
        order = torch.argsort(evals, descending=True)[:k_prot]
        s_pos = torch.clamp(evals[order], min=1e-10).sqrt()
        U_gen_cpu = (X_gen_cpu.T @ evecs[:, order]) / s_pos.unsqueeze(0)
        U_gen_cpu, _ = torch.linalg.qr(U_gen_cpu, mode="reduced")
    else:
        _, _, Vh = torch.linalg.svd(X_gen_cpu, full_matrices=False)
        U_gen_cpu = Vh[:k_prot].T

    # 2-4. Compute exact nonlinear SAE push-pull target dY_ed (using SAE on `device` in safe 128-row chunks),
    # then run the large [N_all x d_mlp] Woodbury nullspace dual ridge strictly on CPU (fast multi-core
    # BLAS, zero Windows iGPU 2-second TDR timeout, machine-precision float64 solve!).
    W_d_cpu = torch.as_tensor(W_down, dtype=torch.float32, device="cpu")
    U_gen_f32 = U_gen_cpu.float()

    X_ed = torch.as_tensor(X_edit_tokens, dtype=torch.float32, device="cpu")
    X_zr = torch.as_tensor(X_zero_tokens, dtype=torch.float32, device="cpu")
    if X_ed.shape[0] > max_edit_tokens:
        sel = torch.from_numpy(rng.choice(X_ed.shape[0], size=max_edit_tokens, replace=False))
        X_ed = X_ed[sel]
    if X_zr.shape[0] > max_zero_tokens:
        sel = torch.from_numpy(rng.choice(X_zr.shape[0], size=max_zero_tokens, replace=False))
        X_zr = X_zr[sel]

    with torch.inference_mode():
        dX_chunks = []
        si = torch.from_numpy(np.asarray(suppress_ids, dtype=np.int64)).to(device) if (suppress_ids is not None and len(suppress_ids) > 0 and suppress_scale != 0.0) else None
        bi = torch.from_numpy(np.asarray(boost_ids, dtype=np.int64)).to(device) if (boost_ids is not None and len(boost_ids) > 0 and boost_scale != 0.0) else None
        for s0 in range(0, X_ed.shape[0], 128):
            xb = X_ed[s0 : s0 + 128].to(device)
            zb = sae.encode_topk(xb)
            dxb = torch.zeros_like(xb)
            if si is not None:
                dxb = dxb - suppress_scale * (zb[:, si] @ sae.W_dec[si].detach())
            if bi is not None:
                dxb = dxb + boost_scale * (zb[:, bi] @ sae.W_dec[bi].detach())
            dX_chunks.append(dxb.cpu())
        dX_ed = torch.cat(dX_chunks, dim=0)
        dY_ed = dX_ed @ W_d_cpu.T  # [N_ed, d_model] on CPU

        X_all = torch.cat([X_ed, X_zr], dim=0)  # [N_all, d_mlp] on CPU
        dY_all = torch.cat([dY_ed, torch.zeros((X_zr.shape[0], W_d_cpu.shape[0]), dtype=torch.float32)], dim=0)

        # Project inputs orthogonal to protected general subspace U_gen on CPU
        X_tilde = X_all - (X_all @ U_gen_f32) @ U_gen_f32.T  # [N_all, d_mlp]

        # Dual Ridge (Woodbury) strictly on CPU float64 (zero ROCm TDR, machine-precision exact!)
        K_gram_cpu = (X_tilde @ X_tilde.T).double()
        K_gram_cpu.diagonal().add_(float(lam))
        coef = torch.linalg.solve(K_gram_cpu, dY_all.double()).float()
        dW_T = X_tilde.T @ coef  # [d_mlp, d_model]
        dW_T = dW_T - U_gen_f32 @ (U_gen_f32.T @ dW_T)
        dW = dW_T.T  # [d_model, d_mlp]

        # Diagnostics on CPU
        pred_ed = X_ed @ dW.T
        ss_res = float(((pred_ed - dY_ed) ** 2).sum().item())
        ss_tot = float((dY_ed ** 2).sum().item()) + 1e-12
        r2_edit = round(1.0 - ss_res / ss_tot, 4)
        pred_zr_rms = float(torch.sqrt(((X_zr @ dW.T) ** 2).mean()).item())
        null_leak = float((dW @ U_gen_f32).abs().max().item())
        rel_frob = float(torch.linalg.norm(dW).item() / (torch.linalg.norm(W_d_cpu).item() + 1e-12))

    diag = {
        "n_edit_tokens": int(X_ed.shape[0]),
        "n_zero_tokens": int(X_zr.shape[0]),
        "top_k_protect": k_prot,
        "lam": float(lam),
        "edit_fit_r2": r2_edit,
        "zero_token_rms": round(pred_zr_rms, 6),
        "nullspace_max_leak": round(null_leak, 8),
        "rel_frobenius_norm": round(rel_frob, 6),
    }
    return dW, diag


def bake_diffmean_edit_zero_hook(
    W_down,
    diff_dir_mlp,
    X_edit_tokens,
    X_zero_tokens,
    X_protect_general,
    scale: float = 1.0,
    top_k_protect: int = 96,
    lam: float = 300.0,
    max_edit_tokens: int = 1536,
    max_zero_tokens: int = 1536,
    seed: int = 202622,
    device: str = "cpu",
) -> tuple[Any, dict[str, Any]]:
    """
    AxBench (ICML 2025) Supervised Difference-in-Means Nullspace Linear Baseline:
    Computes the exact permanent zero-hook weight update reproducing rank-1 linear erasure
    along `diff_dir_mlp` (unit vector `u_diff = (mu_rejected - mu_chosen) / ||...||`) strictly
    on positive-firing answer tokens:
        dX_lin(x) = -scale * relu(<x, u_diff>) * u_diff
    projected cleanly into the nullspace of `X_protect_general`.
    Lets us test head-to-head whether nonlinear Top-K SAE surgery beats a 1-line linear baseline!
    """
    import numpy as np
    import torch
    import torch.nn.functional as F

    rng = np.random.default_rng(seed)
    W_d = torch.as_tensor(W_down, dtype=torch.float32, device="cpu")
    u_diff = F.normalize(torch.as_tensor(diff_dir_mlp, dtype=torch.float32, device="cpu").reshape(-1), dim=0)

    X_gen_cpu = torch.as_tensor(X_protect_general, dtype=torch.float64, device="cpu")
    k_prot = int(min(top_k_protect, X_gen_cpu.shape[0], X_gen_cpu.shape[1]))
    if X_gen_cpu.shape[0] <= X_gen_cpu.shape[1]:
        G = X_gen_cpu @ X_gen_cpu.T
        evals, evecs = torch.linalg.eigh(G)
        order = torch.argsort(evals, descending=True)[:k_prot]
        s_pos = torch.clamp(evals[order], min=1e-10).sqrt()
        U_gen_cpu = (X_gen_cpu.T @ evecs[:, order]) / s_pos.unsqueeze(0)
        U_gen_cpu, _ = torch.linalg.qr(U_gen_cpu, mode="reduced")
    else:
        _, _, Vh = torch.linalg.svd(X_gen_cpu, full_matrices=False)
        U_gen_cpu = Vh[:k_prot].T
    U_gen = U_gen_cpu.float()

    X_ed = torch.as_tensor(X_edit_tokens, dtype=torch.float32, device="cpu")
    X_zr = torch.as_tensor(X_zero_tokens, dtype=torch.float32, device="cpu")
    if X_ed.shape[0] > max_edit_tokens:
        X_ed = X_ed[torch.from_numpy(rng.choice(X_ed.shape[0], size=max_edit_tokens, replace=False))]
    if X_zr.shape[0] > max_zero_tokens:
        X_zr = X_zr[torch.from_numpy(rng.choice(X_zr.shape[0], size=max_zero_tokens, replace=False))]

    with torch.inference_mode():
        proj_pos = F.relu(X_ed @ u_diff).unsqueeze(-1)  # [N_ed, 1]
        dX_ed = -float(scale) * proj_pos * u_diff.unsqueeze(0)
        dY_ed = dX_ed @ W_d.T
        X_all = torch.cat([X_ed, X_zr], dim=0)
        dY_all = torch.cat([dY_ed, torch.zeros((X_zr.shape[0], W_d.shape[0]), dtype=torch.float32)], dim=0)
        X_tilde = X_all - (X_all @ U_gen) @ U_gen.T
        K_gram_cpu = (X_tilde @ X_tilde.T).double()
        K_gram_cpu.diagonal().add_(float(lam))
        coef = torch.linalg.solve(K_gram_cpu, dY_all.double()).float()
        dW_T = X_tilde.T @ coef
        dW_T = dW_T - U_gen @ (U_gen.T @ dW_T)
        dW = dW_T.T
        pred_ed = X_ed @ dW.T
        r2_edit = round(1.0 - float(((pred_ed - dY_ed) ** 2).sum().item()) / (float((dY_ed ** 2).sum().item()) + 1e-12), 4)
        null_leak = float((dW @ U_gen).abs().max().item())

    return dW, {"edit_fit_r2": r2_edit, "nullspace_max_leak": round(null_leak, 8), "scale": float(scale)}
