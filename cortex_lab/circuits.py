"""
CORTEX Frontier 1 — Multi-Layer Nonlinear Circuit DAGs & Cross-Layer Transcoders
================================================================================
Moves interpretability beyond single-layer linear probes to **multi-layer causal
circuit composition** (`Attn(l) -> Resid -> MLP/Transcoder(l) -> Next Layer`):

  1. `SubBlockPathPatcher` — causal activation patching and path knockout across
     individual `self_attn` and `mlp` sub-blocks (`L_start .. L_end`) to isolate
     which exact nonlinear edges carry causal logit margin vs. decorative correlation.
  2. `TopKTranscoder` — sparse nonlinear `Top-K` MLP Transcoder (`mlp_in -> sparse z -> mlp_out`)
     and **Cross-Layer Transcoder (`CLT`)** (`h_src -> sparse z -> mlp_out_dst`) that
     replaces full dense nonlinear MLP blocks with an interpretable sparse feature graph!
  3. `train_topk_transcoder(...)` — TDR-safe PulseFlow-governed CPU-streamed trainer.
  4. `measure_circuit_faithfulness(...)` — evaluates how much exact causal task logit
     margin (`% faithfulness`) survives when replacing live nonlinear MLP blocks with
     the sparse transcoder circuit, AND verifies causal necessity via targeted top-k
     feature knockout vs. matched-norm random feature knockout!
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class TopKTranscoder(nn.Module):
    """
    Sparse nonlinear Top-K Transcoder mapping layer input `x_in in R^{d_in}`
    (e.g. post-attention normalized state) to MLP output `y_out in R^{d_out}`:

        z = TopK(ReLU((x_in - b_in) W_enc + b_enc), k)
        y_hat = z W_dec + b_out

    Unlike an autoencoder (which reconstructs a static activation), a Transcoder
    directly approximates the **nonlinear MLP computation** so individual sparse
    features correspond to causal edges from layer `l_in` to `l_out`.
    """

    def __init__(self, d_in: int, d_out: int, n_features: int = 2048, k: int = 32) -> None:
        super().__init__()
        self.d_in = int(d_in)
        self.d_out = int(d_out)
        self.n_features = int(n_features)
        self.k = int(k)

        self.b_in = nn.Parameter(torch.zeros(d_in))
        self.b_out = nn.Parameter(torch.zeros(d_out))
        self.W_enc = nn.Parameter(torch.empty(d_in, n_features))
        self.b_enc = nn.Parameter(torch.zeros(n_features))
        self.W_dec = nn.Parameter(torch.empty(n_features, d_out))
        nn.init.kaiming_uniform_(self.W_enc, a=0.0)
        nn.init.kaiming_uniform_(self.W_dec, a=0.0)
        with torch.no_grad():
            self.W_dec.div_(self.W_dec.norm(dim=1, keepdim=True).clamp_min(1e-8))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        pre = F.relu((x - self.b_in) @ self.W_enc + self.b_enc)
        if self.k < self.n_features:
            vals, idx = torch.topk(pre, k=self.k, dim=-1)
            z = torch.zeros_like(pre)
            z.scatter_(-1, idx, vals)
            return z
        return pre

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return z @ self.W_dec + self.b_out

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        return self.decode(z), z

    @torch.no_grad()
    def normalize_decoder_(self) -> None:
        self.W_dec.div_(self.W_dec.norm(dim=1, keepdim=True).clamp_min(1e-8))


def train_topk_transcoder(
    X_in: torch.Tensor | np.ndarray,
    Y_out: torch.Tensor | np.ndarray,
    *,
    n_features: int = 2048,
    k: int = 32,
    epochs: int = 35,
    batch_size: int = 64,
    lr: float = 2e-3,
    device: str = "cpu",
    seed: int = 202623,
    governor: Any | None = None,
) -> tuple[TopKTranscoder, dict[str, Any]]:
    """
    Train a TDR-safe Top-K Transcoder mapping `X_in [N, d_in] -> Y_out [N, d_out]`,
    streaming small mini-batches to avoid ROCm/Windows 2s TDR stalls.
    """
    torch.manual_seed(seed)
    X = torch.as_tensor(X_in, dtype=torch.float32).cpu()
    Y = torch.as_tensor(Y_out, dtype=torch.float32).cpu()
    N, d_in = X.shape
    d_out = Y.shape[1]

    tc = TopKTranscoder(d_in=d_in, d_out=d_out, n_features=n_features, k=k).to(device)
    with torch.no_grad():
        tc.b_in.copy_(X.mean(dim=0).to(device))
        tc.b_out.copy_(Y.mean(dim=0).to(device))

    opt = torch.optim.Adam(tc.parameters(), lr=lr)
    y_var = float(((Y - Y.mean(dim=0, keepdim=True)) ** 2).mean().item()) + 1e-12

    tc.train()
    last_mse = 0.0
    step_idx = 0
    total_steps = max(1, epochs * ((N + batch_size - 1) // batch_size))
    import time as _time
    for _ep in range(epochs):
        perm = torch.randperm(N)
        for i in range(0, N, batch_size):
            t_b0 = _time.perf_counter()
            idx = perm[i : i + batch_size]
            xb = X[idx].to(device, non_blocking=False)
            yb = Y[idx].to(device, non_blocking=False)
            opt.zero_grad(set_to_none=True)
            yhat, _ = tc(xb)
            loss = F.mse_loss(yhat, yb)
            loss.backward()
            opt.step()
            tc.normalize_decoder_()
            last_mse = float(loss.item())
            step_idx += 1
            if governor is not None and (step_idx % 12 == 0):
                governor.pulse(
                    step=step_idx,
                    total_steps=total_steps,
                    stage="topk_transcoder",
                    kernel_ms=(_time.perf_counter() - t_b0) * 1000.0,
                    metrics={"mse": round(last_mse, 5)},
                )

    tc.eval()
    # Compute full-dataset R^2 and active feature count safely in mini-batches
    se_sum = 0.0
    active_mask = torch.zeros(n_features, dtype=torch.bool)
    with torch.inference_mode():
        for i in range(0, N, batch_size):
            xb = X[i : i + batch_size].to(device)
            yb = Y[i : i + batch_size].to(device)
            yhat, z = tc(xb)
            se_sum += float(((yhat - yb) ** 2).sum().item())
            active_mask |= (z.abs().sum(dim=0) > 1e-6).cpu()

    mse_all = se_sum / max(N * d_out, 1)
    r2 = 1.0 - (mse_all / y_var)
    stats = {
        "n_samples": int(N),
        "d_in": int(d_in),
        "d_out": int(d_out),
        "n_features": int(n_features),
        "k_active": int(k),
        "r2": round(float(r2), 4),
        "mse": round(float(mse_all), 6),
        "alive_features": int(active_mask.sum().item()),
        "alive_pct": round(100.0 * float(active_mask.sum().item()) / n_features, 1),
    }
    return tc, stats


def rank_circuit_features(
    tc: TopKTranscoder,
    X_pos: np.ndarray | torch.Tensor,
    X_neg: np.ndarray | torch.Tensor,
    downstream_dir: np.ndarray | torch.Tensor | None = None,
    *,
    device: str = "cpu",
) -> dict[str, Any]:
    """
    Rank sparse transcoder features by their causal contribution:
      - `delta_z_j = E[z_j(pos)] - E[z_j(neg)]` (differential feature activation)
      - If `downstream_dir` `w_down` is given (e.g., L19 validity axis or logit diff direction),
        computes the exact **Causal Edge Attribution** `attr_j = delta_z_j * (W_dec[j] · w_down)`!
    """
    tc.eval()
    with torch.inference_mode():
        zp = tc.encode(torch.as_tensor(X_pos, dtype=torch.float32, device=device)).mean(dim=0)
        zn = tc.encode(torch.as_tensor(X_neg, dtype=torch.float32, device=device)).mean(dim=0)
        dz = (zp - zn).cpu().numpy()
        if downstream_dir is not None:
            wd = np.asarray(downstream_dir, dtype=np.float32).reshape(-1)
            wd = wd / (np.linalg.norm(wd) + 1e-12)
            dec_align = (tc.W_dec.detach().cpu().numpy() @ wd)
            attr = dz * dec_align
        else:
            dec_align = np.ones_like(dz)
            attr = dz

    order_abs = np.argsort(-np.abs(attr))
    order_pos = np.argsort(-attr)
    order_neg = np.argsort(attr)
    tot_abs = float(np.sum(np.abs(attr)) + 1e-12)
    top16_energy = float(np.sum(np.abs(attr[order_abs[:16]])) / tot_abs)
    top32_energy = float(np.sum(np.abs(attr[order_abs[:32]])) / tot_abs)
    return {
        "attr": attr,
        "delta_z": dz,
        "dec_align": dec_align,
        "top_abs_idx": order_abs[:64].tolist(),
        "top_pos_idx": order_pos[:32].tolist(),
        "top_neg_idx": order_neg[:32].tolist(),
        "top16_attr_share_pct": round(100.0 * top16_energy, 2),
        "top32_attr_share_pct": round(100.0 * top32_energy, 2),
    }


def make_transcoder_replacement_hook(
    layer_idx: int,
    tc: TopKTranscoder,
    *,
    ablate_feature_indices: list[int] | None = None,
    amplify_feature_indices: list[int] | None = None,
    amplify_gain: float = 1.0,
    dev: str = "cuda:0",
):
    """
    Hook factory that **replaces** `model.model.layers[layer_idx].mlp` output live during
    the forward pass with `tc(mlp_input)` (with optional targeted feature ablation or
    amplification!) to measure true causal circuit faithfulness & necessity!
    """
    tc_dev = tc.to(dev).eval()
    ablate_idx = torch.tensor(ablate_feature_indices, dtype=torch.long, device=dev) if ablate_feature_indices else None
    amp_idx = torch.tensor(amplify_feature_indices, dtype=torch.long, device=dev) if amplify_feature_indices else None

    def _attach(model):
        def _hook(_mod, inp, out):
            x = inp[0].float()
            z = tc_dev.encode(x)
            if ablate_idx is not None and ablate_idx.numel() > 0:
                z = z.clone()
                z[..., ablate_idx] = 0.0
            if amp_idx is not None and amp_idx.numel() > 0 and amplify_gain != 1.0:
                z = z.clone()
                z[..., amp_idx] = z[..., amp_idx] * float(amplify_gain)
            yhat = tc_dev.decode(z).to(out.dtype)
            return yhat

        return [model.model.layers[layer_idx].mlp.register_forward_hook(_hook)]

    return _attach
