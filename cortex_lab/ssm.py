"""
CORTEX Frontier 6 — Non-Transformer Selective State-Space Models (`GenesisSSM` & Mamba)
========================================================================================
Tests whether CORTEX's core laws (spectral concentration vs. Marchenko-Pastur null,
organ subspace orthogonality, bilateral K-FAC nullspace editing, 2D truth-polarity
separation, and mid-layer cross-domain validity) are **universal laws of deep neural
computation** or specific to softmax self-attention!

Provides:
  1. `SelectiveSSMBlock` — pure-PyTorch Mamba-style input-dependent selective state-space
     recurrence (`Delta(x), B(x), C(x)` with zero softmax attention, zero QK^T matrix,
     O(L) causal depthwise conv + selective recurrent scan, runs natively on AMD ROCm/CPU!).
  2. `GenesisSSM` — drop-in matched-parameter twin to `GenesisTransformer` (`vocab_size`,
     `d_model`, `n_layers`, `d_state`) exposing identical hidden-state hooks and `.forward()`
     API so every `cortex_lab` spectral, K-FAC, consolidation, and probe test runs identically
     on Pure SSM vs. Softmax Transformer under identical seeds and data!
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class SelectiveSSMBlock(nn.Module):
    """
    Pure-PyTorch Mamba-style Selective State-Space Block (zero self-attention!).
    Maps `x [B, T, D] -> out [B, T, D]` via:
      1. Input projection into `(u, gate)` of width `d_inner = expand * D`.
      2. Causal depthwise 1D convolution (`kernel_size = d_conv`) + SiLU.
      3. Input-dependent state-space projections `dt(u), B(u), C(u)` with diagonal
         negative log-decay `A = -exp(A_log)`.
      4. Selective recurrent scan `s_t = exp(dt_t * A) * s_{t-1} + dt_t * B_t * u_t`,
         `y_t = sum_n (s_t * C_t) + D_skip * u_t`.
      5. Multiplicative SiLU gate + output projection `out_proj`.
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_state = int(d_state)
        self.d_conv = int(d_conv)
        self.d_inner = int(expand * d_model)

        self.norm = nn.RMSNorm(d_model)
        self.in_proj = nn.Linear(d_model, 2 * self.d_inner, bias=False)
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=d_conv,
            groups=self.d_inner,
            padding=d_conv - 1,
            bias=True,
        )
        self.dt_proj = nn.Linear(self.d_inner, self.d_inner, bias=True)
        self.B_proj = nn.Linear(self.d_inner, self.d_state, bias=False)
        self.C_proj = nn.Linear(self.d_inner, self.d_state, bias=False)

        # HiPPO-inspired multi-timescale log-decay initialization
        A_init = torch.arange(1, self.d_state + 1, dtype=torch.float32).unsqueeze(0).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A_init))
        self.D_skip = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

        # Small positive dt bias so initial recurrence has long memory horizon
        with torch.no_grad():
            self.dt_proj.bias.fill_(-2.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        h = self.norm(x)
        ug = self.in_proj(h)
        u, gate = ug.chunk(2, dim=-1)  # [B, T, d_inner]

        # Causal depthwise conv
        u_conv = self.conv1d(u.transpose(1, 2))[:, :, :T].transpose(1, 2)
        u_act = F.silu(u_conv)

        # Input-dependent discretization
        dt = F.softplus(self.dt_proj(u_act)).clamp(1e-4, 2.0)  # [B, T, d_inner]
        B_t = self.B_proj(u_act)  # [B, T, d_state]
        C_t = self.C_proj(u_act)  # [B, T, d_state]
        A = -torch.exp(self.A_log).clamp(max=20.0)  # [d_inner, d_state]

        # Selective recurrent scan over sequence length T (fast for T <= 128 in pure PyTorch!)
        state = torch.zeros((B, self.d_inner, self.d_state), device=x.device, dtype=x.dtype)
        ys = []
        for t in range(T):
            dt_step = dt[:, t, :].unsqueeze(-1)  # [B, d_inner, 1]
            dA = torch.exp((dt_step * A.unsqueeze(0)).clamp(-15.0, 0.0))  # [B, d_inner, d_state]
            dBu = (dt_step * u_act[:, t, :].unsqueeze(-1)) * B_t[:, t, :].unsqueeze(1)
            state = state * dA + dBu
            y_t = (state * C_t[:, t, :].unsqueeze(1)).sum(dim=-1) + self.D_skip * u_act[:, t, :]
            ys.append(y_t)

        y = torch.stack(ys, dim=1)  # [B, T, d_inner]
        y = y * F.silu(gate)
        return x + self.out_proj(y)


class GenesisSSM(nn.Module):
    """
    Pure Non-Transformer Selective State-Space Language Model (`0` attention heads!).
    Drop-in twin to `GenesisTransformer` for controlled cross-architecture universality tests.
    """

    def __init__(
        self,
        vocab_size: int = 256,
        d_model: int = 96,
        n_layers: int = 4,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        max_len: int = 128,
    ) -> None:
        super().__init__()
        self.architecture = "pure_ssm_mamba"
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.n_layers = int(n_layers)
        self.max_len = int(max_len)

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList(
            [SelectiveSSMBlock(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand) for _ in range(n_layers)]
        )
        self.final_norm = nn.RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, return_hidden: bool = False) -> Any:
        h = self.tok_emb(input_ids)
        hiddens = []
        for blk in self.blocks:
            h = blk(h)
            if return_hidden:
                hiddens.append(h)
        h_final = self.final_norm(h)
        logits = self.lm_head(h_final)
        if return_hidden:
            return logits, hiddens
        return logits

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
