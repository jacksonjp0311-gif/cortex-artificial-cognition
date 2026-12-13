"""
cortex_lab.genesis — From-Scratch Custom Transformer Creator & Birth-of-Geometry Lab
====================================================================================
Build, configure, train, diagnose, and export REAL custom PyTorch Transformer models
from pure random weights on a single workstation — while watching the Spectral Thin-Shell
Law (PR/d collapse vs. matched Marchenko-Pastur null, gamma_tail, Tr(G_out) curvature)
EMERGE LIVE FROM STEP 0!

Supported Genesis Presets:
  1. mod_add_grok     : Modular addition (a + b) mod P (classic grokking phase transition!)
  2. parity_count     : Algorithmic symbol / token counting & parity circuit
  3. reverse_seq      : Sequence reversal algorithmic transformer
  4. custom_text_lm   : Train a brand-new miniature character-level GPT LM on ANY custom text corpus!
"""

from __future__ import annotations

import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from cortex_lab.crucible import canonical_sha256
from cortex_lab.spectral import analyze_matrix_mri


def _build_genesis_model_class():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class RMSNorm(nn.Module):
        def __init__(self, d: int, eps: float = 1e-6):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(d))
            self.eps = eps

        def forward(self, x):
            return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight

    class GenesisBlock(nn.Module):
        def __init__(
            self,
            d_model: int,
            n_heads: int,
            mlp_mult: float = 3.0,
            activation: str = "swiglu",
            dropout: float = 0.0,
            architecture: str = "pre_norm",
        ):
            super().__init__()
            self.d_model = d_model
            self.n_heads = n_heads
            self.head_dim = d_model // n_heads
            self.activation = activation
            self.architecture = architecture
            self.norm1 = RMSNorm(d_model)
            self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
            self.o_proj = nn.Linear(d_model, d_model, bias=False)
            self.norm2 = RMSNorm(d_model)
            d_ff = int(round(d_model * mlp_mult))
            if activation == "swiglu":
                self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
                self.up_proj = nn.Linear(d_model, d_ff, bias=False)
                self.down_proj = nn.Linear(d_ff, d_model, bias=False)
            else:
                self.fc1 = nn.Linear(d_model, d_ff, bias=False)
                self.fc2 = nn.Linear(d_ff, d_model, bias=False)
            self.drop = nn.Dropout(dropout)
            if architecture == "post_norm_qk":
                self.q_norm = RMSNorm(self.head_dim)
                self.k_norm = RMSNorm(self.head_dim)
            if architecture == "true_ngpt":
                self.alpha_a = nn.Parameter(torch.full((d_model,), 0.05))
                self.alpha_m = nn.Parameter(torch.full((d_model,), 0.05))

        def _mlp(self, h):
            if self.activation == "swiglu":
                return self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h))
            return self.fc2(F.gelu(self.fc1(h)))

        def forward(self, x):
            B, T, C = x.shape
            if self.architecture == "true_ngpt":
                qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim)
                q = F.normalize(qkv[:, :, 0].transpose(1, 2), dim=-1)
                k = F.normalize(qkv[:, :, 1].transpose(1, 2), dim=-1)
                v = qkv[:, :, 2].transpose(1, 2)
                att = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=math.sqrt(self.head_dim))
                att = att.transpose(1, 2).contiguous().view(B, T, C)
                h_a = F.normalize(self.o_proj(att), dim=-1)
                x = F.normalize(x + torch.abs(self.alpha_a) * (h_a - x), dim=-1)
                h_m = F.normalize(self._mlp(x), dim=-1)
                return F.normalize(x + torch.abs(self.alpha_m) * (h_m - x), dim=-1)
            if self.architecture == "post_norm_qk":
                qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim)
                q = self.q_norm(qkv[:, :, 0].transpose(1, 2))
                k = self.k_norm(qkv[:, :, 1].transpose(1, 2))
                v = qkv[:, :, 2].transpose(1, 2)
                att = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                att = att.transpose(1, 2).contiguous().view(B, T, C)
                x = x + self.drop(self.norm1(self.o_proj(att)))
                return x + self.drop(self.norm2(self._mlp(x)))
            # Default: pre_norm
            h = self.norm1(x)
            qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.head_dim)
            q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
            att = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            att = att.transpose(1, 2).contiguous().view(B, T, C)
            x = x + self.drop(self.o_proj(att))
            return x + self.drop(self._mlp(self.norm2(x)))

    class GenesisTransformer(nn.Module):
        def __init__(
            self,
            vocab_size: int,
            d_model: int = 96,
            n_layers: int = 3,
            n_heads: int = 4,
            max_seq_len: int = 64,
            mlp_mult: float = 3.0,
            activation: str = "swiglu",
            architecture: str = "pre_norm",
        ):
            super().__init__()
            self.architecture = architecture
            self.config = {
                "vocab_size": int(vocab_size),
                "d_model": int(d_model),
                "n_layers": int(n_layers),
                "n_heads": int(n_heads),
                "max_seq_len": int(max_seq_len),
                "mlp_mult": float(mlp_mult),
                "activation": activation,
                "architecture": architecture,
            }
            self.tok_emb = nn.Embedding(vocab_size, d_model)
            self.pos_emb = nn.Embedding(max_seq_len, d_model)
            self.blocks = nn.ModuleList(
                [GenesisBlock(d_model, n_heads, mlp_mult=mlp_mult, activation=activation, architecture=architecture) for _ in range(n_layers)]
            )
            self.norm_f = RMSNorm(d_model)
            self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
            if architecture == "true_ngpt":
                self.logit_scale = nn.Parameter(torch.full((vocab_size,), math.sqrt(d_model)))
                self.normalize_weights_()

        @torch.no_grad()
        def normalize_weights_(self) -> None:
            """Exact unit-sphere row retraction for True nGPT hyperspherical weights."""
            if self.architecture != "true_ngpt":
                return
            self.tok_emb.weight.data = F.normalize(self.tok_emb.weight.data, dim=-1)
            self.pos_emb.weight.data = F.normalize(self.pos_emb.weight.data, dim=-1)
            self.lm_head.weight.data = F.normalize(self.lm_head.weight.data, dim=-1)
            for blk in self.blocks:
                for m in blk.modules():
                    if isinstance(m, nn.Linear):
                        m.weight.data = F.normalize(m.weight.data, dim=-1)

        def forward(self, idx, return_mid_layer: int | None = None):
            B, T = idx.shape
            pos = torch.arange(T, device=idx.device).unsqueeze(0)
            x = self.tok_emb(idx) + self.pos_emb(pos)
            if self.architecture == "true_ngpt":
                x = F.normalize(x, dim=-1)
            mid_state = None
            for li, blk in enumerate(self.blocks):
                x = blk(x)
                if return_mid_layer is not None and li == return_mid_layer:
                    mid_state = x
            if self.architecture == "true_ngpt":
                logits = self.lm_head(x) * torch.abs(self.logit_scale)
            else:
                logits = self.lm_head(self.norm_f(x))
            if return_mid_layer is not None:
                return logits, mid_state
            return logits

        @property
        def param_count(self) -> int:
            return sum(p.numel() for p in self.parameters())

    return GenesisTransformer


def _make_mod_add_dataset(p: int = 53, train_frac: float = 0.50, seed: int = 202616):
    """(a + b) mod P dataset: tokens [a, OP_PLUS, b, OP_EQ] -> target (a + b) % P."""
    import torch

    op_plus = p
    op_eq = p + 1
    vocab_size = p + 2
    pairs = [(a, b) for a in range(p) for b in range(p)]
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(pairs), generator=g).tolist()
    n_tr = int(len(pairs) * train_frac)

    def _pack(idxs):
        xs = torch.tensor([[pairs[i][0], op_plus, pairs[i][1], op_eq] for i in idxs], dtype=torch.long)
        ys = torch.tensor([(pairs[i][0] + pairs[i][1]) % p for i in idxs], dtype=torch.long)
        return xs, ys

    X_tr, y_tr = _pack(perm[:n_tr])
    X_val, y_val = _pack(perm[n_tr:])
    vocab = {str(i): i for i in range(p)}
    vocab["+"] = op_plus
    vocab["="] = op_eq
    return X_tr, y_tr, X_val, y_val, vocab_size, vocab


def _make_reverse_dataset(vocab_n: int = 16, seq_len: int = 5, n_samples: int = 1600, seed: int = 202616):
    """Sequence reversal: [t0, t1, t2, t3, t4, SEP] -> predict t4 (and full reversed sequence)."""
    import torch

    sep = vocab_n
    vocab_size = vocab_n + 1
    g = torch.Generator().manual_seed(seed)
    seqs = torch.randint(0, vocab_n, (n_samples, seq_len), generator=g)
    rev = torch.flip(seqs, dims=[1])
    inp = torch.cat([seqs, torch.full((n_samples, 1), sep, dtype=torch.long), rev[:, :-1]], dim=1)
    tgt = rev
    split = int(n_samples * 0.80)
    vocab = {f"t{i}": i for i in range(vocab_n)}
    vocab["|"] = sep
    return inp[:split], tgt[:split], inp[split:], tgt[split:], vocab_size, vocab


def _make_custom_text_dataset(corpus: str, block_size: int = 32):
    import torch

    text = corpus.strip()
    if len(text) < block_size + 8:
        text = (text + "\n") * ((block_size + 40) // max(len(text), 1) + 2)
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    xs, ys = [], []
    stride = max(1, (len(data) - block_size - 1) // 600)
    for i in range(0, len(data) - block_size - 1, stride):
        xs.append(data[i : i + block_size])
        ys.append(data[i + 1 : i + block_size + 1])
    X = torch.stack(xs)
    Y = torch.stack(ys)
    split = max(1, int(len(X) * 0.85))
    return X[:split], Y[:split], X[split:], Y[split:], len(chars), stoi


def project_riemannian_kfac_grads(proj_map: dict[str, tuple[Any, Any, Any]], *, riemannian_tangent: bool = True) -> None:
    """
    Foundational v22.0 Riemannian Bilateral K-FAC gradient projector for hyperspherical / Euclidean weights.
    `proj_map`: `{name: (linear_module, U_in_basis, V_out_basis)}`.
    Applies exact bilateral nullspace projection `(I - V V^T) G (I - U U^T)` and, when
    `riemannian_tangent=True`, projects onto the unit-sphere row tangent plane `g - <g, w> w`.
    """
    import torch

    with torch.no_grad():
        for mod, U, V in proj_map.values():
            if mod.weight.grad is None:
                continue
            g = mod.weight.grad
            if V is not None:
                g.sub_(V @ (V.T @ g))
            if U is not None:
                g.sub_((g @ U) @ U.T)
            if riemannian_tangent:
                w = mod.weight.data
                g.sub_((g * w).sum(dim=-1, keepdim=True) * w)
                if V is not None:
                    g.sub_(V @ (V.T @ g))
                if U is not None:
                    g.sub_((g @ U) @ U.T)


def train_genesis_model(
    *,
    name: str = "Genesis-Mod53",
    task: str = "mod_add_grok",  # "mod_add_grok" | "reverse_seq" | "custom_text_lm"
    architecture: str = "pre_norm",  # "pre_norm" | "post_norm_qk" | "true_ngpt"
    d_model: int = 96,
    n_layers: int = 2,
    n_heads: int = 4,
    activation: str = "swiglu",
    steps: int = 600,
    lr: float = 1.5e-3,
    weight_decay: float = 0.8,
    modulus: int = 53,
    custom_corpus: str = "",
    mri_every: int = 50,
    save_dir: Path | None = None,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
    seed: int = 202616,
) -> dict[str, Any]:
    """
    Build a brand-new Transformer from pure random weights and train it while capturing
    FULL-RANK Spectral MRI telemetry (PR/d, Matched Random Null Ratio, gamma_head/tail, Tr(G_out))
    at Step 0 and every `mri_every` steps!
    """
    import numpy as np
    import torch
    import torch.nn.functional as F

    t0 = time.perf_counter()
    torch.manual_seed(seed)
    GenesisTransformer = _build_genesis_model_class()

    if task == "mod_add_grok":
        X_tr, y_tr, X_val, y_val, vocab_size, vocab = _make_mod_add_dataset(p=modulus, train_frac=0.50, seed=seed)
        max_seq = 8
        is_last_tok_cls = True
    elif task == "reverse_seq":
        X_tr, y_tr, X_val, y_val, vocab_size, vocab = _make_reverse_dataset(seed=seed)
        max_seq = int(X_tr.shape[1]) + 2
        is_last_tok_cls = False
    else:
        default_text = (
            custom_corpus
            or "CORTEX glass-box geometry: neural memory concentrates into a spectral thin shell while orthogonal space stays open for continual learning.\n" * 18
        )
        X_tr, y_tr, X_val, y_val, vocab_size, vocab = _make_custom_text_dataset(default_text, block_size=32)
        max_seq = 40
        is_last_tok_cls = False

    model = GenesisTransformer(
        vocab_size=vocab_size,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        max_seq_len=max_seq,
        activation=activation,
        architecture=architecture,
    )
    mid_layer = n_layers - 1
    eff_wd = 0.0 if architecture == "true_ngpt" else weight_decay
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=eff_wd, betas=(0.9, 0.98))

    # Full-rank probe set strictly N > d_model (or full validation/train union)
    X_mri_probe = torch.cat([X_tr, X_val], dim=0)
    if X_mri_probe.shape[0] > max(512, d_model * 4):
        X_mri_probe = X_mri_probe[: max(512, d_model * 4)]

    def _snapshot(step_num: int) -> dict[str, Any]:
        model.eval()
        with torch.inference_mode():
            if is_last_tok_cls:
                l_tr = model(X_tr)[:, -1, :]
                l_va = model(X_val)[:, -1, :]
                tr_loss = float(F.cross_entropy(l_tr, y_tr).item())
                va_loss = float(F.cross_entropy(l_va, y_val).item())
                tr_acc = float((l_tr.argmax(dim=-1) == y_tr).float().mean().item())
                va_acc = float((l_va.argmax(dim=-1) == y_val).float().mean().item())
            else:
                l_tr = model(X_tr)
                l_va = model(X_val)
                sl = y_tr.shape[1]
                l_tr_s = l_tr[:, -sl:, :]
                l_va_s = l_va[:, -sl:, :]
                tr_loss = float(F.cross_entropy(l_tr_s.reshape(-1, vocab_size), y_tr.reshape(-1)).item())
                va_loss = float(F.cross_entropy(l_va_s.reshape(-1, vocab_size), y_val.reshape(-1)).item())
                tr_acc = float((l_tr_s.argmax(dim=-1) == y_tr).float().mean().item())
                va_acc = float((l_va_s.argmax(dim=-1) == y_val).float().mean().item())

            _, mid_h = model(X_mri_probe, return_mid_layer=mid_layer)
            H_end = mid_h[:, -1, :].detach().float().cpu().numpy()

        mri = analyze_matrix_mri(H_end, seed=seed + step_num, compute_cv=False)

        # Measure mid-layer output-gradient curvature Tr(G_out) on a probe slice
        model.zero_grad(set_to_none=True)
        _, mid_g = model(X_val[: min(64, len(X_val))], return_mid_layer=mid_layer)
        mid_g.retain_grad()
        logits_g = model.lm_head(mid_g) * torch.abs(model.logit_scale) if architecture == "true_ngpt" else model.lm_head(model.norm_f(mid_g))
        if is_last_tok_cls:
            loss_g = F.cross_entropy(logits_g[:, -1, :], y_val[: min(64, len(y_val))])
        else:
            sl = y_val.shape[1]
            loss_g = F.cross_entropy(logits_g[:, -sl:, :].reshape(-1, vocab_size), y_val[: min(64, len(y_val))].reshape(-1))
        loss_g.backward()
        tr_g_out = float(mid_g.grad.detach().float().pow(2).sum(dim=-1).mean().item()) if mid_g.grad is not None else 0.0
        model.zero_grad(set_to_none=True)

        snap = {
            "step": int(step_num),
            "train_loss": round(tr_loss, 4),
            "val_loss": round(va_loss, 4),
            "train_acc": round(tr_acc, 4),
            "val_acc": round(va_acc, 4),
            "pr": mri["real"]["pr"],
            "pr_over_d": mri["real"]["pr_over_d"],
            "null_pr": mri["null"]["pr"],
            "pr_tightness_vs_null": mri["pr_tightness_vs_null"],
            "k_95": mri["real"]["k_95"],
            "k95_over_d": mri["real"]["k95_over_d"],
            "gamma_head": mri["real"]["gamma_head_2_64"]["gamma"],
            "gamma_tail": mri["real"]["gamma_tail"]["gamma"],
            "tr_g_out": round(tr_g_out, 6),
            "strictly_full_rank": mri["strictly_full_rank"],
        }
        model.train()
        return snap

    trajectory: list[dict[str, Any]] = []
    snap0 = _snapshot(0)
    trajectory.append(snap0)
    if progress_cb is not None:
        progress_cb(snap0)

    batch_size = min(256, len(X_tr))
    rng = np.random.default_rng(seed)

    for step_i in range(1, steps + 1):
        model.train()
        opt.zero_grad()
        if batch_size >= len(X_tr):
            xb, yb = X_tr, y_tr
        else:
            idx = rng.choice(len(X_tr), size=batch_size, replace=False)
            xb, yb = X_tr[idx], y_tr[idx]
        logits = model(xb)
        if is_last_tok_cls:
            loss = F.cross_entropy(logits[:, -1, :], yb)
        else:
            sl = yb.shape[1]
            loss = F.cross_entropy(logits[:, -sl:, :].reshape(-1, vocab_size), yb.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if architecture == "true_ngpt":
            model.normalize_weights_()

        if step_i % mri_every == 0 or step_i == steps:
            snap = _snapshot(step_i)
            trajectory.append(snap)
            if progress_cb is not None:
                progress_cb(snap)

    # Generate a quick human-readable sample from the newly born model!
    sample_output = ""
    model.eval()
    with torch.inference_mode():
        if task == "mod_add_grok":
            a_t, b_t = int(X_val[0, 0].item()), int(X_val[0, 2].item())
            pred_t = int(model(X_val[:1])[:, -1, :].argmax(dim=-1).item())
            true_t = int(y_val[0].item())
            sample_output = f"Unseen test: ({a_t} + {b_t}) mod {modulus} -> Predicted {pred_t} (True {true_t})"
        elif task == "custom_text_lm":
            itos = {v: k for k, v in vocab.items()}
            ctx = X_tr[0:1, :16].clone()
            for _ in range(48):
                l_next = model(ctx[:, -32:])[:, -1, :]
                nxt = l_next.argmax(dim=-1, keepdim=True)
                ctx = torch.cat([ctx, nxt], dim=1)
            sample_output = "".join(itos.get(int(t), "") for t in ctx[0].tolist())
        else:
            pred_seq = model(X_val[:1])[:, -y_val.shape[1] :, :].argmax(dim=-1)[0].tolist()
            sample_output = f"Unseen reverse pred={pred_seq} vs true={y_val[0].tolist()}"

    saved_ckpt_path = None
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        safe_slug = "".join(c if c.isalnum() or c in "-_" else "_" for c in name.lower())
        ckpt_file = save_dir / f"{safe_slug}.pt"
        torch.save(
            {
                "name": name,
                "task": task,
                "config": model.config,
                "vocab": vocab,
                "state_dict": model.state_dict(),
                "trajectory": trajectory,
            },
            ckpt_file,
        )
        saved_ckpt_path = str(ckpt_file)

    first, last = trajectory[0], trajectory[-1]
    pr_collapse_ratio = round(first["pr"] / max(last["pr"], 1e-6), 2)

    report = {
        "schema_version": "cortex_genesis_v16",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "name": name,
        "task": task,
        "config": model.config,
        "param_count": model.param_count,
        "mid_layer_monitored": mid_layer,
        "n_mri_probes": int(X_mri_probe.shape[0]),
        "strictly_full_rank": bool(X_mri_probe.shape[0] > d_model),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "step0_pr": first["pr"],
        "step0_pr_over_d": first["pr_over_d"],
        "final_pr": last["pr"],
        "final_pr_over_d": last["pr_over_d"],
        "final_tightness_vs_null": last["pr_tightness_vs_null"],
        "pr_birth_collapse_factor": pr_collapse_ratio,
        "final_train_acc": last["train_acc"],
        "final_val_acc": last["val_acc"],
        "sample_output": sample_output,
        "saved_checkpoint": saved_ckpt_path,
        "trajectory": trajectory,
    }
    report["sha256"] = canonical_sha256(report)
    return report
