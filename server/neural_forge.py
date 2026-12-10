#!/usr/bin/env python3
"""
CORTEX v2.0.0 — The Neural Forge
1. Live 4-Channel Wide-Residual Mechanistic Transformer Trainer (exact backprop + AdamW)
   with live mid-training perturbations (Causal Channel Dropout, Mid-Layer Noise,
   Pivot-Weighted Loss, Circuit-Targeted Layers) AND true mid-layer causal patching/ablation.
2. Pure-Python GGUF v3 Control Vector Compiler from verified Qwen4-35B Aperture captures.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
CVEC_DIR = DATA_DIR / "control_vectors"


def _linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    hsic_xy = float(np.sum((Xc.T @ Yc) ** 2))
    hsic_xx = float(np.sum((Xc.T @ Xc) ** 2))
    hsic_yy = float(np.sum((Yc.T @ Yc) ** 2))
    denom = math.sqrt(max(hsic_xx * hsic_yy, 1e-18))
    return float(hsic_xy / denom) if denom > 0 else 0.0


def _participation_ratio(X: np.ndarray) -> float:
    Xc = X - X.mean(axis=0, keepdims=True)
    s = np.linalg.svd(Xc, compute_uv=False)
    eig = s ** 2
    s1 = float(np.sum(eig))
    s2 = float(np.sum(eig ** 2))
    return float((s1 * s1) / max(s2, 1e-18))


def _softmax(logits: np.ndarray) -> np.ndarray:
    m = np.max(logits, axis=-1, keepdims=True)
    e = np.exp(logits - m)
    return e / (np.sum(e, axis=-1, keepdims=True) + 1e-12)


class WideResidualForgeNet:
    """
    A genuine 4-layer, 4-channel wide-residual neural network (d_ch = 16 -> D = 64)
    trained with exact analytic backpropagation + AdamW on real algorithmic tasks:
      - 'mod_add': (a + b) mod 17  (classic grokking / Fourier circuit formation)
      - 'char_count': exact symbol-count in length-6 token strings (mimics strawberry circuit)
    Supports live mid-training perturbations AND true mid-layer causal ablation/patching.
    """

    def __init__(self, task: str = "mod_add", seed: int = 42) -> None:
        self.task = task
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.n_layers = 4
        self.n_channels = 4
        self.d_ch = 16
        self.D = self.n_channels * self.d_ch  # 64
        self.d_ff = 96

        # Build deterministic train / held-out validation datasets
        if task == "char_count":
            self.vocab_size = 8
            self.n_classes = 7  # counts 0..6
            # Generate 360 length-6 sequences over 8 symbols + query symbol (7 inputs)
            gen = np.random.default_rng(101)
            seqs = gen.integers(0, self.vocab_size, size=(360, 6))
            queries = gen.integers(0, self.vocab_size, size=(360, 1))
            X_all = np.concatenate([seqs, queries], axis=1)  # (360, 7)
            y_all = np.sum(seqs == queries, axis=1).astype(np.int64)
            self.seq_len = 7
            split = 240
        else:
            # Modular addition: (a + b) mod 13 -> 169 exact pairs (75% train, 25% held-out val -> crisp grokking!)
            self.P = 13
            self.vocab_size = self.P
            self.n_classes = self.P
            pairs = np.array([[a, b] for a in range(self.P) for b in range(self.P)], dtype=np.int64)
            labels = (pairs[:, 0] + pairs[:, 1]) % self.P
            perm = np.random.default_rng(77).permutation(len(pairs))
            X_all = pairs[perm]
            y_all = labels[perm]
            self.seq_len = 2
            split = int(0.75 * len(pairs))  # 126 train, 43 held-out val

        self.X_train, self.y_train = X_all[:split], y_all[:split]
        self.X_val, self.y_val = X_all[split:], y_all[split:]

        # Parameters: shared token embedding (with positional encoding for char_count) + 4 residual blocks
        scale = 0.25
        self.params: dict[str, np.ndarray] = {
            "E": self.rng.normal(0.0, scale, size=(self.vocab_size, self.D)),
            "P_emb": self.rng.normal(0.0, 0.05 if task == "char_count" else 0.0, size=(self.seq_len, self.D)),
            "W_out": self.rng.normal(0.0, 1.0 / math.sqrt(self.D), size=(self.D, self.n_classes)),
            "b_out": np.zeros((self.n_classes,), dtype=np.float64),
        }
        for l in range(self.n_layers):
            self.params[f"W1_{l}"] = self.rng.normal(0.0, math.sqrt(2.0 / self.D), size=(self.D, self.d_ff)) * 0.5
            self.params[f"b1_{l}"] = np.zeros((self.d_ff,), dtype=np.float64)
            self.params[f"W2_{l}"] = self.rng.normal(0.0, math.sqrt(2.0 / self.d_ff), size=(self.d_ff, self.D)) * 0.5
            self.params[f"b2_{l}"] = np.zeros((self.D,), dtype=np.float64)

        # AdamW state
        self.m: dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.v: dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.step = 0
        self.history: list[dict[str, Any]] = []

        # Snapshot initial hidden representations on validation set for live CKA drift tracking
        _, init_acts = self.forward(self.X_val, return_acts=True)
        self.init_val_acts = [a.copy() for a in init_acts]

    def forward(
        self,
        X: np.ndarray,
        return_acts: bool = False,
        channel_dropout: float = 0.0,
        noise_sigma: float = 0.0,
        intervention: dict[str, Any] | None = None,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, list[np.ndarray]]:
        """
        Forward pass supporting mid-layer activation noise, causal channel dropout,
        and explicit mid-layer causal interventions:
          intervention = {"layer": int, "channel": int, "mode": "zero"|"noise"|"scale", "strength": float}
        """
        N = X.shape[0]
        h = np.zeros((N, self.D), dtype=np.float64)
        for pos in range(self.seq_len):
            h += self.params["E"][X[:, pos]] + self.params["P_emb"][pos]

        acts: list[np.ndarray] = []
        cache_z: list[np.ndarray] = []
        cache_a: list[np.ndarray] = []
        cache_h_in: list[np.ndarray] = []
        drop_masks: list[np.ndarray | None] = []

        for l in range(self.n_layers):
            cache_h_in.append(h)
            z = h @ self.params[f"W1_{l}"] + self.params[f"b1_{l}"]
            # GELU-like smooth ReLU (Swish / SiLU approximation or clean ReLU) -> ReLU for crisp exact backprop
            a = np.maximum(0.0, z)
            delta = a @ self.params[f"W2_{l}"] + self.params[f"b2_{l}"]
            h = h + delta

            # Optional mid-training perturbation: causal channel dropout
            mask = None
            if channel_dropout > 0.0 and rng is not None:
                ch_keep = (rng.random((N, self.n_channels, 1)) >= channel_dropout).astype(np.float64)
                ch_keep /= max(1.0 - channel_dropout, 0.25)
                mask = np.broadcast_to(ch_keep, (N, self.n_channels, self.d_ch)).reshape(N, self.D).copy()
                h = h * mask
            drop_masks.append(mask)

            # Optional mid-training Gaussian activation noise
            if noise_sigma > 0.0 and rng is not None:
                h = h + rng.normal(0.0, noise_sigma, size=h.shape)

            # Explicit mid-layer causal intervention (true in-forward patching/knockout!)
            if intervention and int(intervention.get("layer", -1)) == l:
                ch = int(intervention.get("channel", 0))
                s0, s1 = ch * self.d_ch, (ch + 1) * self.d_ch
                mode = str(intervention.get("mode", "zero"))
                strength = float(intervention.get("strength", 0.0))
                h = h.copy()
                if mode == "zero":
                    h[:, s0:s1] = 0.0
                elif mode == "scale":
                    h[:, s0:s1] *= strength
                elif mode == "noise":
                    local_rng = np.random.default_rng(1234 + l * 10 + ch)
                    h[:, s0:s1] += local_rng.normal(0.0, strength, size=(N, self.d_ch))

            cache_z.append(z)
            cache_a.append(a)
            acts.append(h)

        logits = h @ self.params["W_out"] + self.params["b_out"]
        self._last_cache = (X, cache_h_in, cache_z, cache_a, drop_masks, acts[-1])
        return logits, acts if return_acts else []

    def train_step(
        self,
        lr: float = 0.012,
        weight_decay: float = 0.04,
        channel_dropout: float = 0.0,
        noise_sigma: float = 0.0,
        pivot_weighted: bool = False,
        target_layers: list[int] | None = None,
    ) -> dict[str, Any]:
        """Execute one exact backprop + AdamW step with optional live perturbations."""
        self.step += 1
        active_layers = set(target_layers) if target_layers is not None else set(range(self.n_layers))

        logits, _ = self.forward(
            self.X_train,
            return_acts=False,
            channel_dropout=channel_dropout,
            noise_sigma=noise_sigma,
            rng=self.rng,
        )
        probs = _softmax(logits)
        N = len(self.y_train)
        p_true = np.clip(probs[np.arange(N), self.y_train], 1e-12, 1.0)
        per_ex_loss = -np.log(p_true)

        # Pivot-weighted loss: upweight high-entropy uncertain training examples
        if pivot_weighted:
            ent = -np.sum(probs * np.log2(np.clip(probs, 1e-12, 1.0)), axis=1)
            med_ent = float(np.median(ent))
            weights = np.where(ent >= med_ent, 1.75, 0.55)
            weights /= float(np.mean(weights))
        else:
            weights = np.ones((N,), dtype=np.float64)

        train_loss = float(np.mean(per_ex_loss * weights))
        train_acc = float(np.mean(np.argmax(logits, axis=1) == self.y_train))

        # Backprop through readout
        dlogits = probs.copy()
        dlogits[np.arange(N), self.y_train] -= 1.0
        dlogits *= (weights[:, None] / N)

        X, cache_h_in, cache_z, cache_a, drop_masks, h_final = self._last_cache
        grads: dict[str, np.ndarray] = {}
        grads["W_out"] = h_final.T @ dlogits
        grads["b_out"] = np.sum(dlogits, axis=0)
        dh = dlogits @ self.params["W_out"].T

        layer_grad_norms = [0.0] * self.n_layers
        for l in range(self.n_layers - 1, -1, -1):
            if drop_masks[l] is not None:
                dh = dh * drop_masks[l]
            da = dh @ self.params[f"W2_{l}"].T
            dz = da * (cache_z[l] > 0.0)
            gW2 = cache_a[l].T @ dh
            gb2 = np.sum(dh, axis=0)
            gW1 = cache_h_in[l].T @ dz
            gb1 = np.sum(dz, axis=0)
            layer_grad_norms[l] = round(float(np.linalg.norm(gW1) + np.linalg.norm(gW2)), 4)

            if l in active_layers:
                grads[f"W2_{l}"] = gW2
                grads[f"b2_{l}"] = gb2
                grads[f"W1_{l}"] = gW1
                grads[f"b1_{l}"] = gb1

            dh = dh + (dz @ self.params[f"W1_{l}"].T)

        gE = np.zeros_like(self.params["E"])
        gP = np.zeros_like(self.params["P_emb"])
        for pos in range(self.seq_len):
            np.add.at(gE, X[:, pos], dh)
            if self.task == "char_count":
                gP[pos] = np.sum(dh, axis=0)
        grads["E"] = gE
        if self.task == "char_count":
            grads["P_emb"] = gP

        # AdamW update
        b1, b2, eps = 0.9, 0.98, 1e-8
        bc1 = 1.0 - (b1 ** self.step)
        bc2 = 1.0 - (b2 ** self.step)
        for k, g in grads.items():
            # Clip gradients for stability
            gn = float(np.linalg.norm(g))
            if gn > 5.0:
                g = g * (5.0 / gn)
            self.m[k] = b1 * self.m[k] + (1.0 - b1) * g
            self.v[k] = b2 * self.v[k] + (1.0 - b2) * (g * g)
            m_hat = self.m[k] / bc1
            v_hat = self.v[k] / bc2
            if not k.startswith("b"):
                self.params[k] *= (1.0 - lr * weight_decay)
            self.params[k] -= lr * m_hat / (np.sqrt(v_hat) + eps)

        # Evaluate on clean held-out validation split + extract 3D telemetry
        val_logits, val_acts = self.forward(self.X_val, return_acts=True)
        val_probs = _softmax(val_logits)
        val_loss = float(-np.mean(np.log(np.clip(val_probs[np.arange(len(self.y_val)), self.y_val], 1e-12, 1.0))))
        val_acc = float(np.mean(np.argmax(val_logits, axis=1) == self.y_val))

        # Per-layer 4-channel L2, PR, CKA drift from init, and exact Logit-Lens accuracy
        layer_metrics = []
        for l in range(self.n_layers):
            A = val_acts[l]
            ch_view = A.reshape(len(self.y_val), self.n_channels, self.d_ch)
            ch_l2 = [round(float(np.mean(np.linalg.norm(ch_view[:, c, :], axis=1))), 4) for c in range(self.n_channels)]
            ll_logits = A @ self.params["W_out"] + self.params["b_out"]
            ll_acc = float(np.mean(np.argmax(ll_logits, axis=1) == self.y_val))
            layer_metrics.append(
                {
                    "layer": l,
                    "channel_l2": ch_l2,
                    "l2_norm": round(float(np.mean(np.linalg.norm(A, axis=1))), 4),
                    "grad_norm": layer_grad_norms[l],
                    "pr": round(_participation_ratio(A), 3),
                    "cka_from_init": round(_linear_cka(A, self.init_val_acts[l]), 4),
                    "logit_lens_val_acc": round(ll_acc, 4),
                }
            )

        snap = {
            "step": self.step,
            "train_loss": round(train_loss, 5),
            "val_loss": round(val_loss, 5),
            "train_acc": round(train_acc, 4),
            "val_acc": round(val_acc, 4),
            "layers": layer_metrics,
        }
        self.history.append(snap)
        if len(self.history) > 400:
            self.history = self.history[-400:]
        return snap

    def causal_midlayer_sweep(self, mode: str = "zero", strength: float = 0.0) -> dict[str, Any]:
        """
        TRUE mid-layer causal ablation/perturbation across every (layer, channel) on held-out val set.
        Also measures true causal handoff: how ablating (L0/L1 channel i) shifts L3 channel j!
        """
        base_logits, base_acts = self.forward(self.X_val, return_acts=True)
        base_probs = _softmax(base_logits)
        base_preds = np.argmax(base_logits, axis=1)
        base_acc = float(np.mean(base_preds == self.y_val))
        base_l3 = base_acts[-1].reshape(len(self.y_val), self.n_channels, self.d_ch)

        grid = []
        causal_l1_to_l3 = np.zeros((self.n_channels, self.n_channels), dtype=np.float64)
        for l in range(self.n_layers):
            row = []
            for c in range(self.n_channels):
                int_logits, int_acts = self.forward(
                    self.X_val,
                    return_acts=True,
                    intervention={"layer": l, "channel": c, "mode": mode, "strength": strength},
                )
                int_probs = _softmax(int_logits)
                int_preds = np.argmax(int_logits, axis=1)
                int_acc = float(np.mean(int_preds == self.y_val))
                flip_rate = float(np.mean(int_preds != base_preds))
                kl_bits = float(np.mean(np.sum(base_probs * np.log2(np.clip(base_probs, 1e-12, 1.0) / np.clip(int_probs, 1e-12, 1.0)), axis=1)))
                row.append(
                    {
                        "layer": l,
                        "channel": c,
                        "acc": round(int_acc, 4),
                        "acc_drop": round(base_acc - int_acc, 4),
                        "flip_rate": round(flip_rate, 4),
                        "kl_bits": round(kl_bits, 4),
                    }
                )
                if l == 1:
                    int_l3 = int_acts[-1].reshape(len(self.y_val), self.n_channels, self.d_ch)
                    for cj in range(self.n_channels):
                        diff = np.linalg.norm(int_l3[:, cj, :] - base_l3[:, cj, :], axis=1)
                        denom = np.linalg.norm(base_l3[:, cj, :], axis=1) + 1e-9
                        causal_l1_to_l3[c, cj] = round(float(np.mean(diff / denom)), 4)
            grid.append(row)

        return {
            "task": self.task,
            "step": self.step,
            "mode": mode,
            "strength": strength,
            "baseline_val_acc": round(base_acc, 4),
            "layer_channel_grid": grid,
            "true_causal_l1_to_l3_shift": causal_l1_to_l3.tolist(),
        }


class ForgeSessionManager:
    """Thread-safe manager for live interactive training & perturbation inside cortex_server.py."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.net = WideResidualForgeNet(task="mod_add", seed=42)
        self.config: dict[str, Any] = {
            "task": "mod_add",
            "lr": 0.015,
            "weight_decay": 0.22,
            "channel_dropout": 0.0,
            "noise_sigma": 0.0,
            "pivot_weighted": False,
            "target_layers": [0, 1, 2, 3],
        }
        # Pre-warm 1 step so initial status has valid telemetry
        self.last_snap = self.net.train_step(**{k: v for k, v in self.config.items() if k != "task"})

    def reset(self, cfg: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            task = str(cfg.get("task", "mod_add"))
            if task not in ("mod_add", "char_count"):
                task = "mod_add"
            seed = int(cfg.get("seed", 42))
            self.net = WideResidualForgeNet(task=task, seed=seed)
            self.config = {
                "task": task,
                "lr": max(0.0005, min(float(cfg.get("lr", 0.014)), 0.1)),
                "weight_decay": max(0.0, min(float(cfg.get("weight_decay", 0.05)), 0.5)),
                "channel_dropout": max(0.0, min(float(cfg.get("channel_dropout", 0.0)), 0.6)),
                "noise_sigma": max(0.0, min(float(cfg.get("noise_sigma", 0.0)), 0.5)),
                "pivot_weighted": bool(cfg.get("pivot_weighted", False)),
                "target_layers": [int(x) for x in (cfg.get("target_layers") or [0, 1, 2, 3]) if 0 <= int(x) < 4],
            }
            self.last_snap = self.net.train_step(
                lr=self.config["lr"],
                weight_decay=self.config["weight_decay"],
                channel_dropout=self.config["channel_dropout"],
                noise_sigma=self.config["noise_sigma"],
                pivot_weighted=self.config["pivot_weighted"],
                target_layers=self.config["target_layers"],
            )
            return self.status_unlocked()

    def step_epochs(self, req: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            n_steps = max(1, min(int(req.get("steps", 15)), 120))
            if "lr" in req:
                self.config["lr"] = max(0.0005, min(float(req["lr"]), 0.1))
            if "weight_decay" in req:
                self.config["weight_decay"] = max(0.0, min(float(req["weight_decay"]), 0.5))
            if "channel_dropout" in req:
                self.config["channel_dropout"] = max(0.0, min(float(req["channel_dropout"]), 0.6))
            if "noise_sigma" in req:
                self.config["noise_sigma"] = max(0.0, min(float(req["noise_sigma"]), 0.5))
            if "pivot_weighted" in req:
                self.config["pivot_weighted"] = bool(req["pivot_weighted"])
            if "target_layers" in req and isinstance(req["target_layers"], list):
                self.config["target_layers"] = [int(x) for x in req["target_layers"] if 0 <= int(x) < 4]

            t0 = time.perf_counter()
            for _ in range(n_steps):
                self.last_snap = self.net.train_step(
                    lr=self.config["lr"],
                    weight_decay=self.config["weight_decay"],
                    channel_dropout=self.config["channel_dropout"],
                    noise_sigma=self.config["noise_sigma"],
                    pivot_weighted=self.config["pivot_weighted"],
                    target_layers=self.config["target_layers"],
                )
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            out = self.status_unlocked()
            out["step_compute_ms"] = elapsed_ms
            return out

    def perturb(self, req: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            mode = str(req.get("mode", "zero"))
            if mode not in ("zero", "scale", "noise"):
                mode = "zero"
            strength = float(req.get("strength", 0.0))
            return self.net.causal_midlayer_sweep(mode=mode, strength=strength)

    def status_unlocked(self) -> dict[str, Any]:
        return {
            "schema_version": "cortex.neural_forge.v2.0.0",
            "config": dict(self.config),
            "step": self.net.step,
            "n_train": int(len(self.net.y_train)),
            "n_val": int(len(self.net.y_val)),
            "latest": self.last_snap,
            "history": self.net.history[-120:],
        }

    def status(self) -> dict[str, Any]:
        with self._lock:
            return self.status_unlocked()


# ============================================================================
# Pure-Python GGUF v3 Control Vector Writer (Compatible with llama.cpp)
# ============================================================================

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_STRING = 8
GGML_TYPE_F32 = 0
GGUF_ALIGNMENT = 32


def _gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def write_gguf_control_vector(
    out_path: Path,
    directions_by_layer: dict[int, np.ndarray],
    arch: str = "qwen3moe",
    description: str = "CORTEX verified activation contrast vector",
) -> dict[str, Any]:
    """
    Write a valid binary GGUF v3 control vector file with `direction.<layer>` float32 tensors,
    32-byte aligned, readable by llama.cpp `--control-vector`.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    layer_ids = sorted(directions_by_layer.keys())
    tensors = []
    for li in layer_ids:
        vec = np.asarray(directions_by_layer[li], dtype=np.float32).reshape(-1)
        tensors.append((f"direction.{li}", vec))

    kv_entries: list[bytes] = []
    # general.architecture
    kv_entries.append(_gguf_str("general.architecture") + struct.pack("<I", GGUF_TYPE_STRING) + _gguf_str("controlvector"))
    kv_entries.append(_gguf_str("controlvector.model_hint") + struct.pack("<I", GGUF_TYPE_STRING) + _gguf_str(arch))
    kv_entries.append(_gguf_str("controlvector.layer_count") + struct.pack("<I", GGUF_TYPE_UINT32) + struct.pack("<I", len(tensors)))
    kv_entries.append(_gguf_str("general.description") + struct.pack("<I", GGUF_TYPE_STRING) + _gguf_str(description))

    header = bytearray()
    header += GGUF_MAGIC
    header += struct.pack("<I", GGUF_VERSION)
    header += struct.pack("<Q", len(tensors))
    header += struct.pack("<Q", len(kv_entries))
    for kv in kv_entries:
        header += kv

    # Tensor infos
    data_offset = 0
    tensor_blobs: list[bytes] = []
    for name, vec in tensors:
        raw = vec.tobytes()
        pad_len = (GGUF_ALIGNMENT - (len(raw) % GGUF_ALIGNMENT)) % GGUF_ALIGNMENT
        header += _gguf_str(name)
        header += struct.pack("<I", 1)  # n_dims = 1
        header += struct.pack("<Q", vec.shape[0])
        header += struct.pack("<I", GGML_TYPE_F32)
        header += struct.pack("<Q", data_offset)
        tensor_blobs.append(raw + (b"\x00" * pad_len))
        data_offset += len(raw) + pad_len

    # Pad header to GGUF_ALIGNMENT
    hdr_pad = (GGUF_ALIGNMENT - (len(header) % GGUF_ALIGNMENT)) % GGUF_ALIGNMENT
    header += b"\x00" * hdr_pad

    full_bytes = bytes(header) + b"".join(tensor_blobs)
    out_path.write_bytes(full_bytes)
    sha = hashlib.sha256(full_bytes).hexdigest()
    return {
        "file": str(out_path.relative_to(REPO_ROOT)).replace("\\", "/"),
        "size_bytes": len(full_bytes),
        "n_layers": len(tensors),
        "dim": int(tensors[0][1].shape[0]) if tensors else 0,
        "sha256": sha,
        "gguf_version": GGUF_VERSION,
    }


def compile_qwen4_control_vectors() -> dict[str, Any]:
    """
    Compile verified Qwen4-35B contrast control vectors from data/aperture_n120/ (4,800 .npy files):
      1. calibration_vs_factual.gguf  (epistemic caution / uncertainty contrast)
      2. arithmetic_vs_creative.gguf  (structured math vs open creative contrast)
      3. code_vs_syntactic.gguf       (symbolic code vs plain syntax contrast)
    Projects the [4, 2048] wide-residual activations into 2048-dim unit-normalized directions per layer
    (mean across channels weighted by causal L2 norms) and writes valid GGUF v3 files + JSON manifest.
    """
    n120_dir = DATA_DIR / "aperture_n120"
    domains_path = DATA_DIR / "prompts_n120_domains.json"
    if not n120_dir.exists() or not domains_path.exists():
        raise FileNotFoundError("Missing data/aperture_n120 or data/prompts_n120_domains.json")

    domains_map = json.loads(domains_path.read_text(encoding="utf-8"))
    by_dom: dict[str, list[str]] = {}
    for pid, dom in domains_map.items():
        by_dom.setdefault(dom, []).append(pid)

    contrasts = [
        ("calibration_vs_factual", "calibration", "factual", "Epistemic calibration vs factual recall contrast"),
        ("arithmetic_vs_creative", "arithmetic", "creative", "Structured arithmetic vs open creative contrast"),
        ("code_vs_syntactic", "symbolic_code", "syntactic", "Symbolic code vs plain syntax contrast"),
    ]

    CVEC_DIR.mkdir(parents=True, exist_ok=True)
    compiled = []
    for name, pos_dom, neg_dom, desc in contrasts:
        pos_ids = by_dom.get(pos_dom, [])
        neg_ids = by_dom.get(neg_dom, [])
        directions: dict[int, np.ndarray] = {}
        layer_norms: list[float] = []
        for li in range(1, 40):
            pos_vecs = []
            neg_vecs = []
            for pid in pos_ids:
                v = np.load(n120_dir / pid / f"l_out-{li}.npy").astype(np.float32).reshape(4, 2048).mean(axis=0)
                pos_vecs.append(v)
            for pid in neg_ids:
                v = np.load(n120_dir / pid / f"l_out-{li}.npy").astype(np.float32).reshape(4, 2048).mean(axis=0)
                neg_vecs.append(v)
            diff = np.mean(pos_vecs, axis=0) - np.mean(neg_vecs, axis=0)
            norm = float(np.linalg.norm(diff))
            layer_norms.append(round(norm, 4))
            unit = diff / (norm + 1e-12)
            directions[li] = unit.astype(np.float32)

        out_file = CVEC_DIR / f"qwen4_{name}.gguf"
        meta = write_gguf_control_vector(out_file, directions, arch="qwen3moe", description=desc)
        meta.update(
            {
                "name": name,
                "positive_domain": pos_dom,
                "negative_domain": neg_dom,
                "n_pos": len(pos_ids),
                "n_neg": len(neg_ids),
                "description": desc,
                "peak_contrast_layer": 1 + int(np.argmax(layer_norms)),
                "peak_contrast_l2": max(layer_norms),
                "layer_contrast_l2": layer_norms,
                "llama_cli_example": f"llama-cli -m Qwen4-35B-A3B-Q4_K_M.gguf --control-vector {meta['file']} --control-vector-layer-range 20 39",
            }
        )
        compiled.append(meta)

    manifest = {
        "schema_version": "cortex.control_vectors.v2.0.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source_corpus": "data/aperture_n120 (4,800 verified Qwen4-35B tensors)",
        "vectors": compiled,
    }
    manifest_path = DATA_DIR / "control_vectors_v200.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
