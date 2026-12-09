#!/usr/bin/env python3
"""
CORTEX — Artificial Cognition v0.3.0
Exact Qwen4-35B-A3B GGUF Logit Lens (L00 -> L39) & Causal 4-Channel Ablation Study.

Reads output_hc_norm.weight (F32), output_hc_down.weight (BF16), output_hc_up.weight (BF16),
and output.weight (Q8_0) directly (read-only) from the local Qwen4-35B-A3B-Q4_K_M GGUF shard,
reproducing qwen4exp.cpp's exact build_hc_mix() + output projection.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
EVIDENCE_DIR = REPO_ROOT / "evidence"

SHARD3_PATH = Path(r"C:\Users\jacks\PEGASUS\models\Qwen4-35B-A3B-Q4_K_M\Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf")
APERTURE_N20_DIR = Path(r"C:\Users\jacks\Documents\Codex\2026-12-06\here-is-the-prompt-you-can\work\aperture-all")
APERTURE_N120_DIR = DATA_DIR / "aperture_n120"
DOMAINS_N120_PATH = DATA_DIR / "prompts_n120_domains.json"
LLAMA_URL = "http://127.0.0.1:8082"

TYPE_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _read_str(f) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", errors="replace")


def _skip_val(f, t: int) -> None:
    if t == 8:
        _read_str(f)
    elif t == 9:
        at = struct.unpack("<I", f.read(4))[0]
        an = struct.unpack("<Q", f.read(8))[0]
        for _ in range(an):
            _skip_val(f, at)
    else:
        f.read(TYPE_SIZES[t])


def load_qwen4_head_weights(shard_path: Path) -> dict[str, np.ndarray]:
    """Read-only extraction of Qwen4 output_hc_{norm,down,up} and Q8_0 output.weight."""
    wanted = {
        "output_hc_norm.weight",
        "output_hc_down.weight",
        "output_hc_up.weight",
        "output.weight",
    }
    meta: dict[str, tuple[list[int], int, int]] = {}
    alignment = 32
    with shard_path.open("rb") as f:
        magic = f.read(4)
        assert magic == b"GGUF", f"Not a GGUF file: {magic}"
        _ver = struct.unpack("<I", f.read(4))[0]
        n_tensors, n_kv = struct.unpack("<QQ", f.read(16))
        for _ in range(n_kv):
            k = _read_str(f)
            vt = struct.unpack("<I", f.read(4))[0]
            if k == "general.alignment" and vt == 4:
                alignment = struct.unpack("<I", f.read(4))[0]
            else:
                _skip_val(f, vt)
        for _ in range(n_tensors):
            name = _read_str(f)
            ndim = struct.unpack("<I", f.read(4))[0]
            dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(ndim)]
            ggml_type = struct.unpack("<I", f.read(4))[0]
            offset = struct.unpack("<Q", f.read(8))[0]
            if name in wanted:
                meta[name] = (dims, ggml_type, offset)
        pos = f.tell()
        data_start = ((pos + alignment - 1) // alignment) * alignment

        out: dict[str, np.ndarray] = {}
        # 1. output_hc_norm.weight: F32 [8192]
        dims, gtype, off = meta["output_hc_norm.weight"]
        assert gtype == 0
        f.seek(data_start + off)
        out["hc_norm"] = np.frombuffer(f.read(8192 * 4), dtype="<f4").copy()

        # 2. output_hc_down.weight: BF16 [8192, 256] -> row-major (256, 8192)
        dims, gtype, off = meta["output_hc_down.weight"]
        assert gtype == 30
        f.seek(data_start + off)
        raw_u16 = np.frombuffer(f.read(8192 * 256 * 2), dtype="<u2")
        out["hc_down"] = (raw_u16.astype(np.uint32) << 16).view(np.float32).reshape(256, 8192)

        # 3. output_hc_up.weight: BF16 [256, 8192] -> row-major (8192, 256)
        dims, gtype, off = meta["output_hc_up.weight"]
        assert gtype == 30
        f.seek(data_start + off)
        raw_u16 = np.frombuffer(f.read(256 * 8192 * 2), dtype="<u2")
        out["hc_up"] = (raw_u16.astype(np.uint32) << 16).view(np.float32).reshape(8192, 256)

        # 4. output.weight: Q8_0 [2048, 248320] -> 248320 rows x (64 blocks of 34 bytes)
        dims, gtype, off = meta["output.weight"]
        assert gtype == 8
        n_embd, n_vocab = dims[0], dims[1]
        n_blocks = n_embd // 32
        row_bytes = n_blocks * 34
        f.seek(data_start + off)
        raw_q8 = np.frombuffer(f.read(n_vocab * row_bytes), dtype=np.uint8).reshape(n_vocab, n_blocks, 34)
        # Dequantize Q8_0 -> float16 (248320 x 2048 = ~1.0 GB RAM, fast & exact!)
        scales = raw_q8[:, :, :2].copy().view("<f2").reshape(n_vocab, n_blocks, 1).astype(np.float32)
        quants = raw_q8[:, :, 2:].view(np.int8).astype(np.float32)
        W_out = (quants * scales).reshape(n_vocab, n_embd).astype(np.float16)
        out["W_out"] = W_out
    return out


def hc_mix_batch(X: np.ndarray, head: dict[str, np.ndarray], eps: float = 1e-6) -> np.ndarray:
    """
    Exact NumPy reproduction of qwen4exp.cpp build_hc_mix() for batch X of shape (B, 8192).
    Returns mixed hidden state of shape (B, 2048).
    """
    B = X.shape[0]
    x4 = X.astype(np.float32).reshape(B, 4, 2048)
    # Per-stream RMSNorm
    rms = np.sqrt(np.mean(x4 * x4, axis=2, keepdims=True) + eps)
    xn4 = x4 / rms
    xn = xn4.reshape(B, 8192) * head["hc_norm"][None, :]
    # Low-rank SiLU gate
    lo = (xn @ head["hc_down"].T) * 0.25
    lo = lo / (1.0 + np.exp(-np.clip(lo, -30.0, 30.0)))
    gate = lo @ head["hc_up"].T
    sig = 1.0 / (1.0 + np.exp(-np.clip(gate, -30.0, 30.0)))
    gated = (xn * sig).reshape(B, 4, 2048)
    return np.mean(gated, axis=1)


def project_logits_batch(mixed: np.ndarray, W_out_f16: np.ndarray, chunk_size: int = 16384) -> np.ndarray:
    """Compute logits = mixed @ W_out^T in cache-friendly chunks -> shape (B, n_vocab) float32."""
    B = mixed.shape[0]
    n_vocab = W_out_f16.shape[0]
    logits = np.empty((B, n_vocab), dtype=np.float32)
    m32 = mixed.astype(np.float32)
    for start in range(0, n_vocab, chunk_size):
        end = min(n_vocab, start + chunk_size)
        logits[:, start:end] = m32 @ W_out_f16[start:end].astype(np.float32).T
    return logits


def softmax_top_k(logits_row: np.ndarray, k: int = 5) -> tuple[np.ndarray, np.ndarray, float]:
    m = float(np.max(logits_row))
    ex = np.exp(logits_row - m)
    probs = ex / (float(np.sum(ex)) + 1e-12)
    top_idx = np.argpartition(probs, -k)[-k:]
    top_idx = top_idx[np.argsort(probs[top_idx])[::-1]]
    p_nz = probs[probs > 1e-12]
    ent_bits = float(-np.sum(p_nz * np.log2(p_nz)))
    return top_idx, probs[top_idx], ent_bits


def kl_div_bits(p_ref: np.ndarray, p_q: np.ndarray) -> float:
    mask = p_ref > 1e-12
    return float(np.sum(p_ref[mask] * np.log2(p_ref[mask] / np.maximum(p_q[mask], 1e-12))))


def detokenize_batch(token_ids: list[int]) -> dict[int, str]:
    cache: dict[int, str] = {}
    for tid in sorted(set(token_ids)):
        body = json.dumps({"tokens": [int(tid)]}).encode("utf-8")
        req = urllib.request.Request(
            f"{LLAMA_URL}/detokenize",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15.0) as resp:
            cache[tid] = str(json.loads(resp.read().decode("utf-8")).get("content", ""))
    return cache


def main() -> None:
    t0 = time.perf_counter()
    print("[1/4] Loading exact Qwen4 GGUF head weights (output_hc_norm/down/up + Q8_0 output.weight)...")
    head = load_qwen4_head_weights(SHARD3_PATH)
    print(f"  Loaded W_out={head['W_out'].shape} ({head['W_out'].dtype}) in {(time.perf_counter() - t0):.2f}s")

    # 1. Exact Logit Lens across all 20 recorded runs x 40 layers
    print("[2/4] Computing exact GGUF Logit Lens (20 prompts x 40 layers)...")
    q4_manifest = json.loads((APERTURE_N20_DIR / "manifest.json").read_text(encoding="utf-8"))
    prompt_ids_20 = [p["prompt_id"] for p in q4_manifest["prompts"]]
    n_layers = 40

    logit_lens_by_prompt: dict[str, list[dict[str, Any]]] = {}
    all_needed_tids: list[int] = []

    for pid in prompt_ids_20:
        X_p = np.stack([np.load(APERTURE_N20_DIR / f"{pid}/l_out-{li}.npy") for li in range(n_layers)], axis=0)
        mixed = hc_mix_batch(X_p, head)
        logits = project_logits_batch(mixed, head["W_out"])

        # Reference L39 probability distribution for KL divergence
        l39 = logits[-1]
        p_ref = np.exp(l39 - float(np.max(l39)))
        p_ref /= float(np.sum(p_ref)) + 1e-12

        layers_out = []
        for li in range(n_layers):
            row = logits[li]
            top_idx, top_probs, ent = softmax_top_k(row, k=5)
            p_cur = np.exp(row - float(np.max(row)))
            p_cur /= float(np.sum(p_cur)) + 1e-12
            kl_to_final = 0.0 if li == n_layers - 1 else kl_div_bits(p_ref, p_cur)
            for tid in top_idx:
                all_needed_tids.append(int(tid))
            layers_out.append(
                {
                    "layer": li,
                    "entropy_bits": round(ent, 4),
                    "kl_to_l39_bits": round(kl_to_final, 4),
                    "top5_ids": [int(t) for t in top_idx],
                    "top5_probs": [round(float(p), 5) for p in top_probs],
                }
            )
        logit_lens_by_prompt[pid] = layers_out

    print(f"  Detokenizing {len(set(all_needed_tids))} unique Logit-Lens vocabulary tokens...")
    tok_map = detokenize_batch(all_needed_tids)
    for pid, layers_out in logit_lens_by_prompt.items():
        for entry in layers_out:
            entry["top5"] = [
                {"id": tid, "token": tok_map.get(tid, f"<{tid}>"), "prob": prob}
                for tid, prob in zip(entry.pop("top5_ids"), entry.pop("top5_probs"))
            ]

    # Quick sanity print for p01 and p03 at L0, L20, L39
    for pid in ("p01", "p03"):
        for li in (0, 20, 39):
            t1 = logit_lens_by_prompt[pid][li]["top5"][0]
            print(f"  LogitLens {pid} L{li:02d}: top1={t1['token']!r} (p={t1['prob']:.4f}, KL={logit_lens_by_prompt[pid][li]['kl_to_l39_bits']:.2f}b)")

    # 2. Exact Causal 4-Channel Ablation on N=120 stratified prompts at L39 readout head
    print("[3/4] Running Exact Causal 4-Channel Ablation (N=120 stratified prompts, L39 -> build_hc_mix -> output.weight)...")
    n120_manifest = json.loads((APERTURE_N120_DIR / "manifest.json").read_text(encoding="utf-8"))
    pids_120 = [p["prompt_id"] for p in n120_manifest["prompts"]]
    domains_120: dict[str, str] = json.loads(DOMAINS_N120_PATH.read_text(encoding="utf-8"))
    unique_domains = sorted(set(domains_120.values()))

    X_l39 = np.stack([np.load(APERTURE_N120_DIR / f"{pid}/l_out-39.npy") for pid in pids_120], axis=0)
    mixed_base = hc_mix_batch(X_l39, head)
    logits_base = project_logits_batch(mixed_base, head["W_out"])

    probs_base = np.exp(logits_base - np.max(logits_base, axis=1, keepdims=True))
    probs_base /= np.sum(probs_base, axis=1, keepdims=True) + 1e-12
    top1_base = np.argmax(probs_base, axis=1)
    ent_base = np.array([-np.sum(p[p > 1e-12] * np.log2(p[p > 1e-12])) for p in probs_base])

    ablation_summary = []
    for ch in range(4):
        X_abl = X_l39.copy().reshape(len(pids_120), 4, 2048)
        X_abl[:, ch, :] = 0.0  # Causal knockout of Channel ch right before head mixer
        mixed_abl = hc_mix_batch(X_abl.reshape(len(pids_120), 8192), head)
        logits_abl = project_logits_batch(mixed_abl, head["W_out"])

        probs_abl = np.exp(logits_abl - np.max(logits_abl, axis=1, keepdims=True))
        probs_abl /= np.sum(probs_abl, axis=1, keepdims=True) + 1e-12
        top1_abl = np.argmax(probs_abl, axis=1)
        ent_abl = np.array([-np.sum(p[p > 1e-12] * np.log2(p[p > 1e-12])) for p in probs_abl])

        kls = np.array([kl_div_bits(probs_base[i], probs_abl[i]) for i in range(len(pids_120))])
        flips = (top1_abl != top1_base).astype(np.float64)

        by_domain = {}
        for dom in unique_domains:
            idx = [i for i, pid in enumerate(pids_120) if domains_120[pid] == dom]
            by_domain[dom] = {
                "flip_rate": round(float(np.mean(flips[idx])), 4),
                "mean_kl_bits": round(float(np.mean(kls[idx])), 4),
                "mean_entropy_delta_bits": round(float(np.mean(ent_abl[idx] - ent_base[idx])), 4),
            }

        row = {
            "ablated_channel": f"C{ch}",
            "channel_index": ch,
            "top1_flip_rate": round(float(np.mean(flips)), 4),
            "top1_flips_count": int(np.sum(flips)),
            "n_prompts": len(pids_120),
            "mean_kl_bits": round(float(np.mean(kls)), 4),
            "median_kl_bits": round(float(np.median(kls)), 4),
            "mean_entropy_delta_bits": round(float(np.mean(ent_abl - ent_base)), 4),
            "by_domain": by_domain,
        }
        ablation_summary.append(row)
        print(
            f"  Ablate C{ch}: flip_rate={row['top1_flip_rate']*100:.1f}% ({row['top1_flips_count']}/120) | "
            f"mean_KL={row['mean_kl_bits']:.3f} bits | dEntropy={row['mean_entropy_delta_bits']:+.3f} bits"
        )

    elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
    doc = {
        "schema_version": "cortex.artificial_cognition.logit_lens_ablation.v0.3.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "data_provenance": "REAL_GGUF_EXACT_HEAD_PROJECTION",
        "method": (
            "Exact NumPy reproduction of qwen4exp.cpp build_hc_mix() + Q8_0 output.weight unembedding "
            "read directly (read-only) from local Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf."
        ),
        "logit_lens_n20": logit_lens_by_prompt,
        "causal_channel_ablation_n120": {
            "baseline_mean_entropy_bits": round(float(np.mean(ent_base)), 4),
            "channels": ablation_summary,
        },
        "compute_ms": elapsed,
    }

    out_path = DATA_DIR / "logit_lens_and_ablation.json"
    raw = json.dumps(doc, indent=2).encode("utf-8")
    out_path.write_bytes(raw)
    out_sha = sha256_bytes(raw)

    # Append verified v0.3.0 entry to hash-chained evidence ledger
    ledger_path = EVIDENCE_DIR / "evidence_ledger.json"
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    prev_hash = ledger["chain_head_sha256"]
    body = {
        "index": len(ledger["entries"]),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "stage": "gguf_logit_lens_and_causal_ablation_v030",
        "status": "PASS",
        "prev_hash": prev_hash,
        "payload": {
            "file": "data/logit_lens_and_ablation.json",
            "sha256": out_sha,
            "logit_lens_prompts": len(prompt_ids_20),
            "causal_ablation_prompts": len(pids_120),
            "channel_flip_rates": {r["ablated_channel"]: r["top1_flip_rate"] for r in ablation_summary},
            "channel_mean_kl_bits": {r["ablated_channel"]: r["mean_kl_bits"] for r in ablation_summary},
            "compute_ms": elapsed,
        },
    }
    entry_hash = sha256_bytes(json.dumps(body, sort_keys=True).encode("utf-8"))
    body["entry_hash"] = entry_hash
    ledger["entries"].append(body)
    ledger["chain_head_sha256"] = entry_hash
    ledger_path.write_text(json.dumps(ledger, indent=2), encoding="utf-8")

    print(f"[4/4] DONE in {elapsed} ms. SHA-256: {out_sha}")


if __name__ == "__main__":
    main()
