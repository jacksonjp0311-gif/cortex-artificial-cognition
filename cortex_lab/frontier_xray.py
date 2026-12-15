"""
CORTEX Frontier Weight X-Ray Engine (`cortex_lab/frontier_xray.py`)
===================================================================
Reusable, zero-full-download cryptographic and spectral weight-diff instrument
for ANY Hugging Face Safetensors checkpoint pair (7B to 1T+ parameters) from a
single CPU laptop.

Core Capabilities:
  1. Full N-Shard Git-LFS SHA-256 (`oid`) & byte-size provenance diff in ~1s.
  2. Byte-exact SHA-256 + unified diff across every config, chat template,
     tokenizer, and encoding file (proving weight-vs-wrapper attribution).
  3. Surgical HTTP `Range` Safetensors header inspection & tensor streaming
     (native F32, F16, BF16, and block-FP8 E4M3FN + UE8M0 [32x32] decoding —
     100% pure NumPy + stdlib, zero Torch or multi-hundred-GB download!).
  4. Exact Frobenius drift, cosine similarity, code-change rate, and full-spectrum
     SVD rank geometry (`PR`, `k50`, `k90`, `k95`, `PR/min(m,n)`) on both target
     weights and weight updates `DeltaW = W_target - W_base`.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import math
import struct
import urllib.request
from typing import Any

import numpy as np


def _build_e4m3fn_lut() -> np.ndarray:
    lut = np.empty(256, dtype=np.float32)
    for code in range(256):
        sign = -1.0 if (code & 0x80) else 1.0
        exp = (code >> 3) & 0x0F
        mant = code & 0x07
        if exp == 0:
            val = np.float32(mant) * np.float32(2.0 ** -9)
        elif exp == 0x0F and mant == 0x07:
            val = np.float32(np.nan)
        else:
            val = np.float32(1.0 + mant / 8.0) * np.float32(2.0 ** (exp - 7))
        lut[code] = np.float32(sign) * val
    return lut


_E4M3FN_LUT = _build_e4m3fn_lut()


def decode_bf16_bytes(raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
    """Decode raw IEEE bfloat16 bytes into float32 via exact 16-bit left shift."""
    u16 = np.frombuffer(raw, dtype="<u2")
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32).reshape(shape).copy()


def decode_fp8_ue8m0_block(codes: np.ndarray, scales: np.ndarray, block_size: int = 32) -> np.ndarray:
    """Decode native FP8 E4M3FN weights with UE8M0 power-of-two [block_size x block_size] scales."""
    c = np.ascontiguousarray(codes).view(np.uint8)
    s = np.ascontiguousarray(scales).view(np.uint8)
    rows, cols = c.shape
    vals = _E4M3FN_LUT[c]
    sc = np.exp2(s.astype(np.float32) - np.float32(127.0))
    sc_exp = np.repeat(np.repeat(sc, block_size, axis=0), block_size, axis=1)[:rows, :cols]
    return vals * sc_exp


def http_get(url: str, byte_range: tuple[int, int] | None = None, timeout: int = 180) -> bytes:
    headers = {"User-Agent": "cortex-frontier-xray/2.0"}
    if byte_range is not None:
        headers["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def hf_repo_tree(repo: str, rev: str = "main") -> dict[str, dict[str, Any]]:
    """Fetch complete recursive Hugging Face file tree including Git-LFS SHA-256 (`oid`)."""
    url = f"https://huggingface.co/api/models/{repo}/tree/{rev}?recursive=true"
    arr = json.loads(http_get(url, timeout=45).decode("utf-8"))
    out: dict[str, dict[str, Any]] = {}
    for entry in arr:
        if entry.get("type") != "file":
            continue
        lfs = entry.get("lfs") or {}
        out[entry["path"]] = {
            "size": int(entry.get("size", 0) or 0),
            "lfs_sha256": lfs.get("oid"),
            "blob_id": entry.get("oid"),
        }
    return out


def diff_repo_shards(base_tree: dict[str, dict[str, Any]], target_tree: dict[str, dict[str, Any]]) -> dict[str, Any]:
    shards = sorted(k for k in set(base_tree) | set(target_tree) if k.endswith(".safetensors"))
    identical, changed, added, removed = [], [], [], []
    for s in shards:
        in_b, in_t = s in base_tree, s in target_tree
        if in_b and not in_t:
            removed.append(s)
        elif in_t and not in_b:
            added.append(s)
        else:
            bm, tm = base_tree[s], target_tree[s]
            same_oid = (bm["lfs_sha256"] or bm["blob_id"]) == (tm["lfs_sha256"] or tm["blob_id"])
            if same_oid and bm["size"] == tm["size"]:
                identical.append({"shard": s, "bytes": bm["size"], "sha256": bm["lfs_sha256"] or bm["blob_id"]})
            else:
                changed.append(
                    {
                        "shard": s,
                        "base_bytes": bm["size"],
                        "target_bytes": tm["size"],
                        "size_equal": bm["size"] == tm["size"],
                        "base_sha256": bm["lfs_sha256"] or bm["blob_id"],
                        "target_sha256": tm["lfs_sha256"] or tm["blob_id"],
                    }
                )
    return {
        "total_shards": len(shards),
        "identical_shards": len(identical),
        "identical_gib": round(sum(x["bytes"] for x in identical) / (1024 ** 3), 2),
        "changed_shards": len(changed),
        "changed_gib": round(sum(x["target_bytes"] for x in changed) / (1024 ** 3), 2),
        "added_shards": len(added),
        "removed_shards": len(removed),
        "same_byte_size_changed_count": sum(1 for x in changed if x["size_equal"]),
        "identical_shard_names": [x["shard"] for x in identical],
        "changed_shard_names": [x["shard"] for x in changed],
    }


def diff_non_weight_files(
    base_repo: str,
    base_rev: str,
    target_repo: str,
    target_rev: str,
    base_tree: dict[str, dict[str, Any]],
    target_tree: dict[str, dict[str, Any]],
    *,
    max_file_bytes: int = 20 * 1024 * 1024,
) -> dict[str, Any]:
    """Byte-exact diff of shared non-weight config/template/tokenizer/code files."""
    shared = sorted(k for k in base_tree if not k.endswith(".safetensors") and k in target_tree)
    records: list[dict[str, Any]] = []
    text_diffs: dict[str, list[str]] = {}
    for k in shared:
        if base_tree[k]["size"] > max_file_bytes or target_tree[k]["size"] > max_file_bytes:
            eq = (base_tree[k]["blob_id"] == target_tree[k]["blob_id"]) and (base_tree[k]["size"] == target_tree[k]["size"])
            records.append({"file": k, "byte_identical": eq, "base_bytes": base_tree[k]["size"], "target_bytes": target_tree[k]["size"], "skipped_large": True})
            continue
        b_raw = http_get(f"https://huggingface.co/{base_repo}/resolve/{base_rev}/{k}", timeout=60)
        t_raw = http_get(f"https://huggingface.co/{target_repo}/resolve/{target_rev}/{k}", timeout=60)
        b_sha = hashlib.sha256(b_raw).hexdigest()
        t_sha = hashlib.sha256(t_raw).hexdigest()
        eq = b_sha == t_sha
        records.append(
            {
                "file": k,
                "byte_identical": eq,
                "base_bytes": len(b_raw),
                "target_bytes": len(t_raw),
                "base_sha256": b_sha,
                "target_sha256": t_sha,
            }
        )
        if not eq and k.endswith((".jinja", ".py", ".json")) and len(b_raw) < 200_000:
            diff_lines = list(
                difflib.unified_diff(
                    b_raw.decode("utf-8", errors="replace").splitlines(),
                    t_raw.decode("utf-8", errors="replace").splitlines(),
                    fromfile=f"base/{k}",
                    tofile=f"target/{k}",
                    lineterm="",
                )
            )
            text_diffs[k] = diff_lines[:80]
    return {
        "n_shared_non_weight": len(records),
        "n_identical": sum(1 for r in records if r["byte_identical"]),
        "n_changed": sum(1 for r in records if not r["byte_identical"]),
        "changed_files": [r["file"] for r in records if not r["byte_identical"]],
        "records": records,
        "text_diffs_preview": text_diffs,
    }


def fetch_safetensors_header(repo: str, rev: str, shard: str) -> tuple[int, dict[str, Any]]:
    url = f"https://huggingface.co/{repo}/resolve/{rev}/{shard}"
    hdr_len = struct.unpack("<Q", http_get(url, (0, 7)))[0]
    hdr = json.loads(http_get(url, (8, 8 + hdr_len - 1)).decode("utf-8"))
    return 8 + hdr_len, hdr


def stream_tensor_raw(repo: str, rev: str, shard: str, data_start: int, meta: dict[str, Any], max_bytes: int | None = None) -> bytes:
    url = f"https://huggingface.co/{repo}/resolve/{rev}/{shard}"
    s0, s1 = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
    if max_bytes is not None:
        s1 = min(s1, s0 + int(max_bytes))
    return http_get(url, (data_start + s0, data_start + s1 - 1), timeout=240)


def decode_safetensors_tensor(
    repo: str,
    rev: str,
    shard: str,
    data_start: int,
    hdr: dict[str, Any],
    tensor_name: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Stream & decode F32, F16, BF16, or F8_E4M3 (+ paired .scale UE8M0) tensor to float32."""
    meta = hdr[tensor_name]
    dtype = str(meta["dtype"])
    shape = tuple(int(x) for x in meta["shape"])
    raw = stream_tensor_raw(repo, rev, shard, data_start, meta)
    sha = hashlib.sha256(raw).hexdigest()
    extra: dict[str, Any] = {"dtype": dtype, "shape": list(shape), "bytes": len(raw), "raw_sha256": sha}

    if dtype == "F32":
        arr = np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
    elif dtype == "F16":
        arr = np.frombuffer(raw, dtype="<f2").reshape(shape).astype(np.float32)
    elif dtype == "BF16":
        arr = decode_bf16_bytes(raw, shape)
    elif dtype == "F8_E4M3":
        codes = np.frombuffer(raw, dtype=np.uint8).reshape(shape)
        scale_name = tensor_name[:-7] + ".scale" if tensor_name.endswith(".weight") else tensor_name + "_scale_inv"
        if scale_name in hdr:
            s_meta = hdr[scale_name]
            s_raw = stream_tensor_raw(repo, rev, shard, data_start, s_meta)
            s_dtype = str(s_meta["dtype"])
            s_shape = tuple(int(x) for x in s_meta["shape"])
            extra["scale_tensor"] = scale_name
            extra["scale_dtype"] = s_dtype
            extra["scale_sha256"] = hashlib.sha256(s_raw).hexdigest()
            if s_dtype == "F8_E8M0":
                scales = np.frombuffer(s_raw, dtype=np.uint8).reshape(s_shape)
                arr = decode_fp8_ue8m0_block(codes, scales, block_size=32)
            elif s_dtype == "F32":
                scales = np.frombuffer(s_raw, dtype="<f4").reshape(s_shape)
                blk_r = max(1, shape[0] // s_shape[0])
                blk_c = max(1, shape[1] // s_shape[1])
                arr = _E4M3FN_LUT[codes] * np.repeat(np.repeat(scales, blk_r, axis=0), blk_c, axis=1)[: shape[0], : shape[1]]
            else:
                arr = _E4M3FN_LUT[codes].copy()
        else:
            arr = _E4M3FN_LUT[codes].copy()
        extra["raw_codes_bytes"] = raw
    else:
        raise ValueError(f"Unsupported safetensors dtype '{dtype}' for {tensor_name}")
    return arr, extra


def svd_spectrum_summary(mat: np.ndarray, n_top: int = 8) -> dict[str, Any]:
    """Exact singular value spectrum via smaller-dimension float64 Gram eigendecomposition."""
    x = np.asarray(mat, dtype=np.float32)
    if x.ndim == 1:
        f = float(np.linalg.norm(x.astype(np.float64)))
        return {"frob_norm": round(f, 6), "min_dim": 1, "top1_energy_frac": 1.0 if f > 0 else 0.0, "participation_ratio": 1.0 if f > 0 else 0.0, "pr_over_dim": 1.0 if f > 0 else 0.0, "k50": 1, "k90": 1, "k95": 1, "top_svals": [round(f, 5)]}
    m, n = x.shape
    min_dim = min(m, n)
    G = (x @ x.T).astype(np.float64) if m <= n else (x.T @ x).astype(np.float64)
    evals = np.maximum(np.linalg.eigvalsh(G)[::-1], 0.0)
    total = float(np.sum(evals))
    if total <= 1e-24:
        return {"frob_norm": 0.0, "min_dim": min_dim, "top1_energy_frac": 0.0, "participation_ratio": 0.0, "pr_over_dim": 0.0, "k50": 0, "k90": 0, "k95": 0, "top_svals": []}
    probs = evals / total
    pr = float((total ** 2) / max(float(np.sum(evals ** 2)), 1e-30))
    csum = np.cumsum(probs)
    return {
        "frob_norm": round(math.sqrt(total), 6),
        "min_dim": int(min_dim),
        "top1_energy_frac": round(float(probs[0]), 6),
        "top4_energy_frac": round(float(np.sum(probs[:4])), 6),
        "participation_ratio": round(pr, 2),
        "pr_over_dim": round(pr / max(min_dim, 1), 5),
        "k50": int(np.searchsorted(csum, 0.50) + 1),
        "k90": int(np.searchsorted(csum, 0.90) + 1),
        "k95": int(np.searchsorted(csum, 0.95) + 1),
        "top_svals": [round(float(math.sqrt(v)), 5) for v in evals[:n_top]],
    }


def compute_tensor_delta_xray(
    w_base: np.ndarray,
    w_target: np.ndarray,
    *,
    base_meta: dict[str, Any] | None = None,
    target_meta: dict[str, Any] | None = None,
    compute_svd: bool = True,
) -> dict[str, Any]:
    """Compare `W_target` vs `W_base` with exact rel-L2, cosine, byte-identity, and optional SVD."""
    b64 = w_base.astype(np.float64)
    t64 = w_target.astype(np.float64)
    dw = (w_target - w_base).astype(np.float32)
    b_norm = float(np.linalg.norm(b64))
    t_norm = float(np.linalg.norm(t64))
    d_norm = float(np.linalg.norm(dw.astype(np.float64)))
    cos = float(np.sum(b64 * t64) / max(b_norm * t_norm, 1e-24))
    byte_ident = bool(
        base_meta
        and target_meta
        and base_meta.get("raw_sha256") == target_meta.get("raw_sha256")
        and base_meta.get("scale_sha256") == target_meta.get("scale_sha256")
    )
    out: dict[str, Any] = {
        "shape": list(w_base.shape),
        "dtype": (target_meta or {}).get("dtype", str(w_target.dtype)),
        "byte_identical": byte_ident,
        "base_frob": round(b_norm, 5),
        "target_frob": round(t_norm, 5),
        "delta_frob": round(d_norm, 5),
        "rel_l2_delta": round(d_norm / max(b_norm, 1e-24), 6),
        "cosine": round(cos, 6),
        "max_abs_delta": round(float(np.max(np.abs(dw))), 6) if dw.size else 0.0,
    }
    if base_meta and target_meta and "raw_codes_bytes" in base_meta and "raw_codes_bytes" in target_meta:
        bc = np.frombuffer(base_meta["raw_codes_bytes"], dtype=np.uint8)
        tc = np.frombuffer(target_meta["raw_codes_bytes"], dtype=np.uint8)
        out["fp8_changed_code_frac"] = round(float((bc != tc).mean()), 5)
    if compute_svd and w_base.ndim == 2:
        out["svd_target_weight"] = svd_spectrum_summary(w_target)
        out["svd_delta_w"] = svd_spectrum_summary(dw)
    return out
