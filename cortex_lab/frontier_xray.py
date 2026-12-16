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
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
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


_E2M1_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def decode_mxfp4_ue8m0_block(packed_i8: np.ndarray, scales: np.ndarray, group_size: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """
    Decode native packed MXFP4 (`I8`/`U8` storing 2 E2M1 4-bit nibbles per byte along axis=-1)
    with per-group `[rows, cols // group_size]` UE8M0 power-of-two scales.
    Returns `(float32_weights, unpacked_u8_nibbles)`.
    """
    raw = np.ascontiguousarray(packed_i8).view(np.uint8)
    lo = raw & 0x0F
    hi = (raw >> 4) & 0x0F
    nibbles = np.empty((raw.shape[0], raw.shape[1] * 2), dtype=np.uint8)
    nibbles[:, 0::2] = lo
    nibbles[:, 1::2] = hi
    vals = _E2M1_LUT[nibbles]
    s = np.ascontiguousarray(scales).view(np.uint8)
    sc = np.exp2(s.astype(np.float32) - np.float32(127.0))
    sc_exp = np.repeat(sc, group_size, axis=1)[:, : nibbles.shape[1]]
    return vals * sc_exp, nibbles


def http_get(url: str, byte_range: tuple[int, int] | None = None, timeout: int = 180, retries: int = 3) -> bytes:
    headers = {"User-Agent": "cortex-frontier-xray/3.0"}
    if byte_range is not None:
        headers["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
    last_err: Exception | None = None
    for attempt in range(max(1, retries)):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as exc:
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(0.5 * (2 ** attempt))
    raise RuntimeError(f"http_get failed after {retries} attempts for {url}: {last_err}") from last_err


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


# ---------------------------------------------------------------------------
# v43.0 Upgrades: Auto-Anchor Discovery, Forensic Provenance Classifier &
# 1-Command Standalone HTML + SVG Publication Report Generator
# ---------------------------------------------------------------------------

def auto_select_anchor_tensors(
    weight_map_base: dict[str, str],
    weight_map_target: dict[str, str],
    max_anchors: int = 6,
) -> list[str]:
    """
    Automatically discover depth-spanning attention output, MLP down-projection,
    and norm anchor tensors shared by both checkpoints (Qwen, Llama, DeepSeek,
    Mistral, Gemma, OLMo, Phi, etc.).
    """
    import re

    shared = sorted(set(weight_map_base.keys()) & set(weight_map_target.keys()))
    if not shared:
        return []

    layer_pat = re.compile(r"(?:^|\.)layers\.(\d+)\.(.+)$")
    layers_seen: set[int] = set()
    by_suffix: dict[str, dict[int, str]] = {}
    for name in shared:
        m = layer_pat.search(name)
        if not m:
            continue
        li = int(m.group(1))
        suf = m.group(2)
        if suf.endswith(".scale") or suf.endswith("_scale_inv"):
            continue
        layers_seen.add(li)
        by_suffix.setdefault(suf, {})[li] = name

    if not layers_seen:
        # Fallback: pick up to max_anchors non-scale 2D-likely tensors
        return [n for n in shared if n.endswith(".weight")][:max_anchors]

    max_l = max(layers_seen)
    depths = sorted({0, max_l // 2, max_l})
    preferred_suffixes = (
        "self_attn.o_proj.weight",
        "attn.wo_b.weight",
        "attn.wo.weight",
        "self_attn.q_proj.weight",
        "attn.wq_a.weight",
        "mlp.down_proj.weight",
        "ffn.gate.weight",
        "input_layernorm.weight",
        "attn_norm.weight",
    )

    chosen: list[str] = []
    for suf in preferred_suffixes:
        lmap = by_suffix.get(suf)
        if not lmap:
            continue
        for d_idx in depths:
            if d_idx in lmap and lmap[d_idx] not in chosen:
                chosen.append(lmap[d_idx])
                if len(chosen) >= max_anchors:
                    return chosen
    if len(chosen) < max_anchors:
        for name in shared:
            if name.endswith(".weight") and name not in chosen:
                chosen.append(name)
                if len(chosen) >= max_anchors:
                    break
    return chosen


def classify_delta_provenance(
    shard_diff: dict[str, Any],
    non_weight_diff: dict[str, Any],
    tensor_results: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Deterministic 5-class weight-vs-wrapper forensic provenance classifier:
      - IDENTICAL_MIRROR
      - WRAPPER_OR_TEMPLATE_ONLY
      - SURGICAL_LOW_RANK_EDIT
      - LORA_OR_ADAPTER_MERGE
      - FULL_RANK_CONTINUAL_TRAINING
    """
    changed_shards = int(shard_diff.get("changed_shards", 0))
    total_shards = max(int(shard_diff.get("total_shards", 0)), 1)
    changed_nonw = int(non_weight_diff.get("n_changed", 0))

    if changed_shards == 0:
        if changed_nonw == 0:
            return {
                "classification": "IDENTICAL_MIRROR",
                "confidence": "CRYPTOGRAPHIC_EXACT",
                "summary": "All safetensors shards and non-weight files match bit-for-bit.",
                "metrics": {"changed_shard_frac": 0.0, "n_changed_non_weight": 0},
            }
        return {
            "classification": "WRAPPER_OR_TEMPLATE_ONLY",
            "confidence": "CRYPTOGRAPHIC_EXACT",
            "summary": f"Zero weight shards changed (0/{total_shards}); all behavioral diffs live strictly in {changed_nonw} config/template/runtime files.",
            "metrics": {"changed_shard_frac": 0.0, "n_changed_non_weight": changed_nonw},
        }

    # Inspect 2D SVD deltas on non-identical tensors
    svd_rows = [
        t["svd_delta_w"]
        for t in tensor_results
        if (not t.get("byte_identical")) and isinstance(t.get("svd_delta_w"), dict) and t["svd_delta_w"].get("frob_norm", 0) > 0
    ]
    if not svd_rows:
        return {
            "classification": "WEIGHTS_MODIFIED_NO_2D_SVD",
            "confidence": "SHARD_LEVEL",
            "summary": f"{changed_shards}/{total_shards} shards changed; run with 2D attention/MLP tensors to separate rank-1 vs LoRA vs full-rank training.",
            "metrics": {"changed_shard_frac": round(changed_shards / total_shards, 4)},
        }

    pr_ratios = [float(s.get("pr_over_dim", 0.0)) for s in svd_rows]
    top1_fracs = [float(s.get("top1_energy_frac", 0.0)) for s in svd_rows]
    k95s = [int(s.get("k95", 0)) for s in svd_rows]
    med_pr_ratio = float(np.median(pr_ratios))
    med_top1 = float(np.median(top1_fracs))
    med_k95 = float(np.median(k95s))
    shard_frac = changed_shards / total_shards

    metrics = {
        "changed_shard_frac": round(shard_frac, 4),
        "n_svd_tensors": len(svd_rows),
        "median_dw_pr_over_dim": round(med_pr_ratio, 5),
        "median_dw_top1_energy": round(med_top1, 5),
        "median_dw_k95": round(med_k95, 1),
    }

    if med_top1 >= 0.45 or med_pr_ratio < 0.015:
        cls = "SURGICAL_LOW_RANK_EDIT"
        summary = (
            f"Rank-1 / ultra-low-rank surgical edit fingerprint (median ΔW top-1 energy {med_top1*100:.1f}%, "
            f"PR/d={med_pr_ratio:.4f}, {changed_shards}/{total_shards} shards modified)."
        )
    elif med_pr_ratio < 0.18 and med_k95 <= 256:
        cls = "LORA_OR_ADAPTER_MERGE"
        summary = (
            f"Low-to-moderate rank adapter / LoRA merge fingerprint (median ΔW PR/d={med_pr_ratio:.3f}, "
            f"k95={med_k95:.0f}, {changed_shards}/{total_shards} shards modified)."
        )
    else:
        cls = "FULL_RANK_CONTINUAL_TRAINING"
        summary = (
            f"Dense full-rank continual training / SFT / RL fingerprint (median ΔW PR/d={med_pr_ratio*100:.1f}%, "
            f"k95={med_k95:.0f}, top-1 energy only {med_top1*100:.2f}%, {changed_shards}/{total_shards} shards modified)."
        )

    return {
        "classification": cls,
        "confidence": "SPECTRAL_HIGH",
        "summary": summary,
        "metrics": metrics,
    }


def generate_xray_svg(doc: dict[str, Any]) -> str:
    """Render a clean 2-panel standalone SVG chart directly from any `cortex xray` receipt."""
    import html as _html

    base = _html.escape(str(doc.get("base", "base")))
    target = _html.escape(str(doc.get("target", "target")))
    sd = doc.get("shard_diff", {})
    prov = doc.get("provenance_verdict") or classify_delta_provenance(sd, doc.get("non_weight_diff", {}), doc.get("tensors", []))
    cls = _html.escape(str(prov.get("classification", "UNKNOWN")))
    sha = _html.escape(str(doc.get("sha256", ""))[:14])
    tensors = [t for t in doc.get("tensors", []) if isinstance(t, dict)][:10]

    W, H = 1200, 440
    badge_col = {
        "FULL_RANK_CONTINUAL_TRAINING": "#1d4ed8",
        "SURGICAL_LOW_RANK_EDIT": "#be123c",
        "LORA_OR_ADAPTER_MERGE": "#7c3aed",
        "WRAPPER_OR_TEMPLATE_ONLY": "#d97706",
        "IDENTICAL_MIRROR": "#047857",
    }.get(prov.get("classification", ""), "#334155")

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="Segoe UI,Inter,system-ui,sans-serif">',
        f'  <rect width="{W}" height="{H}" rx="12" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>',
        f'  <rect x="0" y="0" width="{W}" height="68" rx="12" fill="#0f172a"/>',
        f'  <rect x="0" y="54" width="{W}" height="14" fill="#0f172a"/>',
        f'  <text x="24" y="30" fill="#ffffff" font-size="16.5" font-weight="800">CORTEX Frontier X-Ray: {base} → {target}</text>',
        f'  <text x="24" y="50" fill="#94a3b8" font-size="11">Shards Changed: {sd.get("changed_shards", 0)}/{sd.get("total_shards", 0)} ({sd.get("changed_gib", 0)} GiB) · Non-Weight Diffs: {doc.get("non_weight_diff", {}).get("n_changed", 0)} · Receipt SHA {sha}</text>',
        f'  <rect x="868" y="16" width="308" height="34" rx="8" fill="{badge_col}"/>',
        f'  <text x="1022" y="37" text-anchor="middle" fill="#ffffff" font-size="11.5" font-weight="800">{cls}</text>',
        '  <rect x="22" y="84" width="664" height="332" rx="10" fill="#ffffff" stroke="#dbeafe" stroke-width="1.3"/>',
        '  <text x="38" y="109" fill="#0f172a" font-size="13.5" font-weight="800">A. Sampled Tensor Relative L2 Weight Shift (||ΔW|| / ||W_base||)</text>',
    ]

    max_rel = max([float(t.get("rel_l2_delta", 0.0)) * 100.0 for t in tensors] + [1.0])
    for i, t in enumerate(tensors):
        yy = 128 + i * 27.5
        tname = str(t.get("tensor", f"tensor_{i}"))
        short_name = tname.replace("model.layers.", "L").replace("layers.", "L").replace(".weight", "")
        if len(short_name) > 28:
            short_name = short_name[:27] + "…"
        rel_pct = float(t.get("rel_l2_delta", 0.0)) * 100.0
        bw = max(3.0, (rel_pct / max(max_rel * 1.15, 1.0)) * 320.0)
        lines.append(f'  <text x="250" y="{yy+13:.1f}" text-anchor="end" fill="#334155" font-size="10" font-family="Consolas,monospace">{_html.escape(short_name)}</text>')
        lines.append(f'  <rect x="258" y="{yy+2:.1f}" width="{bw:.1f}" height="14" rx="3" fill="#2563eb"/>')
        lines.append(f'  <text x="{264 + bw:.1f}" y="{yy+13:.1f}" fill="#0f172a" font-size="10" font-weight="700" font-family="Consolas,monospace">{rel_pct:.2f}%</text>')

    lines.extend([
        '  <rect x="704" y="84" width="474" height="332" rx="10" fill="#ffffff" stroke="#dbeafe" stroke-width="1.3"/>',
        '  <text x="720" y="109" fill="#0f172a" font-size="13.5" font-weight="800">B. Spectral SVD &amp; Provenance Fingerprint</text>',
        '  <rect x="720" y="124" width="442" height="74" rx="8" fill="#eff6ff" stroke="#93c5fd"/>',
        f'  <text x="732" y="144" fill="#1e3a8a" font-size="11.5" font-weight="800">Automatic Verdict: {cls}</text>',
        f'  <text x="732" y="163" fill="#1e40af" font-size="9.8">{_html.escape(str(prov.get("summary", ""))[:76])}</text>',
        f'  <text x="732" y="180" fill="#475569" font-size="9.5">{_html.escape(str(prov.get("summary", ""))[76:154])}</text>',
    ])

    svd_tensors = [t for t in tensors if isinstance(t.get("svd_delta_w"), dict)][:6]
    lines.append('  <text x="720" y="222" fill="#0f172a" font-size="10.5" font-weight="800">Tensor | ΔW PR / d | k95 | Top-1 Energy</text>')
    for i, t in enumerate(svd_tensors):
        yy = 244 + i * 26
        sw = t["svd_delta_w"]
        sn = str(t.get("tensor", "")).replace("model.layers.", "L").replace("layers.", "L").replace(".weight", "")[:22]
        row_s = f'{sn:22s} | PR {sw.get("participation_ratio", 0):6.1f}/{sw.get("min_dim", 0):4d} | k95={sw.get("k95", 0):4d} | Top1 {sw.get("top1_energy_frac", 0)*100:5.2f}%'
        lines.append(f'  <text x="720" y="{yy}" fill="#334155" font-size="9.6" font-family="Consolas,monospace">{_html.escape(row_s)}</text>')

    lines.append("</svg>")
    return "\n".join(lines)


def generate_xray_html_report(doc: dict[str, Any], svg_markup: str | None = None) -> str:
    """Generate a complete self-contained publication-grade HTML audit report from a `cortex xray` receipt."""
    import html as _html

    base = _html.escape(str(doc.get("base", "base")))
    target = _html.escape(str(doc.get("target", "target")))
    sd = doc.get("shard_diff", {})
    nwd = doc.get("non_weight_diff", {})
    prov = doc.get("provenance_verdict") or classify_delta_provenance(sd, nwd, doc.get("tensors", []))
    sha = _html.escape(str(doc.get("sha256", "")))
    svg = svg_markup or generate_xray_svg(doc)

    t_rows = []
    for t in doc.get("tensors", []):
        sw = t.get("svd_delta_w") or {}
        wt = t.get("svd_target_weight") or {}
        t_rows.append(
            "<tr>"
            f"<td><code>{_html.escape(str(t.get('tensor', '')))}</code></td>"
            f"<td><code>{_html.escape(str(t.get('dtype', '')))}</code></td>"
            f"<td><code>{_html.escape(str(t.get('shape', '')))}</code></td>"
            f"<td><code>{float(t.get('rel_l2_delta', 0.0))*100:.2f}%</code></td>"
            f"<td><code>{float(t.get('cosine', 0.0)):.5f}</code></td>"
            f"<td><code>{wt.get('participation_ratio', '—')}</code></td>"
            f"<td><code>{sw.get('participation_ratio', '—')}</code></td>"
            f"<td><code>{sw.get('k95', '—')}</code></td>"
            f"<td><code>{float(sw.get('top1_energy_frac', 0.0))*100:.2f}%</code></td>"
            "</tr>"
        )

    changed_nw = ", ".join(nwd.get("changed_files", [])) or "None (100% bit-identical)"
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>CORTEX Frontier X-Ray: {base} &rarr; {target}</title>
  <style>
    body {{ margin:0; font-family:Inter,'Segoe UI',system-ui,sans-serif; background:#f8fafc; color:#0f172a; line-height:1.65; }}
    .wrap {{ max-width:1080px; margin:32px auto; padding:32px 36px; background:#fff; border:1px solid #e2e8f0; border-radius:14px; box-shadow:0 8px 30px rgba(15,23,42,0.06); }}
    .eyebrow {{ display:inline-block; font-size:11.5px; font-weight:700; letter-spacing:0.06em; text-transform:uppercase; color:#1d4ed8; background:#eff6ff; border:1px solid #bfdbfe; padding:4px 12px; border-radius:999px; }}
    h1 {{ font-size:26px; line-height:1.25; margin:14px 0 8px; }}
    .verdict {{ background:#eff6ff; border-left:4px solid #1d4ed8; padding:14px 18px; border-radius:8px; margin:18px 0; }}
    .fig {{ margin:20px 0; }}
    .fig svg {{ width:100%; height:auto; display:block; }}
    table {{ width:100%; border-collapse:collapse; font-size:13px; margin:16px 0; }}
    th, td {{ text-align:left; padding:8px 10px; border-bottom:1px solid #e2e8f0; }}
    th {{ background:#f1f5f9; font-weight:700; }}
    code {{ font-family:'JetBrains Mono',Consolas,monospace; font-size:12px; background:#f1f5f9; padding:1px 5px; border-radius:4px; }}
    .foot {{ margin-top:26px; padding-top:14px; border-top:1px solid #e2e8f0; font-size:12px; color:#64748b; }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="eyebrow">CORTEX Frontier X-Ray &middot; Auto-Generated Forensic Report</div>
    <h1>Weight &amp; SVD Forensic X-Ray: <code>{base}</code> &rarr; <code>{target}</code></h1>
    <div class="verdict">
      <strong>Automatic Provenance Classification: <code>{_html.escape(str(prov.get('classification', '')))}</code></strong><br/>
      {_html.escape(str(prov.get('summary', '')))}
    </div>
    <div class="fig">{svg}</div>
    <h2>1. Repository &amp; Shard Provenance</h2>
    <ul>
      <li><strong>Weight Shards Changed:</strong> <code>{sd.get('changed_shards', 0)} / {sd.get('total_shards', 0)}</code> (<code>{sd.get('changed_gib', 0)} GiB</code> changed; <code>{sd.get('identical_shards', 0)}</code> bit-identical, <code>{sd.get('identical_gib', 0)} GiB</code>)</li>
      <li><strong>Non-Weight / Template / Config Files Changed:</strong> <code>{nwd.get('n_changed', 0)} / {nwd.get('n_shared_non_weight', 0)}</code> ({_html.escape(changed_nw)})</li>
      <li><strong>Canonical Receipt SHA-256:</strong> <code>{sha}</code></li>
    </ul>
    <h2>2. Streamed Tensor Delta &amp; Exact SVD Table</h2>
    <table>
      <thead>
        <tr><th>Tensor</th><th>Dtype</th><th>Shape</th><th>Rel-L2 &Delta;W</th><th>Cosine</th><th>W_target PR</th><th>&Delta;W PR</th><th>&Delta;W k95</th><th>&Delta;W Top-1</th></tr>
      </thead>
      <tbody>
        {"".join(t_rows) or '<tr><td colspan="9">No 2D tensors streamed in this run.</td></tr>'}
      </tbody>
    </table>
    <div class="foot">Generated automatically by <code>cortex xray --report-html</code> (CORTEX Open Research Laboratory, MIT License). Zero full-checkpoint download required; zero live inference performed.</div>
  </div>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# v45.0 / X-Ray v3.0 Upgrades:
#   1. Parallel HTTP Byte-Range Header & Strided Full-Depth Layer Scanner
#   2. Streaming Row-Exact `lm_head` / `embed_tokens` Lexotomy Detector
#   3. Exact Top-k Left/Right Singular Vector Extraction & Cross-Layer Subspace Alignment
# ---------------------------------------------------------------------------

def parallel_fetch_headers(
    repo: str,
    rev: str,
    shards: list[str],
    *,
    max_workers: int = 8,
) -> dict[str, tuple[int, dict[str, Any]]]:
    """Fetch Safetensors headers for many shards concurrently via HTTP Range."""
    def _one(sh: str) -> tuple[str, tuple[int, dict[str, Any]]]:
        return sh, fetch_safetensors_header(repo, rev, sh)

    out: dict[str, tuple[int, dict[str, Any]]] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        for sh, val in ex.map(_one, shards):
            out[sh] = val
    return out


def probe_tensor_strided_diff(
    base_repo: str,
    base_rev: str,
    target_repo: str,
    target_rev: str,
    shard: str,
    base_start: int,
    base_meta: dict[str, Any],
    target_start: int,
    target_meta: dict[str, Any],
    *,
    probe_bytes: int = 65536,
) -> dict[str, Any]:
    """
    Fast strided byte-range comparison of a BF16/F16/F32/raw tensor between two checkpoints.
    Streams up to 3 evenly spaced windows (start, middle, end) to detect bit-exact identity OR
    estimate relative L2 drift without downloading hundreds of megabytes per layer!
    """
    b0, b1 = int(base_meta["data_offsets"][0]), int(base_meta["data_offsets"][1])
    t0, t1 = int(target_meta["data_offsets"][0]), int(target_meta["data_offsets"][1])
    sz = b1 - b0
    dtype = str(base_meta["dtype"])
    if sz != (t1 - t0):
        return {"byte_identical": False, "size_mismatch": True, "bytes": sz, "dtype": dtype}

    if sz <= probe_bytes * 2:
        windows = [(0, sz)]
    else:
        mid = max(0, (sz // 2) - (probe_bytes // 2))
        mid = (mid // 4) * 4
        end = max(0, sz - probe_bytes)
        end = (end // 4) * 4
        windows = [(0, probe_bytes), (mid, probe_bytes), (end, probe_bytes)]

    b_chunks: list[bytes] = []
    t_chunks: list[bytes] = []
    exact = True
    for off, ln in windows:
        bm = {"data_offsets": [b0 + off, b0 + off + ln]}
        tm = {"data_offsets": [t0 + off, t0 + off + ln]}
        br = stream_tensor_raw(base_repo, base_rev, shard, base_start, bm)
        tr = stream_tensor_raw(target_repo, target_rev, shard, target_start, tm)
        if br != tr:
            exact = False
        b_chunks.append(br)
        t_chunks.append(tr)

    out: dict[str, Any] = {
        "byte_identical": exact,
        "dtype": dtype,
        "shape": list(base_meta["shape"]),
        "bytes": sz,
        "probed_bytes": sum(len(c) for c in b_chunks),
    }
    if exact:
        out["est_rel_l2_delta"] = 0.0
        out["est_cosine"] = 1.0
        out["est_changed_elem_frac"] = 0.0
        return out

    b_raw = b"".join(b_chunks)
    t_raw = b"".join(t_chunks)
    if dtype == "BF16":
        n_el = len(b_raw) // 2
        bw = decode_bf16_bytes(b_raw[: n_el * 2], (n_el,)).astype(np.float64)
        tw = decode_bf16_bytes(t_raw[: n_el * 2], (n_el,)).astype(np.float64)
    elif dtype == "F16":
        n_el = len(b_raw) // 2
        bw = np.frombuffer(b_raw[: n_el * 2], dtype="<f2").astype(np.float64)
        tw = np.frombuffer(t_raw[: n_el * 2], dtype="<f2").astype(np.float64)
    elif dtype == "F32":
        n_el = len(b_raw) // 4
        bw = np.frombuffer(b_raw[: n_el * 4], dtype="<f4").astype(np.float64)
        tw = np.frombuffer(t_raw[: n_el * 4], dtype="<f4").astype(np.float64)
    else:
        bu = np.frombuffer(b_raw, dtype=np.uint8)
        tu = np.frombuffer(t_raw, dtype=np.uint8)
        out["est_changed_byte_frac"] = round(float((bu != tu).mean()), 6)
        return out

    bn = float(np.linalg.norm(bw))
    tn = float(np.linalg.norm(tw))
    dn = float(np.linalg.norm(tw - bw))
    out["est_rel_l2_delta"] = round(dn / max(bn, 1e-24), 6)
    out["est_cosine"] = round(float(np.sum(bw * tw) / max(bn * tn, 1e-24)), 6)
    out["est_changed_elem_frac"] = round(float((bw != tw).mean()), 6)
    out["est_max_abs_delta"] = round(float(np.max(np.abs(tw - bw))), 6) if bw.size else 0.0
    return out


def svd_subspace_summary(mat: np.ndarray, n_top: int = 12, return_left_k: int = 4) -> tuple[dict[str, Any], np.ndarray]:
    """
    Exact SVD spectrum + top-k LEFT singular vectors U[:, :k] (the output residual-stream directions!).
    Computes eigendecomposition on the smaller Gram matrix for speed on [7168, N] matrices, then
    recovers exact unit-norm left singular vectors `U[:, :return_left_k]`.
    """
    x = np.asarray(mat, dtype=np.float32)
    m, n = x.shape
    min_dim = min(m, n)
    if m <= n:
        G = (x @ x.T).astype(np.float64)
        evals_asc, evecs_asc = np.linalg.eigh(G)
        evals = np.maximum(evals_asc[::-1], 0.0)
        U_top = evecs_asc[:, ::-1][:, :return_left_k].copy()
    else:
        G = (x.T @ x).astype(np.float64)
        evals_asc, evecs_asc = np.linalg.eigh(G)
        evals = np.maximum(evals_asc[::-1], 0.0)
        V_top = evecs_asc[:, ::-1][:, :return_left_k]
        # U_i = (X @ V_i) / sigma_i
        XV = x.astype(np.float64) @ V_top
        s_top = np.sqrt(np.maximum(evals[:return_left_k], 1e-30))
        U_top = XV / s_top[None, :]
        norms = np.linalg.norm(U_top, axis=0, keepdims=True)
        U_top = U_top / np.maximum(norms, 1e-12)

    total = float(np.sum(evals))
    if total <= 1e-24:
        summary = {
            "frob_norm": 0.0, "min_dim": int(min_dim), "top1_energy_frac": 0.0,
            "top4_energy_frac": 0.0, "top8_energy_frac": 0.0, "top16_energy_frac": 0.0,
            "participation_ratio": 0.0, "pr_over_dim": 0.0, "k50": 0, "k90": 0, "k95": 0, "k99": 0,
            "top_svals": [],
        }
        return summary, np.zeros((m, return_left_k), dtype=np.float64)

    probs = evals / total
    pr = float((total ** 2) / max(float(np.sum(evals ** 2)), 1e-30))
    csum = np.cumsum(probs)
    summary = {
        "frob_norm": round(math.sqrt(total), 6),
        "min_dim": int(min_dim),
        "top1_energy_frac": round(float(probs[0]), 6),
        "top4_energy_frac": round(float(np.sum(probs[:4])), 6),
        "top8_energy_frac": round(float(np.sum(probs[:8])), 6),
        "top16_energy_frac": round(float(np.sum(probs[:16])), 6),
        "participation_ratio": round(pr, 2),
        "pr_over_dim": round(pr / max(min_dim, 1), 6),
        "k50": int(np.searchsorted(csum, 0.50) + 1),
        "k90": int(np.searchsorted(csum, 0.90) + 1),
        "k95": int(np.searchsorted(csum, 0.95) + 1),
        "k99": int(np.searchsorted(csum, 0.99) + 1),
        "top_svals": [round(float(math.sqrt(v)), 5) for v in evals[:n_top]],
    }
    return summary, U_top


def scan_vocab_row_diff_stream(
    base_repo: str,
    base_rev: str,
    target_repo: str,
    target_rev: str,
    shard: str,
    base_start: int,
    base_meta: dict[str, Any],
    target_start: int,
    target_meta: dict[str, Any],
    *,
    rows_per_chunk: int = 2048,
    max_workers: int = 6,
) -> dict[str, Any]:
    """
    Streaming row-exact vocabulary/lm_head Lexotomy scanner (ZERO disk cache!).
    Streams `[vocab_size, hidden_size]` BF16/F16/F32 weight matrices in concurrent HTTP Range
    chunks, identifies EVERY single modified token row out of the entire vocabulary, and computes
    exact row-level Frobenius/cosine/norm shifts (`||DeltaW[tok]|| / ||W_base[tok]||`).
    """
    dtype = str(base_meta["dtype"])
    shape = tuple(int(x) for x in base_meta["shape"])
    vocab_size, hidden_size = shape[0], shape[1]
    elem_bytes = 2 if dtype in ("BF16", "F16") else 4
    row_bytes = hidden_size * elem_bytes
    b_off0 = int(base_meta["data_offsets"][0])
    t_off0 = int(target_meta["data_offsets"][0])

    chunks: list[tuple[int, int]] = []
    for r0 in range(0, vocab_size, rows_per_chunk):
        r1 = min(vocab_size, r0 + rows_per_chunk)
        chunks.append((r0, r1))

    def _scan_chunk(pair: tuple[int, int]) -> tuple[int, list[dict[str, Any]], float]:
        r0, r1 = pair
        n_rows = r1 - r0
        byte_start = r0 * row_bytes
        byte_len = n_rows * row_bytes
        bm = {"data_offsets": [b_off0 + byte_start, b_off0 + byte_start + byte_len]}
        tm = {"data_offsets": [t_off0 + byte_start, t_off0 + byte_start + byte_len]}
        br = stream_tensor_raw(base_repo, base_rev, shard, base_start, bm)
        tr = stream_tensor_raw(target_repo, target_rev, shard, target_start, tm)
        if br == tr:
            return n_rows, [], 0.0

        # Decode only chunks that actually contain at least 1 byte diff!
        if dtype == "BF16":
            bw = decode_bf16_bytes(br, (n_rows, hidden_size))
            tw = decode_bf16_bytes(tr, (n_rows, hidden_size))
        elif dtype == "F16":
            bw = np.frombuffer(br, dtype="<f2").reshape((n_rows, hidden_size)).astype(np.float32)
            tw = np.frombuffer(tr, dtype="<f2").reshape((n_rows, hidden_size)).astype(np.float32)
        else:
            bw = np.frombuffer(br, dtype="<f4").reshape((n_rows, hidden_size)).copy()
            tw = np.frombuffer(tr, dtype="<f4").reshape((n_rows, hidden_size)).copy()

        diff_mask = np.any(bw != tw, axis=1)
        changed_idxs = np.nonzero(diff_mask)[0]
        rows_out: list[dict[str, Any]] = []
        chunk_sq_delta = 0.0
        for local_i in changed_idxs:
            b_row = bw[local_i].astype(np.float64)
            t_row = tw[local_i].astype(np.float64)
            d_row = t_row - b_row
            bn = float(np.linalg.norm(b_row))
            tn = float(np.linalg.norm(t_row))
            dn = float(np.linalg.norm(d_row))
            chunk_sq_delta += dn * dn
            cos = float(np.sum(b_row * t_row) / max(bn * tn, 1e-24))
            rows_out.append({
                "token_id": int(r0 + int(local_i)),
                "base_norm": round(bn, 5),
                "target_norm": round(tn, 5),
                "norm_ratio": round(tn / max(bn, 1e-24), 6),
                "delta_norm": round(dn, 5),
                "rel_l2_delta": round(dn / max(bn, 1e-24), 6),
                "cosine": round(cos, 6),
                "max_abs_delta": round(float(np.max(np.abs(d_row))), 6),
            })
        return n_rows, rows_out, chunk_sq_delta

    t_s = time.perf_counter()
    all_changed: list[dict[str, Any]] = []
    scanned = 0
    total_sq_delta = 0.0
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        for n_r, rows_o, sq_d in ex.map(_scan_chunk, chunks):
            scanned += n_r
            all_changed.extend(rows_o)
            total_sq_delta += sq_d

    all_changed.sort(key=lambda x: x["rel_l2_delta"], reverse=True)
    return {
        "vocab_size": vocab_size,
        "hidden_size": hidden_size,
        "dtype": dtype,
        "rows_scanned": scanned,
        "changed_rows_count": len(all_changed),
        "identical_rows_count": scanned - len(all_changed),
        "changed_rows_frac": round(len(all_changed) / max(scanned, 1), 8),
        "total_delta_frob": round(math.sqrt(total_sq_delta), 5),
        "scan_seconds": round(time.perf_counter() - t_s, 2),
        "changed_rows": all_changed[:256],
    }


# ---------------------------------------------------------------------------
# v45.0 / X-Ray v4.0 Upgrades — Static Weight Reverse-Engineering Engine:
#   1. Exact Surgery Operator & Alpha Recovery (`W' = (I - alpha * u u^T) W` vs Additive LoRA/SFT)
#   2. Streaming Static Logit-Lens Concept Decoder (`lm_head @ (rms_norm_w * u_k)` -> Human Words!)
#   3. Merge / Sparsity / SLERP / TIES-DARE Forensic Fingerprinter
#   4. MoE Router Gate Expert-Shift Auditor
# ---------------------------------------------------------------------------

def decompose_surgery_operator(
    w_base: np.ndarray,
    w_target: np.ndarray,
    *,
    n_dirs: int = 12,
) -> dict[str, Any]:
    """
    Mathematically separates Orthogonal Projection (`W' = (I - alpha * P) W`) from
    Additive Fine-Tuning / LoRA (`W' = W + BA`) and recovers the EXACT per-direction
    surgery strength `alpha_j` and projection R^2 purely from static weights!

    For each top left singular vector `u_j` of `DeltaW = W_target - W_base`:
      c_base  = u_j^T @ W_base
      c_delta = u_j^T @ DeltaW
      alpha_j = -<c_delta, c_base> / ||c_base||^2
      R2_proj = <c_delta, c_base>^2 / (||c_delta||^2 * ||c_base||^2)
    Interpretation:
      - R2_proj ~ 1.0, alpha ~ 1.0  -> Exact 100% orthogonal projection (abliteration)
      - R2_proj ~ 1.0, alpha ~ 0.5  -> Exact 50% damping OR 50/50 blend with unedited checkpoint
      - R2_proj ~ 1.0, alpha ~ 2..4 -> Exact Householder reflection / over-projection
      - R2_proj < 0.25              -> Pure additive update (LoRA / SFT / RL)
    """
    b64 = np.asarray(w_base, dtype=np.float64)
    t64 = np.asarray(w_target, dtype=np.float64)
    dw = (w_target - w_base).astype(np.float32)
    svd_info, u_top = svd_subspace_summary(dw, n_top=max(n_dirs, 12), return_left_k=n_dirs)
    svals = svd_info.get("top_svals", [])

    per_dir: list[dict[str, Any]] = []
    r2_list: list[float] = []
    alpha_list: list[float] = []
    for j in range(min(n_dirs, u_top.shape[1], len(svals))):
        uj = u_top[:, j]
        c_base = uj @ b64
        c_delta = uj @ (t64 - b64)
        nb2 = float(np.dot(c_base, c_base))
        nd2 = float(np.dot(c_delta, c_delta))
        dot = float(np.dot(c_delta, c_base))
        alpha_j = -dot / max(nb2, 1e-24)
        r2_j = (dot * dot) / max(nb2 * nd2, 1e-24)
        # Check residual norm ratio along u_j: ||u_j^T W_target|| / ||u_j^T W_base||
        c_targ = uj @ t64
        rem_ratio = math.sqrt(float(np.dot(c_targ, c_targ)) / max(nb2, 1e-24))
        per_dir.append({
            "dir_index": j + 1,
            "sval": float(svals[j]),
            "alpha_hat": round(alpha_j, 5),
            "r2_projection": round(r2_j, 5),
            "surviving_norm_ratio": round(rem_ratio, 5),
        })
        if j < 8:
            r2_list.append(r2_j)
            alpha_list.append(alpha_j)

    med_r2 = float(np.median(r2_list)) if r2_list else 0.0
    med_alpha = float(np.median(alpha_list)) if alpha_list else 0.0
    if med_r2 >= 0.85:
        if med_alpha >= 1.5:
            op_class = "HOUSEHOLDER_REFLECTION_OR_OVERPROJECTION"
        elif med_alpha >= 0.80:
            op_class = "EXACT_ORTHOGONAL_PROJECTION"
        elif med_alpha >= 0.30:
            op_class = "PARTIAL_OR_BLENDED_ORTHOGONAL_PROJECTION"
        else:
            op_class = "WEAK_PROJECTION_DAMPING"
    elif med_r2 >= 0.40:
        op_class = "HYBRID_PROJECTION_PLUS_ADDITIVE"
    else:
        op_class = "ADDITIVE_LORA_OR_SFT_UPDATE"

    return {
        "operator_class": op_class,
        "top8_median_r2_projection": round(med_r2, 5),
        "top8_median_alpha": round(med_alpha, 5),
        "per_direction": per_dir,
        "svd_summary": svd_info,
        "u_top": u_top,
    }


def decode_subspace_via_logit_lens_stream(
    repo: str,
    rev: str,
    shard: str,
    data_start: int,
    lm_head_meta: dict[str, Any],
    directions: np.ndarray,  # [hidden_size, K] float64 unit directions in residual stream
    vocab_map: dict[int, str],
    *,
    norm_weight: np.ndarray | None = None,
    top_k_tokens: int = 15,
    rows_per_chunk: int = 4096,
    max_workers: int = 6,
) -> dict[str, Any]:
    """
    STATIC LOGIT-LENS CONCEPT DECODER (ZERO GPU, ZERO INFERENCE, ZERO DISK CACHE!):
    Projects surgical residual-stream directions `U[:, j]` (optionally scaled by final
    RMSNorm weight `norm_weight`) directly onto ALL vocabulary rows of `lm_head.weight`
    streamed over HTTP Range, translating each removed matrix direction into exact human
    words (top-K positive and top-K negative tokens)!
    """
    dtype = str(lm_head_meta["dtype"])
    shape = tuple(int(x) for x in lm_head_meta["shape"])
    vocab_size, hidden_size = shape[0], shape[1]
    elem_bytes = 2 if dtype in ("BF16", "F16") else 4
    row_bytes = hidden_size * elem_bytes
    off0 = int(lm_head_meta["data_offsets"][0])

    dirs = np.asarray(directions, dtype=np.float32)  # [D, K]
    if norm_weight is not None:
        nw = np.asarray(norm_weight, dtype=np.float32).reshape(hidden_size, 1)
        dirs = dirs * nw
    # Normalize each probe direction to unit L2 after norm weighting for comparable logit scales
    col_norms = np.linalg.norm(dirs, axis=0, keepdims=True)
    dirs = dirs / np.maximum(col_norms, 1e-12)
    n_dirs = dirs.shape[1]

    chunks = [(r0, min(vocab_size, r0 + rows_per_chunk)) for r0 in range(0, vocab_size, rows_per_chunk)]

    def _proj_chunk(pair: tuple[int, int]) -> tuple[int, np.ndarray]:
        r0, r1 = pair
        n_r = r1 - r0
        meta = {"data_offsets": [off0 + r0 * row_bytes, off0 + r1 * row_bytes]}
        raw = stream_tensor_raw(repo, rev, shard, data_start, meta)
        if dtype == "BF16":
            w = decode_bf16_bytes(raw, (n_r, hidden_size))
        elif dtype == "F16":
            w = np.frombuffer(raw, dtype="<f2").reshape((n_r, hidden_size)).astype(np.float32)
        else:
            w = np.frombuffer(raw, dtype="<f4").reshape((n_r, hidden_size))
        return r0, (w @ dirs).astype(np.float32)  # [n_r, K]

    t0 = time.perf_counter()
    scores = np.empty((vocab_size, n_dirs), dtype=np.float32)
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        for r0, sc in ex.map(_proj_chunk, chunks):
            scores[r0 : r0 + sc.shape[0]] = sc

    decoded_dirs: list[dict[str, Any]] = []
    for j in range(n_dirs):
        col = scores[:, j]
        pos_ids = np.argsort(col)[-top_k_tokens:][::-1]
        neg_ids = np.argsort(col)[:top_k_tokens]
        decoded_dirs.append({
            "dir_index": j + 1,
            "score_std": round(float(np.std(col)), 5),
            "top_positive": [
                {"token_id": int(tid), "token_repr": repr(vocab_map.get(int(tid), f"<{tid}>")), "logit": round(float(col[tid]), 4)}
                for tid in pos_ids
            ],
            "top_negative": [
                {"token_id": int(tid), "token_repr": repr(vocab_map.get(int(tid), f"<{tid}>")), "logit": round(float(col[tid]), 4)}
                for tid in neg_ids
            ],
        })

    return {
        "vocab_size": vocab_size,
        "n_directions_decoded": n_dirs,
        "used_rms_norm_weight": norm_weight is not None,
        "scan_seconds": round(time.perf_counter() - t0, 2),
        "directions": decoded_dirs,
    }


def fingerprint_merge_and_sparsity(w_base: np.ndarray, w_target: np.ndarray) -> dict[str, Any]:
    """Detect Linear Merge vs SLERP (norm-preserving) vs TIES/DARE (sparse zero-diff masks)."""
    b = np.asarray(w_base, dtype=np.float64)
    t = np.asarray(w_target, dtype=np.float64)
    dw = t - b
    exact_zero_frac = float((dw == 0.0).mean())
    row_nb = np.linalg.norm(b, axis=-1)
    row_nt = np.linalg.norm(t, axis=-1)
    ratios = row_nt / np.maximum(row_nb, 1e-24)
    med_ratio = float(np.median(ratios))
    slerp_band = float((np.abs(ratios - 1.0) < 1e-4).mean())
    if exact_zero_frac > 0.25 and exact_zero_frac < 0.99:
        style = "SPARSE_PRUNED_OR_TIES_DARE"
    elif slerp_band > 0.90:
        style = "NORM_CONSERVING_SLERP_OR_ROTATION"
    elif med_ratio < 0.9995:
        style = "NORM_SHRINKING_PROJECTION_OR_LINEAR_MERGE"
    else:
        style = "DENSE_UNCONSTRAINED_UPDATE"
    return {
        "merge_or_edit_style": style,
        "exact_zero_diff_frac": round(exact_zero_frac, 5),
        "median_row_norm_ratio": round(med_ratio, 6),
        "min_row_norm_ratio": round(float(np.min(ratios)), 6),
        "max_row_norm_ratio": round(float(np.max(ratios)), 6),
        "norm_conserved_frac_1e4": round(slerp_band, 5),
    }


def audit_moe_router_rows(w_gate_base: np.ndarray, w_gate_target: np.ndarray, top_k: int = 8) -> dict[str, Any]:
    """Row-wise forensic audit of an MoE router gate `[n_experts, d_model]`."""
    b = np.asarray(w_gate_base, dtype=np.float64)
    t = np.asarray(w_gate_target, dtype=np.float64)
    diff_rows = np.any(b != t, axis=1)
    n_exp = b.shape[0]
    n_changed = int(diff_rows.sum())
    if n_changed == 0:
        return {"n_experts": n_exp, "changed_experts": 0, "all_bit_identical": True, "top_shifted_experts": []}
    d_norms = np.linalg.norm(t - b, axis=1)
    b_norms = np.maximum(np.linalg.norm(b, axis=1), 1e-24)
    rel = d_norms / b_norms
    top_idx = np.argsort(rel)[-top_k:][::-1]
    return {
        "n_experts": n_exp,
        "changed_experts": n_changed,
        "all_bit_identical": False,
        "median_rel_l2": round(float(np.median(rel)), 6),
        "max_rel_l2": round(float(np.max(rel)), 6),
        "top_shifted_experts": [{"expert_id": int(i), "rel_l2_delta": round(float(rel[i]), 6)} for i in top_idx],
    }


def estimate_portable_residual_patch_footprint(
    *,
    hidden_size: int,
    per_layer_ranks: list[int],
    n_lexotomy_tokens: int = 0,
    changed_shard_bytes: int = 0,
    dtype_bytes: int = 4,
) -> dict[str, Any]:
    """
    Compute the exact lossless FP32 runtime residual-stream patch footprint (`U_L` basis +
    per-direction `alpha_L` scalars + optional `lm_head` scalar token ratios) vs. rewriting
    multi-hundred-GB / multi-TB checkpoints in-place.
    """
    total_dirs = int(sum(max(0, int(r)) for r in per_layer_ranks))
    # Each direction stores `hidden_size` FP32 floats + 1 FP32 alpha scalar
    proj_bytes = total_dirs * (int(hidden_size) + 1) * int(dtype_bytes)
    # Each Lexotomy token stores (int32 token_id + float32 scalar ratio) = 8 bytes!
    lex_bytes = int(n_lexotomy_tokens) * 8
    total_bytes = proj_bytes + lex_bytes
    mib = total_bytes / (1024 ** 2)
    compression = (changed_shard_bytes / max(total_bytes, 1)) if changed_shard_bytes > 0 else 0.0
    return {
        "hidden_size": int(hidden_size),
        "num_layers_patched": len(per_layer_ranks),
        "total_projection_directions": total_dirs,
        "n_lexotomy_tokens": int(n_lexotomy_tokens),
        "patch_bytes": int(total_bytes),
        "patch_mib": round(mib, 4),
        "changed_shard_gib": round(changed_shard_bytes / (1024 ** 3), 2) if changed_shard_bytes > 0 else 0.0,
        "compression_ratio_vs_shards": round(compression, 1),
    }




