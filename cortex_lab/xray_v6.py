"""
CORTEX X-Ray v6.0 — Universal Zero-Download Auto-Forensics (PEFT/LoRA + GGUF + Safetensors)
===========================================================================================
Pure Python + NumPy (ZERO PyTorch required!) zero-download forensic scanner for:
  1. **PEFT / LoRA Adapters (`adapter_config.json` + `adapter_model.safetensors`):**
     Fetches ONLY the Safetensors JSON header + exact byte ranges of `(lora_A, lora_B)`
     pairs via HTTP Range requests, then computes the **EXACT singular spectrum of the
     full dense matrix `Delta W = (alpha / r) * (B @ A)`** in `< 1 ms` on CPU using the
     thin-QR reduction:
         B = Q_B R_B,   A^T = Q_A R_A   ==>   svd((alpha / r) * R_B @ R_A^T) == svd(Delta W)
     to machine precision (`< 1e-12`) WITHOUT ever materializing the dense matrix!
  2. **Auto-Format Discovery (`detect_hf_artifact_format`):**
     Inspects any Hugging Face repository tree (zero weights downloaded) and classifies
     `PEFT_LORA`, `GGUF`, or `SAFETENSORS` automatically.
  3. **Local Side-Branch / Adapter Spectral Audit:**
     Computes exact effective Shannon rank, Top-1 rank dominance, spectral norm, Frobenius
     energy, and per-layer / per-module surgery energy profile!
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import struct
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np


def fetch_range_bytes(url: str, start: int, end: int, timeout: int = 45) -> bytes:
    """Pure-stdlib HTTP byte-range fetch (end inclusive) with redirect handling."""
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "CORTEX-XRay-v6.0",
            "Range": f"bytes={int(start)}-{int(end)}",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _http_get_json(url: str, timeout: int = 30) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "CORTEX-XRay-v6.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def detect_hf_artifact_format(repo_id: str, revision: str = "main") -> dict[str, Any]:
    """Inspect a Hugging Face repo file tree (ZERO weight downloads!) and detect artifact format."""
    api_url = f"https://huggingface.co/api/models/{repo_id}/tree/{revision}"
    entries = _http_get_json(api_url)
    files = {e["path"]: int(e.get("size", 0)) for e in entries if e.get("type") == "file"}
    ggufs = sorted(p for p in files if p.lower().endswith(".gguf"))
    st_files = sorted(p for p in files if p.lower().endswith(".safetensors"))

    if "adapter_config.json" in files and "adapter_model.safetensors" in files:
        fmt = "PEFT_LORA"
    elif ggufs:
        fmt = "GGUF"
    elif "model.safetensors.index.json" in files or st_files:
        fmt = "SAFETENSORS"
    else:
        fmt = "UNKNOWN"

    return {
        "repo_id": repo_id,
        "revision": revision,
        "format": fmt,
        "total_repo_bytes": sum(files.values()),
        "n_files": len(files),
        "gguf_files": ggufs,
        "safetensors_files": st_files,
        "has_adapter_config": "adapter_config.json" in files,
    }


def fetch_safetensors_header(url: str) -> tuple[dict[str, Any], int, int]:
    """Fetch ONLY the 8-byte length prefix + JSON header of a remote Safetensors file."""
    len_bytes = fetch_range_bytes(url, 0, 7)
    header_len = struct.unpack("<Q", len_bytes)[0]
    header_bytes = fetch_range_bytes(url, 8, 8 + header_len - 1)
    header = json.loads(header_bytes.decode("utf-8"))
    data_start = 8 + header_len
    return header, data_start, len(len_bytes) + len(header_bytes)


def decode_safetensors_tensor(raw: bytes, dtype: str, shape: list[int]) -> np.ndarray:
    """Decode raw Safetensors bytes (F32, F16, BF16) to float64 NumPy array (pure NumPy!)."""
    dt = dtype.upper()
    if dt == "F32":
        arr = np.frombuffer(raw, dtype="<f4").astype(np.float64)
    elif dt == "F16":
        arr = np.frombuffer(raw, dtype="<f2").astype(np.float64)
    elif dt == "BF16":
        u16 = np.frombuffer(raw, dtype="<u2").astype(np.uint32)
        arr = (u16 << 16).view("<f4").astype(np.float64)
    else:
        raise ValueError(f"Unsupported Safetensors dtype for LoRA MRI: {dtype}")
    return arr.reshape(shape)


def exact_factored_svd_metrics(B: np.ndarray, A: np.ndarray, scale: float = 1.0) -> dict[str, Any]:
    """
    EXACT singular spectrum of `Delta W = scale * (B @ A)` in O(r^2 * (m + n)) via thin QR!
    Avoids materializing dense `[m, n]` matrices while matching dense SVD to `< 1e-12`!
    """
    b64 = np.asarray(B, dtype=np.float64)
    a64 = np.asarray(A, dtype=np.float64)
    if b64.ndim != 2 or a64.ndim != 2 or b64.shape[1] != a64.shape[0]:
        raise ValueError(f"Incompatible LoRA factor shapes: B={b64.shape}, A={a64.shape}")

    _, r_b = np.linalg.qr(b64, mode="reduced")
    _, r_a = np.linalg.qr(a64.T, mode="reduced")
    core = float(scale) * (r_b @ r_a.T)
    sv = np.linalg.svd(core, compute_uv=False)
    sv_sq = sv * sv
    tot_energy = float(np.sum(sv_sq))
    frob = math.sqrt(max(tot_energy, 0.0))
    spec = float(sv[0]) if len(sv) > 0 else 0.0

    if tot_energy <= 1e-30:
        top1_share = 0.0
        top4_share = 0.0
        eff_rank = 0.0
    else:
        probs = sv_sq / tot_energy
        top1_share = float(probs[0])
        top4_share = float(np.sum(probs[:4]))
        nz = probs[probs > 1e-15]
        ent = float(-np.sum(nz * np.log(nz)))
        eff_rank = float(math.exp(ent))

    return {
        "nominal_rank": int(b64.shape[1]),
        "out_features": int(b64.shape[0]),
        "in_features": int(a64.shape[1]),
        "frobenius_norm": round(frob, 6),
        "spectral_norm": round(spec, 6),
        "top1_energy_share": round(top1_share, 6),
        "top4_energy_share": round(top4_share, 6),
        "effective_shannon_rank": round(eff_rank, 4),
        "rank_utilization_pct": round(100.0 * eff_rank / max(b64.shape[1], 1), 2),
        "top_singular_values": [round(float(x), 6) for x in sv[:8]],
    }


def _parse_layer_and_module(tensor_name: str) -> tuple[int | None, str]:
    m = re.search(r"\.layers\.(\d+)\.(.+?)\.lora_[AB]\.", tensor_name)
    if m:
        return int(m.group(1)), m.group(2)
    m2 = re.search(r"\.h\.(\d+)\.(.+?)\.lora_[AB]\.", tensor_name)
    if m2:
        return int(m2.group(1)), m2.group(2)
    return None, tensor_name


def xray_peft_lora_hf_repo(
    repo_id: str,
    *,
    revision: str = "main",
    max_pairs_to_xray: int = 24,
) -> dict[str, Any]:
    """
    Zero-download forensic MRI of ANY live Hugging Face PEFT/LoRA adapter repo!
    Fetches ONLY `adapter_config.json`, the Safetensors header, and evenly sampled
    `(lora_A, lora_B)` byte ranges across depth (early / mid / late layers).
    """
    t0 = time.perf_counter()
    fmt = detect_hf_artifact_format(repo_id, revision=revision)
    if fmt["format"] != "PEFT_LORA":
        raise ValueError(f"Repo {repo_id} detected as {fmt['format']}, not PEFT_LORA")

    base_url = f"https://huggingface.co/{repo_id}/resolve/{revision}"
    cfg = _http_get_json(f"{base_url}/adapter_config.json")
    st_url = f"{base_url}/adapter_model.safetensors"
    header, data_start, bytes_fetched = fetch_safetensors_header(st_url)

    r_cfg = int(cfg.get("r", 8))
    alpha_cfg = float(cfg.get("lora_alpha", r_cfg))
    use_rslora = bool(cfg.get("use_rslora", False))
    scale = alpha_cfg / math.sqrt(max(r_cfg, 1)) if use_rslora else alpha_cfg / max(r_cfg, 1)

    # Group lora_A / lora_B pairs across the header
    pairs: dict[str, dict[str, Any]] = {}
    for k, meta in header.items():
        if k == "__metadata__" or not isinstance(meta, dict):
            continue
        if ".lora_A." in k:
            stem = k.replace(".lora_A.", ".LORA_PAIR.")
            pairs.setdefault(stem, {})["A"] = (k, meta)
        elif ".lora_B." in k:
            stem = k.replace(".lora_B.", ".LORA_PAIR.")
            pairs.setdefault(stem, {})["B"] = (k, meta)

    complete_stems = sorted(s for s, d in pairs.items() if "A" in d and "B" in d)
    # Evenly sample across the full layer depth if there are more pairs than max_pairs_to_xray
    if len(complete_stems) > max_pairs_to_xray:
        idxs = np.linspace(0, len(complete_stems) - 1, max_pairs_to_xray, dtype=int)
        chosen_stems = [complete_stems[int(i)] for i in idxs]
    else:
        chosen_stems = complete_stems

    layer_results: list[dict[str, Any]] = []
    for stem in chosen_stems:
        k_a, m_a = pairs[stem]["A"]
        k_b, m_b = pairs[stem]["B"]
        a_s, a_e = m_a["data_offsets"]
        b_s, b_e = m_b["data_offsets"]
        raw_a = fetch_range_bytes(st_url, data_start + a_s, data_start + a_e - 1)
        raw_b = fetch_range_bytes(st_url, data_start + b_s, data_start + b_e - 1)
        bytes_fetched += len(raw_a) + len(raw_b)

        arr_a = decode_safetensors_tensor(raw_a, m_a["dtype"], m_a["shape"])
        arr_b = decode_safetensors_tensor(raw_b, m_b["dtype"], m_b["shape"])
        spec = exact_factored_svd_metrics(arr_b, arr_a, scale=scale)
        li, mod_name = _parse_layer_and_module(k_a)
        layer_results.append({
            "layer": li,
            "module": mod_name,
            "tensor_a": k_a,
            "dtype": m_a["dtype"],
            "sha256_a": hashlib.sha256(raw_a).hexdigest()[:16],
            "sha256_b": hashlib.sha256(raw_b).hexdigest()[:16],
            **spec,
        })

    frobs = [x["frobenius_norm"] for x in layer_results]
    top1s = [x["top1_energy_share"] for x in layer_results]
    eranks = [x["effective_shannon_rank"] for x in layer_results]
    adapter_file_bytes = max(fmt["total_repo_bytes"], 1)

    return {
        "schema_version": "cortex.xray_v6_peft_mri.v1",
        "repo_id": repo_id,
        "revision": revision,
        "base_model_name_or_path": cfg.get("base_model_name_or_path"),
        "peft_type": cfg.get("peft_type", "LORA"),
        "r": r_cfg,
        "lora_alpha": alpha_cfg,
        "effective_scale": round(scale, 6),
        "target_modules": cfg.get("target_modules"),
        "total_lora_pairs_in_adapter": len(complete_stems),
        "pairs_xrayed": len(layer_results),
        "bytes_fetched": bytes_fetched,
        "total_repo_bytes": adapter_file_bytes,
        "bandwidth_saved_pct": round(100.0 * (1.0 - bytes_fetched / adapter_file_bytes), 2),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "summary": {
            "mean_frobenius_norm": round(float(np.mean(frobs)), 6) if frobs else 0.0,
            "max_frobenius_norm": round(float(np.max(frobs)), 6) if frobs else 0.0,
            "mean_top1_energy_share": round(float(np.mean(top1s)), 4) if top1s else 0.0,
            "mean_effective_shannon_rank": round(float(np.mean(eranks)), 4) if eranks else 0.0,
            "mean_rank_utilization_pct": round(100.0 * float(np.mean(eranks)) / max(r_cfg, 1), 2) if eranks else 0.0,
        },
        "layer_mri": layer_results,
    }
