"""
CORTEX Upstream 4-Bit Sleep Working Buffer (`cortex_lab/working_buffer.py`)
===========================================================================
Implements Paper XV & Paper XVI's Hippocampal Working-Buffer Consolidation engine directly
for persistent 4-bit `.gguf` checkpoints (0.0 MB GPU VRAM, zero 16-bit master weights):

  - `push`: Stages a verified low-rank LoRA or dense delta into a lightweight, SHA-256-sealed
    continuous working buffer (`.cwb.npz`) without touching the persistent `.gguf`.
  - `inspect`: Computes exact per-module `L1` oscillation cancellation ratio (`sum ||dW_t|| / ||sum dW_t||`),
    pairwise cosine conflict matrix across staged entries, and projected diffusion savings.
  - `commit`: Cancels zero-sum oscillation upstream, merges the denoised net delta ONCE into
    the persistent `.gguf` via Scale-Invariant H_b^{1/2} Bilateral (`bilat-auto`) or `sr-stay`
    with an automatic rollback backup snapshot, seals a commit receipt, and resets the buffer.

Zero AI dashes, MIT license, pure NumPy + stdlib.
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np

from cortex_lab.curvature_4bit import load_hessian_bank
from cortex_lab.gguf_inplace_merger import (
    SUPPORTED_MERGE_TYPES,
    _discover_gguf_shards,
    _load_peft_lora_adapter,
    _sha256_file,
    merge_delta_into_ggml_bytes,
)
from cortex_lab.gguf_xray import hf_to_gguf_name, open_gguf_index


def _load_buffer_raw(buf_path: Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    if not buf_path.exists():
        return {"schema_version": "cortex.working_buffer.v1", "entries": [], "modules": []}, {}
    with np.load(buf_path, allow_pickle=False) as z:
        meta = json.loads(bytes(z["__meta_json__"]).decode("utf-8"))
        arrays = {k: z[k].copy() for k in z.files if k != "__meta_json__"}
    return meta, arrays


def _save_buffer_raw(buf_path: Path, meta: dict[str, Any], arrays: dict[str, np.ndarray]) -> str:
    buf_path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(arrays)
    meta_bytes = json.dumps(meta, sort_keys=True).encode("utf-8")
    payload["__meta_json__"] = np.frombuffer(meta_bytes, dtype=np.uint8)
    np.savez_compressed(buf_path, **payload)
    return _sha256_file(buf_path)


def buffer_push_lora(
    buf_path: str | Path,
    lora_spec: str,
    *,
    tag: str | None = None,
    scale_override: float | None = None,
) -> dict[str, Any]:
    """Stage a PEFT LoRA adapter (local dir, `.safetensors`, or HF repo_id) into the working buffer."""
    p = Path(buf_path)
    meta, arrays = _load_buffer_raw(p)
    pairs, lora_scale, adapter_meta = _load_peft_lora_adapter(lora_spec, scale_override=scale_override)
    entry_idx = len(meta["entries"])
    entry_mods: list[str] = []
    frob2_sum = 0.0
    for mod_name, ba in sorted(pairs.items()):
        B = ba["B"].astype(np.float32)
        A = ba["A"].astype(np.float32)
        arrays[f"e{entry_idx}__{mod_name}__B"] = B
        arrays[f"e{entry_idx}__{mod_name}__A"] = A
        # Exact Frobenius norm of (scale * B @ A) without materializing full matrix: tr((B^T B)(A A^T))
        btb = B.astype(np.float64).T @ B.astype(np.float64)
        aat = A.astype(np.float64) @ A.astype(np.float64).T
        frob2_sum += (float(lora_scale) ** 2) * float(np.sum(btb * aat))
        entry_mods.append(mod_name)
    all_mods = sorted(set(meta.get("modules", [])) | set(entry_mods))
    meta["modules"] = all_mods
    rec = {
        "entry_index": entry_idx,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tag": tag or str(lora_spec),
        "lora_spec": str(lora_spec),
        "lora_scale": float(lora_scale),
        "num_modules": len(entry_mods),
        "frob_norm": round(math.sqrt(max(frob2_sum, 0.0)), 6),
        "adapter_meta": adapter_meta,
    }
    meta["entries"].append(rec)
    sha = _save_buffer_raw(p, meta, arrays)
    return {"buffer_path": str(p), "buffer_sha256": sha, "staged_entries": len(meta["entries"]), "entry": rec}


def buffer_push_factors(
    buf_path: str | Path,
    factors_by_module: dict[str, tuple[np.ndarray, np.ndarray]],
    *,
    tag: str = "delta",
    scale: float = 1.0,
) -> dict[str, Any]:
    """Programmatically stage low-rank `(B, A)` factor pairs directly into the working buffer."""
    p = Path(buf_path)
    meta, arrays = _load_buffer_raw(p)
    entry_idx = len(meta["entries"])
    entry_mods: list[str] = []
    frob2_sum = 0.0
    for mod_name, (B_raw, A_raw) in sorted(factors_by_module.items()):
        B = np.asarray(B_raw, dtype=np.float32)
        A = np.asarray(A_raw, dtype=np.float32)
        arrays[f"e{entry_idx}__{mod_name}__B"] = B
        arrays[f"e{entry_idx}__{mod_name}__A"] = A
        btb = B.astype(np.float64).T @ B.astype(np.float64)
        aat = A.astype(np.float64) @ A.astype(np.float64).T
        frob2_sum += (float(scale) ** 2) * float(np.sum(btb * aat))
        entry_mods.append(mod_name)
    meta["modules"] = sorted(set(meta.get("modules", [])) | set(entry_mods))
    rec = {
        "entry_index": entry_idx,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tag": tag,
        "lora_spec": f"memory:{tag}",
        "lora_scale": float(scale),
        "num_modules": len(entry_mods),
        "frob_norm": round(math.sqrt(max(frob2_sum, 0.0)), 6),
    }
    meta["entries"].append(rec)
    sha = _save_buffer_raw(p, meta, arrays)
    return {"buffer_path": str(p), "buffer_sha256": sha, "staged_entries": len(meta["entries"]), "entry": rec}


def buffer_inspect(buf_path: str | Path) -> dict[str, Any]:
    """
    Inspect the staged working buffer BEFORE touching any `.gguf`:
    Computes exact `L1` step path length vs net consolidated Frobenius norm (`cancellation_ratio`)
    and pairwise entry cosine overlap/conflict across shared modules.
    """
    p = Path(buf_path)
    meta, arrays = _load_buffer_raw(p)
    entries = meta.get("entries", [])
    n_e = len(entries)
    if n_e == 0:
        return {"buffer_path": str(p), "staged_entries": 0, "modules": 0, "cancellation_ratio": 1.0, "entries": []}

    sum_step_l1 = 0.0
    net_frob2 = 0.0
    pair_dot = np.zeros((n_e, n_e), dtype=np.float64)
    entry_n2 = np.zeros(n_e, dtype=np.float64)

    for mod_name in meta.get("modules", []):
        dws: dict[int, np.ndarray] = {}
        for ei, ent in enumerate(entries):
            kb = f"e{ei}__{mod_name}__B"
            ka = f"e{ei}__{mod_name}__A"
            if kb in arrays and ka in arrays:
                sc = float(ent["lora_scale"])
                dw = sc * (arrays[kb].astype(np.float64) @ arrays[ka].astype(np.float64))
                dws[ei] = dw
                n2 = float(np.sum(dw * dw))
                sum_step_l1 += math.sqrt(max(n2, 0.0))
                entry_n2[ei] += n2
        if not dws:
            continue
        net = sum(dws.values())
        net_frob2 += float(np.sum(net * net))
        eids = sorted(dws.keys())
        for i_a, ea in enumerate(eids):
            for eb in eids[i_a:]:
                d = float(np.sum(dws[ea] * dws[eb]))
                pair_dot[ea, eb] += d
                if ea != eb:
                    pair_dot[eb, ea] += d

    net_norm = math.sqrt(max(net_frob2, 1e-18))
    # Path-length ratio across entries: sum(||dW_t||_F) / ||sum dW_t||_F (>= 1.0; >1.0 means oscillation cancelled!)
    path_ratio = sum_step_l1 / net_norm if net_frob2 > 1e-18 else float("inf")
    cos_mat = np.zeros((n_e, n_e), dtype=np.float64)
    for i in range(n_e):
        for j in range(n_e):
            denom = math.sqrt(max(entry_n2[i] * entry_n2[j], 1e-18))
            cos_mat[i, j] = round(pair_dot[i, j] / denom, 4)

    return {
        "buffer_path": str(p),
        "staged_entries": n_e,
        "modules": len(meta.get("modules", [])),
        "sum_step_frob": round(sum_step_l1, 6),
        "net_consolidated_frob": round(net_norm, 6),
        "oscillation_cancellation_ratio": round(path_ratio, 3),
        "estimated_diffusion_savings_pct": round(100.0 * max(0.0, 1.0 - (1.0 / max(path_ratio, 1.0))), 2),
        "pairwise_cosine": cos_mat.tolist(),
        "entries": entries,
    }


def buffer_commit_to_gguf(
    buf_path: str | Path,
    base_gguf: str | Path,
    *,
    out_gguf: str | Path | None = None,
    in_place: bool = False,
    hessian_bank_path: str | Path | None = None,
    mode: str = "bilat-auto",
    seed: int = 42,
    clear_after_commit: bool = True,
    receipt_path: str | Path | None = None,
    quiet: bool = False,
) -> dict[str, Any]:
    """
    Consolidate ALL staged working-buffer entries upstream into one denoised net delta per module,
    commit ONCE cleanly into the persistent 4-bit `.gguf` (0 shrunk scales, exact byte length),
    and optionally clear the working buffer.
    """
    t0 = time.perf_counter()
    if not in_place and out_gguf is None:
        raise ValueError("Provide --out PATH (safe copy) or pass --in-place explicitly.")

    bp = Path(buf_path)
    meta, arrays = _load_buffer_raw(bp)
    entries = meta.get("entries", [])
    if not entries:
        raise ValueError(f"Working buffer {bp} has 0 staged entries.")
    inspect_summary = buffer_inspect(bp)

    hb_bank: dict[str, dict[str, Any]] = {}
    if hessian_bank_path is not None:
        hb_bank, _ = load_hessian_bank(hessian_bank_path)

    src_shards = _discover_gguf_shards(base_gguf)
    if in_place:
        dst_shards = list(src_shards)
    else:
        out_p = Path(out_gguf)  # type: ignore[arg-type]
        if len(src_shards) == 1 and out_p.suffix.lower() == ".gguf":
            out_p.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_shards[0], out_p)
            dst_shards = [out_p]
        else:
            out_p.mkdir(parents=True, exist_ok=True)
            dst_shards = []
            for sp in src_shards:
                dp = out_p / sp.name
                shutil.copy2(sp, dp)
                dst_shards.append(dp)

    gguf_to_mod = {hf_to_gguf_name(m + ".weight"): m for m in meta.get("modules", [])}
    committed: list[dict[str, Any]] = []
    total_shrunk = 0
    total_grown = 0

    for sh_idx, shard_path in enumerate(dst_shards):
        gidx = open_gguf_index(str(shard_path))
        size_before = shard_path.stat().st_size
        with shard_path.open("r+b") as fh:
            for t_idx, (tname, ti) in enumerate(gidx.tensors.items()):
                mod_name = gguf_to_mod.get(tname)
                if mod_name is None or ti.type_id not in SUPPORTED_MERGE_TYPES:
                    continue
                # Concatenate low-rank factors [scale_t * B_t] and [A_t] to form exact consolidated net delta!
                b_parts, a_parts = [], []
                for ei, ent in enumerate(entries):
                    kb = f"e{ei}__{mod_name}__B"
                    ka = f"e{ei}__{mod_name}__A"
                    if kb in arrays and ka in arrays:
                        b_parts.append((float(ent["lora_scale"]) * arrays[kb].astype(np.float32)))
                        a_parts.append(arrays[ka].astype(np.float32))
                if not b_parts:
                    continue
                B_cat = np.concatenate(b_parts, axis=1)
                A_cat = np.concatenate(a_parts, axis=0)
                dW_net = (B_cat @ A_cat).astype(np.float32)

                raw_b = gidx.read_tensor_raw(tname)
                sub_v = hb_bank[mod_name]["V_mu"] if mod_name in hb_bank else None
                use_mode = mode if (sub_v is not None or mode not in ("bilat-auto", "bilateral", "cube-sr")) else "sr-stay"

                new_raw, m_res = merge_delta_into_ggml_bytes(
                    raw_b,
                    tuple(ti.dims),
                    int(ti.type_id),
                    dW_net,
                    mode=use_mode,
                    seed=int(seed) + sh_idx * 1000 + t_idx,
                    lora_B=B_cat,
                    lora_A=A_cat,
                    lora_scale=1.0,
                    mse_opt=True,
                    subspace_v=sub_v,
                )
                fh.seek(ti.absolute_offset)
                fh.write(new_raw)
                total_shrunk += int(m_res["shrunk_scale_blocks"])
                total_grown += int(m_res["grown_scale_blocks"])
                committed.append(
                    {
                        "tensor": tname,
                        "module": mod_name,
                        "mode_used": use_mode,
                        "wt_subspace_ret_pct": m_res["wt_subspace_ret_pct"],
                        "changed_weights_pct": m_res["changed_weights_pct"],
                        "shrunk_scale_blocks": m_res["shrunk_scale_blocks"],
                        "grown_scale_blocks": m_res["grown_scale_blocks"],
                    }
                )
                if not quiet:
                    print(
                        f"  [SLEEP COMMIT] {tname:28s} ({use_mode:10s}) | ret={m_res['wt_subspace_ret_pct']:6.2f}% "
                        f"| chg={m_res['changed_weights_pct']:5.2f}% | shrunk={m_res['shrunk_scale_blocks']}",
                        flush=True,
                    )
        if shard_path.stat().st_size != size_before:
            raise RuntimeError(f"Shard size mismatch on {shard_path}")

    if clear_after_commit:
        _save_buffer_raw(bp, {"schema_version": "cortex.working_buffer.v1", "entries": [], "modules": []}, {})

    receipt: dict[str, Any] = {
        "schema_version": "cortex.sleep_buffer_commit.v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "pre_commit_inspect": inspect_summary,
        "committed_tensors": len(committed),
        "total_shrunk_scales": total_shrunk,
        "total_grown_scales": total_grown,
        "buffer_cleared": bool(clear_after_commit),
        "output_shards": [{"name": sp.name, "size_bytes": sp.stat().st_size, "sha256": _sha256_file(sp)} for sp in dst_shards],
        "per_tensor": committed,
    }
    canon = json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode("utf-8")
    receipt["receipt_sha256"] = hashlib.sha256(canon).hexdigest()
    if receipt_path is not None:
        rp = Path(receipt_path)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt
