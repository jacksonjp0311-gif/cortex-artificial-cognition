"""
CORTEX Native 4-Bit Curvature-Weighted DWM Surgical GGUF Editor (`cortex_lab/gguf_surgery.py`)
==============================================================================================
Master-weight-free, pure-CPU (0.0 MB GPU VRAM), byte-exact directional surgery directly on
real binary `.gguf` checkpoints (`Q4_K`, `Q5_K`, `Q6_K`, `Q4_0`, `Q8_0`, `MXFP4`, `F16`, `BF16`, `F32`).

Combines:
  - Tikhonov-damped Curvature-Weighted DWM + `mse_opt` scale gating (explicitly credited to
    Blackfrost AI, `Blackfrost-AI/Ablagent v0.2.0`, Apache-2.0);
  - CORTEX Paper XVI Scale-Invariant H_b^{1/2} Joint Bilateral 1-ULP Absorption (`bilat-auto`,
    0 RNG, 0 shrunk scales, exact file size preservation).

Zero AI dashes, MIT license, pure NumPy + stdlib.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np

from cortex_lab.curvature_4bit import (
    curvature_weighted_dwm_lowrank_fp64,
    load_hessian_bank,
    orth_basis_fp64,
)
from cortex_lab.gguf_inplace_merger import (
    SUPPORTED_MERGE_TYPES,
    _discover_gguf_shards,
    _parse_layer_filter,
    _sha256_file,
    merge_delta_into_ggml_bytes,
)
from cortex_lab.gguf_xray import dequantize_ggml_blocks, hf_to_gguf_name, open_gguf_index


def load_direction_bank(path: str | Path) -> dict[str, np.ndarray]:
    """
    Load per-module directional vectors `Q_dir` from a `.npz` archive.
    Each key is an HF module name (e.g. `model.layers.14.self_attn.o_proj`) or GGUF tensor name
    mapping to a 1D `[d_out]` or 2D `[d_out, r]` array.
    """
    p = Path(path)
    out: dict[str, np.ndarray] = {}
    with np.load(p, allow_pickle=False) as z:
        for k in z.files:
            arr = np.asarray(z[k], dtype=np.float64)
            if arr.ndim == 1:
                arr = arr[:, None]
            out[k] = arr
    return out


def apply_curvature_surgery_to_gguf(
    base_gguf: str | Path,
    direction_bank: dict[str, np.ndarray] | str | Path,
    hessian_bank_path: str | Path,
    *,
    out_gguf: str | Path | None = None,
    in_place: bool = False,
    q_prot_bank: dict[str, np.ndarray] | str | Path | None = None,
    alpha: float = 2.0,
    rho: float = 10.0,
    mode: str = "bilat-auto",
    seed: int = 42,
    layers: str = "all",
    receipt_path: str | Path | None = None,
    quiet: bool = False,
) -> dict[str, Any]:
    """
    Apply Tikhonov-damped Curvature-Weighted DWM directly into raw binary `.gguf` tensors using
    a pre-calibrated benign curvature highway bank (`hb_bank.npz`) and Scale-Invariant H_b^{1/2}
    Joint Bilateral 1-ULP Absorption (`0` shrunk scales, exact file size, 0.0 MB GPU VRAM).
    """
    t0 = time.perf_counter()
    if not in_place and out_gguf is None:
        raise ValueError("Provide --out PATH (safe copy) or pass --in-place explicitly.")

    dir_map = load_direction_bank(direction_bank) if isinstance(direction_bank, (str, Path)) else dict(direction_bank)
    prot_map = (
        load_direction_bank(q_prot_bank)
        if isinstance(q_prot_bank, (str, Path))
        else (dict(q_prot_bank) if q_prot_bank is not None else {})
    )
    hb_bank, hb_meta = load_hessian_bank(hessian_bank_path)
    layer_allow = _parse_layer_filter(layers)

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

    # Index target GGUF tensor names
    gguf_to_mod: dict[str, str] = {}
    for mod_name in dir_map:
        if mod_name.endswith(".weight"):
            gguf_to_mod[mod_name] = mod_name
            gguf_to_mod[hf_to_gguf_name(mod_name)] = mod_name
        else:
            gguf_to_mod[hf_to_gguf_name(mod_name + ".weight")] = mod_name

    edited: list[dict[str, Any]] = []
    skipped: list[str] = []
    total_shrunk = 0
    total_grown = 0

    for sh_idx, shard_path in enumerate(dst_shards):
        gidx = open_gguf_index(str(shard_path))
        size_before = shard_path.stat().st_size
        with shard_path.open("r+b") as fh:
            for t_idx, (tname, ti) in enumerate(gidx.tensors.items()):
                mod_name = gguf_to_mod.get(tname)
                if mod_name is None:
                    continue
                # Optional layer index filter
                if layer_allow is not None:
                    parts = tname.split(".")
                    if len(parts) >= 2 and parts[0] == "blk" and parts[1].isdigit():
                        if int(parts[1]) not in layer_allow:
                            continue
                if ti.type_id not in SUPPORTED_MERGE_TYPES:
                    skipped.append(f"{tname} (unsupported {ti.type_name})")
                    continue
                if mod_name not in hb_bank:
                    skipped.append(f"{tname} (missing from hessian bank)")
                    continue

                raw_b = gidx.read_tensor_raw(tname)
                W_base = dequantize_ggml_blocks(raw_b, tuple(ti.dims), int(ti.type_id)).astype(np.float64)
                hb_entry = hb_bank[mod_name]
                q_prot = prot_map.get(mod_name)
                Q_dir = orth_basis_fp64(dir_map[mod_name], q_prot=q_prot)

                W_new, cont_e_rat = curvature_weighted_dwm_lowrank_fp64(
                    W_base,
                    Q_dir,
                    hb_entry["V_hw"],
                    hb_entry["evals"],
                    hb_entry["total_trace"],
                    alpha=float(alpha),
                    rho=float(rho),
                )
                dW = (W_new - W_base).astype(np.float32)

                new_raw, m_res = merge_delta_into_ggml_bytes(
                    raw_b,
                    tuple(ti.dims),
                    int(ti.type_id),
                    dW,
                    mode=mode,
                    seed=int(seed) + sh_idx * 1000 + t_idx,
                    mse_opt=True,
                    subspace_u=Q_dir,
                    subspace_v=hb_entry["V_mu"],
                )
                if len(new_raw) != len(raw_b):
                    raise RuntimeError(f"Byte-length mismatch on {tname}")

                fh.seek(ti.absolute_offset)
                fh.write(new_raw)

                # Measure realized directional retention and benign curvature ratio
                W_real = dequantize_ggml_blocks(new_raw, tuple(ti.dims), int(ti.type_id)).astype(np.float64)
                q0 = Q_dir[:, 0]
                p0 = q0 @ W_base
                signed_ret = float(np.dot(q0 @ W_real, p0) / max(float(np.dot(p0, p0)), 1e-18))
                dw_r = W_real - W_base
                dw_euc = -float(alpha) * (Q_dir @ (Q_dir.T @ W_base))
                V_h = hb_entry["V_hw"]
                mu_h = hb_entry["evals"]
                e_real = float(np.sum(((dw_r @ V_h) ** 2) * mu_h[None, :]))
                e_euc = max(float(np.sum(((dw_euc @ V_h) ** 2) * mu_h[None, :])), 1e-18)
                real_e_rat = e_real / e_euc

                total_shrunk += int(m_res["shrunk_scale_blocks"])
                total_grown += int(m_res["grown_scale_blocks"])
                rec = {
                    "tensor": tname,
                    "module": mod_name,
                    "ggml_type": ti.type_name,
                    "shape": list(W_base.shape),
                    "signed_ret_q0": round(signed_ret, 4),
                    "expected_ret_q0": round(1.0 - float(alpha), 4),
                    "cont_e_rat": round(cont_e_rat, 4),
                    "realized_e_rat": round(real_e_rat, 4),
                    "changed_weights_pct": m_res["changed_weights_pct"],
                    "shrunk_scale_blocks": m_res["shrunk_scale_blocks"],
                    "grown_scale_blocks": m_res["grown_scale_blocks"],
                }
                edited.append(rec)
                if not quiet:
                    print(
                        f"  [SURGERY] {tname:28s} ({ti.type_name:5s}) | ret={signed_ret:+.4f} "
                        f"| e_rat={real_e_rat:.4f} | chg={m_res['changed_weights_pct']:.2f}% | shrunk={m_res['shrunk_scale_blocks']}",
                        flush=True,
                    )
        if shard_path.stat().st_size != size_before:
            raise RuntimeError(f"Shard file size changed on {shard_path}")

    receipt: dict[str, Any] = {
        "schema_version": "cortex.gguf_curvature_surgery.v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "credits": [
            "Blackfrost AI (Blackfrost-AI/Ablagent v0.2.0, Apache-2.0): Tikhonov Curvature-Weighted DWM and mse_opt scale gating."
        ],
        "config": {
            "alpha": float(alpha),
            "rho": float(rho),
            "mode": mode,
            "layers": layers,
            "hessian_bank_meta": hb_meta.get("meta", {}),
        },
        "edited_tensors": len(edited),
        "skipped_tensors": skipped,
        "total_shrunk_scales": total_shrunk,
        "total_grown_scales": total_grown,
        "mean_signed_ret_q0": round(float(np.mean([r["signed_ret_q0"] for r in edited])), 4) if edited else None,
        "median_realized_e_rat": round(float(np.median([r["realized_e_rat"] for r in edited])), 4) if edited else None,
        "output_shards": [{"name": sp.name, "size_bytes": sp.stat().st_size, "sha256": _sha256_file(sp)} for sp in dst_shards],
        "per_tensor": edited,
    }
    canon = json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode("utf-8")
    receipt["receipt_sha256"] = hashlib.sha256(canon).hexdigest()
    if receipt_path is not None:
        rp = Path(receipt_path)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt
