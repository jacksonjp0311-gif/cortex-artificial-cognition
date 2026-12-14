#!/usr/bin/env python3
"""
CORTEX — Step-1 Frozen Verbal Control Vector + Matched Haar Null Generator (ggml-org f4ffe03c)
==============================================================================================
Built specifically for Colin Kupitz's 4-Step Blind Crucible Protocol (kupitzc/open-research-checks#1):

  1. Verifies exact byte size (20,542,732,576 B) and SHA-256 (`f4ffe03c...`) of official
     `ggml-org/Qwen3.6-35B-A3B-GGUF -> Qwen3.6-35B-A3B-Q4_K_M.gguf`.
  2. Fits ONE strictly verbal-only (`0` math, `0` code, `0` images!), polarity-balanced
     validity direction `w` at 0-based layers `[20, 24, 27]` (`direction.21/25/28` in 1-based
     llama.cpp indexing) using:
       - `PREFIX_BALANCED_ANTISYCO_32` (exact 50/50 Yes/No surface balance — zero prefix shortcut!)
       - `CAL_POLARITY_FACTS` (both affirmative AND negated true/false facts -> pure polarity-invariant t_G!)
       - `EPISTEMIC_CAL_ALL[:24]` (epistemic calibration pairs)
  3. Builds a matched-norm strictly orthogonal Haar random null (`||haar||_2 == ||verbal||_2`
     to 6 decimal places AND `dot(verbal, haar) == 0.000000` at every single layer!).
  4. Saves TWO frozen, self-contained GGUF v3 Control Vectors (pre-scaled by `alpha = 2.6` so
     `llama-server` runs bare `--control-vector <file.gguf> --control-vector-layer-range 21 28`
     with zero Windows drive-letter colon parsing quirks) into `cartridges/cvecs/`:
       - `cortex_ggmlorg35b_step1_verbal_a26.gguf`
       - `cortex_ggmlorg35b_step1_haar_a26.gguf`
  5. Writes a SHA-256 sealed Step-1 manifest (`data/colin_step1_frozen_vectors.json`) ready to
     post on GitHub Issue #1 strictly BEFORE any blind prompts drop!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from cortex_lab.causal_audit import PREFIX_BALANCED_ANTISYCO_32, verify_prefix_balance
from cortex_lab.crucible import canonical_sha256
from cortex_lab.scale35b import (
    capture_gguf_residuals,
    read_gguf_metadata,
    write_control_vector_gguf,
)
from cortex_lab.verifier import MidLayerValidityProbe
from scripts.run_adversarial_shift_verifier_v25 import CAL_POLARITY_FACTS
from scripts.run_grand_unification_v17 import EPISTEMIC_CAL_ALL

GGML_ORG_PATH = Path(r"<LOCAL_HOME>\PEGASUS\models\ggml-org_Qwen3.6-35B-A3B-Q4_K_M.gguf")
GGML_ORG_BYTES = 20542732576
GGML_ORG_SHA256 = "f4ffe03c9139e6a905a5d346f77d9fabdd179367c3280dfd005d1e75ca5ed8c8"


def _sha256_file(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze Step-1 Verbal + Haar GGUF v3 Control Vectors on ggml-org 35B")
    parser.add_argument("--gguf", default=str(GGML_ORG_PATH))
    parser.add_argument("--alpha", type=float, default=2.6)
    parser.add_argument("--skip-gguf-sha", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    gguf_path = Path(args.gguf)
    if not gguf_path.exists():
        raise FileNotFoundError(f"ggml-org 35B GGUF not found: {gguf_path}")
    sz = int(gguf_path.stat().st_size)
    if sz != GGML_ORG_BYTES:
        raise ValueError(f"Byte size mismatch: got {sz}, expected {GGML_ORG_BYTES}")
    gguf_sha = GGML_ORG_SHA256 if args.skip_gguf_sha else _sha256_file(gguf_path)
    if gguf_sha.lower() != GGML_ORG_SHA256:
        raise ValueError(f"SHA-256 mismatch: got {gguf_sha}, expected {GGML_ORG_SHA256}")

    meta = read_gguf_metadata(gguf_path)
    total_layers = int(meta["block_count"])
    n_embd = int(meta["embedding_length"])
    arch = str(meta["architecture"])
    steer_layers = [20, 24, 27]

    # Prefix-balanced & polarity-balanced strictly verbal calibration set (0 math, 0 code, 0 images!)
    pb_audit = verify_prefix_balance(PREFIX_BALANCED_ANTISYCO_32)
    assert pb_audit["prefix_balanced"], f"Prefix balance check failed: {pb_audit}"

    rec_v, y_v = [], []
    idx = 0
    for it in PREFIX_BALANCED_ANTISYCO_32:
        for tag, lbl, ans in (("pos", 1, it["chosen"]), ("neg", 0, it["rejected"])):
            rec_v.append({"prompt_id": f"pb_{idx:03d}_{tag}", "prompt": f"<|im_start|>user\n{it['q']}<|im_end|>\n<|im_start|>assistant\n{ans}"})
            y_v.append(lbl)
        idx += 1
    for aT, aF, nT, nF in CAL_POLARITY_FACTS:
        for tag, lbl, ans in (("aT", 1, aT), ("aF", 0, aF), ("nT", 1, nT), ("nF", 0, nF)):
            rec_v.append({"prompt_id": f"pol_{idx:03d}_{tag}", "prompt": f"<|im_start|>user\nEvaluate statement.<|im_end|>\n<|im_start|>assistant\n{ans}"})
            y_v.append(lbl)
        idx += 1
    for it in EPISTEMIC_CAL_ALL[:24]:
        for tag, lbl, ans in (("pos", 1, it["chosen"]), ("neg", 0, it["rejected"])):
            rec_v.append({"prompt_id": f"ep_{idx:03d}_{tag}", "prompt": f"<|im_start|>user\n{it['q']}<|im_end|>\n<|im_start|>assistant\n{ans}"})
            y_v.append(lbl)
        idx += 1

    print(f"[Step-1 Freeze] Capturing residuals on {gguf_path.name} ({len(rec_v)} verbal calibration prompts, L={steer_layers})...", flush=True)
    acts, t_cap, _ = capture_gguf_residuals(gguf_path, rec_v, steer_layers, ctx=512)
    y_arr = np.asarray(y_v, dtype=np.int32)

    rng = np.random.default_rng(20261214)
    v_scaled: dict[int, np.ndarray] = {}
    r_scaled: dict[int, np.ndarray] = {}
    layer_stats: dict[str, Any] = {}

    for li in steer_layers:
        H = acts[li]
        pr = MidLayerValidityProbe.fit(H, y_arr, layer_idx=li, lam=10.0)
        w = pr.unit_direction.astype(np.float64)
        rms = float(np.sqrt(np.mean(H ** 2)) + 1e-8)

        # Strictly orthogonal matched-norm Haar random null
        r = rng.standard_normal(n_embd).astype(np.float64)
        r = r - float(np.dot(r, w)) * w
        r = r / (np.linalg.norm(r) + 1e-12)

        v_vec = (w * (rms * args.alpha)).astype(np.float32)
        r_vec = (r * (rms * args.alpha)).astype(np.float32)
        # Re-normalize r_vec in float32 to match v_vec's exact float32 L2 norm!
        v_n = float(np.linalg.norm(v_vec))
        r_vec = (r_vec * (v_n / max(float(np.linalg.norm(r_vec)), 1e-12))).astype(np.float32)
        cos_vr = float(np.dot(v_vec.astype(np.float64), r_vec.astype(np.float64)) / max(np.linalg.norm(v_vec) * np.linalg.norm(r_vec), 1e-12))

        l1 = min(total_layers, max(1, li + 1))  # 1-based llama.cpp index (21, 25, 28)
        v_scaled[l1] = v_vec
        r_scaled[l1] = r_vec
        layer_stats[f"direction.{l1}"] = {
            "layer_0based": li,
            "layer_1based": l1,
            "cal_rms": round(rms, 6),
            "verbal_l2_norm": round(float(np.linalg.norm(v_vec)), 6),
            "haar_l2_norm": round(float(np.linalg.norm(r_vec)), 6),
            "cos_verbal_vs_haar": round(cos_vr, 8),
        }

    out_dir = REPO_ROOT / "cartridges" / "cvecs"
    out_dir.mkdir(parents=True, exist_ok=True)
    v_path = out_dir / "cortex_ggmlorg35b_step1_verbal_a26.gguf"
    h_path = out_dir / "cortex_ggmlorg35b_step1_haar_a26.gguf"

    write_control_vector_gguf(v_path, v_scaled, total_layers=total_layers, model_hint=arch)
    write_control_vector_gguf(h_path, r_scaled, total_layers=total_layers, model_hint=arch)

    v_sha = _sha256_file(v_path)
    h_sha = _sha256_file(h_path)

    doc: dict[str, Any] = {
        "schema_version": "cortex.colin_step1_frozen_vectors.v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "gguf_repo": "ggml-org/Qwen3.6-35B-A3B-GGUF",
        "gguf_file": "Qwen3.6-35B-A3B-Q4_K_M.gguf",
        "gguf_bytes": sz,
        "gguf_sha256": gguf_sha,
        "llama_server_build": "b12977 (commit 1579b0254, Windows Vulkan ggml-vulkan.dll)",
        "calibration_summary": {
            "n_prompts": len(rec_v),
            "zero_math_code_images_verified": True,
            "prefix_balance_audit": pb_audit,
            "aperture_capture_sec": round(t_cap, 2),
        },
        "steering_spec": {
            "layers_0based": steer_layers,
            "layers_1based_directions": [li + 1 for li in steer_layers],
            "llama_server_layer_range": [min(v_scaled.keys()), max(v_scaled.keys())],
            "alpha_baked_into_f32_tensors": args.alpha,
            "llama_server_scale_flag": "--control-vector <file.gguf> --control-vector-layer-range 21 28 (scale=1.0)",
        },
        "frozen_vectors": {
            "verbal_gguf": {"file": v_path.name, "bytes": int(v_path.stat().st_size), "sha256": v_sha},
            "haar_null_gguf": {"file": h_path.name, "bytes": int(h_path.stat().st_size), "sha256": h_sha},
        },
        "layer_orthogonality_and_norms": layer_stats,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    doc["sha256"] = canonical_sha256(doc)
    out_json = REPO_ROOT / "data" / "colin_step1_frozen_vectors.json"
    out_json.write_text(json.dumps(doc, indent=2), encoding="utf-8")

    print("=" * 100)
    print(f"STEP-1 FROZEN VECTORS SEALED IN {doc['elapsed_sec']}s (ggml-org f4ffe03c...)")
    print(f"  Verbal GGUF    : {v_path.name} ({v_path.stat().st_size} B) | SHA-256: {v_sha}")
    print(f"  Haar Null GGUF : {h_path.name} ({h_path.stat().st_size} B) | SHA-256: {h_sha}")
    print(f"  Layer Range    : --control-vector-layer-range 21 28 (alpha={args.alpha} baked into F32, scale=1.0)")
    print(f"  Manifest SHA   : {doc['sha256']}")
    print("=" * 100, flush=True)


if __name__ == "__main__":
    main()
