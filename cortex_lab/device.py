"""
cortex_lab.device — Universal Compute Device Resolver (Auto / GPU [CUDA·ROCm·MPS] / CPU)
========================================================================================
Allows both workstation GPU owners (AMD ROCm/Strix Halo, NVIDIA CUDA, Apple Silicon MPS)
and CPU-only users to switch seamlessly across compute backends via UI, CLI (`--device`),
or environment variable (`CORTEX_DEVICE=auto|gpu|cpu`), always falling back cleanly to CPU.
"""

from __future__ import annotations

import os
from typing import Any


def detect_compute_capabilities() -> dict[str, Any]:
    """Inspect available PyTorch compute accelerators without ever crashing in stdlib-only mode."""
    info: dict[str, Any] = {
        "torch_available": False,
        "torch_version": None,
        "cuda_or_rocm_available": False,
        "mps_available": False,
        "backend": "cpu",
        "device_name": "CPU",
        "vram_gb": None,
        "hip_version": None,
        "cuda_version": None,
        "recommended_device": "cpu",
    }
    try:
        import torch

        info["torch_available"] = True
        info["torch_version"] = str(torch.__version__)
        info["hip_version"] = getattr(torch.version, "hip", None)
        info["cuda_version"] = getattr(torch.version, "cuda", None)

        if torch.cuda.is_available():
            info["cuda_or_rocm_available"] = True
            info["backend"] = "rocm" if info["hip_version"] else "cuda"
            info["device_name"] = str(torch.cuda.get_device_name(0))
            props = torch.cuda.get_device_properties(0)
            info["vram_gb"] = round(props.total_memory / 1e9, 1)
            info["recommended_device"] = "cuda:0"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            info["mps_available"] = True
            info["backend"] = "mps"
            info["device_name"] = "Apple Silicon MPS"
            info["recommended_device"] = "mps"
    except Exception:
        pass
    return info


def resolve_torch_device(requested: str | None = None) -> tuple[str, dict[str, Any]]:
    """
    Resolve `requested` in {'auto', 'gpu', 'cuda', 'rocm', 'mps', 'cpu'} (or env `CORTEX_DEVICE`)
    into a valid PyTorch device string with safe CPU fallback.
    """
    req = (requested or os.environ.get("CORTEX_DEVICE") or "auto").strip().lower()
    caps = detect_compute_capabilities()

    if req == "cpu":
        return "cpu", caps
    if req in ("auto", "gpu", "cuda", "rocm", "cuda:0"):
        if caps["cuda_or_rocm_available"]:
            return "cuda:0", caps
        if req == "auto" and caps["mps_available"]:
            return "mps", caps
        return "cpu", caps
    if req == "mps":
        return ("mps", caps) if caps["mps_available"] else ("cpu", caps)
    return caps["recommended_device"], caps
