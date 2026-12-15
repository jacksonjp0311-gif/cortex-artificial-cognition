"""
cortex_lab.pulseflow — Integrated PulseFlow Governor & Computational Homeostasis Engine
========================================================================================
Adapted from James Paul Jackson's PulseFlow Governor ("See the pressure. Study the flow.
Govern only what the evidence supports.") directly into CORTEX Studio & `cortex_lab`.

Prevents Windows AMD ROCm / CUDA TDR crashes, silent NaN/reduction faults, unified-memory
paging storms, and desktop freezes during heavy model training, SAE surgery, and testing by
treating the workstation as one coupled computational ecosystem:

  1. `sample_ecosystem_frame()`  : Sub-50ms telemetry (RAM, unified/VRAM, GPU kernel ms,
                                   competing heavy processes, ecosystem pressure, homeostatic slack).
  2. `run_gpu_numeric_canary()`  : Fast deterministic 256x256 GEMM exactness check vs. CPU reference
                                   to catch post-TDR / NaN driver corruption before any run starts.
  3. `PulseFlowGovernor`         : Context-managed training/testing governor that records live
                                   JSONL telemetry (`data/pulseflow_live.jsonl`), tracks filtered
                                   stress & prediction residue, computes Lyapunov-style pressure
                                   energy trend, emits shadow-first AI agent directives, and injects
                                   bounded event-triggered micro-dwells (`15-120ms`) whenever kernel
                                   latency approaches the Windows 2.0s TDR ceiling or slack drops.

Top-level imports stay stdlib-only (CI-safe on any OS).
"""

from __future__ import annotations

import ctypes
import json
import os
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TELEMETRY_PATH = REPO_ROOT / "data" / "pulseflow_live.jsonl"


def _windows_memory_gb() -> dict[str, float]:
    """Fast zero-dependency host RAM query via Win32 GlobalMemoryStatusEx (or /proc/meminfo on Linux)."""
    if platform.system() == "Windows":
        try:
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                tot = stat.ullTotalPhys / (1024.0 ** 3)
                avail = stat.ullAvailPhys / (1024.0 ** 3)
                used = max(0.0, tot - avail)
                return {
                    "ram_total_gb": round(tot, 2),
                    "ram_used_gb": round(used, 2),
                    "ram_free_gb": round(avail, 2),
                    "ram_pct": round(100.0 * used / max(tot, 1e-6), 1),
                }
        except Exception:
            pass
    elif os.path.exists("/proc/meminfo"):
        try:
            kv: dict[str, float] = {}
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) >= 2:
                    kv[parts[0].rstrip(":")] = float(parts[1]) / (1024.0 ** 2)
            tot = kv.get("MemTotal", 0.0)
            avail = kv.get("MemAvailable", kv.get("MemFree", 0.0))
            used = max(0.0, tot - avail)
            return {
                "ram_total_gb": round(tot, 2),
                "ram_used_gb": round(used, 2),
                "ram_free_gb": round(avail, 2),
                "ram_pct": round(100.0 * used / max(tot, 1e-6), 1),
            }
        except Exception:
            pass
    return {"ram_total_gb": 0.0, "ram_used_gb": 0.0, "ram_free_gb": 0.0, "ram_pct": 0.0}


def _scan_heavy_compute_processes(min_mb: float = 512.0) -> list[dict[str, Any]]:
    """Detect competing heavy AI/compute processes (llama-server, python, aperture, ollama) on Windows."""
    if platform.system() != "Windows":
        return []
    try:
        # Fast CSV tasklist (~40ms, zero PowerShell startup overhead!)
        out = subprocess.check_output(
            ["tasklist", "/FO", "CSV", "/NH"],
            text=True,
            timeout=2.0,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        heavy: list[dict[str, Any]] = []
        watch_prefixes = ("llama", "python", "aperture", "ollama", "lmstudio", "node", "memory compression")
        for line in out.splitlines():
            parts = [p.strip('"') for p in line.split('","')]
            if len(parts) < 5:
                continue
            pname, pid_s, _, _, mem_s = parts[0], parts[1], parts[2], parts[3], parts[4]
            mem_kb = float("".join(ch for ch in mem_s if ch.isdigit()) or "0")
            mem_mb = mem_kb / 1024.0
            low = pname.lower()
            if mem_mb >= min_mb or (any(low.startswith(w) for w in watch_prefixes) and mem_mb >= 256.0):
                heavy.append(
                    {
                        "name": pname,
                        "pid": int(pid_s) if pid_s.isdigit() else 0,
                        "ram_gb": round(mem_mb / 1024.0, 2),
                        "is_ai_competitor": any(low.startswith(w) for w in ("llama", "ollama", "aperture", "lmstudio")),
                    }
                )
        heavy.sort(key=lambda r: r["ram_gb"], reverse=True)
        return heavy[:10]
    except Exception:
        return []


def _gpu_vram_snapshot() -> dict[str, Any]:
    """Query live PyTorch GPU / ROCm / CUDA VRAM stats without forcing initialization if torch absent."""
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            tot = props.total_memory / (1024.0 ** 3)
            alloc = torch.cuda.memory_allocated(0) / (1024.0 ** 3)
            resv = torch.cuda.memory_reserved(0) / (1024.0 ** 3)
            return {
                "gpu_available": True,
                "gpu_name": props.name,
                "gpu_backend": "rocm" if getattr(torch.version, "hip", None) else "cuda",
                "vram_total_gb": round(tot, 2),
                "vram_alloc_gb": round(alloc, 2),
                "vram_reserved_gb": round(resv, 2),
                "vram_pct": round(100.0 * max(alloc, resv) / max(tot, 1e-6), 1),
            }
    except Exception:
        pass
    return {
        "gpu_available": False,
        "gpu_name": "CPU Only",
        "gpu_backend": "cpu",
        "vram_total_gb": 0.0,
        "vram_alloc_gb": 0.0,
        "vram_reserved_gb": 0.0,
        "vram_pct": 0.0,
    }


def run_gpu_numeric_canary(device: str = "cuda:0") -> dict[str, Any]:
    """
    Fast deterministic 256x256 float32 GEMM numeric-integrity canary vs. exact CPU reference.
    Catches post-TDR HIP/CUDA corruption, NaN poisoning, and abnormal kernel stalls before a run!
    """
    t0 = time.perf_counter()
    try:
        import torch

        if not str(device).startswith("cuda") or not torch.cuda.is_available():
            return {"ok": True, "skipped": True, "reason": "CPU mode", "canary_ms": 0.0}
        g = torch.Generator(device="cpu").manual_seed(202622)
        a_cpu = torch.randn((256, 256), generator=g, dtype=torch.float32)
        ref_cpu = a_cpu @ a_cpu.T
        a_gpu = a_cpu.to(device)
        t_k0 = time.perf_counter()
        out_gpu = a_gpu @ a_gpu.T
        torch.cuda.synchronize()
        kernel_ms = (time.perf_counter() - t_k0) * 1000.0
        out_cpu = out_gpu.cpu()
        finite = bool(torch.isfinite(out_cpu).all().item())
        max_err = float((out_cpu - ref_cpu).abs().max().item()) if finite else float("inf")
        sum_err = abs(float(out_gpu.sum().item()) - float(ref_cpu.sum().item())) if finite else float("inf")
        ok = bool(finite and max_err < 1e-2 and sum_err < 5.0 and kernel_ms < 1500.0)
        return {
            "ok": ok,
            "finite": finite,
            "max_abs_err": round(max_err, 6) if finite else None,
            "sum_abs_err": round(sum_err, 4) if finite else None,
            "canary_ms": round(kernel_ms, 2),
            "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc), "canary_ms": round((time.perf_counter() - t0) * 1000.0, 2)}


def compute_ecosystem_pressure(
    ram_pct: float,
    vram_pct: float,
    kernel_ms: float = 0.0,
    tdr_limit_ms: float = 1800.0,
    competing_ai_gb: float = 0.0,
) -> dict[str, Any]:
    """
    PulseFlow bottleneck-aware computational homeostasis index:
      z_ram    = clamp(ram_pct / 100, 0, 1)
      z_vram   = clamp(vram_pct / 100, 0, 1)
      z_kernel = clamp(kernel_ms / tdr_limit_ms, 0, 1)   (TDR proximity!)
      z_comp   = clamp(competing_ai_gb / 48.0, 0, 1)
      pressure = 0.65 * max(z) + 0.35 * mean(z)
      slack    = 100 * (1 - pressure)
    """
    z_ram = max(0.0, min(1.0, ram_pct / 100.0))
    z_vram = max(0.0, min(1.0, vram_pct / 100.0))
    z_kernel = max(0.0, min(1.0, kernel_ms / max(tdr_limit_ms, 1.0)))
    z_comp = max(0.0, min(1.0, competing_ai_gb / 48.0))
    zs = [z_ram, z_vram, z_kernel, z_comp]
    pressure = 0.65 * max(zs) + 0.35 * (sum(zs) / len(zs))
    slack = round(max(0.0, min(100.0, 100.0 * (1.0 - pressure))), 1)

    if z_kernel >= 0.65:
        directive = "OFFLOAD_SOLVE_CPU"
        reason = f"Kernel pulse {kernel_ms:.0f}ms approaching Windows 2s TDR ceiling; shrink batch or offload large solves to CPU."
    elif z_ram >= 0.85 or competing_ai_gb >= 12.0:
        directive = "CLEAR_VRAM_CONTENTION"
        reason = f"Host RAM {ram_pct:.1f}% / competing AI memory {competing_ai_gb:.1f} GB risks unified-memory paging."
    elif pressure >= 0.55 or z_kernel >= 0.22:
        directive = "PACE_DWELL"
        reason = f"Elevated ecosystem pressure ({pressure:.2f}); inject bounded inter-pulse dwell for desktop & GPU stability."
    else:
        directive = "GREEN_NOMINAL"
        reason = "Homeostatic slack healthy; safe for full-throughput compute."

    return {
        "z_ram": round(z_ram, 3),
        "z_vram": round(z_vram, 3),
        "z_kernel_tdr": round(z_kernel, 3),
        "z_competitor": round(z_comp, 3),
        "ecosystem_pressure": round(pressure, 3),
        "homeostatic_slack_pct": slack,
        "directive": directive,
        "reason": reason,
    }


def sample_ecosystem_frame(
    *,
    kernel_ms: float = 0.0,
    scan_processes: bool = True,
    job_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Capture a complete single PulseFlow ecosystem observation frame."""
    mem = _windows_memory_gb()
    gpu = _gpu_vram_snapshot()
    procs = _scan_heavy_compute_processes() if scan_processes else []
    comp_gb = sum(p["ram_gb"] for p in procs if p.get("is_ai_competitor"))
    homeo = compute_ecosystem_pressure(
        ram_pct=mem["ram_pct"],
        vram_pct=gpu["vram_pct"],
        kernel_ms=kernel_ms,
        competing_ai_gb=comp_gb,
    )
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "memory": mem,
        "gpu": gpu,
        "competing_ai_gb": round(comp_gb, 2),
        "heavy_processes": procs,
        "kernel_ms": round(float(kernel_ms), 2),
        "homeostasis": homeo,
        "job": job_meta or {},
    }


DEFAULT_TELEMETRY_MAX_BYTES = 2 * 1024 * 1024  # Hard 2 MB SSD-safe ceiling
DEFAULT_TELEMETRY_KEEP_LINES = 400


def read_recent_pulseflow_frames(
    path: Path = DEFAULT_TELEMETRY_PATH,
    limit: int = 120,
) -> list[dict[str, Any]]:
    """
    Read the most recent `limit` recorded PulseFlow telemetry frames using tail-seek O(1) I/O
    (ZERO disk writes and never loads full historical files into memory).
    """
    if not path.exists():
        return []
    try:
        size = path.stat().st_size
        # Read at most the tail window (~2 KB/frame * limit, min 64 KB) instead of the entire file
        tail_bytes = max(65536, int(limit) * 2400)
        with path.open("rb") as f:
            if size > tail_bytes:
                f.seek(size - tail_bytes)
                f.readline()  # discard partial first line after seek
            raw = f.read().decode("utf-8", errors="replace")
        lines = raw.splitlines()
        out: list[dict[str, Any]] = []
        for ln in lines[-limit:]:
            ln = ln.strip()
            if ln:
                try:
                    out.append(json.loads(ln))
                except Exception:
                    continue
        return out
    except Exception:
        return []


class PulseFlowGovernor:
    """
    Bounded, event-triggered PulseFlow runtime governor for training, SAE surgery, and testing loops.

    Usage:
        with PulseFlowGovernor("v22_stage1_sae", device=dev) as gov:
            gov.preflight(required_ram_gb=20.0)
            for step in range(steps):
                t_s = time.perf_counter()
                ... # GPU step
                gov.pulse(step=step, total_steps=steps, stage="sae_train",
                          kernel_ms=(time.perf_counter()-t_s)*1000.0, metrics={"loss": ...})
    """

    def __init__(
        self,
        job_name: str,
        *,
        device: str = "cuda:0",
        telemetry_path: Path = DEFAULT_TELEMETRY_PATH,
        tdr_warn_ms: float = 350.0,
        min_dwell_ms: float = 0.0,
        max_dwell_ms: float = 120.0,
        ema_alpha: float = 0.25,
        record_every: int = 1,
        max_telemetry_bytes: int = DEFAULT_TELEMETRY_MAX_BYTES,
        keep_lines_on_rotate: int = DEFAULT_TELEMETRY_KEEP_LINES,
    ) -> None:
        self.job_name = job_name
        self.device = str(device)
        self.telemetry_path = Path(telemetry_path)
        self.tdr_warn_ms = float(tdr_warn_ms)
        self.min_dwell_ms = float(min_dwell_ms)
        self.max_dwell_ms = float(max_dwell_ms)
        self.ema_alpha = float(ema_alpha)
        self.record_every = max(1, int(record_every))
        self.max_telemetry_bytes = max(16 * 1024, int(max_telemetry_bytes))
        self.keep_lines_on_rotate = max(20, int(keep_lines_on_rotate))

        self.filtered_stress: float = 0.0
        self.prev_energy: float = 0.0
        self.pulse_count: int = 0
        self.dwell_events: int = 0
        self.total_dwell_ms: float = 0.0
        self.max_kernel_ms: float = 0.0
        self.started_utc: str = datetime.now(timezone.utc).isoformat()
        self.canary_report: dict[str, Any] = {}

    def _emit_frame(self, frame: dict[str, Any]) -> None:
        """
        SSD-safe append-only telemetry writer:
          - Normal writes strictly append O(1) bytes (NEVER rewrites the whole file).
          - Only when file size exceeds `max_telemetry_bytes` (default 2 MB) does it perform
            a single bounded rotation keeping the latest `keep_lines_on_rotate` frames (~300 KB),
            preventing unbounded log growth AND preventing SSD write amplification.
        """
        self.telemetry_path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(frame, separators=(",", ":")) + "\n"
        with self.telemetry_path.open("a", encoding="utf-8") as f:
            f.write(line)
        try:
            if self.telemetry_path.stat().st_size > self.max_telemetry_bytes:
                tail_frames = read_recent_pulseflow_frames(self.telemetry_path, limit=self.keep_lines_on_rotate)
                tmp = self.telemetry_path.with_suffix(".jsonl.tmp")
                with tmp.open("w", encoding="utf-8") as tf:
                    for fr in tail_frames:
                        tf.write(json.dumps(fr, separators=(",", ":")) + "\n")
                tmp.replace(self.telemetry_path)
        except Exception:
            pass

    def preflight(self, required_ram_gb: float = 16.0, strict_canary: bool = True) -> dict[str, Any]:
        """Run pre-flight ecosystem slack + GPU numeric-integrity canary BEFORE touching heavy weights."""
        frame = sample_ecosystem_frame(
            kernel_ms=0.0,
            scan_processes=True,
            job_meta={"job_name": self.job_name, "phase": "preflight", "state": "CHECKING"},
        )
        canary = run_gpu_numeric_canary(self.device)
        self.canary_report = canary
        frame["gpu_canary"] = canary
        free_gb = frame["memory"]["ram_free_gb"]
        warnings: list[str] = []
        if free_gb > 0 and free_gb < required_ram_gb:
            warnings.append(f"Low host RAM slack ({free_gb:.1f} GB free < {required_ram_gb:.1f} GB recommended)")
        if frame["competing_ai_gb"] >= 10.0:
            warnings.append(f"Competing AI process holding {frame['competing_ai_gb']:.1f} GB unified RAM")
        if not canary.get("ok", True):
            warnings.append(f"GPU numeric canary FAILED: {canary}")
            frame["homeostasis"]["directive"] = "HALT_NUMERIC_FAULT"
        frame["preflight_warnings"] = warnings
        self._emit_frame(frame)
        if strict_canary and not canary.get("ok", True):
            raise RuntimeError(f"PulseFlow pre-flight GPU numeric canary failed: {canary}")
        return frame

    def pulse(
        self,
        *,
        step: int,
        total_steps: int,
        stage: str,
        kernel_ms: float,
        metrics: dict[str, Any] | None = None,
        sync_gpu: bool = False,
    ) -> dict[str, Any]:
        """Record one workload pulse, update filtered stress + prediction residue, and apply bounded dwell."""
        self.pulse_count += 1
        self.max_kernel_ms = max(self.max_kernel_ms, float(kernel_ms))
        if sync_gpu and self.device.startswith("cuda"):
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
            except Exception:
                pass

        should_record = (self.pulse_count % self.record_every == 0) or (step >= total_steps) or (kernel_ms >= self.tdr_warn_ms)
        if not should_record:
            # Lightweight local pacing even on unrecorded steps!
            if kernel_ms >= self.tdr_warn_ms:
                dwell_ms = min(self.max_dwell_ms, max(15.0, (kernel_ms - self.tdr_warn_ms) * 0.15))
                time.sleep(dwell_ms / 1000.0)
                self.dwell_events += 1
                self.total_dwell_ms += dwell_ms
            return {}

        frame = sample_ecosystem_frame(
            kernel_ms=kernel_ms,
            scan_processes=(self.pulse_count % 25 == 1),
            job_meta={
                "job_name": self.job_name,
                "stage": stage,
                "step": int(step),
                "total_steps": int(total_steps),
                "progress_pct": round(100.0 * step / max(total_steps, 1), 1),
                "state": "RUNNING",
                "metrics": metrics or {},
            },
        )
        raw_p = frame["homeostasis"]["ecosystem_pressure"]
        prev_filt = self.filtered_stress
        self.filtered_stress = raw_p if self.pulse_count == 1 else (self.ema_alpha * raw_p + (1.0 - self.ema_alpha) * prev_filt)
        residue = raw_p - prev_filt
        energy = self.filtered_stress ** 2
        d_energy = energy - self.prev_energy
        self.prev_energy = energy

        # Bounded event-triggered dwell (PulseFlow PFP principle: brief recovery pulse when pressure or kernel spikes!)
        dwell_ms = self.min_dwell_ms
        if kernel_ms >= self.tdr_warn_ms or raw_p >= 0.72:
            overshoot = max((kernel_ms - self.tdr_warn_ms) / 500.0, max(0.0, raw_p - 0.65) * 2.0)
            dwell_ms = min(self.max_dwell_ms, max(20.0, 25.0 + 60.0 * overshoot))
            time.sleep(dwell_ms / 1000.0)
            self.dwell_events += 1
            self.total_dwell_ms += dwell_ms

        frame["controller"] = {
            "filtered_stress": round(self.filtered_stress, 4),
            "prediction_residue": round(residue, 4),
            "lyapunov_energy": round(energy, 4),
            "delta_energy": round(d_energy, 4),
            "dwell_applied_ms": round(dwell_ms, 1),
            "dwell_events_total": self.dwell_events,
            "max_kernel_ms": round(self.max_kernel_ms, 1),
        }
        self._emit_frame(frame)
        return frame

    def finish(self, verdict: str = "DONE", summary: dict[str, Any] | None = None) -> dict[str, Any]:
        frame = sample_ecosystem_frame(
            kernel_ms=0.0,
            scan_processes=True,
            job_meta={
                "job_name": self.job_name,
                "stage": "complete",
                "progress_pct": 100.0,
                "state": verdict,
                "metrics": summary or {},
            },
        )
        frame["controller"] = {
            "filtered_stress": round(self.filtered_stress, 4),
            "dwell_events_total": self.dwell_events,
            "total_dwell_ms": round(self.total_dwell_ms, 1),
            "max_kernel_ms": round(self.max_kernel_ms, 1),
        }
        self._emit_frame(frame)
        return frame

    def __enter__(self) -> "PulseFlowGovernor":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if exc_type is not None:
            self.finish(verdict="FAULT", summary={"error": str(exc_val)})
