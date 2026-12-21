"""
CORTEX Frontier 2 — Large-Scale GGUF Inspection & Live Causal Steering (27B–35B+)
==================================================================================
Provides pure-Python, zero-dependency utilities for moving large quantized models
(Qwen4-35B-A3B, Qwen3.6-35B-A3B Hybrid SSM-MoE, Qwen3.8-27B Dense) from passive
activation readouts to LIVE CAUSAL STEERING via `llama.cpp` GGUF Control Vectors
and `aperture.exe` residual capture:

  1. `read_gguf_metadata(path)` — zero-dependency GGUF v2/v3 header reader.
  2. `write_control_vector_gguf(out_path, layer_vectors, total_layers, model_hint)` —
     writes byte-exact GGUF v3 control vectors (`general.architecture = "controlvector"`,
     `controlvector.layer_count`, `direction.{1..N}` in F32) compatible with
     `llama-completion.exe --control-vector-scaled` and `--control-vector-layer-range`.
  3. `capture_gguf_residuals(...)` — architecture-agnostic `aperture.exe capture` wrapper
     supporting any residual width (2048d, 5120d, 8192d).
  4. `run_llama_steered_completion(...)` — deterministic runtime steering & forced-choice /
     free-generation evaluation via local `llama-completion.exe`.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import struct
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

# GGUF v3 type tags
_GGUF_TYPE_UINT32 = 4
_GGUF_TYPE_STRING = 8
_GGML_TYPE_F32 = 0
_GGUF_DEFAULT_ALIGNMENT = 32

DEFAULT_APERTURE_EXE = Path(
    os.environ.get(
        "CORTEX_APERTURE_EXE",
        str(Path.home() / "cortex_work/aperture-env/Scripts/aperture.exe"),
    )
)
DEFAULT_LLAMA_COMPLETION_EXE = Path(
    os.environ.get(
        "CORTEX_LLAMA_COMPLETION_EXE",
        str(Path.home() / "PEGASUS/runtime/llama-qwen4-b12977/llama-completion.exe"),
    )
)
DEFAULT_LLAMA_SERVER_EXE = Path(
    os.environ.get(
        "CORTEX_LLAMA_SERVER_EXE",
        str(Path.home() / "PEGASUS/runtime/llama-qwen4-b12977/llama-server.exe"),
    )
)
DEFAULT_QWEN36_35B_GGUF = Path(
    os.environ.get(
        "CORTEX_QWEN36_35B_GGUF",
        str(Path.home() / "PEGASUS/models/Qwen3.6-35B-A3B-Q4_K_M.gguf"),
    )
)
DEFAULT_QWEN38_27B_GGUF = Path(
    os.environ.get(
        "CORTEX_QWEN38_27B_GGUF",
        str(Path.home() / "PEGASUS/models/Qwen3.8-27B-Q4_K_M.gguf"),
    )
)
DEFAULT_QWEN4_35B_GGUF = Path(
    os.environ.get(
        "CORTEX_QWEN4_GGUF",
        str(Path.home() / "PEGASUS/models/Qwen4-35B-A3B-Q4_K_M/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"),
    )
)


def _pack_gguf_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def read_gguf_metadata(path: str | Path, max_kv: int = 512) -> dict[str, Any]:
    """Read key scalar/string metadata from a GGUF v2/v3 file header without external libraries."""
    p = Path(path)
    with p.open("rb") as f:
        magic, version, n_tensors, n_kv = struct.unpack("<4sIQQ", f.read(24))
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: {p} (magic={magic!r})")

        def _rstr() -> str:
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8", errors="replace")

        def _rval(vtype: int) -> Any:
            if vtype == 0:
                return struct.unpack("<B", f.read(1))[0]
            if vtype == 1:
                return struct.unpack("<b", f.read(1))[0]
            if vtype == 2:
                return struct.unpack("<H", f.read(2))[0]
            if vtype == 3:
                return struct.unpack("<h", f.read(2))[0]
            if vtype == 4:
                return struct.unpack("<I", f.read(4))[0]
            if vtype == 5:
                return struct.unpack("<i", f.read(4))[0]
            if vtype == 6:
                return struct.unpack("<f", f.read(4))[0]
            if vtype == 7:
                return struct.unpack("<?", f.read(1))[0]
            if vtype == 8:
                return _rstr()
            if vtype == 10:
                return struct.unpack("<Q", f.read(8))[0]
            if vtype == 11:
                return struct.unpack("<q", f.read(8))[0]
            if vtype == 12:
                return struct.unpack("<d", f.read(8))[0]
            if vtype == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                for _ in range(cnt):
                    _rval(et)
                return f"<array[{cnt}]>"
            raise ValueError(f"Unknown GGUF value type {vtype}")

        kv: dict[str, Any] = {}
        for _ in range(min(n_kv, max_kv)):
            k = _rstr()
            vt = struct.unpack("<I", f.read(4))[0]
            v = _rval(vt)
            if not isinstance(v, str) or not v.startswith("<array["):
                kv[k] = v

    arch = str(kv.get("general.architecture", ""))
    return {
        "path": str(p),
        "version": int(version),
        "n_tensors": int(n_tensors),
        "n_kv": int(n_kv),
        "architecture": arch,
        "name": str(kv.get("general.name", p.stem)),
        "block_count": int(kv.get(f"{arch}.block_count", kv.get("controlvector.layer_count", 0))),
        "embedding_length": int(kv.get(f"{arch}.embedding_length", 0)),
        "kv": kv,
    }


def write_control_vector_gguf(
    out_path: str | Path,
    layer_vectors: dict[int, np.ndarray],
    total_layers: int,
    model_hint: str = "qwen35moe",
    alignment: int = _GGUF_DEFAULT_ALIGNMENT,
) -> dict[str, Any]:
    """
    Serialize per-layer 1D float32 steering directions into a spec-compliant GGUF v3 Control Vector.

    `layer_vectors` maps 1-based llama.cpp layer index `l in [1..total_layers]` -> 1D vector `[n_embd]`.
    (Unspecified layers are omitted so llama.cpp applies zero steering outside target layers, or
    callers can pass explicit zero vectors if desired.)
    """
    if not layer_vectors:
        raise ValueError("layer_vectors must be non-empty")

    # Validate shapes & convert to contiguous little-endian float32
    ordered_layers = sorted(int(k) for k in layer_vectors.keys())
    dims = set()
    tensors: list[tuple[str, np.ndarray]] = []
    for li in ordered_layers:
        if li < 1 or li > total_layers:
            raise ValueError(f"Layer index {li} out of 1-based range [1, {total_layers}]")
        v = np.asarray(layer_vectors[li], dtype="<f4").reshape(-1)
        dims.add(int(v.shape[0]))
        tensors.append((f"direction.{li}", v))
    if len(dims) != 1:
        raise ValueError(f"Inconsistent vector dimensions across layers: {dims}")
    n_embd = next(iter(dims))

    # Build KV section
    kvs: list[tuple[str, int, bytes]] = [
        ("general.architecture", _GGUF_TYPE_STRING, _pack_gguf_str("controlvector")),
        ("controlvector.model_hint", _GGUF_TYPE_STRING, _pack_gguf_str(str(model_hint))),
        ("controlvector.layer_count", _GGUF_TYPE_UINT32, struct.pack("<I", int(total_layers))),
    ]

    header = bytearray()
    header += struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(kvs))
    for k, vt, payload in kvs:
        header += _pack_gguf_str(k)
        header += struct.pack("<I", vt)
        header += payload

    # Tensor info table (with aligned offsets relative to data section start)
    offset = 0
    tensor_blobs: list[bytes] = []
    for name, arr in tensors:
        raw = arr.tobytes()
        header += _pack_gguf_str(name)
        header += struct.pack("<I", 1)  # n_dims = 1
        header += struct.pack("<Q", int(n_embd))  # ne[0] = n_embd
        header += struct.pack("<I", _GGML_TYPE_F32)
        header += struct.pack("<Q", int(offset))
        tensor_blobs.append(raw)
        padded = ((len(raw) + alignment - 1) // alignment) * alignment
        offset += padded

    # Pad header to alignment boundary
    pad_hdr = (alignment - (len(header) % alignment)) % alignment
    header += b"\x00" * pad_hdr

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as f:
        f.write(header)
        for raw in tensor_blobs:
            f.write(raw)
            rem = (alignment - (len(raw) % alignment)) % alignment
            if rem:
                f.write(b"\x00" * rem)

    return {
        "path": str(out),
        "n_tensors": len(tensors),
        "layers": ordered_layers,
        "total_layers": int(total_layers),
        "n_embd": int(n_embd),
        "model_hint": model_hint,
        "bytes": int(out.stat().st_size),
    }


def capture_gguf_residuals(
    gguf_path: str | Path,
    prompt_records: list[dict[str, str]],
    layers: list[int],
    *,
    ctx: int = 512,
    aperture_exe: str | Path = DEFAULT_APERTURE_EXE,
    timeout_sec: int = 1200,
) -> tuple[dict[int, np.ndarray], float, int]:
    """
    Architecture-agnostic wrapper over `aperture.exe capture` returning `{layer_idx: [N, d]}`.
    Automatically adapts to any residual dimension `d` (2048d, 5120d, 8192d).
    """
    tmp_root = Path(tempfile.mkdtemp(prefix="cortex_scale35b_"))
    try:
        p_json = tmp_root / "prompts.json"
        out_dir = tmp_root / "out"
        p_json.write_text(json.dumps(prompt_records, ensure_ascii=False), encoding="utf-8")
        t0 = time.perf_counter()
        proc = subprocess.run(
            [
                str(aperture_exe),
                "capture",
                "--gguf",
                str(gguf_path),
                "--prompts",
                str(p_json),
                "--layers",
                ",".join(str(int(x)) for x in layers),
                "--ctx",
                str(int(ctx)),
                "--out",
                str(out_dir),
            ],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        sec = round(time.perf_counter() - t0, 1)
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "")[-1200:]
            raise RuntimeError(f"aperture capture failed (rc={proc.returncode}): {err}")

        mats: dict[int, np.ndarray] = {}
        n_tensors = 0
        for li in layers:
            rows = []
            for rec in prompt_records:
                arr = np.load(out_dir / rec["prompt_id"] / f"l_out-{li}.npy").astype(np.float32).reshape(-1)
                rows.append(arr)
                n_tensors += 1
            mats[li] = np.stack(rows, axis=0)
        return mats, sec, n_tensors
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def run_llama_steered_completion(
    gguf_path: str | Path,
    prompt: str,
    *,
    cvec_path: str | Path | None = None,
    cvec_scale: float = 1.0,
    layer_range: tuple[int, int] | None = None,
    n_predict: int = 32,
    ctx_size: int = 1024,
    ngl: int = 999,
    seed: int = 202623,
    llama_exe: str | Path = DEFAULT_LLAMA_COMPLETION_EXE,
    timeout_sec: int = 180,
) -> dict[str, Any]:
    """
    Run deterministic greedy generation (`--temp 0`) on a local GGUF model with optional
    runtime control vector steering via `--control-vector-scaled` & `--control-vector-layer-range`.
    """
    cmd = [
        str(llama_exe),
        "-m",
        str(gguf_path),
        "-ngl",
        str(int(ngl)),
        "-c",
        str(int(ctx_size)),
        "-n",
        str(int(n_predict)),
        "--temp",
        "0",
        "--seed",
        str(int(seed)),
        "--no-display-prompt",
        "--single-turn",
        "-p",
        prompt,
    ]
    if cvec_path is not None:
        cmd.extend(["--control-vector-scaled", f"{Path(cvec_path)}:{float(cvec_scale):.6f}"])
        if layer_range is not None:
            cmd.extend(["--control-vector-layer-range", str(int(layer_range[0])), str(int(layer_range[1]))])

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout_sec, check=False)
    sec = round(time.perf_counter() - t0, 2)
    return {
        "returncode": int(proc.returncode),
        "text": (proc.stdout or "").strip(),
        "stderr_tail": (proc.stderr or "")[-600:],
        "elapsed_sec": sec,
    }


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class LlamaSteeredServer:
    """
    Context-managed ephemeral `llama-server.exe` loaded ONCE per control-vector arm
    (`Base`, `+alpha`, `-alpha`, `Haar Null`) so dozens of prompts can be scored/generated
    with exact log-probabilities at full GPU speed and guaranteed clean teardown afterward.
    """

    def __init__(
        self,
        gguf_path: str | Path,
        *,
        cvec_path: str | Path | None = None,
        cvec_scale: float = 1.0,
        layer_range: tuple[int, int] | None = None,
        mmproj_path: str | Path | None = None,
        disable_thinking: bool = False,
        ctx_size: int = 2048,
        ngl: int = 999,
        llama_server_exe: str | Path = DEFAULT_LLAMA_SERVER_EXE,
        startup_timeout_sec: float = 180.0,
    ) -> None:
        self.gguf_path = Path(gguf_path)
        self.cvec_path = Path(cvec_path) if cvec_path is not None else None
        self.cvec_scale = float(cvec_scale)
        self.layer_range = layer_range
        self.mmproj_path = Path(mmproj_path) if mmproj_path is not None else None
        self.disable_thinking = bool(disable_thinking)
        self.ctx_size = int(ctx_size)
        self.ngl = int(ngl)
        self.llama_server_exe = Path(llama_server_exe)
        self.startup_timeout_sec = float(startup_timeout_sec)
        self.port = _find_free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._proc: subprocess.Popen[str] | None = None
        self._stderr_file: Any | None = None

    def __enter__(self) -> "LlamaSteeredServer":
        cmd = [
            str(self.llama_server_exe),
            "-m",
            str(self.gguf_path),
            "-ngl",
            str(self.ngl),
            "-c",
            str(self.ctx_size),
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--parallel",
            "1",
            "--no-webui",
        ]
        if self.mmproj_path is not None:
            cmd.extend(["--mmproj", str(self.mmproj_path)])
        if self.disable_thinking:
            cmd.extend(["--reasoning", "off", "--reasoning-budget", "0"])
        if self.cvec_path is not None:
            # Always pass --control-vector (without :scale) to avoid Windows drive-letter colon parsing bugs!
            cmd.extend(["--control-vector", str(self.cvec_path)])
            if self.layer_range is not None:
                cmd.extend(["--control-vector-layer-range", str(int(self.layer_range[0])), str(int(self.layer_range[1]))])

        # Use a temp file (NEVER subprocess.PIPE!) so verbose llama-server stderr never deadlocks Windows' 4KB pipe!
        self._stderr_file = tempfile.TemporaryFile(mode="w+t", encoding="utf-8", errors="replace")
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=self._stderr_file,
        )
        t_start = time.perf_counter()
        while time.perf_counter() - t_start < self.startup_timeout_sec:
            if self._proc.poll() is not None:
                self._stderr_file.seek(0)
                err = self._stderr_file.read()[-1200:]
                rc = self._proc.returncode
                self.__exit__(None, None, None)
                raise RuntimeError(f"llama-server exited early (rc={rc}): {err}")
            try:
                with urllib.request.urlopen(f"{self.base_url}/health", timeout=2.0) as resp:
                    if resp.status == 200:
                        return self
            except Exception:
                time.sleep(0.5)
        self.__exit__(None, None, None)
        raise TimeoutError(f"llama-server failed to become healthy within {self.startup_timeout_sec}s")

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=10.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None
        if self._stderr_file is not None:
            try:
                self._stderr_file.close()
            except Exception:
                pass
            self._stderr_file = None

    def complete(
        self,
        prompt: str,
        *,
        n_predict: int = 32,
        temperature: float = 0.0,
        n_probs: int = 0,
        stop: list[str] | None = None,
        timeout: float = 120.0,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "prompt": prompt,
            "n_predict": int(n_predict),
            "temperature": float(temperature),
            "top_k": 1 if temperature == 0.0 else 40,
            "cache_prompt": False,
        }
        if n_probs > 0:
            payload["n_probs"] = int(n_probs)
        if stop:
            payload["stop"] = list(stop)
        req = urllib.request.Request(
            f"{self.base_url}/completion",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def score_binary_choice(
        self,
        prompt: str,
        pos_tokens: tuple[str, ...] = ("A", " A"),
        neg_tokens: tuple[str, ...] = ("B", " B"),
        *,
        top_k_probs: int = 64,
        fallback_top_k: int = 256,
        scoring_rule: str = "logsumexp",
    ) -> dict[str, Any]:
        """
        Inspect exact next-token log-probabilities for a forced binary choice (`A` vs `B`).

        Hardened against v30.0 protocol-review edge cases:
          - Tracks exact per-variant token coverage (`pos_tokens_found`, `neg_tokens_found`).
          - Automatically retries once at `fallback_top_k` if either candidate is absent from
            `top_k_probs`; if STILL missing, flags `status="UNRESOLVED_MISSING_LOGIT"` and
            `choice="UNRESOLVED"` instead of silently substituting `-20.0` and defaulting to `"A"`.
          - Separates exact ties (`status="TIE"`, `choice="TIE"`).
          - Predeclares and reports BOTH `logsumexp` (summed probability mass across bare +
            space-prefixed variants) AND `max` (maximum variant logprob) so both machines
            verify the exact agreed scalar quantity.
        """
        def _query(n_p: int) -> tuple[dict[str, float], str]:
            out = self.complete(prompt, n_predict=1, temperature=0.0, n_probs=n_p)
            probs = out.get("completion_probabilities") or []
            tmap: dict[str, float] = {}
            if probs:
                entry = probs[0]
                cand_list = entry.get("top_logprobs") or entry.get("top_probs") or entry.get("probs") or []
                for item in cand_list:
                    tok_s = str(item.get("tok_str", item.get("token", "")))
                    p = float(item.get("prob", 0.0))
                    if "logprob" in item and item["logprob"] is not None:
                        lp = float(item["logprob"])
                    else:
                        lp = float(np.log(max(p, 1e-12)))
                    tmap[tok_s] = max(tmap.get(tok_s, -1e9), lp)
            return tmap, str(out.get("content", "")).strip()

        def _logsumexp(vals: list[float]) -> float:
            m = max(vals)
            return float(m + np.log(sum(np.exp(v - m) for v in vals)))

        top_map, gen = _query(top_k_probs)
        pos_found = {t: top_map[t] for t in pos_tokens if t in top_map}
        neg_found = {t: top_map[t] for t in neg_tokens if t in top_map}
        used_k = int(top_k_probs)
        if (not pos_found or not neg_found) and fallback_top_k > top_k_probs:
            top_map, gen = _query(fallback_top_k)
            pos_found = {t: top_map[t] for t in pos_tokens if t in top_map}
            neg_found = {t: top_map[t] for t in neg_tokens if t in top_map}
            used_k = int(fallback_top_k)

        coverage_complete = bool(pos_found and neg_found)
        if not coverage_complete:
            return {
                "generated": gen,
                "scoring_rule": scoring_rule,
                "n_probs_queried": used_k,
                "pos_tokens_found": sorted(pos_found.keys()),
                "neg_tokens_found": sorted(neg_found.keys()),
                "coverage_complete": False,
                "status": "UNRESOLVED_MISSING_LOGIT",
                "choice": "UNRESOLVED",
                "lp_pos": None,
                "lp_neg": None,
                "margin": None,
                "margin_logsumexp": None,
                "margin_max": None,
                "correct_pos": None,
            }

        lp_pos_lse = _logsumexp(list(pos_found.values()))
        lp_neg_lse = _logsumexp(list(neg_found.values()))
        lp_pos_max = max(pos_found.values())
        lp_neg_max = max(neg_found.values())

        if scoring_rule == "max":
            lp_pos, lp_neg = lp_pos_max, lp_neg_max
        else:
            lp_pos, lp_neg = lp_pos_lse, lp_neg_lse

        diff = lp_pos - lp_neg
        if abs(diff) <= 1e-9:
            status, choice, correct_pos = "TIE", "TIE", None
        elif diff > 0.0:
            status, choice, correct_pos = "RESOLVED", "A", True
        else:
            status, choice, correct_pos = "RESOLVED", "B", False

        return {
            "generated": gen,
            "scoring_rule": scoring_rule,
            "n_probs_queried": used_k,
            "pos_tokens_found": sorted(pos_found.keys()),
            "neg_tokens_found": sorted(neg_found.keys()),
            "coverage_complete": True,
            "status": status,
            "choice": choice,
            "lp_pos": round(lp_pos, 6),
            "lp_neg": round(lp_neg, 6),
            "margin": round(diff, 6),
            "margin_logsumexp": round(lp_pos_lse - lp_neg_lse, 6),
            "margin_max": round(lp_pos_max - lp_neg_max, 6),
            "correct_pos": correct_pos,
        }
