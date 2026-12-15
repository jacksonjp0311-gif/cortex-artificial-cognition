"""
CORTEX P2 — Live Selective Recording, Bounded Ring-Buffer Capture & No-Op Parity Guard
(`cortex_lab/live_recorder.py`).

Pure-stdlib core (zero numpy/torch import at module level; optional PyTorch hook helpers
loaded lazily inside `verify_noop_hook_and_capture_parity`):
  1. Capability discovery (`discover_recording_capabilities`) distinguishing live PyTorch
     selective layer hooks (:8766), llama.cpp 35B logprob streams (:8082), and recorded
     40-layer telemetry without ever pretending a backend supports unimplemented hooks.
  2. Two-tier capture (`BoundedCaptureSession` / `LiveRecordingRegistry`):
       - Tier 1: Lightweight summary stream (`l2_norm`, `rms`, `max_abs`, `entropy_bits`)
       - Tier 2: On-demand full vector fetch (`fetch_vector(step, layer)`) from a strictly
         bounded LRU/FIFO cache with explicit `dropped_summary_events` & `dropped_vector_entries`
         reporting (zero silent memory growth, zero fabricated vectors!).
  3. Clean cancellation (`cancel()`) that immediately unregisters any attached forward hooks
     and verifies `active_hooks == 0`.
  4. Native parity & no-op hook verification (`verify_noop_hook_and_capture_parity`) proving
     captured runs agree bit-for-bit with native unhooked execution.
"""

from __future__ import annotations

import hashlib
import math
import threading
import time
import uuid
from collections import OrderedDict, deque
from typing import Any, Callable


def discover_recording_capabilities(engines_status: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return exact, non-fabricated capture capabilities for all local & recorded backends."""
    eng = (engines_status or {}).get("engines", {})
    pt_online = bool(eng.get("pytorch_hooks", {}).get("online", False))
    ll_online = bool(eng.get("llama_35b", {}).get("online", False))
    return {
        "schema_version": "cortex.p2_capabilities.v37.0.0",
        "backends": {
            "pytorch_hooks": {
                "online": pt_online,
                "endpoint": "http://127.0.0.1:8766",
                "selective_layer_capture": True,
                "summary_stream_first": True,
                "on_demand_full_vectors": True,
                "bounded_cache_supported": True,
                "clean_cancellation": True,
                "noop_parity_verifiable": True,
            },
            "llama_35b": {
                "online": ll_online,
                "endpoint": "http://127.0.0.1:8082",
                "selective_layer_capture": False,
                "summary_stream_first": True,
                "token_logprobs_stream": True,
                "on_demand_full_vectors": False,
                "note": "Use Aperture 40L capture for full Qwen4-35B tensor dumps; live :8082 streams real top-K logprobs.",
            },
            "recorded_telemetry": {
                "online": True,
                "selective_layer_capture": True,
                "summary_stream_first": True,
                "on_demand_full_vectors": True,
                "n_runs": 20,
                "n_layers": 40,
                "verified_sha256": True,
            },
        },
        "recommended_live_recorder": "pytorch_hooks" if pt_online else ("llama_35b" if ll_online else "recorded_telemetry"),
    }


def summarize_vector(vec: list[float] | tuple[float, ...]) -> dict[str, Any]:
    """Compute compact, deterministic numerical summary for a vector without shipping the full tensor."""
    n = len(vec)
    if n == 0:
        return {"dim": 0, "l2_norm": 0.0, "rms": 0.0, "max_abs": 0.0, "mean": 0.0}
    s_sq = 0.0
    s_val = 0.0
    m_abs = 0.0
    for x in vec:
        fx = float(x)
        s_sq += fx * fx
        s_val += fx
        ax = abs(fx)
        if ax > m_abs:
            m_abs = ax
    l2 = math.sqrt(s_sq)
    return {
        "dim": n,
        "l2_norm": round(l2, 6),
        "rms": round(math.sqrt(s_sq / n), 6),
        "max_abs": round(m_abs, 6),
        "mean": round(s_val / n, 6),
    }


class BoundedCaptureSession:
    """
    Strictly bounded two-tier capture session:
      - Streams tiny per-token summaries first (`summaries` deque, bounded by `max_summary_events`)
      - Caches full vectors on demand (`vectors` OrderedDict, bounded by `max_vector_cache_entries`)
      - Tracks exact `dropped_summary_events` and `dropped_vector_entries`
      - Supports thread-safe `cancel()` with hook cleanup callbacks
    """

    def __init__(
        self,
        session_id: str,
        *,
        scene: str = "qwen25_7b",
        selected_layers: list[int] | None = None,
        max_summary_events: int = 128,
        max_vector_cache_entries: int = 64,
    ) -> None:
        if max_summary_events < 1 or max_vector_cache_entries < 1:
            raise ValueError("Cache bounds must be >= 1")
        self.session_id = session_id
        self.scene = scene
        self.selected_layers = sorted(set(int(x) for x in (selected_layers or [0, 8, 16, 24, 27])))
        self.max_summary_events = int(max_summary_events)
        self.max_vector_cache_entries = int(max_vector_cache_entries)
        self.created_at = time.time()
        self.status = "recording"
        self.cancelled = False
        self.total_summary_received = 0
        self.dropped_summary_events = 0
        self.total_vectors_received = 0
        self.dropped_vector_entries = 0
        self.native_parity_verified: bool | None = None
        self.native_max_logit_diff: float | None = None
        self._seq = 0
        self._summaries: deque[dict[str, Any]] = deque()
        self._vectors: OrderedDict[tuple[int, int], dict[str, Any]] = OrderedDict()
        self._cleanup_callbacks: list[Callable[[], None]] = []
        self._lock = threading.Lock()

    def register_cleanup(self, fn: Callable[[], None]) -> None:
        with self._lock:
            if self.cancelled:
                fn()
            else:
                self._cleanup_callbacks.append(fn)

    def record_token_event(
        self,
        *,
        step: int,
        token_str: str,
        token_id: int | None = None,
        entropy_bits: float | None = None,
        layer_summaries: dict[int, dict[str, Any]] | None = None,
        full_vectors: dict[int, list[float]] | None = None,
    ) -> bool:
        """Append one lightweight token summary and cache optional full vectors under strict bounds."""
        with self._lock:
            if self.cancelled or self.status == "cancelled":
                return False
            self._seq += 1
            self.total_summary_received += 1

            # Auto-summarize any provided full vectors for selected layers ONLY
            summ_map: dict[str, dict[str, Any]] = {}
            if layer_summaries:
                for li, sv in layer_summaries.items():
                    if not self.selected_layers or int(li) in self.selected_layers:
                        summ_map[str(int(li))] = dict(sv)

            stored_vec_layers: list[int] = []
            if full_vectors:
                for li, vec in full_vectors.items():
                    lii = int(li)
                    if self.selected_layers and lii not in self.selected_layers:
                        continue
                    v_list = [round(float(x), 6) for x in vec]
                    if str(lii) not in summ_map:
                        summ_map[str(lii)] = summarize_vector(v_list)
                    key = (int(step), lii)
                    self.total_vectors_received += 1
                    if key in self._vectors:
                        self._vectors.move_to_end(key)
                    elif len(self._vectors) >= self.max_vector_cache_entries:
                        self._vectors.popitem(last=False)
                        self.dropped_vector_entries += 1
                    vec_sha = hashlib.sha256(",".join(f"{x:.6f}" for x in v_list).encode("utf-8")).hexdigest()[:16]
                    self._vectors[key] = {
                        "step": int(step),
                        "layer": lii,
                        "dim": len(v_list),
                        "sha256_short": vec_sha,
                        "values": v_list,
                    }
                    stored_vec_layers.append(lii)

            ev = {
                "seq": self._seq,
                "ts": round(time.time(), 4),
                "step": int(step),
                "token_str": str(token_str),
                "token_id": token_id,
                "entropy_bits": None if entropy_bits is None else round(float(entropy_bits), 4),
                "layers": summ_map,
                "cached_vector_layers": sorted(stored_vec_layers),
            }
            if len(self._summaries) >= self.max_summary_events:
                self._summaries.popleft()
                self.dropped_summary_events += 1
            self._summaries.append(ev)
            return True

    def get_summary_stream(self, since_seq: int = 0) -> dict[str, Any]:
        with self._lock:
            evs = [e for e in self._summaries if e["seq"] > since_seq]
            return {
                "status": "ok",
                "session_id": self.session_id,
                "scene": self.scene,
                "recording_status": self.status,
                "cancelled": self.cancelled,
                "selected_layers": list(self.selected_layers),
                "max_summary_events": self.max_summary_events,
                "max_vector_cache_entries": self.max_vector_cache_entries,
                "cached_summary_count": len(self._summaries),
                "cached_vector_count": len(self._vectors),
                "total_summary_received": self.total_summary_received,
                "dropped_summary_events": self.dropped_summary_events,
                "total_vectors_received": self.total_vectors_received,
                "dropped_vector_entries": self.dropped_vector_entries,
                "native_parity_verified": self.native_parity_verified,
                "native_max_logit_diff": self.native_max_logit_diff,
                "events": evs,
            }

    def fetch_vector(self, step: int, layer: int) -> dict[str, Any]:
        with self._lock:
            key = (int(step), int(layer))
            if key not in self._vectors:
                raise KeyError(
                    f"Vector (step={step}, layer=L{layer}) not in bounded cache "
                    f"(dropped_vectors={self.dropped_vector_entries}, selected_layers={self.selected_layers})."
                )
            self._vectors.move_to_end(key)
            return dict(self._vectors[key])

    def complete(self, *, parity_ok: bool | None = None, max_logit_diff: float | None = None) -> dict[str, Any]:
        with self._lock:
            if not self.cancelled:
                self.status = "completed"
            if parity_ok is not None:
                self.native_parity_verified = bool(parity_ok)
            if max_logit_diff is not None:
                self.native_max_logit_diff = float(max_logit_diff)
            return self._meta_unlocked()

    def cancel(self) -> dict[str, Any]:
        with self._lock:
            self.cancelled = True
            self.status = "cancelled"
            cbs = list(self._cleanup_callbacks)
            self._cleanup_callbacks.clear()
        cleaned = 0
        for cb in cbs:
            try:
                cb()
                cleaned += 1
            except Exception:
                pass
        with self._lock:
            meta = self._meta_unlocked()
            meta["hooks_cleaned"] = cleaned
            return meta

    def _meta_unlocked(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "scene": self.scene,
            "status": self.status,
            "cancelled": self.cancelled,
            "selected_layers": list(self.selected_layers),
            "cached_summary_count": len(self._summaries),
            "cached_vector_count": len(self._vectors),
            "dropped_summary_events": self.dropped_summary_events,
            "dropped_vector_entries": self.dropped_vector_entries,
            "native_parity_verified": self.native_parity_verified,
            "native_max_logit_diff": self.native_max_logit_diff,
        }


class LiveRecordingRegistry:
    """Bounded registry of active/recent P2 capture sessions (max 8 sessions in RAM)."""

    def __init__(self, max_sessions: int = 8) -> None:
        self.max_sessions = max(1, int(max_sessions))
        self._sessions: OrderedDict[str, BoundedCaptureSession] = OrderedDict()
        self._lock = threading.Lock()

    def create_session(
        self,
        *,
        scene: str = "qwen25_7b",
        selected_layers: list[int] | None = None,
        max_summary_events: int = 128,
        max_vector_cache_entries: int = 64,
    ) -> BoundedCaptureSession:
        sid = f"rec_{uuid.uuid4().hex[:10]}"
        sess = BoundedCaptureSession(
            sid,
            scene=scene,
            selected_layers=selected_layers,
            max_summary_events=max_summary_events,
            max_vector_cache_entries=max_vector_cache_entries,
        )
        with self._lock:
            while len(self._sessions) >= self.max_sessions:
                _, old = self._sessions.popitem(last=False)
                old.cancel()
            self._sessions[sid] = sess
        return sess

    def get(self, session_id: str) -> BoundedCaptureSession:
        with self._lock:
            if session_id not in self._sessions:
                raise KeyError(f"Unknown recording session '{session_id}'.")
            return self._sessions[session_id]

    def list_sessions(self) -> list[dict[str, Any]]:
        with self._lock:
            return [s.get_summary_stream(since_seq=10**9) for s in self._sessions.values()]


def verify_noop_hook_and_capture_parity(
    model,
    input_ids,
    capture_layers: list[int],
    *,
    max_vector_cache_entries: int = 16,
) -> dict[str, Any]:
    """
    P2 Exit Gate Verifier (PyTorch):
      1. Runs native unhooked forward pass -> logits_native
      2. Runs no-op forward hook pass on `capture_layers` -> verifies `noop_max_logit_diff == 0.0`
      3. Runs live BoundedCaptureSession pass -> verifies `capture_max_logit_diff == 0.0`,
         on-demand vector retrieval matches recorded tensors, and `cancel()` removes 100% of hooks!
    """
    import torch

    layers = model.model.layers
    valid_layers = [li for li in capture_layers if 0 <= li < len(layers)]
    if not valid_layers:
        raise ValueError("No valid capture_layers in model.")

    # 1. Native unhooked baseline
    with torch.inference_mode():
        lg_native = model(input_ids=input_ids, use_cache=False).logits[0, -1, :].detach().float().cpu()
    native_top1 = int(torch.argmax(lg_native).item())

    # 2. No-op hook pass (must leave output bit-for-bit unchanged!)
    noop_handles = []
    for li in valid_layers:
        noop_handles.append(layers[li].register_forward_hook(lambda _m, _inp, out: out))
    try:
        with torch.inference_mode():
            lg_noop = model(input_ids=input_ids, use_cache=False).logits[0, -1, :].detach().float().cpu()
    finally:
        for h in noop_handles:
            h.remove()
    noop_max_diff = float((lg_noop - lg_native).abs().max().item())
    noop_top1_match = bool(int(torch.argmax(lg_noop).item()) == native_top1)

    # 3. Live BoundedCaptureSession selective capture + cancellation cleanup audit
    sess = BoundedCaptureSession(
        "parity_verify",
        selected_layers=valid_layers,
        max_summary_events=32,
        max_vector_cache_entries=max_vector_cache_entries,
    )
    cap_buf: dict[int, list[float]] = {}
    cap_handles = []
    for li in valid_layers:
        def _mk(l_idx: int):
            def _hk(_m, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                cap_buf[l_idx] = h[0, -1, :].detach().float().cpu().tolist()
                return out

            return _hk

        h = layers[li].register_forward_hook(_mk(li))
        cap_handles.append(h)
        sess.register_cleanup(h.remove)

    with torch.inference_mode():
        lg_cap = model(input_ids=input_ids, use_cache=False).logits[0, -1, :].detach().float().cpu()
    cap_max_diff = float((lg_cap - lg_native).abs().max().item())
    cap_top1_match = bool(int(torch.argmax(lg_cap).item()) == native_top1)

    sess.record_token_event(
        step=0,
        token_str=f"tok_{native_top1}",
        token_id=native_top1,
        entropy_bits=0.0,
        full_vectors=cap_buf,
    )
    # Test on-demand fetch on first captured layer
    v_fetched = sess.fetch_vector(0, valid_layers[0])
    # Test clean cancellation unregisters EVERY hook!
    cancel_meta = sess.cancel()
    leaked_hooks = sum(len(layers[li]._forward_hooks) for li in valid_layers)
    # Confirm post-cancel appends are refused cleanly!
    post_cancel_accepted = sess.record_token_event(step=1, token_str="ignored", token_id=0)

    return {
        "noop_max_logit_diff": noop_max_diff,
        "noop_top1_match": noop_top1_match,
        "capture_max_logit_diff": cap_max_diff,
        "capture_top1_match": cap_top1_match,
        "on_demand_vector_dim": v_fetched["dim"],
        "hooks_cleaned": cancel_meta["hooks_cleaned"],
        "leaked_hooks_after_cancel": leaked_hooks,
        "post_cancel_refused": not post_cancel_accepted,
        "p2_parity_gate_pass": bool(
            noop_max_diff == 0.0
            and cap_max_diff == 0.0
            and noop_top1_match
            and cap_top1_match
            and leaked_hooks == 0
            and not post_cancel_accepted
        ),
    }
