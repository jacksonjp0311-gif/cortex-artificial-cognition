#!/usr/bin/env python3
"""
CORTEX — Artificial Cognition v0.1.0
Local Research Server (Python stdlib only — zero external dependencies required).

Serves:
  - Static UI (index.html, atlas.html, css/, js/, data/, evidence/)
  - GET  /api/health     — server status, live llama-server reachability, resource snapshot
  - GET  /api/replay     — verified recorded telemetry bundle + live SHA-256 check
  - GET  /api/alignment  — Phase 3 scientific alignment results
  - GET  /api/ledger     — hash-chained evidence ledger + live chain verification
  - POST /api/live/infer — optional live inference against running llama-server (127.0.0.1:8082)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import time
import urllib.error
import urllib.request
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
EVIDENCE_DIR = REPO_ROOT / "evidence"
LLAMA_SERVER_URL = os.environ.get("CORTEX_LLAMA_URL", "http://127.0.0.1:8082").rstrip("/")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def verify_ledger_chain(ledger: dict[str, Any]) -> tuple[bool, str]:
    entries = ledger.get("entries", [])
    prev_hash = "0" * 64
    for idx, entry in enumerate(entries):
        if entry.get("index") != idx:
            return False, f"Index mismatch at {idx}"
        if entry.get("prev_hash") != prev_hash:
            return False, f"prev_hash mismatch at {idx}"
        body = {k: v for k, v in entry.items() if k != "entry_hash"}
        expected = sha256_bytes(json.dumps(body, sort_keys=True).encode("utf-8"))
        if entry.get("entry_hash") != expected:
            return False, f"entry_hash mismatch at {idx}"
        prev_hash = expected
    if ledger.get("chain_head_sha256") != prev_hash:
        return False, "chain_head_sha256 mismatch"
    return True, prev_hash


def http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 45.0) -> Any:
    if payload is None:
        req = urllib.request.Request(url, method="GET")
    else:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def probe_llama_server() -> dict[str, Any]:
    try:
        health = http_json(f"{LLAMA_SERVER_URL}/health", timeout=2.5)
        props = http_json(f"{LLAMA_SERVER_URL}/props", timeout=2.5)
        return {
            "reachable": True,
            "url": LLAMA_SERVER_URL,
            "status": health.get("status", "unknown"),
            "model_path": props.get("model_path", ""),
            "n_ctx": props.get("default_generation_settings", {}).get("n_ctx"),
        }
    except Exception as exc:
        return {
            "reachable": False,
            "url": LLAMA_SERVER_URL,
            "error": str(exc),
        }


def parse_live_completion(res: dict[str, Any], prompt: str, elapsed_ms: float) -> dict[str, Any]:
    steps = []
    for idx, entry in enumerate(res.get("completion_probabilities", [])):
        top_raw = entry.get("top_logprobs", [])
        candidates = []
        top_mass = 0.0
        entropy_lb = 0.0
        for item in top_raw:
            lp = float(item["logprob"])
            prob = math.exp(lp) if lp > -700 else 0.0
            top_mass += prob
            if prob > 0.0:
                entropy_lb -= prob * math.log2(prob)
            candidates.append(
                {
                    "id": int(item["id"]),
                    "token": str(item["token"]),
                    "logprob": round(lp, 6),
                    "prob": round(prob, 6),
                }
            )
        chosen_lp = float(entry["logprob"])
        chosen_prob = math.exp(chosen_lp) if chosen_lp > -700 else 0.0
        margin = (
            candidates[0]["prob"] - candidates[1]["prob"]
            if len(candidates) >= 2
            else chosen_prob
        )
        steps.append(
            {
                "step": idx,
                "token_id": int(entry["id"]),
                "token": str(entry["token"]),
                "logprob": round(chosen_lp, 6),
                "prob": round(chosen_prob, 6),
                "entropy_top10_bits": round(entropy_lb, 6),
                "top10_mass": round(min(1.0, top_mass), 6),
                "residual_tail_mass": round(max(0.0, 1.0 - top_mass), 6),
                "top1_top2_margin": round(margin, 6),
                "top_candidates": candidates,
            }
        )
    timings = res.get("timings", {})
    return {
        "provenance": "LIVE_LLAMA_SERVER_OUTPUT_ONLY",
        "notice": (
            "Live output probability distribution streamed from the already-running Qwen4 "
            "llama-server (127.0.0.1:8082). Live residual layer hooks are not active over HTTP; "
            "switch to Recorded Replay for verified 40-layer Aperture residual tensors."
        ),
        "prompt": prompt,
        "generated_text": str(res.get("content", "")),
        "generated_steps": steps,
        "latency_ms": round(elapsed_ms, 2),
        "predicted_per_second": round(float(timings.get("predicted_per_second", 0.0)), 2),
        "output_sha256": sha256_bytes(str(res.get("content", "")).encode("utf-8")),
    }


class CortexRequestHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, directory=str(REPO_ROOT), **kwargs)

    def log_message(self, format: str, *args: Any) -> None:
        # Keep console output clean
        pass

    def _send_json(self, obj: Any, status: int = 200) -> None:
        payload = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path == "/api/health":
            tel_path = DATA_DIR / "recorded_telemetry.json"
            aln_path = DATA_DIR / "alignment_results.json"
            led_path = EVIDENCE_DIR / "evidence_ledger.json"
            tel_sha = sha256_bytes(tel_path.read_bytes()) if tel_path.exists() else None
            aln_sha = sha256_bytes(aln_path.read_bytes()) if aln_path.exists() else None
            chain_ok = False
            if led_path.exists():
                chain_ok, _ = verify_ledger_chain(json.loads(led_path.read_text(encoding="utf-8")))
            self._send_json(
                {
                    "status": "ok",
                    "app": "CORTEX — Artificial Cognition",
                    "version": "0.1.0",
                    "platform": platform.platform(),
                    "python": platform.python_version(),
                    "recorded_telemetry_sha256": tel_sha,
                    "alignment_results_sha256": aln_sha,
                    "ledger_chain_valid": chain_ok,
                    "llama_server": probe_llama_server(),
                }
            )
            return

        if path == "/api/replay":
            tel_path = DATA_DIR / "recorded_telemetry.json"
            if not tel_path.exists():
                self._send_json({"error": "recorded_telemetry.json not found"}, status=404)
                return
            raw = tel_path.read_bytes()
            doc = json.loads(raw.decode("utf-8"))
            doc["_verified_sha256"] = sha256_bytes(raw)
            self._send_json(doc)
            return

        if path == "/api/alignment":
            aln_path = DATA_DIR / "alignment_results.json"
            if not aln_path.exists():
                self._send_json({"error": "alignment_results.json not found"}, status=404)
                return
            raw = aln_path.read_bytes()
            doc = json.loads(raw.decode("utf-8"))
            doc["_verified_sha256"] = sha256_bytes(raw)
            self._send_json(doc)
            return

        if path == "/api/ledger":
            led_path = EVIDENCE_DIR / "evidence_ledger.json"
            if not led_path.exists():
                self._send_json({"error": "evidence_ledger.json not found"}, status=404)
                return
            ledger = json.loads(led_path.read_text(encoding="utf-8"))
            valid, detail = verify_ledger_chain(ledger)
            ledger["_chain_valid"] = valid
            ledger["_chain_detail"] = detail
            self._send_json(ledger)
            return

        super().do_GET()

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0]
        if path != "/api/live/infer":
            self._send_json({"error": "Not found"}, status=404)
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(min(length, 65536))
            req = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            self._send_json({"error": f"Invalid JSON payload: {exc}"}, status=400)
            return

        prompt = str(req.get("prompt", "")).strip()
        if not prompt:
            self._send_json({"error": "Prompt cannot be empty"}, status=400)
            return
        if len(prompt) > 1000:
            self._send_json({"error": "Prompt exceeds 1000-character research bound"}, status=400)
            return

        n_predict = max(1, min(int(req.get("n_predict", 20)), 48))
        temperature = max(0.0, min(float(req.get("temperature", 0.0)), 1.5))

        try:
            t0 = time.perf_counter()
            res = http_json(
                f"{LLAMA_SERVER_URL}/completion",
                {
                    "prompt": prompt,
                    "n_predict": n_predict,
                    "temperature": temperature,
                    "seed": 42,
                    "n_probs": 10,
                    "cache_prompt": False,
                },
                timeout=60.0,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self._send_json(parse_live_completion(res, prompt, elapsed_ms))
        except urllib.error.URLError as exc:
            self._send_json(
                {"error": f"Could not reach local llama-server at {LLAMA_SERVER_URL}: {exc}"},
                status=503,
            )
        except Exception as exc:
            self._send_json({"error": f"Live inference error: {exc}"}, status=500)


def main() -> None:
    parser = argparse.ArgumentParser(description="CORTEX — Artificial Cognition v0.1.0 Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), CortexRequestHandler)
    print(f"CORTEX — Artificial Cognition v0.1.0 listening on http://{args.host}:{args.port}/")
    print(f"  Recorded Replay: http://{args.host}:{args.port}/index.html")
    print(f"  Anatomical Ref:  http://{args.host}:{args.port}/atlas.html")
    print(f"  Live llama URL:  {LLAMA_SERVER_URL}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down CORTEX server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
