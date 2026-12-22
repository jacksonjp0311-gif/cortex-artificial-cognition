#!/usr/bin/env python3
"""
CORTEX v4.0.0 — Universal Plug-and-Play Model Adapter & Local Backend Auto-Discovery
Zero external dependencies (Python stdlib only). Works identically on Windows, macOS (Apple Silicon), and Linux.

Supported Backends:
  - local_qwen4 / llama_cpp : Local llama.cpp server (default 127.0.0.1:8082)
  - ollama                  : Local Ollama server (default 127.0.0.1:11434)
  - lm_studio               : Local LM Studio OpenAI-compatible server (default 127.0.0.1:1234)
  - vllm                    : Local/remote vLLM OpenAI-compatible server (default 127.0.0.1:8000)
  - pytorch_hooks           : CORTEX Real-Time PyTorch Mid-Layer Hook Server (default 127.0.0.1:8766)
  - openai_compatible       : Any OpenAI-compatible cloud or local API (BYOK)
  - gemini                  : Google Gemini API (BYOK)
  - anthropic               : Anthropic Claude API (BYOK)
"""

from __future__ import annotations

import hashlib
import json
import math
import time
import urllib.error
import urllib.request
from typing import Any


def _http_get_json(url: str, timeout: float = 1.2) -> Any:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def _http_post_json(url: str, payload: dict[str, Any], headers: dict[str, str] | None = None, timeout: float = 90.0) -> Any:
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=hdrs, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def discover_local_backends(llama_url: str = "http://127.0.0.1:8082", hook_url: str = "http://127.0.0.1:8766") -> list[dict[str, Any]]:
    """Auto-discover live local AI runtimes across Windows, macOS, and Linux in <1s."""
    results: list[dict[str, Any]] = []

    # 1. llama.cpp server
    try:
        h = _http_get_json(f"{llama_url.rstrip('/')}/health", timeout=0.8)
        props = _http_get_json(f"{llama_url.rstrip('/')}/props", timeout=0.8)
        results.append(
            {
                "id": "local_qwen4",
                "name": "llama.cpp Server",
                "url": llama_url,
                "reachable": True,
                "models": [str(props.get("model_path", "local-gguf"))],
                "supports_logprobs": True,
                "supports_midlayer_hooks": False,
                "status": h.get("status", "ok"),
            }
        )
    except Exception:
        results.append(
            {
                "id": "local_qwen4",
                "name": "llama.cpp Server",
                "url": llama_url,
                "reachable": False,
                "models": [],
                "supports_logprobs": True,
                "supports_midlayer_hooks": False,
            }
        )

    # 2. CORTEX Real-Time PyTorch Mid-Layer Hook Server (:8766)
    try:
        h = _http_get_json(f"{hook_url.rstrip('/')}/health", timeout=0.8)
        results.append(
            {
                "id": "pytorch_hooks",
                "name": "PyTorch Real-Time Hook Server",
                "url": hook_url,
                "reachable": True,
                "models": [h.get("model", "Qwen/Qwen2.5-0.5B-Instruct")],
                "supports_logprobs": True,
                "supports_midlayer_hooks": True,
                "n_layers": h.get("n_layers"),
            }
        )
    except Exception:
        results.append(
            {
                "id": "pytorch_hooks",
                "name": "PyTorch Real-Time Hook Server",
                "url": hook_url,
                "reachable": False,
                "models": [],
                "supports_logprobs": True,
                "supports_midlayer_hooks": True,
            }
        )

    # 3. Ollama (:11434)
    try:
        tags = _http_get_json("http://127.0.0.1:11434/api/tags", timeout=0.6)
        mdls = [m.get("name", "") for m in (tags.get("models") or []) if m.get("name")]
        results.append(
            {
                "id": "ollama",
                "name": "Ollama (Local)",
                "url": "http://127.0.0.1:11434",
                "reachable": True,
                "models": mdls[:12],
                "supports_logprobs": False,
                "supports_midlayer_hooks": False,
            }
        )
    except Exception:
        results.append(
            {
                "id": "ollama",
                "name": "Ollama (Local)",
                "url": "http://127.0.0.1:11434",
                "reachable": False,
                "models": [],
                "supports_logprobs": False,
                "supports_midlayer_hooks": False,
            }
        )

    # 4. LM Studio (:1234)
    try:
        lm = _http_get_json("http://127.0.0.1:1234/v1/models", timeout=0.6)
        mdls = [m.get("id", "") for m in (lm.get("data") or []) if m.get("id")]
        results.append(
            {
                "id": "lm_studio",
                "name": "LM Studio (Local)",
                "url": "http://127.0.0.1:1234/v1",
                "reachable": True,
                "models": mdls[:12],
                "supports_logprobs": True,
                "supports_midlayer_hooks": False,
            }
        )
    except Exception:
        results.append(
            {
                "id": "lm_studio",
                "name": "LM Studio (Local)",
                "url": "http://127.0.0.1:1234/v1",
                "reachable": False,
                "models": [],
                "supports_logprobs": True,
                "supports_midlayer_hooks": False,
            }
        )

    # 5. vLLM (:8000)
    try:
        vl = _http_get_json("http://127.0.0.1:8000/v1/models", timeout=0.6)
        mdls = [m.get("id", "") for m in (vl.get("data") or []) if m.get("id")]
        results.append(
            {
                "id": "vllm",
                "name": "vLLM Server",
                "url": "http://127.0.0.1:8000/v1",
                "reachable": True,
                "models": mdls[:12],
                "supports_logprobs": True,
                "supports_midlayer_hooks": False,
            }
        )
    except Exception:
        results.append(
            {
                "id": "vllm",
                "name": "vLLM Server",
                "url": "http://127.0.0.1:8000/v1",
                "reachable": False,
                "models": [],
                "supports_logprobs": True,
                "supports_midlayer_hooks": False,
            }
        )

    return results


def chat_via_portable_backend(
    provider: str,
    messages: list[dict[str, Any]],
    model: str = "",
    base_url: str = "",
    max_tokens: int = 128,
    temperature: float = 0.2,
    parse_openai_logprobs_fn=None,
) -> dict[str, Any]:
    """Unified adapter for Ollama, LM Studio, vLLM, and CORTEX PyTorch Hook Server."""
    if base_url:
        # Defense in depth (also enforced in cortex_server.handle_harness_chat): SSRF guard.
        from server.local_security import validate_outbound_base_url

        base_url = validate_outbound_base_url(base_url)
    t0 = time.perf_counter()

    if provider == "ollama":
        root = (base_url or "http://127.0.0.1:11434").rstrip("/")
        mdl = model
        if not mdl:
            tags = _http_get_json(f"{root}/api/tags", timeout=3.0)
            mdls = [m.get("name", "") for m in (tags.get("models") or []) if m.get("name")]
            mdl = mdls[0] if mdls else "llama3.2"
        res = _http_post_json(
            f"{root}/api/chat",
            {
                "model": mdl,
                "messages": messages[-12:],
                "stream": False,
                "options": {"num_predict": max_tokens, "temperature": temperature},
            },
            timeout=90.0,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        reply = str((res.get("message") or {}).get("content", "")).strip()
        return {
            "provider": "ollama",
            "model": mdl,
            "provenance": "LIVE_LOCAL_OLLAMA",
            "reply": reply,
            "generated_steps": [],
            "latency_ms": round(elapsed_ms, 2),
            "predicted_per_second": 0.0,
            "output_sha256": hashlib.sha256(reply.encode("utf-8")).hexdigest(),
            "has_logprobs": False,
        }

    if provider in ("lm_studio", "vllm"):
        default_root = "http://127.0.0.1:1234/v1" if provider == "lm_studio" else "http://127.0.0.1:8000/v1"
        root = (base_url or default_root).rstrip("/")
        mdl = model
        if not mdl:
            info = _http_get_json(f"{root}/models", timeout=3.0)
            data = info.get("data") or []
            mdl = data[0]["id"] if data else "local-model"
        payload: dict[str, Any] = {
            "model": mdl,
            "messages": messages[-12:],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "logprobs": True,
            "top_logprobs": 5,
        }
        try:
            res = _http_post_json(f"{root}/chat/completions", payload, timeout=90.0)
        except urllib.error.HTTPError:
            payload.pop("logprobs", None)
            payload.pop("top_logprobs", None)
            res = _http_post_json(f"{root}/chat/completions", payload, timeout=90.0)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        choice = (res.get("choices") or [{}])[0]
        reply = str((choice.get("message") or {}).get("content", "")).strip()
        steps = parse_openai_logprobs_fn(choice) if parse_openai_logprobs_fn else []
        return {
            "provider": provider,
            "model": res.get("model") or mdl,
            "provenance": f"LIVE_LOCAL_{provider.upper()}",
            "reply": reply,
            "generated_steps": steps,
            "latency_ms": round(elapsed_ms, 2),
            "predicted_per_second": round((len(steps) / (elapsed_ms / 1000.0)) if steps and elapsed_ms > 0 else 0.0, 2),
            "output_sha256": hashlib.sha256(reply.encode("utf-8")).hexdigest(),
            "has_logprobs": len(steps) > 0,
        }

    if provider == "pytorch_hooks":
        root = (base_url or "http://127.0.0.1:8766").rstrip("/")
        user_msg = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                user_msg = str(m.get("content", ""))
                break
        res = _http_post_json(
            f"{root}/generate",
            {"prompt": user_msg, "max_new_tokens": min(max_tokens, 96)},
            timeout=90.0,
        )
        return {
            "provider": "pytorch_hooks",
            "model": res.get("model", "Qwen/Qwen2.5-0.5B-Instruct"),
            "provenance": "LIVE_PYTORCH_REALTIME_MIDLAYER_HOOKS",
            "reply": res.get("reply", ""),
            "generated_steps": res.get("generated_steps", []),
            "latency_ms": res.get("latency_ms", 0.0),
            "predicted_per_second": res.get("predicted_per_second", 0.0),
            "output_sha256": res.get("output_sha256", ""),
            "has_logprobs": len(res.get("generated_steps", [])) > 0,
            "live_layer_norms": res.get("live_layer_norms"),
        }

    raise ValueError(f"Unsupported portable backend: {provider}")
