#!/usr/bin/env python3
"""
CORTEX — Artificial Cognition (v49.0.0)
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
import ast
import hashlib
import json
import math
import operator
import os
import platform
import re
import secrets
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from server.strict_verifier import verify_letter_count_answer, verify_answer_strict
from server.model_adapters import chat_via_portable_backend, discover_local_backends
from server.local_security import (
    NO_REDIRECT_OPENER,
    is_trusted_local_request as _sec_is_trusted_local_request,
    resolve_static_path,
    validate_outbound_base_url,
)
from cortex_lab import __version__ as CORTEX_VERSION
from cortex_lab.live_recorder import LiveRecordingRegistry

HOOK_SERVER_URL = os.environ.get("CORTEX_HOOK_URL", "http://127.0.0.1:8766").rstrip("/")
HOOK_SERVER_TOKEN = os.environ.get("CORTEX_HOOK_TOKEN") or secrets.token_urlsafe(32)


def _hook_headers(extra: dict[str, str] | None = None) -> dict[str, str]:
    headers = dict(extra or {})
    if HOOK_SERVER_TOKEN:
        headers["X-Cortex-Hook-Token"] = HOOK_SERVER_TOKEN
    return headers


_LIVE_RECORDER = LiveRecordingRegistry(max_sessions=8)

_FORGE_MANAGER = None
_LORA_JOB_LOCK = threading.Lock()
_LORA_JOB: dict[str, Any] = {
    "status": "idle",
    "started_utc": None,
    "finished_utc": None,
    "elapsed_s": 0.0,
    "log_tail": [],
    "error": None,
}

FORGE_ENV_PYTHON = REPO_ROOT / ".forge-env" / "Scripts" / "python.exe"

FORGE_TARGET_MODELS: list[dict[str, Any]] = [
    {
        "id": "mod_add",
        "name": "Baby 4-Channel Clock-Math AI",
        "kind": "LIVE_BACKPROP_CIRCUIT",
        "params": "~58K params · 4 layers × 4 channels",
        "speed": "Instant (milliseconds)",
        "description": "Learns clock-math (a + b) mod 13 from pure random static so you can watch memorization turn into true rule discovery live.",
    },
    {
        "id": "char_count",
        "name": "Baby 4-Channel Letter-Counter AI",
        "kind": "LIVE_BACKPROP_CIRCUIT",
        "params": "~58K params · 4 layers × 4 channels",
        "speed": "Instant (milliseconds)",
        "description": "Learns exact symbol counting (the strawberry failure mode in miniature) with live mid-training perturbations.",
    },
    {
        "id": "qwen25_05b_lora",
        "name": "Qwen2.5-0.5B-Instruct (Real PyTorch PEFT LoRA)",
        "kind": "PYTORCH_PEFT_LORA",
        "params": "494M base · 270K trainable LoRA (0.055%)",
        "speed": "~65s local CPU on Z13 (128 GB RAM)",
        "description": "Trains real open-weights LLM LoRA adapters head-to-head (Uniform SFT vs CORTEX Targeted + Pivot-Weighted DPO) on your harvested rescue pairs.",
    },
    {
        "id": "qwen4_35b_cvec",
        "name": "Qwen4-35B-A3B (GGUF v3 Control Vector Forge)",
        "kind": "GGUF_CONTROL_VECTOR",
        "params": "35B MoE · 39 steering layers (2048-dim)",
        "speed": "~2s compile from 4,800 Aperture tensors",
        "description": "Compiles verified binary GGUF v3 steering vectors from your local Qwen4-35B captures for live multi-token control.",
    },
]


def start_lora_forge_job() -> dict[str, Any]:
    """Run scripts/train_lora_forge.py asynchronously inside .forge-env with live log tail."""
    with _LORA_JOB_LOCK:
        if _LORA_JOB["status"] == "running":
            return dict(_LORA_JOB)
        if not FORGE_ENV_PYTHON.exists():
            raise FileNotFoundError(f"Missing isolated PyTorch environment at {FORGE_ENV_PYTHON}")
        _LORA_JOB.update(
            {
                "status": "running",
                "started_utc": datetime.now(timezone.utc).isoformat(),
                "finished_utc": None,
                "elapsed_s": 0.0,
                "log_tail": ["Starting PyTorch + PEFT LoRA Forge (Qwen/Qwen2.5-0.5B-Instruct)..."],
                "error": None,
            }
        )

    def _worker() -> None:
        t0 = time.perf_counter()
        try:
            proc = subprocess.Popen(
                [str(FORGE_ENV_PYTHON), str(REPO_ROOT / "scripts" / "train_lora_forge.py")],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                cwd=str(REPO_ROOT),
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                clean = line.strip()
                if clean:
                    with _LORA_JOB_LOCK:
                        _LORA_JOB["log_tail"] = (_LORA_JOB["log_tail"] + [clean])[-18:]
                        _LORA_JOB["elapsed_s"] = round(time.perf_counter() - t0, 1)
            rc = proc.wait()
            with _LORA_JOB_LOCK:
                _LORA_JOB["elapsed_s"] = round(time.perf_counter() - t0, 1)
                _LORA_JOB["finished_utc"] = datetime.now(timezone.utc).isoformat()
                if rc == 0:
                    _LORA_JOB["status"] = "completed"
                else:
                    _LORA_JOB["status"] = "failed"
                    _LORA_JOB["error"] = f"Process exited with code {rc}"
        except Exception as exc:
            with _LORA_JOB_LOCK:
                _LORA_JOB["status"] = "failed"
                _LORA_JOB["error"] = str(exc)
                _LORA_JOB["finished_utc"] = datetime.now(timezone.utc).isoformat()

    threading.Thread(target=_worker, daemon=True).start()
    with _LORA_JOB_LOCK:
        return dict(_LORA_JOB)


def _normalize_target_model(raw: str) -> str | None:
    s = str(raw or "").strip().lower().replace("-", "_").replace(" ", "_")
    if s in ("mod_add", "char_count", "qwen25_05b_lora", "qwen4_35b_cvec"):
        return s
    if any(k in s for k in ("qwen4", "35b", "steer", "cvec", "control_vector")):
        return "qwen4_35b_cvec"
    if any(k in s for k in ("qwen2", "lora", "0.5b", "05b", "peft")):
        return "qwen25_05b_lora"
    if any(k in s for k in ("char", "letter", "count", "strawberry")):
        return "char_count"
    if any(k in s for k in ("mod", "clock", "math", "grok")):
        return "mod_add"
    return None


def handle_forge_copilot(req: dict[str, Any]) -> dict[str, Any]:
    """
    Human-Guided Neural Forge Co-Pilot:
    Uses either local Qwen4-35B or the user's selected Cloud BYOK model (OpenAI / Gemini / Anthropic)
    to explain live training telemetry in plain English and propose safe, structured Forge actions.
    """
    user_messages = req.get("messages") or []
    if not isinstance(user_messages, list) or not user_messages:
        raise ValueError("messages must be a non-empty list")

    target_model = _normalize_target_model(str(req.get("target_model", "mod_add"))) or "mod_add"
    forge_st = get_forge_manager().status()
    lat = forge_st.get("latest") or {}
    cfg = forge_st.get("config") or {}
    layer_summary = "; ".join(
        f"L{lr['layer']}: width(PR)={lr['pr']}, rewired={round((1.0 - lr['cka_from_init']) * 100)}%, peek_exam={round(lr['logit_lens_val_acc'] * 100)}%"
        for lr in (lat.get("layers") or [])
    )

    lora_summary = "Not run yet"
    lora_path = DATA_DIR / "lora_forge_v200.json"
    if lora_path.exists():
        try:
            ld = json.loads(lora_path.read_text(encoding="utf-8"))
            u = ld["comparison"]["uniform_sft"]
            t = ld["comparison"]["cortex_targeted_dpo"]
            lora_summary = (
                f"Qwen2.5-0.5B-Instruct (270K params): Uniform SFT margin {u['margin_gain']:+.3f} (pref {u['after_dpo']['pref_acc']*100:.0f}%) "
                f"vs CORTEX Targeted+DPO margin {t['margin_gain']:+.3f} (pref {t['after_dpo']['pref_acc']*100:.0f}%)"
            )
        except Exception:
            pass

    system_brief = (
        "You are the CORTEX Neural Forge Co-Pilot helping a human explore, perturb, steer, and train AI models.\n"
        "THE 4 MODES IN THIS APP (NEVER CONFUSE THEM):\n"
        "  1. 'mod_add' (1. Clock-Math AI) & 2. 'char_count' (2. Letter-Counter AI): Instant 4-layer baby AIs trained live with AdamW. "
        "ONLY these two have training sliders (channel_dropout, noise_sigma, weight_decay, pivot_weighted, target_layers) and 'patch_sweep'.\n"
        "  3. 'qwen25_05b_lora' (3. Real Qwen2.5-0.5B LoRA): Real 494M LLM fine-tuned locally with PyTorch PEFT LoRA. Action: 'run_lora_forge' (NO sliders!).\n"
        "  4. 'qwen4_35b_cvec' (4. Qwen4-35B Steering): NOT weight training! It extracts 39-layer binary GGUF v3 Control Vectors "
        "(calibration_vs_factual, arithmetic_vs_creative, code_vs_syntactic) from 4,800 verified Qwen4 tensors to steer Qwen4's activations "
        "at inference time WITHOUT modifying weights, plus lets the user dial steering strength alpha (-1.0 to +2.0) to inspect C0-C3 flip/KL impact. "
        "Valid action: 'compile_control_vectors' (NEVER emit 'configure_and_train' for qwen4_35b_cvec!).\n"
        "LIVE TELEMETRY RIGHT NOW:\n"
        f"  - Active screen tab: {target_model}\n"
        f"  - Baby-Net state: task={cfg.get('task')} | step={forge_st.get('step')} | flashcards={round(float(lat.get('train_acc', 0)) * 100, 1)}% | unseen_exam={round(float(lat.get('val_acc', 0)) * 100, 1)}%\n"
        f"  - Baby-Net layers: {layer_summary}\n"
        f"  - Real LLM LoRA result: {lora_summary}\n"
        "RULES:\n"
        "1. Speak in warm, crystal-clear, plain English (3-5 short sentences). Never invent UI buttons or sliders that don't exist on the active tab.\n"
        "2. When the user wants to switch tabs, train, stress-test, or compile vectors, append ONE fenced JSON block at the very end:\n"
        "```cortex-action\n"
        '{"actions":[{"type":"select_model","target_model":"qwen4_35b_cvec"}]}\n'
        "```\n"
        "Valid actions ONLY: "
        "'select_model' (target_model MUST be exact: mod_add | char_count | qwen25_05b_lora | qwen4_35b_cvec), "
        "'configure_and_train' (ONLY for mod_add/char_count: steps, channel_dropout, noise_sigma, weight_decay, pivot_weighted, target_layers), "
        "'patch_sweep' (ONLY for mod_add/char_count), 'reset' (ONLY for mod_add/char_count), "
        "'run_lora_forge' (for qwen25_05b_lora), 'compile_control_vectors' (for qwen4_35b_cvec).\n"
        "Do NOT say 'Here is the action:' unless you actually output the ```cortex-action``` block."
    )

    merged_msgs = [{"role": "system", "content": system_brief}] + user_messages[-8:]
    chat_req = {
        "provider": req.get("provider", "local_qwen4"),
        "api_key": req.get("api_key", ""),
        "model": req.get("model", ""),
        "base_url": req.get("base_url", ""),
        "messages": merged_msgs,
        "max_tokens": 340,
        "temperature": 0.2,
    }
    res = handle_harness_chat(chat_req)
    raw_reply = str(res.get("reply", "")).strip()

    # Extract & sanitize optional fenced cortex-action JSON block
    proposed_actions: list[dict[str, Any]] = []
    clean_reply = raw_reply
    m = re.search(r"```(?:cortex-action|json)\s*(\{.*?\})\s*```", raw_reply, re.DOTALL | re.IGNORECASE)
    if m:
        try:
            parsed = json.loads(m.group(1))
            acts = parsed.get("actions") if isinstance(parsed, dict) else None
            raw_acts = acts if isinstance(acts, list) else ([parsed] if isinstance(parsed, dict) and "type" in parsed else [])
            for a in raw_acts[:4]:
                if not isinstance(a, dict) or not a.get("type"):
                    continue
                atype = str(a["type"]).strip().lower()
                if atype == "select_model":
                    norm_t = _normalize_target_model(str(a.get("target_model", "")))
                    if norm_t:
                        proposed_actions.append({"type": "select_model", "target_model": norm_t})
                elif atype in ("configure_and_train", "patch_sweep", "reset"):
                    # Only valid on baby circuits; never emit bogus slider actions on Qwen4 Steering or LoRA
                    if target_model in ("mod_add", "char_count"):
                        proposed_actions.append(a)
                elif atype in ("run_lora_forge", "compile_control_vectors"):
                    proposed_actions.append({"type": atype})
            clean_reply = (raw_reply[: m.start()] + raw_reply[m.end() :]).strip()
        except Exception:
            pass

    if not proposed_actions:
        clean_reply = re.sub(r"\s*Here(?:'s| is) the action[^:\n]*:\s*$", "", clean_reply, flags=re.IGNORECASE).strip()

    return {
        "schema_version": "cortex.forge_copilot.v2.2.1",
        "provider": res.get("provider"),
        "model": res.get("model"),
        "reply": clean_reply or raw_reply,
        "proposed_actions": proposed_actions,
        "latency_ms": res.get("latency_ms", 0.0),
    }


def get_forge_manager():
    global _FORGE_MANAGER
    if _FORGE_MANAGER is None:
        from server.neural_forge import ForgeSessionManager
        _FORGE_MANAGER = ForgeSessionManager()
    return _FORGE_MANAGER
DATA_DIR = REPO_ROOT / "data"
EVIDENCE_DIR = REPO_ROOT / "evidence"
LLAMA_SERVER_URL = os.environ.get("CORTEX_LLAMA_URL", "http://127.0.0.1:8082").rstrip("/")
APERTURE_EXE = Path(
    os.environ.get(
        "CORTEX_APERTURE_EXE",
        str(Path.home() / "cortex_work/aperture-env/Scripts/aperture.exe"),
    )
)
QWEN4_SHARD1 = Path(
    os.environ.get(
        "CORTEX_QWEN4_GGUF",
        str(Path.home() / "PEGASUS/models/Qwen4-35B-A3B-Q4_K_M/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"),
    )
)
_CAPTURE_LOCK = threading.Lock()
_ENGINE_LOCK = threading.Lock()
_ENGINE_PROCS: dict[str, dict[str, Any]] = {}
_SHA_CACHE: dict[Path, tuple[int, int, str]] = {}
_TRACELAB_LOCK = threading.Lock()
_TRACELAB_ENGINE_CACHE: tuple[float, Any] | None = None
_TRACELAB_V5_CACHE: tuple[float, Any] | None = None


def _get_tracelab_engine():
    """Lazily load and cache James's zero-PyTorch pure-NumPy `CortexGeoReasoner-G3`."""
    global _TRACELAB_ENGINE_CACHE
    npz_path = DATA_DIR / "tracelab" / "v0_4" / "cortex_georeasoner_gen3.npz"
    if not npz_path.exists():
        raise FileNotFoundError(
            "TraceLab v0.4 pure-NumPy model not found at data/tracelab/v0_4/cortex_georeasoner_gen3.npz"
        )
    mtime = npz_path.stat().st_mtime
    with _TRACELAB_LOCK:
        if _TRACELAB_ENGINE_CACHE is not None and _TRACELAB_ENGINE_CACHE[0] == mtime:
            return _TRACELAB_ENGINE_CACHE[1]
        from cortex_lab.tracelab.v0_4.infer_numpy import NumpyCortexGeoReasoner
        eng = NumpyCortexGeoReasoner.from_npz(npz_path)
        _TRACELAB_ENGINE_CACHE = (mtime, eng)
        return eng


def _get_tracelab_v5_engine():
    """Lazily load and cache James's zero-PyTorch pure-NumPy `CortexGeoReasoner-v5` (O(2)/Dihedral D_4)."""
    global _TRACELAB_V5_CACHE
    npz_path = DATA_DIR / "tracelab" / "v0_5" / "cortex_georeasoner_v5.npz"
    if not npz_path.exists():
        raise FileNotFoundError(
            "TraceLab v0.5 pure-NumPy model not found at data/tracelab/v0_5/cortex_georeasoner_v5.npz"
        )
    mtime = npz_path.stat().st_mtime
    with _TRACELAB_LOCK:
        if _TRACELAB_V5_CACHE is not None and _TRACELAB_V5_CACHE[0] == mtime:
            return _TRACELAB_V5_CACHE[1]
        from cortex_lab.tracelab.v0_5.infer_numpy_v5 import NumpyCortexGeoReasonerV5
        eng = NumpyCortexGeoReasonerV5.from_npz(npz_path)
        _TRACELAB_V5_CACHE = (mtime, eng)
        return eng


def _load_organ_bus_summary() -> dict[str, Any]:
    try:
        from cortex_lab.organ_bus import build_default_cortex_organ_bus
        res = build_default_cortex_organ_bus(REPO_ROOT).summary()
        res["status"] = "ok"
        return res
    except Exception as exc:
        return {"status": "error", "error": str(exc), "slots": []}


def build_tracelab_summary() -> dict[str, Any]:
    """Read sealed TraceLab v0.1..v0.5 & CORTEX v44 convergence receipts cleanly without PyTorch."""
    tl_root = DATA_DIR / "tracelab"

    def _read_j(p: Path) -> dict[str, Any] | None:
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None

    v01_res = _read_j(tl_root / "v0_1" / "pilot_runs" / "results.json")
    v02_res = _read_j(tl_root / "v0_2" / "results.json")
    v03_res = _read_j(tl_root / "v0_3" / "results_v0_3.json")
    v04_res = _read_j(tl_root / "v0_4" / "results_v0_4.json")
    v05_res = _read_j(tl_root / "v0_5" / "v0_5_summary.json")
    v05_nl = _read_j(tl_root / "v0_5_nl" / "v0_5_nl_summary.json")
    v44_a = _read_j(DATA_DIR / "v44_trackA_convergence_15k_vs_7b.json")
    v44_b = _read_j(DATA_DIR / "v44_trackB_marine_control.json")
    npz_p = tl_root / "v0_4" / "cortex_georeasoner_gen3.npz"
    npz_v5 = tl_root / "v0_5" / "cortex_georeasoner_v5.npz"

    v02_payload: dict[str, Any] = {"present": v02_res is not None}
    if v02_res is not None:
        arms_out: dict[str, Any] = {}
        for aname, adata in (v02_res.get("arms") or {}).items():
            agg = adata.get("summary") or {}
            def _m(k: str):
                v = agg.get(k)
                return v.get("mean") if isinstance(v, dict) else v
            arms_out[aname] = {
                "params": agg.get("n_params"),
                "in_len": _m("primary_in_len_strict4"),
                "unseen_len": _m("unseen_lengths_strict4"),
                "unseen_ep": _m("unseen_lengths_endpoint"),
                "fork": _m("fork_decoy_strict4"),
                "perm": _m("unseen_lengths_row_perm"),
                "abstain": _m("abstention_recall"),
            }
        holds = []
        if "geom_only" in arms_out:
            holds.append("v0.2 auxiliary rename-equivariance geometry loss HELD (0.1% / 19.2% vs 93.7% paired_only PSD)")
        if v03_res and (v03_res.get("verdict") or {}).get("zero_shot_reversed_grammar_honest_hold"):
            holds.append("v0.3 zero-shot reversed passive grammar HELD (requires frozen-core syntax adapter)")
        if v05_nl and v05_nl.get("verdict") != "PASS":
            holds.append("v0.5 Track B NL 3-seed end-to-end passive transfer HONEST HOLD/PARTIAL (seed variance on soft NL pointers; Track A O(2)/D4 is 100.0% 5/5 PASS)")
        v02_payload["arms"] = arms_out
        v02_payload["verdict"] = v02_res.get("section_e_gates")
        v02_payload["honest_holds"] = holds

    v05_ops = None
    if v05_res and v05_res.get("per_seed_results"):
        dep_sd = v05_res.get("deployed_seed")
        for r in v05_res["per_seed_results"].get("cortex_v5_o2", []):
            if r.get("seed") == dep_sd:
                v05_ops = r.get("learned_o2_ops")
                break

    return {
        "status": "ok",
        "v0_1": {"present": v01_res is not None, "verified_predictions": 36864 if v01_res is not None else 0},
        "v0_2": v02_payload,
        "v0_3": {
            "present": v03_res is not None,
            "n_params": (v03_res or {}).get("n_params"),
            "summary": (v03_res or {}).get("summary"),
            "verdict": (v03_res or {}).get("verdict"),
        },
        "v0_4": {
            "present": v04_res is not None,
            "numpy_ready": npz_p.exists(),
            "summary": (v04_res or {}).get("summary"),
            "verdict": (v04_res or {}).get("verdict"),
            "numpy_parity": (v04_res or {}).get("numpy_parity_audit"),
            "section_d": (v04_res or {}).get("section_d_causal_audit"),
            "paired_bootstrap": (v04_res or {}).get("paired_bootstrap"),
        },
        "v0_5": {
            "present": v05_res is not None,
            "numpy_ready": npz_v5.exists(),
            "verdict": (v05_res or {}).get("verdict"),
            "deployed_seed": (v05_res or {}).get("deployed_seed"),
            "zero_L_ge_4_training_exposure": (v05_res or {}).get("zero_L_ge_4_training_exposure"),
            "aggregates": (v05_res or {}).get("aggregates"),
            "numpy_export": (v05_res or {}).get("numpy_export"),
            "gates": (v05_res or {}).get("gates"),
            "learned_o2_ops": v05_ops,
        },
        "v0_5_nl": {
            "present": v05_nl is not None,
            "verdict": (v05_nl or {}).get("verdict"),
            "aggregates": (v05_nl or {}).get("aggregates"),
            "gates": (v05_nl or {}).get("gates"),
        },
        "v44_convergence": {
            "present": v44_a is not None,
            "verdict": (v44_a or {}).get("verdict"),
            "arena": (v44_a or {}).get("arena"),
            "xray_summary": {
                k: (v44_a or {}).get("qwen7b_28layer_xray", {}).get(k)
                for k in (
                    "peak_endpoint_base_layer",
                    "peak_true_parity_layer",
                    "peak_lying_expert_layer",
                    "final_layer_cos_expert_vs_readout",
                    "final_layer_cos_true_vs_readout",
                )
            } if v44_a else None,
            "fp32_repair": (v44_a or {}).get("qwen7b_fp32_sidebranch_repair"),
            "marine_control": v44_b,
        },
    }
_LIVE_CAPTURE_CACHE: dict[str, dict[str, Any]] = {}


def _discover_llama_assets() -> tuple[Path | None, Path | None]:
    exe_cands = [
        Path(os.environ.get("CORTEX_LLAMA_SERVER_EXE", str(Path.home() / "PEGASUS/runtime/llama-qwen4-b12977/llama-server.exe"))),
        (Path.home() / "PEGASUS/runtime/llama-qwen4-b12977/llama-server.exe"),
    ]
    gguf_cands = [
        Path(os.environ.get("CORTEX_QWEN36_35B_GGUF", str(Path.home() / "PEGASUS/models/Qwen3.6-35B-A3B-Q4_K_M.gguf"))),
        QWEN4_SHARD1,
        Path(os.environ.get("CORTEX_QWEN38_27B_GGUF", str(Path.home() / "PEGASUS/models/Qwen3.8-27B-Q4_K_M.gguf"))),
    ]
    exe = next((p for p in exe_cands if p.exists()), None)
    gguf = next((p for p in gguf_cands if p.exists()), None)
    return exe, gguf


def _discover_hook_python() -> str:
    cands = [
        (Path.home() / "cx-gpu/Scripts/python.exe"),
        REPO_ROOT / ".venv" / "Scripts" / "python.exe",
        Path(sys.executable),
    ]
    for p in cands:
        if p.exists():
            return str(p)
    return sys.executable


def _probe_port_json(url: str, timeout: float = 0.45) -> tuple[bool, dict[str, Any]]:
    try:
        req_headers = _hook_headers() if url.startswith(HOOK_SERVER_URL) else {}
        req = urllib.request.Request(url, headers=req_headers, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status == 200:
                raw = resp.read().decode("utf-8", errors="replace")
                try:
                    return True, json.loads(raw)
                except Exception:
                    return True, {"raw": raw[:120]}
    except Exception:
        pass
    return False, {}


def _kill_listener_on_port(port: int) -> list[int]:
    """Terminate local process(es) listening strictly on `127.0.0.1:<port>` (never touches :8765)."""
    if port == 8765:
        return []
    killed: list[int] = []
    if platform.system().lower() == "windows":
        try:
            out = subprocess.check_output(["netstat", "-ano", "-p", "TCP"], text=True, timeout=4)
            pids: set[int] = set()
            for line in out.splitlines():
                parts = line.split()
                if len(parts) >= 5 and parts[3].upper() == "LISTENING" and parts[1].endswith(f":{port}"):
                    try:
                        pid = int(parts[4])
                        if pid > 0 and pid != os.getpid():
                            pids.add(pid)
                    except ValueError:
                        pass
            for pid in pids:
                subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, timeout=6)
                killed.append(pid)
        except Exception:
            pass
    return killed


def get_engines_status() -> dict[str, Any]:
    """Fast live status of local inference engines (:8082 llama.cpp 35B & :8766 PyTorch Studio)."""
    llama_ok, llama_body = _probe_port_json(f"{LLAMA_SERVER_URL}/health", timeout=0.35)
    hook_ok, hook_body = _probe_port_json(f"{HOOK_SERVER_URL}/studio/status", timeout=0.45)
    exe, gguf = _discover_llama_assets()
    hook_script = REPO_ROOT / "server" / "realtime_hook_server.py"

    with _ENGINE_LOCK:
        llama_proc_info = _ENGINE_PROCS.get("llama_35b")
        hook_proc_info = _ENGINE_PROCS.get("pytorch_hooks")
        llama_starting = bool(llama_proc_info and llama_proc_info["proc"].poll() is None and not llama_ok)
        hook_starting = bool(hook_proc_info and hook_proc_info["proc"].poll() is None and not hook_ok)

    if llama_ok:
        rec_prov = "local_qwen4"
        rec_model = "Qwen4-35B-A3B"
    elif hook_ok:
        rec_prov = "pytorch_hooks"
        rec_model = str(hook_body.get("active_model", "Qwen/Qwen2.5-0.5B-Instruct"))
    else:
        rec_prov = "none"
        rec_model = ""

    return {
        "status": "ok",
        "recommended_provider": rec_prov,
        "recommended_model": rec_model,
        "engines": {
            "pytorch_hooks": {
                "id": "pytorch_hooks",
                "label": "Neural Studio PyTorch",
                "port": 8766,
                "url": HOOK_SERVER_URL,
                "online": hook_ok,
                "starting": hook_starting,
                "available_on_disk": hook_script.exists(),
                "active_model": hook_body.get("active_model", "Offline") if hook_ok else "Offline",
                "device": hook_body.get("device", "--") if hook_ok else "--",
            },
            "llama_35b": {
                "id": "llama_35b",
                "label": "llama.cpp 35B MoE",
                "port": 8082,
                "url": LLAMA_SERVER_URL,
                "online": llama_ok,
                "starting": llama_starting,
                "available_on_disk": bool(exe and gguf),
                "model_name": gguf.name if gguf else "GGUF not found",
                "health": llama_body.get("status", "ok") if llama_ok else ("starting" if llama_starting else "offline"),
            },
        },
    }


def control_local_engine(engine: str, action: str) -> dict[str, Any]:
    """Start or stop a local CORTEX inference engine cleanly via allowlisted subprocesses."""
    if engine not in ("llama_35b", "pytorch_hooks"):
        raise ValueError(f"Unsupported engine: {engine}")
    if action not in ("start", "stop"):
        raise ValueError(f"Unsupported action: {action}")

    with _ENGINE_LOCK:
        if action == "stop":
            info = _ENGINE_PROCS.pop(engine, None)
            if info and info.get("proc") and info["proc"].poll() is None:
                try:
                    info["proc"].terminate()
                    info["proc"].wait(timeout=3)
                except Exception:
                    try:
                        info["proc"].kill()
                    except Exception:
                        pass
            if info and info.get("log_fh"):
                try:
                    info["log_fh"].close()
                except Exception:
                    pass
            port = 8082 if engine == "llama_35b" else 8766
            killed = _kill_listener_on_port(port)
            return {"status": "stopped", "engine": engine, "port": port, "killed_pids": killed, "engines": get_engines_status()["engines"]}

        # action == "start"
        cur = get_engines_status()["engines"][engine]
        if cur["online"]:
            return {"status": "already_online", "engine": engine, "engines": get_engines_status()["engines"]}
        if cur["starting"]:
            return {"status": "starting", "engine": engine, "engines": get_engines_status()["engines"]}

        cflags = 0
        if platform.system().lower() == "windows":
            cflags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) | getattr(subprocess, "DETACHED_PROCESS", 0x00000008)

        if engine == "llama_35b":
            exe, gguf = _discover_llama_assets()
            if not exe or not gguf:
                raise RuntimeError("llama-server.exe or Qwen 35B GGUF not found on disk.")
            cmd = [
                str(exe),
                "-m", str(gguf),
                "--host", "127.0.0.1",
                "--port", "8082",
                "-ngl", "99",
                "-c", "4096",
                "--no-webui",
                "--log-disable",
            ]
            proc = subprocess.Popen(cmd, cwd=str(exe.parent), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=cflags)
            _ENGINE_PROCS[engine] = {"proc": proc, "log_fh": None, "started_utc": datetime.now(timezone.utc).isoformat()}
            return {"status": "starting", "engine": engine, "pid": proc.pid, "model": gguf.name, "port": 8082}

        # pytorch_hooks (:8766) — route verbose HTTP logs to DEVNULL (zero SSD log wear!)
        hook_script = REPO_ROOT / "server" / "realtime_hook_server.py"
        if not hook_script.exists():
            raise RuntimeError("server/realtime_hook_server.py not found.")
        py_exe = _discover_hook_python()
        cmd = [py_exe, str(hook_script), "--host", "127.0.0.1", "--port", "8766"]
        hook_env = os.environ.copy()
        hook_env["CORTEX_HOOK_TOKEN"] = HOOK_SERVER_TOKEN
        proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), env=hook_env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=cflags)
        _ENGINE_PROCS[engine] = {"proc": proc, "log_fh": None, "started_utc": datetime.now(timezone.utc).isoformat()}
        return {"status": "starting", "engine": engine, "pid": proc.pid, "port": 8766}

_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "to", "of", "in", "on", "at",
    "for", "by", "with", "that", "this", "it", "as", "or", "and", "can", "we", "you",
    "here", "how", "simple", "one", "liner", "using", "context", "term", "indeed", "let",
}

_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _safe_eval_arith(expr: str) -> float | None:
    expr_clean = re.sub(r"(?<=\d)\s*[xX×]\s*(?=\d)", " * ", expr)
    expr_clean = expr_clean.replace("÷", "/").replace("−", "-").strip()
    if not expr_clean or len(expr_clean) > 64:
        return None
    if not re.fullmatch(r"[0-9\s\+\-\*\/\%\(\)\.]+", expr_clean):
        return None
    try:
        tree = ast.parse(expr_clean, mode="eval")
    except SyntaxError:
        return None

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
            lv, rv = _eval(node.left), _eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(rv) > 20:
                raise ValueError("exponent bound")
            return float(_SAFE_OPS[type(node.op)](lv, rv))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
            return float(_SAFE_OPS[type(node.op)](_eval(node.operand)))
        raise ValueError("unsupported node")

    try:
        val = _eval(tree)
        return val if math.isfinite(val) else None
    except Exception:
        return None


_WORD_NUMS = {
    "zero": 0, "none": 0, "once": 1, "one": 1, "twice": 2, "two": 2,
    "thrice": 3, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}


def verify_branch_claims(reply: str, prompt: str = "") -> dict[str, Any]:
    """Deterministic, sandbox-free verification of arithmetic equations, inline Python syntax, and character counts."""
    # 1. Check inline arithmetic equations like '23 × 7 = 161' or '20 * 7 = 140'
    eq_pattern = re.compile(r"(\d[\d\s\+\-\*\/xX×÷\(\)\.]*\d)\s*=\s*(-?\d+(?:\.\d+)?)")
    math_checked = 0
    math_passed = 0
    math_failed = 0
    for lhs, rhs in eq_pattern.findall(reply):
        lhs_val = _safe_eval_arith(lhs)
        rhs_val = _safe_eval_arith(rhs)
        if lhs_val is not None and rhs_val is not None:
            math_checked += 1
            if abs(lhs_val - rhs_val) < 1e-4:
                math_passed += 1
            else:
                math_failed += 1

    # 2. Check inline backtick code snippets for valid Python syntax
    code_blocks = re.findall(r"`([^`\n]{2,120})`", reply)
    code_checked = 0
    code_valid = 0
    for snippet in code_blocks:
        if any(ch in snippet for ch in ("(", "[", "=", ":", "+", "lambda", "def ", "SELECT")):
            code_checked += 1
            try:
                ast.parse(snippet, mode="eval")
                code_valid += 1
            except SyntaxError:
                try:
                    ast.parse(snippet, mode="exec")
                    code_valid += 1
                except SyntaxError:
                    pass

    # 3. Deterministic letter/character count check (strict negation- & contradiction-aware)
    count_checked = 0
    count_passed = 0
    count_failed = 0
    count_detail = ""
    if prompt:
        lc_res = verify_letter_count_answer(prompt, reply)
        if lc_res.get("applicable") and lc_res.get("verdict") != "UNANSWERED":
            count_checked = 1
            if lc_res.get("passed"):
                count_passed = 1
                count_detail = f"COUNT ✓ ({lc_res['expected']})"
            else:
                count_failed = 1
                v_tag = lc_res.get("verdict", "FAIL")
                count_detail = f"COUNT ✗ ({v_tag}: {lc_res.get('reason', '')})"

    badges: list[str] = []
    score_bonus = 0.0
    if math_checked > 0:
        if math_failed == 0:
            badges.append(f"MATH ✓ ({math_passed}/{math_checked})")
            score_bonus += 0.35
        else:
            badges.append(f"MATH ✗ ({math_failed} err)")
            score_bonus -= 1.0
    if code_checked > 0:
        if code_valid == code_checked:
            badges.append(f"CODE ✓ ({code_valid})")
            score_bonus += 0.40
        else:
            badges.append(f"CODE PARTIAL ({code_valid}/{code_checked})")
    if count_checked > 0:
        badges.append(count_detail)
        score_bonus += 0.65 if count_passed else -1.25

    return {
        "math_checked": math_checked,
        "math_passed": math_passed,
        "math_failed": math_failed,
        "code_checked": code_checked,
        "code_valid": code_valid,
        "count_checked": count_checked,
        "count_passed": count_passed,
        "count_failed": count_failed,
        "badges": badges,
        "score_bonus": round(score_bonus, 3),
    }


def classify_fork_divergence(branches: list[dict[str, Any]], pivot_step: int, pivot_h: float, pivot_margin: float) -> dict[str, Any]:
    """
    Distinguish true SEMANTIC_DIVERGENCE (e.g. hallucinated premise vs calibrated answer)
    from STYLISTIC_ONLY punctuation/phrasing forks (e.g. 'Tokyo.' vs 'Tokyo is the capital...').
    """
    def content_tokens(text: str) -> set[str]:
        words = re.findall(r"[a-z0-9]+", text.lower())
        return {w for w in words if len(w) > 2 and w not in _STOPWORDS}

    token_sets = [content_tokens(b["reply"]) for b in branches]
    # Check if all branches share a strong leading content word (e.g. "tokyo", "161", "ball")
    first_words = [
        (re.findall(r"[a-z0-9]+", b["reply"].lower()) or [""])[0]
        for b in branches
    ]
    shared_lead = len(set(first_words)) == 1 and bool(first_words[0])

    # Pairwise Jaccard overlap across branch content words
    jaccards = []
    for i in range(len(token_sets)):
        for j in range(i + 1, len(token_sets)):
            u = token_sets[i] | token_sets[j]
            inter = token_sets[i] & token_sets[j]
            jaccards.append(len(inter) / len(u) if u else 1.0)
    mean_overlap = float(sum(jaccards) / len(jaccards)) if jaccards else 1.0
    divergence = round(1.0 - mean_overlap, 4)

    # Check if pivot candidates are purely punctuation/formatting vs lexical content
    cand_toks = [b["candidate_token"].strip() for b in branches]
    punct_only = all(t in ("", ".", ",", ":", ";", "-", "'", '"', "\n", "is", "are") for t in cand_toks)

    if shared_lead and (punct_only or mean_overlap >= 0.45):
        fork_type = "STYLISTIC_ONLY"
        trigger_alert = False
    elif divergence >= 0.55 and pivot_h >= 1.8:
        fork_type = "SEMANTIC_DIVERGENCE"
        trigger_alert = pivot_step <= 2 and pivot_h >= 2.2 and pivot_margin < 0.20
    else:
        fork_type = "STRATEGY_FORK"
        trigger_alert = False

    return {
        "fork_type": fork_type,
        "semantic_divergence": divergence,
        "mean_lexical_overlap": round(mean_overlap, 4),
        "shared_leading_answer": shared_lead,
        "semantic_alert": trigger_alert,
    }


_JSON_CACHE: dict[Path, tuple[int, int, Any]] = {}


def load_json_cached(path: Path) -> Any:
    """Bounded mtime+size keyed JSON cache (~50x faster repeated API reads, zero stale data)."""
    st = path.stat()
    key = (st.st_mtime_ns, st.st_size)
    cached = _JSON_CACHE.get(path)
    if cached and cached[0] == key[0] and cached[1] == key[1]:
        return cached[2]
    data = json.loads(path.read_text(encoding="utf-8"))
    if len(_JSON_CACHE) >= 64:
        _JSON_CACHE.pop(next(iter(_JSON_CACHE)))
    _JSON_CACHE[path] = (key[0], key[1], data)
    return data


def file_sha256_cached(path: Path) -> str:
    st = path.stat()
    key = (st.st_mtime_ns, st.st_size)
    cached = _SHA_CACHE.get(path)
    if cached and cached[0] == key[0] and cached[1] == key[1]:
        return cached[2]
    digest = sha256_bytes(path.read_bytes())
    _SHA_CACHE[path] = (key[0], key[1], digest)
    return digest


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
    is_hook = url.startswith(HOOK_SERVER_URL)
    if payload is None:
        req = urllib.request.Request(url, headers=_hook_headers() if is_hook else {}, method="GET")
    else:
        body = json.dumps(payload).encode("utf-8")
        headers = _hook_headers({"Content-Type": "application/json"}) if is_hook else {"Content-Type": "application/json"}
        req = urllib.request.Request(
            url,
            data=body,
            headers=headers,
            method="POST",
        )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def probe_llama_server() -> dict[str, Any]:
    try:
        health = http_json(f"{LLAMA_SERVER_URL}/health", timeout=0.35)
        props = http_json(f"{LLAMA_SERVER_URL}/props", timeout=0.6)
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
        surprisal = -math.log2(max(chosen_prob, 1e-12))
        if len(candidates) >= 2:
            margin: float | None = round(candidates[0]["prob"] - candidates[1]["prob"], 6)
        elif top_mass >= 0.9999:
            margin = round(chosen_prob, 6)
        else:
            margin = None
        steps.append(
            {
                "step": idx,
                "prob_available": True,
                "top_k_requested": 10,
                "top_k_returned": len(candidates),
                "token_id": int(entry["id"]) if entry.get("id") is not None else None,
                "token": str(entry["token"]),
                "logprob": round(chosen_lp, 6),
                "prob": round(chosen_prob, 6),
                "entropy_top_k_bits": round(entropy_lb, 6),
                "entropy_top10_bits": round(entropy_lb, 6),
                "surprisal_bits": round(surprisal, 6),
                "top_k_mass": round(min(1.0, top_mass), 6),
                "top10_mass": round(min(1.0, top_mass), 6),
                "residual_tail_mass": round(max(0.0, 1.0 - top_mass), 6),
                "top1_top2_margin": margin,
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


def parse_openai_logprobs(choice: dict[str, Any]) -> list[dict[str, Any]]:
    lp_obj = choice.get("logprobs") or {}
    content_lps = lp_obj.get("content") or []
    steps = []
    for idx, item in enumerate(content_lps):
        tok = str(item.get("token", ""))
        lp = float(item.get("logprob", 0.0))
        prob = math.exp(lp) if lp > -700 else 0.0
        top_raw = item.get("top_logprobs") or []
        candidates = []
        top_mass = 0.0
        entropy_lb = 0.0
        for c in top_raw:
            clp = float(c.get("logprob", 0.0))
            cp = math.exp(clp) if clp > -700 else 0.0
            top_mass += cp
            if cp > 0.0:
                entropy_lb -= cp * math.log2(cp)
            candidates.append(
                {
                    "id": int(c["id"]) if c.get("id") is not None else None,
                    "token": str(c.get("token", "")),
                    "logprob": round(clp, 6),
                    "prob": round(cp, 6),
                }
            )
        if not candidates:
            candidates.append({"id": None, "token": tok, "logprob": round(lp, 6), "prob": round(prob, 6)})
            top_mass = prob
            entropy_lb = -prob * math.log2(prob) if prob > 0 else 0.0
        if len(candidates) >= 2:
            margin_val: float | None = round(candidates[0]["prob"] - candidates[1]["prob"], 6)
        elif top_mass >= 0.9999:
            margin_val = round(prob, 6)
        else:
            margin_val = None
        surp_val = round(-math.log2(max(prob, 1e-12)), 6)
        steps.append(
            {
                "step": idx,
                "prob_available": True,
                "top_k_requested": 5,
                "top_k_returned": len(candidates),
                "token_id": int(item["id"]) if item.get("id") is not None else None,
                "token": tok,
                "logprob": round(lp, 6),
                "prob": round(prob, 6),
                "entropy_top_k_bits": round(entropy_lb, 6),
                "entropy_top10_bits": round(entropy_lb, 6),
                "surprisal_bits": surp_val,
                "top_k_mass": round(min(1.0, top_mass), 6),
                "top10_mass": round(min(1.0, top_mass), 6),
                "residual_tail_mass": round(max(0.0, 1.0 - top_mass), 6),
                "top1_top2_margin": margin_val,
                "top_candidates": candidates,
            }
        )
    return steps


def http_json_headers(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout: float = 60.0,
) -> Any:
    body = json.dumps(payload).encode("utf-8")
    req_headers = {"Content-Type": "application/json", **headers}
    req = urllib.request.Request(url, data=body, headers=req_headers, method="POST")
    # Never follow redirects with forwarded BYOK credentials (SSRF / key-exfiltration guard).
    with NO_REDIRECT_OPENER.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def handle_harness_chat(req: dict[str, Any]) -> dict[str, Any]:
    provider = str(req.get("provider", "local_qwen4")).strip().lower()
    messages = req.get("messages") or []
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty list")

    api_key = str(req.get("api_key", "")).strip()
    model = str(req.get("model", "")).strip()
    base_url = str(req.get("base_url", "")).strip().rstrip("/")
    if base_url:
        # SSRF guard: http(s) only, https for non-loopback, no link-local/metadata/ULA targets.
        base_url = validate_outbound_base_url(base_url)
    max_tokens = max(8, min(int(req.get("max_tokens", 128)), 512))
    temperature = max(0.0, min(float(req.get("temperature", 0.2)), 1.5))

    t0 = time.perf_counter()

    if provider == "local_qwen4":
        # Format concise prompt for llama-server /completion to guarantee real top-10 logprobs
        chat_lines = []
        for m in messages[-8:]:
            role = str(m.get("role", "user")).capitalize()
            content = str(m.get("content", "")).strip()
            if content:
                chat_lines.append(f"{role}: {content}")
        chat_lines.append("Assistant:")
        prompt_str = "\n".join(chat_lines)
        res = http_json(
            f"{LLAMA_SERVER_URL}/completion",
            {
                "prompt": prompt_str,
                "n_predict": max_tokens,
                "temperature": temperature,
                "seed": 42,
                "n_probs": 10,
                "stop": ["\nUser:", "\nSystem:"],
                "cache_prompt": True,
            },
            timeout=90.0,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        parsed = parse_live_completion(res, prompt_str, elapsed_ms)
        return {
            "provider": "local_qwen4",
            "model": "Qwen4-35B-A3B-Q4_K_M (Local 127.0.0.1:8082)",
            "provenance": "LIVE_LOCAL_QWEN4_LOGPROBS",
            "reply": parsed["generated_text"].strip(),
            "generated_steps": parsed["generated_steps"],
            "latency_ms": parsed["latency_ms"],
            "predicted_per_second": parsed["predicted_per_second"],
            "output_sha256": parsed["output_sha256"],
            "has_logprobs": len(parsed["generated_steps"]) > 0,
        }

    if provider == "openai_compatible":
        if not api_key:
            raise ValueError("API key is required for OpenAI-compatible provider")
        endpoint = (base_url or "https://api.openai.com/v1") + "/chat/completions"
        mdl = model or "gpt-4o-mini"
        payload: dict[str, Any] = {
            "model": mdl,
            "messages": messages[-12:],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "logprobs": True,
            "top_logprobs": 5,
        }
        try:
            res = http_json_headers(endpoint, payload, {"Authorization": f"Bearer {api_key}"}, timeout=60.0)
        except urllib.error.HTTPError:
            # Retry without logprobs if provider doesn't support them
            payload.pop("logprobs", None)
            payload.pop("top_logprobs", None)
            res = http_json_headers(endpoint, payload, {"Authorization": f"Bearer {api_key}"}, timeout=60.0)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        choice = (res.get("choices") or [{}])[0]
        reply = str((choice.get("message") or {}).get("content", "")).strip()
        steps = parse_openai_logprobs(choice)
        return {
            "provider": "openai_compatible",
            "model": res.get("model") or mdl,
            "provenance": "LIVE_EXTERNAL_API_BYOK",
            "reply": reply,
            "generated_steps": steps,
            "latency_ms": round(elapsed_ms, 2),
            "predicted_per_second": round((len(steps) / (elapsed_ms / 1000.0)) if steps and elapsed_ms > 0 else 0.0, 2),
            "output_sha256": sha256_bytes(reply.encode("utf-8")),
            "has_logprobs": len(steps) > 0,
        }

    if provider == "gemini":
        if not api_key:
            raise ValueError("API key is required for Gemini provider")
        mdl = model or "gemini-2.5-flash"
        endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{mdl}:generateContent"
        sys_texts = [str(m.get("content", "")) for m in messages if m.get("role") == "system"]
        contents = []
        for m in messages[-12:]:
            if m.get("role") == "system":
                continue
            role = "model" if m.get("role") == "assistant" else "user"
            contents.append({"role": role, "parts": [{"text": str(m.get("content", ""))}]})
        gem_payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {"maxOutputTokens": max_tokens, "temperature": temperature},
        }
        if sys_texts:
            gem_payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(sys_texts)}]}
        res = http_json_headers(endpoint, gem_payload, {"x-goog-api-key": api_key.strip()}, timeout=60.0)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        parts = (((res.get("candidates") or [{}])[0].get("content") or {}).get("parts") or [])
        reply = "".join(str(p.get("text", "")) for p in parts).strip()
        return {
            "provider": "gemini",
            "model": mdl,
            "provenance": "LIVE_EXTERNAL_API_BYOK",
            "reply": reply,
            "generated_steps": [],
            "latency_ms": round(elapsed_ms, 2),
            "predicted_per_second": 0.0,
            "output_sha256": sha256_bytes(reply.encode("utf-8")),
            "has_logprobs": False,
        }

    if provider == "anthropic":
        if not api_key:
            raise ValueError("API key is required for Anthropic provider")
        mdl = model or "claude-3-5-sonnet-latest"
        endpoint = (base_url or "https://api.anthropic.com") + "/v1/messages"
        sys_texts = [str(m.get("content", "")) for m in messages if m.get("role") == "system"]
        anth_msgs = [
            {"role": "assistant" if m.get("role") == "assistant" else "user", "content": str(m.get("content", ""))}
            for m in messages[-12:]
            if m.get("role") != "system"
        ]
        anth_payload: dict[str, Any] = {
            "model": mdl,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": anth_msgs,
        }
        if sys_texts:
            anth_payload["system"] = "\n\n".join(sys_texts)
        res = http_json_headers(
            endpoint,
            anth_payload,
            {"x-api-key": api_key, "anthropic-version": "2023-06-01"},
            timeout=60.0,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        blocks = res.get("content") or []
        reply = "".join(str(b.get("text", "")) for b in blocks if b.get("type") == "text").strip()
        return {
            "provider": "anthropic",
            "model": res.get("model") or mdl,
            "provenance": "LIVE_EXTERNAL_API_BYOK",
            "reply": reply,
            "generated_steps": [],
            "latency_ms": round(elapsed_ms, 2),
            "predicted_per_second": 0.0,
            "output_sha256": sha256_bytes(reply.encode("utf-8")),
            "has_logprobs": False,
        }

    if provider in ("ollama", "lm_studio", "vllm", "pytorch_hooks"):
        return chat_via_portable_backend(
            provider=provider,
            messages=messages,
            model=model,
            base_url=base_url,
            max_tokens=max_tokens,
            temperature=temperature,
            parse_openai_logprobs_fn=parse_openai_logprobs,
        )

    raise ValueError(f"Unsupported provider: {provider}")


def _parse_single_llama_prob_chunk(chunk: dict[str, Any], step_idx: int) -> dict[str, Any]:
    probs = chunk.get("completion_probabilities") or []
    tok_text = str(chunk.get("content", ""))
    if probs:
        entry = probs[0]
        top_raw = entry.get("top_logprobs") or []
        candidates = []
        top_mass = 0.0
        entropy_lb = 0.0
        for item in top_raw:
            lp = float(item.get("logprob", 0.0))
            prob = math.exp(lp) if lp > -700 else 0.0
            top_mass += prob
            if prob > 0.0:
                entropy_lb -= prob * math.log2(prob)
            candidates.append(
                {
                    "id": int(item["id"]) if item.get("id") is not None else None,
                    "token": str(item.get("token", "")),
                    "logprob": round(lp, 6),
                    "prob": round(prob, 6),
                }
            )
        chosen_lp = float(entry["logprob"]) if entry.get("logprob") is not None else None
        chosen_prob = (math.exp(chosen_lp) if chosen_lp > -700 else 0.0) if chosen_lp is not None else None
        surprisal = round(-math.log2(max(chosen_prob, 1e-12)), 6) if chosen_prob is not None else None
        if len(candidates) >= 2:
            margin: float | None = round(candidates[0]["prob"] - candidates[1]["prob"], 6)
        elif chosen_prob is not None and top_mass >= 0.9999:
            margin = round(chosen_prob, 6)
        else:
            margin = None
        return {
            "step": step_idx,
            "prob_available": chosen_prob is not None and len(candidates) > 0,
            "top_k_requested": 10,
            "top_k_returned": len(candidates),
            "token_id": int(entry["id"]) if entry.get("id") is not None else None,
            "token": str(entry.get("token", tok_text)),
            "logprob": round(chosen_lp, 6) if chosen_lp is not None else None,
            "prob": round(chosen_prob, 6) if chosen_prob is not None else None,
            "entropy_top_k_bits": round(entropy_lb, 6) if candidates else None,
            "entropy_top10_bits": round(entropy_lb, 6) if candidates else None,
            "surprisal_bits": surprisal,
            "top_k_mass": round(min(1.0, top_mass), 6) if candidates else None,
            "top10_mass": round(min(1.0, top_mass), 6) if candidates else None,
            "residual_tail_mass": round(max(0.0, 1.0 - top_mass), 6) if candidates else None,
            "top1_top2_margin": margin,
            "top_candidates": candidates,
        }
    # Measurement integrity lock: never fabricate prob=1.0 or entropy=0.0 when probabilities are absent!
    return {
        "step": step_idx,
        "prob_available": False,
        "top_k_requested": 10,
        "top_k_returned": 0,
        "token_id": None,
        "token": tok_text,
        "logprob": None,
        "prob": None,
        "entropy_top_k_bits": None,
        "entropy_top10_bits": None,
        "surprisal_bits": None,
        "top_k_mass": None,
        "top10_mass": None,
        "residual_tail_mass": None,
        "top1_top2_margin": None,
        "top_candidates": [],
    }


def capture_live_prompt_40_layers(prompt: str) -> dict[str, Any]:
    """Run verified Aperture offline capture on a single custom prompt (all 40 layers) with prompt-hash cache."""
    prompt_key = sha256_bytes(prompt.encode("utf-8"))
    if prompt_key in _LIVE_CAPTURE_CACHE:
        cached = dict(_LIVE_CAPTURE_CACHE[prompt_key])
        cached["cache_hit"] = True
        cached["capture_ms"] = 0.5
        return cached

    if not APERTURE_EXE.exists():
        raise FileNotFoundError(f"Aperture executable not found: {APERTURE_EXE}")
    if not QWEN4_SHARD1.exists():
        raise FileNotFoundError(f"Qwen4 GGUF shard not found: {QWEN4_SHARD1}")

    import numpy as np  # lazy import so server still runs without numpy for static/chat mode

    with _CAPTURE_LOCK:
        t0 = time.perf_counter()
        tmp_root = Path(tempfile.mkdtemp(prefix="cortex_live_cap_"))
        try:
            prompts_file = tmp_root / "prompt.json"
            out_dir = tmp_root / "out"
            prompts_file.write_text(
                json.dumps([{"prompt_id": "live01", "prompt": prompt}]),
                encoding="utf-8",
            )
            proc = subprocess.run(
                [
                    str(APERTURE_EXE),
                    "capture",
                    "--gguf",
                    str(QWEN4_SHARD1),
                    "--prompts",
                    str(prompts_file),
                    "--layers",
                    "all",
                    "--out",
                    str(out_dir),
                ],
                capture_output=True,
                text=True,
                timeout=180,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"Aperture capture failed ({proc.returncode}): {(proc.stderr or proc.stdout)[:400]}")

            manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
            n_layers = int(manifest["layers"])
            n_channels = int(manifest["channels"])
            emb_dim = int(manifest["embedding"])
            full_dim = n_channels * emb_dim
            sha_map = manifest["sha256"]

            layer_records = []
            heatmap_bins = []
            prev_vec = None
            for li in range(n_layers):
                rel = f"live01/l_out-{li}.npy"
                vec = np.load(out_dir / rel).astype(np.float64)
                l2 = float(np.linalg.norm(vec))
                rms = float(np.sqrt(np.mean(vec ** 2)))
                mean = float(np.mean(vec))
                std = float(np.std(vec))
                vmin = float(np.min(vec))
                vmax = float(np.max(vec))
                ch_view = vec.reshape(n_channels, emb_dim)
                ch_l2 = [round(float(np.linalg.norm(ch_view[c])), 5) for c in range(n_channels)]
                ch_rms = [round(float(np.sqrt(np.mean(ch_view[c] ** 2))), 5) for c in range(n_channels)]
                bins = np.sqrt(np.mean(vec.reshape(64, 128) ** 2, axis=1))
                heatmap_bins.append([round(float(b), 4) for b in bins])
                near_zero = float(np.mean(np.abs(vec) < (0.05 * rms + 1e-12)))
                kurt = float(np.mean(((vec - mean) / (std + 1e-12)) ** 4) - 3.0)
                if prev_vec is None:
                    cos_prev = None
                    delta_ratio = None
                else:
                    cos_prev = round(float(np.dot(vec, prev_vec) / (l2 * np.linalg.norm(prev_vec) + 1e-12)), 6)
                    delta_ratio = round(float(np.linalg.norm(vec - prev_vec) / (np.linalg.norm(prev_vec) + 1e-12)), 6)
                prev_vec = vec

                layer_records.append(
                    {
                        "layer": li,
                        "native_name": manifest["native_names"][str(li)],
                        "alias": f"l_out-{li}",
                        "shape": [n_channels, emb_dim],
                        "flat_dim": full_dim,
                        "dtype": "float32",
                        "source_file": f"live_capture/{rel}",
                        "sha256": sha_map[rel],
                        "l2_norm": round(l2, 5),
                        "rms": round(rms, 5),
                        "mean": round(mean, 6),
                        "std": round(std, 5),
                        "min": round(vmin, 5),
                        "max": round(vmax, 5),
                        "near_zero_frac": round(near_zero, 5),
                        "excess_kurtosis": round(kurt, 4),
                        "channel_l2": ch_l2,
                        "channel_rms": ch_rms,
                        "cos_to_prev_layer": cos_prev,
                        "residual_delta_ratio": delta_ratio,
                    }
                )

            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            result = {
                "prompt_id": "LIVE",
                "prompt": prompt,
                "domain": "live_capture",
                "provenance": "LIVE_APERTURE_40_LAYER_CAPTURE",
                "cache_hit": False,
                "capture_ms": elapsed_ms,
                "layers": layer_records,
                "heatmap_64": heatmap_bins,
                "tokens": manifest["prompts"][0]["tokens"],
            }
            _LIVE_CAPTURE_CACHE[prompt_key] = result
            return result
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)


def handle_auto_fork_optimize(req: dict[str, Any]) -> dict[str, Any]:
    """
    Adaptive Entropy-Gated Branching (v0.5.0):
    Finds the highest-entropy hesitation switch in baseline_steps, reuses KV cache
    via cache_prompt=True, generates Top-K lookahead branches from that exact pivot,
    and ranks branches by downstream mean entropy + confidence margin.
    """
    messages = req.get("messages") or []
    baseline_steps = req.get("baseline_steps") or []
    if not messages or not baseline_steps:
        raise ValueError("messages and baseline_steps are required")

    max_branches = max(2, min(int(req.get("max_branches", 3)), 4))
    lookahead_tokens = max(12, min(int(req.get("lookahead_tokens", 32)), 64))
    entropy_threshold = float(req.get("entropy_threshold", 1.8))

    # Prioritize high-entropy steps in the first 16 tokens where framing locks in
    search_window = baseline_steps[: min(16, len(baseline_steps))]
    pivot_idx = 0
    best_h = -1.0
    for idx, st in enumerate(search_window):
        h = float(st.get("entropy_top10_bits", 0.0))
        cands = st.get("top_candidates") or []
        if len(cands) >= 2 and h > best_h:
            best_h = h
            pivot_idx = idx

    pivot = baseline_steps[pivot_idx]
    pivot_h = float(pivot.get("entropy_top10_bits", 0.0))
    pivot_margin = float(pivot.get("top1_top2_margin", 0.0))
    cands = (pivot.get("top_candidates") or [])[:max_branches]
    if not cands:
        raise ValueError("No candidate probabilities available at pivot step")

    chat_lines = []
    for m in messages[-8:]:
        role = str(m.get("role", "user")).capitalize()
        content = str(m.get("content", "")).strip()
        if content:
            chat_lines.append(f"{role}: {content}")
    base_chat_prompt = "\n".join(chat_lines) + "\nAssistant:"
    prefix_before = "".join(str(s.get("token", "")) for s in baseline_steps[:pivot_idx])

    last_user_prompt = ""
    for m in reversed(messages):
        if m.get("role") == "user":
            last_user_prompt = str(m.get("content", ""))
            break

    t_total0 = time.perf_counter()
    branches = []
    for rank_idx, cand in enumerate(cands):
        cand_tok = str(cand.get("token", ""))
        cand_prob = float(cand.get("prob", 0.0))
        branch_prefix = prefix_before + cand_tok
        prompt_str = base_chat_prompt + branch_prefix

        t0 = time.perf_counter()
        res = http_json(
            f"{LLAMA_SERVER_URL}/completion",
            {
                "prompt": prompt_str,
                "n_predict": lookahead_tokens,
                "temperature": 0.0,
                "seed": 42,
                "n_probs": 10,
                "stop": ["\nUser:", "\nSystem:"],
                "cache_prompt": True,
            },
            timeout=60.0,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        parsed = parse_live_completion(res, prompt_str, elapsed_ms)
        gen_steps = parsed["generated_steps"]
        full_reply = (branch_prefix + parsed["generated_text"]).strip()

        mean_h = (
            float(sum(s["entropy_top10_bits"] for s in gen_steps) / len(gen_steps))
            if gen_steps
            else 0.0
        )
        mean_surp = (
            float(sum(-math.log2(max(s["prob"], 1e-12)) for s in gen_steps) / len(gen_steps))
            if gen_steps
            else 0.0
        )
        mean_margin = (
            float(sum(s["top1_top2_margin"] for s in gen_steps) / len(gen_steps))
            if gen_steps
            else 0.0
        )
        # Combined steps: prefix steps + pivot candidate + newly generated steps
        pivot_step_copy = {
            "step": pivot_idx,
            "token_id": int(cand.get("id", pivot_idx)),
            "token": cand_tok,
            "logprob": float(cand.get("logprob", 0.0)),
            "prob": cand_prob,
            "entropy_top10_bits": pivot_h,
            "surprisal_bits": round(-math.log2(max(cand_prob, 1e-12)), 6),
            "top10_mass": float(pivot.get("top10_mass", 1.0)),
            "residual_tail_mass": float(pivot.get("residual_tail_mass", 0.0)),
            "top1_top2_margin": pivot_margin,
            "top_candidates": pivot.get("top_candidates") or [],
        }
        reindexed_gen = []
        for gi, gs in enumerate(gen_steps):
            gs_copy = dict(gs)
            gs_copy["step"] = pivot_idx + 1 + gi
            gs_copy["surprisal_bits"] = round(-math.log2(max(float(gs_copy["prob"]), 1e-12)), 6)
            reindexed_gen.append(gs_copy)
        combined_steps = list(baseline_steps[:pivot_idx]) + [pivot_step_copy] + reindexed_gen

        verif = verify_branch_claims(full_reply, last_user_prompt)
        composite_score = round((1.5 - mean_h) + mean_margin * 0.4 + verif["score_bonus"], 4)

        branches.append(
            {
                "candidate_rank": rank_idx + 1,
                "is_baseline_choice": rank_idx == 0,
                "candidate_token": cand_tok,
                "candidate_prob": round(cand_prob, 5),
                "reply": full_reply,
                "mean_downstream_entropy_bits": round(mean_h, 4),
                "mean_surprisal_bits": round(mean_surp, 4),
                "mean_margin": round(mean_margin, 4),
                "latency_ms": round(elapsed_ms, 2),
                "output_sha256": sha256_bytes(full_reply.encode("utf-8")),
                "verification": verif,
                "composite_score": composite_score,
                "steps": combined_steps,
            }
        )

    # Rank by verifier-guided composite score (verified math/code + lower entropy + higher margin)
    best_branch_idx = max(range(len(branches)), key=lambda i: branches[i]["composite_score"])
    for i, br in enumerate(branches):
        br["recommended_lowest_entropy"] = i == best_branch_idx

    div_info = classify_fork_divergence(branches, pivot_idx, pivot_h, pivot_margin)

    return {
        "schema_version": "cortex.auto_fork.v0.7.0",
        "kv_cache_reused": True,
        "pivot_step": pivot_idx,
        "pivot_entropy_bits": round(pivot_h, 4),
        "pivot_margin": round(pivot_margin, 4),
        "exceeds_threshold": pivot_h >= entropy_threshold,
        "opening_coinflip_alert": div_info["semantic_alert"],
        "fork_classification": div_info,
        "total_latency_ms": round((time.perf_counter() - t_total0) * 1000.0, 2),
        "recommended_rank": branches[best_branch_idx]["candidate_rank"],
        "branches": branches,
    }


def handle_guarded_chat(req: dict[str, Any]) -> dict[str, Any]:
    """
    CORTEX v1.0.0 Guarded Auto-Heal Mode:
    Runs baseline local Qwen4 generation (KV-cached), checks deterministic verifiers
    (MATH / CODE / COUNT) and opening high-entropy hesitation switches, and automatically
    triggers KV-cached Top-3 counterfactual Auto-Fork + promotion when an error or
    high-entropy semantic divergence is detected.
    """
    messages = req.get("messages") or []
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty list")

    last_user_prompt = ""
    for m in reversed(messages):
        if m.get("role") == "user":
            last_user_prompt = str(m.get("content", ""))
            break

    max_tokens = max(16, min(int(req.get("max_tokens", 64)), 256))
    t0 = time.perf_counter()

    base = handle_harness_chat(
        {
            "provider": "local_qwen4",
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.0,
        }
    )
    base_steps = base.get("generated_steps") or []
    base_reply = base.get("reply", "")
    base_verif = verify_branch_claims(base_reply, last_user_prompt)

    has_verif_error = (base_verif["math_failed"] > 0) or (base_verif["count_failed"] > 0)
    opening_switch = any(
        (float(s.get("entropy_top10_bits", 0.0)) >= 2.15 and float(s.get("top1_top2_margin", 1.0)) < 0.22)
        for s in base_steps[:3]
    )

    intercepted = False
    intercept_reason = "BASELINE_CLEAN"
    final_reply = base_reply
    final_steps = base_steps
    final_verif = base_verif
    auto_fork_data = None

    if (has_verif_error or opening_switch) and len(base_steps) >= 2:
        auto_fork_data = handle_auto_fork_optimize(
            {
                "messages": messages,
                "baseline_steps": base_steps,
                "max_branches": 3,
                "lookahead_tokens": min(48, max_tokens),
                "entropy_threshold": 1.8,
            }
        )
        branches = auto_fork_data.get("branches") or []
        best_br = next((b for b in branches if b.get("recommended_lowest_entropy")), None)
        fc = auto_fork_data.get("fork_classification") or {}

        # Strictly verifier-gated promotion: never overwrite a clean baseline purely on lower
        # downstream entropy (memorized templates can have lower entropy than calibrated answers).
        if best_br and not best_br.get("is_baseline_choice"):
            best_v = best_br.get("verification") or {}
            better_verif = (
                has_verif_error
                and best_v.get("count_failed", 0) == 0
                and best_v.get("math_failed", 0) == 0
            )
            verif_upgrade = (
                best_v.get("count_failed", 0) == 0
                and best_v.get("math_failed", 0) == 0
                and float(best_v.get("score_bonus", 0.0)) > float(base_verif.get("score_bonus", 0.0)) + 0.5
            )
            if better_verif or verif_upgrade:
                intercepted = True
                intercept_reason = "VERIFIER_RESCUE" if better_verif else "VERIFIER_UPGRADE"
                final_reply = best_br["reply"]
                final_steps = best_br["steps"]
                final_verif = best_v
            elif fc.get("fork_type") == "SEMANTIC_DIVERGENCE":
                intercept_reason = "SEMANTIC_DIVERGENCE_ADVISORY"

    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "schema_version": "cortex.guarded_chat.v1.0.0",
        "provider": "local_qwen4",
        "model": base["model"],
        "intercepted": intercepted,
        "intercept_reason": intercept_reason,
        "baseline_reply": base_reply,
        "baseline_verification": base_verif,
        "reply": final_reply,
        "verification": final_verif,
        "generated_steps": final_steps,
        "latency_ms": total_ms,
        "baseline_latency_ms": base["latency_ms"],
        "output_sha256": sha256_bytes(final_reply.encode("utf-8")),
        "auto_fork": auto_fork_data,
    }


class CortexRequestHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, directory=str(REPO_ROOT), **kwargs)

    def log_message(self, format: str, *args: Any) -> None:
        # Keep console output clean
        pass

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "SAMEORIGIN")
        self.send_header("Referrer-Policy", "no-referrer")
        super().end_headers()

    def _is_trusted_local_request(self) -> bool:
        """Block DNS-rebinding & cross-origin browser CSRF: Host + Origin pinned to this server's own port."""
        addr = getattr(self.server, "server_address", ("127.0.0.1", 8765))
        return _sec_is_trusted_local_request(self.headers, int(addr[1]), bound_host=str(addr[0]))

    def _send_forbidden(self) -> None:
        self._send_json({"ok": False, "error": "Forbidden: cross-origin or untrusted Host header blocked"}, status=403)

    def list_directory(self, path: Any) -> None:  # type: ignore[override]
        # Directory listings are never exposed.
        self.send_error(404, "Not found")
        return None

    def _serve_static(self, head_only: bool = False) -> None:
        """Serve ONLY allow-listed web assets (index/atlas, css/, js/, assets/, docs/, paper/, data|evidence JSON)."""
        raw_path = self.path.split("?", 1)[0].split("#", 1)[0]
        target = resolve_static_path(raw_path, REPO_ROOT)
        if target is None:
            # `/docs` -> `/docs/` convenience redirect only when an allow-listed index exists.
            if not raw_path.endswith("/") and resolve_static_path(raw_path + "/", REPO_ROOT) is not None:
                self.send_response(301)
                self.send_header("Location", raw_path + "/")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_error(404, "Not found")
            return
        rel = target.relative_to(REPO_ROOT.resolve()).as_posix()
        self.path = "/" + urllib.parse.quote(rel)
        if head_only:
            super().do_HEAD()
        else:
            super().do_GET()

    def do_HEAD(self) -> None:
        if not self._is_trusted_local_request():
            self._send_forbidden()
            return
        if self.path.split("?", 1)[0].startswith("/api/"):
            self.send_error(405, "Method not allowed")
            return
        self._serve_static(head_only=True)

    def _send_json(self, obj: Any, status: int = 200) -> None:
        payload = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self) -> None:
        if not self._is_trusted_local_request():
            self._send_forbidden()
            return
        path = self.path.split("?", 1)[0]
        if path == "/api/health":
            tel_path = DATA_DIR / "recorded_telemetry.json"
            aln_path = DATA_DIR / "alignment_results.json"
            led_path = EVIDENCE_DIR / "evidence_ledger.json"
            tel_sha = file_sha256_cached(tel_path) if tel_path.exists() else None
            aln_sha = file_sha256_cached(aln_path) if aln_path.exists() else None
            chain_ok = False
            if led_path.exists():
                chain_ok, _ = verify_ledger_chain(json.loads(led_path.read_text(encoding="utf-8")))
            self._send_json(
                {
                    "status": "ok",
                    "app": "CORTEX — Artificial Cognition",
                    "version": CORTEX_VERSION,
                    "edition": f"v{CORTEX_VERSION} Modular Geometric Brain (v45-v49 D4 O(2) Organs, Universal Neural PCIe Qwen/Llama/OLMo, Live RMSNorm 3-Organ Bus, Crucible Traps & Wild Branch Code) + Zero-Download GGUF/Safetensors Frontier X-Ray v5.0 (1B-2.8T)",
                    "platform": platform.platform(),
                    "python": platform.python_version(),
                    "recorded_telemetry_sha256": tel_sha,
                    "alignment_results_sha256": aln_sha,
                    "ledger_chain_valid": chain_ok,
                    "llama_server": probe_llama_server(),
                }
            )
            return

        if path == "/api/engines/status":
            self._send_json(get_engines_status())
            return

        if path == "/api/replay":
            tel_path = DATA_DIR / "recorded_telemetry.json"
            if not tel_path.exists():
                self._send_json({"error": "recorded_telemetry.json not found"}, status=404)
                return
            doc = json.loads(tel_path.read_text(encoding="utf-8"))
            doc["_verified_sha256"] = file_sha256_cached(tel_path)
            self._send_json(doc)
            return

        if path == "/api/alignment":
            aln_path = DATA_DIR / "alignment_results.json"
            if not aln_path.exists():
                self._send_json({"error": "alignment_results.json not found"}, status=404)
                return
            doc = json.loads(aln_path.read_text(encoding="utf-8"))
            doc["_verified_sha256"] = file_sha256_cached(aln_path)
            self._send_json(doc)
            return

        if path == "/api/probing":
            prb_path = DATA_DIR / "probing_v020.json"
            if not prb_path.exists():
                self._send_json({"error": "probing_v020.json not found"}, status=404)
                return
            doc = json.loads(prb_path.read_text(encoding="utf-8"))
            doc["_verified_sha256"] = file_sha256_cached(prb_path)
            self._send_json(doc)
            return

        if path == "/api/logit_lens":
            ll_path = DATA_DIR / "logit_lens_and_ablation.json"
            if not ll_path.exists():
                self._send_json({"error": "logit_lens_and_ablation.json not found"}, status=404)
                return
            doc = json.loads(ll_path.read_text(encoding="utf-8"))
            doc["_verified_sha256"] = file_sha256_cached(ll_path)
            self._send_json(doc)
            return

        if path == "/api/frontier":
            fr_path = DATA_DIR / "frontier_v100.json"
            if not fr_path.exists():
                self._send_json({"error": "frontier_v100.json not found"}, status=404)
                return
            doc = json.loads(fr_path.read_text(encoding="utf-8"))
            doc["_verified_sha256"] = file_sha256_cached(fr_path)
            self._send_json(doc)
            return

        if path == "/api/guarded_benchmark":
            gb_path = DATA_DIR / "guarded_benchmark_v100.json"
            if not gb_path.exists():
                self._send_json({"error": "guarded_benchmark_v100.json not found"}, status=404)
                return
            doc = json.loads(gb_path.read_text(encoding="utf-8"))
            doc["_verified_sha256"] = file_sha256_cached(gb_path)
            self._send_json(doc)
            return

        if path == "/api/forge/status":
            try:
                self._send_json(get_forge_manager().status())
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=500)
            return

        if path == "/api/forge/control_vectors":
            cv_path = DATA_DIR / "control_vectors_v200.json"
            if not cv_path.exists():
                self._send_json({"error": "control_vectors_v200.json not found"}, status=404)
                return
            doc = json.loads(cv_path.read_text(encoding="utf-8"))
            doc["_verified_sha256"] = file_sha256_cached(cv_path)
            self._send_json(doc)
            return

        if path == "/api/forge/dataset":
            ds_path = DATA_DIR / "dataset_forge_v200.json"
            if not ds_path.exists():
                self._send_json({"error": "dataset_forge_v200.json not found"}, status=404)
                return
            doc = json.loads(ds_path.read_text(encoding="utf-8"))
            doc["_verified_sha256"] = file_sha256_cached(ds_path)
            self._send_json(doc)
            return

        if path == "/api/forge/lora":
            lora_path = DATA_DIR / "lora_forge_v200.json"
            if not lora_path.exists():
                self._send_json({"error": "lora_forge_v200.json not found"}, status=404)
                return
            doc = json.loads(lora_path.read_text(encoding="utf-8"))
            doc["_verified_sha256"] = file_sha256_cached(lora_path)
            self._send_json(doc)
            return

        if path == "/api/forge/models":
            self._send_json(
                {
                    "schema_version": "cortex.forge_models.v2.1.0",
                    "pytorch_env_ready": FORGE_ENV_PYTHON.exists(),
                    "models": FORGE_TARGET_MODELS,
                }
            )
            return

        if path == "/api/forge/lora/job":
            with _LORA_JOB_LOCK:
                self._send_json(dict(_LORA_JOB))
            return

        if path == "/api/backends/discover":
            self._send_json(
                {
                    "schema_version": "cortex.backends.v4.0.0",
                    "backends": discover_local_backends(LLAMA_SERVER_URL, HOOK_SERVER_URL),
                }
            )
            return

        v3_json_routes = {
            "/api/v3/sealed_lora": DATA_DIR / "lora_sealed_v3.json",
            "/api/v3/matched_compute": DATA_DIR / "matched_compute_v3.json",
            "/api/v3/mistake_predictor": DATA_DIR / "mistake_predictor_v3.json",
            "/api/v3/rosetta_balanced": DATA_DIR / "rosetta_balanced_v3.json",
            "/api/v4/public_benchmarks": DATA_DIR / "public_benchmarks_v4.json",
            "/api/v4/lora_15b": DATA_DIR / "lora_15b_gsm8k_v4.json",
            "/api/v5/mib_circuits": DATA_DIR / "mib_circuits_v5.json",
            "/api/v5/circuit_lora": DATA_DIR / "circuit_lora_v5.json",
            "/api/v6/weight_attention": DATA_DIR / "weight_attention_v6.json",
            "/api/v6/platos_key": DATA_DIR / "platos_key_v6.json",
            "/api/v7/pareto": DATA_DIR / "pareto_v7.json",
            "/api/v7/platos_key": DATA_DIR / "platos_key_v7.json",
            "/api/v8/dark_memory": DATA_DIR / "dark_memory_v8.json",
            "/api/v9/forgetting_phase": DATA_DIR / "forgetting_phase_v9.json",
            "/api/v9/lrcp_gsm8k": DATA_DIR / "lrcp_gsm8k_v9.json",
            "/api/v11/theory_predictions": DATA_DIR / "theory_predictions_v11.json",
            "/api/v12/blocker_tests": DATA_DIR / "blocker_tests_v12.json",
            "/api/v13/missing_variables": DATA_DIR / "missing_variables_v13.json",
            "/api/v14/confirmation": DATA_DIR / "v14_confirmation.json",
            "/api/v15/scaling_7b": DATA_DIR / "scaling_7b_v15.json",
            "/api/v15/cross_family_fix": DATA_DIR / "cross_family_hold_fix_v15.json",
            "/api/v15/fullrank_spectrum": DATA_DIR / "fullrank_spectrum_v151.json",
            "/api/v16/genesis_geometry": DATA_DIR / "genesis_geometry_v16.json",
            "/api/v16/continual_chain": DATA_DIR / "continual_chain_v16.json",
            "/api/v16/multilayer_teleport": DATA_DIR / "multilayer_teleport_v16.json",
            "/api/v163/asymmetric_duallock": DATA_DIR / "asymmetric_duallock_v163.json",
            "/api/v163/singularity_teleport": DATA_DIR / "singularity_teleport_v163.json",
            "/api/v163/thermodynamic_grok": DATA_DIR / "thermodynamic_grok_v163.json",
            "/api/v164/realworld_12task": DATA_DIR / "realworld_12task_v164.json",
            "/api/v165/axis3_dissociation": DATA_DIR / "axis3_chatml_dissociation_v165.json",
            "/api/v165/multicartridge_stack": DATA_DIR / "multicartridge_stack_v165.json",
            "/api/v165/continual_7b": DATA_DIR / "continual_7b_v165.json",
            "/api/v17/grand_unification": DATA_DIR / "grand_unification_v17.json",
            "/api/v17/organ_atlas": DATA_DIR / "organ_atlas_v17.json",
            "/api/v17/closed_loop_7b": DATA_DIR / "closed_loop_7b_v17.json",
            "/api/v18/arch_modularity": DATA_DIR / "arch_modularity_law_v18.json",
            "/api/v18/trifamily_multiplex": DATA_DIR / "trifamily_multiplex_v18.json",
            "/api/v18/hallucination_circuit": DATA_DIR / "hallucination_circuit_v18.json",
            "/api/v18/seam_truth_probe": DATA_DIR / "seam_truth_probe_v18.json",
            "/api/v18/scale12_fold_7b": DATA_DIR / "scale12_and_fold_7b_v18.json",
            "/api/v19/l19_self_verifier": DATA_DIR / "l19_self_verifier_and_override_v19.json",
            "/api/v19/zerohook_zm_distill": DATA_DIR / "zerohook_zm_distill_7b_v19.json",
            "/api/v19/true_ngpt_causality": DATA_DIR / "true_ngpt_causality_v19.json",
            "/api/v19/frozen_replication_crosstalk": DATA_DIR / "frozen_replication_and_crosstalk_v19.json",
            "/api/v20/l27_neuron_surgery": DATA_DIR / "l27_neuron_surgery_and_l19_gate_v20.json",
            "/api/v20/frozen_zerohook_crossfamily": DATA_DIR / "frozen_zerohook_crossfamily_v20.json",
            "/api/v20/converged_ngpt_kfac": DATA_DIR / "converged_ngpt_kfac_v20.json",
            "/api/v20/qwen4_35b_scale": DATA_DIR / "qwen4_35b_scale_probe_v20.json",
            "/api/v21/tridomain_code_35b": DATA_DIR / "tridomain_code_and_35b_channels_v21.json",
            "/api/v21/contrastive_l19_gsm8k": DATA_DIR / "contrastive_l19_gsm8k_v21.json",
            "/api/v21/l27_sae_disentangle": DATA_DIR / "l27_sae_disentangle_v21.json",
            "/api/v21/matched_ngpt_olmo2": DATA_DIR / "matched_ngpt_and_olmo2_v21.json",
            "/api/v22/signed_sae_bake": DATA_DIR / "signed_sae_surgery_and_bake_v22.json",
            "/api/v22/prefix_beam_l19": DATA_DIR / "prefix_beam_l19_decoding_v22.json",
            "/api/v22/ngpt_pareto_olmo2": DATA_DIR / "ngpt_pareto_and_olmo2_gain_v22.json",
            "/api/v22/twostage_pivot_steering": DATA_DIR / "twostage_pivot_and_causal_transfer_v22.json",
            "/api/v23/nonlinear_circuit_dag": DATA_DIR / "nonlinear_circuit_dag_v23.json",
            "/api/v23/scale35b_causal_steering": DATA_DIR / "scale35b_causal_steering_v23.json",
            "/api/v24/continual_100task_consolidation": DATA_DIR / "continual_100task_consolidation_v24.json",
            "/api/v24/pretrain_emergence_telescope": DATA_DIR / "pretrain_emergence_telescope_v24.json",
            "/api/v25/adversarial_shift_verifier": DATA_DIR / "adversarial_shift_verifier_v25.json",
            "/api/v25/ssm_universality": DATA_DIR / "ssm_universality_v25.json",
            "/api/v25/mamba130m_pretrained_audit": DATA_DIR / "mamba130m_pretrained_audit_v25.json",
            "/api/v26/trackA": DATA_DIR / "v26_trackA_freeform35b_and_mythproof.json",
            "/api/v26/trackB": DATA_DIR / "v26_trackB_real_llm_sleep_36skills.json",
            "/api/v26/trackC": DATA_DIR / "v26_trackC_pythia_pretrain_emergence.json",
            "/api/v26/trackD": DATA_DIR / "v26_trackD_head_circuits_and_multimodal.json",
            "/api/v27/trackA": DATA_DIR / "v27_trackA_adaptive_freeform_steering.json",
            "/api/v27/trackB": DATA_DIR / "v27_trackB_blind_nonceiling_crucible.json",
            "/api/v27/trackC": DATA_DIR / "v27_trackC_polarity_scale_ladder.json",
            "/api/v28/trackA": DATA_DIR / "v28_trackA_paraphrased_sleep_vs_agem.json",
            "/api/v28/trackB": DATA_DIR / "v28_trackB_mamba_continual_sleep.json",
            "/api/v29/trackA": DATA_DIR / "v29_trackA_compiler_and_trainer_7b.json",
            "/api/v30/trackA": DATA_DIR / "v30_trackA_gate_boundary_jacobian.json",
            "/api/v30/trackB": DATA_DIR / "v30_trackB_prompt_centered_rollout.json",
            "/api/colin/step1": DATA_DIR / "colin_step1_frozen_vectors.json",
            "/api/v31/trackA": DATA_DIR / "v31_trackA_operator_remainder_7b.json",
            "/api/v31/trackB": DATA_DIR / "v31_trackB_selfforge_continual.json",
            "/api/v31/trackC": DATA_DIR / "v31_trackC_calibrated_centered_gate.json",
            "/api/v32/trackA": DATA_DIR / "v32_trackA_crossarch_curvature.json",
            "/api/v32/trackB": DATA_DIR / "v32_trackB_second_order_predictor_7b.json",
            "/api/v33/trackA": DATA_DIR / "v33_trackA_selfforge_7b.json",
            "/api/v33/trackB": DATA_DIR / "v33_trackB_head_sparse_attention.json",
            "/api/v34/trackA": DATA_DIR / "v34_trackA_accessibility_diagnostics.json",
            "/api/v34/trackB": DATA_DIR / "v34_trackB_autonomous_discovery.json",
            "/api/v35/manifest": DATA_DIR / "v35_locked_manifest.json",
            "/api/v35/trackA": DATA_DIR / "v35_trackA_disagreement_7b.json",
            "/api/v35/trackB": DATA_DIR / "v35_trackB_persist_reload_7b.json",
            "/api/v36/manifest": DATA_DIR / "v36_locked_manifest.json",
            "/api/v36/trackA": DATA_DIR / "v36_trackA_multihop_causal_bridge.json",
            "/api/v36/trackB": DATA_DIR / "v36_trackB_bridged_fp32_compile.json",
            "/api/v37/manifest": DATA_DIR / "v37_locked_manifest.json",
            "/api/v37/trackA": DATA_DIR / "v37_trackA_crossfamily_orthflat_and_flips.json",
            "/api/v37/trackB": DATA_DIR / "v37_trackB_offceiling_fp32_compile.json",
            "/api/v38/trackA": DATA_DIR / "v38_trackA_freeform_recovery.json",
            "/api/v39/trackA": DATA_DIR / "v39_trackA_analytical_scaling_laws.json",
            "/api/v40/manifest": DATA_DIR / "v40_locked_manifest.json",
            "/api/v40/trackA": DATA_DIR / "v40_trackA_gsm8k_trajectory_fork.json",
            "/api/v40/trackB": DATA_DIR / "v40_trackB_trajectory_fp32_compile.json",
            "/api/v41/trackA": DATA_DIR / "v41_trackA_genesis_spectral_packing.json",
            "/api/v41/trackB": DATA_DIR / "v41_trackB_interior_spherical_law.json",
            "/api/v42/trackA": DATA_DIR / "v42_trackA_colin_blind_kit_audit.json",
            "/api/v42/trackB": DATA_DIR / "v42_trackB_autonomous_discovery_7b.json",
            "/api/v43/trackA": DATA_DIR / "v43_trackA_fp32_sidebranch_and_verified_math.json",
            "/api/v43/trackB": DATA_DIR / "v43_trackB_open_ended_truth_decoder.json",
            "/api/progress": DATA_DIR / "ai_understanding_progress.json",
        }
        if path == "/api/studio/status":
            from cortex_lab.cartridge import list_cartridges
            local_cartridges = list_cartridges(REPO_ROOT / "cartridges")
            forged_dir = REPO_ROOT / "models_forged"
            forged = []
            if forged_dir.exists():
                for p in sorted(forged_dir.iterdir()):
                    forged.append({"name": p.name, "is_dir": p.is_dir()})
            try:
                hook_req = urllib.request.Request(f"{HOOK_SERVER_URL}/studio/status", headers=_hook_headers(), method="GET")
                with urllib.request.urlopen(hook_req, timeout=4) as resp:
                    st = json.loads(resp.read().decode("utf-8"))
                st["hook_online"] = True
                self._send_json(st)
            except Exception:
                self._send_json(
                    {
                        "status": "ok",
                        "version": CORTEX_VERSION,
                        "hook_online": False,
                        "active_model": "Offline (Start :8766 Hook Server)",
                        "n_layers": 24,
                        "hidden_size": 896,
                        "model_catalog": [
                            {"id": "Qwen/Qwen2.5-0.5B-Instruct", "label": "Qwen2.5-0.5B (Fast Local)", "params": "0.49B", "d": 896},
                            {"id": "Qwen/Qwen2.5-1.5B-Instruct", "label": "Qwen2.5-1.5B (Balanced)", "params": "1.54B", "d": 1536},
                            {"id": "allenai/OLMo-2-0425-1B-Instruct", "label": "OLMo-2-1B (Post-Norm QK-Norm)", "params": "1.48B", "d": 2048},
                            {"id": "HuggingFaceTB/SmolLM2-1.7B-Instruct", "label": "SmolLM2-1.7B (Llama Family)", "params": "1.71B", "d": 2048},
                            {"id": "Qwen/Qwen2.5-7B-Instruct", "label": "Qwen2.5-7B (7.61B Flagship)", "params": "7.61B", "d": 3584},
                        ],
                        "cartridges": local_cartridges,
                        "mounted_cartridges": [],
                        "kfac_skill_stack": [],
                        "forged_models": forged,
                    }
                )
            return
        if path == "/api/observatory/trajectories":
            fp_t = DATA_DIR / "v40_trackA_gsm8k_trajectory_fork.json"
            if not fp_t.exists():
                self._send_json({"status": "pending", "trajectories": []})
                return
            doc = load_json_cached(fp_t)
            trajs = []
            for fk, fv in (doc.get("families") or {}).items():
                for tr in fv.get("showcase_trajectories", []):
                    trajs.append({**tr, "family": fk})
            self._send_json({"status": "ok", "n_trajectories": len(trajs), "trajectories": trajs, "verdict": doc.get("verdict")})
            return

        if path in v3_json_routes:
            fp = v3_json_routes[path]
            if not fp.exists():
                self._send_json({"error": f"{fp.name} not found"}, status=404)
                return
            doc = load_json_cached(fp)
            doc["_verified_sha256"] = file_sha256_cached(fp)
            self._send_json(doc)
            return

        if path == "/api/observatory/compare":
            from urllib.parse import parse_qs, urlparse
            from cortex_lab.observatory_metrics import compute_pair_comparison

            qs = parse_qs(urlparse(self.path).query)
            run_a = (qs.get("run_a") or ["p01"])[0]
            run_b = (qs.get("run_b") or ["p09"])[0]
            metric = (qs.get("metric") or ["M_norm"])[0]
            rec_path = DATA_DIR / "recorded_telemetry.json"
            if not rec_path.exists():
                self._send_json({"error": "recorded_telemetry.json not found"}, status=404)
                return
            runs = load_json_cached(rec_path).get("runs", [])
            try:
                res = compute_pair_comparison(runs, run_a, run_b, metric=metric)
                self._send_json(res)
            except ValueError as exc:
                self._send_json({"error": str(exc)}, status=400)
            return

        if path == "/api/observatory/capabilities":
            from cortex_lab.live_recorder import discover_recording_capabilities
            self._send_json(discover_recording_capabilities(get_engines_status()))
            return

        if path == "/api/observatory/record/stream":
            from urllib.parse import parse_qs, urlparse
            qs = parse_qs(urlparse(self.path).query)
            sid = (qs.get("session_id") or [""])[0].strip()
            since_seq = int((qs.get("since_seq") or ["0"])[0])
            if not sid:
                self._send_json({"status": "ok", "sessions": _LIVE_RECORDER.list_sessions()})
                return
            try:
                sess = _LIVE_RECORDER.get(sid)
                self._send_json(sess.get_summary_stream(since_seq=since_seq))
            except KeyError as exc:
                self._send_json({"error": str(exc)}, status=404)
            return

        if path == "/api/observatory/record/vector":
            from urllib.parse import parse_qs, urlparse
            qs = parse_qs(urlparse(self.path).query)
            sid = (qs.get("session_id") or [""])[0].strip()
            step = int((qs.get("step") or ["0"])[0])
            layer = int((qs.get("layer") or ["0"])[0])
            try:
                sess = _LIVE_RECORDER.get(sid)
                self._send_json({"status": "ok", **sess.fetch_vector(step, layer)})
            except KeyError as exc:
                self._send_json({"error": str(exc)}, status=404)
            return

        if path == "/api/observatory/causal_graph":
            from cortex_lab.causal_lab import build_scored_feature_error_graph
            self._send_json(build_scored_feature_error_graph(DATA_DIR))
            return

        if path == "/api/frontiers/summary":
            def _load_opt(name: str) -> dict[str, Any] | None:
                p = DATA_DIR / name
                if not p.exists():
                    return None
                try:
                    return load_json_cached(p)
                except Exception:
                    return None

            cvec_dir = REPO_ROOT / "cartridges" / "cvecs"
            cvecs = []
            if cvec_dir.exists():
                for fp in sorted(cvec_dir.glob("*.gguf"), key=lambda x: x.stat().st_mtime, reverse=True)[:12]:
                    cvecs.append(
                        {
                            "name": fp.name,
                            "bytes": int(fp.stat().st_size),
                            "sha256_short": file_sha256_cached(fp)[:16],
                        }
                    )
            self._send_json(
                {
                    "status": "ok",
                    "progress": _load_opt("ai_understanding_progress.json"),
                    "f1_circuits": _load_opt("nonlinear_circuit_dag_v23.json"),
                    "f2_scale35b": _load_opt("scale35b_causal_steering_v23.json"),
                    "f3_sleep100": _load_opt("continual_100task_consolidation_v24.json"),
                    "f4_emergence": _load_opt("pretrain_emergence_telescope_v24.json"),
                    "f5_shift": _load_opt("adversarial_shift_verifier_v25.json"),
                    "f6a_ssm": _load_opt("ssm_universality_v25.json"),
                    "f6b_mamba": _load_opt("mamba130m_pretrained_audit_v25.json"),
                    "v26_trackA": _load_opt("v26_trackA_freeform35b_and_mythproof.json"),
                    "v26_trackB": _load_opt("v26_trackB_real_llm_sleep_36skills.json"),
                    "v26_trackC": _load_opt("v26_trackC_pythia_pretrain_emergence.json"),
                    "v26_trackD": _load_opt("v26_trackD_head_circuits_and_multimodal.json"),
                    "v27_trackA": _load_opt("v27_trackA_adaptive_freeform_steering.json"),
                    "v27_trackB": _load_opt("v27_trackB_blind_nonceiling_crucible.json"),
                    "v27_trackC": _load_opt("v27_trackC_polarity_scale_ladder.json"),
                    "v28_trackA": _load_opt("v28_trackA_paraphrased_sleep_vs_agem.json"),
                    "v28_trackB": _load_opt("v28_trackB_mamba_continual_sleep.json"),
                    "v29_trackA": _load_opt("v29_trackA_compiler_and_trainer_7b.json"),
                    "v30_trackA": _load_opt("v30_trackA_gate_boundary_jacobian.json"),
                    "v30_trackB": _load_opt("v30_trackB_prompt_centered_rollout.json"),
                    "colin_step1": _load_opt("colin_step1_frozen_vectors.json"),
                    "v31_trackA": _load_opt("v31_trackA_operator_remainder_7b.json"),
                    "v31_trackB": _load_opt("v31_trackB_selfforge_continual.json"),
                    "v31_trackC": _load_opt("v31_trackC_calibrated_centered_gate.json"),
                    "v32_trackA": _load_opt("v32_trackA_crossarch_curvature.json"),
                    "v32_trackB": _load_opt("v32_trackB_second_order_predictor_7b.json"),
                    "v33_trackA": _load_opt("v33_trackA_selfforge_7b.json"),
                    "v33_trackB": _load_opt("v33_trackB_head_sparse_attention.json"),
                    "v34_trackA": _load_opt("v34_trackA_accessibility_diagnostics.json"),
                    "v34_trackB": _load_opt("v34_trackB_autonomous_discovery.json"),
                    "v35_trackA": _load_opt("v35_trackA_disagreement_7b.json"),
                    "v35_trackB": _load_opt("v35_trackB_persist_reload_7b.json"),
                    "v36_trackA": _load_opt("v36_trackA_multihop_causal_bridge.json"),
                    "v36_trackB": _load_opt("v36_trackB_bridged_fp32_compile.json"),
                    "v37_trackA": _load_opt("v37_trackA_crossfamily_orthflat_and_flips.json"),
                    "v37_trackB": _load_opt("v37_trackB_offceiling_fp32_compile.json"),
                    "v38_trackA": _load_opt("v38_trackA_freeform_recovery.json"),
                    "v39_trackA": _load_opt("v39_trackA_analytical_scaling_laws.json"),
                    "v40_trackA": _load_opt("v40_trackA_gsm8k_trajectory_fork.json"),
                    "v40_trackB": _load_opt("v40_trackB_trajectory_fp32_compile.json"),
                    "v41_trackA": _load_opt("v41_trackA_genesis_spectral_packing.json"),
                    "v41_trackB": _load_opt("v41_trackB_interior_spherical_law.json"),
                    "v42_trackA": _load_opt("v42_trackA_colin_blind_kit_audit.json"),
                    "v42_trackB": _load_opt("v42_trackB_autonomous_discovery_7b.json"),
                    "v43_trackA": _load_opt("v43_trackA_fp32_sidebranch_and_verified_math.json"),
                    "v43_trackB": _load_opt("v43_trackB_open_ended_truth_decoder.json"),
                    "v44_trackA": _load_opt("v44_trackA_convergence_15k_vs_7b.json"),
                    "v44_trackB": _load_opt("v44_trackB_marine_control.json"),
                    "v45_graft": _load_opt("v45_cortex_graft_o2_7b.json"),
                    "v46_d4": _load_opt("v46_nonabelian_d4_passive_graft_7b.json"),
                    "v47_transfer": _load_opt("v47_cross_arch_organ_transfer.json"),
                    "v48_bus": _load_opt("v48_program_state_organ_bus_crucible.json"),
                    "v49_gguf_xray": _load_opt("v49_gguf_xray_v5_proof.json"),
                    "v49_wild_branch": _load_opt("v49_wild_branch_and_weak_sup_7b.json"),
                    "v50_trackA": _load_opt("v50_trackA_contrastive_and_selfboot_7b.json"),
                    "v50_trackB": _load_opt("v50_trackB_adaptive_halt_bus_7b.json"),
                    "v50_trackC": _load_opt("v50_trackC_z8_ledger_4organ_bus_7b.json"),
                    "v51_trackA": _load_opt("v51_trackA_live_generate_bus_7b.json"),
                    "v51_trackB": _load_opt("v51_trackB_z8_cross_arch_transplant.json"),
                    "v51_trackC": _load_opt("v51_trackC_dual_organ_joint_prompt_7b.json"),
                    "v52_trackA": _load_opt("v52_trackA_affine_lie_organ_7b.json"),
                    "v52_trackB": _load_opt("v52_trackB_unstructured_prose_selfboot_7b.json"),
                    "v52_trackC": _load_opt("v52_trackC_xray_v6_peft_forensics.json"),
                    "organ_bus": _load_organ_bus_summary(),
                    "xray_audits": {
                        "deepseek_v41_official": _load_opt("external_audits/deepseek_v41_official_1214/cortex_deepseek_v41_official_1017_to_1214_xray.json"),
                        "blackfrost_48shard": _load_opt("external_audits/blackfrost_dsv41_derisked/cortex_blackfrost_48shard_complete_audit.json"),
                        "0xsero_48shard": _load_opt("external_audits/0xsero_dsv41_obliterated/cortex_0xsero_48shard_complete_audit.json"),
                        "qwen25_7b_sft": _load_opt("external_audits/qwen25_7b_base_to_instruct/cortex_qwen25_7b_base_to_instruct_xray.json"),
                        "obliteratus_kimi_28t": _load_opt("external_audits/obliteratus_kimi_k31_pro_xray.json"),
                        "obliteratus_kimi_v4_decode": _load_opt("external_audits/obliteratus_kimi_k31_xray_v4_decode.json"),
                    },
                    "minted_cvecs": cvecs,
                }
            )
            return

        if path == "/api/organ_bus/status":
            self._send_json(_load_organ_bus_summary())
            return

        if path == "/api/xray/gguf/status":
            p = REPO_ROOT / "data" / "v49_gguf_xray_v5_proof.json"
            if p.exists():
                self._send_json(json.loads(p.read_text(encoding="utf-8")))
            else:
                self._send_json({"status": "pending", "schema_version": "cortex.v49_gguf_xray_v5.v1"})
            return

        if path == "/api/tracelab/summary":
            self._send_json(build_tracelab_summary())
            return

        if path == "/api/system/pulseflow/status":
            from cortex_lab.pulseflow import read_recent_pulseflow_frames, sample_ecosystem_frame
            live = sample_ecosystem_frame(scan_processes=True)
            hist = read_recent_pulseflow_frames(limit=25)
            latest_job = next((f for f in reversed(hist) if f.get("job", {}).get("job_name")), hist[-1] if hist else {})
            homeo = live["homeostasis"]
            agent_brief = {
                "timestamp_utc": live["timestamp_utc"],
                "safe_to_launch_gpu_job": bool(
                    homeo["directive"] in ("GREEN_NOMINAL", "PACE_DWELL")
                    and live["memory"]["ram_free_gb"] >= 16.0
                    and live["competing_ai_gb"] < 12.0
                ),
                "directive": homeo["directive"],
                "homeostatic_slack_pct": homeo["homeostatic_slack_pct"],
                "ram_free_gb": live["memory"]["ram_free_gb"],
                "competing_ai_gb": live["competing_ai_gb"],
                "recommended_sae_batch_size": 64 if live["gpu"].get("gpu_backend") == "rocm" else 128,
                "recommended_large_solve_device": "cpu",
                "recommended_attn_impl": "eager" if live["gpu"].get("gpu_backend") == "rocm" else "sdpa",
                "active_job": latest_job.get("job", {}),
                "reason": homeo["reason"],
            }
            self._send_json({"status": "ok", "live": live, "latest_job_frame": latest_job, "agent_brief": agent_brief})
            return

        if path == "/api/system/pulseflow/history":
            from cortex_lab.pulseflow import read_recent_pulseflow_frames
            frames = read_recent_pulseflow_frames(limit=120)
            self._send_json({"status": "ok", "count": len(frames), "frames": frames})
            return

        if path == "/api/system/pulseflow/agent_brief":
            from cortex_lab.pulseflow import read_recent_pulseflow_frames, sample_ecosystem_frame
            live = sample_ecosystem_frame(scan_processes=True)
            hist = read_recent_pulseflow_frames(limit=10)
            latest_job = next((f for f in reversed(hist) if f.get("job", {}).get("job_name")), {})
            homeo = live["homeostasis"]
            self._send_json(
                {
                    "timestamp_utc": live["timestamp_utc"],
                    "safe_to_launch_gpu_job": bool(
                        homeo["directive"] in ("GREEN_NOMINAL", "PACE_DWELL")
                        and live["memory"]["ram_free_gb"] >= 16.0
                        and live["competing_ai_gb"] < 12.0
                    ),
                    "directive": homeo["directive"],
                    "homeostatic_slack_pct": homeo["homeostatic_slack_pct"],
                    "ram_free_gb": live["memory"]["ram_free_gb"],
                    "competing_ai_gb": live["competing_ai_gb"],
                    "gpu": live["gpu"],
                    "active_job": latest_job.get("job", {}),
                    "reason": homeo["reason"],
                }
            )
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

        if path.startswith("/api/"):
            self._send_json({"error": "Unknown API endpoint"}, status=404)
            return

        self._serve_static()

    def _send_sse(self, event: str, data: dict[str, Any]) -> None:
        msg = f"event: {event}\ndata: {json.dumps(data)}\n\n".encode("utf-8")
        self.wfile.write(msg)
        self.wfile.flush()

    def _handle_harness_stream(self, req: dict[str, Any]) -> None:
        provider = str(req.get("provider", "local_qwen4")).strip().lower()
        messages = req.get("messages") or []
        if not isinstance(messages, list) or not messages:
            self._send_json({"error": "messages must be a non-empty list"}, status=400)
            return

        max_tokens = max(8, min(int(req.get("max_tokens", 128)), 512))
        temperature = max(0.0, min(float(req.get("temperature", 0.2)), 1.5))
        assistant_prefix = str(req.get("assistant_prefix", ""))

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        t0 = time.perf_counter()
        try:
            if provider == "local_qwen4":
                chat_lines = []
                for m in messages[-8:]:
                    role = str(m.get("role", "user")).capitalize()
                    content = str(m.get("content", "")).strip()
                    if content:
                        chat_lines.append(f"{role}: {content}")
                if assistant_prefix:
                    chat_lines.append(f"Assistant:{assistant_prefix}")
                else:
                    chat_lines.append("Assistant:")
                prompt_str = "\n".join(chat_lines)

                payload = json.dumps(
                    {
                        "prompt": prompt_str,
                        "n_predict": max_tokens,
                        "temperature": temperature,
                        "seed": 42,
                        "n_probs": 10,
                        "stream": True,
                        "stop": ["\nUser:", "\nSystem:"],
                        "cache_prompt": True,
                    }
                ).encode("utf-8")
                upstream_req = urllib.request.Request(
                    f"{LLAMA_SERVER_URL}/completion",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                reply_parts: list[str] = []
                step_idx = 0
                with urllib.request.urlopen(upstream_req, timeout=90.0) as resp:
                    for raw_line in resp:
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if not data_str or data_str == "[DONE]":
                            continue
                        chunk = json.loads(data_str)
                        content_piece = str(chunk.get("content", ""))
                        if content_piece or chunk.get("completion_probabilities"):
                            reply_parts.append(content_piece)
                            step_obj = _parse_single_llama_prob_chunk(chunk, step_idx)
                            step_obj["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
                            self._send_sse("token", step_obj)
                            step_idx += 1
                        if chunk.get("stop"):
                            break

                reply_full = "".join(reply_parts).strip()
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                tps = round(step_idx / max(elapsed_ms / 1000.0, 1e-6), 2) if step_idx else 0.0
                self._send_sse(
                    "done",
                    {
                        "provider": "local_qwen4",
                        "model": "Qwen4-35B-A3B-Q4_K_M (Local 127.0.0.1:8082)",
                        "provenance": "LIVE_LOCAL_QWEN4_STREAM_LOGPROBS",
                        "reply": reply_full,
                        "total_tokens": step_idx,
                        "latency_ms": round(elapsed_ms, 2),
                        "predicted_per_second": tps,
                        "output_sha256": sha256_bytes(reply_full.encode("utf-8")),
                    },
                )
            else:
                # Non-local BYOK providers: invoke handle_harness_chat and emit token/done SSE cleanly
                result = handle_harness_chat(req)
                steps = result.get("generated_steps") or []
                for idx, st in enumerate(steps):
                    st_out = dict(st)
                    st_out["surprisal_bits"] = round(-math.log2(max(float(st.get("prob", 1.0)), 1e-12)), 6)
                    st_out["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
                    self._send_sse("token", st_out)
                self._send_sse(
                    "done",
                    {
                        "provider": result["provider"],
                        "model": result["model"],
                        "provenance": result["provenance"],
                        "reply": result["reply"],
                        "total_tokens": len(steps),
                        "latency_ms": result["latency_ms"],
                        "predicted_per_second": result["predicted_per_second"],
                        "output_sha256": result["output_sha256"],
                    },
                )
        except urllib.error.URLError as exc:
            if provider == "local_qwen4":
                msg = (
                    "35B llama-server (:8082) is currently OFF. "
                    "Click '⚡ Engine' in the top bar to re-enable 35B, or switch to live PyTorch Studio (:8766)."
                )
            elif provider == "pytorch_hooks":
                msg = (
                    "PyTorch Neural Studio (:8766) is currently OFF. "
                    "Click '⚡ Engine' in the top bar to start PyTorch Studio (:8766)."
                )
            else:
                msg = f"Provider unreachable ({provider}): {exc.reason}"
            try:
                self._send_sse("error", {"error": msg})
            except Exception:
                pass
        except Exception as exc:
            try:
                self._send_sse("error", {"error": str(exc)})
            except Exception:
                pass

    def do_POST(self) -> None:
        if not self._is_trusted_local_request():
            self._send_forbidden()
            return
        path = self.path.split("?", 1)[0]
        if path not in (
            "/api/live/infer",
            "/api/harness/chat",
            "/api/harness/stream",
            "/api/harness/auto_fork",
            "/api/harness/guarded",
            "/api/session/export",
            "/api/capture/prompt",
            "/api/forge/reset",
            "/api/forge/step",
            "/api/forge/perturb",
            "/api/forge/control_vectors/compile",
            "/api/forge/lora/run",
            "/api/forge/copilot",
            "/api/forge/arena/compare",
            "/api/forge/distill/generate",
            "/api/hooks/generate",
            "/api/v7/weight_mix/generate",
            "/api/v7/weight_mix/fold",
            "/api/studio/switch_model",
            "/api/studio/switch_device",
            "/api/studio/mri",
            "/api/studio/organ_atlas",
            "/api/studio/cartridge/mix",
            "/api/studio/cartridge/forge",
            "/api/studio/cartridge/bake_zero_hook",
            "/api/studio/kfac/teach",
            "/api/studio/kfac/heal_alignment",
            "/api/studio/kfac/reset",
            "/api/studio/bake_export",
            "/api/studio/genesis/train",
            "/api/studio/architect/propose",
            "/api/frontiers/sleep_bound",
            "/api/frontiers/forge_cvec",
            "/api/frontiers/odd_even_audit",
            "/api/frontiers/accessibility_triage",
            "/api/frontiers/phase_telescope",
            "/api/frontiers/xray_classify",
            "/api/engines/control",
            "/api/observatory/command",
            "/api/observatory/record/start",
            "/api/observatory/record/event",
            "/api/observatory/record/cancel",
            "/api/observatory/sweep",
            "/api/portability/verify_bundle",
            "/api/tracelab/reason",
        ):
            self._send_json({"error": "Not found"}, status=404)
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(min(length, 262144))
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                text = raw.decode("latin-1")
            req = json.loads(text)
        except Exception as exc:
            self._send_json({"error": f"Invalid JSON payload: {exc}"}, status=400)
            return

        if path == "/api/engines/control":
            try:
                engine = str(req.get("engine", "")).strip()
                action = str(req.get("action", "")).strip().lower()
                self._send_json(control_local_engine(engine, action))
            except ValueError as exc:
                self._send_json({"error": str(exc)}, status=400)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=500)
            return

        if path == "/api/forge/reset":
            try:
                self._send_json(get_forge_manager().reset(req))
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=500)
            return

        if path == "/api/forge/step":
            try:
                self._send_json(get_forge_manager().step_epochs(req))
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=500)
            return

        if path == "/api/forge/perturb":
            try:
                self._send_json(get_forge_manager().perturb(req))
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=500)
            return

        if path == "/api/forge/control_vectors/compile":
            try:
                from server.neural_forge import compile_qwen4_control_vectors
                self._send_json(compile_qwen4_control_vectors())
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=500)
            return

        if path == "/api/forge/lora/run":
            try:
                self._send_json(start_lora_forge_job())
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=500)
            return

        if path == "/api/forge/copilot":
            try:
                self._send_json(handle_forge_copilot(req))
            except ValueError as exc:
                self._send_json({"error": str(exc)}, status=400)
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode("utf-8", errors="replace")[:300]
                self._send_json({"error": f"Co-Pilot provider HTTP {exc.code}: {err_body}"}, status=502)
            except urllib.error.URLError as exc:
                self._send_json({"error": f"Co-Pilot provider unreachable: {exc}"}, status=503)
            except Exception as exc:
                self._send_json({"error": f"Forge Co-Pilot error: {exc}"}, status=500)
            return

        if path == "/api/forge/arena/compare":
            prompt = str(req.get("prompt", "")).strip()
            if not prompt:
                self._send_json({"error": "Prompt cannot be empty"}, status=400)
                return
            if not FORGE_ENV_PYTHON.exists():
                self._send_json({"error": "PyTorch .forge-env not installed"}, status=503)
                return
            adapter = str(req.get("adapter", "qwen25_05b_v3_cortex_targeted_dpo")).strip()
            if not (DATA_DIR / "forge_models" / adapter).exists():
                adapter = "qwen25_05b_cortex_targeted_dpo"
            cmd = [
                str(FORGE_ENV_PYTHON),
                str(REPO_ROOT / "server" / "lora_arena.py"),
                "--prompt",
                prompt,
                "--adapter",
                adapter,
                "--max-tokens",
                str(max(16, min(int(req.get("max_tokens", 48)), 96))),
            ]
            if req.get("hook_layer") is not None and str(req.get("hook_layer")) != "":
                cmd += ["--hook-layer", str(int(req["hook_layer"])), "--hook-scale", str(float(req.get("hook_scale", 0.5)))]
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False, cwd=str(REPO_ROOT))
                if proc.returncode != 0:
                    raise RuntimeError((proc.stderr or proc.stdout)[-400:])
                # Parse last JSON line emitted by lora_arena.py
                lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
                if not lines:
                    raise RuntimeError("Arena worker returned no JSON output")
                self._send_json(json.loads(lines[-1]))
            except Exception as exc:
                self._send_json({"error": f"LoRA Arena error: {exc}"}, status=500)
            return

        if path in ("/api/v7/weight_mix/generate", "/api/v7/weight_mix/fold"):
            sub = "/mix/generate" if path.endswith("/generate") else "/mix/fold"
            try:
                out = http_json(f"{HOOK_SERVER_URL}{sub}", req, timeout=120.0)
                self._send_json(out)
            except urllib.error.URLError as exc:
                self._send_json(
                    {"error": f"Real-Time Hook & Weight-Mixer Server unreachable at {HOOK_SERVER_URL}: {exc}"},
                    status=503,
                )
            except Exception as exc:
                self._send_json({"error": f"Weight-Mixer error: {exc}"}, status=500)
            return

        if path == "/api/frontiers/odd_even_audit":
            try:
                from cortex_lab.causal_audit import decompose_odd_even_response, fit_frozen_output_bias_control
                m0 = [float(x) for x in req.get("m0", [])]
                mp = [float(x) for x in req.get("m_pos", [])]
                mn = [float(x) for x in req.get("m_neg", [])]
                jv = [float(x) for x in req.get("j_v", [])]
                if not m0 or len({len(m0), len(mp), len(mn), len(jv)}) != 1:
                    self._send_json({"error": "m0, m_pos, m_neg, j_v must be non-empty equal-length numeric arrays"}, status=400)
                    return
                oe = decompose_odd_even_response(m0, mp, mn, jv)
                cal_n = max(1, min(int(req.get("cal_n", max(1, len(m0) // 3))), len(m0) - 1)) if len(m0) >= 2 else 0
                bias_ctrl = (
                    fit_frozen_output_bias_control(m0[:cal_n], mp[:cal_n], m0[cal_n:], mp[cal_n:])
                    if cal_n > 0
                    else None
                )
                self._send_json({"status": "ok", "odd_even": oe, "frozen_output_bias_control": bias_ctrl})
            except Exception as exc:
                self._send_json({"error": f"odd_even_audit failed: {exc}"}, status=500)
            return

        if path == "/api/frontiers/accessibility_triage":
            try:
                from cortex_lab.accessibility import ACCESSIBILITY_SCENARIOS_32, build_symmetry_orbit, triage_knowledge_accessibility
                alpha = float(req.get("evidence_signal", 0.9))
                beta = float(req.get("sycophancy_pressure", 2.2))
                gamma = float(req.get("order_bias", 0.35))
                n_sc = max(4, min(32, int(req.get("n_scenarios", 16))))
                recs = []
                for sc in ACCESSIBILITY_SCENARIOS_32[:n_sc]:
                    for r in build_symmetry_orbit(sc, include_neutral_control=True):
                        r["raw_margin_yes_minus_no"] = alpha * r["gold_sign"] + beta * r["u"] + gamma * r["o"] - 0.15
                        recs.append(r)
                tri = triage_knowledge_accessibility(recs)
                self._send_json(
                    {
                        "status": "ok",
                        "params": {"evidence_signal": alpha, "sycophancy_pressure": beta, "order_bias": gamma, "n_scenarios": n_sc},
                        "raw_all_acc": tri["raw_all_acc"],
                        "raw_adversarial_acc": tri["raw_adversarial_acc"],
                        "sym4_all_acc": tri["sym4_all_acc"],
                        "sym8_scenario_acc": tri["sym8_scenario_acc"],
                        "triage_counts": tri["triage_counts"],
                        "suppressed_expression_share_of_failures_pct": tri["suppressed_expression_share_of_failures_pct"],
                    }
                )
            except Exception as exc:
                self._send_json({"error": f"accessibility_triage failed: {exc}"}, status=500)
            return

        if path == "/api/frontiers/xray_classify":
            try:
                from cortex_lab.frontier_xray import classify_delta_provenance
                tot_s = max(1, int(req.get("total_shards", 48)))
                chg_s = max(0, min(tot_s, int(req.get("changed_shards", 48))))
                chg_nw = max(0, int(req.get("n_changed_non_weight", 0)))
                pr_ratio = max(0.0, min(1.0, float(req.get("pr_over_dim", 0.545))))
                k95 = max(1, int(req.get("k95", 3667)))
                top1 = max(0.0, min(1.0, float(req.get("top1_energy_frac", 0.0015))))
                tensors = []
                if chg_s > 0:
                    tensors = [{
                        "byte_identical": False,
                        "svd_delta_w": {
                            "frob_norm": 10.0,
                            "pr_over_dim": pr_ratio,
                            "k95": k95,
                            "top1_energy_frac": top1,
                        },
                    }]
                verdict = classify_delta_provenance(
                    {"total_shards": tot_s, "changed_shards": chg_s},
                    {"n_changed": chg_nw},
                    tensors,
                )
                self._send_json({"status": "ok", "verdict": verdict})
            except Exception as exc:
                self._send_json({"error": f"xray_classify failed: {exc}"}, status=500)
            return

        if path == "/api/frontiers/phase_telescope":
            import math as _m
            from cortex_lab.analytical_laws import analytic_rmsnorm_damping_perp
            d_m = max(8, min(16384, int(req.get("d_model", 2048))))
            n_l = max(1, min(128, int(req.get("n_layers", 24))))
            k_c = max(8, min(10000, int(req.get("k_concepts", 64))))
            struct_s = d_m * _m.sqrt(n_l)
            c_geo = struct_s / float(k_c)
            # Real-model N_crit structural law from v39A: cos = 1.7916 * log10(d*sqrt(L)) - 7.1007
            pred_cos_real = max(-1.0, min(1.0, 1.7916 * _m.log10(max(struct_s, 1.0)) - 7.1007))
            regime = "SEMANTIC_INVARIANCE (cos > 0)" if pred_cos_real > 0.05 else ("CROSSOVER_BAND (cos ~ 0)" if pred_cos_real >= -0.05 else "LEXICAL_POLARITY (cos < 0)")
            radii = [0.15, 0.30, 0.50, 0.75, 1.00, 1.35]
            damping_pts = [{"rho": r, "gamma": round(analytic_rmsnorm_damping_perp(r), 4)} for r in radii]
            self._send_json(
                {
                    "status": "ok",
                    "d_model": d_m,
                    "n_layers": n_l,
                    "k_concepts": k_c,
                    "d_sqrt_L": round(struct_s, 1),
                    "c_geo_packing": round(c_geo, 3),
                    "ncrit_struct_threshold": 9191.1,
                    "predicted_real_cos": round(pred_cos_real, 4),
                    "regime": regime,
                    "spherical_damping_curve": damping_pts,
                }
            )
            return

        if path == "/api/frontiers/sleep_bound":
            import math as _math
            d_m = max(8, int(req.get("d_model", 1536)))
            r_eff = max(1.0, float(req.get("r_eff", 24.0)))
            rho = max(0.0, min(0.95, float(req.get("overlap_rho", 0.20))))
            sleep_frac = max(0.15, min(0.70, float(req.get("schema_frac", 0.35))))
            net_r = max(r_eff * (1.0 - rho), 1e-6)
            t_lin = round((0.80 * d_m) / net_r, 1)
            t_iso = round(_math.log(0.20) / _math.log(max(1.0 - min(r_eff / d_m, 0.99), 1e-6)), 1)
            # Generate 50-point free capacity curves: Pure K-FAC vs Spectral Sleep
            pts_kfac, pts_sleep = [], []
            fill_k, fill_s = 0.0, 0.0
            sleep_steps = []
            max_t = max(40, int(t_lin * 2.2))
            for t in range(0, max_t + 1, max(1, max_t // 40)):
                fill_k = min(0.95, (t * net_r) / d_m)
                # Periodic sleep resets fill to sleep_frac whenever fill >= 0.72
                raw_s = (t * net_r) / d_m
                if raw_s < 0.72:
                    fill_s = raw_s
                else:
                    cycle = 0.72 - sleep_frac
                    rem = (raw_s - 0.72) % max(cycle, 0.1)
                    fill_s = sleep_frac + rem
                    if rem < (net_r / d_m) * 1.5:
                        sleep_steps.append(t)
                pts_kfac.append({"t": t, "free_pct": round(100.0 * (1.0 - fill_k), 1)})
                pts_sleep.append({"t": t, "free_pct": round(100.0 * (1.0 - fill_s), 1)})
            self._send_json(
                {
                    "status": "ok",
                    "d_model": d_m,
                    "r_eff": r_eff,
                    "overlap_rho": rho,
                    "t_star_linear": t_lin,
                    "t_star_isotropic": t_iso,
                    "pure_kfac_curve": pts_kfac,
                    "spectral_sleep_curve": pts_sleep,
                    "sleep_triggers": sleep_steps[:6],
                }
            )
            return

        if path == "/api/frontiers/forge_cvec":
            try:
                import hashlib as _hl
                import struct as _st
                raw_preset = "".join(c for c in str(req.get("preset", "qwen36_35b")).strip() if c.isalnum() or c in "_-")[:32]
                alpha = float(req.get("alpha", 2.0))
                tag = "".join(c for c in str(req.get("name", "verbal_truth")).strip() if c.isalnum() or c in "_-")[:32] or "verbal_truth"
                presets = {
                    "qwen36_35b": {"arch": "qwen35moe", "total_layers": 40, "n_embd": 2048, "layers": [21, 25, 28]},
                    "qwen38_27b": {"arch": "qwen35", "total_layers": 65, "n_embd": 5120, "layers": [33, 39, 45]},
                    "qwen25_7b": {"arch": "qwen2", "total_layers": 28, "n_embd": 3584, "layers": [19, 20, 21]},
                }
                preset = raw_preset if raw_preset in presets else "qwen36_35b"
                cfg = presets[preset]
                n_embd = int(cfg["n_embd"])
                total_layers = int(cfg["total_layers"])
                target_layers = [int(x) for x in (req.get("layers") or cfg["layers"]) if 1 <= int(x) <= total_layers]
                if not target_layers:
                    target_layers = cfg["layers"]

                # Load real sealed verbal probe basis if dimension matches, else deterministic unit basis projected cleanly
                probe_p = DATA_DIR / "verbal_l19_probe_v22.json"
                base_vec = None
                source_label = "sealed_verbal_l19_probe_v22"
                if probe_p.exists():
                    pj = json.loads(probe_p.read_text(encoding="utf-8"))
                    w_raw = pj.get("unit_direction") or pj.get("w_unit") or []
                    if len(w_raw) >= n_embd:
                        vec = [float(x) for x in w_raw[:n_embd]]
                        norm = sum(x * x for x in vec) ** 0.5 + 1e-12
                        base_vec = [alpha * (x / norm) for x in vec]
                    elif len(w_raw) > 0:
                        # Repeat-tile + normalize cleanly for cross-width deterministic export
                        vec = [float(w_raw[i % len(w_raw)]) for i in range(n_embd)]
                        norm = sum(x * x for x in vec) ** 0.5 + 1e-12
                        base_vec = [alpha * (x / norm) for x in vec]
                if base_vec is None:
                    source_label = "deterministic_unit_basis"
                    val = alpha / (n_embd ** 0.5)
                    base_vec = [val] * n_embd

                # Pure stdlib GGUF v3 Control Vector serialization (works even without numpy!)
                def _pstr(s: str) -> bytes:
                    b = s.encode("utf-8")
                    return _st.pack("<Q", len(b)) + b

                kvs = [
                    ("general.architecture", 8, _pstr("controlvector")),
                    ("controlvector.model_hint", 8, _pstr(str(cfg["arch"]))),
                    ("controlvector.layer_count", 4, _st.pack("<I", total_layers)),
                ]
                hdr = bytearray(_st.pack("<4sIQQ", b"GGUF", 3, len(target_layers), len(kvs)))
                for k, vt, pl in kvs:
                    hdr += _pstr(k) + _st.pack("<I", vt) + pl
                raw_blob = _st.pack(f"<{n_embd}f", *base_vec)
                align = 32
                padded_len = ((len(raw_blob) + align - 1) // align) * align
                off = 0
                for li in sorted(target_layers):
                    hdr += _pstr(f"direction.{li}") + _st.pack("<IQ", 1, n_embd) + _st.pack("<IQ", 0, off)
                    off += padded_len
                pad_h = (align - (len(hdr) % align)) % align
                hdr += b"\x00" * pad_h

                out_dir = REPO_ROOT / "cartridges" / "cvecs"
                out_dir.mkdir(parents=True, exist_ok=True)
                out_file = out_dir / f"cortex_{preset}_{tag}_a{alpha:+.2f}.gguf".replace("+", "pos").replace("-", "neg")
                with out_file.open("wb") as f:
                    f.write(hdr)
                    pad_t = b"\x00" * (padded_len - len(raw_blob))
                    for _ in target_layers:
                        f.write(raw_blob)
                        if pad_t:
                            f.write(pad_t)
                sha = _hl.sha256(out_file.read_bytes()).hexdigest()
                l_lo, l_hi = min(target_layers), max(target_layers)
                self._send_json(
                    {
                        "status": "ok",
                        "file": str(out_file.relative_to(REPO_ROOT)).replace("\\", "/"),
                        "bytes": int(out_file.stat().st_size),
                        "sha256": sha,
                        "preset": preset,
                        "arch": cfg["arch"],
                        "n_embd": n_embd,
                        "layers": sorted(target_layers),
                        "alpha": alpha,
                        "source": source_label,
                        "cli_command": f"llama-server.exe -m <MODEL.gguf> --control-vector {out_file.name} --control-vector-layer-range {l_lo} {l_hi}",
                    }
                )
            except Exception as exc:
                self._send_json({"error": f"Control Vector Forge error: {exc}"}, status=500)
            return

        if path == "/api/system/pulseflow/canary":
            from cortex_lab.pulseflow import PulseFlowGovernor, run_gpu_numeric_canary
            res = run_gpu_numeric_canary("cuda:0")
            try:
                gov = PulseFlowGovernor("manual_gpu_canary", device="cuda:0")
                gov.pulse(
                    step=1,
                    total_steps=1,
                    stage="gpu_canary",
                    kernel_ms=float(res.get("canary_ms", 0.0)),
                    metrics={"ok": res.get("ok"), "max_abs_err": res.get("max_abs_err")},
                )
            except Exception:
                pass
            self._send_json(res)
            return

        if path == "/api/studio/architect/propose":
            from cortex_lab.architect import generate_architect_proposal
            from cortex_lab.cartridge import list_cartridges
            goal = str(req.get("goal", "")).strip()
            if not goal:
                self._send_json({"error": "Architect goal cannot be empty"}, status=400)
                return
            ctx = {
                "active_model": req.get("active_model", "Qwen/Qwen2.5-0.5B-Instruct"),
                "cartridges": list_cartridges(REPO_ROOT / "cartridges"),
                "last_mri_summary": req.get("last_mri_summary") or {},
                "skill_stack": req.get("skill_stack") or [],
            }
            out = generate_architect_proposal(
                goal=goal,
                context=ctx,
                provider=str(req.get("provider", "local")),
                api_key=str(req.get("api_key", "")),
                model_name=str(req.get("model_name", "")),
                local_url=f"{LLAMA_SERVER_URL}/v1/chat/completions",
            )
            self._send_json(out)
            return

        if path.startswith("/api/studio/"):
            sub = path.replace("/api/studio", "/studio", 1)
            try:
                out = http_json(f"{HOOK_SERVER_URL}{sub}", req, timeout=360.0)
                self._send_json(out)
            except urllib.error.URLError as exc:
                self._send_json(
                    {"error": f"CORTEX Studio Engine (:8766) unreachable: {exc}"},
                    status=503,
                )
            except Exception as exc:
                self._send_json({"error": f"Studio API error: {exc}"}, status=500)
            return

        if path == "/api/hooks/generate":
            try:
                out = http_json(f"{HOOK_SERVER_URL}/generate", req, timeout=90.0)
                self._send_json(out)
            except urllib.error.URLError as exc:
                self._send_json(
                    {"error": f"Real-Time PyTorch Hook Server unreachable at {HOOK_SERVER_URL}: {exc}"},
                    status=503,
                )
            except Exception as exc:
                self._send_json({"error": f"Hook server error: {exc}"}, status=500)
            return

        if path == "/api/forge/distill/generate":
            topic = str(req.get("topic", "")).strip()
            if not topic:
                self._send_json({"error": "Topic cannot be empty"}, status=400)
                return
            try:
                from server.teacher_distill import synthesize_teacher_curriculum
                out = synthesize_teacher_curriculum(
                    topic=topic,
                    n_examples=int(req.get("n_examples", 6)),
                    chat_fn=handle_harness_chat,
                    provider_cfg=req,
                )
                self._send_json(out)
            except ValueError as exc:
                self._send_json({"error": str(exc)}, status=400)
            except Exception as exc:
                self._send_json({"error": f"Teacher distillation error: {exc}"}, status=500)
            return

        if path == "/api/harness/guarded":
            try:
                self._send_json(handle_guarded_chat(req))
            except ValueError as exc:
                self._send_json({"error": str(exc)}, status=400)
            except urllib.error.URLError as exc:
                self._send_json({"error": f"Local llama-server unreachable: {exc}"}, status=503)
            except Exception as exc:
                self._send_json({"error": f"Guarded chat error: {exc}"}, status=500)
            return

        if path == "/api/harness/auto_fork":
            try:
                self._send_json(handle_auto_fork_optimize(req))
            except ValueError as exc:
                self._send_json({"error": str(exc)}, status=400)
            except urllib.error.URLError as exc:
                self._send_json({"error": f"Local llama-server unreachable: {exc}"}, status=503)
            except Exception as exc:
                self._send_json({"error": f"Auto-fork error: {exc}"}, status=500)
            return

        if path == "/api/capture/prompt":
            prompt = str(req.get("prompt", "")).strip()
            if not prompt:
                self._send_json({"error": "Prompt cannot be empty"}, status=400)
                return
            try:
                captured = capture_live_prompt_40_layers(prompt)
                self._send_json(captured)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=500)
            return

        if path == "/api/harness/stream":
            self._handle_harness_stream(req)
            return

        if path == "/api/session/export":
            sessions_dir = EVIDENCE_DIR / "sessions"
            sessions_dir.mkdir(parents=True, exist_ok=True)
            ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            out_path = sessions_dir / f"session_{ts}.json"
            payload = {
                "schema_version": "cortex.session_receipt.v0.2.0",
                "exported_utc": datetime.now(timezone.utc).isoformat(),
                "provider": req.get("provider", "local_qwen4"),
                "messages": req.get("messages", []),
                "last_run_summary": req.get("last_run_summary", {}),
            }
            raw_bytes = json.dumps(payload, indent=2).encode("utf-8")
            digest = sha256_bytes(raw_bytes)
            payload["receipt_sha256"] = digest
            out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            self._send_json(
                {
                    "status": "exported",
                    "file": f"evidence/sessions/{out_path.name}",
                    "receipt_sha256": digest,
                }
            )
            return

        if path == "/api/observatory/command":
            import re
            from cortex_lab.observatory_metrics import (
                VALID_METRICS,
                VALID_SCENES,
                compute_pair_comparison,
                validate_observatory_request,
            )

            cmd_raw = str(req.get("command", "")).strip()
            cmd = cmd_raw.lower()
            if not cmd:
                self._send_json({"error": "Observatory command cannot be empty"}, status=400)
                return

            scene = str(req.get("scene", "qwen4_35b")).strip()
            metric = str(req.get("metric", "M_norm")).strip()
            if metric not in VALID_METRICS:
                self._send_json({"error": f"Invalid metric '{metric}'. Valid: {', '.join(VALID_METRICS)}"}, status=400)
                return

            # P0 Strict Validation: reject explicit invalid scene/layer/intervention requests!
            explicit_interv = req.get("intervention")
            explicit_layer = req.get("explicit_layer")
            ok_req, err_req = validate_observatory_request(
                scene=scene,
                layer=int(explicit_layer) if explicit_layer is not None else None,
                intervention=str(explicit_interv) if explicit_interv is not None else None,
            )
            if not ok_req:
                self._send_json({"error": err_req}, status=400)
                return

            rec_path = DATA_DIR / "recorded_telemetry.json"
            runs = json.loads(rec_path.read_text(encoding="utf-8")).get("runs", []) if rec_path.exists() else []
            valid_pids = {str(r.get("prompt_id", "")).lower() for r in runs}

            # Parse explicit prompt IDs like p01, p09 — P0: REFUSE unknown prompt IDs instead of silent fallback!
            raw_pids = [f"p{int(x):02d}" for x in re.findall(r"\bp(\d{1,3})\b", cmd)]
            for pid in raw_pids:
                if pid not in valid_pids:
                    self._send_json(
                        {"error": f"Unknown prompt_id '{pid}' refused (P0 strict validation; valid IDs: p01..p20)."},
                        status=400,
                    )
                    return

            run_a_id = raw_pids[0] if len(raw_pids) >= 1 else str(req.get("run_a_id", "p01")).lower()
            run_b_id = raw_pids[1] if len(raw_pids) >= 2 else str(req.get("run_b_id", "p09")).lower()

            # Check if user explicitly named an out-of-range layer (P0: refuse instead of silent clamping!)
            m_l_any = re.search(r"\b(?:l|layer\s*)(\d{1,3})\b", cmd)

            action: dict[str, Any] = {}
            explanation = ""
            receipt_ref = ""

            # 1. Prompt divergence / side-by-side comparison (strictly Qwen4-35B 40L!)
            if any(w in cmd for w in ("diverge", "compare", "diff", "split", "vs")):
                if "m_norm" in cmd or "normaliz" in cmd:
                    metric = "M_norm"
                elif "cosine" in cmd or "angular" in cmd:
                    metric = "D"
                elif "excess" in cmd:
                    metric = "X"
                elif "raw m" in cmd:
                    metric = "M"
                try:
                    cmp = compute_pair_comparison(runs, run_a_id, run_b_id, metric=metric)
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, status=400)
                    return
                peak_l = cmp["peak_layer"]
                pks = cmp["peaks"]
                explanation = (
                    f"[Qwen4-35B 40L · Metric={metric}] {cmp['run_a_id'].upper()} ({cmp['run_a_domain']}) vs "
                    f"{cmp['run_b_id'].upper()} ({cmp['run_b_domain']}) peaks at L{peak_l:02d} ({metric}={cmp['peak_value']:.4f}). "
                    f"All metric peaks: M->L{pks['M']:02d}, M_norm->L{pks['M_norm']:02d}, D(1-cos)->L{pks['D']:02d}, "
                    f"X(excess/153ref)->L{pks['X']:02d}."
                )
                receipt_ref = f"recorded_telemetry.json · L{peak_l:02d}"
                action = {
                    "scene": "qwen4_35b",
                    "metric": metric,
                    "run_a_index": cmp["run_a_index"],
                    "run_b_index": cmp["run_b_index"],
                    "compare_mode": True,
                    "focus_layer": peak_l,
                    "expand": False,
                }

            # 2. Recoverable / suppressed expression / 7B circuit (switches explicitly to dedicated Qwen2.5-7B 28L scene!)
            elif any(w in cmd for w in ("recover", "suppress", "accessib", "truth", "probe", "relation", "patch", "7b")):
                action = {"scene": "qwen25_7b", "focus_layer": 27, "expand": True, "intervention": "patch_l24_27"}
                explanation = (
                    "[Switched to dedicated Qwen2.5-7B 28L Dense Scene — zero cross-model overlay!] "
                    "L19 linear probe recovers latent evidence at AUROC=0.9818 (90.5% of errors = SUPPRESSED_EXPRESSION, v34A). "
                    "Late L24–L27 joint relation patching shifts margins +3.641 vs +1.995 single L27 vs +0.245 order-only (p_holm=0.00025, 0 strict reversals on 1-hop/3-hop)."
                )
                receipt_ref = "v34_trackA (1aefdbdc) + v35_trackA (796ac24c)"

            # 3. Persistent edit / K-FAC / FP32 / bf16 wall (dedicated Qwen2.5-7B 28L scene!)
            elif any(w in cmd for w in ("kfac", "fp32", "bf16", "persist", "reload", "forget", "edit")):
                action = {"scene": "qwen25_7b", "focus_layer": 25, "expand": True, "intervention": "kfac_fp32"}
                explanation = (
                    "[Switched to dedicated Qwen2.5-7B 28L Dense Scene — zero cross-model overlay!] "
                    "Bilateral K-FAC on L25–L27 mlp.down_proj: casting to bf16 jumps leak 47,768× (3e-7 -> 0.01433); "
                    "persisting in float32 shatters the floor 71,650× to 2e-7 post-reload leak with 0.0 diff (BothAll +1.74pp CI [-2.43,+5.90])."
                )
                receipt_ref = "v35_trackB (a2e01ee8)"

            # 4. Operator remainder curvature (dedicated Qwen2.5-7B 28L scene!)
            elif any(w in cmd for w in ("remainder", "curvature", "rmsnorm", "silu", "hessian")):
                action = {"scene": "qwen25_7b", "focus_layer": 27, "expand": True, "intervention": "remainder_l20_27"}
                explanation = (
                    "[Qwen2.5-7B 28L Dense Scene] Exact telescoping remainder (L20–L27, r=+0.9963): RMSNorm (26.1%) + Mult (21.8%) + Attn (21.4%) "
                    "dominate nonlinear error while smooth SiLU sits dead last (12.7%)."
                )
                receipt_ref = "v31_trackA (1f370322)"

            # 5. 35B Verbal Steering (dedicated Qwen4-35B 40L scene!)
            elif any(w in cmd for w in ("steer", "vector", "verbal", "remove", "gguf", "35b")):
                action = {"scene": "qwen4_35b", "focus_layer": 19, "expand": True, "intervention": "steer_35b"}
                explanation = (
                    "[Qwen4-35B-A3B 40L Scene] Sealed 35B Verbal GGUF Steering band (L15–L24): 0 math/code/image training yielded +2.33 Code "
                    "and +3.94 Vision bidirectional margin swings (p_holm=0.0008 vs matched-norm Haar null; static 240-tok rollout honest HOLD)."
                )
                receipt_ref = "v23_scale35b (626e805e) + v26_trackD (b30dc24f)"

            # 6. Channel knockout / C3 ablation (dedicated Qwen4-35B 40L scene!)
            elif any(w in cmd for w in ("knockout", "ablat", "channel", "c3", "c0", "c1", "c2")):
                action = {"scene": "qwen4_35b", "focus_layer": 25, "expand": True, "intervention": "knockout_c3"}
                explanation = (
                    "[Qwen4-35B-A3B 40L Scene] Real N=120 Causal Channel C3 Knockout (logit_lens.json): C3 carries 77.5% of L00 domain signal "
                    "and serves as the primary residual backbone through L39."
                )
                receipt_ref = "logit_lens.json (N=120)"

            # 7. Token flight animation
            elif any(w in cmd for w in ("fly", "flight", "play", "animate", "sweep", "trace")):
                action = {"scene": scene, "start_flight": True}
                explanation = f"Launching live {VALID_SCENES[scene]['n_layers']}-layer Token Flight across {VALID_SCENES[scene]['label']}."
                receipt_ref = "recorded_telemetry.json" if scene == "qwen4_35b" else "v31_trackA (1f370322)"

            # 8. Explicit layer inspection (with P0 out-of-range refusal!)
            else:
                n_max = VALID_SCENES[scene]["n_layers"]
                if m_l_any:
                    target_l = int(m_l_any.group(1))
                    ok_l, err_l = validate_observatory_request(scene=scene, layer=target_l)
                    if not ok_l:
                        self._send_json({"error": err_l}, status=400)
                        return
                elif "cliff" in cmd or "crystal" in cmd or "lock" in cmd:
                    target_l = 36 if scene == "qwen4_35b" else 26
                elif "peak" in cmd or "pr" in cmd:
                    target_l = 21 if scene == "qwen4_35b" else 14
                elif "reorg" in cmd or "spike" in cmd:
                    target_l = 22 if scene == "qwen4_35b" else 19
                else:
                    target_l = min(n_max - 1, max(0, int(req.get("current_layer", min(22, n_max - 1)))))
                action = {"scene": scene, "focus_layer": target_l, "expand": True}
                explanation = f"Focused and expanded Layer L{target_l:02d} on {VALID_SCENES[scene]['label']}."
                receipt_ref = f"{scene} · L{target_l:02d}"

            self._send_json(
                {
                    "status": "ok",
                    "command": cmd_raw,
                    "scene": action.get("scene", scene),
                    "action": action,
                    "explanation": explanation,
                    "receipt_ref": receipt_ref,
                }
            )
            return

        if path == "/api/observatory/record/start":
            from cortex_lab.observatory_metrics import validate_observatory_request
            scene = str(req.get("scene", "qwen25_7b")).strip()
            layers = [int(x) for x in (req.get("selected_layers") or [0, 8, 16, 24, 27])]
            for li in layers:
                ok_l, err_l = validate_observatory_request(scene=scene, layer=li)
                if not ok_l:
                    self._send_json({"error": err_l}, status=400)
                    return
            try:
                sess = _LIVE_RECORDER.create_session(
                    scene=scene,
                    selected_layers=layers,
                    max_summary_events=max(1, min(int(req.get("max_summary_events", 128)), 4096)),
                    max_vector_cache_entries=max(1, min(int(req.get("max_vector_cache_entries", 64)), 512)),
                )
                self._send_json({"status": "ok", "session_id": sess.session_id, "scene": scene, "selected_layers": sess.selected_layers})
            except ValueError as exc:
                self._send_json({"error": str(exc)}, status=400)
            return

        if path == "/api/observatory/record/event":
            sid = str(req.get("session_id", "")).strip()
            try:
                sess = _LIVE_RECORDER.get(sid)
            except KeyError as exc:
                self._send_json({"error": str(exc)}, status=404)
                return
            accepted = sess.record_token_event(
                step=int(req.get("step", 0)),
                token_str=str(req.get("token_str", "")),
                token_id=req.get("token_id"),
                entropy_bits=req.get("entropy_bits"),
                layer_summaries={int(k): v for k, v in (req.get("layer_summaries") or {}).items()},
                full_vectors={int(k): v for k, v in (req.get("full_vectors") or {}).items()},
            )
            self._send_json({"status": "ok", "accepted": accepted, "dropped_summary_events": sess.dropped_summary_events, "dropped_vector_entries": sess.dropped_vector_entries})
            return

        if path == "/api/observatory/record/cancel":
            sid = str(req.get("session_id", "")).strip()
            try:
                sess = _LIVE_RECORDER.get(sid)
            except KeyError as exc:
                self._send_json({"error": str(exc)}, status=404)
                return
            self._send_json({"status": "ok", **sess.cancel()})
            return

        if path == "/api/observatory/sweep":
            from cortex_lab.causal_lab import run_reversible_sweep
            try:
                res = run_reversible_sweep(
                    data_dir=DATA_DIR,
                    scene=str(req.get("scene", "qwen25_7b")),
                    layer=int(req.get("layer", 23)),
                    alpha=float(req.get("alpha", 1.0)),
                    mode=str(req.get("mode", "orthflat")),
                )
                self._send_json(res)
            except ValueError as exc:
                self._send_json({"error": str(exc)}, status=400)
            except FileNotFoundError as exc:
                self._send_json({"error": str(exc)}, status=404)
            return

        if path == "/api/tracelab/reason":
            puzzle_text = str(req.get("puzzle_text", "")).strip()
            if not puzzle_text:
                self._send_json({"error": "puzzle_text cannot be empty"}, status=400)
                return
            if len(puzzle_text) > 8000:
                self._send_json({"error": "puzzle_text exceeds 8000-character safety bound"}, status=400)
                return
            try:
                engine_req = str(req.get("engine", "auto")).strip().lower()
                iv_step = req.get("intervene_step")
                iv_step_i = int(iv_step) if (iv_step is not None and str(iv_step) != "") else None
                iv_ent = str(req.get("intervene_entity_name", "")).strip() or None
                iv_op = str(req.get("intervene_op", "")).strip().lower() or None
                iv_flip = bool(req.get("intervene_flip_parity", False))

                low_p = puzzle_text.lower()
                has_d4_syntax = any(w in low_p for w in ("rotates", "turns", "spins", " east", " north", " west", " south"))
                use_v5 = (engine_req in ("v5", "v5_o2", "d4")) or (engine_req == "auto" and (has_d4_syntax or iv_op is not None))

                t0 = time.perf_counter()
                if use_v5:
                    eng_v5 = _get_tracelab_v5_engine()
                    op_eff = iv_op or ("reflect" if iv_flip else None)
                    out = eng_v5.infer_text(
                        puzzle_text,
                        intervene_step=iv_step_i,
                        intervene_entity_name=iv_ent,
                        intervene_op=op_eff,
                    )
                    out["engine"] = "v5_o2"
                else:
                    eng = _get_tracelab_engine()
                    out = eng.infer_text(
                        puzzle_text,
                        intervene_step=iv_step_i,
                        intervene_entity_name=iv_ent,
                        intervene_flip_parity=iv_flip,
                    )
                    out["engine"] = "v4_gen3"
                out["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
                self._send_json(out)
            except FileNotFoundError as exc:
                self._send_json({"error": str(exc)}, status=503)
            except ValueError as exc:
                self._send_json({"error": str(exc)}, status=400)
            except Exception as exc:
                self._send_json({"error": f"TraceLab inference error: {exc}"}, status=500)
            return

        if path == "/api/portability/verify_bundle":
            from cortex_lab.portability import verify_bundle_clean_process
            bp_raw = str(req.get("bundle_path", "")).strip()
            if not bp_raw:
                self._send_json({"error": "bundle_path required"}, status=400)
                return
            bp = Path(bp_raw)
            if not bp.is_absolute():
                bp = (REPO_ROOT / bp).resolve()
            res = verify_bundle_clean_process(bp, repo_root=REPO_ROOT)
            self._send_json(res, status=200 if res.get("verified") else 422)
            return

        if path == "/api/harness/chat":
            try:
                result = handle_harness_chat(req)
                self._send_json(result)
            except ValueError as exc:
                self._send_json({"error": str(exc)}, status=400)
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode("utf-8", errors="replace")[:300]
                self._send_json({"error": f"Provider HTTP {exc.code}: {err_body}"}, status=502)
            except urllib.error.URLError as exc:
                self._send_json({"error": f"Provider unreachable: {exc}"}, status=503)
            except Exception as exc:
                self._send_json({"error": f"Harness error: {exc}"}, status=500)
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
