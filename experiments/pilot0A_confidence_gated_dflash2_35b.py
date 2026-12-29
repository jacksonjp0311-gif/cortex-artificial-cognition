"""
CORTEX v83.0 Phase 0A Falsification Pilot: Confidence-Gated, Tree-Split & Hybrid
DFlash-2 Speculative Horizon Sweep on Live 35B Qwen4-35B-A3B-CORTEX-v2.

Tests across 8 balanced workloads (4 Low-Entropy: Math, Code, Formal, JSON;
4 High-Entropy: Open Architecture Essay, Systems Tradeoff Prose, Conceptual
Explanation, Multi-Turn Follow-up) on the exact same power state.
Zero GPU memory allocated by Python (HIP/CUDA/ROCR_VISIBLE_DEVICES = "-1").
"""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import time
import urllib.request
from typing import Any

os.environ["HIP_VISIBLE_DEVICES"] = "-1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["ROCR_VISIBLE_DEVICES"] = "-1"

import numpy as np

REPO = pathlib.Path(__file__).resolve().parent.parent
LLAMA_EXE = pathlib.Path(r"C:\Users\jacks\peg-public\runtime\llama-qwen4-b12977\llama-server.exe")
HOST_GGUF = pathlib.Path(r"C:\Users\jacks\.gemini\antigravity\scratch\qwen4-cortex-v2\hf_release\gguf\Qwen4-35B-A3B-CORTEX-v2-Q4_K_M-00001-of-00003.gguf")
DFLASH_Q8 = pathlib.Path(r"C:\Users\jacks\PEGASUS\models\drafts\dflash2-Qwen4-35B-A3B-Q8_0.gguf")
PORT = 18799
OUT_PATH = REPO / "data" / "pilot0A_confidence_gated_dflash2_35b.json"

SYS_PROMPT = (
    "You are a precision systems and mathematics assistant. Respond clearly and directly. "
    "Never use em dashes or en dashes. "
    + ("Immutable context block for prefix cache verification. " * 20)
)

WORKLOADS: list[dict[str, Any]] = [
    # 4 Low-Entropy Constrained Manifolds
    {
        "id": "math",
        "regime": "low_entropy",
        "max_tokens": 160,
        "messages": [
            {"role": "system", "content": SYS_PROMPT},
            {"role": "user", "content": "Derive step by step the exact eigenvalues and orthonormal eigenvectors of [[5, 2], [2, 2]], verifying trace and determinant."},
        ],
    },
    {
        "id": "code",
        "regime": "low_entropy",
        "max_tokens": 160,
        "messages": [
            {"role": "system", "content": SYS_PROMPT},
            {"role": "user", "content": "Write a concise Python function computing radix-2 Cooley-Tukey FFT and a 3-line Parseval energy conservation assertion."},
        ],
    },
    {
        "id": "formal",
        "regime": "low_entropy",
        "max_tokens": 150,
        "messages": [
            {"role": "system", "content": SYS_PROMPT},
            {"role": "user", "content": "Prove formally that for every odd integer n = 2k + 1, 3n + 1 is strictly even and (3n + 1)/2 is an integer, checking n = 77031."},
        ],
    },
    {
        "id": "json_receipt",
        "regime": "low_entropy",
        "max_tokens": 140,
        "messages": [
            {"role": "system", "content": SYS_PROMPT},
            {"role": "user", "content": "Output only a valid JSON object for a symmetric Fabry-Perot cavity with R1=0.40, R2=0.40, L=0.60, g1=-0.5, g2=-0.5, g1_g2=0.25, stable=true, fsr_mhz=249.83."},
        ],
    },
    # 4 High-Entropy Open Branching Manifolds
    {
        "id": "open_arch",
        "regime": "high_entropy",
        "max_tokens": 160,
        "messages": [
            {"role": "system", "content": SYS_PROMPT},
            {"role": "user", "content": "How would you improve or fix a tri-species local AI operating system running on unified memory across GPU, CPU, and NPU?"},
        ],
    },
    {
        "id": "open_tradeoffs",
        "regime": "high_entropy",
        "max_tokens": 160,
        "messages": [
            {"role": "system", "content": SYS_PROMPT},
            {"role": "user", "content": "Discuss the architectural tradeoffs between local-first sovereign cognitive assistants and centralized cloud reasoning models over the next five years."},
        ],
    },
    {
        "id": "open_concept",
        "regime": "high_entropy",
        "max_tokens": 160,
        "messages": [
            {"role": "system", "content": SYS_PROMPT},
            {"role": "user", "content": "Explain intuitively why cellular sheaf cohomology and parallel transport holonomy offer a stronger hallucination signal than raw token entropy."},
        ],
    },
    {
        "id": "multiturn",
        "regime": "high_entropy",
        "max_tokens": 150,
        "messages": [
            {"role": "system", "content": SYS_PROMPT},
            {"role": "user", "content": "How would you improve or fix a tri-species local AI operating system running on unified memory across GPU, CPU, and NPU?"},
            {"role": "assistant", "content": "Focus on three bottlenecks: unified LPDDR5X memory bandwidth contention, speculative acceptance drop on high-entropy prose, and closing the feedback loop between epistemic critic signals and the hardware power governor."},
            {"role": "user", "content": "Which single change gives the fastest measurable latency reduction without risking weight degradation, and why?"},
        ],
    },
]

CONFIGS: list[dict[str, Any]] = [
    {"name": "Plain_K0", "spec_type": "none", "k_max": 0, "p_min": 0.0, "p_split": 0.10, "extra": []},
    {"name": "DFlash2_K3_pmin0.00_v89", "spec_type": "draft-dflash2", "k_max": 3, "p_min": 0.00, "p_split": 0.10, "extra": []},
    {"name": "DFlash2_K3_pmin0.25", "spec_type": "draft-dflash2", "k_max": 3, "p_min": 0.25, "p_split": 0.10, "extra": []},
    {"name": "DFlash2_K3_pmin0.45", "spec_type": "draft-dflash2", "k_max": 3, "p_min": 0.45, "p_split": 0.10, "extra": []},
    {"name": "DFlash2_K3_pmin0.65", "spec_type": "draft-dflash2", "k_max": 3, "p_min": 0.65, "p_split": 0.10, "extra": []},
    {"name": "DFlash2_K4_pmin0.45", "spec_type": "draft-dflash2", "k_max": 4, "p_min": 0.45, "p_split": 0.10, "extra": []},
    {"name": "DFlash2_K5_pmin0.55", "spec_type": "draft-dflash2", "k_max": 5, "p_min": 0.55, "p_split": 0.10, "extra": []},
    {"name": "DFlash2_K3_pmin0.00_psplit0.00", "spec_type": "draft-dflash2", "k_max": 3, "p_min": 0.00, "p_split": 0.00, "extra": []},
    {"name": "DFlash2_K3_pmin0.00_psplit0.25", "spec_type": "draft-dflash2", "k_max": 3, "p_min": 0.00, "p_split": 0.25, "extra": []},
    {"name": "DFlash2_K3_ctkd_f16", "spec_type": "draft-dflash2", "k_max": 3, "p_min": 0.00, "p_split": 0.10, "extra": ["-ctkd", "f16", "-ctvd", "f16"]},
    {"name": "Cascade_ngram_then_dflash2_K3", "spec_type": "ngram-cache,draft-dflash2", "k_max": 3, "p_min": 0.00, "p_split": 0.10, "extra": []},
    {"name": "Cascade_dflash2_then_ngram_K3", "spec_type": "draft-dflash2,ngram-cache", "k_max": 3, "p_min": 0.00, "p_split": 0.10, "extra": []},
    {"name": "DFlash2_K2_pmin0.00", "spec_type": "draft-dflash2", "k_max": 2, "p_min": 0.00, "p_split": 0.10, "extra": []},
    {"name": "DFlash2_K1_pmin0.00", "spec_type": "draft-dflash2", "k_max": 1, "p_min": 0.00, "p_split": 0.10, "extra": []},
]


def _gpu_env() -> dict[str, str]:
    env = dict(os.environ)
    for k in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        env.pop(k, None)
    return env


def _wait_health(proc: subprocess.Popen[Any], timeout_s: float = 90.0) -> bool:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=1.5) as r:
                if json.loads(r.read()).get("status") == "ok":
                    return True
        except Exception:
            pass
        time.sleep(0.3)
    return False


def _embed(text: str) -> np.ndarray:
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/embedding",
        data=json.dumps({"content": text, "id_slot": 1}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.loads(r.read().decode("utf-8"))
    emb = data[0]["embedding"]
    if isinstance(emb[0], list):
        emb = emb[0]
    return np.asarray(emb[:2048], dtype=np.float32)


def _chat(messages: list[dict[str, str]], max_tokens: int) -> dict[str, Any]:
    body = {
        "model": "qwen4",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "id_slot": 0,
        "cache_prompt": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        d = json.loads(r.read().decode("utf-8"))
    tm = d.get("timings") or {}
    dn = int(tm.get("draft_n") or 0)
    da = int(tm.get("draft_n_accepted") or 0)
    return {
        "cache_n": int(tm.get("cache_n") or 0),
        "prompt_n": int(tm.get("prompt_n") or 0),
        "prompt_tps": round(float(tm.get("prompt_per_second") or 0.0), 2),
        "decode_tps": round(float(tm.get("predicted_per_second") or 0.0), 2),
        "pred_n": int(tm.get("predicted_n") or 0),
        "draft_n": dn,
        "draft_acc": da,
        "alpha": round(da / dn, 4) if dn > 0 else 0.0,
    }


def run_config(cfg: dict[str, Any], plain_emb: np.ndarray | None) -> tuple[dict[str, Any], np.ndarray | None]:
    cmd = [
        str(LLAMA_EXE),
        "-m", str(HOST_GGUF),
        "--port", str(PORT),
        "--host", "127.0.0.1",
        "-ngl", "99",
        "-c", "16384",
        "-np", "2",
        "--kv-unified",
        "--no-reasoning-preserve",
        "--load-mode", "none",
        "-ctk", "f16",
        "-ctv", "f16",
        "-b", "2048",
        "-ub", "512",
        "-t", "8",
        "-tb", "8",
        "--flash-attn", "on",
        "--cache-reuse", "256",
        "--override-kv", "qwen4exp.attention.indexer.top_k=int:256",
        "--embeddings",
        "--pooling", "last",
        "--embd-normalize", "-1",
    ]
    if cfg["spec_type"] != "none":
        cmd.extend([
            "--spec-type", cfg["spec_type"],
            "--spec-draft-model", str(DFLASH_Q8),
            "--spec-draft-n-max", str(cfg["k_max"]),
            "--spec-draft-p-min", f"{cfg['p_min']:.2f}",
            "--spec-draft-p-split", f"{cfg['p_split']:.2f}",
        ])
    cmd.extend(cfg.get("extra") or [])

    log_path = REPO / "data" / f"pilot0A_{cfg['name']}.log"
    with open(log_path, "w", encoding="utf-8") as lf:
        proc = subprocess.Popen(
            cmd,
            stdout=lf,
            stderr=subprocess.STDOUT,
            env=_gpu_env(),
            creationflags=0x08000000,
        )
    try:
        if not _wait_health(proc):
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-600:]
            return {"name": cfg["name"], "ok": False, "error": f"boot_failed: {tail}"}, plain_emb

        # Warmup 1 short call
        _chat([{"role": "user", "content": "Say ok."}], 8)

        wl_res: dict[str, Any] = {}
        for w in WORKLOADS:
            wl_res[w["id"]] = _chat(w["messages"], w["max_tokens"])

        # Slot-1 geometry check AFTER chat workloads
        emb = _embed("Verify Slot-1 2048-d hidden-state geometry invariance.")
        slot1_cos = 1.0
        if plain_emb is None:
            plain_emb = emb
        else:
            slot1_cos = float(np.dot(emb, plain_emb) / (np.linalg.norm(emb) * np.linalg.norm(plain_emb) + 1e-12))

        low_tps = [wl_res[w["id"]]["decode_tps"] for w in WORKLOADS if w["regime"] == "low_entropy"]
        hi_tps = [wl_res[w["id"]]["decode_tps"] for w in WORKLOADS if w["regime"] == "high_entropy"]
        low_alp = [wl_res[w["id"]]["alpha"] for w in WORKLOADS if w["regime"] == "low_entropy"]
        hi_alp = [wl_res[w["id"]]["alpha"] for w in WORKLOADS if w["regime"] == "high_entropy"]
        mt = wl_res["multiturn"]
        mt_hit = round(100.0 * mt["cache_n"] / max(1, mt["cache_n"] + mt["prompt_n"]), 2)

        summary = {
            "name": cfg["name"],
            "ok": True,
            "spec_type": cfg["spec_type"],
            "k_max": cfg["k_max"],
            "p_min": cfg["p_min"],
            "p_split": cfg["p_split"],
            "extra": cfg.get("extra") or [],
            "mean_all_tps": round(float(np.mean(low_tps + hi_tps)), 2),
            "mean_low_entropy_tps": round(float(np.mean(low_tps)), 2),
            "mean_high_entropy_tps": round(float(np.mean(hi_tps)), 2),
            "mean_low_alpha": round(float(np.mean(low_alp)), 4),
            "mean_high_alpha": round(float(np.mean(hi_alp)), 4),
            "multiturn_kv_hit_pct": mt_hit,
            "slot1_cos_vs_plain": round(slot1_cos, 6),
            "workloads": wl_res,
        }
        print(
            f"[0A] {cfg['name']:32s} | all={summary['mean_all_tps']:6.2f} | "
            f"lowE={summary['mean_low_entropy_tps']:6.2f} (a={summary['mean_low_alpha']:.3f}) | "
            f"hiE={summary['mean_high_entropy_tps']:6.2f} (a={summary['mean_high_alpha']:.3f}) | "
            f"kv={mt_hit:5.1f}% | cos={slot1_cos:.6f}",
            flush=True,
        )
        return summary, plain_emb
    finally:
        try:
            proc.terminate()
            proc.wait(timeout=10)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        try:
            log_path.unlink(missing_ok=True)
        except Exception:
            pass
        time.sleep(1.5)


def main() -> None:
    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    plain_emb: np.ndarray | None = None
    for cfg in CONFIGS:
        res, plain_emb = run_config(cfg, plain_emb)
        results.append(res)
    payload = {
        "pilot": "Pilot_0A_Confidence_Gated_DFlash2_35B",
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "results": results,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"SAVED {OUT_PATH} in {payload['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
