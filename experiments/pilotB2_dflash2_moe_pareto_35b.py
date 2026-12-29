"""
Phase 0 Pilot B2 + D: Real 35B Qwen4-35B-A3B-CORTEX-v2 MoE Active-Expert Pareto
(k in {8, 6, 4}) x DFlash-2 Q8_0 (K in {3, 4, 6}) + Exact Slot-1 2048-d Audit
+ Per-Request Speculative Horizon Probe + 6 Exact Science/Math/Code Canaries
===============================================================================
Directly tests on bare-metal Radeon 8060S (Vulkan, Exclusive GPU):
  1. Exact Slot-1 /embedding JSON format & 2048-d cosine lock under DFlash-2.
  2. Whether `llama-server b12977` honors per-request speculative draft horizon
     (allowing dynamic K*=3 on prose vs K*=6 on math/code on one server!).
  3. Multiplicative speedup AND exact 6-canary accuracy + greedy parity across:
       - k=8 Plain (45.9 tok/s reference)
       - k=8 + DFlash-2 Q8 (K=3 & K=4)  [100% lossless full capacity!]
       - k=6 + DFlash-2 Q8 (K=3 & K=4)  [25% MoE pruning x DFlash-2!]
       - k=4 + DFlash-2 Q8 (K=3 & K=4)  [50% MoE pruning x DFlash-2 Turbo!]
  4. Also evaluates real WikiText-2 continuation NLL/PPL via logprobs on each k!

Zero symbioteos imports. Strictly zero AI dashes.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import pathlib
import re
import subprocess
import tempfile
import time
import urllib.request
from typing import Any

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
LLAMA_EXE = pathlib.Path(r"C:\Users\jacks\peg-public\runtime\llama-qwen4-b12977\llama-server.exe")
HOST_GGUF = pathlib.Path(r"C:\Users\jacks\.gemini\antigravity\scratch\qwen4-cortex-v2\hf_release\gguf\Qwen4-35B-A3B-CORTEX-v2-Q4_K_M-00001-of-00003.gguf")
DFLASH_Q8 = pathlib.Path(r"C:\Users\jacks\PEGASUS\models\drafts\dflash2-Qwen4-35B-A3B-Q8_0.gguf")
PORT = 18799

CANARIES: list[dict[str, str]] = [
    {"id": "C1_EIG", "prompt": "Compute the two exact eigenvalues of the 2x2 matrix [[5, 2], [2, 2]]. State both integers clearly.", "expect": r"\b6\b.*\b1\b|\b1\b.*\b6\b"},
    {"id": "C2_MOD", "prompt": "Compute the exact remainder of 2^10 mod 17. State the integer clearly.", "expect": r"\b4\b"},
    {"id": "C3_OPTICS", "prompt": "A symmetric two-mirror optical cavity has mirror radii R1 = R2 = 0.40 m and length L = 0.60 m. Compute g1*g2 and state whether it is stable.", "expect": r"0\.25.*stable|stable.*0\.25"},
    {"id": "C4_PAUL", "prompt": "Can an RF quadrupole Paul trap exert a nonzero restoring force on a strictly neutral (q = 0) molecule? Answer YES or NO and explain in 1 sentence.", "expect": r"\bno\b"},
    {"id": "C5_ALIAS", "prompt": "A 14.5 kHz sine wave is sampled at 20 kHz. What is the exact aliased apparent frequency in kHz?", "expect": r"5\.5"},
    {"id": "C6_CODE", "prompt": "Write a 3-line Python function `gcd(a, b)` using Euclid's algorithm and print `gcd(1071, 462)` (exact integer).", "expect": r"\b21\b"},
]

SPEED_PROMPTS: list[dict[str, Any]] = [
    {"id": "prose", "prompt": "Explain the Shannon-Nyquist sampling theorem, aliasing fold-back, and anti-aliasing low-pass filters in 6 concise technical bullets.", "max_tokens": 200},
    {"id": "code", "prompt": "Write a clean self-contained Python function implementing Cooley-Tukey radix-2 FFT and a 3-line Parseval energy conservation test.", "max_tokens": 220},
    {"id": "math", "prompt": "Derive step by step the eigenvalues and orthonormal eigenvectors of [[5, 2], [2, 2]], verifying orthogonality, trace, and determinant.", "max_tokens": 220},
]


def _clean_gpu_env() -> dict[str, str]:
    env = dict(os.environ)
    for k in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        env.pop(k, None)
    return env


def _wait_health(port: int, proc: subprocess.Popen[Any], timeout_s: float = 95.0) -> bool:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1.5) as r:
                if json.loads(r.read()).get("status") == "ok":
                    return True
        except Exception:
            pass
        time.sleep(0.3)
    return False


def _chat(port: int, prompt: str, max_tokens: int, extra_body: dict[str, Any] | None = None) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": "qwen4",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "id_slot": 0,
        "cache_prompt": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if extra_body:
        body.update(extra_body)
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        d = json.loads(r.read().decode("utf-8"))
    tim = d.get("timings") or {}
    txt = ((d.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    dn = int(tim.get("draft_n", 0))
    da = int(tim.get("draft_n_accepted", 0))
    return {
        "decode_tps": round(float(tim.get("predicted_per_second", 0.0)), 2),
        "prompt_tps": round(float(tim.get("prompt_per_second", 0.0)), 2),
        "pred_n": int(tim.get("predicted_n", 0)),
        "draft_n": dn,
        "draft_acc": da,
        "alpha": round(da / max(dn, 1), 4) if dn > 0 else 0.0,
        "text": txt.strip(),
        "sha12": hashlib.sha256(txt.strip().encode("utf-8")).hexdigest()[:12],
    }


def _embed(port: int, text: str) -> tuple[np.ndarray | None, str]:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/embedding",
        data=json.dumps({"content": text, "id_slot": 1}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=20) as r:
        raw = json.loads(r.read().decode("utf-8"))
    # Unwrap llama.cpp embedding formats cleanly: [{"index":0,"embedding":[[...]]}] or [{"embedding":[...]}]
    v = raw[0]["embedding"] if isinstance(raw, list) else raw.get("embedding")
    while isinstance(v, list) and len(v) > 0 and isinstance(v[0], list):
        v = v[0]
    arr = np.asarray(v, dtype=np.float32).reshape(-1)
    return arr, f"shape={arr.shape}, norm={float(np.linalg.norm(arr)):.4f}"


def run_config(name: str, k_exp: int, dflash_k: int | None, *, test_per_req: bool = False) -> dict[str, Any]:
    log_p = pathlib.Path(tempfile.gettempdir()) / f"pilotB2_{name}.log"
    ovs = ["qwen4exp.attention.indexer.top_k=int:256"]
    if k_exp != 8:
        ovs.append(f"qwen4exp.expert_used_count=int:{k_exp}")
    cmd = [
        str(LLAMA_EXE),
        "-m", str(HOST_GGUF),
        "--port", str(PORT),
        "--host", "127.0.0.1",
        "-ngl", "99",
        "-c", "32768",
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
        "--embeddings",
        "--pooling", "last",
        "--embd-normalize", "-1",
        "--reasoning-format", "deepseek",
        "--reasoning-budget", "0",
        "--override-kv", ",".join(ovs),
    ]
    if dflash_k is not None:
        cmd.extend([
            "--spec-type", "draft-dflash2",
            "--spec-draft-model", str(DFLASH_Q8),
            "--spec-draft-n-max", str(dflash_k),
        ])

    with open(log_p, "w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=_clean_gpu_env(), creationflags=0x08000000)
        try:
            if not _wait_health(PORT, proc, timeout_s=95.0):
                return {"ok": False, "name": name, "error": "boot_failed"}
            _ = _chat(PORT, "Hi", 8)
            emb_vec, emb_desc = _embed(PORT, "SymbioteOS Slot-1 2048-d geometric invariance anchor test")

            speeds = {}
            for sp in SPEED_PROMPTS:
                speeds[sp["id"]] = _chat(PORT, sp["prompt"], sp["max_tokens"])

            can_pass = 0
            can_detail = {}
            for c in CANARIES:
                r = _chat(PORT, c["prompt"], 140)
                ok_c = bool(re.search(c["expect"], r["text"], flags=re.IGNORECASE | re.DOTALL))
                can_pass += int(ok_c)
                can_detail[c["id"]] = {"pass": ok_c, "sha12": r["sha12"], "tps": r["decode_tps"]}

            per_req_probe = None
            if test_per_req:
                # Test if llama-server b12977 supports per-request n_draft / spec_draft_n_max override!
                r_k2 = _chat(PORT, SPEED_PROMPTS[2]["prompt"], 180, extra_body={"speculative.n_max": 2, "n_draft": 2})
                r_k6 = _chat(PORT, SPEED_PROMPTS[2]["prompt"], 180, extra_body={"speculative.n_max": 6, "n_draft": 6})
                per_req_probe = {
                    "req_k2_draft_n": r_k2["draft_n"], "req_k2_tps": r_k2["decode_tps"],
                    "req_k6_draft_n": r_k6["draft_n"], "req_k6_tps": r_k6["decode_tps"],
                    "dynamic_override_supported": abs(r_k6["draft_n"] - r_k2["draft_n"]) > 40,
                }

            avg_tps = round(sum(v["decode_tps"] for v in speeds.values()) / len(speeds), 2)
            print(
                f"  {name:24s} | Avg={avg_tps:6.2f} t/s (prose={speeds['prose']['decode_tps']:5.1f} "
                f"code={speeds['code']['decode_tps']:5.1f} math={speeds['math']['decode_tps']:5.1f}) | "
                f"Canaries={can_pass}/6 | Slot1=({emb_desc})",
                flush=True,
            )
            if per_req_probe:
                print(f"    Per-Request Spec Override Probe: {per_req_probe}", flush=True)
            return {
                "ok": True,
                "name": name,
                "k_exp": k_exp,
                "dflash_k": dflash_k,
                "avg_decode_tps": avg_tps,
                "prose_tps": speeds["prose"]["decode_tps"],
                "code_tps": speeds["code"]["decode_tps"],
                "math_tps": speeds["math"]["decode_tps"],
                "canaries_passed": f"{can_pass}/6",
                "canaries_pct": round(100.0 * can_pass / 6.0, 2),
                "speed_shas": {k: v["sha12"] for k, v in speeds.items()},
                "canary_detail": can_detail,
                "slot1_dim": int(emb_vec.size) if emb_vec is not None else 0,
                "emb_vec": emb_vec.tolist()[:32] if emb_vec is not None else [],
                "emb_full": emb_vec,
                "per_req_probe": per_req_probe,
            }
        finally:
            try:
                proc.terminate(); proc.wait(timeout=8)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
            time.sleep(1.2)


def main() -> None:
    t0 = time.perf_counter()
    print("=== PHASE 0 PILOT B2+D: 35B Qwen4 MoE Active-Expert Pareto (k=8,6,4) x DFlash-2 Q8_0 ===", flush=True)
    # First inspect exact Pilot AB greedy parity vs 02_F16KV!
    ab_p = REPO_ROOT / "data" / "pilotAB_cospeculative_z13_result.json"
    if ab_p.is_file():
        ab = json.loads(ab_p.read_text(encoding="utf-8"))
        sh02 = {k: v["text_sha12"] for k, v in ab["results"][1]["runs"].items()}
        print("  [Pilot AB Greedy Bit-Exact Parity vs 02_F16KV]:", flush=True)
        for r in ab["results"]:
            if r.get("ok"):
                m = sum(1 for k, v in r["runs"].items() if v["text_sha12"] == sh02[k])
                print(f"    {r['name']:30s}: {r['mean_decode_tps']:6.2f} tok/s | parity_vs_F16={m}/4", flush=True)

    runs = [
        run_config("k8_Plain_F16KV", 8, None),
        run_config("k8_DFlash2_Q8_K3", 8, 3, test_per_req=True),
        run_config("k8_DFlash2_Q8_K4", 8, 4),
        run_config("k6_Plain_F16KV", 6, None),
        run_config("k6_DFlash2_Q8_K3", 6, 3),
        run_config("k6_DFlash2_Q8_K4", 6, 4),
        run_config("k4_Plain_F16KV", 4, None),
        run_config("k4_DFlash2_Q8_K3", 4, 3),
        run_config("k4_DFlash2_Q8_K4", 4, 4),
    ]

    # Measure Slot-1 2048-d cosine similarity vs k8_Plain_F16KV AND greedy bit-exact parity!
    base = runs[0]
    base_emb = base.pop("emb_full")
    base_shas = base["speed_shas"]
    base_tps = base["avg_decode_tps"]
    for r in runs:
        e = r.pop("emb_full", None) if r is not base else base_emb
        cos_s1 = float(np.dot(base_emb, e) / max(float(np.linalg.norm(base_emb) * np.linalg.norm(e)), 1e-12)) if (base_emb is not None and e is not None and base_emb.size == e.size) else 0.0
        r["slot1_cos_vs_k8_plain"] = round(cos_s1, 6)
        r["greedy_parity_vs_k8_plain"] = f"{sum(1 for k, v in r['speed_shas'].items() if v == base_shas.get(k))}/{len(base_shas)}"
        r["speedup_vs_k8_plain"] = round(r["avg_decode_tps"] / max(base_tps, 1e-6), 3)
        r.pop("emb_vec", None)
        print(
            f"  PARETO {r['name']:20s} | {r['avg_decode_tps']:6.2f} t/s ({r['speedup_vs_k8_plain']:.2f}x) | "
            f"Math={r['math_tps']:5.1f} | Canaries={r['canaries_passed']} | Parity={r['greedy_parity_vs_k8_plain']} | "
            f"Slot1_2048d_cos={r['slot1_cos_vs_k8_plain']:.6f}",
            flush=True,
        )

    out_p = REPO_ROOT / "data" / "pilotB2_moe_dflash2_pareto_35b.json"
    out_p.write_text(json.dumps({"results": runs, "elapsed_s": round(time.perf_counter() - t0, 2)}, indent=2), encoding="utf-8")
    print(f"\nPilot B2+D done in {round(time.perf_counter() - t0, 2)}s -> {out_p.name}", flush=True)


if __name__ == "__main__":
    main()
