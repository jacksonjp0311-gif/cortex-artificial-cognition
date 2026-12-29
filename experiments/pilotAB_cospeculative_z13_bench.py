"""
Phase 0 Pilots A & B: Bare-Metal Z13 Co-Speculative, F16-KV QSA & Zipfian-MoE
Horizon Curve (K = 2, 3, 4, 6) on Live Qwen4-35B-A3B-CORTEX-v2 (Radeon 8060S)
==============================================================================
Measures EXACT real hardware decode tok/s, prompt eval tok/s, multi-turn KV
cache hit rate (cache_n / prompt_n), greedy bit-exact SHA-256 parity, and
Slot-1 2048-d embedding lock across:
  - Baseline v88 (q8_0 KV, -ub 256, Slot-0 keepalive thrash)
  - F16 KV + top_k=256 + -ub 512/1024 + --cache-reuse 256 + --backend-sampling
  - Zero-VRAM ngram-mod
  - Qwen3.5-0.8B-Q4_K_M autoregressive draft (K=3)
  - DFlash-2 Q4_K_M (229 MB) parallel block-diffusion draft across K in {2, 3, 4, 6}
  - DFlash-2 Q8_0 (411 MB) parallel block-diffusion draft across K in {2, 3, 4, 6}
  - DFlash-2 Q4 + ngram-mod hybrid!

Zero symbioteos imports. Strictly zero AI dashes.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import subprocess
import tempfile
import time
import urllib.request
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
LLAMA_EXE = pathlib.Path(r"C:\Users\jacks\peg-public\runtime\llama-qwen4-b12977\llama-server.exe")
HOST_GGUF = pathlib.Path(r"C:\Users\jacks\.gemini\antigravity\scratch\qwen4-cortex-v2\hf_release\gguf\Qwen4-35B-A3B-CORTEX-v2-Q4_K_M-00001-of-00003.gguf")
DRAFTS_DIR = pathlib.Path(r"C:\Users\jacks\PEGASUS\models\drafts")
PORT = 18799

SYS_PROMPT = (
    "You are a precision scientific and systems engineering assistant. "
    "Respond concisely with exact mathematical formulas, verified equations, and clean code when requested. "
    "Never emit em dashes or en dashes. "
    + ("Protocol anchor clause for multi-turn KV prefix stability verification. " * 28)
)

BENCH_PROMPTS: list[dict[str, Any]] = [
    {
        "id": "prose",
        "messages": [
            {"role": "system", "content": SYS_PROMPT},
            {"role": "user", "content": "Explain the Shannon-Nyquist sampling theorem, aliasing fold-back, and anti-aliasing filters in 6 concise technical bullets."},
        ],
        "max_tokens": 220,
    },
    {
        "id": "code",
        "messages": [
            {"role": "system", "content": SYS_PROMPT},
            {"role": "user", "content": "Write a clean self-contained Python function implementing an O(N log N) Cooley-Tukey radix-2 FFT and a brief 3-line unit test verifying Parseval's theorem."},
        ],
        "max_tokens": 240,
    },
    {
        "id": "math",
        "messages": [
            {"role": "system", "content": SYS_PROMPT},
            {"role": "user", "content": "Derive step by step the exact eigenvalues and eigenvectors of the 2x2 symmetric matrix [[5, 2], [2, 2]], verify their orthogonality, and check trace and determinant."},
        ],
        "max_tokens": 240,
    },
    {
        "id": "multiturn",
        "messages": [
            {"role": "system", "content": SYS_PROMPT},
            {"role": "user", "content": "Explain the Shannon-Nyquist sampling theorem, aliasing fold-back, and anti-aliasing filters in 6 concise technical bullets."},
            {"role": "assistant", "content": "1. Bandlimit condition: fs >= 2 * f_max.\n2. Fold-back aliasing maps f > fs/2 onto |f - k*fs|.\n3. Anti-aliasing filter attenuates f >= fs/2 prior to ADC."},
            {"role": "user", "content": "Compute the exact aliased apparent frequency when a 14.5 kHz sine wave is sampled at 20 kHz, and state the minimum safe sampling rate with a 25% guard band."},
        ],
        "max_tokens": 180,
    },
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


def _run_chat_req(port: int, messages: list[dict[str, str]], max_tokens: int) -> dict[str, Any]:
    body = {
        "model": "qwen4",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "id_slot": 0,
        "cache_prompt": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    t0 = time.perf_counter()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        d = json.loads(r.read().decode("utf-8"))
    wall_ms = (time.perf_counter() - t0) * 1000.0
    tim = d.get("timings") or {}
    txt = ((d.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    return {
        "wall_ms": round(wall_ms, 1),
        "cache_n": int(tim.get("cache_n", 0)),
        "prompt_n": int(tim.get("prompt_n", 0)),
        "prompt_ms": round(float(tim.get("prompt_ms", 0.0)), 1),
        "prompt_tps": round(float(tim.get("prompt_per_second", 0.0)), 2),
        "pred_n": int(tim.get("predicted_n", 0)),
        "pred_ms": round(float(tim.get("predicted_ms", 0.0)), 1),
        "decode_tps": round(float(tim.get("predicted_per_second", 0.0)), 2),
        "draft_n": int(tim.get("draft_n", 0)),
        "draft_acc": int(tim.get("draft_n_accepted", 0)),
        "alpha": round(float(tim.get("draft_n_accepted", 0)) / max(int(tim.get("draft_n", 0)), 1), 4) if int(tim.get("draft_n", 0)) > 0 else 0.0,
        "text_sha12": hashlib.sha256(txt.strip().encode("utf-8")).hexdigest()[:12],
    }


def _run_embed_req(port: int, content: str) -> dict[str, Any]:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/embedding",
        data=json.dumps({"content": content, "id_slot": 1}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=20) as r:
        d = json.loads(r.read().decode("utf-8"))
    emb = d[0]["embedding"]
    if isinstance(emb[0], list):
        emb = emb[0]
    return {"ok": len(emb) == 2048, "dim": len(emb), "ms": round((time.perf_counter() - t0) * 1000.0, 2)}


def benchmark_config(
    name: str,
    extra_args: list[str],
    *,
    kv_type: str = "f16",
    ub: int = 512,
    simulate_keepalive_thrash: bool = False,
) -> dict[str, Any]:
    log_p = pathlib.Path(tempfile.gettempdir()) / f"pilotAB_{name}.log"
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
        "-ctk", kv_type,
        "-ctv", kv_type,
        "-b", "2048",
        "-ub", str(ub),
        "-t", "8",
        "-tb", "8",
        "--flash-attn", "on",
        "--embeddings",
        "--pooling", "last",
        "--embd-normalize", "-1",
        "--reasoning-format", "deepseek",
        "--reasoning-budget", "0",
    ] + extra_args

    t_boot = time.perf_counter()
    with open(log_p, "w", encoding="utf-8") as lf:
        proc = subprocess.Popen(
            cmd, stdout=lf, stderr=subprocess.STDOUT,
            env=_clean_gpu_env(), creationflags=0x08000000,
        )
        try:
            if not _wait_health(PORT, proc, timeout_s=95.0):
                tail = log_p.read_text(encoding="utf-8", errors="ignore")[-900:]
                print(f"  [FAIL] {name:30s} boot failed! Tail:\n{tail}", flush=True)
                return {"ok": False, "name": name, "error": "boot_failed", "log_tail": tail}
            boot_s = round(time.perf_counter() - t_boot, 2)

            _ = _run_chat_req(PORT, [{"role": "user", "content": "Hi"}], 8)
            emb_info = _run_embed_req(PORT, "Test Slot-1 2048-d embedding geometry")

            runs: dict[str, Any] = {}
            for idx_p, bp in enumerate(BENCH_PROMPTS):
                if simulate_keepalive_thrash and idx_p == 3:
                    _run_embed_req(PORT, "ok")
                    _run_embed_req(PORT, "ok")
                runs[bp["id"]] = _run_chat_req(PORT, bp["messages"], bp["max_tokens"])

            dec_avg = round(sum(r["decode_tps"] for r in runs.values()) / len(runs), 2)
            pre_cold = runs["prose"]["prompt_tps"]
            mt = runs["multiturn"]
            cache_hit_pct = round(100.0 * mt["cache_n"] / max(mt["cache_n"] + mt["prompt_n"], 1), 1)
            alphas = [r["alpha"] for r in runs.values() if r["draft_n"] > 0]
            mean_alpha = round(sum(alphas) / len(alphas), 4) if alphas else 0.0
            print(
                f"  {name:30s} | Avg={dec_avg:6.2f} t/s (prose={runs['prose']['decode_tps']:5.1f} "
                f"code={runs['code']['decode_tps']:5.1f} math={runs['math']['decode_tps']:5.1f} "
                f"mt={mt['decode_tps']:5.1f}) | PF={pre_cold:6.1f} | MT_KV={cache_hit_pct:5.1f}% | "
                f"a={mean_alpha:.3f} | S1={emb_info['ok']} | boot={boot_s}s",
                flush=True,
            )
            return {
                "ok": True,
                "name": name,
                "boot_s": boot_s,
                "mean_decode_tps": dec_avg,
                "cold_prefill_tps": pre_cold,
                "multiturn_cache_hit_pct": cache_hit_pct,
                "mean_alpha": mean_alpha,
                "slot1_embed_ok": emb_info["ok"],
                "slot1_embed_ms": emb_info["ms"],
                "runs": runs,
            }
        finally:
            try:
                proc.terminate()
                proc.wait(timeout=8)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
            time.sleep(1.2)


def main() -> None:
    t0 = time.perf_counter()
    print("=== PHASE 0 PILOTS A & B: BARE-METAL Z13 CO-SPECULATIVE BENCHMARK (Qwen4-35B-A3B, Radeon 8060S) ===", flush=True)

    dflash_q4 = DRAFTS_DIR / "Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf"
    dflash_q8 = DRAFTS_DIR / "dflash2-Qwen4-35B-A3B-Q8_0.gguf"
    q35_q4 = DRAFTS_DIR / "Qwen3.5-0.8B-Q4_K_M.gguf"
    topk256 = ["--override-kv", "qwen4exp.attention.indexer.top_k=int:256"]

    configs: list[tuple[str, list[str], str, int, bool]] = [
        ("01_Baseline_v88_Q8KV_UB256", [], "q8_0", 256, True),
        ("02_F16KV_UB512_TopK256_CR256", topk256 + ["--cache-reuse", "256"], "f16", 512, False),
        ("03_F16KV_UB1024_BackendSamp", topk256 + ["--cache-reuse", "256", "--backend-sampling"], "f16", 1024, False),
        ("04_F16KV_ZeroVRAM_NgramMod", topk256 + ["--cache-reuse", "256", "--spec-type", "ngram-mod"], "f16", 512, False),
    ]
    if q35_q4.is_file():
        configs.append(("05_F16KV_Qwen35_08B_K3", topk256 + ["--cache-reuse", "256", "--spec-type", "draft-simple", "--spec-draft-model", str(q35_q4), "--spec-draft-n-max", "3"], "f16", 512, False))
    if dflash_q4.is_file():
        for k in (2, 3, 4, 6):
            configs.append((f"06_DFlash2_Q4_K{k}", topk256 + ["--cache-reuse", "256", "--spec-type", "draft-dflash2", "--spec-draft-model", str(dflash_q4), "--spec-draft-n-max", str(k)], "f16", 512, False))
        configs.append(("07_DFlash2_Q4_PlusNgram_K3", topk256 + ["--cache-reuse", "256", "--spec-type", "draft-dflash2,ngram-mod", "--spec-draft-model", str(dflash_q4), "--spec-draft-n-max", "3"], "f16", 512, False))
    if dflash_q8.is_file():
        for k in (2, 3, 4, 6):
            configs.append((f"08_DFlash2_Q8_K{k}", topk256 + ["--cache-reuse", "256", "--spec-type", "draft-dflash2", "--spec-draft-model", str(dflash_q8), "--spec-draft-n-max", str(k)], "f16", 512, False))
        configs.append(("09_DFlash2_Q8_UB1024_BS_K4", topk256 + ["--cache-reuse", "256", "--backend-sampling", "--spec-type", "draft-dflash2", "--spec-draft-model", str(dflash_q8), "--spec-draft-n-max", "4"], "f16", 1024, False))

    results: list[dict[str, Any]] = []
    for name, extra, kvt, ub, thrash in configs:
        results.append(benchmark_config(name, extra, kv_type=kvt, ub=ub, simulate_keepalive_thrash=thrash))

    ok_res = [r for r in results if r.get("ok")]
    base = ok_res[0] if ok_res else {}
    base_dec = float(base.get("mean_decode_tps", 1.0))
    base_pf = float(base.get("cold_prefill_tps", 1.0))
    # Check bit-exact greedy SHA-256 parity on math/code/prose vs baseline!
    base_shas = {k: v["text_sha12"] for k, v in (base.get("runs") or {}).items()}
    for r in ok_res:
        matches = sum(1 for k, v in (r.get("runs") or {}).items() if v["text_sha12"] == base_shas.get(k))
        r["greedy_parity_vs_base"] = f"{matches}/{len(base_shas)}"

    best = max(ok_res, key=lambda x: x["mean_decode_tps"]) if ok_res else {}
    summary = {
        "pilot": "Phase 0 Pilots A & B: Bare-Metal Qwen4-35B-A3B DFlash-2 & Zipfian-MoE Horizon Sweep",
        "baseline_decode_tps": base_dec,
        "baseline_prefill_tps": base_pf,
        "best_config": best.get("name"),
        "best_decode_tps": best.get("mean_decode_tps"),
        "best_prefill_tps": best.get("cold_prefill_tps"),
        "decode_speedup_vs_base": round(float(best.get("mean_decode_tps", 0.0)) / max(base_dec, 1e-6), 3),
        "prefill_speedup_vs_base": round(float(best.get("cold_prefill_tps", 0.0)) / max(base_pf, 1e-6), 3),
        "best_greedy_parity": best.get("greedy_parity_vs_base"),
        "results": results,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_p = REPO_ROOT / "data" / "pilotAB_cospeculative_z13_result.json"
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"\n=== PILOT A+B WINNER: {summary['best_config']} | Decode={summary['best_decode_tps']} tok/s "
        f"({summary['decode_speedup_vs_base']}x vs {base_dec}) | Prefill={summary['best_prefill_tps']} tok/s "
        f"({summary['prefill_speedup_vs_base']}x vs {base_pf}) | Parity={summary['best_greedy_parity']} | "
        f"elapsed={summary['elapsed_s']}s ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
