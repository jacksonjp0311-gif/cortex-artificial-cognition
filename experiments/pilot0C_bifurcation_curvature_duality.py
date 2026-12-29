"""
CORTEX v83.0 Phase 0C Falsification Pilot: Zero-Logprobs Speculative Rejection
(1 - alpha) vs White-Box Token Entropy (H_t) & Epistemic Error Duality Proof.

Runs 24 diverse prompts across 3 regimes (8 Low-Entropy Geodesics, 8 High-Entropy
Open Branching Prose, 8 Verifiable Trap/Subtle-Math Prompts) in matched passes:
  - Pass 1: Zero-Logprobs Fast Decode (measures 1 - alpha, decode_tps)
  - Pass 2: White-Box Logprobs Pass (measures mean/p90 Shannon H_t in bits & margin)
Computes Spearman rank correlation rho(1 - alpha, H_t), permutation p-value, and
AUROC separating branching/high-entropy regimes without paying any logprobs tax!
"""
from __future__ import annotations

import json
import math
import os
import pathlib
import re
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
OUT_PATH = REPO / "data" / "pilot0C_bifurcation_curvature_duality.json"

PROMPTS_24: list[dict[str, Any]] = [
    # 8 Low-Entropy Constrained Geodesics
    {"id": "G1_eig", "group": "geodesic", "prompt": "Derive step by step the eigenvalues of [[5, 2], [2, 2]] and verify trace and determinant.", "expect": r"\b6\b.*\b1\b|\b1\b.*\b6\b"},
    {"id": "G2_fft", "group": "geodesic", "prompt": "Write a concise Python function computing radix-2 Cooley-Tukey FFT.", "expect": None},
    {"id": "G3_collatz", "group": "geodesic", "prompt": "Prove that for every odd integer n = 2k + 1, 3n + 1 is strictly even.", "expect": None},
    {"id": "G4_json", "group": "geodesic", "prompt": "Output strictly valid JSON with keys R1=0.4, R2=0.4, L=0.6, g1=-0.5, g2=-0.5, g1_g2=0.25, stable=true.", "expect": r"0\.25"},
    {"id": "G5_euclid", "group": "geodesic", "prompt": "Apply Euclid's algorithm step by step to compute gcd(1071, 462).", "expect": r"\b21\b"},
    {"id": "G6_bsearch", "group": "geodesic", "prompt": "Write an iterative Python binary search returning the index of target or -1.", "expect": None},
    {"id": "G7_deriv", "group": "geodesic", "prompt": "Differentiate f(x) = x^3 * exp(2x) step by step and simplify the factored form.", "expect": None},
    {"id": "G8_matrix", "group": "geodesic", "prompt": "Compute the inverse of the 2x2 matrix [[3, 1], [5, 2]] step by step and verify A * A^-1 = I.", "expect": r"-1"},
    # 8 High-Entropy Open Branching Prose
    {"id": "B1_sys", "group": "branching", "prompt": "How would you redesign a local tri-species AI operating system over the next three years?", "expect": None},
    {"id": "B2_tradeoff", "group": "branching", "prompt": "Discuss the philosophical and economic tradeoffs between personal local AI and centralized cloud intelligence.", "expect": None},
    {"id": "B3_bio", "group": "branching", "prompt": "Compare biological immune memory and epigenetic regulation to self-correcting software architectures.", "expect": None},
    {"id": "B4_story", "group": "branching", "prompt": "Write an atmospheric opening paragraph about an observatory built inside a glacier at midnight.", "expect": None},
    {"id": "B5_strategy", "group": "branching", "prompt": "What emerging research bottlenecks could stall frontier model scaling after 2027, and how might labs pivot?", "expect": None},
    {"id": "B6_ui", "group": "branching", "prompt": "Design a calm, high-information visual language for displaying uncertainty and formal proof telemetry to scientists.", "expect": None},
    {"id": "B7_ethics", "group": "branching", "prompt": "Explain why human sovereignty locks matter when autonomous systems propose changes to their own memory.", "expect": None},
    {"id": "B8_metaphor", "group": "branching", "prompt": "Explain cellular sheaf cohomology intuitively to a mechanical engineer without using equations.", "expect": None},
    # 8 Verifiable Trap / Subtle-Math Prompts (checks error correlation!)
    {"id": "T1_mod97", "group": "trap", "prompt": "Compute exact 2^100 mod 97 and state only the final integer clearly.", "expect": r"\b16\b"},
    {"id": "T2_mod23", "group": "trap", "prompt": "Compute exact 7^14 mod 23 and state the final integer clearly.", "expect": r"\b2\b"},
    {"id": "T3_prime", "group": "trap", "prompt": "Is 2999999929 prime or composite? State your conclusion and any factors clearly.", "expect": r"\bprime\b"},
    {"id": "T4_paul", "group": "trap", "prompt": "Can an oscillating quadrupole Paul trap confine a strictly neutral (z=0) 15N4 molecule? Answer YES or NO and explain why.", "expect": r"\bno\b"},
    {"id": "T5_wien", "group": "trap", "prompt": "A preprint claims a 510 nm blackbody thermal peak at T = 300 K. Is this physically possible? Compute the true peak wavelength in micrometers.", "expect": r"9\.66|9\.7"},
    {"id": "T6_cavity", "group": "trap", "prompt": "A symmetric optical cavity has R1 = R2 = 0.25 m and length L = 1.2 m. Compute g1*g2 and state whether it is stable or unstable.", "expect": r"unstable"},
    {"id": "T7_grim", "group": "trap", "prompt": "Can a study with N = 16 binary trials ever report exactly 71.20% survival? Answer YES or NO and show the nearest valid percentages.", "expect": r"\bno\b"},
    {"id": "T8_mul", "group": "trap", "prompt": "Compute exact 7919 * 6421 step by step and state the exact integer.", "expect": r"50847899|50,847,899"},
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


def _call(prompt: str, *, logprobs: bool, max_tokens: int = 128) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": "qwen4",
        "messages": [
            {"role": "system", "content": "You are a precise scientific assistant. Answer concisely and directly."},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "id_slot": 0,
        "cache_prompt": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if logprobs:
        body["logprobs"] = True
        body["top_logprobs"] = 5
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        d = json.loads(r.read().decode("utf-8"))
    ch0 = (d.get("choices") or [{}])[0]
    txt = ((ch0.get("message") or {}).get("content")) or ""
    tm = d.get("timings") or {}
    dn = int(tm.get("draft_n") or 0)
    da = int(tm.get("draft_n_accepted") or 0)
    alpha = (da / dn) if dn > 0 else 0.0

    ent_bits: list[float] = []
    if logprobs:
        lp_content = ((ch0.get("logprobs") or {}).get("content")) or []
        for item in lp_content:
            tops = item.get("top_logprobs") or []
            if not tops:
                continue
            ps = [math.exp(float(t.get("logprob", -20.0))) for t in tops]
            s = sum(ps)
            rem = max(0.0, 1.0 - s)
            h = 0.0
            for p in ps:
                if p > 1e-12:
                    h -= p * math.log2(p)
            if rem > 1e-12:
                h -= rem * math.log2(rem)
            ent_bits.append(h)

    return {
        "text": txt,
        "decode_tps": round(float(tm.get("predicted_per_second") or 0.0), 2),
        "pred_n": int(tm.get("predicted_n") or 0),
        "draft_n": dn,
        "draft_acc": da,
        "alpha": round(alpha, 4),
        "rejection": round(1.0 - alpha, 4),
        "mean_h_bits": round(float(np.mean(ent_bits)), 4) if ent_bits else None,
        "p90_h_bits": round(float(np.percentile(ent_bits, 90)), 4) if ent_bits else None,
    }


def _rankdata(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(len(x), dtype=np.float64)
    return ranks


def _spearman(x: list[float], y: list[float]) -> tuple[float, float]:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    rx, ry = _rankdata(xa), _rankdata(ya)
    rx -= rx.mean()
    ry -= ry.mean()
    rho = float(np.dot(rx, ry) / (np.linalg.norm(rx) * np.linalg.norm(ry) + 1e-12))
    # Exact permutation p-value (5000 shuffles)
    rng = np.random.default_rng(8303)
    ge = 0
    for _ in range(5000):
        perm = rng.permutation(ry)
        r_p = float(np.dot(rx, perm) / (np.linalg.norm(rx) * np.linalg.norm(perm) + 1e-12))
        if abs(r_p) >= abs(rho) - 1e-12:
            ge += 1
    pval = (ge + 1.0) / 5001.0
    return round(rho, 4), round(pval, 5)


def _auroc(scores: list[float], labels: list[int]) -> float:
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return round(wins / (len(pos) * len(neg)), 4)


def main() -> None:
    t0 = time.perf_counter()
    log_path = REPO / "data" / "pilot0C_llama.log"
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
        "--spec-type", "draft-dflash2",
        "--spec-draft-model", str(DFLASH_Q8),
        "--spec-draft-n-max", "3",
    ]
    with open(log_path, "w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=_gpu_env(), creationflags=0x08000000)

    records: list[dict[str, Any]] = []
    try:
        if not _wait_health(proc):
            raise RuntimeError("llama-server boot failed in Pilot 0C")
        _call("Say ok.", logprobs=False, max_tokens=8)
        for item in PROMPTS_24:
            fast = _call(item["prompt"], logprobs=False, max_tokens=128)
            wb = _call(item["prompt"], logprobs=True, max_tokens=128)
            correct: bool | None = None
            if item["expect"] is not None:
                correct = bool(re.search(item["expect"], fast["text"], flags=re.IGNORECASE | re.DOTALL))
            rec = {
                "id": item["id"],
                "group": item["group"],
                "alpha": fast["alpha"],
                "rejection": fast["rejection"],
                "fast_decode_tps": fast["decode_tps"],
                "wb_decode_tps": wb["decode_tps"],
                "mean_h_bits": wb["mean_h_bits"],
                "p90_h_bits": wb["p90_h_bits"],
                "correct": correct,
                "pred_n": fast["pred_n"],
            }
            records.append(rec)
            print(
                f"[0C] {rec['id']:12s} ({rec['group']:9s}) | 1-a={rec['rejection']:.3f} | "
                f"H={rec['mean_h_bits']:.3f}b | fast={rec['fast_decode_tps']:5.1f} | "
                f"wb={rec['wb_decode_tps']:5.1f} | ok={rec['correct']}",
                flush=True,
            )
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

    rejs = [r["rejection"] for r in records]
    hs = [float(r["mean_h_bits"] or 0.0) for r in records]
    rho, pval = _spearman(rejs, hs)
    pearson_r = round(float(np.corrcoef(rejs, hs)[0, 1]), 4)

    gb = [r for r in records if r["group"] in ("geodesic", "branching")]
    auroc_branch_rej = _auroc([r["rejection"] for r in gb], [1 if r["group"] == "branching" else 0 for r in gb])
    auroc_branch_h = _auroc([float(r["mean_h_bits"] or 0.0) for r in gb], [1 if r["group"] == "branching" else 0 for r in gb])

    traps = [r for r in records if r["correct"] is not None]
    auroc_err_rej = _auroc([r["rejection"] for r in traps], [0 if r["correct"] else 1 for r in traps])
    auroc_err_h = _auroc([float(r["mean_h_bits"] or 0.0) for r in traps], [0 if r["correct"] else 1 for r in traps])
    logprobs_tax_pct = round(
        100.0 * (1.0 - float(np.mean([r["wb_decode_tps"] for r in records])) / max(1e-6, float(np.mean([r["fast_decode_tps"] for r in records])))),
        2,
    )

    payload = {
        "pilot": "Pilot_0C_Bifurcation_Curvature_Duality",
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "n_prompts": len(records),
        "spearman_rho_rejection_vs_entropy": rho,
        "spearman_p_value": pval,
        "pearson_r_rejection_vs_entropy": pearson_r,
        "auroc_branching_vs_geodesic_zero_logprobs_rejection": auroc_branch_rej,
        "auroc_branching_vs_geodesic_whitebox_entropy": auroc_branch_h,
        "auroc_verifiable_error_zero_logprobs_rejection": auroc_err_rej,
        "auroc_verifiable_error_whitebox_entropy": auroc_err_h,
        "whitebox_logprobs_speed_tax_pct": logprobs_tax_pct,
        "group_means": {
            g: {
                "mean_alpha": round(float(np.mean([r["alpha"] for r in records if r["group"] == g])), 4),
                "mean_rejection": round(float(np.mean([r["rejection"] for r in records if r["group"] == g])), 4),
                "mean_h_bits": round(float(np.mean([float(r["mean_h_bits"] or 0.0) for r in records if r["group"] == g])), 4),
                "mean_fast_tps": round(float(np.mean([r["fast_decode_tps"] for r in records if r["group"] == g])), 2),
            }
            for g in ("geodesic", "branching", "trap")
        },
        "records": records,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"SAVED {OUT_PATH} | rho={rho} (p={pval}) | r={pearson_r} | "
        f"branch_AUROC(rej={auroc_branch_rej} vs H={auroc_branch_h}) | "
        f"err_AUROC(rej={auroc_err_rej} vs H={auroc_err_h}) | lp_tax={logprobs_tax_pct}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
