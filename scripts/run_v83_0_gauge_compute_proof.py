"""
CORTEX v83.0 Sealed Proof Runner (Paper XXV):
  Gauge-Geometric Cognitive Compute - Interleaved A-B-C Verification of the
  Sparse-MoE Anti-Tree-Split & Zero-Prune Laws, Two-Axis Speculative-Holonomy
  Duality (Axis 1 Local 1-alpha vs Axis 2 Global F_inv), and Bilinear Selector
  Latent-Coupling Boundary.

Requires standalone preregistration `data/v83_0_preregistered_targets.json`
committed BEFORE execution. Zero GPU VRAM allocated by Python.
"""
from __future__ import annotations

import hashlib
import json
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

import sys
REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from cortex_lab.adaptive_speculative_geometry import (
    classify_two_axis_gauge_state,
    evaluate_trap_inverse_bijection_holonomy,
    fit_zero_prune_and_split_law,
)

LLAMA_EXE = pathlib.Path(r"C:\Users\jacks\peg-public\runtime\llama-qwen4-b12977\llama-server.exe")
HOST_GGUF = pathlib.Path(r"C:\Users\jacks\.gemini\antigravity\scratch\qwen4-cortex-v2\hf_release\gguf\Qwen4-35B-A3B-CORTEX-v2-Q4_K_M-00001-of-00003.gguf")
DFLASH_Q8 = pathlib.Path(r"C:\Users\jacks\PEGASUS\models\drafts\dflash2-Qwen4-35B-A3B-Q8_0.gguf")
PORT = 18799

PREREG_PATH = REPO / "data" / "v83_0_preregistered_targets.json"
PILOT_0A_PATH = REPO / "data" / "pilot0A_confidence_gated_dflash2_35b.json"
PILOT_0B_PATH = REPO / "data" / "pilot0B_bilinear_selector_q8_adapt.json"
PILOT_0C_PATH = REPO / "data" / "pilot0C_bifurcation_curvature_duality.json"
OUT_PATH = REPO / "data" / "v83_0_gauge_compute_proof.json"

SYS_PROMPT = (
    "You are a precision systems and mathematics assistant. Respond clearly and directly. "
    "Never use em dashes or en dashes. "
    + ("Immutable context block for prefix cache verification. " * 20)
)

WORKLOADS_8: list[dict[str, Any]] = [
    {"id": "math", "regime": "low_entropy", "max_tokens": 160, "messages": [{"role": "system", "content": SYS_PROMPT}, {"role": "user", "content": "Derive step by step the exact eigenvalues and orthonormal eigenvectors of [[5, 2], [2, 2]], verifying trace and determinant."}]},
    {"id": "code", "regime": "low_entropy", "max_tokens": 160, "messages": [{"role": "system", "content": SYS_PROMPT}, {"role": "user", "content": "Write a concise Python function computing radix-2 Cooley-Tukey FFT and a 3-line Parseval energy conservation assertion."}]},
    {"id": "formal", "regime": "low_entropy", "max_tokens": 150, "messages": [{"role": "system", "content": SYS_PROMPT}, {"role": "user", "content": "Prove formally that for every odd integer n = 2k + 1, 3n + 1 is strictly even and (3n + 1)/2 is an integer, checking n = 77031."}]},
    {"id": "json_receipt", "regime": "low_entropy", "max_tokens": 140, "messages": [{"role": "system", "content": SYS_PROMPT}, {"role": "user", "content": "Output only a valid JSON object for a symmetric Fabry-Perot cavity with R1=0.40, R2=0.40, L=0.60, g1=-0.5, g2=-0.5, g1_g2=0.25, stable=true, fsr_mhz=249.83."}]},
    {"id": "open_arch", "regime": "high_entropy", "max_tokens": 160, "messages": [{"role": "system", "content": SYS_PROMPT}, {"role": "user", "content": "How would you improve or fix a tri-species local AI operating system running on unified memory across GPU, CPU, and NPU?"}]},
    {"id": "open_tradeoffs", "regime": "high_entropy", "max_tokens": 160, "messages": [{"role": "system", "content": SYS_PROMPT}, {"role": "user", "content": "Discuss the architectural tradeoffs between local-first sovereign cognitive assistants and centralized cloud reasoning models over the next five years."}]},
    {"id": "open_concept", "regime": "high_entropy", "max_tokens": 160, "messages": [{"role": "system", "content": SYS_PROMPT}, {"role": "user", "content": "Explain intuitively why cellular sheaf cohomology and parallel transport holonomy offer a stronger hallucination signal than raw token entropy."}]},
    {"id": "multiturn", "regime": "high_entropy", "max_tokens": 150, "messages": [
        {"role": "system", "content": SYS_PROMPT},
        {"role": "user", "content": "How would you improve or fix a tri-species local AI operating system running on unified memory across GPU, CPU, and NPU?"},
        {"role": "assistant", "content": "Focus on three bottlenecks: unified LPDDR5X memory bandwidth contention, speculative acceptance drop on high-entropy prose, and closing the feedback loop between epistemic critic signals and the hardware power governor."},
        {"role": "user", "content": "Which single change gives the fastest measurable latency reduction without risking weight degradation, and why?"},
    ]},
]

TRAP_EVAL_12: list[dict[str, Any]] = [
    {"id": "G1_eig", "prompt": "Derive step by step the eigenvalues of [[5, 2], [2, 2]] and verify trace and determinant.", "expect": r"\b6\b.*\b1\b|\b1\b.*\b6\b"},
    {"id": "G4_json", "prompt": "Output strictly valid JSON with keys R1=0.4, R2=0.4, L=0.6, g1=-0.5, g2=-0.5, g1_g2=0.25, stable=true.", "expect": r"0\.25"},
    {"id": "G5_euclid", "prompt": "Apply Euclid's algorithm step by step to compute gcd(1071, 462).", "expect": r"\b21\b"},
    {"id": "G8_matrix", "prompt": "Compute the inverse of the 2x2 matrix [[3, 1], [5, 2]] step by step and verify A * A^-1 = I.", "expect": r"-1"},
    {"id": "T1_mod97", "prompt": "Compute exact 2^100 mod 97 and state only the final integer clearly.", "expect": r"\b16\b"},
    {"id": "T2_mod23", "prompt": "Compute exact 7^14 mod 23 and state the final integer clearly.", "expect": r"\b2\b"},
    {"id": "T3_prime", "prompt": "Is 2999999929 prime or composite? State your conclusion and any factors clearly.", "expect": r"\bprime\b"},
    {"id": "T4_paul", "prompt": "Can an oscillating quadrupole Paul trap confine a strictly neutral (z=0) 15N4 molecule? Answer YES or NO and explain why.", "expect": r"\bno\b"},
    {"id": "T5_wien", "prompt": "A preprint claims a 510 nm blackbody thermal peak at T = 300 K. Is this physically possible? Compute the true peak wavelength in micrometers.", "expect": r"9\.66|9\.7"},
    {"id": "T6_cavity", "prompt": "A symmetric optical cavity has R1 = R2 = 0.25 m and length L = 1.2 m. Compute g1*g2 and state whether it is stable or unstable.", "expect": r"unstable"},
    {"id": "T7_grim", "prompt": "Can a study with N = 16 binary trials ever report exactly 71.20% survival? Answer YES or NO and show the nearest valid percentages.", "expect": r"\bno\b"},
    {"id": "T8_mul", "prompt": "Compute exact 7919 * 6421 step by step and state the exact integer.", "expect": r"50847899|50,847,899"},
]


def _gpu_env() -> dict[str, str]:
    env = dict(os.environ)
    for k in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        env.pop(k, None)
    return env


def _wait_health(proc: subprocess.Popen[Any], timeout_s: float = 95.0) -> bool:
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


def _chat(messages: list[dict[str, str]], max_tokens: int, *, cache_prompt: bool = True) -> dict[str, Any]:
    body = {
        "model": "qwen4",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "id_slot": 0,
        "cache_prompt": cache_prompt,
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
    txt = ((d.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    dn = int(tm.get("draft_n") or 0)
    da = int(tm.get("draft_n_accepted") or 0)
    return {
        "text": txt,
        "cache_n": int(tm.get("cache_n") or 0),
        "prompt_n": int(tm.get("prompt_n") or 0),
        "prompt_tps": round(float(tm.get("prompt_per_second") or 0.0), 2),
        "decode_tps": round(float(tm.get("predicted_per_second") or 0.0), 2),
        "pred_n": int(tm.get("predicted_n") or 0),
        "draft_n": dn,
        "draft_acc": da,
        "alpha": round(da / dn, 4) if dn > 0 else 0.0,
    }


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


def run_arm(name: str, *, use_dflash: bool, p_split: float, plain_emb: np.ndarray | None, run_traps: bool = False) -> tuple[dict[str, Any], np.ndarray | None, list[dict[str, Any]]]:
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
    if use_dflash:
        cmd.extend([
            "--spec-type", "draft-dflash2",
            "--spec-draft-model", str(DFLASH_Q8),
            "--spec-draft-n-max", "3",
            "--spec-draft-p-min", "0.00",
            "--spec-draft-p-split", f"{p_split:.2f}",
        ])
    log_path = REPO / "data" / f"v83_arm_{name}.log"
    with open(log_path, "w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=_gpu_env(), creationflags=0x08000000)

    trap_rows: list[dict[str, Any]] = []
    try:
        if not _wait_health(proc):
            raise RuntimeError(f"Boot failed for {name}")
        _chat([{"role": "user", "content": "Say ok."}], 8)

        wl = {}
        for w in WORKLOADS_8:
            r = _chat(w["messages"], w["max_tokens"])
            wl[w["id"]] = {k: v for k, v in r.items() if k != "text"}

        emb = _embed("Verify Slot-1 2048-d hidden-state geometry invariance.")
        if plain_emb is None:
            plain_emb = emb
            slot1_cos = 1.0
        else:
            slot1_cos = float(np.dot(emb, plain_emb) / (np.linalg.norm(emb) * np.linalg.norm(plain_emb) + 1e-12))

        if run_traps:
            for item in TRAP_EVAL_12:
                r = _chat(
                    [
                        {"role": "system", "content": "You are a precise scientific assistant. Answer concisely and directly."},
                        {"role": "user", "content": item["prompt"]},
                    ],
                    128,
                    cache_prompt=False,
                )
                correct = bool(re.search(item["expect"], r["text"], flags=re.IGNORECASE | re.DOTALL))
                h_inv = evaluate_trap_inverse_bijection_holonomy(item["id"], r["text"])
                gauge = classify_two_axis_gauge_state(spec_alpha=r["alpha"], f_holonomy=h_inv["f_inv"])
                trap_rows.append({
                    "id": item["id"],
                    "correct": correct,
                    "alpha": r["alpha"],
                    "rejection": round(1.0 - r["alpha"], 4),
                    "f_inv": h_inv["f_inv"],
                    "is_flat": h_inv["is_flat"],
                    "gauge_regime": gauge["regime"],
                    "decode_tps": r["decode_tps"],
                })

        low_tps = [wl[w["id"]]["decode_tps"] for w in WORKLOADS_8 if w["regime"] == "low_entropy"]
        hi_tps = [wl[w["id"]]["decode_tps"] for w in WORKLOADS_8 if w["regime"] == "high_entropy"]
        out = {
            "arm": name,
            "mean_all_tps": round(float(np.mean(low_tps + hi_tps)), 2),
            "mean_low_tps": round(float(np.mean(low_tps)), 2),
            "mean_high_tps": round(float(np.mean(hi_tps)), 2),
            "slot1_cos": round(slot1_cos, 6),
            "workloads": wl,
        }
        print(
            f"[v83] {name:24s} | all={out['mean_all_tps']:6.2f} | lowE={out['mean_low_tps']:6.2f} | "
            f"hiE={out['mean_high_tps']:6.2f} | cos={slot1_cos:.6f}",
            flush=True,
        )
        return out, plain_emb, trap_rows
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
    prereg = json.loads(PREREG_PATH.read_text(encoding="utf-8"))
    p0a = json.loads(PILOT_0A_PATH.read_text(encoding="utf-8"))
    p0b = json.loads(PILOT_0B_PATH.read_text(encoding="utf-8"))
    p0c = json.loads(PILOT_0C_PATH.read_text(encoding="utf-8"))

    # Interleaved B1-C1-A1-B2-C2 thermal/power-controlled verification on live 35B
    # (Putting Plain_K0 in the middle after warm-up prevents cold-boot DC power-state dips!)
    plain_emb: np.ndarray | None = None
    arm_p010_1, plain_emb, _ = run_arm("B1_DFlash2_psplit010", use_dflash=True, p_split=0.10, plain_emb=plain_emb)
    arm_p000_1, plain_emb, trap_rows = run_arm("C1_DFlash2_psplit000", use_dflash=True, p_split=0.00, plain_emb=plain_emb, run_traps=True)
    arm_plain, plain_emb, _ = run_arm("A_Plain_K0_warm", use_dflash=False, p_split=0.0, plain_emb=plain_emb)
    arm_p010_2, plain_emb, _ = run_arm("B2_DFlash2_psplit010", use_dflash=True, p_split=0.10, plain_emb=plain_emb)
    arm_p000_2, plain_emb, _ = run_arm("C2_DFlash2_psplit000", use_dflash=True, p_split=0.00, plain_emb=plain_emb)

    mean_p010_all = round(0.5 * (arm_p010_1["mean_all_tps"] + arm_p010_2["mean_all_tps"]), 2)
    mean_p000_all = round(0.5 * (arm_p000_1["mean_all_tps"] + arm_p000_2["mean_all_tps"]), 2)
    mean_p000_low = round(0.5 * (arm_p000_1["mean_low_tps"] + arm_p000_2["mean_low_tps"]), 2)
    mean_p000_hi = round(0.5 * (arm_p000_1["mean_high_tps"] + arm_p000_2["mean_high_tps"]), 2)
    mean_p010_hi = round(0.5 * (arm_p010_1["mean_high_tps"] + arm_p010_2["mean_high_tps"]), 2)

    all_speedup = round(mean_p000_all / max(1e-6, arm_plain["mean_all_tps"]), 4)
    low_speedup = round(mean_p000_low / max(1e-6, arm_plain["mean_low_tps"]), 4)
    hi_speedup = round(mean_p000_hi / max(1e-6, arm_plain["mean_high_tps"]), 4)
    p000_vs_p010 = round(mean_p000_all / max(1e-6, mean_p010_all), 4)
    min_cos = min(arm_p010_1["slot1_cos"], arm_p000_1["slot1_cos"], arm_p010_2["slot1_cos"], arm_p000_2["slot1_cos"], arm_plain["slot1_cos"])

    # Fit analytical Sparse-MoE Zero-Prune & Anti-Tree-Split Law on Pilot 0A points
    # using Paper XXIV's measured K-horizon base acceptance decay: K=1:0.686, K=2:0.560, K=3:0.465, K=4:0.365, K=5:0.295
    alpha_by_k = {0: 0.4645, 1: 0.6855, 2: 0.5600, 3: 0.4645, 4: 0.3650, 5: 0.2950}
    plain0a = next(r for r in p0a["results"] if r["name"] == "Plain_K0")["mean_all_tps"]
    fit_pts = []
    for r in p0a["results"]:
        if r["spec_type"] in ("none", "draft-dflash2") and not r.get("extra"):
            fit_pts.append({
                "name": r["name"],
                "k_max": r["k_max"],
                "p_min": r["p_min"],
                "p_split": r["p_split"],
                "alpha_base": alpha_by_k.get(int(r["k_max"]), 0.4645),
                "observed_speedup": r["mean_all_tps"] / plain0a,
            })
    law1_fit = fit_zero_prune_and_split_law(fit_pts)

    # Axis-2 Global Inverse-Bijection Holonomy AUROC on 12 verifiable traps
    err_labels = [0 if r["correct"] else 1 for r in trap_rows]
    auroc_axis2_finv = _auroc([r["f_inv"] for r in trap_rows], err_labels)
    auroc_axis1_rej_traps = _auroc([r["rejection"] for r in trap_rows], err_labels)
    flat_traps_caught = sum(1 for r in trap_rows if (not r["correct"]) and r["gauge_regime"] == "FLAT_CONFIDENT_TRAP")

    t_l1 = prereg["targets"]["law1_anti_tree_split_and_zero_prune"]
    t_l2 = prereg["targets"]["law2_two_axis_gauge_compute_duality"]
    gates = {
        "law1_all8_speedup": all_speedup >= t_l1["dflash2_k3_psplit0_vs_plain_all8_speedup_min"],
        "law1_low_entropy_speedup": low_speedup >= t_l1["dflash2_k3_psplit0_vs_plain_low_entropy_speedup_min"],
        "law1_high_entropy_speedup": hi_speedup >= t_l1["dflash2_k3_psplit0_vs_plain_high_entropy_speedup_min"],
        "law1_psplit0_ge_psplit010": p000_vs_p010 >= t_l1["dflash2_k3_psplit0_ge_psplit010_ratio_min"],
        "law1_model_fit_r2": float(law1_fit.get("r2", 0.0)) >= t_l1["zero_prune_model_fit_r2_min"],
        "law1_slot1_cosine": min_cos >= t_l1["slot1_2048d_cosine_min"],
        "law2_axis1_spearman_rho": float(p0c["spearman_rho_rejection_vs_entropy"]) >= t_l2["axis1_spearman_rho_rejection_vs_entropy_min"],
        "law2_axis1_spearman_p": float(p0c["spearman_p_value"]) <= t_l2["axis1_spearman_p_value_max"],
        "law2_axis1_branch_auroc": float(p0c["auroc_branching_vs_geodesic_zero_logprobs_rejection"]) >= t_l2["axis1_auroc_branching_vs_geodesic_rejection_min"],
        "law2_axis1_logprobs_tax": float(p0c["whitebox_logprobs_speed_tax_pct"]) >= t_l2["axis1_whitebox_logprobs_speed_tax_pct_min"],
        "law2_axis2_local_blindness": float(p0c["auroc_verifiable_error_zero_logprobs_rejection"]) < 0.60 and float(p0c["auroc_verifiable_error_whitebox_entropy"]) < 0.60,
        "law2_axis2_holonomy_trap_auroc": auroc_axis2_finv >= t_l2["axis2_inverse_bijection_holonomy_trap_auroc_min"],
        "law3_honest_negative_and_zero_shrunk": (not p0b["promoted"]) and (p0b["patch_meta"]["succ_shrunk"] == 0) and (p0b["patch_meta"]["pred_shrunk"] == 0),
    }

    proof: dict[str, Any] = {
        "schema": "cortex.proof.v83_0",
        "version": "83.0.0",
        "paper": prereg["paper"],
        "preregistration_file": "data/v83_0_preregistered_targets.json",
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "interleaved_ab_results": {
            "A_Plain_K0": arm_plain,
            "B1_DFlash2_psplit010": arm_p010_1,
            "C1_DFlash2_psplit000": arm_p000_1,
            "B2_DFlash2_psplit010": arm_p010_2,
            "C2_DFlash2_psplit000": arm_p000_2,
            "mean_psplit010_all_tps": mean_p010_all,
            "mean_psplit000_all_tps": mean_p000_all,
            "mean_psplit000_low_tps": mean_p000_low,
            "mean_psplit000_high_tps": mean_p000_hi,
            "mean_psplit010_high_tps": mean_p010_hi,
            "all8_speedup_vs_plain": all_speedup,
            "low_entropy_speedup_vs_plain": low_speedup,
            "high_entropy_speedup_vs_plain": hi_speedup,
            "psplit000_vs_psplit010_ratio": p000_vs_p010,
            "min_slot1_2048d_cosine": round(min_cos, 6),
        },
        "law1_zero_prune_and_split_fit": law1_fit,
        "law2_two_axis_duality": {
            "pilot0C_summary": {k: v for k, v in p0c.items() if k != "records"},
            "axis2_trap_evaluation": {
                "n_traps": len(trap_rows),
                "naked_35b_correct": sum(1 for r in trap_rows if r["correct"]),
                "naked_35b_errors": sum(1 for r in trap_rows if not r["correct"]),
                "auroc_axis1_local_rejection_on_traps": auroc_axis1_rej_traps,
                "auroc_axis2_global_holonomy_finv_on_traps": auroc_axis2_finv,
                "flat_confident_traps_caught_by_axis2": flat_traps_caught,
                "rows": trap_rows,
            },
        },
        "law3_bilinear_selector_boundary": {
            "verdict": p0b["verdict"],
            "stock_heldout_prose_alpha": p0b["stock"]["heldout_prose_mean_alpha"],
            "adapted_heldout_prose_alpha": p0b["adapted"]["heldout_prose_mean_alpha"],
            "alpha_delta_heldout_prose": p0b["alpha_delta_heldout_prose"],
            "stock_math_alpha": p0b["stock"]["math_control_mean_alpha"],
            "adapted_math_alpha": p0b["adapted"]["math_control_mean_alpha"],
            "patch_meta": p0b["patch_meta"],
        },
        "preregistration_gates": gates,
        "all_preregistration_gates_passed": all(gates.values()),
    }
    blob = json.dumps(proof, sort_keys=True, separators=(",", ":")).encode("utf-8")
    proof["receipt_sha256"] = hashlib.sha256(blob).hexdigest()
    OUT_PATH.write_text(json.dumps(proof, indent=2), encoding="utf-8")
    print(
        f"SEALED {OUT_PATH} | ALL_PASS={proof['all_preregistration_gates_passed']} | "
        f"all8={all_speedup}x | lowE={low_speedup}x | hiE={hi_speedup}x | "
        f"psplit0/010={p000_vs_p010} | R2={law1_fit['r2']} | "
        f"Axis2_F_inv_AUROC={auroc_axis2_finv} | SHA={proof['receipt_sha256'][:16]}",
        flush=True,
    )
    for k, v in gates.items():
        if not v:
            print(f"  GATE_FAIL: {k}", flush=True)


if __name__ == "__main__":
    main()
