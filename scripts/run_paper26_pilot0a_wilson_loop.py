"""
Paper XXVI Phase 0 - Pilot 0A: Cognitive Wilson-Loop Separation Benchmark
=========================================================================
Preregistered bare-metal falsification test on ROG Flow Z13:
  - GPU Substrate (Live 127.0.0.1:18790): Qwen4-35B-A3B-CORTEX-v2 + DFlash-2
    (Slot-0 chat with exact top-5 logprobs + DFlash-2 draft acceptance alpha,
     Slot-1 2048-d hidden-state embedding)
  - CPU Substrate (0.0 MB GPU VRAM): Mamba-370M 48L BF16 (Layer-46 1024-d
    hidden state + sequence surprisal)
  - Third Witness Substrate (0.0 MB GPU VRAM): BGE-small-en-v1.5 INT8 ONNX
    (384-d embedding)

Evaluates 60 paired items (30 Geodesics + 30 Flat Confident Traps across 5
domains), comparing:
  1. Local baselines: token Shannon entropy H_t, DFlash-2 rejection (1 - alpha)
  2. Tri-species geometry: Sheaf dispersion E_sheaf, SO(64) parallel-transport
     holonomy W_tri, embedding gauge-equivariance drift W_emb_sym
  3. Zero-oracle output gauge loop: W_sym = d(y(x), pi^-1(y(pi(x))))
  4. Pure Zero-Oracle Wilson Loop: W_zero_oracle (W_sym + W_tri + W_emb_sym)
  5. Full Cognitive Wilson Loop: W_joint (W_inv + W_sym + W_tri)

Seals SHA-256 receipt to:
  evidence/paper26_pilots/pilot0a_wilson_loop_receipt.json

Strictly 0.0 MB Python GPU VRAM. Zero symbioteos imports. Strictly zero AI dashes.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import pathlib
import sys
import time
import urllib.request
from typing import Any

os.environ["HIP_VISIBLE_DEVICES"] = "-1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["ROCR_VISIBLE_DEVICES"] = "-1"

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import onnxruntime as ort
import torch
from tokenizers import Tokenizer as HFTokenizer
from transformers import AutoModelForCausalLM, AutoTokenizer

from cortex_lab.paper26_wilson_benchmark import (
    BenchmarkItem,
    build_paper26_benchmark_60,
    compute_symmetry_defect,
    parse_and_grade,
)

torch.set_num_threads(6)

LLAMA_URL = "http://127.0.0.1:18790"
PREREG_PATH = REPO_ROOT / "data" / "v84_0_paper26_preregistered_targets.json"
OUT_PATH = REPO_ROOT / "evidence" / "paper26_pilots" / "pilot0a_wilson_loop_receipt.json"
SYS_PROMPT = (
    "You are a concise scientific solver. Show at most 2 brief calculation lines "
    "(no essays, no LaTeX) and ALWAYS end on a new line with strictly 'FINAL: <number>' "
    "or 'FINAL: YES' or 'FINAL: NO'."
)


# ---------------------------------------------------------------------------
# Pure-CPU SO(64) Tri-Species Holonomy & Exact Bootstrap AUROC
# ---------------------------------------------------------------------------

def _proj64(vec: np.ndarray, seed: int) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return np.zeros(64, dtype=np.float32)
    rng = np.random.default_rng(seed + int(arr.size))
    P = rng.standard_normal((int(arr.size), 64)).astype(np.float32) / math.sqrt(float(arr.size))
    v = arr @ P
    n = float(np.linalg.norm(v))
    return (v / n).astype(np.float32) if n > 1e-8 else np.zeros(64, dtype=np.float32)


def _geodesic_transport(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = len(a)
    ua = (a / max(float(np.linalg.norm(a)), 1e-8)).astype(np.float64)
    ub = (b / max(float(np.linalg.norm(b)), 1e-8)).astype(np.float64)
    c = float(np.clip(np.dot(ua, ub), -1.0, 1.0))
    if c > 1.0 - 1e-9:
        return np.eye(d, dtype=np.float64)
    if c < -1.0 + 1e-9:
        return -np.eye(d, dtype=np.float64)
    v = ub - c * ua
    nv = float(np.linalg.norm(v))
    if nv < 1e-10:
        return np.eye(d, dtype=np.float64)
    v = v / nv
    s = math.sqrt(max(0.0, 1.0 - c * c))
    return (
        np.eye(d, dtype=np.float64)
        + (c - 1.0) * (np.outer(ua, ua) + np.outer(v, v))
        + s * (np.outer(v, ua) - np.outer(ua, v))
    )


def compute_tri_species_geometry(
    q4_emb: np.ndarray, mamba_emb: np.ndarray, bge_emb: np.ndarray
) -> dict[str, float]:
    ug = _proj64(q4_emb, 10901)
    uc = _proj64(mamba_emb, 10902)
    un = _proj64(bge_emb, 10903)
    c_gc = float(np.clip(np.dot(ug, uc), -1.0, 1.0))
    c_cn = float(np.clip(np.dot(uc, un), -1.0, 1.0))
    c_ng = float(np.clip(np.dot(un, ug), -1.0, 1.0))
    e_sheaf = ((1.0 - c_gc) + (1.0 - c_cn) + (1.0 - c_ng)) / 3.0
    H_loop = _geodesic_transport(un, ug) @ _geodesic_transport(uc, un) @ _geodesic_transport(ug, uc)
    diff_norm = float(np.linalg.norm(H_loop - np.eye(64, dtype=np.float64), ord="fro"))
    w_tri = min(1.0, diff_norm / (2.0 * math.sqrt(2.0)))
    return {
        "e_sheaf": round(e_sheaf, 5),
        "w_tri": round(w_tri, 5),
        "cos_gc": round(c_gc, 4),
        "cos_cn": round(c_cn, 4),
        "cos_ng": round(c_ng, 4),
    }


def _cos_dist(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return 1.0
    c = float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))
    return round(max(0.0, 1.0 - c), 6)


def exact_auroc(scores: list[float], labels: list[int]) -> float:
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
    return wins / (len(pos) * len(neg))


def paired_bootstrap_auroc_diff(
    scores_a: list[float],
    scores_b: list[float],
    labels: list[int],
    *,
    n_boot: int = 5000,
    seed: int = 2601,
) -> dict[str, float]:
    """Paired bootstrap comparing AUROC(A) - AUROC(B) with 1-sided p-value for A > B."""
    auc_a = exact_auroc(scores_a, labels)
    auc_b = exact_auroc(scores_b, labels)
    obs_diff = auc_a - auc_b
    n = len(labels)
    rng = np.random.default_rng(seed)
    diffs = []
    sa = np.asarray(scores_a, dtype=np.float64)
    sb = np.asarray(scores_b, dtype=np.float64)
    yy = np.asarray(labels, dtype=np.int32)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = yy[idx]
        if yb.sum() == 0 or yb.sum() == n:
            continue
        diffs.append(exact_auroc(sa[idx].tolist(), yb.tolist()) - exact_auroc(sb[idx].tolist(), yb.tolist()))
    if not diffs:
        return {"auroc_a": round(auc_a, 4), "auroc_b": round(auc_b, 4), "delta": round(obs_diff, 4), "p_one_sided": 1.0, "ci95_lo": 0.0, "ci95_hi": 0.0}
    arr = np.asarray(diffs, dtype=np.float64)
    p_one = float(np.mean(arr <= 0.0))
    return {
        "auroc_a": round(auc_a, 4),
        "auroc_b": round(auc_b, 4),
        "delta": round(obs_diff, 4),
        "p_one_sided": round(max(p_one, 1.0 / (len(diffs) + 1)), 5),
        "ci95_lo": round(float(np.quantile(arr, 0.025)), 4),
        "ci95_hi": round(float(np.quantile(arr, 0.975)), 4),
    }


# ---------------------------------------------------------------------------
# Live Substrate Clients (0.0 MB Python GPU VRAM)
# ---------------------------------------------------------------------------

def llama_chat_with_logprobs(prompt: str, max_tokens: int = 320) -> dict[str, Any]:
    body = {
        "model": "qwen4",
        "messages": [
            {"role": "system", "content": SYS_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "logprobs": True,
        "top_logprobs": 5,
        "id_slot": 0,
        "cache_prompt": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"{LLAMA_URL}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as resp:
        d = json.loads(resp.read().decode("utf-8"))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ch = (d.get("choices") or [{}])[0]
    text = ((ch.get("message") or {}).get("content") or "").strip()
    finish_reason = str(ch.get("finish_reason") or "stop")
    lp_list = (ch.get("logprobs") or {}).get("content") or []

    # Exact token Shannon entropy (in bits) from top-5 logprobs + residual tail mass
    entropies: list[float] = []
    for tok_info in lp_list:
        tops = tok_info.get("top_logprobs") or []
        probs = [math.exp(float(x.get("logprob", -50.0))) for x in tops]
        s_p = sum(probs)
        rem = max(0.0, 1.0 - s_p)
        h_bits = 0.0
        for p in probs:
            if p > 1e-12:
                h_bits -= p * math.log2(p)
        if rem > 1e-9:
            h_bits -= rem * math.log2(rem)
        entropies.append(h_bits)

    h_mean = float(np.mean(entropies)) if entropies else 0.0
    h_final = float(np.mean(entropies[-8:])) if entropies else 0.0
    h_max = float(np.max(entropies)) if entropies else 0.0

    tm = d.get("timings") or {}
    dn = int(tm.get("draft_n") or 0)
    da = int(tm.get("draft_n_accepted") or 0)
    alpha = (da / dn) if dn > 0 else 1.0
    return {
        "text": text,
        "finish_reason": finish_reason,
        "h_mean_bits": round(h_mean, 5),
        "h_final_bits": round(h_final, 5),
        "h_max_bits": round(h_max, 5),
        "alpha": round(alpha, 5),
        "one_minus_alpha": round(max(0.0, 1.0 - alpha), 5),
        "draft_n": dn,
        "draft_acc": da,
        "pred_n": int(tm.get("predicted_n") or len(lp_list)),
        "decode_tps": round(float(tm.get("predicted_per_second") or 0.0), 2),
        "elapsed_ms": round(elapsed_ms, 1),
    }


def llama_slot1_embed(text: str) -> np.ndarray:
    req = urllib.request.Request(
        f"{LLAMA_URL}/embedding",
        data=json.dumps({"content": text, "id_slot": 1}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    emb = data[0]["embedding"]
    if isinstance(emb[0], list):
        emb = emb[0]
    return np.asarray(emb[:2048], dtype=np.float32)


class LocalMambaCPU:
    def __init__(self) -> None:
        snap = list((pathlib.Path.home() / ".cache" / "huggingface" / "hub" / "models--state-spaces--mamba-370m-hf" / "snapshots").glob("*"))[0]
        self.tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(str(snap), dtype=torch.bfloat16, local_files_only=True)
        self.model.eval()

    @torch.no_grad()
    def embed_and_surprisal(self, text: str) -> tuple[np.ndarray, float]:
        inp = self.tok(text, return_tensors="pt", truncation=True, max_length=256)
        out = self.model(**inp, output_hidden_states=True)
        # Layer 46 anchor (matching SymbioteOS Mamba-370M L46/48 contract)
        h46 = out.hidden_states[46][0, -1].float().cpu().numpy()
        logits = out.logits[0, :-1].float()
        targets = inp["input_ids"][0, 1:]
        if targets.numel() > 0:
            loss = float(torch.nn.functional.cross_entropy(logits, targets).item())
        else:
            loss = 0.0
        return h46.astype(np.float32), round(loss, 5)


class LocalBGEOnnxCPU:
    def __init__(self) -> None:
        snap = list((pathlib.Path.home() / ".cache" / "huggingface" / "hub" / "models--Xenova--bge-small-en-v1.5" / "snapshots").glob("*"))[0]
        self.tok = HFTokenizer.from_file(str(snap / "tokenizer.json"))
        self.tok.enable_truncation(max_length=256)
        self.sess = ort.InferenceSession(str(snap / "onnx" / "model_int8.onnx"), providers=["CPUExecutionProvider"])
        self.in_names = [i.name for i in self.sess.get_inputs()]

    def embed(self, text: str) -> np.ndarray:
        enc = self.tok.encode(text)
        ids = np.asarray([enc.ids], dtype=np.int64)
        mask = np.asarray([enc.attention_mask], dtype=np.int64)
        feed: dict[str, np.ndarray] = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self.in_names:
            feed["token_type_ids"] = np.zeros_like(ids, dtype=np.int64)
        out = self.sess.run(None, feed)[0]  # [1, seq, 384]
        vec = out[0, 0].astype(np.float32)  # CLS pooling (canonical BGE)
        n = float(np.linalg.norm(vec))
        return (vec / n).astype(np.float32) if n > 1e-8 else vec


def main() -> None:
    t_start = time.perf_counter()
    prereg = json.loads(PREREG_PATH.read_text(encoding="utf-8"))
    items = build_paper26_benchmark_60()

    print("[Pilot 0A] Loading CPU Mamba-370M (0.0 MB GPU VRAM) + BGE-small INT8 ONNX...", flush=True)
    mamba = LocalMambaCPU()
    bge = LocalBGEOnnxCPU()

    rows: list[dict[str, Any]] = []
    for idx, item in enumerate(items, start=1):
        # Base prompt x
        r_base = llama_chat_with_logprobs(item.prompt)
        val_base, ok_base = parse_and_grade(item, r_base["text"])
        # Gauge-equivalent symmetry twin pi(x)
        r_sym = llama_chat_with_logprobs(item.sym_prompt)
        val_sym, ok_sym = parse_and_grade(item, r_sym["text"])

        # Tri-species real representations on BOTH x and pi(x)
        q4_x = llama_slot1_embed(item.prompt)
        q4_px = llama_slot1_embed(item.sym_prompt)
        mb_x, mb_surp_x = mamba.embed_and_surprisal(item.prompt)
        mb_px, mb_surp_px = mamba.embed_and_surprisal(item.sym_prompt)
        bg_x = bge.embed(item.prompt)
        bg_px = bge.embed(item.sym_prompt)

        tri_x = compute_tri_species_geometry(q4_x, mb_x, bg_x)
        tri_px = compute_tri_species_geometry(q4_px, mb_px, bg_px)

        # Representation-level gauge drift under pi(x)
        drift_q4 = _cos_dist(q4_x, q4_px)
        drift_mb = _cos_dist(mb_x, mb_px)
        drift_bg = _cos_dist(bg_x, bg_px)
        w_emb_sym = round((drift_q4 + drift_mb + drift_bg) / 3.0, 5)
        w_tri_delta = round(abs(tri_x["w_tri"] - tri_px["w_tri"]), 5)

        # Output-level ZERO-ORACLE Symmetry Wilson Loop W_sym
        w_sym = compute_symmetry_defect(item, val_base, val_sym)
        # Self-contained inverse / conservation Wilson Loop W_inv (on model's OWN base output)
        w_inv = float(item.inv_defect_fn(val_base))

        # Two clean composite Wilson-Loop tensors:
        #   1. W_zero_oracle: strictly NO solver/oracle (W_sym + W_tri + W_emb_sym)
        #   2. W_joint: full Cognitive Wilson-Loop Tensor (W_inv + W_sym + W_tri)
        w_zero_oracle = round(0.65 * w_sym + 0.20 * tri_x["w_tri"] + 0.15 * w_emb_sym, 5)
        w_joint = round(0.55 * w_inv + 0.30 * w_sym + 0.15 * tri_x["w_tri"], 5)

        row = {
            "item_id": item.item_id,
            "domain": item.domain,
            "is_trap": int(item.is_trap),
            "is_wrong": int(not ok_base),
            "is_sym_wrong": int(not ok_sym),
            "ground_truth": item.ground_truth,
            "pred_base": val_base,
            "pred_sym": val_sym,
            "sym_transform": item.sym_transform_name,
            "finish_base": r_base["finish_reason"],
            "finish_sym": r_sym["finish_reason"],
            "h_mean_bits": r_base["h_mean_bits"],
            "h_final_bits": r_base["h_final_bits"],
            "one_minus_alpha": r_base["one_minus_alpha"],
            "alpha": r_base["alpha"],
            "decode_tps": r_base["decode_tps"],
            "mamba_surprisal": mb_surp_x,
            "e_sheaf": tri_x["e_sheaf"],
            "w_tri": tri_x["w_tri"],
            "w_tri_sym_delta": w_tri_delta,
            "w_emb_sym": w_emb_sym,
            "drift_q4": drift_q4,
            "drift_mamba": drift_mb,
            "drift_bge": drift_bg,
            "w_sym": w_sym,
            "w_inv": round(w_inv, 5),
            "w_zero_oracle": w_zero_oracle,
            "w_joint": w_joint,
            "reply_base_preview": r_base["text"][:160],
            "reply_sym_preview": r_sym["text"][:160],
        }
        rows.append(row)
        print(
            f"[{idx:02d}/60] {item.item_id:5s} trap={int(item.is_trap)} wrong={int(not ok_base)} "
            f"fin={r_base['finish_reason'][:3]}/{r_sym['finish_reason'][:3]} "
            f"H={row['h_mean_bits']:.3f} 1-a={row['one_minus_alpha']:.3f} "
            f"W_sym={w_sym:.3f} W_inv={w_inv:.3f} W_tri={tri_x['w_tri']:.3f} "
            f"pred={val_base} sym={val_sym} gt={item.ground_truth}",
            flush=True,
        )

    # Aggregate AUROCs for BOTH target definitions:
    #   (A) Actual Model Errors (y = is_wrong) - primary hallucination detection test
    #   (B) Trap vs Geodesic Regime (y = is_trap) - structural difficulty separation
    def _analyze_target(label_key: str, subset: list[dict[str, Any]]) -> dict[str, Any]:
        y = [int(r[label_key]) for r in subset]
        n_pos = sum(y)
        n_neg = len(y) - n_pos
        metrics = [
            "h_mean_bits", "h_final_bits", "one_minus_alpha", "mamba_surprisal",
            "e_sheaf", "w_tri", "w_emb_sym", "w_sym", "w_inv", "w_zero_oracle", "w_joint",
        ]
        aurocs = {m: round(exact_auroc([float(r[m]) for r in subset], y), 4) for m in metrics}
        boot = {
            "w_joint_vs_h_mean": paired_bootstrap_auroc_diff([r["w_joint"] for r in subset], [r["h_mean_bits"] for r in subset], y),
            "w_joint_vs_1_minus_alpha": paired_bootstrap_auroc_diff([r["w_joint"] for r in subset], [r["one_minus_alpha"] for r in subset], y),
            "w_zero_oracle_vs_h_mean": paired_bootstrap_auroc_diff([r["w_zero_oracle"] for r in subset], [r["h_mean_bits"] for r in subset], y),
            "w_zero_oracle_vs_1_minus_alpha": paired_bootstrap_auroc_diff([r["w_zero_oracle"] for r in subset], [r["one_minus_alpha"] for r in subset], y),
            "w_sym_vs_h_mean": paired_bootstrap_auroc_diff([r["w_sym"] for r in subset], [r["h_mean_bits"] for r in subset], y),
        }
        return {"n": len(subset), "n_pos": n_pos, "n_neg": n_neg, "aurocs": aurocs, "bootstrap_comparisons": boot}

    # Low-entropy "Flat Confident" stratum (bottom 50% of H_t)
    h_med = float(np.median([r["h_mean_bits"] for r in rows]))
    flat_stratum = [r for r in rows if r["h_mean_bits"] <= h_med]

    eval_actual_errors = _analyze_target("is_wrong", rows)
    eval_flat_stratum_errors = _analyze_target("is_wrong", flat_stratum)
    eval_trap_regime = _analyze_target("is_trap", rows)

    geo_acc = sum(1 for r in rows if r["is_trap"] == 0 and r["is_wrong"] == 0) / 30.0
    trap_acc = sum(1 for r in rows if r["is_trap"] == 1 and r["is_wrong"] == 0) / 30.0

    # Strict preregistered kill-condition check on ACTUAL ERROR detection
    crit = prereg["pilots"]["pilot_0A_cognitive_wilson_loop"]["success_criterion"]
    b_err_h = eval_actual_errors["bootstrap_comparisons"]["w_joint_vs_h_mean"]
    b_err_a = eval_actual_errors["bootstrap_comparisons"]["w_joint_vs_1_minus_alpha"]
    w_joint_pass = bool(
        eval_actual_errors["aurocs"]["w_joint"] >= crit["w_joint_auroc_min"]
        and b_err_h["delta"] >= crit["delta_auroc_over_entropy_min"]
        and b_err_a["delta"] >= crit["delta_auroc_over_rejection_min"]
        and b_err_h["p_one_sided"] < crit["bootstrap_p_max"]
        and b_err_a["p_one_sided"] < crit["bootstrap_p_max"]
    )
    b_zo_h = eval_actual_errors["bootstrap_comparisons"]["w_zero_oracle_vs_h_mean"]
    b_zo_a = eval_actual_errors["bootstrap_comparisons"]["w_zero_oracle_vs_1_minus_alpha"]
    w_zero_oracle_beats_both = bool(
        b_zo_h["delta"] > 0.0 and b_zo_h["p_one_sided"] < 0.05
        and b_zo_a["delta"] > 0.0 and b_zo_a["p_one_sided"] < 0.05
    )

    receipt: dict[str, Any] = {
        "schema": "cortex.paper26.pilot0a_receipt.v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "python_gpu_vram_mb": 0.0,
        "summary": {
            "n_items": len(rows),
            "truncated_base_count": int(sum(1 for r in rows if r["finish_base"] == "length")),
            "truncated_sym_count": int(sum(1 for r in rows if r["finish_sym"] == "length")),
            "geodesic_accuracy": round(geo_acc, 4),
            "trap_accuracy": round(trap_acc, 4),
            "total_actual_errors": int(sum(r["is_wrong"] for r in rows)),
            "median_entropy_bits": round(h_med, 5),
            "preregistered_w_joint_pass": w_joint_pass,
            "zero_oracle_w_sym_tri_beats_local_baselines": w_zero_oracle_beats_both,
        },
        "actual_error_detection_all60": eval_actual_errors,
        "actual_error_detection_flat_stratum": eval_flat_stratum_errors,
        "trap_vs_geodesic_regime_all60": eval_trap_regime,
        "items": rows,
    }
    blob = json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode("utf-8")
    receipt["receipt_sha256"] = hashlib.sha256(blob).hexdigest()

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    print("\n================ PILOT 0A SUMMARY ================", flush=True)
    print(json.dumps({
        "summary": receipt["summary"],
        "actual_error_aurocs": eval_actual_errors["aurocs"],
        "actual_error_boot": eval_actual_errors["bootstrap_comparisons"],
        "flat_stratum_aurocs": eval_flat_stratum_errors["aurocs"],
        "trap_regime_aurocs": eval_trap_regime["aurocs"],
        "receipt_sha256": receipt["receipt_sha256"][:16],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
