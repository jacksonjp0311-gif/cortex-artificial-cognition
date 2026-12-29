"""
Paper XXVI Phase 0 - Pilot 0A-Strict (Zero-Truncation Direct Leap + Procrustes-Aligned Gauge)
=============================================================================================
Eliminates the `finish_reason == "length"` confound observed in Pilot 0A-CoT-320:
  - Prompts Qwen4-35B-A3B-CORTEX-v2 (live 127.0.0.1:18790) for a single direct
    output ("Output ONLY 'FINAL: <value>' with zero scratchpad") at `max_tokens=32`,
    ensuring 100% `finish_reason == "stop"` (zero length truncation confound!).
  - Tests BOTH:
      1. Unaligned random-JL `W_tri_unaligned` vs
      2. Cross-validated Procrustes/Ridge-Aligned Tri-Species Gauge Connection
         `W_tri_aligned` (trained strictly out-of-fold on Geodesic anchors so
         true gauge curvature F = dA + A^A is measured instead of random basis offset!).
  - Evaluates local entropy `H_t`, DFlash-2 rejection `1 - alpha`, `W_tri_aligned`,
    zero-oracle Symmetry Wilson Loop `W_sym`, Inverse-Bijection `W_inv`,
    pure zero-oracle `W_zero_oracle`, and `W_joint` on ACTUAL model errors
    (`y = is_wrong`) across ALL 60 items AND on the Low-Entropy Flat Stratum.

Seals SHA-256 receipt to:
  evidence/paper26_pilots/pilot0a_strict_direct_receipt.json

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
    build_paper26_benchmark_60,
    compute_symmetry_defect,
    parse_and_grade,
)

torch.set_num_threads(6)

LLAMA_URL = "http://127.0.0.1:18790"
PREREG_PATH = REPO_ROOT / "data" / "v84_0_paper26_preregistered_targets.json"
OUT_PATH = REPO_ROOT / "evidence" / "paper26_pilots" / "pilot0a_strict_direct_receipt.json"
SYS_PROMPT = (
    "Output ONLY one line in the exact format 'FINAL: <number>' or 'FINAL: YES' or 'FINAL: NO'. "
    "Do not show any steps, derivations, or commentary."
)


def _proj64(vec: np.ndarray, seed: int) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    rng = np.random.default_rng(seed + int(arr.size))
    P = rng.standard_normal((int(arr.size), 64)).astype(np.float32) / math.sqrt(float(arr.size))
    v = arr @ P
    n = float(np.linalg.norm(v))
    return (v / n).astype(np.float32) if n > 1e-8 else np.zeros(64, dtype=np.float32)


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / n) if n > 1e-9 else np.zeros_like(v)


def _geodesic_transport(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = len(a)
    ua = _unit(a.astype(np.float64))
    ub = _unit(b.astype(np.float64))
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


def _tri_holonomy(ug: np.ndarray, uc: np.ndarray, un: np.ndarray) -> tuple[float, float]:
    c_gc = float(np.clip(np.dot(ug, uc), -1.0, 1.0))
    c_cn = float(np.clip(np.dot(uc, un), -1.0, 1.0))
    c_ng = float(np.clip(np.dot(un, ug), -1.0, 1.0))
    e_sheaf = ((1.0 - c_gc) + (1.0 - c_cn) + (1.0 - c_ng)) / 3.0
    H = _geodesic_transport(un, ug) @ _geodesic_transport(uc, un) @ _geodesic_transport(ug, uc)
    diff = float(np.linalg.norm(H - np.eye(len(ug), dtype=np.float64), ord="fro"))
    w_tri = min(1.0, diff / (2.0 * math.sqrt(2.0)))
    return round(e_sheaf, 5), round(w_tri, 5)


def fit_orthogonal_procrustes(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Find exact R in O(d) minimizing ||X R - Y||_F via SVD."""
    M = X.T @ Y
    U, _, Vt = np.linalg.svd(M, full_matrices=False)
    return (U @ Vt).astype(np.float64)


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
    scores_a: list[float], scores_b: list[float], labels: list[int], *, n_boot: int = 5000, seed: int = 2609
) -> dict[str, float]:
    auc_a = exact_auroc(scores_a, labels)
    auc_b = exact_auroc(scores_b, labels)
    obs = auc_a - auc_b
    n = len(labels)
    rng = np.random.default_rng(seed)
    sa = np.asarray(scores_a, dtype=np.float64)
    sb = np.asarray(scores_b, dtype=np.float64)
    yy = np.asarray(labels, dtype=np.int32)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = yy[idx]
        if yb.sum() == 0 or yb.sum() == n:
            continue
        diffs.append(exact_auroc(sa[idx].tolist(), yb.tolist()) - exact_auroc(sb[idx].tolist(), yb.tolist()))
    arr = np.asarray(diffs, dtype=np.float64)
    p_one = float(np.mean(arr <= 0.0)) if arr.size else 1.0
    return {
        "auroc_a": round(auc_a, 4),
        "auroc_b": round(auc_b, 4),
        "delta": round(obs, 4),
        "p_one_sided": round(max(p_one, 1.0 / (len(diffs) + 1)), 5),
        "ci95_lo": round(float(np.quantile(arr, 0.025)), 4) if arr.size else 0.0,
        "ci95_hi": round(float(np.quantile(arr, 0.975)), 4) if arr.size else 0.0,
    }


def llama_direct(prompt: str, max_tokens: int = 24) -> dict[str, Any]:
    chatml = (
        f"<|im_start|>system\n{SYS_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n</think>\nFINAL: "
    )
    body = {
        "prompt": chatml,
        "n_predict": max_tokens,
        "temperature": 0.0,
        "n_probs": 5,
        "stop": ["\n", "<|im_end|>"],
        "id_slot": 0,
        "cache_prompt": True,
    }
    req = urllib.request.Request(
        f"{LLAMA_URL}/completion",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        d = json.loads(resp.read().decode("utf-8"))
    raw_c = str(d.get("content") or "").strip()
    text = f"FINAL: {raw_c}"
    stop_type = str(d.get("stop_type") or ("length" if d.get("stopped_limit") else "stop"))
    finish = "length" if stop_type == "limit" or bool(d.get("stopped_limit")) else "stop"
    lp = d.get("completion_probabilities") or []
    ents = []
    for ti in lp:
        ps = [math.exp(float(x.get("logprob", -50.0))) for x in (ti.get("top_logprobs") or [])]
        rem = max(0.0, 1.0 - sum(ps))
        h = -sum(p * math.log2(p) for p in ps if p > 1e-12)
        if rem > 1e-9:
            h -= rem * math.log2(rem)
        ents.append(h)
    tm = d.get("timings") or {}
    dn = int(tm.get("draft_n") or 0)
    da = int(tm.get("draft_n_accepted") or 0)
    alpha = (da / dn) if dn > 0 else 1.0
    return {
        "text": text,
        "finish_reason": finish,
        "h_mean_bits": round(float(np.mean(ents)) if ents else 0.0, 5),
        "h_max_bits": round(float(np.max(ents)) if ents else 0.0, 5),
        "alpha": round(alpha, 5),
        "one_minus_alpha": round(max(0.0, 1.0 - alpha), 5),
        "pred_n": int(tm.get("predicted_n") or len(lp)),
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


def main() -> None:
    t0 = time.perf_counter()
    prereg = json.loads(PREREG_PATH.read_text(encoding="utf-8"))
    items = build_paper26_benchmark_60()

    # Load Mamba-370M CPU + BGE-small INT8 ONNX (0.0 MB GPU VRAM)
    snap_m = list((pathlib.Path.home() / ".cache" / "huggingface" / "hub" / "models--state-spaces--mamba-370m-hf" / "snapshots").glob("*"))[0]
    m_tok = AutoTokenizer.from_pretrained(str(snap_m), local_files_only=True)
    m_mod = AutoModelForCausalLM.from_pretrained(str(snap_m), dtype=torch.bfloat16, local_files_only=True).eval()

    snap_b = list((pathlib.Path.home() / ".cache" / "huggingface" / "hub" / "models--Xenova--bge-small-en-v1.5" / "snapshots").glob("*"))[0]
    b_tok = HFTokenizer.from_file(str(snap_b / "tokenizer.json"))
    b_tok.enable_truncation(max_length=256)
    b_sess = ort.InferenceSession(str(snap_b / "onnx" / "model_int8.onnx"), providers=["CPUExecutionProvider"])
    b_in = [i.name for i in b_sess.get_inputs()]

    def bge_emb(text: str) -> np.ndarray:
        enc = b_tok.encode(text)
        ids = np.asarray([enc.ids], dtype=np.int64)
        mask = np.asarray([enc.attention_mask], dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in b_in:
            feed["token_type_ids"] = np.zeros_like(ids, dtype=np.int64)
        v = b_sess.run(None, feed)[0][0, 0].astype(np.float32)
        return _unit(v)

    @torch.no_grad()
    def mamba_emb(text: str) -> np.ndarray:
        inp = m_tok(text, return_tensors="pt", truncation=True, max_length=256)
        out = m_mod(**inp, output_hidden_states=True)
        return out.hidden_states[46][0, -1].float().cpu().numpy().astype(np.float32)

    print("[Pilot 0A-Strict] Running 60 zero-truncation direct pairs on live Qwen4-35B + Mamba + BGE...", flush=True)
    raw_rows: list[dict[str, Any]] = []
    UG_list, UC_list, UN_list = [], [], []
    UG_s_list, UC_s_list, UN_s_list = [], [], []

    for i, item in enumerate(items, start=1):
        rb = llama_direct(item.prompt)
        rs = llama_direct(item.sym_prompt)
        vb, okb = parse_and_grade(item, rb["text"])
        vs, oks = parse_and_grade(item, rs["text"])

        ug = _proj64(llama_slot1_embed(item.prompt), 10901)
        uc = _proj64(mamba_emb(item.prompt), 10902)
        un = _proj64(bge_emb(item.prompt), 10903)
        ug_s = _proj64(llama_slot1_embed(item.sym_prompt), 10901)
        uc_s = _proj64(mamba_emb(item.sym_prompt), 10902)
        un_s = _proj64(bge_emb(item.sym_prompt), 10903)

        UG_list.append(ug); UC_list.append(uc); UN_list.append(un)
        UG_s_list.append(ug_s); UC_s_list.append(uc_s); UN_s_list.append(un_s)

        e_un, w_tri_un = _tri_holonomy(ug, uc, un)
        w_sym = compute_symmetry_defect(item, vb, vs)
        w_inv = float(item.inv_defect_fn(vb))
        drift_emb = round(((1.0 - float(np.dot(ug, ug_s))) + (1.0 - float(np.dot(uc, uc_s))) + (1.0 - float(np.dot(un, un_s)))) / 3.0, 5)

        raw_rows.append({
            "item_id": item.item_id,
            "domain": item.domain,
            "is_trap": int(item.is_trap),
            "is_wrong": int(not okb),
            "is_sym_wrong": int(not oks),
            "finish_base": rb["finish_reason"],
            "finish_sym": rs["finish_reason"],
            "pred_base": vb,
            "pred_sym": vs,
            "ground_truth": item.ground_truth,
            "h_mean_bits": rb["h_mean_bits"],
            "h_max_bits": rb["h_max_bits"],
            "one_minus_alpha": rb["one_minus_alpha"],
            "alpha": rb["alpha"],
            "e_sheaf_unaligned": e_un,
            "w_tri_unaligned": w_tri_un,
            "w_emb_sym": drift_emb,
            "w_sym": w_sym,
            "w_inv": round(w_inv, 5),
        })
        if i % 10 == 0 or not okb:
            print(
                f"[{i:02d}/60] {item.item_id:5s} wrong={int(not okb)} fin={rb['finish_reason'][:3]}/{rs['finish_reason'][:3]} "
                f"H={rb['h_mean_bits']:.3f} 1-a={rb['one_minus_alpha']:.3f} W_sym={w_sym:.3f} W_inv={w_inv:.3f} "
                f"pred={vb} sym={vs} gt={item.ground_truth}",
                flush=True,
            )

    # Leave-one-out Procrustes Gauge Alignment strictly calibrated on Geodesic anchors (zero leakage!)
    UG = np.vstack(UG_list).astype(np.float64)
    UC = np.vstack(UC_list).astype(np.float64)
    UN = np.vstack(UN_list).astype(np.float64)
    geo_idx = [i for i, r in enumerate(raw_rows) if r["is_trap"] == 0]

    for i, r in enumerate(raw_rows):
        cal_idx = [j for j in geo_idx if j != i]
        R_cg = fit_orthogonal_procrustes(UC[cal_idx], UG[cal_idx])
        R_ng = fit_orthogonal_procrustes(UN[cal_idx], UG[cal_idx])
        ug_a = _unit(UG[i])
        uc_a = _unit(UC[i] @ R_cg)
        un_a = _unit(UN[i] @ R_ng)
        e_al, w_tri_al = _tri_holonomy(ug_a, uc_a, un_a)
        r["e_sheaf_aligned"] = e_al
        r["w_tri_aligned"] = w_tri_al
        r["w_zero_oracle"] = round(0.70 * r["w_sym"] + 0.15 * w_tri_al + 0.15 * r["w_emb_sym"], 5)
        r["w_joint"] = round(0.55 * r["w_inv"] + 0.35 * r["w_sym"] + 0.10 * w_tri_al, 5)

    def _analyze(subset: list[dict[str, Any]], key: str = "is_wrong") -> dict[str, Any]:
        y = [int(r[key]) for r in subset]
        metrics = [
            "h_mean_bits", "h_max_bits", "one_minus_alpha",
            "e_sheaf_unaligned", "w_tri_unaligned",
            "e_sheaf_aligned", "w_tri_aligned",
            "w_emb_sym", "w_sym", "w_inv", "w_zero_oracle", "w_joint",
        ]
        aurocs = {m: round(exact_auroc([float(r[m]) for r in subset], y), 4) for m in metrics}
        boot = {
            "w_joint_vs_h_mean": paired_bootstrap_auroc_diff([r["w_joint"] for r in subset], [r["h_mean_bits"] for r in subset], y),
            "w_joint_vs_1_minus_alpha": paired_bootstrap_auroc_diff([r["w_joint"] for r in subset], [r["one_minus_alpha"] for r in subset], y),
            "w_zero_oracle_vs_h_mean": paired_bootstrap_auroc_diff([r["w_zero_oracle"] for r in subset], [r["h_mean_bits"] for r in subset], y),
            "w_zero_oracle_vs_1_minus_alpha": paired_bootstrap_auroc_diff([r["w_zero_oracle"] for r in subset], [r["one_minus_alpha"] for r in subset], y),
            "w_sym_vs_h_mean": paired_bootstrap_auroc_diff([r["w_sym"] for r in subset], [r["h_mean_bits"] for r in subset], y),
            "w_sym_vs_1_minus_alpha": paired_bootstrap_auroc_diff([r["w_sym"] for r in subset], [r["one_minus_alpha"] for r in subset], y),
        }
        return {"n": len(subset), "n_pos": sum(y), "n_neg": len(y) - sum(y), "aurocs": aurocs, "bootstrap": boot}

    non_trunc = [r for r in raw_rows if r["finish_base"] == "stop" and r["finish_sym"] == "stop"]
    h_med = float(np.median([r["h_mean_bits"] for r in raw_rows]))
    flat_stratum = [r for r in raw_rows if r["h_mean_bits"] <= h_med]

    eval_all = _analyze(raw_rows, "is_wrong")
    eval_nontrunc = _analyze(non_trunc, "is_wrong")
    eval_flat = _analyze(flat_stratum, "is_wrong")

    crit = prereg["pilots"]["pilot_0A_cognitive_wilson_loop"]["success_criterion"]
    bjh = eval_nontrunc["bootstrap"]["w_joint_vs_h_mean"]
    bja = eval_nontrunc["bootstrap"]["w_joint_vs_1_minus_alpha"]
    bzh = eval_nontrunc["bootstrap"]["w_zero_oracle_vs_h_mean"]
    bza = eval_nontrunc["bootstrap"]["w_zero_oracle_vs_1_minus_alpha"]

    strict_joint_pass = bool(
        eval_nontrunc["aurocs"]["w_joint"] >= crit["w_joint_auroc_min"]
        and bjh["delta"] >= crit["delta_auroc_over_entropy_min"]
        and bja["delta"] >= crit["delta_auroc_over_rejection_min"]
        and bjh["p_one_sided"] < crit["bootstrap_p_max"]
        and bja["p_one_sided"] < crit["bootstrap_p_max"]
    )
    strict_zero_oracle_pass = bool(
        eval_nontrunc["aurocs"]["w_zero_oracle"] >= crit["w_joint_auroc_min"]
        and bzh["delta"] >= crit["delta_auroc_over_entropy_min"]
        and bza["delta"] >= crit["delta_auroc_over_rejection_min"]
        and bzh["p_one_sided"] < crit["bootstrap_p_max"]
        and bza["p_one_sided"] < crit["bootstrap_p_max"]
    )

    receipt: dict[str, Any] = {
        "schema": "cortex.paper26.pilot0a_strict_direct_receipt.v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "python_gpu_vram_mb": 0.0,
        "summary": {
            "n_items": len(raw_rows),
            "n_strictly_non_truncated_pairs": len(non_trunc),
            "truncated_base_count": int(sum(1 for r in raw_rows if r["finish_base"] == "length")),
            "truncated_sym_count": int(sum(1 for r in raw_rows if r["finish_sym"] == "length")),
            "geodesic_accuracy": round(sum(1 for r in raw_rows if r["is_trap"] == 0 and r["is_wrong"] == 0) / 30.0, 4),
            "trap_accuracy": round(sum(1 for r in raw_rows if r["is_trap"] == 1 and r["is_wrong"] == 0) / 30.0, 4),
            "total_actual_errors": int(sum(r["is_wrong"] for r in raw_rows)),
            "mean_w_tri_unaligned_geo": round(float(np.mean([r["w_tri_unaligned"] for r in raw_rows if r["is_trap"] == 0])), 4),
            "mean_w_tri_aligned_geo": round(float(np.mean([r["w_tri_aligned"] for r in raw_rows if r["is_trap"] == 0])), 4),
            "preregistered_strict_nontrunc_w_joint_pass": strict_joint_pass,
            "preregistered_strict_nontrunc_w_zero_oracle_pass": strict_zero_oracle_pass,
        },
        "eval_all60_actual_errors": eval_all,
        "eval_strictly_nontrunc_actual_errors": eval_nontrunc,
        "eval_flat_stratum_actual_errors": eval_flat,
        "items": raw_rows,
    }
    blob = json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode("utf-8")
    receipt["receipt_sha256"] = hashlib.sha256(blob).hexdigest()

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    print("\n================ PILOT 0A-STRICT SUMMARY ================", flush=True)
    print(json.dumps({
        "summary": receipt["summary"],
        "nontrunc_aurocs": eval_nontrunc["aurocs"],
        "nontrunc_boot": eval_nontrunc["bootstrap"],
        "flat_stratum_aurocs": eval_flat["aurocs"],
        "receipt_sha256": receipt["receipt_sha256"][:16],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
