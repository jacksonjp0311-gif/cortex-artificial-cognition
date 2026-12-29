"""
CORTEX v83.0 Phase 0B Falsification Pilot: Lossless Pure-CPU Q8_0 Bilinear
Selector Adaptation on Copied DFlash-2 GGUF (`selector_predecessor` /
`selector_successor`, 248320 x 256).

Strictly never mutates the original DFlash-2 GGUF; works on a temporary copy,
harvests real Qwen4-35B-A3B-CORTEX-v2 open-prose token bigrams via /tokenize,
applies a bounded trust-region Q8_0 update via cortex_lab.gguf_inplace_merger,
and evaluates held-out open-prose + math controls against stock DFlash-2 Q8_0.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import tempfile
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

from cortex_lab.gguf_inplace_merger import merge_delta_into_ggml_bytes
from cortex_lab.gguf_xray import dequantize_ggml_blocks, open_gguf_index

LLAMA_EXE = pathlib.Path(r"C:\Users\jacks\peg-public\runtime\llama-qwen4-b12977\llama-server.exe")
HOST_GGUF = pathlib.Path(r"C:\Users\jacks\.gemini\antigravity\scratch\qwen4-cortex-v2\hf_release\gguf\Qwen4-35B-A3B-CORTEX-v2-Q4_K_M-00001-of-00003.gguf")
DFLASH_Q8 = pathlib.Path(r"C:\Users\jacks\PEGASUS\models\drafts\dflash2-Qwen4-35B-A3B-Q8_0.gguf")
PORT = 18799
OUT_PATH = REPO / "data" / "pilot0B_bilinear_selector_q8_adapt.json"

TRAIN_PROMPTS: list[str] = [
    "Explain how unified LPDDR5X memory bandwidth shapes tri-species scheduling across GPU, CPU Mamba, and XDNA 2 NPU.",
    "Describe why cellular sheaf cohomology detects cross-substrate disagreement better than majority voting.",
    "How should an adaptive hardware governor couple critic quality signals with battery DC power limits?",
    "Summarize the role of zero-trust SHA-256 organ manifests and acyclic DAG validation in a local cognitive OS.",
    "Explain why Hopfield-Ninio kinetic proofreading reduces verification errors exponentially across independent stages.",
    "Compare submodular facility-location retrieval against naive top-k cosine similarity for episodic memory.",
    "How does black-box inverse-bijection holonomy expose confident hallucinations without white-box logit access?",
    "Outline a safe human-sovereignty sleep protocol separating proposal bundles from irreversible weight commits.",
    "Explain how band-gated epistemic actuation avoids both calm-chat over-hedging and spike oscillation.",
    "Discuss why non-evicting Slot-0 keepalive heartbeats matter for multi-turn DeltaNet KV prefix reuse.",
    "Describe the tradeoff between parallel block-diffusion drafting and MoE unique-expert union bandwidth.",
    "How can read-only autonomic organ reflexes verify isotope mass, optical cavity stability, and Z3 bounds?",
]

HELDOUT_PROSE: list[str] = [
    "How would you improve or fix a tri-species local AI operating system running on unified memory across GPU, CPU, and NPU?",
    "Explain intuitively why gauge-field holonomy and parallel transport reveal epistemic tension before errors reach the user.",
    "Discuss the long-term engineering tradeoffs between sovereign local AI operating systems and cloud reasoning APIs.",
    "How should a cybernetic control spine balance response latency against formal Z3 verification on battery power?",
    "Explain why preserving Slot-1 hidden-state geometry is essential when optimizing local MoE inference throughput.",
    "Describe how a cognitive epigenome modulates organ affinities while locking safety-critical germline verifiers.",
]

MATH_CONTROLS: list[str] = [
    "Derive step by step the exact eigenvalues and orthonormal eigenvectors of [[5, 2], [2, 2]], verifying trace and determinant.",
    "Write a concise Python function implementing radix-2 Cooley-Tukey FFT and a Parseval energy conservation test.",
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


def _launch_server(draft_path: pathlib.Path, k_max: int = 3, p_min: float = 0.0) -> tuple[subprocess.Popen[Any], pathlib.Path]:
    log_path = REPO / "data" / f"pilot0B_{draft_path.stem}.log"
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
        "--spec-draft-model", str(draft_path),
        "--spec-draft-n-max", str(k_max),
        "--spec-draft-p-min", f"{p_min:.2f}",
    ]
    lf = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=_gpu_env(), creationflags=0x08000000)
    lf.close()
    if not _wait_health(proc):
        raise RuntimeError(f"llama-server boot failed for {draft_path}")
    return proc, log_path


def _stop_server(proc: subprocess.Popen[Any], log_path: pathlib.Path) -> None:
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


def _chat(prompt: str, max_tokens: int = 160) -> dict[str, Any]:
    body = {
        "model": "qwen4",
        "messages": [
            {"role": "system", "content": "You are a concise AI systems engineer. Never use em dashes or en dashes."},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "id_slot": 0,
        "cache_prompt": False,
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
        "decode_tps": round(float(tm.get("predicted_per_second") or 0.0), 2),
        "pred_n": int(tm.get("predicted_n") or 0),
        "draft_n": dn,
        "draft_acc": da,
        "alpha": round(da / dn, 4) if dn > 0 else 0.0,
    }


def _tokenize(text: str) -> list[int]:
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/tokenize",
        data=json.dumps({"content": text, "add_special": False}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        d = json.loads(r.read().decode("utf-8"))
    return [int(x) for x in (d.get("tokens") or [])]


def patch_dflash2_bilinear_selector(
    src_gguf: pathlib.Path,
    dst_gguf: pathlib.Path,
    token_seqs: list[list[int]],
    *,
    rel_frob_budget: float = 0.03,
) -> dict[str, Any]:
    """
    Pure-CPU Q8_0 contrastive refinement of `selector_successor.weight` &
    `selector_predecessor.weight` on a copied DFlash-2 GGUF under Frobenius
    trust-region ||dW||_F <= rel_frob_budget * ||W||_F.
    """
    t0 = time.perf_counter()
    shutil.copyfile(src_gguf, dst_gguf)
    idx = open_gguf_index(str(dst_gguf))
    t_pred = idx.tensors["selector_predecessor.weight"]
    t_succ = idx.tensors["selector_successor.weight"]

    with open(dst_gguf, "rb") as f:
        f.seek(t_pred.absolute_offset)
        raw_pred = f.read(t_pred.nbytes)
        f.seek(t_succ.absolute_offset)
        raw_succ = f.read(t_succ.nbytes)

    W_pred = dequantize_ggml_blocks(raw_pred, tuple(t_pred.dims), t_pred.type_id)  # (248320, 256)
    W_succ = dequantize_ggml_blocks(raw_succ, tuple(t_succ.dims), t_succ.type_id)  # (248320, 256)
    vocab_n = W_pred.shape[0]

    # Collect unique bigrams (prev -> next) from CORTEX-v2 open-prose outputs
    pairs: list[tuple[int, int]] = []
    for seq in token_seqs:
        for a, b in zip(seq[:-1], seq[1:]):
            if 0 <= a < vocab_n and 0 <= b < vocab_n:
                pairs.append((a, b))

    rng = np.random.default_rng(8302)
    d_succ = np.zeros_like(W_succ, dtype=np.float32)
    d_pred = np.zeros_like(W_pred, dtype=np.float32)

    # Contrastive bilinear Hebbian step: pull W_succ[j] toward W_pred[i] minus mean of 4 random negatives
    neg_ids = rng.integers(0, vocab_n, size=(len(pairs), 4))
    for k, (i, j) in enumerate(pairs):
        vp = W_pred[i]
        vs = W_succ[j]
        vneg = W_succ[neg_ids[k]].mean(axis=0)
        d_succ[j] += (vp - 0.5 * vneg)
        d_pred[i] += (vs - 0.5 * vneg)

    # Enforce strict Frobenius trust-region ||dW||_F <= rel_frob_budget * ||W||_F
    def _scale_tr(dW: np.ndarray, W: np.ndarray) -> tuple[np.ndarray, float]:
        nw = float(np.linalg.norm(W)) + 1e-8
        nd = float(np.linalg.norm(dW)) + 1e-8
        scale = min(1.0, (rel_frob_budget * nw) / nd)
        return (dW * scale).astype(np.float32, copy=False), round((nd * scale) / nw, 5)

    d_succ_s, rel_s = _scale_tr(d_succ, W_succ)
    d_pred_s, rel_p = _scale_tr(d_pred, W_pred)

    new_succ_bytes, m_succ = merge_delta_into_ggml_bytes(
        raw_succ, tuple(t_succ.dims), t_succ.type_id, d_succ_s, mode="sr-stay", seed=83
    )
    new_pred_bytes, m_pred = merge_delta_into_ggml_bytes(
        raw_pred, tuple(t_pred.dims), t_pred.type_id, d_pred_s, mode="sr-stay", seed=84
    )
    assert len(new_succ_bytes) == len(raw_succ) and len(new_pred_bytes) == len(raw_pred)

    with open(dst_gguf, "r+b") as f:
        f.seek(t_succ.absolute_offset)
        f.write(new_succ_bytes)
        f.seek(t_pred.absolute_offset)
        f.write(new_pred_bytes)

    return {
        "n_bigrams": len(pairs),
        "rel_frob_succ": rel_s,
        "rel_frob_pred": rel_p,
        "succ_shrunk": int(m_succ.get("shrunk_blocks", 0)),
        "pred_shrunk": int(m_pred.get("shrunk_blocks", 0)),
        "patch_sec": round(time.perf_counter() - t0, 2),
        "dst_sha16": hashlib.sha256(dst_gguf.read_bytes()).hexdigest()[:16],
    }


def eval_draft(draft_path: pathlib.Path, label: str, harvest_train: bool = False) -> tuple[dict[str, Any], list[list[int]]]:
    proc, log_p = _launch_server(draft_path, k_max=3, p_min=0.0)
    train_seqs: list[list[int]] = []
    try:
        _chat("Say ok.", max_tokens=8)
        if harvest_train:
            for p in TRAIN_PROMPTS:
                r = _chat(p, max_tokens=140)
                toks = _tokenize(r["text"])
                if len(toks) >= 8:
                    train_seqs.append(toks)

        prose_res = [_chat(p, max_tokens=160) for p in HELDOUT_PROSE]
        math_res = [_chat(p, max_tokens=160) for p in MATH_CONTROLS]
        out = {
            "label": label,
            "heldout_prose_mean_tps": round(float(np.mean([r["decode_tps"] for r in prose_res])), 2),
            "heldout_prose_mean_alpha": round(float(np.mean([r["alpha"] for r in prose_res])), 4),
            "math_control_mean_tps": round(float(np.mean([r["decode_tps"] for r in math_res])), 2),
            "math_control_mean_alpha": round(float(np.mean([r["alpha"] for r in math_res])), 4),
            "prose_details": [{k: v for k, v in r.items() if k != "text"} for r in prose_res],
            "math_details": [{k: v for k, v in r.items() if k != "text"} for r in math_res],
        }
        print(
            f"[0B] {label:28s} | heldout_prose={out['heldout_prose_mean_tps']:6.2f} tok/s "
            f"(a={out['heldout_prose_mean_alpha']:.4f}) | math={out['math_control_mean_tps']:6.2f} tok/s "
            f"(a={out['math_control_mean_alpha']:.4f})",
            flush=True,
        )
        return out, train_seqs
    finally:
        _stop_server(proc, log_p)


def main() -> None:
    t0 = time.perf_counter()
    stock_res, train_seqs = eval_draft(DFLASH_Q8, "Stock_DFlash2_Q8_0", harvest_train=True)

    tmp_copy = pathlib.Path(tempfile.gettempdir()) / "dflash2_selector_pilot_Q8_0.gguf"
    try:
        patch_meta = patch_dflash2_bilinear_selector(DFLASH_Q8, tmp_copy, train_seqs, rel_frob_budget=0.03)
        print("[0B] PATCHED:", json.dumps(patch_meta), flush=True)
        adapted_res, _ = eval_draft(tmp_copy, "Adapted_Selector_Q8_0_rho003", harvest_train=False)
    finally:
        try:
            tmp_copy.unlink(missing_ok=True)
        except Exception:
            pass

    alpha_delta = round(adapted_res["heldout_prose_mean_alpha"] - stock_res["heldout_prose_mean_alpha"], 4)
    tps_delta = round(adapted_res["heldout_prose_mean_tps"] - stock_res["heldout_prose_mean_tps"], 2)
    math_delta_pct = round(
        100.0 * (adapted_res["math_control_mean_tps"] - stock_res["math_control_mean_tps"]) / max(1e-6, stock_res["math_control_mean_tps"]),
        2,
    )
    promoted = bool(alpha_delta >= 0.04 and tps_delta > 0.0 and math_delta_pct >= -1.0)
    payload = {
        "pilot": "Pilot_0B_Bilinear_Selector_Q8_0_Adaptation",
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "stock": stock_res,
        "patch_meta": patch_meta,
        "adapted": adapted_res,
        "alpha_delta_heldout_prose": alpha_delta,
        "tps_delta_heldout_prose": tps_delta,
        "math_control_tps_delta_pct": math_delta_pct,
        "promoted": promoted,
        "verdict": "PROMOTE_BILINEAR_ADAPT" if promoted else "HONEST_KILL_SELECTOR_INSUFFICIENT_BODY_DOMINANT",
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"SAVED {OUT_PATH} | verdict={payload['verdict']} | dAlpha={alpha_delta:+.4f} | dTPS={tps_delta:+.2f}", flush=True)


if __name__ == "__main__":
    main()
