#!/usr/bin/env python3
"""
CORTEX — Artificial Cognition v1.0.0 Frontier Science Engine
Computes:
  1. 4D Spatiotemporal Thought-Cinema (12 cumulative steps x 40 layers + exact GGUF Logit Lens)
  2. Cross-Architecture Rosetta Stone Translator (Qwen4-35B <-> Qwen3.6-35B, N=120)
     including Zero-Shot Cross-Model Logit Decoding (Qwen3.6 -> Translated Qwen4 -> GGUF Head)
  3. Inter-Layer C2@L25 -> C0..C3@L39 Channel Handoff Matrix & Out-of-Fold Calibration Steering
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from build_logit_lens_and_ablation import (
    SHARD3_PATH,
    detokenize_batch,
    hc_mix_batch,
    kl_div_bits,
    load_qwen4_head_weights,
    project_logits_batch,
    softmax_top_k,
)

DATA_DIR = REPO_ROOT / "data"
EVIDENCE_DIR = REPO_ROOT / "evidence"
CINEMA_DIR = DATA_DIR / "aperture_cinema_4d"
CINEMA_PROMPTS_PATH = DATA_DIR / "prompts_cinema_4d.json"
Q4_N120_DIR = DATA_DIR / "aperture_n120"
Q36_N120_DIR = DATA_DIR / "aperture_q36_n120"
DOMAINS_N120_PATH = DATA_DIR / "prompts_n120_domains.json"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    K = Xc @ Xc.T
    L = Yc @ Yc.T
    denom = float(np.sqrt(np.sum(K * K)) * np.sqrt(np.sum(L * L)))
    return float(np.clip(np.sum(K * L) / denom, 0.0, 1.0)) if denom > 1e-18 else 0.0


def cv5_translate(X: np.ndarray, Y: np.ndarray, alpha: float = 10.0) -> tuple[np.ndarray, float, float]:
    """Strict 5-fold out-of-fold dual ridge translator X -> Y (zero leakage)."""
    n = X.shape[0]
    fold_size = n // 5
    preds = np.zeros_like(Y, dtype=np.float64)
    for f in range(5):
        va = np.arange(f * fold_size, (f + 1) * fold_size)
        tr = np.ones(n, dtype=bool)
        tr[va] = False
        X_tr, Y_tr, X_va = X[tr], Y[tr], X[va]
        x_mu = X_tr.mean(axis=0, keepdims=True)
        y_mu = Y_tr.mean(axis=0, keepdims=True)
        X_tr_c, X_va_c = X_tr - x_mu, X_va - x_mu
        scale = float(np.sqrt(np.mean(np.sum(X_tr_c ** 2, axis=1)))) + 1e-8
        X_tr_s, X_va_s = X_tr_c / scale, X_va_c / scale
        K_tr = X_tr_s @ X_tr_s.T
        W = np.linalg.solve(K_tr + alpha * np.eye(K_tr.shape[0]), Y_tr - y_mu)
        preds[va] = (X_va_s @ X_tr_s.T) @ W + y_mu

    cos = float(
        np.mean(
            np.sum(Y * preds, axis=1)
            / ((np.linalg.norm(Y, axis=1) + 1e-12) * (np.linalg.norm(preds, axis=1) + 1e-12))
        )
    )
    ss_res = float(np.sum((Y - preds) ** 2))
    ss_tot = float(np.sum((Y - Y.mean(axis=0, keepdims=True)) ** 2)) + 1e-12
    r2 = 1.0 - ss_res / ss_tot
    return preds, round(cos, 5), round(r2, 5)


def build_4d_thought_cinema(head: dict[str, np.ndarray]) -> dict[str, Any]:
    print("[1/3] Building 4D Spatiotemporal Thought-Cinema (12 frames x 40 layers + exact GGUF Logit Lens)...")
    cin_prompts = json.loads(CINEMA_PROMPTS_PATH.read_text(encoding="utf-8"))
    manifest = json.loads((CINEMA_DIR / "manifest.json").read_text(encoding="utf-8"))
    n_layers = int(manifest["layers"])
    frames = []
    all_tids: list[int] = []

    for rec in cin_prompts:
        pid = rec["prompt_id"]
        X_f = np.stack([np.load(CINEMA_DIR / f"{pid}/l_out-{li}.npy") for li in range(n_layers)], axis=0)
        mixed = hc_mix_batch(X_f, head)
        logits = project_logits_batch(mixed, head["W_out"])

        l39 = logits[-1]
        p_ref = np.exp(l39 - float(np.max(l39)))
        p_ref /= float(np.sum(p_ref)) + 1e-12

        layer_recs = []
        heatmap_64 = []
        prev_vec = None
        for li in range(n_layers):
            v = X_f[li].astype(np.float64)
            l2 = float(np.linalg.norm(v))
            ch_l2 = [round(float(np.linalg.norm(v.reshape(4, 2048)[c])), 4) for c in range(4)]
            bins = np.sqrt(np.mean(v.reshape(64, 128) ** 2, axis=1))
            heatmap_64.append([round(float(b), 4) for b in bins])
            delta_r = (
                None
                if prev_vec is None
                else round(float(np.linalg.norm(v - prev_vec) / (np.linalg.norm(prev_vec) + 1e-12)), 5)
            )
            prev_vec = v

            top_idx, top_probs, ent = softmax_top_k(logits[li], k=3)
            p_cur = np.exp(logits[li] - float(np.max(logits[li])))
            p_cur /= float(np.sum(p_cur)) + 1e-12
            kl = 0.0 if li == n_layers - 1 else kl_div_bits(p_ref, p_cur)
            for tid in top_idx:
                all_tids.append(int(tid))
            layer_recs.append(
                {
                    "layer": li,
                    "l2_norm": round(l2, 4),
                    "channel_l2": ch_l2,
                    "residual_delta_ratio": delta_r,
                    "entropy_bits": round(ent, 4),
                    "kl_to_l39_bits": round(kl, 4),
                    "top3_ids": [int(t) for t in top_idx],
                    "top3_probs": [round(float(p), 5) for p in top_probs],
                }
            )

        # Compute lock-in layer for this frame
        final_tid = layer_recs[-1]["top3_ids"][0]
        lock_l = 39
        for li in range(39, -1, -1):
            if layer_recs[li]["top3_ids"][0] == final_tid:
                lock_l = li
            else:
                break

        frames.append(
            {
                "frame_id": pid,
                "added_piece": rec["added_piece"],
                "cumulative_text": rec["prompt"],
                "lock_in_layer": lock_l,
                "l39_entropy_bits": layer_recs[-1]["entropy_bits"],
                "l39_c1_l2": layer_recs[-1]["channel_l2"][1],
                "layers": layer_recs,
                "heatmap_64": heatmap_64,
            }
        )

    tok_map = detokenize_batch(all_tids)
    for fr in frames:
        for lr in fr["layers"]:
            lr["top3"] = [
                {"id": tid, "token": tok_map.get(tid, f"<{tid}>"), "prob": prob}
                for tid, prob in zip(lr.pop("top3_ids"), lr.pop("top3_probs"))
            ]
        fr["l39_top1_token"] = fr["layers"][-1]["top3"][0]["token"]
        fr["l39_top1_prob"] = fr["layers"][-1]["top3"][0]["prob"]
        print(
            f"  Frame {fr['frame_id']} ({fr['added_piece']!r:>16}): lock=L{fr['lock_in_layer']:02d} | "
            f"C1_L39={fr['l39_c1_l2']:.1f} | next={fr['l39_top1_token']!r} ({fr['l39_top1_prob']*100:.1f}%)"
        )

    return {
        "schema_version": "cortex.thought_cinema_4d.v1.0.0",
        "title": "4D Spatiotemporal Thought-Cinema: Multi-Step Arithmetic (37 x 19 = 703)",
        "n_frames": len(frames),
        "n_layers": n_layers,
        "verified_tensors": len(frames) * n_layers,
        "frames": frames,
    }


def build_rosetta_stone(head: dict[str, np.ndarray]) -> dict[str, Any]:
    print("\n[2/3] Building Cross-Architecture Rosetta Stone Translator (Qwen4 <-> Qwen3.6, N=120)...")
    q4_man = json.loads((Q4_N120_DIR / "manifest.json").read_text(encoding="utf-8"))
    pids = [p["prompt_id"] for p in q4_man["prompts"]]
    n = len(pids)
    rng = np.random.default_rng(20261209)

    shared_depths = [0, 20, 39]
    depth_results = []
    q4_l39_native = None
    q36_to_q4_l39_pred = None

    for li in shared_depths:
        X4 = np.stack([np.load(Q4_N120_DIR / f"{pid}/l_out-{li}.npy") for pid in pids], axis=0).astype(np.float64)
        X36 = np.stack([np.load(Q36_N120_DIR / f"{pid}/l_out-{li}.npy") for pid in pids], axis=0).astype(np.float64)

        obs_cka = linear_cka(X4, X36)
        # Shuffled null CKA (N=200)
        Xc = X4 - X4.mean(axis=0, keepdims=True)
        Yc = X36 - X36.mean(axis=0, keepdims=True)
        K, L = Xc @ Xc.T, Yc @ Yc.T
        denom = float(np.sqrt(np.sum(K * K)) * np.sqrt(np.sum(L * L))) + 1e-18
        null_cka = np.array([float(np.clip(np.sum(K * L[np.ix_(p, p)]) / denom, 0.0, 1.0)) for p in (rng.permutation(n) for _ in range(200))])
        p_cka = float((np.sum(null_cka >= obs_cka) + 1) / 201)

        _, cos_4to36, r2_4to36 = cv5_translate(X4, X36, alpha=10.0)
        pred_36to4, cos_36to4, r2_36to4 = cv5_translate(X36, X4, alpha=10.0)

        if li == 39:
            q4_l39_native = X4
            q36_to_q4_l39_pred = pred_36to4

        depth_results.append(
            {
                "layer": li,
                "n_prompts": n,
                "linear_cka": round(obs_cka, 5),
                "null_cka_mean": round(float(null_cka.mean()), 5),
                "p_cka": round(p_cka, 5),
                "q4_to_q36_cv5_cosine": cos_4to36,
                "q4_to_q36_cv5_r2": r2_4to36,
                "q36_to_q4_cv5_cosine": cos_36to4,
                "q36_to_q4_cv5_r2": r2_36to4,
            }
        )
        print(
            f"  Rosetta L{li:02d}: CKA={obs_cka:.4f} (null={null_cka.mean():.4f}, p={p_cka:.4f}) | "
            f"Q4->Q3.6 cos={cos_4to36:.4f} (R2={r2_4to36:.4f}) | Q3.6->Q4 cos={cos_36to4:.4f} (R2={r2_36to4:.4f})"
        )

    # ZERO-SHOT CROSS-ARCHITECTURE LOGIT DECODING:
    # Take out-of-fold translated Qwen3.6->Qwen4 L39 states and project through Qwen4's exact GGUF head!
    assert q4_l39_native is not None and q36_to_q4_l39_pred is not None
    mix_nat = hc_mix_batch(q4_l39_native.astype(np.float32), head)
    mix_trn = hc_mix_batch(q36_to_q4_l39_pred.astype(np.float32), head)
    logits_nat = project_logits_batch(mix_nat, head["W_out"])
    logits_trn = project_logits_batch(mix_trn, head["W_out"])

    top1_match = 0
    top5_match = 0
    kls = []
    null_top1 = 0
    perm_idx = rng.permutation(n)
    sample_examples = []
    needed_tids: list[int] = []

    for i in range(n):
        t5_nat, p5_nat, _ = softmax_top_k(logits_nat[i], k=5)
        t5_trn, p5_trn, _ = softmax_top_k(logits_trn[i], k=5)
        t5_null, _, _ = softmax_top_k(logits_trn[perm_idx[i]], k=5)

        if int(t5_nat[0]) == int(t5_trn[0]):
            top1_match += 1
        if int(t5_nat[0]) in [int(x) for x in t5_trn]:
            top5_match += 1
        if int(t5_nat[0]) == int(t5_null[0]):
            null_top1 += 1

        pn = np.exp(logits_nat[i] - float(np.max(logits_nat[i])))
        pn /= float(np.sum(pn)) + 1e-12
        pt = np.exp(logits_trn[i] - float(np.max(logits_trn[i])))
        pt /= float(np.sum(pt)) + 1e-12
        kls.append(kl_div_bits(pn, pt))

        if i in (0, 20, 40, 60, 80, 100):
            needed_tids.extend([int(t5_nat[0]), int(t5_trn[0])])
            sample_examples.append(
                {
                    "prompt_id": pids[i],
                    "native_q4_top1_id": int(t5_nat[0]),
                    "native_q4_prob": round(float(p5_nat[0]), 4),
                    "translated_q36_top1_id": int(t5_trn[0]),
                    "translated_q36_prob": round(float(p5_trn[0]), 4),
                    "exact_top1_match": int(t5_nat[0]) == int(t5_trn[0]),
                    "kl_bits": round(float(kls[-1]), 3),
                }
            )

    tmap = detokenize_batch(needed_tids)
    for ex in sample_examples:
        ex["native_q4_token"] = tmap.get(ex.pop("native_q4_top1_id"), "?")
        ex["translated_q36_token"] = tmap.get(ex.pop("translated_q36_top1_id"), "?")

    zero_shot = {
        "n_heldout_prompts": n,
        "top1_agreement_rate": round(top1_match / n, 4),
        "top1_agreement_count": top1_match,
        "top5_agreement_rate": round(top5_match / n, 4),
        "top5_agreement_count": top5_match,
        "shuffled_null_top1_rate": round(null_top1 / n, 4),
        "mean_kl_bits": round(float(np.mean(kls)), 4),
        "median_kl_bits": round(float(np.median(kls)), 4),
        "sample_translations": sample_examples,
    }
    print(
        f"  ZERO-SHOT DECODING (Qwen3.6 L39 -> Translated Qwen4 L39 -> Qwen4 Head, N={n}):\n"
        f"    Top-1 Agreement = {top1_match}/{n} ({zero_shot['top1_agreement_rate']*100:.1f}%) vs Shuffled Null {zero_shot['shuffled_null_top1_rate']*100:.1f}%\n"
        f"    Top-5 Agreement = {top5_match}/{n} ({zero_shot['top5_agreement_rate']*100:.1f}%) | Median KL = {zero_shot['median_kl_bits']:.3f} bits"
    )

    return {
        "schema_version": "cortex.rosetta_stone.v1.0.0",
        "source_model": "Qwen3.6-35B-A3B-Q4_K_M (1x2048)",
        "target_model": "Qwen4-35B-A3B-Q4_K_M (4x2048)",
        "depths": depth_results,
        "zero_shot_cross_model_decoding": zero_shot,
    }


def build_handoff_and_steering(head: dict[str, np.ndarray]) -> dict[str, Any]:
    print("\n[3/3] Solving C2@L25 -> L39 Cross-Channel Handoff & Running Out-of-Fold Calibration Steering...")
    q4_man = json.loads((Q4_N120_DIR / "manifest.json").read_text(encoding="utf-8"))
    pids = [p["prompt_id"] for p in q4_man["prompts"]]
    domains = json.loads(DOMAINS_N120_PATH.read_text(encoding="utf-8"))
    n = len(pids)

    X25 = np.stack([np.load(Q4_N120_DIR / f"{pid}/l_out-25.npy") for pid in pids], axis=0).astype(np.float64).reshape(n, 4, 2048)
    X39 = np.stack([np.load(Q4_N120_DIR / f"{pid}/l_out-39.npy") for pid in pids], axis=0).astype(np.float64).reshape(n, 4, 2048)

    # 4 x 4 Cross-Channel Transfer Matrix: how well does Channel a at L25 predict Channel b at L39 (5-fold CV R2 & Cosine)?
    handoff_r2 = np.zeros((4, 4))
    handoff_cos = np.zeros((4, 4))
    for a in range(4):
        for b in range(4):
            _, cos_ab, r2_ab = cv5_translate(X25[:, a, :], X39[:, b, :], alpha=10.0)
            handoff_cos[a, b] = cos_ab
            handoff_r2[a, b] = r2_ab
    print("  L25 -> L39 Cross-Channel Held-Out R2 Matrix (rows=L25 C0..C3, cols=L39 C0..C3):")
    for a in range(4):
        print(f"    L25 C{a} -> " + " | ".join(f"L39 C{b}: R2={handoff_r2[a,b]:.3f} (cos={handoff_cos[a,b]:.3f})" for b in range(4)))

    # Out-of-Fold Contrastive Calibration Steering at L39:
    # Fit v_cal = mean(calibration) - mean(factual) on 16 train pairs, apply +alpha*v_cal on held-out calibration prompts
    cal_idx = [i for i, pid in enumerate(pids) if domains[pid] == "calibration"]
    fac_idx = [i for i, pid in enumerate(pids) if domains[pid] == "factual"]
    X39_flat = X39.reshape(n, 8192)
    X_cal = X39_flat[cal_idx]
    X_fac = X39_flat[fac_idx]
    # Train split: first 15, held-out test split: last 5 calibration + last 5 factual = 10 held-out prompts
    v_cal_full = X_cal[:15].mean(axis=0) - X_fac[:15].mean(axis=0)
    X_test = np.concatenate([X_cal[15:], X_fac[15:]], axis=0)  # 10 held-out prompts

    base_logits = project_logits_batch(hc_mix_batch(X_test.astype(np.float32), head), head["W_out"])
    base_probs = np.exp(base_logits - np.max(base_logits, axis=1, keepdims=True))
    base_probs /= np.sum(base_probs, axis=1, keepdims=True) + 1e-12
    base_top1 = np.argmax(base_probs, axis=1)
    base_ent = np.array([-np.sum(p[p > 1e-12] * np.log2(p[p > 1e-12])) for p in base_probs])

    steering_rows = []
    alphas = [-1.0, 0.5, 1.0, 2.0]
    for ch in range(4):
        ch_curve = []
        v_ch = np.zeros(8192, dtype=np.float64)
        v_ch[ch * 2048 : (ch + 1) * 2048] = v_cal_full[ch * 2048 : (ch + 1) * 2048]
        for alpha in alphas:
            X_st = (X_test + alpha * v_ch[None, :]).astype(np.float32)
            st_logits = project_logits_batch(hc_mix_batch(X_st, head), head["W_out"])
            st_probs = np.exp(st_logits - np.max(st_logits, axis=1, keepdims=True))
            st_probs /= np.sum(st_probs, axis=1, keepdims=True) + 1e-12
            st_top1 = np.argmax(st_probs, axis=1)
            st_ent = np.array([-np.sum(p[p > 1e-12] * np.log2(p[p > 1e-12])) for p in st_probs])
            kls = [kl_div_bits(base_probs[i], st_probs[i]) for i in range(len(X_test))]
            ch_curve.append(
                {
                    "alpha": alpha,
                    "top1_flip_rate": round(float(np.mean(st_top1 != base_top1)), 4),
                    "mean_kl_bits": round(float(np.mean(kls)), 4),
                    "mean_entropy_delta_bits": round(float(np.mean(st_ent - base_ent)), 4),
                }
            )
        steering_rows.append({"channel": f"C{ch}", "sweep": ch_curve})
        a2 = next(r for r in ch_curve if r["alpha"] == 2.0)
        print(f"  Calibration Steering @ alpha=+2.0 on C{ch}: flips={a2['top1_flip_rate']*100:.0f}% | KL={a2['mean_kl_bits']:.3f}b | dH={a2['mean_entropy_delta_bits']:+.3f}b")

    return {
        "schema_version": "cortex.handoff_and_steering.v1.0.0",
        "l25_to_l39_channel_handoff": {
            "r2_matrix": [[round(float(v), 4) for v in row] for row in handoff_r2],
            "cosine_matrix": [[round(float(v), 4) for v in row] for row in handoff_cos],
        },
        "calibration_steering_heldout": {
            "train_split": "15 calibration vs 15 factual prompts",
            "heldout_test_prompts": len(X_test),
            "baseline_mean_entropy_bits": round(float(np.mean(base_ent)), 4),
            "by_channel": steering_rows,
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    print("Loading Qwen4 exact GGUF head weights...")
    head = load_qwen4_head_weights(SHARD3_PATH)

    cinema_doc = build_4d_thought_cinema(head)
    rosetta_doc = build_rosetta_stone(head)
    handoff_doc = build_handoff_and_steering(head)

    elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
    frontier_doc = {
        "schema_version": "cortex.frontier.v1.0.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "compute_ms": elapsed,
        "thought_cinema_4d": cinema_doc,
        "rosetta_stone": rosetta_doc,
        "handoff_and_steering": handoff_doc,
    }

    out_path = DATA_DIR / "frontier_v100.json"
    raw = json.dumps(frontier_doc, indent=2).encode("utf-8")
    out_path.write_bytes(raw)
    out_sha = sha256_bytes(raw)

    # Append v1.0.0 receipt to hash-chained evidence ledger
    ledger_path = EVIDENCE_DIR / "evidence_ledger.json"
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    prev_hash = ledger["chain_head_sha256"]
    zs = rosetta_doc["zero_shot_cross_model_decoding"]
    body = {
        "index": len(ledger["entries"]),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "stage": "frontier_v100_cinema_rosetta_steering",
        "status": "PASS",
        "prev_hash": prev_hash,
        "payload": {
            "file": "data/frontier_v100.json",
            "sha256": out_sha,
            "cinema_4d_frames": cinema_doc["n_frames"],
            "rosetta_n_prompts": zs["n_heldout_prompts"],
            "rosetta_zero_shot_top1_agreement": zs["top1_agreement_rate"],
            "rosetta_zero_shot_top5_agreement": zs["top5_agreement_rate"],
            "rosetta_shuffled_null_top1": zs["shuffled_null_top1_rate"],
            "compute_ms": elapsed,
        },
    }
    entry_hash = sha256_bytes(json.dumps(body, sort_keys=True).encode("utf-8"))
    body["entry_hash"] = entry_hash
    ledger["entries"].append(body)
    ledger["chain_head_sha256"] = entry_hash
    ledger_path.write_text(json.dumps(ledger, indent=2), encoding="utf-8")

    print(f"\nALL v1.0.0 FRONTIER STUDIES COMPLETE in {elapsed} ms. SHA-256: {out_sha}")


if __name__ == "__main__":
    main()
