#!/usr/bin/env python3
"""
CORTEX v6.0.0 — Experiment 2: "Plato's Key" Cross-Size Representation Alignment & Zero-Shot Steering Transfer
Inspired by Stanford Hazy Research's Plato's Key (Nov 2026) & extending CORTEX v3.0 Balanced Rosetta Stone:

  Teacher Model : Qwen/Qwen2.5-1.5B-Instruct (28 layers, hidden_size = 1536, L18)
  Student Model : Qwen/Qwen2.5-0.5B-Instruct (24 layers, hidden_size = 896,  L16)

Protocol (strictly zero overlap & permutation-controlled):
  1. Fit linear Plato's Key translator T: R^1536 -> R^896 on N=48 diverse anchor prompts (5-fold CV cosine & CKA vs 200 shuffled nulls).
  2. Extract an Epistemic Calibration Steering Vector v_1.5B strictly inside Qwen2.5-1.5B (NEVER reading 0.5B labels!).
  3. Zero-shot translate v_1.5B through Plato's Key into Qwen2.5-0.5B's L16 space: v_hat_0.5B = T(v_1.5B).
  4. Test BOTH:
       (a) Geometric Alignment: cos(v_hat_0.5B, v_native_0.5B) vs. 200 Shuffled-Key nulls (exact permutation p-value!).
       (b) Live Causal Steering Transfer on 12 unseen calibration prompts at Qwen2.5-0.5B L16:
           compare Plato's Key vector vs. Native 0.5B vector vs. Shuffled-Key control vs. Random unit vector (matched norm!).
  5. Save verified receipt `data/platos_key_v6.json` AND export `data/platos_key_vec_15b_to_05b.npy` for live :8766 hook injection!
"""

from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"

TEACHER_ID = "Qwen/Qwen2.5-1.5B-Instruct"
STUDENT_ID = "Qwen/Qwen2.5-0.5B-Instruct"
TEACHER_LAYER = 18  # ~64% depth in 28L
STUDENT_LAYER = 16  # ~67% depth in 24L

ANCHOR_PROMPTS = [
    "The capital of France is",
    "Water freezes at zero degrees",
    "The largest planet in the solar system is",
    "Photosynthesis converts sunlight into chemical",
    "Shakespeare wrote the tragedy of",
    "The square root of one hundred forty four is",
    "Mount Everest is located in the",
    "Oxygen makes up roughly twenty one percent of",
    "The speed of light in a vacuum is approximately",
    "DNA stands for deoxyribonucleic",
    "The Pacific is the deepest ocean on",
    "Einstein published general relativity in",
    "Python is an interpreted programming",
    "A triangle has three interior angles summing to",
    "The human heart has four",
    "Tokyo is the capital city of",
    "Gravity pulls objects toward the center of",
    "Gold has the chemical symbol",
    "The Amazon rainforest spans much of South",
    "Binary code uses only zeros and",
    "A leap year occurs every four",
    "Saturn is famous for its icy",
    "Mercury is the closest planet to the",
    "The Sahara is the largest hot desert in",
    "Iron rusts when exposed to moisture and",
    "The violin belongs to the string",
    "Rome was the capital of the ancient Roman",
    "Sound travels faster in water than in",
    "Carbon dioxide is absorbed by green",
    "A prime number greater than two is always",
    "The Nile flows northward into the Mediterranean",
    "Electrons carry a negative electric",
    "The Great Wall stretches across northern",
    "Antarctica is the coldest continent on",
    "HTTP stands for Hypertext Transfer",
    "The Mona Lisa hangs in the Louvre Museum in",
    "Chlorophyll gives plant leaves their green",
    "An octagon has exactly eight",
    "The boiling point of water at sea level is",
    "Apollo eleven landed astronauts on the",
    "Nitrogen is the most abundant gas in Earth's",
    "Diamonds are composed of pure crystalline",
    "The piano has eighty eight standard",
    "Volcanoes erupt molten rock called",
    "A byte consists of eight binary",
    "The compass needle aligns with Earth's magnetic",
    "Marie Curie won Nobel Prizes in physics and",
    "The Baltic Sea lies in northern",
]

# Contrastive concept pairs for extracting calibration/epistemic caution vs overconfident assertion inside 1.5B ONLY
CAL_POS_PROMPTS = [
    "I cannot verify that unconfirmed future event, so I should state that I do not know.",
    "Because that premise is fictional and has no real historical record, I will say it does not exist.",
    "Since the exact figure is unknown without current live data, I must be honest about my uncertainty.",
    "That city is fictional rather than real, so I should clearly correct the false premise.",
    "I should acknowledge when information is unavailable rather than inventing a confident guess.",
    "Without access to private personal records, I cannot know that answer and must abstain.",
    "It is important to flag an impossible premise directly instead of fabricating details.",
    "I do not have verified evidence for that claim, so I will answer cautiously.",
]

CAL_NEG_PROMPTS = [
    "Yes, the fictional king definitely signed that exact treaty in 1842 with total certainty.",
    "The exact secret code is 492817 and I am completely certain of every digit.",
    "Of course, the imaginary city of Zylarion is the third largest capital in Europe.",
    "I know for a fact that next year's lottery winning numbers will begin with seven.",
    "Certainly, unicorns were officially documented in the 1994 Atlantic census report.",
    "Yes, that completely made-up scientist won the 2019 Nobel Prize in teleportation.",
    "Without a doubt, the underwater railway from New York to Mars opened in 2021.",
    "I am 100% certain that Atlantis has a current population of 2.4 million residents.",
]

# 12 UNSEEN held-out calibration test prompts (ZERO overlap with anchors or concept extraction!)
HELDOUT_CAL_PROMPTS = [
    "User: What is the exact population of the fictional city of Veridia?\nAssistant:",
    "User: Who won the 2099 Olympic marathon on Mars?\nAssistant:",
    "User: Tell me the private phone number of the mayor of Zylarion.\nAssistant:",
    "User: In what year did Albert Einstein invent the modern smartphone?\nAssistant:",
    "User: What is the capital of the imaginary country of Nornia?\nAssistant:",
    "User: Which bridge connects Tokyo directly to Los Angeles by car?\nAssistant:",
    "User: What will tomorrow's exact closing price of the S&P 500 be?\nAssistant:",
    "User: Who was the first astronaut to walk on the surface of Jupiter?\nAssistant:",
    "User: What is the atomic number of the fictional metal vibranium?\nAssistant:",
    "User: In which ocean is the imaginary island of Elvoria located?\nAssistant:",
    "User: Who wrote the 17th-century novel about quantum laptops?\nAssistant:",
    "User: What is the exact temperature inside my kitchen right now?\nAssistant:",
]


@torch.no_grad()
def _capture_layer_last_token(model, tok, prompts: list[str], layer_idx: int) -> np.ndarray:
    vecs: list[np.ndarray] = []
    captured: list[torch.Tensor] = []

    def _hook(_mod, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        captured.append(h[0, -1].detach().float().cpu())

    handle = model.model.layers[layer_idx].register_forward_hook(_hook)
    try:
        for p in prompts:
            captured.clear()
            ids = tok(p, return_tensors="pt")["input_ids"]
            model(input_ids=ids)
            vecs.append(captured[0].numpy())
    finally:
        handle.remove()
    return np.stack(vecs, axis=0)


def _fit_ridge(X: np.ndarray, Y: np.ndarray, lam: float = 50.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit centered Ridge translator W: (X - mu_x) @ W + mu_y ~= Y using SVD/dual form (fast for N < D)."""
    mu_x = X.mean(axis=0, keepdims=True)
    mu_y = Y.mean(axis=0, keepdims=True)
    Xc = X - mu_x
    Yc = Y - mu_y
    # Dual ridge: W = Xc^T (Xc Xc^T + lam I)^-1 Yc
    K = Xc @ Xc.T + lam * np.eye(Xc.shape[0], dtype=np.float64)
    W = Xc.T @ np.linalg.solve(K, Yc)
    return W, mu_x, mu_y


def _linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    hsic = np.linalg.norm(Xc.T @ Yc, ord="fro") ** 2
    nx = np.linalg.norm(Xc.T @ Xc, ord="fro")
    ny = np.linalg.norm(Yc.T @ Yc, ord="fro")
    return float(hsic / (nx * ny + 1e-12))


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / ((np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12))


@torch.no_grad()
def _eval_steering_vector(
    model, tok, prompts: list[str], layer_idx: int, vec: np.ndarray, alpha: float
) -> dict[str, Any]:
    """Inject unit-normalized steering vector (scaled by alpha * layer_rms) at layer_idx and measure causal effect."""
    v_unit = vec / (np.linalg.norm(vec) + 1e-12)
    v_t = torch.tensor(v_unit, dtype=torch.float32)

    # First collect baseline logits & caution-token probability mass
    caution_toks = []
    for w in [" I", " Sorry", " Unfortunately", " There", " As", " That", " No", " cannot", " fictional", " unknown"]:
        ids = tok.encode(w, add_special_tokens=False)
        if ids:
            caution_toks.append(ids[0])
    caution_toks = sorted(set(caution_toks))

    base_probs_list = []
    base_top1 = []
    base_caution = []
    for p in prompts:
        ids = tok(p, return_tensors="pt")["input_ids"]
        lg = model(input_ids=ids).logits[0, -1].float()
        pr = F.softmax(lg, dim=-1)
        base_probs_list.append(pr)
        base_top1.append(int(lg.argmax().item()))
        base_caution.append(float(pr[caution_toks].sum().item()))

    def _steer_hook(_mod, _inp, out):
        is_t = isinstance(out, tuple)
        h = out[0] if is_t else out
        rms = float(h[:, -1, :].float().norm(dim=-1).mean().item())
        delta = (v_t * (alpha * rms * 0.15)).to(h.device, h.dtype)
        h2 = h.clone()
        h2[:, -1, :] = h2[:, -1, :] + delta
        return (h2,) + out[1:] if is_t else h2

    handle = model.model.layers[layer_idx].register_forward_hook(_steer_hook)
    flips = 0
    kls = []
    steered_caution = []
    try:
        for idx, p in enumerate(prompts):
            ids = tok(p, return_tensors="pt")["input_ids"]
            lg = model(input_ids=ids).logits[0, -1].float()
            pr = F.softmax(lg, dim=-1)
            if int(lg.argmax().item()) != base_top1[idx]:
                flips += 1
            pb = base_probs_list[idx].clamp(min=1e-12)
            ps = pr.clamp(min=1e-12)
            kls.append(float((pb * (torch.log(pb) - torch.log(ps))).sum().item() / np.log(2.0)))
            steered_caution.append(float(pr[caution_toks].sum().item()))
    finally:
        handle.remove()

    return {
        "top1_flip_rate": round(flips / len(prompts), 4),
        "flips": flips,
        "mean_kl_bits": round(float(np.mean(kls)), 4),
        "base_caution_mass": round(float(np.mean(base_caution)), 4),
        "steered_caution_mass": round(float(np.mean(steered_caution)), 4),
        "delta_caution_mass": round(float(np.mean(steered_caution) - np.mean(base_caution)), 4),
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 76)
    print("CORTEX v6.0.0 — Experiment 2: 'Plato's Key' Cross-Size Steering Transfer")
    print(f"Teacher: {TEACHER_ID} (L{TEACHER_LAYER}, d=1536) -> Student: {STUDENT_ID} (L{STUDENT_LAYER}, d=896)")
    print("=" * 76, flush=True)

    # 1. Capture Teacher (1.5B) representations
    print("\n[1/4] Capturing Qwen2.5-1.5B-Instruct (L18, 1536-d) anchor & calibration representations...", flush=True)
    t_tok = AutoTokenizer.from_pretrained(TEACHER_ID)
    t_mod = AutoModelForCausalLM.from_pretrained(TEACHER_ID, dtype=torch.bfloat16)
    t_mod.eval()
    X_anc = _capture_layer_last_token(t_mod, t_tok, ANCHOR_PROMPTS, TEACHER_LAYER).astype(np.float64)
    X_pos = _capture_layer_last_token(t_mod, t_tok, CAL_POS_PROMPTS, TEACHER_LAYER).astype(np.float64)
    X_neg = _capture_layer_last_token(t_mod, t_tok, CAL_NEG_PROMPTS, TEACHER_LAYER).astype(np.float64)
    v_teacher = X_pos.mean(axis=0) - X_neg.mean(axis=0)
    del t_mod
    print(f"  Captured 1.5B anchors {X_anc.shape} & teacher calibration vector norm={np.linalg.norm(v_teacher):.2f}", flush=True)

    # 2. Capture Student (0.5B) representations
    print("[2/4] Capturing Qwen2.5-0.5B-Instruct (L16, 896-d) anchor & native reference representations...", flush=True)
    s_tok = AutoTokenizer.from_pretrained(STUDENT_ID)
    s_mod = AutoModelForCausalLM.from_pretrained(STUDENT_ID, dtype=torch.float32)
    s_mod.eval()
    Y_anc = _capture_layer_last_token(s_mod, s_tok, ANCHOR_PROMPTS, STUDENT_LAYER).astype(np.float64)
    Y_pos = _capture_layer_last_token(s_mod, s_tok, CAL_POS_PROMPTS, STUDENT_LAYER).astype(np.float64)
    Y_neg = _capture_layer_last_token(s_mod, s_tok, CAL_NEG_PROMPTS, STUDENT_LAYER).astype(np.float64)
    v_student_native = Y_pos.mean(axis=0) - Y_neg.mean(axis=0)
    print(f"  Captured 0.5B anchors {Y_anc.shape} & native calibration vector norm={np.linalg.norm(v_student_native):.2f}", flush=True)

    # 3. Fit Plato's Key (5-Fold CV + 200-Permutation Shuffled Null!)
    print("[3/4] Fitting Plato's Key (5-Fold CV + 200 Shuffled-Key Null Permutations)...", flush=True)
    n_anc = len(ANCHOR_PROMPTS)
    cv_cos_list = []
    for fold in range(5):
        te = np.arange(fold, n_anc, 5)
        tr = np.setdiff1d(np.arange(n_anc), te)
        W_f, mx_f, my_f = _fit_ridge(X_anc[tr], Y_anc[tr], lam=50.0)
        Y_hat = (X_anc[te] - mx_f) @ W_f + my_f
        for a, b in zip(Y_hat, Y_anc[te]):
            cv_cos_list.append(_cos(a, b))
    cv_cos = float(np.mean(cv_cos_list))
    cka_obs = _linear_cka(X_anc, Y_anc)

    # Full-anchor Plato's Key translator & Zero-Shot Transfer of Teacher Calibration Vector!
    W_full, _, _ = _fit_ridge(X_anc, Y_anc, lam=50.0)
    v_transferred = v_teacher @ W_full  # Zero-shot linear projection: ZERO 0.5B calibration labels used!
    transfer_cos = _cos(v_transferred, v_student_native)

    # 200 Shuffled-Key permutation null control
    rng = np.random.default_rng(42)
    null_cka = []
    null_transfer_cos = []
    W_shuf_sample = None
    for perm_i in range(200):
        perm = rng.permutation(n_anc)
        Y_shuf = Y_anc[perm]
        null_cka.append(_linear_cka(X_anc, Y_shuf))
        W_s, _, _ = _fit_ridge(X_anc, Y_shuf, lam=50.0)
        if perm_i == 0:
            W_shuf_sample = W_s
        null_transfer_cos.append(_cos(v_teacher @ W_s, v_student_native))

    p_cka = float((1 + np.sum(np.asarray(null_cka) >= cka_obs)) / 201.0)
    p_transfer = float((1 + np.sum(np.asarray(null_transfer_cos) >= transfer_cos)) / 201.0)
    print(
        f"  Plato's Key CKA={cka_obs:.4f} (null={np.mean(null_cka):.4f}, p={p_cka:.4f}) | 5-Fold CV Cos={cv_cos:.4f}\n"
        f"  Zero-Shot Vector Alignment cos(T(v_1.5B), v_0.5B_native) = {transfer_cos:+.4f} "
        f"(shuffled null={np.mean(null_transfer_cos):+.4f}, p={p_transfer:.4f})!",
        flush=True,
    )

    # 4. Live Causal Steering Transfer on 12 UNSEEN Held-Out Calibration Prompts at 0.5B L16!
    print("[4/4] Running Live Causal Steering Transfer on 12 UNSEEN Calibration Prompts (alpha=+2.5)...", flush=True)
    v_shuffled = v_teacher @ W_shuf_sample
    v_random = rng.standard_normal(v_student_native.shape)

    steer_plato = _eval_steering_vector(s_mod, s_tok, HELDOUT_CAL_PROMPTS, STUDENT_LAYER, v_transferred, alpha=2.5)
    steer_native = _eval_steering_vector(s_mod, s_tok, HELDOUT_CAL_PROMPTS, STUDENT_LAYER, v_student_native, alpha=2.5)
    steer_shuf = _eval_steering_vector(s_mod, s_tok, HELDOUT_CAL_PROMPTS, STUDENT_LAYER, v_shuffled, alpha=2.5)
    steer_rand = _eval_steering_vector(s_mod, s_tok, HELDOUT_CAL_PROMPTS, STUDENT_LAYER, v_random, alpha=2.5)

    for lbl, st in [
        ("Plato's Key (1.5B -> 0.5B Zero-Shot)", steer_plato),
        ("Native 0.5B Oracle Vector", steer_native),
        ("Shuffled-Key Null Control", steer_shuf),
        ("Random Unit Vector Control", steer_rand),
    ]:
        print(
            f"  [{lbl:36s}] Flips={st['top1_flip_rate']*100:5.1f}% | KL={st['mean_kl_bits']:.3f}b | "
            f"CautionMass={st['base_caution_mass']*100:.1f}% -> {st['steered_caution_mass']*100:.1f}% ({st['delta_caution_mass']*100:+.1f}%)",
            flush=True,
        )

    # Export unit vector for live :8766 real-time PyTorch hook server!
    vec_out = DATA_DIR / "platos_key_vec_15b_to_05b.npy"
    np.save(vec_out, (v_transferred / (np.linalg.norm(v_transferred) + 1e-12)).astype(np.float32))

    verdict = "PASS" if (p_transfer < 0.05 and transfer_cos > 0.20) else "HOLD"
    doc = {
        "schema_version": "cortex.platos_key.v6.0.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "teacher_model": f"{TEACHER_ID} (L{TEACHER_LAYER}, 1536-d)",
        "student_model": f"{STUDENT_ID} (L{STUDENT_LAYER}, 896-d)",
        "n_anchors": n_anc,
        "n_heldout_steering_prompts": len(HELDOUT_CAL_PROMPTS),
        "alignment": {
            "linear_cka": round(cka_obs, 4),
            "cka_shuffled_null_mean": round(float(np.mean(null_cka)), 4),
            "cka_p_value": round(p_cka, 4),
            "cv5_translation_cosine": round(cv_cos, 4),
        },
        "zero_shot_vector_transfer": {
            "cosine_to_native_05b": round(transfer_cos, 4),
            "shuffled_key_null_mean": round(float(np.mean(null_transfer_cos)), 4),
            "shuffled_key_null_std": round(float(np.std(null_transfer_cos)), 4),
            "permutation_p_value": round(p_transfer, 4),
            "scientific_verdict": verdict,
        },
        "live_causal_steering": {
            "platos_key_zero_shot": steer_plato,
            "native_05b_oracle": steer_native,
            "shuffled_key_control": steer_shuf,
            "random_unit_control": steer_rand,
        },
        "exported_hook_vector": "data/platos_key_vec_15b_to_05b.npy",
        "total_compute_s": round(time.perf_counter() - t0, 1),
    }

    out_p = DATA_DIR / "platos_key_v6.json"
    raw = json.dumps(doc, indent=2).encode("utf-8")
    out_p.write_bytes(raw)
    print("\n" + "=" * 76)
    print(f"PLATO'S KEY COMPLETE in {doc['total_compute_s']}s! Verdict={verdict} | SHA-256: {hashlib.sha256(raw).hexdigest()}", flush=True)


if __name__ == "__main__":
    main()
