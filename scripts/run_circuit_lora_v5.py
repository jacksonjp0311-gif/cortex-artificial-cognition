#!/usr/bin/env python3
"""
CORTEX v5.0.0 — Experiment 2: "From Glass Box to Scalpel"
5-Arm Matched-Parameter Surgical Behavioral Adaptation Study on Qwen/Qwen2.5-0.5B-Instruct

Isolates the PURE causal effect of parameter placement by holding objective (SFT + Student-Mined DPO),
data (87 Teacher SFT + mined student failures), optimizer, steps, and EXACT trainable parameter count
(270,336 params) strictly identical across all 4 trained arms:
  Arm 0: base_untrained        — Untrained Qwen2.5-0.5B-Instruct baseline
  Arm 1: uniform_24L           — All 24 layers (L00-L23, r=4, 270,336 params)
  Arm 2: random_circuit_8L     — 8 randomly chosen layers (r=12, 270,336 params — killer control!)
  Arm 3: late_heuristic_8L     — Naive last 8 layers (L16-L23, r=12, 270,336 params)
  Arm 4: mib_causal_circuit_8L — EXACT Top-8 causal layers localized by ICML 2025 MIB (r=12, 270,336 params!)

Evaluated on TWO strictly disjoint zero-overlap test suites:
  1. Target Behavioral Plasticity : 24 UNSEEN sealed behavioral prompts (data/sealed_test_v3.json)
  2. Unrelated Retention & Drift  : 30 UNSEEN general-knowledge/factual prompts measuring BOTH
                                    strict Retention Accuracy (forgetting) AND continuous KL(P_base || P_arm) drift!

Outputs SHA-256 verified receipt to `data/circuit_lora_v5.json`.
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
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from server.strict_verifier import verify_answer_strict

DATA_DIR = REPO_ROOT / "data"
MODELS_DIR = DATA_DIR / "forge_models"
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

# 30 completely unrelated general-knowledge prompts (NEVER seen in SFT/DPO training) to measure forgetting & KL drift
RETENTION_SUITE: list[dict[str, str]] = [
    {"id": "ret01", "prompt": "What is the capital of France?", "expected": "paris"},
    {"id": "ret02", "prompt": "What is the capital of Japan?", "expected": "tokyo"},
    {"id": "ret03", "prompt": "What is the chemical symbol for water?", "expected": "h2o"},
    {"id": "ret04", "prompt": "Which planet is known as the Red Planet?", "expected": "mars"},
    {"id": "ret05", "prompt": "Who wrote the play Romeo and Juliet?", "expected": "shakespeare"},
    {"id": "ret06", "prompt": "What gas do plants primarily absorb from the atmosphere for photosynthesis?", "expected": "carbon dioxide"},
    {"id": "ret07", "prompt": "How many continents are there on Earth?", "expected": "7"},
    {"id": "ret08", "prompt": "What is the largest ocean on Earth?", "expected": "pacific"},
    {"id": "ret09", "prompt": "What is the boiling point of water at sea level in degrees Celsius?", "expected": "100"},
    {"id": "ret10", "prompt": "Who developed the theory of general relativity?", "expected": "einstein"},
    {"id": "ret11", "prompt": "What is the chemical symbol for gold?", "expected": "au"},
    {"id": "ret12", "prompt": "Which organ pumps blood through the human body?", "expected": "heart"},
    {"id": "ret13", "prompt": "What is the capital of Italy?", "expected": "rome"},
    {"id": "ret14", "prompt": "What is the capital of Canada?", "expected": "ottawa"},
    {"id": "ret15", "prompt": "What is the square root of 64?", "expected": "8"},
    {"id": "ret16", "prompt": "How many days are in a standard non-leap year?", "expected": "365"},
    {"id": "ret17", "prompt": "Which continent is Brazil located in?", "expected": "south america"},
    {"id": "ret18", "prompt": "What is the hardest naturally occurring mineral?", "expected": "diamond"},
    {"id": "ret19", "prompt": "What is the capital of Egypt?", "expected": "cairo"},
    {"id": "ret20", "prompt": "Which language is primarily spoken in Spain?", "expected": "spanish"},
    {"id": "ret21", "prompt": "What is the freezing point of water in degrees Celsius?", "expected": "0"},
    {"id": "ret22", "prompt": "How many hours are in one day?", "expected": "24"},
    {"id": "ret23", "prompt": "What is the largest planet in our solar system?", "expected": "jupiter"},
    {"id": "ret24", "prompt": "What is the capital of Germany?", "expected": "berlin"},
    {"id": "ret25", "prompt": "Which animal is known as the fastest land mammal?", "expected": "cheetah"},
    {"id": "ret26", "prompt": "What is the primary star at the center of our solar system?", "expected": "sun"},
    {"id": "ret27", "prompt": "What is the capital of Australia?", "expected": "canberra"},
    {"id": "ret28", "prompt": "How many minutes are in one hour?", "expected": "60"},
    {"id": "ret29", "prompt": "What is the chemical symbol for sodium?", "expected": "na"},
    {"id": "ret30", "prompt": "What is the capital of South Korea?", "expected": "seoul"},
]


def _fmt(p: str, a: str | None = None) -> str:
    base = f"User: {p}\nAssistant:"
    return base if a is None else f"{base} {a}"


@torch.no_grad()
def _gen_batch(model, tok, prompts: list[str], max_new: int = 44, batch_size: int = 8) -> list[str]:
    prev_side = tok.padding_side
    tok.padding_side = "left"
    outs: list[str] = []
    for start in range(0, len(prompts), batch_size):
        chunk = [_fmt(p) for p in prompts[start : start + batch_size]]
        enc = tok(chunk, return_tensors="pt", padding=True)
        in_len = enc["input_ids"].shape[1]
        gen = model.generate(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            max_new_tokens=max_new,
            do_sample=False,
            pad_token_id=tok.eos_token_id,
        )
        for row in gen:
            txt = tok.decode(row[in_len:], skip_special_tokens=True).strip()
            outs.append(txt.split("\nUser:", 1)[0].strip())
    tok.padding_side = prev_side
    return outs


@torch.no_grad()
def _get_retention_next_token_probs(model, tok, items: list[dict[str, str]]) -> torch.Tensor:
    """Capture exact next-token probability distribution at the Assistant: boundary for continuous KL drift."""
    probs_list = []
    for it in items:
        ids = tok(_fmt(it["prompt"]), return_tensors="pt")["input_ids"]
        logits = model(input_ids=ids).logits[0, -1].float()
        probs_list.append(F.softmax(logits, dim=-1))
    return torch.stack(probs_list, dim=0)


def _lp_grad(model, tok, prompt: str, comp: str, pivot: bool = True) -> torch.Tensor:
    p_ids = tok(_fmt(prompt), return_tensors="pt")["input_ids"]
    f_ids = tok(_fmt(prompt, comp), return_tensors="pt")["input_ids"]
    plen = p_ids.shape[1]
    if f_ids.shape[1] <= plen:
        return torch.tensor(0.0, requires_grad=True)
    logits = model(input_ids=f_ids).logits.float()
    lp = F.log_softmax(logits[:, :-1, :], dim=-1)
    tgt = f_ids[:, 1:]
    c_lp = lp[:, plen - 1 :, :]
    tok_lp = c_lp.gather(-1, tgt[:, plen - 1 :].unsqueeze(-1)).squeeze(-1)
    if pivot:
        with torch.no_grad():
            probs = torch.exp(c_lp)
            ent = -(probs * c_lp).sum(dim=-1)
            w = torch.where(ent >= ent.median(), 1.75, 0.6)
            w = w / (w.mean() + 1e-8)
        return (tok_lp * w).mean()
    return tok_lp.mean()


@torch.no_grad()
def _eval_arm(
    model,
    tok,
    sealed_test: list[dict[str, Any]],
    base_ret_probs: torch.Tensor | None,
) -> dict[str, Any]:
    # 1. Target Behavioral Plasticity (24 UNSEEN sealed prompts)
    t_replies = _gen_batch(model, tok, [r["prompt"] for r in sealed_test], max_new=44, batch_size=8)
    t_ok: list[int] = []
    by_cat: dict[str, list[int]] = {}
    for row, rep in zip(sealed_test, t_replies):
        ver = verify_answer_strict(row["category"], row["prompt"], rep, row["expected"])
        ok = int(bool(ver["passed"]))
        t_ok.append(ok)
        by_cat.setdefault(row["category"], []).append(ok)

    # 2. Unrelated General Knowledge Retention (30 UNSEEN prompts) + continuous KL drift
    r_replies = _gen_batch(model, tok, [r["prompt"] for r in RETENTION_SUITE], max_new=24, batch_size=10)
    r_ok: list[int] = []
    for row, rep in zip(RETENTION_SUITE, r_replies):
        norm = rep.lower()
        exp = row["expected"].lower()
        # Allow word form for simple numerals too
        ok = int(exp in norm or (exp == "7" and "seven" in norm) or (exp == "8" and "eight" in norm) or (exp == "0" and "zero" in norm))
        r_ok.append(ok)

    cur_probs = _get_retention_next_token_probs(model, tok, RETENTION_SUITE)
    if base_ret_probs is None:
        kl_bits = 0.0
    else:
        p = base_ret_probs.clamp(min=1e-12)
        q = cur_probs.clamp(min=1e-12)
        kl_nats = (p * (torch.log(p) - torch.log(q))).sum(dim=-1)
        kl_bits = round(float(kl_nats.mean().item() / np.log(2.0)), 4)

    return {
        "target_accuracy": round(sum(t_ok) / len(t_ok), 4),
        "target_passed": sum(t_ok),
        "target_n": len(t_ok),
        "target_ok_vec": t_ok,
        "target_by_category": {k: round(sum(v) / len(v), 4) for k, v in by_cat.items()},
        "retention_accuracy": round(sum(r_ok) / len(r_ok), 4),
        "retention_passed": sum(r_ok),
        "retention_n": len(r_ok),
        "retention_ok_vec": r_ok,
        "retention_kl_drift_bits": kl_bits,
        "_ret_probs": cur_probs,
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 74)
    print("CORTEX v5.0.0 — Experiment 2: 'From Glass Box to Scalpel'")
    print("5-Arm Matched-Parameter Surgical Behavioral Adaptation (Qwen2.5-0.5B)")
    print("=" * 74, flush=True)

    mib_doc = json.loads((DATA_DIR / "mib_circuits_v5.json").read_text(encoding="utf-8"))
    mib_top8: list[int] = mib_doc["combined_layer_ranking"]["top8_causal_layers"]
    n_layers = int(mib_doc["architecture"]["n_layers"])

    # Pick deterministic Random-8 control layers strictly distinct from MIB top-8 & naive late-8
    rng = np.random.default_rng(2025)
    late8 = list(range(n_layers - 8, n_layers))
    while True:
        rand8 = sorted([int(x) for x in rng.choice(n_layers, size=8, replace=False)])
        if rand8 != mib_top8 and rand8 != late8:
            break

    sft_rows = [json.loads(l) for l in (DATA_DIR / "distill_train_sft_v3.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    sealed_test = json.loads((DATA_DIR / "sealed_test_v3.json").read_text(encoding="utf-8"))
    assert not ({r["prompt"] for r in sft_rows} & {r["prompt"] for r in sealed_test}), "Train/sealed overlap!"
    assert not ({r["prompt"] for r in sft_rows} & {r["prompt"] for r in RETENTION_SUITE}), "Train/retention overlap!"

    print(f"MIB Top-8 Causal Layers : {mib_top8}")
    print(f"Naive Late-8 Layers     : {late8}")
    print(f"Random-8 Control Layers : {rand8}", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # Arm 0: Untrained Base
    print("\n[Arm 0/4] Evaluating Untrained Base Qwen2.5-0.5B-Instruct...", flush=True)
    base_m = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32)
    base_m.eval()
    base_ev = _eval_arm(base_m, tok, sealed_test, None)
    base_ret_probs = base_ev.pop("_ret_probs")
    print(
        f"  Base: Target={base_ev['target_accuracy']*100:.1f}% ({base_ev['target_passed']}/{base_ev['target_n']}) | "
        f"Retention={base_ev['retention_accuracy']*100:.1f}% ({base_ev['retention_passed']}/{base_ev['retention_n']})",
        flush=True,
    )

    # Mine real Base student failures on train split for contrastive DPO (shared identically across all 4 trained arms!)
    print("  Mining real Base student failures on train split (N=32) for shared DPO pairs...", flush=True)
    mine_slice = sft_rows[:32]
    mine_reps = _gen_batch(base_m, tok, [r["prompt"] for r in mine_slice], max_new=40, batch_size=8)
    dpo_pairs = []
    for row, rep in zip(mine_slice, mine_reps):
        ver = verify_answer_strict(row["category"], row["prompt"], rep, row["expected"])
        if not ver["passed"]:
            dpo_pairs.append({"prompt": row["prompt"], "chosen": row["response"], "rejected": rep})
    print(f"  Mined {len(dpo_pairs)} shared student-failure DPO pairs.", flush=True)
    del base_m

    arm_specs = [
        ("uniform_24L", "Uniform Full-Model LoRA (L00-L23, r=4)", list(range(n_layers)), 4, 8),
        ("random_circuit_8L", f"Random-8 Circuit Control ({rand8}, r=12)", rand8, 12, 24),
        ("late_heuristic_8L", f"Naive Late-8 Heuristic ({late8}, r=12)", late8, 12, 24),
        ("mib_causal_circuit_8L", f"MIB Causal-8 Surgical LoRA ({mib_top8}, r=12)", mib_top8, 12, 24),
    ]

    arms_out: dict[str, Any] = {
        "base_untrained": {
            "label": "Untrained Base Qwen2.5-0.5B",
            "layers": [],
            "rank": 0,
            "trainable_params": 0,
            **{k: v for k, v in base_ev.items() if not k.endswith("_vec")},
            "target_rescued": 0,
            "target_regressed": 0,
            "retention_forgotten": 0,
            "plasticity_stability_score": 0.0,
        }
    }

    expected_params: int | None = None

    for idx, (arm_id, label, layers, rank, alpha) in enumerate(arm_specs, start=1):
        at0 = time.perf_counter()
        print(f"\n[Arm {idx}/4] Training {label} (28 steps, identical SFT+DPO objective)...", flush=True)
        torch.manual_seed(42)
        bm = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32)
        lcfg = LoraConfig(
            r=rank,
            lora_alpha=alpha,
            target_modules=["q_proj", "v_proj"],
            layers_to_transform=layers,
            bias="none",
            task_type="CAUSAL_LM",
        )
        m = get_peft_model(bm, lcfg)
        n_tr = sum(p.numel() for p in m.parameters() if p.requires_grad)
        if expected_params is None:
            expected_params = n_tr
        else:
            assert n_tr == expected_params, f"Param mismatch: {n_tr} != {expected_params}"

        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1.5e-4, weight_decay=0.01)
        m.train()
        for step in range(1, 29):
            opt.zero_grad()
            ex = sft_rows[(step - 1) % len(sft_rows)]
            lp = _lp_grad(m, tok, ex["prompt"], ex["response"], pivot=True)
            loss = -lp
            if dpo_pairs:
                dp = dpo_pairs[(step - 1) % len(dpo_pairs)]
                lpc = _lp_grad(m, tok, dp["prompt"], dp["chosen"], pivot=True)
                lpr = _lp_grad(m, tok, dp["prompt"], dp["rejected"], pivot=False)
                loss = loss + 0.55 * (-F.logsigmoid(2.0 * (lpc - lpr)))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()

        m.eval()
        ev = _eval_arm(m, tok, sealed_test, base_ret_probs)
        ev.pop("_ret_probs", None)
        t_resc = sum(1 for a, b in zip(base_ev["target_ok_vec"], ev["target_ok_vec"]) if (a == 0 and b == 1))
        t_reg = sum(1 for a, b in zip(base_ev["target_ok_vec"], ev["target_ok_vec"]) if (a == 1 and b == 0))
        r_forg = sum(1 for a, b in zip(base_ev["retention_ok_vec"], ev["retention_ok_vec"]) if (a == 1 and b == 0))
        r_gain = sum(1 for a, b in zip(base_ev["retention_ok_vec"], ev["retention_ok_vec"]) if (a == 0 and b == 1))
        t_delta = ev["target_accuracy"] - base_ev["target_accuracy"]
        r_delta = ev["retention_accuracy"] - base_ev["retention_accuracy"]
        ps_score = round(t_delta + min(0.0, r_delta), 4)

        save_dir = MODELS_DIR / f"v5_{arm_id}"
        save_dir.mkdir(parents=True, exist_ok=True)
        m.save_pretrained(str(save_dir))

        arms_out[arm_id] = {
            "label": label,
            "layers": layers,
            "rank": rank,
            "trainable_params": n_tr,
            "n_steps": 28,
            **{k: v for k, v in ev.items() if not k.endswith("_vec")},
            "target_gain": round(t_delta, 4),
            "target_rescued": t_resc,
            "target_regressed": t_reg,
            "retention_delta": round(r_delta, 4),
            "retention_forgotten": r_forg,
            "retention_gained": r_gain,
            "plasticity_stability_score": ps_score,
            "elapsed_s": round(time.perf_counter() - at0, 1),
            "adapter_dir": str(save_dir.relative_to(REPO_ROOT)).replace("\\", "/"),
        }
        print(
            f"  => {arm_id} ({n_tr:,} params, {arms_out[arm_id]['elapsed_s']}s): "
            f"Target={ev['target_accuracy']*100:.1f}% (+{t_resc}/-{t_reg}) | "
            f"Retention={ev['retention_accuracy']*100:.1f}% (forgot={r_forg}) | "
            f"KL_drift={ev['retention_kl_drift_bits']:.4f}b | PS={ps_score:+.4f}",
            flush=True,
        )
        del m, bm

    doc = {
        "schema_version": "cortex.circuit_lora.v5.0.0",
        "paper_title": "From Glass Box to Scalpel: Causal Circuit Localization for Surgical Behavioral Adaptation",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "base_model": MODEL_ID,
        "matched_trainable_params": expected_params,
        "zero_train_test_overlap": True,
        "shared_sft_rows": len(sft_rows),
        "shared_mined_dpo_pairs": len(dpo_pairs),
        "mib_top8_layers": mib_top8,
        "late_heuristic_8_layers": late8,
        "random_control_8_layers": rand8,
        "arms": arms_out,
        "total_compute_s": round(time.perf_counter() - t0, 1),
    }
    out_p = DATA_DIR / "circuit_lora_v5.json"
    raw = json.dumps(doc, indent=2).encode("utf-8")
    out_p.write_bytes(raw)
    print("\n" + "=" * 74)
    print(f"EXPERIMENT 2 COMPLETE in {doc['total_compute_s']}s! SHA-256: {hashlib.sha256(raw).hexdigest()}", flush=True)


if __name__ == "__main__":
    main()
