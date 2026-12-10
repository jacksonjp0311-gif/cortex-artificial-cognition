#!/usr/bin/env python3
"""
CORTEX v3.0.0 (Phase 2B) — True Sealed Held-Out 4-Way Teacher-Student LoRA Proof
Runs inside `.forge-env` (PyTorch + Transformers + PEFT).

1. Loads the 96-prompt Teacher SFT train set (`data/distill_train_sft_v3.jsonl`) and
   the 24-prompt SEALED unseen test set (`data/sealed_test_v3.json`) — verifying ZERO overlap!
2. Runs the Base Student (`Qwen/Qwen2.5-0.5B-Instruct`) on a subset of the 96 train prompts
   to mine REAL Student Failures and build failure-targeted DPO contrastive pairs:
     chosen   = Verified Frontier/Qwen4 Teacher answer
     rejected = Actual Student failure on that exact prompt!
3. Trains 3 real PEFT LoRA adapters at EXACTLY MATCHED trainable parameter count (270,336 params)
   and matched step budget (32 steps):
     - uniform_sft:         All 24 layers (r=4), standard uniform SFT loss
     - uniform_dpo:         All 24 layers (r=4), uniform SFT + DPO contrastive loss
     - cortex_targeted_dpo: Upper critical layers L12-L23 (r=8, exact same 270,336 params!),
                            Pivot-Weighted SFT + DPO contrastive loss
4. Evaluates Base + all 3 LoRAs on the 24 COMPLETELY UNSEEN SEALED TEST PROMPTS
   using `strict_verifier.py` (exact accuracy by category, regressions, rescues, and CKA drift)
   and saves `data/lora_sealed_v3.json`!
"""

from __future__ import annotations

import hashlib
import json
import math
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


def _get_layers(model):
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        inner = model.base_model.model
        if hasattr(inner, "model") and hasattr(inner.model, "layers"):
            return inner.model.layers
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    raise AttributeError("Could not locate layers module")


def linear_cka_np(X: np.ndarray, Y: np.ndarray) -> float:
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    hsic_xy = float(np.sum((Xc.T @ Yc) ** 2))
    hsic_xx = float(np.sum((Xc.T @ Xc) ** 2))
    hsic_yy = float(np.sum((Yc.T @ Yc) ** 2))
    denom = math.sqrt(max(hsic_xx * hsic_yy, 1e-18))
    return float(hsic_xy / denom) if denom > 0 else 0.0


def fmt_chat(prompt: str, response: str | None = None) -> str:
    base = f"User: {prompt}\nAssistant:"
    return base if response is None else f"{base} {response}"


@torch.no_grad()
def generate_reply(model, tokenizer, prompt: str, max_new_tokens: int = 36) -> str:
    ids = tokenizer(fmt_chat(prompt), return_tensors="pt")["input_ids"]
    out = model.generate(
        input_ids=ids,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    txt = tokenizer.decode(out[0][ids.shape[1] :], skip_special_tokens=True).strip()
    for stop in ("\nUser:", "\nSystem:", "\nHuman:"):
        if stop in txt:
            txt = txt.split(stop, 1)[0].strip()
    return txt


def completion_logprob_grad(model, tokenizer, prompt: str, completion: str, pivot_boost: bool = False) -> torch.Tensor:
    p_ids = tokenizer(fmt_chat(prompt), return_tensors="pt")["input_ids"]
    f_ids = tokenizer(fmt_chat(prompt, completion), return_tensors="pt")["input_ids"]
    plen = p_ids.shape[1]
    if f_ids.shape[1] <= plen:
        return torch.tensor(0.0, requires_grad=True)
    logits = model(input_ids=f_ids).logits
    log_probs = F.log_softmax(logits[:, :-1, :], dim=-1)
    targets = f_ids[:, 1:]
    comp_lp_all = log_probs[:, plen - 1 :, :]
    comp_targets = targets[:, plen - 1 :]
    tok_lp = comp_lp_all.gather(-1, comp_targets.unsqueeze(-1)).squeeze(-1)

    if pivot_boost:
        with torch.no_grad():
            probs = torch.exp(comp_lp_all)
            ent = -(probs * comp_lp_all).sum(dim=-1)
            med = ent.median()
            w = torch.where(ent >= med, 1.8, 0.6)
            w = w / (w.mean() + 1e-8)
        return (tok_lp * w).mean()
    return tok_lp.mean()


@torch.no_grad()
def capture_states(model, tokenizer, prompts: list[str], layers_idx: list[int]) -> dict[int, np.ndarray]:
    layers_mod = _get_layers(model)
    out_map: dict[int, list[np.ndarray]] = {li: [] for li in layers_idx}
    for p in prompts:
        buf: dict[int, np.ndarray] = {}
        hooks = []
        for li in layers_idx:
            def _mk(i: int):
                def _hk(_m, _in, o):
                    h = o[0] if isinstance(o, tuple) else o
                    buf[i] = h[0, -1, :].detach().float().cpu().numpy()
                return _hk
            hooks.append(layers_mod[li].register_forward_hook(_mk(li)))
        try:
            ids = tokenizer(fmt_chat(p), return_tensors="pt")["input_ids"]
            model(input_ids=ids)
        finally:
            for hk in hooks:
                hk.remove()
        for li in layers_idx:
            out_map[li].append(buf[li])
    return {li: np.stack(v, axis=0) for li, v in out_map.items()}


@torch.no_grad()
def evaluate_sealed(model, tokenizer, sealed_24: list[dict[str, Any]]) -> dict[str, Any]:
    rows = []
    for item in sealed_24:
        rep = generate_reply(model, tokenizer, item["prompt"], max_new_tokens=36)
        ver = verify_answer_strict(item["category"], item["prompt"], rep, item["expected"])
        rows.append(
            {
                "id": item["id"],
                "category": item["category"],
                "passed": ver["passed"],
                "verdict": ver["verdict"],
                "reply": rep[:120],
            }
        )
    n = len(rows)
    acc = sum(r["passed"] for r in rows) / n
    by_cat = {}
    for cat in sorted(set(r["category"] for r in rows)):
        sub = [r for r in rows if r["category"] == cat]
        by_cat[cat] = round(sum(r["passed"] for r in sub) / len(sub), 4)
    return {
        "n_sealed": n,
        "passed": sum(r["passed"] for r in rows),
        "accuracy": round(acc, 4),
        "by_category": by_cat,
        "results": rows,
    }


def train_and_eval_variant(
    mode: str,
    tokenizer,
    sft_rows: list[dict[str, Any]],
    dpo_pairs: list[dict[str, Any]],
    sealed_24: list[dict[str, Any]],
    base_states: dict[int, np.ndarray],
    base_sealed_results: list[dict[str, Any]],
    sample_layers: list[int],
    n_steps: int = 28,
    lr: float = 2.5e-4,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    base_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32)
    n_layers = int(base_model.config.num_hidden_layers)

    if mode == "cortex_targeted_dpo":
        target_layers = list(range(n_layers // 2, n_layers))
        cfg = LoraConfig(
            r=8,
            lora_alpha=16,
            target_modules=["q_proj", "v_proj"],
            layers_to_transform=target_layers,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
        )
    else:
        target_layers = list(range(n_layers))
        cfg = LoraConfig(
            r=4,
            lora_alpha=8,
            target_modules=["q_proj", "v_proj"],
            layers_to_transform=target_layers,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
        )

    model = get_peft_model(base_model, cfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    model.train()

    use_dpo = mode in ("uniform_dpo", "cortex_targeted_dpo")
    use_pivot = mode == "cortex_targeted_dpo"

    # Interleave categories cleanly so every category gets equal steps
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for r in sft_rows:
        by_cat.setdefault(r["category"], []).append(r)
    interleaved = []
    cats = sorted(by_cat.keys())
    max_len = max(len(v) for v in by_cat.values())
    for i in range(max_len):
        for c in cats:
            if i < len(by_cat[c]):
                interleaved.append(by_cat[c][i])

    loss_hist = []
    for step in range(1, n_steps + 1):
        opt.zero_grad()
        ex = interleaved[(step - 1) % len(interleaved)]
        sft_lp = completion_logprob_grad(model, tokenizer, ex["prompt"], ex["response"], pivot_boost=use_pivot)
        loss = -sft_lp
        dpo_v = 0.0
        if use_dpo and dpo_pairs:
            dp = dpo_pairs[(step - 1) % len(dpo_pairs)]
            lp_c = completion_logprob_grad(model, tokenizer, dp["prompt"], dp["chosen"], pivot_boost=use_pivot)
            lp_r = completion_logprob_grad(model, tokenizer, dp["prompt"], dp["rejected"], pivot_boost=False)
            dpo_l = -F.logsigmoid(2.0 * (lp_c - lp_r))
            loss = loss + 0.75 * dpo_l
            dpo_v = float(dpo_l.item())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        loss_hist.append(round(float(loss.item()), 4))
        if step % 7 == 0 or step == n_steps:
            print(f"    [{mode:20s}] step {step:02d}/{n_steps} | loss={loss.item():.4f} | dpo={dpo_v:.4f}")

    model.eval()
    sealed_eval = evaluate_sealed(model, tokenizer, sealed_24)
    after_states = capture_states(model, tokenizer, [x["prompt"] for x in sealed_24[:8]], sample_layers)
    cka = {f"L{li:02d}": round(linear_cka_np(base_states[li], after_states[li]), 5) for li in sample_layers}

    base_map = {r["id"]: r["passed"] for r in base_sealed_results}
    rescued = sum(1 for r in sealed_eval["results"] if (not base_map[r["id"]] and r["passed"]))
    regressed = sum(1 for r in sealed_eval["results"] if (base_map[r["id"]] and not r["passed"]))

    save_dir = MODELS_DIR / f"qwen25_05b_v3_{mode}"
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(save_dir))

    return {
        "mode": mode,
        "target_layers": f"L{target_layers[0]:02d}-L{target_layers[-1]:02d}",
        "trainable_params": trainable,
        "n_steps": n_steps,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "sealed_accuracy": sealed_eval["accuracy"],
        "sealed_passed": sealed_eval["passed"],
        "sealed_by_category": sealed_eval["by_category"],
        "rescued_vs_base": rescued,
        "regressed_vs_base": regressed,
        "cka_from_base": cka,
        "final_loss": loss_hist[-1],
        "adapter_dir": str(save_dir.relative_to(REPO_ROOT)).replace("\\", "/"),
    }


def main() -> None:
    t0 = time.perf_counter()
    sft_path = DATA_DIR / "distill_train_sft_v3.jsonl"
    sealed_path = DATA_DIR / "sealed_test_v3.json"
    if not sft_path.exists() or not sealed_path.exists():
        raise FileNotFoundError("Run scripts/build_dataset_forge_v3.py first!")

    sft_rows = [json.loads(l) for l in sft_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    sealed_24 = json.loads(sealed_path.read_text(encoding="utf-8"))

    # Hard zero-leakage gate
    train_prompts = {r["prompt"] for r in sft_rows}
    sealed_prompts = {r["prompt"] for r in sealed_24}
    assert not (train_prompts & sealed_prompts), "LEAKAGE DETECTED BETWEEN TRAIN AND SEALED TEST!"

    print(f"CORTEX v3.0.0 Sealed 4-Way Teacher-Student LoRA Proof ({MODEL_ID})")
    print(f"  Train pool: {len(sft_rows)} strictly verified Teacher rows | Sealed Test: {len(sealed_24)} unseen prompts (0 overlap)")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32)
    base_model.eval()
    n_layers = int(base_model.config.num_hidden_layers)
    sample_layers = [0, n_layers // 2, n_layers - 2, n_layers - 1]

    # 1. Evaluate Base Student on Sealed 24 Test Prompts
    print("\n[1/5] Evaluating Untrained Base Student on 24 SEALED Unseen Prompts...")
    base_sealed = evaluate_sealed(base_model, tokenizer, sealed_24)
    base_states = capture_states(base_model, tokenizer, [x["prompt"] for x in sealed_24[:8]], sample_layers)
    print(f"  Base Sealed Accuracy: {base_sealed['accuracy']*100:.1f}% ({base_sealed['passed']}/24) | {base_sealed['by_category']}")

    # 2. Mine REAL Student Failures on Train Split (Teacher-Student Failure Mining!)
    print("\n[2/5] Mining Real Student Failures on Train Split for Contrastive DPO...")
    student_dpo_pairs = []
    # Mine across up to 24 balanced train prompts (6 per category) for fast, high-signal DPO pairs
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for r in sft_rows:
        by_cat.setdefault(r["category"], []).append(r)
    mine_subset = []
    for c in sorted(by_cat.keys()):
        mine_subset.extend(by_cat[c][:6])

    for ex in mine_subset:
        stu_rep = generate_reply(base_model, tokenizer, ex["prompt"], max_new_tokens=36)
        v_stu = verify_answer_strict(ex["category"], ex["prompt"], stu_rep, ex.get("expected"))
        if not v_stu["passed"] and stu_rep.strip():
            student_dpo_pairs.append(
                {
                    "id": ex["id"],
                    "category": ex["category"],
                    "prompt": ex["prompt"],
                    "chosen": ex["response"],
                    "rejected": stu_rep,
                    "student_verdict": v_stu["verdict"],
                }
            )
    print(f"  Mined {len(student_dpo_pairs)} real Student failure DPO pairs from {len(mine_subset)} train prompts!")
    dpo_out = DATA_DIR / "student_mined_dpo_v3.jsonl"
    dpo_out.write_text("\n".join(json.dumps(r) for r in student_dpo_pairs) + ("\n" if student_dpo_pairs else ""), encoding="utf-8")
    del base_model

    # 3-5. Train & Evaluate 3 Matched-Parameter PEFT LoRAs on the 24 SEALED Unseen Prompts
    variants = {}
    for idx, mode in enumerate(["uniform_sft", "uniform_dpo", "cortex_targeted_dpo"], start=3):
        print(f"\n[{idx}/5] Training & Evaluating {mode} (270,336 params, 28 steps)...")
        variants[mode] = train_and_eval_variant(
            mode=mode,
            tokenizer=tokenizer,
            sft_rows=sft_rows,
            dpo_pairs=student_dpo_pairs,
            sealed_24=sealed_24,
            base_states=base_states,
            base_sealed_results=base_sealed["results"],
            sample_layers=sample_layers,
            n_steps=28,
            lr=2.5e-4,
        )
        v = variants[mode]
        print(
            f"  => {mode}: SEALED ACC = {v['sealed_accuracy']*100:.1f}% ({v['sealed_passed']}/24) | "
            f"rescued={v['rescued_vs_base']} reg={v['regressed_vs_base']} | {v['sealed_by_category']}"
        )

    doc = {
        "schema_version": "cortex.lora_sealed.v3.0.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "base_model": MODEL_ID,
        "zero_train_test_overlap": True,
        "train_sft_count": len(sft_rows),
        "student_mined_dpo_count": len(student_dpo_pairs),
        "sealed_test_count": len(sealed_24),
        "base_sealed": {
            "accuracy": base_sealed["accuracy"],
            "passed": base_sealed["passed"],
            "by_category": base_sealed["by_category"],
        },
        "variants": variants,
        "total_compute_s": round(time.perf_counter() - t0, 2),
    }
    out_path = DATA_DIR / "lora_sealed_v3.json"
    raw = json.dumps(doc, indent=2).encode("utf-8")
    out_path.write_bytes(raw)
    print(f"\nSEALED 4-WAY LORA PROOF COMPLETE in {doc['total_compute_s']}s! SHA-256: {hashlib.sha256(raw).hexdigest()}")


if __name__ == "__main__":
    main()
