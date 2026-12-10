#!/usr/bin/env python3
"""
CORTEX v4.0.0 — Larger Local Student (Qwen/Qwen2.5-1.5B-Instruct · 1.54B Params)
Real Official GSM8K Train -> Student Failure Mining -> Matched-Parameter 2-Way LoRA Proof
Uses native Qwen2.5 ChatML template + bfloat16 weights + left-padded batched generation (batch_size=6).
Evaluated on 30 COMPLETELY UNSEEN Official `openai/gsm8k` Test Problems (ZERO overlap!).
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
MODELS_DIR = DATA_DIR / "forge_models"
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

SYS_MSG = "You are a concise math solver. Show brief equations and end with '#### <number>'."


def _extract_gold(ans: str) -> float | None:
    m = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", ans)
    return float(m.group(1).replace(",", "")) if m else None


def _extract_pred(reply: str) -> float | None:
    norm = re.sub(r"(?<=\d),(?=\d{3}\b)", "", reply)
    for pat in (
        r"####\s*\$?\s*(-?\d+(?:\.\d+)?)",
        r"\\boxed\{\s*\$?\s*(-?\d+(?:\.\d+)?)\s*\}",
        r"(?:final\s+answer|answer\s+is|equals?)\s*[:\$]?\s*(-?\d+(?:\.\d+)?)",
    ):
        ms = list(re.finditer(pat, norm, re.IGNORECASE))
        if ms:
            return float(ms[-1].group(1))
    nums = re.findall(r"(?<![a-zA-Z_])-?\d+(?:\.\d+)?(?![a-zA-Z_])", norm)
    return float(nums[-1]) if nums else None


def _fmt(tok, q: str, a: str | None = None) -> str:
    msgs = [
        {"role": "system", "content": SYS_MSG},
        {"role": "user", "content": q},
    ]
    if a is None:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    msgs.append({"role": "assistant", "content": a})
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)


@torch.no_grad()
def _gen_batch(model, tok, questions: list[str], max_new: int = 192, batch_size: int = 6, tag: str = "") -> list[str]:
    prev_side = tok.padding_side
    tok.padding_side = "left"
    outputs: list[str] = []
    t0 = time.perf_counter()
    for start in range(0, len(questions), batch_size):
        chunk = questions[start : start + batch_size]
        prompts = [_fmt(tok, q) for q in chunk]
        enc = tok(prompts, return_tensors="pt", padding=True)
        in_len = enc["input_ids"].shape[1]
        gen = model.generate(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            max_new_tokens=max_new,
            do_sample=False,
            pad_token_id=tok.eos_token_id,
        )
        for row_ids in gen:
            txt = tok.decode(row_ids[in_len:], skip_special_tokens=True).strip()
            outputs.append(txt)
        if tag:
            done = min(start + batch_size, len(questions))
            print(f"    [{tag}] {done}/{len(questions)} done ({time.perf_counter() - t0:.1f}s)", flush=True)
    tok.padding_side = prev_side
    return outputs


def _lp_grad(model, tok, q: str, comp: str, pivot: bool = False) -> torch.Tensor:
    p_ids = tok(_fmt(tok, q), return_tensors="pt")["input_ids"]
    f_ids = tok(_fmt(tok, q, comp), return_tensors="pt")["input_ids"]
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
def _eval_gsm8k(model, tok, items: list[dict[str, Any]], tag: str = "eval") -> dict[str, Any]:
    replies = _gen_batch(model, tok, [it["question"] for it in items], max_new=192, batch_size=6, tag=tag)
    ok_list = []
    for it, rep in zip(items, replies):
        pred = _extract_pred(rep)
        ok = int(pred is not None and abs(pred - it["gold"]) < 1e-3)
        ok_list.append(ok)
    return {"n": len(items), "passed": sum(ok_list), "accuracy": round(sum(ok_list) / len(items), 4), "ok_vec": ok_list}


def main() -> None:
    t0 = time.perf_counter()
    print(f"CORTEX v4.0.0 — Larger Local Student ({MODEL_ID} · 1.54B Params · ChatML bfloat16) on Official GSM8K", flush=True)
    ds_train = load_dataset("openai/gsm8k", "main", split="train[:48]")
    ds_test = load_dataset("openai/gsm8k", "main", split="test[:30]")

    train_items = [{"question": r["question"].strip(), "answer": r["answer"].strip(), "gold": _extract_gold(r["answer"])} for r in ds_train]
    test_items = [{"question": r["question"].strip(), "gold": _extract_gold(r["answer"])} for r in ds_test]
    assert not ({x["question"] for x in train_items} & {x["question"] for x in test_items})

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    print("[1/4] Loading Qwen2.5-1.5B-Instruct (bfloat16) & Evaluating Base on 30 UNSEEN Official GSM8K Test Problems...", flush=True)
    base_m = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16)
    base_m.eval()
    n_layers = int(base_m.config.num_hidden_layers)
    base_res = _eval_gsm8k(base_m, tok, test_items, tag="base-eval")
    print(f"  Base 1.5B GSM8K-30: {base_res['accuracy']*100:.1f}% ({base_res['passed']}/{len(test_items)})", flush=True)

    print("[2/4] Mining Real Qwen2.5-1.5B Failures on GSM8K Train Split (N=30) for Contrastive DPO...", flush=True)
    mine_items = train_items[:30]
    mine_replies = _gen_batch(base_m, tok, [it["question"] for it in mine_items], max_new=192, batch_size=6, tag="mine-dpo")
    dpo_pairs = []
    for it, rep in zip(mine_items, mine_replies):
        pred = _extract_pred(rep)
        if pred is None or abs(pred - it["gold"]) >= 1e-3:
            dpo_pairs.append({"question": it["question"], "chosen": it["answer"], "rejected": rep})
    print(f"  Mined {len(dpo_pairs)} real 1.5B failure DPO pairs out of {len(mine_items)} train prompts!", flush=True)
    del base_m

    variants = {}
    for idx, mode in enumerate(["uniform_sft", "cortex_targeted_dpo"], start=3):
        vt0 = time.perf_counter()
        print(f"[{idx}/4] Training {MODEL_ID} ({mode}, 12 accum steps, lr=5e-5, matched params)...", flush=True)
        bm = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16)
        if mode == "cortex_targeted_dpo":
            t_layers = list(range(n_layers // 2, n_layers))
            lcfg = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], layers_to_transform=t_layers, bias="none", task_type="CAUSAL_LM")
        else:
            t_layers = list(range(n_layers))
            lcfg = LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], layers_to_transform=t_layers, bias="none", task_type="CAUSAL_LM")
        m = get_peft_model(bm, lcfg)
        n_tr = sum(p.numel() for p in m.parameters() if p.requires_grad)
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=5e-5, weight_decay=0.01)
        m.train()
        use_dpo = mode == "cortex_targeted_dpo"
        for step in range(1, 13):
            opt.zero_grad()
            step_loss = 0.0
            for g in range(2):
                ex = train_items[((step - 1) * 2 + g) % len(train_items)]
                lp = _lp_grad(m, tok, ex["question"], ex["answer"], pivot=use_dpo)
                loss = -lp / 2.0
                if use_dpo and dpo_pairs and g == 0:
                    dp = dpo_pairs[(step - 1) % len(dpo_pairs)]
                    lpc = _lp_grad(m, tok, dp["question"], dp["chosen"], pivot=True)
                    lpr = _lp_grad(m, tok, dp["question"], dp["rejected"], pivot=False)
                    loss = loss + 0.35 * (-F.logsigmoid(1.5 * (lpc - lpr)))
                loss.backward()
                step_loss += float(loss.item())
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            if step % 4 == 0:
                print(f"    [{mode}] step {step:02d}/12 | loss={step_loss:.4f} | elapsed={time.perf_counter()-vt0:.1f}s", flush=True)
        m.eval()
        ev = _eval_gsm8k(m, tok, test_items, tag=f"{mode}-eval")
        rescued = sum(1 for a, b in zip(base_res["ok_vec"], ev["ok_vec"]) if (a == 0 and b == 1))
        regressed = sum(1 for a, b in zip(base_res["ok_vec"], ev["ok_vec"]) if (a == 1 and b == 0))
        save_dir = MODELS_DIR / f"qwen25_15b_gsm8k_{mode}"
        save_dir.mkdir(parents=True, exist_ok=True)
        m.save_pretrained(str(save_dir))
        variants[mode] = {
            "mode": mode,
            "target_layers": f"L{t_layers[0]:02d}-L{t_layers[-1]:02d}",
            "trainable_params": n_tr,
            "n_steps": 12,
            "gsm8k_50_accuracy": ev["accuracy"],
            "gsm8k_50_passed": ev["passed"],
            "rescued_vs_base": rescued,
            "regressed_vs_base": regressed,
            "elapsed_s": round(time.perf_counter() - vt0, 1),
            "adapter_dir": str(save_dir.relative_to(REPO_ROOT)).replace("\\", "/"),
        }
        print(
            f"  => {mode}: GSM8K-{len(test_items)} = {ev['accuracy']*100:.1f}% ({ev['passed']}/{len(test_items)}) | "
            f"+{rescued}/-{regressed} | {variants[mode]['elapsed_s']}s",
            flush=True,
        )
        del m, bm

    doc = {
        "schema_version": "cortex.lora_15b_gsm8k.v4.0.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "base_model": MODEL_ID,
        "dtype": "bfloat16_base_fp32_lora",
        "chat_template": "qwen25_native_chatml",
        "max_new_tokens": 192,
        "n_layers": n_layers,
        "zero_train_test_overlap": True,
        "mined_dpo_pairs": len(dpo_pairs),
        "gsm8k_test_n": len(test_items),
        "base_gsm8k_50": {"accuracy": base_res["accuracy"], "passed": base_res["passed"]},
        "variants": variants,
        "total_compute_s": round(time.perf_counter() - t0, 1),
    }
    out_p = DATA_DIR / "lora_15b_gsm8k_v4.json"
    raw = json.dumps(doc, indent=2).encode("utf-8")
    out_p.write_bytes(raw)
    print(f"\n1.5B GSM8K PROOF COMPLETE in {doc['total_compute_s']}s! SHA-256: {hashlib.sha256(raw).hexdigest()}", flush=True)


if __name__ == "__main__":
    main()
