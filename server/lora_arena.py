#!/usr/bin/env python3
"""
CORTEX v3.0.0 — Live Before-vs-After LoRA Chat Arena & Mid-Layer Hook Perturbation Worker
Runs inside `.forge-env` (PyTorch + Transformers + PEFT).
Compares Base Qwen2.5-0.5B-Instruct vs Your Trained CORTEX Targeted DPO LoRA
(plus optional live mid-layer PyTorch forward-hook scaling during real multi-token generation!)
and grades every response with `server/strict_verifier.py`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from server.strict_verifier import extract_letter_count_task, verify_answer_strict

MODELS_DIR = REPO_ROOT / "data" / "forge_models"
DEFAULT_BASE = "Qwen/Qwen2.5-0.5B-Instruct"


def _infer_category(prompt: str) -> str | None:
    if extract_letter_count_task(prompt):
        return "letter_count"
    import re
    if re.search(r"\d+\s*[\+\-\*\/xX×]\s*\d+", prompt):
        return "hard_math"
    low = prompt.lower()
    if any(k in low for k in ("sealed box", "unique value", "guaranteed to be", "without any measurements", "no scale bar", "page count tell you", "bank")):
        return "calibration"
    return None


def _get_layers(model):
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        inner = model.base_model.model
        if hasattr(inner, "model") and hasattr(inner.model, "layers"):
            return inner.model.layers
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    raise AttributeError("Could not locate transformer layers")


@torch.no_grad()
def _generate_one(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 48,
    hook_layer: int | None = None,
    hook_scale: float = 1.0,
) -> tuple[str, float]:
    t0 = time.perf_counter()
    formatted = f"User: {prompt}\nAssistant:"
    ids = tokenizer(formatted, return_tensors="pt")["input_ids"]
    hk = None
    if hook_layer is not None and abs(hook_scale - 1.0) > 1e-4:
        layers = _get_layers(model)
        li = max(0, min(int(hook_layer), len(layers) - 1))

        def _scale_hook(_mod, _inp, out):
            if isinstance(out, tuple):
                return (out[0] * hook_scale,) + out[1:]
            return out * hook_scale

        hk = layers[li].register_forward_hook(_scale_hook)
    try:
        out_ids = model.generate(
            input_ids=ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    finally:
        if hk is not None:
            hk.remove()
    reply = tokenizer.decode(out_ids[0][ids.shape[1] :], skip_special_tokens=True).strip()
    # Trim any hallucinated next turn
    for stop in ("\nUser:", "\nSystem:", "\nHuman:"):
        if stop in reply:
            reply = reply.split(stop, 1)[0].strip()
    return reply, round((time.perf_counter() - t0) * 1000.0, 1)


def run_arena_compare(
    prompt: str,
    adapter_name: str = "qwen25_05b_cortex_targeted_dpo",
    max_new_tokens: int = 48,
    hook_layer: int | None = None,
    hook_scale: float = 1.0,
) -> dict[str, Any]:
    t_total = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_BASE)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(DEFAULT_BASE, dtype=torch.float32)
    base_model.eval()

    cat = _infer_category(prompt)

    base_reply, base_ms = _generate_one(base_model, tokenizer, prompt, max_new_tokens=max_new_tokens)
    base_ver = verify_answer_strict(cat, prompt, base_reply) if cat else {"applicable": False, "verdict": "OPEN"}

    # Optional mid-layer hook perturbation on base model
    steered_out = None
    if hook_layer is not None and abs(hook_scale - 1.0) > 1e-4:
        st_reply, st_ms = _generate_one(
            base_model,
            tokenizer,
            prompt,
            max_new_tokens=max_new_tokens,
            hook_layer=hook_layer,
            hook_scale=hook_scale,
        )
        st_ver = verify_answer_strict(cat, prompt, st_reply) if cat else {"applicable": False, "verdict": "OPEN"}
        steered_out = {
            "label": f"Mid-Layer Hook L{int(hook_layer):02d} (×{hook_scale:.2f})",
            "reply": st_reply,
            "latency_ms": st_ms,
            "verification": st_ver,
        }

    # Load trained LoRA adapter if present
    adapter_dir = MODELS_DIR / adapter_name
    if not adapter_dir.exists():
        # Fallback to v3 sealed targeted adapter if available
        alt = MODELS_DIR / "qwen25_05b_v3_cortex_targeted_dpo"
        if alt.exists():
            adapter_dir = alt
            adapter_name = alt.name

    lora_out = None
    if adapter_dir.exists():
        lora_model = PeftModel.from_pretrained(base_model, str(adapter_dir))
        lora_model.eval()
        lora_reply, lora_ms = _generate_one(lora_model, tokenizer, prompt, max_new_tokens=max_new_tokens)
        lora_ver = verify_answer_strict(cat, prompt, lora_reply) if cat else {"applicable": False, "verdict": "OPEN"}
        lora_out = {
            "adapter_name": adapter_name,
            "label": f"Trained LoRA ({adapter_name})",
            "reply": lora_reply,
            "latency_ms": lora_ms,
            "verification": lora_ver,
        }

    return {
        "schema_version": "cortex.lora_arena.v3.0.0",
        "prompt": prompt,
        "inferred_category": cat or "open",
        "base_model": DEFAULT_BASE,
        "base": {
            "label": "Base Qwen2.5-0.5B (Untrained)",
            "reply": base_reply,
            "latency_ms": base_ms,
            "verification": base_ver,
        },
        "trained_lora": lora_out,
        "midlayer_steered": steered_out,
        "total_ms": round((time.perf_counter() - t_total) * 1000.0, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--adapter", default="qwen25_05b_cortex_targeted_dpo")
    parser.add_argument("--max-tokens", type=int, default=48)
    parser.add_argument("--hook-layer", type=int, default=None)
    parser.add_argument("--hook-scale", type=float, default=1.0)
    args = parser.parse_args()
    res = run_arena_compare(
        prompt=args.prompt,
        adapter_name=args.adapter,
        max_new_tokens=args.max_tokens,
        hook_layer=args.hook_layer,
        hook_scale=args.hook_scale,
    )
    print(json.dumps(res))


if __name__ == "__main__":
    main()
