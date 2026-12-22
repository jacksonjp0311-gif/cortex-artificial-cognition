"""
CORTEX KL audit helpers — *measure* collateral KL instead of assigning it.

Background (CLAIMS_AUDIT.md, D-KL-ASSIGNED): several experiment drivers recorded
``chat_kl_bits = 0.0`` whenever all chat prompts were routed to the QUIET slot. That
number was assigned from a routing count, not measured. These helpers compute the
full-vocabulary next-token KL divergence KL(P_base || P_variant) in bits, so receipts
can report a real measurement next to the routing pass-through rate.

The pure-math core (:func:`kl_bits_from_logits`) works on NumPy arrays, so it is unit-
testable without torch. :func:`measure_next_token_kl_bits` wraps a HF causal LM.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Iterable, Sequence

import numpy as np

LN2 = math.log(2.0)


def _log_softmax(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    m = np.max(x, axis=-1, keepdims=True)
    z = x - m
    return z - np.log(np.sum(np.exp(z), axis=-1, keepdims=True))


def kl_bits_from_logits(base_logits: np.ndarray, variant_logits: np.ndarray) -> np.ndarray:
    """KL(P_base || P_variant) in bits for each row of ``[..., vocab]`` logits."""
    lp = _log_softmax(base_logits)
    lq = _log_softmax(variant_logits)
    p = np.exp(lp)
    kl_nats = np.sum(p * (lp - lq), axis=-1)
    return np.maximum(kl_nats, 0.0) / LN2


def summarize_kl(values: Sequence[float]) -> dict[str, Any]:
    vals = [float(v) for v in values]
    if not vals:
        return {"n": 0, "mean_kl_bits": None, "max_kl_bits": None, "measured": False}
    return {
        "n": len(vals),
        "mean_kl_bits": float(np.mean(vals)),
        "max_kl_bits": float(np.max(vals)),
        "measured": True,
        "method": "full-vocab next-token KL(P_base || P_variant), bits, last prompt position",
    }


def routing_passthrough_record(n_quiet: int, n_total: int) -> dict[str, Any]:
    """Honest record for systems where KL was NOT measured: report the routing pass-through
    rate and mark KL explicitly as not measured (``None``), never as ``0.0``."""
    return {
        "chat_passthrough": f"{n_quiet}/{n_total}",
        "chat_passthrough_rate": round(n_quiet / max(1, n_total), 4),
        "max_chat_kl_bits": None,
        "chat_kl_measured": False,
        "chat_kl_note": (
            "KL not measured. Prompts routed to slot 0 (QUIET) are passed through to the host "
            "unchanged by construction; the pass-through rate is the meaningful statistic."
        ),
    }


def measure_next_token_kl_bits(
    model: Any,
    tok: Any,
    prompts: Iterable[str],
    set_variant: Callable[[bool], None],
    device: Any = None,
    max_length: int = 1024,
    chat_template: bool = True,
) -> dict[str, Any]:
    """Measure KL(base || variant) on ``prompts`` for a HF causal LM.

    ``set_variant(False)`` must put the model in its unmodified/base state and
    ``set_variant(True)`` in the modified state (e.g. adapters / organ bus / MPU gating on).
    The base state is restored before returning.
    """
    import torch  # local import: keeps this module importable without torch

    vals: list[float] = []
    try:
        for prompt in prompts:
            if chat_template and hasattr(tok, "apply_chat_template"):
                text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                               add_generation_prompt=True)
            else:
                text = prompt
            enc = tok(text, return_tensors="pt", truncation=True, max_length=max_length)
            if device is not None:
                enc = enc.to(device)
            with torch.no_grad():
                set_variant(False)
                lb = model(**enc).logits[0, -1].float().cpu().numpy()
                set_variant(True)
                lv = model(**enc).logits[0, -1].float().cpu().numpy()
            vals.append(float(kl_bits_from_logits(lb, lv)))
    finally:
        set_variant(False)
    return summarize_kl(vals)
