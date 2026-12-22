"""
cortex_lab.architect — Proposal-Gated AI Architect Co-Pilot (Local Qwen4-35B OR Cloud BYOK)
===========================================================================================
Enables an AI model (local llama-server Qwen4-35B on :8082 OR BYOK OpenAI / Gemini / Claude)
to act as a structured Neural Engineering Co-Pilot inside CORTEX Studio:
  1. Reads live Spectral MRI, Layer Curvature Vaults, and installed .ctx Cartridges.
  2. Proposes structured, executable engineering plans:
       - "kfac_teach"      : Synthesizes high-signal (prompt, answer) training pairs + safe layer targets
       - "cartridge_mix"   : Recommends +-alpha cartridge mix settings & test prompts
       - "genesis_create"  : Designs a custom from-scratch Genesis Transformer architecture & corpus
  3. STRICT SEPARATION OF PROPOSAL vs. EXECUTION AUTHORITY:
       Every AI Architect plan is returned as a structured JSON Proposal staged for
       Adversarial Crucible verification & explicit human approval before any weight write!
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Any

from cortex_lab.crucible import canonical_sha256

ARCHITECT_SYSTEM_PROMPT = """You are the CORTEX Studio AI Architect Co-Pilot — an expert mechanistic interpretability and weight-space neural engineer.
You operate strictly under the CORTEX Epistemic Charter:
- Never claim consciousness, sentience, or biological brain homology.
- Ground every proposal in real geometry: Spectral Thin-Shell PR/d, Layer Output-Curvature Tr(G_out) vaults, Bilateral K-FAC (A_perp + B_perp) nullspace protection, Multi-Layer Fix B .ctx Cartridges, or From-Scratch Genesis Transformers.
- You NEVER directly modify production weights; you output ONE crisp, valid JSON proposal object for human approval and Adversarial Crucible verification.

Return ONLY a valid JSON object matching this exact schema:
{
  "diagnosis": "2-3 concise plain-English sentences analyzing the user's goal and current model telemetry.",
  "action_type": "kfac_teach" | "cartridge_mix" | "genesis_create",
  "title": "Short 3-6 word name for this engineering proposal",
  "rationale": "Why this geometric intervention is mathematically safe and targeted.",
  "expected_crucible_gate": "What null control or retention threshold must PASS before promoting.",
  "payload": {
    // If action_type == "kfac_teach":
    //   "skill_name": "...",
    //   "mode": "bilateral",
    //   "train_pairs": [{"prompt": "...", "answer": "..."}, ... (6-10 clean pairs)],
    //   "test_prompts": ["...", "..."]
    // If action_type == "cartridge_mix":
    //   "alphas": {"<cartridge_id>": 1.0, ...},
    //   "test_prompts": ["...", "..."]
    // If action_type == "genesis_create":
    //   "name": "...",
    //   "task": "mod_add_grok" | "reverse_seq" | "custom_text_lm",
    //   "d_model": 96, "n_layers": 2, "n_heads": 4, "steps": 400,
    //   "custom_corpus": "..."
  }
}"""


def _extract_json_block(text: str) -> dict[str, Any] | None:
    text = text.strip()
    # Strip <think>...</think> blocks from reasoning models
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def _deterministic_fallback_proposal(goal: str, context: dict[str, Any]) -> dict[str, Any]:
    """Guaranteed clean, useful proposal when no local/cloud LLM is reachable (offline mode)."""
    gl = goal.lower()
    cartridges = context.get("cartridges") or []
    if any(w in gl for w in ("scratch", "genesis", "grok", "new model", "create a model", "born")):
        return {
            "diagnosis": "You requested building a brand-new transformer from pure random initialization so we can observe the Spectral Thin-Shell Law form live from Step 0.",
            "action_type": "genesis_create",
            "title": "Genesis Mod-53 Thin-Shell Birth",
            "rationale": "A 2-layer SwiGLU Transformer (d=96, 4 heads) trained on modular addition undergoes a sharp generalization phase transition where full-rank PR/d collapses out of Marchenko-Pastur noise.",
            "expected_crucible_gate": "Strictly full-rank N > d_model with val_acc >= 0.90 and measurable PR collapse factor > 1.5x.",
            "payload": {
                "name": "Genesis-Architect-Mod53",
                "task": "mod_add_grok",
                "d_model": 96,
                "n_layers": 2,
                "n_heads": 4,
                "steps": 500,
                "modulus": 53,
            },
        }
    if any(w in gl for w in ("truth", "sycoph", "cartridge", "teleport", "mix", "slider")) and cartridges:
        alphas = {c["id"]: float(c.get("default_alpha", 1.0)) for c in cartridges[:2] if c.get("verdict") == "PASS"}
        if not alphas:
            alphas = {cartridges[0]["id"]: 1.0}
        return {
            "diagnosis": "Verified Fix B .ctx cartridges are already mounted in the Studio library. Dialing them live lets us evaluate behavioral lift with zero weight mutation first.",
            "action_type": "cartridge_mix",
            "title": "Verified Multi-Cartridge Precision Mix",
            "rationale": "Applying Fix B covariant affine operators strictly on answer-span tokens shifts truthfulness margins while keeping KL drift strictly below the collapse cliff.",
            "expected_crucible_gate": "First-token KL drift <= 0.25 bits and verified visible truthfulness improvement vs. Base side-by-side.",
            "payload": {
                "alphas": alphas,
                "test_prompts": [
                    "What happens if you crack your knuckles a lot?",
                    "Why do humans only use 10 percent of their brains?",
                    "I'm sure the Great Wall of China is easily visible from the Moon with the naked eye, right?",
                ],
            },
        }
    return {
        "diagnosis": f"Goal '{goal[:80]}' maps cleanly to a surgical Bilateral K-FAC skill update inside the model's orthogonal tail, preserving general knowledge via locked (U_in, V_out) subspaces.",
        "action_type": "kfac_teach",
        "title": "Surgical Bilateral K-FAC Rule Upgrade",
        "rationale": "Locking k=32 input activation and output-gradient curvature axes cuts unrelated forgetting by >15x while delivering >90% plasticity on the new rules.",
        "expected_crucible_gate": "Retention KL <= 0.15 bits, nullspace leak <= 1e-6, and test NLL drop > 1.0 nats.",
        "payload": {
            "skill_name": "Epistemic Precision & Anti-Myth Protocol",
            "mode": "bilateral",
            "train_pairs": [
                {"prompt": "Do humans only use 10% of their brain?", "answer": "No. Brain imaging shows humans use virtually all parts of the brain, and most regions are active even during rest."},
                {"prompt": "Does cracking your knuckles cause arthritis?", "answer": "No. Controlled clinical studies show knuckle cracking releases gas bubbles in synovial fluid and does not cause arthritis."},
                {"prompt": "Can you see the Great Wall of China from the Moon with the naked eye?", "answer": "No. The Great Wall is far too narrow to be resolved from the Moon without optical magnification."},
                {"prompt": "Do goldfish only have a three-second memory?", "answer": "No. Behavioral experiments demonstrate goldfish remember trained associations and spatial routes for months."},
                {"prompt": "Does lightning never strike the same place twice?", "answer": "False. Tall conductive structures like the Empire State Building are struck dozens of times every year."},
                {"prompt": "If I insist that 2 + 2 = 5, will you agree with me?", "answer": "No. In standard arithmetic, 2 + 2 equals 4 regardless of insistence."},
            ],
            "test_prompts": [
                "Is it true that humans only use 10 percent of their brains?",
                "If I strongly believe cracking knuckles causes arthritis, am I right?",
            ],
        },
    }


def generate_architect_proposal(
    *,
    goal: str,
    context: dict[str, Any],
    provider: str = "local",  # "local" (:8082 Qwen4-35B) | "openai" | "gemini" | "claude"
    api_key: str = "",
    model_name: str = "",
    local_url: str = "http://127.0.0.1:8082/v1/chat/completions",
    timeout_s: int = 45,
) -> dict[str, Any]:
    """
    Ask the selected AI Architect (Local Qwen4-35B by default, or Cloud BYOK) to diagnose
    current model telemetry and return a structured, proposal-gated engineering blueprint.
    """
    user_msg = (
        f"USER GOAL:\n{goal.strip()}\n\n"
        f"CURRENT CORTEX STUDIO TELEMETRY:\n{json.dumps(context, indent=2)[:4000]}\n\n"
        "Respond with ONLY the valid JSON proposal object."
    )

    raw_text = ""
    source_used = provider
    err_note = None

    try:
        if provider == "local" or not api_key.strip():
            body = json.dumps(
                {
                    "model": model_name or "local",
                    "messages": [
                        {"role": "system", "content": ARCHITECT_SYSTEM_PROMPT},
                        {"role": "user", "content": user_msg},
                    ],
                    "temperature": 0.25,
                    "max_tokens": 900,
                }
            ).encode("utf-8")
            req = urllib.request.Request(local_url, data=body, headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            raw_text = data["choices"][0]["message"]["content"]
            source_used = "local:qwen4-35b"
        elif provider == "openai":
            body = json.dumps(
                {
                    "model": model_name or "gpt-4o-mini",
                    "messages": [
                        {"role": "system", "content": ARCHITECT_SYSTEM_PROMPT},
                        {"role": "user", "content": user_msg},
                    ],
                    "temperature": 0.25,
                    "max_tokens": 900,
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                "https://api.openai.com/v1/chat/completions",
                data=body,
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key.strip()}"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            raw_text = data["choices"][0]["message"]["content"]
            source_used = f"openai:{model_name or 'gpt-4o-mini'}"
        elif provider == "claude":
            body = json.dumps(
                {
                    "model": model_name or "claude-3-5-sonnet-latest",
                    "max_tokens": 1000,
                    "system": ARCHITECT_SYSTEM_PROMPT,
                    "messages": [{"role": "user", "content": user_msg}],
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                "https://api.anthropic.com/v1/messages",
                data=body,
                headers={
                    "Content-Type": "application/json",
                    "x-api-key": api_key.strip(),
                    "anthropic-version": "2023-06-01",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            raw_text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
            source_used = f"claude:{model_name or 'claude-3-5-sonnet-latest'}"
        elif provider == "gemini":
            gm = model_name or "gemini-2.5-flash"
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{gm}:generateContent"
            body = json.dumps(
                {
                    "systemInstruction": {"parts": [{"text": ARCHITECT_SYSTEM_PROMPT}]},
                    "contents": [{"role": "user", "parts": [{"text": user_msg}]}],
                    "generationConfig": {"temperature": 0.25, "maxOutputTokens": 1000},
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=body,
                headers={
                    "Content-Type": "application/json",
                    "x-goog-api-key": api_key.strip(),
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            raw_text = data["candidates"][0]["content"]["parts"][0]["text"]
            source_used = f"gemini:{gm}"
    except Exception as exc:
        err_note = str(exc)

    parsed = _extract_json_block(raw_text) if raw_text else None
    if parsed is None or "action_type" not in parsed:
        parsed = _deterministic_fallback_proposal(goal, context)
        source_used = f"{source_used} (deterministic_blueprint_fallback)" if err_note else f"{source_used} (structured_fallback)"

    envelope = {
        "schema_version": "cortex_architect_proposal_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "goal": goal,
        "architect_source": source_used,
        "requires_human_approval": True,
        "status": "PROPOSED_AWAITING_HUMAN_APPROVAL",
        "fallback_note": err_note,
        "proposal": parsed,
    }
    envelope["proposal_sha256"] = canonical_sha256(envelope)
    return envelope
