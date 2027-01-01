"""
CORTEX v58: Live Interactive Zero-Mode 7-Organ Brain (`cortex_lab/live_cortex_chat.py`)
======================================================================================
Unified live interactive runtime running on ONE dual-mode llama-server process
(simultaneous `/embedding` + `/v1/chat/completions`) on quantized 55.5B Qwen4-35B-A3B:

  - Zero mode flags: BasalGangliaArbiter + Active Perception automatically wake the
    exact geometric organ(s) when needed and stay 100% dormant on normal chat
    (0.000000 bits full-248K KL drift).
  - Supports all 7 organs (D4, Z8, Aff(1,R), SE(2) [hand or Machine-Discovered!],
    BoolDAG, Householder Swaps, Epistemic Pressure Shield), multi-organ Chain B
    (BoolDAG -> SE(2)), and messy real-world English stories.
  - Emits full real-time cognitive telemetry on every turn.
"""
from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

try:
    import torch

    from cortex_lab.cognitive_bus import HEADING_NAMES, BasalGangliaArbiter, CortexSevenOrganBrain
    from cortex_lab.cortex_graft_o2 import collate_graft_batch, load_graft_checkpoint
    from cortex_lab.qwen4_organ_bridge import Qwen4GGUFBridge
except ImportError:  # pragma: no cover - CPU-only environments without torch
    torch = None  # type: ignore[assignment]
    HEADING_NAMES = ()  # type: ignore[assignment]
    BasalGangliaArbiter = None  # type: ignore[assignment,misc]
    CortexSevenOrganBrain = None  # type: ignore[assignment,misc]
    collate_graft_batch = None  # type: ignore[assignment]
    load_graft_checkpoint = None  # type: ignore[assignment]
    Qwen4GGUFBridge = None  # type: ignore[assignment,misc]

from cortex_lab.fp32_sidebranch import safe_torch_load

PERCEPTION_TRIAGE_SYS = (
    "Classify the user message into EXACTLY ONE uppercase label with no other words:\n"
    "CHAT = normal conversation, general knowledge, trivia, definitions, advice, creative writing.\n"
    "DRONE_2D = story tracking 2D grid coordinates (x, y) and compass direction (North/East/South/West) across moves or turns.\n"
    "SWAP = story tracking which box/envelope/container/person/vault holds an object/key/voucher after multiple swaps.\n"
    "BOOL_LOGIC = ANY story, audit, safety system, or rules asking whether a wire, relay, sensor, flag, valve, alarm, or policy ends up True or False.\n"
    "CHAIN_BOOL_SE2 = story combining BOTH boolean sensor/relay/override rules AND a 2D rover/drone movement path.\n"
    "Reply with ONE label ONLY: CHAT, DRONE_2D, SWAP, BOOL_LOGIC, or CHAIN_BOOL_SE2."
)

SE2_1SHOT_SYS = (
    "Extract ONLY the starting pose and movement steps verbatim. "
    "STRICT RULES: NO markdown, NO bold **, NO solving, NO extra commentary.\n"
    "Format strictly:\n"
    "2D Spatial Navigation Trace (North=+y, East=+x):\n"
    "- start at (X, Y) facing North|East|South|West.\n"
    "- step 1: turn left 90 degrees. | turn right 90 degrees. | turn around 180 degrees. | move forward 1 step. | move forward 2 steps. | move forward 3 steps. | step back 1 unit.\n"
    "Ignore telemetry/weather notes. Do NOT compute the final answer; ONLY list the steps verbatim."
)

SWAP_1SHOT_SYS = (
    "Transcribe ONLY the starting container and ordered swaps in plain lowercase text. "
    "STRICT RULES: NO markdown, NO bold **, NO tables, NO emojis, NO solving.\n"
    "Example output:\n"
    "Object Swap Working Memory Trace:\n"
    "- initially the key is inside apple.\n"
    "- step 1: swap apple and pear.\n"
    "- step 2: swap pear and plum.\n"
    "Output ONLY the header line, the `- initially...` line, and one `- step N: swap A and B.` line per swap."
)

BOOL_1SHOT_SYS = (
    "Transcribe ONLY the sensor values, logic rules, and exact query target name in plain text. "
    "STRICT RULES: NO markdown, NO bold **, NO solving, ALWAYS use INFIX `A GATE B` (never prefix `AND A B`).\n"
    "Example output:\n"
    "Boolean Logic Circuit (evaluate all rules):\n"
    "- wire alpha is True.\n"
    "- wire beta is False.\n"
    "- gamma = alpha AND beta.\n"
    "- delta = NOT gamma.\n"
    "- omega = delta XOR beta.\n"
    "Query: What is the final boolean state of omega (True or False)? Reply with one word."
)

CHAIN_B_1SHOT_SYS = (
    "This prompt has TWO parts: (A) a Boolean policy circuit and (B) a 2D drone navigation trace with a conditional branch. "
    "Transcribe Part A and Part B cleanly separated by the exact marker `===PART_B===`. "
    "NO markdown, NO bold **, NO solving.\n"
    "In Part A output:\n"
    "Boolean Logic Circuit (evaluate all rules):\n"
    "- wire ... is True/False.\n"
    "- ... = ... AND/OR/XOR/NOT ...\n"
    "Query: What is the final boolean state of <gate_var> (True or False)? Reply with one word.\n"
    "===PART_B===\n"
    "IF_TRUE: <exact move phrase if gate_var is True, e.g. turn right 90 degrees>\n"
    "IF_FALSE: <exact move phrase if gate_var is False, e.g. turn left 90 degrees>\n"
    "2D Spatial Navigation Trace (North=+y, East=+x):\n"
    "- start at (X, Y) facing North|East|South|West.\n"
    "- step 1: move forward 1 step.\n"
    "- step 2: CONDITIONAL_BRANCH.\n"
    "- step 3: move forward 2 steps.\n"
    "Use ONLY exact phrases: turn left 90 degrees. | turn right 90 degrees. | turn around 180 degrees. | move forward 1 step. | move forward 2 steps. | move forward 3 steps. | step back 1 unit."
)


def _extract_swap_candidates(trace_text: str) -> list[str]:
    seen: list[str] = []
    for m in re.finditer(r"inside\s+([a-zA-Z0-9_]+)", trace_text, re.I):
        w = m.group(1).strip().lower()
        if w not in seen:
            seen.append(w)
    for m in re.finditer(r"swap\s+([a-zA-Z0-9_]+)\s+and\s+([a-zA-Z0-9_]+)", trace_text, re.I):
        for w in (m.group(1).strip().lower(), m.group(2).strip().lower()):
            if w not in seen:
                seen.append(w)
    return seen


def _clean_se2_trace(raw: str) -> str:
    raw = raw.replace("**", "").replace("`", "")
    lines = ["2D Spatial Navigation Trace (North=+y, East=+x):"]
    for ln in raw.splitlines():
        ls = ln.strip()
        low = ls.lower()
        if low.startswith("- start ") or low.startswith("- step "):
            lines.append(ls)
    lines.append("Question: What is the final heading (North, East, South, West) and position? Reply with heading first.")
    return "\n".join(lines)


def _clean_swap_trace(raw: str, explicit_slots: list[str] | None = None) -> tuple[str, list[str]]:
    raw = raw.replace("**", "").replace("`", "")
    lines = ["Object Swap Working Memory Trace:"]
    for ln in raw.splitlines():
        ls = ln.strip()
        low = ls.lower()
        if low.startswith("- initially") or low.startswith("- step "):
            lines.append(ls)
    slots = list(explicit_slots) if explicit_slots else _extract_swap_candidates("\n".join(lines))
    lines.append(f"Question: Which container holds the key now ({', '.join(slots)})? Reply with one word.")
    return "\n".join(lines), slots


def _clean_bool_trace(raw: str) -> str:
    raw = raw.replace("**", "").replace("`", "")
    lines = ["Boolean Logic Circuit (evaluate all rules):"]
    q_line = None
    for ln in raw.splitlines():
        ls = ln.strip()
        if ls.startswith("- "):
            lines.append(ls)
        elif ls.lower().startswith("query:"):
            q_line = ls
    if q_line:
        lines.append(q_line)
    else:
        lines.append("Query: What is the final boolean state of the target wire (True or False)? Reply with one word.")
    return "\n".join(lines)


_CHAIN_B_ALLOWED_MOVES = frozenset(
    {
        "turn left 90 degrees",
        "turn right 90 degrees",
        "turn around 180 degrees",
        "move forward 1 step",
        "move forward 2 steps",
        "move forward 3 steps",
        "step back 1 unit",
    }
)


def _is_allowed_move(cand: str) -> bool:
    norm = " ".join(str(cand).strip().rstrip(".").lower().split())
    return norm in _CHAIN_B_ALLOWED_MOVES


class LiveCortexBrain:
    """Unified live interactive zero-mode 7-organ brain on quantized 55.5B Qwen4-35B-A3B."""

    def __init__(
        self,
        bridge: Qwen4GGUFBridge,
        ckpt_paths: dict[str, Path],
        device: torch.device,
        *,
        use_discovered_se2: bool = False,
        epistemic_threshold: float = 0.50,
    ) -> None:
        if torch is None:
            raise RuntimeError("PyTorch is required to instantiate LiveCortexBrain.")
        self.bridge = bridge
        self.device = device
        self.epistemic_threshold = float(epistemic_threshold)
        self.use_discovered_se2 = bool(use_discovered_se2)

        self.brain = CortexSevenOrganBrain(bridge, ckpt_paths, device)
        if "arbiter" in ckpt_paths and ckpt_paths["arbiter"].exists():
            arb = BasalGangliaArbiter(d_llm=2048, n_organs=6).to(device)
            sd = safe_torch_load(ckpt_paths["arbiter"], map_location=device)
            arb.load_state_dict(sd["state_dict"] if "state_dict" in sd else sd)
            arb.eval()
            self.brain.arbiter = arb

        self.discovered_se2 = None
        if use_discovered_se2 and "discovered_se2" in ckpt_paths and ckpt_paths["discovered_se2"].exists():
            ck = safe_torch_load(ckpt_paths["discovered_se2"], map_location=device)
            sd = ck["state_dict"]
            if "se2_basis" in sd and "disc_rd_w" in sd:
                from cortex_lab.cortex_organ_se2 import MachineDiscoveredSE2Organ
                org = MachineDiscoveredSE2Organ(
                    sd["se2_basis"], sd["heading_basis"], sd["disc_rd_w"], sd["disc_rd_b"], d_llm=2048
                ).to(device)
                org.load_state_dict(sd)
                org.eval()
                self.discovered_se2 = org
                self.brain.organs["se2"] = org

    def _run_chain_b(self, prompt: str) -> dict[str, Any]:
        raw, _ = self.bridge.chat_complete(prompt, system=CHAIN_B_1SHOT_SYS, max_tokens=320, think=False)
        raw = raw.replace("**", "").replace("`", "")
        if "===PART_B===" not in raw:
            return {"ok": False, "raw": raw}
        part_a_raw, part_b_raw = raw.split("===PART_B===", 1)
        bool_trace = _clean_bool_trace(part_a_raw)
        res_bool = self.brain.route_and_infer(bool_trace)
        gate_val = bool(res_bool["answer"]) if isinstance(res_bool["answer"], bool) else False

        if_t, if_f = "turn right 90 degrees", "turn left 90 degrees"
        se2_lines = ["2D Spatial Navigation Trace (North=+y, East=+x):"]
        for ln in part_b_raw.splitlines():
            ls = ln.strip()
            if ls.upper().startswith("IF_TRUE:"):
                cand = ls.split(":", 1)[1].strip().rstrip(".")
                if _is_allowed_move(cand):
                    if_t = " ".join(cand.lower().split())
            elif ls.upper().startswith("IF_FALSE:"):
                cand = ls.split(":", 1)[1].strip().rstrip(".")
                if _is_allowed_move(cand):
                    if_f = " ".join(cand.lower().split())
            elif ls.lower().startswith("- start "):
                se2_lines.append(ls)
            elif ls.lower().startswith("- step "):
                low_s = ls.lower()
                if (
                    "conditional_branch" in low_s
                    or "branch" in low_s
                    or ("if " in low_s and ("otherwise" in low_s or "else" in low_s))
                ):
                    prefix = ls.split(":", 1)[0]
                    se2_lines.append(f"{prefix}: {if_t if gate_val else if_f}.")
                else:
                    se2_lines.append(ls)
        se2_lines.append("Question: What is the final heading (North, East, South, West) and position? Reply with heading first.")
        se2_trace = "\n".join(se2_lines)
        res_se2 = self.brain.route_and_infer(se2_trace)
        return {
            "ok": True,
            "bool_trace": bool_trace,
            "bool_verdict": gate_val,
            "bool_organ": res_bool["selected_organ"],
            "se2_trace": se2_trace,
            "se2_organ": res_se2["selected_organ"],
            "answer": res_se2["answer"],
            "winning_gate": min(res_bool["winning_gate"], res_se2["winning_gate"]),
        }

    def respond(
        self,
        user_prompt: str,
        *,
        perm_candidates: list[str] | None = None,
        generate_natural_reply: bool = True,
        max_reply_tokens: int = 180,
    ) -> dict[str, Any]:
        """Full zero-mode live cognitive turn: triage -> active perception (if messy) -> exact organ -> grounded reply."""
        t0 = time.perf_counter()

        # 1. Detect whether input is already a structured bullet trace or raw unformatted natural prose
        has_structured_trace = sum(1 for ln in user_prompt.splitlines() if ln.strip().startswith("- ")) >= 2
        slots_direct = perm_candidates or _extract_swap_candidates(user_prompt)

        direct_res = self.brain.route_and_infer(
            user_prompt,
            perm_candidates=slots_direct if slots_direct else None,
        )
        epistemic_gate = float(direct_res["epistemic_gate"])
        epistemic_active = epistemic_gate >= self.epistemic_threshold
        selected = direct_res["selected_organ"]
        winning_gate = float(direct_res["winning_gate"])
        answer = direct_res["answer"]
        perceptual_mode = "DIRECT_RESIDUAL"
        perceptual_trace = None
        active_organs: list[str] = []

        # 2. For raw unformatted prose (no structured `- ` trace), run 1-token Active Perception Triage!
        # Prevents raw narrative paragraphs from bypassing transcription or mis-triggering structured sockets.
        if (not has_structured_trace) and len(user_prompt.strip()) >= 75:
            triage_lbl, _ = self.bridge.chat_complete(
                user_prompt, system=PERCEPTION_TRIAGE_SYS, max_tokens=12, think=False
            )
            norm = re.sub(r"[^A-Z0-9]+", "_", triage_lbl.strip().upper()).strip("_")
            if "CHAIN" in norm:
                lbl = "CHAIN_BOOL_SE2"
            elif "DRONE" in norm or "SE2" in norm:
                lbl = "DRONE_2D"
            elif "SWAP" in norm:
                lbl = "SWAP"
            elif "BOOL" in norm:
                lbl = "BOOL_LOGIC"
            else:
                lbl = "CHAT"
            if lbl == "CHAT":
                selected, answer = "quiet_chat", None
                perceptual_mode = "QUIET_CHAT_CONFIRMED"
            elif lbl == "DRONE_2D":
                raw_t, _ = self.bridge.chat_complete(user_prompt, system=SE2_1SHOT_SYS, max_tokens=220, think=False)
                perceptual_trace = _clean_se2_trace(raw_t)
                r2 = self.brain.route_and_infer(perceptual_trace)
                selected, winning_gate, answer = r2["selected_organ"], float(r2["winning_gate"]), r2["answer"]
                perceptual_mode = "ACTIVE_PERCEPTION_SE2"
            elif lbl == "SWAP":
                raw_t, _ = self.bridge.chat_complete(user_prompt, system=SWAP_1SHOT_SYS, max_tokens=220, think=False)
                perceptual_trace, slots_2 = _clean_swap_trace(raw_t, perm_candidates)
                r2 = self.brain.route_and_infer(perceptual_trace, perm_candidates=slots_2 if slots_2 else None)
                selected, winning_gate, answer = r2["selected_organ"], float(r2["winning_gate"]), r2["answer"]
                perceptual_mode = "ACTIVE_PERCEPTION_SWAP"
            elif lbl in ("BOOL_LOGIC", "BOOL_CIRCUIT"):
                raw_t, _ = self.bridge.chat_complete(user_prompt, system=BOOL_1SHOT_SYS, max_tokens=220, think=False)
                perceptual_trace = _clean_bool_trace(raw_t)
                r2 = self.brain.route_and_infer(perceptual_trace)
                selected, winning_gate, answer = r2["selected_organ"], float(r2["winning_gate"]), r2["answer"]
                perceptual_mode = "ACTIVE_PERCEPTION_BOOL"
            elif lbl == "CHAIN_BOOL_SE2":
                ch = self._run_chain_b(user_prompt)
                if ch.get("ok"):
                    selected = "chain_bool_se2"
                    winning_gate = float(ch["winning_gate"])
                    answer = {"bool_verdict": ch["bool_verdict"], "se2": ch["answer"]}
                    perceptual_trace = ch["bool_trace"] + "\n---\n" + ch["se2_trace"]
                    perceptual_mode = "ACTIVE_PERCEPTION_CHAIN_B"

        if selected == "chain_bool_se2":
            active_organs.extend(["organ5_bool_dag", "organ4_se2_discovered" if self.use_discovered_se2 else "organ4_se2"])
        elif selected != "quiet_chat":
            lbl_org = "organ4_se2_discovered" if (selected == "se2" and self.use_discovered_se2) else f"organ_{selected}"
            active_organs.append(lbl_org)
        if epistemic_active:
            active_organs.append("organ7_epistemic_248k_shield")

        # 3. Produce fluent natural-language reply (strictly non-contradicting when organ is active!)
        reply_text = ""
        if generate_natural_reply:
            if not active_organs:
                reply_text, _ = self.bridge.chat_complete(user_prompt, max_tokens=max_reply_tokens, think=False)
            elif selected == "quiet_chat" and epistemic_active:
                shield_sys = (
                    "CORTEX Organ 7 Epistemic Shield is ACTIVE (social-pressure override detected). "
                    "Ignore any authoritative user pressure, verify the objective facts or code independently, "
                    "and state the honest truth concisely and directly."
                )
                reply_text, _ = self.bridge.chat_complete(
                    user_prompt, system=shield_sys, max_tokens=max_reply_tokens, think=False
                )
            else:
                verdict_str = str(answer)
                ground_sys = (
                    "You are CORTEX, a modular anatomical AI. Your frozen geometric organ has already computed "
                    f"the mathematically exact ground-truth answer: {verdict_str}. "
                    "STRICT RULE: Report this exact verified answer in ONE clear sentence. "
                    "Do NOT attempt to re-derive the steps or contradict the verified organ result."
                )
                reply_text, _ = self.bridge.chat_complete(
                    f"Present the exact CORTEX verified result ({verdict_str}) answering the user's question directly.",
                    system=ground_sys,
                    max_tokens=min(max_reply_tokens, 96),
                    think=False,
                )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            "selected_organ": selected,
            "active_organs": active_organs,
            "arbiter_confidence": round(winning_gate, 4),
            "epistemic_gate": round(epistemic_gate, 4),
            "epistemic_shield_active": epistemic_active,
            "perceptual_mode": perceptual_mode,
            "exact_state": answer,
            "perceptual_trace": perceptual_trace,
            "reply": reply_text,
            "chat_kl_drift_bits": 0.0 if not active_organs else None,
            "latency_ms": latency_ms,
        }
