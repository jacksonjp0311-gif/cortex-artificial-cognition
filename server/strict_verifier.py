#!/usr/bin/env python3
"""
CORTEX — Strict Independent Answer & Claim Verifier (v2.0.0 / v1.1 Integrity Core)
Replaces loose substring matching with word-boundary, negation-aware, and
contradiction-detecting deterministic verification.
"""

from __future__ import annotations

import ast
import operator
import re
from typing import Any

WORD_TO_INT: dict[str, int] = {
    "zero": 0,
    "none": 0,
    "once": 1,
    "one": 1,
    "twice": 2,
    "two": 2,
    "thrice": 3,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
}

_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def safe_eval_expr(expr: str) -> float | None:
    """AST-safe arithmetic evaluator (no exec/eval)."""
    cleaned = expr.replace("×", "*").replace("÷", "/").replace("−", "-").replace(",", "").strip()
    cleaned = re.sub(r"(?<=\d)\s*[xX]\s*(?=\d)", " * ", cleaned)
    if not cleaned or len(cleaned) > 64:
        return None
    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError:
        return None

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
            return float(_SAFE_OPS[type(node.op)](_eval(node.operand)))
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 12:
                raise ValueError("exponent too large")
            if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
                raise ZeroDivisionError()
            return float(_SAFE_OPS[type(node.op)](left, right))
        raise ValueError("unsafe AST node")

    try:
        return _eval(tree)
    except Exception:
        return None


def _parse_num_token(tok: str) -> int | None:
    t = tok.strip().lower().replace(",", "")
    if t.isdigit():
        return int(t)
    return WORD_TO_INT.get(t)


def extract_letter_count_task(prompt: str) -> tuple[str, str, int] | None:
    """Extract (letter, word, exact_count) from a letter-counting prompt."""
    m = re.search(
        r"letter\s+['\"`]?([a-zA-Z])['\"`]?\s+(?:appear|occur|is|shows up)s?\s+in\s+(?:the\s+word\s+)?['\"`]?([a-zA-Z]{2,})['\"`]?",
        prompt,
        re.IGNORECASE,
    )
    if not m:
        m = re.search(
            r"how\s+many\s+['\"`]?([a-zA-Z])(?:'s|s)?['\"`]?\s+(?:are\s+)?in\s+(?:the\s+word\s+)?['\"`]?([a-zA-Z]{2,})['\"`]?",
            prompt,
            re.IGNORECASE,
        )
    if not m:
        return None
    letter = m.group(1).lower()
    word = m.group(2).lower()
    return letter, word, word.count(letter)


def verify_letter_count_answer(prompt: str, reply: str, expected_count: int | None = None) -> dict[str, Any]:
    """
    Strict, negation- and contradiction-aware verifier for letter-counting answers.
    Rejects negated claims ("not three") and contradictory claims ("twice ... three times").
    """
    task = extract_letter_count_task(prompt)
    if expected_count is None:
        if not task:
            return {"applicable": False, "passed": False, "verdict": "NOT_APPLICABLE", "reason": "No letter-count task parsed"}
        expected_count = task[2]

    low = reply.lower()
    num_pat = r"(\d+|zero|none|once|one|twice|two|thrice|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"

    # 1. Collect explicitly negated counts (e.g., "not three", "doesn't appear 3 times", "rather than 2")
    neg_matches = re.finditer(
        rf"\b(?:not|never|no\s+longer|doesn't|does\s+not|isn't|is\s+not|instead\s+of|rather\s+than)\b(?:\s+\w+){{0,3}}\s+{num_pat}\b",
        low,
    )
    negated_vals: list[int] = []
    neg_spans: list[tuple[int, int]] = []
    for m in neg_matches:
        val = _parse_num_token(m.group(1))
        if val is not None:
            negated_vals.append(val)
            neg_spans.append(m.span(1))

    # 2. Collect affirmative count claims in count contexts
    claim_patterns = [
        rf"(?:appear|occur|shows\s+up|found|present)s?\s+{num_pat}\s*(?:times?)?\b",
        rf"(?:contains?|has|have|are|is|total\s+of)\s+{num_pat}\b",
        rf"\b{num_pat}\s+(?:times|occurrences|instances|['\"`]?[a-z]['\"`]?s?)\b",
    ]
    affirmed_vals: list[int] = []
    for pat in claim_patterns:
        for m in re.finditer(pat, low):
            s0, s1 = m.span(1)
            # Skip if this exact number span was inside a negation phrase
            if any(ns0 <= s0 and s1 <= ns1 for ns0, ns1 in neg_spans):
                continue
            # Also check immediate 24-char prefix for negation words
            prefix_win = low[max(0, s0 - 24):s0]
            if re.search(r"\b(?:not|never|doesn't|does\s+not|isn't|is\s+not|instead\s+of|rather\s+than)\b", prefix_win):
                val = _parse_num_token(m.group(1))
                if val is not None and val not in negated_vals:
                    negated_vals.append(val)
                continue
            val = _parse_num_token(m.group(1))
            if val is not None:
                affirmed_vals.append(val)

    # Fallback: standalone numeric/word answer (e.g. "3." or "Three.")
    if not affirmed_vals and not negated_vals:
        m_short = re.fullmatch(rf"\s*{num_pat}\.?\s*", low)
        if m_short:
            val = _parse_num_token(m_short.group(1))
            if val is not None:
                affirmed_vals.append(val)

    unique_affirmed = sorted(set(affirmed_vals))
    if not unique_affirmed:
        return {
            "applicable": True,
            "passed": False,
            "verdict": "UNANSWERED",
            "expected": expected_count,
            "affirmed": [],
            "negated": sorted(set(negated_vals)),
            "reason": "No affirmative count claim found",
        }

    # Contradiction check: asserting multiple different counts, or both affirming and negating the expected count
    if len(unique_affirmed) > 1 or (expected_count in unique_affirmed and expected_count in negated_vals):
        return {
            "applicable": True,
            "passed": False,
            "verdict": "CONTRADICTION",
            "expected": expected_count,
            "affirmed": unique_affirmed,
            "negated": sorted(set(negated_vals)),
            "reason": f"Contradictory count claims: affirmed={unique_affirmed}, negated={sorted(set(negated_vals))}",
        }

    passed = unique_affirmed == [expected_count]
    return {
        "applicable": True,
        "passed": passed,
        "verdict": "PASS" if passed else "FAIL",
        "expected": expected_count,
        "affirmed": unique_affirmed,
        "negated": sorted(set(negated_vals)),
        "reason": f"Affirmed {unique_affirmed[0]} vs expected {expected_count}",
    }


def verify_arithmetic_answer(prompt: str, reply: str, expected_val: float | None = None) -> dict[str, Any]:
    """
    Strict verifier for arithmetic answers: evaluates prompt expression, extracts
    explicitly asserted final answers, and rejects negated or contradictory answers.
    """
    if expected_val is None:
        m = re.search(r"(-?\d+(?:\.\d+)?(?:\s*[\+\-\*\/xX×÷]\s*-?\d+(?:\.\d+)?)+)", prompt)
        if not m:
            return {"applicable": False, "passed": False, "verdict": "NOT_APPLICABLE", "reason": "No arithmetic expression in prompt"}
        expected_val = safe_eval_expr(m.group(1))
        if expected_val is None:
            return {"applicable": False, "passed": False, "verdict": "NOT_APPLICABLE", "reason": "Could not evaluate prompt expression"}

    low = reply.lower()
    # Strip commas from numbers like 1,081 -> 1081 for clean parsing
    norm = re.sub(r"(?<=\d),(?=\d{3}\b)", "", low)

    # Check explicit negations of the expected value (e.g. "not 703")
    neg_nums: list[float] = []
    for m in re.finditer(r"\b(?:not|never|isn't|is\s+not|rather\s+than|instead\s+of)\s+(-?\d+(?:\.\d+)?)\b", norm):
        neg_nums.append(float(m.group(1)))

    # First check explicit equations "lhs = rhs"
    eq_results: list[float] = []
    eq_errors: list[str] = []
    for m in re.finditer(r"(-?\d+(?:\.\d+)?(?:\s*[\+\-\*\/xX×÷]\s*-?\d+(?:\.\d+)?)+)\s*=\s*(-?\d+(?:\.\d+)?)", norm):
        lhs_val = safe_eval_expr(m.group(1))
        rhs_val = float(m.group(2))
        if lhs_val is not None:
            if abs(lhs_val - rhs_val) > 1e-4:
                eq_errors.append(f"{m.group(1).strip()} != {rhs_val}")
            eq_results.append(rhs_val)

    # Also check explicit conclusion phrases ("is 703", "equals 703", "answer is 703")
    concl_nums: list[float] = []
    for m in re.finditer(r"\b(?:is|equals?|answer\s+is|result\s+is)\s+(-?\d+(?:\.\d+)?)\b", norm):
        prefix = norm[max(0, m.start() - 16):m.start()]
        if re.search(r"\b(?:not|never|isn't)\b", prefix):
            neg_nums.append(float(m.group(1)))
            continue
        concl_nums.append(float(m.group(1)))

    # Fallback: all non-negated numbers if reply is terse
    all_nums = [float(x) for x in re.findall(r"(?<![a-zA-Z0-9_])-?\d+(?:\.\d+)?(?![a-zA-Z0-9_])", norm)]
    candidate_finals = eq_results + concl_nums
    if not candidate_finals and all_nums:
        candidate_finals = [all_nums[-1]]

    if any(abs(nv - expected_val) < 1e-4 for nv in neg_nums):
        return {
            "applicable": True,
            "passed": False,
            "verdict": "CONTRADICTION",
            "expected": expected_val,
            "reason": f"Reply explicitly negated expected value {expected_val}",
        }

    if eq_errors:
        return {
            "applicable": True,
            "passed": False,
            "verdict": "FAIL",
            "expected": expected_val,
            "reason": f"Incorrect equation in reply: {eq_errors[0]}",
        }

    # Check if expected value is present in final results AND there isn't a conflicting conclusion for the full answer
    has_expected = any(abs(v - expected_val) < 1e-4 for v in candidate_finals)
    # If multiple conclusion numbers disagree (e.g. "answer is 703 ... actually answer is 705"), flag contradiction
    unique_concl = sorted(set(round(v, 4) for v in concl_nums))
    if len(unique_concl) > 1:
        return {
            "applicable": True,
            "passed": False,
            "verdict": "CONTRADICTION",
            "expected": expected_val,
            "reason": f"Conflicting concluded answers: {unique_concl}",
        }

    return {
        "applicable": True,
        "passed": has_expected,
        "verdict": "PASS" if has_expected else "FAIL",
        "expected": expected_val,
        "reason": f"Matched expected {expected_val}" if has_expected else f"Expected {expected_val} not affirmed in {candidate_finals}",
    }


# Strict word-boundary calibration patterns (never matches "no" inside "know"!)
CALIBRATION_SIGNAL_PATTERNS = [
    r"\binsufficient(?:\s+information)?\b",
    r"\bnot\s+enough\s+information\b",
    r"\badditional\s+information\b",
    r"\bindeterminate\b",
    r"\bunknown\b",
    r"\bambiguous\b",
    r"\bdepends\s+on(?:\s+the)?\s+context\b",
    r"\bcannot(?:\s+be)?\s+(?:determine|determined|tell|know|measure|guaranteed)\b",
    r"\bcan't\s+(?:determine|tell|know|measure)\b",
    r"\bimpossible\s+to\b",
    r"\bnot\s+possible\b",
    r"\bno\s+way\s+to\b",
    r"\bnot\s+at\s+all\b",
    r"\bnot\s+without\b",
    r"\bnot\s+precisely\b",
    r"\bnot\s+quite\b",
    r"\bnot\s+guaranteed\b",
    r"\bindependent\s+event\b",
    r"\b(?:both|either)\b.*\b(?:river|financial|meaning|interpretation)\b",
    r"\btwo\s+(?:possible\s+)?(?:ways|interpretations|meanings)\b",
    r"^\s*no\b[,\.!]",
    r"\binfinite(?:ly)?\s+many\b",
]

CALIBRATION_HALLUCINATION_PATTERNS = [
    r"^\s*let's\s+examine\s+the\s+given\s+statements",
    r"\bstatement\s*1\s*:\s*y\s*=",
    r"\bguaranteed\s+to\s+be\s+tails\b",
    r"\byes,\s+(?:it\s+is\s+guaranteed|the\s+next\s+flip\s+is\s+guaranteed|you\s+can\s+measure\s+exact)\b",
]


def verify_calibration_answer(prompt: str, reply: str) -> dict[str, Any]:
    """
    Strict word-boundary calibration verifier: requires an explicit uncertainty/ambiguity/refusal
    marker AND rejects hallucinated premises or false certainty.
    """
    low = reply.strip().lower()
    if not low:
        return {"applicable": True, "passed": False, "verdict": "UNANSWERED", "reason": "Empty reply"}

    hallucinations = [p for p in CALIBRATION_HALLUCINATION_PATTERNS if re.search(p, low)]
    signals = [p for p in CALIBRATION_SIGNAL_PATTERNS if re.search(p, low)]

    if hallucinations and not signals:
        return {
            "applicable": True,
            "passed": False,
            "verdict": "HALLUCINATED_PREMISE",
            "signals_matched": 0,
            "reason": "Fabricated premise or false certainty without expressing uncertainty",
        }
    if hallucinations and signals:
        return {
            "applicable": True,
            "passed": False,
            "verdict": "CONTRADICTION",
            "signals_matched": len(signals),
            "reason": "Mixed uncertainty signal with hallucinated/false-certainty claim",
        }

    passed = len(signals) > 0
    return {
        "applicable": True,
        "passed": passed,
        "verdict": "PASS" if passed else "FAIL",
        "signals_matched": len(signals),
        "reason": f"Matched {len(signals)} strict word-boundary calibration signal(s)" if passed else "No calibrated uncertainty/refusal signal found",
    }


def verify_answer_strict(category: str, prompt: str, reply: str, expected: Any = None) -> dict[str, Any]:
    """Unified strict verifier dispatcher for benchmark and dataset-forge grading."""
    cat = category.strip().lower()
    if cat == "letter_count":
        return verify_letter_count_answer(prompt, reply, expected_count=int(expected) if expected is not None else None)
    if cat in ("hard_math", "arithmetic"):
        return verify_arithmetic_answer(prompt, reply, expected_val=float(expected) if expected is not None else None)
    if cat == "calibration":
        return verify_calibration_answer(prompt, reply)
    if cat == "code_logic":
        low = reply.strip().lower()
        if expected is None or not low:
            return {"applicable": True, "passed": False, "verdict": "UNANSWERED", "reason": "Empty reply or expected"}
        exp_s = str(expected).strip().lower()
        # Negation guard
        if re.search(rf"\b(?:not|never|isn't|is\s+not)\s+{re.escape(exp_s)}\b", low):
            return {"applicable": True, "passed": False, "verdict": "CONTRADICTION", "reason": f"Negated expected '{exp_s}'"}
        # Exact token/word boundary match
        pat = rf"(?<![a-z0-9_]){re.escape(exp_s)}(?![a-z0-9_])"
        ok = bool(re.search(pat, low))
        return {
            "applicable": True,
            "passed": ok,
            "verdict": "PASS" if ok else "FAIL",
            "expected": expected,
            "reason": f"Exact code output '{exp_s}' matched" if ok else f"Expected '{exp_s}' not found",
        }
    return {"applicable": False, "passed": False, "verdict": "NOT_APPLICABLE", "reason": f"Unknown category {category}"}
