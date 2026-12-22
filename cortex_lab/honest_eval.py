"""
Leakage-free HumanEval selection helpers.

Background (CLAIMS_AUDIT.md, D-HUMANEVAL-ORACLE): the SymbioteAI v2 HumanEval-164 run
selected among K=8 samples and fed back failures using the *official hidden tests*
(``row["test"]``). That makes the reported 93.90% oracle-assisted, not pass@1.

This module builds *visible* tests only from the information a model is allowed to see —
the examples written in the prompt's docstring — so candidates can be selected/repaired
without touching the hidden tests. The hidden tests are then run exactly ONCE on the
single selected candidate to produce an honest score.
"""
from __future__ import annotations

import ast
import re
from typing import Any

# ``>>> f(1, 2)`` followed by an expected-output line
_DOCTEST_RE = re.compile(r"^\s*>>>\s*(?P<call>.+?)\s*\n\s*(?P<out>(?!>>>)\S.*?)\s*$", re.M)
# ``f(1, 2) == 3`` / ``f(1, 2) ➞ 3`` / ``f(1, 2) -> 3`` / ``f(1, 2) => 3`` style examples
_ARROW_RE = r"^\s*(?P<call>{ep}\(.*\))\s*(?:==|➞|->|=>|should return|returns?)\s*(?P<out>.+?)\s*$"


def _is_expr(src: str) -> bool:
    try:
        ast.parse(src, mode="eval")
        return True
    except SyntaxError:
        return False


def _is_literal(src: str) -> bool:
    try:
        ast.literal_eval(src)
        return True
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        return False


def _is_literal_call(src: str, entry_point: str) -> bool:
    """``entry_point(<literal>, ...)`` with only literal arguments (no free names like ``n``)."""
    try:
        node = ast.parse(src, mode="eval").body
    except SyntaxError:
        return False
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == entry_point):
        return False
    if node.keywords:
        return False
    for a in node.args:
        try:
            ast.literal_eval(a)
        except (ValueError, SyntaxError, TypeError):
            return False
    return True


def extract_visible_examples(prompt: str, entry_point: str) -> list[tuple[str, str]]:
    """Return ``(call_expr, expected_expr)`` pairs found in the prompt's docstring examples."""
    pairs: list[tuple[str, str]] = []
    for m in _DOCTEST_RE.finditer(prompt):
        call, out = m.group("call").strip(), m.group("out").strip()
        if _is_literal_call(call, entry_point) and _is_literal(out):
            pairs.append((call, out))
    arrow = re.compile(_ARROW_RE.format(ep=re.escape(entry_point)), re.M)
    for m in arrow.finditer(prompt):
        call, out = m.group("call").strip(), m.group("out").strip().rstrip(".")
        if _is_literal_call(call, entry_point) and _is_literal(out) and (call, out) not in pairs:
            pairs.append((call, out))
    return pairs


def build_visible_test(prompt: str, entry_point: str) -> str | None:
    """Build a HumanEval-style ``check(candidate)`` test from visible docstring examples only.
    Returns ``None`` when the prompt contains no usable examples."""
    pairs = extract_visible_examples(prompt, entry_point)
    if not pairs:
        return None
    lines = ["def check(candidate):"]
    for call, out in pairs:
        call_c = re.sub(rf"\b{re.escape(entry_point)}\(", "candidate(", call, count=1)
        lines.append(f"    assert {call_c} == {out}")
    return "\n".join(lines) + "\n"


def select_without_oracle(
    candidates: list[str],
    prompt: str,
    entry_point: str,
    verify_fn: Any,
) -> dict[str, Any]:
    """Pick one candidate using only visible tests.

    ``verify_fn(code, test_src, entry_point) -> {"passed": bool, "feedback": str}``
    (e.g. ``SandboxedPythonExecCoprocessor.verify_unit_tests``). Falls back to the first
    (greedy) candidate when no visible tests exist or none pass.
    """
    visible = build_visible_test(prompt, entry_point)
    seen: set[str] = set()
    first_fail_feedback = ""
    if visible is not None:
        for i, code in enumerate(candidates):
            if code in seen:
                continue
            seen.add(code)
            ver = verify_fn(code, visible, entry_point)
            if ver.get("passed"):
                return {"index": i, "code": code, "visible_tests": True, "visible_passed": True,
                        "feedback": ""}
            if not first_fail_feedback:
                first_fail_feedback = ver.get("feedback", "")
    return {"index": 0, "code": candidates[0] if candidates else "", "visible_tests": visible is not None,
            "visible_passed": False, "feedback": first_fail_feedback}
