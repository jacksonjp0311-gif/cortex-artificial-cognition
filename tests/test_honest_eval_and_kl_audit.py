"""Tests for the leakage-free evaluation helpers (honest_eval) and measured-KL helpers (kl_audit)."""
from __future__ import annotations

import json
import math
import unittest
from pathlib import Path

import numpy as np

from cortex_lab.honest_eval import build_visible_test, extract_visible_examples, select_without_oracle
from cortex_lab.kl_audit import kl_bits_from_logits, routing_passthrough_record, summarize_kl

REPO = Path(__file__).resolve().parent.parent
HUMANEVAL = REPO / "data" / "external_benchmarks" / "humaneval" / "HumanEval.jsonl"


class TestKLAudit(unittest.TestCase):
    def test_identical_logits_zero_kl(self):
        x = np.random.default_rng(0).normal(size=(4, 50))
        self.assertTrue(np.allclose(kl_bits_from_logits(x, x), 0.0, atol=1e-12))

    def test_known_value_bits(self):
        # P = [0.5, 0.5], Q = [0.25, 0.75]  ->  KL = 0.5*log2(2) + 0.5*log2(2/3)
        p = np.log(np.array([0.5, 0.5]))
        q = np.log(np.array([0.25, 0.75]))
        expected = 0.5 * math.log2(0.5 / 0.25) + 0.5 * math.log2(0.5 / 0.75)
        self.assertAlmostEqual(float(kl_bits_from_logits(p, q)), expected, places=10)

    def test_shift_invariance_and_positivity(self):
        rng = np.random.default_rng(1)
        a, b = rng.normal(size=100), rng.normal(size=100)
        self.assertAlmostEqual(float(kl_bits_from_logits(a, b)), float(kl_bits_from_logits(a + 7.0, b - 3.0)), places=9)
        self.assertGreater(float(kl_bits_from_logits(a, b)), 0.0)

    def test_summary_and_unmeasured_record(self):
        s = summarize_kl([0.0, 0.25, 0.5])
        self.assertTrue(s["measured"])
        self.assertAlmostEqual(s["max_kl_bits"], 0.5)
        self.assertIsNone(summarize_kl([])["max_kl_bits"])
        r = routing_passthrough_record(31, 32)
        self.assertIsNone(r["max_chat_kl_bits"], "unmeasured KL must be None, never 0.0")
        self.assertFalse(r["chat_kl_measured"])
        self.assertEqual(r["chat_passthrough"], "31/32")


class TestHonestEval(unittest.TestCase):
    PROMPT = '''def add(a: int, b: int) -> int:
    """Add two numbers.
    >>> add(2, 3)
    5
    >>> add(n, 1)
    7
    """
'''

    def test_extracts_only_literal_examples(self):
        pairs = extract_visible_examples(self.PROMPT, "add")
        self.assertEqual(pairs, [("add(2, 3)", "5")])  # free-name example `add(n, 1)` is rejected

    def test_visible_test_never_contains_hidden_asserts(self):
        t = build_visible_test(self.PROMPT, "add")
        self.assertIn("assert candidate(2, 3) == 5", t)
        self.assertIsNone(build_visible_test("def f(x):\n    pass\n", "f"))

    def test_select_without_oracle(self):
        def verify(code, test_src, entry_point):
            ns: dict = {}
            try:
                exec(code + "\n" + test_src + f"\ncheck({entry_point})\n", ns)
                return {"passed": True, "feedback": ""}
            except Exception as e:  # noqa: BLE001
                return {"passed": False, "feedback": repr(e)}

        wrong = "def add(a, b):\n    return a - b\n"
        right = "def add(a, b):\n    return a + b\n"
        sel = select_without_oracle([wrong, right], self.PROMPT, "add", verify)
        self.assertEqual(sel["index"], 1)
        self.assertTrue(sel["visible_passed"])

    @unittest.skipUnless(HUMANEVAL.exists(), "HumanEval data not present")
    def test_humaneval_canonical_solutions_pass_visible_tests(self):
        rows = [json.loads(l) for l in HUMANEVAL.read_text(encoding="utf-8").splitlines() if l.strip()]
        covered, failures = 0, []
        # HumanEval/47's docstring example is wrong upstream (median([-10,4,6,1000,10,20]) is 8.0, not 15.0)
        known_bad_docstrings = {"HumanEval/47"}
        for r in rows:
            t = build_visible_test(r["prompt"], r["entry_point"])
            if t is None:
                continue
            covered += 1
            src = r["prompt"] + r["canonical_solution"] + "\n" + t + f"\ncheck({r['entry_point']})\n"
            try:
                exec(compile(src, r["task_id"], "exec"), {"__name__": "he"})
            except Exception:  # noqa: BLE001
                if r["task_id"] not in known_bad_docstrings:
                    failures.append(r["task_id"])
        self.assertGreaterEqual(covered, 100, "visible tests should cover most HumanEval prompts")
        self.assertEqual(failures, [], "visible tests must be sound (canonical solutions pass)")


if __name__ == "__main__":
    unittest.main()
