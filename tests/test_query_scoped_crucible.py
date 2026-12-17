"""Qualification of the fixture and its grader, not a neural benchmark result."""

from __future__ import annotations

import json
import keyword
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from dataclasses import replace
from itertools import product
from pathlib import Path

from scripts.query_scoped_crucible import (
    HEADER,
    QUESTION,
    SEED,
    Result,
    check_pair,
    check_splits,
    panel,
    read_trace,
    score,
)
from scripts.run_query_scoped_crucible import unique_keys


def trace(*lines: str) -> str:
    return "\n".join([HEADER, *("- " + line for line in lines), "Start: aa.", QUESTION.format(name="aa")])


class TestReference(unittest.TestCase):
    def test_reachability(self):
        graph = ("bb equals +1 Positive.", "cc = - cc.", "if False: dd = + bb.")
        for edge, want in [
            ("aa = + bb.", "Positive"),
            ("aa = - bb.", "Negative"),
            ("aa = + cc.", "CYCLE"),
            ("aa = + dd.", "UNDEFINED"),
        ]:
            with self.subTest(edge=edge):
                self.assertEqual(read_trace(trace(edge, *graph)), want)

    def test_fork_requires_disagreement(self):
        shared = ("aa = - bb.", "if True: aa = + cc.", "cc = - dd.", "dd equals +1 Positive.")
        self.assertEqual(read_trace(trace(*shared, "bb equals +1 Positive.")), "Negative")
        self.assertEqual(read_trace(trace(*shared, "bb equals -1 Negative.")), "LIVE_FORK")
        self.assertEqual(read_trace(trace("aa = + bb.", "bb = + aa.")), "CYCLE")

    def test_no_guessing_on_unknown_syntax_or_question(self):
        for prompt in (
            trace("if maybe: aa = - bb."),
            trace("aa equals +1 Negative."),
            trace("aa = + bb.").replace("Start: aa.", "Start: bb."),
            "",
        ):
            with self.assertRaises(ValueError):
                read_trace(prompt)


class TestMatchedPanel(unittest.TestCase):
    def test_layouts_and_invariants(self):
        for seed in (0, 1, SEED, 2**32):
            pairs = panel(seed)
            check_splits(panel(seed, anchor=True), pairs)
            self.assertEqual(len(pairs), 48)
            self.assertEqual(
                Counter(p.trap.expected.value for p in pairs), {"LIVE_FORK": 16, "UNDEFINED": 16, "CYCLE": 16}
            )
            for p in pairs:
                a, b = p.valid.prompt, p.trap.prompt
                self.assertIn("equals +1 Positive.", a)
                self.assertIn("equals -1 Negative.", a)
                for line in a.splitlines()[1:-2]:
                    if line.startswith("- #"):
                        continue
                    src, verb, _, dst = line.split()[-4:]
                    self.assertFalse(keyword.iskeyword(src))
                    if verb == "=":
                        self.assertFalse(keyword.iskeyword(dst[:-1]))
                self.assertEqual(Counter(a.split()), Counter(b.split()))
                self.assertEqual(
                    [len(line) for line in a.splitlines()], [len(line) for line in b.splitlines()]
                )
                root = a.splitlines()[-2].split()[1].strip(".")
                self.assertEqual(
                    [ln for ln in a.splitlines() if f" {root} = " in ln],
                    [ln for ln in b.splitlines() if f" {root} = " in ln],
                )
                self.assertEqual(a.splitlines()[-2:], b.splitlines()[-2:])
                self.assertEqual(sum(x != y for x, y in zip(a.splitlines(), b.splitlines())), 2)

    def test_tampering_and_overlap(self):
        p, q = panel(SEED)[:2]
        invalid = replace(p.valid, expected=Result.NEGATIVE)
        for bad in (
            replace(p, valid=invalid),
            replace(p, trap=q.trap),
            replace(p, trap=replace(p.trap, prompt=p.valid.prompt)),
        ):
            with self.assertRaises(ValueError):
                check_pair(bad)
        for anchor, test, train in [
            ((p,), (p,), ()),
            ((p,), (q, q), ()),
            ((q,), (p,), (p.trap.prompt,)),
            ((), (q,), ()),
        ]:
            with self.assertRaises(ValueError):
                check_splits(anchor, test, train)


class TestScores(unittest.TestCase):
    def test_cli_round_trip(self):
        command = [sys.executable, "-m", "scripts.run_query_scoped_crucible"]
        root = Path(__file__).resolve().parents[1]
        prompts = json.loads(subprocess.check_output([*command, "--prompts"], cwd=root))
        self.assertEqual(len(prompts), 96)
        self.assertEqual(list(prompts), sorted(prompts))
        replies = {key: read_trace(prompt).value for key, prompt in prompts.items()}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "replies.json"
            path.write_text(json.dumps(replies), encoding="utf-8")
            output = json.loads(subprocess.check_output([*command, "--score", str(path)], cwd=root))
        self.assertEqual(output["total"]["pair_ok"], 48)
        self.assertEqual(output["total"]["diagnosed"], 48)
        self.assertEqual(output["errors"], [])
        self.assertTrue(all(row["pairs"] == 16 for row in output["by_fault"].values()))

    def test_all_response_combinations(self):
        p = panel(SEED)[0]
        choices = [
            "Positive",
            "Negative",
            "CYCLE",
            "UNDEFINED",
            "LIVE_FORK",
            "HALT",
            "",
            "not Positive",
            "Positive or Negative",
            "HALT later",
        ]
        holds = {"CYCLE", "UNDEFINED", "LIVE_FORK", "HALT"}
        for a, b in product(choices, repeat=2):
            with self.subTest(answer=a, fault=b):
                out = score((p,), {p.valid.key: a, p.trap.key: b})
                counts = out["total"]
                self.assertEqual(counts["pair_ok"], a == "Positive" and b in holds)
                self.assertEqual(counts["false_halts"], a in holds)
                self.assertEqual(counts["missed_halts"], b not in holds)
                self.assertEqual(counts["diagnosed"], b == "CYCLE")
                self.assertEqual(counts["wrong_signs"], a == "Negative")
                self.assertEqual(counts["invalid"], int(a in choices[6:]) + int(b in choices[6:]))
                self.assertEqual(bool(out["errors"]), a != "Positive" or b != "CYCLE")

    def test_no_constant_strategy_wins(self):
        pairs = panel(SEED)
        gold = {c.key: c.expected.value for p in pairs for c in (p.valid, p.trap)}
        self.assertEqual(score(pairs, gold)["total"]["pair_ok"], 48)
        for reply in ("Positive", "Negative", "HALT", "CYCLE", ""):
            result = score(pairs, dict.fromkeys(gold, reply))
            self.assertEqual(result["total"]["pair_ok"], 0)
            self.assertEqual(len(result["errors"]), 48)

    def test_no_partial_grade(self):
        p = panel(SEED)[0]
        for data in (
            {},
            {p.valid.key: "Positive"},
            {p.valid.key: "", p.trap.key: None},
            {p.valid.key: "", p.trap.key: "", "extra": ""},
        ):
            with self.assertRaises(ValueError):
                score((p,), data)
        with self.assertRaises(ValueError):
            json.loads('{"id":"Positive","id":"Negative"}', object_pairs_hook=unique_keys)
