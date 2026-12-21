"""Adversarial security hardening tests for CORTEX: AST sandbox escape defense, PII path scrub & ledger integrity."""
from __future__ import annotations

import hashlib
import json
import re
import unittest
from pathlib import Path

from cortex_lab.ncpu_coprocessor import SandboxedPythonExecCoprocessor

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestCortexSecurityHardening(unittest.TestCase):
    def setUp(self) -> None:
        self.sb = SandboxedPythonExecCoprocessor(timeout_sec=2.0)

    def test_sandbox_blocks_all_known_python_escape_vectors(self) -> None:
        exploits = [
            "import nt\nprint(nt.listdir('.'))",
            "import posix\nprint(posix.listdir('.'))",
            "import io\nprint(io.open('README.md').read())",
            "import codecs\nprint(codecs.open('README.md').read())",
            "import operator\nprint(operator.attrgetter('__class__')(()))",
            "import inspect\nprint(inspect.currentframe())",
            "import gc\nprint(gc.get_objects())",
            "f = open\nprint(f('README.md').read())",
            "imp = __import__\nprint(imp('os').listdir('.'))",
            "print([open][0]('README.md').read())",
            "g = (x for x in ())\nprint(g.gi_frame.f_builtins['__import__']('os'))",
            "print('{0.__class__.__base__}'.format(()))",
            "print('{a.__class__}'.format_map({'a': ()}))",
            "print(9 ** 999999)",
            "from math import *",
        ]
        for payload in exploits:
            with self.subTest(payload=payload[:48]):
                res = self.sb.execute_script(payload)
                self.assertFalse(res["ok"], f"Exploit unexpectedly succeeded: {payload}")

    def test_sandbox_blocks_argument_and_expected_src_injection(self) -> None:
        code = "def f(x):\n    return x\n"
        r1 = self.sb.execute_forward(code, "__import__('os').listdir('.')")
        self.assertFalse(r1["ok"])
        r2 = self.sb.verify_inverse(code, "1", "open('README.md').read()")
        self.assertFalse(r2["ok"])

    def test_sandbox_allows_safe_pure_math_organs(self) -> None:
        res = self.sb.execute_script("import math\nfrom fractions import Fraction\nprint(Fraction(1, 3) + Fraction(1, 6), math.gcd(84, 36))")
        self.assertTrue(res["ok"])
        self.assertEqual(res["stdout"], "1/2 12")

    def test_zero_personal_windows_paths_in_evidence_and_data(self) -> None:
        pat = re.compile(r"Users[/\\\\]+jacks", re.IGNORECASE)
        for folder in (REPO_ROOT / "evidence", REPO_ROOT / "data"):
            for p in folder.rglob("*.json"):
                txt = p.read_text(encoding="utf-8", errors="ignore")
                self.assertIsNone(pat.search(txt), f"Personal local path found in {p}")

    def test_evidence_ledger_sha256_chain_intact_after_redaction(self) -> None:
        led = json.loads((REPO_ROOT / "evidence" / "evidence_ledger.json").read_text(encoding="utf-8"))
        prev = "0" * 64
        for e in led["entries"]:
            self.assertEqual(e["prev_hash"], prev)
            body = {k: v for k, v in e.items() if k != "entry_hash"}
            comp = hashlib.sha256(json.dumps(body, sort_keys=True).encode("utf-8")).hexdigest()
            self.assertEqual(e["entry_hash"], comp)
            prev = e["entry_hash"]
        self.assertEqual(led["chain_head_sha256"], prev)


if __name__ == "__main__":
    unittest.main()
