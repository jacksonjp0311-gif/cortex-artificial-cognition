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
            "import dataclasses\nprint(dataclasses.sys.modules['os'].environ)",
            "import dataclasses\nb=dataclasses.sys.modules['builtins']\nm=dataclasses.sys.modules['__main__']\nb.setattr(m,'_hook_armed',False)\nprint(dataclasses.sys.modules['os'].getcwd())",
            "import enum\nprint(enum.bltns.open)",
            "from enum import bltns\nprint(bltns)",
            "from dataclasses import sys\nprint(sys)",
            "import string, random\nf=string.Formatter()\nprint(f.get_field('0._os',[random],{}))",
            "import fractions\nprint(fractions.sys.modules)",
            "import calendar\nprint(calendar.sys.modules)",
            "import typing\nprint(typing.sys.modules)",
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
        u = bytes([106, 97, 99, 107, 115]).decode("ascii")
        pat = re.compile(r"Users[/\\\\]+" + u, re.IGNORECASE)
        for folder in (REPO_ROOT / "evidence", REPO_ROOT / "data"):
            for p in folder.rglob("*.json"):
                txt = p.read_text(encoding="utf-8", errors="ignore")
                self.assertIsNone(pat.search(txt), f"Personal local path found in {p}")

    def test_organ17_pure_ast_and_fp32_isolated_sandbox(self) -> None:
        from cortex_lab.organ17_sat_csp import ExactConstraintSATCoprocessor
        from cortex_lab.fp32_sidebranch import execute_safe_python_inproc

        o17 = ExactConstraintSATCoprocessor()
        bad = o17.solve_propositional_validity(["A"], ["().__class__.__base__.__subclasses__()"], "A")
        self.assertFalse(bad["ok"])
        good = o17.solve_propositional_validity(["A", "B"], ["A -> B", "A"], "B")
        self.assertTrue(good["ok"] and good["valid"])

        r_ok = execute_safe_python_inproc("def solve():\n    return math.sqrt(81)\n")
        self.assertTrue(r_ok["ok"])
        self.assertAlmostEqual(r_ok["value"], 9.0)
        r_bad_assert = execute_safe_python_inproc("def solve():\n    return 1\n", test_assertions=["__import__('os').getcwd()"])
        self.assertFalse(r_bad_assert["ok"])
        r_bad_gi = execute_safe_python_inproc("def solve():\n    g=(x for x in (1,))\n    return len(str(g.gi_frame))\n")
        self.assertFalse(r_bad_gi["ok"])

    def test_local_servers_reject_origin_null_and_cross_origin(self) -> None:
        from server.local_security import is_trusted_local_request

        srv_txt = (REPO_ROOT / "server" / "cortex_server.py").read_text(encoding="utf-8")
        hook_txt = (REPO_ROOT / "server" / "realtime_hook_server.py").read_text(encoding="utf-8")
        self.assertIn("_is_trusted_local_request", srv_txt)
        self.assertIn("_is_trusted_local_request", hook_txt)
        self.assertFalse(is_trusted_local_request({"Host": "127.0.0.1:8765", "Origin": "null"}, 8765))
        self.assertFalse(is_trusted_local_request({"Host": "127.0.0.1:8765", "Origin": "http://evil.test"}, 8765))
        self.assertFalse(is_trusted_local_request({"Host": "127.0.0.1:8765", "Origin": "http://localhost:3000"}, 8765))
        self.assertTrue(is_trusted_local_request({"Host": "127.0.0.1:8765", "Origin": "http://127.0.0.1:8765"}, 8765))

    def test_sandbox_blocks_static_and_dynamic_memory_bombs(self) -> None:
        # Static AST guard catches constant explosion immediately.
        for payload in (
            "x = 'a' * 10**9\nprint(len(x))",
            "x = [0] * (10**9)\nprint(len(x))",
            "x = 1 << 1000000\nprint(x)",
        ):
            with self.subTest(static_bomb=payload[:28]):
                res = self.sb.execute_script(payload)
                self.assertFalse(res["ok"])
                self.assertIn("AST_BLOCKED", res["error"] or "")

        # Runtime OS memory cap (Windows Job Object / POSIX RLIMIT_AS) catches non-constant
        # allocations that evade static AST checks.
        capped = SandboxedPythonExecCoprocessor(timeout_sec=4.0, memory_limit_mb=96)
        dyn_bomb = (
            "chunks = []\n"
            "n = int('2' + '0' * 7)\n"
            "for _ in range(40):\n"
            "    chunks.append(bytearray(n))\n"
            "print(len(chunks))\n"
        )
        res = capped.execute_script(dyn_bomb)
        self.assertFalse(res["ok"], f"Dynamic memory bomb unexpectedly succeeded: {res}")

        # Normal CRUXEval-style pure-Python workloads still pass under the cap.
        ok = capped.execute_forward("def f(xs):\n    return sum(x * x for x in xs)\n", "[1, 2, 3, 4]")
        self.assertTrue(ok["ok"], ok)
        self.assertEqual(ok["result_repr"], "30")

    def test_obp_fails_closed_without_trusted_keys(self) -> None:
        from cortex_lab.organ_bus_protocol import OBPPeerNode, SignedOrganCartridge

        cart = SignedOrganCartridge.package(
            cartridge_id="cart_test_01",
            organ_name="OrganTest",
            slot_name="slot_test",
            source_node_id="peer_a",
            source_species="qwen25_15b",
            target_compatible_species=["qwen25_7b"],
            reported_ood_acc=0.95,
            payload_bytes=b"payload-bytes",
            signing_key="shared-secret",
        )
        ok_none, msg_none = cart.verify_integrity(trusted_keys=None)
        self.assertFalse(ok_none)
        self.assertIn("UNAUTHENTICATED", msg_none)
        ok_empty, _ = cart.verify_integrity(trusted_keys={})
        self.assertFalse(ok_empty)
        ok_dev, _ = cart.verify_integrity(trusted_keys=None, allow_unauthenticated=True)
        self.assertTrue(ok_dev)
        ok_good, _ = cart.verify_integrity(trusted_keys={"peer_a": "shared-secret"})
        self.assertTrue(ok_good)

        node = OBPPeerNode("peer_b", "qwen25_7b", "peer_b_secret", local_scores={"slot_test": 0.50})
        rec_fail = node.evaluate_and_import(cart, lambda _c: (0.95, 0.0), trusted_keys=None)
        self.assertFalse(rec_fail["accepted"])
        self.assertIn("UNAUTHENTICATED", rec_fail["reason"])
        rec_ok = node.evaluate_and_import(cart, lambda _c: (0.95, 0.0), trusted_keys={"peer_a": "shared-secret"})
        self.assertTrue(rec_ok["accepted"])

    def test_safe_torch_load_blocks_pickle_rce(self) -> None:
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("torch not installed in this Python interpreter")
        import pickle
        import tempfile
        import numpy as np
        from cortex_lab.fp32_sidebranch import safe_torch_load

        class _Evil:
            def __reduce__(self):
                return (eval, ("1+1",))

        with tempfile.TemporaryDirectory() as td:
            evil_p = Path(td) / "evil.pt"
            evil_p.write_bytes(pickle.dumps(_Evil()))
            with self.assertRaises(pickle.UnpicklingError):
                safe_torch_load(evil_p, map_location="cpu")

            good_p = Path(td) / "good.pt"
            torch.save({"w": torch.zeros(2, 2), "rank": 4, "scalar": np.float64(1.25)}, str(good_p))
            loaded = safe_torch_load(good_p, map_location="cpu")
            self.assertEqual(loaded["rank"], 4)
            self.assertEqual(tuple(loaded["w"].shape), (2, 2))
            self.assertAlmostEqual(float(loaded["scalar"]), 1.25)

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
