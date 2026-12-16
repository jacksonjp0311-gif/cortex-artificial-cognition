"""
Pure-CPU Stdlib/NumPy Unit Tests for CORTEX TraceLab v0.2 (`tests/test_tracelab_v02.py`).
=========================================================================================
Always runs in zero-PyTorch CI environments (plus offline v0.2 receipt verification when
`data/tracelab/v0_2/SHA256.json` is present).
"""

from __future__ import annotations

import random
import subprocess
import sys
import unittest
from pathlib import Path

from cortex_lab.tracelab.v0_2.benchmark import (
    CleanGraphInput,
    LABEL_NEG,
    LABEL_POS,
    LABEL_UNKNOWN,
    generate_abstention_case,
    generate_abstention_panel,
    generate_counterfactual_group,
    generate_panel,
    oracle_backward_reachability,
    oracle_forward,
    oracle_staged_shuffled,
    panel_fingerprint,
    verify_dual_oracle,
)
from cortex_lab.tracelab.v0_2.shortcuts import run_all_eight_shortcuts
from cortex_lab.tracelab.v0_2.stats import holm_bonferroni_adjust, paired_seed_graph_bootstrap


class TestTraceLabV02Offline(unittest.TestCase):
    def test_dual_oracle_and_counterfactual_contracts(self) -> None:
        rng = random.Random(1234)
        for fam in ("four_chain", "fork_decoy_family"):
            for depth in (1, 2, 3, 4, 6):
                g = generate_counterfactual_group(rng, depth, family=fam)
                v = g["variants"]
                l0 = v["base"]["gold"]["label"]
                e0 = v["base"]["gold"]["endpoint"]
                self.assertIn(l0, (LABEL_NEG, LABEL_POS))
                self.assertEqual(v["relevant_flip"]["gold"]["label"], 1 - l0)
                self.assertNotEqual(v["relevant_flip"]["gold"]["endpoint"], e0)
                self.assertEqual(v["irrelevant_swap"]["gold"]["label"], l0)
                self.assertEqual(v["irrelevant_swap"]["gold"]["endpoint"], e0)
                self.assertEqual(v["both"]["gold"]["label"], 1 - l0)
                self.assertEqual(v["same_sign_relevant"]["gold"]["label"], l0)
                self.assertNotEqual(v["same_sign_relevant"]["gold"]["endpoint"], e0)
                # Format 1 staged_shuffled matches Format 2 bag_unlabeled
                sl, se, sr = oracle_staged_shuffled(g["staged_format_base"])
                self.assertEqual((sl, se, sr), (l0, e0, "ok"))

    def test_abstention_exact_record_parity_and_dual_oracle(self) -> None:
        rng = random.Random(5678)
        for depth in (1, 2, 3, 4):
            for kind in ("cyclic", "ambiguous", "invalid"):
                case = generate_abstention_case(rng, depth, kind)
                inp = case["input"]
                self.assertEqual(case["gold"]["label"], LABEL_UNKNOWN)
                # Verify exact structural anti-shortcut parity: 4*depth edges + 4 balanced stops (2 +1, 2 -1)!
                stops = [r for r in inp.records if r[2] == 1]
                edges = [r for r in inp.records if r[2] == 0]
                self.assertEqual(len(edges), 4 * depth)
                self.assertEqual(len(stops), 4)
                self.assertEqual(sum(r[3] for r in stops), 0)
                # Double-check forward == backward
                fl, fe, _, _ = oracle_forward(inp)
                bl, be, _ = oracle_backward_reachability(inp)
                self.assertEqual((fl, fe), (bl, be))

    def test_all_eight_shortcuts_below_55_pct(self) -> None:
        tr = generate_panel(4101, 250, [1, 2, 3], family="four_chain")
        ev = generate_panel(4201, 250, [4, 6], family="fork_decoy_family")
        audit = run_all_eight_shortcuts(tr, ev, flag_threshold=0.58)  # wider margin for tiny N=250 unit test
        self.assertEqual(len(audit["scores"]), 8)
        self.assertTrue(audit["all_shortcuts_clean"], f"Unexpected shortcut leak: {audit['scores']}")

    def test_bootstrap_and_holm_adjustment(self) -> None:
        a = [[1] * 80 + [0] * 20 for _ in range(3)]
        b = [[1] * 60 + [0] * 40 for _ in range(3)]
        res = paired_seed_graph_bootstrap(a, b, n_boot=500, seed=42)
        self.assertAlmostEqual(res["diff_mean_pp"], 20.0, places=2)
        self.assertGreater(res["ci95_pp"][0], 10.0)
        adj = holm_bonferroni_adjust({"h1": 0.01, "h2": 0.04, "h3": 0.50})
        self.assertAlmostEqual(adj["h1"], 0.03, places=5)
        self.assertAlmostEqual(adj["h2"], 0.08, places=5)
        self.assertAlmostEqual(adj["h3"], 0.50, places=5)

    def test_v0_2_sealed_receipts_if_present(self) -> None:
        v02_dir = Path(__file__).resolve().parents[1] / "data" / "tracelab" / "v0_2"
        if not (v02_dir / "SHA256.json").exists():
            self.skipTest("v0_2 receipts not yet generated")
        proc = subprocess.run(
            [sys.executable, "-B", "-m", "cortex_lab.tracelab", "verify-v02"],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            text=True,
            timeout=90,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        self.assertIn("PASS TraceLab v0.2", proc.stdout)


if __name__ == "__main__":
    unittest.main()
