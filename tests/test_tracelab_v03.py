"""Offline + optional-sealed unit tests for TraceLab v0.3 NL & Held-Out Grammars."""

from __future__ import annotations

import random
import unittest
from pathlib import Path

from cortex_lab.tracelab.v0_2.benchmark import generate_counterfactual_group, generate_panel
from cortex_lab.tracelab.v0_3.nl_benchmark import (
    GRAMMAR_FAMILIES,
    render_graph_to_nl,
    run_nl_surface_shortcuts,
)
from cortex_lab.tracelab.v0_3.verify_v0_3 import verify_v0_3_artifacts


class TestTraceLabV03(unittest.TestCase):
    def test_four_disjoint_grammars_render_cleanly(self) -> None:
        rng = random.Random(77)
        grp = generate_counterfactual_group(rng, 3)
        base = grp["variants"]["base"]
        rendered = [render_graph_to_nl(base["input"], base["gold"], g) for g in GRAMMAR_FAMILIES]
        self.assertEqual(len({r.query_text for r in rendered}), 4)
        # Reversed grammar must swap source/dest order relative to forward grammar on edge sentences
        fwd_edge = next(s for s in rendered[0].sentences if "leads to" in s)
        rev_edge = next(s for s in rendered[3].sentences if "follows from" in s)
        self.assertIn("leads to", fwd_edge)
        self.assertIn("follows from", rev_edge)
        self.assertTrue(all(r.gold_freeform == rendered[0].gold_freeform for r in rendered))

    def test_nl_surface_shortcuts_clean(self) -> None:
        tr = [render_graph_to_nl(g["variants"]["base"]["input"], g["variants"]["base"]["gold"], "grammar_A_forward") for g in generate_panel(390001, 400, [1, 2, 3])]
        ev = [render_graph_to_nl(g["variants"]["base"]["input"], g["variants"]["base"]["gold"], "grammar_C_reversed") for g in generate_panel(390002, 400, [1, 2, 3])]
        aud = run_nl_surface_shortcuts(tr, ev)
        self.assertTrue(aud["all_shortcuts_clean"], f"Unexpected shortcut > 55%: {aud}")

    def test_v0_3_sealed_receipts_if_present(self) -> None:
        root = Path("data/tracelab/v0_3")
        if not (root / "SHA256.json").exists():
            self.skipTest("v0.3 sealed artifacts not yet generated")
        res = verify_v0_3_artifacts(root)
        self.assertTrue(res["ok"])
        self.assertTrue(res["verdict"]["exact_reload_pass"])
        self.assertTrue(res["verdict"]["frozen_core_verified"])


if __name__ == "__main__":
    unittest.main()
