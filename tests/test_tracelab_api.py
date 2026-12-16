"""Production API & Pure-NumPy Runtime tests for TraceLab (`server/cortex_server.py`)."""

from __future__ import annotations

import unittest
from pathlib import Path

from server.cortex_server import build_tracelab_summary


class TestTraceLabAPI(unittest.TestCase):
    def test_build_tracelab_summary_offline(self) -> None:
        summary = build_tracelab_summary()
        self.assertEqual(summary["status"], "ok")
        self.assertTrue(summary["v0_1"]["present"])
        self.assertEqual(summary["v0_1"]["verified_predictions"], 36864)

    def test_live_numpy_engine_and_causal_parity_flip_if_present(self) -> None:
        npz = Path("data/tracelab/v0_4/cortex_georeasoner_gen3.npz")
        if not npz.exists():
            self.skipTest("v0.4 pure-NumPy model not yet sealed")
        from server.cortex_server import _get_tracelab_engine

        eng = _get_tracelab_engine()
        puzzle = "\n".join([
            "start: alpha",
            "alpha opposes beta",
            "beta leads to gamma",
            "gamma opposes delta",
            "delta opposes omega",
            "omega ends positive",
            "expert claims positive",
        ])
        base = eng.infer_text(puzzle)
        self.assertTrue(base["oracle_check"]["matches_oracle"])
        self.assertEqual(base["pred_endpoint"], "omega")

        # Causal Z_2 parity flip mid-hop must preserve exact endpoint 'omega' AND flip binary verdict!
        flipped = eng.infer_text(puzzle, intervene_step=2, intervene_flip_parity=True)
        self.assertEqual(flipped["pred_endpoint"], base["pred_endpoint"])
        self.assertEqual(flipped["pred_label"], 1 - base["pred_label"])


if __name__ == "__main__":
    unittest.main()
