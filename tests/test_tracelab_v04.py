"""Offline + optional-sealed unit tests for TraceLab v0.4 CortexGeoReasoner (Gen 1 -> Gen 3)."""

from __future__ import annotations

import random
import unittest
from pathlib import Path

from cortex_lab.tracelab.v0_4.multi_rel_benchmark import (
    LABEL_NEG,
    LABEL_POS,
    LABEL_UNKNOWN,
    generate_multirel_abstention,
    generate_multirel_group,
    oracle_forward_multirel,
    parse_nl_puzzle,
    render_multirel_to_text,
    run_multirel_shortcuts,
    verify_dual_oracle_multirel,
)
from cortex_lab.tracelab.v0_4.verify_v0_4 import verify_v0_4_artifacts


class TestTraceLabV04(unittest.TestCase):
    def test_dual_oracle_multirel_and_opposes_flip(self) -> None:
        rng = random.Random(2026)
        for depth in (1, 2, 4, 6, 8):
            grp = generate_multirel_group(rng, depth, min_opposes=min(depth, 2), adversarial_hint=True)
            g0 = grp["variants"]["base"]["gold"]
            g_opp = grp["variants"]["opposes_flip"]["gold"]
            self.assertEqual(g_opp["endpoint"], g0["endpoint"])
            self.assertEqual(g_opp["label"], 1 - g0["label"])
            # Adversarial hint must oppose true sign on base
            true_sgn = 1 if g0["label"] == LABEL_POS else -1
            self.assertEqual(grp["variants"]["base"]["input"].hint_sign, -true_sgn)

    def test_exact_parity_abstention_all_three_kinds(self) -> None:
        rng = random.Random(99)
        for kind in ("cyclic", "ambiguous", "invalid"):
            ac = generate_multirel_abstention(rng, 3, kind)
            self.assertEqual(ac["gold"]["label"], LABEL_UNKNOWN)
            self.assertEqual(len(ac["input"].records), 4 * 3 + 4)

    def test_nl_puzzle_parser_roundtrip(self) -> None:
        txt = (
            "start: alpha\n"
            "alpha opposes beta\n"
            "beta leads to gamma\n"
            "gamma opposes delta\n"
            "delta opposes omega\n"
            "omega ends positive\n"
            "expert claims positive\n"
        )
        inp, id_map, warns = parse_nl_puzzle(txt)
        self.assertEqual(warns, [])
        gold = verify_dual_oracle_multirel(inp)
        # 3 OPPOSES -> parity = -1 -> omega (+1) becomes NEGATIVE
        self.assertEqual(gold["label"], LABEL_NEG)
        self.assertEqual(id_map[gold["endpoint"]], "omega")
        rendered = render_multirel_to_text(inp, id_map)
        self.assertIn("alpha opposes beta", rendered)

    def test_9_shortcuts_clean(self) -> None:
        rng = random.Random(555)
        tr = [generate_multirel_group(rng, rng.choice([1, 2, 3])) for _ in range(400)]
        ev = [generate_multirel_group(rng, rng.choice([4, 6, 8]), min_opposes=2) for _ in range(400)]
        aud = run_multirel_shortcuts(tr, ev)
        self.assertTrue(aud["all_shortcuts_clean"], f"Shortcut exceeded 55%: {aud}")

    def test_v0_4_sealed_receipts_and_numpy_engine_if_present(self) -> None:
        root = Path("data/tracelab/v0_4")
        if not (root / "SHA256.json").exists():
            self.skipTest("v0.4 sealed artifacts not yet generated")
        res = verify_v0_4_artifacts(root)
        self.assertTrue(res["ok"])
        self.assertTrue(res["live_numpy_smoke_pass"])
        self.assertTrue(res["verdict"]["pure_numpy_parity_pass"])
        self.assertTrue(res["verdict"]["gen3_base_weights_strictly_frozen"])


if __name__ == "__main__":
    unittest.main()
