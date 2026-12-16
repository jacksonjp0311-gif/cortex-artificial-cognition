"""Unit tests for CORTEX Residual-Stream Organ Bus (stdlib + optional Torch)."""

from __future__ import annotations

import unittest
from pathlib import Path

from cortex_lab.organ_bus import CortexOrganBus, OrganSlot, build_default_cortex_organ_bus

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestCortexOrganBus(unittest.TestCase):
    def test_default_organ_bus_manifest_and_toggles(self) -> None:
        bus = build_default_cortex_organ_bus(REPO_ROOT)
        s = bus.summary()
        self.assertEqual(s["schema_version"], "cortex.organ_bus.v1")
        self.assertEqual(s["base_weights_frozen_pct"], 100.0)
        self.assertEqual(s["n_registered"], 3)
        self.assertEqual(s["n_active"], 3)
        self.assertGreater(s["total_active_mib"], 0.0)

        # Toggle an organ off and back on
        self.assertTrue(bus.set_enabled("v44b_compliance_shield", False))
        self.assertEqual(bus.summary()["n_active"], 2)
        self.assertTrue(bus.set_enabled("v44b_compliance_shield", True))
        self.assertEqual(bus.summary()["n_active"], 3)
        self.assertFalse(bus.set_enabled("nonexistent_organ", False))

    def test_torch_rms_scale_invariance_and_sham_bus(self) -> None:
        try:
            import torch
        except Exception as exc:
            self.skipTest(f"Torch unavailable: {exc}")

        from cortex_lab.cortex_graft_o2 import CortexGraftO2Organ, collate_graft_batch, pack_clause_tensors

        bus = CortexOrganBus(ref_h_norm=300.0)
        organ = CortexGraftO2Organ(d_llm=64, d_id=32, d_sem=32, n_heads=2, d_head=16, max_steps=4)
        with torch.no_grad():
            organ.inject_out.weight.fill_(0.05)
        organ.eval()
        bus.register(
            OrganSlot(
                organ_id="o2", kind="o2_algebra", display_name="Test O2",
                tap_layers=[0, 18], inject_layer=27, footprint_mib=0.1, enabled=True,
            ),
            module=organ,
        )

        h0 = torch.randn(6, 64)
        hm = torch.randn(6, 64)
        packed = pack_clause_tensors(h0, hm, [(0, 3), (3, 6)], max_tok=6)
        # Test RMS scale invariance: doubling ||h_last|| from 300 -> 600 must double ||delta_h||!
        h1 = torch.randn(64)
        h1 = h1 * (300.0 / h1.norm())
        h2 = h1 * 2.0

        packed1 = dict(packed, h_last=h1)
        packed2 = dict(packed, h_last=h2)
        b1 = collate_graft_batch([packed1], "cpu")
        b2 = collate_graft_batch([packed2], "cpu")
        o1 = bus.compose_residual_deltas(b1["h_last"], b1)
        o2 = bus.compose_residual_deltas(b2["h_last"], b2)
        ratio = float(o2["delta_h"].norm().item() / max(o1["delta_h"].norm().item(), 1e-12))
        self.assertAlmostEqual(ratio, 2.0, places=4)

        # Global sham toggle must yield exact 0.0 delta
        bus.global_enable = False
        o_sham = bus.compose_residual_deltas(b1["h_last"], b1)
        self.assertEqual(float(o_sham["delta_h"].abs().max().item()), 0.0)


if __name__ == "__main__":
    unittest.main()
