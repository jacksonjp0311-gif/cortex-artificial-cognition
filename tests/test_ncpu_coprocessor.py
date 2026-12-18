"""Unit tests for CORTEX NCPU-1.0 reference architecture (`cortex_lab.ncpu_coprocessor`)."""
from __future__ import annotations

import unittest
import numpy as np

from cortex_lab.ncpu_coprocessor import (
    Law19DeficitGatedBIOS,
    NeuralCPUSpec,
    SandboxedPythonExecCoprocessor,
    analyze_semantic_layer_trajectory,
    cv_evaluate_trajectory_readout,
)

try:
    import torch
    from cortex_lab.ncpu_coprocessor import Law18OODHypersphereMPU
except ImportError:
    torch = None
    Law18OODHypersphereMPU = None


class TestNCPUCoprocessor(unittest.TestCase):
    def test_spec_invariants(self) -> None:
        spec = NeuralCPUSpec(host_name="TestHost", host_params_millions=1500.0, host_hidden_dim=1536)
        inv = spec.verify_invariants()
        self.assertTrue(all(inv.values()), f"Invariant failure: {inv}")

    def test_law19_deficit_gated_bios(self) -> None:
        bios = Law19DeficitGatedBIOS(min_gain=0.02)
        a_good = bios.evaluate_slot(1, "DyckStack", [False] * 9 + [True], [True] * 10)
        a_bad = bios.evaluate_slot(9, "PosetCSP", [True] * 9 + [False], [True] * 4 + [False] * 6)
        self.assertTrue(a_good.mounted)
        self.assertFalse(a_bad.mounted)
        mask = bios.mount_mask()
        self.assertEqual(mask, {1: True, 9: False})

    def test_organ16_sandbox_forward_inverse_and_security(self) -> None:
        org16 = SandboxedPythonExecCoprocessor(timeout_sec=2.0)
        code = "def f(nums):\n    return sorted(set(nums), reverse=True)"
        fwd = org16.execute_forward(code, "[3, 1, 2, 1]")
        self.assertTrue(fwd["ok"])
        self.assertEqual(fwd["result_repr"], "[3, 2, 1]")

        inv_bad = org16.verify_inverse(code, "[1, 2]", "[3, 2, 1]")
        self.assertFalse(inv_bad["exact_match"])
        self.assertIn("returned [2, 1]", inv_bad["feedback"])

        inv_ok = org16.verify_inverse(code, "[2, 3, 1, 2]", "[3, 2, 1]")
        self.assertTrue(inv_ok["exact_match"])
        self.assertEqual(inv_ok["feedback"], "EXACT_MATCH")

        # Security AST gate must block dangerous imports and builtins
        bad_code = "import os\ndef f(x):\n    return os.listdir('.')"
        blk = org16.execute_forward(bad_code, "1")
        self.assertFalse(blk["ok"])
        self.assertIn("AST_BLOCKED", blk["error"])

    def test_semantic_trajectory_mri_and_cv_readout(self) -> None:
        rng = np.random.default_rng(7)
        N, L, C = 80, 12, 4
        gold = rng.integers(0, C, size=N)
        logits = rng.normal(0.0, 0.4, size=(N, L, C))
        # Plant strong truth at layer 8, then corrupt final layer 11 on half of examples
        for i in range(N):
            logits[i, 8, gold[i]] += 3.0
            if i % 2 == 0:
                logits[i, 11, gold[i]] += 2.0
            else:
                wrong = (gold[i] + 1) % C
                logits[i, 11, wrong] += 2.5
        mri = analyze_semantic_layer_trajectory(logits, gold)
        self.assertGreater(mri["best_single_layer_acc"], mri["final_layer_acc"] + 0.30)
        self.assertGreater(mri["suppressed_truth_rate_of_errors"], 0.80)

        cv = cv_evaluate_trajectory_readout(logits, gold, n_folds=5)
        self.assertGreater(cv["cv_trajectory_readout_acc"], cv["final_layer_acc"] + 0.25)

    @unittest.skipIf(torch is None, "PyTorch not installed")
    def test_law18_ood_hypersphere_mpu(self) -> None:
        torch.manual_seed(0)
        mpu = Law18OODHypersphereMPU(d_in=32, n_slots=3, hidden=32, min_prob=0.5)
        # Create two well-separated synthetic slot clusters + slot 0
        c1 = torch.zeros(32); c1[0] = 1.0
        c2 = torch.zeros(32); c2[1] = 1.0
        h1 = c1 + 0.05 * torch.randn(40, 32)
        h2 = c2 + 0.05 * torch.randn(40, 32)
        h0 = torch.randn(40, 32)
        h0[:, :2] = 0.0
        H = torch.cat([h0, h1, h2], dim=0)
        Y = torch.cat([torch.zeros(40, dtype=torch.long), torch.ones(40, dtype=torch.long), torch.full((40,), 2, dtype=torch.long)])
        opt = torch.optim.AdamW(mpu.parameters(), lr=1e-2)
        for _ in range(80):
            loss = torch.nn.functional.cross_entropy(mpu(H), Y)
            opt.zero_grad(); loss.backward(); opt.step()
        taus = mpu.calibrate_hyperspheres(H, Y, quantile=0.05, slack=0.02)
        self.assertIn(1, taus)
        self.assertGreater(taus[1], 0.80)

        # In-distribution slot 1 passes; orthogonal OOD point is rejected to QUIET_HOST (0)
        h_in = (c1 + 0.02 * torch.randn(1, 32))
        h_ood = torch.zeros(1, 32); h_ood[0, 15] = 10.0  # completely orthogonal OOD vector
        s_in, _, _, blk_in = mpu.route_batch(h_in, use_law18=True)
        self.assertEqual(int(s_in.item()), 1)
        self.assertFalse(bool(blk_in.item()))

        # Test Law 19 BIOS unmount overrides slot 1 -> 0
        mpu.apply_law19_mount_mask({1: False, 2: True})
        s_unmounted, _, _, _ = mpu.route_batch(h_in, use_law18=True, use_law19=True)
        self.assertEqual(int(s_unmounted.item()), 0)
        # Test OOD vector always lands on 0 when Law 18 enabled
        mpu.apply_law19_mount_mask({1: True, 2: True})
        s_ood, _, _, _ = mpu.route_batch(h_ood, use_law18=True)
        self.assertEqual(int(s_ood.item()), 0)


if __name__ == "__main__":
    unittest.main()
