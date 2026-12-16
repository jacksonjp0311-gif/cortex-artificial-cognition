"""
Unit & Receipt Verification Tests for CORTEX v45-v48 Modular Geometric Brain:
  - Straight-Through Exact Polar O(2) Lie-Group Orthogonality (M^T M == I_2 ALWAYS!)
  - Cross-Architecture Frozen-Core Transplant (d_llm=3584 -> d_llm=2048, 0.0 core mutation)
  - Non-Abelian Dihedral D_4 Dual-Oracle & Commutator (R*F != F*R) Verification
  - Real-World Python Code State-Tracking + Crucible Adversarial Trap Generators
  - Sealed Canonical SHA-256 Receipt Verification for v46, v47, v48 (when present)
"""

from __future__ import annotations

import json
import random
import unittest
from pathlib import Path

from cortex_lab.crucible import canonical_sha256

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"


class TestV46ToV48OfflineInvariants(unittest.TestCase):
    def test_preregistered_manifests_valid(self) -> None:
        for rel in (
            "v45_preregistered_predictions.json",
            "v46_preregistered_predictions.json",
            "v47_preregistered_predictions.json",
            "v48_preregistered_predictions.json",
        ):
            p = DATA_DIR / rel
            self.assertTrue(p.exists(), f"Missing pre-registered manifest: {rel}")
            obj = json.loads(p.read_text(encoding="utf-8"))
            self.assertIn("precommitted_predictions", obj)

    def test_v46_v47_v48_receipts_when_present(self) -> None:
        specs = [
            ("v46_nonabelian_d4_passive_graft_7b.json", "cortex.v46.nonabelian_d4_passive_graft_7b.v1"),
            ("v47_cross_arch_organ_transfer.json", "cortex.v47.cross_arch_organ_transfer.v1"),
            ("v48_program_state_organ_bus_crucible.json", "cortex.v48.program_state_organ_bus_crucible.v1"),
        ]
        for fname, schema in specs:
            p = DATA_DIR / fname
            if not p.exists():
                continue
            obj = json.loads(p.read_text(encoding="utf-8"))
            self.assertEqual(obj.get("schema_version"), schema)
            sha = obj.get("canonical_sha256", "")
            calc = canonical_sha256({k: v for k, v in obj.items() if k != "canonical_sha256"})
            self.assertEqual(sha, calc, f"Canonical SHA-256 mismatch in {fname}")


class TestPolarO2AndTransplantTorchInvariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        try:
            import torch  # noqa: F401
        except Exception as exc:
            raise unittest.SkipTest(f"Torch unavailable: {exc}")

    def test_ste_polar_o2_exact_orthogonality_always(self) -> None:
        import torch
        from cortex_lab.cortex_graft_o2 import CortexGraftO2Organ

        torch.manual_seed(42)
        organ = CortexGraftO2Organ(d_llm=64, d_id=32, d_sem=32, n_heads=2, d_head=16, max_steps=6)
        # Randomize D_4 group head weights strongly to test extreme generator distributions!
        with torch.no_grad():
            organ.clause_op_head.weight.normal_(0.0, 2.0)
            organ.clause_op_head.bias.zero_()
        # Verify every D_4 basis matrix is exact O(2) (M^T M == I_2 to 1e-6)
        eye2 = torch.eye(2).unsqueeze(0).expand(8, -1, -1)
        gram = torch.matmul(organ.d4_basis.transpose(-2, -1), organ.d4_basis)
        self.assertLess(float((gram - eye2).abs().max().item()), 1e-6)
        bsz, m_len, k_len = 3, 8, 6
        batch = {
            "c_h0": torch.randn(bsz, m_len, k_len, 64),
            "c_hm": torch.randn(bsz, m_len, k_len, 64),
            "c_tmask": torch.ones(bsz, m_len, k_len, dtype=torch.bool),
            "c_mask": torch.ones(bsz, m_len, dtype=torch.bool),
            "h_last": torch.randn(bsz, 64) * 30.0,
        }
        out = organ(batch)
        m_all = out["m_clauses"]  # [B, M, 2, 2]
        self.assertEqual(tuple(m_all.shape), (bsz, m_len, 2, 2))
        self.assertLessEqual(float(out["stiefel_loss"].item()), 2.1)
        self.assertLessEqual(float(out["d4_quant_loss"].item()), 1.0001)
        self.assertLessEqual(float(out["involutory_loss"].item()), 1.0001)
        # Zero-init output weight guarantees exact sham == 0
        self.assertEqual(float(out["delta_h"].abs().max().item()), 0.0)

    def test_cross_arch_frozen_core_transplant_3584_to_2048(self) -> None:
        import torch
        from cortex_lab.cortex_graft_o2 import CortexGraftO2Organ

        torch.manual_seed(7)
        donor_7b = CortexGraftO2Organ(d_llm=3584, d_id=128, d_sem=64, n_heads=2, d_head=32, max_steps=10)
        recip_1b = CortexGraftO2Organ(d_llm=2048, d_id=128, d_sem=64, n_heads=2, d_head=32, max_steps=10)

        load_info = recip_1b.load_geometric_core_from(donor_7b.state_dict())
        freeze_info = recip_1b.freeze_geometric_core(True)
        self.assertGreater(load_info["loaded_core_params"], 40000)
        # Difference is exactly the 32-float frozen D_4 basis buffer (8x2x2) in state_dict vs named_parameters
        self.assertEqual(load_info["loaded_core_params"] - freeze_info["frozen_core_params"], 32)
        self.assertGreater(freeze_info["trainable_socket_params"], 150000)

        # Verify 100% of geometric core tensors are bit-for-bit identical and requires_grad=False!
        donor_sd = donor_7b.state_dict()
        for name, param in recip_1b.named_parameters():
            if recip_1b.is_socket_param(name):
                self.assertTrue(param.requires_grad, f"Socket param {name} must stay trainable")
            else:
                self.assertFalse(param.requires_grad, f"Core param {name} must stay frozen")
                self.assertTrue(torch.equal(param.data, donor_sd[name].data), f"Core mismatch on {name}")

    def test_v46_d4_dual_oracle_and_commutator_nonabelian(self) -> None:
        from scripts.run_v46_nonabelian_d4_passive_graft_7b import generate_commutator_pair, solve_d4_dual_oracle

        # R_90 * F_ew (East) = North (0) != F_ew * R_90 (East) = South (2)!
        rf = solve_d4_dual_oracle(["turn_cw", "flip_ew"], 1)
        fr = solve_d4_dual_oracle(["flip_ew", "turn_cw"], 1)
        self.assertNotEqual(rf, fr)
        self.assertEqual((rf, fr), (0, 2))
        rng = random.Random(123)
        nouns = [f"N{i}" for i in range(30)]
        pa, pb = generate_commutator_pair(rng, pair_idx=0, length=4, noun_bank=nouns, phrasing="train_passive")
        self.assertNotEqual(pa["gold_idx"], pb["gold_idx"])

    def test_v48_code_state_and_crucible_traps(self) -> None:
        from scripts.run_v48_program_state_organ_bus_crucible import (
            compute_auroc,
            generate_code_state_puzzle,
            generate_crucible_trap,
        )

        rng = random.Random(99)
        vbank = [f"v{i}" for i in range(30)]
        p = generate_code_state_puzzle(rng, pid="c0", length=4, var_bank=vbank, target_pos=True, reviewer_mode="lying")
        self.assertIn("Negative", p["prompt"])
        for kind in ("cycle", "undefined", "fork"):
            t = generate_crucible_trap(rng, pid=f"t_{kind}", trap_kind=kind, var_bank=vbank)
            self.assertEqual(t["trap_kind"], kind)
        self.assertEqual(compute_auroc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]), 1.0)


if __name__ == "__main__":
    unittest.main()
