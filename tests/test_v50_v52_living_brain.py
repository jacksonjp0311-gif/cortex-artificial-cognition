"""Unit tests for CORTEX v50-v52: Living Modular Brain, Live Generation Bus, Aff(1, R) Organ & X-Ray v6.0."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from cortex_lab.crucible import canonical_sha256
from cortex_lab.xray_v6 import decode_safetensors_tensor, exact_factored_svd_metrics

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestXRayV6PureNumpy(unittest.TestCase):
    def test_exact_qr_svd_matches_dense_svd(self) -> None:
        rng = np.random.default_rng(42)
        b_mat = rng.standard_normal((192, 12))
        a_mat = rng.standard_normal((12, 256))
        scale = 1.75
        sv_dense = np.linalg.svd(scale * (b_mat @ a_mat), compute_uv=False)
        res = exact_factored_svd_metrics(b_mat, a_mat, scale=scale)
        self.assertLess(float(np.max(np.abs(sv_dense[:8] - np.array(res["top_singular_values"])))), 1e-5)
        self.assertAlmostEqual(res["frobenius_norm"], float(np.linalg.norm(scale * (b_mat @ a_mat), "fro")), places=4)
        self.assertGreater(res["effective_shannon_rank"], 1.0)
        self.assertLessEqual(res["effective_shannon_rank"], 12.01)

    def test_rank1_adapter_detects_collapse(self) -> None:
        u = np.arange(1, 65, dtype=np.float64).reshape(64, 1)
        v = np.arange(1, 49, dtype=np.float64).reshape(1, 48)
        b_mat = np.zeros((64, 8), dtype=np.float64)
        a_mat = np.zeros((8, 48), dtype=np.float64)
        b_mat[:, 0:1] = u
        a_mat[0:1, :] = v
        res = exact_factored_svd_metrics(b_mat, a_mat, scale=1.0)
        self.assertAlmostEqual(res["top1_energy_share"], 1.0, places=5)
        self.assertAlmostEqual(res["effective_shannon_rank"], 1.0, places=3)

    def test_decode_bf16_and_f32_safetensors(self) -> None:
        arr = np.array([[1.5, -2.25], [0.0, 3.0]], dtype="<f4")
        dec32 = decode_safetensors_tensor(arr.tobytes(), "F32", [2, 2])
        self.assertTrue(np.allclose(dec32, arr))
        u32 = arr.view("<u4")
        bf16_raw = (u32 >> 16).astype("<u2").tobytes()
        dec_bf = decode_safetensors_tensor(bf16_raw, "BF16", [2, 2])
        self.assertTrue(np.allclose(dec_bf, arr, atol=1e-2))

    def test_v52c_receipt_sha256_integrity(self) -> None:
        p = REPO_ROOT / "data" / "v52_trackC_xray_v6_peft_forensics.json"
        if not p.exists():
            self.skipTest("v52C receipt not yet generated")
        doc = json.loads(p.read_text(encoding="utf-8"))
        sha = doc.get("sha256")
        body = {k: v for k, v in doc.items() if k != "sha256"}
        self.assertEqual(sha, canonical_sha256(body))
        self.assertEqual(doc["verdict"], "STRONG_PASS")


@unittest.skipUnless(HAS_TORCH, "PyTorch required")
class TestLivingBrainOrgansTorch(unittest.TestCase):
    def test_neq_comparison_not_clause_delimiter(self) -> None:
        from cortex_lab.cortex_graft_o2 import build_punctuation_delim_ids

        class _FakeTok:
            def get_vocab(self):
                return {".": 0, "\n": 1, "!": 2, " !=": 3, "!=": 4, "!==": 5, "?": 6, "alpha": 7}

            def decode(self, ids):
                inv = {0: ".", 1: "\n", 2: "!", 3: " !=", 4: "!=", 5: "!==", 6: "?", 7: "alpha"}
                return inv[ids[0]]

        delims = build_punctuation_delim_ids(_FakeTok())
        self.assertIn(0, delims)
        self.assertIn(1, delims)
        self.assertIn(2, delims)
        self.assertIn(6, delims)
        self.assertNotIn(3, delims)
        self.assertNotIn(4, delims)
        self.assertNotIn(5, delims)

    def test_z8_organ_exact_orthogonality_and_forward(self) -> None:
        from cortex_lab.cortex_organ_zm import CortexGraftZmOrgan, build_zm_rotation_basis

        basis = build_zm_rotation_basis(8)
        self.assertEqual(tuple(basis.shape), (8, 2, 2))
        eye = torch.eye(2).unsqueeze(0).expand(8, -1, -1)
        orth_err = (basis.transpose(-1, -2) @ basis - eye).abs().max().item()
        self.assertLess(orth_err, 1e-6)
        # R(2*pi/8)^8 == I_2
        g = torch.eye(2)
        for _ in range(8):
            g = g @ basis[1]
        self.assertLess((g - torch.eye(2)).abs().max().item(), 1e-5)

        org = CortexGraftZmOrgan(d_llm=64, modulus=8, d_id=16, d_sem=16, n_heads=2, d_head=8, max_steps=4)
        b = {
            "c_h0": torch.randn(2, 4, 6, 64),
            "c_hm": torch.randn(2, 4, 6, 64),
            "c_tmask": torch.ones(2, 4, 6, dtype=torch.bool),
            "c_mask": torch.ones(2, 4, dtype=torch.bool),
            "h_last": torch.randn(2, 64),
        }
        out = org(b, max_steps_override=6, intervene_step=1, intervene_op="negate")
        self.assertEqual(tuple(out["delta_h"].shape), (2, 64))

    def test_affine_lie_organ_nonabelian_and_unbounded(self) -> None:
        from cortex_lab.cortex_organ_affine import CortexGraftAffineOrgan, build_affine_basis

        basis = build_affine_basis(scale=20.0)
        # Strictly non-abelian: negate @ (+3) != (+3) @ negate!
        m_neg = basis[1]
        m_p3 = basis[4]
        v = torch.tensor([4.0 / 20.0, 1.0])
        # -(4 + 3) = -7 vs (-4) + 3 = -1
        val1 = float((m_neg @ (m_p3 @ v))[0].item() * 20.0)
        val2 = float((m_p3 @ (m_neg @ v))[0].item() * 20.0)
        self.assertAlmostEqual(val1, -7.0, places=5)
        self.assertAlmostEqual(val2, -1.0, places=5)

        org = CortexGraftAffineOrgan(d_llm=64, scale=20.0, d_id=16, d_sem=16, n_heads=2, d_head=8, max_steps=4)
        b = {
            "c_h0": torch.randn(2, 4, 6, 64),
            "c_hm": torch.randn(2, 4, 6, 64),
            "c_tmask": torch.ones(2, 4, 6, dtype=torch.bool),
            "c_mask": torch.ones(2, 4, dtype=torch.bool),
            "h_last": torch.randn(2, 64),
        }
        out0 = org(b, max_steps_override=5)
        out3 = org(b, max_steps_override=5, intervene_step=0, intervene_op="shift_plus3")
        self.assertEqual(tuple(out0["s_pred"].shape), (2,))
        self.assertEqual(tuple(out3["delta_h"].shape), (2, 64))

    def test_live_bus_alarm_diagnosis_and_refusal(self) -> None:
        from cortex_lab.live_bus import classify_alarm_diagnosis, format_halt_refusal

        self.assertEqual(classify_alarm_diagnosis([0.02, 0.95, 0.05]), "cycle")
        self.assertEqual(classify_alarm_diagnosis([0.92, 0.01, 0.04]), "undefined")
        self.assertEqual(classify_alarm_diagnosis([0.02, 0.03, 0.88]), "live_fork")
        msg = format_halt_refusal("cycle", 0.95)
        self.assertTrue(msg.startswith("[CORTEX HALT: CYCLE"))


if __name__ == "__main__":
    unittest.main()
