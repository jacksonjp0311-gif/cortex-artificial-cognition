"""Unit tests for CORTEX Frontier X-Ray v3.0 & v4.0 static reverse-engineering instruments."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np

from cortex_lab.crucible import canonical_sha256
from cortex_lab.frontier_xray import (
    audit_moe_router_rows,
    decompose_surgery_operator,
    estimate_portable_residual_patch_footprint,
    fingerprint_merge_and_sparsity,
    svd_subspace_summary,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestXRayV4ReverseEngineering(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = np.random.default_rng(202645)
        self.w_base = self.rng.standard_normal((128, 96)).astype(np.float32)
        q, _ = np.linalg.qr(self.rng.standard_normal((128, 4)))
        self.u4 = q.astype(np.float64)  # 4 orthonormal residual directions

    def test_exact_orthogonal_projection_alpha_1(self) -> None:
        # W' = (I - U U^T) W -> alpha == 1.0, R^2 == 1.0
        w_t = (self.w_base.astype(np.float64) - self.u4 @ (self.u4.T @ self.w_base.astype(np.float64))).astype(np.float32)
        res = decompose_surgery_operator(self.w_base, w_t, n_dirs=6)
        self.assertEqual(res["operator_class"], "EXACT_ORTHOGONAL_PROJECTION")
        for d in res["per_direction"][:4]:
            self.assertAlmostEqual(d["alpha_hat"], 1.0, places=3)
            self.assertGreater(d["r2_projection"], 0.999)
            self.assertLess(d["surviving_norm_ratio"], 1e-3)

    def test_blended_50_50_projection_alpha_half(self) -> None:
        # W' = 0.5 * W + 0.5 * (I - U U^T) W = (I - 0.5 U U^T) W -> alpha == 0.5, R^2 == 1.0
        w_t = (self.w_base.astype(np.float64) - 0.575 * self.u4 @ (self.u4.T @ self.w_base.astype(np.float64))).astype(np.float32)
        res = decompose_surgery_operator(self.w_base, w_t, n_dirs=6)
        self.assertEqual(res["operator_class"], "PARTIAL_OR_BLENDED_ORTHOGONAL_PROJECTION")
        for d in res["per_direction"][:4]:
            self.assertAlmostEqual(d["alpha_hat"], 0.575, places=3)
            self.assertGreater(d["r2_projection"], 0.999)
            self.assertAlmostEqual(d["surviving_norm_ratio"], 0.425, places=3)

    def test_householder_reflection_alpha_2(self) -> None:
        # W' = (I - 2 U U^T) W -> alpha == 2.0, R^2 == 1.0, norm strictly conserved!
        w_t = (self.w_base.astype(np.float64) - 2.0 * self.u4 @ (self.u4.T @ self.w_base.astype(np.float64))).astype(np.float32)
        res = decompose_surgery_operator(self.w_base, w_t, n_dirs=6)
        self.assertEqual(res["operator_class"], "HOUSEHOLDER_REFLECTION_OR_OVERPROJECTION")
        for d in res["per_direction"][:4]:
            self.assertAlmostEqual(d["alpha_hat"], 2.0, places=3)
            self.assertGreater(d["r2_projection"], 0.999)
            self.assertAlmostEqual(d["surviving_norm_ratio"], 1.0, places=3)

    def test_additive_lora_separated_from_projection(self) -> None:
        # Independent random rank-4 LoRA update -> low R^2_proj -> ADDITIVE_LORA_OR_SFT_UPDATE
        b = self.rng.standard_normal((128, 4)).astype(np.float32) * 0.2
        a = self.rng.standard_normal((4, 96)).astype(np.float32) * 0.2
        w_t = self.w_base + b @ a
        res = decompose_surgery_operator(self.w_base, w_t, n_dirs=6)
        self.assertEqual(res["operator_class"], "ADDITIVE_LORA_OR_SFT_UPDATE")
        self.assertLess(res["top8_median_r2_projection"], 0.25)

    def test_merge_and_sparsity_fingerprinter(self) -> None:
        # 1. Sparse DARE/TIES mask (60% exact zero diff)
        mask = self.rng.random(self.w_base.shape) > 0.60
        w_sparse = self.w_base + (mask * 0.05).astype(np.float32)
        fp_s = fingerprint_merge_and_sparsity(self.w_base, w_sparse)
        self.assertEqual(fp_s["merge_or_edit_style"], "SPARSE_PRUNED_OR_TIES_DARE")
        self.assertGreater(fp_s["exact_zero_diff_frac"], 0.50)

        # 2. Norm-conserving SLERP / row-wise orthogonal rotation
        q_rot, _ = np.linalg.qr(self.rng.standard_normal((96, 96)))
        w_rot = (self.w_base.astype(np.float64) @ q_rot).astype(np.float32)
        fp_r = fingerprint_merge_and_sparsity(self.w_base, w_rot)
        self.assertEqual(fp_r["merge_or_edit_style"], "NORM_CONSERVING_SLERP_OR_ROTATION")
        self.assertGreater(fp_r["norm_conserved_frac_1e4"], 0.95)

    def test_moe_router_and_portable_patch_estimator(self) -> None:
        gate_b = self.rng.standard_normal((64, 128)).astype(np.float32)
        gate_t = gate_b.copy()
        gate_t[17] *= 0.5
        gate_t[42] += 0.25
        res_eq = audit_moe_router_rows(gate_b, gate_b)
        self.assertTrue(res_eq["all_bit_identical"])
        res_diff = audit_moe_router_rows(gate_b, gate_t, top_k=4)
        self.assertEqual(res_diff["changed_experts"], 2)
        self.assertEqual({x["expert_id"] for x in res_diff["top_shifted_experts"][:2]}, {17, 42})

        # Portable residual patch footprint on 2.8T Kimi (93 layers, avg rank ~20, 24 lexotomy tokens, 1453 GiB shards)
        fp = estimate_portable_residual_patch_footprint(
            hidden_size=7168,
            per_layer_ranks=[8] * 12 + [20] * 81,
            n_lexotomy_tokens=24,
            changed_shard_bytes=int(1453.23 * (1024 ** 3)),
        )
        self.assertEqual(fp["total_projection_directions"], 8 * 12 + 20 * 81)
        self.assertLess(fp["patch_mib"], 55.0)
        self.assertGreater(fp["compression_ratio_vs_shards"], 25000.0)

    def test_kimi_xray_v3_and_v4_receipts_sealed(self) -> None:
        for rel in (
            "data/external_audits/obliteratus_kimi_k31_pro_xray.json",
            "data/external_audits/obliteratus_kimi_k31_xray_v4_decode.json",
        ):
            p = REPO_ROOT / rel
            self.assertTrue(p.exists(), f"Missing sealed receipt: {rel}")
            d = json.loads(p.read_text(encoding="utf-8"))
            rec = d["canonical_sha256"]
            copy_d = {k: v for k, v in d.items() if k != "canonical_sha256"}
            self.assertEqual(rec, canonical_sha256(copy_d))


if __name__ == "__main__":
    unittest.main()
