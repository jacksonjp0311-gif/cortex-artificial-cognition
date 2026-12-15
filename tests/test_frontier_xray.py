"""Pure-CPU unit tests for `cortex_lab.frontier_xray` and `cortex xray` CLI."""

from __future__ import annotations

import struct
import unittest

import numpy as np

from cortex_lab import cli, frontier_xray


class TestFrontierXRay(unittest.TestCase):
    def test_bf16_decode_exact(self) -> None:
        vals = np.array([0.0, 1.0, -2.5, 0.125], dtype=np.float32)
        u32 = vals.view(np.uint32)
        bf16_raw = (u32 >> 16).astype("<u2").tobytes()
        decoded = frontier_xray.decode_bf16_bytes(bf16_raw, (2, 2))
        self.assertEqual(decoded.shape, (2, 2))
        self.assertTrue(np.allclose(decoded, vals.reshape(2, 2), atol=1e-6))

    def test_fp8_ue8m0_block_decode_exact(self) -> None:
        # E4M3FN byte 0x38 == 1.0, UE8M0 byte 127 == 2^0 = 1.0, byte 128 == 2^1 = 2.0
        codes = np.full((32, 64), 0x38, dtype=np.uint8)
        scales = np.array([[127, 128]], dtype=np.uint8)
        w = frontier_xray.decode_fp8_ue8m0_block(codes, scales, block_size=32)
        self.assertEqual(w.shape, (32, 64))
        self.assertTrue(np.allclose(w[:, :32], 1.0, atol=1e-6))
        self.assertTrue(np.allclose(w[:, 32:], 2.0, atol=1e-6))

    def test_svd_distinguishes_rank1_vs_full_rank_delta(self) -> None:
        rng = np.random.default_rng(7)
        base = rng.standard_normal((48, 64)).astype(np.float32)

        # Rank-1 surgical edit
        u = rng.standard_normal((48, 1)).astype(np.float32)
        v = rng.standard_normal((1, 64)).astype(np.float32)
        rank1_target = base + 0.5 * (u @ v)
        r1 = frontier_xray.compute_tensor_delta_xray(base, rank1_target, compute_svd=True)
        self.assertAlmostEqual(r1["svd_delta_w"]["participation_ratio"], 1.0, places=3)
        self.assertEqual(r1["svd_delta_w"]["k95"], 1)

        # Full-rank continual-training update
        full_target = base + 0.1 * rng.standard_normal((48, 64)).astype(np.float32)
        rf = frontier_xray.compute_tensor_delta_xray(base, full_target, compute_svd=True)
        self.assertGreater(rf["svd_delta_w"]["participation_ratio"], 20.0)
        self.assertGreater(rf["svd_delta_w"]["k95"], 25)

    def test_cli_xray_parser_registered(self) -> None:
        parser = cli.build_parser()
        args = parser.parse_args(
            [
                "xray",
                "--base",
                "deepseek-ai/DeepSeek-V4.1-Flash-1017",
                "--target",
                "deepseek-ai/DeepSeek-V4.1-Flash-1214",
                "--tensors",
                "layers.0.attn.wo_b.weight",
                "--no-svd",
            ]
        )
        self.assertEqual(args.base, "deepseek-ai/DeepSeek-V4.1-Flash-1017")
        self.assertEqual(args.target, "deepseek-ai/DeepSeek-V4.1-Flash-1214")
        self.assertEqual(args.tensors, ["layers.0.attn.wo_b.weight"])
        self.assertTrue(args.no_svd)
        self.assertIs(args.func, cli.cmd_xray)


if __name__ == "__main__":
    unittest.main()
