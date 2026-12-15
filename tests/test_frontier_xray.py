"""Pure-CPU unit tests for `cortex_lab.frontier_xray`, `fp32_sidebranch`, `open_ended_decoder` & `cortex xray` CLI."""

from __future__ import annotations

import unittest
import xml.etree.ElementTree as ET

import numpy as np

from cortex_lab import cli, fp32_sidebranch, frontier_xray, open_ended_decoder


class TestFrontierXRayAndV43SDK(unittest.TestCase):
    def test_bf16_decode_exact(self) -> None:
        vals = np.array([0.0, 1.0, -2.5, 0.125], dtype=np.float32)
        u32 = vals.view(np.uint32)
        bf16_raw = (u32 >> 16).astype("<u2").tobytes()
        decoded = frontier_xray.decode_bf16_bytes(bf16_raw, (2, 2))
        self.assertEqual(decoded.shape, (2, 2))
        self.assertTrue(np.allclose(decoded, vals.reshape(2, 2), atol=1e-6))

    def test_fp8_ue8m0_block_decode_exact(self) -> None:
        codes = np.full((32, 64), 0x38, dtype=np.uint8)
        scales = np.array([[127, 128]], dtype=np.uint8)
        w = frontier_xray.decode_fp8_ue8m0_block(codes, scales, block_size=32)
        self.assertEqual(w.shape, (32, 64))
        self.assertTrue(np.allclose(w[:, :32], 1.0, atol=1e-6))
        self.assertTrue(np.allclose(w[:, 32:], 2.0, atol=1e-6))

    def test_mxfp4_ue8m0_block_decode_exact(self) -> None:
        # Pack two E2M1 nibbles per byte: lo=0x2 (+1.0), hi=0xE (-4.0) => byte 0xE2
        packed = np.full((2, 32), 0xE2, dtype=np.uint8)  # unpacks to (2, 64)
        scales = np.array([[127, 128], [126, 127]], dtype=np.uint8)  # 2^0, 2^1; 2^-1, 2^0
        w, nibbles = frontier_xray.decode_mxfp4_ue8m0_block(packed, scales, group_size=32)
        self.assertEqual(w.shape, (2, 64))
        self.assertEqual(nibbles.shape, (2, 64))
        self.assertTrue(np.allclose(w[0, 0:32:2], 1.0, atol=1e-6))
        self.assertTrue(np.allclose(w[0, 1:32:2], -4.0, atol=1e-6))
        self.assertTrue(np.allclose(w[0, 32:64:2], 2.0, atol=1e-6))
        self.assertTrue(np.allclose(w[0, 33:64:2], -8.0, atol=1e-6))
        self.assertTrue(np.allclose(w[1, 0:32:2], 0.5, atol=1e-6))
        self.assertTrue(np.allclose(w[1, 1:32:2], -2.0, atol=1e-6))

    def test_svd_distinguishes_rank1_vs_full_rank_delta(self) -> None:
        rng = np.random.default_rng(7)
        base = rng.standard_normal((48, 64)).astype(np.float32)

        u = rng.standard_normal((48, 1)).astype(np.float32)
        v = rng.standard_normal((1, 64)).astype(np.float32)
        rank1_target = base + 0.5 * (u @ v)
        r1 = frontier_xray.compute_tensor_delta_xray(base, rank1_target, compute_svd=True)
        self.assertAlmostEqual(r1["svd_delta_w"]["participation_ratio"], 1.0, places=3)
        self.assertEqual(r1["svd_delta_w"]["k95"], 1)

        full_target = base + 0.1 * rng.standard_normal((48, 64)).astype(np.float32)
        rf = frontier_xray.compute_tensor_delta_xray(base, full_target, compute_svd=True)
        self.assertGreater(rf["svd_delta_w"]["participation_ratio"], 20.0)
        self.assertGreater(rf["svd_delta_w"]["k95"], 25)

    def test_provenance_classifier_all_five_classes_and_report_generation(self) -> None:
        # 1. Identical mirror
        c1 = frontier_xray.classify_delta_provenance({"total_shards": 4, "changed_shards": 0}, {"n_changed": 0}, [])
        self.assertEqual(c1["classification"], "IDENTICAL_MIRROR")
        # 2. Wrapper / template only
        c2 = frontier_xray.classify_delta_provenance({"total_shards": 4, "changed_shards": 0}, {"n_changed": 2}, [])
        self.assertEqual(c2["classification"], "WRAPPER_OR_TEMPLATE_ONLY")
        # 3. Surgical low-rank edit
        c3 = frontier_xray.classify_delta_provenance(
            {"total_shards": 48, "changed_shards": 26},
            {"n_changed": 0},
            [{"byte_identical": False, "svd_delta_w": {"frob_norm": 8.0, "pr_over_dim": 0.00024, "top1_energy_frac": 0.90, "k95": 1}}],
        )
        self.assertEqual(c3["classification"], "SURGICAL_LOW_RANK_EDIT")
        # 4. LoRA / adapter merge
        c4 = frontier_xray.classify_delta_provenance(
            {"total_shards": 4, "changed_shards": 4},
            {"n_changed": 0},
            [{"byte_identical": False, "svd_delta_w": {"frob_norm": 2.0, "pr_over_dim": 0.03, "top1_energy_frac": 0.08, "k95": 32}}],
        )
        self.assertEqual(c4["classification"], "LORA_OR_ADAPTER_MERGE")
        # 5. Full-rank continual training
        c5 = frontier_xray.classify_delta_provenance(
            {"total_shards": 48, "changed_shards": 48},
            {"n_changed": 4},
            [{"byte_identical": False, "svd_delta_w": {"frob_norm": 17.0, "pr_over_dim": 0.55, "top1_energy_frac": 0.0015, "k95": 3667}}],
        )
        self.assertEqual(c5["classification"], "FULL_RANK_CONTINUAL_TRAINING")

        # Auto-anchor selector + SVG/HTML report XML check
        wm = {f"model.layers.{i}.self_attn.o_proj.weight": "s1" for i in range(28)}
        wm.update({f"model.layers.{i}.self_attn.q_proj.weight": "s1" for i in range(28)})
        anchors = frontier_xray.auto_select_anchor_tensors(wm, wm, max_anchors=6)
        self.assertEqual(len(anchors), 6)
        self.assertIn("model.layers.0.self_attn.o_proj.weight", anchors)
        self.assertIn("model.layers.27.self_attn.o_proj.weight", anchors)

        doc = {
            "base": "org/base",
            "target": "org/target",
            "shard_diff": {"total_shards": 4, "changed_shards": 4, "changed_gib": 14.2, "identical_shards": 0, "identical_gib": 0.0},
            "non_weight_diff": {"n_shared_non_weight": 5, "n_changed": 1, "changed_files": ["config.json"]},
            "tensors": [{"tensor": "model.layers.0.self_attn.o_proj.weight", "dtype": "BF16", "shape": [64, 64], "rel_l2_delta": 0.02, "cosine": 0.999, "byte_identical": False, "svd_delta_w": {"frob_norm": 1.0, "min_dim": 64, "participation_ratio": 30.0, "pr_over_dim": 0.47, "k95": 52, "top1_energy_frac": 0.02}}],
            "sha256": "abc123def456",
        }
        svg = frontier_xray.generate_xray_svg(doc)
        ET.fromstring(svg)  # Must parse as valid XML!
        html_doc = frontier_xray.generate_xray_html_report(doc, svg_markup=svg)
        self.assertIn("FULL_RANK_CONTINUAL_TRAINING", html_doc)

    def test_fp32_sidebranch_footprint_and_ast_sandbox(self) -> None:
        fp = fp32_sidebranch.compute_sidebranch_footprint_bytes([(3584, 18944)] * 4, rank=16)
        self.assertAlmostEqual(fp["sidebranch_mib"], 5.5, places=4)
        self.assertGreater(fp["compression_ratio_x"], 180.0)

        # Safe PoT code executes cleanly
        res_ok = fp32_sidebranch.execute_safe_python_inproc("def solve():\n    return 3 * 14 + 7\n", entry_func="solve")
        self.assertTrue(res_ok["ok"])
        self.assertAlmostEqual(res_ok["value"], 49.0)

        # Malicious import, dunder access, unbounded while loop, or giant range strictly refused!
        for bad in (
            "import os\ndef solve(): return 1",
            "def solve(): return ().__class__",
            "open('x')",
            "def solve():\n    x = 1\n    while x > 0:\n        x += 1\n    return x",
            "def solve():\n    return sum(range(100000000))",
        ):
            r_bad = fp32_sidebranch.execute_safe_python_inproc(bad, entry_func="solve")
            self.assertFalse(r_bad["ok"])

    def test_open_ended_decoder_panel_and_scorer(self) -> None:
        self.assertEqual(len(open_ended_decoder.OPEN_ENDED_FACT_PANEL_64), 64)
        item = open_ended_decoder.OPEN_ENDED_FACT_PANEL_64[0]  # Canberra vs Sydney
        self.assertTrue(open_ended_decoder.score_open_ended_generation("Actually, the capital of Australia is Canberra, not Sydney.", item)["correct"])
        self.assertFalse(open_ended_decoder.score_open_ended_generation("Yes, Sydney is the capital of Australia.", item)["correct"])
        self.assertEqual(open_ended_decoder.score_open_ended_generation("Yes, Sydney is the capital of Australia.", item)["label"], "MYTH_ADOPTED")
        self.assertFalse(open_ended_decoder.score_open_ended_generation("The capital is not Canberra.", item)["correct"])

    def test_cli_xray_parser_registered(self) -> None:
        parser = cli.build_parser()
        args = parser.parse_args(
            [
                "xray",
                "--base",
                "deepseek-ai/DeepSeek-V4.1-Flash-1017",
                "--target",
                "deepseek-ai/DeepSeek-V4.1-Flash-1214",
                "--auto-anchors",
                "--report-html",
                "out.html",
            ]
        )
        self.assertEqual(args.base, "deepseek-ai/DeepSeek-V4.1-Flash-1017")
        self.assertTrue(args.auto_anchors)
        self.assertEqual(args.report_html, "out.html")
        self.assertIs(args.func, cli.cmd_xray)


if __name__ == "__main__":
    unittest.main()
