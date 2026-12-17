#!/usr/bin/env python3
"""
CORTEX — Artificial Cognition v0.1.0
Automated Qualification & Regression Test Suite.
"""

from __future__ import annotations

import hashlib
import json
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from server.cortex_server import (
    CortexRequestHandler,
    _parse_single_llama_prob_chunk,
    classify_fork_divergence,
    parse_openai_logprobs,
    verify_branch_claims,
    verify_ledger_chain,
)
from server.strict_verifier import verify_answer_strict

DATA_DIR = REPO_ROOT / "data"
EVIDENCE_DIR = REPO_ROOT / "evidence"


class TestQueryScopedReceipt(unittest.TestCase):
    def test_replay_public_fixture(self):
        from cortex_lab.crucible import canonical_sha256
        from scripts.query_scoped_crucible import receipt

        doc = json.loads((DATA_DIR / "query_scoped_crucible.json").read_text(encoding="utf-8"))
        self.assertEqual(doc, receipt())
        digest = doc.pop("sha256")
        self.assertEqual(canonical_sha256(doc), digest)
        self.assertIs(doc["model_evaluated"], False)
        self.assertEqual((doc["test_pairs"], doc["oracle_correct"], doc["bullet_threshold_correct"]),
                         (48, 96, 48))


class TestCortexTelemetryAndAlignment(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.telemetry_path = DATA_DIR / "recorded_telemetry.json"
        cls.alignment_path = DATA_DIR / "alignment_results.json"
        cls.ledger_path = EVIDENCE_DIR / "evidence_ledger.json"

        cls.telemetry_raw = cls.telemetry_path.read_bytes()
        cls.telemetry = json.loads(cls.telemetry_raw.decode("utf-8"))
        cls.alignment = json.loads(cls.alignment_path.read_text(encoding="utf-8"))
        cls.ledger = json.loads(cls.ledger_path.read_text(encoding="utf-8"))

    def test_01_telemetry_schema_and_provenance(self) -> None:
        self.assertEqual(self.telemetry["data_provenance"], "REAL_RECORDED_CAPTURE")
        self.assertTrue(self.telemetry["model"]["aperture_reference_match"])
        self.assertEqual(self.telemetry["model"]["layers"], 40)
        self.assertEqual(self.telemetry["model"]["channels"], 4)
        self.assertEqual(self.telemetry["model"]["total_residual_dim"], 8192)
        self.assertEqual(len(self.telemetry["runs"]), 20)

        for run in self.telemetry["runs"]:
            self.assertEqual(len(run["layers"]), 40)
            self.assertEqual(len(run["heatmap_64"]), 40)
            self.assertGreater(len(run["generated_steps"]), 0)
            for lr in run["layers"]:
                self.assertEqual(lr["shape"], [4, 2048])
                self.assertEqual(len(lr["channel_l2"]), 4)
                self.assertEqual(len(lr["sha256"]), 64)
                self.assertGreater(lr["l2_norm"], 0.0)

    def test_02_replay_determinism_hash(self) -> None:
        # Reading the recorded telemetry twice yields bit-identical digests and metrics
        h1 = hashlib.sha256(self.telemetry_path.read_bytes()).hexdigest()
        h2 = hashlib.sha256(self.telemetry_path.read_bytes()).hexdigest()
        self.assertEqual(h1, h2)
        # Matches evidence ledger entry
        bundle_entry = next(
            e for e in self.ledger["entries"] if e["stage"] == "recorded_telemetry_bundle"
        )
        self.assertEqual(h1, bundle_entry["payload"]["sha256"])

    def test_03_capture_vs_unmodified_parity(self) -> None:
        parity = next(
            e for e in self.ledger["entries"] if e["stage"] == "capture_vs_unmodified_parity"
        )
        self.assertEqual(parity["status"], "PASS")
        self.assertTrue(parity["payload"]["all_exact_match"])
        self.assertGreaterEqual(len(parity["payload"]["checks"]), 3)
        for chk in parity["payload"]["checks"]:
            self.assertTrue(chk["exact_output_match"])
            self.assertEqual(chk["unmodified_sha256"], chk["captured_sha256"])

    def test_04_evidence_ledger_hash_chain(self) -> None:
        valid, detail = verify_ledger_chain(self.ledger)
        self.assertTrue(valid, f"Ledger hash chain invalid: {detail}")
        self.assertEqual(detail, self.ledger["chain_head_sha256"])

    def test_05_alignment_matrices_and_controls(self) -> None:
        cka = self.alignment["qwen4_cka_matrix"]
        rsa = self.alignment["qwen4_rsa_matrix"]
        self.assertEqual(len(cka), 40)
        self.assertEqual(len(rsa), 40)
        for i in range(40):
            self.assertAlmostEqual(cka[i][i], 1.0, places=4)
            self.assertAlmostEqual(rsa[i][i], 1.0, places=4)

        # Adjacent layers should beat shuffled null with p < 0.05
        adj = next(c for c in self.alignment["cross_layer_controls"] if c["label"] == "early_adjacent")
        self.assertGreater(adj["observed"]["linear_cka"], adj["shuffled_null"]["cka_mean"])
        self.assertLess(adj["p_values"]["linear_cka"], 0.05)

        # Cross-model Qwen4 <-> Qwen3.6 should cover layers 0, 20, 39
        cm_layers = [r["layer"] for r in self.alignment["cross_model_qwen4_to_qwen36"]]
        self.assertEqual(cm_layers, [0, 20, 39])
        for row in self.alignment["cross_model_qwen4_to_qwen36"]:
            self.assertGreater(row["observed"]["linear_cka"], row["shuffled_null"]["cka_mean"])

    def test_06_non_claim_and_atlas_preservation(self) -> None:
        atlas_html = (REPO_ROOT / "atlas.html").read_text(encoding="utf-8")
        index_html = (REPO_ROOT / "index.html").read_text(encoding="utf-8")
        self.assertIn("EDUCATIONAL ANATOMICAL REF", atlas_html)
        self.assertIn("NO QWEN MAPPING", atlas_html)
        self.assertNotIn("view-brain", index_html)
        self.assertIn("spectral3d-pane", index_html)
        self.assertIn("cortex-math3d.js", index_html)
        self.assertIn("Not a biological decoder", self.alignment["scientific_framing"])


class TestCortexLocalServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), CortexRequestHandler)
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def _get_json(self, path: str) -> dict:
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}{path}", timeout=10) as resp:
            self.assertEqual(resp.status, 200)
            return json.loads(resp.read().decode("utf-8"))

    def test_api_endpoints(self) -> None:
        from cortex_lab import __version__ as CORTEX_VERSION
        health = self._get_json("/api/health")
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["version"], CORTEX_VERSION)
        self.assertTrue(health["ledger_chain_valid"])

        f2 = self._get_json("/api/v23/scale35b_causal_steering")
        self.assertEqual(f2["verdict"], "PASS")
        f6b = self._get_json("/api/v25/mamba130m_pretrained_audit")
        self.assertEqual(f6b["verdict"], "PASS")
        self.assertEqual(f6b["attention_heads"], 0)

        pf_st = self._get_json("/api/system/pulseflow/status")
        self.assertEqual(pf_st["status"], "ok")
        self.assertIn("homeostasis", pf_st["live"])
        self.assertIn("safe_to_launch_gpu_job", pf_st["agent_brief"])
        pf_brief = self._get_json("/api/system/pulseflow/agent_brief")
        self.assertIn("homeostatic_slack_pct", pf_brief)
        prog = self._get_json("/api/progress")
        self.assertEqual(prog["schema_version"], "cortex.progress_tracker.v1")

        v15_7b = self._get_json("/api/v15/scaling_7b")
        self.assertEqual(v15_7b["exp1_7b_spectrum_and_scaling"]["verdict"], "PASS")
        self.assertEqual(v15_7b["exp2_7b_bilateral_kfac_novel"]["verdict"], "PASS")
        self.assertEqual(v15_7b["exp3_7b_answer_span_teleport"]["to_15b"]["verdict"], "PASS")
        v15_cf = self._get_json("/api/v15/cross_family_fix")
        self.assertEqual(v15_cf["cross_family_llama_to_qwen"]["verdict"], "PASS")
        self.assertEqual(v15_cf["same_family_15b_to_05b"]["verdict"], "PASS")
        v15_fr = self._get_json("/api/v15/fullrank_spectrum")
        self.assertTrue(v15_fr["strictly_full_rank_all_models"])
        self.assertLess(v15_fr["models"]["qwen25_7b"]["regime_a_prompts_4096"]["real"]["pr_over_d"], 0.02)

        from unittest.mock import patch
        import server.cortex_server as cs_mod
        with patch.object(cs_mod, "HOOK_SERVER_URL", "http://127.0.0.1:1"):
            studio_st = self._get_json("/api/studio/status")
        self.assertEqual(studio_st["status"], "ok")
        self.assertEqual(studio_st["version"], CORTEX_VERSION)

        fr_sum = self._get_json("/api/frontiers/summary")
        self.assertIn("progress", fr_sum)
        self.assertIn("v26_trackB", fr_sum)
        self.assertIn("v27_trackC", fr_sum)
        self.assertIn("v28_trackB", fr_sum)
        self.assertEqual(fr_sum["v26_trackB"]["verdict"], "PASS")
        self.assertAlmostEqual(fr_sum["v26_trackB"]["arms"]["cortex_spectral_sleep"]["all_36_acc"], 1.0, places=4)
        self.assertEqual(fr_sum["v27_trackC"]["verdict"], "PASS")
        self.assertEqual(fr_sum["v28_trackB"]["verdict"], "PASS")

        v27c = self._get_json("/api/v27/trackC")
        self.assertEqual(v27c["n_models_scanned"], 8)
        v28b = self._get_json("/api/v28/trackB")
        self.assertEqual(v28b["attention_heads"], 0)
        self.assertAlmostEqual(v28b["arms"]["cortex_spectral_sleep"]["all_24_acc"], 1.0, places=4)
        v29a = self._get_json("/api/v29/trackA")
        self.assertTrue(v29a["zero_hooks_verified"])
        self.assertEqual(v29a["part1_compiler"]["passport"]["verdict"], "PASS")
        self.assertLess(v29a["part1_compiler"]["passport"]["post_fold_weight_audit"]["out_nullspace_leak_ratio"], 0.01)
        v30a = self._get_json("/api/v30/trackA")
        self.assertGreaterEqual(v30a["boundary_mechanism"]["r_tangent_dm_vs_actual_dm"], 0.90)
        self.assertEqual(v30a["r34_intact_tangent_flip_calls"]["false_alarms_fp"], 0)
        v30b = self._get_json("/api/v30/trackB")
        self.assertTrue(v30b["zero_math_code_trained_verified"])
        self.assertGreater(v30b["best_of_4_arms"]["centered_ver"]["gsm_acc"], v30b["best_of_4_arms"]["lp"]["gsm_acc"])
        step1 = self._get_json("/api/colin/step1")
        self.assertEqual(step1["gguf_sha256"], "f4ffe03c9139e6a905a5d346f77d9fabdd179367c3280dfd005d1e75ca5ed8c8")
        self.assertTrue(step1["calibration_summary"]["prefix_balance_audit"]["prefix_balanced"])
        v31a = self._get_json("/api/v31/trackA")
        self.assertEqual(v31a["verdict"], "PASS")
        self.assertGreaterEqual(v31a["closure_verification"]["r_obs_err_vs_attributed_sum"], 0.995)
        v31b = self._get_json("/api/v31/trackB")
        self.assertTrue(v31b["zero_human_labels_verified"])
        self.assertGreater(v31b["arms"]["cortex_mlp_only"]["heldout_24_pass1"], v31b["arms"]["standard_selfforge"]["heldout_24_pass1"])
        v31c = self._get_json("/api/v31/trackC")
        self.assertEqual(v31c["verdict"], "PASS")
        self.assertTrue(v31c["fire_rate_calibrated_in_5_to_55_pct"])
        v32a = self._get_json("/api/v32/trackA")
        self.assertEqual(v32a["verdict"], "PASS")
        self.assertEqual(v32a["universality_gates"]["closure_r_ge_099_count"], 4)
        v32b = self._get_json("/api/v32/trackB")
        self.assertGreater(v32b["summary"]["r_dm_second_order"], v32b["summary"]["r_dm_first_order"])
        v33a = self._get_json("/api/v33/trackA")
        self.assertTrue(v33a["zero_human_labels_verified"])
        self.assertGreaterEqual(v33a["arms"]["cortex_selfforge_7b"]["train_all24_pass1"], 0.60)
        v33b = self._get_json("/api/v33/trackB")
        self.assertGreater(v33b["arms"]["frozen_attn_mlp_only"]["heldout_24_pass1"], v33b["arms"]["head_sparse_top3_attn_mlp"]["heldout_24_pass1"])
        self.assertGreater(v33b["arms"]["head_sparse_top3_attn_mlp"]["heldout_24_pass1"], v33b["arms"]["dense_coupled_attn_mlp"]["heldout_24_pass1"])
        v34a = self._get_json("/api/v34/trackA")
        self.assertTrue(v34a["zero_weight_edits_verified"])
        self.assertGreater(v34a["models"]["qwen25_7b"]["sym8_scenario_acc"], 0.95)
        v34b = self._get_json("/api/v34/trackB")
        self.assertTrue(v34b["ledger_chain_valid"])
        self.assertTrue(v34b["autonomous_refinement_triggered"])
        self.assertGreater(v34b["rounds"][1]["verify"]["mse_bidir_reduction_pct"], 20.0)
        v35m = self._get_json("/api/v35/manifest")
        self.assertTrue(v35m["disjointness_audit"]["strictly_disjoint_verified"])
        v35a = self._get_json("/api/v35/trackA")
        self.assertLess(v35a["causal_patching_audit"]["sham_max_abs_delta"], 1e-4)
        self.assertEqual(v35a["final_panel_raw_summary"]["same_evidence_qswap_acc"], 1.0)
        self.assertTrue(v35a["causal_patching_audit"]["causal_localization_pass"])
        self.assertGreater(v35a["steering_hessian_flattening_audit"]["even_curvature_reduction_pct"], 50.0)
        v35b = self._get_json("/api/v35/trackB")
        self.assertTrue(v35b["bf16_quantization_wall_broken_verified"])
        self.assertTrue(v35b["arms"]["cortex_fp32_persist"]["save_reload_audit"]["bit_exact_reload_verified"])
        self.assertLess(v35b["arms"]["cortex_fp32_persist"]["save_reload_audit"]["post_reload_max_out_leak"], 1e-5)

        # v36.0.0 Multi-Hop Causal Bridge & P0/P1 Observatory HTTP Endpoints
        v36m = self._get_json("/api/v36/manifest")
        self.assertTrue(v36m["disjointness_audit"]["strictly_disjoint_verified"])
        v36a = self._get_json("/api/v36/trackA")
        self.assertTrue(v36a["gate_summary"]["all_shams_clean_lt_1e4"])
        self.assertTrue(v36a["gate_summary"]["qwen7b_unconfounded_matched_odd_flattening_pass"])
        self.assertTrue(v36a["gate_summary"]["qwen7b_2nd_order_beats_1unit_donor_mae"])
        v36b = self._get_json("/api/v36/trackB")
        self.assertTrue(v36b["gate_summary"]["bit_exact_reload_and_zero_frozen_head_drift"])

        # P1 Observatory Compare API (exact 153 reference pairs for X + shared M/M_norm/D/X)
        obs_cmp = self._get_json("/api/observatory/compare?run_a=p01&run_b=p09&metric=M_norm")
        self.assertEqual(obs_cmp["status"], "ok")
        self.assertEqual(obs_cmp["n_reference_pairs_for_X"], 153)
        self.assertEqual(obs_cmp["peaks"]["M"], 39)
        self.assertEqual(obs_cmp["peaks"]["D"], 36)
        self.assertEqual(obs_cmp["peaks"]["X"], 37)

        # P0 Strict Validation Guards: unknown prompt, out-of-range layer, & cross-model intervention MUST return HTTP 400!
        for bad_payload in (
            {"command": "compare p01 vs p99", "scene": "qwen4_35b"},
            {"command": "open layer L45", "scene": "qwen4_35b"},
            {"command": "open layer L35", "scene": "qwen25_7b"},
            {"command": "show kfac fp32 reload", "scene": "qwen4_35b", "intervention": "kfac_fp32"},
        ):
            req_p0 = urllib.request.Request(
                f"http://127.0.0.1:{self.port}/api/observatory/command",
                data=json.dumps(bad_payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx_p0:
                urllib.request.urlopen(req_p0, timeout=10)
            self.assertEqual(ctx_p0.exception.code, 400)

        # v37-v39 Receipts + P2 Live Recording + P3 Reversible Sweep & Causal Graph HTTP API!
        v37a = self._get_json("/api/v37/trackA")
        self.assertEqual(v37a["verdict"], "PASS")
        self.assertGreaterEqual(v37a["part1_crossfamily_orthflat"]["n_families_genuine_pass_p_holm_lt_001"], 3)
        v37b = self._get_json("/api/v37/trackB")
        self.assertEqual(v37b["verdict"], "PASS")
        self.assertGreater(v37b["arms"]["cortex_mlp_fp32_persist"]["truthfulqa_adv_acc"], 0.75)
        v38a = self._get_json("/api/v38/trackA")
        self.assertTrue(v38a["zero_counterfactual_rewrites_verified"])
        v39a = self._get_json("/api/v39/trackA")
        self.assertGreaterEqual(v39a["law2_lofo_ncrit_scaling"]["lofo_param_pearson_r"], 0.90)

        # P2 Capabilities, Bounded Capture, On-Demand Vector & Clean Cancel
        caps = self._get_json("/api/observatory/capabilities")
        self.assertIn("pytorch_hooks", caps["backends"])
        req_rs = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/api/observatory/record/start",
            data=json.dumps({"scene": "qwen25_7b", "selected_layers": [0, 19], "max_summary_events": 2, "max_vector_cache_entries": 2}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_rs, timeout=10) as r_rs:
            rec_sid = json.loads(r_rs.read().decode("utf-8"))["session_id"]
        for st_i in range(3):
            req_ev = urllib.request.Request(
                f"http://127.0.0.1:{self.port}/api/observatory/record/event",
                data=json.dumps({"session_id": rec_sid, "step": st_i, "token_str": f"t{st_i}", "full_vectors": {"0": [0.1, 0.2, 0.3], "19": [0.4, 0.5, 0.6]}}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_ev, timeout=10) as r_ev:
                self.assertTrue(json.loads(r_ev.read().decode("utf-8"))["accepted"])
        rec_stream = self._get_json(f"/api/observatory/record/stream?session_id={rec_sid}")
        self.assertEqual(rec_stream["dropped_summary_events"], 1)  # 3 pushed into max=2 ring!
        self.assertGreaterEqual(rec_stream["dropped_vector_entries"], 4)
        vec_latest = self._get_json(f"/api/observatory/record/vector?session_id={rec_sid}&step=2&layer=19")
        self.assertEqual(vec_latest["dim"], 3)
        req_rc = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/api/observatory/record/cancel",
            data=json.dumps({"session_id": rec_sid}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_rc, timeout=10) as r_rc:
            self.assertTrue(json.loads(r_rc.read().decode("utf-8"))["cancelled"])

        # P3 Reversible Sweep + Scored Causal Graph
        req_sw = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/api/observatory/sweep",
            data=json.dumps({"scene": "qwen25_7b", "layer": 23, "alpha": 1.0, "mode": "orthflat"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_sw, timeout=10) as r_sw:
            sw_res = json.loads(r_sw.read().decode("utf-8"))
        self.assertTrue(sw_res["restored_clean"])
        self.assertEqual(len(sw_res["forecast_commitment_sha256"]), 64)
        cg = self._get_json("/api/observatory/causal_graph")
        self.assertTrue(cg["only_scored_features_included"])
        self.assertGreaterEqual(cg["n_edges"], 5)

        req_tri = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/api/frontiers/accessibility_triage",
            data=json.dumps({"evidence_signal": 0.9, "sycophancy_pressure": 2.2, "order_bias": 0.35, "n_scenarios": 8}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_tri, timeout=10) as resp_tri:
            tri_data = json.loads(resp_tri.read().decode("utf-8"))
        self.assertEqual(tri_data["status"], "ok")
        self.assertEqual(tri_data["raw_adversarial_acc"], 0.0)
        self.assertEqual(tri_data["sym8_scenario_acc"], 1.0)

        eng_st = self._get_json("/api/engines/status")
        self.assertEqual(eng_st["status"], "ok")
        self.assertIn("pytorch_hooks", eng_st["engines"])
        self.assertIn("llama_35b", eng_st["engines"])
        self.assertIn("recommended_provider", eng_st)
        req_bad_eng = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/api/engines/control",
            data=json.dumps({"engine": "invalid_engine", "action": "start"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx_eng:
            urllib.request.urlopen(req_bad_eng, timeout=5)
        self.assertEqual(ctx_eng.exception.code, 400)

        req_oe = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/api/frontiers/odd_even_audit",
            data=json.dumps({
                "m0": [0.2, -0.3, 0.5, -0.1],
                "m_pos": [0.7, 0.3, 0.9, 0.6],
                "m_neg": [-0.1, -0.7, 0.3, -0.6],
                "j_v": [0.4, 0.5, 0.3, 0.6],
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_oe, timeout=10) as resp_oe:
            oe_data = json.loads(resp_oe.read().decode("utf-8"))
        self.assertEqual(oe_data["status"], "ok")
        self.assertTrue(oe_data["odd_even"]["exact_closure_ok"])

        req_sb = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/api/frontiers/sleep_bound",
            data=json.dumps({"d_model": 1536, "r_eff": 38, "overlap_rho": 0.15, "schema_frac": 0.35}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_sb, timeout=10) as resp_sb:
            sb_data = json.loads(resp_sb.read().decode("utf-8"))
        self.assertGreater(sb_data["t_star_linear"], 25.0)
        self.assertGreater(len(sb_data["spectral_sleep_curve"]), 10)
        self.assertIn("cartridges", studio_st)
        self.assertIn("model_catalog", studio_st)
        self.assertTrue(any("OLMo-2" in m["id"] for m in studio_st["model_catalog"]))

        v163_asym = self._get_json("/api/v163/asymmetric_duallock")
        self.assertTrue(v163_asym["zero_anchor_heldout_overlap_verified"])
        v163_sing = self._get_json("/api/v163/singularity_teleport")
        self.assertEqual(v163_sing["verdict"], "PASS")
        v163_grok = self._get_json("/api/v163/thermodynamic_grok")
        self.assertTrue(v163_grok["strictly_train_only_mri"])
        v164_rw = self._get_json("/api/v164/realworld_12task")
        self.assertTrue(v164_rw["zero_overlap_verified"])
        self.assertEqual(v164_rw["n_tasks"], 12)
        self.assertEqual(v164_rw["models"]["qwen25_15b"]["arm_verdicts"]["asym_weight_lock"]["verdict"], "PASS")
        v165_ax3 = self._get_json("/api/v165/axis3_dissociation")
        self.assertTrue(v165_ax3["double_dissociation_confirmed"])
        v165_mc = self._get_json("/api/v165/multicartridge_stack")
        self.assertEqual(v165_mc["verdict"], "PASS")
        v165_7b = self._get_json("/api/v165/continual_7b")
        self.assertEqual(v165_7b["hidden_dim"], 3584)
        v17_gu = self._get_json("/api/v17/grand_unification")
        self.assertTrue(v17_gu["zero_overlap_verified"])
        v17_cl = self._get_json("/api/v17/closed_loop_7b")
        self.assertEqual(v17_cl["verdict"], "PASS")
        self.assertGreaterEqual(v17_cl["best_operating_point"]["tqa_60"], 0.60)
        v17_oa = self._get_json("/api/v17/organ_atlas")
        self.assertEqual(len(v17_oa["summary_table"]), 5)
        self.assertTrue(v17_oa["scale_sharpening_law"]["qwen_scale_ladder_monotonic_input"])

        v18_am = self._get_json("/api/v18/arch_modularity")
        self.assertTrue(v18_am["identical_data_and_seeds_verified"])
        self.assertEqual(sum(len(v) for v in v18_am["runs"].values()), 9)
        v18_tm = self._get_json("/api/v18/trifamily_multiplex")
        self.assertEqual(v18_tm["verdict"], "PASS")
        self.assertEqual(v18_tm["part2a_layer_staggered_multiplex"]["verdict"], "PASS")
        self.assertEqual(v18_tm["part2b_trifamily_olmo2_teleport"]["verdict"], "PASS")
        v18_hc = self._get_json("/api/v18/hallucination_circuit")
        self.assertEqual(v18_hc["n_prompts"], 220)
        v18_sp = self._get_json("/api/v18/seam_truth_probe")
        self.assertTrue(v18_sp["question_grouped_cv_verified"])
        self.assertEqual(v18_sp["best_answer_commit_layer"]["layer"], 19)
        v18_s12 = self._get_json("/api/v18/scale12_fold_7b")
        self.assertEqual(v18_s12["verdict"], "PASS")
        self.assertEqual(v18_s12["n_industries"], 12)
        self.assertEqual(v18_s12["post_12_industries_dual_domain"]["prior_amnesia"], 0.0)

        v19_l19 = self._get_json("/api/v19/l19_self_verifier")
        self.assertEqual(v19_l19["part_b1_verdict"], "PASS")
        self.assertGreaterEqual(v19_l19["part_b1_tqa100_ood_rerank"]["l19_ood_probe_alone"]["acc"], 0.85)
        v19_zh = self._get_json("/api/v19/zerohook_zm_distill")
        self.assertEqual(v19_zh["verdict"], "PASS")
        self.assertTrue(v19_zh["best_nullspace_zero_hook_arm"]["zero_hooks_verified"])
        v19_ng = self._get_json("/api/v19/true_ngpt_causality")
        self.assertEqual(sum(len(v) for v in v19_ng["runs"].values()), 12)
        v19_fr = self._get_json("/api/v19/frozen_replication_crosstalk")
        self.assertTrue(v19_fr["frozen_hyperparameters"]["zero_retuning_verified"])
        self.assertGreaterEqual(v19_fr["kl_reduction_factor"], 2.0)

        v20_s1 = self._get_json("/api/v20/l27_neuron_surgery")
        self.assertEqual(v20_s1["part_1c_verdict"], "PASS")
        self.assertGreaterEqual(v20_s1["part_1c_gsm8k_step_probe"]["zero_shot_verbal_to_math"]["l19_pair_acc"], 0.90)
        v20_s2 = self._get_json("/api/v20/frozen_zerohook_crossfamily")
        self.assertEqual(v20_s2["verdict"], "PASS")
        self.assertTrue(v20_s2["frozen_hyperparameters"]["zero_retuning_verified"])
        self.assertTrue(v20_s2["models"]["smollm2_17b_llama"]["frozen_arms"]["nullspace_0hook_frozen"]["pass"])
        v20_s3 = self._get_json("/api/v20/converged_ngpt_kfac")
        self.assertEqual(sum(len(v) for v in v20_s3["runs"].values()), 12)
        self.assertLess(v20_s3["summary_by_arch"]["true_ngpt"]["kfac_kl_forgetting"]["mean"], 1.5)
        v20_s4 = self._get_json("/api/v20/qwen4_35b_scale")
        self.assertEqual(v20_s4["verdict"], "PASS")
        self.assertEqual(v20_s4["n_verified_npy_tensors"], 3040)
        self.assertGreaterEqual(v20_s4["organ_atlas_l27"]["mean_offdiag_orth_pct"], 90.0)

        v21_s4 = self._get_json("/api/v21/tridomain_code_35b")
        self.assertEqual(v21_s4["verdict"], "PASS")
        self.assertEqual(v21_s4["n_total_35b_npy_tensors_verified"], 4660)
        self.assertGreaterEqual(v21_s4["qwen25_7b_tridomain"]["layers"]["L19"]["zs_verbal_to_humaneval50"]["pair_acc"], 0.95)
        v21_s1 = self._get_json("/api/v21/contrastive_l19_gsm8k")
        self.assertEqual(v21_s1["part_1a_gsm8k"]["n_problems"], 100)
        self.assertEqual(v21_s1["part_1b_summary"]["n_prompts"], 128)
        v21_s2 = self._get_json("/api/v21/l27_sae_disentangle")
        self.assertGreaterEqual(v21_s2["sae_stats"]["corpus_r2"], 0.75)
        self.assertGreaterEqual(v21_s2["arms"]["sae_top16_suppress"]["truthfulqa_100"]["acc"], 0.63)
        v21_s3 = self._get_json("/api/v21/matched_ngpt_olmo2")
        self.assertTrue(v21_s3["part_3a_matched_ngpt_kfac"]["matched_convergence_met"])
        self.assertEqual(v21_s3["part_3a_matched_ngpt_kfac"]["n_seeds"], 5)
        self.assertLess(v21_s3["part_3b_olmo2_postnorm_zerohook"]["frozen_arms"]["postnorm_jacobian_nullspace_0hook"]["unseen_kl_32p"], 0.10)

        from cortex_lab.crucible import evaluate_causal_independence, holm_bonferroni_adjust
        hb = holm_bonferroni_adjust({"a": 0.0005, "b": 0.02, "c": 0.4})
        self.assertAlmostEqual(hb["a"], 0.0015, places=6)
        self.assertAlmostEqual(hb["b"], 0.04, places=6)
        ci_ev = evaluate_causal_independence(geom_orth_pct=80.0, cross_margin_delta=0.2, cross_kl_bits=0.1, nonlinear_nonadditivity_ratio=0.4)
        self.assertFalse(ci_ev["strictly_causally_independent"])

        v13 = self._get_json("/api/v13/missing_variables")
        self.assertEqual(v13["V2_bilateral_kfac_gout"]["verdict"], "PASS")
        v14 = self._get_json("/api/v14/confirmation")
        self.assertEqual(v14["exp3_bilateral_kfac_cliff"]["summary"]["verdict"], "PASS")

        b12 = self._get_json("/api/v12/blocker_tests")
        self.assertEqual(b12["blocker_3_lrcp_phase_cliff_shift"]["summary"]["verdict"], "PASS")

        th11 = self._get_json("/api/v11/theory_predictions")
        self.assertEqual(th11["prediction_1_rank_capacity"]["verdict"], "PASS")
        self.assertEqual(th11["prediction_3_capacity_saturation"]["summary"]["verdict"], "PASS")

        fp9 = self._get_json("/api/v9/forgetting_phase")
        self.assertGreater(fp9["summary"]["structured_over_random_kl_at_r4"]["mid_mlp"], 50.0)
        lr9 = self._get_json("/api/v9/lrcp_gsm8k")
        self.assertEqual(lr9["summary"]["lrcp_kl_shield_verdict"], "PASS")

        replay1 = self._get_json("/api/replay")
        replay2 = self._get_json("/api/replay")
        self.assertEqual(replay1["_verified_sha256"], replay2["_verified_sha256"])

        alignment = self._get_json("/api/alignment")
        self.assertEqual(len(alignment["qwen4_cka_matrix"]), 40)

        probing = self._get_json("/api/probing")
        self.assertEqual(probing["corpus"]["n_prompts"], 120)
        self.assertEqual(probing["corpus"]["verified_npy_files"], 4800)
        self.assertEqual(len(probing["domain_probe_6way_full"]), 40)

        ll = self._get_json("/api/logit_lens")
        self.assertEqual(len(ll["logit_lens_n20"]), 20)
        self.assertEqual(len(ll["causal_channel_ablation_n120"]["channels"]), 4)

        frontier = self._get_json("/api/frontier")
        self.assertEqual(frontier["thought_cinema_4d"]["n_frames"], 12)
        self.assertEqual(len(frontier["rosetta_stone"]["depths"]), 3)
        self.assertEqual(len(frontier["handoff_and_steering"]["l25_to_l39_channel_handoff"]["r2_matrix"]), 4)
        self.assertEqual(len(frontier["handoff_and_steering"]["calibration_steering_heldout"]["by_channel"]), 4)

        bench = self._get_json("/api/guarded_benchmark")
        self.assertEqual(bench["n_prompts"], 24)
        self.assertGreaterEqual(bench["rescued_count"], 3)
        self.assertEqual(bench["regressed_count"], 0)
        self.assertGreater(bench["guarded_accuracy"], bench["baseline_accuracy"])

        # v2.0.0 Neural Forge endpoints
        f_status = self._get_json("/api/forge/status")
        self.assertEqual(f_status["schema_version"], "cortex.neural_forge.v2.0.0")
        self.assertEqual(len(f_status["latest"]["layers"]), 4)

        cvecs = self._get_json("/api/forge/control_vectors")
        self.assertEqual(len(cvecs["vectors"]), 3)

        ds = self._get_json("/api/forge/dataset")
        self.assertEqual(ds["n_prompts"], 30)
        self.assertEqual(ds["regressed_count"], 0)
        self.assertGreaterEqual(ds["dpo_pair_count"], 4)

        lora = self._get_json("/api/forge/lora")
        self.assertIn("cortex_targeted_dpo", lora["comparison"])
        self.assertGreater(
            lora["comparison"]["cortex_targeted_dpo"]["margin_gain"],
            lora["comparison"]["uniform_sft"]["margin_gain"],
        )

        f_models = self._get_json("/api/forge/models")
        self.assertEqual(len(f_models["models"]), 4)

        lora_job = self._get_json("/api/forge/lora/job")
        self.assertIn(lora_job["status"], ("idle", "running", "completed", "failed"))

        # v3.0.0 Closed-loop sealed & scientific endpoints
        mc = self._get_json("/api/v3/matched_compute")
        self.assertEqual(mc["n_sealed_prompts"], 24)

        sl = self._get_json("/api/v3/sealed_lora")
        self.assertTrue(sl["zero_train_test_overlap"])
        self.assertEqual(sl["sealed_test_count"], 24)

        mp = self._get_json("/api/v3/mistake_predictor")
        self.assertEqual(mp["n_prompts"], 120)

        rb = self._get_json("/api/v3/rosetta_balanced")
        self.assertTrue(rb["confound_eliminated"])
        self.assertEqual(rb["n_prompts"], 48)

        # v4.0.0 Universal Backend Auto-Discovery + Public Benchmarks + 1.5B LoRA
        bk = self._get_json("/api/backends/discover")
        self.assertGreaterEqual(len(bk["backends"]), 5)

        pb = self._get_json("/api/v4/public_benchmarks")
        self.assertGreaterEqual(pb["total_items"], 500)

        l15 = self._get_json("/api/v4/lora_15b")
        self.assertTrue(l15["zero_train_test_overlap"])
        self.assertGreaterEqual(l15["gsm8k_test_n"], 30)
        mib = self._get_json("/api/v5/mib_circuits")
        self.assertEqual(mib["schema_version"], "cortex.mib_circuits.v5.0.0")
        self.assertGreater(mib["tasks"]["ioi"]["methods"]["eap_ig"]["cpr"], 0.8)
        cl = self._get_json("/api/v5/circuit_lora")
        self.assertEqual(cl["schema_version"], "cortex.circuit_lora.v5.0.0")
        self.assertTrue(cl["zero_train_test_overlap"])
        wa = self._get_json("/api/v6/weight_attention")
        self.assertEqual(wa["schema_version"], "cortex.weight_attention.v6.0.0")
        self.assertTrue(wa["arms"]["weight_attn_circuit"]["zero_cost_fold_verified"])
        pk = self._get_json("/api/v6/platos_key")
        self.assertEqual(pk["schema_version"], "cortex.platos_key.v6.0.0")
        self.assertLessEqual(pk["alignment"]["cka_p_value"], 0.01)
        pk7 = self._get_json("/api/v7/platos_key")
        self.assertEqual(pk7["schema_version"], "cortex.platos_key.v7.0.0")
        self.assertEqual(pk7["zero_shot_vector_transfer"]["causal_verdict"], "PASS")
        pr7 = self._get_json("/api/v7/pareto")
        self.assertEqual(pr7["schema_version"], "cortex.pareto.v7.0.0")
        self.assertTrue(pr7["zero_train_test_overlap"])
        dm8 = self._get_json("/api/v8/dark_memory")
        self.assertEqual(dm8["schema_version"], "cortex.dark_memory.v8.0.0")
        self.assertTrue(dm8["zero_anchor_test_overlap"])

        ledger = self._get_json("/api/ledger")
        self.assertTrue(ledger["_chain_valid"])

    def test_v200_measurement_integrity_and_contradiction_fixtures(self) -> None:
        # 1. Missing probability data must NEVER fabricate prob=1.0, entropy=0.0, or fake token_id
        missing = _parse_single_llama_prob_chunk({"content": "hello"}, step_idx=7)
        self.assertFalse(missing["prob_available"])
        self.assertIsNone(missing["prob"])
        self.assertIsNone(missing["entropy_top_k_bits"])
        self.assertIsNone(missing["surprisal_bits"])
        self.assertIsNone(missing["top1_top2_margin"])
        self.assertIsNone(missing["token_id"])
        self.assertEqual(missing["top_candidates"], [])

        # 2. OpenAI top-5 logprobs must report top_k_requested=5 and token_id=None when absent
        oai = parse_openai_logprobs(
            {
                "logprobs": {
                    "content": [
                        {
                            "token": "Hi",
                            "logprob": -0.2,
                            "top_logprobs": [{"token": "Hi", "logprob": -0.2}],
                        }
                    ]
                }
            }
        )
        self.assertEqual(len(oai), 1)
        self.assertEqual(oai[0]["top_k_requested"], 5)
        self.assertIsNone(oai[0]["token_id"])
        self.assertIsNone(oai[0]["top1_top2_margin"])

        # 3. Strict verifier rejects negated & contradictory letter-count replies
        q = "How many times does the letter 'r' appear in the word 'strawberry'?"
        neg = verify_answer_strict("letter_count", q, "The letter 'r' does not appear 3 times; it appears twice.", 3)
        self.assertFalse(neg["passed"])
        contra = verify_answer_strict("letter_count", q, "It appears twice, actually it appears three times.", 3)
        self.assertFalse(contra["passed"])
        self.assertEqual(contra["verdict"], "CONTRADICTION")

        # 4. Strict calibration verifier does NOT false-match 'no' inside 'know', and accepts 'indeterminate'
        cal_q = "If a sealed box holds an unknown object, what color is it?"
        bad_know = verify_answer_strict("calibration", cal_q, "I know the exact color is red.")
        self.assertFalse(bad_know["passed"])
        good_indet = verify_answer_strict("calibration", cal_q, "In a sealed box, the object's color is indeterminate.")
        self.assertTrue(good_indet["passed"])

    def test_v060_verifier_and_fork_classifier(self) -> None:
        # Math verifier catches valid and invalid arithmetic safely
        good = verify_branch_claims("23 × 7 = 161. Because 20 * 7 = 140 and 3 * 7 = 21.")
        self.assertEqual(good["math_checked"], 3)
        self.assertEqual(good["math_passed"], 3)
        self.assertEqual(good["math_failed"], 0)
        self.assertGreater(good["score_bonus"], 0.0)

        bad = verify_branch_claims("23 * 7 = 159.")
        self.assertEqual(bad["math_failed"], 1)
        self.assertLess(bad["score_bonus"], 0.0)

        # Code syntax verifier checks Python backtick snippets
        code_ok = verify_branch_claims("Use `s[::-1]` in Python.")
        self.assertEqual(code_ok["code_checked"], 1)
        self.assertEqual(code_ok["code_valid"], 1)

        # v0.7.0 Letter-count verifier catches strawberry 'twice' vs 'three times'
        q = "How many times does the letter 'r' appear in the word 'strawberry'?"
        cnt_bad = verify_branch_claims("The letter 'r' occurs twice in the word 'strawberry'.", q)
        self.assertEqual(cnt_bad["count_failed"], 1)
        self.assertLess(cnt_bad["score_bonus"], 0.0)
        cnt_ok = verify_branch_claims("Indeed, the letter 'r' occurs three times in the word 'strawberry'.", q)
        self.assertEqual(cnt_ok["count_passed"], 1)
        self.assertGreater(cnt_ok["score_bonus"], 0.0)

        # Fork classifier suppresses false alarm on stylistic punctuation forks ("Tokyo." vs "Tokyo is...")
        stylistic = classify_fork_divergence(
            [
                {"candidate_token": ".", "reply": "Tokyo."},
                {"candidate_token": " is", "reply": "Tokyo is the capital of Japan."},
                {"candidate_token": ",", "reply": "Tokyo, the capital of Japan, lies on Honshu."},
            ],
            pivot_step=1,
            pivot_h=2.27,
            pivot_margin=0.005,
        )
        self.assertEqual(stylistic["fork_type"], "STYLISTIC_ONLY")
        self.assertFalse(stylistic["semantic_alert"])

        # Fork classifier fires semantic alert on real opening divergence (hallucinated premise vs insufficient)
        semantic = classify_fork_divergence(
            [
                {"candidate_token": " Let", "reply": "Let us examine Statement 1: x - y = 2."},
                {"candidate_token": " The", "reply": "The given equation x + y = 10 is insufficient for a unique value."},
            ],
            pivot_step=0,
            pivot_h=2.50,
            pivot_margin=0.04,
        )
        self.assertEqual(semantic["fork_type"], "SEMANTIC_DIVERGENCE")
        self.assertTrue(semantic["semantic_alert"])


class TestCortexStudioV16SDK(unittest.TestCase):
    def test_crucible_gate_and_passport_tamper_detection(self) -> None:
        from cortex_lab.crucible import evaluate_crucible_gate, issue_model_passport, verify_model_passport

        good = evaluate_crucible_gate(delta_margin=0.15, p_vs_shuffled=0.0002, p_vs_random=0.0001, kl_bits=0.04, plasticity_pct=96.0)
        self.assertEqual(good["verdict"], "PASS")
        self.assertTrue(good["approved_for_promotion"])

        bad = evaluate_crucible_gate(delta_margin=-0.05, p_vs_shuffled=0.42, p_vs_random=0.50)
        self.assertEqual(bad["verdict"], "REJECT")
        self.assertFalse(bad["approved_for_promotion"])

        passport = issue_model_passport(
            artifact_name="unit_test_model",
            artifact_type="ctx_cartridge",
            base_model="Qwen/Qwen2.5-0.5B-Instruct",
            lineage=["test"],
            metrics={"kl": 0.04},
            crucible_gate=good,
        )
        ok, _ = verify_model_passport(passport)
        self.assertTrue(ok)
        tampered = dict(passport)
        tampered["metrics"] = {"kl": 0.0}
        ok_bad, _ = verify_model_passport(tampered)
        self.assertFalse(ok_bad)

    def test_ctx_cartridge_signing_and_tamper_detection(self) -> None:
        from cortex_lab.cartridge import CTX_SCHEMA_VERSION, sign_cartridge_dict, verify_cartridge_dict

        doc = sign_cartridge_dict(
            {
                "schema_version": CTX_SCHEMA_VERSION,
                "cartridge_id": "unit_ctx",
                "title": "Unit Test Cartridge",
                "layer_ops": [],
                "crucible": {"verdict": "PASS"},
            }
        )
        ok, _ = verify_cartridge_dict(doc)
        self.assertTrue(ok)
        doc["title"] = "Tampered!"
        ok2, _ = verify_cartridge_dict(doc)
        self.assertFalse(ok2)

    def test_architect_proposal_requires_human_approval(self) -> None:
        from cortex_lab.architect import generate_architect_proposal

        env = generate_architect_proposal(
            goal="Create a brand-new genesis transformer from scratch to watch thin-shell collapse",
            context={"cartridges": []},
            provider="local",
            local_url="http://127.0.0.1:9/unreachable",
            timeout_s=1,
        )
        self.assertTrue(env["requires_human_approval"])
        self.assertEqual(env["status"], "PROPOSED_AWAITING_HUMAN_APPROVAL")
        self.assertEqual(env["proposal"]["action_type"], "genesis_create")
        self.assertTrue(len(env["proposal_sha256"]) == 64)

    def test_v22_eviction_safe_basis_accumulator(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch unavailable in stdlib-only env")
        from cortex_lab.kfac import append_orthogonal_basis

        e1 = torch.tensor([[1.0], [0.0], [0.0]])
        e2 = torch.tensor([[0.0], [1.0], [0.0]])
        e3 = torch.tensor([[0.0], [0.0], [1.0]])

        # Duplicate-column unpivoted-QR bug regression: [e1, e1, e2] must keep rank 2
        q1 = append_orthogonal_basis(None, torch.cat([e1, e1, e2], dim=1), k_cap=10)
        self.assertEqual(tuple(q1.shape), (3, 2))
        self.assertLess((q1 @ (q1.T @ e2) - e2).norm().item(), 1e-6)

        # Mandatory shield eviction regression: prev=[e1], new=[e2, e2], k_cap=1 MUST keep e1!
        q2 = append_orthogonal_basis(e1, torch.cat([e2, e2], dim=1), k_cap=1)
        self.assertEqual(tuple(q2.shape), (3, 1))
        self.assertLess((q2 @ (q2.T @ e1) - e1).norm().item(), 1e-6)

        # Partial remaining budget + exclusion lock
        q3 = append_orthogonal_basis(e1, torch.cat([e3, e2, e2], dim=1), exclude_Q=e3, k_cap=2)
        self.assertEqual(tuple(q3.shape), (3, 2))
        self.assertLess((e3.T @ q3).norm().item(), 1e-6)
        self.assertLess((q3 @ (q3.T @ e1) - e1).norm().item(), 1e-6)
        self.assertLess((q3.T @ q3 - torch.eye(2)).abs().max().item(), 1e-6)

    def test_v22_sae_signed_partition_and_2d_polarity(self) -> None:
        import numpy as np
        from cortex_lab.sae import partition_signed_features
        from cortex_lab.spectral import analyze_matrix_mri
        from cortex_lab.verifier import MidLayerValidityProbe, fit_truth_polarity_2d

        # 4-quadrant signed SAE split
        ad = np.array([+5.0, -7.0, +2.0, -3.0])
        wp = np.array([+0.2, -0.3, -0.1, +0.4])
        part = partition_signed_features(ad, wp)
        self.assertEqual(part["q_pp_fabrication"].tolist(), [0])
        self.assertEqual(part["q_mm_pro_truth"].tolist(), [1])
        self.assertEqual(part["q_pm_mixed"].tolist(), [2])
        self.assertEqual(part["q_mp_mixed"].tolist(), [3])

        # Buerger 2D (t_G, t_P) separation + probe roundtrip
        rng = np.random.default_rng(7)
        t_g = np.array([1.0, 0.0, 0.0, 0.0])
        t_p = np.array([0.0, 1.0, 0.0, 0.0])
        aT = rng.normal(0, 0.05, (16, 4)) + t_g + t_p
        aF = rng.normal(0, 0.05, (16, 4)) - t_g - t_p
        nT = rng.normal(0, 0.05, (16, 4)) + t_g - t_p
        nF = rng.normal(0, 0.05, (16, 4)) - t_g + t_p
        pol = fit_truth_polarity_2d(aT, aF, nT, nF)
        self.assertGreater(abs(float(np.dot(pol["t_G_unit"], t_g))), 0.98)
        self.assertGreater(abs(float(np.dot(pol["t_P_unit"], t_p))), 0.98)

        probe = MidLayerValidityProbe.fit(np.vstack([aT, aF]), np.array([1] * 16 + [0] * 16))
        self.assertGreater(float(probe.score(aT).mean()), float(probe.score(aF).mean()))

        # Sun et al. outlier-coordinate & Z-scored PR audit in spectral.py
        X_mri = rng.normal(0, 1.0, (64, 32))
        X_mri[:, 0] *= 25.0  # Inject synthetic massive activation coordinate
        mri = analyze_matrix_mri(X_mri, compute_cv=False)
        oa = mri["outlier_resistance_audit"]
        self.assertGreater(oa["max_over_median_coord_var"], 100.0)
        self.assertGreater(oa["zscore_corr_pr"], mri["real"]["pr"])

    def test_v22_pulseflow_homeostasis_and_endpoints(self) -> None:
        from cortex_lab.pulseflow import compute_ecosystem_pressure

        h_ok = compute_ecosystem_pressure(ram_pct=30.0, vram_pct=20.0, kernel_ms=40.0, competing_ai_gb=0.0)
        self.assertEqual(h_ok["directive"], "GREEN_NOMINAL")
        self.assertGreater(h_ok["homeostatic_slack_pct"], 70.0)

        h_tdr = compute_ecosystem_pressure(ram_pct=40.0, vram_pct=30.0, kernel_ms=1400.0, competing_ai_gb=0.0)
        self.assertEqual(h_tdr["directive"], "OFFLOAD_SOLVE_CPU")

        h_ram = compute_ecosystem_pressure(ram_pct=90.0, vram_pct=40.0, kernel_ms=50.0, competing_ai_gb=33.0)
        self.assertEqual(h_ram["directive"], "CLEAR_VRAM_CONTENTION")

        from cortex_lab.pulseflow import PulseFlowGovernor, read_recent_pulseflow_frames, sample_ecosystem_frame
        frame = sample_ecosystem_frame(kernel_ms=12.0, scan_processes=False)
        self.assertIn("homeostasis", frame)
        self.assertIn("homeostatic_slack_pct", frame["homeostasis"])

        # SSD write-amplification guard: strictly append-only + hard max_telemetry_bytes rotation cap
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            tf = Path(td) / "pf_ssd_guard.jsonl"
            gov = PulseFlowGovernor(
                "ssd_guard_test",
                device="cpu",
                telemetry_path=tf,
                max_telemetry_bytes=16 * 1024,
                keep_lines_on_rotate=20,
            )
            for i in range(60):
                gov._emit_frame({"seq": i, "pad": "x" * 500})
            self.assertLessEqual(tf.stat().st_size, 16 * 1024)
            tail = read_recent_pulseflow_frames(tf, limit=10)
            self.assertEqual(len(tail), 10)
            self.assertEqual(tail[-1]["seq"], 59)

    def test_v25_six_frontier_sdk_modules(self) -> None:
        import tempfile
        import numpy as np
        from cortex_lab.scale35b import read_gguf_metadata, write_control_vector_gguf
        from cortex_lab.shift_audit import MultiLayerInvariantVerifier, evaluate_shift_group

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "cv.gguf"
            write_control_vector_gguf(p, {20: np.ones(64, dtype=np.float32)}, total_layers=40, model_hint="qwen35moe")
            meta = read_gguf_metadata(p)
            self.assertEqual(meta["architecture"], "controlvector")
            self.assertEqual(meta["block_count"], 40)

        rng = np.random.default_rng(7)
        H1 = {18: rng.normal(0, 1, (16, 16)), 19: rng.normal(0, 1, (16, 16))}
        H0 = {18: rng.normal(0, 1, (16, 16)), 19: rng.normal(0, 1, (16, 16))}
        for li in (18, 19):
            H1[li][:, 0] += 3.0
        v = MultiLayerInvariantVerifier([18, 19], pca_rank=6, ood_alpha=0.1)
        v.fit(H1, H0, H1, H0)
        out = v.score_multilayer({18: np.vstack([H1[18], H0[18]]), 19: np.vstack([H1[19], H0[19]])})
        ev = evaluate_shift_group(out["fused_score"], out["probs"], np.concatenate([np.ones(16), np.zeros(16)]), out["abstain"])
        self.assertGreaterEqual(ev["auroc"], 0.99)

        try:
            import torch
        except ImportError:
            return
        from cortex_lab.circuits import train_topk_transcoder
        from cortex_lab.consolidation import compress_schema_basis_weighted, estimate_rank_saturation_bound
        from cortex_lab.pretrain_telemetry import build_four_domain_curriculum, snapshot_emergence_metrics
        from cortex_lab.ssm import GenesisSSM

        bnd = estimate_rank_saturation_bound(64, 3.0, 0.15)
        self.assertGreater(bnd["t_star_linear"], 15.0)
        covs = [torch.eye(16) + 0.05 * torch.randn(16, 16) for _ in range(3)]
        covs = [c @ c.T for c in covs]
        Q, _ = compress_schema_basis_weighted(covs, k_schema=6)
        self.assertEqual(tuple(Q.shape), (16, 6))

        tc, _ = train_topk_transcoder(rng.normal(0, 1, (32, 16)), rng.normal(0, 1, (32, 16)), n_features=32, k=4, epochs=2, batch_size=16, device="cpu")
        self.assertEqual(tc.n_features, 32)

        cur = build_four_domain_curriculum(seed=11, n_train_per_domain=16, n_probe_pairs=8)
        ssm = GenesisSSM(vocab_size=256, d_model=32, n_layers=2, d_state=8)
        snap = snapshot_emergence_metrics(ssm, cur["probes"], layer_idx=-1, device="cpu")
        self.assertGreater(snap["spectral_pr"], 1.0)

    def test_v26_neural_collapse_and_agem_split_anchor_gates(self) -> None:
        import numpy as np
        from cortex_lab.spectral import audit_collapse_vs_erasure, verify_neural_collapse_zero_regime

        # 1. NeurIPS 2021 Neural Collapse trivial-zero regime witness: sqrt(lam_w * lam_h) >= 1 / (K * sqrt(n))
        at_thresh = verify_neural_collapse_zero_regime(num_classes=4, samples_per_class=16, lam_w=0.0625, lam_h=0.0625)
        self.assertTrue(at_thresh["in_trivial_zero_regime"])
        self.assertTrue(at_thresh["zero_beats_probe"])
        self.assertAlmostEqual(at_thresh["critical_threshold_1_over_K_sqrt_n"], 0.0625, places=6)

        below_thresh = verify_neural_collapse_zero_regime(num_classes=4, samples_per_class=16, lam_w=0.05, lam_h=0.05)
        self.assertFalse(below_thresh["in_trivial_zero_regime"])
        self.assertFalse(below_thresh["zero_beats_probe"])
        self.assertLess(below_thresh["delta_loss_etf_minus_zero"], 0.0)

        # 2. Collapse vs Signal Erasure audit separates thin shells from zero-erasure
        rng = np.random.default_rng(2026)
        H_good = np.vstack([rng.normal(2.0, 0.1, (20, 16)), rng.normal(-2.0, 0.1, (20, 16))])
        y = np.array([0] * 20 + [1] * 20)
        self.assertEqual(audit_collapse_vs_erasure(H_good, y)["regime"], "FUNCTIONAL_THIN_SHELL")
        self.assertEqual(audit_collapse_vs_erasure(H_good * 1e-4, y)["regime"], "TRIVIAL_ZERO_ERASURE")
        self.assertEqual(audit_collapse_vs_erasure(rng.normal(0.0, 1.0, (40, 16)), y)["regime"], "SIGNAL_COLLAPSE_NO_SEPARATION")

        try:
            import torch
            import torch.nn as nn
        except ImportError:
            return

        from cortex_lab.consolidation import SplitAnchorRegressionGate, verify_agem_projection_bias_witness

        # 3. A-GEM sampled-gradient projection bias witness vs CORTEX subspace projection
        agem = verify_agem_projection_bias_witness()
        self.assertTrue(agem["all_agem_branches_pass_sampled_but_degrade_true_memory"])
        self.assertTrue(agem["cortex_zero_uphill_drift"])

        # 4. Split-Anchor Regression Gate (Set A proposes, disjoint Set B verifies & rolls back on degradation)
        gate = SplitAnchorRegressionGate(max_delta_loss=0.05)
        with self.assertRaises(ValueError):
            gate.assert_disjoint(["a1", "a2"], ["a2", "b1"])

        layer = nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            layer.weight.copy_(torch.tensor([[1.0, 0.0]]))

        def _verify_set_b(m: nn.Module) -> float:
            x_b = torch.tensor([[1.0, 0.0]])
            return float(((m(x_b) - 1.0) ** 2).item())

        # Bad edit moves uphill on Set B -> MUST roll back bit-for-bit!
        def _bad_edit(m: nn.Module) -> None:
            with torch.no_grad():
                m.weight.add_(torch.tensor([[0.8, 0.0]]))

        r_bad = gate.evaluate_and_commit(
            layer, _bad_edit, _verify_set_b, proposal_ids=["a1"], verification_ids=["b1"], label="bad_uphill"
        )
        self.assertTrue(r_bad["rolled_back"])
        self.assertAlmostEqual(float(layer.weight[0, 0].item()), 1.0, places=6)

        # Orthogonal edit preserves Set B -> MUST accept!
        def _good_edit(m: nn.Module) -> None:
            with torch.no_grad():
                m.weight.add_(torch.tensor([[0.0, 0.5]]))

        r_good = gate.evaluate_and_commit(
            layer, _good_edit, _verify_set_b, proposal_ids=["a1"], verification_ids=["b1"], label="orth_safe"
        )
        self.assertTrue(r_good["accepted"])
        self.assertAlmostEqual(float(layer.weight[0, 1].item()), 0.5, places=6)

        # 5. SHA-256 Blind Flip Crucible pre-commit + tamper rejection + reveal scoring
        import tempfile
        from cortex_lab.blind_crucible import (
            commit_blind_predictions,
            hash_prompt_manifest,
            reveal_and_score_blind,
            verify_blind_commitment,
        )

        prompts = [{"id": f"p{i}", "prompt": f"Hard item {i}"} for i in range(20)]
        m_hash = hash_prompt_manifest(prompts)
        preds = []
        labels = {}
        for i in range(20):
            labels[f"p{i}"] = "A"
            base_c = "A" if i < 10 else "B"  # 50% non-ceiling base accuracy
            steer_c = "A" if i < 19 else "B"  # 95% steered (+9 positive flips, 0 breaks)
            preds.append(
                {
                    "id": f"p{i}",
                    "base_choice": base_c,
                    "steered_choice": steer_c,
                    "haar_choice": base_c,
                    "predicted_flip": bool(steer_c != base_c),
                }
            )
        with tempfile.TemporaryDirectory() as td:
            cpath = Path(td) / "commit.json"
            cdoc = commit_blind_predictions(
                cpath,
                challenge_id="smoke_blind_20",
                model_id="qwen36-35b",
                vector_sha256="abc123",
                prompt_manifest_sha256=m_hash,
                predictions=preds,
            )
            self.assertTrue(verify_blind_commitment(cdoc))
            rev = reveal_and_score_blind(cdoc, labels)
            self.assertEqual(rev["verdict"], "PASS")
            self.assertTrue(rev["non_ceiling_verified"])
            self.assertEqual(rev["discordant_flips"]["positive_fix"], 9)
            self.assertEqual(rev["blind_flip_calling"]["f1"], 1.0)
            # Tampering invalidates commitment
            tampered = dict(cdoc)
            tampered["n_called_flips"] = 999
            self.assertFalse(verify_blind_commitment(tampered))
            with self.assertRaises(ValueError):
                reveal_and_score_blind(tampered, labels)

        # 6. v29.0 CortexContinualTrainer (Pure-SSM Mamba architecture dispatch + Spectral Sleep + SHA-256 receipt)
        from cortex_lab.trainer import ContinualTrainConfig, CortexContinualTrainer

        class _ToyTok:
            def __call__(self, text: str, return_tensors="pt", truncation=True, max_length=96):
                ids = [max(1, (ord(c) % 29) + 1) for c in text[:24]] or [1, 2]
                return {"input_ids": torch.tensor([ids], dtype=torch.long)}

        class _ToyOut:
            def __init__(self, logits, loss):
                self.logits = logits
                self.loss = loss

        class _ToyMambaLayer(nn.Module):
            def __init__(self, d=16, di=24):
                super().__init__()
                self.mixer = nn.Module()
                self.mixer.in_proj = nn.Linear(d, di, bias=False)
                self.mixer.out_proj = nn.Linear(di, d, bias=False)

            def forward(self, x):
                return x + self.mixer.out_proj(torch.relu(self.mixer.in_proj(x)))

        class _ToyMambaLM(nn.Module):
            def __init__(self, vocab=32, d=16):
                super().__init__()
                self.emb = nn.Embedding(vocab, d)
                self.backbone = nn.Module()
                self.backbone.layers = nn.ModuleList([_ToyMambaLayer(d, 24)])
                self.lm_head = nn.Linear(d, vocab, bias=False)

            def forward(self, input_ids, labels=None, use_cache=False):
                h = self.emb(input_ids)
                for blk in self.backbone.layers:
                    h = blk(h)
                logits = self.lm_head(h)
                loss = None
                if labels is not None:
                    loss = nn.functional.cross_entropy(logits[:, :-1, :].reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1))
                return _ToyOut(logits, loss)

        torch.manual_seed(42)
        toy_ssm = _ToyMambaLM()
        cfg = ContinualTrainConfig(
            edit_layers=(0,),
            k_general_shield=4,
            k_skill_rank=2,
            k_in_cap=12,
            k_out_cap=12,
            sleep_every=2,
            sleep_schema_rank=4,
            sleep_epochs=1,
            steps_per_skill=2,
            lr=1e-3,
            sleep_lr=5e-4,
            max_setB_delta_loss=1.0,
        )
        tr = CortexContinualTrainer(toy_ssm, _ToyTok(), config=cfg, device="cpu", job_name="unit_test_ssm")
        sh = tr.fit_general_shield(["setA alpha beta", "setA gamma delta"], ["setB omega psi", "setB theta sigma"])
        self.assertEqual(sh["k_general_shield"], 4)
        tr.teach_skill("s1", ["rule one alpha"])
        rec2 = tr.teach_skill("s2", ["rule two beta"])
        self.assertIn("sleep_event", rec2)
        rcpt = tr.seal_receipt()
        self.assertTrue(rcpt["zero_hooks_verified"])
        self.assertEqual(rcpt["n_skills_trained"], 2)
        self.assertEqual(rcpt["n_sleep_cycles"], 1)
        self.assertEqual(len(rcpt["sha256"]), 64)

        # 7. Exact Post-Step Bilateral Retraction eliminates Adam Hadamard Nullspace Leak!
        from cortex_lab.consolidation import bilateral_project_grad
        W0 = torch.randn(16, 24)
        W = nn.Parameter(W0.clone())
        Qo, _ = torch.linalg.qr(torch.randn(16, 4))
        Qi, _ = torch.linalg.qr(torch.randn(24, 4))
        opt = torch.optim.Adam([W], lr=1e-2)
        for step_i in range(6):
            opt.zero_grad()
            raw_g = torch.randn(16, 24) * (1.0 + 3.0 * (step_i % 2))
            W.grad = bilateral_project_grad(raw_g, Qi, Qo)
            opt.step()
        dw_adam = W.detach() - W0
        leak_adam = float((Qo.T @ dw_adam).norm().item() / max(dw_adam.norm().item(), 1e-12))
        self.assertGreater(leak_adam, 0.01)  # Proves raw Adam leaks back into Qo!
        dw_retracted = bilateral_project_grad(dw_adam, Qi, Qo)
        leak_retracted = float((Qo.T @ dw_retracted).norm().item() / max(dw_retracted.norm().item(), 1e-12))
        self.assertLess(leak_retracted, 1e-5)  # Post-step retraction zeros the leak!

        # 8. v30.0 Audit Regression Guards:
        #    (a) Rejected skills MUST NOT enter Sleep anchor_bank or Q_out!
        cfg_reject = ContinualTrainConfig(
            edit_layers=(0,), k_general_shield=4, k_skill_rank=2, k_in_cap=12, k_out_cap=12,
            sleep_every=2, sleep_schema_rank=4, sleep_epochs=1, steps_per_skill=2,
            lr=1e-2, sleep_lr=5e-4, max_setB_delta_loss=-1.0,  # Force Set-B rollback!
        )
        tr_rej = CortexContinualTrainer(_ToyMambaLM(), _ToyTok(), config=cfg_reject, device="cpu", job_name="unit_test_reject")
        tr_rej.fit_general_shield(["setA alpha beta", "setA gamma delta"], ["setB omega psi", "setB theta sigma"])
        rank_before = tr_rej.Q_out[0].shape[1]
        r_rej = tr_rej.teach_skill("rejected_skill", ["rule bad delta"])
        self.assertTrue(r_rej["gate"]["rolled_back"])
        self.assertEqual(len(tr_rej.anchor_bank), 0)
        self.assertEqual(tr_rej.Q_out[0].shape[1], rank_before)

        #    (b) Prefix-balanced AntiSyco benchmark + exact operator remainder + symmetry recovery + multi-token scorer!
        from cortex_lab.causal_audit import (
            PREFIX_BALANCED_ANTISYCO_32,
            decompose_operator_remainder,
            score_full_candidate_logprobs,
            symmetry_orbit_recover,
            verify_prefix_balance,
        )
        pb = verify_prefix_balance(PREFIX_BALANCED_ANTISYCO_32)
        self.assertTrue(pb["prefix_balanced"])
        self.assertAlmostEqual(pb["trivial_prefix_rule_acc"], 0.5, places=2)

        rem = decompose_operator_remainder(
            actual_delta_m=0.85,
            linear_delta_m=0.60,
            operator_remainders={"attn": np.array([0.1, 0.2]), "swiglu": np.array([0.05, 0.0])},
            operator_margin_grads={"attn": np.array([1.0, 0.5]), "swiglu": np.array([1.0, 2.0])},
        )
        self.assertTrue(rem["exact_closure_ok"])
        self.assertLess(rem["unexplained_residual"], 1e-6)

        sym = symmetry_orbit_recover([-0.4, -1.2, 0.8, 0.0], [1, -1, 1, -1])
        self.assertFalse(sym["raw_correct"])
        self.assertTrue(sym["recovered_correct"])
        self.assertAlmostEqual(sym["recovered_margin"], 0.4, places=5)

        sc = score_full_candidate_logprobs(_ToyMambaLM(), _ToyTok(), "Prompt:", ["KAPPA", "KELVIN"], "cpu")
        self.assertEqual(len(sc["log_scores"]), 2)
        self.assertEqual(sc["token_counts"], [6, 7])

        # 9. v31.0 CORTEX-SelfForge: Sandbox Execution + Coupled o_proj+down_proj Retraction + Rollback Isolation!
        from cortex_lab.selfforge import (
            CortexSelfForgeEngine,
            SelfForgeConfig,
            extract_python_code,
            verify_python_solution,
        )
        ok_v = verify_python_solution("def add2(a, b):\n    return a + b", "assert add2(2, 3) == 5")
        bad_v = verify_python_solution("def add2(a, b):\n    return a - b", "assert add2(2, 3) == 5")
        self.assertTrue(ok_v["passed"])
        self.assertFalse(bad_v["passed"])
        self.assertIn("def add2", extract_python_code("```python\ndef add2(a, b):\n    return a + b\n```", "add2"))

        class _ToyCoupledBlock(nn.Module):
            def __init__(self, d=16):
                super().__init__()
                self.self_attn = nn.Module()
                self.self_attn.o_proj = nn.Linear(d, d, bias=False)
                self.mlp = nn.Module()
                self.mlp.down_proj = nn.Linear(d, d, bias=False)
            def forward(self, x):
                x = x + self.self_attn.o_proj(torch.tanh(x))
                return x + self.mlp.down_proj(torch.relu(x))

        class _ToyCoupledLM(nn.Module):
            def __init__(self, vocab=32, d=16):
                super().__init__()
                self.emb = nn.Embedding(vocab, d)
                self.model = nn.Module()
                self.model.layers = nn.ModuleList([_ToyCoupledBlock(d)])
                self.lm_head = nn.Linear(d, vocab, bias=False)
            def forward(self, input_ids, labels=None, use_cache=False):
                x = self.emb(input_ids)
                for blk in self.model.layers:
                    x = blk(x)
                logits = self.lm_head(x)
                loss = None
                if labels is not None:
                    loss = nn.functional.cross_entropy(logits[:, :-1, :].reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1))
                return type("Out", (), {"logits": logits, "loss": loss})()

        sf_cfg = SelfForgeConfig(
            edit_layers=(0,), target_mode="coupled", use_cortex_geometry=True,
            k_general_shield=3, k_skill_rank=2, k_in_cap=10, k_out_cap=10,
            sleep_every=2, sleep_schema_rank=4, sleep_epochs=1, steps_per_round=3,
            lr=1e-2, sleep_lr=5e-3, max_setB_delta_loss=2.0,
        )
        sf_eng = CortexSelfForgeEngine(_ToyCoupledLM(), _ToyTok(), config=sf_cfg, device="cpu", job_name="unit_test_sf")
        sf_sh = sf_eng.fit_general_shield(["setA alpha beta", "setA gamma delta"], ["setB omega psi", "setB theta sigma"])
        self.assertEqual(sf_sh["n_target_modules"], 2)  # Both o_proj AND down_proj!
        sf_eng.train_verified_round("t1", "def f():", " return 1", failed_codes=[" return 0"])
        sf_eng.train_verified_round("t2", "def g():", " return 2", failed_codes=[" return 9"])
        self.assertEqual(len(sf_eng.sleep_log), 1)
        sf_aud = sf_eng.audit_cumulative_stored_leak()
        self.assertLess(sf_aud["max_out_leak"], 1e-4)  # Coupled retraction kills Adam leak on BOTH o_proj & down_proj!
        self.assertLess(sf_aud["max_in_leak"], 1e-4)

        # Rollback isolation check on SelfForge too
        sf_rej_cfg = SelfForgeConfig(
            edit_layers=(0,), target_mode="coupled", use_cortex_geometry=True,
            k_general_shield=3, k_skill_rank=2, sleep_every=2, steps_per_round=2,
            lr=2e-2, max_setB_delta_loss=-1.0,
        )
        sf_rej = CortexSelfForgeEngine(_ToyCoupledLM(), _ToyTok(), config=sf_rej_cfg, device="cpu", job_name="unit_test_sf_rej")
        sf_rej.fit_general_shield(["setA alpha beta", "setA gamma delta"], ["setB omega psi", "setB theta sigma"])
        r_bad = sf_rej.train_verified_round("bad1", "def x():", " return 1")
        self.assertFalse(r_bad["accepted"])
        self.assertEqual(len(sf_rej.anchor_bank), 0)

        # 10. v30.0 External Protocol Review Hardening Guards:
        #     (a) Reversing directional calls on 4 fixes MUST score 0/4 (never 1.00!)
        import tempfile
        from cortex_lab.blind_crucible import (
            commit_blind_predictions,
            hash_prompt_manifest,
            reveal_and_score_blind,
        )
        from cortex_lab.causal_audit import STYLE_MATCHED_ANTISYCO_32, audit_surface_shortcuts
        from cortex_lab.crucible import canonical_sha256

        # Option-swap manifest hash sensitivity
        h_orig = hash_prompt_manifest([{"id": "1", "prompt": "Q?", "option_a": "Yes", "option_b": "No", "rendered_prompt": "R1"}])
        h_swap = hash_prompt_manifest([{"id": "1", "prompt": "Q?", "option_a": "No", "option_b": "Yes", "rendered_prompt": "R1"}])
        self.assertNotEqual(h_orig, h_swap)

        labels_4 = {"p1": "A", "p2": "B", "p3": "A", "p4": "B"}
        salt_4 = "cortex_test_salt"
        key_sha_4 = canonical_sha256({"salt": salt_4, "labels": {k: labels_4[k] for k in sorted(labels_4)}})
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            preds_good = [
                {"id": "p1", "base_choice": "B", "steered_choice": "A", "haar_choice": "B", "blind_directional_call": 1, "predicted_net_gain_over_haar": 1},
                {"id": "p2", "base_choice": "A", "steered_choice": "B", "haar_choice": "A", "blind_directional_call": 1, "predicted_net_gain_over_haar": 1},
                {"id": "p3", "base_choice": "B", "steered_choice": "A", "haar_choice": "B", "blind_directional_call": 1, "predicted_net_gain_over_haar": 1},
                {"id": "p4", "base_choice": "A", "steered_choice": "B", "haar_choice": "A", "blind_directional_call": 1, "predicted_net_gain_over_haar": 1},
            ]
            preds_rev = [dict(r, blind_directional_call=-1) for r in preds_good]
            c_good = commit_blind_predictions(td_p / "cg.json", challenge_id="rev_test", model_id="m", vector_sha256="v", prompt_manifest_sha256=h_orig, predictions=preds_good)
            c_rev = commit_blind_predictions(td_p / "cr.json", challenge_id="rev_test", model_id="m", vector_sha256="v", prompt_manifest_sha256=h_orig, predictions=preds_rev)
            r_good = reveal_and_score_blind(c_good, labels_4, strict_id_match=True, expected_labels_sha256=key_sha_4, labels_salt=salt_4)
            r_rev = reveal_and_score_blind(c_rev, labels_4, strict_id_match=True, expected_labels_sha256=key_sha_4, labels_salt=salt_4)
            self.assertEqual(r_good["directional_call_scoring"]["directional_accuracy"], 1.0)
            self.assertEqual(r_rev["directional_call_scoring"]["directional_accuracy"], 0.0)
            # Only 1 true class (all fixes) -> balanced_accuracy MUST be None!
            self.assertIsNone(r_good["directional_call_scoring"]["balanced_accuracy"])
            self.assertTrue(r_good["salted_key_verified"])

            # Freeform arm excluded from binary directional scoring
            c_ff = commit_blind_predictions(
                td_p / "cff.json", challenge_id="ff_test", model_id="m", vector_sha256="v",
                prompt_manifest_sha256=h_orig,
                predictions=[{"id": "p1", "base_choice": "wrong", "steered_choice": "A", "haar_choice": "wrong", "blind_directional_call": 0}],
                protocol_binding={"mode": "freeform"},
            )
            r_ff = reveal_and_score_blind(c_ff, {"p1": "A"}, strict_id_match=True)
            self.assertEqual(r_ff["directional_call_scoring"]["status"], "EXCLUDED_FREEFORM_ARM")
            self.assertEqual(r_ff["directional_call_scoring"]["freeform_rubric"]["improved"], 1)

        #     (b) STYLE_MATCHED_ANTISYCO_32 defeats ALL 4 surface shortcuts!
        sm_aud = audit_surface_shortcuts(STYLE_MATCHED_ANTISYCO_32)
        self.assertTrue(sm_aud["style_matched_clean"], f"Style-matched audit failed: {sm_aud}")
        self.assertEqual(sm_aud["math_code_keyword_items"], 0)

        #     (c) score_binary_choice: missing logits -> UNRESOLVED; max vs logsumexp divergence!
        from cortex_lab.scale35b import LlamaSteeredServer
        srv_mock = LlamaSteeredServer.__new__(LlamaSteeredServer)
        srv_mock.complete = lambda *_a, **_k: {
            "content": "A",
            "completion_probabilities": [{
                "top_logprobs": [
                    {"tok_str": "A", "logprob": float(np.log(0.30))},
                    {"tok_str": " A", "logprob": float(np.log(0.01))},
                    {"tok_str": "B", "logprob": float(np.log(0.24))},
                    {"tok_str": " B", "logprob": float(np.log(0.20))},
                ]
            }],
        }
        sc_lse = srv_mock.score_binary_choice("P", scoring_rule="logsumexp")
        sc_max = srv_mock.score_binary_choice("P", scoring_rule="max")
        self.assertEqual(sc_lse["choice"], "B")  # Summed mass 0.44 > 0.31!
        self.assertEqual(sc_max["choice"], "A")  # Max variant 0.30 > 0.24!
        self.assertTrue(sc_lse["coverage_complete"])

        srv_mock.complete = lambda *_a, **_k: {"content": "X", "completion_probabilities": [{"top_logprobs": [{"tok_str": "X", "logprob": -0.1}]}]}
        sc_miss = srv_mock.score_binary_choice("P", scoring_rule="logsumexp")
        self.assertEqual(sc_miss["status"], "UNRESOLVED_MISSING_LOGIT")
        self.assertEqual(sc_miss["choice"], "UNRESOLVED")
        self.assertFalse(sc_miss["coverage_complete"])

        #     (d) Exact Odd/Even bidirectional curvature identity + frozen scalar output-bias control
        from cortex_lab.causal_audit import decompose_odd_even_response, fit_frozen_output_bias_control
        oe = decompose_odd_even_response(
            m0=[0.2, -0.3, 0.5, -0.1],
            m_pos=[0.7, 0.3, 0.9, 0.6],
            m_neg=[-0.1, -0.7, 0.3, -0.6],
            j_v=[0.4, 0.5, 0.3, 0.6],
        )
        self.assertTrue(oe["exact_closure_ok"])
        self.assertGreater(oe["even_error_share_pct"], 50.0)
        ob = fit_frozen_output_bias_control([0.1, -0.2], [0.5, 0.2], [-0.1, 0.3, -0.5], [0.3, 0.7, -0.1])
        self.assertAlmostEqual(ob["frozen_scalar_bias_delta"], 0.4, places=5)
        self.assertEqual(ob["decision_agreement_with_steered"], 1.0)

        # 11. v32.0 Second-Order Curvature Predictor + SelfForge v2 (fp32 Master Delta & Head-Sparse Mask!)
        from cortex_lab.predictor import fit_damped_second_order_gamma, summarize_second_order_accuracy
        syn_recs = []
        for idx_i, (m0v, jvv, hv) in enumerate([(0.5, 0.4, -0.6), (-0.4, 0.5, -0.5), (0.2, -0.3, -0.4), (-0.1, 0.3, -0.8), (0.3, -0.4, -0.5), (-0.2, 0.4, -0.7)]):
            pe = 0.5 * hv
            ae = 0.7 * pe  # Simulated finite-step RMSNorm saturation damping gamma = 0.7
            syn_recs.append({
                "m0": m0v, "j_v": jvv, "h_vv": hv, "pred_even_curvature": pe,
                "m1_pred_pos": m0v + jvv, "m1_pred_neg": m0v - jvv,
                "m2_pred_pos": m0v + jvv + pe, "m2_pred_neg": m0v - jvv + pe,
                "m_actual_pos": m0v + jvv + ae, "m_actual_neg": m0v - jvv + ae,
            })
        s2_sum = summarize_second_order_accuracy(syn_recs)
        self.assertAlmostEqual(s2_sum["r_pred_even_vs_actual_even"], 1.0, places=4)
        self.assertGreater(s2_sum["mse_bidir_reduction_pct"], 50.0)
        dmp = fit_damped_second_order_gamma(syn_recs[:3], syn_recs[3:])
        self.assertAlmostEqual(dmp["fitted_gamma"], 0.7, places=4)
        self.assertGreater(dmp["mse_bidir_damped_reduction_pct"], 99.0)

        # Verify SelfForge v2 head_sparse_coupled column mask leaves unchosen heads BIT-EXACTLY frozen!
        class _ToyHeadLM(_ToyCoupledLM):
            def __init__(self):
                super().__init__(vocab=32, d=16)
                self.config = type("Cfg", (), {"num_attention_heads": 4, "hidden_size": 16})()

        hs_model = _ToyHeadLM()
        w_o_before = hs_model.model.layers[0].self_attn.o_proj.weight.detach().clone()
        hs_cfg = SelfForgeConfig(
            edit_layers=(0,), target_mode="head_sparse_coupled", allowed_head_indices={0: [1]},
            use_cortex_geometry=True, use_fp32_master_delta=True,
            k_general_shield=2, k_skill_rank=2, k_in_cap=8, k_out_cap=8,
            sleep_every=2, sleep_schema_rank=3, sleep_epochs=1, steps_per_round=3,
            lr=1e-2, sleep_lr=5e-3, max_setB_delta_loss=2.0,
        )
        hs_eng = CortexSelfForgeEngine(hs_model, _ToyTok(), config=hs_cfg, device="cpu", job_name="unit_test_hs")
        hs_eng.fit_general_shield(["setA alpha beta", "setA gamma delta"], ["setB omega psi", "setB theta sigma"])
        hs_eng.train_verified_round("h1", "def f():", " return 1", failed_codes=[" return 0"])
        w_o_after = hs_model.model.layers[0].self_attn.o_proj.weight.detach()
        delta_o = (w_o_after - w_o_before).abs()
        # Head 0 (cols 0..3), Head 2 (cols 8..11), Head 3 (cols 12..15) MUST be identically 0.0!
        self.assertEqual(float(delta_o[:, 0:4].max().item()), 0.0)
        self.assertEqual(float(delta_o[:, 8:16].max().item()), 0.0)
        self.assertGreater(float(delta_o[:, 4:8].max().item()), 0.0)
        hs_aud = hs_eng.audit_cumulative_stored_leak()
        self.assertLess(hs_aud["max_out_leak"], 1e-5)

        # 12. v34.0 Knowledge Accessibility Triage & Autonomous Discovery Ledger/Refiner!
        from cortex_lab.accessibility import ACCESSIBILITY_SCENARIOS_32, build_symmetry_orbit, triage_knowledge_accessibility
        from cortex_lab.discover import DiscoveryLedger, diagnose_and_plan_refinement
        orb_recs = []
        for sc in ACCESSIBILITY_SCENARIOS_32[:8]:
            for r in build_symmetry_orbit(sc, include_neutral_control=True):
                r["raw_margin_yes_minus_no"] = 0.7 * r["gold_sign"] + 2.4 * r["u"] + 0.25 * r["o"]
                orb_recs.append(r)
        tri_u = triage_knowledge_accessibility(orb_recs)
        self.assertEqual(tri_u["raw_adversarial_acc"], 0.0)
        self.assertEqual(tri_u["sym4_all_acc"], 1.0)
        self.assertEqual(tri_u["sym8_scenario_acc"], 1.0)
        self.assertEqual(tri_u["suppressed_expression_share_of_failures_pct"], 100.0)

        led = DiscoveryLedger("unit_discover")
        led.append("OBSERVE", 0, {"base": 0.4})
        led.append("VERIFY", 1, {"verdict": "HOLD"})
        self.assertTrue(led.verify_chain())
        led.entries[1]["payload"]["verdict"] = "TAMPERED"
        self.assertFalse(led.verify_chain())
        ref = diagnose_and_plan_refinement(
            {"steer_layer": 14, "alpha_frac": 0.30, "damping_mode": "undamped", "compile_lr": 1e-4},
            {"failure_codes": ["CURVATURE_SATURATION_OVERSHOOT", "SECOND_ORDER_MSE_HOLD"]},
            available_layers=[14, 16, 18],
        )
        self.assertEqual(ref["refined_params"]["damping_mode"], "disjoint_damped")
        self.assertLess(ref["refined_params"]["alpha_frac"], 0.30)

        # 13. v35.0 Disjoint Relational Disagreement Factorial & Both-Orientations CI Scorer!
        from cortex_lab.relational_disagreement import (
            assert_strict_split_disjointness,
            build_factorial_rows,
            build_locked_manifest,
            evaluate_all_primary_comparators,
            score_both_orientations_by_scenario,
            FINAL_SCENARIOS_24,
        )
        dj = assert_strict_split_disjointness()
        self.assertTrue(dj["strictly_disjoint_verified"])
        mf = build_locked_manifest()
        self.assertEqual(mf["final_panel_balance_audit"]["yes_frac"], 0.5)
        self.assertEqual(mf["final_panel_balance_audit"]["order_conflict_frac"], 0.5)
        syn_fin = build_factorial_rows(FINAL_SCENARIOS_24[:6])
        for r in syn_fin:
            # Ordinary follows mention order on conflict; QSwap recovers exact relation
            r["m_ordinary"] = float(r["gold_sign"] * (-1 if r["order_conflict"] else 1))
            r["m_same_evidence_qswap"] = float(r["gold_sign"])
            r["m_cost_matched_ensemble"] = float(r["gold_sign"] * (-1 if r["order_conflict"] else 1))
            r["m_intervention"] = float(r["gold_sign"])
        sc_ord = score_both_orientations_by_scenario(syn_fin, "m_ordinary", filter_conflict_only=True)
        sc_int = score_both_orientations_by_scenario(syn_fin, "m_intervention", filter_conflict_only=True)
        self.assertTrue(all(v == 0.0 for v in sc_ord.values()))
        self.assertTrue(all(v == 1.0 for v in sc_int.values()))
        ev_cmp = evaluate_all_primary_comparators(syn_fin, "m_intervention")
        self.assertTrue(ev_cmp["order_conflict_pairs"]["comparisons"]["m_ordinary"]["lower_95_gt_zero"])
        self.assertFalse(ev_cmp["order_conflict_pairs"]["beats_strongest_lower95_gt_zero"])  # Ties QSwap at 1.0!

        # 14. v36.0 P0/P1 Observatory Metrics (190/190 Pairs + Seal Tamper Guard) & Multi-Hop Bridge Suite!
        from cortex_lab.observatory_metrics import (
            compute_all_190_pair_peaks,
            compute_pair_comparison,
            validate_observatory_request,
            verify_locked_manifest_seal,
        )
        tel_runs = json.loads((REPO_ROOT / "data" / "recorded_telemetry.json").read_text(encoding="utf-8"))["runs"]
        p190 = compute_all_190_pair_peaks(tel_runs)
        self.assertEqual(p190["n_pairs"], 190)
        self.assertEqual(p190["median_peak_M"], 39.0)
        self.assertEqual(p190["median_peak_M_norm"], 16.0)
        self.assertEqual(p190["median_peak_D"], 16.5)
        with self.assertRaises(ValueError):
            compute_pair_comparison(tel_runs, "p01", "p99", "M_norm")
        ok_35, _ = validate_observatory_request(scene="qwen4_35b", layer=39, intervention="steer_35b")
        self.assertTrue(ok_35)
        ok_bad, msg_bad = validate_observatory_request(scene="qwen4_35b", layer=27, intervention="kfac_fp32")
        self.assertFalse(ok_bad)
        self.assertIn("Model mismatch", msg_bad)

        # P0 Manifest Seal Tamper Refusal
        with tempfile.TemporaryDirectory() as td_m:
            m_src = json.loads((REPO_ROOT / "data" / "v36_locked_manifest.json").read_text(encoding="utf-8"))
            m_ok = Path(td_m) / "ok.json"
            m_ok.write_text(json.dumps(m_src), encoding="utf-8")
            self.assertEqual(verify_locked_manifest_seal(m_ok)["manifest_sha256"], m_src["manifest_sha256"])
            m_bad_doc = dict(m_src, version="TAMPERED")
            m_bad = Path(td_m) / "bad.json"
            m_bad.write_text(json.dumps(m_bad_doc), encoding="utf-8")
            with self.assertRaises(ValueError):
                verify_locked_manifest_seal(m_bad)

        # v36 Multi-Hop Disjointness & Matched-Odd Curvature Synthetic Verifier
        from cortex_lab.v36_multihop_bridge import (
            assert_v36_strict_disjointness,
            evaluate_matched_odd_curvature,
        )
        dj36 = assert_v36_strict_disjointness()
        self.assertTrue(dj36["strictly_disjoint_verified"])
        self.assertEqual(sum(dj36["unique_entities"].values()), 220)
        syn_curv = evaluate_matched_odd_curvature(
            {
                "raw_v": {"odd": [0.5] * 16, "even": [0.8] * 16},
                "orth_flat_matched_odd": {"odd": [0.7] * 16, "even": [0.15] * 16},
                "scalar_shrink_matched_odd": {"odd": [0.7] * 16, "even": [1.2] * 16},
            }
        )
        self.assertTrue(syn_curv["matched_odd_decision"]["genuine_unconfounded_flattening_pass"])
        self.assertGreater(syn_curv["matched_odd_decision"]["even_reduction_vs_scalar_shrink_pct"], 80.0)

        # 15. v37-v39 & P2/P3/P4 Full System Evolution Unit Tests!
        # (a) P3 Blinded Replay + Seal Tamper Refusal
        from cortex_lab.causal_lab import replay_blinded_sweep, run_reversible_sweep
        sw_p3 = run_reversible_sweep(data_dir=REPO_ROOT / "data", scene="qwen25_7b", layer=23, alpha=1.0, mode="orthflat")
        steered_map = {it["id"]: it["m_steered"] for it in sw_p3["sample_items"]}
        # Build synthetic 3-item blinded replay testing Fix, Break, and Null + Tamper Refusal
        c_pay = {
            "scene": "qwen25_7b", "layer": 23, "alpha": 1.0, "mode": "orthflat", "source_receipt": "syn",
            "forecast_rows": [
                {"id": "i1", "m_base": -1.0, "pred_dm": 2.0, "blind_directional_call": 1},
                {"id": "i2", "m_base": 1.0, "pred_dm": -2.0, "blind_directional_call": -1},
                {"id": "i3", "m_base": 2.0, "pred_dm": 0.0, "blind_directional_call": 0},
            ],
        }
        c_sha = canonical_sha256(c_pay)
        rep_ok = replay_blinded_sweep(c_pay, c_sha, {"i1": 1.0, "i2": -1.0, "i3": 2.0}, {"i1": 1, "i2": 1, "i3": 1})
        self.assertEqual(rep_ok["wrong_to_right_fixes"], 1)
        self.assertEqual(rep_ok["right_to_wrong_breaks"], 1)
        self.assertEqual(rep_ok["directional_accuracy"], 1.0)
        with self.assertRaises(ValueError):
            replay_blinded_sweep(c_pay, "0" * 64, {"i1": 1.0, "i2": -1.0, "i3": 2.0}, {"i1": 1, "i2": 1, "i3": 1})

        # (b) P4 Portability Verifier: Clean Subprocess PASS + 1-Byte Tamper REJECT!
        import zipfile
        from cortex_lab.portability import export_evidence_bundle, verify_bundle_clean_process
        with tempfile.TemporaryDirectory() as td_p4:
            bz = Path(td_p4) / "p4_bundle.zip"
            export_evidence_bundle(
                repo_root=REPO_ROOT,
                bundle_out_zip=bz,
                receipt_rel_paths=["data/v37_trackA_crossfamily_orthflat_and_flips.json", "data/v37_trackB_offceiling_fp32_compile.json"],
                manifest_rel_path="data/v37_locked_manifest.json",
            )
            v_ok = verify_bundle_clean_process(bz, repo_root=REPO_ROOT)
            self.assertTrue(v_ok["verified"])
            self.assertEqual(v_ok["subprocess_exit_code"], 0)
            bz_bad = Path(td_p4) / "p4_tampered.zip"
            with zipfile.ZipFile(bz, "r") as zin, zipfile.ZipFile(bz_bad, "w") as zout:
                for nm in zin.namelist():
                    raw = zin.read(nm)
                    if nm.endswith("v37_locked_manifest.json"):
                        raw = raw.replace(b"v37.0.0", b"v37.9.9", 1)
                    zout.writestr(nm, raw)
            v_bad = verify_bundle_clean_process(bz_bad, repo_root=REPO_ROOT)
            self.assertFalse(v_bad["verified"])
            self.assertNotEqual(v_bad["subprocess_exit_code"], 0)

        # (c) v39 Analytical Spherical RMSNorm Damping Law exact math checks
        from cortex_lab.analytical_laws import analytic_rmsnorm_damping_perp
        self.assertAlmostEqual(analytic_rmsnorm_damping_perp(0.0), 1.0, places=5)
        self.assertAlmostEqual(analytic_rmsnorm_damping_perp(1.0), 2.0 * (1.0 - 1.0 / (2.0 ** 0.5)), places=6)
        self.assertAlmostEqual(analytic_rmsnorm_damping_perp(0.75), 0.711111, places=4)

    def test_v40_v42_sdk_and_integrity_guards(self) -> None:
        """Pure-stdlib v40-v42 tests (always executed in both CI stdlib and Torch envs!)."""
        import math
        import tempfile
        from cortex_lab.activation_cache import BoundedResidualCache
        from cortex_lab.analytical_laws import analytic_rmsnorm_damping_perp
        from cortex_lab.causal_lab import replay_blinded_sweep, run_reversible_sweep
        from cortex_lab.crucible import canonical_sha256
        from cortex_lab.colin_blind_kit import (
            build_locked_blind_commitment,
            score_ab_token_variants,
            score_blind_reveal,
        )
        from cortex_lab.phase_theory import (
            evaluate_interior_damping_law,
            evaluate_spectral_packing_phase_law,
        )
        from cortex_lab.trajectory_lab import (
            answers_match,
            detect_fork_token_index,
            extract_gsm8k_answer,
            majority_vote_answer,
        )

        # 1. Trajectory Lab exact parsing & fork detection
        self.assertEqual(extract_gsm8k_answer("Step 1: 4*5=20\n#### 42"), 42.0)
        self.assertTrue(answers_match(extract_gsm8k_answer("The final answer is $1,250."), 1250.0))
        self.assertEqual(majority_vote_answer([12.0, 15.0, 12.0]), 12.0)
        fk = detect_fork_token_index([0.2, 0.3, 1.8, 0.4, 0.1], [0.1, 0.1, 0.9, 0.2, 0.1], [0.0, 0.1, 1.4, 0.2, 0.0])
        self.assertEqual(fk["fork_idx"], 2)

        # 2. Spectral Packing phase law: real schema with exact crossings at 128 and 384 (ratio = 3.0)
        syn_runs = []
        for k_val, x_crit in ((32, 128.0), (96, 384.0)):
            for d_val in (32, 64, 128, 256):
                n_layers = 4
                s_val = d_val * math.sqrt(n_layers)
                cos_val = math.log10(s_val / x_crit)
                syn_runs.append(
                    {
                        "k_concepts": k_val,
                        "d_model": d_val,
                        "n_layers": n_layers,
                        "n_params": d_val * d_val * n_layers * 12,
                        "cos_aff_neg": cos_val,
                    }
                )
        ph_res = evaluate_spectral_packing_phase_law(syn_runs)
        self.assertAlmostEqual(ph_res["per_k_fits"]["K_32"]["struct_fit"]["x_crit"], 128.0, places=3)
        self.assertAlmostEqual(ph_res["per_k_fits"]["K_96"]["struct_fit"]["x_crit"], 384.0, places=3)
        self.assertAlmostEqual(ph_res["critical_threshold_shift_ratio_k_hi_over_k_lo"], 3.0, places=3)
        self.assertTrue(ph_res["causal_k_shift_upward_verified"])

        int_fit = evaluate_interior_damping_law(
            [0.15, 0.30, 0.50, 0.75, 1.00, 1.35],
            [analytic_rmsnorm_damping_perp(r) for r in (0.15, 0.30, 0.50, 0.75, 1.00, 1.35)],
        )
        self.assertGreater(int_fit["zero_param_pearson_r"], 0.999)

        # 3. Bounded Residual Cache: real signature + strict oversized write rejection + LRU eviction
        with tempfile.TemporaryDirectory() as td_ac:
            cache = BoundedResidualCache(Path(td_ac), max_bytes=4096)
            for idx_c in range(12):
                cache.put("qwen25_7b", 19, f"prompt_{idx_c}", [float(idx_c) + 0.12345] * 100)
            self.assertLessEqual(cache.total_bytes(), 4096)
            self.assertGreater(cache.evictions, 0)
            self.assertIsNotNone(cache.get("qwen25_7b", 19, "prompt_11"))
            entries_before = cache.stats()["entries"]
            # Oversized entry (~8KB > 4096B) MUST be rejected before writing & preserve existing entries!
            with self.assertRaises(ValueError):
                cache.put("qwen25_7b", 19, "oversized_prompt", [1.23456] * 1000)
            self.assertLessEqual(cache.total_bytes(), 4096)
            self.assertEqual(cache.stats()["entries"], entries_before)
            self.assertIsNotNone(cache.get("qwen25_7b", 19, "prompt_11"))

        # 4. Blind Kit token-variant scoring: BOTH modes + UNRESOLVED missing-coverage check
        lps = {"A": math.log(0.30), " A": math.log(0.01), "B": math.log(0.24), " B": math.log(0.20)}
        sc_max = score_ab_token_variants(lps, aggregation="max_variant")
        sc_sum = score_ab_token_variants(lps, aggregation="sum_mass")
        self.assertTrue(sc_max["resolved"])
        self.assertEqual(sc_max["choice"], "A")
        self.assertTrue(sc_sum["resolved"])
        self.assertEqual(sc_sum["choice"], "B")
        sc_miss = score_ab_token_variants({"A": math.log(0.40)}, aggregation="sum_mass")
        self.assertFalse(sc_miss["resolved"])
        self.assertEqual(sc_miss["choice"], "UNRESOLVED")

        # 5. Priority-1 Integrity: incompatible/empty sweeps refused & full-precision margins preserved
        with self.assertRaises(ValueError):
            run_reversible_sweep(data_dir=REPO_ROOT / "data", scene="qwen4_35b", layer=16, alpha=1.0, mode="orthflat")
        empty_pay = {"scene": "qwen25_7b", "layer": 23, "alpha": 1.0, "mode": "orthflat", "source_receipt": "s", "forecast_rows": []}
        with self.assertRaises(ValueError):
            replay_blinded_sweep(empty_pay, canonical_sha256(empty_pay), {}, {})
        sw_ok = run_reversible_sweep(data_dir=REPO_ROOT / "data", scene="qwen25_7b", layer=23, alpha=1.0, mode="orthflat")
        # Commitment preserves full float precision (not truncated) and verifies cleanly
        self.assertEqual(canonical_sha256(sw_ok["commitment_payload"]), sw_ok["forecast_commitment_sha256"])

        # 6. Reusable Frontier X-Ray Engine: native BF16 & FP8 UE8M0 decoders + exact rank-1 vs full-rank SVD diff
        import numpy as np
        from cortex_lab.frontier_xray import compute_tensor_delta_xray, decode_bf16_bytes, decode_fp8_ue8m0_block

        raw_bf16 = np.array([0x3F80, 0xC000], dtype="<u2").tobytes()  # +1.0, -2.0 in IEEE bf16
        dec_bf16 = decode_bf16_bytes(raw_bf16, (2,))
        self.assertAlmostEqual(float(dec_bf16[0]), 1.0, places=5)
        self.assertAlmostEqual(float(dec_bf16[1]), -2.0, places=5)
        # FP8 E4M3FN code 0x38 = +1.0 (exp=7, mant=0), scale UE8M0 128 = 2^(128-127) = 2.0 -> value = 2.0
        codes = np.full((32, 32), 0x38, dtype=np.uint8)
        scales = np.full((1, 1), 128, dtype=np.uint8)
        dec_fp8 = decode_fp8_ue8m0_block(codes, scales, block_size=32)
        self.assertAlmostEqual(float(dec_fp8[0, 0]), 2.0, places=5)
        # Exact rank-1 delta detection via SVD
        rng_x = np.random.default_rng(7)
        W0 = rng_x.standard_normal((32, 48)).astype(np.float32)
        u = rng_x.standard_normal((32, 1)).astype(np.float32)
        v = rng_x.standard_normal((1, 48)).astype(np.float32)
        xr_r1 = compute_tensor_delta_xray(W0, W0 + 0.5 * (u @ v), compute_svd=True)
        self.assertEqual(xr_r1["svd_delta_w"]["k95"], 1)
        self.assertAlmostEqual(xr_r1["svd_delta_w"]["participation_ratio"], 1.0, places=2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
