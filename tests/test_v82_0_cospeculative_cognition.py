"""CORTEX v82.0 (Paper XXIV) Pure-CPU Unit Tests: Zipfian-MoE Speculative Horizon Law & Draft GGUF Auditor."""
from __future__ import annotations

import os
from pathlib import Path

os.environ["HIP_VISIBLE_DEVICES"] = "-1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["ROCR_VISIBLE_DEVICES"] = "-1"

from cortex_lab.moe_speculative_physics import (
    expected_unique_experts,
    fit_zipfian_moe_law_to_observations,
    predict_moe_speculative_speedup,
    solve_optimal_moe_horizon,
    verify_draft_gguf_integrity,
    zipfian_expert_probabilities,
)

REPO = Path(__file__).resolve().parent.parent


def test_zipfian_expert_union_and_crossover_theorem():
    p = zipfian_expert_probabilities(n_experts=256, k_active=8, zipf_s=0.65)
    assert len(p) == 256
    assert abs(float(p.sum()) - 8.0) < 1e-6

    e0 = expected_unique_experts(0, n_experts=256, k_active=8)
    e3 = expected_unique_experts(3, n_experts=256, k_active=8)
    e8 = expected_unique_experts(8, n_experts=256, k_active=8)
    assert abs(e0 - 8.0) < 1e-4
    assert e0 < e3 < e8 < 256.0

    # Parallel block-diffusion DFlash-2 beats autoregressive draft at K=3 on 256E/8A MoE!
    s_diff = predict_moe_speculative_speedup(3, alpha=0.65, draft_mode="dflash2_parallel")
    s_ar = predict_moe_speculative_speedup(3, alpha=0.65, draft_mode="autoregressive")
    assert s_diff["predicted_speedup"] > 1.35
    assert s_ar["predicted_speedup"] < s_diff["predicted_speedup"]

    sol = solve_optimal_moe_horizon(alpha=0.80, n_experts=256, k_active=8, draft_mode="dflash2_parallel")
    assert 2 <= sol["k_star"] <= 6
    assert sol["peak_speedup"] > 1.35


def test_fit_zipfian_law_and_draft_gguf_auditor(tmp_path: Path):
    obs = [
        {"k_draft": 0, "alpha": 0.0, "observed_speedup": 1.00},
        {"k_draft": 2, "alpha": 0.67, "observed_speedup": 1.40},
        {"k_draft": 3, "alpha": 0.58, "observed_speedup": 1.51},
        {"k_draft": 4, "alpha": 0.50, "observed_speedup": 1.38},
        {"k_draft": 6, "alpha": 0.41, "observed_speedup": 1.39},
    ]
    fit = fit_zipfian_moe_law_to_observations(obs, n_experts=256, k_active=8)
    assert fit["ok"] is True
    assert fit["r2"] >= 0.85
    assert fit["predicted_k_star_on_observed"] == 3

    # Invalid magic rejected
    bad = tmp_path / "fake.gguf"
    bad.write_bytes(b"NOPE" + b"\x00" * 16)
    res_bad = verify_draft_gguf_integrity(bad)
    assert res_bad["ok"] is False

    # Valid GGUF magic > 1MB passes & tamper SHA fails
    good = tmp_path / "good.gguf"
    good.write_bytes(b"GGUF\x03\x00\x00\x00" + b"\x01" * (2 * 1024 * 1024))
    res_ok = verify_draft_gguf_integrity(good)
    assert res_ok["ok"] is True
    assert len(res_ok["sha256"]) == 64
    res_tamper = verify_draft_gguf_integrity(good, expected_sha256="0" * 64)
    assert res_tamper["ok"] is False


def test_v82_zero_repo_mixing_and_zero_ai_dashes():
    for fp in (
        REPO / "cortex_lab" / "moe_speculative_physics.py",
        REPO / "scripts" / "run_v82_0_cospeculative_proof.py",
        REPO / "data" / "v82_0_preregistered_targets.json",
    ):
        txt = fp.read_text(encoding="utf-8")
        assert "\u2014" not in txt and "\u2013" not in txt, f"AI dash in {fp.name}"
        assert "import symbioteos" not in txt and "from symbioteos" not in txt, f"Repo mixing in {fp.name}"
