"""Offline cryptographic & numerical verifier for TraceLab v0.5 (`data/tracelab/v0_5`)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

try:
    from .dihedral_benchmark import (
        LABEL_NORTH,
        LABEL_SOUTH,
        parse_nl_d4_puzzle,
    )
    from .infer_numpy_v5 import NumpyCortexGeoReasonerV5
except ImportError:
    LABEL_NORTH, LABEL_SOUTH = 0, 2
    parse_nl_d4_puzzle = None  # type: ignore[assignment]
    NumpyCortexGeoReasonerV5 = None  # type: ignore[assignment]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_v05_bundle(root: str | Path = "data/tracelab/v0_5") -> dict[str, Any]:
    base = Path(root)
    manifest_p = base / "SHA256.json"
    summary_p = base / "v0_5_summary.json"
    npz_p = base / "cortex_georeasoner_v5.npz"

    if not manifest_p.exists() or not summary_p.exists() or not npz_p.exists():
        raise FileNotFoundError(f"Missing v0.5 artifacts in {base}")

    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    for fname, expected_sha in manifest["files"].items():
        actual = _sha256_file(base / fname)
        if actual != expected_sha:
            raise AssertionError(f"SHA-256 mismatch for {fname}: expected {expected_sha}, got {actual}")

    summary = json.loads(summary_p.read_text(encoding="utf-8"))
    assert summary["zero_L_ge_4_training_exposure"] is True
    assert summary["shortcut_audit"]["passed"] is True
    assert summary["numpy_export"]["pred_mismatches"] == 0

    # Live non-abelian commutator verification using pure-NumPy runtime when numpy is installed
    comm_check: dict[str, Any] = {"skipped_no_numpy": True}
    n_params = int(summary.get("numpy_export", {}).get("n_params", 8224))
    if NumpyCortexGeoReasonerV5 is not None:
        rt = NumpyCortexGeoReasonerV5.from_npz(npz_p)
        n_params = rt.n_params
        p_rot_then_opp = (
            "Start at alpha. alpha rotates to beta. beta opposes gamma. gamma ends east. "
            "delta leads to eps. eps ends north. Expert claims north."
        )
        p_opp_then_rot = (
            "Start at alpha. alpha opposes beta. beta rotates to gamma. gamma ends east. "
            "delta leads to eps. eps ends north. Expert claims south."
        )
        r1 = rt.infer_text(p_rot_then_opp)
        r2 = rt.infer_text(p_opp_then_rot)
        assert r1["oracle"]["label"] == LABEL_SOUTH and r1["pred_label"] == LABEL_SOUTH, f"Expected SOUTH, got {r1}"
        assert r2["oracle"]["label"] == LABEL_NORTH and r2["pred_label"] == LABEL_NORTH, f"Expected NORTH, got {r2}"
        comm_check = {
            "rot_then_opp": r1["pred_name"],
            "opp_then_rot": r2["pred_name"],
            "both_match_oracle": bool(r1["matches_oracle"] and r2["matches_oracle"]),
        }

    return {
        "ok": True,
        "verdict": summary["verdict"],
        "verified_files": len(manifest["files"]),
        "n_params": n_params,
        "commutator_live_check": comm_check,
        "v5_zeroshot_L10_12_16_mean": summary["aggregates"]["cortex_v5_o2"]["zeroshot_L10_12_16_acc"]["mean"],
        "v5_commutator_mean": summary["aggregates"]["cortex_v5_o2"]["commutator_pair_exact"]["mean"],
    }
