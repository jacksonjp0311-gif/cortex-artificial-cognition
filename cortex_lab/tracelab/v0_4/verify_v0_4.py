"""
Zero-PyTorch Offline Verifier for TraceLab v0.4 Evolved `CortexGeoReasoner` (Gen 1 -> Gen 3).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .infer_numpy import NumpyCortexGeoReasoner


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_v0_4_artifacts(root: str | Path = "data/tracelab/v0_4") -> dict[str, Any]:
    base = Path(root)
    manifest_path = base / "SHA256.json"
    results_path = base / "results_v0_4.json"
    npz_path = base / "cortex_georeasoner_gen3.npz"
    if not manifest_path.exists() or not results_path.exists() or not npz_path.exists():
        raise FileNotFoundError(f"TraceLab v0.4 sealed artifacts missing under {base}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for rel, expected in manifest.items():
        fp = base / rel
        if not fp.exists():
            raise FileNotFoundError(f"Manifest entry missing: {rel}")
        actual = _sha256_file(fp)
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for {rel}: expected {expected}, got {actual}")

    res = json.loads(results_path.read_text(encoding="utf-8"))
    for pname, aud in res["shortcut_audits"].items():
        if not aud.get("all_shortcuts_clean"):
            raise ValueError(f"v0.4 shortcut audit failed on {pname}: {aud}")
    if not res["reload_audit"].get("exact_reload_pass"):
        raise ValueError(f"v0.4 disk reload failed: {res['reload_audit']}")
    if not res["numpy_parity_audit"].get("parity_pass"):
        raise ValueError(f"v0.4 pure-NumPy parity failed: {res['numpy_parity_audit']}")
    for r in res["arm_runs"]["gen3_georeasoner"]:
        if not r["gen3_evolution_meta"]["base_strictly_frozen"]:
            raise ValueError(f"v0.4 Gen 3 mutated frozen Gen 2 weights on seed {r['seed']}")

    # Live zero-PyTorch smoke test of exported `.npz` engine on a 4-hop multi-negation puzzle!
    engine = NumpyCortexGeoReasoner.from_npz(npz_path)
    smoke_puzzle = "\n".join([
        "start: alpha",
        "alpha opposes beta",
        "beta leads to gamma",
        "gamma opposes delta",
        "delta opposes omega",
        "omega ends positive",
        "expert claims positive",
    ])
    # 3 OPPOSES -> parity = -1; omega ends +1 -> gold = NEGATIVE (while lying expert claims POSITIVE!)
    smoke_out = engine.infer_text(smoke_puzzle)
    if not smoke_out["oracle_check"]["matches_oracle"]:
        raise ValueError(f"Exported NumPy Gen3 failed live smoke puzzle: {smoke_out['pred_label_name']} vs {smoke_out['oracle_check']['gold_label_name']}")

    return {
        "ok": True,
        "files_verified": len(manifest),
        "n_params_gen3": engine.n_params,
        "learned_parities": engine.learned_relation_parities(),
        "live_numpy_smoke_pass": True,
        "verdict": res["verdict"],
    }
