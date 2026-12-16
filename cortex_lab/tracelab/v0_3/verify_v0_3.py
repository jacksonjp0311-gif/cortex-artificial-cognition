"""
Zero-PyTorch Offline Verifier for TraceLab v0.3 Natural Language & Held-Out Grammars.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_v0_3_artifacts(root: str | Path = "data/tracelab/v0_3") -> dict[str, Any]:
    base = Path(root)
    manifest_path = base / "SHA256.json"
    results_path = base / "results_v0_3.json"
    if not manifest_path.exists() or not results_path.exists():
        raise FileNotFoundError(f"TraceLab v0.3 sealed artifacts missing under {base}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for rel, expected in manifest.items():
        fp = base / rel
        if not fp.exists():
            raise FileNotFoundError(f"Manifest entry missing: {rel}")
        actual = _sha256_file(fp)
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for {rel}: expected {expected}, got {actual}")

    res = json.loads(results_path.read_text(encoding="utf-8"))
    for grm, aud in res["shortcut_audits"].items():
        if not aud.get("all_shortcuts_clean"):
            raise ValueError(f"NL shortcut audit failed for {grm}: {aud}")
    if not res["reload_audit"].get("exact_reload_pass"):
        raise ValueError(f"Fresh reload check failed: {res['reload_audit']}")
    for sr in res["seed_results"]:
        for k in ("grammar_D", "grammar_C"):
            if not sr["adapter_meta"][k]["core_strictly_frozen"]:
                raise ValueError(f"Frozen-core drift detected on seed {sr['seed']} {k}")

    return {
        "ok": True,
        "files_verified": len(manifest),
        "n_seeds": len(res["seed_results"]),
        "n_params": res["n_params"],
        "summary": res["summary"],
        "verdict": res["verdict"],
    }
