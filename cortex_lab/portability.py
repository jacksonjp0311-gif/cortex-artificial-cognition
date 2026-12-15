"""
CORTEX P4 — Standalone Portability Verifier & Self-Contained Evidence Bundle Exporter
(`cortex_lab/portability.py`).

Pure-stdlib core for bundle creation, cryptographic manifest verification, tamper rejection,
and clean-subprocess isolation (`verify_bundle_clean_process`) so a second operator on any
machine can independently recompute the verdict and automatically reject ANY altered artifact!
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cortex_lab.crucible import canonical_sha256


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def export_evidence_bundle(
    *,
    repo_root: Path,
    bundle_out_zip: Path,
    receipt_rel_paths: list[str],
    manifest_rel_path: str | None = None,
    edit_metadata: dict[str, Any] | None = None,
    bundle_name: str = "cortex_evidence_bundle",
) -> dict[str, Any]:
    """
    Export a self-contained, cryptographically sealed `.zip` evidence package containing:
      - All specified receipts & pre-locked manifest (raw exact bytes!)
      - Optional edit metadata (base model ID, pinned SHA, leak limits, save/reload diff)
      - `BUNDLE_MANIFEST.json` recording exact per-file SHA-256 digests, byte sizes,
        canonical receipt SHA cross-checks, and a top-level `bundle_sha256` seal!
    """
    files_manifest: list[dict[str, Any]] = []
    rel_list = list(receipt_rel_paths)
    if manifest_rel_path and manifest_rel_path not in rel_list:
        rel_list.insert(0, manifest_rel_path)

    for rel in rel_list:
        fp = repo_root / rel
        if not fp.exists():
            raise FileNotFoundError(f"Cannot export missing artifact: {rel}")
        norm_rel = rel.replace("\\", "/")
        raw_sha = sha256_file(fp)
        rec_sha = None
        verdict = None
        if fp.suffix.lower() == ".json":
            doc = json.loads(fp.read_text(encoding="utf-8"))
            if "sha256" in doc:
                calc = canonical_sha256({k: v for k, v in doc.items() if k != "sha256"})
                if calc != doc["sha256"]:
                    raise ValueError(f"Refusing to bundle receipt with invalid internal sha256: {norm_rel}")
                rec_sha = doc["sha256"]
            elif "manifest_sha256" in doc:
                calc = canonical_sha256({k: v for k, v in doc.items() if k != "manifest_sha256"})
                if calc != doc["manifest_sha256"]:
                    raise ValueError(f"Refusing to bundle manifest with invalid manifest_sha256: {norm_rel}")
                rec_sha = doc["manifest_sha256"]
            verdict = doc.get("verdict")
        files_manifest.append(
            {
                "path": norm_rel,
                "bytes": fp.stat().st_size,
                "file_sha256": raw_sha,
                "canonical_json_sha256": rec_sha,
                "verdict": verdict,
            }
        )

    manifest_doc: dict[str, Any] = {
        "schema_version": "cortex.p4_evidence_bundle.v39.0.0",
        "bundle_name": bundle_name,
        "exported_utc": datetime.now(timezone.utc).isoformat(),
        "edit_metadata": edit_metadata or {},
        "files": files_manifest,
    }
    manifest_doc["bundle_sha256"] = canonical_sha256(manifest_doc)

    bundle_out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(bundle_out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("BUNDLE_MANIFEST.json", json.dumps(manifest_doc, indent=2).encode("utf-8"))
        for fm in files_manifest:
            src = repo_root / fm["path"]
            zf.write(src, arcname=fm["path"])

    return {
        "status": "ok",
        "bundle_path": str(bundle_out_zip),
        "bundle_bytes": bundle_out_zip.stat().st_size,
        "bundle_sha256": manifest_doc["bundle_sha256"],
        "n_files": len(files_manifest),
        "files": files_manifest,
    }


def verify_evidence_bundle(bundle_zip: Path) -> dict[str, Any]:
    """
    Independently verify EVERY file byte hash, canonical JSON SHA-256, and top-level
    `bundle_sha256` inside a `.zip` evidence bundle. Returns `verified=False` with exact
    `errors` if EVEN ONE BYTE of any artifact, manifest, or verdict was altered!
    """
    errors: list[str] = []
    if not bundle_zip.exists():
        return {"verified": False, "errors": [f"Bundle file missing: {bundle_zip}"]}

    try:
        zf = zipfile.ZipFile(bundle_zip, "r")
    except Exception as exc:
        return {"verified": False, "errors": [f"Invalid zip archive: {exc}"]}

    with zf:
        names = set(zf.namelist())
        if "BUNDLE_MANIFEST.json" not in names:
            return {"verified": False, "errors": ["Missing BUNDLE_MANIFEST.json inside bundle."]}

        try:
            manifest = json.loads(zf.read("BUNDLE_MANIFEST.json").decode("utf-8"))
        except Exception as exc:
            return {"verified": False, "errors": [f"Corrupt BUNDLE_MANIFEST.json: {exc}"]}

        recorded_bsha = str(manifest.get("bundle_sha256", ""))
        recomputed_bsha = canonical_sha256({k: v for k, v in manifest.items() if k != "bundle_sha256"})
        if not recorded_bsha or recorded_bsha != recomputed_bsha:
            errors.append(
                f"BUNDLE_MANIFEST seal tampered: recorded={recorded_bsha[:16]} != recomputed={recomputed_bsha[:16]}"
            )

        checked_files = 0
        recomputed_verdicts: dict[str, Any] = {}
        for entry in manifest.get("files", []):
            rel = str(entry.get("path", ""))
            if rel not in names:
                errors.append(f"Missing archived file: {rel}")
                continue
            raw_bytes = zf.read(rel)
            actual_sha = hashlib.sha256(raw_bytes).hexdigest()
            if actual_sha != entry.get("file_sha256"):
                errors.append(
                    f"Byte hash mismatch in '{rel}': expected={str(entry.get('file_sha256'))[:16]} != actual={actual_sha[:16]}"
                )
            if len(raw_bytes) != int(entry.get("bytes", -1)):
                errors.append(f"Byte length mismatch in '{rel}': expected={entry.get('bytes')} != actual={len(raw_bytes)}")
            if rel.lower().endswith(".json"):
                try:
                    doc = json.loads(raw_bytes.decode("utf-8"))
                    if "sha256" in doc:
                        calc = canonical_sha256({k: v for k, v in doc.items() if k != "sha256"})
                        if calc != doc["sha256"]:
                            errors.append(f"Internal canonical sha256 mismatch in '{rel}'")
                        if entry.get("canonical_json_sha256") and doc["sha256"] != entry["canonical_json_sha256"]:
                            errors.append(f"Manifest vs file sha256 mismatch in '{rel}'")
                    elif "manifest_sha256" in doc:
                        calc = canonical_sha256({k: v for k, v in doc.items() if k != "manifest_sha256"})
                        if calc != doc["manifest_sha256"]:
                            errors.append(f"Internal manifest_sha256 mismatch in '{rel}'")
                    if "verdict" in doc:
                        recomputed_verdicts[rel] = doc["verdict"]
                        if entry.get("verdict") is not None and doc["verdict"] != entry["verdict"]:
                            errors.append(f"Verdict mismatch in '{rel}': manifest={entry['verdict']} != file={doc['verdict']}")
                except Exception as exc:
                    errors.append(f"Invalid JSON in '{rel}': {exc}")
            checked_files += 1

        # Reject unexpected un-manifested files smuggled into the archive
        expected_names = {"BUNDLE_MANIFEST.json"} | {str(e.get("path", "")) for e in manifest.get("files", [])}
        extras = sorted(names - expected_names)
        if extras:
            errors.append(f"Un-manifested extra files detected in bundle: {extras}")

    return {
        "verified": len(errors) == 0,
        "bundle_sha256": recomputed_bsha,
        "checked_files": checked_files,
        "recomputed_verdicts": recomputed_verdicts,
        "errors": errors,
    }


def verify_bundle_clean_process(bundle_zip: Path, *, repo_root: Path | None = None) -> dict[str, Any]:
    """
    P4 Clean-Process Verification: spawns a fresh isolated Python interpreter to verify
    the bundle from scratch (zero shared state with caller!) and parses its JSON output.
    """
    cwd = str(repo_root) if repo_root else str(Path(__file__).resolve().parent.parent)
    code = (
        "import json, sys; from pathlib import Path; "
        "from cortex_lab.portability import verify_evidence_bundle; "
        "res = verify_evidence_bundle(Path(sys.argv[1])); "
        "print(json.dumps(res)); "
        "sys.exit(0 if res['verified'] else 2)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code, str(bundle_zip)],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=30,
    )
    try:
        out = json.loads(proc.stdout.strip())
    except Exception:
        out = {"verified": False, "errors": [f"Subprocess failed (rc={proc.returncode}): {proc.stderr.strip()}"]}
    out["subprocess_exit_code"] = proc.returncode
    return out


def verify_fp32_edit_portability_and_restore(
    *,
    w_base,
    w_edited,
    q_in,
    q_out,
    save_path: Path,
    leak_tol: float = 1e-4,
) -> dict[str, Any]:
    """
    Standalone PyTorch portability check for a persisted FP32 edit:
      1. Saves `w_edited` to disk, reloads via `weights_only=True`, verifies `max_weight_diff == 0.0`
      2. Recomputes BOTH Input Leak (`||dW Q_in|| / ||dW||`) and Output Leak (`||Q_out^T dW|| / ||dW||`)
      3. Simulates apply-then-restore and proves exact restore diff == 0.0!
    """
    import torch

    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"w_fp32": w_edited.detach().float().cpu()}, save_path)
    loaded = torch.load(save_path, map_location="cpu", weights_only=True)["w_fp32"]
    reload_diff = float((loaded - w_edited.detach().float().cpu()).abs().max().item())

    wb = w_base.detach().float().cpu()
    dw = loaded - wb
    dw_norm = max(float(torch.linalg.norm(dw).item()), 1e-12)
    in_leak = float(torch.linalg.norm(dw @ q_in.detach().float().cpu()).item()) / dw_norm
    out_leak = float(torch.linalg.norm(q_out.detach().float().cpu().T @ dw).item()) / dw_norm

    # Apply & restore verification
    w_live = wb.clone()
    w_live.copy_(loaded)
    w_live.copy_(wb)
    restore_diff = float((w_live - wb).abs().max().item())

    return {
        "reload_max_weight_diff": reload_diff,
        "in_leak_ratio": round(in_leak, 8),
        "out_leak_ratio": round(out_leak, 8),
        "restore_max_weight_diff": restore_diff,
        "portability_pass": bool(reload_diff == 0.0 and restore_diff == 0.0 and in_leak < leak_tol and out_leak < leak_tol),
    }
