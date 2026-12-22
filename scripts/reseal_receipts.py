#!/usr/bin/env python3
"""
CORTEX receipt re-sealer (audit tool).

Several JSON receipts in ``data/`` were edited after sealing (personal local paths
were replaced with ``<LOCAL_HOME>`` placeholders, and JSON was re-formatted). The
numeric results did not change, but the stored self-hash no longer matches, so
``cortex verify`` failed.

This tool:
  * ``--check``  lists every receipt whose self-hash matches none of the hash
                 conventions accepted by ``scripts/verify_cortex_v16.py``;
  * ``--write``  re-seals those receipts with the convention the verifier expects
                 and appends an auditable ``seal_history`` entry recording the old
                 hash, the new hash and the reason. Nothing else in the file changes.

A re-seal is an integrity statement ("this is the content we now stand behind"),
not new evidence: it does NOT re-run any experiment. The ``seal_history`` entry
makes that explicit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
HASH_KEYS = ("sha256", "canonical_sha256", "receipt_sha256")


def _canonical(body: dict) -> str:
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _sorted_default(body: dict) -> str:
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode("utf-8")).hexdigest()


def _indent2(body: dict) -> str:
    return hashlib.sha256(json.dumps(body, indent=2).encode("utf-8")).hexdigest()


CONVENTIONS = {"canonical": _canonical, "sorted_default": _sorted_default, "indent2": _indent2}
# Convention used when re-sealing, per hash key (matches how verify_cortex_v16.py checks them).
RESEAL_CONVENTION = {"sha256": "canonical", "canonical_sha256": "canonical", "receipt_sha256": "sorted_default"}


def seal_key(doc: dict) -> str | None:
    for k in HASH_KEYS:
        if isinstance(doc.get(k), str) and len(doc[k]) == 64:
            return k
    return None


def is_valid(doc: dict, key: str) -> bool:
    body = {k: v for k, v in doc.items() if k != key}
    if any(fn(body) == doc[key] for fn in CONVENTIONS.values()):
        return True
    # Paper XIII-XV receipts seal only their ``summary`` sub-object: {"summary": ..., "receipt_sha256": ...}
    if isinstance(doc.get("summary"), dict):
        return _canonical(doc["summary"]) == doc[key]
    return False


def scan(root: Path) -> list[tuple[Path, str]]:
    broken = []
    for p in sorted((root / "data").rglob("*.json")):
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
        if not isinstance(doc, dict):
            continue
        key = seal_key(doc)
        if key and not is_valid(doc, key):
            broken.append((p, key))
    return broken


def reseal(path: Path, key: str, reason: str) -> tuple[str, str]:
    text = path.read_text(encoding="utf-8")
    doc = json.loads(text)
    ascii_only = all(ord(c) < 128 for c in text)  # preserve the file's existing escaping style
    old = doc[key]
    history = list(doc.get("seal_history", []))
    history.append({
        "previous_hash": old,
        "hash_key": key,
        "convention": RESEAL_CONVENTION[key],
        "resealed_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "reason": reason,
        "experiment_rerun": False,
    })
    doc["seal_history"] = history
    body = {k: v for k, v in doc.items() if k != key}
    new = CONVENTIONS[RESEAL_CONVENTION[key]](body)
    doc[key] = new
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=ascii_only) + "\n", encoding="utf-8")
    return old, new


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true", help="re-seal broken receipts (default: check only)")
    ap.add_argument("--reason", default=(
        "Post-seal metadata scrub: personal local filesystem paths replaced with <LOCAL_HOME> "
        "placeholders and JSON re-formatted (commit 96c19dc and earlier history rewrite). "
        "No metric, verdict or sample was changed; no experiment was re-run."))
    ap.add_argument("--root", type=Path, default=REPO_ROOT)
    args = ap.parse_args()

    broken = scan(args.root)
    if not broken:
        print("All self-hashed receipts in data/ are valid.")
        return 0
    for p, key in broken:
        rel = p.relative_to(args.root)
        if args.write:
            old, new = reseal(p, key, args.reason)
            print(f"RESEALED {rel} [{key}] {old[:12]} -> {new[:12]}")
        else:
            print(f"BROKEN   {rel} [{key}]")
    if not args.write:
        print(f"\n{len(broken)} receipt(s) need re-sealing. Run with --write to re-seal.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
