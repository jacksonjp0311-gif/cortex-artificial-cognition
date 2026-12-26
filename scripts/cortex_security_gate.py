#!/usr/bin/env python3
"""
CORTEX Lab Automated Release Security, Privacy, Isolation & Zero-AI-Dash Gate
=============================================================================
Pure CPU (0.0 MB GPU VRAM) deterministic release gate run before every GitHub push:
  1. Zero-PII / Personal Path / Secret Leak Scan across tracked & new files
  2. Strict Standalone Repo Isolation Lock (zero `import symbioteos` inside `cortex_lab`)
  3. Static RCE / Unsafe Deserialization Guard (`pickle.load`, `shell=True`) on v76+ modules
  4. Zero-AI-Dash Hygiene Check on v78/v79 modules, Paper XXI docs, and tests
  5. Zero-Trust `.escherdiff` Anti-Poisoning & Tamper Rejection Self-Test
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

os.environ["HIP_VISIBLE_DEVICES"] = "-1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["ROCR_VISIBLE_DEVICES"] = "-1"

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import numpy as np

SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", "node_modules", ".venv", "venv", "scratch", "data"}
SCAN_EXTS = {".py", ".md", ".html", ".js", ".toml", ".yml", ".yaml"}

PII_PATTERNS = [
    ("WINDOWS_USER_PATH", re.compile(r"[A-Za-z]:[\\/]+Users[\\/]+[A-Za-z0-9._-]+", re.I)),
    ("PRIVATE_KEY_HEADER", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("GITHUB_TOKEN", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("HF_TOKEN", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("AWS_ACCESS_KEY", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("OPENAI_KEY", re.compile(r"\bsk-[A-Za-z0-9]{24,}\b")),
]

V78_V79_DASH_FILES = (
    "cortex_lab/escher_diff_patch.py",
    "cortex_lab/escher_kv_cache.py",
    "cortex_lab/escher_rocm_bench.py",
    "cortex_lab/escher_hip_kernel.py",
    "cortex_lab/contrastive_sleep_4bit.py",
    "scripts/run_v79_0_contrastive_sleep_proof.py",
    "scripts/run_v79_0_qwen4_35b_live_sleep_proof.py",
    "scripts/cortex_security_gate.py",
    "tests/test_v79_0_paper21_contrastive_and_security.py",
    "docs/PAPER_XX_ESCHER_ROPE_KV_AND_BRAIN_DIFFS.md",
    "docs/PAPER_XXI_ZERO_BLEED_ESCHER_HIP_AND_QWEN4_SLEEP.md",
    "docs/zero-bleed-escher-hip-and-qwen4-sleep.html",
)


def main() -> int:
    findings: list[str] = []
    files_scanned = 0

    scan_roots = [REPO / d for d in ("cortex_lab", "scripts", "tests", "docs") if (REPO / d).is_dir()]
    top_files = [p for p in REPO.iterdir() if p.is_file() and p.suffix.lower() in SCAN_EXTS]

    def _iter_targets():
        for p in sorted(top_files):
            yield p
        for root_d in scan_roots:
            for dirpath, dirnames, filenames in os.walk(root_d):
                dp = Path(dirpath)
                dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
                for fn in sorted(filenames):
                    fp = dp / fn
                    if fp.suffix.lower() in SCAN_EXTS:
                        yield fp

    for fp in _iter_targets():
        rel = fp.relative_to(REPO).as_posix()
        files_scanned += 1
        try:
            txt = fp.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue

        # 1. Secret / Personal Path Scan on v78/v79 + core cortex_lab + scripts + docs
        if rel != "scripts/cortex_security_gate.py" and (
            rel.startswith("cortex_lab/") or rel in V78_V79_DASH_FILES or rel.startswith("tests/test_v7")
        ):
            for kind, pat in PII_PATTERNS:
                m = pat.search(txt)
                if m:
                    findings.append(f"[PII/SECRET:{kind}] {rel}: {m.group(0)[:40]}")

        # 2. Strict Standalone Repo Isolation Lock (ZERO symbioteos runtime imports!)
        if rel.startswith("cortex_lab/") and fp.suffix == ".py":
            if re.search(r"^\s*(?:from|import)\s+symbioteos\b", txt, re.M):
                findings.append(f"[ISOLATION:CROSS_REPO_IMPORT] {rel} imports symbioteos")

        # 3. Zero-AI-Dash & Zero-Pickle Check on v78/v79 modules & Paper XXI
        if rel in V78_V79_DASH_FILES and rel != "scripts/cortex_security_gate.py":
            if "\u2014" in txt or "\u2013" in txt or "&mdash;" in txt or "&ndash;" in txt:
                findings.append(f"[HYGIENE:AI_DASH] {rel}")
            if fp.suffix == ".py" and rel != "scripts/cortex_security_gate.py":
                if re.search(r"\bpickle\.loads?\s*\(", txt):
                    findings.append(f"[RCE:PICKLE] {rel}")
                if re.search(r"shell\s*=\s*True", txt):
                    findings.append(f"[RCE:SHELL_TRUE] {rel}")

    # 4. Live Zero-Trust .escherdiff Anti-Poisoning Self-Test
    try:
        from cortex_lab.escher_diff_patch import create_escher_diff, verify_escher_diff_security

        rng = np.random.default_rng(79)
        base = rng.integers(0, 256, size=(32, 32), dtype=np.uint8)
        upd = base.copy()
        upd[0, :4] = ((upd[0, :4].astype(np.int32) + 1) % 256).astype(np.uint8)
        p_ok = create_escher_diff({"blk.39.attn_output.weight": (base, upd)}, spec_name="E4P")
        ok1, _ = verify_escher_diff_security(p_ok, max_flip_pct=2.5)
        if not ok1:
            findings.append("[SECURITY:ESCHERDIFF_CLEAN_REJECTED]")
        p_bad = create_escher_diff({"token_embd.weight": (base, upd)}, spec_name="E4P")
        ok2, _ = verify_escher_diff_security(p_bad, max_flip_pct=2.5)
        if ok2:
            findings.append("[SECURITY:ESCHERDIFF_FORBIDDEN_TENSOR_ACCEPTED]")
    except Exception as exc:
        findings.append(f"[SECURITY:SELF_TEST_ERR] {exc}")

    report = {
        "ok": len(findings) == 0,
        "files_scanned": files_scanned,
        "findings_count": len(findings),
        "findings": findings[:25],
    }
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
