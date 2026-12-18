#!/usr/bin/env python3
"""
Turnkey Reproducibility Harness for CORTEX Paper IX:
The Neural CPU + Algebraic Coprocessor Architecture (NCPU-1.0)
==============================================================
Usage:
  python scripts/reproduce_ncpu_blueprint.py --verify-cpu
      Zero-GPU offline verification of all NCPU-1.0 invariants, unit tests, Organ 16
      AST-safe Python execution sandbox, Law 18 OOD MPU math, Law 19 Deficit-Gated BIOS,
      and SHA-256 integrity of all sealed Paper IX receipts (v66A, v66B, v66C).

  python scripts/reproduce_ncpu_blueprint.py --demo-organ16
      Runs a live local CPU demonstration of Organ 16 forward execution, inverse
      verification feedback, and AST security refusal.

  python scripts/reproduce_ncpu_blueprint.py --run-all-gpu
      Re-executes the full Paper IX GPU pipeline sequentially:
      v66A (14 quiet BBH Glass-Box MRI) -> v66B (All-27 BBH Law 18+19) -> v66C (CRUXEval Organ 16).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from cortex_lab.ncpu_coprocessor import (
    Law19DeficitGatedBIOS,
    NeuralCPUSpec,
    SandboxedPythonExecCoprocessor,
)


def verify_receipt_sha(path: Path) -> tuple[bool, str]:
    if not path.exists():
        return False, f"MISSING: {path.name}"
    doc = json.loads(path.read_text(encoding="utf-8"))
    expected = doc.get("receipt_sha256", "")
    body = {k: v for k, v in doc.items() if k != "receipt_sha256"}
    got = hashlib.sha256(json.dumps(body, indent=2).encode("utf-8")).hexdigest()
    return (expected == got), f"{path.name}: {'OK' if expected == got else 'MISMATCH'} ({got[:12]})"


def run_verify_cpu() -> int:
    t0 = time.perf_counter()
    print("=== CORTEX NCPU-1.0 PAPER IX TURNKEY CPU REPRODUCIBILITY CHECK ===")
    spec = NeuralCPUSpec(
        host_name="Qwen4-35B-A3B-Q4_K_M",
        host_params_millions=55500.0,
        host_hidden_dim=2048,
        num_coprocessor_slots=16,
    )
    inv = spec.verify_invariants()
    assert all(inv.values()), f"NCPU-1.0 invariant failed: {inv}"
    print("[PASS] NCPU-1.0 Formal Invariants:", inv)

    proc = subprocess.run(
        [sys.executable, "-m", "unittest", "tests/test_ncpu_coprocessor.py", "-v"],
        cwd=str(REPO),
        check=False,
    )
    assert proc.returncode == 0, "NCPU-1.0 unit tests failed!"

    all_ok = True
    for rname in (
        "v66a_semantic_mri_14quiet.json",
        "v66b_ncpu10_law18_law19_bbh27.json",
        "v66c_organ16_cruxeval.json",
    ):
        ok, msg = verify_receipt_sha(REPO / "data" / rname)
        print(f"[{'PASS' if ok else 'FAIL'}] Receipt SHA-256 | {msg}")
        all_ok = all_ok and ok

    print(f"Elapsed: {time.perf_counter() - t0:.2f}s | Status: {'ALL PASS' if all_ok else 'FAILED'}")
    return 0 if all_ok else 1


def run_demo_organ16() -> int:
    org16 = SandboxedPythonExecCoprocessor(timeout_sec=2.0)
    code = "def f(nums):\n    return sorted([x * x for x in nums if x % 2 == 1])"
    print("=== ORGAN 16 SANDBOXED PYTHON EXECUTION COPROCESSOR DEMO ===")
    print("Forward exec f([4, 3, 1, 2, 5]):", org16.execute_forward(code, "[4, 3, 1, 2, 5]"))
    print("Inverse check wrong candidate [2, 4] -> [1, 9]:", org16.verify_inverse(code, "[2, 4]", "[1, 9]"))
    print("Inverse check valid candidate [3, 1] -> [1, 9]:", org16.verify_inverse(code, "[3, 1]", "[1, 9]"))
    print("AST Security Gate (import os):", org16.execute_forward("import os\ndef f(x): return os.getcwd()", "1"))
    bios = Law19DeficitGatedBIOS(min_gain=0.02)
    print("Law 19 BIOS strong organ:", bios.evaluate_slot(1, "DyckStack", [False]*9+[True], [True]*10))
    print("Law 19 BIOS weak organ  :", bios.evaluate_slot(9, "PosetCSP", [True]*9+[False], [True]*3+[False]*7))
    return 0


def run_all_gpu() -> int:
    scripts = [
        "scripts/run_v66a_semantic_mri_14quiet.py",
        "scripts/run_v66b_ncpu10_law18_law19_bbh27.py",
        "scripts/run_v66c_organ16_cruxeval.py",
    ]
    for s in scripts:
        print(f"\n>>> Launching {s} <<<", flush=True)
        rc = subprocess.run([sys.executable, str(REPO / s)], cwd=str(REPO), check=False).returncode
        if rc != 0:
            return rc
    return run_verify_cpu()


def main() -> int:
    ap = argparse.ArgumentParser(description="Reproduce CORTEX Paper IX (NCPU-1.0 Architecture)")
    ap.add_argument("--verify-cpu", action="store_true", help="Verify NCPU-1.0 unit tests & sealed SHA-256 receipts on CPU")
    ap.add_argument("--demo-organ16", action="store_true", help="Run live CPU demo of Organ 16 + Law 19 BIOS")
    ap.add_argument("--run-all-gpu", action="store_true", help="Re-run all Paper IX GPU experiments (v66A, v66B, v66C)")
    args = ap.parse_args()
    if not any((args.verify_cpu, args.demo_organ16, args.run_all_gpu)):
        args.verify_cpu = True
    rc = 0
    if args.demo_organ16:
        rc = run_demo_organ16() or rc
    if args.run_all_gpu:
        rc = run_all_gpu() or rc
    elif args.verify_cpu:
        rc = run_verify_cpu() or rc
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
