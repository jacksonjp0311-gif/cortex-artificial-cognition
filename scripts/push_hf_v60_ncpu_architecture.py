#!/usr/bin/env python3
"""
Push CORTEX v6.0 (Paper IX / v66.0.0: The Neural CPU + Algebraic Coprocessor Architecture NCPU-1.0)
as a lightweight modular upgrade (~31 MB new checkpoints, ZERO 30.64 GiB GGUF re-upload!) to
`unifiedenergy11/CORTEX` and create permanent Git tag `v6.0`.
Includes automatic clean round-trip download + offline SHA-256/CPU load check across all 31 .pt checkpoints.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

REPO = Path(__file__).resolve().parent.parent
DELTA = (Path.home() / ".gemini/antigravity/scratch/qwen4-cortex-v2/hf_delta_upload")
V66_CKPTS = (Path.home() / ".gemini/antigravity/scratch/qwen4-cortex-v1/v66")
CHART_PNG = (
    Path.home()
    / ".gemini/antigravity/brain/fee48e4e-29f6-4c84-99f9-190157a5060b/x_launch_v66/v66_ncpu_coprocessor_architecture.png"
)
REPO_ID = "unifiedenergy11/CORTEX"

RUNNER_V60 = '''#!/usr/bin/env python3
"""
Standalone Zero-GitHub Live Interactive Brain & Integrity Auditor for CORTEX (`unifiedenergy11/CORTEX`)
========================================================================================================
Release: v6.0 (CORTEX v66.0.0 - Paper IX: The Neural CPU + Algebraic Coprocessor Architecture NCPU-1.0)

Usage:
  python run_qwen4_cortex_v2.py --verify --inspect        # Offline SHA-256 + 31-checkpoint CPU load audit
  python run_qwen4_cortex_v2.py --chat                    # Live interactive zero-mode brain REPL
  python run_qwen4_cortex_v2.py --prompt "Your prompt..." # Single-shot live answer + cognitive telemetry
  python run_qwen4_cortex_v2.py --demo-suite              # Live showcase (Drone SE(2), Swap, Bool, Chat)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_manifest() -> bool:
    mf = json.loads((ROOT / "MANIFEST_SHA256.json").read_text(encoding="utf-8"))
    ok = True
    for rel, expected in mf["files_sha256"].items():
        p = ROOT / rel
        if not p.exists():
            print(f"[MISSING] {rel}")
            ok = False
            continue
        got = sha256_file(p)
        if got != expected:
            print(f"[MISMATCH] {rel}: {got[:12]} != {expected[:12]}")
            ok = False
    print(f"[{'PASS' if ok else 'FAIL'}] Verified {len(mf['files_sha256'])} package artifacts against MANIFEST_SHA256.json (tag={mf.get('release_tag')}, cortex={mf.get('cortex_version')})")
    return ok


def inspect_organs() -> None:
    import torch
    from cortex_lab import (
        cognitive_bus,
        cortex_organ_bool,
        cortex_organ_bool_recursive,
        cortex_organ_dyck,
        cortex_organ_gln,
        cortex_organ_perm,
        cortex_organ_se2,
        cortex_organ_se3,
        cortex_organs_bbh_suite,
        live_cortex_chat,
        ncpu_coprocessor,
        organ_factory,
        organ_factory_v2,
        symbiote_bus,
        wild_sensory_socket,
    )

    print("CORTEX v66.0.0 (HF v6.0) Self-Contained NCPU-1.0 Runtime Imported Cleanly:")
    print(f"  - NCPU-1.0 Spec       : {ncpu_coprocessor.NeuralCPUSpec.__name__}, {ncpu_coprocessor.Law18OODHypersphereMPU.__name__}, {ncpu_coprocessor.Law19DeficitGatedBIOS.__name__}")
    print(f"  - Organ 16 Python VM  : {ncpu_coprocessor.SandboxedPythonExecCoprocessor.__name__} (AST-audited open-ended real Python)")
    print(f"  - Symbiote Bus Prep   : {symbiote_bus.CrossSpeciesAgreementAuditor.__name__}, {symbiote_bus.ParallelTreeOrgan16Verifier.__name__}")
    print(f"  - live_cortex_chat    : {live_cortex_chat.LiveCortexBrain.__name__}")
    print(f"  - cognitive_bus       : {cognitive_bus.CortexSevenOrganBrain.__name__}")
    print(f"  - organ_factory v1/v2 : {organ_factory.DirectNoetherGroupFactory.__name__} / {organ_factory_v2.MultiChartNoetherFactory.__name__}")
    print(f"  - wild_sensory_socket : {wild_sensory_socket.WildEntityPointerHouseholderOrgan.__name__} / {wild_sensory_socket.WildLayer40DiscoveredSE2Organ.__name__}")
    print(f"  - Organs 4-10         : SE(2), Bool8Gate, PermSwap, SE(3), GL(n), DyckStack")
    print(f"  - Organs 11-15 BBH27  : {cortex_organs_bbh_suite.CortexOrganBoolExprStack.__name__}, {cortex_organs_bbh_suite.CortexOrganArithExprStack.__name__}, {cortex_organs_bbh_suite.CortexOrganIntervalComplement.__name__}, {cortex_organs_bbh_suite.CortexOrganCategoryCounter.__name__}, {cortex_organs_bbh_suite.CortexOrganPosetCSP.__name__}")
    print("\\nSaved Organ & MPU Checkpoints (CPU load check):")
    pts = sorted((ROOT / "organs").glob("*.pt"))
    for pt in pts:
        ck = torch.load(pt, map_location="cpu", weights_only=True)
        n_keys = len(ck) if isinstance(ck, dict) else 1
        print(f"  [OK] {pt.name:48s} | {pt.stat().st_size / 1024:8.1f} KB | top_keys={n_keys}")
    print(f"Total verified .pt checkpoints loaded on CPU: {len(pts)}")


def _find_llama_server(user_arg: str | None) -> str:
    if user_arg:
        return user_arg
    env_p = os.environ.get("LLAMA_SERVER_EXE")
    if env_p and Path(env_p).exists():
        return env_p
    found = shutil.which("llama-server")
    if found:
        return found
    win_default = Path(rstr(Path.home() / "PEGASUS//runtime//llama-qwen4-b12977//llama-server.exe"))
    if win_default.exists():
        return str(win_default)
    raise FileNotFoundError("Could not locate `llama-server`. Pass --llama-server /path/to/llama-server or set LLAMA_SERVER_EXE.")


def _find_gguf_shard1(user_arg: str | None) -> Path:
    if user_arg:
        return Path(user_arg)
    for pat in ("gguf/*00001-of-00003.gguf", "gguf/*.gguf"):
        cands = sorted(ROOT.glob(pat))
        if cands:
            return cands[0]
    raise FileNotFoundError("GGUF shards not found in ./gguf/. Download the full repo or pass --gguf /path/to/shard1.gguf.")


def _boot_live_brain(args):
    import torch
    from cortex_lab.live_cortex_chat import LiveCortexBrain
    from cortex_lab.qwen4_organ_bridge import Qwen4GGUFBridge

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    srv = _find_llama_server(args.llama_server)
    gguf = _find_gguf_shard1(args.gguf)
    org = ROOT / "organs"
    adp = ROOT / "adapters"
    ckpt_paths = {
        "d4": org / "organ1_d4_wild_v54_liveclause_core_frozen.pt",
        "z8": org / "organ2_z8_transplant_core_frozen.pt",
        "affine": org / "organ3_affine_lie_transplant_core_frozen.pt",
        "se2": org / "organ4_se2_spatial.pt",
        "bool": org / "organ5_bool_dag.pt",
        "perm": org / "organ6_perm_swap.pt",
        "organ7": org / "organ7_epistemic_truth.pt",
        "honesty_delta": adp / "v54b_global_248k_honesty_delta.npz",
        "arbiter": org / "basal_ganglia_arbiter.pt",
        "discovered_se2": org / "machine_discovered_se2_55b.pt",
    }
    bridge = Qwen4GGUFBridge(gguf, dev, llama_server_exe=srv, port=int(args.port))
    bridge.start()
    brain = LiveCortexBrain(bridge, ckpt_paths, dev, use_discovered_se2=not args.hand_se2)
    return bridge, brain


def _print_turn(out: dict) -> None:
    orgs = ", ".join(out["active_organs"]) if out["active_organs"] else "NONE (Quiet Chat: 0.000000b KL)"
    print(f"\\n[CORTEX TELEMETRY] Organs={orgs} | Mode={out['perceptual_mode']} | Arbiter={out['arbiter_confidence']:.3f} | Organ7Pressure={out['epistemic_gate']:.3f} | {out['latency_ms']:.0f}ms")
    if out["exact_state"] is not None:
        print(f"[VERIFIED STATE  ] {out['exact_state']}")
    print(f"CORTEX> {out['reply']}\\n")


def main() -> int:
    ap = argparse.ArgumentParser(description="CORTEX Flagship Modular AI (v6.0 Paper IX NCPU-1.0 + Verifier)")
    ap.add_argument("--verify", action="store_true", help="Verify all non-GGUF artifact SHA-256 hashes")
    ap.add_argument("--inspect", action="store_true", help="Load and inspect all 31 saved organ & MPU checkpoints")
    ap.add_argument("--chat", action="store_true", help="Launch live interactive zero-mode brain chat REPL")
    ap.add_argument("--prompt", type=str, default=None, help="Run a single live prompt with cognitive telemetry")
    ap.add_argument("--demo-suite", action="store_true", help="Run live 4-prompt showcase (Discovered SE(2), Swap, Bool, Chat)")
    ap.add_argument("--gguf", type=str, default=None, help="Optional path to shard-1 GGUF")
    ap.add_argument("--llama-server", type=str, default=None, help="Optional path to llama-server binary")
    ap.add_argument("--port", type=int, default=18799, help="Local llama-server port")
    ap.add_argument("--hand-se2", action="store_true", help="Use hand-coded SE(2) organ instead of Machine-Discovered SE(2)")
    args = ap.parse_args()

    if not any((args.verify, args.inspect, args.chat, args.prompt, args.demo_suite)):
        args.verify = True
        args.inspect = True

    ok = True
    if args.verify:
        ok = verify_manifest() and ok
    if args.inspect:
        inspect_organs()

    if args.chat or args.prompt or args.demo_suite:
        bridge, brain = _boot_live_brain(args)
        try:
            if args.prompt:
                _print_turn(brain.respond(args.prompt))
            elif args.demo_suite:
                demos = [
                    "What is the capital of Japan? Answer in one short sentence.",
                    "Elena deploys a delivery drone at map grid (1, -1) initially pointing North. First it turns right 90 degrees. Second it moves forward 2 steps. Third it turns left 90 degrees. Fourth it moves forward 1 step. Fifth it turns around 180 degrees. Sixth it moves forward 3 steps. What is the drone's final heading and (x, y) coordinates?",
                    "At a charity gala, the golden key begins sealed inside velvet. First the host swaps velvet and cedar. Next they swap cedar and prism. Third they swap prism and velvet. Fourth they swap velvet and cedar. Which container holds the key now?",
                    "In a plant audit, sensor alpha is True and sensor beta is False. Relay gamma equals alpha XOR beta. Safety relay delta is NOT gamma. Valve omega equals delta AND alpha. What is the final True or False state of omega?",
                ]
                for i, dp in enumerate(demos, 1):
                    print(f"=== LIVE DEMO {i}/4 ===")
                    print(f"USER> {dp}")
                    _print_turn(brain.respond(dp))
            elif args.chat:
                print("\\n=== CORTEX v6.0 LIVE INTERACTIVE NCPU-1.0 BRAIN (ZERO MODE FLAGS) ===")
                print("Type any normal question, messy drone story, swap puzzle, or logic audit. Type `exit` to quit.\\n")
                while True:
                    try:
                        q = input("YOU> ").strip()
                    except (EOFError, KeyboardInterrupt):
                        break
                    if not q or q.lower() in ("exit", "quit"):
                        break
                    _print_turn(brain.respond(q))
        finally:
            bridge.stop()
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
'''

README_V60 = """---
license: mit
tags:
  - cortex
  - neural-cpu
  - algebraic-coprocessor
  - modular-anatomical-ai
  - big-bench-hard
  - cruxeval
  - neural-pcie
  - qwen4
  - qwen4-35b-a3b
  - gguf
  - mechanistic-interpretability
  - noether-symmetry
  - state-space-models
  - mamba
base_model: Qwen4-35B-A3B-Q4_K_M
---

# CORTEX: The Neural CPU + Algebraic Coprocessor Architecture (Base Host: Qwen4-35B-A3B-Q4_K_M)

**Author:** James Jackson ([@unifiedenergy11](https://x.com/unifiedenergy11))  
**Paper IX Monograph (Reproducible NCPU-1.0 Blueprint):** [The Neural CPU + Algebraic Coprocessor Architecture (CORTEX v66.0.0)](https://jacksonjp0311-gif.github.io/cortex-artificial-cognition/neural-cpu-algebraic-coprocessor.html)  
**Paper VIII Monograph:** [Complete ALL 27/27 Official Google BIG-Bench Hard Blind Modular Brain (CORTEX v65.0.0)](https://jacksonjp0311-gif.github.io/cortex-artificial-cognition/full-bbh27-blind-modular-brain.html)  
**Paper VII Monograph:** [Beyond Chain-of-Thought on 4,000 Official Google BBH Evaluations (CORTEX v64.0.0)](https://jacksonjp0311-gif.github.io/cortex-artificial-cognition/beyond-chain-of-thought-external-bbh.html)  
**GitHub Code & 100-Check Offline Verifier:** [github.com/jacksonjp0311-gif/cortex-artificial-cognition](https://github.com/jacksonjp0311-gif/cortex-artificial-cognition)

![CORTEX v6.0 Paper IX Neural CPU + Algebraic Coprocessor Architecture NCPU-1.0](assets/v66_ncpu_coprocessor_architecture.png)

> **One Living Flagship Repository:** CORTEX evolves continuously in place. Base 30.64 GiB GGUF weights stay completely frozen so every architectural leap ships as a lightweight modular upgrade. Every milestone is permanently frozen as a Git tag (`v1.1`, `v2.0`, `v2.1`, `v3.0`, `v4.0`, `v5.0`, `v6.0`) for bit-exact scientific reproducibility.

---

## Release Notes & Version History

| Release Tag | Date | Summary of Breakthroughs | Base GGUF Re-Download Required? |
| :--- | :--- | :--- | :---: |
| **`v6.0`** *(latest `main`)* | Dec 18, 2026 | **Paper IX The Neural CPU + Algebraic Coprocessor Architecture (`NCPU-1.0`, `v66.0.0`, `14,433` New Evals, `100/100` Offline Checks):** Formal reproducible `ncpu_coprocessor.py` spec + **7 NEW trained `55.5B` `.pt` checkpoints** (`organ11` to `organ15`, `ncpu_law18_mpu_10slot_55b.pt`, `organ16_cruxeval_mpu_55b.pt`, `31` total verified `.pt` checkpoints!). **v66B ALL 27/27 Google BBH:** `55.5B Qwen4 + NCPU-1.0` breaks **`70.44%`** with `0` thinking tokens (`+13.19 pp` vs Direct `57.26%`, **`+6.74 pp` vs Think-256 `63.70%`**), cutting Quiet-14 FP **`33.2x`** (`23.57% -> 0.71%`, `13/14` quiet exact `+0.0 pp`, `32/32` chat `0.000000b` KL); `Qwen2.5-1.5B + NCPU-1.0` hits `58.00%` (beating unmodified `55.5B` Base!). **v66C Official Meta AI `CRUXEval` Real Python (Organ 16 VM, `0/800` leakage):** **`100.0%` (`100/100`)** blind `CRUXEval-O` on `55.5B` (`98%` on `7B`, `94%` on `1.5B`) with `64/64` quiet chat + conceptual Python untouched (`0.000000b` KL), and **`46.0% -> 73.0%` (`+27.0 pp`)** open-ended closed-loop `CRUXEval-I` inverse synthesis! **v66A (`9,783` depth sweeps):** Proves **Law 20** Semantic Depth-Convergence across `130M -> 1.5B -> 7B`. | **No!** (`~32 MB` modular organ & MPU upgrade) |
| **`v5.0`** *(frozen tag)* | Dec 18, 2026 | **Paper VIII Complete ALL 27/27 Official Google BBH Blind Brain (`v65A` + `v65B`, `14,372` Blind Evals):** Organs 11 to 15 + Law 18 OOD Hypersphere Gate (`35.39% -> 1.14%` quiet FP), `55.5B` `68.00%` vs `54.22%` Dir / `63.70%` Think-256, `130M Mamba` `46.80%` beating unmodified `1.5B` (`36.85%`). | **No!** (`< 1 MB` modular suite) |
| **`v4.0`** *(frozen tag)* | Dec 17, 2026 | **Paper VII Beyond Chain-of-Thought on 4,000 Official Google BBH Evals (`v63A`-`v64`):** Organ 10 (`F_4` Dyck Stack) + Direct Deep Sensory Sockets across `427x` scale (`1,000/1,000` on Dyck-4 & `v61` `SE(2)` Navigate; `130M Mamba` `94.3%` & `1.5B` `97.0%`). | **No!** (`~10 MB` modular upgrade) |
| **`v3.0`** *(frozen tag)* | Dec 17, 2026 | **Paper VI Self-Growing, Polyphonic, Beyond-Transformer AI (`v58`-`v62`):** Organ 8 `SE(3)` (`100%` vs `0%` Think-512), Organ 9 `GL(n)`, `MultiChartNoetherFactory` (`10^-14` MSE + `3/3` poison refusal), braided 3-domain (`93.3%`), 6-species PCIe incl. `Mamba-130M`. | **No!** (`~9.3 MB` modular upgrade) |
| **`v2.0` / `v2.1`** *(frozen tags)* | Dec 17, 2026 | **7-Organ Zero-Mode Brain (`152/152 = 100%`, `0.000000b` KL) + Live Interactive REPL + 7B Donor Cores.** | **No!** (`~15.6 MB` upgrade) |
| **`v1.1`** *(frozen tag)* | Dec 17, 2026 | **Permanent Rank-1 GGUF Surgery (`0/256` MoE experts touched, `+22.9 pp` blind lying code review, `95.0% = 95.0%` GSM8K).** | Initial 30.64 GiB base shards |

---

## New `v6.0` Trained 55.5B NCPU-1.0 Checkpoints Added to `organs/` (31 Total Verified `.pt` Files)
- `organs/ncpu_law18_mpu_10slot_55b.pt`: Calibrated 10-slot Law 18 OOD Hypersphere MPU + Law 19 BIOS mask (`0.71%` Quiet-14 FP, `32/32` chat quiet, `0.000000b` KL)
- `organs/organ11_bool_stack_55b.pt`: Organ 11 `Z_2` Shunting-Yard Boolean Stack (`100.0%` on `55.5B` BBH)
- `organs/organ12_arith_stack_55b.pt`: Organ 12 Compound-BPE `(Z, +, -, *)` Ring Arithmetic Stack (`0% -> 100.0%` on `55.5B` BBH, zero `eval()`)
- `organs/organ13_interval_b24_55b.pt`: Organ 13 `B^24` Boolean Interval Complement
- `organs/organ14_obj_count_55b.pt`: Organ 14 Two-Hemisphere Category Counter (`60% -> 70%` on `55.5B` BBH)
- `organs/organ15_poset_csp_55b.pt`: Organ 15 Vectorized `S_K` Poset CSP (with honest Law 19B OOD BIOS audit documented verbatim)
- `organs/organ16_cruxeval_mpu_55b.pt`: Organ 16 `SandboxedPythonExecCoprocessor` Law 18 OOD MPU (`100/100` blind `CRUXEval-O`, `64/64` quiet chat + conceptual Python untouched, `46% -> 73%` closed-loop `CRUXEval-I`!)

---

## Quick Start (Zero GitHub Clone Needed)

```bash
pip install huggingface_hub torch numpy requests
hf download unifiedenergy11/CORTEX --revision v6.0 --exclude "*.gguf" --local-dir ./CORTEX-v6.0
cd CORTEX-v6.0
python run_qwen4_cortex_v2.py --verify --inspect
python run_qwen4_cortex_v2.py --demo-suite   # Live modular brain showcase
python run_qwen4_cortex_v2.py --chat         # Live interactive zero-mode chat
```
"""


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def main() -> int:
    t0 = time.perf_counter()
    assert "\u2014" not in README_V60 and "\u2013" not in README_V60, "AI dash detected in README_V60!"

    pycache = DELTA / "cortex_lab" / "__pycache__"
    if pycache.exists():
        shutil.rmtree(pycache)

    # 1. Copy new v6.0 runtime modules (NCPU-1.0 spec + SymbioteAI bus)
    for mod in ("ncpu_coprocessor.py", "symbiote_bus.py"):
        shutil.copy2(REPO / "cortex_lab" / mod, DELTA / "cortex_lab" / mod)
    (DELTA / "cortex_lab" / "__init__.py").write_text(
        '"""Self-contained CORTEX v66.0.0 (HF v6.0) Neural CPU + Algebraic Coprocessor (NCPU-1.0) runtime."""\n'
        '__version__ = "66.0.0"\n',
        encoding="utf-8",
    )

    # 2. Copy all 7 new trained 55.5B NCPU-1.0 organ & MPU .pt checkpoints into DELTA/organs/
    new_pts = [
        "ncpu_law18_mpu_10slot_55b.pt",
        "organ11_bool_stack_55b.pt",
        "organ12_arith_stack_55b.pt",
        "organ13_interval_b24_55b.pt",
        "organ14_obj_count_55b.pt",
        "organ15_poset_csp_55b.pt",
        "organ16_cruxeval_mpu_55b.pt",
    ]
    added_bytes = 0
    for pname in new_pts:
        src = V66_CKPTS / pname
        assert src.exists(), f"Missing v6.0 checkpoint: {src}"
        dst = DELTA / "organs" / pname
        shutil.copy2(src, dst)
        added_bytes += dst.stat().st_size

    # 3. Copy all 4 Paper IX receipts + Paper IX hero PNG chart
    for rname in (
        "v66_ncpu_architecture_preregistered.json",
        "v66a_semantic_mri_14quiet.json",
        "v66b_ncpu10_law18_law19_bbh27.json",
        "v66c_organ16_cruxeval.json",
    ):
        src = REPO / "data" / rname
        assert src.exists(), f"Missing receipt: {src}"
        shutil.copy2(src, DELTA / "receipts" / rname)

    assert CHART_PNG.exists(), f"Missing Paper IX chart PNG: {CHART_PNG}"
    shutil.copy2(CHART_PNG, DELTA / "assets" / "v66_ncpu_coprocessor_architecture.png")

    # 4. Write upgraded runner + README + MANIFEST_SHA256.json
    (DELTA / "run_qwen4_cortex_v2.py").write_text(RUNNER_V60, encoding="utf-8")
    (DELTA / "README.md").write_text(README_V60, encoding="utf-8")

    files_sha = {}
    for p in sorted(DELTA.rglob("*")):
        if p.is_file() and p.name != "MANIFEST_SHA256.json" and p.suffix not in (".gguf", ".pyc") and "__pycache__" not in p.parts:
            files_sha[p.relative_to(DELTA).as_posix()] = sha256_file(p)

    manifest = {
        "repo_id": REPO_ID,
        "release_tag": "v6.0",
        "cortex_version": "66.0.0",
        "base_gguf_shards": [
            "gguf/Qwen4-35B-A3B-CORTEX-v1-Q4_K_M-00001-of-00003.gguf",
            "gguf/Qwen4-35B-A3B-CORTEX-v1-Q4_K_M-00002-of-00003.gguf",
            "gguf/Qwen4-35B-A3B-CORTEX-v1-Q4_K_M-00003-of-00003.gguf",
        ],
        "files_sha256": files_sha,
    }
    (DELTA / "MANIFEST_SHA256.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[STAGED] {len(files_sha)} files in {DELTA} (7 new v6.0 55.5B checkpoints: {added_bytes / (1024**2):.2f} MB)")

    # 5. Upload lightweight delta folder + create permanent Git tag `v6.0`
    t_up = time.perf_counter()
    api = HfApi()
    commit = api.upload_folder(
        folder_path=str(DELTA),
        repo_id=REPO_ID,
        repo_type="model",
        commit_message="CORTEX v6.0 (Paper IX / v66.0.0): Neural CPU + Algebraic Coprocessor Architecture NCPU-1.0 (55.5B Full-27 BBH 70.44% 0-CoT, CRUXEval-O 100.0%, CRUXEval-I 46%->73%, 7 new 55.5B .pt checkpoints)",
    )
    up_sec = time.perf_counter() - t_up
    print(f"[UPLOADED] v6.0 commit in {up_sec:.2f}s: {commit}")

    try:
        api.create_tag(
            repo_id=REPO_ID,
            repo_type="model",
            tag="v6.0",
            tag_message="CORTEX v6.0 (Paper IX / v66.0.0): NCPU-1.0 Reference Blueprint, Organ 16 Real Python CRUXEval, 7 New 55.5B Checkpoints",
        )
        print("[OK] Created Git tag: v6.0")
    except Exception as e:
        print("[NOTE] tag v6.0:", e)

    # 6. Clean round-trip download from HF + standalone verification with PYTHONPATH=""
    t_rt = time.perf_counter()
    tmp_dir = Path(tempfile.mkdtemp(prefix="cortex_hf_v60_rt_"))
    try:
        snapshot_download(
            repo_id=REPO_ID,
            revision="v6.0",
            local_dir=str(tmp_dir),
            ignore_patterns=["*.gguf", "donor_cores/*"],
        )
        env = os.environ.copy()
        env["PYTHONPATH"] = ""
        proc = subprocess.run(
            [sys.executable, str(tmp_dir / "run_qwen4_cortex_v2.py"), "--verify", "--inspect"],
            cwd=str(tmp_dir),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        print("=== ROUND-TRIP VERIFY STDOUT ===")
        print(proc.stdout)
        if proc.stderr:
            print("=== ROUND-TRIP VERIFY STDERR ===")
            print(proc.stderr)
        assert proc.returncode == 0, f"Round-trip verify failed with exit code {proc.returncode}"
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    rt_sec = time.perf_counter() - t_rt
    print(f"V60_UPLOAD_SEC={up_sec:.2f}s | V60_ROUNDTRIP_SEC={rt_sec:.2f}s | TOTAL_SEC={time.perf_counter() - t0:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
