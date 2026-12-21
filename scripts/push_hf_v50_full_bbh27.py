#!/usr/bin/env python3
"""
Push CORTEX v5.0 (Paper VIII / v65.0.0: Complete ALL 27/27 Official Google BIG-Bench Hard Blind Modular Brain)
as a lightweight modular organ & suite upgrade to `unifiedenergy11/CORTEX` and tag `v5.0`.
Zero 30.64 GiB GGUF re-upload! Includes automatic clean round-trip download + offline SHA-256/CPU load check.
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
CHART_PNG = (
    Path.home()
    / ".gemini/antigravity/brain/fee48e4e-29f6-4c84-99f9-190157a5060b/x_launch_v65/v65_full_bbh27_blind_brain.png"
)
REPO_ID = "unifiedenergy11/CORTEX"

RUNNER_V50 = '''#!/usr/bin/env python3
"""
Standalone Zero-GitHub Live Interactive Brain & Integrity Auditor for CORTEX (`unifiedenergy11/CORTEX`)
========================================================================================================
Release: v5.0 (CORTEX v65.0.0 - Paper VIII: Complete ALL 27/27 Official Google BIG-Bench Hard Blind Brain)

Usage:
  python run_qwen4_cortex_v2.py --verify --inspect        # Offline SHA-256 + 24-checkpoint CPU load audit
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
        organ_factory,
        organ_factory_v2,
        wild_sensory_socket,
    )

    print("CORTEX v65.0.0 (HF v5.0) Self-Contained Runtime Imported Cleanly:")
    print(f"  - live_cortex_chat    : {live_cortex_chat.LiveCortexBrain.__name__}")
    print(f"  - cognitive_bus       : {cognitive_bus.CortexSevenOrganBrain.__name__}")
    print(f"  - organ_factory v1    : {organ_factory.DirectNoetherGroupFactory.__name__}")
    print(f"  - organ_factory v2    : {organ_factory_v2.MultiChartNoetherFactory.__name__}")
    print(f"  - wild_sensory_socket : {wild_sensory_socket.WildEntityPointerHouseholderOrgan.__name__} / {wild_sensory_socket.WildLayer40DiscoveredSE2Organ.__name__}")
    print(f"  - Organ 4 SE(2)       : {cortex_organ_se2.MachineDiscoveredSE2Organ.__name__}")
    print(f"  - Organ 5 v2 8-Gate   : {cortex_organ_bool_recursive.CortexOrganBoolRecursive.__name__}")
    print(f"  - Organ 6 PermSwap    : {cortex_organ_perm.CortexOrganPermSwap.__name__}")
    print(f"  - Organ 8 3D SE(3)    : {cortex_organ_se3.CortexOrganSE3.__name__} / {cortex_organ_se3.MachineDiscoveredSE3Organ.__name__}")
    print(f"  - Organ 9 GL(n) Vault : {cortex_organ_gln.CortexOrganGLn.__name__}")
    print(f"  - Organ 10 Dyck Stack : {cortex_organ_dyck.CortexOrganDyckStack.__name__}")
    print(f"  - Organs 11-15 BBH27  : {cortex_organs_bbh_suite.CortexOrganBoolExprStack.__name__}, {cortex_organs_bbh_suite.CortexOrganArithExprStack.__name__}, {cortex_organs_bbh_suite.CortexOrganIntervalComplement.__name__}, {cortex_organs_bbh_suite.CortexOrganCategoryCounter.__name__}, {cortex_organs_bbh_suite.CortexOrganPosetCSP.__name__}")
    print(f"  - Blind OOD Arbiter   : {cortex_organs_bbh_suite.BlindMultiOrganArbiter.__name__} (10-slot Law 18 OOD Hypersphere Gate)")
    print("\\nSaved Organ Checkpoints (CPU load check):")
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
    ap = argparse.ArgumentParser(description="CORTEX Flagship Modular Anatomical AI (v5.0 Paper VIII + Verifier)")
    ap.add_argument("--verify", action="store_true", help="Verify all non-GGUF artifact SHA-256 hashes")
    ap.add_argument("--inspect", action="store_true", help="Load and inspect all saved organ checkpoints")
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
                print("\\n=== CORTEX v5.0 LIVE INTERACTIVE MODULAR BRAIN (ZERO MODE FLAGS) ===")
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

README_V50 = """---
license: mit
tags:
  - cortex
  - modular-anatomical-ai
  - self-growing-ai
  - big-bench-hard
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

# CORTEX: Modular Anatomical AI (Base Host: Qwen4-35B-A3B-Q4_K_M)

**Author:** James Jackson ([@unifiedenergy11](https://x.com/unifiedenergy11))  
**Paper VIII Monograph:** [Complete ALL 27/27 Official Google BIG-Bench Hard Blind Modular Brain (CORTEX v65.0.0)](https://jacksonjp0311-gif.github.io/cortex-artificial-cognition/full-bbh27-blind-modular-brain.html)  
**Paper VII Monograph:** [Beyond Chain-of-Thought on 4,000 Official Google BBH Evaluations (CORTEX v64.0.0)](https://jacksonjp0311-gif.github.io/cortex-artificial-cognition/beyond-chain-of-thought-external-bbh.html)  
**Paper VI Monograph:** [Self-Growing, Polyphonic, Beyond-Transformer Modular Intelligence (CORTEX v62.0.0)](https://jacksonjp0311-gif.github.io/cortex-artificial-cognition/self-growing-modular-intelligence.html)  
**Paper V Monograph:** [Modular Anatomical AI (CORTEX v57.0.0)](https://jacksonjp0311-gif.github.io/cortex-artificial-cognition/modular-anatomical-ai.html)  
**GitHub Code & 99-Check Offline Verifier:** [github.com/jacksonjp0311-gif/cortex-artificial-cognition](https://github.com/jacksonjp0311-gif/cortex-artificial-cognition)

![CORTEX v5.0 Paper VIII Complete ALL 27/27 Official Google BBH Scorecard](assets/v65_full_bbh27_blind_brain.png)

> **One Living Flagship Repository:** CORTEX evolves continuously in place. Base 30.64 GiB GGUF weights stay stable so every new cognitive organ suite ships as a lightweight upgrade. Every historical milestone is permanently frozen as a Git tag (`v1.1`, `v2.0`, `v2.1`, `v3.0`, `v4.0`, `v5.0`) for bit-exact scientific reproducibility.

---

## Release Notes & Version History

| Release Tag | Date | Summary of Breakthroughs | Base GGUF Re-Download Required? |
| :--- | :--- | :--- | :---: |
| **`v5.0`** *(latest `main`)* | Dec 18, 2026 | **Paper VIII Complete ALL 27/27 Official Google BIG-Bench Hard Blind Modular Brain (`v65A` + `v65B`, `14,372` Blind Evals, Zero Cherry-Picking):** Added **Organs 11 to 15** (`cortex_organs_bbh_suite.py`: `Z_2` Bool Stack, Compound-BPE `(Z,+,*,-)` Ring Stack with zero `eval()`, `B^24` Interval Complement, Two-Hemisphere Category Counter, `S_K` Poset CSP) behind a blind 10-slot router with **Law 18 Centroid-Cosine OOD Hypersphere Gating** (`0/6,511` BBH train leakage). Slashed quiet-task false positives **31x** (`35.39% -> 1.14%`, `formal_fallacies` `-50.8 pp -> +0.0 pp`). On ALL 27/27 BBH subtasks: **`55.5B Qwen4 + Law 18 Blind CORTEX` hit `68.00%` with `0` thinking tokens**, beating Base Direct (`54.22%`, `+13.78 pp`) and Think-256 (`63.70%`, `170.5` avg tok, `+4.30 pp`) at `0.000000b` 248K chat KL! Across all `6,511` Qs: `1.5B Qwen2.5` hit `55.98%` (`+19.12 pp`, **6 separate 250/250 = 100.0% sweeps**), and attention-free **`Mamba-130M`** hit **`46.80%`** (`+20.74 pp`), beating unmodified `12x` larger `Qwen2.5-1.5B` (`36.85%`) by `+9.95 pp`! | **No!** (`< 1 MB` modular suite + receipts) |
| **`v4.0`** *(frozen tag)* | Dec 17, 2026 | **Paper VII Beyond Chain-of-Thought on 4,000 Official Google BBH Evals (`v63A`-`v64`):** Organ 10 (`F_4` Dyck Stack) + Direct Deep Sensory Sockets across 4 species (`427x` scale): `1,000/1,000 (100.0%)` on `dyck_languages` and `v61` discovered `SE(2)` `navigate`; `97.0%` (`1.5B`) & `94.3%` (`130M Mamba`) vs `55.5B` Direct (`35.3%`) / Think-256 (`60.6%`), `0.000000b` KL. | **No!** (`~10 MB` modular organ upgrade) |
| **`v3.0`** *(frozen tag)* | Dec 17, 2026 | **Paper VI Self-Growing, Polyphonic, Beyond-Transformer Modular AI (`v58`-`v62`):** Organ 5 v2 (`8-gate Z_2`), Organ 8 (3D `SE(3)`, `100%` vs `0%` Think-512), Organ 9 (`GL(n)` 3-vault), `MultiChartNoetherFactory` (`10^-14` MSE + `3/3` poison refusal), autonomous `7 -> 9` self-growth (`182/182 = 100%`, `0.000000b` KL), braided 3-domain paragraphs (`93.3%`), 6-species PCIe incl. `Mamba-130M`. | **No!** (`~9.3 MB` modular organ upgrade) |
| **`v2.1`** *(frozen tag)* | Dec 17, 2026 | **Live 1-Command Interactive 7-Organ Brain (`--chat` / `--prompt` / `--demo-suite`) + 7B BF16 Donor Cores (`donor_cores/`):** Single dual-mode `llama-server`, live telemetry strip, and all 8 raw 7B BF16 donor + cross-family `.pt` checkpoints. | **No!** (`~50 KB` runtime upgrade) |
| **`v2.0`** *(frozen tag)* | Dec 17, 2026 | **7-Organ Zero-Mode Modular Brain + Machine-Discovered `SE(2)` Organ:** Added Organs 4-7, `BasalGangliaArbiter` (`152/152 = 100%`, `0.000000b` KL), live Machine-Discovered `SE(2)` (`100%` on 55.5B), and `95.6% (86/90)` messy English stories. | **No!** (`~15.6 MB` modular organ upgrade) |
| **`v1.1`** *(frozen tag)* | Dec 17, 2026 | **Permanent Rank-1 GGUF Surgery + 3 Cross-Species 43K Organs:** First quantized 55.5B Qwen4 release (`0/256` MoE experts touched, `+22.9 pp` blind lying code review, `95.0% = 95.0%` GSM8K, `12/12` bit-identical chat). | Initial 30.64 GiB base shards |

---

## New in `v5.0`: Complete ALL 27/27 Official Google BIG-Bench Hard Scorecard (Zero Cherry-Picking)

| System & Protocol | All 27/27 Macro | Covered 13 Subtasks | Quiet 14 Subtasks | Quiet-14 False Positives | Thinking Tokens | Max Chat KL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Mamba-130M Base Direct** (0 Attn, `N=6,511`) | `26.06%` | `23.94%` | `28.03%` | baseline | `0` | baseline |
| **Qwen2.5-1.5B Base Direct** (`N=6,511`) | `36.85%` | `33.02%` | `40.42%` | baseline | `0` | baseline |
| **Mamba-130M + Blind CORTEX** (`v65A`, `N=6,511`) | **`46.80%` (`+20.74 pp`)** | **`71.48%`** | `23.88%` | `24.23%` (pre-Law 18) | **`0`** | **`0.000000 b`** |
| **Qwen4-55.5B Base Direct** (`v65B`, `N=1,350`) | `54.22%` | `45.85%` | `62.00%` | baseline | `0` | baseline |
| **Qwen2.5-1.5B + Blind CORTEX** (`v65A`, `N=6,511`) | **`55.98%` (`+19.12 pp`)** | **`80.43%`** | `33.27%` | `35.39%` (pre-Law 18) | **`0`** | **`0.000000 b`** |
| **Qwen4-55.5B Base Think-256** (`v65B`, `N=270`) | `63.70%` | `68.46%` | `59.29%` | baseline | `170.5 avg` | baseline |
| **Qwen4-55.5B + Law 18 OOD Blind CORTEX** (`v65B`, `N=1,350`) | **`68.00%` (`+13.78 pp` vs Dir / `+4.30 pp` vs Think!)** | **`75.08%`** | **`61.43%` (`-0.57 pp`)** | **`1.14%` (`8/700`, 31x cut!)** | **`0`** | **`0.000000 b`** |

---

## Honest Scientific Boundaries (Published Verbatim)

1. **`v65A` Pre-Law 18 Quiet OOD Misfire (`PARTIAL_PASS`, SHA `824a8eda75c2`):** Unconstrained softmax routing misfired on unseen `formal_fallacies` (`-50.8 pp` on 1.5B, `-47.2 pp` on Mamba), motivating **Law 18 (Centroid-Cosine OOD Hypersphere Gate)** which cut quiet FP 31x (`35.39% -> 1.14%`) and restored `formal_fallacies` to `100.0%` quiet (`+0.0 pp`) in `v65B` using strictly synthetic training centroids (`0` BBH data).
2. **`v65B` Law 19 Deficit-Gated Mounting on `logical_deduction_3/5/7` (`PARTIAL_PASS`, SHA `d0ab8cb71c78`):** `PosetCSP` helped 1.5B (`+17.2` to `+28.8 pp`) and 130M Mamba (`+7.2` to `+8.8 pp`), yet hurt 55.5B Qwen4 (`-50 / -26 / -34 pp`) where Base Direct already scored up to `92.0%`. Autonomous brains must mount an organ only when held-out organ accuracy exceeds base host accuracy.
3. **Scope Precision:** CORTEX algebraic organs solve structured symbolic, spatial, logical, interval, and state-tracking problems exactly while leaving open-ended commonsense and language subtasks untouched (`QUIET_HOST`).

---

## Quick Start (Zero GitHub Clone Needed)

### 1. Verify All `v5.0` Organs & SHA-256 Integrity (Fast ~36 MB Download, Excludes 30.6 GiB GGUF)
```bash
pip install huggingface_hub torch numpy requests
hf download unifiedenergy11/CORTEX --exclude "*.gguf" --local-dir ./CORTEX
cd CORTEX
python run_qwen4_cortex_v2.py --verify --inspect
python run_qwen4_cortex_v2.py --demo-suite   # Live modular brain showcase
python run_qwen4_cortex_v2.py --chat         # Live interactive zero-mode chat
```

### 2. Pin Any Historical Frozen Snapshot (`v1.1`, `v2.0`, `v2.1`, `v3.0`, `v4.0`, `v5.0`)
```bash
hf download unifiedenergy11/CORTEX --revision v5.0 --local-dir ./CORTEX-v5.0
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
    assert "\u2014" not in README_V50 and "\u2013" not in README_V50, "AI dash detected in README_V50!"

    pycache = DELTA / "cortex_lab" / "__pycache__"
    if pycache.exists():
        shutil.rmtree(pycache)

    # 1. Copy new v5.0 runtime module (Organs 11-15 + Law 18 Blind OOD Arbiter)
    shutil.copy2(REPO / "cortex_lab" / "cortex_organs_bbh_suite.py", DELTA / "cortex_lab" / "cortex_organs_bbh_suite.py")
    (DELTA / "cortex_lab" / "__init__.py").write_text(
        '"""Self-contained CORTEX v65.0.0 (HF v5.0) Complete ALL 27/27 Google BBH Modular AI runtime."""\n'
        '__version__ = "65.0.0"\n',
        encoding="utf-8",
    )

    # 2. Copy all v65 sealed receipts + Paper VIII PNG chart
    for rname in (
        "v65_full_bbh27_preregistered.json",
        "v65a_full_bbh27_blind_brain.json",
        "v65b_full_bbh27_55b_qwen4.json",
    ):
        src = REPO / "data" / rname
        assert src.exists(), f"Missing receipt: {src}"
        shutil.copy2(src, DELTA / "receipts" / rname)

    assert CHART_PNG.exists(), f"Missing Paper VIII chart PNG: {CHART_PNG}"
    shutil.copy2(CHART_PNG, DELTA / "assets" / "v65_full_bbh27_blind_brain.png")

    # 3. Write upgraded runner + README + MANIFEST_SHA256.json
    (DELTA / "run_qwen4_cortex_v2.py").write_text(RUNNER_V50, encoding="utf-8")
    (DELTA / "README.md").write_text(README_V50, encoding="utf-8")

    files_sha = {}
    for p in sorted(DELTA.rglob("*")):
        if p.is_file() and p.name != "MANIFEST_SHA256.json" and p.suffix not in (".gguf", ".pyc") and "__pycache__" not in p.parts:
            files_sha[p.relative_to(DELTA).as_posix()] = sha256_file(p)

    manifest = {
        "repo_id": REPO_ID,
        "release_tag": "v5.0",
        "cortex_version": "65.0.0",
        "base_gguf_shards": [
            "gguf/Qwen4-35B-A3B-CORTEX-v1-Q4_K_M-00001-of-00003.gguf",
            "gguf/Qwen4-35B-A3B-CORTEX-v1-Q4_K_M-00002-of-00003.gguf",
            "gguf/Qwen4-35B-A3B-CORTEX-v1-Q4_K_M-00003-of-00003.gguf",
        ],
        "files_sha256": files_sha,
    }
    (DELTA / "MANIFEST_SHA256.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[STAGED] {len(files_sha)} files in {DELTA} for HF v5.0 (CORTEX v65.0.0)")

    # 4. Upload lightweight delta folder + create permanent Git tag `v5.0`
    t_up = time.perf_counter()
    api = HfApi()
    commit = api.upload_folder(
        folder_path=str(DELTA),
        repo_id=REPO_ID,
        repo_type="model",
        commit_message="CORTEX v5.0 (Paper VIII / v65.0.0): Complete ALL 27/27 Official Google BBH Blind Modular Brain (55.5B Law 18 OOD CORTEX 68.0% vs 54.2% Direct & 63.7% Think-256, 130M Mamba 46.8% vs 1.5B Base 36.9%, 0.000000b Chat KL)",
    )
    up_sec = time.perf_counter() - t_up
    print(f"[UPLOADED] v5.0 commit in {up_sec:.2f}s: {commit}")

    try:
        api.create_tag(
            repo_id=REPO_ID,
            repo_type="model",
            tag="v5.0",
            tag_message="CORTEX v5.0 (Paper VIII / v65.0.0): Complete ALL 27/27 Official Google BBH Blind Brain, Organs 11-15, Law 18 OOD Hypersphere Gate",
        )
        print("[OK] Created Git tag: v5.0")
    except Exception as e:
        print("[NOTE] tag v5.0:", e)

    # 5. Clean round-trip download from HF + standalone verification with PYTHONPATH=""
    t_rt = time.perf_counter()
    tmp_dir = Path(tempfile.mkdtemp(prefix="cortex_hf_v50_rt_"))
    try:
        snapshot_download(
            repo_id=REPO_ID,
            revision="v5.0",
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
    print(f"V50_UPLOAD_SEC={up_sec:.2f}s | V50_ROUNDTRIP_SEC={rt_sec:.2f}s | TOTAL_SEC={time.perf_counter() - t0:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
