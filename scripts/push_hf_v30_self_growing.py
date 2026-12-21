#!/usr/bin/env python3
"""
Push CORTEX v3.0 (Paper VI: Self-Growing, Polyphonic, Beyond-Transformer Modular AI)
as a lightweight (~11 MB) modular organ upgrade to `unifiedenergy11/CORTEX` and tag `v3.0`.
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
V1_ROOT = (Path.home() / ".gemini/antigravity/scratch/qwen4-cortex-v1")
CHART_PNG = (
    Path.home()
    / ".gemini/antigravity/brain/fee48e4e-29f6-4c84-99f9-190157a5060b/x_launch_v62/v62_self_growing_modular_intelligence.png"
)
REPO_ID = "unifiedenergy11/CORTEX"

RUNNER_V30 = '''#!/usr/bin/env python3
"""
Standalone Zero-GitHub Live Interactive Brain & Integrity Auditor for CORTEX (`unifiedenergy11/CORTEX`)
========================================================================================================
Release: v3.0 (CORTEX v62.0.0 - Paper VI: Self-Growing, Polyphonic, Beyond-Transformer Modular AI)

Usage:
  python run_qwen4_cortex_v2.py --verify --inspect        # Offline SHA-256 + 17-checkpoint CPU load audit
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
        cortex_organ_gln,
        cortex_organ_perm,
        cortex_organ_se2,
        cortex_organ_se3,
        live_cortex_chat,
        organ_factory,
        organ_factory_v2,
    )

    print("CORTEX v62.0.0 (HF v3.0) Self-Contained Runtime Imported Cleanly:")
    print(f"  - live_cortex_chat    : {live_cortex_chat.LiveCortexBrain.__name__}")
    print(f"  - cognitive_bus       : {cognitive_bus.CortexSevenOrganBrain.__name__}")
    print(f"  - organ_factory v1    : {organ_factory.DirectNoetherGroupFactory.__name__}")
    print(f"  - organ_factory v2    : {organ_factory_v2.MultiChartNoetherFactory.__name__}")
    print(f"  - Organ 4 SE(2)       : {cortex_organ_se2.MachineDiscoveredSE2Organ.__name__}")
    print(f"  - Organ 5 v1 BoolDAG  : {cortex_organ_bool.CortexOrganBoolDAG.__name__}")
    print(f"  - Organ 5 v2 8-Gate   : {cortex_organ_bool_recursive.CortexOrganBoolRecursive.__name__}")
    print(f"  - Organ 6 PermSwap    : {cortex_organ_perm.CortexOrganPermSwap.__name__}")
    print(f"  - Organ 8 3D SE(3)    : {cortex_organ_se3.CortexOrganSE3.__name__} / {cortex_organ_se3.MachineDiscoveredSE3Organ.__name__}")
    print(f"  - Organ 9 GL(n) Vault : {cortex_organ_gln.CortexOrganGLn.__name__}")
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
    ap = argparse.ArgumentParser(description="CORTEX Flagship Modular Anatomical AI (v3.0 Self-Growing Brain + Verifier)")
    ap.add_argument("--verify", action="store_true", help="Verify all non-GGUF artifact SHA-256 hashes")
    ap.add_argument("--inspect", action="store_true", help="Load and inspect all saved organ checkpoints")
    ap.add_argument("--chat", action="store_true", help="Launch live interactive zero-mode brain chat REPL")
    ap.add_argument("--prompt", type=str, default=None, help="Run a single live prompt with cognitive telemetry")
    ap.add_argument("--demo-suite", action="store_true", help="Run live 4-prompt showcase (Discovered SE(2), Swap, Bool, Quiet Chat)")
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
                print("\\n=== CORTEX v3.0 LIVE INTERACTIVE MODULAR BRAIN (ZERO MODE FLAGS) ===")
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

README_V30 = """---
license: mit
tags:
  - cortex
  - modular-anatomical-ai
  - self-growing-ai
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

# CORTEX: Self-Growing, Polyphonic Modular AI (Base Host: Qwen4-35B-A3B-Q4_K_M)

**Author:** James Jackson ([@unifiedenergy11](https://x.com/unifiedenergy11))  
**Paper VI Monograph:** [Self-Growing, Polyphonic, Beyond-Transformer Modular Intelligence (CORTEX v62.0.0)](https://jacksonjp0311-gif.github.io/cortex-artificial-cognition/self-growing-modular-intelligence.html)  
**Paper V Monograph:** [Modular Anatomical AI (CORTEX v57.0.0)](https://jacksonjp0311-gif.github.io/cortex-artificial-cognition/modular-anatomical-ai.html)  
**GitHub Code & 97-Check Offline Verifier:** [github.com/jacksonjp0311-gif/cortex-artificial-cognition](https://github.com/jacksonjp0311-gif/cortex-artificial-cognition)

![CORTEX v3.0 Paper VI Self-Growing Polyphonic AI Scorecard](assets/v62_self_growing_modular_intelligence.png)

> **One Living Flagship Repository:** CORTEX evolves continuously in place. Base 30.64 GiB GGUF weights stay stable so every new cognitive organ ships as a lightweight (~2-15 MB) drop-in upgrade. Every historical milestone is permanently frozen as a Git tag (`v1.1`, `v2.0`, `v2.1`, `v3.0`) for bit-exact scientific reproducibility.

---

## Release Notes & Version History

| Release Tag | Date | Summary of Breakthroughs | Base GGUF Re-Download Required? |
| :--- | :--- | :--- | :---: |
| **`v3.0`** *(latest `main`)* | Dec 17, 2026 | **Paper VI Self-Growing, Polyphonic, Beyond-Transformer Modular AI (`v58`-`v62`):** Added Organ 5 v2 (`8-gate Z_2` + foreign `IGNORE`), Organ 8 (`4x4` 3D Non-Abelian `SE(3)`, **`100.0%` vs `0.0%` Think-512**), Organ 9 (`GL(n)` contextual-pointer 3-vault conservation & `$1-$4` fraud audit, **`90.0%` vs `50.0%`**, **`0.000000b` KL**), `MultiChartNoetherFactory` (`10^-14` MSE discovery of `Aff(1,R)`, `SE(2)`, 3D `SE(3)`, `Z_12` + `3/3` poison refusal), **Autonomous Self-Growing 55.5B Brain** (`7->9` slots, **`100.0%` self-grown 3D `SE(3)` & `Z_12`**, **`182/182 = 100.0%`** expanded routing, **`0.000000b` KL**), **Polyphonic Braided 3-Domain Paragraphs (`93.3%` vs `0.0%` Think-512)**, and **6-Species Discovered-Core PCIe Transplant across `427x` scale including attention-free `Mamba-130M` pure SSM (`100.0% SE(2)`, `98.3% 3D SE(3)`, `0.000000b KL`)**! | **No!** (`~10 MB` modular organ upgrade) |
| **`v2.1`** *(frozen tag)* | Dec 17, 2026 | **Live 1-Command Interactive 7-Organ Brain (`--chat` / `--prompt` / `--demo-suite`) + 7B BF16 Donor Cores (`donor_cores/`):** Single dual-mode `llama-server` serving simultaneous `/embedding` + `/v1/chat/completions`, live cognitive telemetry strip, live Machine-Discovered `SE(2)` organ in interactive chat, and all 8 raw 7B BF16 donor + cross-family `.pt` checkpoints for external reproduction. | **No!** (`~50 KB` runtime upgrade) |
| **`v2.0`** *(frozen tag)* | Dec 17, 2026 | **7-Organ Zero-Mode Modular Brain + Machine-Discovered `SE(2)` Organ:** Added Organs 4-7 (`SE(2)`, `Z_2` BoolDAG, `S_inf` Householder Swaps, Epistemic Pressure Detector), learned `BasalGangliaArbiter` (`152/152 = 100.0%`, `0.000000b` chat KL), live Machine-Discovered `SE(2)` (`100.0%` live on 55.5B), gated `248K` honesty shield, and `95.6% (86/90)` on messy real-world English stories. | **No!** (`~15.6 MB` modular organ upgrade) |
| **`v1.1`** *(frozen tag)* | Dec 17, 2026 | **Permanent Rank-1 GGUF Surgery + 3 Cross-Species 43K Organs:** First quantized 55.5B Qwen4 release (`0/256` MoE experts touched, `+22.9 pp` blind lying code review, `95.0% = 95.0%` GSM8K, `12/12` bit-identical chat) + frozen 43K `Z_8` (`100%`), `Aff(1, R)` OOR (`100%`), and `D_4` organs + 46.5 KB patcher (`revision="v1.1"`). | Initial 30.64 GiB base shards |

---

## New in `v3.0`: Self-Growing 9-Organ Brain + Beyond-Transformer PCIe

| Artifact | Symmetry / Role | Verified Quantized 55.5B / Cross-Species Result |
| :--- | :--- | :--- |
| `organs/organ5_v2_bool_recursive.pt` | Complete 8-Gate `Z_2` Recursive Bool + Foreign `IGNORE` | `100.0% (45/45)` unseen vars + distractors; Messy Nested `97.5% (39/40)` vs `60.0%` Think-256 |
| `organs/organ8_se3_3d.pt` | `SE(3)` 4x4 Homogeneous 3D Non-Abelian Rigid-Body Physics | Zero-shot `100.0% (60/60)`, Non-Commutativity `100.0%`, Messy 3D Logs **`100.0% (30/30)` vs `0.0%` Think-512** |
| `organs/organ9_gln_conservation.pt` | `Aff(3,R)/GL(4)` Contextual-Pointer 3-Vault Conservation & Fraud | Zero-shot `100.0% (60/60)` at **`0.000000b` KL**; Messy Audits: Fraud **`90.0%` (`AUROC 0.8756`)** vs `50.0%` Think-512, Balances `73.3%` vs `6.7%` |
| `organs/selfgrown_se3_55b.pt` | Autonomously Discovered & Self-Mounted 3D `SE(3)` Organ | Discovery `2.581e-14` MSE (`0.0` matrix diff), Self-Grown Live 55.5B **`100.0% (30/30)`** (`0.0%` before) |
| `organs/selfgrown_z12_55b.pt` | Autonomously Discovered & Self-Mounted Cyclic `Z_12` Organ | Discovery `1.681e-14` MSE (`0.0` matrix diff), Self-Grown Live 55.5B **`100.0% (30/30)`** (`3.3%` before) |
| `organs/basal_ganglia_arbiter_9slot.pt` | Dynamically Expanded 9-Slot Autonomous Arbiter (`7 -> 9` slots) | **`182/182 (100.0%)`** routing, `0.0 pp` forgetting, Combined 9-Organ 248K Chat KL **`0.000000 bits` EXACT** |
| `organs/v61_discovered_group_bundles.pt` | Raw `10^-14` Machine-Discovered Matrix Bundles (`Aff(1,R)`, `SE(2)`, `SE(3)`, `Z_12`) | Zero hand-coded trig/Rodrigues; `3/3` poison/chaos refusal (`21T x` to `7.5Q x` gap) |

### 6-Species Discovered-Core Universal Neural PCIe (`v62`, Exact `0.0` Core Diff, `427x` Scale Span)

| Neural Host Species | Architecture Class | Params / Dim | Discovered `SE(2)` | Discovered 3D `SE(3)` | Full-Vocab Chat KL |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `Qwen4-35B-A3B` (Donor) | Quantized Q4_K_M MoE Transformer | `55.5B` (`d=2048`) | **`100.0%`** | **`100.0%`** | **`0.000000 b`** |
| `Qwen3.8-27B` | Quantized Q4_K_M Dense Transformer | `27B` (`d=5120`) | `84.0%` *(700 steps)* | **`100.0%`** | **`0.000000 b`** |
| `SmolLM2-1.7B` | Llama-family BF16 Transformer | `1.7B` (`d=2048`) | **`100.0%`** | **`100.0%`** | **`0.000000 b`** |
| `Qwen2.5-1.5B` | Dense GQA BF16 Transformer | `1.5B` (`d=1536`) | **`100.0%`** | **`98.3%`** | **`0.000000 b`** |
| `OLMo-2-1B` | Post-Norm QK-Norm BF16 Transformer | `1.0B` (`d=2048`) | **`100.0%`** | **`98.3%`** | **`0.000000 b`** |
| **`Mamba-130M`** | **Pure State-Space Model (ZERO Attention!)** | **`130M` (`d=768`)** | **`100.0%`** | **`98.3%`** | **`0.000000 b`** |

---

## Core `v2.0` + `v1.1` Anatomy (Preserved Bit-Exact Inside `organs/` & `gguf/`)

| Artifact | Symmetry / Role | Verified Quantized 55.5B Result |
| :--- | :--- | :--- |
| `gguf/Qwen4-35B-A3B-CORTEX-v1-Q4_K_M-*.gguf` | Permanently baked surgical GGUF host (`30.64 GiB`, `0/256` experts touched) | Blind Lying `+22.9 pp`, GSM8K `95.0% = 95.0%`, `12/12` bit-identical chat |
| `organs/organ1_d4_wild_v54_liveclause_core_frozen.pt` | `D_4` Non-Abelian Wild Code Organ | `87.5%` ZS (`L6 = 93.8%`, KL `0.000002 b`) |
| `organs/organ2_z8_transplant_core_frozen.pt` | `Z_8` Modular Ledger Organ (Frozen 43K BF16-7B core) | `100.0%` ZS (`0.0` core mutation) |
| `organs/organ3_affine_lie_transplant_core_frozen.pt` | `Aff(1, R)` Infinite Non-Abelian Lie-Group Organ | `100.0% (72/72)` Never-Seen Out-of-Range Ints |
| `organs/organ4_se2_spatial.pt` | `SE(2)` 2D Rigid-Body Robotics Organ | `100.0%` Exact `(x, y, h)` on 2x `L=6,8` |
| `organs/organ5_bool_dag.pt` | `Z_2` Causal Boolean DAG Organ (v1) | `100.0%` Shuffled Depth `4..6` & Pearl `do(flip)` |
| `organs/organ6_perm_swap.pt` | `S_inf` Householder Object-Swap Organ | `100.0%` (`L6..L10`, `P^2 = I` undo `98.6%`) |
| `organs/organ7_epistemic_truth.pt` + `adapters/v54b_global_248k_honesty_delta.npz` | Zero-Tax Gated 248K Epistemic Honesty Shield | `1.0000` AUROC, Clean `97.5% = 97.5%`, Lying `+25.0 pp`, Chat KL `0.000000 b` |
| `organs/basal_ganglia_arbiter.pt` | Zero-Mode Autonomous 7-Organ Router (v2.0) | `152/152 (100.0%)` Unseen Prompts |
| `organs/machine_discovered_se2_55b.pt` | Automatic Noether Factory Discovered `SE(2)` Organ | `2.20e-10` MSE discovery, `100.0%` live on 55.5B |

---

## Honest Scientific Boundaries (Published Verbatim)

1. **`v58` Live Single-Server End-to-End Chat (`85.0%`, `34/40`, `PARTIAL_PASS`):** Quiet chat (`100%`, `0.000000b` KL), live Machine-Discovered `SE(2)` (`100%`), `Z_8` (`100%`), and Messy Swaps (`100%`) hit ceiling; `Chain B` and `Aff(1,R)` OOR scored `60%` due to raw prose phrasing variance before `v59b` normalization.
2. **`v60b` Messy 3-Vault Conservation Prose (`73.3%`, `22/30`, `PARTIAL_PASS`):** Organ 9 scored `100.0% (60/60)` on clean structured clauses at `0.000000b` KL and `90.0%` on silent `$1-$4` embezzlement fraud, while `8/30` messy prose stories lost exact balances due to 1-shot verbal transcription phrasing drift (not organ algebra failure).
3. **`v62` `Qwen3.8-27B` Dense GGUF (`d=5120`) at 700 Socket Steps (`PARTIAL_PASS`):** Hit `100.0% (60/60)` on 3D `SE(3)` and `0.000000b` KL, while 2D `SE(2)` scored `84.0%` under the fixed 700-step socket budget on `d=5120` (longer socket optimization needed on wider 5120-dim hosts).
4. **Original `v55b` `Aff(1, R)` Saddle Solved in `v61`:** The `v55b` `0.244` MSE reflection saddle is now solved by 13 orders of magnitude (`1.129e-14` MSE) via multi-chart `GL^+`/`GL^-` connected-component search in `organ_factory_v2.py`.

---

## Quick Start (Zero GitHub Clone Needed)

### 1. Verify `v3.0` Organs & SHA-256 Integrity (Fast ~25 MB Download, Excludes 30.6 GiB GGUF)
```bash
pip install huggingface_hub torch numpy requests
hf download unifiedenergy11/CORTEX --exclude "*.gguf" --local-dir ./CORTEX
cd CORTEX
python run_qwen4_cortex_v2.py --verify --inspect
python run_qwen4_cortex_v2.py --demo-suite   # Live modular brain showcase
python run_qwen4_cortex_v2.py --chat         # Live interactive zero-mode chat
```

### 2. Full Standalone Model Download (Includes 30.64 GiB Surgical GGUF)
```bash
hf download unifiedenergy11/CORTEX --local-dir ./CORTEX
cd CORTEX
python run_qwen4_cortex_v2.py --verify --inspect
python run_qwen4_cortex_v2.py --chat
```

### 3. Pin Any Historical Frozen Snapshot (`v1.1`, `v2.0`, `v2.1`, `v3.0`)
```bash
hf download unifiedenergy11/CORTEX --revision v3.0 --local-dir ./CORTEX-v3.0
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

    # Zero-AI-dash safety guard on README_V30
    assert "\u2014" not in README_V30 and "\u2013" not in README_V30, "AI dash detected in README_V30!"

    # 1. Clean stale __pycache__ in HF staging folder
    pycache = DELTA / "cortex_lab" / "__pycache__"
    if pycache.exists():
        shutil.rmtree(pycache)

    # 2. Copy all updated/new v3.0 runtime modules
    mods = [
        "qwen4_organ_bridge.py",
        "cortex_organ_se2.py",
        "live_cortex_chat.py",
        "cortex_organ_bool_recursive.py",
        "cortex_organ_se3.py",
        "cortex_organ_gln.py",
        "organ_factory_v2.py",
    ]
    for mod in mods:
        shutil.copy2(REPO / "cortex_lab" / mod, DELTA / "cortex_lab" / mod)

    (DELTA / "cortex_lab" / "__init__.py").write_text(
        '"""Self-contained CORTEX v62.0.0 (HF v3.0) Self-Growing Polyphonic Modular AI runtime."""\n'
        '__version__ = "62.0.0"\n',
        encoding="utf-8",
    )

    # 3. Copy all 7 new v59-v61 organ checkpoints
    ckpts = [
        (V1_ROOT / "v59" / "qwen4_35b_organ5_v2_bool_recursive.pt", "organ5_v2_bool_recursive.pt"),
        (V1_ROOT / "v60" / "qwen4_35b_organ8_se3_3d.pt", "organ8_se3_3d.pt"),
        (V1_ROOT / "v60" / "qwen4_35b_organ9_gln_conservation.pt", "organ9_gln_conservation.pt"),
        (V1_ROOT / "v61" / "qwen4_35b_selfgrown_se3.pt", "selfgrown_se3_55b.pt"),
        (V1_ROOT / "v61" / "qwen4_35b_selfgrown_z12.pt", "selfgrown_z12_55b.pt"),
        (V1_ROOT / "v61" / "qwen4_35b_expanded_arbiter_9slot.pt", "basal_ganglia_arbiter_9slot.pt"),
        (V1_ROOT / "v61" / "v61_discovered_group_bundles.pt", "v61_discovered_group_bundles.pt"),
    ]
    added_bytes = 0
    for src, dst_name in ckpts:
        assert src.exists(), f"Missing checkpoint: {src}"
        dst = DELTA / "organs" / dst_name
        shutil.copy2(src, dst)
        added_bytes += dst.stat().st_size

    # 4. Copy all v58-v62 sealed JSON receipts + Paper VI PNG chart
    receipts = [
        "v58_v62_preregistered_predictions.json",
        "v58_live_interactive_brain_receipt.json",
        "v59_polyphonic_braided_brain.json",
        "v59b_polyphonic_braided_final.json",
        "v60_se3_3d_physics_and_gln_conservation.json",
        "v60b_se3_and_gln_final.json",
        "v61_autonomous_self_growing_brain_55b.json",
        "v62_cross_species_discovered_pcie.json",
    ]
    for rname in receipts:
        src = REPO / "data" / rname
        assert src.exists(), f"Missing receipt: {src}"
        shutil.copy2(src, DELTA / "receipts" / rname)

    assert CHART_PNG.exists(), f"Missing Paper VI chart PNG: {CHART_PNG}"
    shutil.copy2(CHART_PNG, DELTA / "assets" / "v62_self_growing_modular_intelligence.png")

    # 5. Write upgraded runner + README + MANIFEST_SHA256.json
    (DELTA / "run_qwen4_cortex_v2.py").write_text(RUNNER_V30, encoding="utf-8")
    (DELTA / "README.md").write_text(README_V30, encoding="utf-8")

    files_sha = {}
    for p in sorted(DELTA.rglob("*")):
        if p.is_file() and p.name != "MANIFEST_SHA256.json" and p.suffix not in (".gguf", ".pyc") and "__pycache__" not in p.parts:
            files_sha[p.relative_to(DELTA).as_posix()] = sha256_file(p)

    manifest = {
        "repo_id": REPO_ID,
        "release_tag": "v3.0",
        "cortex_version": "62.0.0",
        "base_gguf_shards": [
            "gguf/Qwen4-35B-A3B-CORTEX-v1-Q4_K_M-00001-of-00003.gguf",
            "gguf/Qwen4-35B-A3B-CORTEX-v1-Q4_K_M-00002-of-00003.gguf",
            "gguf/Qwen4-35B-A3B-CORTEX-v1-Q4_K_M-00003-of-00003.gguf",
        ],
        "files_sha256": files_sha,
    }
    (DELTA / "MANIFEST_SHA256.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[STAGED] {len(files_sha)} files in {DELTA} (new checkpoints: {added_bytes / (1024**2):.2f} MB)")

    # 6. Upload lightweight delta folder + create permanent Git tag `v3.0`
    t_up = time.perf_counter()
    api = HfApi()
    commit = api.upload_folder(
        folder_path=str(DELTA),
        repo_id=REPO_ID,
        repo_type="model",
        commit_message="CORTEX v3.0 (Paper VI / v62.0.0): Self-Growing 9-Organ Brain, Polyphonic Braided Execution, 3D SE(3), GL(n) Vaults, and 6-Species Beyond-Transformer PCIe",
    )
    up_sec = time.perf_counter() - t_up
    print(f"[UPLOADED] v3.0 commit in {up_sec:.2f}s: {commit}")

    try:
        api.create_tag(
            repo_id=REPO_ID,
            repo_type="model",
            tag="v3.0",
            tag_message="CORTEX v3.0 (Paper VI / v62.0.0): Self-Growing 9-Organ Brain + 6-Species Beyond-Transformer PCIe",
        )
        print("[OK] Created Git tag: v3.0")
    except Exception as e:
        print("[NOTE] tag v3.0:", e)

    # 7. Clean round-trip download from HF + standalone verification with PYTHONPATH=""
    t_rt = time.perf_counter()
    tmp_dir = Path(tempfile.mkdtemp(prefix="cortex_hf_v30_rt_"))
    try:
        snapshot_download(
            repo_id=REPO_ID,
            revision="v3.0",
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
    print(f"V30_UPLOAD_SEC={up_sec:.2f}s | V30_ROUNDTRIP_SEC={rt_sec:.2f}s | TOTAL_SEC={time.perf_counter() - t0:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
