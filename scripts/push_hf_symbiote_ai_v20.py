#!/usr/bin/env python3
"""
Upgrade Flagship Hugging Face Repository `unifiedenergy11/SymbioteAI` in place -> `v2.0`
========================================================================================
Packages the complete SymbioteAI v2.0 (Paper XI / CORTEX v68.0.0) bundle (~95 MB, ZERO 30.64 GiB
GGUF duplication!):
  - Self-contained `symbiote_lab/` runtime (v1.0 bus/cotrain + v2.0 sleep crucible, Organ 17
    Exact SAT/CSP, Compositional Working Memory, Organ 16 Python VM)
  - Shared frozen algebraic cores (`cores/v61_discovered_group_bundles.pt`)
  - All 4 species' sockets & MPUs (`qwen4_55b`, `qwen25_7b`, `qwen25_15b`, `mamba_130m`) including:
      * 15-Slot Unimodal Law 18 MPUs (`55.5B` & `7B`)
      * Cross-tokenizer reverse-distilled `55.5B` `S_inf` tracking socket (+10.0pp / +18.0pp 7-obj!)
      * Phase 3 Organ 16 self-distilled Rank-8 `1.5B` adapter (+6.0pp zero-55B CRUXEval-I!)
      * Phase 1 R3 sleep-upgraded `1.5B` & `Mamba` `Z_2` and `object_counting` (+21.6pp / +8.0pp!)
  - All sealed SHA-256 receipts (v1.0 + v2.0 Phases 1 to 4) + Paper XI 4-panel chart
  - Updated `run_symbiote.py` (`--verify`, `--inspect`, `--demo`) testing Organ 17 + Organ 16 + WM!
  - Complete `MANIFEST_SHA256.json` + permanent Git tag `v2.0` + isolated clean CPU round-trip!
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
import urllib.request
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

REPO = Path(__file__).resolve().parent.parent
SYMB_SRC = (Path.home() / ".gemini/antigravity/scratch/symbiote-ai-v1")
V61_DIR = (Path.home() / ".gemini/antigravity/scratch/qwen4-cortex-v1/v61")
V63_DIR = (Path.home() / ".gemini/antigravity/scratch/qwen4-cortex-v1/v63")
V66_DIR = (Path.home() / ".gemini/antigravity/scratch/qwen4-cortex-v1/v66")
PNG_V1 = (Path.home() / ".gemini/antigravity/brain/fee48e4e-29f6-4c84-99f9-190157a5060b/x_launch_v67/v67_symbiote_ai_v1_architecture.png")
PNG_V2 = (Path.home() / ".gemini/antigravity/brain/fee48e4e-29f6-4c84-99f9-190157a5060b/x_launch_v68/v68_symbiote_ai_v2_architecture.png")
STAGE_DIR = SYMB_SRC / "hf_stage_v20"

HF_REPO_ID = "unifiedenergy11/SymbioteAI"
HF_TAG = "v2.0"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_model_card(n_pt: int, total_mb: float, shas: dict[str, str]) -> str:
    md = f"""---
license: mit
language:
- en
tags:
- symbiote-ai
- cortex
- modular-ai
- multi-species
- algebraic-coprocessor
- neural-cpu
- mamba
- qwen
- humaneval
- sat-csp
- working-memory
- glass-box
library_name: pytorch
---

# SymbioteAI (`v2.0`): Universal Verifiable Coprocessor Bus, Working Memory, HumanEval-164 & Sub-16 GB Edge Triad

**Author:** James Jackson ([`@unifiedenergy11`](https://x.com/unifiedenergy11)) | **Live Interactive CPU Space:** [`unifiedenergy11/SymbioteAI-Demo`](https://huggingface.co/spaces/unifiedenergy11/SymbioteAI-Demo) | **Paper XI Monograph:** [SymbioteAI v2.0 (CORTEX v68.0.0)](https://jacksonjp0311-gif.github.io/cortex-artificial-cognition/symbiotic-artificial-cognition-v2.html) | **Open Code:** [`cortex-artificial-cognition`](https://github.com/jacksonjp0311-gif/cortex-artificial-cognition)

![SymbioteAI v2.0 Four-Phase Scorecard](assets/v68_symbiote_ai_v2_architecture.png)

## What Is New in `v2.0`?

**SymbioteAI v2.0** scales our multi-species frozen-organ architecture (`0` base weight edits, `0.000000 bits` chat KL, `0` benchmark leakage) into a **15-Slot Unimodal Verifiable Coprocessor Bus** adding **Organ 17 (`ExactConstraintSATCoprocessor`)**, **Organ 16 (`SandboxedPythonExecCoprocessor` unit-test VM)**, **Compositional Multi-Organ Working Memory**, **Cross-Tokenizer Reverse Pointer Distillation**, and a **Sub-16 GB Laptop-Class Edge Triad (`7B + 1.5B + 130M`, ZERO `55.5B`!)** that beats unmodified `Qwen4-55.5B` head-to-head.

| Node | Base Host (Referenced, Not Duplicated) | Scale | Role in `SymbioteAI v2.0` | Base Edits / Chat KL |
| :--- | :--- | :---: | :--- | :---: |
| **AI-A (Cloud/Workstation)** | `Qwen4-35B-A3B-Q4_K_M` (MoE) | `55.5B` | 15-Slot Universal Bus (`79.70%` BBH-27), `HumanEval-164` escalator (`93.90%`, `-65.3%` calls) | `0` / `0.000000 bits` |
| **AI-A (Sub-16 GB Edge)** | `Qwen/Qwen2.5-7B-Instruct` (Dense) | `7.6B` | Laptop-class Edge Host beating unmodified `55.5B` Direct (`+9.55 pp`), Think-256 (`+3.11 pp`), and `CRUXEval-I` (`47%` vs `46%`) with ZERO `55.5B`! | `0` / `0.000000 bits` |
| **AI-B (Fast Drafter)** | `Qwen/Qwen2.5-1.5B-Instruct` (Dense) | `1.54B` | Compositional Working Memory (`97.50%`), `HumanEval` `K=8` Tree (`73.2%` alone at `0` giant calls!), Organ 16 self-distilled adapter (`28% -> 34%`) | `0` / `0.000000 bits` |
| **AI-C (Immune Auditor)** | `state-spaces/mamba-130m-hf` (SSM) | `129M` | Zero-attention cross-species immune alarm (`AUROC 0.8722`), consensus filter (`94.05%` precision on `S_inf`!) | `0` / `0.000000 bits` |

**Lightweight Living Package (`~{total_mb:.1f} MB`, `{n_pt}` verified `.pt` sockets, MPUs & cores):** Never duplicates 30+ GB third-party base shards; ships all verified organs, cross-species sockets, sealed SHA-256 receipts, and standalone runtime cleanly tagged (`v1.0`, `v2.0`, ...).

---

## Verified `v2.0` Bare-Metal Scorecard (Zero Benchmark Leakage)

### 1. Official OpenAI `HumanEval` (ALL `164` Real Python Problems, Proof 7A = `STRONG_PASS`)
| System on Official OpenAI `HumanEval` (ALL 164) | Pass Rate | `55.5B` Calls | Key Finding |
| :--- | :---: | :---: | :--- |
| `Qwen2.5-1.5B` Solo 1-Shot | `46.95%` (`77/164`) | `0` | Standalone small host |
| **`Qwen2.5-1.5B` `K=8` Tree + Organ 16 VM (ZERO `55.5B`!)** | **`73.17%` (`120/164`)** | **`0`** | **`+26.2 pp` with ZERO giant calls!** |
| `Qwen4-55.5B` Solo 1-Shot | `84.76%` (`139/164`) | `164` | Standalone frontier giant |
| `Qwen4-55.5B` Solo + Organ 16 (`K <= 4`) | `90.24%` (`148/164`) | `222` | Single-host giant + sandbox |
| **`SymbioteAI v2.0` (`1.5B` Tree -> Organ 16 -> `55.5B` Esc)** | **`93.90%` (`154/164`)** | **`77`** | **Beats `55.5B` Solo+Org16 (`+3.66 pp`) with `-65.3%` fewer `55.5B` calls!** |

### 2. Compositional Multi-Organ Working Memory (`N = 120`, Proof 6B = `STRONG_PASS`)
- **`Qwen4-55.5B` Monolith Direct (`91.7s`):** `39.17%` (`Z_2->SE(2)`: `62.5%`, `S_inf->Organ16`: **`0.0%`**, `B^24->Z_2`: `55.0%`)
- **`SymbioteAI v2.0` `1.5B` Working Memory (`32.1s`):** **`97.50%` (`+58.33 pp`, `2.9x` faster!)** (`Z_2->SE(2)`: **`100.0%`**, `S_inf->Organ16`: **`100.0%`**, `B^24->Z_2`: **`92.5%`**)

### 3. ALL `27/27` Official Google BBH (`N = 1,350`, `0` CoT Tokens, Proofs 6A & 8A)
| System (Identical `N = 1,350` Official Google BBH Split) | CoT Tokens | ALL 27 Macro | vs `55.5B` Direct |
| :--- | :---: | :---: | :---: |
| `Qwen2.5-7B` Base Direct Solo | `0` | `46.00%` | `-11.26 pp` |
| `Qwen4-55.5B` Base Direct Solo | `0` | `57.26%` | `0.00 pp` |
| `Qwen4-55.5B` Base Think-256 Solo | `170.5` | `63.70%` | `+6.44 pp` |
| **`SymbioteAI v2.0` `< 16 GB` Edge Triad (`7B+1.5B+130M`, ZERO `55.5B`!)** | **`0`** | **`66.81%`** | **`+9.55 pp` (`+3.11 pp` > Think-256!)** |
| `SymbioteAI v1.0` (10-Slot Coupled Triad) | `0` | `75.93%` | `+18.67 pp` |
| **`SymbioteAI v2.0` (15-Slot Universal Bus + Organ 16 + Organ 17)** | **`0`** | **`79.70%`** | **`+22.44 pp` (`+16.00 pp` > Think-256!)** |

- `logical_deduction_five_objects`: `62.0% -> 90.0% (+28.0 pp)`; `word_sorting`: `56.0% -> 78.0% (+22.0 pp)`; `logical_deduction_seven_objects`: `60.0% -> 80.0% (+20.0 pp)`; live Triad `tracking_5 / tracking_7`: **`98.0% / 96.0%`**; `Quiet-10 FP = 0.80% (4/500)`; `Chat32 = 32/32 (0.000000b KL)`.
- **`< 16 GB` Edge Triad on Official `CRUXEval-I` (`ZERO 55.5B`):** **`47.0%`** (`+22.0 pp` over `7B` Solo+Org16 `25.0%`, beating unmodified `55.5B` 1-Shot `46.0%`!).

### 4. Cross-Tokenizer Pointer Transfer & Empirical Laws 21 & 22 (Phase 1)
- **Proof 5B-2 PASSED:** Surface-word span projection aligned `84/84 (100%)` zero-label consensus stories (`94.05%` precision) from `1.5B` onto `55.5B`'s 248K tokenizer, lifting **`55.5B` SOLO `+10.00 pp`** (`58.67% -> 68.67%`, **`7-object: 44.0% -> 62.0% [+18.0 pp]`**) across ALL `150` official BBH tracking tasks at `0.000000b` KL!
- **Law 21 (Deficit-Gated Symbiotic Directionality):** Unconditionally distilling weaker small teachers (`72.8% / 66.8%`) into a stronger `55.5B` host (`77.2%`) on `object_counting` regressed `55.5B` (`-8.4 pp`), proving reverse transfer must be strictly deficit-gated.
- **Law 22 (Ceiling-Saturation Drift):** Hash-chained `SleepCrucibleLedger` caught and rolled back all R2/R3 OOD regressions, while revealing that promoting a `0.0 pp` tie at a saturated `100%` OOD ceiling without wild paraphrase replay silently narrows wild-prose diversity (`90% -> 75%`).

---

## Quickstart & Offline Cryptographic Verification

```bash
pip install huggingface_hub torch numpy
python -c "from huggingface_hub import snapshot_download; print(snapshot_download('unifiedenergy11/SymbioteAI', revision='v2.0', local_dir='./SymbioteAI'))"
cd SymbioteAI
python run_symbiote.py --verify --inspect --demo
```

Or test Organ 16, Organ 17, Working Memory, and live SHA-256 verification directly in your browser with zero setup at [**`unifiedenergy11/SymbioteAI-Demo`**](https://huggingface.co/spaces/unifiedenergy11/SymbioteAI-Demo)!

## Sealed Receipt SHAs
- `v2.0` Phase 1 (`symbiote_v2_phase1_sleep_cycles.json`): `{shas['v2p1']}`
- `v2.0` Phase 2 (`symbiote_v2_phase2_universal_bus.json`): `{shas['v2p2']}`
- `v2.0` Phase 3 (`symbiote_v2_phase3_real_code.json`): `{shas['v2p3']}`
- `v2.0` Phase 4 (`symbiote_v2_phase4_edge_triad.json`): `{shas['v2p4']}`
- `v1.0` Phase 1 & Phase 2: `{shas['v1p1']}` / `{shas['v1p2']}`

## Release History (Living Repository)
- **`v2.0` (Dec 19, 2026):** Paper XI release (`CORTEX v68.0.0`): 15-Slot Universal Bus (`79.70%` BBH-27), Organ 17 Exact SAT/CSP, Compositional Working Memory (`97.50%` vs `39.17%`), Official OpenAI `HumanEval-164` (`93.90%`, `-65.3%` `55.5B` calls), Sub-16 GB Edge Triad (`66.81%` BBH-27 > `55.5B` Think-256), Cross-Tokenizer `S_inf` (`+10.0 pp`), Laws 21 & 22, `{n_pt}` verified `.pt` files, and live interactive Gradio Space!
- **`v1.0` (Dec 18, 2026):** Paper X flagship launch (`CORTEX v67.0.0`): all 4 proofs `STRONG_PASS` (`75.93%` BBH-27, `84.0%` `CRUXEval-I`, `AUROC 0.8722`, `55.5B` Solo `100%` `web_of_lies`).
"""
    assert "\u2014" not in md and "\u2013" not in md, "AI dash detected in v2.0 Model Card!"
    return md


RUN_SYMBIOTE_V2_PY = r'''#!/usr/bin/env python3
"""
SymbioteAI v2.0 Standalone CLI (`--verify`, `--inspect`, `--demo`)
==================================================================
Self-contained offline cryptographic verifier, CPU checkpoint loader, and live Organ 16 +
Organ 17 + Compositional Working Memory demonstration for `unifiedenergy11/SymbioteAI` (tag v2.0).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from symbiote_lab.ncpu_coprocessor import SandboxedPythonExecCoprocessor
from symbiote_lab.organ17_sat_csp import ExactConstraintSATCoprocessor
from symbiote_lab.symbiote_bus import (
    CrossSpeciesAgreementAuditor,
    ParallelTreeOrgan16Verifier,
    SoftDistributionDistiller,
)
from symbiote_lab.symbiote_sleep import SleepCrucibleLedger
from symbiote_lab.symbiote_working_memory import SymbioticWorkingMemory


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cmd_verify() -> int:
    mpath = ROOT / "MANIFEST_SHA256.json"
    if not mpath.exists():
        print("[FAIL] Missing MANIFEST_SHA256.json")
        return 1
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    files = manifest["files"]
    bad = 0
    for rel, expected in files.items():
        fp = ROOT / rel
        if not fp.exists():
            print(f"[MISSING] {rel}")
            bad += 1
            continue
        actual = _sha256(fp)
        if actual != expected:
            print(f"[MISMATCH] {rel}: expected {expected[:12]}, got {actual[:12]}")
            bad += 1
    if bad:
        print(f"[FAIL] {bad} manifest mismatches!")
        return 1
    print(f"[PASS] Verified {len(files)} package artifacts against MANIFEST_SHA256.json (tag={manifest['tag']}, cortex={manifest['cortex_version']})")

    pt_files = sorted(ROOT.rglob("*.pt"))
    for p in pt_files:
        obj = torch.load(p, map_location="cpu", weights_only=True)
        rel = p.relative_to(ROOT).as_posix()
        nkeys = len(obj) if isinstance(obj, dict) else 1
        print(f"  [OK] {rel:60s} | {p.stat().st_size/1024:7.1f} KB | top_keys={nkeys}")
    print(f"Total verified .pt checkpoints loaded on CPU: {len(pt_files)}")
    return 0


def cmd_inspect() -> None:
    p1 = json.loads((ROOT / "receipts" / "symbiote_v2_phase1_sleep_cycles.json").read_text(encoding="utf-8"))
    p2 = json.loads((ROOT / "receipts" / "symbiote_v2_phase2_universal_bus.json").read_text(encoding="utf-8"))
    p3 = json.loads((ROOT / "receipts" / "symbiote_v2_phase3_real_code.json").read_text(encoding="utf-8"))
    p4 = json.loads((ROOT / "receipts" / "symbiote_v2_phase4_edge_triad.json").read_text(encoding="utf-8"))
    cmp = p2["proof_6a_universal_bus_all_bbh27"]["comparison_all_27_macro"]
    wm = p2["proof_6b_compositional_working_memory"]
    he = p3["proof_7a_humaneval_164"]
    print("\nSymbioteAI v2.0 Verified Bare-Metal Telemetry Summary:")
    print(f"  - Proof 6A ALL 27/27 BBH (15-Slot): {100*cmp['symbiote_v2_universal_bus']:.2f}% (+{cmp['gain_vs_55b_direct_pp']:.2f}pp vs 55B Dir, +{cmp['gain_vs_55b_think256_pp']:.2f}pp vs Think-256)")
    print(f"  - Proof 6B Working Memory (N=120) : {100*wm['symbiote_v2_working_memory_acc']:.2f}% (1.5B) vs {100*wm['qwen4_55b_base_direct_acc']:.2f}% (55.5B Monolith, +{wm['gain_vs_55b_direct_pp']:.2f}pp!)")
    print(f"  - Proof 7A OpenAI HumanEval (164) : {100*he['symbiote_v2_combined_acc']:.2f}% ({he['symbiote_v2_total_55b_calls']} 55B calls, -{he['heavy_55b_calls_reduction_pct']:.1f}% compute; 1.5B alone={100*he['tree_15b_k8_zero_55b_acc']:.2f}%)")
    print(f"  - Proof 8  <16GB Edge Triad (0 55B): BBH-27={100*p4['bbh27_all']['edge_triad_acc']:.2f}% (>55B Think 63.70%) | CRUXEval-I={100*p4['cruxeval_i']['edge_triad_acc']:.1f}% (>55B 1-Shot 46.0%)")
    print(f"  - Proof 5  Cross-Tok S_inf (55B)  : +{p1['proof_5b_harder_organs']['slot4_sinf_tracking_reverse_55b_solo']['gain_macro_150_pp']:.1f}pp (7-obj: 44% -> 62%, 0 labels, 0.000000b KL)")


def cmd_demo() -> None:
    print("\nRunning Live CPU SymbioteAI v2.0 Coprocessor Bus Demo:")
    org17 = ExactConstraintSATCoprocessor()
    res17 = org17.solve_total_order_csp(
        ["red", "blue", "green"],
        [{"type": "lt", "a": "red", "b": "blue"}, {"type": "lt", "a": "blue", "b": "green"}],
        {"(A)": {"entity": "red", "rank": 1}, "(B)": {"entity": "blue", "rank": 1}, "(C)": {"entity": "green", "rank": 1}},
    )
    print(f"  [Organ 17 Exact CSP] Status={res17['status']} | Answer={res17['answer']} | Unique={res17['unique']}")

    org16 = SandboxedPythonExecCoprocessor(timeout_sec=1.5)
    tree = ParallelTreeOrgan16Verifier.verify_candidate_tree(
        org16, "def f(nums, k):\n    return [x * k for x in nums if x > 0]",
        ["[-1, 2], 2", "[0, 1, 2], 3", "[-2, 1, 3], 4"], "[4, 12]",
    )
    print(f"  [Organ 16 Tree VM]   Solved={tree['solved']} | Winner={tree['winning_candidate']} | Branches={tree['branches_checked']}")

    wm = SymbioticWorkingMemory()
    wm.record("Organ17_ExactCSP", "red < blue < green", res17["answer"])
    wm.record("Organ16_PythonVM", "f([-2, 1, 3], 4)", "[4, 12]")
    rc = wm.trace_receipt()
    print(f"  [Working Memory]     Stages={rc['n_stages']} | ReceiptSHA={rc['trace_sha256']}")

    led = SleepCrucibleLedger(min_delta=0.01)
    r1 = led.decide_and_record(round_id=1, organ_name="Organ3_Z2", species="qwen25_15b", pre_ood_acc=0.90, post_ood_acc=0.95, post_chat_kl_bits=0.0)
    r2 = led.decide_and_record(round_id=2, organ_name="Organ3_Z2", species="qwen25_15b", pre_ood_acc=0.95, post_ood_acc=0.90, post_chat_kl_bits=0.0)
    print(f"  [Law 22 Crucible]    R1_Promoted={r1.promoted} | R2_RolledBack={not r2.promoted} | ChainValid={led.verify_chain()}")


def main() -> int:
    ap = argparse.ArgumentParser(description="SymbioteAI v2.0 Standalone CLI")
    ap.add_argument("--verify", action="store_true", help="Verify MANIFEST_SHA256.json and CPU-load all .pt checkpoints")
    ap.add_argument("--inspect", action="store_true", help="Print sealed SymbioteAI v2.0 telemetry")
    ap.add_argument("--demo", action="store_true", help="Run live CPU Organ 17 + Organ 16 + Working Memory demo")
    args = ap.parse_args()
    if not (args.verify or args.inspect or args.demo):
        args.verify = args.inspect = args.demo = True
    rc = 0
    if args.verify:
        rc = cmd_verify()
    if args.inspect:
        cmd_inspect()
    if args.demo:
        cmd_demo()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
'''


def main() -> int:
    t0 = time.perf_counter()
    if STAGE_DIR.exists():
        shutil.rmtree(STAGE_DIR)
    for sub in [
        "symbiote_lab",
        "cores",
        "sockets/qwen4_55b",
        "sockets/qwen25_7b",
        "sockets/qwen25_15b",
        "sockets/mamba_130m",
        "sockets_v2/qwen4_55b",
        "sockets_v2/qwen25_7b",
        "sockets_v2/qwen25_15b",
        "sockets_v2/mamba_130m",
        "receipts",
        "assets",
    ]:
        (STAGE_DIR / sub).mkdir(parents=True, exist_ok=True)

    # 1. Self-contained symbiote_lab package
    (STAGE_DIR / "symbiote_lab" / "__init__.py").write_text(
        '"""SymbioteAI v2.0 Self-Contained Multi-Species Runtime."""\n__version__ = "2.0.0"\nCORTEX_SPEC = "68.0.0"\n',
        encoding="utf-8",
    )
    for mod in [
        "symbiote_bus.py",
        "symbiote_cotrain.py",
        "symbiote_sleep.py",
        "organ17_sat_csp.py",
        "symbiote_working_memory.py",
        "ncpu_coprocessor.py",
        "wild_sensory_socket.py",
        "cortex_organ_dyck.py",
        "cortex_organs_bbh_suite.py",
    ]:
        src = (REPO / "cortex_lab" / mod).read_text(encoding="utf-8")
        src = src.replace("from cortex_lab.", "from symbiote_lab.")
        (STAGE_DIR / "symbiote_lab" / mod).write_text(src, encoding="utf-8")

    # 2. Shared frozen algebraic cores
    shutil.copy2(V61_DIR / "v61_discovered_group_bundles.pt", STAGE_DIR / "cores" / "v61_discovered_group_bundles.pt")

    # 3. Stage v1.0 sockets + v2.0 upgraded sockets across all 4 species!
    for src_p, dst_name in [
        (V66_DIR / "ncpu_law18_mpu_10slot_55b.pt", "ncpu_law18_mpu_10slot_55b.pt"),
        (SYMB_SRC / "sockets/qwen4_55b/organ3_z2_weboflies_symbiotic.pt", "organ3_z2_weboflies_symbiotic.pt"),
        (V66_DIR / "organ14_obj_count_55b.pt", "organ14_obj_count_55b.pt"),
        (V66_DIR / "organ16_cruxeval_mpu_55b.pt", "organ16_cruxeval_mpu_55b.pt"),
        (V63_DIR / "qwen4_35b_wild_l40_entity_ptr_s7.pt", "wild_l40_entity_ptr_s7_55b.pt"),
    ]:
        if src_p.exists():
            shutil.copy2(src_p, STAGE_DIR / "sockets/qwen4_55b" / dst_name)

    for sp in ("qwen25_15b", "mamba_130m"):
        for pt in sorted((SYMB_SRC / "sockets" / sp).glob("*.pt")):
            shutil.copy2(pt, STAGE_DIR / "sockets" / sp / pt.name)

    for sp in ("qwen4_55b", "qwen25_7b", "qwen25_15b", "mamba_130m"):
        src_d = SYMB_SRC / "sockets_v2" / sp
        if src_d.exists():
            for pt in sorted(src_d.glob("*.pt")):
                shutil.copy2(pt, STAGE_DIR / "sockets_v2" / sp / pt.name)

    # 4. Sealed receipts + visual assets
    receipt_files = [
        "symbiote_v1_preregistered.json",
        "symbiote_v1_phase1_inference.json",
        "symbiote_v1_phase2_cotrain.json",
        "symbiote_v2_preregistered.json",
        "symbiote_v2_phase1_sleep_cycles.json",
        "symbiote_v2_phase2_universal_bus.json",
        "symbiote_v2_phase3_real_code.json",
        "symbiote_v2_phase4_edge_triad.json",
    ]
    for rf in receipt_files:
        shutil.copy2(REPO / "data" / rf, STAGE_DIR / "receipts" / rf)

    shutil.copy2(REPO / "docs/assets/v67_symbiote_ai_v1_architecture.svg", STAGE_DIR / "assets/v67_symbiote_ai_v1_architecture.svg")
    shutil.copy2(REPO / "docs/assets/v68_symbiote_ai_v2_architecture.svg", STAGE_DIR / "assets/v68_symbiote_ai_v2_architecture.svg")
    if PNG_V1.exists():
        shutil.copy2(PNG_V1, STAGE_DIR / "assets/v67_symbiote_ai_v1_architecture.png")
    if PNG_V2.exists():
        shutil.copy2(PNG_V2, STAGE_DIR / "assets/v68_symbiote_ai_v2_architecture.png")

    shas = {
        "v1p1": json.loads((REPO / "data/symbiote_v1_phase1_inference.json").read_text(encoding="utf-8"))["receipt_sha256"][:12],
        "v1p2": json.loads((REPO / "data/symbiote_v1_phase2_cotrain.json").read_text(encoding="utf-8"))["receipt_sha256"][:12],
        "v2p1": json.loads((REPO / "data/symbiote_v2_phase1_sleep_cycles.json").read_text(encoding="utf-8"))["receipt_sha256"][:12],
        "v2p2": json.loads((REPO / "data/symbiote_v2_phase2_universal_bus.json").read_text(encoding="utf-8"))["receipt_sha256"][:12],
        "v2p3": json.loads((REPO / "data/symbiote_v2_phase3_real_code.json").read_text(encoding="utf-8"))["receipt_sha256"][:12],
        "v2p4": json.loads((REPO / "data/symbiote_v2_phase4_edge_triad.json").read_text(encoding="utf-8"))["receipt_sha256"][:12],
    }

    (STAGE_DIR / "run_symbiote.py").write_text(RUN_SYMBIOTE_V2_PY, encoding="utf-8")
    n_pt = len(list(STAGE_DIR.rglob("*.pt")))
    total_mb = sum(p.stat().st_size for p in STAGE_DIR.rglob("*") if p.is_file()) / (1024 * 1024)
    (STAGE_DIR / "README.md").write_text(build_model_card(n_pt, total_mb, shas), encoding="utf-8")

    # 5. Build MANIFEST_SHA256.json covering every staged file
    manifest_files = {}
    for p in sorted(STAGE_DIR.rglob("*")):
        if p.is_file() and p.name != "MANIFEST_SHA256.json":
            manifest_files[p.relative_to(STAGE_DIR).as_posix()] = _sha256_file(p)
    manifest = {"repo_id": HF_REPO_ID, "tag": HF_TAG, "cortex_version": "68.0.0", "n_files": len(manifest_files), "files": manifest_files}
    (STAGE_DIR / "MANIFEST_SHA256.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[STAGED] {STAGE_DIR} | {len(manifest_files)} files | {n_pt} .pt checkpoints | {total_mb:.2f} MB", flush=True)

    # 6. Upload to Hugging Face + create permanent Git tag v2.0
    api = HfApi()
    api.create_repo(repo_id=HF_REPO_ID, repo_type="model", exist_ok=True)
    info = api.upload_folder(
        folder_path=str(STAGE_DIR),
        repo_id=HF_REPO_ID,
        repo_type="model",
        commit_message="Release SymbioteAI v2.0 (Paper XI / CORTEX v68.0.0): 15-Slot Bus (79.70% BBH-27), Working Memory (97.50%), HumanEval-164 (93.90%, -65.3% 55B calls), Sub-16GB Edge Triad (66.81% > 55B Think)",
        delete_patterns="*",
    )
    try:
        api.delete_tag(repo_id=HF_REPO_ID, repo_type="model", tag=HF_TAG)
    except Exception:
        pass
    api.create_tag(repo_id=HF_REPO_ID, repo_type="model", tag=HF_TAG, tag_message="SymbioteAI v2.0 (Paper XI / CORTEX v68.0.0)")
    print(f"[HF PUSHED] https://huggingface.co/{HF_REPO_ID} (tag={HF_TAG}, commit={getattr(info, 'oid', 'ok')}) | Elapsed={time.perf_counter()-t0:.2f}s", flush=True)

    # 7. Clean isolated round-trip snapshot_download(..., revision="v2.0") + CPU verification!
    t_rt = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="symbiote_v20_rt_") as td:
        local_dl = snapshot_download(repo_id=HF_REPO_ID, revision=HF_TAG, local_dir=td)
        env = dict(os.environ)
        env["PYTHONPATH"] = ""
        py_gpu = str(Path.home() / "cx-gpu/Scripts/python.exe")
        proc = subprocess.run([py_gpu, str(Path(local_dl) / "run_symbiote.py"), "--verify", "--inspect", "--demo"], env=env, capture_output=True, text=True)
        print(proc.stdout, flush=True)
        if proc.returncode != 0:
            print(proc.stderr, flush=True)
            return proc.returncode
    print(f"[ROUND-TRIP VERIFIED] Clean isolated v2.0 download + CPU verify PASSED in {time.perf_counter()-t_rt:.2f}s! Total={time.perf_counter()-t0:.2f}s", flush=True)

    req = urllib.request.Request(f"https://huggingface.co/{HF_REPO_ID}", headers={"User-Agent": "SymbioteAI-Verifier/2.0"})
    with urllib.request.urlopen(req, timeout=20) as r:
        print(f"[HTTP CHECK] https://huggingface.co/{HF_REPO_ID} -> HTTP {r.getcode()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
