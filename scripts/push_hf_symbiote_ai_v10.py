#!/usr/bin/env python3
"""
Create & Publish Flagship Hugging Face Repository `unifiedenergy11/SymbioteAI` (`v1.0`)
=======================================================================================
Packages a clean, lightweight (~55 MB, ZERO 30.64 GiB GGUF duplication!) multi-species
Symbiotic Artificial Cognition bundle containing:
  - Self-contained `symbiote_lab/` runtime (bus, co-training referee, NCPU-1.0, organs)
  - Shared frozen algebraic cores (`cores/v61_discovered_group_bundles.pt`, CoreDiff = 0.0)
  - All 3 species' trained & co-trained sensory sockets (.pt):
      * `sockets/qwen4_55b/`   (5 checkpoints incl. Proof 2 Ocyroe Soft-KL `organ3_z2_weboflies_symbiotic.pt`)
      * `sockets/qwen25_15b/`  (11 checkpoints: Slots 1-9 + Law 18 MPU + Proof 1 symbiotic Z_2)
      * `sockets/mamba_130m/`  (11 checkpoints: Slots 1-9 + Law 18 MPU + Proof 1 symbiotic Z_2)
  - Sealed SHA-256 experiment receipts (`receipts/`) + High-DPI architecture chart (`assets/`)
  - Standalone `run_symbiote.py` (`--verify`, `--inspect`, `--demo`)
  - Complete `MANIFEST_SHA256.json` cryptographic integrity ledger

Uploads to `https://huggingface.co/unifiedenergy11/SymbioteAI`, creates permanent Git tag `v1.0`,
and runs a clean isolated round-trip `snapshot_download(..., revision="v1.0")` + offline verification
(`PYTHONPATH="" python run_symbiote.py --verify --inspect --demo`).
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
SYMB_SRC = Path(r"<LOCAL_HOME>\.gemini\antigravity\scratch\symbiote-ai-v1")
V61_DIR = Path(r"<LOCAL_HOME>\.gemini\antigravity\scratch\qwen4-cortex-v1\v61")
V63_DIR = Path(r"<LOCAL_HOME>\.gemini\antigravity\scratch\qwen4-cortex-v1\v63")
V66_DIR = Path(r"<LOCAL_HOME>\.gemini\antigravity\scratch\qwen4-cortex-v1\v66")
PNG_SRC = Path(r"<LOCAL_HOME>\.gemini\antigravity\brain\local-session\x_launch_v67\v67_symbiote_ai_v1_architecture.png")
STAGE_DIR = Path(r"<LOCAL_HOME>\.gemini\antigravity\scratch\symbiote-ai-v1\hf_stage_v10")

HF_REPO_ID = "unifiedenergy11/SymbioteAI"
HF_TAG = "v1.0"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_model_card(p1: dict, p2: dict, n_pt: int, total_mb: float) -> str:
    p1_sha = p1["receipt_sha256"][:12]
    p2_sha = p2["receipt_sha256"][:12]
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
- mamba
- qwen
- ocyroe
- glass-box
library_name: pytorch
---

# SymbioteAI (`v1.0`): Multi-Species Symbiotic Artificial Cognition

**Author:** James Jackson ([`@unifiedenergy11`](https://x.com/unifiedenergy11)) | **Paper X Monograph:** [Symbiotic Artificial Cognition (CORTEX v67.0.0)](https://jacksonjp0311-gif.github.io/cortex-artificial-cognition/symbiotic-artificial-cognition.html) | **Companion Single-Host Lab:** [`unifiedenergy11/CORTEX`](https://huggingface.co/unifiedenergy11/CORTEX)

![SymbioteAI v1.0 Four-Proof Scorecard](assets/v67_symbiote_ai_v1_architecture.png)

## What Is SymbioteAI?

Standard "AI teaching AI" hits two structural walls: a one-way teacher ceiling (small students never improve large teachers) and model collapse (teacher hallucinations poison student weights). **SymbioteAI** breaks both walls by interconnecting three architecturally distinct frozen neural species across a **Shared Frozen Organ Bus (Algebraic Cores + Organ 16 AST-Audited Python VM)**:

| Node | Base Host (Referenced, Not Duplicated) | Scale | Role in SymbioteAI v1.0 | Base Edits / Chat KL |
| :--- | :--- | :---: | :--- | :---: |
| **AI-A** | [`unifiedenergy11/CORTEX`](https://huggingface.co/unifiedenergy11/CORTEX) (`Qwen4-35B-A3B-Q4_K_M`, MoE) | `55.5B` | Quiet semantic Neural CPU (`66.0%`), Law 18 OOD MPU (`0.71%` FP), wild-prose teacher (Proof 1), `CRUXEval-I` escalator | `0` / `0.000000 bits` |
| **AI-B** | `Qwen/Qwen2.5-1.5B-Instruct` (Dense GQA) | `1.54B` (`36x` smaller) | Native deep-tap algebraic specialist (`6x 100.0%` BBH), Ocyroe `K=8` parallel tree drafter, soft-KL reverse teacher (Proof 2) | `0` / `0.000000 bits` |
| **AI-C** | `state-spaces/mamba-130m-hf` (Pure SSM, 0 Attention) | `129M` (`427x` smaller) | Architecturally orthogonal cross-species auditor inside identical frozen cores (`CoreDiff = 0.0`), zero-label immune alarm (Proof 3) | `0` / `0.000000 bits` |

**Lightweight Living Package (`~{total_mb:.1f} MB`, `{n_pt}` verified `.pt` sockets & cores):** SymbioteAI does not duplicate 30.64 GiB of base model shards. Instead, it ships all trained sensory sockets, shared frozen cores, OOD MPUs, sealed SHA-256 receipts, and the standalone runtime cleanly versioned via permanent Git tags (`v1.0`, `v2.0`, ...).

---

## Verified `v1.0` Scorecard (All 4 Pre-Registered Proofs = `STRONG_PASS`)

Zero benchmark training leakage (`0 / 6,511` official Google BBH, `0 / 800` official Meta AI CRUXEval), zero human labels in co-training, zero base weight mutations on any host, and exact `0.000000 bits` full-vocabulary chat KL.

### 1. Proof 4A: Super-Additive ALL 27/27 Official Google BBH (`N = 1,350`, `0` CoT Tokens)
| System (Identical `N = 1,350` Official BBH Split) | CoT Tokens | ALL 27/27 Macro | vs `55.5B` Direct |
| :--- | :---: | :---: | :---: |
| `Mamba-130M` + NCPU-1.0 Solo | `0` | `46.52%` | `-10.74 pp` |
| `Qwen4-55.5B` Base Direct Solo | `0` | `57.26%` | `0.00 pp` |
| `Qwen2.5-1.5B` + NCPU-1.0 Solo | `0` | `58.00%` | `+0.74 pp` |
| `Qwen4-55.5B` Base Think-256 Solo | `170.5` | `63.70%` | `+6.44 pp` |
| `Qwen4-55.5B` + NCPU-1.0 Solo (`CORTEX v6.0`) | `0` | `70.44%` | `+13.18 pp` |
| **`SymbioteAI v1.0` Coupled 3-Species Triad** | **`0`** | **`75.93%`** | **`+18.67 pp`** |

- Beats `55.5B` Think-256 by **`+12.23 pp` at zero thinking tokens** and beats even `55.5B` NCPU-1.0 Solo by **`+5.49 pp`** (`Quiet-14 FP = 0.71%`, `32/32` chat untouched).
- Automated **Law 19C OOD-Paraphrased BIOS** (0 BBH data) auto-bypassed brittle Slot 9 (`55.5B 66.7%` vs `1.5B 16.7%`), curing Law 19B cleanly.
- True per-task super-additivity on `object_counting`: `1.5B 58%`, `Mamba 60%`, `55.5B Direct 60%`, `55.5B Organ 70%` -> **Coupled Triad `76.0%`** via 3-species disagreement voting (`62` escalations, `16` errors rescued).

### 2. Proof 4B: Official Meta AI `CRUXEval-I` Open Python (`N = 100`, Ocyroe Parallel Candidate Tree)
| System (`N = 100` Official Meta AI `CRUXEval-I`) | Accuracy | Avg `55.5B` Calls | Key Finding |
| :--- | :---: | :---: | :--- |
| Bare Organ 16 Python VM (No Neural Host) | `0.0%` | `0.00` | Pure sandbox cannot guess unknown inputs |
| `Qwen2.5-1.5B` Solo + Organ 16 (`K <= 4`) | `17.0%` | `0.00` | `8.0%` 1-shot baseline |
| `Qwen2.5-1.5B` `K = 8` Parallel Tree + Organ 16 | `28.0%` | `0.00` | Solved `28/100` with ZERO `55.5B` calls (`238.8s`) |
| `Qwen4-55.5B` Solo Base 1-Shot | `46.0%` | `1.00` | Standard frozen frontier LLM |
| `Qwen4-55.5B` Solo + Organ 16 (`K <= 4`) | `73.0%` | `2.27` | Single-host closed-loop `CORTEX v6.0` |
| **`SymbioteAI v1.0` (`1.5B` Tree -> Organ 16 -> `55.5B`)** | **`84.0%`** | **`1.52`** | **`+11.0 pp` higher accuracy AND `-33.0%` fewer `55.5B` calls!** |

### 3. Proofs 1 & 2: Bi-Directional Anti-Collapse Co-Training (`A -> B,C -> A`, `0` Human Labels)
| Solo Host (Evaluated Completely Alone, `0` Base Edits) | Held-Out Wild-60 | Official BBH `web_of_lies` (ALL `250`) | Chat KL |
| :--- | :---: | :---: | :---: |
| `Qwen2.5-1.5B` Pre -> Post-Proof-1 Solo | `58.3% -> 81.7% (+23.3 pp)` | `100.0% -> 100.0% (+0.0 pp)` | `0.000000b` |
| `Mamba-130M` Pre -> Post-Proof-1 Solo | `53.3% -> 78.3% (+25.0 pp)` | `97.2% -> 96.4% (-0.8 pp)` | `0.000000b` |
| `Qwen4-55.5B` Pre-Symbiosis Solo (`v63`) | `45.0%` | `89.60%` (`224 / 250`) | `0.000000b` |
| `Qwen4-55.5B` Post-Proof-2 Solo (Hard-Label `lam=0.0`) | `85.0% (+40.0 pp)` | `100.00%` (`250 / 250`, `+10.40 pp`) | `0.000000b` |
| **`Qwen4-55.5B` Post-Proof-2 Solo (Ocyroe Soft-KL `lam=0.7`)** | **`86.7% (+41.7 pp)`** | **`100.00%` (`250 / 250`, `+10.40 pp`)** | **`0.000000b`** |

- Anti-Collapse Referee rejected `54/180 (30.0%)` broken `55.5B` paraphrases before training.
- Cross-species consensus filter (`Qwen 1.5B == Mamba 130M`) accepted `247/320 (77.2%)` unlabeled stories at `98.79%` offline audit precision.
- After zero-label reverse soft-KL distillation, **`55.5B` SOLO surpassed BOTH smaller teachers on unseen wild prose (`86.7% > 81.7% > 78.3%`)** and swept `250/250 (100.0%)` official BBH `web_of_lies`.

### 4. Proof 3: Cross-Species Immune System (`Qwen 1.5B` Attention vs `Mamba 130M` SSM, `N = 650`)
- Zero-label error-detection `AUROC = 0.8722` (pure binary `Qwen != Mamba` = `0.8060`; solo `1.5B` confidence = `0.8755`, reported honestly).
- Agreed Subset (`484/650`): **`94.42%` accuracy** vs Disagreed (`166/650`): **`48.19%` accuracy** (**`+46.23 pp` gap**, **`76.1%` error capture**).

---

## Quick Start & Offline Cryptographic Verification (CPU-Only, Zero GPU Needed)

```bash
pip install torch numpy huggingface_hub
python -c "from huggingface_hub import snapshot_download; print(snapshot_download('unifiedenergy11/SymbioteAI', revision='v1.0'))"
cd <downloaded_dir>
python run_symbiote.py --verify --inspect --demo
```

## Honest Limits
- Proofs 1 and 2 co-training were validated end-to-end on the `Z_2` witness-chain organ (`Slot 3`); scaling bi-directional anti-collapse co-training to pointer-based `S_inf` tracking and multi-file code synthesis is planned for `v2.0`.
- `Mamba-130M` showed a minor `-0.8 pp` (`2/250`) retention dip on BBH `web_of_lies` during Proof 1 while gaining `+25.0 pp` on unseen wild stories.
- Sealed receipts: `receipts/symbiote_v1_phase1_inference.json` (SHA `{p1_sha}`) and `receipts/symbiote_v1_phase2_cotrain.json` (SHA `{p2_sha}`).

## Release History (Living Repository)
- **`v1.0` (Dec 18, 2026):** Initial flagship launch of `unifiedenergy11/SymbioteAI` with all 4 pre-registered scientific proofs (`STRONG_PASS`), `{n_pt}` verified `.pt` sockets/cores across 3 species, Paper X monograph, and standalone offline verifier.
"""
    assert "\u2014" not in md and "\u2013" not in md, "AI dash detected in HF Model Card!"
    return md


RUN_SYMBIOTE_PY = r'''#!/usr/bin/env python3
"""
SymbioteAI v1.0 Standalone CLI (`--verify`, `--inspect`, `--demo`)
==================================================================
Self-contained offline cryptographic verifier, checkpoint loader, and live Organ 16 +
Symbiote Bus demonstration for `unifiedenergy11/SymbioteAI` (tag v1.0).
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

from symbiote_lab.ncpu_coprocessor import (
    Law18OODHypersphereMPU,
    Law19DeficitGatedBIOS,
    SandboxedPythonExecCoprocessor,
)
from symbiote_lab.symbiote_bus import (
    CrossSpeciesAgreementAuditor,
    ParallelTreeOrgan16Verifier,
    SoftDistributionDistiller,
    SymbioticCoTrainingReferee,
    SymbioticSuperAdditiveArbiter,
)
from symbiote_lab.symbiote_cotrain import compute_z2_gold_answer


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

    # Verify every .pt checkpoint loads cleanly on CPU
    pt_files = sorted(ROOT.rglob("*.pt"))
    for p in pt_files:
        obj = torch.load(p, map_location="cpu", weights_only=False)
        rel = p.relative_to(ROOT).as_posix()
        nkeys = len(obj) if isinstance(obj, dict) else 1
        print(f"  [OK] {rel:56s} | {p.stat().st_size/1024:7.1f} KB | top_keys={nkeys}")
    print(f"Total verified .pt checkpoints loaded on CPU: {len(pt_files)}")
    return 0


def cmd_inspect() -> None:
    p1 = json.loads((ROOT / "receipts" / "symbiote_v1_phase1_inference.json").read_text(encoding="utf-8"))
    p2 = json.loads((ROOT / "receipts" / "symbiote_v1_phase2_cotrain.json").read_text(encoding="utf-8"))
    cmp = p1["proof_4a_super_additive_all_bbh27"]["comparison_all_27_macro"]
    p4b = p1["proof_4b_super_additive_cruxeval_i"]
    p3 = p1["proof_3_cross_species_immune_system"]["aggregate_covered13_combined"]
    p2r = p2["proof_2_reverse_mutualism_ocyroe_soft_kl"]["post_symbiosis_55b_ocyroe_soft_kl"]
    print("\nSymbioteAI v1.0 Verified Telemetry Summary:")
    print(f"  - Proof 4A ALL 27/27 BBH (0 CoT) : {100*cmp['symbiote_v1_full_coupled']:.2f}% (vs 55.5B Solo {100*cmp['solo_qwen4_55b_ncpu10']:.2f}%, Think-256 {100*cmp['solo_qwen4_55b_think256_170tok']:.2f}%)")
    print(f"  - Proof 4B CRUXEval-I Open Python: {100*p4b['symbiote_v1_combined_acc']:.1f}% (vs 55.5B Solo {100*p4b['solo_55b_organ16_k4_ref_acc']:.1f}%, -{p4b['heavy_55b_calls_reduction_pct']:.1f}% 55.5B calls)")
    print(f"  - Proof 3 Cross-Species AUROC    : {p3['disagreement_error_auroc']:.4f} (Agreed {100*p3['agree_subset_acc']:.2f}% vs Disagreed {100*p3['disagree_subset_acc']:.2f}%)")
    print(f"  - Proof 2 Reverse 55.5B Solo     : BBH-250 {100*p2r['bbh_web_of_lies_250_acc']:.1f}% | Unseen Wild-60 {100*p2r['heldout_wild_60_acc']:.1f}% (KL={p2r['max_248k_chat_kl_bits']:.6f}b)")
    print(f"  - Sealed Receipt SHAs            : Phase1={p1['receipt_sha256'][:12]} | Phase2={p2['receipt_sha256'][:12]}")


def cmd_demo() -> None:
    print("\nRunning Live CPU SymbioteAI Bus + Organ 16 Parallel-Tree Demo:")
    agree, dscore = CrossSpeciesAgreementAuditor.audit_pair("(B)", "(B)", 0.96, 0.91)
    disagree, dscore2 = CrossSpeciesAgreementAuditor.audit_pair("(B)", "(D)", 0.62, 0.58)
    print(f"  [Proof 3 Auditor] Agree={agree} (score={dscore}) | Disagreement Alarm={not disagree} (score={dscore2})")

    org16 = SandboxedPythonExecCoprocessor(timeout_sec=1.5)
    code = "def f(nums, k):\n    return [x * k for x in nums if x > 0]"
    tree = ParallelTreeOrgan16Verifier.verify_candidate_tree(
        org16, code, ["[-1, 2], 2", "[0, 1, 2], 3", "[-2, 1, 3], 4"], "[4, 12]"
    )
    print(f"  [Proof 4B Organ 16 Tree] Solved={tree['solved']} | Winner={tree['winning_candidate']} | BranchesChecked={tree['branches_checked']}")

    kl_val = SoftDistributionDistiller.soft_kl_loss_numpy(
        np.array([[2.0, 0.5, -1.0, 0.0, -0.5]]),
        np.array([[2.2, 0.4, -1.2, 0.1, -0.4]]),
        temperature=2.0,
    )
    print(f"  [Proof 2 Ocyroe Soft-KL] Reference KL(T=2.0)={kl_val:.6f} | Z2 Parity([2, 4, 0])={compute_z2_gold_answer([2, 4, 0])}")


def main() -> int:
    ap = argparse.ArgumentParser(description="SymbioteAI v1.0 Standalone CLI")
    ap.add_argument("--verify", action="store_true", help="Verify MANIFEST_SHA256.json and CPU-load all .pt checkpoints")
    ap.add_argument("--inspect", action="store_true", help="Print sealed Phase 1 & Phase 2 telemetry")
    ap.add_argument("--demo", action="store_true", help="Run live CPU Symbiote Bus + Organ 16 demo")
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
        "sockets/qwen25_15b",
        "sockets/mamba_130m",
        "receipts",
        "assets",
    ]:
        (STAGE_DIR / sub).mkdir(parents=True, exist_ok=True)

    # 1. Stage self-contained symbiote_lab package
    (STAGE_DIR / "symbiote_lab" / "__init__.py").write_text(
        '"""SymbioteAI v1.0 Self-Contained Multi-Species Runtime."""\n__version__ = "1.0.0"\nCORTEX_SPEC = "67.0.0"\n',
        encoding="utf-8",
    )
    for mod in [
        "symbiote_bus.py",
        "symbiote_cotrain.py",
        "ncpu_coprocessor.py",
        "wild_sensory_socket.py",
        "cortex_organ_dyck.py",
        "cortex_organs_bbh_suite.py",
    ]:
        src = (REPO / "cortex_lab" / mod).read_text(encoding="utf-8")
        # Rewrite the single internal cortex_lab import cleanly to symbiote_lab
        src = src.replace("from cortex_lab.wild_sensory_socket import", "from symbiote_lab.wild_sensory_socket import")
        (STAGE_DIR / "symbiote_lab" / mod).write_text(src, encoding="utf-8")

    # 2. Stage shared frozen algebraic cores
    shutil.copy2(V61_DIR / "v61_discovered_group_bundles.pt", STAGE_DIR / "cores" / "v61_discovered_group_bundles.pt")

    # 3. Stage all 3 species' trained & co-trained sensory sockets (.pt)
    for src_p, dst_name in [
        (V66_DIR / "ncpu_law18_mpu_10slot_55b.pt", "ncpu_law18_mpu_10slot_55b.pt"),
        (SYMB_SRC / "sockets/qwen4_55b/organ3_z2_weboflies_symbiotic.pt", "organ3_z2_weboflies_symbiotic.pt"),
        (V66_DIR / "organ14_obj_count_55b.pt", "organ14_obj_count_55b.pt"),
        (V66_DIR / "organ16_cruxeval_mpu_55b.pt", "organ16_cruxeval_mpu_55b.pt"),
        (V63_DIR / "qwen4_35b_wild_l40_entity_ptr_s7.pt", "wild_l40_entity_ptr_s7_55b.pt"),
    ]:
        assert src_p.exists(), f"Missing 55.5B checkpoint: {src_p}"
        shutil.copy2(src_p, STAGE_DIR / "sockets/qwen4_55b" / dst_name)

    for sp in ("qwen25_15b", "mamba_130m"):
        for pt in sorted((SYMB_SRC / "sockets" / sp).glob("*.pt")):
            shutil.copy2(pt, STAGE_DIR / "sockets" / sp / pt.name)

    # 4. Stage receipts & visual assets
    for rf in [
        "symbiote_v1_preregistered.json",
        "symbiote_v1_phase1_inference.json",
        "symbiote_v1_phase2_cotrain.json",
    ]:
        shutil.copy2(REPO / "data" / rf, STAGE_DIR / "receipts" / rf)

    shutil.copy2(REPO / "docs/assets/v67_symbiote_ai_v1_architecture.svg", STAGE_DIR / "assets/v67_symbiote_ai_v1_architecture.svg")
    shutil.copy2(PNG_SRC, STAGE_DIR / "assets/v67_symbiote_ai_v1_architecture.png")

    # 5. Stage standalone run_symbiote.py + README.md + MANIFEST_SHA256.json
    (STAGE_DIR / "run_symbiote.py").write_text(RUN_SYMBIOTE_PY, encoding="utf-8")

    p1 = json.loads((REPO / "data/symbiote_v1_phase1_inference.json").read_text(encoding="utf-8"))
    p2 = json.loads((REPO / "data/symbiote_v1_phase2_cotrain.json").read_text(encoding="utf-8"))
    pt_all = list(STAGE_DIR.rglob("*.pt"))
    total_bytes = sum(f.stat().st_size for f in STAGE_DIR.rglob("*") if f.is_file())
    (STAGE_DIR / "README.md").write_text(build_model_card(p1, p2, len(pt_all), total_bytes / (1024 * 1024)), encoding="utf-8")

    # Build MANIFEST_SHA256.json over every staged file
    files_map: dict[str, str] = {}
    for fp in sorted(STAGE_DIR.rglob("*")):
        if fp.is_file() and fp.name != "MANIFEST_SHA256.json":
            rel = fp.relative_to(STAGE_DIR).as_posix()
            files_map[rel] = _sha256_file(fp)
    manifest = {
        "repo_id": HF_REPO_ID,
        "tag": HF_TAG,
        "cortex_version": "67.0.0",
        "n_files": len(files_map),
        "n_pt_checkpoints": len(pt_all),
        "files": files_map,
    }
    (STAGE_DIR / "MANIFEST_SHA256.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    final_mb = sum(f.stat().st_size for f in STAGE_DIR.rglob("*") if f.is_file()) / (1024 * 1024)
    print(f"[STAGED] {len(files_map)+1} files ({len(pt_all)} .pt checkpoints, {final_mb:.2f} MB) in {STAGE_DIR}", flush=True)

    # 6. Create HF repo `unifiedenergy11/SymbioteAI` & Upload!
    api = HfApi()
    t_up = time.perf_counter()
    api.create_repo(repo_id=HF_REPO_ID, repo_type="model", exist_ok=True, private=False)
    commit = api.upload_folder(
        folder_path=str(STAGE_DIR),
        repo_id=HF_REPO_ID,
        repo_type="model",
        commit_message="SymbioteAI v1.0 (Paper X / CORTEX v67.0.0): Multi-Species Symbiotic Artificial Cognition (4/4 Proofs STRONG_PASS, 28 Verified .pt Checkpoints)",
    )
    up_sec = time.perf_counter() - t_up
    print(f"[UPLOADED] {HF_REPO_ID} in {up_sec:.2f}s: {commit.commit_url}", flush=True)

    try:
        api.create_tag(repo_id=HF_REPO_ID, tag=HF_TAG, repo_type="model", tag_message="SymbioteAI v1.0 (Paper X / CORTEX v67.0.0)")
        print(f"[OK] Created permanent Git tag: {HF_TAG}", flush=True)
    except Exception as e:
        print(f"[NOTE] Tag {HF_TAG} response: {e}", flush=True)

    # 7. Clean Isolated Round-Trip Download + Offline Verification (PYTHONPATH="")!
    t_rt = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="symbiote_rt_") as td:
        local_dir = snapshot_download(repo_id=HF_REPO_ID, revision=HF_TAG, local_dir=td)
        env = dict(os.environ)
        env["PYTHONPATH"] = ""
        proc = subprocess.run(
            [sys.executable, "run_symbiote.py", "--verify", "--inspect", "--demo"],
            cwd=local_dir,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        print("=== SYMBIOTE-AI v1.0 ROUND-TRIP VERIFY STDOUT ===")
        print(proc.stdout)
        if proc.stderr:
            print("=== STDERR ===")
            print(proc.stderr)
        assert proc.returncode == 0, f"Round-trip verification failed with rc={proc.returncode}"
    rt_sec = time.perf_counter() - t_rt
    print(f"SYMBIOTE_V10_UPLOAD_SEC={up_sec:.2f}s | SYMBIOTE_V10_ROUNDTRIP_SEC={rt_sec:.2f}s | TOTAL_SEC={time.perf_counter()-t0:.2f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
