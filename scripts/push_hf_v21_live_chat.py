#!/usr/bin/env python3
"""
Push CORTEX v2.1 Live Interactive Zero-Mode 7-Organ Brain update (~50 KB!)
to the living flagship Hugging Face repo `unifiedenergy11/CORTEX` and tag `v2.1`.
Zero 30.64 GiB GGUF re-upload!
"""
from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path

from huggingface_hub import HfApi

REPO = Path(__file__).resolve().parent.parent
DELTA = (Path.home() / ".gemini/antigravity/scratch/qwen4-cortex-v2/hf_delta_upload")
REPO_ID = "unifiedenergy11/CORTEX"

RUNNER_V21 = '''#!/usr/bin/env python3
"""
Standalone Zero-GitHub Live Interactive Brain & Integrity Auditor for CORTEX (`unifiedenergy11/CORTEX`)
========================================================================================================
Usage:
  python run_qwen4_cortex_v2.py --verify --inspect        # Offline SHA-256 + 12-organ CPU load audit
  python run_qwen4_cortex_v2.py --chat                    # Live interactive zero-mode 7-organ brain REPL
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
    print(f"[{'PASS' if ok else 'FAIL'}] Verified {len(mf['files_sha256'])} package artifacts against MANIFEST_SHA256.json")
    return ok


def inspect_organs() -> None:
    import torch
    from cortex_lab import cognitive_bus, cortex_organ_bool, cortex_organ_perm, cortex_organ_se2, live_cortex_chat, organ_factory

    print("CORTEX v58.0.0 Self-Contained Runtime Imported Cleanly:")
    print(f"  - live_cortex_chat   : {live_cortex_chat.LiveCortexBrain.__name__}")
    print(f"  - cognitive_bus      : {cognitive_bus.CortexSevenOrganBrain.__name__}")
    print(f"  - organ_factory      : {organ_factory.DirectNoetherGroupFactory.__name__}")
    print(f"  - Organ 4 SE(2)      : {cortex_organ_se2.MachineDiscoveredSE2Organ.__name__}")
    print(f"  - Organ 5 BoolDAG    : {cortex_organ_bool.CortexOrganBoolDAG.__name__}")
    print(f"  - Organ 6 PermSwap   : {cortex_organ_perm.CortexOrganPermSwap.__name__}")
    print("\\nSaved Organ Checkpoints (CPU load check):")
    for pt in sorted((ROOT / "organs").glob("*.pt")):
        ck = torch.load(pt, map_location="cpu", weights_only=False)
        n_keys = len(ck) if isinstance(ck, dict) else 1
        print(f"  [OK] {pt.name:48s} | {pt.stat().st_size / 1024:8.1f} KB | top_keys={n_keys}")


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
        "d4": org / "qwen4_35b_d4_wild_transplant_core_frozen.pt",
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
    ap = argparse.ArgumentParser(description="CORTEX Flagship Modular Anatomical AI (v2.1 Live Brain + Verifier)")
    ap.add_argument("--verify", action="store_true", help="Verify all non-GGUF artifact SHA-256 hashes")
    ap.add_argument("--inspect", action="store_true", help="Load and inspect all saved organ checkpoints")
    ap.add_argument("--chat", action="store_true", help="Launch live interactive zero-mode 7-organ chat REPL")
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
                print("\\n=== CORTEX v2.1 LIVE INTERACTIVE 7-ORGAN BRAIN (ZERO MODE FLAGS) ===")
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


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def main() -> int:
    t0 = time.perf_counter()
    # Update live runtime files inside hf_delta_upload
    for mod in ("qwen4_organ_bridge.py", "cortex_organ_se2.py", "live_cortex_chat.py"):
        shutil.copy2(REPO / "cortex_lab" / mod, DELTA / "cortex_lab" / mod)
    (DELTA / "cortex_lab" / "__init__.py").write_text(
        '"""Self-contained CORTEX v58.0.0 Live Modular Anatomical AI runtime for unifiedenergy11/CORTEX."""\n'
        '__version__ = "58.0.0"\n',
        encoding="utf-8",
    )
    (DELTA / "run_qwen4_cortex_v2.py").write_text(RUNNER_V21, encoding="utf-8")
    v58_rec = REPO / "data" / "v58_live_interactive_brain_receipt.json"
    if v58_rec.exists():
        shutil.copy2(v58_rec, DELTA / "receipts" / v58_rec.name)

    # Update Release Notes table in README.md to document v2.1 + donor_cores!
    rd_p = DELTA / "README.md"
    rd_txt = rd_p.read_text(encoding="utf-8")
    if "`v2.1`" not in rd_txt:
        old_row = "| **`v2.0`** *(latest `main`)* |"
        new_rows = (
            "| **`v2.1`** *(latest `main`)* | Dec 17, 2026 | "
            "**Live 1-Command Interactive 7-Organ Brain (`--chat` / `--prompt` / `--demo-suite`) + 7B BF16 Donor Cores (`donor_cores/`):** "
            "Single dual-mode `llama-server` serving simultaneous `/embedding` + `/v1/chat/completions`, live cognitive telemetry strip, "
            "live Machine-Discovered `SE(2)` organ in interactive chat, and all 8 raw 7B BF16 donor + cross-family `.pt` checkpoints for external reproduction. | "
            "**No!** (`~50 KB` runtime upgrade) |\n"
            "| **`v2.0`** *(frozen tag)* |"
        )
        rd_txt = rd_txt.replace(old_row, new_rows, 1)
        rd_txt = rd_txt.replace(
            "python run_qwen4_cortex_v2.py --verify --inspect",
            "python run_qwen4_cortex_v2.py --verify --inspect\npython run_qwen4_cortex_v2.py --demo-suite   # Live 7-organ showcase\npython run_qwen4_cortex_v2.py --chat         # Live interactive zero-mode chat",
            1,
        )
        rd_p.write_text(rd_txt, encoding="utf-8")

    # Recompute MANIFEST_SHA256.json cleanly
    files_sha = {}
    for p in sorted(DELTA.rglob("*")):
        if p.is_file() and p.name != "MANIFEST_SHA256.json" and p.suffix not in (".gguf", ".pyc") and "__pycache__" not in p.parts:
            files_sha[p.relative_to(DELTA).as_posix()] = sha256_file(p)
    manifest = {
        "repo_id": REPO_ID,
        "release_tag": "v2.1",
        "cortex_version": "58.0.0",
        "base_gguf_shards": [
            "gguf/Qwen4-35B-A3B-CORTEX-v1-Q4_K_M-00001-of-00003.gguf",
            "gguf/Qwen4-35B-A3B-CORTEX-v1-Q4_K_M-00002-of-00003.gguf",
            "gguf/Qwen4-35B-A3B-CORTEX-v1-Q4_K_M-00003-of-00003.gguf",
        ],
        "files_sha256": files_sha,
    }
    (DELTA / "MANIFEST_SHA256.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    api = HfApi()
    commit = api.upload_folder(
        folder_path=str(DELTA),
        repo_id=REPO_ID,
        repo_type="model",
        commit_message="CORTEX v2.1: Live 1-Command Interactive Zero-Mode 7-Organ Brain (--chat / --demo-suite / --prompt) on Single Dual-Mode Server",
    )
    print("Uploaded v2.1 commit:", commit)
    try:
        api.create_tag(repo_id=REPO_ID, repo_type="model", tag="v2.1", tag_message="CORTEX v2.1: Live 1-command interactive zero-mode 7-organ brain + 7B donor cores")
        print("[OK] Created Git tag: v2.1")
    except Exception as e:
        print("[NOTE] tag v2.1:", e)
    print(f"V21_PUSH_ELAPSED={time.perf_counter() - t0:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
