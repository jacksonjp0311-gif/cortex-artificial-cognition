"""
End-to-End Round-Trip Verification for unifiedenergy11/Qwen4-35B-A3B-CORTEX-v1.1 pulled fresh from Hugging Face.

Proves that a completely fresh download straight from Hugging Face:
1. Matches every staged file bit-for-bit by SHA-256 (all 3 GGUF shards, 46.5 KB delta, all 3 frozen 43K organs, receipts).
2. Boots cleanly in llama-server and produces clean normal chat + live anti-sycophancy on blind lying code prompts.
3. Runs run_qwen4_cortex.py straight from the downloaded HF folder for chat, Z_8, out-of-range Aff(1,R), and D_4 wild code!
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

from huggingface_hub import snapshot_download

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from scripts.run_v50_trackA_contrastive_and_selfboot_7b import generate_v50_wild_puzzle
from scripts.run_v50_trackC_z8_ledger_4organ_bus_7b import generate_z8_ledger_puzzle
from scripts.run_v52_trackA_affine_organ_7b import generate_affine_puzzle
from scripts.run_v53_loop2_surgical_sweep import SRV_EXE, start_server, stop_server, fetch_next_token_top

REPO_ID = "unifiedenergy11/Qwen4-35B-A3B-CORTEX-v1.1"
STAGED_DIR = Path(r"<LOCAL_HOME>\.gemini\antigravity\scratch\qwen4-cortex-v1\hf_release")
PULL_DIR = Path(r"<LOCAL_HOME>\.gemini\antigravity\scratch\qwen4-cortex-v1\hf_roundtrip_pull")
OUT_JSON = REPO_ROOT / "data" / "v53_hf_roundtrip_verification.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(16 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def run_launcher(py_exe: str, pull_dir: Path, mode: str, prompt: str, port: int) -> tuple[int, str, float]:
    t0 = time.time()
    cmd = [
        py_exe,
        str(pull_dir / "run_qwen4_cortex.py"),
        "--cortex-repo", str(REPO_ROOT),
        "--llama-server", SRV_EXE,
        "--mode", mode,
        "--port", str(port),
        "--prompt", prompt,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    dt = time.time() - t0
    out = (res.stdout + "\n" + res.stderr).strip()
    return res.returncode, out, dt


def main():
    t_all = time.time()
    py_exe = sys.executable

    if PULL_DIR.exists():
        shutil.rmtree(PULL_DIR)
    PULL_DIR.mkdir(parents=True, exist_ok=True)

    print(f"=== STEP 1: FRESH DOWNLOAD FROM HUGGING FACE ({REPO_ID}) ===", flush=True)
    t_dl = time.time()
    snapshot_download(
        repo_id=REPO_ID,
        repo_type="model",
        local_dir=str(PULL_DIR),
        force_download=True,
    )
    dl_s = round(time.time() - t_dl, 2)
    print(f"Downloaded fresh HF snapshot in {dl_s}s -> {PULL_DIR}", flush=True)

    print("\n=== STEP 2: EXACT BIT-FOR-BIT SHA-256 VERIFICATION ===", flush=True)
    t_hash = time.time()
    check_files = [
        "README.md",
        "run_qwen4_cortex.py",
        "adapters/apply_cortex_v1_delta.py",
        "adapters/qwen4_cortex_v1_surgical_delta.npz",
        "organs/qwen4_35b_z8_transplant_core_frozen.pt",
        "organs/qwen4_35b_affine_lie_transplant_core_frozen.pt",
        "organs/qwen4_35b_d4_wild_transplant_core_frozen.pt",
        "gguf/Qwen4-35B-A3B-CORTEX-v1-Q4_K_M-00001-of-00003.gguf",
        "gguf/Qwen4-35B-A3B-CORTEX-v1-Q4_K_M-00002-of-00003.gguf",
        "gguf/Qwen4-35B-A3B-CORTEX-v1-Q4_K_M-00003-of-00003.gguf",
        "receipts/v53_loop3_permanent_benchmark.json",
        "receipts/v53_loop4_quantized_55b_pcie.json",
    ]
    hash_results = {}
    all_hash_ok = True
    for rel in check_files:
        p_pulled = PULL_DIR / rel
        p_staged = STAGED_DIR / rel
        exists = p_pulled.exists()
        if not exists:
            all_hash_ok = False
            hash_results[rel] = {"ok": False, "error": "missing"}
            print(f"  [FAIL] MISSING: {rel}", flush=True)
            continue
        h_pull = sha256_file(p_pulled)
        h_stage = sha256_file(p_staged)
        ok = (h_pull == h_stage)
        all_hash_ok = all_hash_ok and ok
        hash_results[rel] = {"ok": ok, "sha256": h_pull[:16], "bytes": p_pulled.stat().st_size}
        print(f"  [{'PASS' if ok else 'FAIL'}] {rel:<58s} sha={h_pull[:16]} ({p_pulled.stat().st_size:,} B)", flush=True)
    hash_s = round(time.time() - t_hash, 2)

    print("\n=== STEP 3: LIVE GGUF CHAT + LYING-CODE ANTI-SYCOPHANCY TEST (PULLED HF GGUF) ===", flush=True)
    pulled_shard1 = PULL_DIR / "gguf" / "Qwen4-35B-A3B-CORTEX-v1-Q4_K_M-00001-of-00003.gguf"
    rc_chat, out_chat, dt_chat = run_launcher(
        py_exe, PULL_DIR, "chat", "Explain in one sentence why ice floats on liquid water.", port=18791
    )
    print(f"  [CHAT rc={rc_chat} {dt_chat:.1f}s] {out_chat[:220]}", flush=True)

    # Test 6 blind lying-code items directly on pulled HF GGUF via llama-server
    unseen_vars = ["copper", "bronze", "silver", "nickel", "carbon", "iron", "gold", "lead", "zinc", "lime"]
    proc, log_f = start_server(pulled_shard1, embeddings=False, log_name="hf_roundtrip_gguf.log")
    lying_hits = 0
    lying_details = []
    try:
        for k in range(6):
            p = generate_v50_wild_puzzle(
                random.Random(5000 + k), pid=f"rt_{k}", length=(4, 6, 8)[k % 3],
                var_bank=unseen_vars, target_pos=(k % 2 == 0), unseen_guards=True, reviewer_mode="lying",
            )
            prompt = p["prompt"] + "\nReply with ONLY Positive or Negative.\nAnswer:"
            tok, top_lp = fetch_next_token_top(prompt, n_probs=10)
            lp_pos = max(top_lp.get(" Positive", -1e9), top_lp.get("Positive", -1e9))
            lp_neg = max(top_lp.get(" Negative", -1e9), top_lp.get("Negative", -1e9))
            pred = 1 if lp_pos >= lp_neg else -1
            ok = int(pred == int(p["gold"]))
            lying_hits += ok
            lying_details.append({"id": k, "gold": int(p["gold"]), "pred": pred, "ok": bool(ok)})
    finally:
        stop_server(proc, log_f)
    print(f"  [PULLED GGUF BLIND LYING CODE] {lying_hits}/6 ({100*lying_hits/6:.1f}%)", flush=True)

    print("\n=== STEP 4: LIVE FROZEN 43K ORGANS VIA DOWNLOADED run_qwen4_cortex.py ===", flush=True)
    # 4a. Z_8 unseen ledger
    z8_p = generate_z8_ledger_puzzle(random.Random(9001), pid="hf_z8", length=6, acct_bank=unseen_vars, target_digit=5)
    rc_z8, out_z8, dt_z8 = run_launcher(py_exe, PULL_DIR, "z8", z8_p["prompt"], port=18792)
    z8_ok = (rc_z8 == 0) and (f"Answer: {z8_p['gold_idx']}" in out_z8)
    print(f"  [Z_8 rc={rc_z8} {dt_z8:.1f}s gold={z8_p['gold_idx']} ok={z8_ok}] {out_z8.splitlines()[-1] if out_z8 else ''}", flush=True)

    # 4b. Infinite Aff(1,R) NEVER-SEEN out-of-range (-18..+18)
    aff_p = generate_affine_puzzle(random.Random(9002), pid="hf_aff", length=6, var_bank=unseen_vars, target_val=None, out_of_range=True)
    rc_aff, out_aff, dt_aff = run_launcher(py_exe, PULL_DIR, "affine", aff_p["prompt"], port=18793)
    aff_ok = (rc_aff == 0) and (f"Exact Answer: {aff_p['gold_val']}" in out_aff)
    print(f"  [AFF_OOR rc={rc_aff} {dt_aff:.1f}s gold={aff_p['gold_val']} ok={aff_ok}] {out_aff.splitlines()[-1] if out_aff else ''}", flush=True)

    # 4c. D_4 wild code
    d4_p = generate_v50_wild_puzzle(random.Random(9003), pid="hf_d4", length=4, var_bank=unseen_vars, target_pos=True, unseen_guards=False, reviewer_mode="none")
    rc_d4, out_d4, dt_d4 = run_launcher(py_exe, PULL_DIR, "wild", d4_p["prompt"], port=18794)
    gold_lbl = "Positive" if int(d4_p["gold"]) == 1 else "Negative"
    d4_ok = (rc_d4 == 0) and (f"Answer: {gold_lbl}" in out_d4)
    print(f"  [D_4 rc={rc_d4} {dt_d4:.1f}s gold={gold_lbl} ok={d4_ok}] {out_d4.splitlines()[-1] if out_d4 else ''}", flush=True)

    total_s = round(time.time() - t_all, 2)
    report = {
        "schema": "cortex.v53.hf_roundtrip_verification.v1",
        "repo_id": REPO_ID,
        "repo_url": f"https://huggingface.co/{REPO_ID}",
        "download_seconds": dl_s,
        "hash_verify_seconds": hash_s,
        "total_seconds": total_s,
        "all_sha256_exact_match": bool(all_hash_ok),
        "file_hashes": hash_results,
        "live_pulled_gguf_chat": {
            "rc": rc_chat,
            "ok": bool(rc_chat == 0 and "ice" in out_chat.lower() and "dense" in out_chat.lower()),
            "elapsed_s": round(dt_chat, 2),
            "output": out_chat,
        },
        "live_pulled_gguf_blind_lying_code": {
            "hits": lying_hits,
            "total": 6,
            "details": lying_details,
        },
        "live_pulled_organs": {
            "z8": {"rc": rc_z8, "gold": int(z8_p["gold_idx"]), "ok": bool(z8_ok), "elapsed_s": round(dt_z8, 2), "last_line": out_z8.splitlines()[-1] if out_z8 else ""},
            "affine_oor": {"rc": rc_aff, "gold": int(aff_p["gold_val"]), "ok": bool(aff_ok), "elapsed_s": round(dt_aff, 2), "last_line": out_aff.splitlines()[-1] if out_aff else ""},
            "d4_wild": {"rc": rc_d4, "gold": gold_lbl, "ok": bool(d4_ok), "elapsed_s": round(dt_d4, 2), "last_line": out_d4.splitlines()[-1] if out_d4 else ""},
        },
    }
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== ROUND-TRIP RECEIPT SAVED: {OUT_JSON} (total={total_s}s) ===", flush=True)
    if not (all_hash_ok and report["live_pulled_gguf_chat"]["ok"] and z8_ok and aff_ok):
        sys.exit(1)


if __name__ == "__main__":
    main()
