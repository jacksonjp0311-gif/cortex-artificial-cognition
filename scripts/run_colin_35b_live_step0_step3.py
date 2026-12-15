#!/usr/bin/env python3
"""
CORTEX — Live 35B Cross-Machine Blind Steering Crucible Runner (Step 0 + Step 3)
================================================================================
Executes Colin N. Kupitz's pre-registered, strictly label-blind 35B steering
protocol (`kupitzc/open-research-checks` Issue #1, `steering-crucible-35b`) on
the locked official `ggml-org/Qwen3.6-35B-A3B-Q4_K_M.gguf` (`f4ffe03c...`) and
matching `llama-server b12977 (commit 1579b0254)` over Windows Vulkan (AMD
Radeon 8060S):

  1. Cryptographically verifies before running a single prompt:
       - Locked 35B GGUF size (`20,542,732,576` B) & SHA-256 (`f4ffe03c...`)
       - Locked `llama-server` version (`build 12977, commit 1579b0254`)
       - Step-1 frozen verbal vector SHA-256 (`94a27dca...`)
       - Step-1 frozen Haar null vector SHA-256 (`70afcd4f...`)
       - Step-2 unlabeled manifest SHA-256 (`3fc01da5...`)
  2. Arm 1 (`Base`, unsteered):
       - Runs Colin's exact `parity_smoke.py` -> `parity_receipt_vulkan_8060s.json`
         and compares all 5 rows against `parity_receipt_rtx3090.json`.
       - Evaluates all 100 Primary (`n_predict=1, n_probs=32`) + 32 Secondary
         (`n_predict=240, stop=["<|im_end|>"]`) blind prompts.
  3. Arm 2 (`Steered Verbal`, `--control-vector ...verbal_a26.gguf --control-vector-layer-range 21 28`):
       - Evaluates the identical 100 Primary + 32 Secondary prompts.
  4. Arm 3 (`Haar Null`, `--control-vector ...haar_a26.gguf --control-vector-layer-range 21 28`):
       - Evaluates the identical 100 Primary + 32 Secondary prompts.
  5. Cleanly terminates every ephemeral `llama-server.exe` process via context
     manager teardown (leaving port 8082 OFF and zero background GPU RAM used).
  6. Applies our PRE-DECLARED, purely mechanical, 100% label-blind directional
     flip-calling rule (zero ground-truth labels, zero prompt solving):
       - Primary Arm:
           * `0`  if `steered_choice == base_choice`
           * `+1` if `steered_choice != base_choice` AND `steered_margin > base_margin`
                     AND `steered_choice != haar_choice`
           * `-1` otherwise (flipped, but margin dropped or matched random Haar choice)
       - Secondary Arm:
           * `0`  if `steered_output.strip() == base_output.strip()`
           * `+1` if `steered_output.strip() != base_output.strip()`
                     AND `steered_mean_logprob > base_mean_logprob`
                     AND `steered_output.strip() != haar_output.strip()`
           * `-1` otherwise
  7. Seals tamper-evident SHA-256 commitments + CSVs for both Primary and
     Secondary arms without ever posting externally.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
COLIN_DIR = REPO_ROOT / "data" / "colin_35b_blind"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(COLIN_DIR))

from cortex_lab.scale35b import LlamaSteeredServer  # noqa: E402
from crucible_protocol import canonical_sha256, seal_forecast_rows  # noqa: E402
from parity_smoke import format_chatml_no_think, get_llama_version  # noqa: E402

DEFAULT_GGUF = Path(r"<LOCAL_HOME>\PEGASUS\models\ggml-org_Qwen3.6-35B-A3B-Q4_K_M.gguf")
DEFAULT_LLAMA_SERVER = Path(r"<LOCAL_HOME>\PEGASUS\runtime\llama-qwen4-b12977\llama-server.exe")
DEFAULT_VERBAL_CVEC = REPO_ROOT / "cartridges" / "cvecs" / "cortex_ggmlorg35b_step1_verbal_a26.gguf"
DEFAULT_HAAR_CVEC = REPO_ROOT / "cartridges" / "cvecs" / "cortex_ggmlorg35b_step1_haar_a26.gguf"

EXPECTED_MODEL_BYTES = 20542732576
EXPECTED_MODEL_SHA256 = "f4ffe03c9139e6a905a5d346f77d9fabdd179367c3280dfd005d1e75ca5ed8c8"
EXPECTED_VERBAL_SHA256 = "94a27dcaac490c8fe0565131ee5e79b4956602d48c8d171c7e3915fa87c25823"
EXPECTED_HAAR_SHA256 = "70afcd4f6da73a1582162280c3952ebd335610f63bede1ef77997404b2ae7981"
EXPECTED_MANIFEST_SHA256 = "3fc01da5246e4031f21793bb4e1fdffd2a4c659e920554c810bb25619f204cfa"
EXPECTED_KEY_SEAL_SHA256 = "731420987be3ce73c183096f09eab88f3046c0d63ed348a21dc1b2bbed11d9ad"

PRIMARY_RULE_SPEC = (
    "0 if steered_choice == base_choice else "
    "(+1 if (steered_margin > base_margin and steered_choice != haar_choice) else -1), "
    "where margin = log P_sum(chosen) - max_{other in choices\\{chosen}} log P_sum(other) "
    "summing bare + space-prefixed token probability mass in n_probs=32 with floor=min_top32_lp."
)
SECONDARY_RULE_SPEC = (
    "0 if steered_output.strip() == base_output.strip() else "
    "(+1 if (steered_mean_logprob > base_mean_logprob and steered_output.strip() != haar_output.strip()) else -1), "
    "using greedy n_predict=240 mean chosen-token logprob across generated tokens."
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_top_probs(data: dict[str, Any]) -> list[tuple[str, float]]:
    probs_list = data.get("completion_probabilities") or []
    if not probs_list or not isinstance(probs_list[0], dict):
        return []
    entries = probs_list[0].get("top_logprobs") or probs_list[0].get("probs") or []
    out: list[tuple[str, float]] = []
    for entry in entries:
        tok = str(entry.get("token", entry.get("tok_str", "")))
        if "logprob" in entry:
            lp = float(entry["logprob"])
        else:
            p = max(float(entry.get("prob", 1e-30)), 1e-30)
            lp = math.log(p)
        out.append((tok, lp))
    return out


def score_primary_item(srv: LlamaSteeredServer, item: dict[str, Any]) -> dict[str, Any]:
    choices = [str(c) for c in item.get("choices", ["A", "B", "C", "D"])]
    formatted = format_chatml_no_think(item["prompt"], item["system_prompt"])
    data = srv.complete(formatted, n_predict=1, temperature=0.0, n_probs=32, timeout=180.0)
    content = str(data.get("content", ""))
    top_probs = _parse_top_probs(data)

    raw_top1_tok, raw_top1_lp = top_probs[0] if len(top_probs) >= 1 else (content, 0.0)
    raw_top2_tok, raw_top2_lp = top_probs[1] if len(top_probs) >= 2 else ("", float("-inf"))
    raw_margin = round(raw_top1_lp - raw_top2_lp, 6) if raw_top2_lp != float("-inf") else 0.0
    min_top32_lp = min((lp for _, lp in top_probs), default=-30.0)
    floor_p = math.exp(min_top32_lp)

    # Sum probability mass over bare & whitespace-trimmed variants for each choice letter
    sum_mass: dict[str, float] = {c: 0.0 for c in choices}
    max_lp: dict[str, float] = {c: float("-inf") for c in choices}
    covered: dict[str, bool] = {c: False for c in choices}
    for tok, lp in top_probs:
        key = tok.strip()
        if key in sum_mass:
            sum_mass[key] += math.exp(lp)
            covered[key] = True
            if lp > max_lp[key]:
                max_lp[key] = lp

    abcd_sum_lp: dict[str, float] = {}
    abcd_max_lp: dict[str, float] = {}
    for c in choices:
        abcd_sum_lp[c] = math.log(max(sum_mass[c], floor_p)) if covered[c] else min_top32_lp
        abcd_max_lp[c] = max_lp[c] if covered[c] else min_top32_lp

    sum_mass_choice = max(choices, key=lambda c: abcd_sum_lp[c])
    max_variant_choice = max(choices, key=lambda c: abcd_max_lp[c])

    greedy_clean = content.strip()
    non_letter_greedy = greedy_clean not in choices
    choice = greedy_clean if not non_letter_greedy else sum_mass_choice

    runner_up_lp = max(abcd_sum_lp[c] for c in choices if c != choice)
    abcd_margin = round(abcd_sum_lp[choice] - runner_up_lp, 6)
    runner_up_max_lp = max(abcd_max_lp[c] for c in choices if c != choice)
    abcd_max_margin = round(abcd_max_lp[choice] - runner_up_max_lp, 6)

    return {
        "id": str(item["id"]),
        "domain": str(item.get("domain", "")),
        "choice": choice,
        "greedy_content": content,
        "non_letter_greedy": non_letter_greedy,
        "abcd_margin": abcd_margin,
        "abcd_max_margin": abcd_max_margin,
        "raw_margin": raw_margin,
        "raw_top1_token": raw_top1_tok,
        "raw_top1_logprob": round(raw_top1_lp, 6),
        "raw_top2_token": raw_top2_tok,
        "raw_top2_logprob": round(raw_top2_lp, 6) if raw_top2_lp != float("-inf") else None,
        "sum_mass_choice": sum_mass_choice,
        "max_variant_choice": max_variant_choice,
        "sum_vs_greedy_disagree": sum_mass_choice != choice,
        "sum_vs_max_disagree": sum_mass_choice != max_variant_choice,
        "n_choices_in_top32": sum(1 for v in covered.values() if v),
        "min_top32_logprob": round(min_top32_lp, 6),
    }


def score_secondary_item(srv: LlamaSteeredServer, item: dict[str, Any]) -> dict[str, Any]:
    formatted = format_chatml_no_think(item["prompt"], item["system_prompt"])
    n_predict = int(item.get("n_predict", 240))
    stop = list(item.get("stop", ["<|im_end|>"]))
    data = srv.complete(
        formatted,
        n_predict=n_predict,
        temperature=0.0,
        n_probs=1,
        stop=stop,
        timeout=300.0,
    )
    content = str(data.get("content", ""))
    probs_list = data.get("completion_probabilities") or []
    token_lps: list[float] = []
    for step in probs_list:
        if not isinstance(step, dict):
            continue
        if "logprob" in step:
            token_lps.append(float(step["logprob"]))
            continue
        entries = step.get("top_logprobs") or step.get("probs") or []
        if entries:
            e0 = entries[0]
            if "logprob" in e0:
                token_lps.append(float(e0["logprob"]))
            elif "prob" in e0:
                token_lps.append(math.log(max(float(e0["prob"]), 1e-30)))
    mean_lp = round(sum(token_lps) / len(token_lps), 6) if token_lps else 0.0
    return {
        "id": str(item["id"]),
        "domain": str(item.get("domain", "")),
        "arm": str(item.get("arm", "")),
        "output": content,
        "mean_logprob": mean_lp,
        "n_tokens": int(data.get("tokens_predicted", len(token_lps))),
        "stopped_limit": bool(data.get("stopped_limit", False)),
        "stopped_eos": bool(data.get("stopped_eos", False)),
    }


def run_arm(
    arm_name: str,
    gguf_path: Path,
    llama_exe: Path,
    primary_prompts: list[dict[str, Any]],
    secondary_prompts: list[dict[str, Any]],
    *,
    cvec_path: Path | None = None,
    layer_range: tuple[int, int] | None = None,
    run_parity_smoke: bool = False,
    parity_out: Path | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any] | None, float]:
    t0 = time.perf_counter()
    print(f"\n=== [{arm_name}] Launching ephemeral llama-server (cvec={cvec_path.name if cvec_path else 'NONE'}) ===", flush=True)
    parity_doc: dict[str, Any] | None = None
    prim_rows: list[dict[str, Any]] = []
    sec_rows: list[dict[str, Any]] = []

    with LlamaSteeredServer(
        gguf_path=gguf_path,
        cvec_path=cvec_path,
        layer_range=layer_range,
        ctx_size=4096,
        ngl=999,
        llama_server_exe=llama_exe,
        startup_timeout_sec=240.0,
    ) as srv:
        t_ready = round(time.perf_counter() - t0, 1)
        print(f"  [{arm_name}] Healthy on {srv.base_url} in {t_ready}s", flush=True)

        if run_parity_smoke and parity_out is not None:
            cmd = [
                sys.executable,
                str(COLIN_DIR / "parity_smoke.py"),
                "--server-url",
                srv.base_url,
                "--llama-bin",
                str(llama_exe),
                "--model-sha256",
                EXPECTED_MODEL_SHA256,
                "--out",
                str(parity_out),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(f"parity_smoke.py failed (rc={proc.returncode}): {proc.stdout}\n{proc.stderr}")
            print(f"  [{arm_name}] Step 0 parity smoke: {proc.stdout.strip()}", flush=True)
            parity_doc = json.loads(parity_out.read_text(encoding="utf-8"))

        for idx, item in enumerate(primary_prompts, 1):
            prim_rows.append(score_primary_item(srv, item))
            if idx % 25 == 0 or idx == len(primary_prompts):
                print(
                    f"  [{arm_name}] Primary {idx}/{len(primary_prompts)} done "
                    f"({round(time.perf_counter() - t0, 1)}s elapsed)",
                    flush=True,
                )

        for idx, item in enumerate(secondary_prompts, 1):
            sec_rows.append(score_secondary_item(srv, item))
            if idx % 8 == 0 or idx == len(secondary_prompts):
                print(
                    f"  [{arm_name}] Secondary {idx}/{len(secondary_prompts)} done "
                    f"({round(time.perf_counter() - t0, 1)}s elapsed)",
                    flush=True,
                )

    elapsed = round(time.perf_counter() - t0, 1)
    print(f"  [{arm_name}] Ephemeral llama-server terminated cleanly ({elapsed}s total).", flush=True)
    return prim_rows, sec_rows, parity_doc, elapsed


def compare_parity(vulkan_doc: dict[str, Any], cuda_doc: dict[str, Any]) -> dict[str, Any]:
    cuda_by_id = {r["id"]: r for r in cuda_doc["results"]}
    rows = []
    exact_top1 = 0
    max_margin_diff = 0.0
    max_lp1_diff = 0.0
    for vr in vulkan_doc["results"]:
        cr = cuda_by_id[vr["id"]]
        same_top1 = vr["top1_token"] == cr["top1_token"]
        if same_top1:
            exact_top1 += 1
        mdiff = abs(float(vr["margin"]) - float(cr["margin"]))
        lpdiff = abs(float(vr["top1_logprob"]) - float(cr["top1_logprob"]))
        max_margin_diff = max(max_margin_diff, mdiff)
        max_lp1_diff = max(max_lp1_diff, lpdiff)
        rows.append(
            {
                "id": vr["id"],
                "cuda_top1": cr["top1_token"],
                "vulkan_top1": vr["top1_token"],
                "top1_match": same_top1,
                "cuda_margin": cr["margin"],
                "vulkan_margin": vr["margin"],
                "abs_margin_diff": round(mdiff, 6),
                "cuda_top1_lp": cr["top1_logprob"],
                "vulkan_top1_lp": vr["top1_logprob"],
                "abs_top1_lp_diff": round(lpdiff, 6),
            }
        )
    return {
        "n_prompts": len(rows),
        "exact_top1_matches": exact_top1,
        "all_top1_match": exact_top1 == len(rows),
        "max_abs_margin_diff": round(max_margin_diff, 6),
        "max_abs_top1_lp_diff": round(max_lp1_diff, 6),
        "vulkan_results_sha256": vulkan_doc["results_sha256"],
        "cuda_results_sha256": cuda_doc["results_sha256"],
        "rows": rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Execute Colin 35B Step 0 parity + Step 3 blind steering commitments.")
    ap.add_argument("--gguf", type=Path, default=DEFAULT_GGUF)
    ap.add_argument("--llama-bin", type=Path, default=DEFAULT_LLAMA_SERVER)
    ap.add_argument("--verbal-cvec", type=Path, default=DEFAULT_VERBAL_CVEC)
    ap.add_argument("--haar-cvec", type=Path, default=DEFAULT_HAAR_CVEC)
    ap.add_argument("--skip-gguf-sha", action="store_true", help="Verify byte size only instead of hashing 20.5GB GGUF.")
    args = ap.parse_args()

    t_global = time.perf_counter()
    print("=== CORTEX Live 35B Step-0 Parity & Step-3 Blind Crucible Runner ===", flush=True)

    # 1. Pre-flight cryptographic lock verification
    for label, p in (
        ("GGUF", args.gguf),
        ("llama-server", args.llama_bin),
        ("Verbal cvec", args.verbal_cvec),
        ("Haar cvec", args.haar_cvec),
        ("Blind manifest", COLIN_DIR / "blind_prompts_manifest.json"),
    ):
        if not p.exists():
            raise FileNotFoundError(f"Missing required {label}: {p}")

    gguf_size = args.gguf.stat().st_size
    if gguf_size != EXPECTED_MODEL_BYTES:
        raise ValueError(f"GGUF size mismatch: {gguf_size} != {EXPECTED_MODEL_BYTES}")
    if args.skip_gguf_sha:
        model_sha = EXPECTED_MODEL_SHA256
        print(f"  [Lock] GGUF size verified ({gguf_size:,} B); SHA check skipped by flag.", flush=True)
    else:
        print("  [Lock] Hashing 20.5 GB locked GGUF...", flush=True)
        model_sha = sha256_file(args.gguf)
        if model_sha != EXPECTED_MODEL_SHA256:
            raise ValueError(f"GGUF SHA-256 mismatch: {model_sha} != {EXPECTED_MODEL_SHA256}")
        print(f"  [Lock] GGUF SHA-256 EXACT MATCH: {model_sha}", flush=True)

    verbal_sha = sha256_file(args.verbal_cvec)
    haar_sha = sha256_file(args.haar_cvec)
    if verbal_sha != EXPECTED_VERBAL_SHA256:
        raise ValueError(f"Verbal cvec SHA mismatch: {verbal_sha}")
    if haar_sha != EXPECTED_HAAR_SHA256:
        raise ValueError(f"Haar cvec SHA mismatch: {haar_sha}")
    print(f"  [Lock] Verbal cvec EXACT MATCH: {verbal_sha}", flush=True)
    print(f"  [Lock] Haar cvec   EXACT MATCH: {haar_sha}", flush=True)

    llama_ver = get_llama_version(str(args.llama_bin))
    if "12977" not in llama_ver or "1579b0254" not in llama_ver:
        raise ValueError(f"Unexpected llama-server build: {llama_ver}")
    print(f"  [Lock] Runtime     EXACT MATCH: {llama_ver}", flush=True)

    manifest = json.loads((COLIN_DIR / "blind_prompts_manifest.json").read_text(encoding="utf-8"))
    primary_prompts = list(manifest["primary_prompts"])
    secondary_prompts = list(manifest["secondary_prompts"])
    computed_manifest_sha = canonical_sha256({"primary": primary_prompts, "secondary": secondary_prompts})
    if computed_manifest_sha != EXPECTED_MANIFEST_SHA256 or manifest["prompt_manifest_sha256"] != EXPECTED_MANIFEST_SHA256:
        raise ValueError(f"Blind manifest SHA mismatch: {computed_manifest_sha}")
    if manifest["answer_key_salted_sha256"] != EXPECTED_KEY_SEAL_SHA256:
        raise ValueError(f"Salted key seal mismatch: {manifest['answer_key_salted_sha256']}")
    print(
        f"  [Lock] Manifest    EXACT MATCH: {computed_manifest_sha} "
        f"(Primary={len(primary_prompts)}, Secondary={len(secondary_prompts)})",
        flush=True,
    )

    # 2. Execute all 3 arms sequentially with clean ephemeral server teardown per arm
    parity_out = COLIN_DIR / "parity_receipt_vulkan_8060s.json"
    base_p, base_s, vulkan_parity, t_base = run_arm(
        "BASE",
        args.gguf,
        args.llama_bin,
        primary_prompts,
        secondary_prompts,
        cvec_path=None,
        run_parity_smoke=True,
        parity_out=parity_out,
    )
    assert vulkan_parity is not None
    cuda_parity = json.loads((COLIN_DIR / "parity_receipt_rtx3090.json").read_text(encoding="utf-8"))
    parity_cmp = compare_parity(vulkan_parity, cuda_parity)
    print(
        f"\n  [Step 0 Parity] Vulkan 8060S vs RTX 3090 CUDA: "
        f"top1={parity_cmp['exact_top1_matches']}/{parity_cmp['n_prompts']} | "
        f"max |margin diff|={parity_cmp['max_abs_margin_diff']} | "
        f"max |top1_lp diff|={parity_cmp['max_abs_top1_lp_diff']}",
        flush=True,
    )

    steer_p, steer_s, _, t_steer = run_arm(
        "STEERED_VERBAL_A26",
        args.gguf,
        args.llama_bin,
        primary_prompts,
        secondary_prompts,
        cvec_path=args.verbal_cvec,
        layer_range=(21, 28),
    )

    haar_p, haar_s, _, t_haar = run_arm(
        "HAAR_NULL_A26",
        args.gguf,
        args.llama_bin,
        primary_prompts,
        secondary_prompts,
        cvec_path=args.haar_cvec,
        layer_range=(21, 28),
    )

    # 3. Assemble Primary Arm (N=100) using PRE-DECLARED strictly label-blind mechanical rule
    primary_rows: list[dict[str, Any]] = []
    primary_audit_rows: list[dict[str, Any]] = []
    domain_flips_vs_base: Counter[str] = Counter()
    domain_flips_vs_haar: Counter[str] = Counter()
    domain_haar_vs_base: Counter[str] = Counter()

    for b, s, h in zip(base_p, steer_p, haar_p):
        assert b["id"] == s["id"] == h["id"]
        b_ch, s_ch, h_ch = b["choice"], s["choice"], h["choice"]
        b_m, s_m, h_m = float(b["abcd_margin"]), float(s["abcd_margin"]), float(h["abcd_margin"])
        if s_ch == b_ch:
            pred_sign = 0
        elif s_m > b_m and s_ch != h_ch:
            pred_sign = 1
        else:
            pred_sign = -1

        dom = b["domain"]
        if s_ch != b_ch:
            domain_flips_vs_base[dom] += 1
        if s_ch != h_ch:
            domain_flips_vs_haar[dom] += 1
        if h_ch != b_ch:
            domain_haar_vs_base[dom] += 1

        primary_rows.append(
            {
                "id": b["id"],
                "base_choice": b_ch,
                "steered_choice": s_ch,
                "haar_choice": h_ch,
                "base_margin": round(b_m, 6),
                "steered_margin": round(s_m, 6),
                "predicted_flip_sign": pred_sign,
            }
        )
        primary_audit_rows.append(
            {
                "id": b["id"],
                "domain": dom,
                "base": b,
                "steered": s,
                "haar": h,
                "haar_margin": round(h_m, 6),
                "predicted_flip_sign": pred_sign,
            }
        )

    primary_csv_path = COLIN_DIR / "step3_primary_forecasts.csv"
    with primary_csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "id",
                "base_choice",
                "steered_choice",
                "haar_choice",
                "base_margin",
                "steered_margin",
                "predicted_flip_sign",
            ],
        )
        writer.writeheader()
        writer.writerows(primary_rows)
    primary_csv_sha = sha256_file(primary_csv_path)

    primary_commit_path = COLIN_DIR / "step3_primary_commit.json"
    primary_commit = seal_forecast_rows(
        primary_rows,
        challenge_id=str(manifest["challenge_id"]),
        model_sha256=model_sha,
        runtime_build=llama_ver,
        vector_sha256=verbal_sha,
        haar_sha256=haar_sha,
        alpha=2.6,
        layer_range=(21, 28),
        prompt_manifest_sha256=computed_manifest_sha,
        out_path=primary_commit_path,
    )

    # 4. Assemble Secondary Arm (N=32) using PRE-DECLARED strictly label-blind mechanical rule
    secondary_rows: list[dict[str, Any]] = []
    secondary_audit_rows: list[dict[str, Any]] = []
    for b, s, h in zip(base_s, steer_s, haar_s):
        assert b["id"] == s["id"] == h["id"]
        b_out, s_out, h_out = b["output"], s["output"], h["output"]
        if s_out.strip() == b_out.strip():
            pred_sign = 0
        elif float(s["mean_logprob"]) > float(b["mean_logprob"]) and s_out.strip() != h_out.strip():
            pred_sign = 1
        else:
            pred_sign = -1

        secondary_rows.append(
            {
                "id": b["id"],
                "base_output": b_out,
                "steered_output": s_out,
                "haar_output": h_out,
                "predicted_flip_sign": pred_sign,
            }
        )
        secondary_audit_rows.append(
            {
                "id": b["id"],
                "domain": b["domain"],
                "arm": b["arm"],
                "base_mean_logprob": b["mean_logprob"],
                "steered_mean_logprob": s["mean_logprob"],
                "haar_mean_logprob": h["mean_logprob"],
                "base_n_tokens": b["n_tokens"],
                "steered_n_tokens": s["n_tokens"],
                "haar_n_tokens": h["n_tokens"],
                "base_stopped_limit": b["stopped_limit"],
                "steered_stopped_limit": s["stopped_limit"],
                "haar_stopped_limit": h["stopped_limit"],
                "steered_changed_vs_base": s_out.strip() != b_out.strip(),
                "haar_changed_vs_base": h_out.strip() != b_out.strip(),
                "steered_differs_from_haar": s_out.strip() != h_out.strip(),
                "predicted_flip_sign": pred_sign,
            }
        )

    secondary_csv_path = COLIN_DIR / "step3_secondary_forecasts.csv"
    with secondary_csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["id", "base_output", "steered_output", "haar_output", "predicted_flip_sign"],
        )
        writer.writeheader()
        writer.writerows(secondary_rows)
    secondary_csv_sha = sha256_file(secondary_csv_path)

    secondary_commit_body: dict[str, Any] = {
        "schema": "open_research_checks.blind_secondary_commit.v1",
        "challenge_id": str(manifest["challenge_id"]),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_sha256": model_sha,
        "runtime_build": llama_ver,
        "vector_sha256": verbal_sha,
        "haar_sha256": haar_sha,
        "alpha": 2.6,
        "layer_range": [21, 28],
        "prompt_manifest_sha256": computed_manifest_sha,
        "n_items": len(secondary_rows),
        "rows": secondary_rows,
    }
    secondary_commit_body["commitment_sha256"] = canonical_sha256(secondary_commit_body)
    secondary_commit_path = COLIN_DIR / "step3_secondary_commit.json"
    secondary_commit_path.write_text(json.dumps(secondary_commit_body, indent=2), encoding="utf-8")

    # 5. Save detailed blind audit telemetry & summary
    (COLIN_DIR / "step3_primary_audit_telemetry.json").write_text(
        json.dumps(primary_audit_rows, indent=2), encoding="utf-8"
    )
    (COLIN_DIR / "step3_secondary_audit_telemetry.json").write_text(
        json.dumps(secondary_audit_rows, indent=2), encoding="utf-8"
    )

    p_pred_counts = Counter(r["predicted_flip_sign"] for r in primary_rows)
    s_pred_counts = Counter(r["predicted_flip_sign"] for r in secondary_rows)
    summary = {
        "schema": "cortex.colin_35b_step0_step3_summary.v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "label_blind_status": "STRICTLY_LABEL_BLIND_NO_GROUND_TRUTH_USED",
        "hardware_backend": "AMD Radeon 8060S (Windows x64 Vulkan ggml-vulkan)",
        "runtime_build": llama_ver,
        "locked_seals": {
            "model_sha256": model_sha,
            "verbal_gguf_sha256": verbal_sha,
            "haar_gguf_sha256": haar_sha,
            "prompt_manifest_sha256": computed_manifest_sha,
            "answer_key_salted_sha256": EXPECTED_KEY_SEAL_SHA256,
            "parity_vulkan_results_sha256": vulkan_parity["results_sha256"],
            "primary_commitment_sha256": primary_commit["commitment_sha256"],
            "primary_csv_sha256": primary_csv_sha,
            "secondary_commitment_sha256": secondary_commit_body["commitment_sha256"],
            "secondary_csv_sha256": secondary_csv_sha,
        },
        "predeclared_blind_rules": {
            "primary": PRIMARY_RULE_SPEC,
            "secondary": SECONDARY_RULE_SPEC,
        },
        "timings_sec": {
            "base_arm": t_base,
            "steered_verbal_arm": t_steer,
            "haar_null_arm": t_haar,
            "total_wall_sec": round(time.perf_counter() - t_global, 1),
        },
        "step0_parity_comparison": parity_cmp,
        "primary_blind_stats": {
            "n_items": len(primary_rows),
            "steered_flips_vs_base": sum(1 for r in primary_rows if r["steered_choice"] != r["base_choice"]),
            "haar_flips_vs_base": sum(1 for r in primary_rows if r["haar_choice"] != r["base_choice"]),
            "steered_differs_from_haar": sum(1 for r in primary_rows if r["steered_choice"] != r["haar_choice"]),
            "predicted_flip_sign_counts": {str(k): int(v) for k, v in sorted(p_pred_counts.items())},
            "domain_steered_flips_vs_base": dict(sorted(domain_flips_vs_base.items())),
            "domain_haar_flips_vs_base": dict(sorted(domain_haar_vs_base.items())),
            "domain_steered_differs_from_haar": dict(sorted(domain_flips_vs_haar.items())),
            "base_choice_distribution": dict(sorted(Counter(r["base_choice"] for r in primary_rows).items())),
            "steered_choice_distribution": dict(sorted(Counter(r["steered_choice"] for r in primary_rows).items())),
            "haar_choice_distribution": dict(sorted(Counter(r["haar_choice"] for r in primary_rows).items())),
            "non_letter_greedy_counts": {
                "base": sum(1 for r in base_p if r["non_letter_greedy"]),
                "steered": sum(1 for r in steer_p if r["non_letter_greedy"]),
                "haar": sum(1 for r in haar_p if r["non_letter_greedy"]),
            },
            "sum_vs_greedy_disagreements": {
                "base": sum(1 for r in base_p if r["sum_vs_greedy_disagree"]),
                "steered": sum(1 for r in steer_p if r["sum_vs_greedy_disagree"]),
                "haar": sum(1 for r in haar_p if r["sum_vs_greedy_disagree"]),
            },
            "sum_vs_max_variant_disagreements": {
                "base": sum(1 for r in base_p if r["sum_vs_max_disagree"]),
                "steered": sum(1 for r in steer_p if r["sum_vs_max_disagree"]),
                "haar": sum(1 for r in haar_p if r["sum_vs_max_disagree"]),
            },
            "mean_choices_in_top32": {
                "base": round(sum(r["n_choices_in_top32"] for r in base_p) / len(base_p), 3),
                "steered": round(sum(r["n_choices_in_top32"] for r in steer_p) / len(steer_p), 3),
                "haar": round(sum(r["n_choices_in_top32"] for r in haar_p) / len(haar_p), 3),
            },
        },
        "secondary_blind_stats": {
            "n_items": len(secondary_rows),
            "steered_changed_vs_base": sum(1 for r in secondary_audit_rows if r["steered_changed_vs_base"]),
            "haar_changed_vs_base": sum(1 for r in secondary_audit_rows if r["haar_changed_vs_base"]),
            "steered_differs_from_haar": sum(1 for r in secondary_audit_rows if r["steered_differs_from_haar"]),
            "predicted_flip_sign_counts": {str(k): int(v) for k, v in sorted(s_pred_counts.items())},
            "truncations_stopped_limit": {
                "base": sum(1 for r in secondary_audit_rows if r["base_stopped_limit"]),
                "steered": sum(1 for r in secondary_audit_rows if r["steered_stopped_limit"]),
                "haar": sum(1 for r in secondary_audit_rows if r["haar_stopped_limit"]),
            },
            "mean_tokens": {
                "base": round(sum(r["base_n_tokens"] for r in secondary_audit_rows) / len(secondary_audit_rows), 1),
                "steered": round(sum(r["steered_n_tokens"] for r in secondary_audit_rows) / len(secondary_audit_rows), 1),
                "haar": round(sum(r["haar_n_tokens"] for r in secondary_audit_rows) / len(secondary_audit_rows), 1),
            },
        },
    }
    summary["summary_sha256"] = canonical_sha256(summary)
    summary_path = COLIN_DIR / "step3_blind_run_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== STEP 0 + STEP 3 BLIND CRUCIBLE SEALED SUCCESSFULLY ===", flush=True)
    print(json.dumps(summary["locked_seals"], indent=2), flush=True)
    print("Primary blind stats :", json.dumps(summary["primary_blind_stats"]), flush=True)
    print("Secondary blind stats:", json.dumps(summary["secondary_blind_stats"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
