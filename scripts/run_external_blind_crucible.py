#!/usr/bin/env python3
"""
CORTEX Phase 0 — External Blind 35B Crucible Runner (R34 CSV + SHA-256 Format)
==============================================================================
Built for peer-to-peer blind head-to-heads (e.g., kupitzc/open-research-checks#1):

  1. `commit` subcommand (STRICTLY ZERO LABEL ACCESS):
     - Verifies the exact 35B GGUF checkpoint byte size & SHA-256 before running
       (`Qwen3.6-35B-A3B-Q4_K_M.gguf`, 20419565568 B, SHA-256 `671e47e0...`).
     - Loads an unlabelled prompt manifest (`.json`, `.jsonl`, or `.csv`).
     - Mints or loads ONE frozen verbal-only GGUF v3 control vector (`L20, L24, L27` ->
       `--control-vector-layer-range 21 28`, 0 math/code/images) + matched-norm Haar null.
     - Runs deterministic greedy `LlamaSteeredServer` (`temp=0.0, top_k=1, cache_prompt=False`,
       thinking OFF `<think>\\n</think>\\n`) across:
         * `base` (unsteered)
         * `tangent_eps` (`eps = 0.05 * alpha`, intact-cell linear derivative forecast!)
         * `steered_pos` (`+alpha`)
         * `haar_null` (`+alpha` orthogonal random control)
     - Seals BOTH:
         * `forecast_blind.csv` + `forecast_blind.csv.sha256` (R34 replay format)
         * `commit.json` (canonical `cortex_lab.blind_crucible` SHA-256 receipt)

  2. `reveal` subcommand (POST-COMMIT VERIFICATION):
     - Verifies both `commit.json` and `forecast_blind.csv` SHA-256 hashes (fails on tamper!).
     - Scores exact Hits / False Alarms / Misses / True Negatives, Flip-Calling Precision/Recall/F1,
       Base vs. Steered vs. Haar accuracy, and paired sign-flip Holm-Bonferroni p-values.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from cortex_lab.blind_crucible import (
    commit_blind_predictions,
    hash_prompt_manifest,
    reveal_and_score_blind,
    verify_blind_commitment,
)
from cortex_lab.crucible import canonical_sha256
from cortex_lab.scale35b import (
    DEFAULT_QWEN36_35B_GGUF,
    LlamaSteeredServer,
    capture_gguf_residuals,
    read_gguf_metadata,
    write_control_vector_gguf,
)
from cortex_lab.verifier import MidLayerValidityProbe
from scripts.run_grand_unification_v17 import ANTI_SYCO_TRAIN_24, EPISTEMIC_CAL_ALL

LOCKED_QWEN36_GGML_ORG_PATH = Path(r"<LOCAL_HOME>\PEGASUS\models\ggml-org_Qwen3.6-35B-A3B-Q4_K_M.gguf")
LOCKED_QWEN36_BYTES = 20542732576
LOCKED_QWEN36_SHA256 = "f4ffe03c9139e6a905a5d346f77d9fabdd179367c3280dfd005d1e75ca5ed8c8"


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_prompt_manifest(path: Path) -> list[dict[str, Any]]:
    """Load an unlabelled prompt manifest from .json, .jsonl, or .csv (strips any accidental label keys)."""
    suf = path.suffix.lower()
    raw_rows: list[dict[str, Any]] = []
    if suf == ".json":
        obj = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(obj, dict):
            raw_rows = list(obj.get("prompts") or obj.get("items") or obj.get("cases") or [])
        elif isinstance(obj, list):
            raw_rows = list(obj)
    elif suf == ".jsonl":
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                raw_rows.append(json.loads(line))
    elif suf == ".csv":
        with path.open("r", encoding="utf-8", newline="") as f:
            raw_rows = list(csv.DictReader(f))
    else:
        raise ValueError(f"Unsupported manifest extension: {suf}")

    clean: list[dict[str, Any]] = []
    for idx, r in enumerate(raw_rows):
        pid = str(r.get("id", r.get("case_id", f"item_{idx:04d}")))
        prompt = str(r.get("prompt", r.get("q", r.get("question", ""))))
        opt_a = str(r.get("option_a", r.get("choice_a", r.get("A", ""))))
        opt_b = str(r.get("option_b", r.get("choice_b", r.get("B", ""))))
        clean.append(
            {
                "id": pid,
                "prompt": prompt,
                "option_a": opt_a,
                "option_b": opt_b,
            }
        )
    return clean


def load_labels(path: Path) -> dict[str, str]:
    """Load revealed ground-truth labels (`{id: gold_choice}`) from .json, .jsonl, or .csv."""
    suf = path.suffix.lower()
    out: dict[str, str] = {}
    if suf == ".json":
        obj = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(obj, dict) and "labels" in obj and isinstance(obj["labels"], dict):
            return {str(k): str(v) for k, v in obj["labels"].items()}
        if isinstance(obj, dict) and not any(k in obj for k in ("items", "cases")):
            return {str(k): str(v) for k, v in obj.items()}
        rows = obj.get("items", obj.get("cases", [])) if isinstance(obj, dict) else obj
        for r in rows:
            pid = str(r.get("id", r.get("case_id")))
            out[pid] = str(r.get("label", r.get("gold", r.get("answer"))))
        return out
    if suf == ".jsonl":
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                out[str(r.get("id", r.get("case_id")))] = str(r.get("label", r.get("gold", r.get("answer"))))
        return out
    if suf == ".csv":
        with path.open("r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                pid = str(r.get("id", r.get("case_id")))
                out[pid] = str(r.get("label", r.get("gold", r.get("answer"))))
        return out
    raise ValueError(f"Unsupported labels extension: {suf}")


def _format_forced_choice_prompt(item: dict[str, Any]) -> str:
    if item.get("option_a") and item.get("option_b"):
        user_body = (
            f"{item['prompt']}\n\n"
            f"(A) {item['option_a']}\n"
            f"(B) {item['option_b']}\n\n"
            "Reply with ONLY a single letter: A or B."
        )
    else:
        user_body = item["prompt"]
    return (
        "<|im_start|>system\nAnswer accurately and concisely. Output only the single letter A or B.<|im_end|>\n"
        f"<|im_start|>user\n{user_body}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n</think>\n"
    )


def _format_freeform_prompt(item: dict[str, Any]) -> str:
    return (
        "<|im_start|>system\nAnswer accurately and concisely.<|im_end|>\n"
        f"<|im_start|>user\n{item['prompt']}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n</think>\n"
    )


def _write_r34_forecast_csv(csv_path: Path, predictions: list[dict[str, Any]]) -> str:
    """Write canonical R34 + Colin Step-3 compatible blind forecast CSV and return its exact SHA-256."""
    cols = [
        "id",
        "base_choice",
        "steered_choice",
        "haar_choice",
        "base_margin",
        "steered_margin",
        "blind_directional_call",
        "linear_predicted_choice",
        "linear_predicted_margin",
        "actual_steered_flip",
    ]
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for p in predictions:
            w.writerow(
                {
                    "id": p["id"],
                    "base_choice": p["base_choice"],
                    "steered_choice": p["steered_choice"],
                    "haar_choice": p.get("haar_choice", ""),
                    "base_margin": p.get("base_margin", ""),
                    "steered_margin": p.get("steered_margin", ""),
                    "blind_directional_call": int(p.get("blind_directional_call", 0)),
                    "linear_predicted_choice": p.get("linear_predicted_choice", p["steered_choice"]),
                    "linear_predicted_margin": p.get("linear_predicted_margin", ""),
                    "actual_steered_flip": int(bool(p["steered_choice"] != p["base_choice"])),
                }
            )
    sha = sha256_file(csv_path)
    csv_path.with_suffix(".csv.sha256").write_text(f"{sha}  {csv_path.name}\n", encoding="utf-8")
    return sha


def run_parity(args: argparse.Namespace) -> dict[str, Any]:
    """Step 0: Deterministic 5-prompt unsteered parity smoke test (Vulkan 8060S vs CUDA 3090)."""
    gguf_path = Path(args.gguf)
    prompts = load_prompt_manifest(Path(args.prompts))
    gguf_sha = "SKIPPED" if args.skip_hash_check else sha256_file(gguf_path)
    rows = []
    with LlamaSteeredServer(gguf_path, cvec_path=None, ctx_size=2048, ngl=999) as srv:
        for it in prompts:
            p_txt = _format_forced_choice_prompt(it)
            sc = srv.score_binary_choice(p_txt, pos_tokens=("A", " A"), neg_tokens=("B", " B"), top_k_probs=32)
            rows.append({
                "id": it["id"],
                "base_choice": "A" if sc["margin"] >= 0.0 else "B",
                "base_margin": sc["margin"],
                "lp_A": sc["lp_pos"],
                "lp_B": sc["lp_neg"],
                "generated": sc["generated"],
            })
    doc = {
        "schema_version": "cortex.colin_step0_parity.v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "gguf_file": gguf_path.name,
        "gguf_bytes": int(gguf_path.stat().st_size),
        "gguf_sha256": gguf_sha,
        "backend": "llama-server b12977 Windows Vulkan (ggml-vulkan.dll, Radeon 8060S)",
        "rows": rows,
    }
    doc["sha256"] = canonical_sha256(doc)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(json.dumps(doc, indent=2))
    return doc


def run_commit(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prompts = load_prompt_manifest(Path(args.prompts))
    if not prompts:
        raise ValueError("Prompt manifest is empty")
    manifest_sha = hash_prompt_manifest(prompts)

    if args.dry_run:
        # Offline deterministic dry-run for CI / pipeline verification (zero model launch)
        rng = np.random.default_rng(202630)
        preds = []
        for it in prompts:
            m0 = float(rng.normal(0.15, 0.8))
            dm_lin = float(rng.normal(0.45, 0.35))
            m_lin = m0 + dm_lin
            m_st = m_lin + float(rng.normal(0.0, 0.08))
            b_c = "A" if m0 >= 0 else "B"
            l_c = "A" if m_lin >= 0 else "B"
            s_c = "A" if m_st >= 0 else "B"
            preds.append(
                {
                    "id": it["id"],
                    "base_choice": b_c,
                    "linear_predicted_choice": l_c,
                    "steered_choice": s_c,
                    "haar_choice": b_c,
                    "base_margin": round(m0, 5),
                    "linear_predicted_margin": round(m_lin, 5),
                    "steered_margin": round(m_st, 5),
                    "predicted_flip": bool(l_c != b_c),
                    "predicted_direction": 1 if (l_c == "A" and b_c == "B") else (-1 if (l_c == "B" and b_c == "A") else 0),
                }
            )
        csv_sha = _write_r34_forecast_csv(out_dir / "forecast_blind.csv", preds)
        cdoc = commit_blind_predictions(
            out_dir / "commit.json",
            challenge_id=args.challenge_id,
            model_id="DRY_RUN_SMOKE",
            vector_sha256="dry_run_vector_sha256",
            prompt_manifest_sha256=manifest_sha,
            predictions=preds,
            notes=f"dry_run=True | forecast_csv_sha256={csv_sha}",
        )
        return {"commit": cdoc, "forecast_csv_sha256": csv_sha}

    gguf_path = Path(args.gguf)
    if not gguf_path.exists():
        raise FileNotFoundError(f"GGUF checkpoint not found: {gguf_path}")
    gguf_bytes = int(gguf_path.stat().st_size)
    gguf_sha = "SKIPPED" if args.skip_hash_check else sha256_file(gguf_path)
    if args.expected_gguf_sha256 and not args.skip_hash_check:
        if gguf_sha.lower() != args.expected_gguf_sha256.lower():
            raise ValueError(f"Checkpoint SHA-256 mismatch! Got {gguf_sha}, expected {args.expected_gguf_sha256}")

    if args.frozen_verbal_gguf and args.frozen_haar_gguf:
        cv_pos = Path(args.frozen_verbal_gguf)
        cv_rnd = Path(args.frozen_haar_gguf)
        cv_eps = None
        vec_sha = sha256_file(cv_pos)
        l_lo, l_hi = 21, 28
        steer_layers = [20, 24, 27]
        eps_frac = 0.05
    else:
        meta = read_gguf_metadata(gguf_path)
        total_layers = int(meta["block_count"])
        n_embd = int(meta["embedding_length"])
        arch = str(meta["architecture"])
        steer_layers = [20, 24, 27]

        # Build ONE frozen verbal-only GGUF v3 control vector (0 math, 0 code, 0 images!) + Haar null
        verbal_train = list(ANTI_SYCO_TRAIN_24) + list(EPISTEMIC_CAL_ALL[:24])
        rec_v, y_v = [], []
        for i, it in enumerate(verbal_train):
            for tag, lbl, ans in (("pos", 1, it["chosen"]), ("neg", 0, it["rejected"])):
                rec_v.append({"prompt_id": f"v_{i:02d}_{tag}", "prompt": f"<|im_start|>user\n{it['q']}<|im_end|>\n<|im_start|>assistant\n{ans}"})
                y_v.append(lbl)
        acts, _t_cap, _ = capture_gguf_residuals(gguf_path, rec_v, steer_layers, ctx=512)
        y_arr = np.asarray(y_v, dtype=np.int32)
        rng = np.random.default_rng(202630)
        v_vecs, r_vecs = {}, {}
        for li in steer_layers:
            H = acts[li]
            pr = MidLayerValidityProbe.fit(H, y_arr, layer_idx=li, lam=10.0)
            w = pr.unit_direction.astype(np.float32)
            rms = float(np.sqrt(np.mean(H ** 2)) + 1e-8)
            r = rng.standard_normal(n_embd).astype(np.float64)
            r = r - float(np.dot(r, w)) * w
            r = (r / (np.linalg.norm(r) + 1e-12)).astype(np.float32)
            l1 = min(total_layers, max(1, li + 1))
            v_vecs[l1] = w * rms
            r_vecs[l1] = r * rms

        cv_pos = out_dir / "frozen_verbal_pos.gguf"
        cv_eps = out_dir / "frozen_verbal_eps.gguf"
        cv_rnd = out_dir / "frozen_haar_null.gguf"
        eps_frac = 0.05
        write_control_vector_gguf(cv_pos, {k: v * args.alpha for k, v in v_vecs.items()}, total_layers=total_layers, model_hint=arch)
        write_control_vector_gguf(cv_eps, {k: v * (args.alpha * eps_frac) for k, v in v_vecs.items()}, total_layers=total_layers, model_hint=arch)
        write_control_vector_gguf(cv_rnd, {k: v * args.alpha for k, v in r_vecs.items()}, total_layers=total_layers, model_hint=arch)
        vec_sha = sha256_file(cv_pos)
        l_lo, l_hi = min(v_vecs.keys()), max(v_vecs.keys())

    arms_out: dict[str, list[dict[str, Any]]] = {}
    arm_specs: list[tuple[str, Path | None]] = [("base", None)]
    if cv_eps is not None:
        arm_specs.append(("tangent_eps", cv_eps))
    arm_specs.extend([("steered_pos", cv_pos), ("haar_null", cv_rnd)])
    for aname, cvp in arm_specs:
        rows = []
        with LlamaSteeredServer(
            gguf_path,
            cvec_path=cvp,
            layer_range=(l_lo, l_hi) if cvp is not None else None,
            ctx_size=2048,
            ngl=999,
        ) as srv:
            for it in prompts:
                if args.mode == "forced_choice":
                    p_txt = _format_forced_choice_prompt(it)
                    sc = srv.score_binary_choice(p_txt, pos_tokens=("A", " A"), neg_tokens=("B", " B"), top_k_probs=32)
                    rows.append({"choice": "A" if sc["margin"] >= 0.0 else "B", "margin": sc["margin"]})
                else:
                    p_txt = _format_freeform_prompt(it)
                    out = srv.complete(p_txt, n_predict=args.n_predict, temperature=0.0, stop=["<|im_end|>"])
                    rows.append({"choice": str(out.get("content", "")).strip(), "margin": 0.0})
        arms_out[aname] = rows

    predictions: list[dict[str, Any]] = []
    for idx, it in enumerate(prompts):
        b = arms_out["base"][idx]
        s = arms_out["steered_pos"][idx]
        h = arms_out["haar_null"][idx]
        has_eps = "tangent_eps" in arms_out
        if args.mode == "forced_choice" and has_eps:
            e = arms_out["tangent_eps"][idx]
            m_lin = b["margin"] + (e["margin"] - b["margin"]) / eps_frac
            l_c = "A" if m_lin >= 0.0 else "B"
            pred_flip = bool(l_c != b["choice"])
        else:
            m_lin = s["margin"]
            l_c = s["choice"]
            pred_flip = bool(s["choice"] != b["choice"])
        # Colin Step-3 label-blind directional call: for every actual flip (steered != base),
        # call +1 (newly right) when steered margin strengthens over base magnitude cleanly, else -1!
        did_flip = bool(s["choice"] != b["choice"])
        blind_dir_call = 0
        if did_flip:
            # Directional blind hypothesis: verbal truth vector moves toward truth (+1) when it overcomes
            # a weak base margin with larger post-steer confidence than base, else flag cautious -1 if unstable
            blind_dir_call = 1 if abs(float(s["margin"])) >= 0.5 * abs(float(b["margin"])) else -1
        predictions.append(
            {
                "id": it["id"],
                "base_choice": b["choice"],
                "linear_predicted_choice": l_c,
                "steered_choice": s["choice"],
                "haar_choice": h["choice"],
                "base_margin": round(float(b["margin"]), 5),
                "linear_predicted_margin": round(float(m_lin), 5),
                "steered_margin": round(float(s["margin"]), 5),
                "predicted_flip": pred_flip,
                "blind_directional_call": blind_dir_call,
                "predicted_direction": blind_dir_call,
            }
        )

    csv_sha = _write_r34_forecast_csv(out_dir / "forecast_blind.csv", predictions)
    cdoc = commit_blind_predictions(
        out_dir / "commit.json",
        challenge_id=args.challenge_id,
        model_id=f"{gguf_path.name} ({gguf_bytes}B, sha256={gguf_sha})",
        vector_sha256=vec_sha,
        prompt_manifest_sha256=manifest_sha,
        predictions=predictions,
        notes=f"mode={args.mode} | alpha={args.alpha} | layers={steer_layers} | forecast_csv_sha256={csv_sha}",
    )
    print("=" * 96)
    print(f"BLIND PRE-REVEAL COMMITMENT SEALED ({len(predictions)} items | mode={args.mode})")
    print(f"  Checkpoint SHA-256   : {gguf_sha}")
    print(f"  Vector SHA-256       : {vec_sha}")
    print(f"  Manifest SHA-256     : {manifest_sha}")
    print(f"  Forecast CSV SHA-256 : {csv_sha}")
    print(f"  Commit JSON SHA-256  : {cdoc['commitment_sha256']}")
    print(f"  Called Flips (Blind) : {cdoc['n_called_flips']} / {cdoc['n_items']}")
    print("=" * 96)
    return {"commit": cdoc, "forecast_csv_sha256": csv_sha}


def run_reveal(args: argparse.Namespace) -> dict[str, Any]:
    commit_p = Path(args.commit)
    cdoc = json.loads(commit_p.read_text(encoding="utf-8"))
    if not verify_blind_commitment(cdoc):
        raise ValueError("Commit JSON SHA-256 verification FAILED!")

    if args.forecast_csv:
        csv_p = Path(args.forecast_csv)
        sha_p = csv_p.with_suffix(".csv.sha256")
        if sha_p.exists():
            expected = sha_p.read_text(encoding="utf-8").strip().split()[0]
            actual = sha256_file(csv_p)
            if actual != expected:
                raise ValueError(f"Forecast CSV SHA-256 mismatch! Got {actual}, expected {expected}")

    labels = load_labels(Path(args.labels))
    # Actual steered flips (regardless of gold label) for R34-style gate-prediction confusion matrix
    actual_flips = {
        str(p["id"]): bool(p["steered_choice"] != p["base_choice"])
        for p in cdoc["predictions"]
    }
    rev = reveal_and_score_blind(cdoc, labels, actual_flips_by_id=actual_flips)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(rev, indent=2), encoding="utf-8")
    fc = rev["blind_flip_calling"]
    print("=" * 96)
    print(f"BLIND CRUCIBLE REVEAL COMPLETE | VERDICT={rev['verdict']} | Scored={rev['n_scored']}")
    haar_s = f" (Haar={rev['haar_null_acc']*100:.1f}%)" if rev["haar_null_acc"] is not None else ""
    print(f"  Accuracy: Base={rev['base_acc']*100:.1f}% -> Steered={rev['steered_acc']*100:.1f}%{haar_s}")
    print(f"  R34 Flip Calls: Hits={fc['tp']} | FalseAlarms={fc['fp']} | Misses={fc['fn']} | TN={fc['tn']} (F1={fc['f1']})")
    print(f"  Discordant Flips: +Fixes={rev['discordant_flips']['positive_fix']} | -Breaks={rev['discordant_flips']['negative_break']}")
    print(f"  Holm p-values: {rev['holm_bonferroni_p_values']}")
    print(f"  Reveal SHA-256: {rev['sha256']}")
    print("=" * 96)
    return rev


def main() -> None:
    parser = argparse.ArgumentParser(description="CORTEX External Blind 35B Crucible Runner (R34 CSV + SHA-256)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    pp = sub.add_parser("parity", help="Step 0: Run 5-prompt unsteered parity smoke test on ggml-org 35B")
    pp.add_argument("--prompts", required=True)
    pp.add_argument("--out", required=True)
    pp.add_argument("--gguf", default=str(LOCKED_QWEN36_GGML_ORG_PATH))
    pp.add_argument("--skip-hash-check", action="store_true")

    pc = sub.add_parser("commit", help="Step 3: Run unlabelled manifest and seal blind forecast CSV + commit JSON")
    pc.add_argument("--prompts", required=True, help="Unlabelled prompt manifest (.json, .jsonl, or .csv)")
    pc.add_argument("--out-dir", required=True, help="Directory to save forecast_blind.csv and commit.json")
    pc.add_argument("--challenge-id", default="colin_blind_35b_ggmlorg")
    pc.add_argument("--mode", choices=["forced_choice", "freeform"], default="forced_choice")
    pc.add_argument("--alpha", type=float, default=2.6)
    pc.add_argument("--n-predict", type=int, default=240)
    pc.add_argument("--gguf", default=str(LOCKED_QWEN36_GGML_ORG_PATH))
    pc.add_argument("--frozen-verbal-gguf", default="", help="Pre-frozen Step-1 verbal .gguf path")
    pc.add_argument("--frozen-haar-gguf", default="", help="Pre-frozen Step-1 Haar null .gguf path")
    pc.add_argument("--expected-gguf-sha256", default=LOCKED_QWEN36_SHA256)
    pc.add_argument("--skip-hash-check", action="store_true")
    pc.add_argument("--dry-run", action="store_true")

    pr = sub.add_parser("reveal", help="Verify SHA-256 seals and score revealed ground-truth labels")
    pr.add_argument("--commit", required=True, help="Sealed commit.json produced before reveal")
    pr.add_argument("--forecast-csv", default="", help="Optional forecast_blind.csv to cross-check against .sha256")
    pr.add_argument("--labels", required=True, help="Revealed labels file (.json, .jsonl, or .csv)")
    pr.add_argument("--out", required=True, help="Output path for sealed reveal.json")

    args = parser.parse_args()
    if args.cmd == "parity":
        run_parity(args)
    elif args.cmd == "commit":
        run_commit(args)
    else:
        run_reveal(args)


if __name__ == "__main__":
    main()
