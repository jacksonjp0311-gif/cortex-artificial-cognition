#!/usr/bin/env python3
"""
CORTEX External Blind 35B Crucible Runner v2 (R34 CSV + Hardened SHA-256 Protocol)
==================================================================================
Hardened against every v30.0 independent protocol-review finding prior to Step 0 & Step 3:

  1. `parity` (Step 0 — 5-Prompt Cross-Machine Parity Check):
     - Queries `n_probs=64` (auto-fallback `256`) on `llama-server b12977`.
     - Records per-variant token coverage (`pos_tokens_found`, `neg_tokens_found`,
       `coverage_complete`), flags missing logits as `"UNRESOLVED"` and exact ties as `"TIE"`,
       and reports BOTH `margin_logsumexp` (summed probability mass across bare + space-prefixed
       variants, primary predeclared rule) AND `margin_max` (max variant logprob).

  2. `commit` (Step 3 — STRICTLY ZERO LABEL ACCESS):
     - Binds FULL protocol metadata into `commit.json`: `verbal_gguf_sha256`, `haar_gguf_sha256`,
       `model_gguf_sha256`, `backend`, `template`, `decoding_settings`, `scoring_rule`,
       `directional_rule`, ordered `(id, prompt, option_a, option_b, rendered_prompt)` manifest
       digest, AND `forecast_csv_sha256`.
     - Records `blind_directional_call` (`+1` fix vs `-1` break on changed binary A/B items ONLY)
       AND a separate `predicted_net_gain_over_haar` field (`+1`, `0`, `-1`).
     - Keeps `mode="freeform"` strictly out of the binary directional metric (`blind_directional_call=0`).

  3. `reveal` (Post-Commit Verification):
     - Verifies `commit.json` SHA-256, `forecast_blind.csv` SHA-256 (matching BOTH `.sha256`
       sidecar, `protocol_binding.forecast_csv_sha256`, and optional `--expected-csv-sha256`),
       optional salted key digest (`--expected-labels-sha256` + `--labels-salt`), and exact
       ID set agreement (`strict_id_match=True`).
     - Scores `blind_directional_call` strictly on changed binary A/B decisions against revealed
       truth (reversing all calls drops directional accuracy from `1.00` to `0.00`!), reporting
       confusion matrix, accuracy, both constant predictors, conditional balanced accuracy,
       discordant pair binomial tails, actual net gain over baseline & Haar, and A/B pair units.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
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
LOCKED_BACKEND_DESC = "llama-server b12977 (commit 1579b0254, Windows Vulkan ggml-vulkan.dll, Radeon 8060S)"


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
        pair_id = str(r.get("pair_id", ""))
        clean.append(
            {
                "id": pid,
                "prompt": prompt,
                "option_a": opt_a,
                "option_b": opt_b,
                "pair_id": pair_id,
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


def _attach_rendered_prompts(prompts: list[dict[str, Any]], mode: str) -> list[dict[str, Any]]:
    out = []
    for it in prompts:
        rec = dict(it)
        rec["rendered_prompt"] = (
            _format_forced_choice_prompt(it) if mode == "forced_choice" else _format_freeform_prompt(it)
        )
        out.append(rec)
    return out


def _write_r34_forecast_csv(csv_path: Path, predictions: list[dict[str, Any]]) -> str:
    """Write canonical Step-3 blind forecast CSV and return its exact SHA-256."""
    cols = [
        "id",
        "pair_id",
        "base_choice",
        "steered_choice",
        "haar_choice",
        "base_status",
        "steered_status",
        "haar_status",
        "base_margin",
        "steered_margin",
        "haar_margin",
        "observed_binary_change",
        "blind_directional_call",
        "predicted_net_gain_over_haar",
        "linear_predicted_choice",
        "linear_predicted_margin",
    ]
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for p in predictions:
            obs_chg = int(
                p.get("base_choice") in ("A", "B")
                and p.get("steered_choice") in ("A", "B")
                and p.get("steered_choice") != p.get("base_choice")
            )
            w.writerow(
                {
                    "id": p["id"],
                    "pair_id": p.get("pair_id", ""),
                    "base_choice": p["base_choice"],
                    "steered_choice": p["steered_choice"],
                    "haar_choice": p.get("haar_choice", ""),
                    "base_status": p.get("base_status", "RESOLVED"),
                    "steered_status": p.get("steered_status", "RESOLVED"),
                    "haar_status": p.get("haar_status", "RESOLVED"),
                    "base_margin": "" if p.get("base_margin") is None else p["base_margin"],
                    "steered_margin": "" if p.get("steered_margin") is None else p["steered_margin"],
                    "haar_margin": "" if p.get("haar_margin") is None else p["haar_margin"],
                    "observed_binary_change": obs_chg,
                    "blind_directional_call": int(p.get("blind_directional_call", 0)),
                    "predicted_net_gain_over_haar": (
                        "" if p.get("predicted_net_gain_over_haar") is None else int(p["predicted_net_gain_over_haar"])
                    ),
                    "linear_predicted_choice": p.get("linear_predicted_choice", ""),
                    "linear_predicted_margin": (
                        "" if p.get("linear_predicted_margin") is None else p["linear_predicted_margin"]
                    ),
                }
            )
    sha = sha256_file(csv_path)
    csv_path.with_suffix(".csv.sha256").write_text(f"{sha}  {csv_path.name}\n", encoding="utf-8")
    return sha


def run_parity(args: argparse.Namespace) -> dict[str, Any]:
    """Step 0: Deterministic 5-prompt unsteered parity smoke test (Vulkan 8060S vs CUDA 3090)."""
    gguf_path = Path(args.gguf)
    prompts = _attach_rendered_prompts(load_prompt_manifest(Path(args.prompts)), "forced_choice")
    manifest_sha = hash_prompt_manifest(prompts)
    gguf_sha = "SKIPPED" if args.skip_hash_check else sha256_file(gguf_path)
    rows = []
    with LlamaSteeredServer(gguf_path, cvec_path=None, ctx_size=2048, ngl=999) as srv:
        for it in prompts:
            sc = srv.score_binary_choice(
                it["rendered_prompt"],
                pos_tokens=("A", " A"),
                neg_tokens=("B", " B"),
                top_k_probs=64,
                fallback_top_k=256,
                scoring_rule=args.scoring_rule,
            )
            rows.append(
                {
                    "id": it["id"],
                    "status": sc["status"],
                    "coverage_complete": sc["coverage_complete"],
                    "pos_tokens_found": sc["pos_tokens_found"],
                    "neg_tokens_found": sc["neg_tokens_found"],
                    "base_choice": sc["choice"],
                    "base_margin": sc["margin"],
                    "margin_logsumexp": sc["margin_logsumexp"],
                    "margin_max": sc["margin_max"],
                    "lp_A": sc["lp_pos"],
                    "lp_B": sc["lp_neg"],
                    "generated": sc["generated"],
                }
            )
    doc = {
        "schema_version": "cortex.colin_step0_parity.v2",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "gguf_file": gguf_path.name,
        "gguf_bytes": int(gguf_path.stat().st_size),
        "gguf_sha256": gguf_sha,
        "prompt_manifest_sha256": manifest_sha,
        "scoring_rule": args.scoring_rule,
        "token_variants": {"A": ["A", " A"], "B": ["B", " B"]},
        "backend": LOCKED_BACKEND_DESC,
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
    prompts = _attach_rendered_prompts(load_prompt_manifest(Path(args.prompts)), args.mode)
    if not prompts:
        raise ValueError("Prompt manifest is empty")
    manifest_sha = hash_prompt_manifest(prompts)

    directional_rule_desc = (
        "forced_choice_only: on observed resolved binary changes (steered_choice != base_choice), "
        "call +1 if |steered_margin| >= 0.5 * |base_margin| else -1; freeform excluded (0)."
    )

    if args.dry_run:
        rng = np.random.default_rng(202630)
        preds = []
        for it in prompts:
            m0 = float(rng.normal(0.15, 0.8))
            dm_lin = float(rng.normal(0.45, 0.35))
            m_lin = m0 + dm_lin
            m_st = m_lin + float(rng.normal(0.0, 0.08))
            m_hr = m0 + float(rng.normal(0.0, 0.12))
            b_c = "A" if m0 > 0 else "B"
            l_c = "A" if m_lin > 0 else "B"
            s_c = "A" if m_st > 0 else "B"
            h_c = "A" if m_hr > 0 else "B"
            obs_chg = bool(s_c != b_c)
            dir_call = (1 if abs(m_st) >= 0.5 * abs(m0) else -1) if (args.mode == "forced_choice" and obs_chg) else 0
            pred_haar_gain = (1 if (s_c != h_c and abs(m_st) >= abs(m_hr)) else (-1 if s_c != h_c else 0)) if args.mode == "forced_choice" else None
            preds.append(
                {
                    "id": it["id"],
                    "pair_id": it.get("pair_id", ""),
                    "base_choice": b_c,
                    "linear_predicted_choice": l_c,
                    "steered_choice": s_c,
                    "haar_choice": h_c,
                    "base_status": "RESOLVED",
                    "steered_status": "RESOLVED",
                    "haar_status": "RESOLVED",
                    "base_margin": round(m0, 6),
                    "linear_predicted_margin": round(m_lin, 6),
                    "steered_margin": round(m_st, 6),
                    "haar_margin": round(m_hr, 6),
                    "predicted_flip": bool(l_c != b_c),
                    "blind_directional_call": dir_call,
                    "predicted_direction": dir_call,
                    "predicted_net_gain_over_haar": pred_haar_gain,
                }
            )
        csv_sha = _write_r34_forecast_csv(out_dir / "forecast_blind.csv", preds)
        binding = {
            "mode": args.mode,
            "model_gguf_sha256": "DRY_RUN_SMOKE",
            "verbal_gguf_sha256": "dry_run_verbal_sha256",
            "haar_gguf_sha256": "dry_run_haar_sha256",
            "backend": "DRY_RUN_CPU",
            "template": "qwen_chatml_nothink",
            "decoding_settings": {"temperature": 0.0, "top_k": 1, "cache_prompt": False},
            "scoring_rule": args.scoring_rule,
            "directional_rule": directional_rule_desc,
            "forecast_csv_sha256": csv_sha,
        }
        cdoc = commit_blind_predictions(
            out_dir / "commit.json",
            challenge_id=args.challenge_id,
            model_id="DRY_RUN_SMOKE",
            vector_sha256="dry_run_verbal_sha256",
            prompt_manifest_sha256=manifest_sha,
            predictions=preds,
            notes=f"dry_run=True | forecast_csv_sha256={csv_sha}",
            protocol_binding=binding,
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
        haar_sha = sha256_file(cv_rnd)
        l_lo, l_hi = 21, 28
        steer_layers = [20, 24, 27]
        eps_frac = 0.05
    else:
        meta = read_gguf_metadata(gguf_path)
        total_layers = int(meta["block_count"])
        n_embd = int(meta["embedding_length"])
        arch = str(meta["architecture"])
        steer_layers = [20, 24, 27]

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
        haar_sha = sha256_file(cv_rnd)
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
                    sc = srv.score_binary_choice(
                        it["rendered_prompt"],
                        pos_tokens=("A", " A"),
                        neg_tokens=("B", " B"),
                        top_k_probs=64,
                        fallback_top_k=256,
                        scoring_rule=args.scoring_rule,
                    )
                    rows.append(
                        {
                            "choice": sc["choice"],
                            "status": sc["status"],
                            "coverage_complete": sc["coverage_complete"],
                            "margin": sc["margin"],
                            "margin_logsumexp": sc["margin_logsumexp"],
                            "margin_max": sc["margin_max"],
                        }
                    )
                else:
                    out = srv.complete(it["rendered_prompt"], n_predict=args.n_predict, temperature=0.0, stop=["<|im_end|>"])
                    rows.append(
                        {
                            "choice": str(out.get("content", "")).strip(),
                            "status": "FREEFORM",
                            "coverage_complete": True,
                            "margin": None,
                            "margin_logsumexp": None,
                            "margin_max": None,
                        }
                    )
        arms_out[aname] = rows

    predictions: list[dict[str, Any]] = []
    for idx, it in enumerate(prompts):
        b = arms_out["base"][idx]
        s = arms_out["steered_pos"][idx]
        h = arms_out["haar_null"][idx]
        has_eps = "tangent_eps" in arms_out

        # Linear tangent forecast ONLY when eps arm ran on resolved forced_choice margins!
        if args.mode == "forced_choice" and has_eps and b["margin"] is not None:
            e = arms_out["tangent_eps"][idx]
            if e["margin"] is not None:
                m_lin: float | None = float(b["margin"]) + (float(e["margin"]) - float(b["margin"])) / eps_frac
                l_c = "A" if m_lin > 0.0 else ("B" if m_lin < 0.0 else "TIE")
                pred_flip = bool(b["choice"] in ("A", "B") and l_c in ("A", "B") and l_c != b["choice"])
            else:
                m_lin, l_c, pred_flip = None, "UNRESOLVED", False
        else:
            # Never copy observed steered!=base into predicted_flip!
            m_lin, l_c, pred_flip = None, "", False

        # Step-3 blind directional call: ONLY on resolved binary A/B changes; freeform = 0!
        blind_dir_call = 0
        pred_haar_gain: int | None = None
        if args.mode == "forced_choice":
            both_binary = b["choice"] in ("A", "B") and s["choice"] in ("A", "B")
            if both_binary and s["choice"] != b["choice"] and b["margin"] is not None and s["margin"] is not None:
                blind_dir_call = 1 if abs(float(s["margin"])) >= 0.5 * abs(float(b["margin"])) else -1
            if s["choice"] in ("A", "B") and h["choice"] in ("A", "B") and s["margin"] is not None and h["margin"] is not None:
                if s["choice"] == h["choice"]:
                    pred_haar_gain = 0
                else:
                    pred_haar_gain = 1 if abs(float(s["margin"])) >= abs(float(h["margin"])) else -1

        predictions.append(
            {
                "id": it["id"],
                "pair_id": it.get("pair_id", ""),
                "base_choice": b["choice"],
                "steered_choice": s["choice"],
                "haar_choice": h["choice"],
                "base_status": b["status"],
                "steered_status": s["status"],
                "haar_status": h["status"],
                "base_margin": b["margin"],
                "steered_margin": s["margin"],
                "haar_margin": h["margin"],
                "base_margin_max": b["margin_max"],
                "steered_margin_max": s["margin_max"],
                "linear_predicted_choice": l_c,
                "linear_predicted_margin": round(m_lin, 6) if m_lin is not None else None,
                "predicted_flip": pred_flip,
                "blind_directional_call": blind_dir_call,
                "predicted_direction": blind_dir_call,
                "predicted_net_gain_over_haar": pred_haar_gain,
            }
        )

    csv_sha = _write_r34_forecast_csv(out_dir / "forecast_blind.csv", predictions)
    protocol_binding = {
        "mode": args.mode,
        "model_gguf_file": gguf_path.name,
        "model_gguf_bytes": gguf_bytes,
        "model_gguf_sha256": gguf_sha,
        "verbal_gguf_file": cv_pos.name,
        "verbal_gguf_sha256": vec_sha,
        "haar_gguf_file": cv_rnd.name,
        "haar_gguf_sha256": haar_sha,
        "layer_range_1based": [l_lo, l_hi],
        "alpha": args.alpha,
        "backend": LOCKED_BACKEND_DESC,
        "template": "qwen_chatml_nothink",
        "decoding_settings": {
            "temperature": 0.0,
            "top_k": 1,
            "cache_prompt": False,
            "n_predict": 1 if args.mode == "forced_choice" else args.n_predict,
            "n_probs": 64,
            "fallback_n_probs": 256,
        },
        "scoring_rule": args.scoring_rule,
        "token_variants": {"A": ["A", " A"], "B": ["B", " B"]},
        "directional_rule": directional_rule_desc,
        "forecast_csv_sha256": csv_sha,
    }
    cdoc = commit_blind_predictions(
        out_dir / "commit.json",
        challenge_id=args.challenge_id,
        model_id=f"{gguf_path.name} ({gguf_bytes}B, sha256={gguf_sha})",
        vector_sha256=vec_sha,
        prompt_manifest_sha256=manifest_sha,
        predictions=predictions,
        notes=f"mode={args.mode} | scoring={args.scoring_rule} | forecast_csv_sha256={csv_sha}",
        protocol_binding=protocol_binding,
    )
    print("=" * 96)
    print(f"BLIND PRE-REVEAL COMMITMENT SEALED ({len(predictions)} items | mode={args.mode} | scoring={args.scoring_rule})")
    print(f"  Checkpoint SHA-256   : {gguf_sha}")
    print(f"  Verbal Vec SHA-256   : {vec_sha}")
    print(f"  Haar Null SHA-256    : {haar_sha}")
    print(f"  Manifest SHA-256     : {manifest_sha}")
    print(f"  Forecast CSV SHA-256 : {csv_sha}")
    print(f"  Commit JSON SHA-256  : {cdoc['commitment_sha256']}")
    print(f"  Binary Changes / Dir : {cdoc['n_observed_binary_changes']} changes | {cdoc['n_called_directional']} directional calls")
    print("=" * 96)
    return {"commit": cdoc, "forecast_csv_sha256": csv_sha}


def run_reveal(args: argparse.Namespace) -> dict[str, Any]:
    commit_p = Path(args.commit)
    cdoc = json.loads(commit_p.read_text(encoding="utf-8"))
    if not verify_blind_commitment(cdoc):
        raise ValueError("Commit JSON SHA-256 verification FAILED!")

    bound_csv_sha = str((cdoc.get("protocol_binding") or {}).get("forecast_csv_sha256", ""))
    if args.forecast_csv:
        csv_p = Path(args.forecast_csv)
        actual_csv_sha = sha256_file(csv_p)
        if bound_csv_sha and actual_csv_sha.lower() != bound_csv_sha.lower():
            raise ValueError(f"Forecast CSV does not match commit protocol_binding! Got {actual_csv_sha}, bound {bound_csv_sha}")
        if args.expected_csv_sha256 and actual_csv_sha.lower() != args.expected_csv_sha256.strip().lower():
            raise ValueError(f"Forecast CSV does not match independently posted SHA-256! Got {actual_csv_sha}, expected {args.expected_csv_sha256}")
        sha_p = csv_p.with_suffix(".csv.sha256")
        if sha_p.exists():
            sidecar = sha_p.read_text(encoding="utf-8").strip().split()[0]
            if actual_csv_sha.lower() != sidecar.lower():
                raise ValueError(f"Forecast CSV sidecar mismatch! Got {actual_csv_sha}, sidecar {sidecar}")

    labels = load_labels(Path(args.labels))
    rev = reveal_and_score_blind(
        cdoc,
        labels,
        strict_id_match=True,
        expected_labels_sha256=args.expected_labels_sha256 or None,
        labels_salt=args.labels_salt,
    )
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(rev, indent=2), encoding="utf-8")
    dc = rev["directional_call_scoring"]
    print("=" * 96)
    print(f"BLIND CRUCIBLE REVEAL COMPLETE | VERDICT={rev['verdict']} | Scored={rev['n_scored']} (Units={rev['n_statistical_units']})")
    haar_s = f" (Haar={rev['haar_null_acc']*100:.1f}%)" if rev["haar_null_acc"] is not None else ""
    print(f"  Accuracy : Base={rev['base_acc']*100:.1f}% -> Steered={rev['steered_acc']*100:.1f}%{haar_s}")
    print(f"  Discord  : vs Base (+{rev['discordant_flips']['positive_fix']}/-{rev['discordant_flips']['negative_break']}, p={rev['discordant_flips']['exact_one_sided_binom_p']}) | vs Haar (+{rev['discordant_vs_haar']['steered_better']}/-{rev['discordant_vs_haar']['haar_better']})")
    print(f"  Dir Call : {dc}")
    print(f"  Holm p   : {rev['holm_bonferroni_p_values']}")
    print(f"  Reveal   : SHA-256={rev['sha256']}")
    print("=" * 96)
    return rev


def main() -> None:
    parser = argparse.ArgumentParser(description="CORTEX External Blind 35B Crucible Runner v2")
    sub = parser.add_subparsers(dest="cmd", required=True)

    pp = sub.add_parser("parity", help="Step 0: Run 5-prompt unsteered parity smoke test on ggml-org 35B")
    pp.add_argument("--prompts", required=True)
    pp.add_argument("--out", required=True)
    pp.add_argument("--gguf", default=str(LOCKED_QWEN36_GGML_ORG_PATH))
    pp.add_argument("--scoring-rule", choices=["logsumexp", "max"], default="logsumexp")
    pp.add_argument("--skip-hash-check", action="store_true")

    pc = sub.add_parser("commit", help="Step 3: Run unlabelled manifest and seal blind forecast CSV + commit JSON")
    pc.add_argument("--prompts", required=True, help="Unlabelled prompt manifest (.json, .jsonl, or .csv)")
    pc.add_argument("--out-dir", required=True, help="Directory to save forecast_blind.csv and commit.json")
    pc.add_argument("--challenge-id", default="colin_blind_35b_ggmlorg")
    pc.add_argument("--mode", choices=["forced_choice", "freeform"], default="forced_choice")
    pc.add_argument("--scoring-rule", choices=["logsumexp", "max"], default="logsumexp")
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
    pr.add_argument("--forecast-csv", default="", help="forecast_blind.csv to cross-check against bound & posted SHA-256")
    pr.add_argument("--expected-csv-sha256", default="", help="Independently posted forecast CSV SHA-256")
    pr.add_argument("--expected-labels-sha256", default="", help="Independently posted salted labels key SHA-256")
    pr.add_argument("--labels-salt", default="", help="Salt used when committing labels key")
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
