#!/usr/bin/env python3
"""
CORTEX v0.4.1 — Word Predictor & Live Counterfactual Forking Analysis
Analyzes token-level entropy, hesitation points, residual tail mass across all 20
verified runs (400 tokens) and runs live counterfactual forks through /api/harness/stream.
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
TEL_PATH = REPO_ROOT / "data" / "recorded_telemetry.json"


def stream_fork(prompt: str, prefix: str = "") -> tuple[list[dict], dict]:
    body = json.dumps(
        {
            "provider": "local_qwen4",
            "messages": [{"role": "user", "content": prompt}],
            "assistant_prefix": prefix,
            "max_tokens": 32,
            "temperature": 0.0,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        "http://127.0.0.1:8765/api/harness/stream",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    tokens: list[dict] = []
    done: dict = {}
    with urllib.request.urlopen(req, timeout=60) as resp:
        ev = "message"
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if line.startswith("event:"):
                ev = line[6:].strip()
            elif line.startswith("data:"):
                obj = json.loads(line[5:].strip())
                if ev == "token":
                    tokens.append(obj)
                elif ev == "done":
                    done = obj
    return tokens, done


def main() -> None:
    tel = json.loads(TEL_PATH.read_text(encoding="utf-8"))

    print("=== 1. WORD PREDICTOR ANALYSIS ACROSS ALL 20 RECORDED RUNS (400 TOKENS) ===")
    all_steps = []
    early_ent, late_ent = [], []
    high_ent_tokens = []
    for run in tel["runs"]:
        for s in run["generated_steps"]:
            all_steps.append(s)
            if s["step"] < 4:
                early_ent.append(s["entropy_top10_bits"])
            else:
                late_ent.append(s["entropy_top10_bits"])
            if s["entropy_top10_bits"] > 1.8:
                cands = s["top_candidates"][:3]
                high_ent_tokens.append(
                    (
                        run["prompt_id"],
                        s["step"],
                        s["token"],
                        s["entropy_top10_bits"],
                        s["top1_top2_margin"],
                        [(c["token"], round(c["prob"] * 100, 1)) for c in cands],
                    )
                )

    ents = np.array([s["entropy_top10_bits"] for s in all_steps])
    margins = np.array([s["top1_top2_margin"] for s in all_steps])
    tails = np.array([s["residual_tail_mass"] for s in all_steps])
    print(f"Total tokens analyzed: {len(all_steps)}")
    print(f"Mean Entropy: {ents.mean():.3f} bits | Median: {np.median(ents):.3f} | Max: {ents.max():.3f}")
    print(f"Early steps (0-3) mean H: {np.mean(early_ent):.3f} bits vs Later steps (4-19) mean H: {np.mean(late_ent):.3f} bits")
    print(f"Mean Top1-Top2 Margin: {margins.mean()*100:.1f}% | Mean Residual Tail Mass: {tails.mean()*100:.2f}%")
    print(f"High-Uncertainty Hesitation Points (H > 1.8b): {len(high_ent_tokens)} / {len(all_steps)} ({len(high_ent_tokens)/len(all_steps)*100:.1f}%)")
    print("Top 5 highest-entropy fork points:")
    for row in sorted(high_ent_tokens, key=lambda x: -x[3])[:5]:
        print(f"  {row[0]} step {row[1]:02d}: chosen={row[2]!r} H={row[3]:.2f}b margin={row[4]*100:.1f}% top3={row[5]}")

    print("\n=== 2. LIVE COUNTERFACTUAL FORKING BENCHMARK VIA /api/harness/stream ===")
    test_prompts = [
        ("creative_naming", "Suggest a two-word name for a spaceship exploring deep ocean worlds."),
        ("semantic_ambiguity", "Is the word bank referring to a river or a financial institution?"),
        ("math_reasoning", "What is 23 times 7? Explain briefly."),
    ]
    for label, prompt in test_prompts:
        base_toks, base_done = stream_fork(prompt)
        base_text = "".join(t["token"] for t in base_toks).strip()
        window = base_toks[: min(14, len(base_toks))]
        best_idx = int(np.argmax([t["entropy_top10_bits"] for t in window]))
        pivot = base_toks[best_idx]
        runner_up = pivot["top_candidates"][1] if len(pivot["top_candidates"]) > 1 else None
        base_mean_h = float(np.mean([t["entropy_top10_bits"] for t in base_toks]))
        print(f"\n[{label}] Prompt: {prompt}")
        print(f"  BASELINE ({base_done.get('latency_ms')}ms, meanH={base_mean_h:.2f}b): {base_text!r}")
        if runner_up:
            prefix = "".join(t["token"] for t in base_toks[:best_idx]) + runner_up["token"]
            fork_toks, fork_done = stream_fork(prompt, prefix=prefix)
            fork_text = (prefix + "".join(t["token"] for t in fork_toks)).strip()
            fork_mean_h = float(np.mean([t["entropy_top10_bits"] for t in fork_toks])) if fork_toks else 0.0
            print(
                f"  PIVOT @ step {best_idx}: chosen={pivot['token']!r} ({pivot['prob']*100:.1f}%) "
                f"-> FORK={runner_up['token']!r} ({runner_up['prob']*100:.1f}%), H={pivot['entropy_top10_bits']:.2f}b"
            )
            print(f"  FORKED   ({fork_done.get('latency_ms')}ms, meanH={fork_mean_h:.2f}b): {fork_text!r}")


if __name__ == "__main__":
    main()
