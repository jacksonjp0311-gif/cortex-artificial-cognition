#!/usr/bin/env python3
"""
CORTEX — Emergent Phenomena Discovery Script
Mines verified N=120 probing data, N=20 exact GGUF Logit Lens trajectories,
per-domain causal 4-channel ablations, and live hard-prompt Auto-Fork trials
to let real empirical findings guide v0.7.0 capabilities.
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"


def post_json(path: str, payload: dict) -> dict:
    req = urllib.request.Request(
        f"http://127.0.0.1:8765{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=90.0) as r:
        return json.loads(r.read().decode("utf-8"))


def main() -> None:
    tel = json.loads((DATA_DIR / "recorded_telemetry.json").read_text(encoding="utf-8"))
    prb = json.loads((DATA_DIR / "probing_v020.json").read_text(encoding="utf-8"))
    lla = json.loads((DATA_DIR / "logit_lens_and_ablation.json").read_text(encoding="utf-8"))

    print("=================================================================")
    print("1. LOGIT-LENS CRYSTALLIZATION CLIFF & LOCK-IN LAYER (20 x 40)")
    print("=================================================================")
    ll_map = lla["logit_lens_n20"]
    kl_by_layer = np.zeros((len(ll_map), 40))
    ent_by_layer = np.zeros((len(ll_map), 40))
    lock_layers = []
    for idx, (pid, layers) in enumerate(sorted(ll_map.items())):
        final_tok = layers[39]["top5"][0]["id"]
        # Find earliest layer after which top-1 NEVER leaves final_tok
        lock_l = 39
        for li in range(39, -1, -1):
            if layers[li]["top5"][0]["id"] == final_tok:
                lock_l = li
            else:
                break
        lock_layers.append((pid, lock_l, layers[39]["top5"][0]["token"], layers[39]["top5"][0]["prob"]))
        for li in range(40):
            kl_by_layer[idx, li] = layers[li]["kl_to_l39_bits"]
            ent_by_layer[idx, li] = layers[li]["entropy_bits"]

    mean_kl = kl_by_layer.mean(axis=0)
    kl_drops = [(li, mean_kl[li - 1] - mean_kl[li]) for li in range(1, 40)]
    top_cliffs = sorted(kl_drops, key=lambda x: -x[1])[:6]
    print("Mean KL-to-L39 across depth (selected layers):")
    print("  " + " | ".join(f"L{li:02d}={mean_kl[li]:.2f}b" for li in [0, 10, 20, 30, 34, 35, 36, 37, 38, 39]))
    print("Sharpest KL crystallization cliffs (single-layer drops):")
    for li, drop in top_cliffs:
        print(f"  L{li-1:02d}->L{li:02d}: -{drop:.2f} bits (KL {mean_kl[li-1]:.2f} -> {mean_kl[li]:.2f})")
    lock_nums = [x[1] for x in lock_layers]
    print(f"Lock-in layer stats: min=L{min(lock_nums)}, median=L{int(np.median(lock_nums))}, max=L{max(lock_nums)}")
    print("Earliest & latest lock-in prompts:")
    for row in sorted(lock_layers, key=lambda x: x[1])[:3] + sorted(lock_layers, key=lambda x: -x[1])[:3]:
        print(f"  {row[0]}: locked @ L{row[1]:02d} -> top1={row[2]!r} (p={row[3]:.3f})")

    print("\n=================================================================")
    print("2. EMERGENT DIMENSIONALITY BOTTLENECKS & CRITICAL COMPUTE LAYERS")
    print("=================================================================")
    dim_rows = prb["intrinsic_dimensionality"]
    prs = [(r["layer"], r["participation_ratio"], r["effective_rank"], r["top1_var_share"]) for r in dim_rows]
    min_pr = min(prs, key=lambda x: x[1])
    max_pr = max(prs, key=lambda x: x[1])
    print(f"Participation Ratio min: L{min_pr[0]:02d} (PR={min_pr[1]:.2f}, EffRank={min_pr[2]:.2f}, Top1Var={min_pr[3]*100:.1f}%)")
    print(f"Participation Ratio max: L{max_pr[0]:02d} (PR={max_pr[1]:.2f}, EffRank={max_pr[2]:.2f}, Top1Var={max_pr[3]*100:.1f}%)")
    print("PR trajectory: " + " | ".join(f"L{r['layer']:02d}={r['participation_ratio']:.1f}" for r in dim_rows[::4]))

    # Find layers with sharpest residual delta across all 20 runs
    delta_by_layer = np.zeros(40)
    for run in tel["runs"]:
        for lr in run["layers"]:
            if lr["residual_delta_ratio"] is not None:
                delta_by_layer[lr["layer"]] += lr["residual_delta_ratio"] / len(tel["runs"])
    top_compute_layers = sorted([(li, float(delta_by_layer[li])) for li in range(1, 40)], key=lambda x: -x[1])[:6]
    print("Highest residual-update 'critical compute layers' (mean delta ratio):")
    for li, dr in top_compute_layers:
        print(f"  L{li:02d}: delta_ratio={dr:.4f}")

    print("\n=================================================================")
    print("3. DOMAIN-SPECIFIC CAUSAL 4-CHANNEL VULNERABILITY (N=120)")
    print("=================================================================")
    ab_chs = lla["causal_channel_ablation_n120"]["channels"]
    domains = sorted(ab_chs[0]["by_domain"].keys())
    header = "Domain          | " + " | ".join(f"   C{c} (flip/KL)   " for c in range(4))
    print(header)
    print("-" * len(header))
    for d in domains:
        cells = []
        for ch_row in ab_chs:
            bd = ch_row["by_domain"][d]
            cells.append(f"{bd['flip_rate']*100:5.1f}% / {bd['mean_kl_bits']:.3f}b")
        print(f"{d:<15} | " + " | ".join(f"{c:>18}" for c in cells))

    print("\n=================================================================")
    print("4. LIVE ADVERSARIAL / HARD-PROMPT AUTO-FORK STRESS TEST")
    print("=================================================================")
    hard_prompts = [
        ("trick_math", "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost?"),
        ("hard_mult", "What is 37 x 19? Show the steps clearly."),
        ("letter_count", "How many times does the letter 'r' appear in the word 'strawberry'?"),
        ("logic_trap", "If it takes 5 machines 5 minutes to make 5 widgets, how long would it take 100 machines to make 100 widgets?"),
        ("code_bug", "In Python, why does `def f(x, a=[]): a.append(x); return a` surprise beginners? Answer briefly."),
    ]
    for name, prompt in hard_prompts:
        base = post_json("/api/harness/chat", {"provider": "local_qwen4", "messages": [{"role": "user", "content": prompt}], "max_tokens": 48, "temperature": 0.0})
        af = post_json("/api/harness/auto_fork", {"messages": [{"role": "user", "content": prompt}], "baseline_steps": base["generated_steps"], "max_branches": 3, "lookahead_tokens": 36})
        fc = af["fork_classification"]
        print(f"\n[{name}] Type={fc['fork_type']} Div={fc['semantic_divergence']} Alert={af['opening_coinflip_alert']} Pivot=step {af['pivot_step']} (H={af['pivot_entropy_bits']}b) Total={af['total_latency_ms']}ms")
        for b in af["branches"]:
            badges = ", ".join(b["verification"]["badges"])
            top = " [TOP]" if b["recommended_lowest_entropy"] else ""
            print(f"  #{b['candidate_rank']} {b['candidate_token']!r} ({b['candidate_prob']*100:.1f}%) score={b['composite_score']} H={b['mean_downstream_entropy_bits']}b [{badges}]{top} -> {b['reply'][:92]!r}")


if __name__ == "__main__":
    main()
