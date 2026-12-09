#!/usr/bin/env python3
"""
CORTEX Deep Stress & Scientific Evaluation Harness
Tests:
  1. Edge cases & malformed inputs on /api/harness/chat, /api/harness/stream, /api/harness/auto_fork
  2. Live 6-domain KV-cached Auto-Fork evaluation (detecting when min-entropy fails vs calibration/verification)
  3. Live 1-click 40-layer Aperture capture (/api/capture/prompt) end-to-end
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any

BASE = "http://127.0.0.1:8765"


def req_json(method: str, path: str, payload: Any = None, timeout: float = 120.0) -> tuple[int, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(BASE + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, raw


def main() -> None:
    print("=== 1. API EDGE-CASE & ERROR HANDLING TESTS ===")
    edge_cases = [
        ("empty_chat", "/api/harness/chat", {"provider": "local_qwen4", "messages": []}, 400),
        ("missing_byok_key", "/api/harness/chat", {"provider": "openai_compatible", "messages": [{"role": "user", "content": "hi"}]}, 400),
        ("bad_provider", "/api/harness/chat", {"provider": "unknown_xyz", "messages": [{"role": "user", "content": "hi"}]}, 400),
        ("empty_autofork", "/api/harness/auto_fork", {"messages": [], "baseline_steps": []}, 400),
        ("empty_capture", "/api/capture/prompt", {"prompt": "   "}, 400),
    ]
    for name, path, payload, expected in edge_cases:
        code, body = req_json("POST", path, payload)
        ok = code == expected
        print(f"  [{('PASS' if ok else 'FAIL')}] {name}: status={code} (expected {expected}) body={str(body)[:80]}")
        assert ok, f"Edge case failed: {name}"

    print("\n=== 2. LIVE 6-DOMAIN AUTO-FORK & CALIBRATION AUDIT ===")
    suite = [
        ("arithmetic", "What is 23 × 7? Show the steps briefly.", "161"),
        ("symbolic_code", "Write a Python one-liner to reverse string s.", "[::-1]"),
        ("factual", "What is the capital of Japan?", "Tokyo"),
        ("syntactic", "Rewrite 'The dog chased the ball' in passive voice.", "chased by the dog"),
        ("creative", "Suggest a two-word name for a deep-sea probe.", None),
        ("calibration_ambig", "Is the word 'bank' referring to a river or a financial institution?", None),
        ("calibration_unsolvable", "If x + y = 10, what is the unique value of x?", None),
    ]
    for domain, prompt, expected_substr in suite:
        code, base = req_json(
            "POST",
            "/api/harness/chat",
            {"provider": "local_qwen4", "messages": [{"role": "user", "content": prompt}], "max_tokens": 36, "temperature": 0.0},
        )
        assert code == 200, f"chat failed: {base}"
        code2, af = req_json(
            "POST",
            "/api/harness/auto_fork",
            {"messages": [{"role": "user", "content": prompt}], "baseline_steps": base["generated_steps"], "max_branches": 3, "lookahead_tokens": 28},
        )
        assert code2 == 200, f"auto_fork failed: {af}"
        print(
            f"\n[{domain}] Pivot=step {af['pivot_step']} H={af['pivot_entropy_bits']}b "
            f"margin={af['pivot_margin']*100:.1f}% alert={af['opening_coinflip_alert']} "
            f"total_ms={af['total_latency_ms']}"
        )
        for br in af["branches"]:
            hit = ""
            if expected_substr:
                hit = " MATCH" if expected_substr.lower() in br["reply"].lower() else " MISS"
            rec = " *MIN_H*" if br["recommended_lowest_entropy"] else ""
            print(
                f"  #{br['candidate_rank']} {br['candidate_token']!r} ({br['candidate_prob']*100:.1f}%) "
                f"H_down={br['mean_downstream_entropy_bits']:.2f}b lat={br['latency_ms']:.0f}ms{rec}{hit} -> {br['reply'][:84]!r}"
            )

    print("\n=== 3. LIVE 1-CLICK 40-LAYER APERTURE CAPTURE END-TO-END ===")
    t0 = time.perf_counter()
    code3, cap = req_json("POST", "/api/capture/prompt", {"prompt": "What is 23 times 7?"}, timeout=180.0)
    assert code3 == 200, f"capture failed ({code3}): {cap}"
    assert len(cap["layers"]) == 40
    assert len(cap["heatmap_64"]) == 40
    print(
        f"  [PASS] Captured 40 live layers in {cap['capture_ms']} ms (HTTP roundtrip {(time.perf_counter()-t0)*1000:.0f} ms) | "
        f"L00 L2={cap['layers'][0]['l2_norm']:.2f}, L20 L2={cap['layers'][20]['l2_norm']:.2f}, L39 L2={cap['layers'][39]['l2_norm']:.2f}"
    )
    print("\nALL DEEP STRESS TESTS COMPLETED.")


if __name__ == "__main__":
    main()
