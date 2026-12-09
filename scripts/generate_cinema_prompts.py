#!/usr/bin/env python3
"""Generate 12 cumulative token-prefix prompts for 4D Spatiotemporal Thought-Cinema (37 x 19 = 703)."""

from __future__ import annotations

import json
from pathlib import Path

BASE_PROMPT = "What is 37 x 19? Show the steps:"
STEP_TOKENS = [
    "",
    " 37",
    " x",
    " 19",
    " =",
    " 703",
    ".",
    " Break",
    " it",
    " down:",
    " 30 x 19 = 570,",
    " 7 x 19 = 133.",
]


def main() -> None:
    repo = Path(__file__).resolve().parent.parent
    out = repo / "data" / "prompts_cinema_4d.json"
    records = []
    acc = BASE_PROMPT
    for idx, piece in enumerate(STEP_TOKENS):
        acc = acc + piece
        records.append({"prompt_id": f"t{idx:02d}", "prompt": acc, "added_piece": piece or "<PROMPT_END>"})
    out.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"Wrote {len(records)} cumulative 4D Thought-Cinema frames to {out}")


if __name__ == "__main__":
    main()
