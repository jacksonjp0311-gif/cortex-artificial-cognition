"""CPU-only companion to v49B. Run from the repo: python -m scripts.run_query_scoped_crucible"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cortex_lab.crucible import canonical_sha256
from scripts.query_scoped_crucible import SEED, panel, receipt, score


def unique_keys(entries: list[tuple[str, str]]) -> dict[str, str]:
    result = dict(entries)
    if len(result) != len(entries):
        raise ValueError("duplicate response ID")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--prompts", action="store_true", help="export unlabeled ID -> prompt JSON")
    group.add_argument("--score", type=Path, help="grade ID -> single reply JSON")
    group.add_argument("--write", action="store_true", help="create the fixture receipt (no overwrite)")
    args = parser.parse_args()
    report = receipt()
    pairs = panel(SEED)
    if args.prompts:
        # Don't reveal pairs, order, signs or diagnoses to the inference client.
        report = {c.key: c.prompt for p in pairs for c in (p.valid, p.trap)}
    elif args.score:
        replies = json.loads(args.score.read_text(encoding="utf-8"), object_pairs_hook=unique_keys)
        if not isinstance(replies, dict):
            parser.error("expected a JSON object of ID -> reply")
        report = {
            "fixture_sha256": report["sha256"],
            "responses_sha256": canonical_sha256(replies),
            **score(pairs, replies),
        }
        report["sha256"] = canonical_sha256(report)
    output = json.dumps(report, sort_keys=True, indent=2)
    if args.write:
        path = Path(__file__).resolve().parents[1] / "data" / "query_scoped_crucible.json"
        with path.open("x", encoding="utf-8", newline="\n") as target:
            print(output, file=target)
    else:
        print(output)


if __name__ == "__main__":
    main()
