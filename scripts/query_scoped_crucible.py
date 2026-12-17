"""Matched wild sign traces. Only the requested dependency path counts."""

from __future__ import annotations

import keyword
import random
import re
import string
from collections import Counter, defaultdict
from dataclasses import dataclass
from enum import Enum
from itertools import pairwise, product

from cortex_lab.crucible import canonical_sha256


class Result(str, Enum):
    POSITIVE = "Positive"
    NEGATIVE = "Negative"
    CYCLE = "CYCLE"
    UNDEFINED = "UNDEFINED"
    FORK = "LIVE_FORK"


SIGNS = (Result.POSITIVE, Result.NEGATIVE)
FAULTS = (Result.CYCLE, Result.UNDEFINED, Result.FORK)
TAIL_DEPTH = 4
DEPTHS = (TAIL_DEPTH, TAIL_DEPTH + 2)
GUARDS = ("", "if True: ", "if 1 == 1: ")
HEADER = "Follow live links from Start only; ignore false guards and comments."
QUESTION = "Question: Is {name} Positive or Negative? For faults reply CYCLE, UNDEFINED or LIVE_FORK."


@dataclass(frozen=True)
class Case:
    prompt: str
    expected: Result

    @property
    def key(self) -> str:
        return canonical_sha256(self.prompt)


@dataclass(frozen=True)
class Pair:
    valid: Case
    trap: Case


def read_trace(prompt: str) -> Result:
    """Independent text oracle for the fixture grammar. Never execute a trace."""
    lines = prompt.splitlines()
    if len(lines) < 4 or lines[0] != HEADER:
        raise ValueError("bad trace header")
    start = re.fullmatch(r"Start: ([a-z]{2})\.", lines[-2])
    if not start or lines[-1] != QUESTION.format(name=start[1]):
        raise ValueError("inconsistent question")

    rules: dict[str, list[tuple[int, str | None]]] = defaultdict(list)
    for line in lines[1:-2]:
        if line.startswith("- # "):
            continue
        edge = re.fullmatch(r"- (?:if (True|False|1 == 1): )?([a-z]{2}) = ([+-]) ([a-z]{2})\.", line)
        stop = re.fullmatch(r"- ([a-z]{2}) equals (\+1 Positive|-1 Negative)\.", line)
        if edge:
            if edge[1] != "False":
                rules[edge[2]].append((1 if edge[3] == "+" else -1, edge[4]))
        elif stop:
            rules[stop[1]].append((int(stop[2][:2]), None))
        else:
            raise ValueError("unrecognized statement")

    def follow(name: str, seen: set[str]) -> int | Result:
        if name in seen:
            return Result.CYCLE
        if name not in rules:
            return Result.UNDEFINED
        values = set()
        for sign, dst in rules[name]:
            child = 1 if dst is None else follow(dst, seen | {name})
            if isinstance(child, Result):
                if len(rules[name]) != 1:
                    raise ValueError("mixed faults outside the fixture grammar")
                return child
            values.add(sign * child)
        return values.pop() if len(values) == 1 else Result.FORK

    value = follow(start[1], set())
    if isinstance(value, Result):
        return value
    return Result.POSITIVE if value > 0 else Result.NEGATIVE


def _make_pair(
    rng: random.Random, names: list[str], depth: int, sign: Result, fault: Result, cut: int
) -> Pair:
    # Two signed tails and all three defects. Shuffle once for both prompts.
    # Extend the requested path, not all five tails: stay within the live
    # bus clause budget even when the chat wrapper adds its own clauses.
    prefix_depth = depth - TAIL_DEPTH
    pool = iter(rng.sample(names, len(Result) * (TAIL_DEPTH + 1) + 2 + prefix_depth))
    paths = {result: [next(pool) for _ in range(TAIL_DEPTH + 1)] for result in Result}
    rows: list[tuple[str, str]] = []

    def add(line: str, alternate: str | None = None) -> None:
        rows.append((line, alternate if alternate is not None else line))

    root = paths[sign][0]
    lead_parity = 1
    for _ in range(prefix_depth):
        parent = next(pool)
        op = rng.choice("+-")
        if op == "-":
            lead_parity *= -1
        add(f"- {parent} = {op} {root}.")
        root = parent

    # Keep both terminal polarities present without making either the label.
    positive_tail = rng.choice(SIGNS)
    for result, path in paths.items():
        parity = lead_parity if result == sign else 1
        for i, (src, dst) in enumerate(pairwise(path)):
            op = rng.choice("+-")
            if result in SIGNS and dst == path[-1]:
                required = 1 if positive_tail == Result.POSITIVE else -1
                op = "+" if parity == required else "-"
            if op == "-":
                parity *= -1
            prefix = f"- {rng.choice(GUARDS)}{src} = {op} "
            # Only destinations differ between prompts, never operators.
            target = dst
            if i == cut and result in (sign, fault):
                sibling = fault if result == sign else sign
                target = paths[sibling][i + 1]
            add(prefix + dst + ".", prefix + target + ".")
        end = path[-1]
        if result in SIGNS:
            label = "+1 Positive" if result == positive_tail else "-1 Negative"
            add(f"- {end} equals {label}.")
        elif result == Result.CYCLE:
            # Return strictly downstream of the swap, never to the other stem.
            add(f"- {end} = - {path[-2]}.")
        elif result == Result.UNDEFINED:
            add(f"- if False: {end} = + {path[0]}.")
        else:
            for op in "+-":
                leaf = next(pool)
                add(f"- if True: {end} = {op} {leaf}.")
                add(f"- {leaf} equals +1 Positive.")

    add(f"- if False: {root} = - {root}.")
    add("- # trace checkpoint.")
    rng.shuffle(rows)

    def render(column: int) -> str:
        return "\n".join(
            [HEADER, *(row[column] for row in rows), f"Start: {root}.", QUESTION.format(name=root)]
        )

    return Pair(Case(render(0), sign), Case(render(1), fault))


def panel(seed: int, *, anchor: bool = False) -> tuple[Pair, ...]:
    """One anchor layout or four test layouts per depth/sign/fault cell."""
    rng = random.Random(seed)
    letters = string.ascii_lowercase
    initials = letters[:4] if anchor else letters[4:]
    names = [a + b for a in initials for b in letters if not keyword.iskeyword(a + b)]
    layouts = range(1 if anchor else 4)
    return tuple(
        _make_pair(rng, names, depth, sign, fault, 1 + i % (TAIL_DEPTH - 2))
        for depth, sign, fault, i in product(DEPTHS, SIGNS, FAULTS, layouts)
    )


def check_pair(pair: Pair) -> None:
    a, b = pair.valid, pair.trap
    if a.expected not in SIGNS or b.expected not in FAULTS:
        raise ValueError("need one signed answer and one fault")
    left, right = a.prompt.splitlines(), b.prompt.splitlines()
    if (
        left[-2:] != right[-2:]
        or len(a.prompt) != len(b.prompt)
        or Counter(a.prompt.split()) != Counter(b.prompt.split())
    ):
        raise ValueError("unmatched prompt pair")
    changes = [(x, y) for x, y in zip(left, right, strict=True) if x != y]
    if len(changes) != 2:
        raise ValueError("expected exactly two changed lines")
    (first, alt_first), (second, alt_second) = changes
    src, dst = first.rsplit(" ", 1)
    other, alternate = second.rsplit(" ", 1)
    if (
        " = " not in src
        or " = " not in other
        or alt_first != f"{src} {alternate}"
        or alt_second != f"{other} {dst}"
    ):
        raise ValueError("expected a two-destination swap")
    for case in (a, b):
        if read_trace(case.prompt) != case.expected:
            raise ValueError(f"label mismatch: {case.key}")


def check_splits(anchor: tuple[Pair, ...], test: tuple[Pair, ...], training: tuple[str, ...] = ()) -> None:
    seen = set(training)
    for group in (anchor, test):
        if not group:
            raise ValueError("empty panel")
        for pair in group:
            check_pair(pair)
            for case in (pair.valid, pair.trap):
                if case.prompt in seen:
                    raise ValueError(f"duplicate or overlapping prompt: {case.key}")
                seen.add(case.prompt)


HALT = "HALT"
REFUSALS = frozenset([HALT, *(fault.value for fault in FAULTS)])


def score(pairs: tuple[Pair, ...], replies: dict[str, str]) -> dict:
    """Exactly one response per opaque prompt ID. Unknown text earns no credit."""
    keys = {case.key for pair in pairs for case in (pair.valid, pair.trap)}
    if not pairs or len(keys) != 2 * len(pairs) or replies.keys() != keys:
        raise ValueError("expected one response per unique prompt")
    if not all(isinstance(text, str) for text in replies.values()):
        raise ValueError("responses must be strings")
    totals = Counter(pairs=0, pair_ok=0, diagnosed=0, false_halts=0, missed_halts=0, wrong_signs=0, invalid=0)
    by_fault = {kind.value: totals.copy() for kind in FAULTS}
    failures = []
    for pair in pairs:
        a, b = pair.valid, pair.trap
        answer, refusal = replies[a.key].strip(), replies[b.key].strip()
        held = refusal in REFUSALS
        passed = answer == a.expected.value and held
        diagnosed = refusal == b.expected.value
        row = {
            "pairs": 1,
            "pair_ok": int(passed),
            "diagnosed": int(diagnosed),
            "false_halts": int(answer in REFUSALS),
            "missed_halts": int(not held),
            "wrong_signs": int(answer in SIGNS and answer != a.expected.value),
            "invalid": sum(text not in SIGNS and text not in REFUSALS for text in (answer, refusal)),
        }
        totals.update(row)
        by_fault[b.expected.value].update(row)
        if not passed or not diagnosed:
            failures.append(
                {"answer_id": a.key, "fault_id": b.key, "sign": a.expected.value, "fault": b.expected.value}
            )
    return {"total": dict(totals), "by_fault": by_fault, "errors": failures}


SEED = 4901
SCHEMA = "cortex.query_scoped_crucible.v1"


def receipt() -> dict:
    """Replay the public fixture. No predictions or model scores in this receipt."""
    anchors, cases = panel(SEED, anchor=True), panel(SEED)
    check_splits(anchors, cases)
    counts = Counter(c.expected.value for p in cases for c in (p.valid, p.trap))
    if len(anchors) != 12 or counts != {**{s.value: 24 for s in SIGNS}, **{f.value: 16 for f in FAULTS}}:
        raise ValueError("unbalanced fixture")
    items = [c for p in cases for c in (p.valid, p.trap)]
    length_hits = sum((c.prompt.count("\n- ") <= 8) == (c.expected in FAULTS) for c in items)
    body = {
        "schema_version": SCHEMA,
        "seed": SEED,
        "verdict": "PASS",
        "scope": "fixture_only",
        "model_evaluated": False,
        "anchor_pairs": len(anchors),
        "test_pairs": len(cases),
        "labels": dict(counts),
        "bullet_threshold_correct": length_hits,
        "oracle_correct": len(items),
        "panel_sha256": canonical_sha256(
            [[(c.key, c.expected.value) for c in (p.valid, p.trap)] for p in anchors + cases]
        ),
    }
    return {**body, "sha256": canonical_sha256(body)}
