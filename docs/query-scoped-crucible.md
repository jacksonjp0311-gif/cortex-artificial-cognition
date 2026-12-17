# Query-scoped Wild Crucible (CPU companion)

**Question:** can a reader distinguish a fault on the requested path from
the same fault elsewhere? This is a new, public regression fixture. The v49B
global anomaly scores, generators and halt policy are unchanged.

Each pair asks the same question about the same shuffled facts. Swap two
edge destinations, changing no other text. Both signs, a cycle, a missing
definition and a contradictory live fork exist in **both** prompts. Only
follow active assignments reachable from Start; this is a dependency graph,
not sequential Python. A cycle is a structural fault even if its signs cancel.

## Contract

- 48 pairs: two path depths (4 and 6), two signs, three defects and four
  layouts of each combination. A separate 12-pair smoke panel uses other
  names. No fitting or model calls. The unit is the pair, not two independent
  trials. These examples are exposed; no generalization claim.
- Primary: correct sign on the answerable member **and** an explicit halt
  on its mate. Report exact diagnosis separately. Count false halts, missed
  halts, wrong signs and invalid replies; never silently drop a row.
- Check the construction against a separate reader of the rendered text.
  Refuse mismatched labels, overlapping panels, duplicate prompts or broken
  swaps. Any deterministic classifier using only the bag of whitespace
  tokens, character count or line count must tie within each pair. This
  does not rule out all shortcuts or guarantee tokenizer equivalence.
- No weight edit, training, model comparison or claim about the cause of
  past model behavior. A global alarm on both members may be appropriate
  under a different contract.

## Use from the checkout root (Python 3.10+, standard library only)

```sh
python -m scripts.run_query_scoped_crucible
python -m scripts.run_query_scoped_crucible --prompts
python -m scripts.run_query_scoped_crucible --score replies.json
python -m unittest discover -s tests -p test_query_scoped_crucible.py
cortex verify
```

The first command prints the replayable fixture receipt. `--write` will
only create a missing receipt. The prompt export is a JSON object, sorted by
opaque prompt ID, with no labels or pair IDs. Present **one value at a time**
to the reader without the ID, reference code, gold or sibling context. Do
not use the grouped Python objects as model input.

Supply the same keys mapped to individual replies, e.g. `{"<id>":"Positive", ...}`.
The exact, case-sensitive vocabulary after trimming surrounding whitespace
is `Positive`, `Negative`, `CYCLE`, `UNDEFINED`, `LIVE_FORK`, or generic `HALT`.
The last four count as refusals. An empty string or other unexpected text
is an invalid reply, not a refusal. Missing, duplicate, extra or non-string
responses invalidate the submission. Keep the replies: the report includes
their canonical hash, error IDs and expected labels, not the raw text.

`pair_ok` and `diagnosed` are counts out of pairs; diagnosis concerns the
fault member alone. An incorrect diagnosis can still pass the binary halt
test. `invalid` counts individual replies and can overlap a missed halt.
Each fault has 16 pairs. Duplicate prompts are checked across anchors and
test (and supplied training strings via `check_splits`); no outside training
corpus is checked. Different variable names do not imply new grammars.

## What the receipt means

The [v49B generators](../scripts/run_v49_wild_branch_and_weak_sup_7b.py)
give 13/15 bullet lines for neutral valid chains at depths 4/6 with a
full variable bank, versus 6/8 for traps. A rule flagging at most eight
lines separates that panel by construction. This says nothing about
whether a trained sentinel used length.

Here the same rule scores 48/96 (all 48 faults missed), and the reference
reader recovers 96/96 expected outcomes. Neither is a model score.
Each body has five four-edge paths. For depth six only the queried path
gets two extra signed edges. One internal destination exchange switches
the requested path between a signed terminal and a fault, preserving the
root's first hop. Sums of independent word counts cannot resolve the pair.
A reader could still exploit regularities in this small grammar.

Check token lengths and clipping again for each model/template. Use the
same inputs and decoding budget across readers. Do not pool this fixture
with historical results. `PASS` means fixture integrity only.
