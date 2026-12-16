# CORTEX TraceLab v0.1 | Gemini handoff for James Paul Jackson

## Assignment

Build James's own small reasoning model from random initialization. Learn how to follow a relationship when nearby words or positions point to the wrong answer. Ultimately predict an error, repair it selectively and demonstrate transfer. TraceLab belongs inside CORTEX as an optional Genesis research track. Keep all new work in cortex_lab/tracelab, tests/test_tracelab*.py, docs/tracelab and data/tracelab. Preserve other active work including v43. Keep v0_1 immutable and write new experiments under new versions. Use CPU and the existing optional forge environment. No background jobs, external weights, publication or pushes.

First run python -m cortex_lab.tracelab verify from the CORTEX repository root. Read cortex_lab/tracelab/pilot.py and stress.py. Implement the v0.2 benchmark, exact oracle, shortcut checks and tiny CPU baselines below. Report actual results and failures. Freeze the next test protocol before using new evaluation data. Avoid claiming the original smoke panel is blind. Keep the original checkpoints and records together.

## What we built and what we supplied

An original 192-parameter neural reader learns two 12 by 8 matrices Q and K from final binary labels only. Each case starts with one of 12 IDs. Each stage is a new random permutation linking each ID to a destination. Six of the twelve terminal IDs have sign +1 and six have sign -1, assigned independently per example. The target is the sign reached by following every link. There are no imported training examples or weights.

Given distribution x over source IDs, compute a = softmax(x Q K^T), then scatter the mass a to destinations using that stage's table. Repeat. Score 6 times the expected terminal sign. We supplied the loop, stage boundaries, step count, stable ID scheme, scatter operation and sign readout. The learned part is a soft approximation to matching an ID to its own row. An exact index lookup solves this task without learning. No claim of language understanding, general reasoning or novel architecture follows.

Training used AdamW, learning rate 0.035, batch 96 and 400 updates cycling through 1, 2 and 3 steps. Seeds 11, 22, 33. Test seeds are 75000 + depth and are shared across model seeds. Each group contains the original, a relevant swap forcing a sign reversal, an off-path swap preserving the sign, and both. A group passes only if all four answers are correct. We chose the opposite branch by oracle, so these flips test controlled sensitivity, not random edit success. This is a development pilot, with no exhaustive deduplication or external replication.

| Steps | All four correct /512 | Skip last step, base /512 | Shuffled, ignore source /512 | Shuffled, bind source /512 |
|---|---:|---:|---:|---:|
|1|512|245|248|512|
|2|512|256|252|512|
|3|512|247|285|512|
|4|512|255|249|512|
|6|512|252|267|512|
|10|512|244|255|512|

Every seed produced these counts. There are 3,072 unique generated groups by index across depths, reused three times. The three untrained controls each scored 0/512 strict at ten steps. The trained QK transpose product had its row maximum on the diagonal for all 12 IDs. Removing the final step makes the independent last permutation unknowable, so chance performance is expected. This control alone does not identify the learned mechanism.

### The crack and its exact repair

Stress test each base case by shuffling rows within every stage, carrying both source and destination IDs together. If the parser discards the source IDs, the model sees a different function. With uniform independent row shuffles and a balanced terminal, the missing binding makes the correct sign equiprobable conditional on the observed shuffled values. This is information loss at the interface. It is not evidence that the network failed on identical inputs.

Supply each row's actual key using K[source_id]. In exact arithmetic, permuting the rows permutes attention weights and destinations together, leaving the weighted sum unchanged. stress.py confirms restored logits within tolerance on all 3,072 base cases per seed without changing weights. The fix is engineered. It does not recover lost keys or infer step order. Similarly the attention exchange in pilot.py is an algebraic equivalence check. Neither test proves a spontaneous reasoning circuit.

### Replay

Python 3.12.10 and PyTorch 2.15.0+cpu were used. Only verify.py needs no PyTorch. Check the manifest and arithmetic first, then run in a fresh environment with compatible CPU PyTorch. Paths below must be new.

    python -m cortex_lab.tracelab verify
    python -B -m cortex_lab.tracelab train evidence/sessions/tracelab-replay
    python -B -m cortex_lab.tracelab stress evidence/sessions/tracelab-replay evidence/sessions/tracelab-stress.json

Compare the replay results and stress JSON against data/tracelab/v0_1/pilot_runs/results.json and data/tracelab/v0_1/stress.json. stress.py loads checkpoints in a separate process and verifies every saved primary row. Checkpoints contain tensors only. Row files store arrays by field. Prediction order is base, relevant, irrelevant, both. The relevant field holds two lists indexed by case, irrelevant holds pairs by case, stage is zero-based. Base signs are -1/+1 and predictions are 0/1. stress.json stores both decisions per case by seed and depth. The audit checks data fidelity, not empirical independence.

## Research to carry over

1. Sophontic's released 124M demonstration reports 3,000/3,000 strict MiniBench pairs. Javad Taghia reports replicating this, while a majority-polarity rule reached 2,998/3,000. Plain supervised fine-tuning also reached 3,000 in two runs. On a separate decoy test the released model scored 53% per question. Skipping four latent passes reportedly changed zero of 6,000 original answers. These are external findings, not reruns here. Test mechanism necessity and benchmark leakage separately. A frozen output under ablation need not imply identical internal states.
2. CORTEX v40C held supplied choices fixed and changed the question. Qwen layer 19 achieved 22/32 strict advice groups versus 5/32 ordinary. SmolLM2 did not replicate. Always compare base decisions, probe readouts and actual interventions on the same examples. A probe exposed to candidates is not a free generator.
3. Genesis v41A assigned fixed truth per concept. A lookup plus negation can solve it. Eight of 24 high-performing main runs first showed positive affirmative/negative direction alignment at the last block. Trace every step and seed. Assign facts anew per graph and explicitly reverse them. Do not train toward a single observed cosine.
4. CORTEX v42's v37 edit gained eight strict advice cases on 80 fresh questions, but compression changed two of 192 multihop choices. Separate exact reload from compression. Log both repairs and damage. X-Ray v2 at 06ea894 adds weight inspection, which cannot establish causal use on its own.
5. COCONUT motivates recurrent latent state. Length extrapolation motivates simple reusable operations. Neither justifies claiming a latent step matters without counterfactual tests.

## v0.2 | Remove one supplied advantage at a time

A. Start with the same graph in two formats. Render explicit shuffled triples (stage, source, destination) and test an exact interpreter. Then remove stage labels entirely using a single shuffled bag of explicitly linked entities, two disjoint equal-length chains, a start ID, terminal signs and a stop marker. Use unique IDs per graph, random renaming, random positions and equal positive and negative decoy mentions. Randomize chain length independently of the sign. Score invalid, ambiguous and cyclic inputs separately as unknown. Derive gold independently by forward traversal and backward reachability. Fail on disagreement. Include one hand-checkable witness per failure.

B. Create counterfactual groups before splitting. Exchange the destinations of two reachable alternative chain edges to flip the endpoint, change a disconnected branch to preserve it, and cross the two edits. Add independent paraphrase, row order, negation and ID-renaming controls. Include cases where the answer must stay fixed despite a relevant path change and others where the correct action is abstention. Independently test first mention, last mention, majority polarity, bag of words, position, length, query-only and shuffled-label rules. Hold out entire structural families as well as new vocabulary. Simple chains of equal length are isomorphic, so label those tests as fresh instances only. Keep graph variants together. Strip filenames, seeds and gold metadata from inputs.

C. Build a small recurrent reader from scratch with shared attention over explicit source embeddings, a state update and learned stop head. No oracle next ID, step count or ordered edge array in its forward pass. Give the answer head only the final state. Compare against exact traversal, a position-only model, a shuffled-edge control, and an equal-budget Transformer. Then compare identical readers with ordinary task loss, paired training, an optional geometric loss, and both. Match examples, optimizer updates, token exposure, evaluation access and measured compute, or disclose differences. Geometry loss may encourage equivalent renamed states to agree after undoing the renaming. Avoid forcing different paths with the same binary answer into one vector. Include a collapsed-state test. Keep any teacher path labels in a separately reported supervised arm.

D. Record which entity is decodable at each step. Freeze per-case predictions of which change should flip the answer before intervening. Compare path-state swaps, irrelevant swaps, sham, matched random perturbations, zero steps and a shorter loop. Check whether the predicted new endpoint is reached, including when both endpoints have the same sign. A correct sign alone hides routing mistakes. Log raw logits, state summaries, exact endpoints, stop decisions, latency, memory, fixes, regressions and full config per row.

E. Proposed gates for James to adopt before new tests. Use separate development seeds, then five training seeds on a frozen panel of at least 1,000 independent graph groups per primary family. Size up using dev-only power estimates. Commit code, split hashes, comparators and thresholds before final scoring. Require perfect oracle agreement and no label leaks. For balanced binary panels flag shortcut baselines above 55% per question for redesign. Target at least 90% strict groups on unseen lengths and at least 99% decision consistency under pure row permutations. Report exact endpoint accuracy separately. For a geometry benefit require the adjusted lower 95% bound on paired group gain over the strongest prespecified learned control to exceed 2 percentage points. Resample by graph and account for shared seeds, report seed ranges and adjust family comparisons with Holm. Require no more than 1 point clean degradation and exact decision replay after fresh reload. Report abstention coverage and error separately. If the baseline saturates, test harder fresh families. If geometry adds nothing, keep the simpler model.

F. Only after the structured task passes, add a small original text encoder and independent natural-language renderers. Hold out grammar families. Measure free answers separately from forced choice. Consider larger scale only after reporting compute per correctly solved group and the first failure mode. Return a versioned directory, source, tests, sealed artifacts, raw rows, checkpoint, failure examples and a one-page decision for James. Keep this track opt-in and preserve the main CORTEX workflow.

## Source ledger

- [Sophontic release](https://github.com/SophonticAI/Geometric-Reasoner-124M/tree/df9caf53b5a0f43f6fa61e9fd96b1a74fd497b60) and [terms, especially Part III](https://github.com/SophonticAI/Geometric-Reasoner-124M/blob/df9caf53b5a0f43f6fa61e9fd96b1a74fd497b60/LICENSE). Use no Arena records or derivatives for training. This project uses no third-party model assets.
- [Taghia independent check, sections 3–7](https://huggingface.co/blog/javadtaghia/does-sophontics-124m-geometric-reasoner-reason-an) and [study files](https://huggingface.co/datasets/javadtaghia/gr124m-independent-study). Independent technical report, not a final verdict on every architecture.
- [Hao et al., COCONUT](https://arxiv.org/abs/2412.06769) and [Zhou et al., length generalization](https://arxiv.org/abs/2310.16028).
- [CORTEX snapshot](https://github.com/jacksonjp0311-gif/cortex-artificial-cognition/tree/06ea8949e04512282e8c7089089ce84490dd4bc3). See data/v40_trackC_identical_candidate_control.json, scripts/run_v41_trackA_genesis_spectral_packing.py, data/v41_trackA_genesis_spectral_packing.json and data/v42_v37_full_reload_and_rotated_audit.json.
