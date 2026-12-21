# Wave 3 — Training-Data Poisoning & Provenance Audit

Repo: cortex-upstream @ 1352e11 (static audit only; no repo code executed, no installs, no network).
Scope: every path where external/user-supplied data reaches model context, weights, or benchmark verdicts.

## Answers to the five scope questions

1. **Can a poisoned dataset entry steer a benchmark result?** Yes, via two unpinned/unverified channels: (a) all 54 `load_dataset` calls pull mutable HF `main` with no revision pin and no re-validation (F1); (b) the entire "official" eval corpus (`data/external_benchmarks/`: BBH-27, CRUXEval, HumanEval) is untracked in git, has no fetcher script and no checksum — any file placed there silently redefines every headline verdict (F2).
2. **Are HF datasets pinned?** No. Zero of 54 `load_dataset` calls pass `revision=`. Only `snapshot_download` of the project's *own* tagged HF repos and one Pythia script pin anything (F1, F7).
3. **Do training loops accept data without provenance checks?** Yes: `server/teacher_distill.py` (BYOK model output → train JSONL, zero content verification despite the "strictly verifies" docstring), `studio_forge_cartridge` (user pairs → signed, auto-mounted .ctx with crucible verdict hardcoded "PASS") (F3, F5).
4. **Any data-validation layer?** Partial, in-repo only: `server/strict_verifier.py` (deterministic answer checks), disjointness asserts (`train_lora_v3_sealed.py:291`, `run_lrcp_gsm8k_v9.py:522`, `kfac.py:79`), SHA-256 seals on receipts/cartridges, and the OBP Byzantine gate (real HMAC + local eval). **Nothing validates externally downloaded data** — no schema, range, dedup, or checksum on HF snapshots or on `external_benchmarks` files (F2, F8).
5. **Eval contamination?** No direct in-repo train/eval item overlap found for BBH/CRUXEval (organs train on synthetic generators; CRUXEval harvest uses disjoint index strides with asserts, `run_symbiote_v2_phase3_real_code.py:588-591`). But (a) the separation rests entirely on unverifiable local eval files (F2), and (b) the public sets used for real fine-tuning — GSM8K test, HumanEval, TruthfulQA val — are plausibly inside base-model pretraining corpora; no contamination check exists or is claimed anywhere (F4).

---

## F1 — HIGH — All HF dataset loads are mutable `main`, unpinned, unverified

**file:line** `scripts/run_public_benchmarks_v4.py:136,257,335` (representative; 54 call sites total across ~33 scripts, e.g. `run_lrcp_gsm8k_v9.py:517-518`, `train_lora_15b_v4.py:126-127`, `run_v53_loop3_bake_and_benchmark.py:275-276`, `run_symbiote_v1_phase2_cotrain.py:564`)

**issue** Every `load_dataset` resolves the dataset's default (mutable) revision at run time. A dataset owner (or a compromised/mirror swap, or cache poisoning via `download_mode="reuse_cache_if_exists"` at `run_v37_trackA:401`, `run_v38_trackA:56,84`, `run_v40_trackA:60`, `run_v42_v37:104`, `run_v43_trackB:75`) can flip labels or inject items, and every downstream benchmark, LoRA train set, and DPO pair silently changes. No hash, size, or schema check is applied to any snapshot.

**evidence**
```python
ds = load_dataset("truthfulqa/truthful_qa", "multiple_choice", split="validation")
ds_train = load_dataset("openai/gsm8k", "main", split="train[:120]")
ds_test  = load_dataset("openai/gsm8k", "main", split="test[:100]")
```
`grep -E "revision"` over all `load_dataset(` hits: 0 pinned. (Only `run_v26_trackC_pythia_pretrain_emergence.py:136` pins `revision=rev`, and that is for model checkpoints, not datasets.)

**impact** Any "official benchmark" number in `data/*.json` is only as trustworthy as whatever HF served on the day of the run; results are not reproducible and label-flip poisoning of a downloaded eval set directly steers verdicts (scope Q1: yes).

**remediation** Pin `revision=<commit-sha>` on every `load_dataset`; record the resolved snapshot hash in each receipt; add a one-time schema/label sanity check (e.g. GSM8K answer regex, TQA 4-choice shape) before training/eval.

---

## F2 — HIGH — "Official" eval corpus is untracked, unfetched, unchecksummed local files

**file:line** `scripts/run_v65a_full_bbh27_blind_brain.py:74` (`BBH27_DIR = REPO_ROOT/"data"/"external_benchmarks"/"bbh_all27"`), consumed by `run_v63b:508`, `run_v64:578`, `run_v65b:284`, `run_v66b:1066`, `run_symbiote_v1_phase1_inference.py:1134`, `run_symbiote_v2_phase1/2/4`, `run_v66c:52` (`cruxeval.jsonl`), `run_symbiote_v2_phase3_real_code.py:57` (`HumanEval.jsonl`); `scripts/run_v66c_organ16_cruxeval.py:52`

**issue** `data/external_benchmarks/` is not in git (`git ls-files data/external_benchmarks` → empty; not in `.gitignore` either — simply absent), no script in the repo downloads or creates it, and no code records or verifies a checksum for `bbh_*.json`, `cruxeval.jsonl`, or `HumanEval.jsonl`. The directory is simply read with `json.loads(p.read_text())["examples"]` and the `target` field is treated as ground truth.

**evidence**
```python
BBH27_DIR = REPO_ROOT / "data" / "external_benchmarks" / "bbh_all27"
...
for p in sorted(BBH27_DIR.glob("*.json")):
    bbh27_sub[p.stem] = json.loads(p.read_text(encoding="utf-8"))["examples"][:N_PER_TASK]
```
Docs claim "we downloaded all 27/27 official Google BBH tasks" (`docs/full-bbh27-blind-modular-brain.html:77`) but no fetcher, source URL, or hash exists in-repo.

**impact** Whoever controls the machine (or a supply-chain step that populates this dir) controls every BBH/CRUXEval/HumanEval verdict in the repo and on the HF releases — a single flipped `target` per item moves the headline "70.44% BBH" numbers arbitrarily. This is the largest single poisoning surface in the repo and it has zero validation (scope Q4: none here).

**remediation** Add a fetch script pinned to upstream commits (susanli/BBH, facebookresearch/cruxeval, openai HumanEval) with SHA-256 sidecars committed to git; verify hashes at load time in every consumer; commit a manifest of expected per-file hashes.

---

## F3 — HIGH — teacher_distill: BYOK model output becomes training data with zero verification

**file:line** `server/teacher_distill.py:40-81` (endpoint `server/cortex_server.py:2944-2961` `/api/forge/distill/generate`)

**issue** The endpoint takes a user `topic` + `provider_cfg` (including `api_key`, `base_url` — a fully attacker-controlled "teacher"), asks it to synthesize `(prompt, chosen, rejected)` tuples, parses the first `[...]` regex match, and writes it to `data/custom_distill_v3.jsonl` as a "ready-to-train" pack. The only check is `row.get("prompt") and row.get("chosen")` — no `strict_verifier`, no fact check, no dedup, despite the module docstring claiming it "strictly verifies numeric/counting/calibration facts where applicable".

**evidence**
```python
raw = str(res.get("reply", "")).strip()
m = re.search(r"\[.*\]", raw, re.DOTALL)
...
if isinstance(row, dict) and row.get("prompt") and row.get("chosen"):
    items.append({... "chosen": str(row["chosen"]).strip(), "rejected": str(row.get("rejected","")).strip()})
...
out_jsonl.write_bytes(raw_bytes)
```
`grep verify server/teacher_distill.py` → no hits. A malicious `base_url` (BYOK is user-supplied) returns whatever poisoned curriculum the attacker wants; it is labeled `sha256`-sealed but the seal only attests to the bytes, not correctness.

**impact** Prompt-injection-to-weights pipeline: one crafted "teacher" response poisons the distillation pack that the Studio advertises as training-ready. Currently `custom_distill_v3.jsonl` has no in-repo consumer (trainers read `distill_train_sft_v3.jsonl`), so this is a loaded gun rather than a fired one — but the file is presented as a train pack and the v3 trainers glob `DATA_DIR` jsonl by name, so wiring it up is one line away.

**remediation** Route every synthesized pair through `strict_verifier` + a second independent teacher before writing; mark files with `provenance: UNVERIFIED_TEACHER`; never let a user-supplied `base_url` teacher write to the training data dir without an explicit verified flag.

---

## F4 — MEDIUM — Real fine-tuning on public test sets with no contamination check vs base-model corpora

**file:line** `scripts/train_lora_15b_v4.py:126-127` (GSM8K `train[:48]` → LoRA, `test[:30]` → eval), `scripts/run_lrcp_gsm8k_v9.py:517-518`, `scripts/run_blocker_tests_v12.py:695-696`, `scripts/run_v7_pareto_and_auto_circuit.py:248-249`, `scripts/run_prefix_beam_l19_decoding_v22.py:457` + `run_public_benchmarks_v4.py:257` (HumanEval test), `run_v53_loop1/2/3` (TruthfulQA validation slices 0..199 used as dev/train, 200..399 as "locked blind test")

**issue** The in-repo disjointness asserts are real and good (`assert not ({x["question"] for x in train_items} & {x["question"] for x in test_items})`), but they only guard *within-run* splits. The base models (Qwen2.5, Qwen4, Mamba, Pythia) are pretrained on web-scale corpora that almost certainly contain GSM8K/HumanEval/TruthfulQA; nothing in the repo measures or discloses memorization of the eval items, and the "UNSEEN" labels (`UNSEEN_KL_32P`, "never seen during training") refer only to this repo's training loops, not pretraining.

**evidence**
```python
ds_train = load_dataset("openai/gsm8k", "main", split="train[:48]")
ds_test  = load_dataset("openai/gsm8k", "main", split="test[:30]")
...
assert not ({x["question"] for x in train_items} & {x["question"] for x in test_items})
```
No n-gram/contamination scan exists anywhere (`grep -E "contamin"` → 0 hits outside prose).

**impact** Benchmark deltas (e.g. "+19.12 pp on GSM8K-30") may partly reflect base-model memorization of the same test items rather than the intervention; verdicts are not cleanly attributable. Scope Q5: in-repo contamination is controlled, pretraining contamination is unmeasured.

**remediation** Add a standard containment check (e.g. 13-gram overlap of eval items against base-model training data disclosures, or at minimum against the repo's own all corpora) and report it in every receipt; prefer fresh held-out items for "unseen" claims.

---

## F5 — MEDIUM — Studio cartridge forge: user pairs → signed, auto-mounted operator with hardcoded PASS

**file:line** `server/realtime_hook_server.py:749-822` (`studio_forge_cartridge`), endpoint `:1126-1140` (`/studio/cartridge/forge`), UI `js/cortex-studio.js:1312`

**issue** User-supplied `train_pairs` (q/chosen/rejected) are trained into a 3-layer covariant operator and immediately `build_cartridge_from_ops(...)` → `save_cartridge` → `self._reload_studio_cartridges()`, with the crucible field hardcoded:
```python
crucible={"verdict": "PASS", "n_train_pairs": len(train_pairs), "layers": layers, "forged_in_studio": True},
```
No behavioral verification (the repo's own `strict_verifier`/crucible machinery is not run), no dedup, no content checks; only `len(train_pairs) < 2` is rejected. The forged .ctx is signed with the repo's own SHA-256 seal, which launders unverified user data into a "signed, PASS" artifact that the mixer will mount and that the architect prompt then describes (see F6).

**impact** A user (or any client that can reach the loopback server) can bake an adversarial behavior operator (e.g. sycophancy/poisoned answers) into a cartridge that is presented as verified; it then influences generation and downstream architect decisions. Poisoned weights enter model context via hook mounting with a fake integrity pedigree.

**remediation** Run `verify_answer_strict`/crucible eval on the forged operator's held-out pairs before stamping PASS; set `verdict: "UNVERIFIED_FORGED"` and require explicit user confirmation to mount; exclude forged cartridges from architect context or label them.

---

## F6 — MEDIUM — Untrusted cartridge metadata/descriptions flow into architect LLM prompts (new sites beyond #36)

**file:line** `cortex_lab/cli.py:274-278` (`context={"cartridges": list_cartridges(...)}`), `cortex_lab/cartridge.py:92-115` (`list_cartridges` includes `description`, `title`, `verdict`, `sha256` from each .ctx), `cortex_lab/architect.py:136-160` (`user_msg = f"USER GOAL:\n{goal}\n\nCURRENT CORTEX STUDIO TELEMETRY:\n{json.dumps(context, indent=2)[:4000]}"`), plus `cortex_lab/architect.py:165-234` (goal+context sent to local/cloud LLMs)

**issue** Two untrusted sources concatenate into the architect's prompt without sanitization: (1) the user's free-text `goal`, and (2) every cartridge's `description`/`title` — which for studio-forged cartridges (F5) are attacker-chosen strings (`title=f"{cartridge_name.strip()} ..."`, `description=f"User-forged ..."`). A malicious cartridge description is prompt injection into the architect, whose JSON `proposal` then drives `kfac_teach`/`cartridge_mix`/`genesis_create` actions with `train_pairs` payloads (architect.py fallback shows the payload schema the proposal controls).

**evidence**
```python
user_msg = (
    f"USER GOAL:\n{goal.strip()}\n\n"
    f"CURRENT CORTEX STUDIO TELEMETRY:\n{json.dumps(context, indent=2)[:4000]}\n\n"
    "Respond with ONLY the valid JSON proposal object."
)
```
`list_cartridges` returns `"description": doc.get("description", "")` with no length cap or escaping; only the total context is truncated at 4000 chars.

**impact** Indirect prompt injection: poisoned cartridge metadata steers the architect into proposing training/mix actions that embed attacker content into weights or mount settings. This is a distinct site from the previously-filed cartridge-description issue (#36-adjacent): here it is the *architect proposal loop* consuming mixed user goal + unverified metadata in one unparsed string.

**remediation** JSON-encode and field-cap each cartridge field; put untrusted metadata in a clearly delimited data block; treat architect proposals as untrusted input to any weight-mutating action (require verifier gate before apply — partially present via crucible, but `kfac_teach` payload pairs are not verified).

---

## F7 — LOW/MEDIUM — Base weights loaded from mutable HF `main` (329 unpinned `from_pretrained` calls)

**file:line** representative: `server/lora_arena.py:104,107` (`DEFAULT_BASE = "Qwen/Qwen2.5-0.5B-Instruct"`), `scripts/train_lora_forge.py:41`, `run_symbiote_v2_phase3_real_code.py:121,125`, `run_v66c:220,224`; 329 call sites total without `revision=`

**issue** Same mutable-main problem as F1 but for model weights: the "base" against which every delta, KL, and accuracy gain is measured can silently change between runs. The repo's own `frontier_xray.py` demonstrates the right pattern (Git-LFS `oid` provenance diff, `cortex_lab/frontier_xray.py:115-166`) and the push scripts pin their *own* releases (`revision="v6.0"`), but inbound base models are unpinned everywhere except the Pythia emergence study.

**impact** Non-reproducible baselines; a swapped base repo invalidates all before/after claims (and is an attacker-controlled input to any "does the organ help" verdict).

**remediation** Pin `revision=` (commit sha) for every base model id in one shared constants module; record resolved `snapshot_download` hashes in receipts.

---

## F8 — LOW — Telemetry replay is read-only but seals are computed, not compared

**file:line** `server/cortex_server.py:1776-1786` (`/api/replay` returns `doc["_verified_sha256"] = file_sha256_cached(tel_path)`), `:877-885` (`file_sha256_cached`), `:3060-3075` (observatory parses `recorded_telemetry.json` runs; prompt-id whitelist validation present)

**issue** No feedback loop exists from telemetry back into training or weights (checked: no POST writes `recorded_telemetry.json`; `build_telemetry_and_alignment.py` does enforce `EXPECTED_QWEN4_AGGREGATE_SHA256` on the aperture captures, `:455`). However `/api/replay` and friends hash the file *at serve time* rather than comparing against a pinned expected digest — a substituted telemetry file would be served with a fresh "verified" hash, and the observatory UI would render attacker-chosen run vectors. The only real guard is the prompt-id whitelist (`p01..p20`) and scene validation.

**impact** Low: telemetry feeds UI/observatory and architect context text, not weights. But a poisoned `recorded_telemetry.json` could steer architect/copilot explanations (it is embedded in forge-copilot prompts, `cortex_server.py:183-244`) with a fake integrity seal.

**remediation** Commit an expected SHA-256 for `recorded_telemetry.json` (as done for aperture captures) and fail closed on mismatch in `/api/replay` and observatory loaders.

---

## Positive controls worth noting

- OBP peer cartridge exchange has a genuine Byzantine gate: HMAC + SHA-256 + local OOD/Chat-KL evaluation before import (`cortex_lab/organ_bus_protocol.py:87-112,187-240`), exercised with 10 attack scenarios (`run_symbiote_v3_phase3_dag_and_obp_mesh.py:246-300`). Caveat: `local_evaluator` is caller-supplied and the demo passes `reported_ood_acc` through (`run_symbiote_v3_phase3:285-291`), so the gate is only as honest as the evaluator wiring.
- `run_external_blind_crucible.py` enforces commit/reveal SHA-256 bindings with sidecars and optional independent hashes (`:588-600`) — the strongest provenance pattern in the repo; `--skip-hash-check` exists but is explicit.
- Disjointness asserts (GSM8K train/test, sealed-24, anchor/probe sets) are consistently present in training scripts.
- Cartridge/receipt SHA-256 seals (`cortex_lab/cartridge.py:56-75`) detect corruption but, being self-signed without a trust anchor, do not establish authenticity — see F5.