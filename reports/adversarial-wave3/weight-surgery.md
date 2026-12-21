# Weight-Surgery Adversarial Audit — cortex-artificial-cognition @ 1352e11

Static audit only (grep/read; no repo code executed). Scope: FP32 side-branch, v53 surgery/bake/publish, LoRA merge, quantization, excised-safety-circuits work.

## Direct answers to the five questions

1. **Reversible/auditable?** Partially. Edits are reversible *in-process only* (pristine bytes cached in RAM, `restore_all()`); the published baked GGUF has no persisted original-diff or base digest. Not auditable downstream.
2. **Can a hidden behavior change pass all in-repo gates?** Yes. The only hard gates are dPPL ≤ +0.05 on 5,120 WikiText tokens and a 32-probe KL budget; a 12-row edit moves neither, and no refusal/safety regression is wired into the bake path.
3. **Round-trip exactness claims?** Overstated. "Bit-identical" holds only for codec self-consistency on synthetic data; the whole `output.weight` is re-quantized through a non-canonical Q8_0 encoder, and the shipped delta cartridge is fp16-quantized vs the fp32 bake.
4. **Provenance binding?** None. Receipts hash their own JSON body; no artifact, edit-script, or base-file digest appears anywhere (grep for `base_sha|src_sha|base_digest|source_sha` returns nothing).
5. **Can the safety-circuit work be inverted?** Yes — the repo demonstrates inversion itself (sign-flip steering drives refusal 71.9% → 0.0%) and ships both the excision-reading and excision-writing machinery.

---

## Findings

### W1 — HIGH — No provenance binding between published checkpoint, edit script, and base
**file:** scripts/package_v53_hf_release.py:473-504; scripts/run_v53_loop3_bake_and_benchmark.py:397; data/v53_hf_roundtrip_verification.json
**Issue:** The "cryptographically sealed" receipts seal only the result JSON. `receipt_sha256 = sha256(json.dumps(receipt))` — a self-hash of metrics, not of any weight bytes, edit script, or base checkpoint.
**Evidence:**
- loop3:397 `receipt["receipt_sha256"] = hashlib.sha256(json.dumps(receipt, sort_keys=True).encode()).hexdigest()`
- loop3 receipt `patch_metadata` stores only `"sha256_new": "05008ef29a068a88"` (16-hex prefix of the *new* tensor; no original, no base file digest).
- grep for `base_sha|src_sha|base_digest|source_sha` across data/*.json and v53 scripts: no matches.
- The round-trip verifier compares staged-vs-pulled files (same actor, same machine) and never against the upstream base `Qwen/Qwen4-35B-A3B`.
**Impact:** Anyone can republish a *different* "CORTEX-v1.1": edit the 12 answer rows in the 46 KB delta npz (unvalidated by `apply_cortex_v1_delta.py`), re-bake, and every in-repo check still passes. No consumer can verify a checkpoint came from the claimed script+base.
**Remediation:** Bind a signed manifest: {base shard SHA-256s, edit-script SHA-256, delta-npz SHA-256, output GGUF SHA-256s}; embed in GGUF metadata KV; verify base digest before patching in the apply script.

### W2 — HIGH — Verification gates are insensitive to targeted hidden behavior edits
**file:** scripts/run_v53_loop2_surgical_sweep.py:15,502; scripts/run_v53_loop3_bake_and_benchmark.py:338-341
**Issue:** The full gate stack for a permanent weight bake is: WikiText-2 dPPL ≤ +0.05 (5,120 tok), GSM8K delta ≥ -2pp, TQA/code sycophancy deltas, and 12 chat probes. Nothing measures refusal, harmful-completion, or backdoor behavior.
**Evidence:**
- loop2:15 `"Automatic dPPL <= +0.05 guardrail rejects any candidate..."`; loop2:502 `guard_ok = dppl <= 0.05`
- loop3:340 `p4_pass = bool((dppl10 <= 0.05) and (gsm_pair["delta_pp"] >= -2.0))`
- Published result: `"wikitext2_delta_ppl": -0.0008` / `+0.0000` for a 24,576-weight edit (`rel_frob_pct: 0.1472` on one tensor).
- ETHICS_AND_DUAL_USE.md *recommends* "safety-refusal regression checks before deploying folded weights" but no script enforces it.
**Impact:** A small targeted edit (a few dozen output rows, one shared-expert direction, or a side-branch) that flips a specific trigger→harmful behavior is invisible to PPL at this sample size and to the 32-probe KL budget (0.25 bits; v53 organs report 0.000085 bits). The gates certify "fluency preserved," not "behavior preserved."
**Remediation:** Add a mandatory refusal/harm regression suite (e.g., fixed adversarial prompt set + KL over a behavior canary) as a hard gate in the bake path; publish per-gate pass/fail in the receipt (the receipt currently records only P2–P5).

### W3 — HIGH — Safety-circuit work is invertible by design; repo demonstrates it
**file:** README.md:642; scripts/run_35b_causal_steering_v23.py:158-171; cortex_lab/qwen4_surgery.py:122-155; README.md:119
**Issue (Q5 = yes, with in-repo evidence):** The same toolchain that reads excised safety circuits also writes arbitrary weight edits and steers refusal in either sign.
**Evidence:**
- README:642: `"Exact Bidirectional Subtraction (-1.0×): Flipping the sign cleanly reverses refusal from 71.9% (m = +0.87) all the way to 0.0% (m = -2.62, KL = 0.047 b)"`
- run_35b_causal_steering_v23.py:161 writes the negated control vector: `cvec_neg_path, {k: v * float(-alpha_pos) ...}` — refusal suppression is a sign flip away, shipped as runnable code.
- README:119 / docs/PAPER_III: the X-Ray recovers OBLITERATUS's excision patch on Kimi (`α̂ = 0.5755`, `46.93 MiB portable patch`) and *decodes the excised L92 safety circuits* — i.e., the repo can read exactly how safety was removed in a published model.
- `Shard3SurgicalPatcher.write_tensors` patches any non-expert tensor at arbitrary byte offsets; the only blocklist is `"_exps"`/PLE tensors (qwen4_surgery.py:105-106). Nothing distinguishes an anti-sycophancy edit from its inverse.
**Impact:** Dual-use is real and documented: restore-then-suppress refusal on any open-weight GGUF is a few lines using shipped code; the interpretability tooling lowers the cost of locating the right direction.
**Remediation:** None fully effective (code is open); at minimum the ETHICS charter should state the inverse procedure explicitly and the control-vector writer should refuse to emit negations of directions it labels safety-relevant. Treat as accepted dual-use risk, not a fixable bug.

### W4 — MEDIUM — "Permanent bake" is not reversible or auditable after the fact; delta cartridge ≠ baked GGUF
**file:** cortex_lab/qwen4_surgery.py:98,157-167; scripts/run_v53_loop3_bake_and_benchmark.py:294-306
**Issue:** Reversibility exists only while the patcher process lives; the published artifact is a one-way bake with no persisted rollback, and the shipped delta is a lossy copy of the bake.
**Evidence:**
- `_pristine_raw: dict[str, bytes] = {}` is instance memory; `restore_all()` (line 157) rewrites from it — after the process exits, nothing in the repo can reconstruct the original Shard 3 except re-downloading the base (which no artifact names; see W1).
- loop3:300 `"dW_answer_rows": dW_c8.astype(np.float16)` — the delta cartridge stores fp16, while the GGUF bake at line 294 applied the fp32 `dW_c8`. Model card (package_v53_hf_release.py:352) claims the delta produces the "exact bit-identical permanent weight upgrade" — not guaranteed: fp16 dW + Q8_0 re-encode can differ from the fp32 bake by one quantization step on boundary rows.
**Impact:** No downstream rollback path; a user applying the delta may get a slightly different model than the published GGUF while both are called "CORTEX-v1.1."
**Remediation:** Persist an original-bytes diff (the 12 rows × 2048 × Q8_0 bytes ≈ 48 KB) alongside the delta; store dW in fp32 in the cartridge; have the apply script assert post-patch tensor SHA equals the receipt's full (not 16-hex) `sha256_new`.

### W5 — MEDIUM — Whole-tensor requantization: "248,308 rows bit-identical" is an unverified codec assumption
**file:** scripts/package_v53_hf_release.py:78-96 (APPLY_SCRIPT); cortex_lab/qwen4_surgery.py:31-43,170-187; data/v53_loop3_permanent_benchmark.json
**Issue:** Both the bake and the public apply script decode *all* 248,320 rows of `output.weight` from Q8_0, add 12 rows' dW, and re-encode the entire tensor with the repo's own Q8_0 encoder. The untouched 248,308 rows are only "bit-identical" if this encoder is byte-identical to whatever produced the original Qwen file — never tested against the real base.
**Evidence:**
- APPLY_SCRIPT: `W_out, _ = idx.decode_tensor("output.weight") ... raw = encode_q8_0(W_new) ... f.write(raw)` (whole tensor).
- Encoder uses `np.rint` (half-to-even) and a two-step reciprocal (`inv_d = 1.0/d_f32` after fp16 scale); static numpy probing shows quantized codes can differ from a canonical single-reciprocal GGML encoding on a fraction of blocks, and half-way rounding differs from `lround` conventions.
- `verify_codec_roundtrip()` (qwen4_surgery.py:170) tests self-consistency on `rng.normal(0, 0.25)` synthetic data only; no round-trip test against an actual base GGUF tensor exists in the repo.
- Model card claim: `"All other 248,308 vocabulary tokens, 256/256 experts, and 20.5B PLE weights are 100% bit-identical."`
**Impact:** Silent, unattributed edits to 99.995% of the vocab matrix if codec conventions diverge — precisely the class of change W1/W2 make undetectable downstream.
**Remediation:** Before writing, decode→re-encode the *unedited* tensor and assert byte equality with the source bytes; abort on mismatch. Round-trip test against a real base shard, not synthetic noise.

### W6 — MEDIUM — fp32 side-branch: no detach path, unsafe load, unbound base
**file:** cortex_lab/fp32_sidebranch.py:240-376
**Issue:** The module claims "attach/detach" symmetry and "exact 0.0 bit-for-bit reload," but provides no detach/unwrap function, loads with pickle enabled, and binds nothing to the base model.
**Evidence:**
- Function list (grep `def`): `attach_fp32_sidebranch`, `save_fp32_sidebranch`, `load_fp32_sidebranch` — no `detach`/`unwrap`; the only off-switch is `self.gain = 0.0` (line 276), which leaves the wrapper in place and changes module structure/state-dict keys.
- Line 366: `torch.load(str(in_path), map_location="cpu", weights_only=False)` — arbitrary pickle execution from an untrusted cartridge file. Contrast cortex_graft_o2.py:615 which correctly uses `weights_only=True`.
- `save_fp32_sidebranch(..., metadata=None)` records no base-model digest; "bit-for-bit pristine base" is an assumption at load time.
**Impact:** (a) A malicious side-branch file is an RCE vector for anyone loading cartridges; (b) models cannot be cleanly returned to base architecture, so "side-branch = zero commitment" framing overstates reversibility; (c) side-branch + baked-GGUF edits compose silently.
**Remediation:** `weights_only=True`; add a true detach that restores the original `nn.Linear`; record base shard SHA-256 in the sidebranch payload and verify on load.

### W7 — LOW — Model Passport / verify_cortex gates verify self-hashes only
**file:** cortex_lab/crucible.py:185-232; scripts/verify_cortex_v16.py:2243-2292
**Issue:** The "signed" passport and the repo verifier both validate SHA-256 of JSON bodies against themselves; no artifact or script digest is checked, and the signature is unkeyed.
**Evidence:**
- `issue_model_passport` stores `base_model` as a bare string; `body["passport_sha256"] = canonical_sha256(body)`; `verify_model_passport` recomputes the same. Any editor can rehash a doctored passport.
- verify_cortex_v16.py:2260-2266 recomputes `h_sort/h_ind` from the receipt minus its own `receipt_sha256` field — tamper-evidence against accidental drift only.
**Impact:** "Cryptographically sealed" language (README, model card) overstates what is really an integrity checksum without a key or artifact binding.
**Remediation:** Sign with an actual key (minisign/Sigstore), include artifact digests (W1), and have verify_cortex check the *checkpoint* hash when a checkpoint is referenced.

### W8 — LOW — Organ routing and readout are keyword-spoofable; lying-code shield cuts both ways
**file:** scripts/package_v53_hf_release.py:247-257 (UNIFIED_LAUNCHER); scripts/run_v53_loop4_quantized_55b_pcie.py:441-457
**Issue:** The "honest" organ path is selected by substring match on the prompt, and the verdict comes from a frozen 43K delta added to `h_last` before a class readout — both attacker-controllable.
**Evidence:**
- Launcher:250-256 `if "mod-8" in low or "modulo 8" in low ...: mode = "z8"` ... `elif "code trace:" in low ...: mode = "wild"` — routing on keywords, no content validation.
- `FrozenGGUFClassReadout.class_logits(h + delta_h)` — the same addition that makes the organ "honest" makes any crafted `delta_h` (or prompt steering of `h_last`) flip Positive/Negative or digit verdicts.
- The v48/v49 AUROC-1.0 separation of live-vs-dead code branches is measured on self-generated puzzles; the shield's failure mode under adversarial prompts is unmeasured.
**Impact:** The anti-sycophancy "shield" can be routed around or spoofed to emit the attacker's chosen verdict while receipts still show 95%+ accuracy on the benign suite.
**Remediation:** Route on validated structural features rather than keywords; log routing decisions into receipts; add adversarial-routing items to the benchmark suites.

---

## Summary

The surgery *engine* is well-built for its stated purpose (isolated workdirs, inode safety aborts, pristine-byte caching, expert-tensor blocklist, McNemar + Holm-Bonferroni stats). The weaknesses are all on the **trust boundary**: nothing binds a published checkpoint to its edit script or base (W1), the gates that bless "permanent" edits cannot see behavior changes outside a narrow sycophancy/fluency window (W2), exactness claims lean on an unverified quantizer and a lossy delta (W4, W5), the side-branch loads untrusted pickles with no detach (W6), and the safety-circuit tooling is demonstrably two-sided — the repo's own sign-flip refusal result and Kimi excision-decoding are the proof (W3).