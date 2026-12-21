# Adversarial Wave 3 — Crypto & Numeric Correctness Audit

Repo: cortex-upstream @ 1352e11 · Static audit only (grep/read + isolated stdlib probes, no repo code executed).
Scope: `canonical_sha256` canonicalization, hash-site agreement, digest truncation, OBP HMAC, float-equality gates.

---

## F1 — HIGH · OBP HMAC does not sign `reported_ood_acc`, the exact field the import gate trusts
**File:** `cortex_lab/organ_bus_protocol.py:64-72` (sign), `:99-106` (verify), `:231` (Law 21 gate)
**Issue:** `meta_to_sign` covers only `cartridge_id, organ_name, slot_name, source_node_id, source_species, payload_sha256`. `reported_ood_acc` (and `target_compatible_species`, `size_bytes`) are stored on the cartridge but never HMAC'd.
**Evidence:**
```python
meta_to_sign = {
    "cartridge_id": cartridge_id, "organ_name": organ_name, "slot_name": slot_name,
    "source_node_id": source_node_id, "source_species": source_species,
    "payload_sha256": p_sha,
}
sig = hmac.new(signing_key.encode("utf-8"), _canonical_json(meta_to_sign), hashlib.sha256).hexdigest()
```
and the demo evaluators trust the unsigned field directly:
`scripts/run_symbiote_v3_phase3_dag_and_obp_mesh.py:286` — `lambda x: (x.reported_ood_acc, 0.0)`.
**Impact:** Any peer (or MITM on the manifest fetch at `:300`) can inflate `reported_ood_acc` with a valid signature and sail through Law 21 deficit gating — the "Byzantine poisoning defense" the module advertises is bypassable without breaking any crypto.
**Remediation:** Sign the full canonical cartridge dict (or at minimum include `reported_ood_acc`, `target_compatible_species`, `size_bytes`); never let an unsigned self-reported field drive an accept/reject gate — recompute the metric from `payload_bytes` locally.

## F2 — HIGH · HMAC authentication silently skippable: `trusted_keys=None` default ⇒ "INTEGRITY_OK" with no attestation check
**File:** `cortex_lab/organ_bus_protocol.py:87-110` (`if trusted_keys is not None:`), `:192` (`evaluate_and_import(..., trusted_keys=None)` default)
**Issue:** When `trusted_keys` is None (the default), `verify_integrity` checks only the payload SHA and returns `True, "INTEGRITY_OK"` — signature verification is skipped entirely, not flagged as unauthenticated.
**Evidence:**
```python
if trusted_keys is not None:
    ...
    if not hmac.compare_digest(exp, self.signature_hex):
        return False, "INVALID_HMAC_SIGNATURE"
return True, "INTEGRITY_OK"
```
**Impact:** Any caller that forgets the kwarg imports unsigned, unauthenticated cartridges; the audit ledger then records `ACCEPTED_PEER_CARTRIDGE` with no indication the signature was never checked. SHA-256 of the payload proves integrity against corruption, not authorship.
**Remediation:** Make `trusted_keys` required (no default) or return a distinct `UNATTESTED` status that callers/gates must handle explicitly; log attestation status in every ledger entry.

## F3 — MEDIUM-HIGH · Two incompatible "canonical" JSON forms across hash sites (compact vs default separators)
**Files:** Group A (compact): `cortex_lab/crucible.py:24`; Group B (default separators): `cortex_lab/shadow_consolidation.py:231`, `cortex_lab/symbiote_sleep.py:127`, `cortex_lab/organ_genesis.py:280-283`, `cortex_lab/organ18_metacognition.py:257`, `server/cortex_server.py:901` (+ writer `scripts/build_telemetry_and_alignment.py:832`). Group C: `organ_bus_protocol.py:30-31` re-implements Group A locally.
**Issue:** `json.dumps(obj, sort_keys=True)` (Group B) emits `", "`/`": "` separators; `canonical_sha256` (Group A) emits `(",",":")`. Same document ⇒ different digest (probe: `08a0b9b7…` vs `94237004…`).
**Evidence:**
```python
# crucible.py:24 — Group A
blob = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
# shadow_consolidation.py:231, cortex_server.py:901 — Group B
eh = hashlib.sha256(json.dumps(body, sort_keys=True).encode("utf-8")).hexdigest()
```
**Site enumeration (all hashing sites found):**
- Group A via `canonical_sha256`: crucible passports (`crucible.py:207,220`), cartridges (`cartridge.py:59,71`), architect proposals (`architect.py:256`), blind commitments (`blind_crucible.py:57,68,126,137,492`), colin kit (`colin_blind_kit.py:158,174`), causal commitments (`causal_lab.py:257,284`), discover ledger (`discover.py:98,107,405,677`), compiler passport (`compiler.py:280`), cli receipts (`cli.py:573,594,628,652,705`).
- Group A re-implemented: OBP `_canonical_json` (`organ_bus_protocol.py:31,72,107,171,182`), `colin_blind_kit.py:181` (salted key), `blind_crucible.py:72` (salt fallback).
- Group B: shadow-consolidation ledger, sleep ledger, organ-genesis mount receipt, organ18 metacog receipt, server evidence-ledger verify (+ its builder script).
**Impact:** Writer/verifier pairs are internally consistent, so no direct forgery — but every cross-component claim ("canonical SHA-256", hash-chained ledgers, passport interop) is false: a Group-B ledger entry can never be verified by a Group-A tool and vice versa, and the five near-duplicate ledger implementations each define their own "chain". Format-confusion also lets an attacker pick which canonical form a victim verifier accepts if both are tried (see F7).
**Remediation:** One `canonical_json()` in `crucible.py` (or a shared module), `allow_nan=False`, used everywhere; delete the re-implementations; version-tag the scheme (`cortex.canonical.v2`).

## F4 — MEDIUM · `canonical_sha256` accepts NaN/Infinity and emits non-standard JSON; duplicate/int-vs-str keys collide
**File:** `cortex_lab/crucible.py:22-25`
**Issue 1 — NaN/Infinity:** `json.dumps` without `allow_nan=False` produces `NaN`/`Infinity`/`-Infinity` literals (probe confirmed: `{"x":NaN,"y":Infinity,"z":-Infinity}`). These are invalid per RFC 8259: strict parsers (JS `JSON.parse`, every non-Python verifier) reject the receipt, so a "verified" passport/cartridge can be unparseable outside Python. NaN also silently launders ill-defined numerics (loss spikes, 0/0 KL) into trust receipts instead of failing the gate.
**Issue 2 — key collisions (probed):** dict keys are stringified by `sort_keys`, so `{1: "a"}` and `{"1": "a"}` canonicalize identically (`b'{"1":"a"}'`) — two different in-memory documents, one digest. Duplicate keys in a source file (`{"a":1,"a":2}`) collapse to last-wins on load, so the hash binds semantics that other parsers read differently (first-wins/error).
**Non-issues verified:** float repr is shortest-round-trip and stable across CPython ≥3.1 (no cross-version repr drift); `ensure_ascii=True` default makes unicode deterministic (NFC vs NFD stay distinct — consistency wrinkle, not a collision); `-0.0` vs `0.0` stay distinct. SHA-256 itself is not broken; the collisions are in the *canonicalization*, not the hash.
**Impact:** Trust receipts containing NaN hash "successfully" but are non-interoperable and semantically meaningless; key-type collisions give two distinct documents the same identity.
**Remediation:** `json.dumps(..., allow_nan=False, ensure_ascii=False)` inside a try/except that rejects non-finite floats at seal time; reject non-string dict keys; validate parsed docs for duplicate keys (`object_pairs_hook`).

## F5 — MEDIUM · OBP signing key is a raw low-entropy string; no KDF, no entropy floor, hardcoded demo keys
**Files:** `cortex_lab/organ_bus_protocol.py:72,107` (`hmac.new(key.encode("utf-8"), …)`); `scripts/run_symbiote_v3_phase3_dag_and_obp_mesh.py:246`
**Issue:** The shared secret is used directly as the HMAC key with no derivation (HKDF/KDF), no length/entropy requirement, and the repo's own nodes use keys like `"obp_key_7b_2026"` (~19 bits of guessable material). `verify_integrity` also compares `payload_sha256` with `==` (fine — public value) but correctly uses `hmac.compare_digest` for the signature (`:108` — good).
**Impact:** Offline brute-force of a weak key forges valid peer attestations; combined with F1/F2 the attestation layer is the weakest link in the "Byzantine defense".
**Remediation:** Require ≥128-bit keys (derive via HKDF-SHA256 from a passphrase + per-node salt); fail closed on short keys; load keys from env/secret store, never literals.

## F6 — LOW-MEDIUM · Digest truncation below 128 bits in identity/lookup roles
**Files:** `cortex_lab/organ18_metacognition.py:257` — `sha256(...)[:16]` (64-bit `receipt_sha256` used as the metacognitive verdict's receipt identity); `cortex_lab/activation_cache.py:30-32` — `hexdigest()[:32]` (128-bit) used as the cache filename key over `f"{model_id}|L{layer}|{dtype}|{prompt}"`.
**Issue:** The `[:16]`/`[:12]`/`[:8]` prefixes in `causal_lab.py:178-455`, `cli.py`, `cartridge.py:73`, `crucible.py:222` are display-only (fine). But organ18's 64-bit receipt is an audit identity, and the cache key is a *lookup* key: a 128-bit-truncated collision (or adversarially chosen prompt collision) serves a stale/wrong residual vector silently — a correctness failure, not just cosmetic.
**Impact:** Verdict-receipt identity is brute-force-collidable in 2^32 work; cache collisions silently return wrong activations for a different prompt/layer.
**Remediation:** Keep full 64-hex digests for anything used as identity/lookup (store the short prefix only for display); for the cache, store the full digest inside the entry and verify on read.

## F7 — LOW · `verify_salted_key_digest` accepts two (three, counting colin kit) incompatible commitment formats
**Files:** `cortex_lab/blind_crucible.py:60-73`; cf. `cortex_lab/colin_blind_kit.py:181` (`{"salt":…, "gold_key":…}` compact) vs `blind_crucible.py:67` (`{"salt":…, "labels":…}` canonical) vs `blind_crucible.py:72` (`sha256(salt + compact_json(labels))`).
**Issue:** One verifier accepts a canonical-digest form *and* a raw-concatenation form, with no scheme tag in the committed value. Format-confusion: an attacker who can obtain a valid digest under one format can sometimes replay/graft it; more importantly the commitment format is ambiguous by design, undermining the pre-registration guarantee.
**Remediation:** One format per commitment, version-tagged; verifier accepts exactly one.

## F8 — LOW · Exact float-equality gates (`== 0.0`) in verification paths
**Files:** `cortex_lab/portability.py:260` (`reload_diff == 0.0 and restore_diff == 0.0`), `cortex_lab/live_recorder.py:422-423`, `cortex_lab/tracelab/v0_3/runner.py:428,525`, `cortex_lab/tracelab/v0_4/runner.py:436`, `cortex_lab/tracelab/v0_5/nl_v05.py:826`, `cortex_lab/ncpu_coprocessor.py:397` (`res == exp_val and type(res) is type(exp_val)` **or** `repr(res) == repr(exp_val)`), `cortex_lab/fp32_sidebranch.py:276` (`self.gain == 0.0` control flow).
**Issue:** These assert bit-exact zero across save/reload or hook no-ops. On one platform FP32 round-trips are bit-exact, so the gates pass as written; but the "bit-for-bit" claim is not portable — different torch/BLAS builds, TF32, or dtype casts make reduction order/casts differ, flipping `core_strictly_frozen`/`portability_pass`/`p2_parity_gate_pass` between FAIL and PASS without any semantic change. The ncpu `or repr(...)` clause also lets a type-mismatched but repr-equal result count as exact.
**Impact:** Verification verdicts are platform-dependent; receipts marked "bit-for-bit" are only meaningful on the machine that produced them.
**Remediation:** Use a documented tolerance (e.g. `<= 0.0` on a canonical FP32 bitwise compare via `.view(torch.int32)`, or `< 1e-7`) and record platform/torch version in the receipt (the evidence ledger already snapshots `platform`/`python_version` — extend that to every parity gate).

---

## Summary table

| # | Sev | Site | One-liner |
|---|-----|------|-----------|
| F1 | HIGH | organ_bus_protocol.py:64-72 | `reported_ood_acc` unsigned but gates import |
| F2 | HIGH | organ_bus_protocol.py:87-110 | `trusted_keys=None` silently skips HMAC |
| F3 | MED-HIGH | crucible.py:24 vs 5 ledger sites | compact vs default-separator canonical forms disagree |
| F4 | MED | crucible.py:22-25 | NaN/Infinity accepted; int/str key + dup-key collisions |
| F5 | MED | organ_bus_protocol.py:72,107 | raw low-entropy HMAC key, no KDF |
| F6 | LOW-MED | organ18_metacognition.py:257, activation_cache.py:32 | 64/128-bit truncated digests as identity/lookup |
| F7 | LOW | blind_crucible.py:60-73 | multi-format commitment acceptance |
| F8 | LOW | portability.py:260 et al. | `== 0.0` parity gates, platform-dependent |

**Verified-not-a-problem:** `hmac.compare_digest` is used for the OBP signature; float repr stability across CPython versions (shortest-round-trip since 3.1); unicode escaping (`ensure_ascii`) deterministic; display-only hash prefixes; each Group-B ledger's writer/verifier pair is self-consistent.