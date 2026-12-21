# Post-fix re-verification vs commit 1352e11

Audited commit: `1352e11` ("security: scrub personal local paths, harden 3-layer AST/audit sandbox, close XSS/CSRF surfaces"), parent `ed49474`.
Note: worktree HEAD had advanced to `9aa8c97` (branch `security/pin-hf-audit-code-and-ignore-reports`, touches only 2 audit scripts + .gitignore). All line refs below are at `1352e11`; for cortex_lab/, server/, js/, tests/ the worktree is identical to 1352e11 (verified `git diff --stat 1352e11 -- cortex_lab server js tests` = empty).

Commit's actual footprint (98 files): path scrub across scripts/data/server, `ncpu_coprocessor.py` sandbox rewrite (+249/-~90), `scale35b.py` path defaults, security headers + POST CSRF guard in `server/cortex_server.py`, quote/backtick escaping + 1 call-site escape in 6 js files, new `tests/test_security_hardening.py` (74 lines).

## Findings

### #4 OBP signature excludes reported_ood_acc — NOT ADDRESSED
`cortex_lab/organ_bus_protocol.py:64-71` (package) and `:99-106` (verify): `meta_to_sign` covers cartridge_id/organ/slot/source_node/source_species/payload_sha256 only. `reported_ood_acc` and `target_compatible_species` are outside the HMAC — a trusted-key peer can re-publish a signed payload with inflated accuracy claims. Commit did not touch this file.

### #5 Unkeyed seals — PARTIAL
OBP now has real HMAC-SHA-256 with per-peer keys (`organ_bus_protocol.py:72,107-108`), but verification is skipped entirely when `trusted_keys=None` (`:95-110` — `verify_integrity` returns INTEGRITY_OK on SHA alone), and all callers in tests/scripts pass no keys in some paths. `.ctx` cartridges (`cortex_lab/cartridge.py:56-72`) and model passports (`cortex_lab/crucible.py:214-223`) remain unkeyed SHA-256 self-signatures — anyone can re-seal a forgery.

### #6 Sandbox hardened? — PARTIAL
The Organ 16 sandbox is genuinely reworked: AST whitelist (`ncpu_coprocessor.py:277-295,422-450`), isolated `python -I` subprocess w/ timeout (`:476-483`), stripped builtins + preloaded-only `__import__` + `sys.addaudithook` (`:297-372`); old full-builtins eval removed. Leftovers: second, weaker sandbox still in-tree — `cortex_lab/fp32_sidebranch.py:143-190` `execute_safe_python_inproc` runs `exec` in-process with blacklist names and no isolation; `cortex_lab/organ17_sat_csp.py:262` `eval(s, {"__builtins__": {}}, env)` on formula strings. New tests only exercise the ncpu coprocessor.

### #7 torch.load weights_only=False — NOT ADDRESSED
Commit changed zero torch.load calls. Still `weights_only=False`: `cortex_lab/fp32_sidebranch.py:366`, `cortex_lab/live_cortex_chat.py:175`, and ~25 script sites (`scripts/push_hf_symbiote_ai_v10/v20/v30.py:234/224/217`, `run_symbiote_v1/v2_*`, etc.). Some sites were already `True` (cognitive_bus.py:144, cortex_graft_o2.py:615, tracelab runners) but untouched by this commit.

### #8 Mutable HF branch import — NOT ADDRESSED (at 1352e11)
At 1352e11 both audit scripts fetched Python modules from mutable `main` and imported them at module scope: `scripts/audit_blackfrost_deepseek_v41_cortex.py:50` `DERISKED_REV = "main"`, `:62-71` `_ensure_hf_artifacts()` downloads `dwm.py`/`fp8_codec.py`, `:75-76` `from dwm import ...`; same in `audit_blackfrost_48shard_complete.py:51,70-81`. RCE if upstream repo is swapped. (Fixed by the *later* commit 9aa8c97 — pinned rev + SHA-256 digest verify — which is outside the audited commit.)

### #9 Server auth / SSRF / Gemini key in URL — PARTIAL
Added: Host/Origin CSRF guard (`server/cortex_server.py:1727-1740` `_is_trusted_local_request`, enforced on all do_POST `:2451-2454`) and nosniff/frame/referrer headers (`:1721-1723`). Remaining: SSRF — `base_url` taken from request body and fetched (`:1092,1138,1209`, urlopen `:1080`), no allowlist; Gemini key still pasted into URL query (`:1175` `...generateContent?key={api_key}`, leaks via logs/proxies/referer); Bearer keys sent to arbitrary `base_url` with `Authorization` header (`:1149,1154`) = credential exfil to attacker-chosen host; no request auth beyond "local origin" heuristic (Origin allowed from any localhost port; Host check skipped when header absent).

### #13 Hardcoded jacks paths — PARTIAL
Scrubbed from all tracked text files: `git grep -i "Users.*jacks"` at 1352e11 = 0 hits; worktree-wide grep = 0. But: (a) still fully present in git history (`git log -S "Users/jacks"`: 6+ release commits); (b) the replacement `Path.home() / "PEGASUS/..."`, `".gemini/antigravity/brain/fee48e4e-..."`, `"cx-gpu/..."` reproduces the same personal layout on the maintainer's machine (server/cortex_server.py:296-310, scale35b.py:43-79, ~40 script sites); (c) the new test only scans `evidence/` + `data/` `*.json` (test_security_hardening.py:54-59) — misses scripts/, server/, docs/, js/, html, and history. PDFs still embed author name ("James Jackson") though not local paths.

### #23 Session/export disk write — PARTIAL
`/api/session/export` still writes request-supplied messages to `evidence/sessions/session_<ts>.json` with no body-size cap (`server/cortex_server.py:3002-3017`); forge writes GGUF blobs to `cartridges/cvecs` (`:2846-2854`); capture writes prompt files (`:1352`). Now gated behind the CSRF/Host guard, but unbounded-write/DoS and disk-fill from any local page (any origin on 127.0.0.1:*) remain.

### #24 arg_src eval — FIXED
Old runner did `eval(f"__fn__({arg_src})", {..., "__builtins__": __builtins__})` with full builtins. Now: `arg_src`/`expected_src` AST-audited against the same whitelist (`ncpu_coprocessor.py:453-467`), compiled pre-hook (`:375-376`), evaluated with `SAFE_BUILTINS` only (`:392,395`) inside the armed audit-hook subprocess. Directly regression-tested (test_security_hardening.py:42-47).

### #25 PART_B marker — NOT ADDRESSED
Commit does not touch `cortex_lab/live_cortex_chat.py`. Marker handling unchanged: `:190-192` splits model output on the first literal `"===PART_B==="`; part_b content steers IF_TRUE/IF_FALSE branch substitution (`:198-215`). A bridge/model emitting an early or forged marker controls gating; no binding of the marker to a trusted channel or nonce.

### #26 Crucible fail-open — NOT ADDRESSED
`cortex_lab/crucible.py:111-183`: every check is skipped when its metric is `None`; all-None input yields verdict `PASS` / `approved_for_promotion=True` (`:170-176`). Callers fail open in practice: `server/realtime_hook_server.py:958-990` appends the skill and returns `ok:True` regardless of `gate["verdict"]` (REJECT never blocks mounting); `:1013-1014` issues a passport with `last_kl` defaulting to 0.0 when the skill stack is empty.

### #27 Cartridge forgery — NOT ADDRESSED
`cortex_lab/cartridge.py:56-72`: "signature" is `canonical_sha256` of the doc itself — no secret, no key; `verify_cartridge_dict` only proves self-consistency, so a forged .ctx is trivially re-sealed. Untouched by commit.

### #30 Deadlock (_ENGINE_LOCK reentry) — NOT ADDRESSED
`server/cortex_server.py:309` `_ENGINE_LOCK = threading.Lock()` (non-reentrant). `control_local_engine` holds it (`:607`) and then calls `get_engines_status()` twice inside the critical section (`:624` stop-branch return, `:626-628` start-branch checks), and `get_engines_status` re-acquires the same lock at `:553`. Any start/stop request deadlocks the handler thread permanently. Commit did not touch this.

### #33 XSS sinks — PARTIAL
`escapeHtml` extended to `"`/`'`/backtick in 6 js files (cortex-ac.js:111-115 etc.) and one hot sink fixed (cortex-ac.js:947 `native_name`). Leftovers in cortex-ac.js (113 innerHTML sinks, 64 escapeHtml uses): `:716` `run.prompt_id.toUpperCase()`, `:717` `run.domain` in class attr, `:859-862` `lr.native_name`/`lr.alias`/`lr.source_file`/`lr.dtype` unescaped in trace-box, `:1356+` candidate token paths partially escaped, `:1456` `fType`/`data.*` unescaped. tracelab/observatory use a local `esc()` with mixed coverage (e.g. tracelab.js:324+ mostly escaped; observatory.js:930 `intSel` option values unescaped). No DOM/canvas sinks tested.

### #36 Frontend key exposure — NOT ADDRESSED
Unchanged by commit: API key persisted to `localStorage` under `cortex_ac_provider_v1` (js/cortex-ac.js:3025,3037,4379), rehydrated into the password input (`:1132`), posted to server per request (`:1762,3753,4108`); studio architect key likewise (`cortex-studio.js:1098-1108`). Server-side this feeds the Gemini URL leak (#9). Readable by any script on the page (i.e., any XSS from #33) and by anything with browser profile access.

## What tests/test_security_hardening.py does NOT cover (gap list)

1. **OBP crypto** (#4/#5): no import of `organ_bus_protocol`; no test that tampering with `reported_ood_acc`/`target_compatible_species` invalidates a signature (it doesn't — unsigned fields).
2. **CSRF/Host guard** (#9): `_is_trusted_local_request` untested — no test that a foreign Origin/Host POST is 403, or that missing Host header is accepted.
3. **SSRF / key-in-URL** (#9): no test that `base_url` is constrained or that responses/logs don't contain the key.
4. **XSS** (#33): zero js/DOM tests; escapeHtml extensions untested; unescaped sinks (#33 list above) would pass CI.
5. **torch.load** (#7): no weights_only assertion anywhere.
6. **Second sandbox** (#6): `fp32_sidebranch.execute_safe_python_inproc` and `organ17_sat_csp` eval untested; tests only cover `SandboxedPythonExecCoprocessor`.
7. **Deadlock** (#30): no engine start/stop concurrency test.
8. **Crucible/cartridge/passport** (#26/#27/#5): no test that all-None gate metrics fail closed, or that a re-sealed forged .ctx is rejected.
9. **Path-scrub test scope** (#13): regex `Users[/\\]+jacks` over `evidence/**.json` + `data/**.json` only — scripts/, server/, docs/, html, and git history unscanned; also case-insensitive but would miss e.g. `C:\Users\jacks` written as forward slashes without the literal "jacks" segment variants.
10. **Sandbox layer isolation**: every exploit payload must first pass the AST gate, so the test never proves layer 3 (audit hook) independently; no test of `verify_unit_tests` harness injection (`check(entry_point)` string concat, ncpu_coprocessor.py:594-596), and no CPU/memory DoS test beyond the int-digit and `9**999999` cases.
11. **Ledger test** is integrity-of-record only; it re-computes hashes with default `json.dumps` separators — passes only because the ledger was regenerated by the same commit; it does not detect a *rewritten* history (rewrite + rehash verifies fine), i.e., it tests format, not provenance.

## Counts

| Status | Count | Issues |
|---|---|---|
| FIXED | 1 | #24 |
| PARTIAL | 6 | #5, #6, #9, #13, #23, #33 |
| NOT ADDRESSED | 8 | #4, #7, #8*, #25, #26, #27, #30, #36 |

\* #8 fixed after the audited commit by 9aa8c97 (rev pin + digest verify), not by 1352e11.

Commit claims vs reality: "scrub personal paths" = true for tracked text, false for history + defaults + test scope; "harden 3-layer sandbox" = true for Organ 16 only, sibling sandbox untouched; "close XSS/CSRF surfaces" = CSRF guard real, XSS largely open; "tests/test_security_hardening.py" = covers only sandbox + scrub + ledger format, missing every server-side and crypto-control regression it claims to guard.