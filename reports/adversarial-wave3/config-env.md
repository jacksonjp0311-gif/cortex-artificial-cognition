# Adversarial Wave 3 — Config & Environment Trust Audit
Repo: /var/home/a/code/cortex-upstream @ 1352e11 (static audit only; no code executed)
Scope: every os.environ read, .env handling, CORTEX_* docs vs implementation, runtime config, insecure defaults, config persistence.

## Method
Full-tree grep for `os.environ|getenv|dotenv|CORTEX_*|HF_TOKEN|LLAMA_SERVER_EXE` across *.py/*.sh/*.ps1/*.cmd/*.md; manual read of every hit plus both HTTP servers (server/cortex_server.py, server/realtime_hook_server.py), server/model_adapters.py, cortex_lab/device.py, cortex_lab/scale35b.py, cortex_lab/organ_bus_protocol.py, launch_cortex.sh, pyproject.toml, .gitignore.

## Environment variable inventory (all reads)
| Var | Read at | Security-relevant? | Attacker-influenced in deployment? |
|---|---|---|---|
| CORTEX_HOOK_URL | server/cortex_server.py:48 | YES — SSRF target, proxies /api/v7/weight_mix/* | Only via process env (deploy control) |
| CORTEX_LLAMA_URL | server/cortex_server.py:295; scripts/build_telemetry_and_alignment.py:49 | YES — URL of inference backend | Only via process env |
| CORTEX_APERTURE_EXE | server/cortex_server.py:296-300; cortex_lab/scale35b.py:43-48; scripts/run_qwen4_35b_scale_probe_v20.py:50 | YES — executable later run via subprocess (cortex_server.py:1356-1373) | Only via process env |
| CORTEX_LLAMA_SERVER_EXE | server/cortex_server.py:481; cortex_lab/scale35b.py:55 | YES — executable launched by /api/engines/control start | Only via process env |
| CORTEX_QWEN4_GGUF / CORTEX_QWEN36_35B_GGUF / CORTEX_QWEN38_27B_GGUF | cortex_server.py:301-306, 485-487; scale35b.py:62-79 | Path to model file fed to launched exe | Only via process env |
| CORTEX_LLAMA_COMPLETION_EXE | cortex_lab/scale35b.py:49-53 | YES — executable | Only via process env |
| CORTEX_APERTURE_QWEN4 / CORTEX_APERTURE_QWEN36 / CORTEX_PROMPTS_FILE | scripts/build_telemetry_and_alignment.py:32-47 | Paths (dev script) | Only via process env |
| CORTEX_DEVICE | cortex_lab/device.py:59 | No (device selection, clamped to safe fallbacks) | No |
| LOCALAPPDATA | cortex_lab/cli.py:726 | No — read-only existence check (cmd_doctor) | No |
| HF_TOKEN | scripts/package_v53_hf_release.py:134 | Secret — passed to HfApi (upload script) | No |
| LLAMA_SERVER_EXE | scripts/push_hf_v21_live_chat.py:91, push_hf_v30_self_growing.py:119, push_hf_v40_external_bbh.py:122, push_hf_v50_full_bbh27.py:124, push_hf_v60_ncpu_architecture.py:124 | YES — executable, exists()-checked then run | Only via process env |
| CORTEX_PORT | launch_cortex.sh:8 | Bind port only; host hardcoded 127.0.0.1 | No |
| HF_HUB_OFFLINE / TRANSFORMERS_OFFLINE / HF_HUB_DISABLE_XET / HF_HUB_ENABLE_HF_TRANSFER | ~50 scripts/run_v*.py | Set by the repo itself, not read for trust | No |

Conclusion (1): no env var is reachable from a network request; all require process-env control, which is already code-execution-level trust in this local-first design. The real risk class is that env-controlled *executable paths* are launched with no allowlist/integrity check (see finding 2).

## (2) .env handling
No dotenv anywhere: `grep -rniE 'dotenv|load_env'` → zero hits in *.py/*.toml/*.md/*.sh/*.js. `.env` appears only in .gitignore (line ~30). Nothing reads a .env file; config comes exclusively from process environment and argparse flags.

## (3) CORTEX_* documented vs implemented
ZERO of the 15 CORTEX_* env vars are documented in README.md, docs/, or CONTRIBUTING.md (grep confirms only paper-PDF filenames match "CORTEX_"). CORTEX_PORT is consumed by launch_cortex.sh but undocumented. Undocumented env knobs that pick executables/URLs is an operability + audit gap (finding 7).

## (4) Config files that change runtime behavior
- pyproject.toml: build metadata + optional-dependency groups only; no runtime behavior switch; [project.scripts] cortex = cortex_lab.cli:main. Safe.
- No JSON config file is loaded as configuration. data/*.json are *data/evidence* read at runtime (e.g. cortex_server.py reads data/recorded_telemetry.json, data/verbal_l19_probe_v22.json at :2802); they influence outputs but are hash-receipted artifacts, not trust settings.
- server/realtime_hook_server.py:352 reads data/forge_models/*/adapter_config.json (training artifact, not security config).

## (5) Defaults enumerated — safety
| Default | Value | Safe? |
|---|---|---|
| cortex_server --host/--port | 127.0.0.1:8765 (cortex_server.py:3386-3387) | YES — loopback |
| realtime_hook_server --host/--port/--model/--device | 127.0.0.1:8766, Qwen/Qwen2.5-0.5B-Instruct, auto (realtime_hook_server.py:1217-1220) | Bind safe; see finding 3 for auth |
| launch_cortex.sh | PORT=${CORTEX_PORT:-8765}, exec ... --host 127.0.0.1 | YES |
| CORTEX_HOOK_URL / CORTEX_LLAMA_URL | http://127.0.0.1:8766 / http://127.0.0.1:8082 | YES (loopback defaults) |
| APERTURE_EXE / exe / GGUF fallbacks | Hardcoded personal paths under ~/Documents/Codex/... and ~/PEGASUS/... (cortex_server.py:296-306,481-487; scale35b.py:43-79) | Not a vuln per se; fails closed (existence checks) but leaks author layout and silently uses whatever file exists at those paths |
| _is_trusted_local_request | Host must be 127.0.0.1/localhost/[::1]; Origin must be http://127.0.0.1*|http://localhost* or absent/'null' (cortex_server.py:1727-1738) | Partial — see finding 5 |
| FORGE_ENV_PYTHON | REPO_ROOT/.forge-env/Scripts/python.exe, fixed (cortex_server.py:62) | Safe path-wise; Windows-only assumption |
| No debug mode, no CORS headers, no 0.0.0.0 bind anywhere | — | Confirmed by grep |
| organ_bus OBP HTTP server | host=127.0.0.1, port=0 (organ_bus_protocol.py:262) | Safe |

## (6) Config/artifacts written back to disk (attacker-reachable via localhost API)
- POST /api/frontiers/forge_cvec → writes cartridges/cvecs/cortex_{preset}_{tag}_a{alpha}.gguf (cortex_server.py:2844-2853). tag is sanitized to [A-Za-z0-9_-], preset falls back to default dict; filename traversal is blocked. Unbounded count of files (no cap) — minor disk-exhaustion vector.
- POST /api/session/export → writes evidence/sessions/session_<ts>.json with request body content (cortex_server.py:3002-3024). Filename timestamped, content attacker-chosen but JSON-serialized; no traversal.
- Hook server /studio/bake_export → model.save_pretrained into models_forged/<sanitized>/ (realtime_hook_server.py:1005-1012); name sanitized.
- Forge config (neural_forge.py:431-441) is request-settable but clamped (lr<=0.1, weight_decay<=0.5, etc.) and in-memory only.
None of these write *trust* settings back to disk; no persistence of attacker-chosen security config found.
## Findings (severity ordered)

### F1 — HIGH: Env-var-selected executables are launched with no allowlist or integrity check
- file:line: server/cortex_server.py:296-300, 480-490, 641-653, 1356-1373; cortex_lab/scale35b.py:43-79, 337, 418
- issue: CORTEX_APERTURE_EXE, CORTEX_LLAMA_SERVER_EXE, CORTEX_LLAMA_COMPLETION_EXE and GGUF paths select binaries that the server *executes* (via /api/engines/control start, and live capture). The docstring at :601 claims "allowlisted subprocesses" but the only allowlist is the engine-name tuple `("llama_35b", "pytorch_hooks")` (:602); the binary path itself is trusted purely from env/home-dir, with an `exists()` check and nothing else (no signature, no hash pin, no path confinement).
- evidence: `cmd = [str(exe), "-m", str(gguf), "--host", "127.0.0.1", ...]` (:641-647) then `subprocess.Popen(cmd, ...)` (:653); `subprocess.run([str(APERTURE_EXE), "capture", "--gguf", str(QWEN4_SHARD1), ...])` (:1356-1362).
- impact: On any deployment where the process env is writable by a lower-privileged principal (shared box, CI, container with injected env,恶意 .bashrc), arbitrary code execution at the next engine start / live capture. Also a persistence vector: whoever controls the env controls what runs as this user.
- remediation: Pin expected SHA-256 for each executable/model (receipts already exist in this repo's style); resolve exe paths only from a fixed config dir; refuse env override in production; log resolved paths.

### F2 — HIGH: realtime_hook_server (:8766) has zero authentication and zero CSRF/origin protection; accepts arbitrary model_id
- file:line: server/realtime_hook_server.py:1091-1098, 579-605, 1216-1225; spawned unauthenticated by server/cortex_server.py:662-663
- issue: `do_POST` parses any JSON body and dispatches `/studio/switch_model` → `ENGINE.studio_switch_model(str(req.get("model_id", ...)))` → `AutoModelForCausalLM.from_pretrained(model_id)` with no Host/Origin check (unlike cortex_server's `_is_trusted_local_request`), no token, no content-type gate. No preflight is needed for a `text/plain` fetch, so any webpage in any browser can drive it.
- evidence: `if self.path.startswith("/studio/switch_model"): self._send(ENGINE.studio_switch_model(str(req.get("model_id", "Qwen/Qwen2.5-0.5B-Instruct"))))` (:1096-1098); `self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(self.device)` (:599).
- impact: Browser-based attacker (or any local process) can force-download and load an arbitrary HF repo/model (supply-chain / arbitrary-weight code execution surface via transformers trust_remote_data paths, disk/RAM exhaustion), trigger training jobs, and export forged checkpoints (`/studio/bake_export`, :1005). cortex_server explicitly hardened its own POSTs (:2451-2452) but the child it spawns is wide open on the same loopback.
- remediation: Port the `_is_trusted_local_request` Host/Origin guard into HookHandler; require a shared secret header issued by cortex_server when it spawns the hook server; allowlist model_ids.

### F3 — MEDIUM: Server-side request forgery via request-supplied base_url + provider key relay
- file:line: server/cortex_server.py:1090-1093, 1138-1154, 1175, 1206-1227; server/model_adapters.py:196-232
- issue: `handle_harness_chat` takes `base_url` verbatim from the request and makes the *server* issue the HTTP call to it (`urllib.request.urlopen`), attaching the caller-supplied `api_key` as `Authorization: Bearer`. Gemini path interpolates the key into the URL query and the model name into the URL path without encoding.
- evidence: `base_url = str(req.get("base_url", "")).strip().rstrip("/")` (:1092); `endpoint = (base_url or "https://api.openai.com/v1") + "/chat/completions"` (:1138); `endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{mdl}:generateContent?key={api_key}"` (:1175).
- impact: Any client that can reach the localhost API (see F2/F5 for browser-reachable paths) can pivot the server into internal networks / cloud metadata endpoints (SSRF), and keys placed in URLs leak via proxies/logs. Unbounded outbound requests = amplification.
- remediation: Allowlist provider hosts/schemes; reject private/link-local ranges unless explicitly enabled; never put keys in query strings; percent-encode path components.

### F4 — MEDIUM: CSRF guard has header-absent and 'null'-origin bypasses
- file:line: server/cortex_server.py:1727-1738, 2451-2452
- issue: `_is_trusted_local_request` only checks Host `if host:` and only checks Origin when present and not "null". A request with no Host header (non-browser raw sockets are trivially fine, but also some embedded webviews/proxies strip it) or a sandboxed-iframe/page with `Origin: null` passes the check and can hit every state-changing POST (/api/engines/control start, /api/forge/*, /api/session/export).
- evidence: `if host: ... return False` / `if origin and origin != "null": ...` (:1730-1737) — absence of either header is treated as trusted.
- impact: Drive-by browser attack surface against the "local-first" server beyond the intended same-origin apps; combined with F1's engine-start it means a null-origin page could trigger subprocess launches (paths still env-fixed, but arbitrary GGUF load + process spawn).
- remediation: Require a non-null Origin allowlist match OR a per-session token header for all mutating endpoints; reject requests missing Host on HTTP/1.1.

### F5 — MEDIUM: Hardcoded author-specific fallback paths shipped as defaults; commit claims scrub
- file:line: server/cortex_server.py:296-300, 481-487; cortex_lab/scale35b.py:43-79; scripts/build_telemetry_and_alignment.py:32-47; HEAD commit message "security: scrub personal local paths"
- issue: Defaults still embed `~/Documents/Codex/2026-12-06/here-is-the-prompt-you-can/work/aperture-env/Scripts/aperture.exe`, `~/PEGASUS/runtime/llama-qwen4-b12977/llama-server.exe`, etc. Code paths use these without erroring when absent-but-replaced: `_discover_llama_assets` takes the *first existing* candidate (:489-490), so any file an attacker can plant at those user-writable paths is silently adopted and executed (F1).
- evidence: `Path(os.environ.get("CORTEX_LLAMA_SERVER_EXE", str(Path.home() / "PEGASUS/runtime/llama-qwen4-b12977/llama-server.exe")))` (:481); `exe = next((p for p in exe_cands if p.exists()), None)` (:489).
- impact: Information disclosure of author layout; on a shared/multi-user machine, a low-priv user who can write into the victim's home dir gets their binary auto-launched by the victim's CORTEX server. Scrub claim in 1352e11 is only partially true.
- remediation: Fail closed when no explicit config is present; require env/config to name assets; never auto-execute by path-existence alone.

### F6 — LOW: Undocumented env surface (15 vars, none in docs)
- file:line: README.md / docs/ / CONTRIBUTING.md (zero matches for CORTEX_* env vars); implemented in server/cortex_server.py, cortex_lab/device.py, cortex_lab/scale35b.py, launch_cortex.sh:8, scripts/*
- issue: CORTEX_HOOK_URL, CORTEX_LLAMA_URL, CORTEX_APERTURE_EXE, CORTEX_LLAMA_SERVER_EXE, CORTEX_LLAMA_COMPLETION_EXE, CORTEX_QWEN4_GGUF, CORTEX_QWEN36_35B_GGUF, CORTEX_QWEN38_27B_GGUF, CORTEX_DEVICE, CORTEX_PORT, CORTEX_APERTURE_QWEN4/QWEN36, CORTEX_PROMPTS_FILE, LLAMA_SERVER_EXE, HF_TOKEN — none documented anywhere; CORTEX_PORT is consumed by the launcher but absent from README.
- impact: Operators cannot audit what their environment changes; security review of deployments is guesswork; shadow-config drift.
- remediation: Add an env-var table to README/CONTRIBUTING; mark which vars affect executables/URLs.

### F7 — LOW: Unbounded attacker-reachable disk writes via localhost API
- file:line: server/cortex_server.py:2844-2853 (forge_cvec), 3002-3024 (session/export); server/realtime_hook_server.py:1005-1012 (bake_export)
- issue: Each POST writes a new file (GGUF cartridge / session receipt / full model snapshot) with no quota, rate limit, or dedup; filenames are sanitized (`isalnum or "_-"`, :2788; `safe` sanitize, hook :1007) so no traversal, but count/size are unbounded (bake_export writes an entire model checkpoint per call).
- evidence: `out_file = out_dir / f"cortex_{preset}_{tag}_a{alpha:+.2f}.gguf"...` (:2847); `self.model.save_pretrained(str(out_dir))` (hook :1010).
- impact: Local disk exhaustion by any client that passes the CSRF guard (or via F2 on :8766 with no guard at all).
- remediation: Cap sessions/cartridges per process lifetime; require auth on export endpoints.

### F8 — INFO: In-memory forge config is request-settable but clamped (safe by design)
- file:line: server/neural_forge.py:431-441; server/realtime_hook_server.py:1033-1046
- issue: Training hyperparams (lr, weight_decay, channel_dropout, noise_sigma, target_layers, steps, d_model...) come from request bodies, but every value is min/max-clamped and nothing is persisted to a config file; runtime behavior is not changed by writing these back (no config file is re-read).
- evidence: `self.config["lr"] = max(0.0005, min(float(req["lr"]), 0.1))` (:431).
- impact: None beyond compute burn; listed to close scope item (6): no path where attacker-chosen *settings* persist and are re-trusted on restart.

## Scope answers (summary)
1. Env vars: 18 distinct reads enumerated above; 8 are security-relevant (executables ×5, URLs ×2, secret ×1); none reachable from network input — all require process-env control.
2. .env: no dotenv, nothing reads .env; .gitignore lists it but no loader exists.
3. CORTEX_* docs vs impl: 15 implemented, 0 documented.
4. Config files: pyproject.toml is build-only; no runtime JSON config; data/*.json are hash-receipted artifacts.
5. Defaults: all binds 127.0.0.1, no debug flag, no CORS headers, no 0.0.0.0 anywhere; insecure-adjacent defaults are the personal-path exe fallbacks (F5) and the unauthenticated hook server (F2).
6. Config persistence: attacker-reachable writes exist (F7) but none persist security-relevant settings; no re-read of written config found.
