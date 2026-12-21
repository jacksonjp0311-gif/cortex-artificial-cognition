# Resource-Exhaustion & Availability Audit — Wave 3
Repo: `/var/home/a/code/cortex-upstream` (clone @ 1352e11) · Date: 2026-12-21 · Method: static grep/read only (no execution).

Threat-model note used for ranking: `cortex_server.py:1727 _is_trusted_local_request()` only checks the `Host` header and rejects `Origin` headers — but **skips the check entirely when `Origin` is absent or equal to `"null"`** (`:1735 if origin and origin != "null":`). A sandboxed iframe / `file://` page on any website can therefore CSRF every POST endpoint (simple `text/plain` body needs no preflight; the server ignores Content-Type and just `json.loads` the body). `do_GET` (`:1749`) has **no** trust check at all. So "repeatable by a low-privilege/CSRF caller" = yes for essentially every finding below; any local process can also hit them directly.

---

## F1 — HIGH — `server/cortex_server.py:3214-3219` + `cortex_lab/live_recorder.py:116-122,170-192` — Unbounded RAM: recording cache bounds are caller-supplied

**Issue:** `/api/observatory/record/start` takes `max_summary_events` and `max_vector_cache_entries` straight from the request body. `BoundedCaptureSession.__init__` validates only `>= 1` — no upper bound. Each subsequent `/api/observatory/record/event` stores attacker-chosen `full_vectors` (up to ~256 KB of floats per event, body cap `:2508`) as `"values": v_list` under a cache that can now be 10^9 entries.

**Evidence:**
```python
# cortex_server.py:3217
max_summary_events=int(req.get("max_summary_events", 128)),
max_vector_cache_entries=int(req.get("max_vector_cache_entries", 64)),
# live_recorder.py:116
if max_summary_events < 1 or max_vector_cache_entries < 1:
    raise ValueError("Cache bounds must be >= 1")
# live_recorder.py:186-192
self._vectors[key] = {"step": ..., "values": v_list, ...}
```
**Impact:** 8 sessions (`max_sessions=8`) × unbounded entries × ~256 KB/event = arbitrary RAM exhaustion. CSRF-triggerable, one request to arm, then a loop of `record/event`. Server OOM-kills → whole dashboard dies.

**Remediation:** Clamp both bounds server-side (e.g. `min(int(...), 4096)` / `min(int(...), 256)`), and cap per-vector length at `selected_layers`-derived dims before storing.

---

## F2 — HIGH — `server/cortex_server.py:476,1333,1448` (+`:1346,1371`) — `_LIVE_CAPTURE_CACHE` never evicted; each miss serializes a 180 s subprocess under a global lock

**Issue:** `/api/capture/prompt` caches every distinct prompt's 40-layer capture (per-layer `channel_l2`/`channel_rms` lists + 64-bin heatmap + layer records — hundreds of KB) into a module-level dict that is **never pruned** (contrast `_JSON_CACHE`, which caps at 64 at `:871`). Cache key = sha256 of prompt, so every unique prompt is a new entry. Misses run `APERTURE_EXE capture` with `timeout=180` while holding `_CAPTURE_LOCK` (`:1346`), serializing all captures process-wide.

**Evidence:**
```python
476: _LIVE_CAPTURE_CACHE: dict[str, dict[str, Any]] = {}
1448:            _LIVE_CAPTURE_CACHE[prompt_key] = result
1371:                timeout=180,
```
**Impact:** Unique-prompt POSTs (CSRF-able) grow RAM without bound and each burns up to 180 s of a globally-locked worker + a 35B-model subprocess. A modest loop (1 prompt/sec for an hour) both exhausts memory and keeps the capture path permanently saturated.

**Remediation:** LRU-cap `_LIVE_CAPTURE_CACHE` (like `_JSON_CACHE`), drop the global lock or bound queue depth, and reject prompt batches before spawning the subprocess.

---

## F3 — HIGH — `server/cortex_server.py:3390`, `server/realtime_hook_server.py:1223` — Thread-per-request servers with no concurrency cap, no socket read timeout, and 90–360 s blocking handlers

**Issue:** Both servers are `ThreadingHTTPServer` (one OS thread per connection, unlimited). Handler threads block on: upstream proxies with `timeout=360.0` (`/api/studio/*`, `:2920`), `timeout=120.0` (`:2618`), SSE streams holding `urlopen(..., timeout=90.0)` (`:2371`), and the 180 s capture lock (F2). `BaseHTTPRequestHandler.timeout` is never set, so `rfile.read` can block forever (slowloris). The hook server additionally serializes every studio op behind one `ENGINE._lock` (`realtime_hook_server.py:93`), so queued threads pile up behind a single slow `/studio/mri` or `/studio/kfac/teach`.

**Evidence:**
```python
3390:    server = ThreadingHTTPServer((args.host, args.port), CortexRequestHandler)
2920:                out = http_json(f"{HOOK_SERVER_URL}{sub}", req, timeout=360.0)
1223:    srv = ThreadingHTTPServer((args.host, args.port), HookHandler)
```
**Impact:** ~50–100 concurrent slow/held connections exhaust threads/FDs and (via the shared engine locks) freeze every other feature. No authentication required at the network level; CSRF (Origin:null) works from a browser. Combined with wave-2 F1 (`_ENGINE_LOCK` self-deadlock), blocked threads never die, so the exhaustion is permanent until restart.

**Remediation:** Set `handler.timeout`, bound concurrency (semaphore or threaded-WSGI with pool), shorten proxy timeouts, and make the deadlock in wave-2 F1 an RLock.

---

## F4 — HIGH — `server/cortex_server.py:600-665` + `:2518` — Engine control spawns heavyweight model processes with no resource check; combined with the wave-2 deadlock it is also a permanent DoS

**Issue:** `/api/engines/control` → `control_local_engine()` `Popen`s `llama-server.exe -ngl 99` (a ~35B Q4 GGUF, line 643-653) or the PyTorch hook server (`:662-664`) with **no VRAM/RAM check and no rate limit**. The only guard is `get_engines_status()["online"]`, which is port-probe based. Worse, every path then calls `get_engines_status()` **while holding `_ENGINE_LOCK`** (`:626,629,631,633`) — the same non-reentrant lock `get_engines_status` takes at `:553` — so the first request deadlocks its thread holding the lock (wave-2 F1), and the engine registry can never be updated or stopped again.

**Evidence:**
```python
648:                "-ngl", "99",
653:            proc = subprocess.Popen(cmd, cwd=str(exe.parent), stdout=subprocess.DEVNULL, ...)
607:    with _ENGINE_LOCK:
626:            return {"status": "stopped", ..., "engines": get_engines_status()["engines"]}
629:        cur = get_engines_status()["engines"][engine]
```
**Impact:** (a) If the deadlock is fixed, a CSRF/local caller can still start/stop the 35B engine on demand — repeatedly OOM-ing the GPU/host (two 35B loads, or a load during another job). (b) As-is, one request bricks engine control forever (thread leak + lock held). Also `stop` runs `taskkill /T /F` on whatever listens on the port (`:520-540`) — a caller can kill unrelated processes squatting 8082/8766.

**GPU contention:** nothing in the start path checks free resources — `cortex_lab/device.py:54 resolve_torch_device()` reads `props.total_memory` for the status banner but never queries free VRAM before `AutoModelForCausalLM.from_pretrained(...)` (`realtime_hook_server.py:79,599`) or `llama-server -ngl 99`. `/api/studio/switch_model` (`realtime_hook_server.py:579-599`) lets a caller `del self.model` and load an arbitrary catalog model under the engine lock; two overlapping 35B-class loads (or a load while the arena job of F6 is running) OOM the GPU with no guard.

**Remediation:** RLock or unlocked status helper; require free-VRAM probe before start; rate-limit start/stop; drop `taskkill` of foreign PIDs.

---

## F5 — MEDIUM-HIGH — `server/cortex_server.py:2782-2855` (`/api/frontiers/forge_cvec`) + `server/realtime_hook_server.py:810,1008-1011,450-497` — Repeated disk writes with no quota

**Issue:** Three uncapped write paths, all CSRF-reachable:
1. `forge_cvec` writes `cartridges/cvecs/cortex_{preset}_{tag}_a{alpha}.gguf`. `tag` is sanitized but `alpha` is a free float and `preset`/`name` vary → **unbounded distinct filenames**, ~8–40 KB each, never garbage-collected.
2. `studio_forge_cartridge` writes `cartridges/{cid}.ctx` per request (`realtime_hook_server.py:810`) — unbounded new cartridge files (each also triggers `_reload_studio_cartridges`, re-reading all of them — `:812`, `:836`).
3. `studio_bake_export` / `fold_and_export` call `model.save_pretrained()` into `models_forged/` and `data/forge_models/` (`:1010`, `:496`) — multi-GB safetensors per export; `export_name` is free-form so each call can create a new directory. `genesis/train` trains and saves too (`:1031-1047`).

**Evidence:**
```python
2847:                out_file = out_dir / f"cortex_{preset}_{tag}_a{alpha:+.2f}.gguf"
2848:                with out_file.open("wb") as f:
810:            out_path = CARTRIDGE_DIR / f"{cid}.ctx"
1010:            self.model.save_pretrained(str(out_dir))
```
**Impact:** Disk exhaustion (repo dir / evidence dir) by a looping CSRF caller; also amplifies F3 because `_reload_studio_cartridges` makes every subsequent cartridge op slower as the directory grows. `/api/session/export` (`:3002-3017`) additionally writes one file per POST into `evidence/sessions/` with the full request body embedded — unbounded count and unbounded per-file size (body ≤256 KB, but `messages` is re-serialized with `indent=2`).

**Remediation:** Per-directory quotas + LRU eviction, dedupe by content hash (skip write if identical), and reject duplicate exports within a cooldown.

---

## F6 — MEDIUM — `server/cortex_server.py:2603` + `:100-154` — Unbounded/long-lived subprocess spawns on the request path

**Issue:** `/api/forge/arena/compare` runs `subprocess.run([FORGE_ENV_PYTHON, lora_arena.py, ...], timeout=120)` **synchronously in the handler thread** — one PyTorch 0.5B load + generation per request, no pool, no concurrency limit. `/api/forge/lora/run` spawns a background training thread per call, guarded only by a single-slot `_LORA_JOB` dict (`:102-104`): the guard prevents a second *concurrent* job but the worker thread is a fresh daemon thread each time and the spawned `train_lora_forge.py` process has no timeout at all (`:121-137` — `proc.wait()` with no limit, log tail capped at 18 lines but the process can run forever).

**Evidence:**
```python
2603:                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, ...)
121:            proc = subprocess.Popen([str(FORGE_ENV_PYTHON), ...train_lora_forge.py], stdout=PIPE, ...)
137:            rc = proc.wait()
```
**Impact:** Repeated arena requests tie up handler threads for 120 s each (×N concurrent) and load the GPU repeatedly; the forge job can pin CPU/GPU indefinitely with no kill path exposed (no cancel endpoint).

**Remediation:** Cap concurrent forge subprocesses (semaphore), add a wall-clock timeout + terminate path for the training job, and move arena generation behind a queue.

---

## F7 — MEDIUM — `server/cortex_server.py:311,877-885` — `_SHA_CACHE` unbounded (and re-reads whole files)

**Issue:** `_JSON_CACHE` is capped at 64 entries (`:871-872`) but `_SHA_CACHE` has **no cap**: `file_sha256_cached` inserts one entry per distinct `Path` ever hashed and never evicts. The hashed paths are mostly fixed data files, so growth is slow — but `/api/portability/verify_bundle` (`:3320-3329`) accepts an arbitrary `bundle_path` and the health/replay routes hash arbitrary `DATA_DIR`/`EVIDENCE_DIR` files; any path that changes mtime/size re-reads the **entire file** (`path.read_bytes()`, `:883`) with no size guard — e.g. a multi-GB telemetry or GGUF-adjacent file hashed on every `/api/health` poll.

**Evidence:**
```python
311: _SHA_CACHE: dict[Path, tuple[int, int, str]] = {}
883:    digest = sha256_bytes(path.read_bytes())
884:    _SHA_CACHE[path] = (key[0], key[1], digest)
```
**Impact:** Slow memory growth plus repeated full-file reads (I/O + transient RAM = file size) on unauthenticated GET endpoints (`do_GET` has no trust check). Low-privilege but repeatable.

**Remediation:** Cap `_SHA_CACHE` like `_JSON_CACHE`; stream-hash instead of `read_bytes()`; skip hashing files above a size threshold.

---

## F8 — LOW-MEDIUM — `server/cortex_server.py:2629-2648` (`/api/frontiers/odd_even_audit`) — Unbounded input arrays, CPU burn, no length cap

**Issue:** `m0/m_pos/m_neg/j_v` are read as unbounded float lists (body ≤256 KB ⇒ ~30k floats each, 4 arrays). `decompose_odd_even_response` (`cortex_lab/causal_audit.py:294`) is O(n) numpy per call, so this is not catastrophic, but there is **no maximum length** and no timeout: the work runs inline in the handler thread and the result is echoed at size proportional to input. Repeated POSTs are a steady CPU amplifier on the shared handler pool.

**Evidence:**
```python
2632:                m0 = [float(x) for x in req.get("m0", [])]
2636:                if not m0 or len({len(m0), len(mp), len(mn), len(jv)}) != 1:
```
**Impact:** Mild CPU/DoS amplifier; CSRF-repeatable. (Contrast: `/api/tracelab/reason` *does* cap input at 8000 chars, `:3275` — the pattern exists but wasn't applied here.)

**Remediation:** Cap array length (e.g. 4096) before entering the numeric routines; reuse the tracelab-style length guard.

---

## Notes / non-findings
- Request body caps exist and are reasonable: 256 KB (`:2508`), 512 KB hook server (`realtime_hook_server.py:1094`).
- `max_tokens`/`steps`/`rank` params are generally clamped (`neural_forge.py:428`, `realtime_hook_server.py:1189,1205`) — the gaps are the cache bounds (F1), the capture cache (F2), and the write paths (F5).
- `LiveRecordingRegistry` session count is bounded (8) — the flaw is per-session bounds being caller-controlled (F1), not session count.
- `_LORA_JOB["log_tail"]` is capped at 18 lines (`:135`) — fine.
