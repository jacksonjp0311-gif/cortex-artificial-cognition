# Wave 3 — Social Engineering & Supply-Chain Instructions Audit

Repo: cortex-artificial-cognition @ 1352e11 (static audit, grep/read only, no network)
Date: 2026-12-21 · Auditor: Hermes subagent (adversarial-wave3)

Scope: what the repo tells users to run; what HF repo cards execute on download; package-name
squatting; doc-level trust manipulation; Pages phishing surface; contribution review process.

Note: no `curl | bash` / `wget | sh` patterns found anywhere. No forms, wallet prompts, or
credential-harvesting endpoints found on the Pages site (all `fetch()` targets are relative
`/api/*` on 127.0.0.1). BYOK API keys (OpenAI/Gemini/Anthropic) are accepted by the local
server only; no exfiltration path observed in js/.

---

## F1 — CRITICAL: HF repo cards instruct users to execute bundled code that deserializes checkpoints with `torch.load(weights_only=False)` (arbitrary code execution on download-verify)

Location: `scripts/push_hf_symbiote_ai_v10.py:234` (also v20:224, v30:217,
`push_hf_v60_ncpu_architecture.py:115`); card text embedded in same files.

Evidence (embedded `run_symbiote.py`, shipped inside `unifiedenergy11/SymbioteAI`):

```
# Verify every .pt checkpoint loads cleanly on CPU
pt_files = sorted(ROOT.rglob("*.pt"))
for p in pt_files:
    obj = torch.load(p, map_location="cpu", weights_only=False)
```

And the model card's Quick Start (v1.0, identical pattern in v2.0/v3.0 and CORTEX v6.0):

```
pip install torch numpy huggingface_hub
python -c "from huggingface_hub import snapshot_download; print(snapshot_download('unifiedenergy11/SymbioteAI', revision='v1.0'))"
cd <downloaded_dir>
python run_symbiote.py --verify --inspect --demo
```

CORTEX flagship card (`push_hf_v60_ncpu_architecture.py`): `hf download unifiedenergy11/CORTEX
--revision v6.0 ... && python run_qwen4_cortex_v2.py --verify --inspect` plus `--chat` REPL;
its embedded verify loop uses `torch.load(pt, map_location="cpu", weights_only=False)`.

Impact: `weights_only=False` pickle deserialization of `.pt` files is the classic torch
RCE vector. A compromised/malicious revision of these HF repos (or a repo-account takeover)
gives code execution the moment a user follows the card's own "verification" steps — the
security check IS the exploit path. The MANIFEST_SHA256 check runs *before* the loads but only
detects local tampering; it does not constrain what the pickles can do. No warning anywhere:
grepped all cards/README/docs for warn/caution/untrusted/risk/at-your-own-risk — zero hits
adjacent to these instructions. The word "verify" is used to make execution feel safe.

Remediation: `weights_only=True` everywhere (the repo already does this in
`cortex_lab/cognitive_bus.py:144`, `cortex_graft_o2.py:615`, `portability.py:240`, tracelab —
so the unsafe pattern is localized to the HF push scripts); add an explicit "run bundled code
only if you trust this repo" notice to every HF card; pin card instructions to immutable
commit SHAs, not floating tags.

## F2 — HIGH: Windows "1-click silent install" is a hidden-window, policy-bypass, auto-start, process-killing install pattern

Location: `README.md:72`, `README.md:1085-1100`; `Install-Cortex-AC.cmd`,
`Install-Cortex-AC.ps1`, `Launch-Cortex-Silent.vbs`, `Launch-Cortex-AC.ps1`.

Evidence:

```
Install-Cortex-AC.cmd:  powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0Install-Cortex-AC.ps1"
Launch-Cortex-Silent.vbs: shell.Run "powershell.exe -NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File ... -Silent", 0, False
README.md:72: "Run .\Install-Cortex-AC.ps1 ... Installs a zero-console silent desktop app
 (Launch-Cortex-Silent.vbs auto-starts :8765 + :8766 via pythonw.exe and always opens the newest version)"
```

`Launch-Cortex-AC.ps1` also force-kills any running `python[w].exe` whose command line matches
`cortex_server.py|realtime_hook_server.py` (`Stop-Process -Id ... -Force`) before relaunching.

Impact: the marketing phrase "zero-console silent" describes exactly the behaviors AV/EDR and
security-aware users treat as malware tropes: ExecutionPolicy Bypass, hidden WSH→PowerShell
chaining, `pythonw` background listeners on two ports, Desktop+Start Menu persistence, and
killing other processes. Even if benign, it trains users to click through warnings and normalizes
a persistent unattended local server. Cross-process kill logic can also kill unrelated user
python work if command lines collide.

Remediation: drop Bypass (sign or use `Set-ExecutionPolicy` guidance), show a console or
explicit tray UI instead of hidden windows, make autostart opt-in, and narrow/eliminate the
force-kill of foreign python processes.

## F3 — MEDIUM: GitHub Pages site loads third-party JS from jsDelivr with no SRI integrity

Location: `index.html:2304-2307` (atlas.html similar).

Evidence:

```
<script src="https://cdn.jsdelivr.net/npm/three@0.137.5/build/three.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/three@0.137.5/examples/js/controls/OrbitControls.js"></script>
... (no integrity= attribute anywhere; grep 'integrity=' returns nothing)
```

Impact: the Pages site is the project's front door ("Open Letter", papers, "verified" claims).
Any jsDelivr compromise, CDN DNS hijack, or future unpinned version bump injects arbitrary JS
into the page that renders the trust surface. No phishing forms/wallet prompts exist today,
but the site's authority is trivially hijackable. three@0.137.5 is also years stale.

Remediation: vendor three.js locally (repo already ships `js/`), or add `integrity` +
`crossorigin` SRI hashes and pin exact versions.

## F4 — MEDIUM: package-name squatting / mutable-dependency surface around `cortex-lab`

Location: `pyproject.toml` (`name = "cortex-lab"`, `version = "69.0.0"`, `dependencies = []`);
`docs/whitepaper.html:434`; `requirements-forge.txt`.

Evidence:

```
docs/whitepaper.html:434:  pip install -e .    # Install zero-dependency cortex-lab v15.1.0 CLI
requirements-forge.txt:    torch>=2.2.0 / transformers>=4.46.0 / peft>=0.13.0 ... (all floating >=)
```

No PyPI publish workflow exists (`.github/workflows/` contains only `verify.yml`), and no doc
says "install from PyPI" — installs are `pip install -e .` from the clone. PyPI ownership of
`cortex-lab` could not be checked (offline per task rules). Risk: the name is declared and
presented in install-like phrasing; if unclaimed on PyPI it is squattable, and any future
`pip install cortex-lab` (or a typosquat) would shadow it. Meanwhile every optional-dependency
install uses floating `>=` ranges with no lockfile/hash pinning, so "reproduce our results"
pulls whatever the index serves today.

Remediation: reserve the name on PyPI (or document explicitly "never published to PyPI; always
`pip install -e .` from the verified clone"), add hashes/lockfile for forge extras, and
rephrase whitepaper install snippets to remove index-install ambiguity.

## F5 — MEDIUM: circular self-certification + unverifiable external-authority citations

Location: `README.md` (throughout), `README.md:837` ("Stanford Hazy Research's *Plato's Key*
(Nov 2026)"), `README.md:165,371,385` (`kupitzc/open-research-checks#1`),
`data/external_audits/*.json` (x.com status links), `ETHICS_AND_DUAL_USE.md`.

Evidence:

- The repo's core trust mechanism is `cortex verify`, which checks the repo's *own* JSON
  receipts against its *own* SHA-256 manifest — self-referential; it proves internal
  consistency, not external validity. CI ("CORTEX CPU Verification Suite") then displays a
  green badge as if CI validated the science.
- Third-party validation is routed to a GitHub issue in an unrelated repo
  (`kupitzc/open-research-checks#1`, comment 7717947178) and X posts; "Plato's Key" is
  attributed to "Stanford Hazy Research (Nov 2026)" with no arXiv/URL. None of these can be
  confirmed from the repo alone (and no network was used here).
- Benchmarks labeled "500 canonical official HuggingFace benchmark items" and "N=100"
  CRUXEval splits are presented with `STRONG_PASS`/`100.0%` confidence language at sample
  sizes that cannot support it.

Impact: readers are given the vocabulary of verification ("sealed", "cryptographically
sealed", "pre-registered", "STRONG_PASS") while the actual evidentiary chain is
self-attested plus a few unverifiable third-party pointers. This is doc-level authority
borrowing, whether or not intended.

Remediation: link real DOIs/arXiv IDs or drop named attributions; label `cortex verify`
clearly as an internal-integrity check; state N and confidence intervals next to every
percentage (the repo does this well in some tables, inconsistently elsewhere).

## F6 — LOW: trust-manipulation rhetoric in the "Open Letter" (Pages landing page)

Location: `docs/index.html` (meta description + body).

Evidence:

```
"...billion-dollar labs to question. They handed us a chat box, closed the lid, and asked us to
trust whatever came out. I refused to accept that future."
"...It is proof that ordinary people with integrity, rigor, and open tools can build instruments
that stand shoulder to shoulder with the labs..."
```

Impact: underdog-vs-establishment framing plus "integrity" self-description is classic
trust-me rhetoric; combined with F5 it substitutes narrative for evidence at the exact
moment (landing page) where a skeptical reader forms trust. No urgency/scarcity language
found ("act now" style absent), so this is tone, not coercion.

Remediation: none required for safety; for credibility, lead with reproducible artifacts
rather than manifesto framing.

## F7 — LOW: contribution surface invites third-party code with no review/ownership process; CI executes PR code

Location: `CONTRIBUTING.md`; `.github/workflows/verify.yml`; absence of `CODEOWNERS`,
`SECURITY.md`, issue/PR templates (`.github/` contains only `workflows/verify.yml`).

Evidence:

```
verify.yml (on: pull_request):  pip install --no-deps -e .  &&  cortex info && cortex verify
```

Impact: any PR's `pyproject.toml`/setup is executed by `pip install -e .` in Actions, and the
workflow then runs the PR's own `cortex` CLI — standard GitHub Actions exposure, but there is
no documented human review process, no CODEOWNERS, and no security policy, so a well-crafted
PR (or a compromised maintainer account) has no procedural friction. CONTRIBUTING's
"five rigor rules" are scientific, not security, review.

Remediation: add CODEOWNERS + SECURITY.md, require review before merge, and consider
`pull_request_target`-free CI that does not `pip install -e .` untrusted code (or run PR CI
in a hardened ephemeral runner with no secrets — currently no secrets are referenced, which
limits blast radius).

## F8 — LOW: docs/Pages pages propagate the download-and-execute pattern to a wider audience

Location: `docs/neural-cpu-algebraic-coprocessor.html:263-268`,
`docs/self-growing-modular-intelligence.html:173-179`, `docs/index.html:188`,
`README.md:1108-1112`.

Evidence:

```
docs/neural-cpu-...html:267: hf download unifiedenergy11/CORTEX --revision v6.0 --exclude "*.gguf" --local-dir ./CORTEX-v6.0
docs/neural-cpu-...html:268: cd CORTEX-v6.0 && python run_qwen4_cortex_v2.py --verify --inspect
README.md:1112: pip install -r requirements-forge.txt
README.md:1113: python server/realtime_hook_server.py --port 8766
```

Impact: the same exec-on-download instructions from F1 are replicated across ~6 static Pages
pages (the project's most-linked surface), each framed as "Turnkey Reproduction" / "Zero
GitHub Clone Needed", with no trust caveat. A reader who only ever visits the docs site gets
the dangerous pattern without the repo context. Second local server (`:8766`) doubles the
unattended attack surface described in F2.

Remediation: add a one-line security note to every reproduction block ("only run bundled
scripts from revisions you trust; checkpoints are pickled"); prefer a `--verify` mode that
never deserializes untrusted pickles.

---

## Summary table

| # | Severity | Surface | One-liner |
|---|----------|---------|-----------|
| F1 | CRITICAL | HF cards + bundled run scripts | torch.load(weights_only=False) RCE on card-instructed "verify" |
| F2 | HIGH | Windows installers | Hidden Bypass-PowerShell silent autostart + process kill |
| F3 | MEDIUM | Pages index.html | CDN JS without SRI on the trust landing page |
| F4 | MEDIUM | pyproject/requirements | `cortex-lab` name + floating deps; PyPI ownership unverified |
| F5 | MEDIUM | README/audits | Self-certified "verification" + unverifiable authority citations |
| F6 | LOW | docs/index.html | Underdog "trust me" open-letter rhetoric |
| F7 | LOW | CONTRIBUTING/CI | No review process; CI pip-installs PR code |
| F8 | LOW | docs/*.html | Exec-on-download pattern replicated across Pages |

Negative results (checked, not found): curl|bash patterns; forms/wallet/seed-phrase prompts;
non-local fetch/beacon endpoints in js/; PyPI publish workflow; SECURITY.md/CODEOWNERS;
explicit "untrusted code" warnings anywhere.