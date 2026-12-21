# Wave 3 — Git-History Forensics: cortex-artificial-cognition

Repo: `/var/home/a/code/cortex-upstream` (fresh clone of jacksonjp0311-gif/cortex-artificial-cognition @ 1352e11)
Method: static only. All 2,837 objects (`git rev-list --objects --all`): 1,967 blobs scanned byte-for-byte via `cat-file --batch`; 107 commits; 55 tags; refs = main + origin + fork branch. `git fsck --full` clean; no dangling, no stash, no notes, no reflog beyond clone. No repo code executed, no network.

---

## F1 — HIGH — Incomplete secret/PII scrub: personal Windows paths persist in history
**Ref:** HEAD `1352e11` ("security: scrub personal local paths…") and all ancestors up to `ed49474`.
**Issue:** The HEAD commit removed 165 occurrences / 83 distinct `C:\Users\<…>` and `C:/Users/<…>` strings from the working tree, but the scrub is history-local: every earlier blob still contains them. Whole-object-stream scan finds **382 occurrences** (319× `C:\Use…`, 41× `C:\\Us…`, 22× `C:/Use…`), including in the immediate parent `ed49474` (`cortex_lab/scale35b.py`, `server/cortex_server.py`, `scripts/build_rosetta_balanced_v3.py`, `scripts/run_qwen4_35b_scale_probe_v20.py`, `scripts/run_v53_loop*.py`, and more). Username dir begins `jac…` (redacted).
**Evidence (redacted):** `ed49474:cortex_lab/scale35b.py` contains `C:\Use…` (len 107), also `C:\Use…` (len 70); grep -F of the exact removed string hits 4+ files in the parent tree.
**Impact:** Owner's real Windows username + local directory layout (project structure, drive layout) is public via clone; scrub gave false sense of remediation. Any secret that ever lived under those paths is likewise only "removed", not erased.
**Remediation:** Rewrite history (`git filter-repo --replace-text` / BFG) over all 107 commits + 55 tags, force-push, invalidate forks/clones; or accept and document. Do not rely on forward-only scrub.

## F2 — MEDIUM — Personal Gmail address exposed in history
**Ref:** `2bc638a` ("Initial commit", 2026-07-11, committed via GitHub web-UI `noreply@github.com`) and `0084ddd` ("Rewrite README as a professional project brief", 2026-08-19).
**Issue:** Author email `jacksonjp03…@gmail.com` (redacted) is the owner's real personal address, not a noreply placeholder. Same handle as the GitHub account (`jacksonjp0311-gif`) and LICENSE copyright holder "James Jackson".
**Impact:** Enables OSINT correlation (email→account→other repos); persistent in every clone. Low direct severity but irreversible without history rewrite.
**Remediation:** Fold into F1 rewrite (replace with `jacksonjp0311-gif@users.noreply.github.com`); otherwise document acceptance.

## F3 — MEDIUM — Foreign identity + unreviewed external code on non-main branch
**Ref:** commit `9aa8c97` (2026-12-21 11:55 -0600) on `security/pin-hf-audit-code-and-ignore-reports`, present as local branch and `remotes/fork/…`; remote `fork` = `https://github.com/awdemos/cortex-artificial-cognition.git` (added to this clone **during** the audit window — not present at clone time; I did not create it).
**Issue:** Author/committer `awdemos <awdemos@users.noreply.github.com>` is a **different human** than the LICENSE owner. Commit hardens third-party "Blackfrost" audit scripts (`scripts/audit_blackfrost_48shard_complete.py`, `scripts/audit_blackfrost_deepseek_v41_cortex.py`) by pinning `DERISKED_REV` to `aa41973` + sha256-verifying `dwm.py`/`fp8_codec.py` before import, and adds `.env`/`reports/`/`.netrc` to `.gitignore` ("closes #8 RCE vector", "#21").
**Evidence:** `9aa8c97` diff: 3 files, +45/−2; not an ancestor of main.
**Impact:** Untrusted third-party code entering the tree; the security fix (gitignore hygiene) exists only on this branch, so main remains exposed (see F4). Fork-branch commits should be treated as attacker-plausible until reviewed.
**Remediation:** Review `9aa8c97` before merging; verify the pinned rev/digests against upstream Blackfrost independently; decide provenance policy for `awdemos` contributions.

## F4 — LOW — main's `.gitignore` lacks `.env`, `.netrc`, `reports/`
**Ref:** `main:.gitignore` vs `9aa8c97:.gitignore`.
**Issue:** The fork branch adds exactly these three ignores; main does not have them. Repo actively handles HF tokens (`HF_TOKEN` env reads in `publish_to_hf.py`) and audit reports; a `.env` or `reports/` commit on main is one `git add -A` away.
**Impact:** Elevated risk of future credential commit; consistent with F3's "closes #21".
**Remediation:** Cherry-pick the `.gitignore` hunk onto main (do not wait for full F3 review).

## F5 — INFO (negative result) — No credentials anywhere in history
**Scope:** all 1,967 blobs across all refs + full object stream, regex sweep for `hf_`, `sk-`, `ghp_`, `github_pat_`, `AKIA`, `xox*`, PEM `BEGIN … PRIVATE KEY`, JWT `eyJ…`, `AIza`, `glpat-`, `npm_`, SSH keys, `api_key=/password=/token=/secret=` assignments.
**Result:** **Zero** credential-format matches. The only 35 `token=` hits are `tokenizer.eos_token` / `tok_*.eos_token` (HuggingFace tokenizer variables — false positives). `HF_TOKEN` (4×) and `ANTHROPIC*` (619×) appear only as `os.environ.get("HF_TOKEN")` reads and docs ("set HF_TOKEN env var"). No `.env`/`.netrc`/keytab/wallet/keystore file was ever tracked (951 distinct paths ever tracked; filename sweep clean). No internal/localhost URL beyond `127.0.0.1` dev servers in docs/scripts.
**Note:** clean history ≠ safe history — see F1/F2 (PII, not secrets).

## F6 — INFO — Identity inventory (4 identities / 107 commits)
| Count | Identity | Class |
|---|---|---|
| 103 | James Jackson `<local@cortex.research>` | placeholder domain, machine-local git config (author=committer on all) |
| 2 | James Jackson `<jacksonjp0311-gif@users.noreply.github.com>` | GitHub noreply (CLI/web) |
| 2 | James Jackson `<jacksonjp03…@gmail.com>` | **real personal email** (see F2); one committed via web-UI (`GitHub <noreply@github.com>` committer) |
| 1 | awdemos `<awdemos@users.noreply.github.com>` | **different human** (see F3) |

Timeline: 2026-07-11 → 2026-12-21. Only 1 commit with author≠committer timestamp (HEAD, 21s drift — normal amend/commit gap). No tag-only orphan commits, no fsck corruption, no dangling objects → **no force-push/rewrite detectable from this clone** (upstream force-pushes would be invisible here; tag-number gaps hint at churn, see F7).

## F7 — LOW — Version/tag anomalies (churn / possible deleted tags)
**Ref:** tags list.
**Issue:** 55 tags in ~5 months across 107 commits; tag numbers **13, 23, 24, 37, 38, 40, 41 are absent** (v12→v14, v22→v25, v36→v39, v39→v42 jumps). Either tags were deleted/recreated (rewrite signal) or release numbering is chaotic. HEAD tag lineage stops at v69-era release notes (`970eabe`) while tags stop at v43 — tag practice abandoned mid-history.
**Impact:** Low security impact; relevant to integrity claims ("103/103 checks" pinned to tags that no longer exist for some versions).
**Remediation:** If tags were deleted, record why; otherwise freeze numbering.

## F8 — INFO — Large blobs benign; one deleted file clean; no LFS
- Largest blobs ≤2.75 MB: `docs/assets/CORTEX_Why_Networks_Forget.pdf` (committed ~15×, repo bloat, not sensitive), `CORTEX_What_Models_Know_vs_Say.pdf`, `CORTEX_University_Whitepaper_v15.pdf`, `data/recorded_telemetry.json` (2.7 MB), `assets/cortex-hero.png`. No key material, wallets, or personal documents.
- Deleted-then-... files: only **one** deletion in all history — `js/cortex-brain-panel.js` (deleted in `0151270` v16.3.0 after 5 versions). Content of final version: no URLs, no tokens. Clean.
- `.gitattributes`: local EOL/binary pinning only; **no LFS filters, no external store pointers**. `.git/lfs` absent.
- Commit messages: swept for `/home/`, `C:\Users`, IPs, localhost:port, `.internal`, customer names, key patterns → **0 leaks** (messages describe research milestones only).

---

## Worktree observation (outside history scope)
During the audit window, 4 untracked files appeared under `data/external_audits/blackfrost_dsv41_derisked/` (`dwm.py`, `fp8_codec.py`, a `.npz`, `materialized-verification.json`) — consistent with the awdemos/F3 session downloading the pinned Blackfrost cache. They are untracked, uncommitted, and `data/external_audits/` is not in main's `.gitignore`. Flagging for parent awareness; left untouched.

## Summary verdict
History contains **no credentials** (F5) — the real exposures are **PII**: an unsanitized personal Windows path in 382 historical blob occurrences despite a "scrub" commit (F1), a real Gmail in 2 commits (F2), plus a foreign-human identity and unreviewed security-hardening code on a fork branch (F3/F4). F1+F2 are only fixable by history rewrite.