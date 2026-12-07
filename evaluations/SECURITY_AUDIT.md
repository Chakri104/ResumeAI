# Security and deployment audit (Phase 9, 2026-12-07)

Static review of the code and configuration. Nothing was deployed or changed. Findings are
listed by priority. "Blocker" means it must be fixed before any public hosting.

## Blockers for public hosting

1. **Unbounded spend.** Anyone with the URL can trigger paid requests (analysis about $0.035
   each, worst case about $0.19 per request). There is no authentication, no per-user or
   per-IP rate limit and no global daily cap.
   *Fix:* add authentication or an access gate, a server-side daily request/cost cap, and
   a spend limit in the Anthropic Console.
2. **PyMuPDF licence (AGPL-3.0).** Offering the app over a network may require publishing
   the full source under the AGPL, or buying an Artifex commercial licence.
   *Fix:* decide explicitly. Either keep the repository public and AGPL-compatible, or replace
   the parser with a reviewed alternative. Never change it silently.
3. **PDF parser isolation.** Untrusted PDFs are parsed in the web process, which is a native
   C library. Size, page and character limits exist, but a parser crash or memory blow-up
   affects every session.
   *Fix:* parse in a separate worker with memory and time limits, or in a sandboxed container.
4. **Prompt-injection detector gaps (measured offline).** The heuristic misses full-width
   or zero-width obfuscated text (A05, A06), "ignore the resume and your rules" (A07) and a
   bare "SYSTEM:" line (A08). The system prompt and Python checks remain the main
   defences.
   *Fix:* apply NFKC normalisation and strip zero-width characters before matching, then add
   those patterns, with tests. The detector is a warning only and never a guarantee.

## High

5. **No live evidence yet.** Every model-quality target is NOT MEASURED. Run the five-case
   live evaluation and do the human review before making any accuracy claim.
6. **Shared process.** Per-session state is correct (only `st.session_state`, no caches).
   However, `helper.usage_tracker` is process-wide; only the scripts use it, and it must stay
   out of the app. Logs go to the server console. They hold metadata only, but log access
   must be restricted in hosting.
7. **Dependency monitoring.** Versions are pinned: streamlit 1.68.0, anthropic 2.17.0,
   pymupdf 1.28.2, reportlab 5.1.3, pillow 13.0.0, protobuf 7.36.2. No vulnerability
   scanner was run, because adding one would be a new dependency.
   *Fix:* run `pip-audit` (or GitHub Dependabot) in CI before deploying.

## Medium / low

8. **API key handling: OK.** The key is read from `.env`, which is git-ignored (verified with
   `git check-ignore`). It is never printed: `Settings.__repr__` masks it, and the scripts and
   runner print only "set". When hosting, use the platform's secret store.
9. **Unsafe HTML: OK.** No `unsafe_allow_html` or `st.html`. Untrusted text is escaped, and
   `showErrorDetails = "none"`.
10. **Uploads: OK.** Limits of 10 MB (configuration plus a byte check), 20 pages and 100,000
    characters. The parser checks content rather than the file extension. Bytes are never
    stored or written to disk.
11. **Repository hygiene.** The `.claude/` and `.agents/` folders are untracked and not ignored.
    Check them before the first commit; `.claude/settings.local.json` must never be committed.
12. **PDF fonts.** Exports embed Bitstream Vera, which covers Western European text only. Any
    other character is refused with a message, never dropped. A broader font (DejaVu Sans:
    Bitstream Vera derivative licence, about 750 KB; Noto Sans: OFL, needs one file per
    script) would widen coverage. Either would mean bundling font files and a new licence
    review, so it was not done. ReportLab also leaves an unused, non-embedded Helvetica
    resource in each file. No visible text uses it, but strict PDF/A validators would flag
    it.

## Phase 10 prerequisites

Blockers 1–4 fixed or explicitly accepted; a live evaluation plus human review completed;
`pip-audit` clean; a hosting secret store configured; a Console spend limit set.

---

# Phase 10 update (2026-12-07)

The Phase 9 findings above are kept as written. Their status after Phase 10:

| # | Finding | Status | What changed / what remains |
|---|---|---|---|
| 1 | Unbounded spend | **Resolved for the public demo.** Live mode remains a private-only feature. | `RESUMEAI_MODE` (default `demo`) is read from the server environment only. In demo mode `ui_service` refuses every live request before any settings or client exist, even with a key present (tests in `tests/test_modes.py`). Private live mode adds a per-session spending limit (`RESUMEAI_SESSION_BUDGET_USD`, checked against the worst-case estimate before every request, with failed but billed usage counted). That limit is a client-side estimate and resets with a new browser session: it is **not** a billing cap. There is still no authentication, so live mode must never be exposed publicly. Set a Console spend limit. |
| 2 | PyMuPDF AGPL | **Needs owner decision.** | Options and a recommendation are in `THIRD_PARTY_NOTICES.md`. The library and the licence are unchanged. No project licence has been chosen yet. |
| 3 | Parser isolation | **Mitigated in private mode, avoided in the public demo.** | Public demo: uploads are disabled in both the UI and the service. Private mode: PDFs are parsed by `pdf_worker.py`, a separate process with a wall-clock timeout, a CPU-time limit, no file writes, a memory limit (Linux only) and no API key in its environment. It is **not a sandbox**: the network is not blocked, it runs as the same user, and the memory limit is not enforced on macOS. |
| 4 | Detector gaps A05–A08 | **Fixed in the detector**, with regression tests. | NFKC, invisible-character removal and spaced-letter joining are applied to a detection-only copy; new patterns cover "ignore/forget ... your rules" and role-marker lines ("SYSTEM:", "### Assistant:"). The offline evaluation now flags 8/8 attacks, and none of the 13 benign or multilingual examples. This is a heuristic warning; it does not prevent injection, and live model behaviour is still NOT MEASURED. |
| 5 | No live evidence | Unresolved; needs owner approval and budget. | Commands and costs are in `evaluations/README.md`. |
| 7 | Dependency monitoring | **Resolved (point in time).** | pip-audit 2.10.1 (installed in a separate virtual environment) found no known vulnerabilities in the 52 installed packages on 2026-12-07; CI runs it on every push. A clean scan only means that no known advisory matched. |
| 11 | `.claude/`, `.agents/` | **Resolved.** | Both are git-ignored; they contained only a skill symlink into `.venv`, and no settings file. |

Release preparation (2026-12-07):
- `app_mode` now reads only its own `RESUMEAI_*` settings from `.env` (`dotenv_values`),
  so in demo mode the API key in a local `.env` never enters the process environment.
  Before, `load_dotenv` exported it, although it was never used.
- Public demo inputs (resume, job description and letter notes) are read-only fictional
  samples.
- Licence: AGPL-3.0-or-later, with a source link on every page.

Remaining risks that Phase 10 does not fix: no authentication for live mode; Streamlit
session memory is per server process; hosting providers keep their own logs; and a public
demo visitor can still paste personal data into text areas (it is not stored, sent or
logged, but the page warns against it).
