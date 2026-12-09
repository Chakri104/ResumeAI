# CLAUDE.md - ResumeAI

Guidance for AI coding assistants working in this repository.

## Project

ResumeAI is an AI-powered Resume Builder and Job Matcher (portfolio / learning project).
Users provide a resume and a job description; the app scores job fit (0-100), lists matched
and missing requirements, rewrites bullets, generates a tailored ATS-friendly resume (PDF)
and a cover letter.

**Core rule: never invent experience, qualifications, skills, employers, dates or achievements.**
All generated content must be grounded in the user's resume.

The owner is learning AI engineering: explain the purpose of changes, keep code readable,
and work one phase at a time. Stop for approval between phases.

## Architecture

| File | Responsibility |
|---|---|
| `app.py` | Streamlit UI only: layout, session state, callbacks. No business logic; calls `ui_service`. |
| `ui_assistant.py` | Premium UI: workspace `VIEWS`, assistant `ACTIONS`, `AssistantContext`, `reply()`, `welcome()`, `workflow_steps()`. Deterministic text from session data only (no AI request, no invented numbers), untrusted text escaped. No Streamlit. |
| `ui_style.py` | `inject_styles(active_view)`: static CSS scoped to `.st-key-rai-*` / `.st-key-view-*` containers (header bar, white workspace, pastel cards, paper previews), `light-dark()` colours, reduced motion. Inactive views are hidden with CSS, never skipped, so widgets keep their state. Never contains user text. |
| `app_mode.py` | Phase 10/11: `load_mode_config()` -> `ModeConfig` from env only (`RESUMEAI_MODE` demo/live/beta, `RESUMEAI_SESSION_BUDGET_USD`, `RESUMEAI_PDF_ISOLATION`, `RESUMEAI_BETA_EMAILS`); `Viewer`, `effective_config()`, `is_invited()`. Fails safe to demo. |
| `cost_estimates.py` | Pre-request cost estimates (`estimate_input_tokens`, `estimate`, `CONFIGS`) shared by the app's spending limit and `evaluations/costs.py`. |
| `usage_limits.py` | Phase 11 step 2: `pseudonymise` (HMAC-SHA256), `Limits`, `Reservation`, `LimitExceeded`, `StoreUnavailable`, `PostgresLimitStore` (`ensure_schema`, `reserve`, `settle`, `purge`, `has_consent`, `record_consent`, `withdraw_consent`, `delete_user_data`) on `<schema>.usage_ledger` and `<schema>.consent_log` (psycopg 3). No Streamlit/Anthropic. `scripts/init_usage_db.py` creates the tables (`--yes`); `scripts/delete_user_data.py EMAIL --yes` handles emailed deletion requests. |
| `privacy_notice.py` | Phase 11 step 3: `NOTICE_VERSION`, `notice_markdown(contact, data_region, *, daily_limit_usd, monthly_limit_usd)`, `summary_sentence()`. Pure Python; local Markdown escape (no `ui_service` import). The single source of the beta notice text. |
| `pdf_worker.py` | `extract_pdf_isolated()`: runs `extract_pdf_text` in a child process (`python -I`), timeout, rlimits, stripped env (no API key). Not a sandbox. |
| `ui_service.py` | Frontend service layer (no Streamlit import): `run_live_analysis`, `extract_resume_pdf`, `load_demo_run`, `friendly_error`, `fingerprint`, `escape_markdown`, `PDF_LIMITS`. |
| `document_parser.py` | Local PDF extraction (PyMuPDF), no Streamlit/Anthropic: `validate_pdf_bytes`, `open_pdf`, `extract_page_text`, `normalize_text`, `extract_pdf_text` -> `ExtractionResult(info: DocumentInfo, text)` or `DocumentError(kind, message)`. |
| `.streamlit/config.toml` | `showErrorDetails = "none"` (no tracebacks in the browser), `maxUploadSize = 10`, usage stats off. No secrets. |
| `pytest.ini` | Test paths; silences PyMuPDF's SWIG `DeprecationWarning` only. |
| `helper.py` | Settings (.env loading + validation), lazy Anthropic client, `llm()` / `llm_json()`, error translation, usage and cost tracking, file I/O. All Claude calls go through here. |
| `scripts/test_connection.py`, `scripts/test_matcher_live.py`, `scripts/test_resume_generation_live.py`, `scripts/test_cover_letter_live.py` | Gated live checks (`--yes` required; dry run by default). The only files allowed to call the API outside the app. |
| `scripts/make_sample_pdfs.py` | Writes fictional test PDFs to `outputs/sample_pdfs/` (git-ignored). Offline. |
| `prompts.py` | System prompt (rules, rubric, injection handling) and `build_analysis_prompt()`. |
| `schemas.py` | Pydantic models for structured LLM outputs: `ResumeAnalysis` (what Claude fills in) and `MatchResult` (adds the Python-computed `final_score`). |
| `resume_generator.py` | Phase 7 step 2: `validate_generation_inputs`, `analysis_context`, `build_prompt`, `RESUME_PARTS`, `generate_resume()` -> `ResumeGenerationResult`. Two sequential `llm_json` requests (`ResumePartProfile`, `ResumePartHistory`), merged in Python (`merge_resume_parts`, `merge_checks`, `split_resume` for fixtures). No Streamlit. |
| `resume_validator.py` | Deterministic fact checks: `check_generated_resume`, `check_edited_text`, `check_cover_letter`, `check_edited_letter_text`, `job_only_terms`, `count_levels`. Pure Python, reuses `evidence` helpers. |
| `resume_formatter.py` | Presentation only: `build_sections`, `section_headings`, `ordered_keys`, `to_plain_text`, `to_markdown`, `section_for_location`, styles; letters: `cover_letter_parts`, `letter_paragraphs`, `letter_plain_text`, `letter_markdown`, `letter_part_for_location`. Pure Python. |
| `cover_letter_generator.py` | Phase 8 step 3: `validate_cover_letter_inputs`, `build_prompt`, `generate_cover_letter()` -> `CoverLetterResult`. One `llm_json(GeneratedCoverLetter)` request. No Streamlit. |
| `pdf_exporter.py` | ReportLab, in memory: `render_resume_pdf`, `render_cover_letter_pdf` -> `PdfResult`, `prepare_fields` (substitutions / `PdfExportError`), `markup` (escaping), `safe_filename`. No Streamlit, no API, no network, no disk. |
| `matcher.py` | The pipeline: `validate_document()`, `analyze_match()`, `calculate_fit_score()`. Orchestrates only - no API, scoring or checking logic of its own. |
| `scoring.py` | `SCORE_WEIGHTS` (single source of truth) and `weighted_score()`. Pure arithmetic, no API access. |
| `evidence.py` | `check_evidence()` (exact-quote checks) and `detect_prompt_injection()`. Pure Python, no API access. |
| `evaluations/` | Phase 9 evaluation framework (see the rules below and `evaluations/README.md`). No Streamlit. |
| `tests/` | Pytest suite. `tests/conftest.py` disables `.env` loading and sets `RESUMEAI_MODE=live` by default for the older tests; `tests/test_modes.py` covers demo isolation. No real API calls in tests - mock the client. `tests/pdf_fixtures.py` builds fictional PDFs in memory. |
| `examples/` | Fictional sample resume, job description and a hand-written `sample_analysis.json`. |

Pipeline (one structured API request per analysis):
`validate_document` -> `build_analysis_prompt` -> `llm_json(ResumeAnalysis)` -> `check_evidence`
-> `MatchResult` (`final_score` from `scoring.weighted_score`).
Import direction (no cycles): `scoring` <- `schemas` <- `evidence` <- `matcher`; `matcher` also uses
`helper` and `prompts`.

## Development phases

1. Project scaffolding  <- complete
2. LLM API integration  <- complete
3. Pydantic schemas and structured outputs  <- complete
4. Resume matching engine and weighted scoring  <- complete
5. Streamlit frontend  <- complete
6. PDF upload and text extraction (PyMuPDF)  <- complete
7. AI resume generation  <- complete
8. PDF export (reportlab) and cover letter generation  <- complete
9. Testing and evaluation  <- complete (framework; live results pending)
10. Production readiness, security hardening, GitHub preparation  <- complete (public demo deployed)
11. Invite-only beta for real users  <- in progress (steps 1-4 of 5 done; step 5 deploy next)

## Model decision: Claude Sonnet 5.5 only

- Model ID `claude-sonnet-5-5`, read from `ANTHROPIC_MODEL`. `helper.validate_settings` rejects
  other IDs because the thinking settings below are specific to this model.
- No multi-model routing and no server-side refusal `fallbacks` (they would switch models).
- Request rules verified against the official docs and SDK `anthropic==2.17.0` (2026-12-07):
  - Thinking off: `thinking={"type": "between_tools"}`. `{"type": "disabled"}` returns 400 on
    this model. `between_tools` only works at effort `low`/`medium`/`high`.
  - Thinking on (harder tasks only): `thinking={"type": "adaptive"}`.
  - Effort goes in `output_config={"effort": ...}`. Default in this project: `low`.
  - Do not send `temperature`, `top_p` or `top_k` (400 on this model).
  - Structured output: `output_config.format` = `{"type": "json_schema", "schema":
    anthropic.transform_schema(Model)}` via `messages.create`, then check `stop_reason`, then
    validate with Pydantic. Do not use `messages.parse()` (it validates before we can record
    usage or detect truncation).
  - Always check `stop_reason` (`refusal`, `max_tokens`) before reading content.
  - Schema size (2026-12-07): the API rejected `GeneratedResume` with HTTP 400 "The compiled grammar
    is too large", both with 14 nullable unions and with 0. API schemas must have NO unions
    (`tests/test_api_schemas.py`); optional values use the wire format `OptionalText` /
    `_optional_paragraph` (`""` = not stated -> `None` via `BeforeValidator`). Removing unions was not
    enough: the full resume schema is still rejected, so generation is split into two part schemas
    that were probed and accepted (`evaluations/TWO_REQUEST_SPLIT_2026-12-07.md`). Any change to an API
    schema must keep it small; re-probe (with approval) before relying on a larger one.
  - API errors carry `LLMError.details` (`APIErrorDetails`: status, type, sanitized message, request ID,
    retryable). Never store request bodies or headers; log metadata only.

## Schemas and scoring rules

- Weights (in `scoring.SCORE_WEIGHTS`, re-exported by `matcher`; keys = `ScoreBreakdown` fields): required skills 50%,
  experience level 25%, domain knowledge 15%, tools and technologies 10%.
- Claude scores each category 0-100 with evidence. The final score is computed in Python
  (`scoring.weighted_score`, rounds half up) and exposed as `MatchResult.final_score`, a
  computed field that cannot be supplied as input.
- All schema models inherit `StrictModel`: `extra="forbid"`, `strict=True` (no type coercion),
  `frozen=True`. Every field is required (no defaults), so the API schema has no optional params.
- The structured-output API does not support `minimum`/`maximum`/`minLength`/`maxLength`;
  `anthropic.transform_schema` moves them into descriptions, and Pydantic enforces them on the
  reply. Never rely on the API alone for range or non-empty checks.
- Avoid field names that ask for the model's reasoning (e.g. `reasoning`, `chain_of_thought`):
  they can trigger `reasoning_extraction` refusals. Use `explanation`.
- `missing_skills` means requirements NOT EVIDENCED in the provided resume, not skills the
  candidate lacks.
- Not-applicable categories: `CategoryScore.applicable=false` only when the job states nothing
  the category could be scored against. Its weight is redistributed proportionally across the
  applicable categories; it is never counted as 0. At least one category must be applicable.
- Schema validation checks structure only, never factual accuracy. `evidence.py` checks that
  quotes appear in the documents; it does not check relevance or truthfulness.

## Matching engine rules (Phase 4)

- Input limits (`matcher.py`): each document 50 chars minimum; resume max 30,000, job max 20,000.
  Invalid input raises `InputValidationError` before any API request.
- One request per analysis: `max_tokens=8000` (`ANALYSIS_MAX_TOKENS`), thinking off, effort `low`.
  No extra AI calls for checking. The only possible second request is `llm_json`'s single
  validation retry.
- Evidence rules: every evidence/`resume_evidence`/`job_requirement`/rewrite `original` must be an
  exact quote; the prompt says so and `check_evidence` verifies it after normalisation (NFKC,
  quote/dash folding, casefold, whitespace collapse; quote-only: strip bullets and trailing
  punctuation). Unverified quotes are `error` issues; heuristics are `warning` issues.
- Issues are reported on `MatchResult.evidence_issues`. Never delete, edit or replace Claude's
  claims, and never let issues silently change the score. `strict_evidence=True` raises instead.
- Prompt injection: instructions only in the system prompt; documents only in the user message,
  inside `<job_description>`/`<resume>` tags, with those tags escaped in the document text
  (`escape_document`). `detect_prompt_injection` adds warnings; it does not block. Never claim
  mocked tests prove the live model resists injection.
- The system prompt must not mention weight values or ask for an overall score.

## Frontend rules (Phase 5)

- Never call the API on page load or on input change. Only the Analyse button's callback may set
  `pending`; the next run executes exactly one `run_live_analysis()` and then `st.rerun()`.
- While `pending`, every control is disabled. Identical documents (same `fingerprint`) that
  already have a live result cannot be re-analysed; changed documents mark results stale.
- Per-session usage: create a fresh `UsageTracker` per analysis (done in `run_live_analysis`)
  and append its records to `st.session_state.session_usage`, including failed-but-billed
  attempts. Never show or use the process-wide `helper.usage_tracker` in the app.
- Never put resumes, job descriptions or results in module-level state, `st.cache_data` or
  `st.cache_resource`. Only `st.session_state` (per browser tab).
- Escape all untrusted text (documents and model output) with `escape_markdown` before
  `st.markdown`/`st.caption`/alerts. Tables (`st.dataframe`) render plain text.
- Demo mode uses `examples/sample_analysis.json`, is labelled as a hand-written example, makes no
  request and never adds to session usage.
- Layout (premium UI): sidebar = workflow assistant; main = header bar + workspace with six views
  (`view` segmented control). Every view renders on every run; keep all widget keys, alert titles and
  metric labels the UI tests rely on (e.g. 6+5+4 result/builder/letter tabs, "Offline demo" x3).
- Label the score as a custom AI job-fit estimate, never an ATS score or hiring probability.
- Show evidence errors prominently; never present a result with evidence errors as verified.
- UI tests (`tests/test_app.py`) use AppTest with `helper.load_dotenv` disabled, a fake
  `helper._client`, and a guard that fails if a real `anthropic.Anthropic` is created.

- Streamlit drops browser-sent values of widgets drawn `disabled` in the same run. Because
  `pending` disables the inputs, `request_analysis` re-assigns `resume_text`/`job_text` before
  setting `pending` (regression test: `test_text_typed_right_before_clicking_analyse_is_used`).

## PDF rules (Phase 6)

- Library: `pymupdf==1.28.2` (AGPL-3.0 or Artifex commercial). Do not upgrade to 2.x without
  review: it pulls in onnxruntime and layout packages. Do not add OCR, DOCX or other parsers
  without approval.
- `document_parser.py` stays independent of Streamlit and Anthropic and never writes to disk,
  logs document text or file names, follows links, opens attachments or enables JavaScript.
  Unexpected errors log the exception type only and become `DocumentError("unexpected")`.
- Validate content (`%PDF-` within the first 1 KB), not the extension. Limits live in
  `ParserLimits` (10 MB, 20 pages, 100,000 chars hard cap); `ui_service.PDF_LIMITS` sets
  `analysis_char_limit=MAX_RESUME_CHARS` (warning only). Never truncate text silently.
- Always close documents (`open_pdf` context manager), including on errors.
- Extraction never calls the API and never starts an analysis. The PDF is never sent to
  Anthropic; only the reviewed text in `resume_text` goes through `analyze_match()`.
- Session state holds `resume_doc` (`DocumentInfo`, metadata only), `doc_error`,
  `resume_source` and `uploader_version`; never PDF bytes. Parse only in the uploader's
  `on_change` callback. A new file clears the previous text first; the same fingerprint is not
  re-parsed. Reset, Load samples, Clear and switching to paste discard the document and bump
  `uploader_version` to empty the uploader.
- The resume text area allows `RESUME_EDITOR_MAX_CHARS` (100,000) so over-long text is shown and
  explained by validation instead of being silently refused by the browser.

## Generation rules (Phase 7)

- Prompt chain: analysis (step 1) -> generation (step 2). The analysis is advisory context only;
  `analysis_context()` passes summary, matched (with evidence), not-evidenced skills and rewrites,
  never scores. Tags: `<job_description>`, `<resume>`, `<previous_analysis>` (all escaped).
- The resume is the only fact source. Never accept a fact because it appears in the job
  description or the analysis. Preferences are fixed enums (`GenerationPreferences`).
- `GeneratedResume`: every field required, nullable/empty when unknown (zero optional params);
  `source_quotes` are evidence, never rendered. `FactCheck`/`ResumeGenerationResult` are Python-made.
- Levels: supported / paraphrase / needs_review / unsupported. Checks never modify content. A quote
  match never makes free text "supported" (only paraphrase) unless the text itself is in the resume.
- Two logical requests per generation (approved 2026-12-07; replaced the one-request rule), sequential:
  profile (`max_tokens=4_000`) then history (`8_000`); `GENERATION_MAX_TOKENS=12_000` is their sum.
  Each may use `llm_json`'s single validation retry. Never a third AI request to merge or validate.
  Request 1 fails -> request 2 is never sent. Request 2 fails -> no resume (never show a partial one);
  billed usage is still returned/recorded. A successful request 1 is never repeated automatically.
  The spending limit is checked before EACH request (`before_request` hook). Errors carry
  `generation_part` / `generation_parts_completed`. Never re-analyse automatically.
- Partition: `schemas.RESUME_PART_SECTIONS` (disjoint) + `RESUME_SHARED_LISTS` (`changes`, `warnings`,
  concatenated; per-part limits sum to the full limits). Part models reuse `GeneratedResume`'s field
  definitions. The merge re-validates as `GeneratedResume`; fact checks run on the merged resume;
  `merge_checks` flags duplicates/conflicts as needs_review (category `merge`) and never edits.
- UI: generation only with a current LIVE analysis (`svc.generation_blocker`); never auto-generate;
  `gen_pending` pattern; regeneration requires `gen_confirm_regenerate` (single use). Before any
  pending flag, `_keep_widget_values()` re-assigns inputs (disabled widgets drop browser values).
- Usage: `session_usage` = analysis, `generation_usage` = generation; show both and the total.
  Reset clears `generation_run`, `gen_edits`, approval and `gen_edit_*` widgets, never usage.
- Edits live in `gen_edits` (plain dict); approval = `content_hash` of merged sections, so any
  edit invalidates it and style changes do not. Stale (fingerprint mismatch) resumes cannot be
  approved or copied. Style is local (`resume_formatter`), English needs a new generation.
- Demo: `examples/sample_generated_resume.json` (`{"_note", "resume"}`), illustrative, must stay
  fully supported (0 unsupported / needs_review) - tested.

## Export and cover letter rules (Phase 8)

- `reportlab==5.1.3` (BSD); fonts = Bitstream Vera bundled in reportlab (embedded, licence in
  `reportlab/fonts/bitstream-vera-license.txt`). Do not fetch fonts or any resource at render time.
- `pdf_exporter` renders exactly the text it is given (approved, merged sections / letter parts).
  Escape all text with `markup()`; never pass raw text to `Paragraph`. Never shrink fonts or drop
  content to fit; overflow goes to new pages. Unsupported characters raise `PdfExportError`
  naming them (documented `SUBSTITUTIONS` only); never drop characters silently.
- Exports never include source quotes, fact checks, warnings, changes, scores or usage. Never
  claim guaranteed ATS compatibility.
- UI: PDFs only via the "Prepare PDF" callback (never per rerun), only when approved and not
  stale (`svc.export_blocker`). `resume_pdf` / `letter_pdf` hold a `PreparedExport` whose `key`
  (content hash + style + paper) must match the current state, otherwise the bytes are dropped.
  Edits, withdrawals and paper changes clear them. Downloads use `on_click="ignore"`.
- Cover letter chain: original resume = authoritative facts; job description = role/employer
  facts; analysis = advisory; approved tailored resume = wording only; `<candidate_notes>` = the
  user's own statements (hiring manager, motivation). Tags `tailored_resume`, `candidate_notes`
  are escaped like the others. Generation requires a current live analysis AND an approved,
  current tailored resume (`svc.cover_letter_blocker`). Letter is stale when the fingerprint or
  `resume_hash` (approved resume content) changes.
- One request (`COVER_LETTER_MAX_TOKENS=4_000`, effort low, thinking off). `letter_pending`
  pattern; regeneration requires `letter_confirm_regenerate`. `letter_usage` is the third usage
  list; reset clears `letter_*` content, notes and exports, never usage.
- Letter checks never mark a letter "verified". The prompt states the 250-400 word target and that
  extra length may come only from the sources; a shorter letter plus a warning is correct otherwise.
  `drop_wrong_length_warnings` removes a "too short" warning from a letter that meets the 250-word minimum
  (the only model output the generator changes; text and other warnings are never touched).
  Demo `examples/sample_cover_letter.json`
  (`{"_note", "preferences", "letter"}`) must stay at 0 unsupported / needs_review - tested.

## Evaluation rules (Phase 9)

- `evaluations/` reuses the app's pipeline (`analyze_match`, `generate_resume`, `generate_cover_letter`),
  fact checks and pricing. It never edits model output and never changes app behaviour.
- **Dataset** (`evaluations/datasets/golden_v1.json`):
  - The labels were written before any live run. Never edit them to make a model pass;
    create a new dataset version and record why.
  - `load_dataset` refuses duplicate IDs, low coverage, labels without aliases, labels that
    contradict the resume text, and non-fictional data (emails must be `@example.com` and
    organisations marked "(fictional").
- **Runner** (`python -m evaluations.runner`):
  - Offline and free by default.
  - Paid requests need `--live --yes`.
  - `SpendGuard` checks spent + worst case before every request; `--max-usd` is at most 5.
  - Authentication or configuration failures abort the run. Other failures are recorded
    and counted in the metrics, never excluded.
  - Do not run live evaluations without the owner's explicit permission.
- **Offline mode:**
  - Mocked fixtures (`mock_fixtures.py`, `ScriptedClient`) are labelled MOCKED and are
    never presented as Claude's performance.
  - `no_network()` blocks real clients and sockets.
- **Reports** go to the git-ignored `outputs/evaluations/`.
  - They hold metadata and metrics only.
  - Document outputs are saved only with `--save-outputs` (fictional data only).
  - Targets without data are NOT MEASURED, never estimated.
- **Costs:**
  - The input-token estimate is chars/4 × 1.6, calibrated to the measured 5,257-token analysis.
  - Worst case = (input × 1.25 + max_tokens) × 2 attempts.
- **Human review** (`human_review.py`, `HUMAN_REVIEW.md`): 1-5 scores plus a separate
  critical-failure flag that always fails the item. No LLM-as-judge.
- Generation metrics (fabrications, fact preservation, unsupported claims) are NOT MEASURED unless a
  valid document was evaluated; failed/rejected attempts never count (`report.generation_summary`).
- Known quality gaps are pinned as `xfail(strict=True, raises=AssertionError)` in
  `tests/test_quality_findings.py`; when a gap is fixed, remove its marker. P1-P3 were fixed
  2026-12-09 (no pinned gaps remain).
- Stronger wording (Phase 11 step 4): an ownership/seniority verb (`evidence.added_ownership_verbs`:
  designed, led, architected, owned, managed, ...) absent from the cited quotes adds a separate
  needs_review check AFTER the paraphrase check (whose message also names it); edited text compares
  with the closest resume line. Names/tools/numbers taken from other resume lines are named in the
  paraphrase message only (P3, no level change). Name/term lookups accept simple singular/plural
  forms (`resume_validator.term_forms` / `contains_term`, never for exact quotes) ONLY for acronyms
  (API/APIs) and lower-case words (schema/schemas). Capitalised names ("Windows", "Teams") keep their exact
  form: lookups are case-folded, so an ordinary word must never vouch for a product name. Acronym variants
  match CASE-SENSITIVELY in the original text (`contains_term(term, norm, raw)`; "IT" is never vouched for by
  "its", "HA" by "has"); without the raw text they are not used.
- `merge_resume_parts` drops exact/near-duplicate `warnings` (case/whitespace/punctuation folded,
  first kept). Nothing else is ever dropped; `changes` are never filtered.
- Analysis rewrites: `check_evidence` warns (`added_claim_in_rewrite`, warning only, never changes the
  score) when `improved` adds an ownership verb or a resume number not in `original`.
- Runner records carry `request_records` per billed request (part, attempt, tokens, cost, stop reason,
  request ID; latency only for single-request operations). Metadata only.
- `employer_ok` ignores the dataset's "(fictional ...)" marker (evaluator only).
- Pilot results: `evaluations/PILOT_EVALUATION.md` (baseline, unchanged), `REMEDIATION_2026-12-07.md` and
  `TWO_REQUEST_SPLIT_2026-12-07.md` (probes, split, first complete live workflow, findings Q1-Q5).
- **Known findings** (`evaluations/SECURITY_AUDIT.md`):
  - Phase 9 detector gaps (Unicode obfuscation, "ignore ... your rules", bare "SYSTEM:") were
    fixed in Phase 10 (detector outcome only; live model behaviour is not measured).
  - The demo cover letter is 223 words, below the 250-400 target.

## Mode, deployment and security rules (Phase 10)

- `RESUMEAI_MODE` unset/`demo` = public demo (the default); `live` = private. Any other value is demo plus a
  problem. The mode is read from the server environment only: never add a widget, query parameter or other
  browser input that can change it.
- Demo mode: `config_status()` never loads settings (the key is never read); every `run_live_*` and
  `extract_resume_pdf` refuse in the service layer, and the UI also hides/disables them. Keep BOTH layers.
- Live mode: `live_blocker()` checks `spent + worst-case estimate <= RESUMEAI_SESSION_BUDGET_USD` (max 5)
  before every request; `spent_usd` = all session usage lists, failed-but-billed included. Show estimates
  before paid actions. Never call it a billing cap.
- PDFs in live mode go through `_parse_pdf` -> `pdf_worker` unless `RESUMEAI_PDF_ISOLATION=off`. Public
  uploads stay disabled. Never describe the worker as a sandbox.
- `evidence.detection_text()` normalises a COPY (NFKC, invisible chars, spaced letters) for detection only;
  never use it to change, store or send text. Benign/multilingual regression tests must keep passing.
- Runtime deps in `requirements.txt`, dev tools (pytest, pip-audit) in `requirements-dev.txt`.
- CI (`.github/workflows/ci.yml`): offline only, no secrets, `RESUMEAI_MODE=demo`, read-only permissions.
  Never add a paid or secret-using workflow. The offline runner exits 1 if any check fails.
- `.claude/`, `.agents/`, `*.log` are git-ignored.
- Licence (decided 2026-12-07): **AGPL-3.0-or-later**, "Copyright (C) 2026 the ResumeAI author". `LICENSE` is
  the verbatim GNU text (never edit it); `NOTICE` holds the notice; every `.py` file starts with
  `# SPDX-License-Identifier: AGPL-3.0-or-later` + the copyright line (add both to new files). PyMuPDF stays;
  do not migrate to pypdf. Re-check `THIRD_PARTY_NOTICES.md` compatibility before adding any dependency.
- AGPL s.13: every page shows the licence footer and a "Source code" link from `RESUMEAI_SOURCE_URL` /
  `app_mode.DEFAULT_SOURCE_URL` (validated strict https pattern). Deploy only published, unmodified commits.
- Public demo inputs (resume, job, letter notes) are read-only fictional samples (`DEMO_READ_ONLY`); the
  sample tailored resume/letter stay editable for the approval demo.
- Docs: `README.md` (portfolio), `docs/ARCHITECTURE.md`, `docs/DEPLOYMENT.md` (commands + checklist),
  `docs/DEVELOPMENT_GUIDE.md` (detailed phase notes), `docs/INTERVIEW_PREP.md`.

## Invite-only beta rules (Phase 11)

- Decided 2026-12-08: free invite-only beta, owner pays the API, ~20-50 invited users in India/US/UK
  (design to UK GDPR + India DPDP Act), under $10/month. Steps: 1 sign-in + invite list, 2 server-side
  per-user/global limits (free-tier Postgres, hashed email + date + cost only, never resume text),
  3 privacy notice + consent + data deletion, 4 quality fixes + small paid eval, 5 deploy. Approval
  between steps; do not deploy beta mode until the owner approves.
- `RESUMEAI_MODE=beta`: `load_mode_config()` is never live for beta; `effective_config(config, viewer)`
  gives live only to a signed-in viewer whose `email_verified` is True and whose email is in
  `RESUMEAI_BETA_EMAILS` (case-insensitive). Everyone else gets the demo with no problems shown.
- The viewer comes only from `st.user` (Streamlit OIDC, provider `google`, `[auth.google]` in
  `.streamlit/secrets.toml`). Never accept identity from widgets, query parameters or headers.
- Every gated service function (`config_status`, `live_blocker`, `run_live_*`, `extract_resume_pdf`)
  takes `viewer=` and defaults to anonymous (fail safe). The app passes `current_viewer()` at the call
  site. Keep the UI and service checks both.
- Never render or log the invite list or other users' emails; show only the viewer's own email.
- `current_viewer()` requires `is_logged_in is True` and `provider == "google"`. Never set
  `server.trustedUserHeaders` (it lets request headers fill `st.user`) in a beta deployment.
- Persistent limits (step 2, `usage_limits.py`): `RESUMEAI_USER_DAILY_LIMIT_USD` (default 1.00, per
  user per UTC day) and `RESUMEAI_GLOBAL_MONTHLY_LIMIT_USD` (default 8.00, all users per UTC month),
  each in (0, 100]; invalid -> beta problem. A beta without `RESUMEAI_DATABASE_URL` or with a
  `RESUMEAI_USER_HASH_KEY` under 32 chars is a problem (invited users blocked). Never store the URL or key
  in `ModeConfig`, problems, logs or UI; read them at use time (`app_mode.database_url()`/`user_hash_key()`).
- Each `run_live_*` in beta (only): after `live_blocker`, `svc.limit_store().reserve()` the worst case
  ONCE per operation (generation = whole two-request worst case) in one transaction under a fixed
  `pg_advisory_xact_lock`; unsettled rows count at worst case. `LimitExceeded` -> "Daily limit reached" /
  "Beta monthly limit reached"; any store error -> "Spending checks unavailable". Both send nothing and
  record no usage (fail closed). After the request (success or failure) `settle` the tracker's estimated
  cost in a `finally`; a settle failure logs the exception type only and never loses the result. A failure
  WITHOUT a response (LLMError with `details.status is None`: timeout/connection) is never settled: the
  reservation keeps its worst case. Store connections force READ COMMITTED (required for the lock to work;
  tested under a repeatable-read server default) and `SET LOCAL lock_timeout=5s, statement_timeout=10s`.
  The monthly-limit message never shows amounts (the pool total is other users' usage).
  Private live mode and demo never touch the store. The Account popover shows the configured limits
  from `ModeConfig` (no database query on render).
- Privacy (step 3, `privacy_notice.py`, `docs/PRIVACY.md`): `RESUMEAI_PRIVACY_CONTACT` is required in beta
  (missing/invalid -> problem; it is published, so it lives in `ModeConfig.privacy_contact`);
  `RESUMEAI_DATA_REGION` optional (`^[A-Za-z0-9 ().,-]{1,60}$`). Notice facts must stay accurate to the code;
  any material change bumps `NOTICE_VERSION` (everyone re-consents). Never add claims the code does not back.
- Consent: `svc.consent_blocker(viewer)` (invited beta only) runs in every `run_live_*` AFTER `live_blocker`
  and BEFORE `_reserve_beta_spend`, and in `extract_resume_pdf` before parsing. No consent -> "Consent needed";
  any store error -> "Privacy checks unavailable" (fail closed: nothing sent, reserved or recorded).
  `svc.consent_store()` (same DB as `limit_store()`, separate factory). The UI checks `has_consent` once per
  session (cached in `st.session_state.beta_consent`, keyed by viewer + version), shows the `rai-consent`
  panel and disables paid controls and PDF upload until consent. Keep UI and service checks both.
- `record_consent` / `withdraw_consent` / `delete_my_data` (invited only, log exception type only).
  `delete_user_data` = ONE transaction under the advisory lock: delete consent rows, set ledger `user_hash`
  to `ANONYMISED_HASH` ("0"*64; never a valid user) so the global monthly total is unchanged. The app then
  clears session content (`_clear_session_content`, same as New session; usage kept) and `st.logout()`.
  Sign out also clears session content first.
- Retention: `reserve` purges ledger rows with `usage_month < retention_cutoff(now)` (current month + 2
  before it) in its own transaction; `purge()` is public and `scripts/init_usage_db.py --purge --yes` runs it
  (monthly, since an idle beta never reserves). Consent rows are kept until deletion or the end of the beta.
  `delete_user_data` returns (consent rows, ledger rows); the script exits 3 on (0, 0) and never claims
  success then. A paid run refused with "Consent needed" drops the cached `beta_consent` status.
- Footer `beta_privacy` expander (beta only, everyone). Demo and private live show no beta privacy UI and
  never call the consent store.
- The ledger stores only the HMAC pseudonym, UTC day/month and amounts. Never emails, document text,
  prompts or model output. Tests use `tests/fake_limit_store.py`; Postgres tests run only with
  `RESUMEAI_TEST_DATABASE_URL` (throwaway DB, unique schema per test); `conftest.py` removes
  `RESUMEAI_DATABASE_URL`, `RESUMEAI_PRIVACY_CONTACT` and `RESUMEAI_DATA_REGION`. The `beta` fixture
  (tests/test_beta.py) is a CONSENTED beta; `beta_no_consent` has no consent rows.

## Cost control (budget: $5)

- Prices (USD per million tokens): input $2, output $10, 5m cache write $2.50, cache read $0.10.
  Configurable in `.env`; verified at https://platform.claude.com/docs/en/models/sonnet-5-5/overview
- Defaults: thinking off, effort `low`, `max_tokens=1024`. Raise per call only when needed.
- Retries: the SDK retries 429/5xx/network/timeouts (`ANTHROPIC_MAX_RETRIES`, default 2). Never add
  an app-level loop for those. `llm_json` may re-ask at most `validation_retries` (default 1)
  times for invalid output only; refusals and truncation are never retried. The re-ask (beta bug
  2026-12-09) repeats the same request plus a note listing `helper.validation_problems()` (field
  paths and limits only, never rejected values); the same sanitised list is logged and kept on
  `LLMInvalidOutputError.validation_problems`. The API sees item/length limits only as description
  hints, so Pydantic can still reject a reply.
- Every call is recorded in `helper.usage_tracker` (tokens, estimated cost, stop reason, request
  ID). Estimates only; the Anthropic Console is the billing source of truth.
- Tests use mocked clients. Live calls require the owner's explicit permission.
- Measured live analysis (fictional samples, 2026-12-07): 5,257 input + 2,455 output tokens,
  about $0.035. One live workflow (strong-01, 2026-12-07): analysis $0.029, resume (2 requests)
  12,251 input + 1,580 output $0.040, cover letter 5,532 + 891 $0.020; total $0.089 for 4 requests.
  Runner worst case for that workflow: $0.596. One run only, not a general estimate. Exports are free.

## Coding conventions

- Python 3.12, type hints on public functions, `from __future__ import annotations`.
- Small, single-purpose functions; module docstrings explain the module's role.
- Keep UI, prompts, schemas and scoring logic in their own modules.
- Pin dependencies in `requirements.txt`.
- Run `pytest` before considering a change done.

## Security rules

- Never hardcode API keys. Read `ANTHROPIC_API_KEY` and `ANTHROPIC_MODEL` from `.env`.
- Never commit `.env`, credentials, or real resumes. Only fictional data in `examples/`.
- Never print, log or display the API key.
- Never log prompts, resumes, job descriptions or model responses. Logs and usage records hold
  metadata only (token counts, scores, issue counts).
- Error messages shown to users must not include secrets or resume content.
- Never invent model identifiers; use an exact ID from Anthropic's models documentation.
- Tests must not call paid APIs.
- Do not push to GitHub without explicit approval.
