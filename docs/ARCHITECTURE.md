# ResumeAI architecture

## Layers

```
┌──────────────────────────────────────────────────────────────────────────┐
│ Presentation   app.py              Streamlit layout, session state,      │
│                                    callbacks. No business logic.         │
├──────────────────────────────────────────────────────────────────────────┤
│ Service        ui_service.py       Mode checks, spending guard, runs one │
│                app_mode.py         operation, turns every failure into a │
│                cost_estimates.py   safe UserError. No Streamlit import.  │
│                usage_limits.py     beta: Postgres spending ledger,       │
│                privacy_notice.py   consent records, privacy notice text  │
├──────────────────────────────────────────────────────────────────────────┤
│ Pipelines      matcher.py          analysis                              │
│                resume_generator.py tailored resume                       │
│                cover_letter_generator.py  cover letter                   │
├──────────────────────────────────────────────────────────────────────────┤
│ AI boundary    helper.py           settings, lazy client, llm_json():    │
│                prompts.py          one structured request, stop_reason   │
│                schemas.py          checks, Pydantic validation, usage    │
├──────────────────────────────────────────────────────────────────────────┤
│ Deterministic  evidence.py         quote checks, injection heuristics    │
│ checks         resume_validator.py claim-by-claim fact checks            │
│                scoring.py          weighted score                        │
├──────────────────────────────────────────────────────────────────────────┤
│ Documents      document_parser.py  PyMuPDF extraction with limits        │
│                pdf_worker.py       same, in a separate limited process   │
│                resume_formatter.py sections, styles, plain text          │
│                pdf_exporter.py     ReportLab rendering, in memory        │
├──────────────────────────────────────────────────────────────────────────┤
│ Quality        tests/ (969)        mocked; AppTest UI tests              │
│                evaluations/        golden dataset, metrics, runner       │
└──────────────────────────────────────────────────────────────────────────┘
```

The import direction is one way (`scoring` ← `schemas` ← `evidence` ← `matcher`, and
`ui_service` ← `app`), so pure modules can be tested without Streamlit or the API.

## The AI workflow (private live mode)

```mermaid
sequenceDiagram
    participant U as User
    participant A as app.py
    participant S as ui_service
    participant P as pipeline
    participant C as Claude Sonnet 5.5
    participant V as Python checks
    U->>A: click "Analyse resume"
    A->>A: set pending, disable controls, rerun
    A->>S: run_live_analysis(spent_usd)
    S->>S: mode == live? worst case + spent <= budget?
    S->>P: analyze_match()
    P->>C: ONE structured request (JSON schema)
    C-->>P: JSON (+ usage)
    P->>P: stop_reason check, Pydantic validation (≤1 retry)
    P->>V: check_evidence, weighted_score
    V-->>S: MatchResult + issues (never edited)
    S-->>A: outcome + usage records (also on failure)
```

Generation and cover letters follow the same shape. Each also requires a current live
analysis, and the letter additionally requires an approved tailored resume. The tailored
resume is the one exception to "one request per step". It is two sequential structured
requests with smaller schemas: profile (contact, headline, summary, skills, education,
certifications), then history (experience, projects, achievements, other sections).
Python merges them, re-validates the result as `GeneratedResume`, and runs the fact checks
and duplicate checks on the merged resume. Request 2 is never sent if request 1 fails, and
no resume is shown if request 2 fails. The spending limit is checked before each request. Exports run
only in a "Prepare PDF" callback, for approved, non-stale content, with no API call.

## Modes and trust boundaries

```
   Browser (untrusted)                    Server process                 External
 ─────────────────────── │ ───────────────────────────────────── │ ───────────────
  widget values,          │  app_mode: RESUMEAI_MODE from ENV ONLY │
  pasted text, uploads,   │        │                               │
  URL params              │   demo ▼            live ▼             │
                          │  examples/*.json   ui_service guards ──┼──► Anthropic API
                          │  (no key read)     (budget, blockers)  │    (key from env)
                          │                    pdf_worker ◄─ bytes │
                          │                    (child process,     │
                          │                     no key, limits)    │
```

| Boundary | Control |
|---|---|
| Browser to mode | The mode is read from the server environment on every run. No widget or URL parameter can change it (tested). |
| Demo to API | `config_status()` never loads settings in demo mode; every `run_live_*` function and `extract_resume_pdf` refuses first. The UI also hides or disables the controls, so there are two independent layers. |
| User to spend | In live mode: duplicate-request prevention (fingerprints), confirmation for regeneration, a pre-request worst-case estimate against the session limit (failed but billed usage counts), `max_tokens` caps and at most one validation retry. A Console spend limit is the real cap. |
| Documents to model | Instructions only in the system prompt; documents are escaped and placed in tags; a heuristic detector warns. The score is computed in Python. |
| Model to user | Strict schemas, quote and fact checks, escaping before rendering, human approval before export. |
| Untrusted PDF to app | Disabled in the public demo. In private mode: a separate process with a timeout, CPU, file-write and (Linux) memory limits, and no secrets. It is not a sandbox. |
| Secrets | `.env` (git-ignored) or the hosting secret store; masked `repr`; metadata-only logs; the worker's environment is stripped. |
| Beta: visitor to live AI | `RESUMEAI_MODE=beta`: live only for a viewer signed in through Streamlit's Google OIDC whose email is verified and on the invite list, and who has consented to the current privacy notice. Identity comes only from `st.user`, never headers, widgets or URL parameters. Everyone else gets the demo. |
| Beta: user to spend | Before every request, `usage_limits.PostgresLimitStore.reserve()` reserves the worst case in one transaction under an advisory lock (READ COMMITTED, lock and statement timeouts): $1 per user per UTC day, $8 for all users per UTC month. The actual estimated cost is settled afterwards. Any database error means nothing is sent (fail closed). The ledger stores an HMAC pseudonym, dates and amounts only. |

## Why generation is separate from validation

A model that generates text and then "checks itself" shares the same blind spots, and it
costs a second request. ResumeAI therefore separates the two:

- **Generation is probabilistic.** It is good at wording, and it can invent things.
- **Validation is deterministic Python.** It is reproducible, free and testable: it looks up
  quotes and compares names, dates, numbers and skills against the original resume.
  Because it never edits content, its findings are visible and auditable.
- **Human approval covers what neither can judge:** whether a paraphrase overstates, or
  whether the resume itself is true.

Because the layers are separate, each can be tested on its own. The checks are tested
against fixed inputs, and the pipelines against mocked model replies.

## Reusing the design

The pattern carries over to any "generate grounded text from a source document" task, such
as summarising contracts, drafting support replies from a knowledge base, or writing
release notes from commits:

1. Define the output as a strict Pydantic schema that includes evidence fields.
2. Make one structured request per step, check `stop_reason` and allow a bounded retry.
3. Check the output deterministically against the source; report problems, never rewrite.
4. Compute any decision values (scores, routing) in code, not in the model.
5. Keep a human in the loop and approve exact content by hash.
6. Use a default-off live mode, guard spending before requests, and run a mocked test suite
   plus a labelled evaluation set.
