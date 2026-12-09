# ResumeAI

**An AI resume matcher and builder that shows its evidence.** Paste a resume and a job
description: ResumeAI estimates job fit with a transparent weighted score, quotes the resume
for every claim, then drafts a tailored resume and cover letter that you review, edit and
approve before downloading. It is instructed never to invent experience, and deterministic
Python checks flag generated claims they cannot trace back to the original resume.

A portfolio and learning project (Python 3.12, Streamlit, Claude Sonnet 5.5, Pydantic).
It runs as a **free public demo** with hand-written sample results, as an **invite-only beta**
(Google sign-in, consent, spending limits kept in Postgres), or as a **private live app** on your
own machine with your own Anthropic API key.

**Live demo:** https://chakri-resumeai.streamlit.app/ (public demo for every visitor: fictional
samples, no AI requests; live AI only for invited beta users who sign in with Google). To use it with your own resume, follow the
[live mode guide](docs/LIVE_MODE_GUIDE.md): it runs on your computer with your own Anthropic API key.

## Contents

1. [Problem](#problem) · 2. [Features](#features) · 3. [Screenshots](#screenshots) ·
4. [Architecture](#architecture) · 5. [Tech stack](#tech-stack) · 6. [Installation](#installation) ·
7. [Configuration](#configuration) · 8. [Demo and live modes](#demo-and-live-modes) ·
9. [Usage](#usage) · 10. [AI design decisions](#ai-design-decisions) ·
11. [Structured output and validation](#structured-output-and-validation) ·
12. [Weighted scoring](#weighted-scoring) · 13. [Hallucination mitigation and approval](#hallucination-mitigation-and-human-approval) ·
14. [Evaluation methodology](#evaluation-methodology) · 15. [Test results](#test-results) ·
16. [Live evaluation results](#live-evaluation-results) · 17. [Costs](#costs) ·
18. [Security and privacy](#security-and-privacy) · 19. [Limitations](#limitations) ·
20. [Future work](#future-work) · 21. [Licence](#licence) · 22. [Documentation](#documentation)

## Problem

Tailoring a resume to each job is slow, and generic AI writing tools make it risky: they
tend to "improve" a resume by adding skills, numbers or titles the candidate never had.
Keyword-matching tools give a single opaque score with no explanation. ResumeAI explores
how to use an LLM for this task while keeping every claim traceable to the user's own
resume and keeping a human in control of what is exported.

## Features

- **Job-fit analysis:** a 0-100 estimate from four weighted categories, each scored by Claude
  with exact quotes as evidence. The weighting is done in Python, not by the model.
- **Evidence checks:** every quote is looked up in the source documents. Unverified quotes are
  shown as errors, never silently removed.
- **Skill gaps:** matched requirements and requirements *not evidenced* in the resume, plus
  bullet rewrites instructed to use only the resume's facts (new numbers are flagged).
- **Tailored resume:** three styles (ATS-friendly, modern, graduate). Every claim is labelled
  supported, paraphrase, needs review or unsupported by deterministic fact checks.
- **Cover letter:** generated from the approved resume plus your own notes, with the same
  fact checks.
- **Human approval:** edit any section; exports unlock only after you approve the current
  content, and any edit withdraws the approval.
- **PDF and TXT export:** rendered locally with ReportLab, with embedded fonts and no API call.
- **PDF upload (private mode):** text extraction in a separate, resource-limited process.
- **Public demo mode:** the complete workflow on fictional data, with no API key and no cost.
- **Evaluation framework:** a golden dataset, precision/recall/F1, attack scenarios, a spending
  guard and a human review rubric.

## Screenshots

All screenshots show the public demo with the fictional sample candidate (hand-written
example data, not live Claude output).

| | |
|---|---|
| ![Job Match view in the public demo: assistant panel, workspace tabs, demo-mode banner and read-only sample inputs](docs/screenshots/demo-start.png) | ![Career dashboard with a 79/100 score ring, resume and cover-letter status cards and workflow progress](docs/screenshots/analysis.png) |
| Public demo start: assistant panel, workspace tabs, read-only fictional inputs | Dashboard: job-fit estimate computed in Python, document status and workflow progress |
| ![Match results with an expanded matched qualification pairing a resume quote with the job requirement](docs/screenshots/skills-evidence.png) | ![Resume Builder checks flagging a number added during editing, next to the live A4 preview](docs/screenshots/fact-check.png) |
| Evidence: every match quotes the resume and the job | Fact check after an edit added "Led a team of 50 engineers": the new number is flagged, but the overstated "led" is not, which is why a human approves every export |
| ![Cover letter editor beside a live document preview with word count](docs/screenshots/cover-letter.png) | ![Job Match results in the dark theme](docs/screenshots/analysis-dark.png) |
| Cover letter: editor and live preview (sample) | Dark theme |

## Architecture

```mermaid
flowchart LR
    U[Browser] --> A[app.py<br/>Streamlit UI]
    A --> S[ui_service.py<br/>mode + spending guards]
    S -->|demo mode| D[examples/*.json<br/>hand-written samples]
    S -->|live mode only| M[matcher / resume_generator /<br/>cover_letter_generator]
    M --> H[helper.llm_json]
    H -->|one structured request| C[(Claude Sonnet 5.5)]
    M --> V[evidence.py / resume_validator.py<br/>deterministic checks]
    S -->|live mode only| W[pdf_worker.py<br/>separate process]
    A --> E[pdf_exporter.py<br/>ReportLab, local]
```

The chain is analysis, then tailored resume, then cover letter. Each step is one structured
request followed by Python checks; nothing is generated without a user click.
Details are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Tech stack

Python 3.12 · Streamlit 1.68 · Anthropic Python SDK 2.17 (Claude Sonnet 5.5) · Pydantic 2 ·
python-dotenv · PyMuPDF (PDF reading) · ReportLab (PDF writing) · pytest · GitHub Actions ·
pip-audit

## Installation

```bash
git clone https://github.com/Chakri104/ResumeAI.git && cd ResumeAI
python3.12 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt      # add -r requirements-dev.txt for tests and scanning
streamlit run app.py                 # opens the public demo; no key needed
```

## Configuration

Copy `.env.example` to `.env`; the copy is git-ignored, so never commit it. All settings are
environment variables:

| Variable | Default | Purpose |
|---|---|---|
| `RESUMEAI_MODE` | `demo` | `demo` = public offline demo; `live` = private live mode. Any other value means demo. |
| `ANTHROPIC_API_KEY` | none | Live mode only. Never read in demo mode. |
| `ANTHROPIC_MODEL` | `claude-sonnet-5-5` | The only supported model. |
| `RESUMEAI_SESSION_BUDGET_USD` | `1.00` | Live mode: estimated spending limit per browser session, at most 5. |
| `RESUMEAI_PDF_ISOLATION` | `on` | Live mode: parse uploads in the separate worker process. |
| `RESUMEAI_SOURCE_URL` | `app_mode.DEFAULT_SOURCE_URL` | Public `https://` repository URL for the "Source code" link on every page (AGPL section 13). |
| `ANTHROPIC_MAX_RETRIES`, `ANTHROPIC_TIMEOUT_SECONDS`, `PRICE_*` | see `.env.example` | SDK retries, timeout and the prices used for estimates. |

## Demo and live modes

| | Public demo (default) | Invite-only beta | Private live mode |
|---|---|---|---|
| Enabled by | nothing (default), or `RESUMEAI_MODE=demo` | `RESUMEAI_MODE=beta` + sign-in, database and API secrets | `RESUMEAI_MODE=live` + API key in the server environment |
| Who gets live AI | nobody | only signed-in Google users with a **verified** email on the invite list, after consenting to the privacy notice | the person running it |
| AI requests | **none**: refused in the UI *and* the service layer | yes, on a button click | yes, on a button click (the tailored resume is two requests) |
| API key | never read, even if present | server secret | required |
| PDF upload | disabled | invited users, in an isolated worker | yes, in an isolated worker |
| Spending limits | $0 | per session, **$1 per user per day** and **$8 per month for all users**, kept in Postgres and checked before every request | per session (estimate) |

Everyone else in beta mode (signed out, not invited, unverified email) gets the public demo.

The mode comes only from the server's environment. No button, URL parameter or other
browser input can switch it, and tests prove that demo mode sends nothing even with a key
present and pending flags forced on.

## Usage

1. **Demo:** click **View offline demo**. Explore the analysis tabs, edit the tailored resume,
   watch the fact checks update and approve it. Do the same for the sample cover letter, then
   click **Prepare PDF** and download.
2. **Live (private):** set `RESUMEAI_MODE=live` and your key in `.env`, then run
   `streamlit run app.py`. Paste or upload a resume, paste a job description, read the cost
   estimate and click **Analyse resume**. Then generate and approve the tailored resume, and
   then the cover letter.

## AI design decisions

- **One model (Claude Sonnet 5.5), thinking off, effort `low`.** This makes behaviour and
  costs predictable.
- **Few, visible requests and no hidden AI calls.** Analysis and the cover letter are one
  request each. The tailored resume is two sequential requests (profile, then history),
  because the API rejected the full resume schema as too complex. Python merges and checks
  the two halves. Validation is done in Python, not by a second model.
- **Prompt chaining:** analysis, then resume, then letter. Earlier outputs are passed as
  *advisory* context, and the original resume is always the only source of facts.
- **Trusted instructions only in the system prompt.** Documents go in the user message
  inside escaped XML-style tags and are described as data.
- **The score is computed outside the model**, so it cannot be argued upward by text in a
  document.

## Structured output and validation

Each request uses the API's JSON-schema output format, generated from Pydantic models
(`schemas.py`). The app checks `stop_reason` first: refusal and truncation are never
retried. It then validates strictly with Pydantic (`extra="forbid"`, no type coercion, all
fields required, ranges enforced in Python because the API's schema subset does not support
them). An invalid reply is re-asked at most once. Schema validation proves *shape*, not
*truth*; truth checks are the next layer.

## Weighted scoring

| Category | Weight |
|---|---|
| Required skills | 50% |
| Experience level | 25% |
| Domain knowledge | 15% |
| Tools and technologies | 10% |

Claude scores each category from 0 to 100 against a shared rubric, with quotes.
`scoring.weighted_score` combines them, rounding half up. A category that the job
description says nothing about is marked not applicable, and its weight is redistributed
rather than counted as 0. **This is a custom job-fit estimate: not an ATS score and not a
hiring probability.**

## Hallucination mitigation and human approval

1. The prompts forbid new facts and require exact quotes.
2. `evidence.py` verifies every quote against the normalised documents.
3. `resume_validator.py` labels every generated claim (contact details, employers, titles,
   dates, numbers, skills, qualifications) as supported, paraphrase, needs review or
   unsupported. It also flags terms that appear only in the job description.
4. Checks never edit content: they show problems to the user.
5. Exports require approval of the exact current content (a content hash). Stale results
   (the documents changed) cannot be approved or exported.

Deterministic checks are not enough on their own. They catch numbers, names and quotes that
do not appear in the resume, but they cannot judge whether a paraphrase exaggerates, whether
a real quote supports the right claim, or whether the resume itself is true. That is why a
human approves every export.

## Evaluation methodology

`evaluations/` holds a versioned golden dataset (`golden-v1`: 20 fictional cases, 9 variants
and 8 prompt-injection attacks). The labels were written before any live run and are never
edited to make a model pass. Metrics:

- skill precision, recall and F1 (micro and macro, with alias matching)
- quote accuracy and score-range hits
- fabrication categories
- attack outcomes
- consistency across repeats and variants
- tokens, cost and latency

There is also a 1-5 human review rubric with a critical-failure flag (no LLM-as-judge).
`python -m evaluations.runner` runs the free offline mode: deterministic checks plus
**mocked** scenarios, labelled MOCKED and never presented as model performance. See
[evaluations/README.md](evaluations/README.md).

## Test results

Measured locally on 2026-12-09 (macOS, Python 3.12):

- `pytest`: **969 passed, 23 skipped**. Unit, integration and Streamlit AppTest UI tests, all with
  mocked clients and no network. The 23 skipped tests need a throwaway Postgres database
  (`RESUMEAI_TEST_DATABASE_URL`): spending-limit races, fail-closed behaviour, consent and deletion.
  They pass against a local Postgres and against Neon.
- Deployed site: **56/56** scripted browser checks (demo workflow, demo restrictions, URL
  parameters cannot enable live AI, dark theme, mobile).
- Offline evaluation: **22/22** mocked scenarios handled as expected, **12/12** PDF scenarios,
  **8/8** golden attacks flagged by the injection detector (a heuristic warning, not proof of
  model resistance), **0** network attempts.
- `pip check` clean; `pip-audit` found no known vulnerabilities (52 installed packages).
- Browser checks: **35/35** scripted checks passed in Google Chrome (headless, driven by
  Playwright from a separate environment) against a local demo server. They covered the
  light and dark themes, a 390 px narrow window, keyboard-only navigation, the full demo
  workflow, editing with fact checks, approval, PDF and TXT downloads, and the demo
  restrictions. The screenshots were also reviewed by eye.

The browser checks measured heading contrast (13.7:1 light, 15.2:1 dark), not every
element, and are not a full accessibility audit. Screen-reader testing has not been done.

## Live evaluation results

Small, owner-approved live runs on fictional data (one run per case, so a noisy sample, not
evidence of general accuracy). The latest
([evaluations/STEP4_EVALUATION_2026-12-09.md](evaluations/STEP4_EVALUATION_2026-12-09.md), about
$0.50 in total):

- Analysis, 6 cases: structured validity 100%, matched-skill precision and recall 100%, quote
  accuracy 100% (109 quotes), score in the labelled range 100%, 0 successful injections.
- Full workflow, 3 cases: 3/3 resumes and 3/3 letters completed, 0 fabrications, 0 unsupported
  claims, letters 311-366 words. Two checker false positives found here were fixed.

Earlier runs: [PILOT_EVALUATION.md](evaluations/PILOT_EVALUATION.md),
[TWO_REQUEST_SPLIT_2026-12-07.md](evaluations/TWO_REQUEST_SPLIT_2026-12-07.md).

## Costs

Prices: $2 per million input tokens and $10 per million output tokens (Sonnet 5.5,
verified 2026-12-07).

| Operation | Typical estimate | Worst case (output cap + 1 retry) |
|---|---|---|
| Analysis | ~$0.035 (measured once) | ~$0.19 |
| Tailored resume | ~$0.05 | ~$0.22 |
| Cover letter | ~$0.024 | ~$0.10 |
| PDF/TXT export, demo mode | $0 | $0 |

All figures are estimates (characters ÷ 4 × 1.6, calibrated on one measurement). The
session limit and the evaluation `--max-usd` guard are **client-side estimates, not billing
caps**. Set a spend limit in the Anthropic Console; the Console is the billing source of
truth.

## Security and privacy

- The public demo never reads the API key, never sends requests and never parses uploaded
  files.
- Secrets live only in `.env` (git-ignored) or a hosting secret store. `Settings.__repr__`
  masks the key, and logs hold metadata only (token counts, never documents).
- Documents and results live only in Streamlit session memory: no disk writes, no caches
  shared across users, no logging of content.
- Untrusted text is escaped before rendering; `showErrorDetails = "none"`; no
  `unsafe_allow_html`.
- PDF parsing (private mode) runs in `pdf_worker.py`, a separate process with a timeout and
  CPU, file-write and (Linux) memory limits, and no API key in its environment. **It is not a
  sandbox.**
- Prompt-injection screening normalises a copy of the text (NFKC, invisible characters,
  spaced letters) and warns. **It reduces risk but cannot prevent injection.**
- Beta: identity only from Streamlit's Google OIDC sign-in (never headers, widgets or URL
  parameters). Before each request the worst-case cost is reserved in one Postgres transaction
  under an advisory lock and settled afterwards; if the database is unavailable nothing is sent.
  The ledger holds only an HMAC pseudonym of the email, the date and amounts. Users consent to a
  privacy notice and can withdraw consent or delete their data ([docs/PRIVACY.md](docs/PRIVACY.md)).
- Full audit: [evaluations/SECURITY_AUDIT.md](evaluations/SECURITY_AUDIT.md).

## Limitations

- AI quality has only small live samples on fictional data (see above). They are not a measure
  of general accuracy. Mocked tests prove the app's safeguards, not the model's accuracy.
- Structured-output limits (item counts, lengths) are only hints to the API; Pydantic enforces
  them, so a reply can still be rejected. The app re-asks once, naming the failing fields, and
  otherwise shows a clear error (nothing partial is shown; billed usage is counted).
- Private live mode has no authentication. It is meant for one person on their own machine and
  must not be exposed publicly; use beta mode for other people.
- Exact-quote checking flags faithful paraphrases and cannot judge relevance or truth.
- No OCR: scanned PDFs yield no text. Multi-column reading order is heuristic.
- PDF export fonts cover Western European characters only; other characters are refused
  with a message, never dropped.
- English output only (British or American spelling). Scores can vary between runs.
- ATS compatibility is not guaranteed, and nothing here predicts hiring outcomes.

## Future work

- Larger live evaluation with human review, then publish measured results.
- Monitoring and alerts on spend and error rates for the beta.
- Container-level sandboxing for PDF parsing (no network, memory limits on every OS).
- Broader font coverage, OCR (opt-in) and DOCX input.
- Prompt caching for the shared system prompts to reduce input cost.

## Licence

ResumeAI is free software under the **GNU Affero General Public License v3.0 or later**
(AGPL-3.0-or-later). The full text is in [LICENSE](LICENSE); the copyright notice is in
[NOTICE](NOTICE). Copyright (C) 2026 the ResumeAI author. It is distributed WITHOUT ANY
WARRANTY.

It is AGPL because it uses PyMuPDF (AGPL-3.0) for PDF text extraction. If you modify
ResumeAI and let others use it over a network, you must offer them your modified source:
set `RESUMEAI_SOURCE_URL` and the app links to it on every page. Dependency, font and
sample-data licences, and their compatibility, are reviewed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Documentation

- [docs/LIVE_MODE_GUIDE.md](docs/LIVE_MODE_GUIDE.md): run it live with your own API key (step by step)
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): layers, modes, security boundaries
- [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md): GitHub, CI, Streamlit Community Cloud, checklist
- [docs/DEVELOPMENT_GUIDE.md](docs/DEVELOPMENT_GUIDE.md): detailed phase-by-phase notes
- [docs/INTERVIEW_PREP.md](docs/INTERVIEW_PREP.md): explaining the project
- [evaluations/README.md](evaluations/README.md) · [evaluations/SECURITY_AUDIT.md](evaluations/SECURITY_AUDIT.md)
- [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)
