# ResumeAI - development guide

Detailed, phase-by-phase notes (Phases 1-9) for developers. The portfolio overview is in the
main [README](../README.md); the architecture in [ARCHITECTURE.md](ARCHITECTURE.md).

> Phase 10 changes: the app starts in the **public demo mode** unless `RESUMEAI_MODE=live`
> is set (see the README). Everything below about live analysis, generation and PDF upload
> describes private live mode.

## Features

- Upload or paste a resume and a target job description
- Weighted job-fit score (0-100)
- Matched skills and missing requirements
- Rewritten resume bullet points
- Tailored, ATS-friendly resume with PDF download
- Personalised cover letter

ResumeAI is instructed never to invent experience, qualifications, skills or achievements, and
flags generated claims it cannot trace to the resume (a design goal, not a guarantee).

## Tech stack

Python 3.12 · Streamlit · Anthropic Claude API · Pydantic · python-dotenv · PyMuPDF (PDF reading)
· ReportLab (PDF export) · Pytest

## Project structure

```
app.py            Streamlit dashboard (entry point): layout and session state
ui_service.py     Frontend service layer: runs analyses, reads PDFs, demo mode, safe errors
document_parser.py  Local PDF text extraction with limits and safe errors (PyMuPDF)
resume_generator.py Tailored resume generation (one structured Claude request)
resume_validator.py Deterministic fact checks of generated resumes (pure Python)
resume_formatter.py Section text, styles, plain-text and preview rendering (pure Python)
cover_letter_generator.py  Cover letter generation (one structured Claude request)
pdf_exporter.py   Resume and cover letter PDFs in memory (ReportLab, no API)
helper.py         Settings, Claude API wrapper (llm / llm_json), usage & cost tracking
prompts.py        System prompt, scoring rubric and prompt builder
schemas.py        Pydantic models for Claude's structured analysis
matcher.py        Matching pipeline: validate -> prompt -> Claude -> check -> score
scoring.py        Weights and the weighted-score formula (pure Python)
evidence.py       Checks Claude's quotes against the documents (pure Python)
scripts/          Gated live checks (test_connection.py, test_matcher_live.py) and
                  make_sample_pdfs.py (fictional test PDFs, offline),
                  test_resume_generation_live.py, test_cover_letter_live.py (gated,
                  dry run by default)
evaluations/      Phase 9 evaluation framework: golden dataset, metrics, runner, reports
                  (offline by default; see evaluations/README.md)
tests/            Pytest suite (mocked, no API calls)
examples/         Fictional resume, job description and example analysis JSON
```

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then fill in your own values; never commit .env
```

## Model and cost decisions

- **Model:** Claude Sonnet 5.5 only (`claude-sonnet-5-5`), configured via `ANTHROPIC_MODEL`.
  No multi-model routing.
- **Budget:** $5 initial API credit, so cost-efficient defaults are used:
  thinking off (`between_tools`), effort `low`, `max_tokens=1024`.
- **Pricing used for estimates** (USD per million tokens, verified 2026-12-07 on the
  [Sonnet 5.5 overview](https://platform.claude.com/docs/en/models/sonnet-5-5/overview)):
  input $2, output $10, cache write $2.50, cache read $0.10. Override in `.env` if prices change.
- **Usage tracking:** every call records token counts and estimated cost
  (no prompt or resume text). Check real spend in the Anthropic Console.
- **Retries:** the SDK retries rate limits, server errors and network failures (default 2);
  structured output is re-asked at most once if it fails validation.

## How a match is analysed

```
resume + job text
  -> validate_document()      empty / too short / too long?  -> error, no API call
  -> build_analysis_prompt()  documents wrapped in <job_description> / <resume> tags
  -> llm_json(ResumeAnalysis) ONE structured request to Claude Sonnet 5.5
  -> Pydantic validation      shape, types, 0-100 ranges, required fields
  -> check_evidence()         every quote looked up in the source documents (Python)
  -> MatchResult              final_score calculated in Python + evidence_issues
```

```python
from matcher import analyze_match
result = analyze_match(resume_text, job_text)
result.final_score        # 0-100, computed in Python
result.analysis           # Claude's validated ResumeAnalysis
result.evidence_issues    # unverified quotes (errors) and heuristic warnings
```

**Evidence checking.** Claude must quote the resume and job description exactly. Each quote is
normalised (Unicode, curly quotes, dashes, case, whitespace; bullet symbols and trailing
punctuation ignored) and searched for in the normalised document. Quotes that are not found are
reported as errors; nothing is deleted or rewritten. Warnings flag skills listed as both
matched and missing, "missing" skills whose name appears in the resume, rewrites that add
numbers, and high scores with no evidence. Limitations: faithful paraphrases are reported as
unsupported, a real quote can still be used for the wrong claim, and nothing checks whether
the resume itself is true.

**Prompt-injection safeguards.** Instructions live only in the system prompt; documents are
wrapped in tags (with those tags escaped inside the text) and treated as data. Instruction-like
phrases trigger a warning. The final score is calculated in Python and quotes are verified,
which limits what an injection could change. These measures reduce risk; they cannot
guarantee the model is never influenced.

**Input limits.** Each document needs at least 50 characters; the resume may be up to 30,000
characters and the job description up to 20,000 (roughly 7,500 and 5,000 tokens).

## Job-fit scoring

Claude scores four categories from 0 to 100, each with evidence from the resume.
The final score is calculated in Python, never by the LLM:

| Category | Weight |
|---|---|
| Required skills | 50% |
| Experience level | 25% |
| Domain knowledge | 15% |
| Tools and technologies | 10% |

Each category is scored with a shared rubric: 90-100 all requirements evidenced, 70-89 most,
40-69 partial, 1-39 little, 0 none. If the job description says nothing about a category (for
example, it names no tools), Claude marks it not applicable and its weight is shared
proportionally among the other categories, so an absent requirement is not counted as a 0.

"Missing skills" are job requirements not evidenced in the provided resume. They are not a
judgement that the candidate lacks the skill. Schema validation guarantees the output's
structure, not that its claims are true.

`examples/sample_analysis.json` is a hand-written illustration (not real model output) of the
analysis format for the fictional sample resume and job. Every quote in it passes the evidence
check, and its weighted score is 79.

## Test the live API connection

```bash
python scripts/test_connection.py         # dry run: checks config, no API call
python scripts/test_connection.py --yes   # one live request, costs well under $0.001

python scripts/test_matcher_live.py        # dry run: validation + cost estimate, no API call
python scripts/test_matcher_live.py --yes  # one full analysis of the fictional samples, ~$0.02-0.04
```

## Run the app

```bash
source .venv/bin/activate
streamlit run app.py            # opens http://localhost:8501
```

1. **Explore without an API key:** click **View offline demo**. It shows the full dashboard for the
   fictional sample documents using the hand-written `examples/sample_analysis.json`. It is
   labelled as a demo, sends nothing to Anthropic and costs nothing.
2. **Run a live analysis:** with `.env` configured, paste a resume and job description (or click
   **Load sample documents**) and click **Analyse resume**. One request is sent to Claude Sonnet 5.5
   (about $0.035 for the samples).
3. **Use a PDF resume:** choose **Upload PDF**, upload a text-based PDF, review and edit the
   extracted text, then click **Analyse resume**. Uploading and extraction are free and never start
   an analysis.

The dashboard shows the job-fit estimate, matched and missing qualifications, and rewrite
counts, then tabs for category scores and weights, skills, resume improvements,
recommendations, evidence checks and API usage.

### How the frontend works

`app.py` only draws the page and manages `st.session_state`; `ui_service.py` (no Streamlit code)
calls the existing backend (`analyze_match`, `effective_weights`, `check_evidence`).

- **One request per click.** The Analyse button's callback validates the input (free) and marks
  one analysis as pending. The next run disables every control, runs the analysis once, stores
  the outcome and redraws. Reruns never repeat a request, and identical documents that already
  have a live result cannot be re-analysed by accident.
- **Stale results.** Results are tied to a fingerprint (hash) of the analysed documents. Editing
  either document marks them out of date until you analyse again.
- **Per-session usage.** Each analysis records its tokens in its own tracker, including retries
  and failed responses that were still billed. The sidebar total belongs to your browser
  session only. **Reset session** clears your documents and results but keeps the usage total,
  since that money was already spent.

### PDF upload

```
PDF bytes -> document_parser.extract_pdf_text()   local, free, in memory
          -> editable "Resume" text box            you review and correct the text
          -> Analyse resume -> analyze_match()     the same pipeline as pasted text
```

- **Supported:** text-based PDFs (exported from Word, Google Docs, LaTeX and similar), up to
  **10 MB** and **20 pages**. Analysis accepts up to **30,000** characters of resume text.
- **Not supported:** scanned or photographed PDFs (no OCR yet; you are asked to upload a
  text-based PDF or paste the text), password-protected PDFs, DOCX.
- **How text is read:** PyMuPDF groups each page's text into blocks (paragraphs or columns) and
  ResumeAI sorts whole blocks top to bottom, then left to right, so side-by-side columns are not
  mixed line by line. Whitespace is tidied; line breaks are kept; ligatures such as "ﬁ" become
  "fi".
- **Always reviewed:** extracted text goes into the same editable box used for pasting. That
  exact text, not the PDF, is what gets analysed. Text over 30,000 characters is never cut:
  it is shown with a warning so you can shorten it.
- **Validated by content:** the parser checks that the file really starts like a PDF (`%PDF-`),
  not just its name or type, then checks size, pages, encryption and damage before extracting.
- **Parsed once per upload:** the uploader's change callback runs only when the file changes, so
  reruns never re-parse. A SHA-256 fingerprint of the file detects re-uploading the same file
  (kept as is, with your edits). A new file always clears the previous document's text first,
  even if the new file turns out to be unreadable.
- **Warnings** appear for pages with no text (possibly scanned), damaged files that MuPDF had to
  repair, characters that could not be decoded (unusual fonts), attachments (ignored), and text
  over the analysis limit.

**Extraction limits.** Multi-column layouts, tables, text boxes, icons, unusual or embedded
fonts and scanned pages can produce missing, merged or out-of-order text. Always read the
extracted text before analysing it.

### Privacy and cost controls

- Uploaded PDFs are read by ResumeAI itself (on your computer when you run it locally). The PDF
  file is never sent to Anthropic; only the reviewed text is, and only when you click
  **Analyse resume**. Upload and extraction cost nothing.
- The app keeps no copy of PDF bytes in session state: only the extracted text and metadata
  (name, size, pages, character count, fingerprint, warnings). Streamlit itself holds the
  uploaded file in its in-memory upload store until you remove it (×), reset, or close the tab.
- Documents are sent to Anthropic only when you click **Analyse resume**; the page says so.
- Documents and results live only in your browser session's memory: not cached across users,
  not written to disk, not logged.
- Text from documents and from Claude is escaped before display, so pasted content cannot inject
  links, images or formatting.
- Errors are shown as plain messages; tracebacks never reach the browser
  (`.streamlit/config.toml`). The API key is never displayed.

## Tailored resume generation (Phase 7)

After a live analysis, **Generate tailored resume** writes a complete resume for the job from
your own resume. It is a **separate paid request** (about $0.05 for the fictional sample) and
never runs automatically.

### Architecture and data flow

```
step 1  analyze_match()      resume + job                -> ResumeAnalysis (validated, checked)
step 2  generate_resume()    resume + job + analysis     -> GeneratedResume (structured output)
           |                 + preferences
           +-> check_generated_resume()  (resume_validator.py, free)  -> FactCheck list
           +-> build_sections()          (resume_formatter.py, free)  -> editable plain text
UI      edit sections -> re-check edited text -> human approval -> copy plain text
```

- **Prompt chaining:** the validated output of step 1 becomes input to step 2. Only useful,
  already-validated parts are passed on (summary, matched skills with evidence, skills *not*
  evidenced, suggested rewrites); scores are left out.
- **Context engineering:** each input has a role stated in the system prompt: the resume is the
  *only* source of facts, the job description is the *target* (never evidence), the analysis is
  *advisory* (may be wrong; its "missing" items must not be added). Each sits in its own escaped
  tag (`<resume>`, `<job_description>`, `<previous_analysis>`), preferences come from fixed option
  lists, and instructions live only in the system prompt.
- **Structured generation:** `llm_json(ResumePartProfile)` + `llm_json(ResumePartHistory)` (unchanged helper: retries, errors, usage
  tracking). Every field is required but may be empty (`""`, read back as not stated) or an empty list, so Claude is never forced
  to invent a phone number or a certification. Each factual item carries `source_quotes` (exact
  resume lines) used only for checking; the formatter never shows them.
- **Two requests (since 2026-12-07):** the full resume schema was too large for the API's
  structured-output grammar. Generation therefore asks for the *profile* sections first
  (`max_tokens=4,000`) and the *history* sections second (`8,000`). Both requests send the
  same documents. Python merges the halves, re-validates them, and checks for duplicates.
  Each request may use one validation retry. There are no extra AI calls for checking and no
  automatic re-analysis. Thinking is off and effort is `low`. Details:
  `evaluations/TWO_REQUEST_SPLIT_2026-12-07.md`.

### Factual consistency checks

`resume_validator.py` compares every name, title, date, degree, certification, skill, number,
project and quote with the original resume and grades it:

| Level | Meaning |
|---|---|
| Supported | Found in your resume (after normalisation). |
| Reworded | Key words or cited quotes are in your resume, but the wording is new: read it. |
| Needs review | Cannot be confirmed (no quote, reworded job title, job-description term in the summary, your own edits that add numbers or job terms). |
| Unsupported | Not in your resume: a new employer, degree, certification, date, number, contact detail, a skill found only in the job description, or a "quote" that is not in the resume. |

Terms that appear in the job description (or the analysis) but not in the resume are never
accepted as facts. Nothing is removed or changed automatically.

**Limitations:** these checks cannot prove accuracy. A sentence can reuse your words and still
overstate your role (the demo's "strengthening automated test coverage" passes as a reworded
item); numbers written as words, implied seniority and inflated verbs are not detected; true
facts can be flagged (synonyms, unusual date formats); job-only terms are detected from
capitalised words, acronyms and listed skills only. You are the final check.

### Human review workflow

1. Read the **Preview**; compare with your original in **Compare and changes** (your original
   resume is never modified).
2. Fix anything in **Edit sections**. Edits survive reruns, are re-checked, and **withdraw any
   approval**; **Discard my edits** restores the generated version.
3. Work through the **Fact check** tab (unsupported items first).
4. Tick the confirmation and **Approve this version**. The approval is tied to a hash of the
   content: any later edit removes it. Switching style (ATS-friendly, Modern, Graduate) only
   changes order and headings, so it keeps edits and approval and costs nothing.
5. Download or copy it from **Review and download** (see below). Out-of-date resumes
   (documents changed since generation) cannot be approved, copied as current or exported.

### Cost controls

- Generation needs a **current live analysis of exactly the documents in the editors**. The demo
  analysis and stale analyses cannot be used.
- One click = one request; reruns never repeat it; every control is disabled while it runs.
- **Regenerating requires ticking a confirmation** (single use), because it is another charge and
  replaces your edits.
- Usage is tracked per generation and per session, separately from analysis: the sidebar shows
  analysis, generation and total cost. Failed attempts that were billed are included. Reset
  clears content, edits and approval but never resets incurred costs.
- Measured estimate for the samples (dry run): ~6,000 input + ~4,000 output tokens, about
  **$0.05**; worst case (output cap + one validation retry) about **$0.22**.

### Privacy

Generated resumes, edits and approval live only in `st.session_state` (this browser tab), are
never cached globally, written to disk or logged (logs hold counts only). Generation sends the
reviewed resume text, the job description and the analysis to Anthropic, and only when you click
the button. AI text is always escaped before display.

### Offline demo

**View offline demo** also loads `examples/sample_generated_resume.json`: an **illustrative,
hand-written** tailored resume for the fictional samples, labelled as not actual Claude output.
Every fact in it is supported by the sample resume (31 supported, 5 reworded, 0 flagged). Preview,
editing, styles, fact checks and approval all work with no API key and no cost.

## PDF export and cover letters (Phase 8)

### PDF generation architecture

```
approved sections (your edits included) --+--> resume_formatter (order, headings)
                                          +--> pdf_exporter.render_resume_pdf(style, paper) --> bytes
approved letter parts --------------------+--> pdf_exporter.render_cover_letter_pdf(paper)   --> bytes
```

- `pdf_exporter.py` uses ReportLab's layout engine ("platypus"): text becomes *flowables*
  (paragraphs, spacers, rules) that are measured, wrapped to the page width and flowed onto
  as many pages as needed. Headings use *keep with next*, so a heading is never stranded at
  the bottom of a page.
- Everything happens **in memory** (`io.BytesIO`): no file is written, nothing is fetched,
  and no API request is made. Rendering is deterministic (same input, same bytes).
- Every piece of text is **escaped** before it reaches ReportLab's paragraph markup, so a `<b>`,
  `<a href>` or `&` in a resume is printed literally, never interpreted.
- Fonts: **Bitstream Vera**, bundled inside the ReportLab package and embedded in the PDF.
  It covers Western European text and common punctuation. A few symbols are replaced by
  documented equivalents (e.g. `→` becomes `->`, `✓` becomes `+`) and the app says so.
  Any other character the font cannot draw (e.g. `ř`, `ź`, Chinese, Arabic, emoji) **stops the
  export with a message naming the character**: text is never dropped silently. The TXT
  download always keeps every character.
- No content is ever cut or shrunk to fit a page: long resumes continue on more pages at the
  same font size; a cover letter is one page when it fits naturally.

### Templates

| Style | Layout |
|---|---|
| ATS-friendly | Single column, black text, upper-case conventional headings with a thin rule, standard order (summary, skills, experience, projects, education). |
| Modern | Single column, navy accent for the name, headings and rules, grey contact line, experience first. |
| Graduate | Simple single column; education and projects first, then skills and experience. |

All templates keep selectable text in a logical reading order. The ATS-friendly template follows
common guidance (one column, standard headings, no tables or images), but **no format can
guarantee how a particular applicant tracking system reads a file**. Exports contain only the
resume: never source quotes, fact checks, warnings, change explanations, scores or usage.

### Approval and export workflow

1. Approve the exact content (Phase 7 approval hash).
2. Choose the **paper size** (A4 or US Letter) and click **Prepare PDF**. PDFs are never
   created automatically on rerun.
3. **Download resume PDF** / **Download resume TXT**. The TXT download needs approval too.
4. The prepared PDF is tied to a key: *content hash + style + paper*. Any edit, style change or
   paper change makes the old PDF disappear until you prepare it again; an edit also withdraws
   approval. Stale documents cannot be exported at all.
5. File names are ASCII only (e.g. `Alex_Rivera_Resume_ATS.pdf`): no path separators or
   control characters.

### Cover letter generation (prompt-chaining step 3)

```
analysis (step 1) -> approved tailored resume (step 2) -> generate_cover_letter() (step 3)
                                                            |
  inputs: original resume (authoritative facts) · job description (role and employer facts)
          · analysis (advisory) · approved tailored resume (wording only, not evidence)
          · your notes (hiring manager name, motivation: your own statements)
                                                            |
  llm_json(GeneratedCoverLetter) -> check_cover_letter() -> edit -> approve -> PDF / TXT
```

- Allowed only with a **current live analysis** and an **approved, current tailored resume**.
- One request (`max_tokens=4,000`, thinking off, effort `low`) plus at most the existing single
  validation retry; no extra AI calls for checking; nothing else is re-run automatically.
- Tone (professional, concise, enthusiastic), English variant, the optional hiring manager
  name and your notes are sent only when you click **Generate cover letter**. Changing them
  never sends anything. Regenerating needs a single-use confirmation.
- Without a hiring manager name the letter uses a generic greeting; without your notes it
  must not invent motivations (the `motivation` paragraph may be null).
- The letter becomes **out of date** when the documents or the approved resume content change.

### Cover letter fact checks

`resume_validator.check_cover_letter()` checks the letter sentence by sentence:

- name and contact details against the resume; role and employer against the job description;
  the recipient and greeting against the name **you** supplied;
- quotes against the right source (resume quotes vs. quotes from your notes);
- new numbers (unsupported; numbers from the job description need review);
- names, products or acronyms found in no source; degrees and certifications the resume does
  not show; first-person sentences that claim experience with job-only terms (unsupported) or
  merely mention them (review);
- praise or claims about the employer that the job description does not state
  ("award-winning", "your culture", "industry-leading" ...);
- a motivation paragraph without your notes (review).

Your own notes are shown in the **Fact check** tab as *facts you supplied*, separate from the
AI's claims. **A letter with no flags is not verified**: exact quotes prove that text exists, not
that the letter describes it fairly; tone, emphasis and reworded sentences need your judgement.

### Cost

| Request | Typical | Worst case (output cap + 1 retry) |
|---|---|---|
| Analysis (measured) | ~$0.035 | ~$0.18 |
| Tailored resume (estimate) | ~$0.05 | ~$0.22 |
| Cover letter (estimate) | ~$0.02-0.03 | ~$0.10 |
| PDF / TXT export, style or paper changes, edits, fact checks | $0 | $0 |

The sidebar shows analysis, resume generation and cover letter costs separately, plus the total,
including billed failed attempts. Reset clears content and prepared downloads, never incurred costs.

### Privacy

Prepared PDF bytes, letters, your notes and edits live only in `st.session_state` (this browser
tab). Nothing is written to disk, cached globally or logged (logs hold counts and exception
types only). Downloads go straight from memory to your browser.

### Offline demo

**View offline demo** now also loads `examples/sample_cover_letter.json`, an **illustrative,
hand-written** letter for the fictional samples, with fictional candidate notes (it scores
6 supported, 4 reworded, 0 flagged; 223 words, slightly under the usual range because nothing
was added just for length). With no API key and no cost you can edit and approve both
documents, export all three resume styles in A4 or US Letter, and download the cover letter as
PDF and TXT.

## Test

```bash
pytest            # 580 tests: backend, prompts, schemas, PDF parsing and export, generation,
                  # cover letters, service layer, UI, evaluation framework
```

All tests are offline. UI tests use Streamlit's `AppTest` with a mocked API client and a guard
that fails any test that tries to create a real Anthropic client. Test PDFs are fictional and
generated in memory (`tests/pdf_fixtures.py`); AppTest simulates uploads with
`file_uploader.set_value(...)`.

### Manually testing PDF upload

```bash
python scripts/make_sample_pdfs.py   # fictional PDFs in outputs/sample_pdfs/ (git-ignored)
streamlit run app.py
```

Choose **Upload PDF** and try each file: `1_text_resume.pdf` (clean extraction),
`2_two_column.pdf` (columns kept apart), `3_scanned_image_only.pdf` (asks for a text PDF or
paste), `4_partially_scanned.pdf` (warning about the missing page), `5_password_protected.pdf`,
`6_not_really_a_pdf.pdf` and `7_too_many_pages.pdf` (clear errors). Also check: editing the text,
replacing and removing (×) the file, switching to **Paste text**, **Reset session**, and that the
sidebar cost stays unchanged by uploads. Then try one of your own PDFs; nothing is sent until you
click **Analyse resume**.

### Manually testing resume generation

```bash
python scripts/test_resume_generation_live.py        # free dry run: inputs + cost estimate
python scripts/test_resume_generation_live.py --yes  # optional: ONE paid request (~$0.05)
streamlit run app.py
```

1. **Free:** click **View offline demo**, scroll to **Tailored resume**. Try the three styles,
   edit the summary (add "Streamlit" or a number and watch the Fact check tab), discard edits,
   approve, edit again (approval is withdrawn), then **Reset session**.
2. **Paid (~$0.09 total):** **Load sample documents** -> **Analyse resume** (~$0.035) ->
   **Generate tailored resume** (~$0.05). Check the sidebar shows both costs separately, the
   Generate button turns into a confirmation-gated **Regenerate**, and changing a document marks
   both the analysis and the resume out of date.

### Manually testing PDF export and cover letters

```bash
python scripts/test_cover_letter_live.py        # free dry run: inputs + cost estimate
python scripts/test_cover_letter_live.py --yes  # optional: ONE paid request (~$0.03)
streamlit run app.py
```

1. **Free:** **View offline demo**. In **Tailored resume -> Review and download**: approve, pick a
   paper size, **Prepare PDF**, download PDF and TXT. Switch style and paper (the PDF must be
   prepared again), edit a section (approval and the PDF disappear). Open the PDFs and check the
   layout, page breaks and that you can select and copy the text.
2. In **Cover letter**: read the fact checks and *facts you supplied*, edit the body (add
   "At Google I led 50 engineers." and watch the flags), discard edits, approve, prepare and
   download the PDF and TXT. Edit the tailored resume: the letter becomes out of date.
3. **Paid (~$0.11 total):** **Load sample documents** -> **Analyse** -> **Generate tailored
   resume** -> approve it -> optionally add a hiring manager name and notes -> **Generate cover
   letter**. Check the three costs in the sidebar and that **Regenerate** needs confirmation.

## AI evaluation (Phase 9)

Software tests check that the code does what it was written to do. The evaluation framework
in `evaluations/` measures how well the AI does the task, using a fixed, labelled, fictional
dataset. It does not depend on Streamlit and reuses the app's own pipeline, fact checks and
pricing.

- **Golden dataset** (`evaluations/datasets/golden_v1.json`): 20 cases.
  - 4 strong, 4 partial, 3 weak, 3 graduate or career-change, 2 ambiguous and 4 adversarial.
  - They cover software, data and AI engineering roles.
  - There are also 9 fairness and robustness variants and 8 prompt-injection attacks.
  - The labels were written before any live run. They are engineering expectations, not
    hiring decisions.
- **Metrics:**
  - precision, recall and F1 for matched and missing skills (micro and macro)
  - required-vs-preferred accuracy, quote accuracy, score-in-range rate and category
    applicability
  - matched/missing contradictions and structured-output validity
  - critical fabrications in resumes and letters
  - attack outcomes (successful, blocked or uncertain)
  - score consistency, latency, tokens and cost
- **Safety rails:**
  - The runner is offline and free by default.
  - Paid runs need `--live --yes`.
  - A client-side `--max-usd` limit (at most $5) is checked before every request.
  - An offline network guard fails any real connection.
- **Current results:** offline only.
  - 22 of 22 mocked scenarios (evaluator self-tests) behave as expected, 12 of 12 PDF
    checks pass, and there were 0 network attempts.
  - **No live model results exist yet**, so every model-quality target is reported as
    NOT MEASURED.

```bash
python -m evaluations.runner                                    # offline, free
python -m evaluations.runner --live --cases strong-01 partial-02 weak-01 grad-01 adv-01   # dry run
python -m evaluations.runner --live --yes --cases strong-01 partial-02 weak-01 grad-01 adv-01 --max-usd 1.00
```

Details: [evaluations/README.md](../evaluations/README.md). Human rubric:
[evaluations/HUMAN_REVIEW.md](../evaluations/HUMAN_REVIEW.md). Security and deployment audit:
[evaluations/SECURITY_AUDIT.md](../evaluations/SECURITY_AUDIT.md).

## Known limitations

- No OCR (scanned PDFs) and no DOCX upload yet. Complex PDF layouts may extract imperfectly.
- Generated resumes and cover letters can still contain subtle inaccuracies the checks cannot
  detect (deterministic checks cannot judge meaning); human review and approval are required.
- No format, including the ATS-friendly template, can guarantee how an applicant tracking system
  parses a file. PDF text extraction tests prove the text is present and ordered, not the visual
  quality on every viewer.
- The PDF font (Bitstream Vera) covers Western European languages only; other scripts stop the
  PDF export (the TXT download works). A wider font such as Noto Sans could be added later.
- Cover letters have no date or postal address lines; add them in the editor if you need them.
- Sections the original resume lacks cannot be added in the editor; edit the original resume
  and regenerate instead. Generation and approval are not saved between sessions.
- PyMuPDF is AGPL-3.0 (see below); the PDF parser needs isolation before public deployment; and
  Streamlit keeps an uploaded file in its in-memory store until it is removed (×) or the tab
  closes.
- The live request blocks the page for up to a minute; there is no cancel button.
- Session data is in memory: it is lost on page refresh or server restart, and usage totals are
  per tab, not per account.
- Costs are estimates from published prices; the Anthropic Console shows actual billing.
- Evidence checks confirm that quotes exist, not that claims are relevant or true.

## Roadmap

1. Project scaffolding ✅
2. LLM API integration ✅
3. Pydantic schemas and structured outputs ✅
4. Resume matching engine and weighted scoring ✅
5. Streamlit frontend ✅
6. PDF upload and text extraction ✅
7. AI resume generation ✅
8. PDF export and cover letter generation ✅
9. Testing and evaluation ✅ (framework; live results pending)
10. Documentation and deployment

## PyMuPDF licence

PDF extraction uses [PyMuPDF](https://pymupdf.readthedocs.io/) (MuPDF), which is **dual
licensed: GNU AGPL-3.0 or a commercial licence from Artifex**.

- Personal and local use: no obligations.
- Publishing this code: the project must be distributed under AGPL-3.0-compatible terms
  (AGPL-3.0 is the simplest choice; add a LICENSE file before publishing).
- Running it as a public web service (AGPL section 13): users of the service must be offered
  the complete corresponding source code, e.g. a link to the public repository.
- Closed-source or commercial use requires an Artifex commercial licence, or switching to a
  permissively licensed library such as `pypdf` (BSD).

ResumeAI pins `pymupdf==1.28.2`, a single self-contained package. The 2.x releases also install
`pymupdf4llm`, `pymupdf_layout`, `onnxruntime` and other packages this project does not need.

## ReportLab and font licences

- **ReportLab 5.1.3** (open-source edition): BSD licence. It depends on `pillow` (MIT-CMU) and
  `charset-normalizer` (MIT), both already installed by Streamlit, so no new transitive packages
  were added.
- **Bitstream Vera** fonts (`Vera.ttf`, `VeraBd.ttf`, `VeraIt.ttf`, `VeraBI.ttf`) ship inside the
  ReportLab package (`reportlab/fonts/bitstream-vera-license.txt`). The licence allows embedding
  and redistribution with software (not selling the fonts on their own). No font files are
  copied into this repository and nothing is downloaded at run time.

## Remaining risks of parsing untrusted PDFs

PDF is a complex format, and MuPDF is written in C. ResumeAI reduces the risk (content
validation, 10 MB / 20 page / 100,000 character limits, no JavaScript, links or attachments,
in-memory only, no raw parser errors shown), but a malicious PDF could still exploit an
unknown MuPDF bug or use a lot of CPU or memory, and the parser runs inside the web server
process. This is acceptable for running locally with your own files. **Before a public
deployment (Phase 10):** run extraction in an isolated, resource-limited worker (separate
process or container with CPU, memory and time limits and no network), keep PyMuPDF
updated for security fixes, and add rate limiting.
