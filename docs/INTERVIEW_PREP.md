# Explaining ResumeAI in interviews

Everything here describes what the project actually does. Measured numbers are marked as
such; AI quality has **not** been measured live yet, so never quote accuracy figures.

## 30-second introduction

"ResumeAI is a portfolio project I built to learn AI engineering. It compares a resume with
a job description using Claude, gives a transparent weighted fit estimate with quotes as
evidence, and drafts a tailored resume and cover letter. The interesting part is the guard
rails: structured outputs validated with Pydantic, Python checks that trace every
generated claim back to the original resume, human approval before export, and a public
demo mode that can't spend money. It has about 670 automated tests and an offline
evaluation framework, and it's open source under the AGPL."

## 2-minute technical explanation

"It's a Streamlit app with a strict layering: the UI only handles state and callbacks, a
service layer decides whether a request is allowed, and the pipelines make the AI calls.

Each step is a single structured request to Claude Sonnet 5.5. The output schema comes from
Pydantic models, so I get JSON in a known shape. I check the stop reason for refusals or
truncation, then validate strictly, and re-ask at most once if validation fails.

The model scores four categories with exact quotes. Python verifies that each quote really
appears in the documents and computes the weighted score, so the model never produces the
final number. For generation, a deterministic validator labels every claim as supported,
paraphrased, needs review or unsupported, by comparing names, dates, numbers and skills
with the original resume. The checks never edit the output; they show the user what to
review. Exports are locked until the user approves the exact content, tracked by a hash.

For safety, documents are kept separate from instructions and escaped, and a heuristic flags
injection attempts. By default the app runs as a public demo that never reads the API key. A
private live mode is switched on by an environment variable, and it has a per-session
spending limit based on worst-case estimates. Uploaded PDFs are parsed in a separate,
resource-limited process.

Finally, I built an evaluation framework: a labelled golden dataset, precision, recall and
F1 for skill extraction, attack scenarios and a spending guard. It runs offline in CI with
mocked responses, and live runs are budgeted and opt-in."

## Challenges

- **Getting reliable structure from an LLM.** I used the API's JSON-schema output with
  strict Pydantic validation. I learned that the API's schema subset ignores min/max
  constraints, so the ranges have to be enforced in Python.
- **Streamlit's rerun model.** Disabled widgets drop browser values, and every click reruns
  the script. A pending-flag pattern guarantees exactly one request per click, with no
  duplicates.
- **Grounding without false confidence.** Exact-quote checks flag faithful paraphrases, so
  the validator has graded levels and treats a quote match as "paraphrase", never as proof.
- **Cost estimation.** Characters ÷ 4 underestimated tokens by about 37% against the one
  measured request, because JSON schemas tokenise densely, so I calibrated the estimate and
  added a safety factor.
- **Untrusted PDFs.** Parsing runs native C code. I moved it into a subprocess with limits,
  and I document clearly that this is not a sandbox.

## Key decisions

- **One model, thinking off, low effort:** predictable cost and behaviour for a
  well-specified extraction task.
- **Score in code, not in the model:** reproducible and not open to argument from document
  text.
- **Deterministic checks rather than LLM-as-judge:** free, testable and independent of the
  generator's blind spots.
- **Demo by default:** the safe failure mode is "no requests", never "paid requests".
- **Report, don't rewrite:** checks never change model output, so problems stay visible.

## Why structured outputs?

The app needs fields such as category scores, quotes and claims, not prose. A schema makes
the response machine-checkable, lets Pydantic reject malformed output, and lets every later
check (quotes, scores, fact checks) work on typed data instead of parsing free text.

## Hallucination mitigation

This works in layers. The prompts forbid new facts and require quotes. Python checks that
quotes exist and that generated names, dates, numbers and skills come from the resume. Terms
that appear only in the job description are flagged. Content is never auto-corrected, and a
human approves before export.

## Why deterministic checks are not enough

They verify *presence*, not *meaning*. A real quote can support the wrong claim, a paraphrase
can exaggerate ("helped with" becoming "led"), and nothing can check whether the original
resume is true. That is why the UI labels these checks as aids and requires human approval.

## Evaluation

The golden dataset was labelled before any live run and is versioned; labels are never
edited to make a model pass. Metrics include micro and macro precision, recall and F1 with
alias matching, quote accuracy, score-range hits, fabrication categories, attack outcomes
(successful, blocked or uncertain), consistency and cost. Offline runs use mocked replies,
clearly labelled MOCKED. The live results are honestly "not measured yet".

## Cost control

- `max_tokens` caps on each request, effort `low`, and at most one validation retry.
- Duplicate prevention and confirmation before regenerating.
- A worst-case estimate is shown and checked against a session limit before each request,
  with failed but billed usage counted.
- The evaluation runner has its own spending guard.

All of these are client-side estimates, so the Anthropic Console spend limit is the real
cap.

## Credential safety in the public demo

The mode comes from the server environment. In demo mode, settings are never loaded, so the
key is never read even if it is present. The service layer refuses live calls independently
of the UI, and tests prove that no client is created even when pending flags are forced on.
The PDF worker's environment is also stripped of the key.

## What the project cannot guarantee

Accuracy (not yet measured live), resistance to prompt injection, ATS compatibility, hiring
outcomes, the truthfulness of the user's resume, or complete isolation of the PDF parser.

## 15 likely questions

1. **How do you stop the model inventing experience?** Through prompts, quote verification,
   claim-level fact checks against the resume, no auto-correction, and human approval.
2. **Why compute the score in Python?** It is reproducible and explainable, and text in a
   document can't move it directly; the weights are in one place (`scoring.py`).
3. **What happens if Claude returns invalid JSON?** Pydantic rejects it and the app asks
   again once. A second failure becomes a clear error, and the usage is still recorded.
4. **What about refusals or truncation?** The app checks `stop_reason` before reading the
   content and never retries these, because a retry would usually fail the same way and cost
   money.
5. **How did you test without paying?** A mocked client, AppTest for the UI, a guard that
   fails any test that creates a real client, and a socket guard in the evaluations.
6. **How do you handle prompt injection?** Instructions stay in the system prompt; documents
   are escaped inside tags; a heuristic warns about suspicious text; and the score and checks
   are in Python. It reduces risk but doesn't eliminate it.
7. **What did the detector miss, and how did you fix it?** Full-width and zero-width
   obfuscation, "ignore your rules" phrasings and bare "SYSTEM:" lines. It now normalises a
   copy of the text, and regression tests cover both attacks and benign multilingual text.
8. **How is the public demo kept free?** It is the default mode, it never reads the key,
   live calls are refused at two layers, and tests check this even when a key is present.
9. **Why a subprocess for PDFs, and what are its limits?** A crash or memory blow-up ends the
   child process, not the server. It is not a sandbox: there is no network isolation, it runs
   as the same user, and the memory limit is enforced only on Linux.
10. **How do you estimate cost?** Characters ÷ 4 × 1.6, calibrated on one measured request.
    The worst case assumes the full `max_tokens` output plus a retry. These are estimates,
    not billing data.
11. **How would you scale it?** Add authentication, server-side quotas, a persistent store
    with retention rules, containerised parsing, prompt caching, and real evaluation data.
12. **Why Streamlit?** It made it fast to build an interactive workflow in Python. Its rerun
    model needed careful state handling (pending flags, widget value preservation).
13. **What does your evaluation measure?** Skill precision, recall and F1, quote accuracy,
    score ranges, fabrications, attack outcomes, consistency, cost and latency, plus a human
    rubric. Live results haven't been run yet.
14. **What would you do differently?** Choose the PDF library with licensing in mind from the
    start, and set up CI on day one.
15. **What licence issues did you find?** PyMuPDF is AGPL. I compared it with pypdf on
    fictional test files and kept PyMuPDF, because it repairs damaged files better. So the
    project is AGPL-3.0-or-later, and the demo links to its source code on every page.

## Resume bullets (factual)

- Built ResumeAI, a Streamlit and Claude Sonnet 5.5 application that scores resume-to-job fit
  with evidence quotes and generates tailored resumes and cover letters. Pydantic-validated
  structured outputs and deterministic Python fact checks flag any claim not grounded in
  the source resume.
- Designed the safety controls: a default public demo mode that never reads API credentials,
  a per-session spending limit checked before each request, human approval before export,
  and PDF parsing in a resource-limited subprocess, verified by about 670 mocked pytest and
  Streamlit AppTest tests.
- Created an offline-first evaluation framework (a versioned golden dataset, precision,
  recall and F1, prompt-injection scenarios, a spending guard and a human review rubric),
  run in GitHub Actions CI with dependency auditing.
