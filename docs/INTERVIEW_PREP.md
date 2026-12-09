# Explaining ResumeAI in interviews

Everything here describes what the project actually does (updated 2026-12-09, after the invite-only
beta launch). Measured numbers are marked as measured; live samples were small, so never quote them
as general accuracy.

## Elevator pitches

### 30 seconds
"ResumeAI is an AI resume builder and job matcher I built with Claude and Streamlit. It scores how well
a resume fits a job with quoted evidence, then writes a tailored resume and cover letter. The
interesting part is the guard rails: structured outputs validated with Pydantic, Python fact checks
that trace every generated claim back to the original resume, human approval before export, and
spending limits enforced in a database. It's deployed as a public demo plus an invite-only beta with
Google sign-in, and it has nearly a thousand automated tests."

### 2 minutes
"The app is layered: Streamlit handles only UI state, a service layer decides whether a request is
allowed, and separate pipelines make the AI calls through one helper module.

Each step uses Claude Sonnet 5.5 with JSON-schema structured output generated from Pydantic models.
I check the stop reason for refusals or truncation, validate strictly, and re-ask once if validation
fails, telling the model which field broke which limit.

For matching, the model scores four categories with exact quotes; Python verifies the quotes exist and
computes the weighted score. For generation, a deterministic validator labels every claim as
supported, paraphrased, needs review or unsupported by comparing names, dates, numbers and skills with
the original resume. Checks never edit output; the user approves the exact content, tracked by a hash,
before PDF export.

For the beta, users sign in with Google; only verified emails on an invite list get live AI. Before
each request the worst-case cost is reserved in Postgres under an advisory lock, and settled after the
response, so per-user daily and global monthly limits can't be bypassed even by concurrent requests.
If the database is down, nothing is sent. Users must consent to a privacy notice and can delete their
data. I also built an evaluation framework with a labelled golden dataset that runs offline in CI."

---

## Project and motivation

**1. Why did you build this?**
To learn AI engineering end to end on a real problem: structured outputs, grounding, evaluation,
cost control, security and deploying to real users, not just a prompt in a notebook.

**2. What was the hardest part?**
Making generated content trustworthy. LLMs paraphrase and embellish, so I built a deterministic fact
checker with graded levels and kept a human approval step, instead of trusting the model.

**3. What are you most proud of?**
The fail-safe design: the public demo cannot spend money even if a key is present, and the beta
refuses requests when it cannot verify identity, consent or spending, rather than letting them through.

---

## LLM engineering

**4. Why structured outputs instead of free text?**
The app needs typed fields (scores, quotes, claims). A JSON schema makes output machine-checkable,
Pydantic rejects malformed replies, and every later check works on typed data instead of parsing prose.

**5. What happens if Claude returns invalid JSON or breaks the schema?**
Pydantic rejects it, and the app re-asks once, adding a note naming the failing fields and limits
(e.g. "warnings: at most 5 items allowed, got 7"), with no document content. A second failure becomes a
clear error, nothing partial is shown, and billed usage is still recorded.

**6. Why can a schema-constrained reply still fail validation?**
The API enforces structure, but not constraints like maxItems, maxLength or minimum. The SDK moves
those into field descriptions as hints. Pydantic enforces them on the reply, so validation is the real
gate. This caused a real beta bug that I diagnosed from token counts and fixed.

**7. How do you handle refusals and truncation?**
Check `stop_reason` before reading content. Refusals and `max_tokens` cut-offs are never retried,
because a retry would usually fail the same way and cost money.

**8. Why one model, thinking off, low effort?**
Extraction and rewriting are well specified, so predictable cost and latency mattered more. The model
ID is validated in code, because the request parameters are model-specific.

**9. Why did you split resume generation into two requests?**
The API rejected the full resume schema: "the compiled grammar is too large". Removing unions wasn't
enough, so I split it into a profile part and a history part, each probed and accepted, then merged
and re-validated in Python. If part 2 fails, no partial resume is shown.

**10. Why compute the score in Python?**
It's reproducible and explainable, the weights live in one place, and text in a document can't argue
the model into a higher number.

---

## Hallucination and grounding

**11. How do you stop the model inventing experience?**
Layers: prompts forbid new facts and require quotes; the resume is the only fact source (never the
job description); Python checks quotes, names, dates, numbers and skills against the resume; terms
found only in the job description are flagged; content is never auto-corrected; a human approves.

**12. Why aren't deterministic checks enough?**
They verify presence, not meaning. A real quote can support the wrong claim, and a paraphrase can
exaggerate. So the UI calls them aids and requires approval.

**13. Give an example of a checker bug you fixed.**
Look-ups were case-insensitive and accepted plurals, so "windows" vouched for the product "Windows",
and "its" for "IT". I restricted plural matching to acronyms, matched case-sensitively in the original
text, and to lower-case words, with regression tests for each case.

**14. How do you catch exaggeration like "helped with" -> "led"?**
A list of ownership and seniority verbs. If a generated line adds one that isn't in its source quotes,
it's flagged "needs review".

---

## Evaluation

**15. How do you evaluate quality?**
A versioned golden dataset labelled before any live run (labels are never edited to make a model
pass). Metrics: precision, recall and F1 for skills, quote accuracy, score-range hits, fabrications,
prompt-injection outcomes, consistency, cost, plus a 1-5 human review rubric. No LLM-as-judge.

**16. What were the results?**
Measured on a small live sample: 100% structured validity, 100% skill precision and recall, 109 of
109 quotes correct, 0 fabrications, 0 successful injections. One run per case, so it isn't proof of
general accuracy, and I say that explicitly.

**17. How do you test without paying?**
Mocked clients, Streamlit AppTest for the UI, a guard that fails any test creating a real client, a
socket guard in evaluations, and an offline runner in CI. Live runs need explicit approval and have a
spending guard.

---

## Security and privacy

**18. How is the public demo kept free and safe?**
The mode comes only from the server environment. Demo is the default and never loads settings, so
the key is never read. Live calls are refused in both the UI and the service layer. Tests prove no
client is created even with pending flags forced on, and URL parameters cannot switch modes.

**19. How does the invite-only beta work?**
Streamlit's built-in OIDC with Google. Live AI only if the user is signed in through Google, the email
is verified, and it's on the invite list. Identity never comes from headers, widgets or URL parameters.
The Google consent screen in Testing mode also refuses non-test users.

**20. How do you enforce spending limits across users and servers?**
A Postgres ledger on Neon. Before each request, one transaction takes an advisory lock, sums today's
and this month's usage (unsettled rows count at worst case), checks the limit and inserts a reservation.
Afterwards it's settled with the estimated actual cost. I force READ COMMITTED because the lock pattern
fails under REPEATABLE READ (a bug a reviewer caught, now covered by a test), and set lock and statement
timeouts. Any database error means nothing is sent.

**21. What personal data do you store?**
Only an HMAC-SHA256 pseudonym of the email, the UTC date and amounts, plus consent records. Never
resume text, prompts or model output. Deleting data removes consent rows and unlinks ledger rows, so
the global monthly total stays correct.

**22. How do you handle prompt injection?**
Instructions only in the system prompt, documents escaped inside tags, a heuristic detector that
normalises Unicode tricks, and the score in Python. It reduces risk but can't eliminate it.

**23. How do you keep secrets safe?**
`.env` locally and Streamlit Secrets in production, never committed. Commits are scanned before
pushing, logs hold metadata only, and the PDF worker runs with a stripped environment (no API key).

**24. Why parse PDFs in a subprocess?**
PDF parsing runs native code on untrusted files. A child process with a timeout and resource limits
means a crash or memory blow-up doesn't take down the server. It's not a sandbox, and I document that.

---

## Engineering process

**25. How did you work with AI coding tools?**
A maker-checker workflow: an implementer agent builds a change with tests, and a fresh, independent
reviewer agent approves or rejects it against acceptance criteria. Up to 3 rounds; a Stop hook re-runs
the full tests and evaluation. I approved each phase, every push, deployment and paid run.

**26. How did you debug the production "Invalid resume returned" bug?**
From sanitised evidence only: 17,870 input tokens matched three requests (profile OK, history twice).
The output was under the cap, so it wasn't truncation, and the message ruled out the merge step. The
root cause: limits are only hints to the API, and the retry was identical. I reproduced it offline,
added validation feedback to the retry and safe field-level logging, got an independent review,
deployed, and confirmed with one live generation.

**27. What would you do differently?**
Consider licensing when choosing dependencies (PyMuPDF is AGPL), set up CI on day one, and log
field-level validation diagnostics from the start.

**28. How would you scale it?**
Prompt caching for the repeated documents, a job queue for generation, containerised PDF parsing,
larger evaluation sets with human review, monitoring and alerts on spend and error rates, and a proper
privacy and legal review before opening to more users.

**29. Why Streamlit, and what was tricky?**
Fast to build an interactive Python workflow. Tricky: every click reruns the script, and widgets drawn
disabled drop browser values. A pending-flag pattern guarantees exactly one request per click.

**30. What can't the project guarantee?**
General accuracy, full injection resistance, ATS compatibility, hiring outcomes, the truthfulness of
the user's resume, or full isolation of the PDF parser. Cost figures in the app are estimates; the
Anthropic Console is the billing source of truth.

---

## Resume bullets (factual)

- Built and deployed ResumeAI, a Streamlit and Claude Sonnet 5.5 application that scores resume-to-job
  fit with verified evidence quotes and generates tailored resumes and cover letters. Pydantic
  structured outputs and deterministic Python fact checks flag any claim not grounded in the source
  resume.
- Launched an invite-only beta with Google OIDC sign-in, privacy consent and self-service data
  deletion. Per-user daily and global monthly spending limits are enforced in Postgres (Neon) with
  reserve-then-settle transactions under an advisory lock, failing closed on any error.
- Created an offline-first evaluation framework (versioned golden dataset, precision, recall and F1,
  prompt-injection scenarios, spending guard) and about 970 mocked tests run in GitHub Actions CI.
  A small live sample measured 100% quote accuracy and 0 fabrications.
