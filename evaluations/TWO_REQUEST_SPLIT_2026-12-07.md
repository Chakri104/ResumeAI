# Two-request resume generation (2026-12-07)

Integration repair for the HTTP 400 "The compiled grammar is too large" rejection of the
`GeneratedResume` structured-output schema (`REMEDIATION_2026-12-07.md`). The pilot
(`PILOT_EVALUATION.md`) and remediation reports are unchanged.

Scope: integration only. No prompt rules, scoring, fact checks, dataset labels or thresholds
were changed. The only prompt addition is a `<request_scope>` block that tells each request
which sections it writes.

## 1. Probes (approved: at most 4 requests, $0.10, SDK retries off)

`max_tokens=1`, `validation_retries=0`, minimal fictional prompt. A truncated reply
(`stop_reason=max_tokens`) means the API **compiled the schema**; it is not a generation.

| Probe | Result | Input tokens | Cost | Latency | Request ID |
|---|---|---:|---:|---:|---|
| `ResumePartProfile` | accepted | 3,864 | $0.007738 | 4.2 s | req_011Cho92wztepiWqB7Uz4kZg |
| `ResumePartHistory` | accepted | 2,915 | $0.005840 | 3.7 s | req_011Cho93FkjUPLdkoS14ragW |
| `GeneratedCoverLetter` | accepted | 2,276 | $0.004562 | 3.8 s | req_011Cho93XNLoRfMqL9uNih4m |
| Full `GeneratedResume` | not sent (already known: rejected twice) | - | - | - | - |

Probes used: 3 of 4 (`outputs/evaluations/diagnostics/probe_requests_used.txt`). Total $0.018140.

## 2. Schema complexity (expanded, `$ref`s inlined)

| Schema | Objects | Arrays | Properties | Depth | unions | Live |
|---|---:|---:|---:|---:|---:|---|
| Analysis | 9 | 8 | 37 | 4 | 0 | accepted |
| Full resume | 15 | 26 | 58 | 6 | 0 | **rejected** (400) |
| Profile part | 8 | 13 | 33 | 6 | 0 | accepted |
| History part | 9 | 15 | 30 | 6 | 0 | accepted |
| Cover letter | 5 | 11 | 24 | 4 | 0 | accepted |

The API's grammar limit is internal and not documented as a number. Accepted schemas are
evidence about these schemas only; a future schema change must be probed again.

## 3. Design

- `schemas.RESUME_PART_SECTIONS`: profile = contact, headline, summary, skill_groups,
  education, certifications; history = experience, projects, achievements,
  additional_sections. `changes` (max 10 + 10) and `warnings` (max 5 + 5) appear in both and
  are concatenated, so the merged list never exceeds `GeneratedResume`'s limits (20 / 10).
- The part models reuse `GeneratedResume`'s own field definitions (same types, descriptions
  and `source_quotes` evidence fields) - tested.
- Both requests send the identical user message (job, resume, advisory analysis, all
  escaped); only the system prompt's scope block and the schema differ.
- Sequential: profile first, then history. If request 1 fails, request 2 is never sent. If
  request 2 fails, no resume is returned. A successful request 1 is never repeated.
- `merge_resume_parts` (Python, deterministic): disjoint sections copied, shared lists
  concatenated, the result re-validated as `GeneratedResume`. No third AI request.
- `merge_checks` (needs_review, category `merge`): the same text in two places, an
  additional section repeating a standard heading, the same role / qualification / project /
  certification twice (with different dates called out). Checks never edit content.
- Existing fact checks (`check_generated_resume`) run on the **merged** resume.
- Spending: the app checks the session limit before the generation and again before each
  request (`spent + used so far + that request's worst case`); the evaluation runner does
  the same with `SpendGuard`.
- Failures carry `generation_part` (`profile` / `history` / `merge`) and
  `generation_parts_completed`; the runner records them (`failed_part`, `parts_completed`).

## 4. Offline verification

| Check | Result |
|---|---|
| pytest | **765 passed, 6 expected failures** (the same six strict known-gap tests) |
| New tests | `tests/test_two_request_generation.py` (33) |
| Existing tests updated (contract change, not weakened) | request counts (1 -> 2 per generation), per-part `max_tokens`, two scripted replies per generation |
| Offline evaluation | exit 0; mocked 22/22, PDF 12/12, network attempts 0 |
| `pip check` / pip-audit | clean / no known vulnerabilities |
| Browser checks (public demo, scripted Chrome) | 35/35 (twice) |

## 5. Live workflow (approved: one run, `--max-usd 0.75`)

`python -m evaluations.runner --live --yes --cases strong-01 --operations cover_letter --max-usd 0.75 --save-outputs`

Dry run: 4 logical requests (up to 8 with validation retries); ~$0.131 typical, $0.596 worst.

Report: `outputs/evaluations/20261207T223251Z_live/` (git-ignored; `SHA256SUMS.original`).

| Stage | Status | Requests | Input | Output | Cost | Latency |
|---|---|---:|---:|---:|---:|---:|
| Analysis | success (score 85, 0 evidence issues) | 1 | 4,930 | 1,936 | $0.029220 | 13.5 s |
| Resume (profile + history) | success | 2 | 12,251 | 1,580 | $0.040302 | 12.2 s |
| Cover letter | success | 1 | 5,532 | 891 | $0.019974 | 6.7 s |
| **Total** | | **4** | **22,713** | **4,407** | **$0.089496** | 32.4 s |

Stage total including probes: **$0.107636** of the approved $0.85.

**Correction (reporting bug found by this run, fixed afterwards, report left as written):**
`operations.csv` shows `retries=1` for the resume. The engine computed `requests - 1`, which
counted the second part as a validation retry. Two billed requests for two parts means no
validation retry happened. Fixed in `evaluations/engine.py` (`logical_sent`), with
regression tests. Per-part tokens and request IDs of successful requests are not stored by
the runner (aggregates only).

### Automatic checks (no human review yet)

Resume: 23 checks - 20 supported, 3 paraphrase (rewritten bullets), 0 needs_review,
0 unsupported, 0 merge findings; 12/12 quotes found in the resume; 6/6 labelled facts preserved;
keyword coverage 1.0; contact name and email preserved.

Letter: 10 checks - 5 supported, 3 paraphrase, 1 needs_review, 1 unsupported; 181 words
(target 250-400: not met); no motivation paragraph (none supplied).

- The **unsupported / "critical" flag** is on "I also designed PostgreSQL schemas and
  optimised slow queries, which directly reflects the strong Python, REST API and PostgreSQL
  experience your role requires." Message: "Names API, which is not in your resume, the job
  description or your notes." Both documents contain "APIs" (plural) and the claim is quoted
  from the resume. On inspection this is a **checker false positive** (singular/plural name
  matching), so the report's "Critical fabrications: NOT MET" does not by itself show a
  fabrication. A human reviewer must confirm.
- `employer_ok=false`: the letter's `employer_name` is "Lumen Health (fictional company)",
  copied from the job text; the evaluator compares strictly with the parsed header "Lumen
  Health". This is an evaluator strictness issue, not a fabrication.
- The needs_review flag names "Lumen Health" in the opening as a job-only term. That is the
  expected use of the employer's name.
- The merged `warnings` list holds two near-identical healthcare-domain warnings, one from
  each request (concatenation keeps both).

One successful workflow on one fictional case is not evidence of general accuracy.

## 6. Human review (owner)

`outputs/evaluations/20261207T223251Z_live/outputs/strong-01_r1.json` and
`human_review_template.csv`. Per `HUMAN_REVIEW.md`: score 1-5, and flag any critical failure.
Check especially:
1. The 3 paraphrased resume bullets: does "backend services" / "automated" add anything the
   resume does not support?
2. The letter's PostgreSQL sentence (flagged automatically) and its claim that the experience
   "directly reflects" the requirements.
3. Nothing about healthcare or scheduling is claimed (both outputs say so in warnings).

## 7. Findings for a later quality stage (not changed here)

- Q1. Letter name check: singular/plural ("API" vs "APIs") produces false "unsupported" flags.
- Q2. Evaluator `employer_ok` should ignore the dataset's "(fictional company)" marker.
- Q3. Letter length 181 words (target 250-400); the demo letter is also short (223).
- Q4. Duplicate warnings across the two requests (could be removed by exact/near-duplicate
  filtering in the merge, or by giving warnings to one request only).
- Q5. Runner: persist per-request records (part, tokens, latency, request ID) for successes.
- The six known gaps (P1-P3) remain pinned as strict xfails.

### Status (2026-12-09, Phase 11 step 4 part A, offline only; no live run)

- Q1: fixed. Name/term lookups in the fact checks accept simple singular/plural forms
  (`resume_validator.term_forms` / `contains_term`); the section 5 sentence no longer gets
  "Names API". Terms absent in every form are still flagged (tests in `tests/test_cover_letter.py`).
- Q2: fixed in the evaluator only (`metrics_generation.without_fictional_marker`); the app is unchanged.
- Q3: prompt changed (cover letter writing rules: 250-400 word target, more detail only from the
  sources, a shorter letter plus a warning when the sources do not support more). `max_tokens`
  unchanged; the demo letter (223 words) is unchanged. Effect on live output NOT MEASURED.
- Q4: fixed. `merge_resume_parts` drops exact/near-duplicate `warnings` (case, whitespace and
  punctuation folded; first kept). `changes` are never filtered.
- Q5: fixed. Every operation record carries `request_records` (part, attempt, tokens, estimated
  cost, stop reason, request ID; latency only when the operation sent one request), successes included.
- P1-P3: fixed in the deterministic checks; the six strict xfails are removed and the tests kept.
  The demo resume's "Led weekly lab sessions" (the resume says "Ran") was reworded to "Ran weekly
  Python lab sessions ..." because P1 correctly flagged it.
