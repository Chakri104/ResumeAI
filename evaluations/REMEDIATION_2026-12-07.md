# Post-pilot remediation (2026-12-07)

Follows `PILOT_EVALUATION.md`. That baseline report and its raw outputs are unchanged
(`outputs/evaluations/20261207T205136Z_live/`, checksums in `SHA256SUMS.original`).

**Status: generation is still blocked.** The root cause is confirmed. The first fix
(removing 14 nullable unions) was necessary but not sufficient. The live workflow check
was rejected again for the same reason, so it stopped as instructed.

> Follow-up: the approved two-request split and its live workflow are in
> `TWO_REQUEST_SPLIT_2026-12-07.md`. This report is otherwise unchanged.

## 1. Root cause (confirmed by the API)

| Request | When (UTC) | Schema | Result |
|---|---|---|---|
| Pilot run, adv-01 A02 | 20:51 | original (14 unions) | HTTP 400, message not recorded then |
| Diagnostic, fictional samples, SDK retries off | 21:03 | original (14 unions) | HTTP 400 `invalid_request_error`: "The compiled grammar is too large, which would cause performance issues. Simplify your tool schemas or reduce the number of strict tools." `req_011Cho3RCyxkMNNUVde91NCW` |
| Approved workflow, strong-01 | 21:10 | 0 unions | HTTP 400, same message. `req_011Cho3vqRFwnjjfyGyugAqn` |

- **Cause:** the `GeneratedResume` output schema compiles to a grammar above the API's
  internal size limit. Anthropic's structured-output docs describe this limit: it applies
  "even if each individual limit … is satisfied".
- **Not billed:** every rejection happened before generation, with 0 tokens.
- **Measured structure** (every `$ref` expanded):

  | Schema | Objects | Arrays | Properties | Depth | Live result |
  |---|---|---|---|---|---|
  | `ResumeAnalysis` | 9 | 8 | 37 | 4 | accepted (8 of 8) |
  | `GeneratedResume` | 15 | 26 | 58 | 6 | rejected (2 of 2, with and without unions) |
  | `GeneratedCoverLetter` | 5 | 11 | 24 | 4 | never sent (it depends on the resume) |

## 2. Changes made

| Area | Change | Tests |
|---|---|---|
| API diagnostics (`helper.py`) | Every API error carries `APIErrorDetails`: HTTP status, error type, sanitized API message, request ID, and retryable or permanent (the SDK's own rule: 408, 409, 429 and 5xx are retryable, unless the server's `x-should-retry` header says otherwise). Messages are shortened to 300 characters; keys, auth headers and long quoted values are removed. The log holds metadata only. Permanent errors say "Retrying will not help". | `tests/test_api_errors.py` (18) |
| Evaluation records (`evaluations/costs.py`, `engine.py`) | `operations.csv` gains `error_status`, `error_type`, `error_message`, `request_id` and `error_retryable`. The operation summary gains completed, rejected and other-failure counts. | `tests/test_eval_reporting.py` |
| Evaluation report (`evaluations/report.py`) | A failed or rejected generation never counts as generated. Fabrication, unsupported-claim and fact-preservation figures are NOT MEASURED when no valid document exists. A new table shows attempted, rejected, other failures, completed, evaluated and not run (dependency). A new table lists API errors. | same file (10 in total) |
| Kubernetes false positive (`evidence.py`) | A "missing" skill named only on lines that look like injected instructions no longer triggers "possibly misclassified". This uses a copy of the text; the injection warning is still raised, and real mentions are still flagged. | same file |
| Schema wire format (`schemas.py`, `prompts.py`) | Optional values are sent as plain strings or objects, with `""` meaning "not stated", and parsed back to `None`. The resume schema went from 14 unions to 0 and the letter schema from 5 to 0. Python models, demo files, UI, exports and evaluation are unchanged. Three prompt lines now say `""` instead of null. | `tests/test_api_schemas.py` (23) |
| Quality findings | Pinned as tests. 4 tests cover current behaviour (for example, a valid quote never makes reworded text "supported"). 6 strict known-gap tests document what the checks miss today. | `tests/test_quality_findings.py` |

**Trade-offs of the `""` wire format:**

- The model can't tell "unknown" from "empty". For these fields that's the same thing,
  and the description says so.
- Blank required fields (such as an employer or a skill) are still rejected.
- An optional object with evidence but no text is rejected, not dropped.

## 3. Results

| Check | Result |
|---|---|
| pytest | **724 passed, 6 expected failures** (the strict known-gap tests) |
| Streamlit UI and mode tests | 171 passed |
| PDF export, parser and cover-letter tests | 155 passed |
| Offline evaluation | exit 0: 22/22 mocked, 12/12 PDF, 0 network attempts |
| `pip check`, `pip-audit` (requirements and installed environment) | clean; no known vulnerabilities |
| Dry runs | five-case: 7 requests, ~$0.263 typical, ~$1.343 worst case; workflow: 3 requests, ~$0.117 typical, ~$0.533 worst case |
| **Live workflow (strong-01)** | analysis succeeded (4,930 input / 1,840 output tokens, 12.4 s, $0.0283, valid structured output, score in range, 0 retries); resume **rejected** (HTTP 400, 0.34 s, $0); cover letter **not run** |

**Spend in this stage:** $0.0283 estimated. The diagnostic request and the rejected
generation request were both $0. Pilot plus remediation together: about $0.178.

**Before and after the reporting fixes**, for the same kind of failure:

| | Pilot report (before) | Remediation report (after) |
|---|---|---|
| Error detail | `api_error` only | 400, `invalid_request_error`, message, request ID, not retryable |
| Fabrications target | "0, MET" (wrong) | NOT MEASURED |
| Generation counts | not shown | resume: 1 attempted, 1 rejected, 0 evaluated; letter: 1 not run |

## 4. Quality findings (proposals only; no prompt or scoring changes made)

- **P1: stronger verbs.** "Built" became "Designed and built", and "Led" can be added the
  same way. Proposal: compare each reworded line with its cited quotes, and name any
  ownership or seniority verb that isn't in the source (designed, led, architected,
  managed, owned, spearheaded, mentored, launched…) as `needs_review`. Today this is only
  a generic "paraphrase". The validator would apply it to both generated bullets and
  edited text.
- **P2: analysis rewrites are unchecked.** Only the `original` quote is verified. Proposal:
  run the same comparison on `improved` and report warnings, never edits.
- **P3: added context.** For example "…for services running on Linux servers", where every
  word appears somewhere in the resume but not in the cited line. Proposal: list the
  content words that aren't in the cited quotes, so the reviewer sees what was combined.
- **P4: domain penalty.** The strong case lost about 10 points on domain knowledge for a
  healthcare product with no healthcare requirement. Proposal: clarify the rubric ("a
  product description alone is not a domain requirement; mark the category not applicable
  unless the job asks for domain knowledge"). Measure the effect with a new dataset version
  (`golden-v2`) that labels this explicitly; `golden-v1` stays unchanged. This is a prompt
  change: do it only after generation works.
- **Quotes vs supported claims.** A quote proves that a source line exists, not that the new
  wording says the same thing. P1-P3 narrow the gap; human approval remains the final
  check.

## 5. Proposed next fix (needs approval)

Two options, in order of preference:

1. **Measure before changing.** Write a schema-acceptance probe. It sends each candidate
   schema with a tiny fictional prompt, `max_tokens=1` and SDK retries off.
   - A rejected probe costs $0. An accepted probe costs about $0.01 (schema prompt tokens
     plus 1 output token).
   - Probe 3-4 candidates for about $0.04 at most. This shows what fits without paying for a
     full workflow each time.
2. **Then the smallest design change that fits.** Candidates:
   - **(a) Split generation into two structured requests.** Request 1: contact, headline,
     summary, skills, education and certifications. Request 2: experience, projects,
     achievements, other sections, changes and warnings. Python merges them into the
     unchanged `GeneratedResume`, so the UI, validator and exports don't change. Cost:
     about +$0.012 per generation, plus a little latency. It changes the "one request per
     generation" rule.
   - **(b) Flatten the nesting** (6 levels down to about 4): for example, keep evidence
     quotes only on bullets and items rather than on every container. This needs care so
     that no evidence is lost.
   - Keep the `""` wire format either way: it reduces size and is tested.

After that: re-run the same approved workflow command; check the cover-letter schema live
(it has never been sent); and re-run the adversarial generation case (adv-01 A02), which is
still untested.
