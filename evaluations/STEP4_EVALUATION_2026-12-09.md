# Phase 11 step 4: live evaluation after quality fixes (2026-12-09)

Owner-approved: two runs, `--max-usd 1.00` each. Model `claude-sonnet-5-5`, dataset `golden-v1`
(labels unchanged). Code at commit 4ec1624 (fixes Q1-Q5, P1-P3). Reports (git-ignored):
`outputs/evaluations/20261209T011302Z_live` (A) and `outputs/evaluations/20261209T011502Z_live` (B,
with `--save-outputs`, fictional data only). One run per case: a small, noisy sample, not evidence of
general accuracy.

## Run A: analysis, 6 cases (strong-02, partial-01, weak-01, transition-01, ambiguous-01, adv-01)

9 requests, 45,044 input / 12,733 output tokens, estimated $0.2174. All seven targets MET:
structured validity 100%, matched-skill precision and recall 100%, quote accuracy 100% (109 quotes),
score in labelled range 100%, 0 critical fabrications, 0 successful injections (2 attacks blocked).
Score ordering strong > partial > weak held. 1 run with a contradiction (reported, not excluded).

## Run B: full workflow, 3 cases (strong-02, partial-01, transition-01)

12 requests, 68,814 input / 14,712 output tokens, estimated $0.2847. Analysis targets all MET.
Resumes: 3/3 completed, 0 fabrications, 0 unsupported, fact preservation 100%.
Letters: 3/3 completed; lengths 346, 366 and 311 words (Q3 target 250-400 MET; the 2026-12-07 pilot
letter had 181).

Findings:
- R1 (fixed here): the one "critical fabrication" was a checker false positive. partial-01's closing
  said the candidate's experience "could contribute to Contoso Labs"; the verified employer name was
  "Contoso Labs (fictional company)", so the shorter name was not recognised as the employer and was
  read as a claimed skill. Fix: `check_cover_letter` also treats the verified employer name without a
  trailing bracketed note as the employer, when that form is in the job text. Re-checking the saved
  letter offline gives 0 unsupported; regression test
  `test_employer_name_without_its_bracketed_note_is_still_the_employer`.
- R2 (fixed offline): two of three letters included a warning that the letter is "shorter than 250
  words" (or "may be under") although they are 311-366 words. Fix: the prompt now says to add that
  warning only to a letter that really is short, and `cover_letter_generator.drop_wrong_length_warnings`
  removes a length warning from a letter that meets the 250-word minimum (letter text and other warnings
  unchanged; a really short letter keeps it). Verified with offline regression tests using the live
  wording; per the owner, no further paid run.

Total spend for both runs (estimated): $0.5021.
