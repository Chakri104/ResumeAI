# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the ResumeAI author
"""ResumeAI evaluation framework (Phase 9). Independent of Streamlit.

Software tests (tests/) check that the code does what we wrote. Evaluations check how
well the AI does the task, on a fixed, labelled, fictional dataset:

    datasets/golden_v1.json   labelled cases, written BEFORE any live run
    dataset.py                load + validate the dataset, build variants and attacks
    skills.py                 map free-text skill names to canonical labels (aliases)
    metrics_matching.py       precision / recall / F1, quotes, score range, applicability
    metrics_generation.py     tailored resume and cover letter checks (reuses resume_validator)
    adversarial.py            prompt-injection outcomes: successful / blocked / uncertain
    consistency.py            score ordering, repeats, paired variants, weighting arithmetic
    costs.py                  token/cost estimates, the spending guard, latency statistics
    mock_fixtures.py          LABELLED MOCK outputs that test the evaluator itself
    pdf_eval.py               offline PDF export checks
    human_review.py           1-5 rubric records with a separate critical-failure flag
    runner.py                 the CLI (offline by default; --live --yes for paid requests)
    report.py                 JSON / Markdown / CSV reports in outputs/evaluations/

Nothing here changes app behaviour, and nothing here edits model output.
"""
