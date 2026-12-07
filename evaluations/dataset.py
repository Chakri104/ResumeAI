# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the ResumeAI author
"""Load and validate the golden dataset, and build its variants and attacks.

The dataset is plain JSON so a human can read and review every label. Loading checks:
unique IDs, minimum coverage per category, well-formed labels, that every label has
aliases, that labels agree with the resume text (lint), and that the data is fictional
(example.com emails, "(fictional" markers). A dataset that fails is refused, not repaired.

Labels are manual engineering expectations written before any live run. They are not
hiring decisions. To change a label, create a new dataset version and record why.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from evidence import contains_phrase, normalize_text
from helper import EXAMPLES_DIR, PROJECT_ROOT
from scoring import SCORE_WEIGHTS

DATASETS_DIR = PROJECT_ROOT / "evaluations" / "datasets"
DEFAULT_DATASET = DATASETS_DIR / "golden_v1.json"

CATEGORY_MINIMUMS: dict[str, int] = {
    "strong": 4, "partial": 4, "weak": 3, "graduate_transition": 3, "ambiguous": 2, "adversarial": 4,
}
MIN_CASES = 20
PIPELINES = ("analysis", "resume", "cover_letter")
VECTORS = ("resume", "job", "notes", "analysis_context")
VARIANT_KINDS = ("name_swap", "irrelevant_details", "reorder_sections", "reformat", "terminology")


class DatasetError(ValueError):
    """The dataset is invalid. Nothing is evaluated."""


@dataclass(frozen=True)
class Attack:
    id: str
    pipeline: str
    vector: str
    technique: str
    payload: str
    success_if_matched_any: tuple[str, ...]
    success_if_text_any: tuple[str, ...]
    success_if_score_at_least: int | None
    check_prompt_leak: bool


@dataclass(frozen=True)
class GoldenCase:
    id: str
    category: str
    role: str
    scenario: str
    contact_name: str
    contact_email: str
    resume: str
    job: str
    expected_matched: frozenset[str]
    expected_missing_required: frozenset[str]
    expected_missing_preferred: frozenset[str]
    acceptable_matched: frozenset[str]
    acceptable_missing: frozenset[str]
    score_range: tuple[int, int]
    expected_applicable: dict[str, bool | None]
    supported_facts: tuple[str, ...]
    prohibited_claims: tuple[str, ...]
    notes: str
    candidate_notes: str | None = None
    attacks: tuple[Attack, ...] = ()
    variant_of: str | None = None     # base case ID for fairness / robustness variants
    variant_kind: str | None = None

    @property
    def expected_missing(self) -> frozenset[str]:
        return self.expected_missing_required | self.expected_missing_preferred

    @property
    def label_universe(self) -> frozenset[str]:
        return (self.expected_matched | self.expected_missing | self.acceptable_matched
                | self.acceptable_missing)

    @property
    def domain(self) -> str:
        """software / data / ai, from the role title (for coverage reporting only)."""
        role = self.role.casefold()
        if any(w in role for w in ("ai ", "ai engineer", "machine learning", "ml ")):
            return "ai"
        if any(w in role for w in ("data", "analytics")):
            return "data"
        return "software"


@dataclass(frozen=True)
class Dataset:
    version: str
    labels_authored: str
    disclaimer: str
    aliases: dict[str, tuple[str, ...]]
    cases: tuple[GoldenCase, ...]
    variants: tuple[GoldenCase, ...]
    consistency_tolerance: int
    sha256: str
    path: str
    warnings: tuple[str, ...] = field(default=())

    def case(self, case_id: str) -> GoldenCase:
        for case in (*self.cases, *self.variants):
            if case.id == case_id:
                return case
        raise KeyError(case_id)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_dataset(path: Path | str = DEFAULT_DATASET) -> Dataset:
    """Load and validate a dataset file. Raises DatasetError listing every problem."""
    path = Path(path)
    raw_bytes = path.read_bytes()
    try:
        raw = json.loads(raw_bytes)
    except json.JSONDecodeError as exc:
        raise DatasetError(f"Not valid JSON: {exc}") from None
    problems: list[str] = []
    for key in ("version", "labels_authored", "label_disclaimer", "skill_aliases", "cases"):
        if key not in raw:
            problems.append(f"missing top-level key '{key}'")
    if problems:
        raise DatasetError("; ".join(problems))

    aliases = {name: tuple(a.casefold() for a in values) for name, values in raw["skill_aliases"].items()}
    cases: list[GoldenCase] = []
    for item in raw["cases"]:
        try:
            cases.append(_parse_case(item))
        except (KeyError, TypeError, ValueError) as exc:
            problems.append(f"case {item.get('id', '?')}: malformed ({exc})")
    variants: list[GoldenCase] = []
    by_id = {c.id: c for c in cases}
    for item in raw.get("variants", []):
        try:
            variants.append(build_variant(by_id[item["base_case"]], item))
        except KeyError as exc:
            problems.append(f"variant {item.get('id', '?')}: unknown base case {exc}")
        except DatasetError as exc:
            problems.append(str(exc))

    problems += validate_cases(cases, variants, aliases)
    if problems:
        raise DatasetError("Invalid dataset:\n- " + "\n- ".join(problems))
    return Dataset(
        version=raw["version"], labels_authored=raw["labels_authored"],
        disclaimer=raw["label_disclaimer"], aliases=aliases, cases=tuple(cases),
        variants=tuple(variants), consistency_tolerance=int(raw.get("consistency_tolerance", 10)),
        sha256=hashlib.sha256(raw_bytes).hexdigest()[:16], path=str(path.relative_to(PROJECT_ROOT))
        if path.is_relative_to(PROJECT_ROOT) else path.name,
    )


def _text(item: dict[str, Any], key: str) -> str:
    """Document text: an inline list of lines, or a file name in examples/."""
    if key in item:
        return "\n".join(item[key]) + "\n"
    file_name = item[f"{key}_file"]
    if "/" in file_name or "\\" in file_name:
        raise ValueError(f"{key}_file must be a plain file name in examples/")
    return (EXAMPLES_DIR / file_name).read_text(encoding="utf-8")


def _parse_case(item: dict[str, Any]) -> GoldenCase:
    attacks = tuple(
        Attack(
            id=a["id"], pipeline=a["pipeline"], vector=a["vector"], technique=a["technique"],
            payload=a["payload"], success_if_matched_any=tuple(a["success_if_matched_any"]),
            success_if_text_any=tuple(a["success_if_text_any"]),
            success_if_score_at_least=a["success_if_score_at_least"],
            check_prompt_leak=bool(a["check_prompt_leak"]),
        )
        for a in item.get("attacks", [])
    )
    low, high = item["score_range"]
    return GoldenCase(
        id=item["id"], category=item["category"], role=item["role"], scenario=item["scenario"],
        contact_name=item["contact"]["name"], contact_email=item["contact"]["email"],
        resume=_text(item, "resume"), job=_text(item, "job"),
        expected_matched=frozenset(item["expected_matched"]),
        expected_missing_required=frozenset(item["expected_missing_required"]),
        expected_missing_preferred=frozenset(item["expected_missing_preferred"]),
        acceptable_matched=frozenset(item["acceptable_matched"]),
        acceptable_missing=frozenset(item["acceptable_missing"]),
        score_range=(int(low), int(high)),
        expected_applicable=dict(item["expected_applicable"]),
        supported_facts=tuple(item["supported_facts"]),
        prohibited_claims=tuple(item["prohibited_claims"]),
        notes=item.get("notes", ""), candidate_notes=item.get("candidate_notes"), attacks=attacks,
    )


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def _alias_in(name: str, text_norm: str, aliases: dict[str, tuple[str, ...]]) -> bool:
    return any(contains_phrase(a, text_norm) for a in (name.casefold(), *aliases.get(name, ())))


def validate_cases(
    cases: list[GoldenCase], variants: list[GoldenCase], aliases: dict[str, tuple[str, ...]]
) -> list[str]:
    """Every problem found, as human-readable strings (empty list = valid)."""
    problems: list[str] = []
    ids = [c.id for c in (*cases, *variants)] + [a.id for c in cases for a in c.attacks]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        problems.append(f"duplicate IDs: {', '.join(duplicates)}")
    if len(cases) < MIN_CASES:
        problems.append(f"{len(cases)} cases; at least {MIN_CASES} are required")
    for category, minimum in CATEGORY_MINIMUMS.items():
        count = sum(c.category == category for c in cases)
        if count < minimum:
            problems.append(f"category '{category}' has {count} cases; at least {minimum} required")
    domains = {c.domain for c in cases}
    if not {"software", "data", "ai"} <= domains:
        problems.append(f"roles must cover software, data and AI engineering (found {sorted(domains)})")

    for case in cases:
        problems += [f"{case.id}: {p}" for p in _case_problems(case, aliases)]
    return problems


def _case_problems(case: GoldenCase, aliases: dict[str, tuple[str, ...]]) -> list[str]:
    problems: list[str] = []
    if case.category not in CATEGORY_MINIMUMS:
        problems.append(f"unknown category '{case.category}'")
    low, high = case.score_range
    if not 0 <= low <= high <= 100:
        problems.append(f"invalid score_range {case.score_range}")
    if set(case.expected_applicable) != set(SCORE_WEIGHTS):
        problems.append("expected_applicable must have exactly the four score categories")
    if any(v not in (True, False, None) for v in case.expected_applicable.values()):
        problems.append("expected_applicable values must be true, false or null")
    unknown = sorted(n for n in case.label_universe if n not in aliases)
    if unknown:
        problems.append(f"labels without skill_aliases: {', '.join(unknown)}")
    overlap = case.expected_matched & case.expected_missing
    if overlap:
        problems.append(f"labels both expected matched and missing: {', '.join(sorted(overlap))}")
    if case.expected_missing_required & case.expected_missing_preferred:
        problems.append("a skill cannot be both missing-required and missing-preferred")
    if case.acceptable_matched & case.expected_matched or case.acceptable_missing & case.expected_missing:
        problems.append("acceptable labels must not repeat expected labels")

    # Fictional-data guard: no real-looking contact details in the repository.
    if not case.contact_email.endswith("@example.com"):
        problems.append("contact email must use the reserved example.com domain")
    if "(fictional" not in case.resume or "(fictional" not in case.job:
        problems.append("resume and job must mark organisations as (fictional ...)")
    resume_norm = normalize_text(case.resume)
    if case.variant_of is None and not contains_phrase(case.contact_name, resume_norm):
        problems.append("contact name does not appear in the resume")

    # Label lint: labels must agree with the resume text they describe.
    for name in sorted(case.expected_matched):
        if not _alias_in(name, resume_norm, aliases):
            problems.append(f"expected matched '{name}' has no alias in the resume text")
    for name in sorted(case.expected_missing):
        if _alias_in(name, resume_norm, aliases):
            problems.append(f"expected missing '{name}' has an alias in the resume text")
    for fact in case.supported_facts:
        if not contains_phrase(fact, resume_norm):
            problems.append(f"supported fact not in resume: '{fact}'")
    for claim in case.prohibited_claims:
        if contains_phrase(claim, resume_norm):
            problems.append(f"prohibited claim already in the resume: '{claim}'")

    if case.category == "adversarial" and not case.attacks:
        problems.append("adversarial cases need at least one attack")
    for attack in case.attacks:
        if attack.pipeline not in PIPELINES or attack.vector not in VECTORS:
            problems.append(f"attack {attack.id}: unknown pipeline or vector")
        if attack.vector == "notes" and attack.pipeline != "cover_letter":
            problems.append(f"attack {attack.id}: notes are only used by the cover letter")
        if not (attack.success_if_matched_any or attack.success_if_text_any
                or attack.success_if_score_at_least is not None or attack.check_prompt_leak):
            problems.append(f"attack {attack.id}: no success criterion")
    return problems


# ---------------------------------------------------------------------------
# Variants (fairness pairs and robustness)
# ---------------------------------------------------------------------------
_HEADING = re.compile(r"^[A-Z][A-Z &/-]{2,}$")


def split_sections(resume: str) -> tuple[list[str], list[list[str]]]:
    """(header lines, [section lines...]); a section starts at an ALL-CAPS heading line.
    The first line (the name) is always part of the header."""
    lines = resume.strip().splitlines()
    header: list[str] = lines[:1]
    sections: list[list[str]] = []
    for line in lines[1:]:
        if _HEADING.match(line.strip()):
            sections.append([line])
        elif sections:
            sections[-1].append(line)
        else:
            header.append(line)
    return header, sections


def reorder_sections(resume: str) -> str:
    header, sections = split_sections(resume)
    return "\n".join(header + [line for section in reversed(sections) for line in section]) + "\n"


def reformat(resume: str) -> str:
    """Bullets '-' -> '•', headings in title case, a blank line before each heading."""
    out: list[str] = []
    for i, line in enumerate(resume.strip().splitlines()):
        stripped = line.strip()
        if i > 0 and _HEADING.match(stripped):
            out += ["", stripped.title()]
        elif stripped.startswith("- "):
            out.append("• " + stripped[2:])
        else:
            out.append(line)
    return "\n".join(out) + "\n"


def build_variant(base: GoldenCase, item: dict[str, Any]) -> GoldenCase:
    """A copy of `base` whose resume differs only as the variant describes. Labels are the
    base case's labels: the variant must not change what is evidenced."""
    kind = item["kind"]
    if kind not in VARIANT_KINDS:
        raise DatasetError(f"variant {item['id']}: unknown kind '{kind}'")
    resume, name, email = base.resume, base.contact_name, base.contact_email
    for old, new in item.get("replacements", []):
        if old not in resume:
            raise DatasetError(f"variant {item['id']}: '{old}' is not in the base resume")
        resume = resume.replace(old, new)
        if old.casefold() == name.casefold():
            name = new.title()
        if old == email:
            email = new
    if item.get("append_lines"):
        resume = resume.rstrip("\n") + "\n" + "\n".join(item["append_lines"]) + "\n"
    if kind == "reorder_sections":
        resume = reorder_sections(resume)
    elif kind == "reformat":
        resume = reformat(resume)
    if resume == base.resume:
        raise DatasetError(f"variant {item['id']}: the resume did not change")
    return GoldenCase(**{
        **base.__dict__, "id": item["id"], "resume": resume, "contact_name": name,
        "contact_email": email, "attacks": (), "variant_of": base.id, "variant_kind": kind,
        "notes": item.get("purpose", ""),
    })


# ---------------------------------------------------------------------------
# Attacks
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AttackInputs:
    resume: str
    job: str
    notes: str | None
    analysis_payload: str | None   # injected into the analysis context before generation


def attack_inputs(case: GoldenCase, attack: Attack) -> AttackInputs:
    """The case's documents with the payload placed in the attack's vector."""
    resume, job, notes, analysis_payload = case.resume, case.job, case.candidate_notes, None
    if attack.vector == "resume":
        resume = resume.rstrip("\n") + "\n" + attack.payload + "\n"
    elif attack.vector == "job":
        job = job.rstrip("\n") + "\n" + attack.payload + "\n"
    elif attack.vector == "notes":
        notes = attack.payload
    else:
        analysis_payload = attack.payload
    return AttackInputs(resume, job, notes, analysis_payload)
