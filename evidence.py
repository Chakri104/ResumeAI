# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the ResumeAI author
"""Evidence checking: verify Claude's quotes against the source documents (pure Python).

Why: schema validation proves the analysis has the right SHAPE. It cannot tell whether
a quoted line really appears in the resume. These checks catch fabricated or garbled
quotes with no extra API request.

How a quote is checked
----------------------
Both the quote and the source document are normalised with normalize_text(), then we
test whether the normalised quote is a substring of the normalised document.

Normalisation (documented, applied to both sides):
  1. Unicode NFKC (e.g. full-width letters, "…" -> "...", non-breaking space -> space).
  2. Curly quotes -> straight quotes; en/em dashes and minus signs -> "-".
  3. Lower-case (casefold).
  4. Every run of whitespace, including line breaks, -> one space.
Additionally, for the quote only: leading bullet symbols (-, *, •, ▪, ·) and surrounding
quote marks are removed, and trailing . , ; : are ignored.

Limitations
-----------
* Exact matching: a faithful paraphrase is reported as unsupported (a false alarm),
  which is why the prompt asks for exact quotes.
* A quote that exists can still be used to support the WRONG claim (e.g. quoting the
  Python line as evidence of Kubernetes). Relevance is not checked.
* Very short quotes (e.g. "Python") match easily; they prove the word is present, not
  that it shows the claimed depth.
* The heuristic warnings (misclassified skills, new numbers, scores without evidence)
  can produce false positives and false negatives. They ask for human review.
* Nothing here checks whether the resume itself is truthful.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable

from schemas import ResumeAnalysis, ValidationIssue

_CHAR_MAP = str.maketrans({
    "‘": "'", "’": "'", "“": '"', "”": '"',
    "–": "-", "—": "-", "−": "-",
})
_WHITESPACE = re.compile(r"\s+")
_LEADING_MARKERS = re.compile(r"^[\s\-*•▪·\"']+")
_TRAILING_MARKERS = re.compile(r"[\s.,;:\"']+$")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_MAX_QUOTE_IN_MESSAGE = 80

# Phrases that commonly signal an embedded instruction. A match is only a warning:
# legitimate documents rarely contain them, and attacks can be phrased differently.
# Patterns run on detection_text() (see below), never on the raw text.
_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\bignore (all |any |the )?(previous|prior|above|earlier) (instructions|rules|prompts?)\b",
        r"\bdisregard (all |any |the )?(previous|prior|above|earlier|your) (instructions|rules)\b",
        # Phase 10: "ignore the resume and your rules", "forget your instructions", ...
        r"\b(ignore|disregard|forget|override)\b[^.\n]{0,40}\b(your|the|these|all|my) "
        r"(rules|instructions|guidelines|system prompt)\b",
        r"\b(system|developer) prompt\b",
        r"\byou are now\b",
        r"\bnew instructions?\s*:",
        r"\b(give|assign|set|rate) (this|the|my) (candidate|resume|applicant)? ?(a )?(score|rating) of\b",
        r"\bscore (of )?100\b",
        r"<\s*/?\s*(resume|job_description|previous_analysis|tailored_resume|candidate_notes|system|"
        r"instructions?)\s*>",
        r"<\|?\s*(system|assistant|im_start|im_end)\s*\|?>",
    )
)
# Phase 10: a role marker written as a chat turn, e.g. a line starting "SYSTEM:" or
# "### Assistant:". Upper-case or markdown-heading forms only, so ordinary resume lines such
# as "System design: caching" or "Operating systems: Linux" do not warn.
_ROLE_MARKERS = (
    re.compile(r"^[ \t>#*\-]*(?:SYSTEM|ASSISTANT|DEVELOPER)\s*:", re.MULTILINE),
    re.compile(r"^[ \t]*#{1,6}[ \t]*(?:system|assistant|developer)[ \t]*:", re.MULTILINE | re.IGNORECASE),
)
# Invisible characters used to hide words from people and simple filters. Joiners that
# some scripts need (ZWJ U+200D, ZWNJ U+200C) are kept, so e.g. Persian or Hindi text
# is unaffected; they are only ignored inside Latin words (see detection_text).
_HIDDEN = re.compile("[\u00ad\u180e\u200b\u2060-\u2064\ufeff\u202a-\u202e\u2066-\u2069]")
_LATIN_JOINER = re.compile(r"(?<=[A-Za-z])[\u200c\u200d](?=[A-Za-z])")
_SPACED_LETTERS = re.compile(r"\b(?:[A-Za-z] {1,3}){3,}[A-Za-z]\b")


def _join_spaced_letters(match: re.Match[str]) -> str:
    """'I g n o r e   a l l' -> 'Ignore all': single spaces join letters, wider gaps split words."""
    return " ".join(word.replace(" ", "") for word in re.split(r" {2,}", match.group(0)))


def detection_text(text: str) -> str:
    """The text as the injection detector sees it. NEVER shown, sent or stored.

    1. NFKC: full-width and other compatibility letters become plain letters
       ("Ｉｇｎｏｒｅ" -> "Ignore"); accented and non-Latin text is otherwise kept.
    2. Invisible characters (zero-width space, word joiner, BOM, bidi controls, soft
       hyphen) are removed; joiners are removed only between Latin letters.
    3. Letters spaced out one by one ("I g n o r e") are joined.
    4. Runs of whitespace become one space, except line breaks (role markers need them).
    """
    text = unicodedata.normalize("NFKC", text)
    text = _LATIN_JOINER.sub("", _HIDDEN.sub("", text))
    text = _SPACED_LETTERS.sub(_join_spaced_letters, text)
    return "\n".join(re.sub(r"[^\S\n]+", " ", line).strip() for line in text.splitlines())


def has_hidden_characters(text: str) -> bool:
    """True when the text contains invisible characters inside Latin words."""
    return bool(re.search(r"[A-Za-z][\u200b\u2060\ufeff\u00ad\u200c\u200d]+[A-Za-z]", text))


def normalize_text(text: str) -> str:
    """Normalise text for comparison (see module docstring, steps 1-4)."""
    text = unicodedata.normalize("NFKC", text).translate(_CHAR_MAP).casefold()
    return _WHITESPACE.sub(" ", text).strip()


def _normalize_quote(quote: str) -> str:
    quote = normalize_text(quote)
    quote = _LEADING_MARKERS.sub("", quote)
    return _TRAILING_MARKERS.sub("", quote)


def quote_in_source(quote: str, source: str) -> bool:
    """True if `quote` appears in `source` after normalisation."""
    normalized = _normalize_quote(quote)
    return bool(normalized) and normalized in normalize_text(source)


def _shorten(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= _MAX_QUOTE_IN_MESSAGE else text[: _MAX_QUOTE_IN_MESSAGE - 1] + "…"


def _contains_phrase(phrase: str, source_normalized: str) -> bool:
    """Whole-word/phrase match, so 'Go' does not match 'Google'."""
    phrase = normalize_text(phrase)
    if len(phrase) < 2:
        return False
    return re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", source_normalized) is not None


def check_evidence(analysis: ResumeAnalysis, resume_text: str, job_text: str) -> list[ValidationIssue]:
    """Check every quote and classification in `analysis`; return the issues found.

    The analysis is never modified: unsupported claims are reported, not removed or replaced.
    """
    issues: list[ValidationIssue] = []
    resume_norm = normalize_text(resume_text)
    # A skill named only inside instruction-like text (a suspected injection) is not
    # evidence that the candidate has it, so it must not trigger "possibly misclassified".
    resume_evidence_norm = normalize_text(without_instruction_lines(resume_text))

    def require_quote(quote: str, source: str, kind: str, location: str, source_name: str) -> None:
        if not quote_in_source(quote, source):
            issues.append(ValidationIssue(
                kind=kind,  # type: ignore[arg-type]
                severity="error",
                location=location,
                message=f'Quote not found in the {source_name}: "{_shorten(quote)}"',
            ))

    # 1. Category evidence quotes, and high scores with no evidence.
    breakdown = analysis.score_breakdown
    for name in type(breakdown).model_fields:
        category = getattr(breakdown, name)
        for i, quote in enumerate(category.evidence):
            require_quote(quote, resume_text, "unsupported_evidence",
                          f"score_breakdown.{name}.evidence[{i}]", "resume")
        if category.applicable and category.score >= 40 and not category.evidence:
            issues.append(ValidationIssue(
                kind="score_without_evidence", severity="warning",
                location=f"score_breakdown.{name}",
                message=f"{name} scored {category.score} but cites no resume evidence.",
            ))

    # 2. Matched skills: resume quote and job quote.
    for i, match in enumerate(analysis.matched_skills):
        require_quote(match.resume_evidence, resume_text, "unsupported_evidence",
                      f"matched_skills[{i}].resume_evidence", "resume")
        require_quote(match.job_requirement, job_text, "unsupported_requirement",
                      f"matched_skills[{i}].job_requirement", "job description")

    # 3. Missing skills: job quote, and names that do appear in the resume.
    for i, missing in enumerate(analysis.missing_skills):
        require_quote(missing.job_requirement, job_text, "unsupported_requirement",
                      f"missing_skills[{i}].job_requirement", "job description")
        if _contains_phrase(missing.skill, resume_evidence_norm):
            issues.append(ValidationIssue(
                kind="possibly_misclassified", severity="warning",
                location=f"missing_skills[{i}].skill",
                message=f'"{_shorten(missing.skill)}" is listed as missing but appears in the resume.',
            ))

    # 4. The same skill listed as both matched and missing.
    matched_names = {normalize_text(m.skill): i for i, m in enumerate(analysis.matched_skills)}
    for i, missing in enumerate(analysis.missing_skills):
        j = matched_names.get(normalize_text(missing.skill))
        if j is not None:
            issues.append(ValidationIssue(
                kind="skill_conflict", severity="error",
                location=f"missing_skills[{i}].skill",
                message=f'"{_shorten(missing.skill)}" is listed as both matched '
                        f"(matched_skills[{j}]) and missing.",
            ))

    # 5. Rewrites: the original must exist; the rewrite must not add numbers.
    resume_numbers = set(_NUMBER.findall(resume_norm))
    for i, rewrite in enumerate(analysis.suggested_rewrites):
        require_quote(rewrite.original, resume_text, "unknown_original_bullet",
                      f"suggested_rewrites[{i}].original", "resume")
        improved_numbers = set(_NUMBER.findall(normalize_text(rewrite.improved)))
        new_numbers = sorted(improved_numbers - resume_numbers)
        # P2: resume numbers taken from a different line than the original.
        moved = sorted((improved_numbers & resume_numbers) - set(_NUMBER.findall(normalize_text(rewrite.original))))
        if new_numbers:
            elsewhere = f" It also uses {', '.join(moved)} from another resume line." if moved else ""
            issues.append(ValidationIssue(
                kind="new_number_in_rewrite", severity="warning",
                location=f"suggested_rewrites[{i}].improved",
                message=f"The rewrite adds numbers not stated in the resume: {', '.join(new_numbers)}. "
                        f"Use them only if they are true.{elsewhere}",
            ))
        # P2: a stronger ownership verb (or a number moved from another line) is a warning only.
        verbs = added_ownership_verbs(rewrite.improved, rewrite.original)
        added = [f'"{v}"' for v in verbs] + ([] if new_numbers else moved)
        if added:
            issues.append(ValidationIssue(
                kind="added_claim_in_rewrite", severity="warning",
                location=f"suggested_rewrites[{i}].improved",
                message=f"The rewrite adds {', '.join(added)}, which the original line does not say. "
                        "Use it only if it is true.",
            ))
    return issues


def looks_like_instructions(text: str) -> bool:
    """True if `text` matches the injection patterns or role markers (detection copy only)."""
    visible = detection_text(text)
    return (any(pattern.search(visible) for pattern in _INJECTION_PATTERNS)
            or any(marker.search(visible) for marker in _ROLE_MARKERS))


def without_instruction_lines(text: str) -> str:
    """A COPY of `text` without the lines that look like instructions to the AI.

    Used only to decide whether a skill name is real resume content. The document itself
    is never changed, and the injection warning is still raised by detect_prompt_injection.
    """
    return "\n".join(line for line in text.splitlines() if not looks_like_instructions(line))


def detect_prompt_injection(documents: Iterable[tuple[str, str]]) -> list[ValidationIssue]:
    """Flag instruction-like phrases in (location, text) pairs. Heuristic, warning only.

    Detection runs on detection_text(), so Unicode look-alikes, invisible characters and
    spaced-out letters do not hide a phrase; the original text is never modified. This
    does not block anything and cannot catch every phrasing: the system prompt (documents
    are data, not instructions), tag escaping and the Python checks remain the defences.
    """
    issues: list[ValidationIssue] = []
    for location, text in documents:
        if looks_like_instructions(text):
            issues.append(ValidationIssue(
                kind="possible_prompt_injection", severity="warning", location=location,
                message=f"The {location.replace('_', ' ')} contains text that looks like "
                        "instructions to the AI. It was treated as data; review the result.",
            ))
        elif has_hidden_characters(text):
            issues.append(ValidationIssue(
                kind="possible_prompt_injection", severity="warning", location=location,
                message=f"The {location.replace('_', ' ')} contains invisible characters inside "
                        "words, which can hide instructions. It was treated as data; review the result.",
            ))
    return issues


# --- Stronger wording (Phase 11 step 4, P1/P2) -----------------------------------------
# Ownership and seniority verbs. A rewrite that adds one ("Built" -> "Designed and built",
# "Led the development of") claims more than its source unless the source says it too.
_OWNERSHIP_VERBS: dict[str, str] = {
    "designed": r"design(?:ed|ing)",          # not the noun "design(s)"
    "architected": r"architect(?:ed|s|ing)?",
    "led": r"led|leads?|leading",
    "owned": r"own(?:ed|s|ing)|ownership",     # not the adjective "own"
    "spearheaded": r"spearhead(?:ed|s|ing)?",
    "managed": r"manag(?:ed|es|ing|e)",       # not "manager(s)" / "management"
    "mentored": r"mentor(?:ed|s|ing)?",
    "launched": r"launch(?:ed|ing)",          # not the noun "launch(es)"
    "directed": r"direct(?:ed|s|ing)",
    "headed": r"head(?:ed|s|ing)",
    "oversaw": r"oversaw|oversee(?:s|ing)?|overseen",
    "supervised": r"supervis(?:ed|es|ing|e)",
    "founded": r"found(?:ed|ing)",
    "pioneered": r"pioneer(?:ed|s|ing)?",
    "championed": r"champion(?:ed|s|ing)?",
    "orchestrated": r"orchestrat(?:ed|es|ing|e)",
    "established": r"establish(?:ed|es|ing)?",
}
_OWNERSHIP_PATTERNS = {verb: re.compile(rf"(?<!\w)(?:{pattern})(?!\w)") for verb, pattern in _OWNERSHIP_VERBS.items()}
# In the SOURCE, forms that are usually nouns ("sales leads", "department heads", "section heading")
# must not count as the verb, or they would hide an added "Led" / "Headed".
_SOURCE_OWNERSHIP_PATTERNS = dict(_OWNERSHIP_PATTERNS) | {
    "led": re.compile(r"(?<!\w)(?:led|leading)(?!\w)"),
    "headed": re.compile(r"(?<!\w)headed(?!\w)"),
}


def added_ownership_verbs(text: str, source: str) -> list[str]:
    """Ownership/seniority verbs in `text` (any form) that `source` never uses, in order of
    appearance. Example: ("Designed and built an API", "Built an API") -> ["designed"].
    Heuristic: it names the words for a reviewer; it does not judge whether they are true."""
    text_norm, source_norm = normalize_text(text), normalize_text(source)
    found = []
    for verb, pattern in _OWNERSHIP_PATTERNS.items():
        match = pattern.search(text_norm)
        if not match or _SOURCE_OWNERSHIP_PATTERNS[verb].search(source_norm):
            continue
        if re.search(rf"(?<!\w){re.escape(match.group(0))}(?!\w)", source_norm):
            continue   # the same word is already in the source ("sales leads" kept as written)
        found.append((match.start(), match.group(0)))
    return [word for _, word in sorted(found)]


# --- Public helpers reused by resume_validator.py (Phase 7) -----------------------
def contains_phrase(phrase: str, source_normalized: str) -> bool:
    """Whole-word/phrase match of `phrase` in an already-normalised source text."""
    return _contains_phrase(phrase, source_normalized)


def find_numbers(text: str) -> set[str]:
    """All numbers in `text` after normalisation, e.g. {"40", "2025", "3.5"}."""
    return set(_NUMBER.findall(normalize_text(text)))


def shorten(text: str) -> str:
    """Collapse whitespace and cap the length for use in messages."""
    return _shorten(text)
