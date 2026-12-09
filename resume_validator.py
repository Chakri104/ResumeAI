# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the ResumeAI author
"""Deterministic fact checks for generated resumes (Phase 7). Pure Python, no API calls.

Every factual item in a GeneratedResume is compared with the ORIGINAL resume text and
graded with one of four support levels (schemas.SupportLevel):

  supported     the claim appears in the resume (after evidence.normalize_text).
  paraphrase    reworded: its key words, or the exact quotes it cites, are in the resume.
  needs_review  cannot be confirmed automatically (e.g. no source quote, a reworded job
                title, a job-description term in the summary). A human must check it.
  unsupported   absent from or contradicting the resume: a new employer, degree,
                certification, date, number, a skill found only in the job description, or
                a "source quote" that is not in the resume.

Rules worth knowing
-------------------
* Only the resume counts as a source of facts. A term that appears in the job description
  (or in the previous AI analysis) but not in the resume is treated as unsupported in
  skills and bullets: keyword copying is the most common resume-generation failure.
* Nothing is removed or rewritten here. Checks only flag; the user decides.

Limitations (deterministic checks cannot guarantee accuracy)
------------------------------------------------------------
* False negatives: a sentence can reuse the resume's words and still change the meaning
  ("Built a Flask REST API" -> "Led the team that built ..."). Exact quotes prove that text
  exists, not that the claim drawn from it is fair. Numbers written as words ("forty") and
  implied seniority without a listed verb are not detected. Ownership/seniority verbs
  missing from the cited quotes ("Designed", "Led", ...) are named and need review (P1), and
  names, tools and numbers taken from other resume lines are named in the message (P3);
  both lists are heuristic.
* Names and terms match their simple singular/plural forms ("API"/"APIs"), see term_forms.
* False positives: legitimate rewording (synonyms, different date formats, abbreviations)
  can be flagged for review, and capitalised ordinary words in the job description can be
  treated as job-only terms.
* Job-only terms are detected from capitalised words, acronyms and words with digits in the
  job description; lower-case phrases (e.g. "cloud deployment") are only caught when they are
  listed as skills.
* Nothing here checks whether the original resume itself is truthful.

Cover letters (Phase 8, check_cover_letter)
-------------------------------------------
Letters are prose, so they are checked sentence by sentence with the same levels:
* Candidate facts must come from the resume, or from the candidate's own notes
  (hiring manager name, motivation). Quotes are verified against the right source.
* Employer facts must come from the job description: the employer name, the role, and
  any praise or company claim ("award-winning", "your culture") are checked against it.
* First-person sentences ("I built ...") that name terms found only in the job
  description are unsupported when they claim experience ("experience with", "built",
  "used" ...) and need review otherwise ("I am keen to learn Pydantic" may be fair).
* Names, acronyms and products found in no source, new numbers and degrees or
  certifications the resume does not show are flagged.
* A letter with no flags is NOT verified: sentence-level heuristics cannot judge tone,
  emphasis or whether a reworded sentence is fair. Exact quotes prove the quoted text
  exists, not that the letter describes it accurately.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable

from evidence import (
    added_ownership_verbs,
    contains_phrase,
    find_numbers,
    normalize_text,
    quote_in_source,
    shorten,
)
from schemas import (
    ClaimCategory,
    FactCheck,
    GeneratedCoverLetter,
    GeneratedResume,
    LetterParagraph,
    SourcedText,
    SupportLevel,
)

_STOPWORDS = frozenset(
    "a an and as at by for from in into of on or the to with using via & - | / ( )".split()
)
_TOKEN = re.compile(r"[a-z0-9][a-z0-9+#.'-]*")
_YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
_MONTHS = {
    "jan": "january", "feb": "february", "mar": "march", "apr": "april", "may": "may",
    "jun": "june", "jul": "july", "aug": "august", "sep": "september", "sept": "september",
    "oct": "october", "nov": "november", "dec": "december",
}
_ONGOING = frozenset({"present", "current", "now", "ongoing", "today"})
# Capitalised words that are ordinary English in job adverts, not skills or claims.
_COMMON_CAPITALISED = frozenset(
    "i we you our your the a an and or remote hybrid onsite location role team requirements "
    "preferred responsibilities about salary benefits experience familiarity exposure "
    "strong bonus plus nice must".split()
)


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------
def _strip_dots(word: str) -> str:
    return word.replace(".", "").strip("'-")


def key_tokens(text: str) -> set[str]:
    """Significant lower-case words of `text`; dots removed so 'B.Sc.' == 'BSc'."""
    words = (_strip_dots(w) for w in _TOKEN.findall(normalize_text(text)))
    return {w for w in words if w and w not in _STOPWORDS}


class SourceIndex:
    """The original resume (and job description) pre-normalised for repeated lookups."""

    def __init__(self, resume_text: str, job_text: str) -> None:
        self.resume_text = resume_text
        self.job_text = job_text
        self.resume_norm = normalize_text(resume_text)
        self.resume_nodots = self.resume_norm.replace(".", "")
        self.job_norm = normalize_text(job_text)
        self.resume_tokens = key_tokens(resume_text)
        self.resume_numbers = find_numbers(resume_text)
        self.resume_months = _months_in(self.resume_norm)
        self.job_only_terms = job_only_terms(job_text, resume_text)

    def phrase_level(self, phrase: str) -> SupportLevel | None:
        """'supported' if the phrase is in the resume, 'paraphrase' if all its key words
        are, otherwise None."""
        normalized = normalize_text(phrase)
        if contains_phrase(phrase, self.resume_norm) or (
            len(normalized) > 2 and normalized.replace(".", "") in self.resume_nodots
        ):
            return "supported"
        tokens = key_tokens(phrase)
        if tokens and tokens <= self.resume_tokens:
            return "paraphrase"
        return None

    def closest_line(self, text: str) -> str:
        """The resume line sharing the most key words with `text` (at least three), or the
        whole resume when no line is that close (the text is new, not a rewording)."""
        tokens = key_tokens(text)
        best, best_overlap = self.resume_text, 2
        for line in self.resume_text.splitlines():
            overlap = len(tokens & key_tokens(line))
            if overlap > best_overlap:
                best, best_overlap = line, overlap
        return best

    def context_from_elsewhere(self, text: str, quoted: str) -> list[str]:
        """P3: names, tools and numbers in `text` that the cited quotes do not contain but the
        resume does elsewhere, i.e. context combined from other lines. Only capitalised
        words, acronyms and numbers count (not ordinary words), to keep the list short."""
        quoted_norm = normalize_text(quoted)
        names = [t for t in _capitalised_terms(text)
                 if not contains_term(t, quoted_norm, quoted)
                 and contains_term(t, self.resume_norm, self.resume_text)]
        numbers = sorted((find_numbers(text) & self.resume_numbers) - find_numbers(quoted))
        return list(dict.fromkeys(names)) + numbers

    def in_job_only(self, phrase: str) -> bool:
        return contains_phrase(phrase, self.job_norm) and self.phrase_level(phrase) is None

    def job_terms_in(self, text: str) -> list[str]:
        """Job-description terms that appear in `text` but not in the resume."""
        text_norm = normalize_text(text)
        return sorted(t for t in self.job_only_terms if contains_phrase(t, text_norm))


_SIBILANTS = ("s", "x", "z", "ch", "sh")


def term_forms(term: str) -> list[str]:
    """The term plus its simple singular/plural forms. Only the last word changes, and only for:

    - acronyms: 'API' <-> 'APIs', 'LLM' <-> 'LLMs' (all capitals, optionally with a plural 's');
    - lower-case words: 'schema' <-> 'schemas', 'query' <-> 'queries', 'class' -> 'classes'.

    Any other capitalised or mixed-case word ('Windows', 'Teams', 'Kafka', 'SaaS', 'iOS') keeps
    its exact form: lookups are case-folded, so singularising a product name would let an ordinary
    word ('window', 'team') vouch for it and hide an invented claim.
    """
    head, _, last = term.rpartition(" ")
    prefix = f"{head} " if head else ""
    forms = [last]
    if len(last) >= 2 and last.isupper() and last.isalpha():
        if not last.endswith("S"):
            forms.append(f"{last}s")                  # API -> APIs (not AWS -> AWSs)
    elif len(last) >= 3 and last[-1] == "s" and last[:-1].isupper() and last[:-1].isalpha():
        forms.append(last[:-1])                       # APIs -> API, LLMs -> LLM
    elif last.islower() and last.isalpha():
        if last.endswith("ies") and len(last) >= 5:
            forms.append(f"{last[:-3]}y")             # queries -> query
        elif last.endswith(tuple(f"{x}es" for x in _SIBILANTS)) and len(last) >= 5:
            forms.append(last[:-2])                   # classes -> class
        elif last.endswith("s") and len(last) >= 4 and not last.endswith(("ss", "us", "is")):
            forms.append(last[:-1])                   # schemas -> schema (not status, redis)
        elif last.endswith(_SIBILANTS):
            forms.append(f"{last}es")                 # class -> classes, status -> statuses
        elif len(last) > 2 and last.endswith("y") and last[-2] not in "aeiou":
            forms.append(f"{last[:-1]}ies")           # query -> queries
        else:
            forms.append(f"{last}s")                  # schema -> schemas
    return [f"{prefix}{form}" for form in dict.fromkeys(forms)]


def _is_acronym(word: str) -> bool:
    """'API', 'LLMs', 'IT': all capitals, optionally with a plural 's'."""
    stem = word[:-1] if word.endswith("s") else word
    return len(stem) >= 2 and stem.isalpha() and stem.isupper()


def _contains_exact_case(phrase: str, source_raw: str) -> bool:
    """Whole-word, CASE-SENSITIVE match (after NFKC and whitespace folding, no casefold)."""
    text = " ".join(unicodedata.normalize("NFKC", source_raw).split())
    return re.search(rf"(?<![A-Za-z0-9]){re.escape(phrase)}(?![A-Za-z0-9])", text) is not None


def contains_term(term: str, source_normalized: str, source_raw: str | None = None) -> bool:
    """contains_phrase, accepting simple singular/plural variants (term_forms). Used where a
    name or term is looked up, never for exact quotes.

    The term itself matches case-insensitively, as before. Acronym variants ('API' -> 'APIs')
    must match with their capitals in `source_raw`: case-folded, the plural of a two-letter
    acronym is often an ordinary word ('IT' -> 'its', 'HA' -> 'has'), which must never vouch for
    it. Without `source_raw` acronym variants are not used at all (conservative).
    """
    forms = term_forms(term)
    if contains_phrase(forms[0], source_normalized):
        return True
    acronym = _is_acronym(term.rpartition(" ")[2])
    for form in forms[1:]:
        if not acronym:
            if contains_phrase(form, source_normalized):
                return True
        elif source_raw is not None and _contains_exact_case(form, source_raw):
            return True
    return False


def _listed(words: list[str]) -> str:
    return ", ".join(f'"{w}"' for w in words)


def _capitalised_terms(text: str) -> list[str]:
    """Capitalised words, acronyms and words with digits, except the first word of each
    sentence (capitalised anyway) and ordinary capitalised words."""
    terms: list[str] = []
    for sentence in re.split(r"(?<=[.!?:;])\s+", text):
        words = re.findall(r"[A-Za-z0-9][A-Za-z0-9+#.\-]*[A-Za-z0-9+#]|[A-Za-z]", sentence)
        for word in words[1:]:
            word = word.strip(".-")
            if (word and not word.isdigit() and word.casefold() not in _COMMON_CAPITALISED
                    and (any(c.isupper() for c in word) or any(c.isdigit() for c in word))):
                terms.append(word)
    return terms


def _months_in(normalized: str) -> set[str]:
    """Full month names mentioned in normalised text ('Jun' and 'June' both -> 'june')."""
    months: set[str] = set()
    for word in re.findall(r"[a-z]+", normalized):
        if word in _MONTHS:
            months.add(_MONTHS[word])
        elif word in _MONTHS.values():
            months.add(word)
    return months


def job_only_terms(job_text: str, resume_text: str) -> set[str]:
    """Distinctive terms of the job description that the resume never mentions.

    Candidates are capitalised words, acronyms and words with digits that are not the
    first word of a line or sentence (e.g. 'Pydantic', 'LLM', 'Streamlit', 'AWS').
    """
    resume_norm = normalize_text(resume_text)
    terms: set[str] = set()
    for line in job_text.splitlines():
        line = re.sub(r"^[\s\-*•▪·\d.)]+", "", line)
        for sentence in re.split(r"(?<=[.!?:;])\s+", line):
            words = re.findall(r"[A-Za-z0-9][A-Za-z0-9+#.\-]*[A-Za-z0-9+#]|[A-Za-z]", sentence)
            for word in words[1:]:
                word = word.strip(".-")
                if not word or not (any(c.isupper() for c in word) or any(c.isdigit() for c in word)):
                    continue
                if word.isdigit() or word.casefold() in _COMMON_CAPITALISED:
                    continue
                if not contains_term(word, resume_norm, resume_text):
                    terms.add(word)
    return terms


# ---------------------------------------------------------------------------
# Check builders
# ---------------------------------------------------------------------------
class _Checks:
    def __init__(self, index: SourceIndex) -> None:
        self.index = index
        self.items: list[FactCheck] = []

    def add(self, location: str, category: ClaimCategory, level: SupportLevel, claim: str, message: str) -> None:
        self.items.append(FactCheck(
            location=location, category=category, level=level,
            claim=shorten(claim) or "(empty)", message=message,
        ))

    # --- names, titles, qualifications ----------------------------------------------
    def exact_fact(self, value: str | None, location: str, category: ClaimCategory, label: str,
                   *, reworded: SupportLevel = "needs_review") -> None:
        """Facts that must be copied from the resume (employer, title, degree, ...)."""
        if not value:
            return
        level = self.index.phrase_level(value)
        if level == "supported":
            self.add(location, category, "supported", value, f"{label} found in the resume.")
        elif level == "paraphrase":
            self.add(location, category, reworded, value,
                     f"{label} is worded differently from the resume. Check it matches exactly.")
        else:
            where = " It appears only in the job description." if self.index.in_job_only(value) else ""
            self.add(location, category, "unsupported", value, f"{label} not found in the resume.{where}")

    def contact(self, value: str | None, location: str, label: str) -> None:
        if not value:
            return
        if self.index.phrase_level(value) == "supported":
            self.add(location, "contact", "supported", value, f"{label} found in the resume.")
        else:
            self.add(location, "contact", "unsupported", value,
                     f"{label} is not in the resume. Contact details must be copied exactly.")

    def date(self, value: str | None, location: str) -> None:
        if not value:
            return
        index = self.index
        normalized = normalize_text(value)
        if contains_phrase(value, index.resume_norm):
            self.add(location, "date", "supported", value, "Date found in the resume.")
            return
        if normalized in _ONGOING:
            level: SupportLevel = "supported" if index.resume_tokens & _ONGOING else "needs_review"
            self.add(location, "date", level, value,
                     "Ongoing date." if level == "supported" else
                     "The resume does not say this role is ongoing. Check the end date.")
            return
        years = set(_YEAR.findall(normalized))
        months = _months_in(normalized)
        missing = sorted(years - index.resume_numbers) + sorted(months - index.resume_months)
        if missing:
            self.add(location, "date", "unsupported", value,
                     f"Date not in the resume ({', '.join(missing)} not found).")
        elif years or months:
            self.add(location, "date", "paraphrase", value,
                     "Same year and month as the resume, in a different format.")
        else:
            self.add(location, "date", "needs_review", value, "Date could not be checked automatically.")

    # --- free text -----------------------------------------------------------------------
    def quotes(self, quotes: Iterable[str], location: str) -> tuple[int, int]:
        """Check source quotes; return (found, total)."""
        found = total = 0
        for i, quote in enumerate(quotes):
            total += 1
            where = f"{location}.source_quotes[{i}]"
            if quote_in_source(quote, self.index.resume_text):
                found += 1
            elif quote_in_source(quote, self.index.job_text):
                self.add(where, "source_quote", "unsupported", quote,
                         "This 'source' is quoted from the job description, not the resume.")
            else:
                self.add(where, "source_quote", "unsupported", quote, "Source quote not found in the resume.")
        return found, total

    def numbers(self, text: str, location: str) -> None:
        new = sorted(find_numbers(text) - self.index.resume_numbers)
        if new:
            self.add(location, "number", "unsupported", text,
                     f"Contains numbers not stated in the resume: {', '.join(new)}. Use them only if true.")

    def job_terms(self, text: str, location: str, category: ClaimCategory, level: SupportLevel) -> None:
        terms = self.index.job_terms_in(text)
        if terms:
            self.add(location, category, level, text,
                     f"Mentions {', '.join(terms)}, found in the job description but not in the "
                     "resume. Keep it only if it truthfully describes your own experience.")

    def sourced_text(self, item: SourcedText, location: str, category: ClaimCategory,
                     job_term_level: SupportLevel = "unsupported") -> None:
        found, total = self.quotes(item.source_quotes, location)
        self.numbers(item.text, location)
        self.job_terms(item.text, location, category, job_term_level)
        if quote_in_source(item.text, self.index.resume_text):
            self.add(location, category, "supported", item.text, "Same as the resume.")
        elif total == 0:
            self.add(location, category, "needs_review", item.text,
                     "No source quote given. Check this statement against your resume.")
        elif found == total:
            quoted = "\n".join(item.source_quotes)
            verbs = added_ownership_verbs(item.text, quoted)
            context = self.index.context_from_elsewhere(item.text, quoted)
            message = ("Reworded from the quoted resume lines. A matching quote does not prove the "
                       "new wording is accurate: read it.")
            if verbs:
                message += f" Adds {_listed(verbs)}, which the quoted lines do not say."
            if context:
                message += (f" Also uses {', '.join(context)} from elsewhere in your resume, not from the "
                            "quoted lines: check they belong together.")
            self.add(location, category, "paraphrase", item.text, message)
            if verbs:   # P1: a stronger ownership or seniority claim needs a person to confirm it
                self.add(location, category, "needs_review", item.text,
                         f"Adds {_listed(verbs)}, a stronger claim of ownership or seniority than the "
                         "quoted resume lines make. Keep it only if it is true.")
        else:
            self.add(location, category, "needs_review", item.text,
                     "Some of its source quotes could not be found in the resume.")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def check_generated_resume(resume: GeneratedResume, resume_text: str, job_text: str) -> list[FactCheck]:
    """Grade every factual item of `resume` against the original resume. Never modifies it."""
    checks = _Checks(SourceIndex(resume_text, job_text))

    contact = resume.contact
    checks.contact(contact.full_name, "contact.full_name", "Name")
    checks.contact(contact.email, "contact.email", "Email")
    checks.contact(contact.phone, "contact.phone", "Phone number")
    checks.contact(contact.location, "contact.location", "Location")
    for i, link in enumerate(contact.links):
        checks.contact(link, f"contact.links[{i}]", "Link")

    if resume.headline:
        checks.numbers(resume.headline, "headline")
        checks.job_terms(resume.headline, "headline", "headline", "needs_review")
    if resume.summary:
        checks.sourced_text(resume.summary, "summary", "summary", job_term_level="needs_review")

    for g, group in enumerate(resume.skill_groups):
        checks.quotes(group.source_quotes, f"skill_groups[{g}]")
        for s, skill in enumerate(group.skills):
            location = f"skill_groups[{g}].skills[{s}]"
            level = checks.index.phrase_level(skill)
            if level == "supported":
                checks.add(location, "skill", "supported", skill, "Skill found in the resume.")
            elif level == "paraphrase":
                checks.add(location, "skill", "paraphrase", skill, "All words of this skill appear in the resume.")
            elif checks.index.in_job_only(skill):
                checks.add(location, "skill", "unsupported", skill,
                           "Skill appears in the job description but not in the resume.")
            else:
                checks.add(location, "skill", "unsupported", skill, "Skill not found in the resume.")

    for e, entry in enumerate(resume.experience):
        base = f"experience[{e}]"
        checks.quotes(entry.source_quotes, base)
        checks.exact_fact(entry.employer, f"{base}.employer", "employer", "Employer")
        checks.exact_fact(entry.job_title, f"{base}.job_title", "job_title", "Job title")
        checks.exact_fact(entry.location, f"{base}.location", "contact", "Location", reworded="paraphrase")
        checks.date(entry.start_date, f"{base}.start_date")
        checks.date(entry.end_date, f"{base}.end_date")
        for b, bullet in enumerate(entry.bullets):
            checks.sourced_text(bullet, f"{base}.bullets[{b}]", "bullet")

    for e, edu in enumerate(resume.education):
        base = f"education[{e}]"
        checks.quotes(edu.source_quotes, base)
        checks.exact_fact(edu.qualification, f"{base}.qualification", "qualification", "Qualification",
                          reworded="paraphrase")
        checks.exact_fact(edu.institution, f"{base}.institution", "institution", "Institution")
        checks.date(edu.dates, f"{base}.dates")
        for d, detail in enumerate(edu.details):
            checks.sourced_text(detail, f"{base}.details[{d}]", "qualification")

    for p, project in enumerate(resume.projects):
        base = f"projects[{p}]"
        checks.quotes(project.source_quotes, base)
        checks.exact_fact(project.name, f"{base}.name", "project", "Project name", reworded="paraphrase")
        checks.exact_fact(project.context, f"{base}.context", "project", "Project context",
                          reworded="paraphrase")
        for b, bullet in enumerate(project.bullets):
            checks.sourced_text(bullet, f"{base}.bullets[{b}]", "project")

    for c, cert in enumerate(resume.certifications):
        base = f"certifications[{c}]"
        checks.quotes(cert.source_quotes, base)
        checks.exact_fact(cert.name, f"{base}.name", "certification", "Certification")
        checks.exact_fact(cert.issuer, f"{base}.issuer", "certification", "Certification issuer")
        checks.date(cert.date, f"{base}.date")

    for a, achievement in enumerate(resume.achievements):
        checks.sourced_text(achievement, f"achievements[{a}]", "bullet")

    for s, section in enumerate(resume.additional_sections):
        for i, item in enumerate(section.items):
            checks.sourced_text(item, f"additional_sections[{s}].items[{i}]", "bullet")

    return checks.items


def check_edited_text(location: str, text: str, resume_text: str, job_text: str) -> list[FactCheck]:
    """Checks for a section the user edited by hand (no source quotes exist for it).

    New numbers, years and job-only terms are flagged for review: the user may be adding
    true facts, but they must confirm them.
    """
    index = SourceIndex(resume_text, job_text)
    checks = _Checks(index)
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        where = f"{location} (line {line_number})"
        new_numbers = sorted(find_numbers(line) - index.resume_numbers)
        if new_numbers:
            checks.add(where, "edited_text", "needs_review", line,
                       f"You added {', '.join(new_numbers)}, which is not in your original resume. "
                       "Keep it only if it is true.")
        terms = index.job_terms_in(line)
        if terms:
            checks.add(where, "edited_text", "needs_review", line,
                       f"Mentions {', '.join(terms)} from the job description but not your original "
                       "resume. Keep it only if it is true.")
        verbs = added_ownership_verbs(line, index.closest_line(line))
        if verbs:   # P1
            checks.add(where, "edited_text", "needs_review", line,
                       f"Adds {_listed(verbs)}, a stronger claim of ownership or seniority than your "
                       "original resume line. Keep it only if it is true.")
    return checks.items


def count_levels(checks: Iterable[FactCheck]) -> dict[str, int]:
    counts = {"supported": 0, "paraphrase": 0, "needs_review": 0, "unsupported": 0}
    for check in checks:
        counts[check.level] += 1
    return counts



# ===========================================================================
# Cover letters (Phase 8)
# ===========================================================================
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
_FIRST_PERSON = re.compile(r"\b(?:i|i'm|i've|i'd|i'll|my|me|myself)\b", re.IGNORECASE)
_EXPERIENCE_CLAIM = re.compile(
    r"\b(?:experience[ds]?|proficien\w*|skilled|expert\w*|worked|built|developed|used|using|"
    r"implemented|designed|deployed|knowledge|familiar\w*|background|certified|have\s+\w+ed)\b",
    re.IGNORECASE,
)
_DEGREE = re.compile(
    r"\b(bachelor(?:'?s)?|master(?:'?s)?|doctorate|ph\.?\s?d|b\.?\s?sc|m\.?\s?sc|b\.?\s?eng|m\.?\s?eng|mba)\b",
    re.IGNORECASE,
)
_DEGREE_GROUPS = {
    "bachelor": {"bachelor", "bachelors", "bachelor's", "bsc", "beng", "ba"},
    "master": {"master", "masters", "master's", "msc", "meng", "mba", "ma"},
    "doctorate": {"phd", "doctorate"},
}
_CERTIFICATION = re.compile(r"\bcertifi(?:ed|cation|cations|cate|cates)\b", re.IGNORECASE)
_COMPANY_REFERENCE = re.compile(
    r"\byour\s+(?:[\w'-]+\s+){0,2}?(?:company|team|organi[sz]ation|business|work|mission|products?|values|culture|"
    r"approach|customers|platform|success|growth)\b",
    re.IGNORECASE,
)
_COMPANY_PRAISE = re.compile(
    r"\b(?:award[- ]winning|industry[- ]leading|market[- ]leading|world[- ]class|renowned|"
    r"prestigious|leader in|leading provider|reputation|values|culture|mission|"
    r"fastest[- ]growing|innovative|pioneering|best[- ]in[- ]class|commitment to|impressive|"
    r"cutting[- ]edge|award)\b",
    re.IGNORECASE,
)
_GREETING_WORDS = frozenset(
    "dear hiring manager managers team recruitment recruiting recruiter whom it may concern "
    "sir madam hello selection committee talent acquisition people ms mr mrs mx dr prof".split()
)
# Capitalised words that are ordinary in letters (sentence starts are skipped anyway).
_LETTER_COMMON = _COMMON_CAPITALISED | frozenset(
    "dear hiring manager kind regards sincerely yours best thank thanks hello english "
    "british american monday tuesday wednesday thursday friday saturday sunday".split()
) | frozenset(_MONTHS) | frozenset(_MONTHS.values())


def _sentences(text: str) -> list[str]:
    return [part.strip() for part in _SENTENCE_SPLIT.split(text) if part.strip()]


def _proper_terms(sentence: str) -> list[str]:
    """Capitalised words, acronyms and words with digits, excluding the first word."""
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9+#.\-]*[A-Za-z0-9+#]|[A-Za-z]", sentence)
    terms: list[str] = []
    for word in words[1:]:
        word = word.strip(".-")
        if not word or word.isdigit():
            continue
        if any(c.isupper() for c in word) or any(c.isdigit() for c in word):
            if word.casefold() not in _LETTER_COMMON:
                terms.append(word)
    return terms


class _LetterChecks(_Checks):
    """_Checks plus the candidate's own notes as a second source of candidate facts."""

    def __init__(self, index: SourceIndex, notes: str, hiring_manager: str) -> None:
        super().__init__(index)
        self.notes = notes
        self.notes_norm = normalize_text(notes)
        self.manager = hiring_manager
        self.manager_norm = normalize_text(hiring_manager)
        self.known_numbers = index.resume_numbers | find_numbers(notes)
        self.job_numbers = find_numbers(index.job_text)
        self.job_tokens = key_tokens(index.job_text)
        self.employer_terms: tuple[str, ...] = ()  # verified employer name and role title

    def known_anywhere(self, term: str) -> bool:
        return any(contains_term(term, norm, raw) for norm, raw in (
            (self.index.resume_norm, self.index.resume_text), (self.index.job_norm, self.index.job_text),
            (self.notes_norm, self.notes), (self.manager_norm, self.manager)))

    def notes_quotes(self, quotes: Iterable[str], location: str) -> tuple[int, int]:
        found = total = 0
        for i, quote in enumerate(quotes):
            total += 1
            if self.notes and quote_in_source(quote, self.notes):
                found += 1
            else:
                self.add(f"{location}.user_context_quotes[{i}]", "user_context", "unsupported", quote,
                         "Said to come from your notes, but your notes do not contain it.")
        return found, total

    def sentence(self, sentence: str, location: str) -> None:
        first_person = bool(_FIRST_PERSON.search(sentence))
        # Numbers: from the resume or your notes are fine; from the job only for the role.
        for number in sorted(find_numbers(sentence) - self.known_numbers):
            if number in self.job_numbers:
                self.add(location, "number", "needs_review", sentence,
                         f"{number} comes from the job description. Fine when describing the role, "
                         "not when describing you.")
            else:
                self.add(location, "number", "unsupported", sentence,
                         f"Contains {number}, which is not in your resume or your notes.")
        # Job-only terms in sentences about the candidate.
        # The verified employer name and role title are about the job, not skills.
        term_text = sentence
        for phrase in self.employer_terms:
            term_text = re.sub(re.escape(phrase), " ", term_text, flags=re.IGNORECASE)
        job_terms = [t for t in self.index.job_terms_in(term_text)
                     if not contains_term(t, self.notes_norm, self.notes)]
        if job_terms and first_person:
            if _EXPERIENCE_CLAIM.search(sentence):
                self.add(location, "skill", "unsupported", sentence,
                         f"Claims experience with {', '.join(job_terms)}, which appears in the job "
                         "description but not in your resume.")
            else:
                self.add(location, "skill", "needs_review", sentence,
                         f"Mentions {', '.join(job_terms)} (job description only). Fine if it says "
                         "you want to learn it; not if it implies you have it.")
        # Names, products and acronyms found in no source at all.
        unknown = sorted({t for t in _proper_terms(sentence) if not self.known_anywhere(t)})
        if unknown:
            self.add(location, "employer" if first_person else "company_claim",
                     "unsupported" if first_person else "needs_review", sentence,
                     f"Names {', '.join(unknown)}, which is not in your resume, the job description "
                     "or your notes.")
        # Degrees and certifications the resume does not show.
        if first_person:
            for match in _DEGREE.finditer(sentence):
                word = _strip_dots(match.group(1).replace(" ", "").casefold())
                group = next((g for g in _DEGREE_GROUPS.values() if word in g), {word})
                if not group & self.index.resume_tokens:
                    self.add(location, "qualification", "unsupported", sentence,
                             f"Mentions a {match.group(1)} qualification that your resume does not show.")
            if _CERTIFICATION.search(sentence) and "certif" not in self.index.resume_norm:
                self.add(location, "certification", "unsupported", sentence,
                         "Mentions a certification, but your resume lists none.")
        # Claims about the employer must come from the job description.
        about_employer = bool(_COMPANY_REFERENCE.search(sentence)) or any(
            contains_phrase(t, normalize_text(sentence)) for t in self.employer_terms
        )
        if about_employer:
            invented = sorted({m.group(0).casefold() for m in _COMPANY_PRAISE.finditer(sentence)
                               if not contains_phrase(m.group(0), self.index.job_norm)})
            if invented:
                self.add(location, "company_claim", "unsupported", sentence,
                         f"Describes the employer ({', '.join(invented)}) in a way the job description "
                         "does not. Only state facts about the employer that you know are true.")

    def paragraph(self, item: LetterParagraph, location: str, *, require_evidence: bool,
                  motivation: bool = False) -> None:
        found, total = self.quotes(item.source_quotes, location)
        n_found, n_total = self.notes_quotes(item.user_context_quotes, location)
        for s, sentence in enumerate(_sentences(item.text)):
            self.sentence(sentence, f"{location} (sentence {s + 1})")
        claims = bool(_FIRST_PERSON.search(item.text))
        if total + n_total == 0:
            if motivation:
                self.add(location, "user_context", "needs_review", item.text,
                         "Motivation written without your notes or a resume quote. Keep it only if "
                         "it states your genuine reasons.")
            elif require_evidence and claims:
                self.add(location, "paragraph", "needs_review", item.text,
                         "No source quotes given. Check every statement against your resume.")
        elif found == total and n_found == n_total:
            sources = " and ".join(x for x, n in (("your resume", total), ("your notes", n_total)) if n)
            self.add(location, "paragraph", "paraphrase", item.text,
                     f"Written from quoted lines of {sources}. A matching quote does not prove the "
                     "new wording is accurate: read it.")
        else:
            self.add(location, "paragraph", "needs_review", item.text,
                     "Some of its quotes could not be found in their source.")


def check_cover_letter(
    letter: GeneratedCoverLetter,
    resume_text: str,
    job_text: str,
    user_context: str | None = None,
    hiring_manager: str | None = None,
) -> list[FactCheck]:
    """Grade a generated cover letter against its sources. Never modifies it.

    Sources: the original resume (candidate facts), the job description (role and employer
    facts) and the candidate's own notes (`user_context`, `hiring_manager`).
    """
    checks = _LetterChecks(SourceIndex(resume_text, job_text), user_context or "", hiring_manager or "")
    index = checks.index

    checks.contact(letter.candidate_name, "candidate_name", "Name")
    for i, line in enumerate(letter.candidate_contact):
        checks.contact(line, f"candidate_contact[{i}]", "Contact detail")

    if letter.target_role:
        if contains_phrase(letter.target_role, index.job_norm):
            checks.add("target_role", "role", "supported", letter.target_role, "Role found in the job description.")
            checks.employer_terms += (letter.target_role,)
        elif key_tokens(letter.target_role) <= checks.job_tokens:
            checks.add("target_role", "role", "paraphrase", letter.target_role,
                       "Role reworded from the job description. Check it matches the advert.")
        else:
            checks.add("target_role", "role", "unsupported", letter.target_role,
                       "Role not found in the job description.")
    if letter.employer_name:
        if contains_phrase(letter.employer_name, index.job_norm):
            checks.add("employer_name", "employer", "supported", letter.employer_name,
                       "Employer named in the job description.")
            checks.employer_terms += (letter.employer_name,)
            # "Contoso Labs (fictional company)" is also referred to as "Contoso Labs" in the letter.
            short = re.sub(r"\s*\([^()]*\)\s*$", "", letter.employer_name).strip()
            if short and short != letter.employer_name and contains_phrase(short, index.job_norm):
                checks.employer_terms += (short,)
        else:
            checks.add("employer_name", "employer", "unsupported", letter.employer_name,
                       "Employer not stated in the job description.")
    if letter.recipient_name:
        if hiring_manager and normalize_text(letter.recipient_name) in normalize_text(hiring_manager):
            checks.add("recipient_name", "recipient", "supported", letter.recipient_name, "Name you supplied.")
        else:
            checks.add("recipient_name", "recipient", "unsupported", letter.recipient_name,
                       "You did not supply this name. Hiring manager names must come from you.")

    extra = key_tokens(letter.greeting) - _GREETING_WORDS - key_tokens(hiring_manager or "") - checks.job_tokens
    if extra:
        checks.add("greeting", "greeting", "unsupported", letter.greeting,
                   f"The greeting names someone you did not provide ({', '.join(sorted(extra))}).")

    checks.paragraph(letter.opening, "opening", require_evidence=True)
    for b, paragraph in enumerate(letter.body):
        checks.paragraph(paragraph, f"body[{b}]", require_evidence=True)
    if letter.motivation:
        checks.paragraph(letter.motivation, "motivation", require_evidence=True, motivation=True)
    checks.paragraph(letter.closing, "closing", require_evidence=False)
    return checks.items


def check_edited_letter_text(
    location: str, text: str, resume_text: str, job_text: str,
    user_context: str | None = None, hiring_manager: str | None = None,
) -> list[FactCheck]:
    """Checks for a part of the letter the user edited (no quotes exist for it).

    Same sentence checks as generated text, but at most 'needs_review': the user wrote it.
    """
    checks = _LetterChecks(SourceIndex(resume_text, job_text), user_context or "", hiring_manager or "")
    for s, sentence in enumerate(_sentences(text)):
        checks.sentence(sentence, f"{location} (sentence {s + 1})")
    return [
        check.model_copy(update={"level": "needs_review", "category": "edited_text",
                                 "message": "You edited this. " + check.message})
        for check in checks.items
    ]
