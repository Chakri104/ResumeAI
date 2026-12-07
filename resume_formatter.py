# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the ResumeAI author
"""Presentation of a generated resume (Phase 7). Pure Python: no API, no Streamlit.

Separates CONTENT from PRESENTATION:

* build_sections() turns a GeneratedResume into editable plain-text section bodies
  ({"summary": "...", "experience": "...", ...}). Evidence quotes, change explanations and
  warnings are NOT included: they are review metadata, not resume content.
* The style (ATS-friendly, modern, graduate) only decides section ORDER and HEADINGS, so
  switching style re-renders the same (possibly user-edited) text locally, with no API
  request.
* to_plain_text() produces the copyable resume; to_markdown() produces the escaped preview.

Cover letters (Phase 8) follow the same idea: cover_letter_parts() turns a
GeneratedCoverLetter into five editable plain-text parts (header, recipient, greeting,
body, sign-off). Quotes and warnings are not included. The same parts feed the preview,
the TXT download and pdf_exporter.render_cover_letter_pdf().
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping

from schemas import GeneratedCoverLetter, GeneratedResume, ResumeStyle, SourcedText

STYLE_LABELS: dict[ResumeStyle, str] = {
    "ats": "ATS-friendly",
    "modern": "Modern",
    "graduate": "Graduate / entry-level",
}

CORE_SECTIONS = ("header", "summary", "skills", "experience", "projects", "education",
                 "certifications", "achievements")

SECTION_ORDER: dict[ResumeStyle, tuple[str, ...]] = {
    # Conventional order and headings that applicant tracking systems parse reliably.
    "ats": ("header", "summary", "skills", "experience", "projects", "education",
            "certifications", "achievements"),
    "modern": ("header", "summary", "experience", "projects", "skills", "education",
               "certifications", "achievements"),
    # Graduates: education and projects before work history.
    "graduate": ("header", "summary", "education", "projects", "skills", "experience",
                 "certifications", "achievements"),
}

HEADINGS: dict[ResumeStyle, dict[str, str]] = {
    "ats": {"summary": "Professional Summary", "skills": "Skills", "experience": "Work Experience",
            "projects": "Projects", "education": "Education", "certifications": "Certifications",
            "achievements": "Achievements"},
    "modern": {"summary": "Profile", "skills": "Core Skills", "experience": "Experience",
               "projects": "Selected Projects", "education": "Education",
               "certifications": "Certifications", "achievements": "Highlights"},
    "graduate": {"summary": "Profile", "skills": "Skills", "experience": "Experience",
                 "projects": "Projects", "education": "Education",
                 "certifications": "Certifications", "achievements": "Achievements"},
}

# Which GeneratedResume fields (fact-check locations) belong to which editable section.
SECTION_SOURCES: dict[str, tuple[str, ...]] = {
    "header": ("contact", "headline"),
    "summary": ("summary",),
    "skills": ("skill_groups",),
    "experience": ("experience",),
    "projects": ("projects",),
    "education": ("education",),
    "certifications": ("certifications",),
    "achievements": ("achievements",),
}


def additional_key(index: int) -> str:
    return f"additional_{index}"


def section_for_location(location: str) -> str | None:
    """Map a fact-check location such as 'experience[0].bullets[1]' to its section key."""
    match = re.match(r"additional_sections\[(\d+)\]", location)
    if match:
        return additional_key(int(match.group(1)))
    root = re.split(r"[.\[ ]", location, maxsplit=1)[0]
    return next((key for key, roots in SECTION_SOURCES.items() if root in roots), None)


# ---------------------------------------------------------------------------
# Content -> section bodies
# ---------------------------------------------------------------------------
def _join(parts: list[str | None], sep: str = " | ") -> str:
    return sep.join(p for p in parts if p)


def _bullets(items: list[SourcedText]) -> list[str]:
    return [f"- {item.text}" for item in items]


def _dates(start: str | None, end: str | None) -> str | None:
    if start and end:
        return f"{start} - {end}"
    return start or end


def build_sections(resume: GeneratedResume) -> dict[str, str]:
    """Plain-text body of every section (empty string when a section has no content)."""
    contact = resume.contact
    header = [contact.full_name, resume.headline,
              _join([contact.email, contact.phone, contact.location, *contact.links])]

    skills = [f"{group.category}: {', '.join(group.skills)}" for group in resume.skill_groups]

    experience: list[str] = []
    for entry in resume.experience:
        employer = _join([entry.employer, entry.location], ", ")
        experience += [_join([entry.job_title, employer, _dates(entry.start_date, entry.end_date)]),
                       *_bullets(entry.bullets), ""]

    projects: list[str] = []
    for project in resume.projects:
        projects += [_join([project.name, project.context]), *_bullets(project.bullets), ""]

    education: list[str] = []
    for edu in resume.education:
        institution = _join([edu.institution, edu.location], ", ")
        education += [_join([edu.qualification, institution, edu.dates]), *_bullets(edu.details), ""]

    certifications = [_join([c.name, c.issuer, c.date]) for c in resume.certifications]

    sections = {
        "header": "\n".join(line for line in header if line),
        "summary": resume.summary.text if resume.summary else "",
        "skills": "\n".join(skills),
        "experience": "\n".join(experience),
        "projects": "\n".join(projects),
        "education": "\n".join(education),
        "certifications": "\n".join(certifications),
        "achievements": "\n".join(_bullets(resume.achievements)),
    }
    for i, section in enumerate(resume.additional_sections):
        sections[additional_key(i)] = "\n".join(_bullets(section.items))
    return {key: body.strip() for key, body in sections.items()}


def section_headings(resume: GeneratedResume, style: ResumeStyle) -> dict[str, str]:
    """Display heading for every section key (the header section has none)."""
    headings = dict(HEADINGS[style])
    headings["header"] = ""
    for i, section in enumerate(resume.additional_sections):
        headings[additional_key(i)] = section.heading
    return headings


def ordered_keys(sections: Mapping[str, str], style: ResumeStyle) -> list[str]:
    """Section keys in the style's order, additional sections last."""
    extra = sorted(k for k in sections if k.startswith("additional_"))
    return [k for k in (*SECTION_ORDER[style], *extra) if k in sections]


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
def to_plain_text(sections: Mapping[str, str], headings: Mapping[str, str], style: ResumeStyle) -> str:
    """The copyable resume. ATS style uses upper-case headings, the others title case."""
    blocks: list[str] = []
    for key in ordered_keys(sections, style):
        body = sections[key].strip()
        if not body:
            continue
        heading = headings.get(key, "")
        if heading:
            heading = heading.upper() if style == "ats" else heading
            blocks.append(f"{heading}\n{body}")
        else:
            blocks.append(body)
    return "\n\n".join(blocks).strip() + "\n"


def to_markdown(
    sections: Mapping[str, str],
    headings: Mapping[str, str],
    style: ResumeStyle,
    escape: Callable[[str], str],
) -> str:
    """Preview Markdown. Every piece of resume text goes through `escape`, so AI-generated
    or edited text can never add links, images, HTML or formatting; only our own structure
    (headings, bold header line, bullets) is Markdown."""
    blocks: list[str] = []
    for key in ordered_keys(sections, style):
        body = sections[key].strip()
        if not body:
            continue
        lines = body.splitlines()
        rendered: list[str] = []
        if key == "header":
            rendered.append(f"### {escape(lines[0])}")
            rendered += [escape(line) for line in lines[1:]]
            blocks.append("  \n".join(rendered))
            continue
        heading = headings.get(key, "")
        if heading:
            rendered.append(f"#### {escape(heading)}")
        for line in lines:
            stripped = line.strip()
            if not stripped:
                rendered.append("")
            elif stripped.startswith(("- ", "• ", "* ")):
                rendered.append(f"- {escape(stripped[2:].strip())}")
            else:
                # Two trailing spaces = Markdown line break, so lines are not merged.
                text = f"**{escape(stripped)}**" if key in _ENTRY_SECTIONS else escape(stripped)
                rendered.append(text + "  ")
        blocks.append("\n".join(rendered))
    return "\n\n".join(blocks)


_ENTRY_SECTIONS = frozenset({"experience", "projects", "education"})


# ---------------------------------------------------------------------------
# Cover letters (Phase 8)
# ---------------------------------------------------------------------------
LETTER_PART_KEYS = ("header", "recipient", "greeting", "body", "sign_off")
LETTER_PART_LABELS: dict[str, str] = {
    "header": "Your name and contact details",
    "recipient": "Recipient",
    "greeting": "Greeting",
    "body": "Letter (leave a blank line between paragraphs)",
    "sign_off": "Sign-off",
}
_LETTER_LOCATIONS = {
    "candidate_name": "header", "candidate_contact": "header",
    "recipient_name": "recipient", "employer_name": "recipient", "target_role": "recipient",
    "greeting": "greeting", "opening": "body", "body": "body", "motivation": "body",
    "closing": "body", "sign_off": "sign_off",
}


def letter_part_for_location(location: str) -> str | None:
    """'body[1] (sentence 2)' -> 'body'; used to drop checks of parts the user edited."""
    match = re.match(r"[a-z_]+", location)
    return _LETTER_LOCATIONS.get(match.group(0)) if match else None


def cover_letter_parts(letter: GeneratedCoverLetter) -> dict[str, str]:
    """Editable plain-text parts of the letter (no evidence, no warnings)."""
    paragraphs = [letter.opening, *letter.body, *([letter.motivation] if letter.motivation else []),
                  letter.closing]
    return {
        "header": "\n".join(x for x in [letter.candidate_name, " | ".join(letter.candidate_contact)] if x),
        "recipient": "\n".join(x for x in [letter.recipient_name, letter.employer_name] if x),
        "greeting": letter.greeting,
        "body": "\n\n".join(p.text for p in paragraphs),
        "sign_off": "\n".join(x for x in [letter.sign_off, letter.candidate_name] if x),
    }


def letter_paragraphs(body: str) -> list[str]:
    """Paragraphs of a letter body: blank lines separate them; single line breaks are joined."""
    return [" ".join(block.split()) for block in re.split(r"\n\s*\n", body.strip()) if block.strip()]


def letter_word_count(parts: Mapping[str, str]) -> int:
    return len(parts.get("body", "").split())


def letter_plain_text(parts: Mapping[str, str]) -> str:
    blocks = [parts.get("header", "").strip(), parts.get("recipient", "").strip(),
              parts.get("greeting", "").strip(), "\n\n".join(letter_paragraphs(parts.get("body", ""))),
              parts.get("sign_off", "").strip()]
    return "\n\n".join(b for b in blocks if b) + "\n"


def letter_markdown(parts: Mapping[str, str], escape: Callable[[str], str]) -> str:
    """Escaped Markdown preview of the letter: every piece of text goes through `escape`."""
    blocks: list[str] = []
    header = [line.strip() for line in parts.get("header", "").splitlines() if line.strip()]
    if header:
        blocks.append("  \n".join([f"**{escape(header[0])}**", *(escape(x) for x in header[1:])]))
    for key in ("recipient", "greeting"):
        lines = [line.strip() for line in parts.get(key, "").splitlines() if line.strip()]
        if lines:
            blocks.append("  \n".join(escape(x) for x in lines))
    blocks += [escape(paragraph) for paragraph in letter_paragraphs(parts.get("body", ""))]
    sign_off = [line.strip() for line in parts.get("sign_off", "").splitlines() if line.strip()]
    if sign_off:
        blocks.append("  \n".join(escape(x) for x in sign_off))
    return "\n\n".join(blocks)
