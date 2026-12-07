# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the ResumeAI author
"""Phase 8 tests: PDF rendering (pdf_exporter.py). Offline, no API, fictional data only.

PDFs are inspected with PyMuPDF (text, order, page size, fonts, links). Passing these
tests shows the text is present, ordered and selectable; it does NOT prove visual quality
or how any particular applicant tracking system will read the file.
"""

from __future__ import annotations

import os
import socket
from pathlib import Path
from typing import Any

import pymupdf
import pytest

import pdf_exporter as pe
import ui_service as svc
from resume_formatter import section_headings

DEMO = svc.load_demo_generation()
SECTIONS = DEMO.sections
LETTER = svc.load_demo_cover_letter()
PAGE_SIZES = {"a4": (595, 842), "letter": (612, 792)}


def pdf_text(data: bytes) -> str:
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        return "\n".join(page.get_text() for page in doc)


def flat(text: str) -> str:
    """Whitespace-free text, so wrapped lines can be compared with the source."""
    return "".join(text.split())


def resume_pdf(sections: dict[str, str] | None = None, style: str = "ats", paper: str = "a4") -> pe.PdfResult:
    return pe.render_resume_pdf(sections or SECTIONS, section_headings(DEMO.resume, style), style, paper)  # type: ignore[arg-type]


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rendering must never fetch anything."""
    def refuse(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("network access during PDF rendering")
    monkeypatch.setattr(socket.socket, "connect", refuse)


# --- Resume templates -------------------------------------------------------------------------
@pytest.mark.parametrize("style", ["ats", "modern", "graduate"])
@pytest.mark.parametrize("paper", ["a4", "letter"])
def test_every_style_and_paper_size(style: str, paper: str) -> None:
    result = resume_pdf(style=style, paper=paper)
    assert result.data.startswith(b"%PDF-") and result.page_count == 1
    with pymupdf.open(stream=result.data, filetype="pdf") as doc:
        assert tuple(round(x) for x in doc[0].rect[2:]) == PAGE_SIZES[paper]
        assert doc.metadata["title"] == "Alex Rivera - Resume"
        assert not doc.metadata["author"]
        span_fonts = {span["font"] for block in doc[0].get_text("dict")["blocks"]
                      for line in block.get("lines", []) for span in line["spans"]}
        embedded = {f[3].split("+")[-1] for f in doc[0].get_fonts() if f[1] == "ttf"}
    # All text is drawn in the bundled, embedded Vera fonts. (ReportLab also lists an unused
    # default Helvetica resource; no text uses it.)
    assert span_fonts and span_fonts <= embedded and all("Vera" in f for f in span_fonts)


@pytest.mark.parametrize(
    ("style", "order"),
    [
        ("ats", ["Alex Rivera", "PROFESSIONAL SUMMARY", "SKILLS", "WORK EXPERIENCE", "PROJECTS", "EDUCATION"]),
        ("modern", ["Alex Rivera", "Profile", "Experience", "Selected Projects", "Core Skills", "Education"]),
        ("graduate", ["Alex Rivera", "Profile", "Education", "Projects", "Skills", "Experience"]),
    ],
)
def test_text_extraction_follows_logical_reading_order(style: str, order: list[str]) -> None:
    text = pdf_text(resume_pdf(style=style).data)
    positions = [text.index(heading) for heading in order]
    assert positions == sorted(positions)


def test_every_line_of_content_is_in_the_pdf() -> None:
    text = flat(pdf_text(resume_pdf().data))
    for body in SECTIONS.values():
        for line in body.splitlines():
            if line.strip():
                assert flat(line.removeprefix("- ")) in text, line


def test_ats_template_uses_black_text_and_modern_an_accent() -> None:
    def colours(data: bytes) -> set[int]:
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            return {span["color"] for block in doc[0].get_text("dict")["blocks"]
                    for line in block.get("lines", []) for span in line["spans"]}
    assert colours(resume_pdf(style="ats").data) == {0}
    assert 0x1F4E79 in colours(resume_pdf(style="modern").data)


def test_rendering_is_deterministic_and_in_memory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    assert resume_pdf().data == resume_pdf().data
    assert pe.render_cover_letter_pdf(LETTER.parts).data
    assert os.listdir(tmp_path) == []  # nothing written to disk


def test_no_internal_metadata_in_the_export() -> None:
    text = pdf_text(resume_pdf().data)
    resume = DEMO.resume
    hidden = [q for e in resume.experience for b in e.bullets for q in b.source_quotes
              if q.rstrip(".") not in text] + [c.change for c in resume.changes] + list(resume.warnings)
    assert hidden  # sanity: the fixture has quotes, changes and warnings
    for item in hidden:
        assert flat(item) not in flat(text)
    for word in ("job-fit", "score", "token", "supported", "illustrative", "Fact check"):
        assert word.casefold() not in text.casefold()


# --- Long content, page breaks, wrapping ----------------------------------------------------------
def long_sections() -> dict[str, str]:
    sections = dict(SECTIONS)
    bullets = "\n".join(f"- Fictional achievement number {i} described in a reasonably long sentence "
                        f"so that it wraps onto a second line of the page {i}." for i in range(60))
    sections["experience"] = SECTIONS["experience"] + "\n" + bullets
    return sections


def test_long_resume_flows_onto_more_pages_without_losing_text_or_shrinking() -> None:
    result = resume_pdf(long_sections())
    assert result.page_count >= 3
    text = flat(pdf_text(result.data))
    for i in range(60):
        assert flat(f"Fictional achievement number {i} described") in text
    with pymupdf.open(stream=result.data, filetype="pdf") as doc:
        sizes = {round(span["size"], 1) for page in doc for block in page.get_text("dict")["blocks"]
                 for line in block.get("lines", []) for span in line["spans"]}
    assert min(sizes) >= 9  # readable: never shrunk to fit


def test_long_names_and_unbroken_contact_details_wrap_inside_the_page() -> None:
    sections = dict(SECTIONS)
    name = "Alexandra Maximiliana Riverside-Montgomery-Fitzgerald-Okonkwo-Vasquez " * 2
    link = "github.com/" + "very-long-fictional-handle-without-spaces" * 4
    sections["header"] = f"{name.strip()}\nalex@example.com | {link}"
    result = resume_pdf(sections, style="modern")
    text = flat(pdf_text(result.data))
    assert flat(name) in text and flat(link) in text
    with pymupdf.open(stream=result.data, filetype="pdf") as doc:
        page = doc[0]
        for block in page.get_text("dict")["blocks"]:
            assert block["bbox"][2] <= page.rect.width - 40  # inside the right margin


# --- Unicode and escaping ---------------------------------------------------------------------------
def test_western_unicode_is_kept() -> None:
    sections = dict(SECTIONS)
    sections["summary"] = "José Müller-Øvergård, Łukasz Kraków café naïve façade – “quoted” — Straße €1,000 ±5% ©"
    text = pdf_text(resume_pdf(sections).data)
    for word in ("José", "Müller-Øvergård", "Łukasz", "Kraków", "naïve", "façade", "“quoted”", "Straße", "€1,000", "±5%"):
        assert word in text


def test_documented_substitutions_are_reported() -> None:
    sections = dict(SECTIONS)
    sections["summary"] = "Python → production ✓ and ★ projects"
    result = resume_pdf(sections)
    assert "Python -> production + and * projects" in pdf_text(result.data)
    assert '"→" shown as "->"' in result.notes and len(result.notes) == 3


@pytest.mark.parametrize("text", ["Antonín Dvořák", "Łódź", "李明", "Ā̈", "مرحبا", "😀 emoji"])
def test_unsupported_characters_fail_loudly_instead_of_disappearing(text: str) -> None:
    sections = dict(SECTIONS)
    sections["header"] = f"{text}\nalex@example.com"
    with pytest.raises(pe.PdfExportError) as error:
        resume_pdf(sections)
    assert "U+" in error.value.message and "TXT" in error.value.message
    assert "header" in error.value.message


def test_markup_in_content_is_printed_literally_and_never_interpreted() -> None:
    attack = ('<b>bold</b> & <font size="40" color="red">big</font> <a href="https://evil.example">'
              'click</a> <img src="https://evil.example/x.png"/> &amp; <para>')
    sections = dict(SECTIONS)
    sections["summary"] = attack
    result = resume_pdf(sections)
    text = " ".join(pdf_text(result.data).split())
    assert " ".join(attack.split()) in text  # every character printed literally
    with pymupdf.open(stream=result.data, filetype="pdf") as doc:
        assert all(not page.get_links() for page in doc)
        assert all(not page.get_images() for page in doc)


def test_control_characters_and_invisible_spaces_are_normalised() -> None:
    sections = dict(SECTIONS)
    sections["summary"] = "Python\u00a0developer\u200b with\x07 Flask\tskills"
    text = " ".join(pdf_text(resume_pdf(sections).data).split())  # PDF text collapses spaces
    assert "Python developer with Flask skills" in text


@pytest.mark.parametrize("bad", [{"style": "fancy"}, {"paper": "a3"}])
def test_unknown_options_are_rejected(bad: dict[str, str]) -> None:
    style = bad.get("style", "ats")
    with pytest.raises(pe.PdfExportError):
        pe.render_resume_pdf(SECTIONS, section_headings(DEMO.resume, "ats"), style, bad.get("paper", "a4"))  # type: ignore[arg-type]


def test_empty_resume_is_rejected() -> None:
    with pytest.raises(pe.PdfExportError):
        pe.render_resume_pdf({k: "" for k in SECTIONS}, {}, "ats")


# --- Safe filenames -------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("parts", "expected"),
    [
        (("Alex Rivera", "Resume", "ATS"), "Alex_Rivera_Resume_ATS.pdf"),
        (("../../etc/passwd", "Resume"), "etc_passwd_Resume.pdf"),
        (("C:\\Windows\\system32", "x"), "C_Windows_system32_x.pdf"),
        (("José Müller", "Resume"), "Jose_Muller_Resume.pdf"),
        (("Bad\x00Name\r\n\t", "Resume"), "Bad_Name_Resume.pdf"),
        (("", ""), "document.pdf"),
        (("李明",), "document.pdf"),
    ],
)
def test_safe_filename(parts: tuple[str, ...], expected: str) -> None:
    assert pe.safe_filename(*parts, extension="pdf") == expected


def test_safe_filename_is_bounded_and_has_no_separators() -> None:
    name = pe.safe_filename("A" * 500, "/" * 20, extension="txt")
    assert len(name) <= 84 and "/" not in name and "\\" not in name and name.endswith(".txt")


# --- Cover letters ---------------------------------------------------------------------------------
@pytest.mark.parametrize("paper", ["a4", "letter"])
def test_demo_cover_letter_fits_one_page_in_reading_order(paper: str) -> None:
    result = pe.render_cover_letter_pdf(LETTER.parts, paper)  # type: ignore[arg-type]
    assert result.page_count == 1
    text = pdf_text(result.data)
    order = ["Alex Rivera", "alex.rivera@example.com", "Contoso Labs", "Dear Hiring Manager,",
             "I am writing to apply", "During my software engineering internship", "Thank you for considering",
             "Kind regards,"]
    positions = [text.index(x) for x in order]
    assert positions == sorted(positions)
    assert text.rstrip().endswith("Alex Rivera")
    with pymupdf.open(stream=result.data, filetype="pdf") as doc:
        assert tuple(round(x) for x in doc[0].rect[2:]) == PAGE_SIZES[paper]


def test_cover_letter_without_optional_parts() -> None:
    parts = {"header": "", "recipient": "", "greeting": "Dear Hiring Manager,",
             "body": "First paragraph.\n\nSecond paragraph.", "sign_off": ""}
    text = pdf_text(pe.render_cover_letter_pdf(parts).data)
    assert text.split() == ["Dear", "Hiring", "Manager,", "First", "paragraph.", "Second", "paragraph."]


def test_long_cover_letter_overflows_without_truncation() -> None:
    parts = dict(LETTER.parts)
    parts["body"] = "\n\n".join(f"Paragraph {i}: " + "fictional sentence " * 60 for i in range(12))
    result = pe.render_cover_letter_pdf(parts)
    assert result.page_count >= 2
    text = flat(pdf_text(result.data))
    assert all(f"Paragraph{i}:" in text for i in range(12))
    assert text.endswith("AlexRivera")


def test_cover_letter_escapes_markup_and_rejects_unsupported_characters() -> None:
    parts = dict(LETTER.parts)
    parts["greeting"] = "Dear <i>Team</i> & friends,"
    assert "Dear <i>Team</i> & friends," in pdf_text(pe.render_cover_letter_pdf(parts).data)
    parts["recipient"] = "Ms 李"
    with pytest.raises(pe.PdfExportError, match="recipient"):
        pe.render_cover_letter_pdf(parts)


def test_cover_letter_needs_a_body() -> None:
    with pytest.raises(pe.PdfExportError):
        pe.render_cover_letter_pdf({**LETTER.parts, "body": "  "})
