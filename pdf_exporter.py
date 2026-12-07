# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the ResumeAI author
"""PDF export for tailored resumes and cover letters (Phase 8). ReportLab, in memory.

Independent of Streamlit and Anthropic: it receives plain text (the approved, possibly
edited sections) and returns PDF bytes. Nothing is written to disk and nothing is fetched
over the network: the fonts are loaded from files installed with ReportLab.

How it works
------------
ReportLab's "platypus" layout engine takes a list of *flowables* (paragraphs, spacers,
rules). SimpleDocTemplate pours them into frames on pages: it measures each paragraph,
wraps lines to the frame width and starts a new page when the next flowable does not fit.
Headings use keepWithNext so they are never left alone at the bottom of a page.

Text safety
-----------
* Paragraph text is ReportLab mini-markup (XML-like), so every piece of user or AI text is
  escaped with xml.sax.saxutils.escape: "<b>" or "&" in a resume is printed literally.
* Fonts: Bitstream Vera (bundled with ReportLab; Bitstream Vera licence, redistributable)
  covers Western European text and common punctuation (283 characters). A few symbols are
  replaced by documented ASCII equivalents (e.g. "→" -> "->") and reported back. Any other
  character the font cannot draw (e.g. "ř", CJK) raises PdfExportError naming it: text is
  never silently dropped. The TXT download keeps every character.

Templates (all single-column, selectable text, logical reading order)
---------------------------------------------------------------------
ats       black text, upper-case headings with a thin rule, conventional order.
modern    navy accent for the name, headings and rules; grey contact line.
graduate  simple layout; resume_formatter puts education and projects first.
No template claims or guarantees ATS compatibility.
"""

from __future__ import annotations

import io
import re
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from xml.sax.saxutils import escape as xml_escape

import reportlab
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, LETTER
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Flowable, HRFlowable, Paragraph, SimpleDocTemplate, Spacer

from resume_formatter import letter_paragraphs, ordered_keys

PaperSize = Literal["a4", "letter"]
PAPER_SIZES: dict[str, tuple[float, float]] = {"a4": A4, "letter": LETTER}
PAPER_LABELS: dict[str, str] = {"a4": "A4", "letter": "US Letter"}

# --- Fonts ---------------------------------------------------------------------------
FONT_DIR = Path(reportlab.__file__).resolve().parent / "fonts"
FONT_FILES = {
    "Vera": "Vera.ttf", "Vera-Bold": "VeraBd.ttf",
    "Vera-Italic": "VeraIt.ttf", "Vera-BoldItalic": "VeraBI.ttf",
}
FONT_LICENCE = "Bitstream Vera Fonts licence (bundled with ReportLab: reportlab/fonts/bitstream-vera-license.txt)"


def _register_fonts() -> frozenset[int]:
    """Register the Vera family once; return the code points every style can draw."""
    coverage: frozenset[int] | None = None
    for name, filename in FONT_FILES.items():
        if name not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(TTFont(name, str(FONT_DIR / filename)))
        cmap = frozenset(pdfmetrics.getFont(name).face.charToGlyph)
        coverage = cmap if coverage is None else coverage & cmap
    pdfmetrics.registerFontFamily(
        "Vera", normal="Vera", bold="Vera-Bold", italic="Vera-Italic", boldItalic="Vera-BoldItalic"
    )
    return coverage or frozenset()


SUPPORTED_CODEPOINTS = _register_fonts()

# Characters replaced by equivalents the font can draw. Visible replacements are reported.
SUBSTITUTIONS: dict[str, str] = {
    "→": "->", "←": "<-", "↔": "<->", "⇒": "=>",
    "✓": "+", "✔": "+", "✗": "x", "✘": "x",
    "★": "*", "☆": "*",
    "●": "•", "▪": "•", "◦": "•", "■": "•", "‣": "•",
    "⁃": "-", "−": "-", "‐": "-", "‑": "-",
    "≤": "<=", "≥": ">=", "≈": "~",
    "ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl",
}
# Invisible characters that carry no information: spaces become normal spaces.
_INVISIBLE = {
    " ": " ", " ": " ", " ": " ", " ": " ", " ": " ", " ": " ",
    "\t": "    ", "​": "", "‌": "", "‍": "", "⁠": "", "﻿": "", "­": "",
}

BULLET_PREFIXES = ("- ", "• ", "* ")
ENTRY_SECTIONS = frozenset({"experience", "projects", "education"})


class PdfExportError(Exception):
    """The document cannot be exported as PDF. `message` is safe to show."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


@dataclass(frozen=True)
class PdfResult:
    data: bytes
    page_count: int
    notes: tuple[str, ...]  # e.g. '"→" shown as "->"'


# ---------------------------------------------------------------------------
# Text preparation
# ---------------------------------------------------------------------------
def prepare_text(text: str) -> tuple[str, list[str]]:
    """Normalise to composed Unicode (NFC) and apply the documented substitutions.

    Returns the text and notes for every visible substitution made.
    """
    text = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))
    notes: list[str] = []
    for char, replacement in SUBSTITUTIONS.items():
        if char in text:
            text = text.replace(char, replacement)
            notes.append(f'"{char}" shown as "{replacement}"')
    for char, replacement in _INVISIBLE.items():
        text = text.replace(char, replacement)
    # Remaining control characters (other than line breaks) are invisible; drop them.
    text = "".join(ch for ch in text if ch == "\n" or unicodedata.category(ch) != "Cc")
    return text, notes


def unsupported_characters(text: str) -> list[str]:
    """Characters (after prepare_text) that the PDF font cannot draw, in order of appearance."""
    seen: dict[str, None] = {}
    for ch in text:
        if ch != "\n" and ord(ch) not in SUPPORTED_CODEPOINTS:
            seen.setdefault(ch, None)
    return list(seen)


def prepare_fields(fields: Mapping[str, str]) -> tuple[dict[str, str], tuple[str, ...]]:
    """Prepare every field; raise PdfExportError if any character cannot be drawn."""
    prepared: dict[str, str] = {}
    notes: list[str] = []
    problems: dict[str, list[str]] = {}
    for name, value in fields.items():
        text, field_notes = prepare_text(value)
        prepared[name] = text
        notes += [n for n in field_notes if n not in notes]
        missing = unsupported_characters(text)
        if missing:
            problems[name] = missing
    if problems:
        detail = "; ".join(
            f"{name}: {' '.join(chars)} ({', '.join(f'U+{ord(c):04X}' for c in chars)})"
            for name, chars in problems.items()
        )
        raise PdfExportError(
            "The PDF font cannot display some characters, so nothing was exported (no text is "
            f"ever removed silently). {detail}. Edit them in the editor, or use the TXT "
            "download, which keeps every character."
        )
    return prepared, tuple(notes)


def markup(text: str) -> str:
    """Escape text for ReportLab paragraph markup (&, <, > printed literally)."""
    return xml_escape(text)


def safe_filename(*parts: str, extension: Literal["pdf", "txt"]) -> str:
    """ASCII file name from parts, e.g. ('Alex Rivera', 'Resume', 'ATS') -> Alex_Rivera_Resume_ATS.pdf.

    Path separators, control characters and other punctuation become underscores.
    """
    cleaned: list[str] = []
    for part in parts:
        ascii_part = unicodedata.normalize("NFKD", part or "").encode("ascii", "ignore").decode()
        ascii_part = re.sub(r"[^A-Za-z0-9-]+", "_", ascii_part).strip("_-")
        if ascii_part:
            cleaned.append(ascii_part)
    stem = "_".join(cleaned)[:80].strip("_-") or "document"
    return f"{stem}.{extension}"


# ---------------------------------------------------------------------------
# Templates
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Template:
    name_size: float
    heading_size: float
    accent: colors.Color
    contact_color: colors.Color
    rule_color: colors.Color
    upper_headings: bool
    name_in_accent: bool


BODY_SIZE = 10.5  # never shrunk to force content onto fewer pages
TEMPLATES: dict[str, Template] = {
    "ats": Template(18, 11.5, colors.black, colors.black, colors.black, True, False),
    "modern": Template(21, 12.5, colors.HexColor("#1F4E79"), colors.HexColor("#444444"),
                       colors.HexColor("#1F4E79"), False, True),
    "graduate": Template(19, 12, colors.HexColor("#222222"), colors.HexColor("#333333"),
                         colors.HexColor("#9A9A9A"), False, False),
}


def _styles(template: Template) -> dict[str, ParagraphStyle]:
    body = ParagraphStyle("Body", fontName="Vera", fontSize=BODY_SIZE, leading=BODY_SIZE * 1.35,
                          textColor=colors.black, splitLongWords=True)
    return {
        "name": ParagraphStyle("Name", parent=body, fontName="Vera-Bold", fontSize=template.name_size,
                               leading=template.name_size * 1.2,
                               textColor=template.accent if template.name_in_accent else colors.black,
                               spaceAfter=2),
        "contact": ParagraphStyle("Contact", parent=body, fontSize=9.5, leading=13,
                                  textColor=template.contact_color),
        "heading": ParagraphStyle("Heading", parent=body, fontName="Vera-Bold",
                                  fontSize=template.heading_size, leading=template.heading_size * 1.3,
                                  textColor=template.accent, spaceBefore=10, spaceAfter=1,
                                  keepWithNext=True),
        "entry": ParagraphStyle("Entry", parent=body, fontName="Vera-Bold", spaceBefore=3,
                                spaceAfter=1, keepWithNext=True),
        # bulletFontName: ReportLab would otherwise draw the bullet in (non-embedded) Helvetica.
        "bullet": ParagraphStyle("Bullet", parent=body, leftIndent=12, bulletIndent=2, spaceAfter=1.5,
                                 bulletFontName="Vera", bulletFontSize=BODY_SIZE),
        "body": ParagraphStyle("BodyLine", parent=body, spaceAfter=1.5),
    }


def _build(flowables: list[Flowable], paper: PaperSize, margin: float, title: str, subject: str) -> PdfResult:
    if paper not in PAPER_SIZES:
        raise PdfExportError("Unknown paper size.")
    buffer = io.BytesIO()  # the PDF is built in memory only
    doc = SimpleDocTemplate(
        buffer, pagesize=PAPER_SIZES[paper], leftMargin=margin, rightMargin=margin,
        topMargin=margin, bottomMargin=margin, title=title, subject=subject,
        creator="ResumeAI", author="", invariant=1,
    )
    doc.build(flowables)
    return PdfResult(data=buffer.getvalue(), page_count=doc.page, notes=())


def _line_flowables(key: str, body: str, styles: dict[str, ParagraphStyle]) -> list[Flowable]:
    items: list[Flowable] = []
    for line in body.splitlines():
        stripped = line.strip()
        if not stripped:
            items.append(Spacer(1, 4))
        elif stripped.startswith(BULLET_PREFIXES):
            items.append(Paragraph(markup(stripped[2:].strip()), styles["bullet"], bulletText="•"))
        elif key in ENTRY_SECTIONS:
            items.append(Paragraph(markup(stripped), styles["entry"]))
        else:
            items.append(Paragraph(markup(stripped), styles["body"]))
    return items


def render_resume_pdf(
    sections: Mapping[str, str],
    headings: Mapping[str, str],
    style: str,
    paper: PaperSize = "a4",
) -> PdfResult:
    """Render the given (approved) section texts as a resume PDF. No API calls.

    Exactly the given text is rendered: nothing is added except headings, and nothing is
    removed. Multi-page output is normal for long resumes; fonts are never shrunk.
    """
    if style not in TEMPLATES:
        raise PdfExportError("Unknown resume style.")
    template = TEMPLATES[style]
    styles = _styles(template)
    keys = [k for k in ordered_keys(sections, style) if sections[k].strip()]  # type: ignore[arg-type]
    prepared, notes = prepare_fields({k: sections[k] for k in keys} | {
        f"heading:{k}": headings.get(k, "") for k in keys
    })
    flowables: list[Flowable] = []
    name = ""
    for key in keys:
        body = prepared[key].strip()
        if key == "header":
            lines = [line.strip() for line in body.splitlines() if line.strip()]
            name = lines[0] if lines else ""
            flowables.append(Paragraph(markup(name), styles["name"]))
            flowables += [Paragraph(markup(line), styles["contact"]) for line in lines[1:]]
            flowables.append(Spacer(1, 4))
            continue
        heading = prepared[f"heading:{key}"].strip()
        if heading:
            text = heading.upper() if template.upper_headings else heading
            flowables.append(Paragraph(markup(text), styles["heading"]))
            rule = HRFlowable(width="100%", thickness=0.6, color=template.rule_color,
                              spaceBefore=1, spaceAfter=4)
            rule.keepWithNext = True
            flowables.append(rule)
        flowables += _line_flowables(key, body, styles)
    if not flowables:
        raise PdfExportError("The resume is empty.")
    margin = 18 * mm
    result = _build(flowables, paper, margin, title=f"{name} - Resume" if name else "Resume", subject="Resume")
    return PdfResult(result.data, result.page_count, notes)


LETTER_PARTS = ("header", "recipient", "greeting", "body", "sign_off")


def render_cover_letter_pdf(parts: Mapping[str, str], paper: PaperSize = "a4") -> PdfResult:
    """Render an (approved) cover letter: contact header, recipient, greeting, paragraphs,
    sign-off. Paragraphs are separated by blank lines in `parts["body"]`. Overflow simply
    continues on a second page; nothing is cut."""
    prepared, notes = prepare_fields({k: parts.get(k, "") for k in LETTER_PARTS})
    body = ParagraphStyle("LetterBody", fontName="Vera", fontSize=11, leading=15.5,
                          textColor=colors.black, splitLongWords=True)
    name_style = ParagraphStyle("LetterName", parent=body, fontName="Vera-Bold", fontSize=14, leading=18)
    contact = ParagraphStyle("LetterContact", parent=body, fontSize=9.5, leading=13,
                             textColor=colors.HexColor("#333333"))
    paragraph = ParagraphStyle("LetterParagraph", parent=body, spaceAfter=9)

    flowables: list[Flowable] = []
    header = [line.strip() for line in prepared["header"].splitlines() if line.strip()]
    if header:
        flowables.append(Paragraph(markup(header[0]), name_style))
        flowables += [Paragraph(markup(line), contact) for line in header[1:]]
        flowables.append(Spacer(1, 10 * mm))
    recipient = [line.strip() for line in prepared["recipient"].splitlines() if line.strip()]
    if recipient:
        flowables += [Paragraph(markup(line), body) for line in recipient]
        flowables.append(Spacer(1, 6 * mm))
    if prepared["greeting"].strip():
        flowables += [Paragraph(markup(prepared["greeting"].strip()), body), Spacer(1, 4 * mm)]
    for block in letter_paragraphs(prepared["body"]):
        flowables.append(Paragraph(markup(block), paragraph))
    sign_off = [line.strip() for line in prepared["sign_off"].splitlines() if line.strip()]
    if sign_off:
        flowables += [Spacer(1, 2 * mm), Paragraph(markup(sign_off[0]), body), Spacer(1, 8 * mm)]
        flowables += [Paragraph(markup(line), body) for line in sign_off[1:]]
    if not prepared["body"].strip():
        raise PdfExportError("The cover letter has no body text.")
    title = f"{header[0]} - Cover letter" if header else "Cover letter"
    result = _build(flowables, paper, 25 * mm, title=title, subject="Cover letter")
    return PdfResult(result.data, result.page_count, notes)
