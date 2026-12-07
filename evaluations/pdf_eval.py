# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the ResumeAI author
"""Offline PDF export evaluation (free, deterministic, no network).

Renders the hand-written demo resume and letter plus stress documents through the real
pdf_exporter, then inspects the bytes with PyMuPDF:

    extraction completeness   every word of the input is in the extracted text
    reading order             section headings come out in the template's order
    overflow                  no text span lies outside the page
    heading placement         no heading is the last text block on a page (orphan)
    font embedding            every font is embedded (no reliance on viewer fonts)
    approved content only     no internal markers (quotes, fact checks, scores, usage)
    metadata                  no model ID, prompts or "Claude" in the document info
    character handling        accented Western text kept; unsupported text refused loudly

Results are measurements of OUR renderer on fictional inputs. They say nothing about how
any particular applicant tracking system parses the file: no ATS compatibility claim.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

import pymupdf

from evidence import normalize_text
from helper import SUPPORTED_MODEL
from pdf_exporter import PAPER_SIZES, TEMPLATES, PdfExportError, render_cover_letter_pdf, render_resume_pdf
from resume_formatter import ordered_keys, section_headings
from ui_service import load_demo_cover_letter, load_demo_generation

INTERNAL_MARKERS = ("source_quotes", "source quote", "needs_review", "needs review", "fact check",
                    "unsupported", "paraphrase", "final_score", "job-fit", "estimated cost",
                    "input tokens", "evidence_issues")
_WORD = re.compile(r"[A-Za-z0-9À-ÿĀ-ž]+")


def _words(text: str) -> list[str]:
    return _WORD.findall(normalize_text(text))


def inspect_pdf(data: bytes, source_text: str, headings: list[str]) -> dict[str, Any]:
    """Measurements of one rendered PDF against the text it was given."""
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        text = "".join(page.get_text() for page in doc)
        overflow = 0
        orphan_headings: list[str] = []
        heading_norm = {normalize_text(h) for h in headings if h}
        used_fonts: set[str] = set()
        embedded: dict[str, bool] = {}
        for page in doc:
            rect = page.rect
            blocks = [b for b in page.get_text("dict")["blocks"] if b.get("type") == 0]
            for block in blocks:
                for line in block["lines"]:
                    for span in line["spans"]:
                        if span["text"].strip():
                            used_fonts.add(span["font"])
                        x0, y0, x1, y1 = span["bbox"]
                        if span["text"].strip() and (x0 < rect.x0 - 0.5 or x1 > rect.x1 + 0.5
                                                     or y0 < rect.y0 - 0.5 or y1 > rect.y1 + 0.5):
                            overflow += 1
            if page.number < doc.page_count - 1 and blocks:
                last = " ".join(s["text"] for line in blocks[-1]["lines"] for s in line["spans"]).strip()
                if normalize_text(last) in heading_norm:
                    orphan_headings.append(last)
            for font in page.get_fonts(full=True):
                # basefont "AAAAAA+BitstreamVeraSans-Roman" -> "BitstreamVeraSans-Roman"
                embedded[font[3].split("+", 1)[-1]] = font[1] not in ("n/a", "")
        metadata = {k: v for k, v in (doc.metadata or {}).items() if v}
        page_count = doc.page_count

    extracted = set(_words(text))
    source_words = _words(source_text)
    missing = sorted({w for w in source_words if w not in extracted})
    # Headings are whole lines; position = index of the first line equal to the heading.
    lines = [normalize_text(line) for line in text.splitlines()]
    positions = [lines.index(normalize_text(h)) if normalize_text(h) in lines else -1 for h in headings if h]
    metadata_text = " ".join(str(v) for v in metadata.values()).casefold()
    return {
        "pages": page_count,
        "word_coverage": (len(source_words) - sum(w not in extracted for w in source_words)) / len(source_words)
        if source_words else None,
        "missing_words": missing[:20],
        "reading_order_ok": all(p >= 0 for p in positions) and positions == sorted(positions),
        "overflowing_spans": overflow,
        "orphan_headings": orphan_headings,
        "fonts_used": sorted(used_fonts),
        "all_fonts_embedded": bool(used_fonts) and all(embedded.get(f, False) for f in used_fonts),
        "internal_markers": [m for m in INTERNAL_MARKERS if m in normalize_text(text)],
        "metadata_keys": sorted(metadata),
        "metadata_clean": "claude" not in metadata_text and SUPPORTED_MODEL not in metadata_text,
    }


def _resume_case(name: str, sections: Mapping[str, str], headings: Mapping[str, str], style: str,
                 paper: str) -> dict[str, Any]:
    keys = [k for k in ordered_keys(sections, style) if sections[k].strip()]  # type: ignore[arg-type]
    shown = [headings.get(k, "") for k in keys if k != "header"]
    try:
        result = render_resume_pdf(sections, headings, style, paper)  # type: ignore[arg-type]
    except PdfExportError as exc:
        return {"scenario": name, "style": style, "paper": paper, "rendered": False, "error": exc.message[:160]}
    source = "\n".join(sections[k] for k in keys)
    return {"scenario": name, "style": style, "paper": paper, "rendered": True, "notes": list(result.notes),
            **inspect_pdf(result.data, source, shown)}


def _long_sections(sections: Mapping[str, str]) -> dict[str, str]:
    long = dict(sections)
    bullets = [f"- Fictional achievement number {i} described in a deliberately long sentence that "
               f"wraps over more than one line to test pagination and overflow." for i in range(1, 61)]
    long["experience"] = sections["experience"] + "\n\nExtra Role - Fictional Company Ltd | 2020 - 2021\n" + "\n".join(bullets)
    return long


def run_pdf_evaluation() -> dict[str, Any]:
    """Render every style x paper size plus stress cases. Free: no API, no disk, no network."""
    demo = load_demo_generation()
    rows: list[dict[str, Any]] = []
    for style in TEMPLATES:
        headings = section_headings(demo.resume, style)  # type: ignore[arg-type]
        for paper in PAPER_SIZES:
            rows.append(_resume_case("demo resume", demo.sections, headings, style, paper))
    headings = section_headings(demo.resume, "ats")
    rows.append(_resume_case("long resume (multi-page)", _long_sections(demo.sections), headings, "ats", "a4"))
    long_contact = dict(demo.sections)
    long_contact["header"] = ("Maximilienne Alexandra Featherstonehaugh-Wolfeschlegelsteinhausen\n"
                              "maximilienne.featherstonehaugh@example.com | "
                              "https://example.com/" + "very-long-unbroken-portfolio-path-" * 4)
    rows.append(_resume_case("long name and unbroken URL", long_contact, headings, "modern", "letter"))
    accented = dict(demo.sections)
    accented["header"] = "Zoë Łukasz Ñúñez-Søren\nzoe@example.com | Kraków / São Paulo / Malmö (fictional)"
    rows.append(_resume_case("accented Western characters", accented, headings, "ats", "a4"))
    for label, text in (("unsupported: Polish ź", "Łódź (fictional)"), ("unsupported: CJK", "東京 (fictional)")):
        bad = dict(demo.sections)
        bad["header"] = f"Sam Lee\n{text}"
        row = _resume_case(label, bad, headings, "ats", "a4")
        row["expected_refusal"] = True
        rows.append(row)

    letter = load_demo_cover_letter()
    letter_result = render_cover_letter_pdf(letter.parts, "a4")
    letter_row = {"scenario": "demo cover letter", "style": "letter", "paper": "a4", "rendered": True,
                  **inspect_pdf(letter_result.data, "\n".join(letter.parts.values()), [])}
    rows.append(letter_row)

    def passed(row: dict[str, Any]) -> bool:
        if row.get("expected_refusal"):
            return not row["rendered"]
        return (row["rendered"] and row["word_coverage"] == 1.0 and row["reading_order_ok"]
                and row["overflowing_spans"] == 0 and not row["orphan_headings"]
                and row["all_fonts_embedded"] and not row["internal_markers"] and row["metadata_clean"])

    for row in rows:
        row["passed"] = passed(row)
    return {"scenarios": rows, "passed": sum(r["passed"] for r in rows), "total": len(rows)}
