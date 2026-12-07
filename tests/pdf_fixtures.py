# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the ResumeAI author
"""Small fictional PDFs generated in memory for tests (no files on disk, no real people)."""

from __future__ import annotations

import pymupdf

RESUME_PAGE_1 = (
    "ALEX RIVERA\n"
    "Junior Data Engineer\n"
    "Python, SQL, pandas and Git.\n"
    "Built ETL pipelines during an internship at Northwind Analytics."
)
RESUME_PAGE_2 = "EDUCATION\nBSc Computer Science, Example University"
RESUME_PAGE_3 = "PROJECTS\nResume matcher written in Python"


def make_pdf(pages: list[str | None], **save_options: object) -> bytes:
    """A PDF with one page per item: text, "" for a blank page, None for an image-only page."""
    doc = pymupdf.open()
    try:
        for text in pages:
            page = doc.new_page()
            if text is None:
                _insert_image(page)
            elif text:
                page.insert_textbox(pymupdf.Rect(72, 72, 520, 770), text, fontsize=11)
        return doc.tobytes(**save_options)
    finally:
        doc.close()


def _insert_image(page: pymupdf.Page) -> None:
    """Simulate a scanned page: a picture covering the page, no text layer."""
    pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 40, 40), False)
    pixmap.clear_with(180)
    page.insert_image(page.rect, pixmap=pixmap)


def two_column_pdf() -> bytes:
    doc = pymupdf.open()
    try:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(72, 72, 280, 300), "EXPERIENCE\nData intern at Northwind\nBuilt dashboards")
        page.insert_textbox(pymupdf.Rect(320, 72, 540, 300), "SKILLS\nPython, SQL\nGit")
        return doc.tobytes()
    finally:
        doc.close()


def encrypted_pdf(user_password: str = "secret", owner_password: str = "owner") -> bytes:
    return make_pdf(
        [RESUME_PAGE_1],
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        user_pw=user_password,
        owner_pw=owner_password,
    )


def pdf_with_attachment() -> bytes:
    doc = pymupdf.open()
    try:
        doc.new_page().insert_textbox(pymupdf.Rect(72, 72, 520, 770), RESUME_PAGE_1)
        doc.embfile_add("notes.txt", b"fictional attachment")
        return doc.tobytes()
    finally:
        doc.close()
