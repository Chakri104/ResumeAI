# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the ResumeAI author
"""PDF text extraction for uploaded resumes (Phase 6).

Turns the bytes of an uploaded PDF into plain text that the user reviews and edits
before analysis. Independent of Streamlit and Anthropic: no UI code, no API calls,
so it costs nothing and can be tested with plain pytest.

Pipeline
--------
validate_pdf_bytes()  size, emptiness and the %PDF- signature (content, not file name)
open_pdf()            opens the bytes IN MEMORY; rejects corrupted and password-protected
                      files; always closes the document, even after an error
extract_page_text()   one page: text blocks in reading order, images ignored
normalize_text()      tidy whitespace, keep line breaks
extract_pdf_text()    runs the steps above and returns an ExtractionResult, or raises
                      DocumentError with a safe, user-facing message

Safety
------
* Bytes are never written to disk; nothing here logs document text or file names.
* Only text is read. Embedded JavaScript is never enabled (PyMuPDF does not turn on
  MuPDF's JavaScript engine), links are not followed and attachments are not opened.
* Limits (ParserLimits) bound file size, page count and extracted text. Text is never
  silently truncated: too much text is an error, and text over the analysis limit is
  returned with a warning so the user can shorten it.
* Parsing untrusted PDFs still runs MuPDF's C code in this process. See README
  "Remaining risks" before deploying publicly.

PyMuPDF is licensed AGPL-3.0 (or Artifex commercial licence); see README.
"""

from __future__ import annotations

import hashlib
import logging
import re
import unicodedata
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Literal

import pymupdf

logger = logging.getLogger(__name__)

# MuPDF prints parser warnings and errors to stderr by default. Keep them out of the
# console: they are not useful to users and we report problems through DocumentError.
pymupdf.TOOLS.mupdf_display_errors(False)
pymupdf.TOOLS.mupdf_display_warnings(False)

PDF_SIGNATURE = b"%PDF-"
SIGNATURE_SEARCH_BYTES = 1024  # the PDF spec allows the header within the first 1 KB
DEFAULT_FILENAME = "resume.pdf"
MAX_FILENAME_CHARS = 100

# Text-block flags: the PyMuPDF defaults for "blocks", minus ligature preservation, so
# typographic ligatures such as "ﬁ" become the plain letters "fi". Images are excluded.
TEXT_FLAGS = pymupdf.TEXTFLAGS_BLOCKS & ~pymupdf.TEXT_PRESERVE_LIGATURES
IMAGE_BLOCK = 1  # block type for images in get_text("blocks")

ErrorKind = Literal[
    "empty_file", "too_large", "not_pdf", "corrupted", "encrypted",
    "too_many_pages", "no_text", "too_much_text", "unexpected",
]


@dataclass(frozen=True)
class ParserLimits:
    """Configurable limits. Defaults suit resumes.

    max_text_chars is a hard safety cap on extracted text (larger documents are
    rejected, never truncated). analysis_char_limit, if set, only adds a warning when
    the text is longer than the analysis accepts, so the user can edit it down.
    """

    max_file_bytes: int = 10 * 1024 * 1024  # 10 MB
    max_pages: int = 20
    max_text_chars: int = 100_000
    analysis_char_limit: int | None = None


class DocumentError(Exception):
    """A PDF that cannot be used. `message` is safe to show (no document content)."""

    def __init__(self, kind: ErrorKind, message: str) -> None:
        super().__init__(message)
        self.kind: ErrorKind = kind
        self.message = message


@dataclass(frozen=True)
class DocumentInfo:
    """Metadata about an extracted document. Holds no document text."""

    filename: str
    size_bytes: int
    page_count: int
    char_count: int
    fingerprint: str
    empty_pages: tuple[int, ...]  # 1-based numbers of pages with no extractable text
    repaired: bool                # MuPDF had to repair a damaged file
    warnings: tuple[str, ...]

    @property
    def is_partial(self) -> bool:
        return bool(self.empty_pages) or self.repaired

    @property
    def status(self) -> str:
        return "Partially extracted" if self.is_partial else "Text extracted"


@dataclass(frozen=True)
class ExtractionResult:
    info: DocumentInfo
    text: str


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
_UNSAFE_FILENAME_CHARS = re.compile(r"[^\w .()\-]")


def sanitize_filename(name: str | None) -> str:
    """A display-safe file name: no folders, control or markup characters, bounded length."""
    if not name:
        return DEFAULT_FILENAME
    base = re.split(r"[\\/]", name)[-1]  # drop any folder part, Windows or POSIX
    base = unicodedata.normalize("NFKC", base)
    base = "".join(ch for ch in base if unicodedata.category(ch)[0] != "C")
    base = _UNSAFE_FILENAME_CHARS.sub("_", base)
    base = re.sub(r"\s+", " ", base).strip(" .")
    if len(base) > MAX_FILENAME_CHARS:
        stem, dot, ext = base.rpartition(".")
        base = (stem[: MAX_FILENAME_CHARS - len(ext) - 1] + dot + ext) if dot and len(ext) <= 5 \
            else base[:MAX_FILENAME_CHARS]
    return base or DEFAULT_FILENAME


def document_fingerprint(data: bytes) -> str:
    """A short SHA-256 of the file bytes: identical files share it, any change alters it."""
    return hashlib.sha256(data).hexdigest()[:16]


_INVISIBLE = re.compile("[­​‌‍⁠﻿]")  # soft hyphen, zero-width
_HORIZONTAL_SPACE = re.compile(r"[^\S\n]+")                          # any whitespace except \n
_EXTRA_BLANK_LINES = re.compile(r"\n{3,}")


def normalize_text(text: str) -> str:
    """Tidy extracted text while keeping meaningful line breaks.

    Unifies line endings, removes invisible and control characters, turns tabs and
    unusual spaces into single spaces, trims each line and allows at most one blank
    line in a row. Letters and punctuation are left unchanged.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _INVISIBLE.sub("", text)
    text = _HORIZONTAL_SPACE.sub(" ", text)
    text = "".join(ch for ch in text if ch == "\n" or unicodedata.category(ch) != "Cc")
    text = "\n".join(line.strip() for line in text.split("\n"))
    return _EXTRA_BLANK_LINES.sub("\n\n", text).strip()


def format_pages(pages: tuple[int, ...]) -> str:
    return ", ".join(str(p) for p in pages)


# ---------------------------------------------------------------------------
# Validation, opening and extraction
# ---------------------------------------------------------------------------
def validate_pdf_bytes(data: bytes, limits: ParserLimits = ParserLimits()) -> None:
    """Check the bytes before parsing: not empty, not too big, really a PDF."""
    if not data:
        raise DocumentError("empty_file", "The uploaded file is empty.")
    if len(data) > limits.max_file_bytes:
        raise DocumentError(
            "too_large",
            f"The file is {len(data) / 1_048_576:.1f} MB; the limit is "
            f"{limits.max_file_bytes / 1_048_576:.0f} MB.",
        )
    if PDF_SIGNATURE not in data[:SIGNATURE_SEARCH_BYTES]:
        raise DocumentError(
            "not_pdf",
            "This file is not a PDF (its content does not start like a PDF), even if "
            "its name ends in .pdf.",
        )


@contextmanager
def open_pdf(data: bytes, limits: ParserLimits = ParserLimits()) -> Iterator[pymupdf.Document]:
    """Open PDF bytes in memory and always close the document afterwards.

    Raises DocumentError for corrupted, password-protected or over-long documents.
    """
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except pymupdf.EmptyFileError:
        raise DocumentError("empty_file", "The uploaded file is empty.") from None
    except Exception:  # noqa: BLE001 - MuPDF raises several types for unreadable files
        raise DocumentError(
            "corrupted", "The PDF is damaged or not a valid PDF and could not be opened."
        ) from None
    try:
        if doc.needs_pass:
            raise DocumentError(
                "encrypted",
                "The PDF is password-protected. Save an unprotected copy, or paste the "
                "resume text instead.",
            )
        if doc.page_count == 0:
            raise DocumentError("corrupted", "The PDF has no pages.")
        if doc.page_count > limits.max_pages:
            raise DocumentError(
                "too_many_pages",
                f"The PDF has {doc.page_count} pages; the limit is {limits.max_pages}. "
                "Upload only the resume pages.",
            )
        yield doc
    finally:
        doc.close()


def extract_page_text(page: pymupdf.Page) -> str:
    """Text of one page in a reasonable reading order.

    PyMuPDF groups text into blocks (paragraphs or columns). Sorting whole blocks top
    to bottom, then left to right, keeps each column together instead of mixing the
    lines of side-by-side columns. Image blocks are skipped.
    """
    blocks = page.get_text("blocks", sort=True, flags=TEXT_FLAGS)
    return "\n".join(block[4] for block in blocks if block[6] != IMAGE_BLOCK)


def _page_has_images(page: pymupdf.Page) -> bool:
    try:
        return bool(page.get_images(full=False))
    except Exception:  # noqa: BLE001 - only used to choose a message
        return False


def extract_pdf_text(
    data: bytes, filename: str | None = None, limits: ParserLimits = ParserLimits()
) -> ExtractionResult:
    """Validate and extract a PDF. Returns an ExtractionResult or raises DocumentError.

    Any other failure is reported as DocumentError("unexpected") with a generic message;
    only the exception type is logged, never its text (it could quote the document).
    """
    try:
        return _extract(data, sanitize_filename(filename), limits)
    except DocumentError:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.warning("Unexpected PDF parsing failure: %s", type(exc).__name__)
        raise DocumentError(
            "unexpected", "The PDF could not be processed. Try another file or paste the text."
        ) from None


def _extract(data: bytes, filename: str, limits: ParserLimits) -> ExtractionResult:
    validate_pdf_bytes(data, limits)
    page_texts: list[str] = []
    empty_pages: list[int] = []
    unreadable_pages: list[int] = []
    image_pages = 0
    total_chars = 0

    with open_pdf(data, limits) as doc:
        page_count = doc.page_count
        repaired = bool(doc.is_repaired)
        attachments = doc.embfile_count()  # counted only; never opened
        for number, page in enumerate(doc, start=1):
            try:
                text = normalize_text(extract_page_text(page))
            except Exception:  # noqa: BLE001 - one bad page must not lose the others
                unreadable_pages.append(number)
                text = ""
            if not text:
                empty_pages.append(number)
                image_pages += _page_has_images(page)
                continue
            total_chars += len(text)
            if total_chars > limits.max_text_chars:
                raise DocumentError(
                    "too_much_text",
                    f"The PDF contains more than {limits.max_text_chars:,} characters of "
                    "text, far more than a resume. Upload only the resume, or paste the "
                    "relevant part.",
                )
            page_texts.append(text)

    text = "\n\n".join(page_texts)
    if not text:
        if image_pages:
            message = (
                "No text could be extracted: the PDF looks scanned or image-only. Text "
                "recognition (OCR) is not supported yet. Upload a text-based PDF (for "
                "example, exported from Word or Google Docs) or paste your resume text."
            )
        else:
            message = (
                "No text could be extracted from this PDF. Upload a text-based PDF or "
                "paste your resume text."
            )
        raise DocumentError("no_text", message)

    warnings: list[str] = []
    if empty_pages:
        warnings.append(
            f"No text was found on page(s) {format_pages(tuple(empty_pages))} of {page_count}. "
            "They may be scanned images or blank; anything on them is missing below. "
            "Add it by hand if it matters."
        )
    if unreadable_pages:
        warnings.append(f"Page(s) {format_pages(tuple(unreadable_pages))} could not be read.")
    if repaired:
        warnings.append(
            "The file was damaged and had to be repaired while opening. Some text may "
            "be missing or out of order."
        )
    undecoded = text.count("�")
    if undecoded:
        warnings.append(
            f"{undecoded} character(s) could not be decoded (usually unusual or embedded "
            "fonts) and appear as �. Check those spots."
        )
    if attachments:
        warnings.append(f"The PDF contains {attachments} attached file(s); they were ignored.")
    if limits.analysis_char_limit is not None and len(text) > limits.analysis_char_limit:
        warnings.append(
            f"The extracted text has {len(text):,} characters, but analysis accepts at most "
            f"{limits.analysis_char_limit:,}. Shorten it in the editor before analysing; "
            "nothing was cut automatically."
        )

    info = DocumentInfo(
        filename=filename,
        size_bytes=len(data),
        page_count=page_count,
        char_count=len(text),
        fingerprint=document_fingerprint(data),
        empty_pages=tuple(empty_pages),
        repaired=repaired,
        warnings=tuple(warnings),
    )
    return ExtractionResult(info=info, text=text)
