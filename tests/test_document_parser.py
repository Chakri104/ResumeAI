# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the ResumeAI author
"""Tests for document_parser.py: validation, safe opening, extraction and limits.

Every PDF is fictional and generated in memory (tests/pdf_fixtures.py). No API access.
"""

from __future__ import annotations

from typing import Any

import pymupdf
import pytest

import document_parser as dp
import ui_service as svc
from document_parser import DocumentError, ParserLimits, extract_pdf_text
from tests.pdf_fixtures import (
    RESUME_PAGE_1,
    RESUME_PAGE_2,
    RESUME_PAGE_3,
    encrypted_pdf,
    make_pdf,
    pdf_with_attachment,
    two_column_pdf,
)

ONE_PAGE = make_pdf([RESUME_PAGE_1])
THREE_PAGES = make_pdf([RESUME_PAGE_1, RESUME_PAGE_2, RESUME_PAGE_3])


def error_kind(data: bytes, limits: ParserLimits = ParserLimits()) -> str:
    with pytest.raises(DocumentError) as info:
        extract_pdf_text(data, "resume.pdf", limits)
    return info.value.kind


# --- Valid documents ------------------------------------------------------------------
def test_single_page_pdf() -> None:
    result = extract_pdf_text(ONE_PAGE, "resume.pdf")
    assert result.text == RESUME_PAGE_1
    info = result.info
    assert (info.filename, info.page_count, info.size_bytes) == ("resume.pdf", 1, len(ONE_PAGE))
    assert info.char_count == len(result.text)
    assert info.warnings == () and info.empty_pages == () and not info.repaired
    assert info.status == "Text extracted"


def test_multi_page_pdf_keeps_page_order() -> None:
    result = extract_pdf_text(THREE_PAGES, "resume.pdf")
    assert result.info.page_count == 3
    assert result.text == "\n\n".join([RESUME_PAGE_1, RESUME_PAGE_2, RESUME_PAGE_3])
    text = result.text
    assert text.index("ALEX RIVERA") < text.index("EDUCATION") < text.index("PROJECTS")


def test_two_columns_are_not_interleaved() -> None:
    text = extract_pdf_text(two_column_pdf()).text
    assert "EXPERIENCE\nData intern at Northwind\nBuilt dashboards" in text
    assert "SKILLS\nPython, SQL\nGit" in text


def test_info_contains_no_document_text() -> None:
    info = extract_pdf_text(ONE_PAGE, "resume.pdf").info
    assert "ALEX" not in repr(info)


def test_fingerprint_identifies_the_file() -> None:
    first = extract_pdf_text(ONE_PAGE).info.fingerprint
    assert first == dp.document_fingerprint(ONE_PAGE) == extract_pdf_text(ONE_PAGE).info.fingerprint
    assert first != extract_pdf_text(THREE_PAGES).info.fingerprint


def test_owner_password_only_pdf_opens() -> None:
    # Permission-only encryption (no password needed to open) is readable.
    result = extract_pdf_text(encrypted_pdf(user_password=""), "resume.pdf")
    assert "ALEX RIVERA" in result.text


def test_attachments_are_ignored_with_warning() -> None:
    result = extract_pdf_text(pdf_with_attachment())
    assert "fictional attachment" not in result.text
    assert any("attached file" in w for w in result.info.warnings)


# --- Invalid documents ---------------------------------------------------------------
def test_empty_file() -> None:
    assert error_kind(b"") == "empty_file"


@pytest.mark.parametrize("data", [b"hello world, not a pdf", b"\x89PNG\r\n\x1a\n" + b"0" * 100,
                                  b"PK\x03\x04 a zip or docx file"])
def test_invalid_signature_is_rejected_whatever_the_name(data: bytes) -> None:
    assert error_kind(data) == "not_pdf"


def test_corrupted_pdf() -> None:
    assert error_kind(b"%PDF-1.7\n this is not a real pdf body \x00\x01") == "corrupted"


def test_password_protected_pdf() -> None:
    assert error_kind(encrypted_pdf()) == "encrypted"


def test_oversized_file_rejected_before_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    def must_not_open(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("oversized files must not be parsed")

    monkeypatch.setattr(pymupdf, "open", must_not_open)
    assert error_kind(ONE_PAGE, ParserLimits(max_file_bytes=len(ONE_PAGE) - 1)) == "too_large"
    assert error_kind(b"%PDF-" + b"0" * (10 * 1024 * 1024)) == "too_large"  # default 10 MB


def test_too_many_pages() -> None:
    assert error_kind(THREE_PAGES, ParserLimits(max_pages=2)) == "too_many_pages"
    assert error_kind(make_pdf(["x"] * 21)) == "too_many_pages"  # default 20


def test_image_only_pdf_is_reported_as_scanned() -> None:
    with pytest.raises(DocumentError) as info:
        extract_pdf_text(make_pdf([None, None]))
    assert info.value.kind == "no_text"
    assert "scanned" in info.value.message and "paste" in info.value.message


def test_blank_pdf_has_no_text() -> None:
    with pytest.raises(DocumentError) as info:
        extract_pdf_text(make_pdf([""]))
    assert info.value.kind == "no_text" and "scanned" not in info.value.message


def test_partially_extractable_pdf_warns_about_missing_pages() -> None:
    result = extract_pdf_text(make_pdf([RESUME_PAGE_1, None, RESUME_PAGE_3]))
    assert result.info.empty_pages == (2,)
    assert result.info.is_partial and result.info.status == "Partially extracted"
    assert any("page(s) 2 of 3" in w for w in result.info.warnings)
    assert "PROJECTS" in result.text


def test_truncated_pdf_is_repaired_with_warning() -> None:
    damaged = THREE_PAGES[: int(len(THREE_PAGES) * 0.9)]
    try:
        result = extract_pdf_text(damaged)
    except DocumentError as exc:  # MuPDF may also refuse it outright; both are safe
        assert exc.kind in {"corrupted", "no_text"}
        return
    assert result.info.repaired
    assert any("repaired" in w for w in result.info.warnings)


# --- Text limits: never silently truncated ----------------------------------------------
def test_text_over_analysis_limit_is_returned_whole_with_warning() -> None:
    result = extract_pdf_text(THREE_PAGES, limits=ParserLimits(analysis_char_limit=50))
    assert result.info.char_count > 50
    assert result.text.endswith("Resume matcher written in Python")  # nothing cut
    assert any("analysis accepts at most 50" in w for w in result.info.warnings)


def test_text_over_hard_cap_is_rejected_not_truncated() -> None:
    assert error_kind(THREE_PAGES, ParserLimits(max_text_chars=100)) == "too_much_text"


def test_service_limits_use_backend_resume_limit() -> None:
    assert svc.PDF_LIMITS.analysis_char_limit == svc.MAX_RESUME_CHARS == 30_000
    assert svc.PDF_LIMITS.max_file_bytes == 10 * 1024 * 1024 and svc.PDF_LIMITS.max_pages == 20
    assert svc.RESUME_EDITOR_MAX_CHARS > svc.MAX_RESUME_CHARS


# --- Resource cleanup and unexpected failures ------------------------------------------
class SpyDocument:
    """Wraps a real document and records whether close() was called."""

    instances: list[SpyDocument] = []

    def __init__(self, real: pymupdf.Document, fail_on_pages: bool) -> None:
        self.real, self.fail_on_pages, self.closed = real, fail_on_pages, False
        SpyDocument.instances.append(self)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.real, name)

    def __iter__(self) -> Any:
        if self.fail_on_pages:
            raise RuntimeError("SECRET page content in an internal error")
        return iter(self.real)

    def close(self) -> None:
        self.closed = True
        self.real.close()


@pytest.fixture
def spy_open(monkeypatch: pytest.MonkeyPatch) -> Any:
    real_open = pymupdf.open
    SpyDocument.instances = []

    def install(fail_on_pages: bool = False) -> None:
        monkeypatch.setattr(
            pymupdf, "open", lambda *a, **k: SpyDocument(real_open(*a, **k), fail_on_pages)
        )

    return install


def test_document_closed_after_success(spy_open: Any) -> None:
    spy_open()
    extract_pdf_text(ONE_PAGE)
    assert [d.closed for d in SpyDocument.instances] == [True]


@pytest.mark.parametrize(
    ("data", "limits", "kind"),
    [
        (encrypted_pdf(), ParserLimits(), "encrypted"),
        (THREE_PAGES, ParserLimits(max_pages=1), "too_many_pages"),
        (THREE_PAGES, ParserLimits(max_text_chars=60), "too_much_text"),
        (make_pdf([None]), ParserLimits(), "no_text"),
    ],
)
def test_document_closed_after_errors(spy_open: Any, data: bytes, limits: ParserLimits, kind: str) -> None:
    spy_open()
    assert error_kind(data, limits) == kind
    assert [d.closed for d in SpyDocument.instances] == [True]


def test_unexpected_failure_is_generic_and_closes_document(
    spy_open: Any, caplog: pytest.LogCaptureFixture
) -> None:
    spy_open(fail_on_pages=True)
    with pytest.raises(DocumentError) as info:
        extract_pdf_text(ONE_PAGE, "resume.pdf")
    assert info.value.kind == "unexpected"
    assert "SECRET" not in info.value.message and "SECRET" not in caplog.text
    assert [d.closed for d in SpyDocument.instances] == [True]


def test_one_unreadable_page_does_not_lose_the_others(monkeypatch: pytest.MonkeyPatch) -> None:
    real = dp.extract_page_text

    def flaky(page: pymupdf.Page) -> str:
        if page.number == 1:
            raise RuntimeError("broken page stream")
        return real(page)

    monkeypatch.setattr(dp, "extract_page_text", flaky)
    result = extract_pdf_text(THREE_PAGES)
    assert "ALEX RIVERA" in result.text and "PROJECTS" in result.text
    assert "EDUCATION" not in result.text
    assert any("could not be read" in w for w in result.info.warnings)


# --- Helpers -------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        ("resume.pdf", "resume.pdf"),
        ("../../etc/passwd.pdf", "passwd.pdf"),
        ("C:\\Users\\Alex\\My CV.pdf", "My CV.pdf"),
        ("[click](x).pdf", "_click_(x).pdf"),
        ("a/b/[click](http://x).pdf", "x).pdf"),  # "/" always means a folder
        ("cv\x00\n<script>.pdf", "cv_script_.pdf"),
        ("", "resume.pdf"),
        (None, "resume.pdf"),
        ("...", "resume.pdf"),
    ],
)
def test_sanitize_filename(raw: str | None, clean: str) -> None:
    assert dp.sanitize_filename(raw) == clean


def test_sanitize_filename_limits_length_and_keeps_extension() -> None:
    name = dp.sanitize_filename("a" * 300 + ".pdf")
    assert len(name) <= dp.MAX_FILENAME_CHARS and name.endswith(".pdf")


def test_normalize_text_keeps_line_breaks_and_tidies_spaces() -> None:
    raw = "  ALEX\u00a0RIVERA \t \r\nPython\u200b,  SQL\x07\n\n\n\nGit-\u00adhub  \n"
    assert dp.normalize_text(raw) == "ALEX RIVERA\nPython, SQL\n\nGit-hub"


def test_ligatures_are_expanded() -> None:
    text = extract_pdf_text(make_pdf(["Certified profile"])).text
    assert "Certified profile" in text


# --- Service wrapper ------------------------------------------------------------------
def test_extract_resume_pdf_success() -> None:
    outcome = svc.extract_resume_pdf(ONE_PAGE, "resume.pdf")
    assert outcome.error is None and outcome.result is not None
    assert outcome.result.text == RESUME_PAGE_1


@pytest.mark.parametrize(
    ("data", "title", "severity"),
    [
        (b"", "Empty file", "error"),
        (b"plain text", "Not a PDF", "error"),
        (encrypted_pdf(), "Password-protected PDF", "error"),
        (make_pdf([None]), "No text found", "warning"),
    ],
)
def test_extract_resume_pdf_errors_never_raise(data: bytes, title: str, severity: str) -> None:
    outcome = svc.extract_resume_pdf(data, "resume.pdf")
    assert outcome.result is None and outcome.error is not None
    assert (outcome.error.title, outcome.error.severity) == (title, severity)


@pytest.mark.parametrize(("size", "text"), [(512, "512 B"), (2048, "2 KB"), (3 * 1024 * 1024, "3.0 MB")])
def test_format_file_size(size: int, text: str) -> None:
    assert svc.format_file_size(size) == text
