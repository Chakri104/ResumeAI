# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the ResumeAI author
"""Generate fictional test PDFs for manually trying the PDF upload (Phase 6).

Usage:
    python scripts/make_sample_pdfs.py          # writes to outputs/sample_pdfs/

The output folder is git-ignored (outputs/ and *.pdf). All content is fictional.
No network access and no API calls.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pymupdf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from helper import load_example  # noqa: E402
from tests.pdf_fixtures import encrypted_pdf, make_pdf, two_column_pdf  # noqa: E402

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "sample_pdfs"
LINES_PER_PAGE = 45


def sample_resume_pages() -> list[str]:
    """The fictional sample resume, split into page-sized chunks so nothing overflows."""
    lines = load_example("sample_resume.txt").splitlines()
    return ["\n".join(lines[i : i + LINES_PER_PAGE]) for i in range(0, len(lines), LINES_PER_PAGE)]


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pages = sample_resume_pages()
    files = {
        "1_text_resume.pdf": make_pdf(pages),
        "2_two_column.pdf": two_column_pdf(),
        "3_scanned_image_only.pdf": make_pdf([None]),
        "4_partially_scanned.pdf": make_pdf([*pages, None]),
        "5_password_protected.pdf": encrypted_pdf(),  # password: secret
        "6_not_really_a_pdf.pdf": b"This is plain text with a .pdf name.",
        "7_too_many_pages.pdf": make_pdf(["Fictional page"] * 21),
    }
    for name, data in files.items():
        (OUTPUT_DIR / name).write_bytes(data)
        print(f"wrote {OUTPUT_DIR.relative_to(PROJECT_ROOT) / name} ({len(data):,} bytes)")
    print(f"PyMuPDF {pymupdf.__version__}; all content is fictional.")


if __name__ == "__main__":
    main()
