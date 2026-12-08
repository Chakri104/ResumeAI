# Third-party notices and licensing review

**ResumeAI is licensed under AGPL-3.0-or-later** (`LICENSE`, `NOTICE`), with "Copyright (C) 2026
the ResumeAI author". The owner decided this on 2026-12-07: keep PyMuPDF and do not migrate
to pypdf.

Reviewed 2026-12-07 from installed package metadata and the licence files shipped in each
package. This is an engineering summary, not legal advice.

## What this repository distributes

Only ResumeAI's own files: source, tests, the evaluation framework, documentation and
fictional sample data. **No third-party code, fonts or binaries are copied into the
repository.** Dependencies are installed unmodified from PyPI by `pip`, both locally and on
Streamlit Community Cloud, under their own licences. AGPL "Corresponding Source" excludes
generally available free programs used unmodified (GPLv3/AGPLv3 section 1), so the public
repository is the Corresponding Source of the deployed demo, provided the deployment runs
exactly the published commit.

## Direct runtime dependencies (`requirements.txt`)

| Package | Version | Licence | Notes |
|---|---|---|---|
| streamlit | 1.68.0 | Apache-2.0 | UI framework |
| anthropic | 2.17.0 | Apache-2.0¹ | Claude API SDK |
| pydantic | 2.14.4 | MIT | schemas and validation |
| python-dotenv | 1.2.4 | BSD-3-Clause | reads `.env` locally |
| **pymupdf** | 1.28.2 | **AGPL-3.0 or Artifex commercial** | PDF text extraction (bundles MuPDF) |
| reportlab | 5.1.3 | BSD | PDF export |
| Authlib | 1.9.11 | BSD-3-Clause | sign-in for the invite-only beta (Streamlit `st.login`) |
| cryptography | 51.0.1 | Apache-2.0 OR BSD-3-Clause | Authlib dependency, pinned (Phase 11 step 2) |
| cffi | 2.1.1 | MIT-0 | cryptography dependency, pinned |
| pycparser | 3.12 | BSD-3-Clause | cffi dependency, pinned |
| joserfc | 1.8.0 | BSD-3-Clause | Authlib dependency, pinned |
| **psycopg** | 3.3.10 | **LGPL-3.0-only** | Postgres driver for the persistent beta spending limits (Phase 11 step 2) |
| **psycopg-binary** | 3.3.10 | **LGPL-3.0-only** | psycopg's compiled implementation; bundles native libraries (see below) |

¹ Confirmed from the package's own `LICENSE` and `License: Apache-2.0` metadata. Its
`LICENSE-MIT` file notes that versions before 2.0.0 were MIT.

Development only (`requirements-dev.txt`): pytest 9.2.0 (MIT) and pip-audit 2.10.1
(Apache-2.0). GitHub Actions used in CI: `actions/checkout` and `actions/setup-python`
(MIT).

## Transitive dependencies

All other installed packages (52 in total before Phase 11, including the ones above; Phase 11
adds Authlib, joserfc, cryptography, cffi and pycparser, now pinned; psycopg is listed above) use permissive
licences: MIT, BSD-2/3-Clause, Apache-2.0, PSF-2.0, MIT-CMU (pillow), MPL-2.0 (certifi,
which is file-level copyleft and applies only if certifi's own files are modified) and the
numpy bundle (BSD-3-Clause, 0BSD, MIT, Zlib, CC0-1.0). **PyMuPDF is the only strong
copyleft dependency.** psycopg / psycopg-binary are weak copyleft (LGPL-3.0-only).

Native libraries bundled inside the psycopg-binary wheel (identified from the files in
`psycopg_binary/.dylibs` on macOS; Linux wheels bundle the same libraries): libpq (PostgreSQL
Licence), OpenSSL 3 libssl/libcrypto (Apache-2.0), MIT Kerberos libkrb5/libgssapi_krb5/libk5crypto/
libcom_err (MIT), and OpenLDAP libldap/liblber (OpenLDAP Public Licence 2.8). The wheel's
dist-info ships only psycopg's LGPL text; ResumeAI does not redistribute the wheel (it is installed
from PyPI), so these licences matter only if someone ships a bundle containing it.

## Fonts

PDF exports embed **Bitstream Vera Sans** (and Vera Sans Bold), which ship inside the
reportlab package (`reportlab/fonts/bitstream-vera-license.txt`). The Bitstream Vera licence
allows embedding and redistribution; modified versions may not use the "Bitstream" or
"Vera" names. No fonts are downloaded at runtime. Exported PDFs contain font subsets, and
the licence permits that.

## Compatibility with AGPL-3.0-or-later

| Component | Licence | Compatible with AGPLv3? | Why |
|---|---|---|---|
| PyMuPDF / MuPDF | AGPL-3.0 | yes: same licence | the reason ResumeAI is AGPL |
| streamlit, pyarrow, pydeck, opentelemetry-api, python-multipart, requests, tzdata, pip-audit | Apache-2.0 | yes (one way) | the FSF lists Apache-2.0 as compatible with GPLv3 and AGPLv3 |
| anthropic | Apache-2.0 | yes | as above |
| pydantic, pydantic-core, anyio, attrs, jiter, jsonschema, urllib3, pytest and others | MIT | yes | permissive |
| python-dotenv, reportlab, Authlib, joserfc, pycparser, starlette, uvicorn, click, pandas, numpy, idna, httpx2, jinja2, markupsafe, protobuf and others | BSD-2/3-Clause | yes | permissive |
| typing-extensions | PSF-2.0 | yes | GPL-compatible permissive licence |
| cryptography (Authlib dependency) | Apache-2.0 OR BSD-3-Clause | yes | permissive; either option is compatible |
| cffi (Authlib dependency) | MIT-0 | yes | permissive |
| psycopg, psycopg-binary | LGPL-3.0-only | yes | the LGPLv3 is GPLv3 plus extra permissions, so it combines with AGPLv3 (AGPLv3 s.13 allows linking with GPLv3 works); ResumeAI uses the unmodified library through its public API and does not redistribute it |
| libpq (in psycopg-binary) | PostgreSQL Licence | yes | permissive (BSD/MIT-like) |
| OpenSSL 3 (in psycopg-binary) | Apache-2.0 | yes (one way) | OpenSSL 3.x is Apache-2.0, which is compatible with GPLv3/AGPLv3 (the old OpenSSL licence problem applied to 1.x only) |
| MIT Kerberos (in psycopg-binary) | MIT | yes | permissive |
| OpenLDAP libldap/liblber (in psycopg-binary) | OpenLDAP Public Licence 2.8 | yes | permissive BSD-style licence; the FSF lists it as GPL-compatible |
| pillow | MIT-CMU (HPND) | yes | permissive |
| certifi | MPL-2.0 | yes | MPL-2.0 allows combination with GPL-family licences (no "Incompatible With Secondary Licenses" notice) |
| numpy bundled parts | 0BSD, Zlib, CC0-1.0 | yes | permissive or public domain |
| Bitstream Vera fonts (in reportlab) | Bitstream Vera licence | not combined with the code | the fonts are data used by reportlab, not part of ResumeAI's source. ResumeAI does not redistribute the font files; exported PDFs embed subsets, which the licence allows ("can be bundled, redistributed and sold with any software") |
| GitHub Actions (`actions/checkout`, `actions/setup-python`) | MIT | not distributed | CI only |
| Fictional samples (`examples/`, `evaluations/datasets/`) | AGPL-3.0-or-later (ResumeAI's own) | yes | written for this project; all people and organisations are fictional (enforced by `load_dataset` and tests) |

No dependency is under a licence that conflicts with AGPLv3 (for example GPL-2.0-only,
proprietary, or "non-commercial" terms). Re-check this table whenever a dependency is
added or upgraded.

### AGPL obligations in practice

- **Repository:** `LICENSE` holds the full official text, byte-identical to
  <https://www.gnu.org/licenses/agpl-3.0.txt> (SHA-256 `0d96a4ff...abcb0`). `NOTICE` and an
  `SPDX-License-Identifier: AGPL-3.0-or-later` header in every Python file carry the notice.
- **Network use (section 13):** every page shows the licence, a no-warranty statement and a
  "Source code" link (`RESUMEAI_SOURCE_URL`). Deploy only commits that are pushed to that
  public repository, unmodified.
- **Reuse by others:** anyone who modifies and hosts ResumeAI must offer their own source
  under the AGPL.

## The PyMuPDF decision (record)

Decided 2026-12-07: keep PyMuPDF and license ResumeAI as AGPL-3.0-or-later. The comparison
below is kept for reference.

### Comparison with pypdf (BSD-3-Clause, pure Python)

Measured on 2026-12-07 against fictional PDFs only: the project fixtures, plus 12 harder
scratch fixtures (line-by-line two-column layout, sidebar layout, Unicode/ligatures, a
20-page dense file, four kinds of damage and four encryption variants). pypdf 7.3.0 was
installed only in throwaway environments, with and without `cryptography` 51.0.1
(Apache-2.0 OR BSD-3-Clause). These are small synthetic files: they show behaviour, not
accuracy on real resumes.

| Aspect | PyMuPDF 1.28.2 (current) | pypdf 7.3.0 |
|---|---|---|
| Licence | AGPL-3.0 / commercial | BSD-3-Clause (MIT-compatible) |
| Plain text, accents, curly quotes, dashes | correct | correct |
| Ligatures ("fi", "ffi") | expanded to plain letters | kept as ligature glyphs (ﬁ, ﬃ): needs NFKC in the normaliser |
| Two columns, one text block per column | columns kept in order | columns kept in order |
| Two columns written line by line | **lines interleaved** across columns | default mode: left and right lines **merged on one line**; layout mode: side by side, still mixed |
| Sidebar drawn after the main text | lines interleaved | main text, then sidebar (follows drawing order) |
| Truncated file | repaired, text recovered | `PdfStreamError`, no text |
| Missing cross-reference table | repaired, text recovered | `PdfReadError`, no text |
| Garbage appended / wrong `startxref` | recovered | recovered |
| RC4 or AES-128 user password | detected | detected |
| AES-256 user password | detected | needs `cryptography`, otherwise `DependencyError` |
| AES-256 owner-only (opens without a password) | text extracted | needs `cryptography` to open |
| Time (20-page, 81k-character file) | ~0.16 s | ~0.09 s |
| Peak memory (whole process) | ~55 MB | ~31 MB (~35 MB with `cryptography`) |
| Installed size | ~58 MB (bundled C library) | small, pure Python (+ `cryptography` wheel) |
| Memory safety | C code: crashes are possible | memory-safe, but has had denial-of-service advisories (CPU and memory exhaustion) |

**Multi-column resumes are a weakness of both libraries.** Neither reliably separates
columns that are laid out line by line, which is why the app asks the user to review the
extracted text.

**Test and code impact of switching.** PyMuPDF is used in more places than the parser:

- `document_parser.py`, `pdf_worker.py` (indirectly) and `ui_service.py`
- `tests/pdf_fixtures.py` (builds test PDFs) and `tests/test_document_parser.py` (49 tests)
- `tests/test_pdf_exporter.py`, `tests/test_cover_letter.py` and `tests/test_app.py` (read
  exported PDFs)
- `evaluations/pdf_eval.py` (font embedding and reading order checks)
- `scripts/make_sample_pdfs.py`

A switch needs new fixtures (for example built with ReportLab) and a pypdf-based reader
for the export checks. Some error categories would also change: damaged files that
PyMuPDF repairs would become "could not be opened". Estimated effort: a focused phase of
its own, with all PDF tests re-validated.

**Security.** Switching does not remove the risk of parsing untrusted files. The worker
process, the limits and the disabled public uploads should stay in place either way.

### Options considered

1. **Keep PyMuPDF and use AGPL-3.0-or-later.** **Chosen.**
2. Switch to pypdf and use MIT. Not chosen: it needs a parser and test rewrite, and damaged
   files would be handled worse.
3. Remove PDF upload. Not chosen.
4. Artifex commercial licence. Not realistic for a personal project.

## Licence texts

- ResumeAI: `LICENSE` (AGPL-3.0) and `NOTICE`.
- PyMuPDF: AGPL-3.0, see <https://github.com/pymupdf/PyMuPDF>.
- Each installed package ships its own licence in its `*.dist-info/licenses/` folder.
- Bitstream Vera: `reportlab/fonts/bitstream-vera-license.txt` inside the installed
  reportlab package.
