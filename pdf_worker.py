# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the ResumeAI author
"""Parse an untrusted PDF in a separate, resource-limited process (Phase 10).

    parent (Streamlit)                          child: python pdf_worker.py
    ------------------                          -------------------------------------
    extract_pdf_isolated(data)  -- stdin --->   import parser, then set limits:
      minimal environment (no API key)            CPU seconds, address space (Linux),
      wall-clock timeout, kill on expiry          no file writes, no new processes
      <--- stdout: one JSON result ---          extract_pdf_text(data) -> JSON

What this protects: a crash, hang or memory blow-up inside MuPDF's C code ends the
CHILD, not the web server, and the child never sees the API key.

What it does NOT do: it is not a security sandbox. The child runs as the same user,
can read the same files, and network access is not blocked (that needs OS-level
sandboxing, e.g. a container with no network). The memory limit is enforced on Linux
only; macOS ignores RLIMIT_AS. Windows has no `resource` module, so only the timeout
applies there.
"""

from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

WORKER_PATH = Path(__file__).resolve()
DEFAULT_TIMEOUT_SECONDS = 20.0
DEFAULT_MEMORY_MB = 768
DEFAULT_CPU_SECONDS = 15
MAX_RESULT_BYTES = 2 * 1024 * 1024


@dataclass(frozen=True)
class WorkerLimits:
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    memory_mb: int = DEFAULT_MEMORY_MB
    cpu_seconds: int = DEFAULT_CPU_SECONDS


def _child_environment() -> dict[str, str]:
    """Only what Python needs. In particular, never ANTHROPIC_API_KEY."""
    keep = ("PATH", "SYSTEMROOT", "LANG", "LC_ALL", "TMPDIR", "TEMP", "TMP")
    env = {k: v for k, v in os.environ.items() if k in keep}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def extract_pdf_isolated(data: bytes, filename: str | None, limits_dict: dict[str, object],
                         worker: WorkerLimits = WorkerLimits()):  # type: ignore[no-untyped-def]
    """Run extract_pdf_text() in a child process. Same results and DocumentErrors as the
    in-process version, plus "timeout" / "unexpected" when the worker fails."""
    from document_parser import DocumentError, DocumentInfo, ExtractionResult

    request = json.dumps({
        "data": base64.b64encode(data).decode("ascii"), "filename": filename, "limits": limits_dict,
        "memory_mb": worker.memory_mb, "cpu_seconds": worker.cpu_seconds,
    }).encode("ascii")
    try:
        completed = subprocess.run(
            [sys.executable, "-I", str(WORKER_PATH)], input=request, capture_output=True,
            timeout=worker.timeout_seconds, env=_child_environment(), cwd=str(WORKER_PATH.parent),
            check=False,
        )
    except subprocess.TimeoutExpired:   # subprocess.run kills and reaps the child
        raise DocumentError("unexpected", "Reading the PDF took too long and was stopped. Try another "
                            "file or paste the text.") from None
    except OSError:
        raise DocumentError("unexpected", "The PDF reader could not be started. Paste the text instead.") from None
    if completed.returncode != 0 or not completed.stdout or len(completed.stdout) > MAX_RESULT_BYTES:
        # Crash, resource limit (SIGXCPU, MemoryError, SIGKILL) or oversized reply.
        raise DocumentError("unexpected", "The PDF could not be processed safely. Try another file or "
                            "paste the text.")
    try:
        reply = json.loads(completed.stdout.decode("utf-8"))
        if reply["status"] == "error":
            raise DocumentError(reply["kind"], reply["message"])
        info = reply["info"]
        info["empty_pages"] = tuple(info["empty_pages"])
        info["warnings"] = tuple(info["warnings"])
        return ExtractionResult(info=DocumentInfo(**info), text=reply["text"])
    except DocumentError:
        raise
    except (KeyError, TypeError, ValueError):
        raise DocumentError("unexpected", "The PDF could not be processed. Try another file.") from None


# ---------------------------------------------------------------------------
# Child side
# ---------------------------------------------------------------------------
def _apply_limits(memory_mb: int, cpu_seconds: int) -> None:
    try:
        import resource
    except ImportError:     # Windows: only the parent's timeout applies
        return
    limits = [(resource.RLIMIT_CPU, cpu_seconds), (resource.RLIMIT_FSIZE, 0)]
    if sys.platform.startswith("linux"):
        limits.append((resource.RLIMIT_AS, memory_mb * 1024 * 1024))
    if hasattr(resource, "RLIMIT_NPROC") and sys.platform.startswith("linux"):
        limits.append((resource.RLIMIT_NPROC, 0))
    for which, value in limits:
        try:
            soft, hard = resource.getrlimit(which)
            if hard != resource.RLIM_INFINITY:
                value = min(value, hard)
            resource.setrlimit(which, (value, hard))
        except (ValueError, OSError):
            pass   # not supported on this platform; documented above


def _child_main() -> int:
    sys.path.insert(0, str(WORKER_PATH.parent))
    request = json.loads(sys.stdin.buffer.read())
    from document_parser import DocumentError, ParserLimits, extract_pdf_text   # import BEFORE limits

    _apply_limits(int(request["memory_mb"]), int(request["cpu_seconds"]))
    data = base64.b64decode(request["data"])
    try:
        result = extract_pdf_text(data, request["filename"], ParserLimits(**request["limits"]))
        reply = {"status": "ok", "info": asdict(result.info), "text": result.text}
    except DocumentError as exc:
        reply = {"status": "error", "kind": exc.kind, "message": exc.message}
    sys.stdout.write(json.dumps(reply))
    return 0


if __name__ == "__main__":
    sys.exit(_child_main())
