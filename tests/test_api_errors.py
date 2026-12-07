# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the ResumeAI author
"""API error diagnostics: status, type, sanitized message, request ID, retryable.

Every error is a real SDK exception object built offline - no network, no paid calls.
"""

from __future__ import annotations

import logging
from unittest.mock import MagicMock

import anthropic
import httpx2
import pytest
from pydantic import BaseModel

import helper
from helper import (
    LLMAPIError,
    LLMAuthenticationError,
    LLMConnectionError,
    LLMRateLimitError,
    LLMTimeoutError,
    Settings,
    UsageTracker,
    api_error_details,
    llm_json,
    sanitize_api_message,
)

FAKE_KEY = "sk-ant-test-not-a-real-key-0123456789"
REQUEST = httpx2.Request("POST", "https://api.anthropic.com/v1/messages",
                         headers={"x-api-key": FAKE_KEY, "authorization": f"Bearer {FAKE_KEY}"})
RESUME_LINE = "Built REST APIs in Python and FastAPI serving 2 million requests per day."


class Tiny(BaseModel):
    name: str


def status_error(cls: type[anthropic.APIStatusError], code: int, *, error_type: str = "invalid_request_error",
                 message: str = "Schema is too complex for compilation.", request_id: str | None = "req_test123",
                 headers: dict[str, str] | None = None) -> anthropic.APIStatusError:
    all_headers = {"request-id": request_id} if request_id else {}
    all_headers.update(headers or {})
    body = {"type": "error", "error": {"type": error_type, "message": message}}
    response = httpx2.Response(code, request=REQUEST, headers=all_headers, json=body)
    return cls(f"Error code: {code} - {body}", response=response, body=body)


def call_with(exc: Exception) -> helper.LLMError:
    client = MagicMock(spec=anthropic.Anthropic)
    client.messages.create.side_effect = [exc]
    settings = Settings(anthropic_api_key=FAKE_KEY, anthropic_model="claude-sonnet-5-5")
    with pytest.raises(helper.LLMError) as info:
        llm_json("x", Tiny, settings=settings, client=client, tracker=UsageTracker())
    return info.value


# --- What is captured --------------------------------------------------------
def test_bad_request_captures_status_type_message_and_request_id() -> None:
    error = call_with(status_error(anthropic.BadRequestError, 400))
    assert isinstance(error, LLMAPIError)
    assert error.details is not None
    assert error.details.to_dict() == {
        "status": 400, "error_type": "invalid_request_error",
        "message": "Schema is too complex for compilation.",
        "request_id": "req_test123", "retryable": False,
    }
    assert "Schema is too complex for compilation." in str(error)
    assert "Retrying will not help" in str(error)


@pytest.mark.parametrize(("cls", "code", "expected"), [
    (anthropic.BadRequestError, 400, LLMAPIError),
    (anthropic.AuthenticationError, 401, LLMAuthenticationError),
    (anthropic.PermissionDeniedError, 403, LLMAuthenticationError),
    (anthropic.NotFoundError, 404, LLMAPIError),
    (anthropic.UnprocessableEntityError, 422, LLMAPIError),
])
def test_permanent_errors_are_not_retryable(cls, code, expected) -> None:
    error = call_with(status_error(cls, code))
    assert isinstance(error, expected)
    assert error.details.status == code and error.details.retryable is False


@pytest.mark.parametrize(("cls", "code", "expected"), [
    (anthropic.RateLimitError, 429, LLMRateLimitError),
    (anthropic.InternalServerError, 500, LLMAPIError),
    (anthropic.InternalServerError, 529, LLMAPIError),
])
def test_transient_errors_are_retryable(cls, code, expected) -> None:
    error = call_with(status_error(cls, code, error_type="overloaded_error", message="Overloaded"))
    assert isinstance(error, expected)
    assert error.details.retryable is True
    if expected is LLMAPIError:
        assert "Try again later" in str(error)


def test_server_retry_header_wins() -> None:
    exc = status_error(anthropic.InternalServerError, 500, headers={"x-should-retry": "false"})
    assert api_error_details(exc).retryable is False


def test_timeout_and_connection_errors_are_retryable_without_status() -> None:
    timeout = call_with(anthropic.APITimeoutError(request=REQUEST))
    assert isinstance(timeout, LLMTimeoutError)
    assert timeout.details.to_dict() == {"status": None, "error_type": "timeout", "message": None,
                                         "request_id": None, "retryable": True}
    network = call_with(anthropic.APIConnectionError(request=REQUEST))
    assert isinstance(network, LLMConnectionError)
    assert network.details.error_type == "connection_error" and network.details.retryable


def test_missing_body_and_request_id_are_handled() -> None:
    exc = anthropic.BadRequestError("error", response=httpx2.Response(400, request=REQUEST), body=None)
    details = api_error_details(exc)
    assert (details.status, details.error_type, details.message, details.request_id) == (400, None, None, None)
    assert str(call_with(exc)) == "The API rejected the request (HTTP 400). Retrying will not help."


# --- What must never be captured ----------------------------------------------
def test_secrets_in_api_message_are_redacted() -> None:
    message = f"bad key {FAKE_KEY}; header x-api-key: {FAKE_KEY}; Authorization: Bearer abc.def"
    error = call_with(status_error(anthropic.BadRequestError, 400, message=message))
    for text in (str(error), str(error.details.to_dict())):
        assert "sk-ant" not in text and "abc.def" not in text


def test_long_quoted_document_text_is_removed() -> None:
    message = f"messages.0.content: invalid value '{RESUME_LINE}'"
    error = call_with(status_error(anthropic.BadRequestError, 400, message=message))
    assert RESUME_LINE not in str(error) and RESUME_LINE not in str(error.details.to_dict())
    assert "[quoted value removed]" in error.details.message


def test_message_is_shortened_and_single_line() -> None:
    cleaned = sanitize_api_message("line one\nline two\t" + "word " * 200)
    assert "\n" not in cleaned and len(cleaned) <= helper.MAX_API_MESSAGE_CHARS
    assert sanitize_api_message(None) is None and sanitize_api_message("  ") is None
    assert sanitize_api_message({"not": "text"}) is None


def test_request_headers_and_body_are_never_read() -> None:
    error = call_with(status_error(anthropic.BadRequestError, 400))
    stored = str(error.details.to_dict())
    assert FAKE_KEY not in stored and "Bearer" not in stored


def test_failure_log_holds_metadata_only(caplog: pytest.LogCaptureFixture) -> None:
    message = f"messages.0.content: invalid value '{RESUME_LINE}'"
    with caplog.at_level(logging.WARNING, logger="helper"):
        call_with(status_error(anthropic.BadRequestError, 400, message=message))
    log = caplog.text
    assert "status=400" in log and "req_test123" in log and "retryable=False" in log
    assert RESUME_LINE not in log and "Python" not in log and FAKE_KEY not in log


def test_permanent_error_is_not_retried_by_llm_json() -> None:
    client = MagicMock(spec=anthropic.Anthropic)
    client.messages.create.side_effect = [status_error(anthropic.BadRequestError, 400)]
    settings = Settings(anthropic_api_key=FAKE_KEY, anthropic_model="claude-sonnet-5-5")
    tracker = UsageTracker()
    with pytest.raises(LLMAPIError):
        llm_json("x", Tiny, settings=settings, client=client, tracker=tracker, validation_retries=2)
    assert client.messages.create.call_count == 1
    assert tracker.request_count == 0   # nothing billed was recorded
