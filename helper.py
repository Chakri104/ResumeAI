# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the ResumeAI author
"""Shared utilities: configuration, the Claude API wrapper, and usage/cost tracking.

Phase 1: environment/config loading and sample-file reading.
Phase 2: llm() for text, llm_json() for validated Pydantic output, error handling,
         token usage tracking and estimated cost.

Design notes
------------
* Model: Claude Sonnet 5.5 only (`claude-sonnet-5-5`), read from ANTHROPIC_MODEL.
* Thinking: off by default via `{"type": "between_tools"}` - the lowest thinking
  setting Sonnet 5.5 supports (`{"type": "disabled"}` returns HTTP 400 on this model).
  It is only valid at effort "high" or below. Pass thinking=True for adaptive thinking.
* Retries: the SDK already retries connection errors, timeouts, 429s and 5xx with
  exponential backoff (max_retries). We do NOT add a second loop for those. The only
  app-level retry is a bounded re-ask when structured output fails validation.
* Privacy: prompts, resumes and responses are never logged. Usage records hold
  token counts and metadata only.
"""

from __future__ import annotations

import logging
import os
import re
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, TypeVar

import anthropic
from dotenv import load_dotenv
from pydantic import BaseModel, ValidationError

logger = logging.getLogger(__name__)

PROJECT_ROOT: Path = Path(__file__).resolve().parent
EXAMPLES_DIR: Path = PROJECT_ROOT / "examples"

# The single model this project is built and tested against (see CLAUDE.md).
# The thinking settings below are specific to it, so other IDs are rejected.
SUPPORTED_MODEL: str = "claude-sonnet-5-5"

# Hard output ceiling for Claude Sonnet 5.5 on the synchronous Messages API.
MODEL_MAX_OUTPUT_TOKENS: int = 128_000

Effort = Literal["low", "medium", "high", "xhigh", "max"]
# `between_tools` (thinking off) is only accepted at these effort levels.
_EFFORTS_WITHOUT_THINKING: frozenset[str] = frozenset({"low", "medium", "high"})

T = TypeVar("T", bound=BaseModel)


# ---------------------------------------------------------------------------
# Errors - one family, so the UI can catch LLMError and show .message safely.
# Messages never contain prompts, responses or secrets.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class APIErrorDetails:
    """Diagnostic metadata about one failed API request. Safe to log and store.

    `message` is the API's own error text after `sanitize_api_message`: it is shortened,
    and anything that looks like a credential or a long quoted value is removed, so it
    cannot carry a key or document text. Request bodies and headers are never stored.
    """

    status: int | None          # HTTP status; None for network failures and timeouts
    error_type: str | None      # e.g. "invalid_request_error", "overloaded_error"
    message: str | None         # sanitized API message
    request_id: str | None      # the API's request ID, for support tickets
    retryable: bool             # True = transient (the SDK retries these); False = permanent

    def to_dict(self) -> dict[str, Any]:
        return {"status": self.status, "error_type": self.error_type, "message": self.message,
                "request_id": self.request_id, "retryable": self.retryable}


MAX_API_MESSAGE_CHARS = 300
_SECRET_PATTERNS = (
    re.compile(r"sk-ant-[A-Za-z0-9_\-]+"),
    re.compile(r"(?i)\b(bearer|x-api-key|api[_-]?key|authorization)\b\s*[:=]?\s*(?:bearer\s+)?\S+"),
    re.compile(r"\b[A-Za-z0-9_\-]{40,}\b"),          # long opaque tokens
)
# API messages can echo request values in quotes; long quoted values could be document text.
_LONG_QUOTED = re.compile(r"(['\"`])[^'\"`]{41,}\1")


def sanitize_api_message(message: object) -> str | None:
    """Make an API error message safe to store: no secrets, no long quoted values, short."""
    if not isinstance(message, str) or not message.strip():
        return None
    text = re.sub(r"[\x00-\x1f\x7f]+", " ", message)
    for pattern in _SECRET_PATTERNS:
        text = pattern.sub("[redacted]", text)
    text = _LONG_QUOTED.sub("[quoted value removed]", text)
    text = " ".join(text.split())
    if len(text) > MAX_API_MESSAGE_CHARS:
        text = text[: MAX_API_MESSAGE_CHARS - 1].rstrip() + "…"
    return text


def is_retryable_status(status: int | None) -> bool:
    """The same rule as the SDK's automatic retries: 408, 409, 429 and 5xx are transient."""
    return status is None or status in (408, 409, 429) or status >= 500


def api_error_details(exc: BaseException) -> APIErrorDetails:
    """Extract diagnostics from an SDK exception without touching the request body or headers."""
    if isinstance(exc, anthropic.APIStatusError):
        status = exc.status_code
        response = getattr(exc, "response", None)
        header = response.headers.get("x-should-retry") if response is not None else None
        retryable = header == "true" if header in ("true", "false") else is_retryable_status(status)
        return APIErrorDetails(
            status=status,
            error_type=getattr(exc, "type", None) if isinstance(getattr(exc, "type", None), str) else None,
            message=sanitize_api_message(getattr(exc, "api_message", None)),
            request_id=getattr(exc, "request_id", None),
            retryable=retryable,
        )
    timeout = isinstance(exc, anthropic.APITimeoutError)
    return APIErrorDetails(status=None, error_type="timeout" if timeout else "connection_error",
                           message=None, request_id=None, retryable=True)


class LLMError(Exception):
    """Base class for every error raised by the LLM layer.

    `details` is set for errors that came from an API request (see APIErrorDetails).
    """

    details: APIErrorDetails | None = None


class ConfigurationError(LLMError):
    """Required configuration is missing or invalid."""


class LLMAuthenticationError(LLMError):
    """The API key was rejected (HTTP 401) or lacks permission (HTTP 403)."""


class LLMRateLimitError(LLMError):
    """Still rate limited (HTTP 429) after the SDK's automatic retries."""


class LLMTimeoutError(LLMError):
    """The request timed out after the SDK's automatic retries."""


class LLMConnectionError(LLMError):
    """Network failure reaching the API after the SDK's automatic retries."""


class LLMAPIError(LLMError):
    """Any other API error (bad request, unknown model, server error, ...)."""


class LLMTruncatedError(LLMError):
    """The response hit max_tokens and was cut off."""


class LLMRefusalError(LLMError):
    """Claude declined the request (stop_reason == "refusal")."""

    def __init__(self, message: str, category: str | None = None) -> None:
        super().__init__(message)
        self.category = category


class LLMEmptyResponseError(LLMError):
    """The response contained no text."""


class LLMInvalidOutputError(LLMError):
    """Structured output was not valid JSON or did not match the schema.

    `validation_problems` holds sanitised field paths and limits from the last attempt
    (see `validation_problems()`), never the rejected values.
    """

    validation_problems: tuple[str, ...] = ()


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Pricing:
    """USD price per million tokens (MTok).

    Defaults are Claude Sonnet 5.5 standard API rates, verified on 2026-12-07 at
    https://platform.claude.com/docs/en/models/sonnet-5-5/overview
    Override via .env if Anthropic changes them. Estimates only - the Anthropic
    Console is the source of truth for what you are billed.
    """

    input_per_mtok: float = 2.00
    output_per_mtok: float = 10.00
    cache_write_per_mtok: float = 2.50  # 5-minute cache writes
    cache_read_per_mtok: float = 0.10


@dataclass(frozen=True)
class Settings:
    """Application settings read from environment variables.

    The API key is stored but must never be logged or displayed.
    """

    anthropic_api_key: str | None
    anthropic_model: str | None
    max_tokens: int = 1024
    timeout_seconds: float = 60.0
    max_retries: int = 2
    pricing: Pricing = field(default_factory=Pricing)

    @property
    def is_configured(self) -> bool:
        """True when the configuration passes validation."""
        return not validate_settings(self)

    def __repr__(self) -> str:  # Prevent accidental key leakage in logs.
        key_state = "set" if self.anthropic_api_key else "missing"
        return (
            f"Settings(anthropic_api_key=<{key_state}>, anthropic_model={self.anthropic_model!r}, "
            f"max_tokens={self.max_tokens}, timeout_seconds={self.timeout_seconds}, "
            f"max_retries={self.max_retries})"
        )


def _env_number(name: str, default: float, cast: type[int] | type[float]) -> Any:
    """Read a numeric env var. Invalid values raise ConfigurationError (name only, no value)."""
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return cast(default)
    try:
        return cast(raw)
    except ValueError:
        raise ConfigurationError(f"{name} must be a number.") from None


def load_settings() -> Settings:
    """Load settings from a local .env file (if present) and the environment."""
    load_dotenv(PROJECT_ROOT / ".env")
    defaults = Pricing()
    return Settings(
        anthropic_api_key=os.getenv("ANTHROPIC_API_KEY") or None,
        anthropic_model=(os.getenv("ANTHROPIC_MODEL") or "").strip() or None,
        max_tokens=_env_number("ANTHROPIC_MAX_TOKENS", 1024, int),
        timeout_seconds=_env_number("ANTHROPIC_TIMEOUT_SECONDS", 60.0, float),
        max_retries=_env_number("ANTHROPIC_MAX_RETRIES", 2, int),
        pricing=Pricing(
            input_per_mtok=_env_number("PRICE_INPUT_PER_MTOK", defaults.input_per_mtok, float),
            output_per_mtok=_env_number("PRICE_OUTPUT_PER_MTOK", defaults.output_per_mtok, float),
            cache_write_per_mtok=_env_number(
                "PRICE_CACHE_WRITE_PER_MTOK", defaults.cache_write_per_mtok, float
            ),
            cache_read_per_mtok=_env_number(
                "PRICE_CACHE_READ_PER_MTOK", defaults.cache_read_per_mtok, float
            ),
        ),
    )


def validate_settings(settings: Settings) -> list[str]:
    """Return human-readable configuration problems (empty list = OK).

    Messages name the variable but never echo its value.
    """
    problems: list[str] = []
    if not settings.anthropic_api_key:
        problems.append("ANTHROPIC_API_KEY is not set.")
    if not settings.anthropic_model:
        problems.append("ANTHROPIC_MODEL is not set.")
    elif settings.anthropic_model != SUPPORTED_MODEL:
        problems.append(f"ANTHROPIC_MODEL must be '{SUPPORTED_MODEL}' (the project's chosen model).")
    if not 1 <= settings.max_tokens <= MODEL_MAX_OUTPUT_TOKENS:
        problems.append(f"ANTHROPIC_MAX_TOKENS must be between 1 and {MODEL_MAX_OUTPUT_TOKENS}.")
    if settings.timeout_seconds <= 0:
        problems.append("ANTHROPIC_TIMEOUT_SECONDS must be greater than 0.")
    if not 0 <= settings.max_retries <= 5:
        problems.append("ANTHROPIC_MAX_RETRIES must be between 0 and 5.")
    prices = settings.pricing
    if min(prices.input_per_mtok, prices.output_per_mtok, prices.cache_write_per_mtok,
           prices.cache_read_per_mtok) < 0:
        problems.append("Prices must not be negative.")
    return problems


def require_valid_settings(settings: Settings) -> None:
    """Raise ConfigurationError listing every problem, if any."""
    problems = validate_settings(settings)
    if problems:
        raise ConfigurationError("Configuration error: " + " ".join(problems))


# ---------------------------------------------------------------------------
# Lazy client
# ---------------------------------------------------------------------------
_client: anthropic.Anthropic | None = None
_client_lock = threading.Lock()


def get_client(settings: Settings | None = None) -> anthropic.Anthropic:
    """Return a shared Anthropic client, creating it on first use.

    "Lazy" means importing this module never needs a key or opens a connection;
    only the first real request does. The client is reused afterwards.
    """
    global _client
    if _client is None:
        with _client_lock:
            if _client is None:
                settings = settings or load_settings()
                require_valid_settings(settings)
                _client = anthropic.Anthropic(
                    api_key=settings.anthropic_api_key,
                    timeout=settings.timeout_seconds,
                    max_retries=settings.max_retries,  # SDK-level bounded retries
                )
    return _client


def reset_client() -> None:
    """Forget the cached client (used by tests or after changing .env)."""
    global _client
    _client = None


# ---------------------------------------------------------------------------
# Usage tracking and cost estimation
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class UsageRecord:
    """Metadata about one API call. Deliberately holds no prompt or response text."""

    timestamp: datetime
    operation: str  # "text" or "json"
    model: str
    input_tokens: int
    output_tokens: int
    cache_creation_input_tokens: int
    cache_read_input_tokens: int
    estimated_cost_usd: float
    stop_reason: str | None
    request_id: str | None


@dataclass
class UsageTracker:
    """In-memory running totals of token usage and estimated cost."""

    records: list[UsageRecord] = field(default_factory=list)

    def add(self, record: UsageRecord) -> None:
        self.records.append(record)

    @property
    def request_count(self) -> int:
        return len(self.records)

    @property
    def total_input_tokens(self) -> int:
        return sum(r.input_tokens for r in self.records)

    @property
    def total_output_tokens(self) -> int:
        return sum(r.output_tokens for r in self.records)

    @property
    def total_cost_usd(self) -> float:
        return sum(r.estimated_cost_usd for r in self.records)

    def summary(self) -> dict[str, float | int]:
        return {
            "requests": self.request_count,
            "input_tokens": self.total_input_tokens,
            "output_tokens": self.total_output_tokens,
            "estimated_cost_usd": round(self.total_cost_usd, 6),
        }

    def reset(self) -> None:
        self.records.clear()


# Process-wide tracker. Callers may pass their own tracker instead.
usage_tracker = UsageTracker()


def estimate_cost(
    input_tokens: int,
    output_tokens: int,
    pricing: Pricing,
    cache_creation_input_tokens: int = 0,
    cache_read_input_tokens: int = 0,
) -> float:
    """Estimated USD cost of one request.

    cost = sum(tokens_of_each_kind / 1,000,000 * price_per_million_for_that_kind)
    `input_tokens` from the API excludes cached tokens, which are priced separately.
    Thinking tokens (if any) are already included in `output_tokens`.
    """
    per_token = 1 / 1_000_000
    return (
        input_tokens * pricing.input_per_mtok * per_token
        + output_tokens * pricing.output_per_mtok * per_token
        + cache_creation_input_tokens * pricing.cache_write_per_mtok * per_token
        + cache_read_input_tokens * pricing.cache_read_per_mtok * per_token
    )


def _record_usage(
    response: anthropic.types.Message, operation: str, settings: Settings, tracker: UsageTracker
) -> UsageRecord:
    usage = response.usage
    cache_write = usage.cache_creation_input_tokens or 0
    cache_read = usage.cache_read_input_tokens or 0
    record = UsageRecord(
        timestamp=datetime.now(timezone.utc),
        operation=operation,
        model=response.model,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cache_creation_input_tokens=cache_write,
        cache_read_input_tokens=cache_read,
        estimated_cost_usd=estimate_cost(
            usage.input_tokens, usage.output_tokens, settings.pricing, cache_write, cache_read
        ),
        stop_reason=response.stop_reason,
        request_id=getattr(response, "_request_id", None),
    )
    tracker.add(record)
    # Metadata only - never the prompt or response text.
    logger.info(
        "Claude %s call: model=%s in=%d out=%d cost=$%.6f stop=%s",
        operation, record.model, record.input_tokens, record.output_tokens,
        record.estimated_cost_usd, record.stop_reason,
    )
    return record


# ---------------------------------------------------------------------------
# Core request
# ---------------------------------------------------------------------------
def _thinking_params(thinking: bool, effort: Effort) -> dict[str, Any]:
    """Build the thinking/effort request fields for Claude Sonnet 5.5."""
    if thinking:
        return {"thinking": {"type": "adaptive"}, "output_config": {"effort": effort}}
    if effort not in _EFFORTS_WITHOUT_THINKING:
        raise ValueError("With thinking disabled, effort must be 'low', 'medium' or 'high'.")
    return {"thinking": {"type": "between_tools"}, "output_config": {"effort": effort}}


def _call_api(client: anthropic.Anthropic, request: dict[str, Any]) -> anthropic.types.Message:
    """Send one request and translate SDK exceptions into LLMError subclasses.

    The SDK has already retried transient failures (max_retries) before raising.
    Order matters: APITimeoutError is a subclass of APIConnectionError.
    """
    try:
        return client.messages.create(**request)
    except anthropic.APIError as exc:
        error = _translate_api_error(exc)
        error.details = api_error_details(exc)
        # Metadata only: no prompt, document text or key is ever logged.
        logger.warning("API request failed: status=%s type=%s retryable=%s request_id=%s",
                       error.details.status, error.details.error_type, error.details.retryable,
                       error.details.request_id)
        raise error from None


def _translate_api_error(exc: anthropic.APIError) -> LLMError:
    """Map an SDK exception to a user-safe LLMError. Order matters (subclasses first)."""
    if isinstance(exc, anthropic.AuthenticationError):
        return LLMAuthenticationError("Authentication failed: check ANTHROPIC_API_KEY in your .env file.")
    if isinstance(exc, anthropic.PermissionDeniedError):
        return LLMAuthenticationError("This API key does not have permission for this request.")
    if isinstance(exc, anthropic.RateLimitError):
        return LLMRateLimitError("Rate limit reached. Wait a minute and try again.")
    if isinstance(exc, anthropic.APITimeoutError):
        return LLMTimeoutError("The request timed out. Try again, or raise ANTHROPIC_TIMEOUT_SECONDS.")
    if isinstance(exc, anthropic.APIConnectionError):
        return LLMConnectionError("Could not reach the Anthropic API. Check your internet connection.")
    if isinstance(exc, anthropic.NotFoundError):
        return LLMAPIError("Model or endpoint not found: check ANTHROPIC_MODEL.")
    if isinstance(exc, anthropic.APIStatusError):
        status = exc.status_code
        detail = sanitize_api_message(getattr(exc, "api_message", None))
        if is_retryable_status(status):
            return LLMAPIError(f"Anthropic API error (HTTP {status}). Try again later.")
        suffix = f": {detail}" if detail else "."
        return LLMAPIError(f"The API rejected the request (HTTP {status}){suffix} Retrying will not help.")
    return LLMAPIError("Unexpected API error.")


def _check_stop_reason(response: anthropic.types.Message) -> None:
    """Fail loudly on refusals and truncation instead of returning partial output."""
    if response.stop_reason == "refusal":
        category = getattr(response.stop_details, "category", None) if response.stop_details else None
        raise LLMRefusalError("Claude declined this request.", category=category)
    if response.stop_reason == "max_tokens":
        raise LLMTruncatedError(
            "The response was cut off at max_tokens. Increase max_tokens or shorten the input."
        )


def _extract_text(response: anthropic.types.Message) -> str:
    """Join the text blocks; other block types (e.g. thinking) are skipped."""
    text = "".join(block.text for block in response.content if block.type == "text").strip()
    if not text:
        raise LLMEmptyResponseError("Claude returned an empty response.")
    return text


def _build_request(
    prompt: str,
    *,
    settings: Settings,
    system: str | None,
    max_tokens: int | None,
    thinking: bool,
    effort: Effort,
) -> dict[str, Any]:
    if not prompt or not prompt.strip():
        raise ValueError("prompt must not be empty.")
    tokens = max_tokens if max_tokens is not None else settings.max_tokens
    if not 1 <= tokens <= MODEL_MAX_OUTPUT_TOKENS:
        raise ValueError(f"max_tokens must be between 1 and {MODEL_MAX_OUTPUT_TOKENS}.")
    request: dict[str, Any] = {
        "model": settings.anthropic_model,
        "max_tokens": tokens,
        "messages": [{"role": "user", "content": prompt}],
        **_thinking_params(thinking, effort),
    }
    if system:
        request["system"] = system
    return request


def llm(
    prompt: str,
    *,
    system: str | None = None,
    max_tokens: int | None = None,
    thinking: bool = False,
    effort: Effort = "low",
    settings: Settings | None = None,
    client: anthropic.Anthropic | None = None,
    tracker: UsageTracker | None = None,
) -> str:
    """Send one prompt to Claude and return the text reply.

    Args:
        prompt: The user message.
        system: Optional system prompt (role and rules for Claude).
        max_tokens: Output cap for this call (defaults to ANTHROPIC_MAX_TOKENS).
        thinking: False (default) = no up-front thinking, cheapest and fastest.
            True = adaptive thinking for harder tasks (costs more output tokens).
        effort: "low" | "medium" | "high" (any level if thinking=True: also "xhigh", "max").
        settings / client / tracker: injectable for tests; defaults are shared instances.

    Raises:
        LLMError subclasses - see the error classes above.
    """
    settings = settings or load_settings()
    require_valid_settings(settings)
    client = client or get_client(settings)
    tracker = tracker if tracker is not None else usage_tracker

    request = _build_request(
        prompt, settings=settings, system=system, max_tokens=max_tokens,
        thinking=thinking, effort=effort,
    )
    response = _call_api(client, request)
    _record_usage(response, "text", settings, tracker)  # tokens were spent even if we fail below
    _check_stop_reason(response)
    return _extract_text(response)


def llm_json(
    prompt: str,
    schema: type[T],
    *,
    system: str | None = None,
    max_tokens: int | None = None,
    thinking: bool = False,
    effort: Effort = "low",
    validation_retries: int = 1,
    settings: Settings | None = None,
    client: anthropic.Anthropic | None = None,
    tracker: UsageTracker | None = None,
) -> T:
    """Send one prompt and return a validated instance of `schema`.

    Uses native structured outputs (`output_config.format` with a JSON schema), so
    the API constrains Claude to schema-shaped JSON. We still validate with Pydantic
    as a safety net, and check stop_reason first: a refused or truncated response
    is never parsed.

    We call messages.create() rather than the SDK's messages.parse() helper on
    purpose: parse() validates inside the call, so a truncated response would raise
    before we could record its token usage or report it as truncated.

    Args:
        schema: A Pydantic model class describing the expected JSON.
        validation_retries: Extra attempts (0-2) if the JSON fails validation.
            Refusals and truncation are never retried (they would repeat).
        Other args as in llm().
    """
    if not 0 <= validation_retries <= 2:
        raise ValueError("validation_retries must be between 0 and 2.")
    settings = settings or load_settings()
    require_valid_settings(settings)
    client = client or get_client(settings)
    tracker = tracker if tracker is not None else usage_tracker

    request = _build_request(
        prompt, settings=settings, system=system, max_tokens=max_tokens,
        thinking=thinking, effort=effort,
    )
    request["output_config"] = {
        **request["output_config"],
        "format": {"type": "json_schema", "schema": anthropic.transform_schema(schema)},
    }

    problems: list[str] = []
    for attempt in range(validation_retries + 1):
        attempt_request = _with_validation_feedback(request, problems) if problems else request
        response = _call_api(client, attempt_request)
        _record_usage(response, "json", settings, tracker)
        _check_stop_reason(response)
        text = _extract_text(response)
        try:
            return schema.model_validate_json(text)
        except ValidationError as exc:
            problems = validation_problems(exc)
            # Field paths and constraint names only: never the rejected values (resume data).
            logger.warning(
                "Structured output failed validation for %s (%d errors), attempt %d/%d: %s",
                schema.__name__, exc.error_count(), attempt + 1, validation_retries + 1,
                "; ".join(problems),
            )
    error = LLMInvalidOutputError(
        f"Claude's output did not match the {schema.__name__} schema "
        f"after {validation_retries + 1} attempt(s)."
    )
    error.validation_problems = tuple(problems)
    raise error


# Pydantic error types -> a safe description. The rejected input and Pydantic's own message
# are never used: they can contain document text.
_PROBLEM_TEXT = {
    "too_long": "at most {max_length} items allowed, got {actual_length}",
    "too_short": "at least {min_length} item(s) required, got {actual_length}",
    "string_too_long": "at most {max_length} characters allowed",
    "string_too_short": "must not be empty",
    "missing": "required field is missing",
    "extra_forbidden": "field is not allowed",
    "json_invalid": "the reply is not valid JSON",
    "string_type": "must be a string",
    "list_type": "must be a list",
    "model_type": "must be an object",
    "dict_type": "must be an object",
}
_SAFE_FIELD = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,39}")
MAX_REPORTED_PROBLEMS = 8


def _field_path(loc: tuple[Any, ...]) -> str:
    """'experience[2].bullets' from a Pydantic location; unexpected keys become '?'."""
    path = ""
    for part in loc[:8]:
        if isinstance(part, int):
            path += f"[{part}]"
        elif isinstance(part, str) and _SAFE_FIELD.fullmatch(part):
            path += f".{part}" if path else part
        else:
            path += ".?" if path else "?"
    return path or "(whole reply)"


def validation_problems(exc: ValidationError) -> list[str]:
    """Sanitised descriptions of a validation failure: field paths and limits only.

    Safe to log and to send back to Claude: it never includes the rejected values.
    """
    problems: list[str] = []
    for error in exc.errors(include_url=False, include_input=False)[:MAX_REPORTED_PROBLEMS]:
        context = {key: value for key, value in (error.get("ctx") or {}).items() if isinstance(value, int)}
        template = _PROBLEM_TEXT.get(error["type"])
        try:
            detail = template.format(**context) if template else f"invalid ({error['type']})"
        except (KeyError, IndexError):
            detail = f"invalid ({error['type']})"
        loc = tuple(error["loc"])
        if error["type"] == "extra_forbidden" and loc:
            loc = (*loc[:-1], "")   # an unexpected key's name is model-written text: never echoed
        problems.append(f"{_field_path(loc)}: {detail}")
    if exc.error_count() > MAX_REPORTED_PROBLEMS:
        problems.append(f"... and {exc.error_count() - MAX_REPORTED_PROBLEMS} more")
    return problems


def _with_validation_feedback(request: dict[str, Any], problems: list[str]) -> dict[str, Any]:
    """A copy of `request` whose user message also says why the previous reply was rejected.

    The original prompt is unchanged; the note names fields and limits only (no content).
    """
    prompt = request["messages"][0]["content"]
    note = (
        "Your previous reply was rejected because it did not meet the required format:\n"
        + "\n".join(f"- {problem}" for problem in problems)
        + "\nReply again with the complete JSON. Respect every limit stated in the field "
        "descriptions (item counts and lengths). To stay within a limit, combine related items or "
        "shorten the wording; never add facts that are not in the documents."
    )
    return {**request, "messages": [{"role": "user", "content": [
        {"type": "text", "text": prompt},
        {"type": "text", "text": note},
    ]}]}


# ---------------------------------------------------------------------------
# File helpers (Phase 1)
# ---------------------------------------------------------------------------
def read_text_file(path: Path) -> str:
    """Read a UTF-8 text file and return its stripped contents."""
    return path.read_text(encoding="utf-8").strip()


def load_example(name: str) -> str:
    """Load a fictional sample file from the examples/ directory.

    Args:
        name: File name inside examples/, e.g. "sample_resume.txt".
    """
    return read_text_file(EXAMPLES_DIR / name)
