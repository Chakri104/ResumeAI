# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the ResumeAI author
"""The JSON schemas sent to the API stay within Anthropic's structured-output rules.

Rules from https://platform.claude.com/docs/en/build-with-claude/structured-outputs
(checked 2026-12-07): every object has additionalProperties false; no oneOf / not;
no numeric, string-length or maxItems constraints in the SENT schema (transform_schema
moves them to descriptions); minItems only 0 or 1; only listed string formats; no
recursive or external $ref; at most 24 optional and 16 union-typed parameters per
request, plus an internal "compiled grammar" size limit.

Project rule (stricter): NO union types at all. The live resume schema with 14 nullable
unions was rejected on 2026-12-07 with "The compiled grammar is too large".
Also tests the wire format: "" = not stated -> None in the Python model.
"""

from __future__ import annotations

import json
from typing import Any

import anthropic
import pytest
from pydantic import ValidationError

from helper import EXAMPLES_DIR
from resume_formatter import build_sections, cover_letter_parts, letter_plain_text
from schemas import GeneratedCoverLetter, GeneratedResume, ResumeAnalysis, ResumePartHistory, ResumePartProfile

# Every schema that is (or was) sent. GeneratedResume itself is no longer sent (it is the merge
# target), but it must still satisfy the rules so the models stay consistent.
API_SCHEMAS = (ResumeAnalysis, GeneratedResume, ResumePartProfile, ResumePartHistory, GeneratedCoverLetter)
ALLOWED_FORMATS = {"date-time", "time", "date", "duration", "email", "hostname", "uri", "ipv4", "ipv6", "uuid"}
FORBIDDEN_KEYS = {"oneOf", "not", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
                  "minLength", "maxLength", "maxItems", "uniqueItems", "patternProperties"}


def sent_schema(model: type) -> dict[str, Any]:
    """Exactly what helper.llm_json puts in output_config.format.schema."""
    return anthropic.transform_schema(model)


def walk(node: Any, path: str = "#"):  # type: ignore[no-untyped-def]
    if isinstance(node, dict):
        yield path, node
        for key, value in node.items():
            yield from walk(value, f"{path}/{key}")
    elif isinstance(node, list):
        for i, value in enumerate(node):
            yield from walk(value, f"{path}[{i}]")


@pytest.mark.parametrize("model", API_SCHEMAS, ids=lambda m: m.__name__)
def test_no_union_types(model) -> None:  # type: ignore[no-untyped-def]
    for path, node in walk(sent_schema(model)):
        assert "anyOf" not in node and "oneOf" not in node, path
        assert not isinstance(node.get("type"), list), path
        assert node.get("type") != "null", path


@pytest.mark.parametrize("model", API_SCHEMAS, ids=lambda m: m.__name__)
def test_objects_are_closed_and_fully_required(model) -> None:  # type: ignore[no-untyped-def]
    for path, node in walk(sent_schema(model)):
        if node.get("type") == "object":
            assert node.get("additionalProperties") is False, path
            assert set(node.get("required", [])) == set(node.get("properties", {})), f"optional field at {path}"


@pytest.mark.parametrize("model", API_SCHEMAS, ids=lambda m: m.__name__)
def test_only_supported_keywords(model) -> None:  # type: ignore[no-untyped-def]
    for path, node in walk(sent_schema(model)):
        if path.endswith("/properties"):
            continue   # keys here are field names, not keywords
        assert not FORBIDDEN_KEYS & set(node), (path, FORBIDDEN_KEYS & set(node))
        assert node.get("minItems", 0) in (0, 1), path
        if "format" in node and isinstance(node["format"], str):
            assert node["format"] in ALLOWED_FORMATS, path
        for value in node.get("enum", []):
            assert isinstance(value, (str, int, float, bool)) or value is None, path


@pytest.mark.parametrize("model", API_SCHEMAS, ids=lambda m: m.__name__)
def test_refs_are_internal_and_not_recursive(model) -> None:  # type: ignore[no-untyped-def]
    schema = sent_schema(model)
    defs = schema.get("$defs", {})

    def refs(node: Any) -> set[str]:
        return {n["$ref"] for _, n in walk(node) if "$ref" in n}

    for ref in refs(schema):
        assert ref.startswith("#/$defs/") and ref.removeprefix("#/$defs/") in defs, ref

    def visit(name: str, stack: tuple[str, ...]) -> None:
        assert name not in stack, f"recursive schema: {' -> '.join((*stack, name))}"
        for ref in refs(defs[name]):
            visit(ref.removeprefix("#/$defs/"), (*stack, name))

    for name in defs:
        visit(name, ())


def test_documented_request_limits() -> None:
    """Each request sends one schema; check it against the documented per-request limits."""
    for model in API_SCHEMAS:
        nodes = [n for _, n in walk(sent_schema(model))]
        unions = sum("anyOf" in n or isinstance(n.get("type"), list) for n in nodes)
        optional = sum(len(set(n.get("properties", {})) - set(n.get("required", [])))
                       for n in nodes if n.get("type") == "object")
        assert unions <= 16 and optional <= 24, model.__name__


def test_llm_json_sends_the_tested_schema() -> None:
    """The schema tested here is the one the request actually carries."""
    from unittest.mock import MagicMock

    import helper
    client = MagicMock(spec=anthropic.Anthropic)
    client.messages.create.side_effect = RuntimeError("stop")
    settings = helper.Settings(anthropic_api_key="sk-ant-test-not-real", anthropic_model="claude-sonnet-5-5")
    with pytest.raises(RuntimeError):
        helper.llm_json("x", GeneratedResume, settings=settings, client=client, tracker=helper.UsageTracker())
    sent = client.messages.create.call_args.kwargs["output_config"]["format"]["schema"]
    assert sent == sent_schema(GeneratedResume)


# --- Wire format: "" means "not stated" -------------------------------------------
def demo_resume() -> dict[str, Any]:
    return json.loads((EXAMPLES_DIR / "sample_generated_resume.json").read_text(encoding="utf-8"))["resume"]


def demo_letter() -> dict[str, Any]:
    return json.loads((EXAMPLES_DIR / "sample_cover_letter.json").read_text(encoding="utf-8"))["letter"]


def blanked(data: dict[str, Any], blank: str) -> dict[str, Any]:
    data = json.loads(json.dumps(data))
    data["contact"].update(email=blank, phone=blank, location=blank)
    data["headline"] = blank
    data["summary"] = {"text": blank, "source_quotes": []}
    for entry in data["experience"]:
        entry.update(location=blank, start_date=blank, end_date=blank)
    for entry in data["education"]:
        entry.update(location=blank, dates=blank)
    return data


@pytest.mark.parametrize("blank", ["", "   "])
def test_blank_strings_become_none(blank: str) -> None:
    resume = GeneratedResume.model_validate_json(json.dumps(blanked(demo_resume(), blank)))
    assert (resume.contact.email, resume.contact.phone, resume.contact.location) == (None, None, None)
    assert resume.headline is None and resume.summary is None
    assert all(e.location is None and e.start_date is None and e.end_date is None for e in resume.experience)
    assert all(e.dates is None for e in resume.education)


def test_none_is_still_accepted_and_round_trips() -> None:
    """Demo files, saved outputs and edits use None/null; they keep working."""
    with_none = blanked(demo_resume(), "")
    with_none["contact"].update(email=None, phone=None, location=None)
    with_none["headline"], with_none["summary"] = None, None
    resume = GeneratedResume.model_validate(with_none)
    assert GeneratedResume.model_validate_json(resume.model_dump_json()) == resume


def test_blank_and_null_render_identically() -> None:
    """Exports and the UI cannot tell the wire format apart: no placeholder text appears."""
    from_blank = GeneratedResume.model_validate_json(json.dumps(blanked(demo_resume(), "")))
    data = blanked(demo_resume(), "")
    data["contact"].update(email=None, phone=None, location=None)
    data["headline"], data["summary"] = None, None
    for entry in data["experience"]:
        entry.update(location=None, start_date=None, end_date=None)
    for entry in data["education"]:
        entry.update(location=None, dates=None)
    assert build_sections(from_blank) == build_sections(GeneratedResume.model_validate(data))


def test_real_values_are_kept_and_stripped() -> None:
    data = demo_resume()
    data["contact"]["email"] = "  alex.rivera@example.com "
    assert GeneratedResume.model_validate(data).contact.email == "alex.rivera@example.com"


def test_summary_with_quotes_but_no_text_is_rejected_not_dropped() -> None:
    data = demo_resume()
    data["summary"] = {"text": "", "source_quotes": ["Python developer with 3 years of experience."]}
    with pytest.raises(ValidationError):
        GeneratedResume.model_validate(data)


def test_required_text_fields_still_reject_blanks() -> None:
    """Only the optional fields accept "": a blank employer or skill is still an error."""
    data = demo_resume()
    data["experience"][0]["employer"] = ""
    with pytest.raises(ValidationError):
        GeneratedResume.model_validate(data)


def test_letter_blank_fields_and_motivation() -> None:
    data = demo_letter()
    data.update(recipient_name="", employer_name=" ",
                motivation={"text": "", "source_quotes": [], "user_context_quotes": []})
    letter = GeneratedCoverLetter.model_validate_json(json.dumps(data))
    assert letter.recipient_name is None and letter.employer_name is None and letter.motivation is None
    assert "None" not in letter_plain_text(cover_letter_parts(letter))
    data["motivation"] = {"text": "", "source_quotes": [], "user_context_quotes": ["I love this team."]}
    with pytest.raises(ValidationError):
        GeneratedCoverLetter.model_validate(data)


def test_sent_schema_tells_the_model_to_use_empty_strings() -> None:
    schema = json.dumps(sent_schema(GeneratedResume)) + json.dumps(sent_schema(GeneratedCoverLetter))
    assert "null" not in schema.replace("nullable", "")
    assert '\\"\\"' in schema     # the descriptions say ""
