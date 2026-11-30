"""Tests for the narrow warning filter in chatbot.models."""

from __future__ import annotations

import re

from chatbot.models import PARSED_FIELD_WARNING

# The warning as langchain-openai's structured output triggers it (abridged).
PARSED_WARNING_TEXT = (
    "Pydantic serializer warnings:\n"
    "  PydanticSerializationUnexpectedValue(Expected `none` - serialized value "
    "may not be as expected [field_name='parsed', input_value=QueryAnalysis("
    "intent='question'), input_type=QueryAnalysis])"
)


def matches(text: str) -> bool:
    # Same rule the warnings module applies to a `message` filter.
    return re.compile(PARSED_FIELD_WARNING, re.IGNORECASE).match(text) is not None


def test_structured_output_warning_is_matched():
    assert matches(PARSED_WARNING_TEXT)


def test_other_serializer_warnings_are_not_matched():
    assert not matches(PARSED_WARNING_TEXT.replace("'parsed'", "'answer'"))
    assert not matches("Some other warning about field_name='parsed'")
