"""Tests for the user-facing messages shown when a turn or startup fails."""

from __future__ import annotations

import httpx2
import openai
import pytest
from httpx import Headers
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from chatbot import errors
from chatbot.errors import user_message_for

FALLBACK = "Sorry, something went wrong."
REQUEST = httpx2.Request("POST", "https://api.openai.com/v1/chat/completions")


def openai_error(cls, status: int, code: str | None = None):
    """An OpenAI status error as the SDK raises it (body = the error object)."""
    response = httpx2.Response(status, request=REQUEST)
    return cls("error", response=response, body={"code": code} if code else None)


def qdrant_error(status: int) -> UnexpectedResponse:
    return UnexpectedResponse(status, "reason", b"", Headers())


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (openai_error(openai.RateLimitError, 429), errors.RATE_LIMITED),
        (
            openai_error(openai.RateLimitError, 429, "insufficient_quota"),
            errors.QUOTA_EXCEEDED,
        ),
        (openai_error(openai.AuthenticationError, 401), errors.AI_KEY_REJECTED),
        (
            openai_error(openai.NotFoundError, 404, "model_not_found"),
            errors.MODEL_UNAVAILABLE,
        ),
        (openai.APITimeoutError(request=REQUEST), errors.AI_UNREACHABLE),
        (openai.APIConnectionError(request=REQUEST), errors.AI_UNREACHABLE),
        (ResponseHandlingException(OSError("reset")), errors.INDEX_UNREACHABLE),
        (qdrant_error(401), errors.INDEX_KEY_REJECTED),
        (qdrant_error(403), errors.INDEX_KEY_REJECTED),
        (qdrant_error(404), errors.INDEX_NOT_FOUND),
        (qdrant_error(503), errors.INDEX_UNREACHABLE),
    ],
)
def test_known_failures_get_a_specific_message(error, expected):
    assert user_message_for(error, FALLBACK) == expected


def test_unknown_failures_get_the_fallback():
    assert user_message_for(ValueError("bug"), FALLBACK) == FALLBACK


def test_wrapped_errors_are_recognised_through_their_cause():
    try:
        try:
            raise openai_error(openai.RateLimitError, 429)
        except openai.RateLimitError as inner:
            raise RuntimeError("node failed") from inner
    except RuntimeError as outer:
        assert user_message_for(outer, FALLBACK) == errors.RATE_LIMITED
