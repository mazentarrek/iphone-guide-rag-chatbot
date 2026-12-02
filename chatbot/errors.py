"""Turn failures into messages the user can act on.

When a turn or the startup fails, the generic "something went wrong" says
nothing about what to do. The common causes are recognisable from the
exception type: OpenAI's rate limit, quota, timeout or rejected key, a chat
model the key can't use, or Qdrant being unreachable or rejecting its key.
Each gets a specific message; anything else falls back to the generic one.

Exceptions are often wrapped (e.g. a timeout inside a client error), so the
whole chain of causes is searched.
"""

from __future__ import annotations

import openai
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

RATE_LIMITED = (
    "The AI service is receiving too many requests right now. Please wait a "
    "few seconds and try again."
)
QUOTA_EXCEEDED = (
    "The OpenAI account behind OPENAI_API_KEY has no remaining credit (quota "
    "exceeded). Please check its billing, then try again."
)
AI_UNREACHABLE = "The AI service didn't respond in time. Please try again in a moment."
AI_KEY_REJECTED = (
    "The AI service rejected the API key. Please check OPENAI_API_KEY in .env "
    "and restart the app."
)
MODEL_UNAVAILABLE = (
    "The configured AI model isn't available for this OpenAI key. Set "
    "CHAT_MODEL (or EMBEDDING_MODEL) in .env to a model the account can use, "
    "then restart the app."
)
INDEX_UNREACHABLE = (
    "The search index (Qdrant Cloud) can't be reached right now. Please try "
    "again in a moment."
)
INDEX_KEY_REJECTED = (
    "The search index rejected its API key. Please check QDRANT_API_KEY in "
    ".env and restart the app."
)
INDEX_NOT_FOUND = (
    "The search index wasn't found at QDRANT_URL. Please check QDRANT_URL in "
    ".env and restart the app."
)

QUOTA_CODE = "insufficient_quota"  # OpenAI's error code for an empty account


def _causes(error: BaseException) -> list[BaseException]:
    """The error and everything it was raised from, outermost first."""
    chain: list[BaseException] = []
    current: BaseException | None = error
    while current is not None and current not in chain:
        chain.append(current)
        current = current.__cause__ or current.__context__
    return chain


def _message_for(error: BaseException) -> str | None:
    """The specific message for one exception, or None if not recognised."""
    if isinstance(error, openai.RateLimitError):
        return QUOTA_EXCEEDED if error.code == QUOTA_CODE else RATE_LIMITED
    if isinstance(error, openai.AuthenticationError):
        return AI_KEY_REJECTED
    if isinstance(error, openai.NotFoundError | openai.PermissionDeniedError):
        # A model the key can't use comes back as 404 (or 403 on some plans).
        return MODEL_UNAVAILABLE
    if isinstance(error, openai.APIConnectionError):  # includes APITimeoutError
        return AI_UNREACHABLE
    if isinstance(error, ResponseHandlingException):  # no response from Qdrant
        return INDEX_UNREACHABLE
    if isinstance(error, UnexpectedResponse):
        if error.status_code in (401, 403):
            return INDEX_KEY_REJECTED
        if error.status_code == 404:
            return INDEX_NOT_FOUND
        return INDEX_UNREACHABLE
    return None


def user_message_for(error: BaseException, fallback: str) -> str:
    """A message telling the user what went wrong and what to do about it.

    Args:
        error: The exception that ended the turn or the startup.
        fallback: The generic message used when the cause isn't recognised.
    """
    for cause in _causes(error):
        if message := _message_for(cause):
            return message
    return fallback
