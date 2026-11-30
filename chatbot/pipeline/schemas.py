"""Structured outputs the LLM must return for its decision-making steps.

Using Pydantic schemas (via `with_structured_output`) means the model returns
validated fields instead of free text we would have to parse.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class QueryAnalysis(BaseModel):
    """How to treat the user's latest message."""

    intent: Literal["question", "small_talk"] = Field(
        description=(
            "'small_talk' only for greetings, thanks, goodbyes or questions about "
            "what the assistant can do. Anything asking for information, even "
            "if off-topic, is 'question'."
        )
    )
    standalone_question: str = Field(
        description=(
            "The user's question rewritten to be fully self-contained using the "
            "conversation history (resolve pronouns like 'it' or 'that'), phrased "
            "with the vocabulary an iPhone manual would use. Empty for small_talk."
        )
    )


class RelevanceGrades(BaseModel):
    """Which retrieved passages actually help answer the question."""

    relevant_ids: list[int] = Field(
        description=(
            "Numbers of the passages that contain information answering the "
            "question. Empty list if none of them do."
        )
    )
