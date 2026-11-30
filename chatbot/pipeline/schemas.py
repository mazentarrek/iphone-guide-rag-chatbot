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


class PassageScore(BaseModel):
    """The reranker's score for one passage."""

    id: int = Field(description="The passage number shown in square brackets.")
    # No ge/le constraint here: the range is enforced in code (clamped), so an
    # out-of-range score is corrected instead of failing the whole call.
    score: int = Field(
        description=(
            "0 to 10: 10 = directly answers the question, 5 = related but only "
            "partly useful, 0 = unrelated or about a different feature."
        )
    )


class RerankScores(BaseModel):
    """Relevance scores for every candidate passage, used to reorder them."""

    scores: list[PassageScore] = Field(
        description="Exactly one entry for each passage, in any order."
    )


class RelevanceGrades(BaseModel):
    """Which retrieved passages actually help answer the question."""

    relevant_ids: list[int] = Field(
        description=(
            "Numbers of the passages that contain information answering the "
            "question. Empty list if none of them do."
        )
    )
