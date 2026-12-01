"""Reranking: reorder retrieved chunks by how well they answer the question.

Vector search embeds the question and each chunk *separately* and compares the
two vectors. That is fast enough to search the whole collection, but it only
measures topical similarity. A reranker instead reads the question *together
with* each candidate and judges how well it answers it, which is more accurate
but too expensive to run over every chunk. So retrieval fetches a wide pool of
candidates and the reranker reorders them, keeping only the best few.

This module uses the chat model as a listwise reranker (the RankGPT approach):
one structured-output call sees all candidates at once and scores each 0-10.
It needs no extra model download, dependency or API key. The `Reranker`
protocol keeps the technique swappable (e.g. for a Cohere or cross-encoder
implementation) and lets tests inject a fake.
"""

from __future__ import annotations

import logging
from typing import Protocol

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from chatbot.pipeline import prompts
from chatbot.pipeline.schemas import RerankScores

logger = logging.getLogger(__name__)

MIN_SCORE = 0
MAX_SCORE = 10


class Reranker(Protocol):
    """Anything that can reorder documents by relevance to a query."""

    async def arerank(
        self, query: str, documents: list[Document], top_n: int
    ) -> list[Document]:
        """Return at most `top_n` documents, most relevant first."""
        ...


class LLMReranker:
    """Listwise reranker: one LLM call scores every candidate passage."""

    def __init__(self, llm: BaseChatModel) -> None:
        # Function calling, not the default strict JSON-schema mode: with this
        # nested schema (a list of {id, score} objects) strict mode measured
        # 6.5-8.7 s per call, over the 5 s rerank timeout, versus 1.6-2.0 s
        # here with the same prompt and output. The ids are still validated
        # in code (_collect_scores), so nothing relies on strict mode.
        self._scorer = llm.with_structured_output(
            RerankScores, method="function_calling"
        )

    async def arerank(
        self, query: str, documents: list[Document], top_n: int
    ) -> list[Document]:
        """Score all candidates in one call and keep the best `top_n`.

        Each kept chunk is a copy with its score in `metadata["rerank_score"]`,
        so the score shows up in logs and traces. Ties (and passages the model
        forgot to score, which count as 0) keep their vector search order,
        because Python's sort is stable.

        Raises:
            Exception: Whatever the LLM call raises; the graph node catches it
                and falls back to the vector search order.
        """
        if not documents:
            return []
        result: RerankScores = await self._scorer.ainvoke(
            [
                SystemMessage(content=prompts.RERANK_SYSTEM),
                HumanMessage(
                    content=prompts.RERANK_USER.format(
                        question=query, passages=prompts.format_passages(documents)
                    )
                ),
            ]
        )
        scores = _collect_scores(result, len(documents))
        order = sorted(range(len(documents)), key=lambda i: scores[i], reverse=True)
        return [_with_score(documents[i], scores[i]) for i in order[:top_n]]


def _collect_scores(result: RerankScores, count: int) -> list[int]:
    """Map the model's output onto one score per passage (by position).

    The model's output is validated rather than trusted: ids outside 1..count
    are ignored, a repeated id keeps its first score, scores are clamped to
    0-10, and any passage left unscored gets 0.
    """
    scores = [MIN_SCORE] * count
    seen: set[int] = set()
    for item in result.scores:
        if 1 <= item.id <= count and item.id not in seen:
            seen.add(item.id)
            scores[item.id - 1] = min(max(item.score, MIN_SCORE), MAX_SCORE)
    if len(seen) < count:
        logger.warning("Reranker scored %d of %d passages", len(seen), count)
    return scores


def _with_score(document: Document, score: int) -> Document:
    """Copy a chunk with its rerank score added (the original is not mutated)."""
    return Document(
        page_content=document.page_content,
        metadata={**document.metadata, "rerank_score": score},
    )
