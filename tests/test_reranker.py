"""Tests for reranking: the LLM reranker's ordering and its place in the graph.

The LLM is scripted (no network), so these tests check our logic around the
model's scores: sorting, validation of its output, and the fallback path.
"""

from __future__ import annotations

import asyncio

import pytest
from langchain_core.documents import Document

from chatbot.pipeline.graph import build_graph
from chatbot.pipeline.reranker import LLMReranker
from chatbot.pipeline.schemas import PassageScore, QueryAnalysis, RerankScores
from chatbot.pipeline.state import new_turn_input
from tests.conftest import make_llm
from tests.test_graph import CONFIG, grades, question


def docs(*names: str) -> list[Document]:
    return [Document(page_content=n, metadata={"pages": [1]}) for n in names]


def ranking(**scores: int) -> RerankScores:
    """ranking(p1=3, p2=9) -> scores for passages 1 and 2."""
    return RerankScores(
        scores=[PassageScore(id=int(k[1:]), score=v) for k, v in scores.items()]
    )


async def rerank_with(result: RerankScores, documents, top_n: int) -> list[str]:
    llm = make_llm([], [], [], rankings=[result])
    kept = await LLMReranker(llm).arerank("question", documents, top_n)
    return [d.page_content for d in kept]


# --- LLMReranker ------------------------------------------------------------


@pytest.mark.asyncio
async def test_sorts_by_score_and_keeps_top_n():
    result = ranking(p1=2, p2=9, p3=5, p4=7)
    assert await rerank_with(result, docs("a", "b", "c", "d"), 2) == ["b", "d"]


@pytest.mark.asyncio
async def test_ties_keep_vector_search_order():
    result = ranking(p1=5, p2=8, p3=5)
    assert await rerank_with(result, docs("a", "b", "c"), 3) == ["b", "a", "c"]


@pytest.mark.asyncio
async def test_score_is_stored_on_a_copy():
    originals = docs("a", "b")
    llm = make_llm([], [], [], rankings=[ranking(p1=4, p2=9)])
    kept = await LLMReranker(llm).arerank("question", originals, 2)
    assert [d.metadata["rerank_score"] for d in kept] == [9, 4]
    assert "rerank_score" not in originals[0].metadata  # input not mutated


@pytest.mark.asyncio
async def test_invalid_model_output_is_sanitized():
    result = RerankScores(
        scores=[
            PassageScore(id=7, score=10),  # no passage 7: ignored
            PassageScore(id=2, score=15),  # clamped to 10
            PassageScore(id=2, score=0),  # duplicate: first score wins
            PassageScore(id=3, score=-4),  # clamped to 0
        ]  # passage 1 never scored: counts as 0
    )
    assert await rerank_with(result, docs("a", "b", "c"), 3) == ["b", "a", "c"]


@pytest.mark.asyncio
async def test_no_candidates_means_no_llm_call():
    llm = make_llm([], [], [], rankings=[])  # any call would fail: empty queue
    assert await LLMReranker(llm).arerank("question", [], 5) == []


# --- The rerank node in the graph ---------------------------------------------


class ReversingReranker:
    """Fake reranker: reverses the candidates and keeps the top N."""

    def __init__(self) -> None:
        self.calls = 0

    async def arerank(self, query, documents, top_n):
        self.calls += 1
        return list(reversed(documents))[:top_n]


class FailingReranker:
    async def arerank(self, query, documents, top_n):
        raise RuntimeError("reranker unavailable")


class SlowReranker:
    """Fake reranker that takes longer than the configured timeout."""

    async def arerank(self, query, documents, top_n):
        await asyncio.sleep(5)
        return list(reversed(documents))[:top_n]


async def run(graph, message: str) -> dict:
    return await graph.ainvoke(new_turn_input(message), CONFIG)


@pytest.mark.asyncio
async def test_reranker_sits_between_retrieval_and_grading(settings, vector_store):
    settings = settings.model_copy(update={"retrieval_k": 3, "rerank_top_n": 2})
    reranker = ReversingReranker()
    llm = make_llm(["Answer [1]."], [question("Airplane Mode?")], [grades(1)])
    graph = build_graph(settings, llm, vector_store, reranker=reranker)

    state = await run(graph, "How do I turn on Airplane Mode?")

    assert reranker.calls == 1
    assert len(state["documents"]) == 3  # wide candidate pool
    assert state["reranked_documents"] == list(reversed(state["documents"]))[:2]
    # Grading only ever sees the reranked chunks.
    assert state["relevant_documents"] == state["reranked_documents"][:1]


@pytest.mark.asyncio
async def test_failing_reranker_falls_back_to_vector_order(settings, vector_store):
    settings = settings.model_copy(update={"retrieval_k": 3, "rerank_top_n": 2})
    llm = make_llm(["Answer [1]."], [question("Airplane Mode?")], [grades(1)])
    graph = build_graph(settings, llm, vector_store, reranker=FailingReranker())

    state = await run(graph, "How do I turn on Airplane Mode?")

    assert state["reranked_documents"] == state["documents"][:2]
    assert state["answer"] == "Answer [1]."  # the turn still succeeds


@pytest.mark.asyncio
async def test_second_search_skips_reranking_by_default(settings, vector_store):
    reranker = ReversingReranker()
    llm = make_llm(
        ["Face ID setup?"], [question("How do I use Face ID?")], [grades(), grades()]
    )
    graph = build_graph(settings, llm, vector_store, reranker=reranker)

    state = await run(graph, "How do I use Face ID?")

    assert reranker.calls == 1  # first search only, not after the rewrite
    # The grader still saw passages from the second search, in search order.
    top_n = settings.rerank_top_n
    assert state["reranked_documents"] == state["documents"][:top_n]


@pytest.mark.asyncio
async def test_retry_reranks_again_when_enabled(settings, vector_store):
    settings = settings.model_copy(update={"rerank_on_retry": True})
    reranker = ReversingReranker()
    llm = make_llm(
        ["Face ID setup?"], [question("How do I use Face ID?")], [grades(), grades()]
    )
    graph = build_graph(settings, llm, vector_store, reranker=reranker)

    await run(graph, "How do I use Face ID?")

    assert reranker.calls == 2  # once per retrieval: original and rewritten query


@pytest.mark.asyncio
async def test_enabled_setting_uses_the_llm_reranker(settings, vector_store):
    settings = settings.model_copy(
        update={"reranker_enabled": True, "retrieval_k": 3, "rerank_top_n": 1}
    )
    llm = make_llm(
        ["Answer [1]."],
        [QueryAnalysis(intent="question", standalone_question="Do Not Disturb?")],
        [grades(1)],
        rankings=[ranking(p1=1, p2=2, p3=9)],
    )
    graph = build_graph(settings, llm, vector_store)

    state = await run(graph, "How do I schedule quiet hours?")

    best = state["reranked_documents"]
    assert len(best) == 1
    assert best[0].page_content == state["documents"][2].page_content
    assert best[0].metadata["rerank_score"] == 9


@pytest.mark.asyncio
async def test_slow_reranker_times_out_to_vector_order(settings, vector_store):
    settings = settings.model_copy(
        update={"retrieval_k": 3, "rerank_top_n": 2, "rerank_timeout_seconds": 0.05}
    )
    llm = make_llm(["Answer [1]."], [question("Airplane Mode?")], [grades(1)])
    graph = build_graph(settings, llm, vector_store, reranker=SlowReranker())

    started = asyncio.get_running_loop().time()
    state = await run(graph, "How do I turn on Airplane Mode?")

    assert asyncio.get_running_loop().time() - started < 2  # did not wait 5 s
    assert state["reranked_documents"] == state["documents"][:2]
    assert state["answer"] == "Answer [1]."
