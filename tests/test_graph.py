"""End-to-end routing tests for the LangGraph pipeline with a scripted LLM.

Each test scripts the LLM's decisions and checks which path the graph took
and what the user would see. No network calls are made.
"""

from __future__ import annotations

import pytest
from httpx import Headers
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from chatbot.pipeline.graph import build_graph, is_transient_search_error
from chatbot.pipeline.prompts import REFUSAL_MESSAGE
from chatbot.pipeline.schemas import QueryAnalysis, RelevanceGrades
from chatbot.pipeline.state import new_turn_input
from tests.conftest import make_llm

CONFIG = {"configurable": {"thread_id": "test"}}


def question(text: str) -> QueryAnalysis:
    return QueryAnalysis(intent="question", standalone_question=text)


def grades(*ids: int) -> RelevanceGrades:
    return RelevanceGrades(target="feature", relevant_ids=list(ids))


async def run(graph, message: str) -> dict:
    return await graph.ainvoke(new_turn_input(message), CONFIG)


@pytest.mark.asyncio
async def test_small_talk_skips_retrieval(settings, vector_store):
    llm = make_llm(
        ["Hi there!"], [QueryAnalysis(intent="small_talk", standalone_question="")], []
    )
    state = await run(build_graph(settings, llm, vector_store), "hello")
    assert state["answer"] == "Hi there!"
    assert state["documents"] == [] and state["sources"] == []


@pytest.mark.asyncio
async def test_relevant_chunks_produce_cited_answer(settings, vector_store):
    llm = make_llm(
        ["Open Control Center [1]."], [question("Airplane Mode?")], [grades(1)]
    )
    state = await run(
        build_graph(settings, llm, vector_store), "How do I turn on Airplane Mode?"
    )
    assert state["answer"] == "Open Control Center [1]."
    assert len(state["sources"]) == 1


@pytest.mark.asyncio
async def test_nothing_relevant_retries_once_then_refuses(settings, vector_store):
    llm = make_llm(
        ["Face ID setup?"], [question("How do I use Face ID?")], [grades(), grades()]
    )
    state = await run(build_graph(settings, llm, vector_store), "How do I use Face ID?")
    assert state["answer"] == REFUSAL_MESSAGE
    assert state["retry_count"] == 1
    assert state["sources"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("message", ["   ", "x" * 1500])
async def test_invalid_input_is_rejected_without_llm_calls(
    settings, vector_store, message
):
    llm = make_llm([], [], [])  # any LLM call would fail: the queues are empty
    state = await run(build_graph(settings, llm, vector_store), message)
    assert state["input_error"] in {"empty", "too_long"}


@pytest.mark.asyncio
async def test_per_turn_state_is_reset_but_history_is_kept(settings, vector_store):
    llm = make_llm(
        ["Open Control Center [1].", "Hello!"],
        [
            question("Airplane Mode?"),
            QueryAnalysis(intent="small_talk", standalone_question=""),
        ],
        [grades(1)],
    )
    graph = build_graph(settings, llm, vector_store)
    await run(graph, "How do I turn on Airplane Mode?")
    state = await run(graph, "thanks")
    assert state["sources"] == []  # nothing leaks from the previous turn
    assert len(state["messages"]) == 4  # two user messages + two replies


@pytest.mark.asyncio
async def test_rewrite_changes_only_the_search_query(settings, vector_store):
    # The rewriter swaps the feature (the real Face ID -> Touch ID failure).
    llm = make_llm(
        ["How do I set up Touch ID?", "Answer [1]."],
        [question("How do I use Face ID?")],
        [grades(), grades(1)],
    )
    state = await run(build_graph(settings, llm, vector_store), "How do I use Face ID?")

    assert state["search_query"] == "How do I set up Touch ID?"
    assert state["standalone_question"] == "How do I use Face ID?"
    # The second grading (after the rewrite) still judges the user's question.
    grading_prompts = [
        messages[-1].content
        for schema, messages in llm.structured_inputs
        if schema is RelevanceGrades
    ]
    assert len(grading_prompts) == 2
    assert all("Question: How do I use Face ID?" in p for p in grading_prompts)
    assert not any("Touch ID" in p.split("Passages:")[0] for p in grading_prompts)


@pytest.mark.asyncio
async def test_small_talk_sees_only_the_latest_message(settings, vector_store):
    llm = make_llm(
        ["Open Control Center [1].", "You're welcome!"],
        [
            question("Airplane Mode?"),
            QueryAnalysis(intent="small_talk", standalone_question=""),
        ],
        [grades(1)],
    )
    graph = build_graph(settings, llm, vector_store)
    await run(graph, "How do I turn on Airplane Mode?")
    await run(graph, "thanks")

    small_talk_prompt = llm.plain_inputs[-1]
    assert [m.content for m in small_talk_prompt[1:]] == ["thanks"]
    # The earlier question and answer are not in the prompt at all.
    assert not any("Airplane" in m.content for m in small_talk_prompt)


class FlakyStore:
    """Wraps a vector store and fails the first `failures` searches."""

    def __init__(self, store, error: Exception, failures: int = 1) -> None:
        self._store, self._error, self.failures, self.calls = store, error, failures, 0

    def similarity_search(self, query, k=4, **kwargs):
        self.calls += 1
        if self.calls <= self.failures:
            raise self._error
        return self._store.similarity_search(query, k=k, **kwargs)


@pytest.mark.asyncio
async def test_dropped_search_connection_is_retried(settings, vector_store):
    store = FlakyStore(vector_store, ResponseHandlingException(OSError("reset")))
    llm = make_llm(["Open Control Center [1]."], [question("Airplane?")], [grades(1)])
    state = await run(build_graph(settings, llm, store), "Airplane Mode?")
    assert store.calls == 2  # failed once, then succeeded
    assert state["answer"] == "Open Control Center [1]."


def test_only_transient_search_errors_are_retried():
    assert is_transient_search_error(ResponseHandlingException(OSError("reset")))
    assert is_transient_search_error(
        UnexpectedResponse(503, "Service Unavailable", b"", Headers())
    )
    assert not is_transient_search_error(
        UnexpectedResponse(404, "Not Found", b"", Headers())
    )
    assert not is_transient_search_error(ValueError("bad query"))
