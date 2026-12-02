"""Tests for turning a graph run into UI events (tokens, then one reply)."""

from __future__ import annotations

import pytest

from chatbot.pipeline.graph import build_graph
from chatbot.pipeline.prompts import REFUSAL_MESSAGE
from chatbot.pipeline.schemas import QueryAnalysis
from chatbot.pipeline.streaming import (
    Reply,
    StepFinished,
    StepStarted,
    Token,
    stream_turn,
)
from tests.conftest import make_llm
from tests.test_graph import grades, question

CONFIG = {"configurable": {"thread_id": "stream-test"}}
SMALL_TALK = QueryAnalysis(intent="small_talk", standalone_question="")


async def collect(graph, message: str) -> list[Token | Reply]:
    return [event async for event in stream_turn(graph, message, CONFIG)]


def replies(events) -> list[Reply]:
    return [e for e in events if isinstance(e, Reply)]


@pytest.mark.asyncio
async def test_answer_is_streamed_then_completed_with_sources(settings, vector_store):
    llm = make_llm(
        ["Open Control Center [1]."], [question("Airplane Mode?")], [grades(1)]
    )
    events = await collect(build_graph(settings, llm, vector_store), "Airplane Mode?")

    tokens = "".join(e.text for e in events if isinstance(e, Token))
    assert tokens == "Open Control Center [1]."
    assert isinstance(events[-1], Reply)  # the reply comes after all tokens
    [reply] = replies(events)
    assert reply.answer == "Open Control Center [1]."
    assert len(reply.sources) == 1


@pytest.mark.asyncio
async def test_refusal_is_a_reply_without_tokens(settings, vector_store):
    llm = make_llm(
        ["Face ID setup?"], [question("Face ID?")], [grades(), grades()]
    )  # the only plain reply is the rewrite, which must not be streamed
    events = await collect(build_graph(settings, llm, vector_store), "Face ID?")

    assert not any(isinstance(e, Token) for e in events)
    [reply] = replies(events)
    assert reply.answer == REFUSAL_MESSAGE.format(target="feature")
    assert reply.sources == []
    assert reply.standalone_question == "Face ID?"


@pytest.mark.asyncio
async def test_rejected_input_is_a_reply(settings, vector_store):
    events = await collect(
        build_graph(settings, make_llm([], [], []), vector_store), " "
    )
    [reply] = replies(events)
    assert reply.answer and reply.sources == []


@pytest.mark.asyncio
async def test_reply_arrives_before_the_memory_step(settings, vector_store):
    settings = settings.model_copy(
        update={"memory_max_messages": 2, "memory_keep_messages": 0}
    )
    llm = make_llm(["Hi 1", "Hi 2", "User said hello twice."], [SMALL_TALK] * 2, [])
    graph = build_graph(settings, llm, vector_store)
    await collect(graph, "hello")

    summary_when_reply_arrived = "unset"
    async for event in stream_turn(graph, "hi again", CONFIG):
        if isinstance(event, Reply):
            state = (await graph.aget_state(CONFIG)).values
            summary_when_reply_arrived = state.get("summary")

    assert summary_when_reply_arrived is None  # memory hadn't run yet
    final = (await graph.aget_state(CONFIG)).values
    assert final["summary"] == "User said hello twice."  # but it did run after


def steps(events) -> list[tuple[str, str]]:
    """(event type, node) for every step event, in order."""
    return [
        (type(e).__name__, e.node)
        for e in events
        if isinstance(e, StepStarted | StepFinished)
    ]


@pytest.mark.asyncio
async def test_each_step_starts_then_finishes_before_the_reply(settings, vector_store):
    llm = make_llm(["Open Control Center [1]."], [question("Airplane?")], [grades(1)])
    events = await collect(build_graph(settings, llm, vector_store), "Airplane?")

    nodes = ["analyze_query", "retrieve", "rerank", "grade_documents", "generate"]
    assert steps(events) == [
        (kind, node) for node in nodes for kind in ("StepStarted", "StepFinished")
    ]
    finished = [e for e in events if isinstance(e, StepFinished)]
    assert all(e.seconds >= 0 and e.summary for e in finished)
    grading = next(e for e in finished if e.node == "grade_documents")
    assert grading.label == "relevance check"
    assert grading.summary.startswith("Looked for **feature**: 1 of")
    assert events.index(finished[-1]) < events.index(replies(events)[0])


@pytest.mark.asyncio
async def test_refusal_shows_the_retry_and_the_second_search(settings, vector_store):
    llm = make_llm(["Face ID setup?"], [question("Face ID?")], [grades(), grades()])
    events = await collect(build_graph(settings, llm, vector_store), "Face ID?")

    finished = [e.node for e in events if isinstance(e, StepFinished)]
    assert finished == [
        "analyze_query",
        "retrieve",
        "rerank",
        "grade_documents",
        "rewrite_query",
        "retrieve",
        "rerank",
        "grade_documents",
        "refuse",
    ]
    second_search = [e for e in events if isinstance(e, StepFinished)][5]
    assert second_search.summary.startswith("Second search for “Face ID setup?”")


@pytest.mark.asyncio
async def test_memory_step_appears_only_when_it_folds(settings, vector_store):
    settings = settings.model_copy(
        update={"memory_max_messages": 2, "memory_keep_messages": 0}
    )
    llm = make_llm(["Hi 1", "Hi 2", "User said hello twice."], [SMALL_TALK] * 2, [])
    graph = build_graph(settings, llm, vector_store)
    first = await collect(graph, "hello")
    second = await collect(graph, "hi again")

    assert ("StepFinished", "summarize_memory") not in steps(first)
    assert steps(second)[-1] == ("StepFinished", "summarize_memory")
    assert ("StepStarted", "summarize_memory") not in steps(second)  # no spinner
