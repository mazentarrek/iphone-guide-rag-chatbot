"""Tests for bounded conversation memory (rolling summary + recent window).

Small-talk turns are used because they are the cheapest path through the
graph: each one adds exactly two messages (the user's and the reply), which
makes the expected history easy to reason about.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from chatbot.config import Settings
from chatbot.pipeline.graph import build_graph
from chatbot.pipeline.schemas import QueryAnalysis
from chatbot.pipeline.state import new_turn_input
from tests.conftest import make_llm

CONFIG = {"configurable": {"thread_id": "memory-test"}}
SMALL_TALK = QueryAnalysis(intent="small_talk", standalone_question="")


async def run(graph, message: str) -> dict:
    return await graph.ainvoke(new_turn_input(message), CONFIG)


@pytest.mark.asyncio
async def test_short_conversation_is_not_summarized(settings, vector_store):
    llm = make_llm(["Hi 1", "Hi 2"], [SMALL_TALK, SMALL_TALK], [])
    graph = build_graph(settings, llm, vector_store)

    for message in ("hello", "hi again"):
        state = await run(graph, message)

    assert "summary" not in state
    assert len(state["messages"]) == 4


@pytest.mark.asyncio
async def test_old_messages_are_folded_into_summary(settings, vector_store):
    settings = settings.model_copy(
        update={"memory_max_messages": 4, "memory_keep_messages": 2}
    )
    llm = make_llm(
        ["Hi 1", "Hi 2", "Hi 3", "User greeted the assistant twice."],
        [SMALL_TALK] * 3,
        [],
    )
    graph = build_graph(settings, llm, vector_store)

    for message in ("hello", "hi again", "hey"):
        state = await run(graph, message)

    # Turn 3 brought the history to 6 > 4: the oldest 4 were summarized.
    assert state["summary"] == "User greeted the assistant twice."
    assert [m.text for m in state["messages"]] == ["hey", "Hi 3"]


@pytest.mark.asyncio
async def test_history_stays_bounded_over_16_turns(settings, vector_store):
    # Default limits (10 / 4): turns add 2 messages each, so the history is
    # folded after turns 6, 10 and 14. Script the replies in the order the
    # graph asks for them: a small-talk reply each turn, plus a summary
    # right after the turns that trigger a fold.
    replies, folds = [], 0
    for turn in range(1, 17):
        replies.append(f"Reply {turn}")
        if turn in (6, 10, 14):
            folds += 1
            replies.append(f"Summary {folds}")
    llm = make_llm(replies, [SMALL_TALK] * 16, [])
    graph = build_graph(settings, llm, vector_store)

    for turn in range(1, 17):
        state = await run(graph, f"Message {turn}")
        assert len(state["messages"]) <= settings.memory_max_messages

    assert state["summary"] == "Summary 3"
    # After the fold at turn 14 (4 kept), turns 15 and 16 added 4 more.
    assert [m.text for m in state["messages"]][:2] == ["Message 13", "Reply 13"]
    assert len(state["messages"]) == 8


@pytest.mark.asyncio
async def test_summary_is_given_to_query_analysis(settings, vector_store):
    settings = settings.model_copy(
        update={"memory_max_messages": 2, "memory_keep_messages": 0}
    )
    llm = make_llm(
        ["Hi 1", "Hi 2", "User asked about Airplane Mode.", "Hi 3"],
        [SMALL_TALK] * 3,
        [],
    )
    graph = build_graph(settings, llm, vector_store)

    await run(graph, "hello")
    await run(graph, "hi again")  # 4 messages > 2: all folded into the summary
    await run(graph, "can I schedule it?")

    last_analysis_prompt = llm.structured_inputs[-1][1][-1].content
    assert "User asked about Airplane Mode." in last_analysis_prompt


@pytest.mark.asyncio
async def test_failed_summary_keeps_history(settings, vector_store):
    settings = settings.model_copy(
        update={"memory_max_messages": 2, "memory_keep_messages": 0}
    )
    # No summary reply is scripted, so the summary call raises (the fake
    # model has run out of replies). The turn must still succeed.
    llm = make_llm(["Hi 1", "Hi 2"], [SMALL_TALK] * 2, [])
    graph = build_graph(settings, llm, vector_store)

    await run(graph, "hello")
    state = await run(graph, "hi again")

    assert state["answer"] == "Hi 2"
    assert "summary" not in state
    assert len(state["messages"]) == 4  # nothing removed without a summary


def test_keep_must_be_smaller_than_max():
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            openai_api_key="sk-test",
            qdrant_url="http://localhost:6333",
            qdrant_api_key="test",
            memory_max_messages=4,
            memory_keep_messages=4,
        )
