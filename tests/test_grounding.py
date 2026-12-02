"""Tests for the grounding check that runs after an answer is shown."""

from __future__ import annotations

import pytest

from chatbot.pipeline.graph import build_graph
from chatbot.pipeline.progress import describe_step
from chatbot.pipeline.schemas import GroundingCheck
from chatbot.pipeline.streaming import GroundingChecked, Reply, stream_turn
from tests.conftest import make_llm
from tests.test_graph import grades, question

CONFIG = {"configurable": {"thread_id": "grounding-test"}}


@pytest.fixture
def grounded_settings(settings):
    return settings.model_copy(update={"grounding_check_enabled": True})


def answering_llm(*checks: GroundingCheck):
    llm = make_llm(
        ["Open Control Center [1]."], [question("Airplane Mode?")], [grades(1)]
    )
    llm.checks = list(checks)
    return llm


async def run(graph, message="How do I turn on Airplane Mode?"):
    return [event async for event in stream_turn(graph, message, CONFIG)]


@pytest.mark.asyncio
async def test_grounded_answer_is_reported_after_the_reply(
    grounded_settings, vector_store
):
    llm = answering_llm(GroundingCheck(unsupported_claims=[]))
    events = await run(build_graph(grounded_settings, llm, vector_store))

    [reply] = [e for e in events if isinstance(e, Reply)]
    [checked] = [e for e in events if isinstance(e, GroundingChecked)]
    assert checked.unsupported == []
    assert events.index(reply) < events.index(checked)  # no delay to the reply
    # The checker was given the answer and the passages it was written from.
    _, messages = llm.structured_inputs[-1]
    assert "Open Control Center [1]." in messages[-1].content
    assert "Answer to check:" in messages[-1].content


@pytest.mark.asyncio
async def test_unsupported_statements_are_reported_but_the_answer_is_kept(
    grounded_settings, vector_store
):
    llm = answering_llm(GroundingCheck(unsupported_claims=["Costs $5", "  "]))
    graph = build_graph(grounded_settings, llm, vector_store)
    events = await run(graph)

    [checked] = [e for e in events if isinstance(e, GroundingChecked)]
    assert checked.unsupported == ["Costs $5"]  # blank entries dropped
    state = (await graph.aget_state(CONFIG)).values
    assert state["answer"] == "Open Control Center [1]."  # advisory only


@pytest.mark.asyncio
async def test_failed_check_is_skipped_without_failing_the_turn(
    grounded_settings, vector_store
):
    llm = answering_llm()  # no scripted result: the check's call fails
    graph = build_graph(grounded_settings, llm, vector_store)
    events = await run(graph)

    assert any(isinstance(e, Reply) for e in events)
    assert not any(isinstance(e, GroundingChecked) for e in events)
    state = (await graph.aget_state(CONFIG)).values
    assert state["grounding"] == {"checked": False, "unsupported": []}


@pytest.mark.asyncio
async def test_check_only_runs_for_answers_from_the_guide(
    grounded_settings, vector_store
):
    llm = make_llm(["Face ID?"], [question("Face ID?")], [grades(), grades()])
    events = await run(build_graph(grounded_settings, llm, vector_store), "Face ID?")
    assert not any(isinstance(e, GroundingChecked) for e in events)  # a refusal


@pytest.mark.asyncio
async def test_disabled_check_is_not_part_of_the_graph(settings, vector_store):
    graph = build_graph(settings, answering_llm(), vector_store)
    assert "check_grounding" not in graph.get_graph().nodes


def test_step_text_for_each_outcome():
    ok = {"grounding": {"checked": True, "unsupported": []}}
    bad = {"grounding": {"checked": True, "unsupported": ["Costs $5"]}}
    skipped = {"grounding": {"checked": False, "unsupported": []}}
    assert describe_step("check_grounding", ok, {}).startswith("Every statement")
    assert "- Costs $5" in describe_step("check_grounding", bad, {})
    assert describe_step("check_grounding", skipped, {}).startswith("Skipped")
