"""Run one chat turn and turn the graph's output into UI-ready events.

The graph is streamed in three modes at once:
- "messages": LLM tokens as they are generated, used to show the answer
  being written. Only the nodes that write user-facing text are passed on
  (the analysis, reranking and grading calls return JSON nobody should see).
- "tasks": an event when each node starts, so the UI can show a step as
  running ("Using reranking") while it works.
- "updates": each node's state update as soon as the node finishes, used to
  describe what the step did and to know when the reply is complete.

A `Reply` event is emitted the moment a reply node finishes, which is before
the memory step (`summarize_memory`) runs. So the user sees the full answer
and its sources without waiting for the summary LLM call.

Keeping this out of `app.py` makes it testable without Chainlit.
"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

from langchain_core.messages import AIMessageChunk
from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph

from chatbot.pipeline.nodes import (
    CHECK_GROUNDING,
    FORMAT_CITATIONS,
    GENERATE,
    REFUSE,
    REFUSE_OUT_OF_SCOPE,
    REJECT_INPUT,
    RESPOND_SMALL_TALK,
)
from chatbot.pipeline.progress import LIVE_STEPS, STEP_LABELS, describe_step
from chatbot.pipeline.state import new_turn_input

# Nodes whose LLM output is the user-facing answer, streamed token by token.
STREAMED_NODES = frozenset({GENERATE, RESPOND_SMALL_TALK})
# The reply is complete once one of these has run (one per turn, whatever the
# path). Refusals and input errors are fixed text, so they are not streamed
# and only arrive here.
REPLY_NODES = frozenset(
    {FORMAT_CITATIONS, REFUSE, REFUSE_OUT_OF_SCOPE, REJECT_INPUT, RESPOND_SMALL_TALK}
)


@dataclass(frozen=True)
class Token:
    """A piece of the answer as it is being generated."""

    text: str


@dataclass(frozen=True)
class Reply:
    """The finished reply: full answer text, its citations, and the question
    as the assistant understood it (empty for small talk and input errors)."""

    answer: str
    sources: list[dict] = field(default_factory=list)
    standalone_question: str = ""


@dataclass(frozen=True)
class StepStarted:
    """A pipeline step began (shown as running in the UI)."""

    node: str
    label: str


@dataclass(frozen=True)
class StepFinished:
    """A pipeline step ended: what it did, in Markdown, and how long it took."""

    node: str
    label: str
    summary: str
    seconds: float


@dataclass(frozen=True)
class GroundingChecked:
    """Result of the grounding check, which arrives after the reply."""

    unsupported: list[str]  # statements the passages don't support (empty: all)


Event = Token | Reply | StepStarted | StepFinished | GroundingChecked


async def stream_turn(
    graph: CompiledStateGraph, message: str, config: RunnableConfig
) -> AsyncIterator[Event]:
    """Run the graph for one user message, yielding events as they happen.

    Order: step events as nodes start and finish, answer tokens while the
    answer is written, then the `Reply`. Callers must keep iterating after
    the `Reply`: the graph then runs the memory step, and stopping early
    would cancel it.
    """
    turn = dict(new_turn_input(message))  # everything produced so far
    started_at: dict[str, float] = {}  # node -> when it started
    async for mode, data in graph.astream(
        new_turn_input(message), config, stream_mode=["messages", "tasks", "updates"]
    ):
        if mode == "messages":
            chunk, metadata = data
            if (
                metadata.get("langgraph_node") in STREAMED_NODES
                and isinstance(chunk, AIMessageChunk)
                and chunk.text
            ):
                yield Token(chunk.text)
            continue

        if mode == "tasks":
            # One event when a node starts (it has "input") and one when it
            # ends; only starts are needed, ends are handled with the update.
            node = data["name"]
            if "input" in data:
                started_at[node] = time.perf_counter()
                if node in LIVE_STEPS:
                    yield StepStarted(node, STEP_LABELS[node])
            continue

        # mode == "updates": {node_name: the state keys that node returned}.
        # A node that changes nothing (memory below its limit) reports None.
        for node, update in data.items():
            update = update or {}
            turn |= update
            summary = describe_step(node, update, turn)
            if summary is not None:
                seconds = time.perf_counter() - started_at.get(
                    node, time.perf_counter()
                )
                yield StepFinished(node, STEP_LABELS[node], summary, seconds)
            if node == CHECK_GROUNDING and update.get("grounding", {}).get("checked"):
                yield GroundingChecked(list(update["grounding"]["unsupported"]))
            if node in REPLY_NODES:
                yield Reply(
                    answer=turn["answer"],
                    sources=turn["sources"],
                    standalone_question=turn["standalone_question"],
                )
