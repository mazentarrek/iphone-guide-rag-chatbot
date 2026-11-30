"""Run one chat turn and turn the graph's output into UI-ready events.

The graph is streamed in two modes at once:
- "messages": LLM tokens as they are generated, used to show the answer
  being written. Only the nodes that write user-facing text are passed on
  (the analysis, reranking and grading calls return JSON nobody should see).
- "updates": each node's state update as soon as the node finishes, used to
  know when the reply is complete.

A `Reply` event is emitted the moment a reply node finishes, which is before
the memory step (`summarize_memory`) runs. So the user sees the full answer
and its sources without waiting for the summary LLM call.

Keeping this out of `app.py` makes it testable without Chainlit.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass, field

from langchain_core.messages import AIMessageChunk
from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph

from chatbot.pipeline.nodes import (
    FORMAT_CITATIONS,
    GENERATE,
    REFUSE,
    REJECT_INPUT,
    RESPOND_SMALL_TALK,
)
from chatbot.pipeline.state import new_turn_input

# Nodes whose LLM output is the user-facing answer, streamed token by token.
STREAMED_NODES = frozenset({GENERATE, RESPOND_SMALL_TALK})
# The reply is complete once one of these has run (one per turn, whatever the
# path). Refusals and input errors are fixed text, so they are not streamed
# and only arrive here.
REPLY_NODES = frozenset({FORMAT_CITATIONS, REFUSE, REJECT_INPUT, RESPOND_SMALL_TALK})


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


async def stream_turn(
    graph: CompiledStateGraph, message: str, config: RunnableConfig
) -> AsyncIterator[Token | Reply]:
    """Run the graph for one user message, yielding tokens and then the reply.

    Callers must keep iterating after the `Reply`: the graph then runs the
    memory step, and stopping early would cancel it.
    """
    answer, sources, standalone = "", [], ""
    async for mode, data in graph.astream(
        new_turn_input(message), config, stream_mode=["messages", "updates"]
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

        # mode == "updates": {node_name: the state keys that node returned}.
        # A node that changes nothing (memory below its limit) reports None.
        for node, update in data.items():
            update = update or {}
            answer = update.get("answer", answer)
            sources = update.get("sources", sources)
            standalone = update.get("standalone_question", standalone)
            if node in REPLY_NODES:
                yield Reply(
                    answer=answer, sources=sources, standalone_question=standalone
                )
