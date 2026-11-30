"""Chainlit entry point: a thin layer between the chat UI and the RAG graph.

This file only handles the conversation plumbing (sessions, streaming, error
messages). All retrieval and answering logic lives in `chatbot.pipeline`.
"""

from __future__ import annotations

import logging
from functools import lru_cache

import chainlit as cl
from langchain_core.messages import AIMessageChunk
from langgraph.graph.state import CompiledStateGraph
from pydantic import ValidationError

from chatbot.pipeline.citations import format_sources
from chatbot.pipeline.graph import build_graph
from chatbot.pipeline.nodes import GENERATE, RESPOND_SMALL_TALK
from chatbot.pipeline.state import new_turn_input
from chatbot.tracing import configure_tracing, turn_config
from chatbot.vectorstore import CollectionNotFoundError

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("app")

# Must run before any model is called: LangChain reads LANGSMITH_* from the
# environment when it starts a run. If the settings are invalid (e.g. a missing
# API key), don't crash on import: start_chat reports the problem to the user.
try:
    configure_tracing()
except ValidationError:
    logger.warning("Tracing not configured: settings could not be loaded")

# Only these nodes produce user-facing text worth streaming token by token.
# (The analysis and grading LLM calls return JSON the user should never see.)
STREAMED_NODES = {GENERATE, RESPOND_SMALL_TALK}

STARTUP_ERROR_MESSAGE = (
    "The assistant could not start: the document index is unavailable. "
    "Please check the server logs and configuration."
)
TURN_ERROR_MESSAGE = (
    "Sorry, something went wrong while answering (the AI service or the search "
    "index may be temporarily unavailable). Please try again in a moment."
)


@lru_cache
def get_graph() -> CompiledStateGraph:
    """Build the graph once per process and share it across all sessions.

    Conversations stay separate because each session uses its own thread_id.
    """
    return build_graph()


@cl.on_chat_start
async def start_chat() -> None:
    """Fail early and visibly if the index or credentials are not usable."""
    try:
        get_graph()
    except CollectionNotFoundError:
        logger.exception("Vector collection missing")
        await cl.Message(content=STARTUP_ERROR_MESSAGE).send()
    except Exception:
        logger.exception("Failed to build the RAG graph")
        await cl.Message(content=STARTUP_ERROR_MESSAGE).send()


@cl.on_message
async def handle_message(message: cl.Message) -> None:
    """Run the graph for one user message, streaming the answer as it is written."""
    config = turn_config(cl.context.session.id)
    reply = cl.Message(content="")

    try:
        graph = get_graph()
        async for chunk, metadata in graph.astream(
            new_turn_input(message.content), config, stream_mode="messages"
        ):
            if (
                metadata.get("langgraph_node") in STREAMED_NODES
                and isinstance(chunk, AIMessageChunk)
                and chunk.text
            ):
                await reply.stream_token(chunk.text)

        final_state = (await graph.aget_state(config)).values
    except Exception:
        logger.exception("Turn failed")
        await cl.Message(content=TURN_ERROR_MESSAGE).send()
        return

    # Fixed replies (refusals, input errors) are not streamed: show them now.
    if not reply.content:
        reply.content = final_state.get("answer", "")

    sources = format_sources(final_state.get("sources", []))
    if sources:
        await reply.stream_token(f"\n\n{sources}")

    await reply.send()
