"""Chainlit entry point: a thin layer between the chat UI and the RAG graph.

This file only handles the conversation plumbing (sessions, streaming, error
messages). All retrieval and answering logic lives in `chatbot.pipeline`.
"""

from __future__ import annotations

import logging
import time
from functools import lru_cache

import chainlit as cl
from langgraph.graph.state import CompiledStateGraph
from pydantic import ValidationError

from chatbot.pipeline.citations import format_sources
from chatbot.pipeline.graph import build_graph
from chatbot.pipeline.streaming import Reply, Token, stream_turn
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
    """Run the graph for one user message, streaming the answer as it is written.

    The reply (with its sources) is sent as soon as the graph produces it; the
    loop then keeps going while the graph finishes its memory step, so that
    step never delays what the user sees.
    """
    started = time.perf_counter()
    reply = cl.Message(content="")
    sent = False

    try:
        async for event in stream_turn(
            get_graph(), message.content, turn_config(cl.context.session.id)
        ):
            if isinstance(event, Token):
                await reply.stream_token(event.text)
            elif not sent:
                await _finish_reply(reply, event)
                sent = True
                logger.info("Reply ready in %.1fs", time.perf_counter() - started)
    except Exception:
        logger.exception("Turn failed")
        if not sent:
            await cl.Message(content=TURN_ERROR_MESSAGE).send()
        return

    if not sent:  # every graph path ends in a reply node, so this is a bug
        logger.error("Turn finished without a reply")
        await cl.Message(content=TURN_ERROR_MESSAGE).send()
        return
    logger.info("Turn completed in %.1fs", time.perf_counter() - started)


async def _finish_reply(reply: cl.Message, event: Reply) -> None:
    """Complete the reply message: fixed text if nothing streamed, then sources."""
    if not reply.content:  # refusals and input errors are not streamed
        reply.content = event.answer
    sources = format_sources(event.sources)
    if sources:
        await reply.stream_token(f"\n\n{sources}")
    await reply.send()
