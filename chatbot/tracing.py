"""Optional LangSmith tracing.

LangChain and LangGraph trace automatically when the LANGSMITH_* environment
variables are set: no code changes in the nodes are needed. With tracing on,
every chat turn appears in LangSmith as one run (named "chat_turn" by the app),
with a child run per graph node showing its inputs, outputs, token usage and
latency, which makes it easy to see *why* a question was refused or which
chunks the reranker kept.

Why this module exists: pydantic-settings reads `.env` into the Settings object
but does not export the values to the process environment, which is where the
LangSmith client looks. So the settings are copied there explicitly, once, at
startup.
"""

from __future__ import annotations

import logging
import os

from chatbot.config import Settings, get_settings

logger = logging.getLogger(__name__)


def configure_tracing(settings: Settings | None = None) -> bool:
    """Turn LangSmith tracing on or off from the settings.

    Returns True when tracing is enabled. When it is not (disabled, or enabled
    without an API key), LANGSMITH_TRACING is set to "false" explicitly, so a
    stray variable in the environment can't make LangChain try to send traces
    and log an error on every call.
    """
    settings = settings or get_settings()
    if settings.langsmith_tracing and settings.langsmith_api_key is None:
        logger.warning(
            "LANGSMITH_TRACING is true but LANGSMITH_API_KEY is missing; "
            "tracing stays off"
        )
    if not settings.langsmith_tracing or settings.langsmith_api_key is None:
        os.environ["LANGSMITH_TRACING"] = "false"
        return False

    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGSMITH_API_KEY"] = settings.langsmith_api_key.get_secret_value()
    os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project
    logger.info("LangSmith tracing enabled (project %r)", settings.langsmith_project)
    return True


def turn_config(session_id: str) -> dict:
    """LangGraph run config for one chat turn.

    - thread_id: which conversation the checkpointer loads and saves.
    - run_name: the trace's name in LangSmith (instead of "LangGraph").
    - metadata.session_id: LangSmith groups runs that share a session_id into
      one thread, so a whole conversation can be read turn by turn.
    """
    return {
        "configurable": {"thread_id": session_id},
        "run_name": "chat_turn",
        "metadata": {"session_id": session_id},
    }
