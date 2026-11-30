"""Model factories: the only place where models are constructed.

Ingestion and retrieval both call `get_embeddings()`, so they always use the
same embedding model. Swapping models means changing `EMBEDDING_MODEL` in the
environment (and re-running ingestion), not editing code.
"""

from __future__ import annotations

import warnings

from langchain.chat_models import init_chat_model
from langchain.embeddings import init_embeddings
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

from chatbot.config import Settings, get_settings

DIMENSION_PROBE_TEXT = "dimension probe"

# langchain-openai's structured output stores the parsed Pydantic object in a
# response field named `parsed` that is typed as None. Pydantic then emits a
# harmless "serializer warnings" UserWarning on every structured call (about
# four per question), flooding the logs. Only warnings about that `parsed`
# field are silenced; any other serializer warning still shows.
# `[\s\S]*` spans the line breaks inside the warning text.
PARSED_FIELD_WARNING = r"Pydantic serializer warnings:[\s\S]*field_name='parsed'"
warnings.filterwarnings("ignore", message=PARSED_FIELD_WARNING, category=UserWarning)


def get_embeddings(settings: Settings | None = None) -> Embeddings:
    """Build the embedding model named in the settings.

    Args:
        settings: App settings. Defaults to the cached global settings.

    Returns:
        A LangChain `Embeddings` instance. Callers depend only on this
        interface (`embed_documents` / `embed_query`), not on a provider class.

    Note:
        The API key passed here is the OpenAI key. Switching to another
        provider means adding that provider's key to `Settings` and passing it
        here; nothing else in the codebase changes.
    """
    settings = settings or get_settings()
    return init_embeddings(
        settings.embedding_model,
        api_key=settings.openai_api_key.get_secret_value(),
    )


def get_chat_model(settings: Settings | None = None) -> BaseChatModel:
    """Build the chat model named in the settings.

    One model serves every LLM step (query analysis, grading, rewriting,
    generation). Timeouts and retries are set here so a slow or failing API
    call surfaces as an error instead of hanging the conversation.
    """
    settings = settings or get_settings()
    return init_chat_model(
        settings.chat_model,
        api_key=settings.openai_api_key.get_secret_value(),
        reasoning_effort=settings.chat_reasoning_effort,
        timeout=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
    )


def embedding_dimension(embeddings: Embeddings) -> int:
    """Return the vector size the model produces, by embedding a probe text.

    Asking the model avoids hardcoding a dimension that would silently become
    wrong if the model is changed.
    """
    return len(embeddings.embed_query(DIMENSION_PROBE_TEXT))
