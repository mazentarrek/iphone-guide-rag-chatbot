"""Application settings, read from environment variables (and `.env` locally).

Every setting the app or the ingestion script needs is declared here once, with
its type. Missing or malformed values fail at startup with a clear message
instead of halfway through a request. Secrets use `SecretStr`, so they are
masked if a Settings object is ever printed or logged.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed settings. Field names map to upper-case environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # --- Secrets (required, no defaults) ---
    openai_api_key: SecretStr
    qdrant_url: str
    qdrant_api_key: SecretStr

    # --- Models ---
    # "provider:model" string understood by LangChain's init_embeddings.
    embedding_model: str = "openai:text-embedding-3-small"
    # "provider:model" string understood by LangChain's init_chat_model.
    chat_model: str = "openai:gpt-6-luna"
    # Reasoning effort for the chat model: lower = faster. Four LLM calls run
    # per question, so latency matters more than deep reasoning here.
    chat_reasoning_effort: str = "low"
    # Per API call, then the OpenAI client retries (llm_max_retries). A normal
    # call takes 1-3 s; a stuck one should fail fast so its retry still fits
    # the 15 s response budget (with 30 s, one stuck call took a turn to 53 s).
    # For the streamed answer this limits the wait for the *next* chunk, not
    # the whole answer.
    llm_timeout_seconds: int = 10
    llm_max_retries: int = 2

    # --- Conversation / pipeline ---
    max_input_chars: int = 1000  # longer messages are rejected before any LLM call
    history_messages: int = 6  # recent messages given to the LLM (3 turns)
    max_retrieval_retries: int = 1  # query rewrites when nothing relevant is found

    # --- Retrieval and reranking ---
    # Vector search fetches a wide pool of candidates (cheap, but it compares
    # question and chunk only as two separate vectors). The LLM reranker then
    # reads the question together with every candidate and keeps the best few,
    # so grading and generation only ever see `rerank_top_n` chunks.
    retrieval_k: int = 12
    # Hybrid search: each query runs a vector search (meaning) and a BM25
    # keyword search (exact words) in one Qdrant call, and the two rankings
    # are merged. False: vector search only (the index works for both).
    hybrid_search: bool = True
    rerank_top_n: int = 5
    reranker_enabled: bool = True  # False: keep the vector search order
    # A rerank call normally takes 1-2 s. If the API is slow, give up and keep
    # the vector search order rather than risk the 15 s response budget.
    rerank_timeout_seconds: float = 5.0
    # The second search (after a query rewrite) runs only when the first found
    # nothing relevant, and usually ends in a refusal for a feature the guide
    # doesn't cover. Skipping the rerank there saves ~2 s on the slowest path;
    # the grader still checks every passage, so nothing unsupported can be
    # answered. The cost is a rare false refusal, never a wrong answer.
    rerank_on_retry: bool = False

    # --- Grounding check ---
    # After an answer is shown, one more LLM call lists any statement the
    # cited passages don't support, and a note under the answer says whether
    # it is fully grounded. It runs after the reply (no visible delay) and
    # never changes the answer; on a timeout or error it is skipped.
    grounding_check_enabled: bool = True
    grounding_timeout_seconds: float = 8.0

    # --- Memory ---
    # When the stored conversation grows past `memory_max_messages`, all but
    # the last `memory_keep_messages` are folded into a rolling summary (one
    # LLM call) and removed, so the history never grows without bound. With
    # 10 / 4 that happens every 4 turns (each turn adds a question + a reply).
    memory_max_messages: int = Field(default=10, ge=2)
    memory_keep_messages: int = Field(default=4, ge=0)

    # --- Observability (optional) ---
    # LangSmith tracing: one trace per chat turn with a child run per graph
    # node. Off unless LANGSMITH_TRACING=true and LANGSMITH_API_KEY are set.
    langsmith_tracing: bool = False
    langsmith_api_key: SecretStr | None = None
    langsmith_project: str = "iphone-guide-rag-chatbot"

    # --- Vector store ---
    collection_prefix: str = "iphone_guide"
    # A search normally takes under 1 s. A short timeout makes a dropped or
    # stalled connection fail fast, so the search step's retry policy can try
    # again within the 15 s response budget (a 30 s wait would exceed it).
    qdrant_timeout_seconds: int = 8
    # Ingestion uploads batches of chunks with their vectors, which can take
    # longer than a search, so it gets its own, generous timeout.
    qdrant_ingest_timeout_seconds: int = 60

    # --- Ingestion ---
    pdf_path: Path = Path("data/iphone_user_guide.pdf")
    embedding_batch_size: int = 64

    @model_validator(mode="after")
    def _check_memory_limits(self) -> Settings:
        """Folding must actually remove something, or memory isn't bounded."""
        if self.memory_keep_messages >= self.memory_max_messages:
            raise ValueError(
                "memory_keep_messages must be smaller than memory_max_messages"
            )
        return self

    @property
    def collection_name(self) -> str:
        """Collection name that includes the embedding model.

        Vectors from different embedding models are not comparable, so each
        model gets its own collection. If the configured model changes, the
        app looks for a different collection and fails clearly if it has not
        been ingested, instead of silently comparing incompatible vectors.
        """
        model = re.sub(r"[^A-Za-z0-9_-]", "-", self.embedding_model)
        return f"{self.collection_prefix}__{model}"


@lru_cache
def get_settings() -> Settings:
    """Return the settings, read once and reused (cached)."""
    return Settings()
