"""Shared test fixtures: offline settings, a scripted fake LLM and an in-memory store.

Nothing here calls OpenAI or Qdrant, so the tests run without API keys,
without network access, and give the same result every time.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langchain_core.vectorstores import InMemoryVectorStore
from pydantic import Field

from chatbot.config import Settings
from chatbot.pipeline.schemas import QueryAnalysis

PDF_PATH = Path(__file__).resolve().parent.parent / "data" / "iphone_user_guide.pdf"


@pytest.fixture
def settings() -> Settings:
    """Settings with dummy secrets, ignoring any real .env file."""
    return Settings(
        _env_file=None,
        openai_api_key="sk-test",
        qdrant_url="http://localhost:6333",
        qdrant_api_key="test",
    )


class ScriptedLLM(GenericFakeChatModel):
    """Fake chat model that returns pre-scripted replies, in order.

    Plain calls (small talk, rewrite, generate) pop from `messages`.
    Structured calls pop from `analyses` (QueryAnalysis) or `grades`
    (RelevanceGrades), so a test fully controls every decision in the graph.
    """

    analyses: list = Field(default_factory=list)
    grades: list = Field(default_factory=list)

    def with_structured_output(self, schema, **kwargs):
        queue = self.analyses if schema is QueryAnalysis else self.grades
        return RunnableLambda(lambda _messages: queue.pop(0))


def make_llm(replies: list[str], analyses: list, grades: list) -> ScriptedLLM:
    """Build a ScriptedLLM with the given replies and structured outputs."""
    llm = ScriptedLLM(messages=iter(AIMessage(content=r) for r in replies))
    llm.analyses = list(analyses)
    llm.grades = list(grades)
    return llm


def make_chunk(text: str, pages: list[int], heading_path: str) -> Document:
    """A chunk Document with the metadata the pipeline relies on."""
    return Document(
        page_content=f"{heading_path}\n\n{text}",
        metadata={"pages": pages, "heading_path": heading_path},
    )


@pytest.fixture
def vector_store() -> InMemoryVectorStore:
    """A small in-memory store standing in for Qdrant."""
    store = InMemoryVectorStore(DeterministicFakeEmbedding(size=32))
    store.add_documents(
        [
            make_chunk(
                "Swipe up to open Control Center, then tap.",
                [40],
                "Basics > Travel with iPhone",
            ),
            make_chunk("Set up Touch ID in Settings.", [37, 38], "Basics > Security"),
            make_chunk("Schedule quiet hours.", [32], "Basics > Do Not Disturb"),
        ]
    )
    return store