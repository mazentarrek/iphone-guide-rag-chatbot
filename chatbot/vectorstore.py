"""Connection to the Qdrant vector database, shared by ingestion and the app."""

from __future__ import annotations

from langchain_core.embeddings import Embeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

from chatbot.config import Settings, get_settings
from chatbot.models import get_embeddings


class CollectionNotFoundError(RuntimeError):
    """Raised when the collection for the configured embedding model is missing."""


def get_qdrant_client(settings: Settings | None = None) -> QdrantClient:
    """Create a client for the Qdrant Cloud cluster in the settings."""
    settings = settings or get_settings()
    return QdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key.get_secret_value(),
        timeout=settings.qdrant_timeout_seconds,
        check_compatibility=False,
    )


def get_vector_store(
    settings: Settings | None = None,
    client: QdrantClient | None = None,
    embeddings: Embeddings | None = None,
) -> QdrantVectorStore:
    """Open the existing collection for querying.

    Raises:
        CollectionNotFoundError: If no collection exists for the configured
            embedding model, i.e. ingestion has not been run for it.
    """
    settings = settings or get_settings()
    client = client or get_qdrant_client(settings)
    embeddings = embeddings or get_embeddings(settings)

    collection = settings.collection_name
    if not client.collection_exists(collection):
        raise CollectionNotFoundError(
            f"Qdrant collection '{collection}' does not exist. It is built for "
            f"embedding model '{settings.embedding_model}'. Run the ingestion "
            "script (python -m scripts.ingest) for this model first."
        )

    return QdrantVectorStore(
        client=client, collection_name=collection, embedding=embeddings
    )
