"""Connection to the Qdrant vector database, shared by ingestion and the app."""

from __future__ import annotations

from langchain_core.embeddings import Embeddings
from langchain_qdrant import QdrantVectorStore, RetrievalMode
from qdrant_client import QdrantClient

from chatbot.config import Settings, get_settings
from chatbot.models import get_embeddings
from chatbot.sparse import SPARSE_VECTOR_NAME, BM25SparseEmbeddings


class CollectionNotFoundError(RuntimeError):
    """Raised when the collection for the configured embedding model is missing."""


def get_qdrant_client(
    settings: Settings | None = None, timeout: int | None = None
) -> QdrantClient:
    """Create a client for the Qdrant Cloud cluster in the settings.

    Args:
        settings: App settings. Defaults to the cached global settings.
        timeout: Seconds to wait for a response. Defaults to the short
            search timeout; ingestion passes its longer upload timeout.
    """
    settings = settings or get_settings()
    return QdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key.get_secret_value(),
        timeout=timeout or settings.qdrant_timeout_seconds,
        check_compatibility=False,
    )


def _has_keyword_vectors(client: QdrantClient, collection: str) -> bool:
    """Whether the collection was ingested with BM25 vectors for hybrid search."""
    sparse = client.get_collection(collection).config.params.sparse_vectors or {}
    return SPARSE_VECTOR_NAME in sparse


def get_vector_store(
    settings: Settings | None = None,
    client: QdrantClient | None = None,
    embeddings: Embeddings | None = None,
) -> QdrantVectorStore:
    """Open the existing collection for querying.

    With `hybrid_search` on, every search runs the vector search and the BM25
    keyword search in one Qdrant query (12 results each) and merges the two
    rankings with Reciprocal Rank Fusion (RRF). Qdrant scores a chunk as the
    sum of 1 / (1 + rank) over the lists it appears in: #1 in either list
    scores 0.5, #3 in both scores 0.5. Raw scores aren't comparable (cosine
    is 0-1, BM25 has no upper bound), so only ranks are used. Qdrant's small
    constant (1, not the textbook 60) trusts each search's top results; it
    measured best on the retrieval evaluation (README, Hybrid search).

    Raises:
        CollectionNotFoundError: If no collection exists for the configured
            embedding model, or hybrid search is on but the collection has no
            BM25 vectors: in both cases ingestion has to be run first.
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

    if not settings.hybrid_search:
        return QdrantVectorStore(
            client=client, collection_name=collection, embedding=embeddings
        )
    if not _has_keyword_vectors(client, collection):
        raise CollectionNotFoundError(
            f"Qdrant collection '{collection}' has no '{SPARSE_VECTOR_NAME}' "
            "keyword vectors, which hybrid search needs. Re-run the ingestion "
            "script (python -m scripts.ingest), or set HYBRID_SEARCH=false."
        )
    return QdrantVectorStore(
        client=client,
        collection_name=collection,
        embedding=embeddings,
        sparse_embedding=BM25SparseEmbeddings(),
        sparse_vector_name=SPARSE_VECTOR_NAME,
        retrieval_mode=RetrievalMode.HYBRID,
    )
