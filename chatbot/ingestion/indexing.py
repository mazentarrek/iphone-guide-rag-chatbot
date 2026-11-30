"""Embed chunks and store them in a freshly created Qdrant collection."""

from __future__ import annotations

import logging
import uuid

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

from chatbot.models import embedding_dimension

logger = logging.getLogger(__name__)

# Fixed namespace so the same chunk always gets the same point ID.
POINT_ID_NAMESPACE = uuid.UUID("6f1c2b7e-3d4a-4e8b-9c1f-2a5d7e9b0c34")


def _point_id(collection_name: str, chunk: Document) -> str:
    """Deterministic UUID for a chunk, from its collection and position."""
    key = f"{collection_name}:{chunk.metadata['chunk_index']}"
    return str(uuid.uuid5(POINT_ID_NAMESPACE, key))


def index_chunks(
    chunks: list[Document],
    client: QdrantClient,
    embeddings: Embeddings,
    collection_name: str,
    batch_size: int = 64,
) -> int:
    """Rebuild the collection from scratch and upload all chunks.

    The collection is deleted and recreated on every run, so the index always
    matches exactly what the current loader and chunker produce: no duplicates
    and no leftovers from an earlier chunking strategy.

    Args:
        chunks: Chunk Documents from `chunk_documents`.
        client: Qdrant client.
        embeddings: Embedding model (the same one the app uses to query).
        collection_name: Target collection, which includes the model name.
        batch_size: Chunks embedded and uploaded per request.

    Returns:
        Number of points stored in the collection.

    Raises:
        ValueError: If there are no chunks to index.
        RuntimeError: If the stored count does not match the chunk count.
    """
    if not chunks:
        raise ValueError("No chunks to index: check the loader and chunker output.")

    dimension = embedding_dimension(embeddings)
    logger.info("Embedding model produces %d-dimensional vectors", dimension)

    if client.collection_exists(collection_name):
        logger.info("Deleting existing collection '%s'", collection_name)
        client.delete_collection(collection_name)

    # Cosine similarity: OpenAI embeddings are normalised, so it ranks the same
    # as dot product, and it stays correct for models that are not normalised.
    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=dimension, distance=Distance.COSINE),
    )

    store = QdrantVectorStore(
        client=client, collection_name=collection_name, embedding=embeddings
    )
    ids = [_point_id(collection_name, chunk) for chunk in chunks]
    store.add_documents(chunks, ids=ids, batch_size=batch_size)

    stored = client.count(collection_name=collection_name, exact=True).count
    if stored != len(chunks):
        raise RuntimeError(
            f"Expected {len(chunks)} points in '{collection_name}', found {stored}."
        )
    logger.info("Stored %d chunks in '%s'", stored, collection_name)
    return stored
