"""Tests for BM25 keyword vectors and hybrid search (Qdrant in local mode)."""

from __future__ import annotations

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

from chatbot.ingestion.indexing import index_chunks
from chatbot.sparse import BM25SparseEmbeddings, token_id, tokenize
from chatbot.vectorstore import CollectionNotFoundError, get_vector_store


def test_tokenize_drops_stopwords_markup_and_plurals():
    text = "**How do I set timers?** Tap [icon] to see Settings > Access"
    assert tokenize(text) == ["set", "timer", "tap", "see", "setting", "access"]


def test_query_and_chunk_use_the_same_word_ids():
    query = BM25SparseEmbeddings().embed_query("Shake to undo")
    assert query.indices == sorted([token_id("shake"), token_id("undo")])
    assert query.values == [1.0, 1.0]


def test_repeated_words_add_less_and_long_chunks_are_penalised():
    encoder = BM25SparseEmbeddings(avg_doc_length=4)
    once, twice, long = encoder.embed_documents(
        ["undo edit", "undo undo edit", "undo " + "filler " * 20]
    )
    weight = dict(zip(once.indices, once.values, strict=True))[token_id("undo")]
    weight_twice = dict(zip(twice.indices, twice.values, strict=True))[token_id("undo")]
    weight_long = dict(zip(long.indices, long.values, strict=True))[token_id("undo")]
    assert weight < weight_twice < 2 * weight  # diminishing returns
    assert weight_long < weight  # same count, longer chunk


CHUNKS = [
    ("Basics > Type text", "Undo the last edit. Shake iPhone, then tap Undo.", [26]),
    ("Basics > Travel", "Turn on Airplane Mode in Control Center.", [40]),
    ("Clock > Timers", "Set a countdown in the Clock app.", [85]),
    ("Mail > Write", "Quote some text when you reply to a message.", [50]),
]


@pytest.fixture
def qdrant() -> QdrantClient:
    """Qdrant running inside the test process (no server or network)."""
    return QdrantClient(":memory:")


def _index(client: QdrantClient, settings) -> DeterministicFakeEmbedding:
    embeddings = DeterministicFakeEmbedding(size=16)
    chunks = [
        Document(
            page_content=f"{heading}\n\n{text}",
            metadata={"pages": pages, "heading_path": heading, "chunk_index": i},
        )
        for i, (heading, text, pages) in enumerate(CHUNKS)
    ]
    index_chunks(chunks, client, embeddings, settings.collection_name)
    return embeddings


def test_hybrid_search_finds_the_chunk_with_the_query_words(qdrant, settings):
    # The fake dense embeddings are random, so the keyword half decides here.
    embeddings = _index(qdrant, settings)
    store = get_vector_store(settings, client=qdrant, embeddings=embeddings)
    top = store.similarity_search("Shake to undo", k=2)[0]
    assert top.metadata["pages"] == [26]


def test_hybrid_search_needs_keyword_vectors_in_the_collection(qdrant, settings):
    # A collection from before hybrid search: dense vectors only.
    qdrant.create_collection(
        settings.collection_name,
        vectors_config=VectorParams(size=16, distance=Distance.COSINE),
    )
    embeddings = DeterministicFakeEmbedding(size=16)
    with pytest.raises(CollectionNotFoundError, match="keyword vectors"):
        get_vector_store(settings, client=qdrant, embeddings=embeddings)
    # Vector-only search still works on it.
    dense_only = settings.model_copy(update={"hybrid_search": False})
    get_vector_store(dense_only, client=qdrant, embeddings=embeddings)
