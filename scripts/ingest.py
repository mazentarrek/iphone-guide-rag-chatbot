"""Build the vector index: load the PDF, chunk it, embed and upload the chunks.

Run once, from the project root, before starting the app:

    uv run python -m scripts.ingest

It is run as a module (-m) so that the project root is on the import path and
`chatbot` can be imported. The evaluator does not need to run this: the cloud
index is already populated.
"""

from __future__ import annotations

import logging
import statistics

from chatbot.config import get_settings
from chatbot.ingestion.chunking import chunk_documents
from chatbot.ingestion.indexing import index_chunks
from chatbot.ingestion.loader import load_pdf
from chatbot.models import get_embeddings
from chatbot.vectorstore import get_qdrant_client

logger = logging.getLogger("ingest")


def main() -> None:
    """Run the ingestion pipeline end to end and log a summary."""
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    settings = get_settings()

    logger.info("Loading %s", settings.pdf_path)
    paragraphs = load_pdf(settings.pdf_path)
    logger.info("Loaded %d paragraphs", len(paragraphs))

    chunks = chunk_documents(paragraphs)
    lengths = [len(chunk.page_content) for chunk in chunks]
    logger.info(
        "Created %d chunks (chars: min %d, median %d, max %d)",
        len(chunks),
        min(lengths),
        statistics.median(lengths),
        max(lengths),
    )

    logger.info(
        "Indexing with %s into collection '%s'",
        settings.embedding_model,
        settings.collection_name,
    )
    index_chunks(
        chunks,
        client=get_qdrant_client(settings, settings.qdrant_ingest_timeout_seconds),
        embeddings=get_embeddings(settings),
        collection_name=settings.collection_name,
        batch_size=settings.embedding_batch_size,
    )
    logger.info("Ingestion complete")


if __name__ == "__main__":
    main()
