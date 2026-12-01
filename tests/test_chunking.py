"""Tests for section-aware chunking, using small synthetic paragraphs."""

from __future__ import annotations

from itertools import pairwise

from langchain_core.documents import Document

from chatbot.ingestion.chunking import ChunkingConfig, chunk_documents

NO_MIN = ChunkingConfig(min_chars=1)


def para(text: str, page: int, section: str, subsection: str = "") -> Document:
    return Document(
        page_content=text,
        metadata={
            "source": "guide.pdf",
            "page": page,
            "chapter": "Basics",
            "section": section,
            "subsection": subsection,
        },
    )


def test_small_section_becomes_one_chunk_with_heading():
    chunks = chunk_documents(
        [para("Alpha.", 1, "Wi-Fi"), para("Beta.", 2, "Wi-Fi")], NO_MIN
    )
    assert len(chunks) == 1
    assert chunks[0].page_content.startswith("Basics > Wi-Fi\n\n")
    assert chunks[0].metadata["pages"] == [1, 2]


def test_chunks_never_mix_sections():
    chunks = chunk_documents(
        [para("A text.", 1, "One"), para("B text.", 1, "Two")], NO_MIN
    )
    assert [c.metadata["section"] for c in chunks] == ["One", "Two"]


def test_long_section_is_split_with_one_paragraph_overlap():
    config = ChunkingConfig(max_chars=130, min_chars=1, overlap_paragraphs=1)
    paragraphs = [para(f"Paragraph {i} " + "x" * 40, i, "Long") for i in range(1, 5)]
    chunks = chunk_documents(paragraphs, config)

    assert len(chunks) > 1
    assert all(len(c.page_content.split("\n\n", 1)[1]) <= 130 for c in chunks)
    # The first paragraph of each later chunk repeats the previous chunk's last one.
    for previous, current in pairwise(chunks):
        assert (
            previous.page_content.split("\n\n")[-1]
            == current.page_content.split("\n\n")[1]
        )


def test_paragraph_longer_than_limit_is_split_not_dropped():
    config = ChunkingConfig(max_chars=50, min_chars=1, overlap_paragraphs=0)
    chunks = chunk_documents([para("word " * 40, 3, "Huge")], config)
    assert len(chunks) > 1
    assert all(c.metadata["pages"] == [3] for c in chunks)


def test_tiny_fragments_are_dropped():
    chunks = chunk_documents(
        [para("Appendix", 1, "Intro")], ChunkingConfig(min_chars=30)
    )
    assert chunks == []


def test_chunk_indexes_are_sequential():
    chunks = chunk_documents(
        [para("A text here.", 1, s) for s in ("One", "Two", "Three")], NO_MIN
    )
    assert [c.metadata["chunk_index"] for c in chunks] == [0, 1, 2]
