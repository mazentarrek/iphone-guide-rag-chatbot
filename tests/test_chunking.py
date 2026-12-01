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


def test_split_chunk_is_labelled_with_its_own_subsection_not_the_overlap():
    # Like "Buttons": each subsection fills a chunk, so every later chunk
    # starts with an overlap paragraph from the previous subsection.
    config = ChunkingConfig(max_chars=130, min_chars=1, overlap_paragraphs=1)
    paragraphs = [
        para("Sleep intro " + "x" * 60, 10, "Buttons", "Sleep/Wake button"),
        para("Sleep end " + "x" * 20, 10, "Buttons", "Sleep/Wake button"),
        para("Home text " + "x" * 50, 10, "Buttons", "Home button"),
    ]
    first, second = chunk_documents(paragraphs, config)

    assert second.metadata["subsection"] == "Home button"
    assert second.metadata["heading_path"] == "Basics > Buttons > Home button"
    # The overlap paragraph keeps its own subsection title in the text.
    assert second.page_content.split("\n\n")[:4] == [
        "Basics > Buttons > Home button",
        "### Sleep/Wake button",
        paragraphs[1].page_content,
        "### Home button",
    ]
    # A chunk inside one subsection is named by its heading path: no titles.
    assert first.metadata["heading_path"] == "Basics > Buttons > Sleep/Wake button"
    assert "###" not in first.page_content


def test_subsection_titles_are_kept_when_a_chunk_spans_several():
    chunks = chunk_documents(
        [
            para("Most buttons are virtual.", 10, "Buttons"),  # section intro
            para("Press it to lock iPhone.", 10, "Buttons", "Sleep/Wake button"),
            para("It takes you home.", 10, "Buttons", "Home button"),
        ],
        NO_MIN,
    )
    assert len(chunks) == 1
    assert chunks[0].metadata["heading_path"] == "Basics > Buttons"
    assert chunks[0].page_content == (
        "Basics > Buttons\n\n"
        "Most buttons are virtual.\n\n"
        "### Sleep/Wake button\n\nPress it to lock iPhone.\n\n"
        "### Home button\n\nIt takes you home."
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


def test_bold_markers_do_not_count_toward_the_size_cap():
    # Text without markers: 56 + 2 (separator) + 56 = 114, which fits in 118.
    # Counting the 8 marker characters it would be 122, and the section would
    # be split in two.
    config = ChunkingConfig(max_chars=118, min_chars=1)
    paragraphs = [
        para("**Step one.** " + "x" * 46, 1, "Steps"),
        para("**Step two.** " + "x" * 46, 1, "Steps"),
    ]
    assert len(chunk_documents(paragraphs, config)) == 1
