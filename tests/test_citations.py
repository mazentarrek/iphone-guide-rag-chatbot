"""Tests for citation building and rendering."""

from __future__ import annotations

from chatbot.pipeline.citations import (
    citation_label,
    format_pages,
    format_sources,
    passage_markdown,
)
from chatbot.pipeline.nodes import PipelineNodes
from tests.conftest import make_chunk, make_llm


def test_format_pages():
    assert format_pages([40]) == "p. 40"
    assert format_pages([39, 40]) == "pp. 39–40"


def test_format_sources_empty():
    assert format_sources([]) == ""


def test_citations_use_metadata_and_drop_invented_numbers(settings, vector_store):
    nodes = PipelineNodes(make_llm([], [], []), vector_store, settings)
    docs = [
        make_chunk("a", [40], "Basics > Travel with iPhone"),
        make_chunk("b", [37, 38], "Basics > Security"),
    ]
    result = nodes.format_citations(
        {"relevant_documents": docs, "answer": "Tap it [2]. Also [9]."}
    )
    assert result["sources"] == [
        {
            "id": 2,
            "pages": [37, 38],
            "heading_path": "Basics > Security",
            "text": docs[1].page_content,  # the cited chunk itself
        }
    ]


def test_uncited_answer_lists_all_relevant_chunks(settings, vector_store):
    nodes = PipelineNodes(make_llm([], [], []), vector_store, settings)
    docs = [make_chunk("a", [40], "A"), make_chunk("b", [41], "B")]
    result = nodes.format_citations(
        {"relevant_documents": docs, "answer": "No markers."}
    )
    assert [s["id"] for s in result["sources"]] == [1, 2]


SOURCE = {
    "id": 1,
    "pages": [40],
    "heading_path": "Basics > Travel with iPhone",
    "text": "Basics > Travel with iPhone\n\nSwipe up to open Control Center.",
}


def test_sources_list_uses_the_answer_markers():
    rendered = format_sources([SOURCE])
    assert "- [1] p. 40 · Basics > Travel with iPhone" in rendered
    assert citation_label(SOURCE) == "[1]"  # the passage element's name


def test_passage_is_titled_as_a_source_quote_without_repeated_heading():
    assert passage_markdown(SOURCE) == (
        "#### Source: iPhone User Guide (iOS 7.1)\n\n"
        "**p. 40 · Basics > Travel with iPhone**\n\n"
        "> Swipe up to open Control Center.\n\n"
        "*The exact text from the guide that this answer is based on.*"
    )


def test_every_line_of_a_multi_paragraph_passage_is_quoted():
    source = {**SOURCE, "text": "Basics > Travel\n\nFirst paragraph.\n\n• A step"}
    quoted = passage_markdown({**source, "heading_path": "Basics > Travel"})
    assert "> First paragraph.\n>\n> • A step" in quoted
