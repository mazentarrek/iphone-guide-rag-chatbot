"""Tests for citation building and rendering."""

from __future__ import annotations

from chatbot.pipeline.citations import format_pages, format_sources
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
        {"id": 2, "pages": [37, 38], "heading_path": "Basics > Security"}
    ]


def test_uncited_answer_lists_all_relevant_chunks(settings, vector_store):
    nodes = PipelineNodes(make_llm([], [], []), vector_store, settings)
    docs = [make_chunk("a", [40], "A"), make_chunk("b", [41], "B")]
    result = nodes.format_citations(
        {"relevant_documents": docs, "answer": "No markers."}
    )
    assert [s["id"] for s in result["sources"]] == [1, 2]
