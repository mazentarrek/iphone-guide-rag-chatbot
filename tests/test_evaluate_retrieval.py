"""Tests for the retrieval evaluation's metrics (no models or network)."""

from __future__ import annotations

from langchain_core.documents import Document

from scripts.evaluate_retrieval import Case, Result, first_hit_rank, summarize


def chunk(*pages: int) -> Document:
    return Document(page_content="text", metadata={"pages": list(pages)})


def test_first_hit_rank_is_one_based_and_matches_any_expected_page():
    documents = [chunk(10), chunk(39, 40), chunk(40)]
    assert first_hit_rank(documents, frozenset({40})) == 2
    assert first_hit_rank(documents, frozenset({99})) is None


def test_summarize_counts_hits_and_mean_reciprocal_rank():
    case = Case("q", frozenset({1}), "short")
    results = [
        Result(case, search_rank=1, final_rank=1),
        Result(case, search_rank=4, final_rank=None),  # cut after reranking
        Result(case, search_rank=None, final_rank=None),  # not retrieved
        Result(case, search_rank=8, final_rank=2),  # rescued by reranking
    ]
    metrics = summarize(results)
    assert metrics["hit@k"] == 0.75
    assert metrics["hit@5 search"] == 0.5
    assert metrics["hit@5 final"] == 0.5
    assert metrics["mrr"] == (1 + 1 / 4 + 1 / 8) / 4
