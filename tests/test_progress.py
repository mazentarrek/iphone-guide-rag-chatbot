"""Tests for the step descriptions shown in the UI ("How I found this")."""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_core.messages import RemoveMessage

from chatbot.pipeline.progress import describe_step


def chunk(pages: list[int], heading: str, score: int | None = None) -> Document:
    metadata = {"pages": pages, "heading_path": heading}
    if score is not None:
        metadata["rerank_score"] = score
    return Document(page_content="text", metadata=metadata)


AIRPLANE = chunk([40], "Basics > Travel with iPhone")


def test_analysis_shows_a_resolved_follow_up():
    update = {"intent": "question", "standalone_question": "How do I schedule DND?"}
    text = describe_step("analyze_query", update, {"question": "Can I schedule it?"})
    assert text == "Understood as: **How do I schedule DND?**"


def test_analysis_of_small_talk_says_no_search():
    text = describe_step("analyze_query", {"intent": "small_talk"}, {"question": "hi"})
    assert text == "Small talk: no search needed."


def test_search_lists_the_query_and_best_matches():
    update = {"documents": [AIRPLANE] * 12}
    turn = {"search_query": "Airplane Mode", "retry_count": 0}
    text = describe_step("retrieve", update, turn)
    assert text.startswith("Searched for “Airplane Mode”: 12 candidate passages.")
    assert text.count("- p. 40 · Basics > Travel with iPhone") == 3  # top 3 only


def test_second_search_is_labelled():
    text = describe_step("retrieve", {"documents": []}, {"retry_count": 1})
    assert text.startswith("Second search")


def test_rerank_shows_scores_or_says_it_was_skipped():
    scored = {"reranked_documents": [chunk([40], "Basics > Travel", score=10)]}
    assert "- **10** · p. 40 · Basics > Travel" in describe_step("rerank", scored, {})
    unscored = {"reranked_documents": [AIRPLANE]}
    assert "reranking skipped" in describe_step("rerank", unscored, {})


def test_grading_names_the_target_and_the_result():
    turn = {"reranked_documents": [AIRPLANE] * 5}
    found = {"relevant_documents": [AIRPLANE], "grading_target": "Airplane Mode"}
    assert describe_step("grade_documents", found, turn).startswith(
        "Looked for **Airplane Mode**: 1 of 5 passages cover it."
    )
    none = {"relevant_documents": [], "grading_target": "Face ID"}
    assert describe_step("grade_documents", none, turn) == (
        "Looked for **Face ID**: none of the 5 passages covers it."
    )


def test_memory_is_shown_only_when_it_folded_messages():
    assert describe_step("summarize_memory", {}, {}) is None
    folded = {"summary": "Topics: DND.", "messages": [RemoveMessage(id="1")] * 6}
    assert describe_step("summarize_memory", folded, {}) == (
        "Folded 6 older messages into the conversation summary."
    )


def test_bookkeeping_nodes_are_not_shown():
    assert describe_step("check_input", {"input_error": ""}, {}) is None
    assert describe_step("format_citations", {"sources": []}, {}) is None


def test_out_of_scope_is_described_as_declined_without_search():
    analysis = describe_step("analyze_query", {"intent": "out_of_scope"}, {})
    assert analysis == "Not about using an iPhone: no search needed."
    assert describe_step("refuse_out_of_scope", {}, {}).startswith(
        "Declined without searching"
    )


def test_skipped_rerank_on_the_second_search_says_why():
    text = describe_step(
        "rerank", {"reranked_documents": [AIRPLANE]}, {"retry_count": 1}
    )
    assert text.startswith("Second search: kept the search order to save time")
