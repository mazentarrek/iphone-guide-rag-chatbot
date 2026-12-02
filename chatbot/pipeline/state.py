"""State carried between the nodes of the RAG graph."""

from __future__ import annotations

from typing import Annotated, Literal, TypedDict

from langchain_core.documents import Document
from langchain_core.messages import AnyMessage, HumanMessage
from langgraph.graph.message import add_messages

Intent = Literal["question", "small_talk", "out_of_scope"]


class GraphState(TypedDict, total=False):
    """Everything a turn needs, from the incoming message to the cited answer.

    `messages` and `summary` persist across turns (the checkpointer saves them
    per session): the `add_messages` reducer appends new messages instead of
    replacing the list, and the memory node folds older messages into
    `summary` so the history stays bounded. `new_turn_input` deliberately
    leaves both out. Every other key is per-turn scratch space, reset at the
    start of each turn, so nothing from a previous question (chunks, sources,
    retry count) leaks into the next one.
    """

    messages: Annotated[list[AnyMessage], add_messages]
    summary: str  # rolling summary of the messages removed from `messages`
    question: str  # the raw latest user message
    input_error: str  # set by check_input when the message is rejected
    intent: Intent
    # The user's question made self-contained. Reranking, grading and the
    # answer are always judged against this, even after a query rewrite.
    standalone_question: str
    # The text sent to the vector search. Starts equal to standalone_question;
    # only rewrite_query changes it, so a rewrite can widen the search but can
    # never change which question gets answered.
    search_query: str
    documents: list[Document]  # candidates returned by the vector search
    reranked_documents: list[Document]  # best candidates after reranking
    relevant_documents: list[Document]  # chunks that passed grading
    grading_target: str  # the feature the grader looked for (shown in the UI)
    retry_count: int
    answer: str
    sources: list[dict]  # citations built from chunk metadata
    # True when the turn ended in a fixed "can't answer" reply (not in the
    # guide, or out of scope), so callers don't have to match reply text.
    refused: bool
    # Result of the grounding check: {"checked": bool, "unsupported": [...]}.
    grounding: dict


def new_turn_input(message: str) -> GraphState:
    """Build the graph input for a new user message, resetting per-turn keys."""
    return GraphState(
        messages=[HumanMessage(content=message)],
        question=message,
        input_error="",
        intent="question",
        standalone_question="",
        search_query="",
        documents=[],
        reranked_documents=[],
        relevant_documents=[],
        grading_target="",
        retry_count=0,
        answer="",
        sources=[],
        refused=False,
        grounding={},
    )
