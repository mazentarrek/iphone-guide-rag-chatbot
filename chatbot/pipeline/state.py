"""State carried between the nodes of the RAG graph."""

from __future__ import annotations

from typing import Annotated, Literal, TypedDict

from langchain_core.documents import Document
from langchain_core.messages import AnyMessage, HumanMessage
from langgraph.graph.message import add_messages

Intent = Literal["question", "small_talk"]


class GraphState(TypedDict, total=False):
    """Everything a turn needs, from the incoming message to the cited answer.

    `messages` persists across turns (the checkpointer saves it per session):
    the `add_messages` reducer appends new messages instead of replacing the
    list. Every other key is per-turn scratch space and is reset at the start
    of each turn by `new_turn_input`, so nothing from a previous question
    (chunks, sources, retry count) leaks into the next one.
    """

    messages: Annotated[list[AnyMessage], add_messages]
    question: str  # the raw latest user message
    input_error: str  # set by check_input when the message is rejected
    intent: Intent
    standalone_question: str  # self-contained query used for retrieval
    documents: list[Document]  # candidates returned by the vector search
    reranked_documents: list[Document]  # best candidates after reranking
    relevant_documents: list[Document]  # chunks that passed grading
    retry_count: int
    answer: str
    sources: list[dict]  # citations built from chunk metadata


def new_turn_input(message: str) -> GraphState:
    """Build the graph input for a new user message, resetting per-turn keys."""
    return GraphState(
        messages=[HumanMessage(content=message)],
        question=message,
        input_error="",
        intent="question",
        standalone_question="",
        documents=[],
        reranked_documents=[],
        relevant_documents=[],
        retry_count=0,
        answer="",
        sources=[],
    )
