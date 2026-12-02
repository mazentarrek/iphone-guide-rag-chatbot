"""Assemble the RAG graph: nodes, edges and the conditional routing between them.

check_input ─(invalid)─▶ reject_input ─▶ [memory]
    │
    └─▶ analyze_query ─(small talk)─▶ respond_small_talk ─▶ [memory]
            ├─(out of scope)─▶ refuse_out_of_scope ─▶ [memory]
            │
            └─▶ retrieve ─▶ rerank ─▶ grade_documents ─(relevant)─▶ generate ─▶ format_citations ─▶ check_grounding ─▶ [memory]
                   ▲                        │
                   │                        ├─(nothing relevant, retry left)─▶ rewrite_query ─┐
                   └────────────────────────┼─────────────────────────────────────────────────┘
                                            └─(nothing relevant, no retry left)─▶ refuse ─▶ [memory]

[memory] = summarize_memory ─▶ END  (every reply path ends there)
"""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel
from langchain_core.vectorstores import VectorStore
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import RetryPolicy
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from chatbot.config import Settings, get_settings
from chatbot.models import get_chat_model
from chatbot.pipeline.nodes import (
    ANALYZE_QUERY,
    CHECK_GROUNDING,
    CHECK_INPUT,
    FORMAT_CITATIONS,
    GENERATE,
    GRADE_DOCUMENTS,
    REFUSE,
    REFUSE_OUT_OF_SCOPE,
    REJECT_INPUT,
    RERANK,
    RESPOND_SMALL_TALK,
    RETRIEVE,
    REWRITE_QUERY,
    SUMMARIZE_MEMORY,
    PipelineNodes,
    make_route_after_grading,
    route_after_analysis,
    route_after_check,
)
from chatbot.pipeline.reranker import LLMReranker, Reranker
from chatbot.pipeline.state import GraphState
from chatbot.vectorstore import get_vector_store


def is_transient_search_error(error: Exception) -> bool:
    """Whether a failed Qdrant call is worth retrying.

    Network failures (a dropped or reset connection) and 5xx server errors
    usually pass; anything else (a missing collection, a bad request) would
    fail again, so retrying would only delay the error message.
    """
    if isinstance(error, ResponseHandlingException):
        return True  # no response at all: connection refused, reset, timeout
    if isinstance(error, UnexpectedResponse):
        return error.status_code is not None and error.status_code >= 500
    return False


# The OpenAI client already retries failed LLM calls (llm_max_retries); the
# Qdrant client doesn't, so the search step gets its own retries: up to 3
# attempts, 0.5 s then 1 s apart, enough for a dropped connection without
# risking the 15 s response budget.
SEARCH_RETRY = RetryPolicy(
    max_attempts=3, initial_interval=0.5, retry_on=is_transient_search_error
)


def build_graph(
    settings: Settings | None = None,
    llm: BaseChatModel | None = None,
    vector_store: VectorStore | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    reranker: Reranker | None = None,
) -> CompiledStateGraph:
    """Build and compile the RAG graph.

    Any dependency can be injected (e.g. fakes in tests); by default the real
    chat model, the Qdrant vector store, an LLM reranker (unless disabled in
    settings) and an in-memory checkpointer are used.
    The checkpointer stores each conversation's messages under its thread_id,
    which is what gives the chatbot multi-turn memory.

    Raises:
        CollectionNotFoundError: If the Qdrant collection for the configured
            embedding model has not been ingested.
    """
    settings = settings or get_settings()
    llm = llm or get_chat_model(settings)
    if reranker is None and settings.reranker_enabled:
        reranker = LLMReranker(llm)
    nodes = PipelineNodes(
        llm=llm,
        vector_store=vector_store or get_vector_store(settings),
        settings=settings,
        reranker=reranker,
    )

    graph = StateGraph(GraphState)
    graph.add_node(CHECK_INPUT, nodes.check_input)
    graph.add_node(REJECT_INPUT, nodes.reject_input)
    graph.add_node(ANALYZE_QUERY, nodes.analyze_query)
    graph.add_node(RESPOND_SMALL_TALK, nodes.respond_small_talk)
    graph.add_node(RETRIEVE, nodes.retrieve, retry_policy=SEARCH_RETRY)
    graph.add_node(RERANK, nodes.rerank)
    graph.add_node(GRADE_DOCUMENTS, nodes.grade_documents)
    graph.add_node(REWRITE_QUERY, nodes.rewrite_query)
    graph.add_node(REFUSE, nodes.refuse)
    graph.add_node(REFUSE_OUT_OF_SCOPE, nodes.refuse_out_of_scope)
    graph.add_node(GENERATE, nodes.generate)
    graph.add_node(FORMAT_CITATIONS, nodes.format_citations)
    if settings.grounding_check_enabled:
        graph.add_node(CHECK_GROUNDING, nodes.check_grounding)
    graph.add_node(SUMMARIZE_MEMORY, nodes.summarize_memory)

    graph.add_edge(START, CHECK_INPUT)
    graph.add_conditional_edges(
        CHECK_INPUT, route_after_check, [REJECT_INPUT, ANALYZE_QUERY]
    )
    graph.add_conditional_edges(
        ANALYZE_QUERY,
        route_after_analysis,
        [RESPOND_SMALL_TALK, REFUSE_OUT_OF_SCOPE, RETRIEVE],
    )
    graph.add_edge(RETRIEVE, RERANK)
    graph.add_edge(RERANK, GRADE_DOCUMENTS)
    graph.add_conditional_edges(
        GRADE_DOCUMENTS,
        make_route_after_grading(settings.max_retrieval_retries),
        [GENERATE, REWRITE_QUERY, REFUSE],
    )
    graph.add_edge(REWRITE_QUERY, RETRIEVE)
    graph.add_edge(GENERATE, FORMAT_CITATIONS)
    # Every reply path ends with the memory step, which keeps history bounded.
    for final_node in (REJECT_INPUT, RESPOND_SMALL_TALK, REFUSE_OUT_OF_SCOPE, REFUSE):
        graph.add_edge(final_node, SUMMARIZE_MEMORY)
    # Answers from the guide are checked against their passages after the
    # reply is shown, then go through the memory step like the rest.
    if settings.grounding_check_enabled:
        graph.add_edge(FORMAT_CITATIONS, CHECK_GROUNDING)
        graph.add_edge(CHECK_GROUNDING, SUMMARIZE_MEMORY)
    else:
        graph.add_edge(FORMAT_CITATIONS, SUMMARIZE_MEMORY)
    graph.add_edge(SUMMARIZE_MEMORY, END)

    return graph.compile(checkpointer=checkpointer or InMemorySaver())
