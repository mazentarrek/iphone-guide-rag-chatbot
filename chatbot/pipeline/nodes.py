"""The steps (nodes) of the RAG graph and the decisions (routes) between them.

Each node does one job and returns only the state keys it changes. LLM-backed
nodes are async so the UI can stream tokens while other users are served.
Dependencies (chat model, vector store, settings) are injected through the
`PipelineNodes` constructor, which keeps the nodes easy to test with fakes.
"""

from __future__ import annotations

import asyncio
import logging
import re

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
)
from langchain_core.vectorstores import VectorStore

from chatbot.config import Settings
from chatbot.pipeline import prompts
from chatbot.pipeline.reranker import Reranker
from chatbot.pipeline.schemas import (
    GroundingCheck,
    QueryAnalysis,
    RelevanceGrades,
)
from chatbot.pipeline.state import GraphState

logger = logging.getLogger(__name__)

CITATION_PATTERN = re.compile(r"\[(\d+)\]")

# Node names, shared by the graph builder and the UI (which streams some nodes).
CHECK_INPUT = "check_input"
REJECT_INPUT = "reject_input"
ANALYZE_QUERY = "analyze_query"
RESPOND_SMALL_TALK = "respond_small_talk"
RETRIEVE = "retrieve"
RERANK = "rerank"
GRADE_DOCUMENTS = "grade_documents"
REWRITE_QUERY = "rewrite_query"
REFUSE = "refuse"
GENERATE = "generate"
FORMAT_CITATIONS = "format_citations"
CHECK_GROUNDING = "check_grounding"
SUMMARIZE_MEMORY = "summarize_memory"

REFUSE_OUT_OF_SCOPE = "refuse_out_of_scope"

NO_SUMMARY = "(none)"
# "aaa", "!!!": one character repeated this many times or more is unreadable.
# Shorter repeats ("hi", "ok") are left to the query analysis.
MIN_REPEATED_CHARS = 3


def _format_transcript(messages: list[AnyMessage]) -> str:
    """Render messages as 'User: ...' / 'Assistant: ...' lines."""
    lines = []
    for message in messages:
        role = "User" if isinstance(message, HumanMessage) else "Assistant"
        lines.append(f"{role}: {message.text}")
    return "\n".join(lines)


def _format_history(messages: list[AnyMessage], limit: int) -> str:
    """Render the recent conversation (excluding the latest message) as text."""
    previous = messages[:-1][-limit:] if limit > 0 else []
    return _format_transcript(previous) if previous else "(no previous messages)"


def _answer(text: str) -> dict:
    """State update for a final reply: store it and add it to the history."""
    return {"answer": text, "messages": [AIMessage(content=text)]}


def _is_unreadable(text: str) -> bool:
    """True for text that can't be a question: "????", "🙂🙂🙂", "aaaaaaa".

    `isalnum` accepts letters and digits of every alphabet, so a question in
    Arabic or Chinese is readable. Keyboard mashing like "asdfgh" passes
    here, since telling it apart from a real word needs a model: the query
    analysis classifies it as out of scope instead.
    """
    if not any(char.isalnum() for char in text):
        return True  # only punctuation, symbols or emoji
    characters = set(text.replace(" ", "").lower())
    return len(characters) == 1 and len(text) >= MIN_REPEATED_CHARS


class PipelineNodes:
    """All graph nodes, sharing the same model, vector store and settings."""

    def __init__(
        self,
        llm: BaseChatModel,
        vector_store: VectorStore,
        settings: Settings,
        reranker: Reranker | None = None,
    ) -> None:
        self._llm = llm
        self._vector_store = vector_store
        self._settings = settings
        self._reranker = reranker  # None: keep the vector search order
        self._analyzer = llm.with_structured_output(QueryAnalysis)
        self._grader = llm.with_structured_output(RelevanceGrades)
        self._grounding_checker = llm.with_structured_output(GroundingCheck)

    # --- Input validation (no LLM) ---------------------------------------

    def check_input(self, state: GraphState) -> dict:
        """Reject messages that can't be a question, before any LLM call.

        Only mechanical checks belong here (free and instant): empty, too long,
        or unreadable. Whether a readable message is on topic needs a model,
        so that is decided by analyze_query.
        """
        question = state["question"].strip()
        if not question:
            return {"input_error": "empty"}
        if len(question) > self._settings.max_input_chars:
            return {"input_error": "too_long"}
        if _is_unreadable(question):
            return {"input_error": "unreadable"}
        return {"input_error": ""}

    def reject_input(self, state: GraphState) -> dict:
        """Reply with a fixed message explaining why the input was rejected."""
        template = prompts.INVALID_INPUT_MESSAGES[state["input_error"]]
        return _answer(
            template.format(
                length=len(state["question"].strip()),
                max_chars=self._settings.max_input_chars,
            )
        )

    # --- Understanding the message ---------------------------------------

    async def analyze_query(self, state: GraphState) -> dict:
        """Classify the intent and rewrite the question to stand on its own."""
        history = _format_history(state["messages"], self._settings.history_messages)
        try:
            analysis: QueryAnalysis = await self._analyzer.ainvoke(
                [
                    SystemMessage(content=prompts.ANALYZE_SYSTEM),
                    HumanMessage(
                        content=prompts.ANALYZE_USER.format(
                            summary=state.get("summary") or NO_SUMMARY,
                            history=history,
                            question=state["question"],
                        )
                    ),
                ]
            )
        except Exception:
            # Degrade gracefully: treat it as a question and search as typed.
            logger.exception("Query analysis failed; using the raw question")
            return {
                "intent": "question",
                "standalone_question": state["question"],
                "search_query": state["question"],
            }

        standalone = analysis.standalone_question.strip() or state["question"]
        logger.info("Intent=%s, standalone=%r", analysis.intent, standalone)
        return {
            "intent": analysis.intent,
            "standalone_question": standalone,
            "search_query": standalone,
        }

    async def respond_small_talk(self, state: GraphState) -> dict:
        """Reply to greetings and thanks without touching the document.

        Only the latest message is passed, not the conversation. With the
        history, this ungrounded step could comment on earlier answers using
        the model's own knowledge (it once added "iOS 7.1 doesn't support
        Face ID" to a "thanks"). A greeting or thanks needs no context.
        """
        response = await self._llm.ainvoke(
            [
                SystemMessage(content=prompts.SMALL_TALK_SYSTEM),
                HumanMessage(content=state["question"]),
            ]
        )
        return _answer(response.text)

    # --- Retrieval and grading -------------------------------------------

    def retrieve(self, state: GraphState) -> dict:
        """Search the vector store with the current search query."""
        documents = self._vector_store.similarity_search(
            state["search_query"], k=self._settings.retrieval_k
        )
        logger.info("Retrieved %d chunks for %r", len(documents), state["search_query"])
        return {"documents": documents}

    async def rerank(self, state: GraphState) -> dict:
        """Reorder the candidates by relevance and keep the best `rerank_top_n`.

        Reranking improves which chunks the grader and the generator see, but
        no answer depends on it: grading still filters out irrelevant chunks.
        So if there is no reranker, or it fails or is too slow, the vector
        search order is kept instead of failing (or delaying) the turn.
        """
        documents = state["documents"]
        top_n = self._settings.rerank_top_n
        if self._reranker is None or not documents:
            return {"reranked_documents": documents[:top_n]}
        if state.get("retry_count", 0) > 0 and not self._settings.rerank_on_retry:
            # Second search after a rewrite: keep the search order (see the
            # rerank_on_retry setting for the trade-off).
            logger.info("Second search: reranking skipped, keeping the search order")
            return {"reranked_documents": documents[:top_n]}
        try:
            # wait_for cancels the call (and its HTTP request) on timeout.
            reranked = await asyncio.wait_for(
                self._reranker.arerank(state["standalone_question"], documents, top_n),
                timeout=self._settings.rerank_timeout_seconds,
            )
        except TimeoutError:
            logger.warning(
                "Reranking timed out after %.1fs; keeping the vector search order",
                self._settings.rerank_timeout_seconds,
            )
            return {"reranked_documents": documents[:top_n]}
        except Exception:
            logger.exception("Reranking failed; keeping the vector search order")
            return {"reranked_documents": documents[:top_n]}

        logger.info(
            "Reranked %d -> %d chunks (scores %s)",
            len(documents),
            len(reranked),
            [d.metadata.get("rerank_score") for d in reranked],
        )
        return {"reranked_documents": reranked}

    async def grade_documents(self, state: GraphState) -> dict:
        """Keep only the reranked chunks that actually help answer the question."""
        documents = state["reranked_documents"]
        if not documents:
            return {"relevant_documents": []}
        try:
            grades: RelevanceGrades = await self._grader.ainvoke(
                [
                    SystemMessage(content=prompts.GRADE_SYSTEM),
                    HumanMessage(
                        content=prompts.GRADE_USER.format(
                            question=state["standalone_question"],
                            passages=prompts.format_passages(documents),
                        )
                    ),
                ]
            )
        except Exception:
            # Fail safe: if the relevance check can't run, no passage counts as
            # checked, so none is passed on. The graph then rewrites the query
            # and grades once more, and refuses if that fails too. An answer
            # is never written from passages nobody checked.
            logger.exception("Grading failed; treating no passage as relevant")
            return {"relevant_documents": [], "grading_target": ""}

        ids = sorted({i for i in grades.relevant_ids if 1 <= i <= len(documents)})
        relevant = [documents[i - 1] for i in ids]
        logger.info(
            "Graded %d/%d chunks as relevant to %r",
            len(relevant),
            len(documents),
            grades.target,
        )
        return {"relevant_documents": relevant, "grading_target": grades.target}

    async def rewrite_query(self, state: GraphState) -> dict:
        """Reformulate the search query for one more search attempt.

        Only `search_query` changes. `standalone_question` (what the user
        actually asked) is left as is, so reranking, grading and the answer
        still judge chunks against the real question. Without this split, a
        rewrite that swapped "Face ID" for "Touch ID" made Touch ID chunks look
        relevant, and the user got Touch ID steps for a Face ID question.
        """
        response = await self._llm.ainvoke(
            [
                SystemMessage(content=prompts.REWRITE_SYSTEM),
                HumanMessage(
                    content=prompts.REWRITE_USER.format(
                        question=state["standalone_question"]
                    )
                ),
            ]
        )
        rewritten = response.text.strip() or state["search_query"]
        logger.info("Rewrote search query to %r", rewritten)
        return {
            "search_query": rewritten,
            "retry_count": state.get("retry_count", 0) + 1,
        }

    # --- Answering --------------------------------------------------------

    def refuse(self, state: GraphState) -> dict:
        """Fixed 'not in the guide' reply: no LLM, so nothing can be invented.

        It names what was looked for (the grader's target, e.g. "Face ID"), so
        the user knows exactly what the guide lacks.
        """
        target = (state.get("grading_target") or "").strip()
        text = (
            prompts.REFUSAL_MESSAGE.format(target=target)
            if target
            else prompts.REFUSAL_MESSAGE_GENERIC
        )
        return {**_answer(text), "refused": True}

    def refuse_out_of_scope(self, state: GraphState) -> dict:
        """Fixed reply for messages unrelated to using an iPhone.

        Reached straight from the query analysis, so off-topic questions and
        attempts to change the assistant's rules are declined after one LLM
        call instead of going through search, reranking, grading and a retry.
        """
        return {**_answer(prompts.OUT_OF_SCOPE_MESSAGE), "refused": True}

    async def generate(self, state: GraphState) -> dict:
        """Answer from the relevant chunks only, citing them as [n]."""
        response = await self._llm.ainvoke(
            [
                SystemMessage(content=prompts.GENERATE_SYSTEM),
                HumanMessage(
                    content=prompts.GENERATE_USER.format(
                        passages=prompts.format_passages(state["relevant_documents"]),
                        question=state["standalone_question"],
                    )
                ),
            ]
        )
        return _answer(response.text)

    def format_citations(self, state: GraphState) -> dict:
        """Build the sources list from chunk metadata, never from the LLM's text.

        Only the [n] markers that point at a real passage are kept, so a
        citation can never refer to a page the model wasn't given. If the
        model cited nothing, all graded-relevant passages are listed, since
        they were the only material it was allowed to use.
        """
        documents: list[Document] = state["relevant_documents"]
        cited = {int(n) for n in CITATION_PATTERN.findall(state["answer"])}
        ids = sorted(i for i in cited if 1 <= i <= len(documents))
        if not ids:
            ids = list(range(1, len(documents) + 1))

        sources = [
            {
                "id": i,
                "pages": documents[i - 1].metadata["pages"],
                "heading_path": documents[i - 1].metadata["heading_path"],
                # The chunk itself, so the UI can show exactly what was cited.
                "text": documents[i - 1].page_content,
            }
            for i in ids
        ]
        return {"sources": sources}

    async def check_grounding(self, state: GraphState) -> dict:
        """List any statement in the answer that its passages don't support.

        Runs after the reply has been shown (like the memory step), so it adds
        no visible delay, and only advises: the answer is never changed. The
        UI shows the result as a note under the answer. A slow or failed check
        is skipped ("checked": False) rather than delaying or failing the turn.
        """
        documents = state["relevant_documents"]
        messages = [
            SystemMessage(content=prompts.GROUNDING_SYSTEM),
            HumanMessage(
                content=prompts.GROUNDING_USER.format(
                    passages=prompts.format_passages(documents),
                    answer=state["answer"],
                )
            ),
        ]
        try:
            check: GroundingCheck = await asyncio.wait_for(
                self._grounding_checker.ainvoke(messages),
                timeout=self._settings.grounding_timeout_seconds,
            )
        except Exception:
            logger.warning("Grounding check skipped", exc_info=True)
            return {"grounding": {"checked": False, "unsupported": []}}
        unsupported = [claim for claim in check.unsupported_claims if claim.strip()]
        logger.info("Grounding check: %d unsupported statement(s)", len(unsupported))
        return {"grounding": {"checked": True, "unsupported": unsupported}}

    # --- Memory -------------------------------------------------------------

    async def summarize_memory(self, state: GraphState) -> dict:
        """Fold older messages into the rolling summary and remove them.

        Runs after every reply but only acts when the stored conversation has
        more than `memory_max_messages`. Everything except the last
        `memory_keep_messages` is summarized, then deleted from the state with
        RemoveMessage (the `add_messages` reducer deletes by message id). So
        the history the LLM reads, and the state the checkpointer saves, stay
        bounded however long the session lasts, while the summary keeps what
        later follow-ups may refer to ("the first thing I asked about").

        The summary only feeds `analyze_query` (to resolve references); it is
        never given to `generate`, so it can't become a source of answers.
        """
        messages = state["messages"]
        if len(messages) <= self._settings.memory_max_messages:
            return {}

        keep = self._settings.memory_keep_messages
        old = messages[:-keep] if keep > 0 else messages
        try:
            response = await self._llm.ainvoke(
                [
                    SystemMessage(content=prompts.SUMMARY_SYSTEM),
                    HumanMessage(
                        content=prompts.SUMMARY_USER.format(
                            summary=state.get("summary") or NO_SUMMARY,
                            messages=_format_transcript(old),
                        )
                    ),
                ]
            )
        except Exception:
            # Not fatal: keep the messages and try again after the next turn.
            logger.exception("Memory summarization failed; history kept as is")
            return {}

        summary = response.text.strip()
        if not summary:
            logger.warning("Empty memory summary; history kept as is")
            return {}
        logger.info("Folded %d messages into the conversation summary", len(old))
        return {
            "summary": summary,
            "messages": [RemoveMessage(id=m.id) for m in old],
        }


# --- Routing (the conditional edges) --------------------------------------


def route_after_check(state: GraphState) -> str:
    """Rejected input gets a fixed reply; valid input continues."""
    return REJECT_INPUT if state.get("input_error") else ANALYZE_QUERY


def route_after_analysis(state: GraphState) -> str:
    """Small talk and out-of-scope messages skip retrieval entirely."""
    intent = state.get("intent")
    if intent == "small_talk":
        return RESPOND_SMALL_TALK
    if intent == "out_of_scope":
        return REFUSE_OUT_OF_SCOPE
    return RETRIEVE


def make_route_after_grading(max_retries: int):
    """Build the grading router with the configured retry limit."""

    def route_after_grading(state: GraphState) -> str:
        """Answer if anything is relevant; otherwise retry once, then refuse."""
        if state.get("relevant_documents"):
            return GENERATE
        if state.get("retry_count", 0) < max_retries:
            return REWRITE_QUERY
        return REFUSE

    return route_after_grading
