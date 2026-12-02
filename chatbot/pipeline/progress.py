"""Describe each pipeline step for the user ("How I found this" in the UI).

While a turn runs, the UI shows one collapsible step per graph node: what the
assistant understood, what it searched for, how it ranked and checked the
passages, and how long each step took. This makes the pipeline's decisions
visible (and checkable) instead of a black box.

This module only turns a node's state update into short Markdown; it knows
nothing about Chainlit, so it can be tested on its own.
"""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_core.messages import RemoveMessage

from chatbot.pipeline.citations import format_pages
from chatbot.pipeline.nodes import (
    ANALYZE_QUERY,
    CHECK_GROUNDING,
    GENERATE,
    GRADE_DOCUMENTS,
    REFUSE,
    REFUSE_OUT_OF_SCOPE,
    RERANK,
    RETRIEVE,
    REWRITE_QUERY,
    SUMMARIZE_MEMORY,
)

# Step names as shown in the UI, which prefixes them with "Using" while the
# step runs and "Used" once it is done ("Used reranking").
STEP_LABELS = {
    ANALYZE_QUERY: "question analysis",
    RETRIEVE: "guide search",
    RERANK: "reranking",
    GRADE_DOCUMENTS: "relevance check",
    REWRITE_QUERY: "search rewrite",
    GENERATE: "answer writing",
    CHECK_GROUNDING: "grounding check",
    REFUSE: "refusal",
    REFUSE_OUT_OF_SCOPE: "scope check",
    SUMMARIZE_MEMORY: "conversation memory",
}
# Shown live, from the moment the node starts. Not listed: instant bookkeeping
# (input check, citations) and replies that are themselves the visible answer.
# The memory step runs after the reply and only matters when it acts, so it
# is described afterwards, and only if it folded messages.
LIVE_STEPS = frozenset(STEP_LABELS) - {SUMMARIZE_MEMORY}
SHOWN_CANDIDATES = 3  # search results listed (of retrieval_k)


def _location(document: Document) -> str:
    """'p. 40 · Basics > Travel with iPhone' for a chunk."""
    meta = document.metadata
    return f"{format_pages(meta['pages'])} · {meta['heading_path']}"


def _analysis(update: dict, turn: dict) -> str:
    if update.get("intent") == "small_talk":
        return "Small talk: no search needed."
    if update.get("intent") == "out_of_scope":
        return "Not about using an iPhone: no search needed."
    standalone = update.get("standalone_question", "")
    if standalone and standalone != turn.get("question"):
        # The analysis rewrote the message, e.g. resolved "it" from history.
        return f"Understood as: **{standalone}**"
    return f"Question: **{standalone}**"


def _search(update: dict, turn: dict) -> str:
    documents = update.get("documents", [])
    attempt = "Second search" if turn.get("retry_count") else "Searched"
    query = turn.get("search_query", "")
    header = f"{attempt} for “{query}”: {len(documents)} candidate passages."
    lines = [f"{header} Best matches:"]
    lines += [f"- {_location(d)}" for d in documents[:SHOWN_CANDIDATES]]
    return "\n".join(lines)


def _rerank(update: dict, turn: dict) -> str:
    kept = update.get("reranked_documents", [])
    if not kept or "rerank_score" not in kept[0].metadata:
        if turn.get("retry_count"):
            return (
                f"Second search: kept the search order to save time; top "
                f"{len(kept)} passed to the relevance check."
            )
        return f"Kept the search order (reranking skipped); top {len(kept)} kept."
    lines = [f"Scored all candidates 0–10 and kept the best {len(kept)}:"]
    lines += [f"- **{d.metadata['rerank_score']}** · {_location(d)}" for d in kept]
    return "\n".join(lines)


def _grading(update: dict, turn: dict) -> str:
    relevant = update.get("relevant_documents", [])
    checked = len(turn.get("reranked_documents", []))
    target = update.get("grading_target") or "the question"
    if not relevant:
        return f"Looked for **{target}**: none of the {checked} passages covers it."
    lines = [
        f"Looked for **{target}**: {len(relevant)} of {checked} passages cover it."
    ]
    lines += [f"- {_location(d)}" for d in relevant]
    return "\n".join(lines)


def _rewrite(update: dict, turn: dict) -> str:
    return f"Nothing relevant found, so searching again with: “{update.get('search_query', '')}”"


def _generate(update: dict, turn: dict) -> str:
    count = len(turn.get("relevant_documents", []))
    plural = "passage" if count == 1 else "passages"
    return f"Answered using only these {count} {plural} of the guide."


def _refuse(update: dict, turn: dict) -> str:
    return (
        "No passage covers the question, so the assistant says so instead of "
        "answering from outside the guide."
    )


def _out_of_scope(update: dict, turn: dict) -> str:
    return (
        "Declined without searching: the guide only covers using an iPhone "
        "(iOS 7.1, iPhone 4 to iPhone 5s)."
    )


def _grounding(update: dict, turn: dict) -> str:
    result = update.get("grounding") or {}
    if not result.get("checked"):
        return "Skipped: the check didn't finish in time (the answer is unchanged)."
    unsupported = result.get("unsupported", [])
    if not unsupported:
        return "Every statement in the answer is supported by the cited passages."
    lines = [f"{len(unsupported)} statement(s) not clearly supported by the passages:"]
    lines += [f"- {claim}" for claim in unsupported]
    return "\n".join(lines)


def _memory(update: dict, turn: dict) -> str:
    folded = sum(isinstance(m, RemoveMessage) for m in update.get("messages", []))
    return f"Folded {folded} older messages into the conversation summary."


_DESCRIBERS = {
    ANALYZE_QUERY: _analysis,
    RETRIEVE: _search,
    RERANK: _rerank,
    GRADE_DOCUMENTS: _grading,
    REWRITE_QUERY: _rewrite,
    GENERATE: _generate,
    REFUSE: _refuse,
    CHECK_GROUNDING: _grounding,
    REFUSE_OUT_OF_SCOPE: _out_of_scope,
    SUMMARIZE_MEMORY: _memory,
}


def describe_step(node: str, update: dict, turn: dict) -> str | None:
    """Markdown describing what a node did, or None if it isn't shown.

    Args:
        node: The graph node that just finished.
        update: The state keys that node returned.
        turn: Everything the turn has produced so far, this update included
            (some descriptions need earlier results, e.g. the search query).
    """
    if node == SUMMARIZE_MEMORY and not update.get("summary"):
        return None  # below the memory limit: nothing happened
    describer = _DESCRIBERS.get(node)
    return describer(update, turn) if describer else None
