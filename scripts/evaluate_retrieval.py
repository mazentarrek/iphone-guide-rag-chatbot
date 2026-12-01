"""Measure retrieval quality: does the right page reach the model?

`scripts/evaluate.py` judges whole answers. This script isolates retrieval,
so changes to search (chunk size, k, hybrid search, reranking) can be compared
with numbers. Each question has the page(s) where the guide answers it, found
by reading the PDF. It runs the app's own `retrieve` and `rerank` nodes and
reports, per question, where the first chunk from an expected page ranked:

    hit@12  an expected page is among the 12 candidates retrieved
    hit@5   ... among the 5 chunks passed on (search order, then reranked)
    MRR     mean of 1/rank of the first hit in the 12 (1.0 = always first)

Questions come in three kinds, because keyword and vector search fail in
different ways: "exact" (full questions using the guide's term, e.g. "Personal
Hotspot"), "paraphrase" (no shared keyword, e.g. "share my iPhone's internet
with my laptop") and "short" (a few words in the guide's own phrasing, e.g.
"Shake to undo").

    uv run python -m scripts.evaluate_retrieval               # search + rerank
    uv run python -m scripts.evaluate_retrieval --no-rerank   # search only, no LLM
    uv run python -m scripts.evaluate_retrieval --dense-only  # vector search only
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass

from langchain_core.documents import Document

from chatbot.config import get_settings
from chatbot.models import get_chat_model
from chatbot.pipeline.nodes import PipelineNodes
from chatbot.pipeline.reranker import LLMReranker
from chatbot.vectorstore import get_vector_store

TOP_N = 5


@dataclass(frozen=True)
class Case:
    """A question and the pages where the guide answers it."""

    question: str
    pages: frozenset[int]
    kind: str  # "exact", "paraphrase" or "short"


CASES = [
    Case("How do I turn on Airplane Mode?", frozenset({40}), "exact"),
    Case("Can I schedule Do Not Disturb?", frozenset({32}), "exact"),
    Case("How do I set up Touch ID?", frozenset({37, 38}), "exact"),
    Case("How do I make a request to Siri?", frozenset({41, 42}), "exact"),
    Case("How do I set up Personal Hotspot?", frozenset({33, 34}), "exact"),
    Case("How do I use Find My iPhone?", frozenset({39}), "exact"),
    Case("What is iCloud Keychain?", frozenset({38}), "exact"),
    Case("How do I turn on Guided Access?", frozenset({141, 142}), "exact"),
    Case("How do I turn VoiceOver on?", frozenset({127, 128}), "exact"),
    Case("How do I take a panorama photo?", frozenset({79}), "exact"),
    Case("How do I add a page to my Reading List?", frozenset({58}), "exact"),
    Case("How do I restart my iPhone?", frozenset({154}), "exact"),
    Case(
        "How can I share my iPhone's internet connection with my laptop?",
        frozenset({33, 34}),
        "paraphrase",
    ),
    Case(
        "How can I see how much battery is left as a number?",
        frozenset({40}),
        "paraphrase",
    ),
    Case(
        "How do I capture an image of what's on my screen?",
        frozenset({80}),
        "paraphrase",
    ),
    Case("My phone is lost. How can I see where it is?", frozenset({39}), "paraphrase"),
    Case("How do I remove an app from my phone?", frozenset({104}), "paraphrase"),
    Case(
        "How can I keep my child inside a single app?",
        frozenset({141, 142}),
        "paraphrase",
    ),
    Case("How do I make the words on screen bigger?", frozenset({139}), "paraphrase"),
    Case(
        "How do I stop the side buttons from changing the ringer volume?",
        frozenset({11}),
        "paraphrase",
    ),
    Case(
        "How do I change the picture behind my apps?", frozenset({24, 25}), "paraphrase"
    ),
    Case("How do I turn my phone off and on again?", frozenset({154}), "paraphrase"),
    # Short queries in the guide's own words, the way people often type. These
    # are where vector search alone is weakest: a few words carry little
    # meaning, and the exact phrase matters more than its topic.
    Case("Shake to undo", frozenset({26}), "short"),
    Case("How do I undo typing?", frozenset({26}), "short"),
    Case("Set a sleep timer", frozenset({89}), "short"),
    Case("Search by timeframe", frozenset({52}), "short"),
    Case("Show or hide a group", frozenset({115}), "short"),
    Case("Quote some text when you reply", frozenset({50}), "short"),
    Case("Manage deleted messages", frozenset({48}), "short"),
    Case("Dial manually", frozenset({44}), "short"),
    Case("How do I stop my kids from buying apps?", frozenset({36}), "short"),
]


def first_hit_rank(documents: list[Document], pages: frozenset[int]) -> int | None:
    """1-based rank of the first chunk that touches an expected page, or None."""
    for rank, document in enumerate(documents, start=1):
        if pages & set(document.metadata["pages"]):
            return rank
    return None


@dataclass(frozen=True)
class Result:
    case: Case
    search_rank: int | None  # rank among the retrieved candidates
    final_rank: int | None  # rank among the TOP_N passed on (after reranking)


def summarize(results: list[Result]) -> dict[str, float]:
    """hit@k, hit@TOP_N and MRR over a list of results (0.0-1.0 each)."""
    count = len(results) or 1
    return {
        "hit@k": sum(r.search_rank is not None for r in results) / count,
        "hit@5 search": sum(
            r.search_rank is not None and r.search_rank <= TOP_N for r in results
        )
        / count,
        "hit@5 final": sum(r.final_rank is not None for r in results) / count,
        "mrr": sum(1 / r.search_rank for r in results if r.search_rank) / count,
    }


async def evaluate(rerank: bool, hybrid: bool) -> list[Result]:
    """Run every case through the app's retrieve and rerank nodes."""
    settings = get_settings().model_copy(update={"hybrid_search": hybrid})
    llm = get_chat_model(settings)
    nodes = PipelineNodes(
        llm=llm,
        vector_store=get_vector_store(settings),
        settings=settings,
        reranker=LLMReranker(llm) if rerank else None,
    )
    results = []
    for case in CASES:
        state = {"search_query": case.question, "standalone_question": case.question}
        state |= nodes.retrieve(state)
        state |= await nodes.rerank(state)
        results.append(
            Result(
                case,
                first_hit_rank(state["documents"], case.pages),
                first_hit_rank(state["reranked_documents"], case.pages),
            )
        )
    return results


def report(results: list[Result], k: int) -> None:
    """Print one line per question, then the metrics per kind and overall."""
    for r in results:
        found = f"#{r.search_rank}" if r.search_rank else "miss"
        final = f"#{r.final_rank}" if r.final_rank else "miss"
        print(f"{found:>6} {final:>5}  {r.case.kind:10s} {r.case.question}")
    print(f"\n{'':12s} hit@{k:<4} hit@5(search) hit@5(final)  MRR")
    for kind in ("exact", "paraphrase", "short", "all"):
        subset = [r for r in results if kind in ("all", r.case.kind)]
        m = summarize(subset)
        print(
            f"{kind:12s} {m['hit@k']:5.0%}  {m['hit@5 search']:12.0%}"
            f"  {m['hit@5 final']:11.0%}  {m['mrr']:.2f}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--no-rerank", action="store_true", help="skip reranking (no LLM calls)"
    )
    parser.add_argument(
        "--dense-only",
        action="store_true",
        help="vector search only, even if hybrid search is on in the settings",
    )
    args = parser.parse_args()
    hybrid = get_settings().hybrid_search and not args.dense_only
    print(f"Search: {'hybrid (vector + BM25)' if hybrid else 'vector only'}")
    print("search final  (rank of the first chunk from an expected page)\n")
    results = asyncio.run(evaluate(rerank=not args.no_rerank, hybrid=hybrid))
    report(results, get_settings().retrieval_k)
