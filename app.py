"""Chainlit entry point: a thin layer between the chat UI and the RAG graph.

This file only handles the conversation plumbing (sessions, streaming, the
PDF download button, error messages). All retrieval and answering logic lives
in `chatbot.pipeline`.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

import chainlit as cl
from chainlit.utils import utc_now
from langgraph.graph.state import CompiledStateGraph
from pydantic import ValidationError

from chatbot.errors import user_message_for
from chatbot.export import build_answer_pdf, build_chat_pdf
from chatbot.pipeline.citations import (
    citation_label,
    format_sources,
    passage_markdown,
)
from chatbot.pipeline.graph import build_graph
from chatbot.pipeline.streaming import (
    GroundingChecked,
    Reply,
    StepFinished,
    StepStarted,
    Token,
    stream_turn,
)
from chatbot.tracing import configure_tracing, turn_config
from chatbot.vectorstore import CollectionNotFoundError

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("app")

# Must run before any model is called: LangChain reads LANGSMITH_* from the
# environment when it starts a run. If the settings are invalid (e.g. a missing
# API key), don't crash on import: start_chat reports the problem to the user.
try:
    configure_tracing()
except ValidationError:
    logger.warning("Tracing not configured: settings could not be loaded")

PDF_ACTION = "download_pdf"
# One-click tools in the row under the latest reply (see _show_suggestions).
TEST_CASES_ACTION = "show_test_cases"  # opens the test cases side panel
EXPORT_CHAT_ACTION = "export_chat"  # sends the whole chat as a PDF
TEST_CASES_TITLE = "Test cases"
# Generated from the README by scripts/make_test_cases_page.py (the README
# itself is not in the Docker image); rendered by public/elements/TestCases.jsx.
TEST_CASES_DATA = Path(__file__).parent / "public" / "test-cases.json"
TEST_CASES_ELEMENT = "TestCases"
PDF_ERROR_MESSAGE = "Sorry, the PDF could not be created. Please try again."
TRANSCRIPT_KEY = "transcript"  # user_session key: this chat's exchanges, in order

# Example questions, shown as starters on the empty chat screen and as "Try
# asking" buttons under every reply, so anyone testing the app can try each
# behaviour in one click. The first five are answered from the guide (pages
# checked by scripts/evaluate.py); the last shows a refusal for a feature the
# guide doesn't cover.
EXAMPLE_QUESTIONS = (
    "How do I turn on Airplane Mode?",
    "Can I schedule Do Not Disturb?",
    "How do I set up Touch ID?",
    "How do I make a request to Siri?",
    "How do I add a city in Weather?",
    "How do I use Face ID?",
)
STARTER_COUNT = 4  # the start screen shows the first four
SUGGESTION_ACTION = "ask_suggestion"
# Shown as "Using answer pipeline" while it runs, "Used answer pipeline · 7.4 s"
# when done (Chainlit adds the Using/Used prefix to every step).
PIPELINE_GROUP_NAME = "answer pipeline"
SUGGESTIONS_KEY = "suggestions_message"  # user_session key of the current row

MISSING_INDEX_MESSAGE = (
    "The assistant could not start: the document index was not found in the "
    "Qdrant cluster set in .env. Check that QDRANT_URL and QDRANT_API_KEY are "
    "the ones for the pre-built index (see the README's Quick start), then "
    "restart the container."
)
STARTUP_ERROR_MESSAGE = (
    "The assistant could not start: the document index or AI service is "
    "unavailable. Please check the server logs and configuration (.env)."
)
# Notes added under an answer by the grounding check (see check_grounding).
GROUNDING_OK_NOTE = "*✓ Checked: every statement is supported by the cited passages.*"
GROUNDING_WARNING_NOTE = (
    "*⚠ Checked: {count} {statements} may go beyond the cited passages. Please "
    'verify on the cited pages (open the "answer pipeline" step for details).*'
)
TURN_ERROR_MESSAGE = (
    "Sorry, something went wrong while answering (the AI service or the search "
    "index may be temporarily unavailable). Please try again in a moment."
)


@lru_cache
def get_graph() -> CompiledStateGraph:
    """Build the graph once per process and share it across all sessions.

    Conversations stay separate because each session uses its own thread_id.
    """
    return build_graph()


@cl.on_app_startup
async def warm_up() -> None:
    """Build the graph when the server starts, before the first user arrives.

    Connecting to Qdrant and checking the collection takes a moment; doing it
    here means the first chat doesn't wait for it, and problems show up in the
    logs right away. It runs in a worker thread because the Qdrant client
    blocks, which would otherwise freeze the event loop.
    """
    try:
        await asyncio.to_thread(get_graph)
        logger.info("RAG graph ready")
    except Exception:
        # Not fatal here: lru_cache doesn't cache failures, so start_chat
        # tries again and shows the user a message if it still fails.
        logger.exception("Warm-up failed")


@cl.set_starters
async def starters(user: cl.User | None = None, language: str | None = None) -> list:
    """Clickable example questions shown on the empty chat screen.

    Labels are the questions themselves, so it's clear what clicking sends.
    The arguments are passed by Chainlit and not needed here.
    """
    return [
        cl.Starter(label=question, message=question)
        for question in EXAMPLE_QUESTIONS[:STARTER_COUNT]
    ]


async def _show_suggestions(question: str) -> None:
    """Show the row under the latest reply: example questions and tools.

    "Try asking" buttons send an example question (the one just asked is left
    out); then two tools, one click each: "Show test cases" opens the test
    cases in the side panel, "Export chat (PDF)" downloads the whole chat.
    Starters only appear on the empty chat screen, so this row keeps the
    examples and tools in view for the whole conversation. The previous row
    is removed first, so there is only ever one, at the bottom.
    """
    previous: cl.Message | None = cl.user_session.get(SUGGESTIONS_KEY)
    if previous is not None:
        await previous.remove()
    asked = question.strip().casefold()
    suggestions = cl.Message(
        content="**Try asking:**",
        actions=[
            cl.Action(
                name=SUGGESTION_ACTION,
                label=example,
                icon="message-circle-question",
                payload={"question": example},
            )
            for example in EXAMPLE_QUESTIONS
            if example.casefold() != asked
        ]
        + [
            cl.Action(
                name=TEST_CASES_ACTION,
                label="Show test cases",
                icon="list-checks",
                payload={},
            ),
            cl.Action(
                name=EXPORT_CHAT_ACTION,
                label="Export chat (PDF)",
                icon="file-down",
                payload={},
            ),
        ],
    )
    await suggestions.send()
    cl.user_session.set(SUGGESTIONS_KEY, suggestions)


@cl.action_callback(SUGGESTION_ACTION)
async def ask_suggestion(action: cl.Action) -> None:
    """Send a clicked example question as if the user had typed it."""
    question = action.payload["question"]
    message = cl.Message(content=question, author="User", type="user_message")
    await message.send()
    await handle_message(message)


@cl.on_chat_start
async def start_chat() -> None:
    """Fail early and visibly if the index or credentials are not usable."""
    try:
        await asyncio.to_thread(get_graph)
    except CollectionNotFoundError:
        logger.exception("Vector collection missing")
        await cl.Message(content=MISSING_INDEX_MESSAGE).send()
    except Exception as error:
        logger.exception("Failed to build the RAG graph")
        # A rejected key or an unreachable service gets a message saying what
        # to fix; anything else the generic startup message.
        await cl.Message(content=user_message_for(error, STARTUP_ERROR_MESSAGE)).send()


@cl.on_message
async def handle_message(message: cl.Message) -> None:
    """Answer a user message (see _answer)."""
    await _answer(message)


async def _answer(message: cl.Message) -> None:
    """Run the graph for one user message, streaming the answer as it is written.

    The reply (with its sources) is sent as soon as the graph produces it; the
    loop then keeps going while the graph finishes its memory step, so that
    step never delays what the user sees.
    """
    started = time.perf_counter()
    reply = cl.Message(content="")
    sent = False
    steps = PipelineSteps()

    try:
        async for event in stream_turn(
            get_graph(), message.content, turn_config(cl.context.session.id)
        ):
            if isinstance(event, Token):
                await steps.close()  # the answer is arriving: fold the steps
                await reply.stream_token(event.text)
            elif isinstance(event, StepStarted):
                await steps.start(event)
            elif isinstance(event, StepFinished):
                await steps.finish(event)
            elif isinstance(event, GroundingChecked):
                if sent:  # the check runs after the reply; add its note under it
                    await _add_grounding_note(reply, event)
            elif not sent:
                await steps.close()
                await _finish_reply(reply, message.content, event)
                sent = True
                logger.info("Reply ready in %.1fs", time.perf_counter() - started)
    except Exception as error:
        logger.exception("Turn failed")
        await steps.fail_open_steps()
        if not sent:
            # e.g. "The AI service is receiving too many requests…" for a rate
            # limit; the generic message for anything not recognised.
            await cl.Message(content=user_message_for(error, TURN_ERROR_MESSAGE)).send()
        return

    if not sent:  # every graph path ends in a reply node, so this is a bug
        logger.error("Turn finished without a reply")
        await cl.Message(content=TURN_ERROR_MESSAGE).send()
        return
    logger.info("Turn completed in %.1fs", time.perf_counter() - started)
    await _show_suggestions(message.content)


class PipelineSteps:
    """Shows the pipeline steps of one turn, grouped under a single line.

    The group ("Using answer pipeline") opens as soon as the first step
    starts, so progress is visible live: each step appears inside it when its
    node starts ("Using reranking") and gets its time in its name when it
    finishes ("Used reranking · 2.2 s"), with the details (the question as
    understood, the passages found and their rerank scores, what the
    relevance check looked for) inside. When the answer starts streaming, the
    group closes itself to one line ("Used answer pipeline · 7.4 s"), so the
    chat stays compact; clicking it shows how the answer was reached.
    """

    def __init__(self) -> None:
        self._open: dict[str, cl.Step] = {}  # node -> its running step
        self._group: cl.Step | None = None
        self._group_started = 0.0  # perf_counter() when the group opened
        self._group_closed = False

    async def _parent_id(self) -> str | None:
        """The group's id, creating and showing the group on first use."""
        if self._group is None:
            # Explicit parent: the group belongs to this turn's run, next to
            # the reply, not inside it.
            current = cl.context.current_step
            self._group = cl.Step(
                name=PIPELINE_GROUP_NAME,
                type="tool",
                parent_id=current.id if current else None,
                show_input=False,
                default_open=True,  # open while it runs...
                auto_collapse=True,  # ...and closes itself once finished
            )
            self._group.start = utc_now()
            self._group_started = time.perf_counter()
            await self._group.send()
        return self._group.id

    async def _new_step(self, label: str) -> cl.Step:
        return cl.Step(
            name=label,
            type="tool",
            parent_id=await self._parent_id(),
            show_input=False,
        )

    async def start(self, event: StepStarted) -> None:
        step = await self._new_step(event.label)
        step.start = utc_now()
        self._open[event.node] = step
        await step.send()

    async def finish(self, event: StepFinished) -> None:
        # The memory step is only described once it has acted, so it has no
        # running step yet: create it now.
        step = self._open.pop(event.node, None)
        is_new = step is None
        if is_new:
            step = await self._new_step(event.label)
            step.start = utc_now()
        step.name = f"{event.label} · {event.seconds:.1f} s"
        step.output = event.summary
        step.end = utc_now()
        await (step.send() if is_new else step.update())

    async def close(self) -> None:
        """Mark the group finished (it collapses) and show the total time.

        Called when the answer starts streaming, or when a reply that isn't
        streamed (a refusal) is ready. Calling it again does nothing.
        """
        if self._group is None or self._group_closed:
            return
        self._group_closed = True
        seconds = time.perf_counter() - self._group_started
        self._group.name = f"{PIPELINE_GROUP_NAME} · {seconds:.1f} s"
        self._group.end = utc_now()
        await self._group.update()

    async def fail_open_steps(self) -> None:
        """Mark steps that were running when the turn failed."""
        for step in self._open.values():
            step.output = "Stopped: something went wrong."
            step.is_error = True
            step.end = utc_now()
            await step.update()
        self._open.clear()
        await self.close()


async def _finish_reply(reply: cl.Message, question: str, event: Reply) -> None:
    """Complete the reply: fixed text, sources, passages and the PDF button."""
    if not reply.content:  # refusals and input errors are not streamed
        reply.content = event.answer
    sources = format_sources(event.sources)
    if sources:
        await reply.stream_token(f"\n\n{sources}")
        # One side-panel element per source, named "[n]". Chainlit links every
        # "[n]" in the message to it, so clicking a citation marker in the
        # answer or the sources list shows the exact passage from the guide.
        reply.elements = [
            cl.Text(
                name=citation_label(source),
                content=passage_markdown(source),
                display="side",
            )
            for source in event.sources
        ]
        # Only answers grounded in the guide (they have sources) get a PDF.
        # The payload travels to the browser and back with the click, so the
        # server keeps no per-answer state. Editing it would only change the
        # PDF the same user gets back, so it is safe to trust here.
        reply.actions = [
            cl.Action(
                name=PDF_ACTION,
                label="Download answer as PDF",
                icon="download",
                payload={
                    "question": question,
                    "standalone_question": event.standalone_question,
                    "answer": event.answer,
                    "sources": _pdf_sources(event.sources),
                },
            )
        ]
    await reply.send()
    _record_exchange(question, event)


async def _add_grounding_note(reply: cl.Message, event: GroundingChecked) -> None:
    """Add the grounding check's result under an answer that is already shown."""
    if event.unsupported:
        count = len(event.unsupported)
        note = GROUNDING_WARNING_NOTE.format(
            count=count, statements="statement" if count == 1 else "statements"
        )
    else:
        note = GROUNDING_OK_NOTE
    reply.content += f"\n\n{note}"
    await reply.update()


def _pdf_sources(sources: list[dict]) -> list[dict]:
    """Sources as the PDFs list them: pages and sections, not passage text."""
    return [{k: v for k, v in source.items() if k != "text"} for source in sources]


def _record_exchange(question: str, event: Reply) -> None:
    """Add this question and its reply to the chat's transcript.

    The transcript is kept in the Chainlit session (server memory, one per
    browser tab), separately from the graph's history: the graph trims old
    messages into a summary, but the downloaded chat should contain every
    exchange in full.
    """
    transcript: list[dict] = cl.user_session.get(TRANSCRIPT_KEY) or []
    transcript.append(
        {
            "question": question,
            "answer": event.answer,
            "sources": _pdf_sources(event.sources),
            "standalone_question": event.standalone_question,
        }
    )
    cl.user_session.set(TRANSCRIPT_KEY, transcript)


@cl.action_callback(PDF_ACTION)
async def download_pdf(action: cl.Action) -> None:
    """Build the PDF for the clicked answer and send it as a downloadable file."""
    payload = action.payload
    await _send_pdf(
        lambda: build_answer_pdf(
            payload["question"],
            payload["answer"],
            payload["sources"],
            payload.get("standalone_question", ""),
        ),
        filename="iphone-guide-answer.pdf",
        intro="Here is the answer as a PDF:",
    )


@lru_cache
def _test_cases() -> dict | None:
    """The test cases for the side panel, read once (None if unavailable)."""
    try:
        return json.loads(TEST_CASES_DATA.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        logger.exception("Test cases unavailable: %s", TEST_CASES_DATA)
        return None


@cl.action_callback(TEST_CASES_ACTION)
async def show_test_cases(action: cl.Action) -> None:
    """Show the test cases in the side panel (a custom element)."""
    data = _test_cases()
    if data is None:  # a missing file must never break the chat
        return
    await cl.ElementSidebar.set_title(TEST_CASES_TITLE)
    await cl.ElementSidebar.set_elements(
        [cl.CustomElement(name=TEST_CASES_ELEMENT, props=data)], key="test-cases"
    )


@cl.action_callback(EXPORT_CHAT_ACTION)
async def export_chat(action: cl.Action) -> None:
    """Send a PDF of every question and answer in this chat so far."""
    transcript: list[dict] = cl.user_session.get(TRANSCRIPT_KEY) or []
    if not transcript:
        await cl.Message(content="There is nothing in this chat to export yet.").send()
        return
    await _send_pdf(
        lambda: build_chat_pdf(transcript),
        filename="iphone-guide-chat.pdf",
        intro=f"Here is the whole chat ({_count(len(transcript))}) as a PDF:",
    )


def _count(questions: int) -> str:
    """'1 question' / '3 questions'."""
    return f"{questions} question{'' if questions == 1 else 's'}"


async def _send_pdf(build: Callable[[], bytes], filename: str, intro: str) -> None:
    """Build a PDF off the event loop and send it as a downloadable file."""
    try:
        # ReportLab is CPU-bound: run it in a worker thread so other users'
        # sessions keep streaming while the PDF is built.
        pdf = await asyncio.to_thread(build)
    except Exception:
        logger.exception("PDF export failed")
        await cl.Message(content=PDF_ERROR_MESSAGE).send()
        return
    await cl.Message(
        content=intro,
        elements=[
            cl.File(
                name=filename, content=pdf, mime="application/pdf", display="inline"
            )
        ],
    ).send()
