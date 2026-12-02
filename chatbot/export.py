"""Export answers as PDFs: one cited answer, or the whole conversation.

ReportLab builds the document from "flowables" (paragraphs, lines, spacers)
that it lays out onto pages. Answers contain light Markdown (paragraphs,
numbered and bulleted lists, **bold**), which is converted to ReportLab's
small XML-like paragraph markup.

The built-in PDF fonts (Helvetica) can only draw the Windows-1252 character
set. Characters outside it (e.g. the non-breaking hyphen the model writes in
"Wi-Fi") would show up as black boxes, so text is normalized first.
"""

from __future__ import annotations

import io
import re
from datetime import UTC, datetime

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import HRFlowable, Paragraph, SimpleDocTemplate

from chatbot.pipeline.citations import format_pages
from chatbot.pipeline.prompts import GUIDE_NAME

BOLD_PATTERN = re.compile(r"\*\*(.+?)\*\*")
LIST_ITEM_PATTERN = re.compile(r"^(\s*)(\d+[.)]|[-*•])\s+(.*)$")
HEADING_PATTERN = re.compile(r"^\s*#{1,6}\s+(.*)$")

# Common characters outside Windows-1252, mapped to ones the PDF font has.
PDF_CHAR_REPLACEMENTS = str.maketrans(
    {
        "‐": "-",  # hyphen
        "‑": "-",  # non-breaking hyphen
        "‒": "-",  # figure dash
        "−": "-",  # minus sign
        " ": " ",  # no-break space
        " ": " ",  # narrow no-break space
        "→": "->",  # right arrow
        "←": "<-",  # left arrow
    }
)
PDF_ENCODING = "cp1252"  # Windows-1252, what the built-in fonts can draw


def pdf_safe(text: str) -> str:
    """Make text drawable by the built-in PDF fonts.

    Known characters are replaced with close equivalents; anything else the
    font can't draw (e.g. an emoji) becomes "?" rather than a black box.
    """
    text = text.translate(PDF_CHAR_REPLACEMENTS)
    return text.encode(PDF_ENCODING, errors="replace").decode(PDF_ENCODING)


def _markup(text: str) -> str:
    """Escape text for ReportLab's paragraph markup and render **bold**.

    Only &, < and > have a meaning in that markup, so only they are escaped
    (html.escape would also turn quotes into entities).
    """
    text = pdf_safe(text)
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return BOLD_PATTERN.sub(r"<b>\1</b>", text)


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    body = ParagraphStyle(
        "body", parent=base["Normal"], fontSize=11, leading=15, spaceAfter=6
    )
    return {
        "title": ParagraphStyle(
            "title", parent=base["Title"], fontSize=16, spaceAfter=4
        ),
        "meta": ParagraphStyle(
            "meta", parent=base["Normal"], fontSize=9, textColor=colors.grey
        ),
        "heading": ParagraphStyle("heading", parent=base["Heading3"], spaceBefore=12),
        "body": body,
        "list": ParagraphStyle("list", parent=body, leftIndent=18, spaceAfter=3),
    }


def _answer_flowables(answer: str, styles: dict[str, ParagraphStyle]) -> list:
    """Convert the answer's light Markdown into ReportLab paragraphs."""
    flowables = []
    for line in answer.splitlines():
        if not line.strip():
            continue
        if heading := HEADING_PATTERN.match(line):
            flowables.append(Paragraph(f"<b>{_markup(heading[1])}</b>", styles["body"]))
            continue
        item = LIST_ITEM_PATTERN.match(line)
        if item is None:
            flowables.append(Paragraph(_markup(line), styles["body"]))
            continue
        indent, marker, content = item.groups()
        bullet = marker if marker[0].isdigit() else "•"
        level = len(indent.expandtabs(4)) // 2  # nested items are indented
        style = ParagraphStyle(
            f"list{level}", parent=styles["list"], leftIndent=18 + 14 * level
        )
        flowables.append(Paragraph(_markup(content), style, bulletText=bullet))
    return flowables


def _render(story: list, title: str) -> bytes:
    """Lay the flowables out on A4 pages and return the PDF bytes."""
    buffer = io.BytesIO()
    SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=2 * cm,
        rightMargin=2 * cm,
        topMargin=2 * cm,
        bottomMargin=2 * cm,
        title=title,
    ).build(story)
    return buffer.getvalue()


def build_answer_pdf(
    question: str,
    answer: str,
    sources: list[dict],
    standalone_question: str = "",
) -> bytes:
    """Render the question, the answer and its sources as a PDF.

    Args:
        question: The user's message as typed.
        answer: The generated answer ([n] markers and light Markdown allowed).
        sources: Citations as built by the graph (`id`, `pages`, `heading_path`).
        standalone_question: The question as the assistant understood it. Shown
            when it differs from `question`, so a follow-up like "Can I
            schedule it?" still makes sense on paper.

    Returns:
        The PDF file content.
    """
    return _render(
        _story(question, answer, sources, standalone_question),
        title="iPhone User Guide answer",
    )


def _header(title: str, styles: dict[str, ParagraphStyle]) -> list:
    """Document title, generation time and a divider."""
    return [
        Paragraph(_markup(title), styles["title"]),
        Paragraph(f"Generated {datetime.now(UTC):%Y-%m-%d %H:%M} UTC", styles["meta"]),
        HRFlowable(width="100%", color=colors.lightgrey, spaceBefore=6, spaceAfter=6),
    ]


def _turn_flowables(
    question: str,
    answer: str,
    sources: list[dict],
    standalone_question: str,
    styles: dict[str, ParagraphStyle],
    question_label: str = "Question",
) -> list:
    """One question with its answer and sources (shared by both PDFs)."""
    flowables = [
        Paragraph(question_label, styles["heading"]),
        Paragraph(_markup(question), styles["body"]),
    ]
    if standalone_question and standalone_question.strip() != question.strip():
        flowables.append(
            Paragraph(
                f"<i>Interpreted as: {_markup(standalone_question)}</i>", styles["meta"]
            )
        )
    flowables += [
        Paragraph("Answer", styles["heading"]),
        *_answer_flowables(answer, styles),
    ]
    if sources:
        flowables.append(Paragraph("Sources", styles["heading"]))
        for source in sources:
            text = f"{format_pages(source['pages'])} · {source['heading_path']}"
            flowables.append(
                Paragraph(_markup(text), styles["list"], bulletText=f"[{source['id']}]")
            )
    return flowables


def _story(
    question: str, answer: str, sources: list[dict], standalone_question: str
) -> list:
    """The single-answer document's content, top to bottom."""
    styles = _styles()
    return _header(f"Answer from the {GUIDE_NAME}", styles) + _turn_flowables(
        question, answer, sources, standalone_question, styles
    )


def _turn_count(turns: int) -> str:
    """'1 question and answer' / '3 questions and answers'."""
    return "1 question and answer" if turns == 1 else f"{turns} questions and answers"


def _chat_story(turns: list[dict]) -> list:
    """The whole-chat document: every question and answer, in order."""
    styles = _styles()
    story = _header(f"Conversation about the {GUIDE_NAME}", styles)
    story.append(Paragraph(_turn_count(len(turns)), styles["meta"]))
    for number, turn in enumerate(turns, start=1):
        if number > 1:
            story.append(
                HRFlowable(
                    width="100%", color=colors.lightgrey, spaceBefore=10, spaceAfter=2
                )
            )
        story += _turn_flowables(
            turn["question"],
            turn["answer"],
            turn.get("sources", []),
            turn.get("standalone_question", ""),
            styles,
            question_label=f"Question {number}",
        )
    return story


def build_chat_pdf(turns: list[dict]) -> bytes:
    """Render the whole conversation as one PDF.

    Args:
        turns: The session's exchanges in order, each with `question`,
            `answer`, and optionally `sources` and `standalone_question`
            (the same fields as one answer's PDF).

    Returns:
        The PDF file content.
    """
    return _render(_chat_story(turns), title="iPhone User Guide conversation")
