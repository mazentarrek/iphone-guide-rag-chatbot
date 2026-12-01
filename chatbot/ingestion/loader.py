"""Load the iPhone User Guide PDF into paragraph-level LangChain Documents.

Each returned Document is one paragraph (a PyMuPDF text block) with metadata
describing where it came from: page, chapter, section and subsection.

Headings are detected by font size, page furniture (footers, figure labels,
chapter numbers) is dropped, and the current chapter/section is carried
across page breaks so that text continuing onto a new page keeps its section.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path

import pymupdf
from langchain_core.documents import Document

TEXT_BLOCK_TYPE = 0  # PyMuPDF block type for text (1 = image)


@dataclass(frozen=True)
class LoaderConfig:
    """Document-specific layout rules, found by inspecting the PDF's fonts.

    These values describe the iPhone User Guide's styling. A different PDF
    would need different values, which is why they live here and not inline.
    """

    excluded_pages: frozenset[int] = field(
        default_factory=lambda: frozenset({1, 2, 3, 4, 5, 6, 7, 162})
    )  # 1-based: cover, table of contents, legal/trademark page
    chapter_title_size: float = 20.0
    chapter_number_size: float = 55.0
    section_heading_size: float = 14.0
    subsection_heading_size: float = 12.0
    footer_min_y: float = 720.0  # spans starting below this line are footers
    figure_label_font_prefix: str = "Helvetica"  # labels drawn on screenshots
    size_tolerance: float = 0.5


class SpanKind(Enum):
    """What role a piece of text plays on the page."""

    BODY = auto()
    CHAPTER_TITLE = auto()
    SECTION = auto()
    SUBSECTION = auto()
    DROP = auto()


@dataclass
class _Position:
    """Where the reader currently is in the document's heading hierarchy."""

    chapter: str = ""
    section: str = ""
    subsection: str = ""


def _size_matches(size: float, target: float, tolerance: float) -> bool:
    return abs(size - target) < tolerance


def _classify_span(span: dict, config: LoaderConfig) -> SpanKind:
    """Decide whether a span is body text, a heading, or something to drop."""
    size = span["size"]
    top_y = span["bbox"][1]
    text = span["text"].strip()
    tol = config.size_tolerance

    if top_y >= config.footer_min_y:
        return SpanKind.DROP
    if span["font"].startswith(config.figure_label_font_prefix):
        return SpanKind.DROP
    if _size_matches(size, config.chapter_number_size, tol):
        return SpanKind.DROP
    if _size_matches(size, config.chapter_title_size, tol):
        # A stray 20pt bullet glyph exists on page 14; titles contain letters.
        has_letters = any(ch.isalpha() for ch in text)
        return SpanKind.CHAPTER_TITLE if has_letters else SpanKind.DROP
    if _size_matches(size, config.section_heading_size, tol):
        return SpanKind.SECTION
    if _size_matches(size, config.subsection_heading_size, tol):
        return SpanKind.SUBSECTION
    return SpanKind.BODY


def _join_lines(lines: list[str]) -> str:
    """Join the lines of a paragraph into one string with clean whitespace.

    A line ending in a hyphen is joined without a space, so a compound word
    broken across lines ("high-" / "power") becomes "high-power".
    """
    text = ""
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if text and not text.endswith("-"):
            text += " "
        text += line
    # Bullets are drawn twice in this PDF (two overlapping glyphs): keep one.
    text = re.sub(r"•+\s*", "• ", text)
    return re.sub(r"\s+", " ", text).strip()


def _apply_heading(
    position: _Position, kind: SpanKind, title: str, continuing: bool
) -> _Position:
    """Return the new heading position after reading a heading span.

    `continuing` is True when the heading wraps onto a second line, in which
    case the text is appended to the current title instead of replacing it.
    """
    if kind is SpanKind.CHAPTER_TITLE:
        chapter = f"{position.chapter} {title}" if continuing else title
        # A new chapter resets the section, so text before the chapter's first
        # heading isn't labelled with the previous chapter's last section.
        return _Position(chapter=chapter, section=chapter)
    if kind is SpanKind.SECTION:
        section = f"{position.section} {title}" if continuing else title
        return _Position(chapter=position.chapter, section=section)
    subsection = f"{position.subsection} {title}" if continuing else title
    return _Position(position.chapter, position.section, subsection)


def _make_document(
    lines: list[str], page_number: int, position: _Position, source: str
) -> Document | None:
    text = _join_lines(lines)
    if not text:
        return None
    return Document(
        page_content=text,
        metadata={
            "source": source,
            "page": page_number,
            "chapter": position.chapter,
            "section": position.section,
            "subsection": position.subsection,
        },
    )


def load_pdf(path: str | Path, config: LoaderConfig | None = None) -> list[Document]:
    """Load a PDF into paragraph-level Documents with page and section metadata.

    Args:
        path: Path to the PDF file.
        config: Layout rules for this document. Defaults to the iPhone guide's.

    Returns:
        One Document per paragraph, in reading order. Metadata keys:
        source, page (1-based, as printed in the guide), chapter, section,
        subsection (empty string when the paragraph has none).

    Raises:
        FileNotFoundError: If the PDF does not exist.
    """
    config = config or LoaderConfig()
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF not found: {path}")

    documents: list[Document] = []
    position = _Position()

    with pymupdf.open(path) as pdf:
        for page in pdf:
            page_number = page.number + 1  # PyMuPDF is 0-based; citations are 1-based
            if page_number in config.excluded_pages:
                continue

            blocks = page.get_text("dict", sort=True)["blocks"]
            for block in blocks:
                if block["type"] != TEXT_BLOCK_TYPE:
                    continue

                paragraph: list[str] = []
                previous_kind: SpanKind | None = None

                for line in block["lines"]:
                    line_text = ""
                    for span in line["spans"]:
                        kind = _classify_span(span, config)
                        text = span["text"]

                        if kind is SpanKind.DROP or not text.strip():
                            continue

                        if kind is SpanKind.BODY:
                            line_text += text
                            previous_kind = kind
                            continue

                        # A heading ends the paragraph that came before it.
                        if line_text:
                            paragraph.append(line_text)
                            line_text = ""
                        doc = _make_document(
                            paragraph, page_number, position, path.name
                        )
                        if doc:
                            documents.append(doc)
                        paragraph = []

                        continuing = previous_kind is kind
                        position = _apply_heading(
                            position, kind, text.strip(), continuing
                        )
                        previous_kind = kind

                    if line_text:
                        paragraph.append(line_text)

                doc = _make_document(paragraph, page_number, position, path.name)
                if doc:
                    documents.append(doc)

    return documents
