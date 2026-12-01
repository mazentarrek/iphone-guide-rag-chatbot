"""Group paragraph Documents from the loader into section-aware chunks.

Strategy (see README for the reasoning and the numbers behind it):

1. Sections are hard boundaries: a chunk never contains text from two
   different (chapter, section) pairs, so every chunk is one topic and has
   one section to cite.
2. Sections up to `max_chars` stay whole. Longer sections are split by
   packing whole paragraphs, keeping subsections together where possible.
   Paragraphs are never cut unless a single one exceeds the limit (none do in
   the iPhone guide; the fallback exists for other documents).
3. When a section is split, the next chunk repeats the previous chunk's last
   paragraph, so intros stay attached to their lists and steps to their
   neighbours.
4. Every chunk's text starts with its heading path ("Chapter > Section"), so
   short bullets and later pieces of a split section keep their context.
   When a chunk spans several subsections, each one's title is written
   before its paragraphs.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import groupby

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from chatbot.ingestion.loader import BOLD

PARAGRAPH_SEPARATOR = "\n\n"
HEADER_SEPARATOR = " > "
SUBSECTION_TITLE_PREFIX = "### "  # a Markdown heading in the passage panel


@dataclass(frozen=True)
class ChunkingConfig:
    """Chunk size rules, chosen from the guide's measured section lengths."""

    max_chars: int = 1500  # keeps 80% of sections whole; longest paragraph is 811
    min_chars: int = 30  # drops leftover fragments such as a lone "Appendix"
    overlap_paragraphs: int = 1  # repeated only when a section is split


@dataclass
class _Group:
    """The paragraphs of one future chunk.

    The first `overlap` paragraphs repeat the end of the previous chunk. They
    are part of the chunk's text but not of its label: they usually come from
    the previous subsection, and counting them would hide the subsection the
    rest of the chunk is about.
    """

    paragraphs: list[Document]
    overlap: int = 0

    @property
    def own_paragraphs(self) -> list[Document]:
        """The paragraphs that are new in this chunk (not repeated)."""
        return self.paragraphs[self.overlap :] or self.paragraphs


def _section_key(paragraph: Document) -> tuple[str, str]:
    return paragraph.metadata["chapter"], paragraph.metadata["section"]


def _subsection_key(paragraph: Document) -> str:
    return paragraph.metadata["subsection"]


def _text_length(paragraph: Document) -> int:
    """Length of the guide's text, not counting Markdown bold markers.

    The size cap was chosen from the guide's text lengths, so formatting
    added by the loader must not push a section over it.
    """
    return len(paragraph.page_content.replace(BOLD, ""))


def _body_length(paragraphs: list[Document]) -> int:
    """Length of the paragraphs once joined, as they will appear in a chunk."""
    if not paragraphs:
        return 0
    text_length = sum(_text_length(p) for p in paragraphs)
    return text_length + len(PARAGRAPH_SEPARATOR) * (len(paragraphs) - 1)


def _split_oversized(paragraph: Document, max_chars: int) -> list[Document]:
    """Split a single paragraph longer than `max_chars` (fallback only)."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=max_chars, chunk_overlap=0, separators=[". ", " ", ""]
    )
    return [
        Document(page_content=piece, metadata=dict(paragraph.metadata))
        for piece in splitter.split_text(paragraph.page_content)
    ]


def _pack_section(paragraphs: list[Document], config: ChunkingConfig) -> list[_Group]:
    """Split one section's paragraphs into groups that fit within `max_chars`.

    Whole subsections are added to a group when they fit; a subsection that is
    too big on its own is packed paragraph by paragraph.
    """
    if _body_length(paragraphs) <= config.max_chars:
        return [_Group(paragraphs)]

    groups: list[_Group] = []
    current: list[Document] = []
    overlap = 0  # how many paragraphs at the start of `current` are repeated

    def start_new_group() -> None:
        nonlocal current, overlap
        groups.append(_Group(current, overlap))
        repeated = (
            current[-config.overlap_paragraphs :] if config.overlap_paragraphs else []
        )
        current = list(repeated)
        overlap = len(repeated)

    def drop_overlap() -> None:
        nonlocal current, overlap
        current = []
        overlap = 0

    for _, run in groupby(paragraphs, key=_subsection_key):
        subsection = list(run)

        # Prefer keeping a whole subsection together in one chunk.
        if current and _body_length(current + subsection) > config.max_chars:
            start_new_group()
            if _body_length(current + subsection) > config.max_chars:
                drop_overlap()  # overlap would not leave room

        if _body_length(current + subsection) <= config.max_chars:
            current.extend(subsection)
            continue

        # The subsection alone is too big: pack it paragraph by paragraph.
        for paragraph in subsection:
            pieces = (
                _split_oversized(paragraph, config.max_chars)
                if len(paragraph.page_content) > config.max_chars
                else [paragraph]
            )
            for piece in pieces:
                if current and _body_length(current + [piece]) > config.max_chars:
                    start_new_group()
                    if _body_length(current + [piece]) > config.max_chars:
                        drop_overlap()
                current.append(piece)

    if current:
        groups.append(_Group(current, overlap))
    return groups


def _heading_path(paragraphs: list[Document]) -> str:
    """Build "Chapter > Section > Subsection", skipping repeated or empty parts."""
    chapter, section = _section_key(paragraphs[0])
    subsections = {_subsection_key(p) for p in paragraphs}
    parts = [chapter]
    if section and section != chapter:
        parts.append(section)
    # Only name a subsection when the whole chunk sits inside it.
    if len(subsections) == 1 and (subsection := subsections.pop()):
        parts.append(subsection)
    return HEADER_SEPARATOR.join(parts)


def _body_text(paragraphs: list[Document]) -> str:
    """Join paragraphs, adding a subsection title where a subsection starts.

    The loader keeps headings in metadata, not in the text. When a chunk sits
    in a single subsection, its heading path already names it. When a chunk
    spans several (e.g. a section intro followed by "Sleep/Wake button", or an
    overlap paragraph followed by "Home button"), the heading path can't name
    them all, so each subsection's title is written as a line before its
    paragraphs. Without this, those titles would appear nowhere in the index.
    """
    runs = [(title, list(run)) for title, run in groupby(paragraphs, _subsection_key)]
    show_titles = len(runs) > 1
    parts: list[str] = []
    for title, run in runs:
        if show_titles and title:
            parts.append(f"{SUBSECTION_TITLE_PREFIX}{title}")
        parts.extend(p.page_content for p in run)
    return PARAGRAPH_SEPARATOR.join(parts)


def _make_chunk(group: _Group, chunk_index: int) -> Document:
    """Merge a group's paragraphs into one chunk Document with combined metadata.

    The text and pages include the overlap paragraph (it is shown and cited
    with the chunk); the heading path and subsection describe only the
    paragraphs that are new in this chunk.
    """
    paragraphs = group.paragraphs
    heading_path = _heading_path(group.own_paragraphs)
    body = _body_text(paragraphs)
    pages = sorted({p.metadata["page"] for p in paragraphs})
    subsections = {_subsection_key(p) for p in group.own_paragraphs}
    first = paragraphs[0].metadata

    return Document(
        page_content=f"{heading_path}{PARAGRAPH_SEPARATOR}{body}",
        metadata={
            "source": first["source"],
            "chapter": first["chapter"],
            "section": first["section"],
            "subsection": subsections.pop() if len(subsections) == 1 else "",
            "heading_path": heading_path,
            "pages": pages,
            "page_start": pages[0],
            "page_end": pages[-1],
            "chunk_index": chunk_index,
        },
    )


def chunk_documents(
    paragraphs: list[Document], config: ChunkingConfig | None = None
) -> list[Document]:
    """Turn paragraph Documents into section-aware chunks.

    Args:
        paragraphs: Paragraph-level Documents in reading order, as returned
            by `load_pdf` (metadata must include page, chapter, section,
            subsection and source).
        config: Size rules. Defaults to the values chosen for the iPhone guide.

    Returns:
        Chunk Documents in reading order. `page_content` starts with the
        heading path followed by the paragraphs. Metadata adds `pages`
        (every page the chunk touches), `page_start`, `page_end`,
        `heading_path` and a sequential `chunk_index`.
    """
    config = config or ChunkingConfig()
    chunks: list[Document] = []

    # groupby only merges *consecutive* paragraphs, which is what we want:
    # a section is a contiguous run of the document.
    for _, section_run in groupby(paragraphs, key=_section_key):
        for group in _pack_section(list(section_run), config):
            if _body_length(group.paragraphs) < config.min_chars:
                continue
            chunks.append(_make_chunk(group, chunk_index=len(chunks)))

    return chunks
