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
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import groupby

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

PARAGRAPH_SEPARATOR = "\n\n"
HEADER_SEPARATOR = " > "


@dataclass(frozen=True)
class ChunkingConfig:
    """Chunk size rules, chosen from the guide's measured section lengths."""

    max_chars: int = 1500  # keeps 81% of sections whole; longest paragraph is 811
    min_chars: int = 30  # drops leftover fragments such as a lone "Appendix"
    overlap_paragraphs: int = 1  # repeated only when a section is split


def _section_key(paragraph: Document) -> tuple[str, str]:
    return paragraph.metadata["chapter"], paragraph.metadata["section"]


def _subsection_key(paragraph: Document) -> str:
    return paragraph.metadata["subsection"]


def _body_length(paragraphs: list[Document]) -> int:
    """Length of the paragraphs once joined, as they will appear in a chunk."""
    if not paragraphs:
        return 0
    text_length = sum(len(p.page_content) for p in paragraphs)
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


def _pack_section(
    paragraphs: list[Document], config: ChunkingConfig
) -> list[list[Document]]:
    """Split one section's paragraphs into groups that fit within `max_chars`.

    Whole subsections are added to a group when they fit; a subsection that is
    too big on its own is packed paragraph by paragraph.
    """
    if _body_length(paragraphs) <= config.max_chars:
        return [paragraphs]

    groups: list[list[Document]] = []
    current: list[Document] = []

    def start_new_group() -> None:
        nonlocal current
        groups.append(current)
        overlap = (
            current[-config.overlap_paragraphs :] if config.overlap_paragraphs else []
        )
        current = list(overlap)

    for _, run in groupby(paragraphs, key=_subsection_key):
        subsection = list(run)

        # Prefer keeping a whole subsection together in one chunk.
        if current and _body_length(current + subsection) > config.max_chars:
            start_new_group()
            if _body_length(current + subsection) > config.max_chars:
                current = []  # overlap would not leave room: drop it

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
                        current = []
                current.append(piece)

    if current:
        groups.append(current)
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


def _make_chunk(paragraphs: list[Document], chunk_index: int) -> Document:
    """Merge paragraphs into one chunk Document with combined metadata."""
    heading_path = _heading_path(paragraphs)
    body = PARAGRAPH_SEPARATOR.join(p.page_content for p in paragraphs)
    pages = sorted({p.metadata["page"] for p in paragraphs})
    subsections = {_subsection_key(p) for p in paragraphs}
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
            if _body_length(group) < config.min_chars:
                continue
            chunks.append(_make_chunk(group, chunk_index=len(chunks)))

    return chunks
