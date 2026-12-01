"""Render the sources list built by the graph for display in the UI."""

from __future__ import annotations

SOURCES_HEADER = "**Sources (iPhone User Guide)** · click a number to read the passage"


def format_pages(pages: list[int]) -> str:
    """'p. 40' for one page, 'pp. 39–40' for a range."""
    if len(pages) == 1:
        return f"p. {pages[0]}"
    return f"pp. {pages[0]}–{pages[-1]}"


def citation_label(source: dict) -> str:
    """The marker the answer uses for a source, e.g. '[1]'.

    The UI names each source's passage element with this label, and Chainlit
    turns every occurrence of an element's name in the message into a link,
    so the [n] markers in the answer and in the sources list open the passage.
    """
    return f"[{source['id']}]"


def format_sources(sources: list[dict]) -> str:
    """Markdown block listing each cited source with its pages and section."""
    if not sources:
        return ""
    lines = [
        f"- {citation_label(s)} {format_pages(s['pages'])} · {s['heading_path']}"
        for s in sources
    ]
    return SOURCES_HEADER + "\n" + "\n".join(lines)


def passage_markdown(source: dict) -> str:
    """The cited passage as Markdown, for the side panel.

    Chunks are stored with their heading path prepended (it helps the
    embedding), so it is removed from the body here and shown once as the
    title, together with the pages, the way the user would look it up.
    """
    heading = source["heading_path"]
    body = source.get("text", "").removeprefix(heading).strip()
    return f"**{format_pages(source['pages'])} · {heading}**\n\n{body}"
