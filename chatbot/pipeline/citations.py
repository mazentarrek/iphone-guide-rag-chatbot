"""Render the sources list built by the graph for display in the UI."""

from __future__ import annotations


def format_pages(pages: list[int]) -> str:
    """'p. 40' for one page, 'pp. 39–40' for a range."""
    if len(pages) == 1:
        return f"p. {pages[0]}"
    return f"pp. {pages[0]}–{pages[-1]}"


def format_sources(sources: list[dict]) -> str:
    """Markdown block listing each cited source with its pages and section."""
    if not sources:
        return ""
    lines = [
        f"- [{s['id']}] {format_pages(s['pages'])} · {s['heading_path']}"
        for s in sources
    ]
    return "**Sources (iPhone User Guide)**\n" + "\n".join(lines)
