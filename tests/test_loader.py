"""Tests for the PDF loader, run against the real iPhone User Guide."""

from __future__ import annotations

import re

import pytest

from chatbot.ingestion.loader import _bold, _join_lines, load_pdf
from tests.conftest import PDF_PATH

pytestmark = pytest.mark.skipif(not PDF_PATH.exists(), reason="guide PDF not found")


@pytest.fixture(scope="module")
def paragraphs():
    return load_pdf(PDF_PATH)


def test_excluded_pages_are_skipped(paragraphs):
    pages = {p.metadata["page"] for p in paragraphs}
    assert not pages & {1, 2, 3, 4, 5, 6, 7, 162}


def test_pages_are_one_based_and_match_printed_numbers(paragraphs):
    airplane = next(
        p for p in paragraphs if p.page_content.startswith("**Turn on Airplane Mode.**")
    )
    assert airplane.metadata["page"] == 40


def test_section_carries_across_page_break(paragraphs):
    """Top of page 40 continues the battery section that starts on page 39."""
    first_on_40 = next(p for p in paragraphs if p.metadata["page"] == 40)
    assert first_on_40.metadata["section"] == "Charge and monitor the battery"


def test_new_chapter_resets_section(paragraphs):
    """Weather has no section headings, so it must not inherit Camera's last one."""
    weather = [p for p in paragraphs if p.metadata["chapter"] == "Weather"]
    assert weather
    assert all(p.metadata["section"] == "Weather" for p in weather)


def test_footers_are_removed(paragraphs):
    assert not any(p.page_content.startswith("Chapter 3 Basics") for p in paragraphs)


def test_doubled_bullets_are_cleaned(paragraphs):
    assert not any("••" in p.page_content for p in paragraphs)


def test_inline_icons_are_marked(paragraphs):
    """Page 40 draws the Airplane Mode icon inside two sentences."""
    airplane = next(
        p for p in paragraphs if p.page_content.startswith("**Turn on Airplane Mode.**")
    )
    assert "then tap [icon]. You can also turn Airplane Mode" in airplane.page_content
    assert "When airplane mode is on, [icon] appears" in airplane.page_content


def test_icon_markers_are_not_glued_to_words(paragraphs):
    text = " ".join(p.page_content for p in paragraphs)
    assert text.count("[icon]") > 200
    assert not re.search(r"\w\[icon\]|\[icon\]\w", text)


def test_step_titles_and_notes_are_bold(paragraphs):
    """Semibold text in the guide becomes Markdown bold, with no inner spaces."""
    texts = [p.page_content for p in paragraphs]
    assert any(
        t.startswith("**Set up the Touch ID sensor.** Go to Settings") for t in texts
    )
    assert any(t.startswith("**Note:** ") for t in texts)
    bold_phrases = [m for t in texts for m in re.findall(r"\*\*([^*]+)\*\*", t)]
    assert len(bold_phrases) > 800
    assert all(phrase == phrase.strip() for phrase in bold_phrases)


def test_bold_keeps_outer_spaces_outside_the_markers():
    assert _bold("Note:\xa0\xa0") == "**Note:**\xa0\xa0"
    assert _bold("  ") == "  "


def test_neighbouring_bold_pieces_are_merged():
    assert _join_lines(["**Set up the**", "**Touch ID sensor.** Go"]) == (
        "**Set up the Touch ID sensor.** Go"
    )
    assert _join_lines(["**high-**", "**power**"]) == "**high-power**"
