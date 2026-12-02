"""Tests for the test cases (side panel data and page) generated from the README."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.make_test_cases_page import (
    OUTPUT,
    OUTPUT_DATA,
    README,
    _copyable,
    build_page,
    extract_test_cases,
)

ROOT = Path(__file__).resolve().parent.parent


def test_page_matches_the_readme():
    """The served page must be regenerated whenever the README section changes."""
    expected = build_page((ROOT / README).read_text(encoding="utf-8"))
    actual = (ROOT / OUTPUT).read_text(encoding="utf-8")
    assert actual == expected, (
        "public/test-cases.html is out of date: run "
        "`uv run python -m scripts.make_test_cases_page`"
    )


def test_sequences_and_alternatives_get_one_copy_button_each():
    assert _copyable("What is DND? → How do I turn it on?") == [
        "What is DND?",
        "How do I turn it on?",
    ]
    assert _copyable("Hello / thanks / that was helpful") == [
        "Hello",
        "thanks",
        "that was helpful",
    ]
    # Described input (shown as code), not a message to paste: no button.
    assert _copyable("A message of only spaces, `?????`") == []


def test_page_escapes_html_and_renders_markdown():
    readme = (
        "## What to try (test cases)\n\nIntro with `code`.\n\n**Group** (note)\n\n"
        "| Ask | Expected |\n|---|---|\n| Is <b> safe? | Cited **p. 1** |\n\n---\n"
    )
    page = build_page(readme)
    assert "Is &lt;b&gt; safe?" in page and "<b> safe" not in page
    assert "<strong>p. 1</strong>" in page
    assert "<code>code</code>" in page
    assert '<h2>Group <span class="note">(note)</span></h2>' in page


def test_side_panel_data_matches_the_readme():
    readme = (ROOT / README).read_text(encoding="utf-8")
    actual = json.loads((ROOT / OUTPUT_DATA).read_text(encoding="utf-8"))
    assert actual == extract_test_cases(readme), (
        "public/test-cases.json is out of date: run "
        "`uv run python -m scripts.make_test_cases_page`"
    )


def test_only_ask_rows_get_send_buttons():
    readme = (
        "## What to try (test cases)\n\n**Questions**\n\n"
        "| Ask | Expected |\n|---|---|\n| A? → B? | Fine |\n\n"
        "**Interface**\n\n| Try | Expected |\n|---|---|\n| Click [1] | Opens |\n\n---\n"
    )
    groups = extract_test_cases(readme)["groups"]
    assert groups[0]["rows"][0]["messages"] == ["A?", "B?"]
    assert groups[1]["rows"][0]["messages"] == []  # an action, not a question
