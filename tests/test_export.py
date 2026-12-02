"""Tests for the PDF export used by the "Download as PDF" button."""

from __future__ import annotations

from reportlab.platypus import Paragraph

from chatbot.export import (
    _chat_story,
    _markup,
    _story,
    build_answer_pdf,
    build_chat_pdf,
    pdf_safe,
)

SOURCES = [{"id": 1, "pages": [40], "heading_path": "Basics > Travel with iPhone"}]


def texts(story) -> list[str]:
    """Plain text of every paragraph in the document, in order."""
    return [f.getPlainText() for f in story if isinstance(f, Paragraph)]


def test_pdf_is_generated():
    pdf = build_answer_pdf(
        "How do I turn on Airplane Mode?",
        "Open Control Center:\n1. Swipe up [1].\n2. Tap **Airplane Mode** [1].",
        SOURCES,
    )
    assert pdf.startswith(b"%PDF")
    assert len(pdf) > 1000


def test_pdf_handles_special_characters_and_no_sources():
    pdf = build_answer_pdf(
        "Q with <tags> & ampersands?", "It’s “quoted” – Wi‑Fi 👍", []
    )
    assert pdf.startswith(b"%PDF")


def test_document_lists_question_answer_and_sources():
    story = _story("How do I turn on Airplane Mode?", "Swipe up [1].", SOURCES, "")
    content = texts(story)
    assert "How do I turn on Airplane Mode?" in content
    assert "Swipe up [1]." in content
    assert "p. 40 · Basics > Travel with iPhone" in content


def test_interpreted_question_shown_only_when_different():
    follow_up = texts(
        _story(
            "Can I schedule it?", "Yes [1].", SOURCES, "Can I schedule Do Not Disturb?"
        )
    )
    assert "Interpreted as: Can I schedule Do Not Disturb?" in follow_up

    same = texts(
        _story("Can I schedule it?", "Yes [1].", SOURCES, "Can I schedule it?")
    )
    assert not any(t.startswith("Interpreted as") for t in same)


def test_list_items_become_bulleted_paragraphs():
    story = _story("Q", "Steps:\n1. First\n2. Second\n  - nested", [], "")
    bullets = [f.bulletText for f in story if isinstance(f, Paragraph) and f.bulletText]
    assert bullets == ["1.", "2.", "•"]


def test_pdf_safe_maps_characters_the_font_cannot_draw():
    assert pdf_safe("Wi‑Fi") == "Wi-Fi"  # non-breaking hyphen
    assert pdf_safe("It’s “quoted” – ok") == "It’s “quoted” – ok"  # in cp1252
    assert pdf_safe("Done 👍") == "Done ?"


def test_markup_escapes_and_renders_bold():
    assert _markup("a < b & **c**") == "a &lt; b &amp; <b>c</b>"


TURNS = [
    {
        "question": "How do I turn on Airplane Mode?",
        "answer": "Swipe up and tap the Airplane Mode icon [1].",
        "sources": SOURCES,
        "standalone_question": "",
    },
    {
        "question": "Can I schedule it?",
        "answer": "Yes [1].",
        "sources": [
            {"id": 1, "pages": [32], "heading_path": "Basics > Do Not Disturb"}
        ],
        "standalone_question": "Can I schedule Do Not Disturb?",
    },
    {"question": "thanks", "answer": "You're welcome!"},  # small talk: no sources
]


def test_chat_pdf_is_generated():
    pdf = build_chat_pdf(TURNS)
    assert pdf.startswith(b"%PDF")


def test_chat_pdf_lists_every_turn_in_order_with_its_sources():
    content = texts(_chat_story(TURNS))
    numbered = [t for t in content if t.startswith("Question ")]
    assert numbered == ["Question 1", "Question 2", "Question 3"]
    assert content.index("How do I turn on Airplane Mode?") < content.index("thanks")
    assert "Interpreted as: Can I schedule Do Not Disturb?" in content
    assert "p. 32 · Basics > Do Not Disturb" in content
    assert "3 questions and answers" in content
