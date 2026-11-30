"""Tests for the optional LangSmith configuration (no network calls)."""

from __future__ import annotations

import os

import pytest
from pydantic import SecretStr

from chatbot.tracing import configure_tracing, turn_config

LANGSMITH_VARS = ("LANGSMITH_TRACING", "LANGSMITH_API_KEY", "LANGSMITH_PROJECT")


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    """Start each test without LANGSMITH_* variables and restore them after.

    configure_tracing writes to os.environ. setenv + delenv makes monkeypatch
    record each variable's original state (even if it was unset), so whatever
    a test writes is undone and can't switch tracing on for later tests.
    """
    for name in LANGSMITH_VARS:
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)


def with_tracing(settings, api_key: str | None):
    return settings.model_copy(
        update={
            "langsmith_tracing": True,
            "langsmith_api_key": SecretStr(api_key) if api_key else None,
        }
    )


def test_tracing_is_off_by_default(settings):
    assert configure_tracing(settings) is False
    assert os.environ["LANGSMITH_TRACING"] == "false"
    assert "LANGSMITH_API_KEY" not in os.environ


def test_tracing_on_exports_settings_to_environment(settings):
    assert configure_tracing(with_tracing(settings, "lsv2-test")) is True
    assert os.environ["LANGSMITH_TRACING"] == "true"
    assert os.environ["LANGSMITH_API_KEY"] == "lsv2-test"
    assert os.environ["LANGSMITH_PROJECT"] == "iphone-guide-rag-chatbot"


def test_tracing_without_key_stays_off(settings, monkeypatch):
    # Even if the environment already says "true", a missing key turns it off.
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    assert configure_tracing(with_tracing(settings, None)) is False
    assert os.environ["LANGSMITH_TRACING"] == "false"


def test_turn_config_names_the_run_and_groups_by_session():
    config = turn_config("session-123")
    assert config["configurable"] == {"thread_id": "session-123"}
    assert config["run_name"] == "chat_turn"
    assert config["metadata"] == {"session_id": "session-123"}
