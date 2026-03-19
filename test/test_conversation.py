"""
tests/test_conversation.py
Unit tests for conversation.py (no OpenAI calls — all LLM functions are mocked).
"""

from unittest.mock import patch
from shopassist.conversation import (
    initialize_conversation,
    intent_confirmation_layer,
    dictionary_present,
)


def test_initialize_conversation_returns_system_message():
    messages = initialize_conversation()
    assert len(messages) == 1
    assert messages[0]["role"] == "system"
    assert "GPU intensity" in messages[0]["content"]
    assert "Budget" in messages[0]["content"]


@patch("shopassist.conversation.get_chat_completions")
def test_intent_confirmation_yes(mock_llm):
    mock_llm.return_value = {"result": "Yes"}
    reply = "GPU intensity: high, Display quality: high, Portability: low, " \
            "Multitasking: high, Processing speed: high, Budget: 150000"
    result = intent_confirmation_layer(reply)
    assert result.get("result") == "Yes"


@patch("shopassist.conversation.get_chat_completions")
def test_intent_confirmation_no(mock_llm):
    mock_llm.return_value = {
        "result": "No",
        "reason": "Budget value is missing",
    }
    result = intent_confirmation_layer("I need a laptop for gaming.")
    assert result.get("result") == "No"
    assert "reason" in result


@patch("shopassist.conversation.get_chat_completions")
def test_dictionary_present_clean_output(mock_llm):
    expected = {
        "GPU intensity": "high",
        "Display quality": "high",
        "Portability": "low",
        "Multitasking": "high",
        "Processing speed": "high",
        "Budget": "150000",
    }
    mock_llm.return_value = expected
    result = dictionary_present("some assistant reply")
    assert result["Budget"] == "150000"
    assert result["GPU intensity"] == "high"


@patch("shopassist.conversation.get_chat_completions")
def test_dictionary_present_nested_output(mock_llm):
    """Model sometimes wraps the dict in {"output": {...}}."""
    inner = {
        "GPU intensity": "medium",
        "Display quality": "medium",
        "Portability": "medium",
        "Multitasking": "low",
        "Processing speed": "medium",
        "Budget": "60000",
    }
    mock_llm.return_value = {"output": inner}
    result = dictionary_present("some reply")
    assert result["Budget"] == "60000"
