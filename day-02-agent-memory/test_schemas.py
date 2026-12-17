"""Focused validation tests for Day 2 Pydantic schemas."""

import pytest
from pydantic import ValidationError

from schemas import AgentResponse, ConversationHistory, Message


def test_message_accepts_supported_roles_and_nonblank_content():
    assert Message(role="user", content="Hello").role == "user"
    assert Message(role="assistant", content="Hi").content == "Hi"


@pytest.mark.parametrize(
    "payload",
    [
        {"role": "system", "content": "Not supported"},
        {"role": "user", "content": ""},
        {"role": "assistant", "content": " \t\n"},
        {"role": "user", "content": 7},
        {"role": "user", "content": "Hello", "extra": True},
    ],
)
def test_message_rejects_invalid_values(payload):
    with pytest.raises(ValidationError):
        Message.model_validate(payload)


def test_conversation_history_validates_each_message():
    history = ConversationHistory(
        messages=[
            {"role": "user", "content": "Question"},
            {"role": "assistant", "content": "Answer"},
        ]
    )

    assert [message.role for message in history.messages] == ["user", "assistant"]


def test_conversation_history_rejects_invalid_message_items():
    with pytest.raises(ValidationError):
        ConversationHistory(messages=[{"role": "system", "content": "Invalid"}])


def test_agent_response_requires_consistent_success_and_error_fields():
    assert AgentResponse(answer="Done", success=True).error is None
    assert AgentResponse(answer="", success=False, error="Failed").success is False

    with pytest.raises(ValidationError):
        AgentResponse(answer="Done", success=True, error="Unexpected")
    with pytest.raises(ValidationError):
        AgentResponse(answer="", success=False)
    with pytest.raises(ValidationError):
        AgentResponse(answer="", success=False, error="  ")
