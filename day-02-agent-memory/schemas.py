"""Pydantic schemas for the Day 2 memory-enabled assistant.

The message shape matches ``MemoryManager``:
``{"role": "user", "content": "Hello"}``.
Conversation history is a list of these messages, and agent responses include
an answer plus a success flag and an optional error message.
"""

from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, field_validator, model_validator


class Message(BaseModel):
    """One user or assistant message with non-empty text.

    Example JSON: ``{"role": "assistant", "content": "Hello!"}``.
    """

    model_config = ConfigDict(extra="forbid", strict=True)

    role: Literal["user", "assistant"]
    content: str

    @field_validator("content")
    @classmethod
    def content_must_not_be_blank(cls, content: str) -> str:
        """Reject empty text while preserving the original message content."""
        if not content.strip():
            raise ValueError("Message content cannot be empty or whitespace-only.")
        return content


class ConversationHistory(BaseModel):
    """A complete conversation represented as validated messages.

    Pass ``MemoryManager.get_messages()`` directly to ``messages`` to validate
    stored history before using it in an application.
    Example JSON: ``{"messages": [{"role": "user", "content": "Hello"}]}``.
    """

    model_config = ConfigDict(extra="forbid", strict=True)

    # Pydantic validates every item in this list as a Message.
    messages: List[Message]


class AgentResponse(BaseModel):
    """The assistant's answer and whether it completed successfully.

    A successful example is ``{"answer": "Hi!", "success": true, "error": null}``.
    A failure includes a useful error, for example
    ``{"answer": "", "success": false, "error": "The request timed out."}``.
    """

    model_config = ConfigDict(extra="forbid", strict=True)

    answer: str
    success: bool
    error: Optional[str] = None

    @model_validator(mode="after")
    def validate_success_and_error(self) -> "AgentResponse":
        """Require errors only for failures, and require an error for each failure."""
        if self.success and self.error is not None:
            raise ValueError("A successful response cannot include an error.")
        if not self.success and (self.error is None or not self.error.strip()):
            raise ValueError("A failed response must include a non-empty error.")
        return self
